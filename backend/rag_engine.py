"""
rag_engine.py
Core RAG utilities: text extraction, chunking, embeddings, vector store, LLM query.
"""


import math
import os
import re
import json
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings
import ingest
from dotenv import load_dotenv
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "documents"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
TOP_K = int(os.getenv("TOP_K", 4))
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES", 20))
BM25_CANDIDATES = int(os.getenv("BM25_CANDIDATES", 20))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", 1.0))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", 1.0))
RRF_K = int(os.getenv("RRF_K", 60))
RERANK_ENABLED = _env_bool("RERANK_ENABLED", True)
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.0))
NEIGHBOR_WINDOW = int(os.getenv("NEIGHBOR_WINDOW", 1))

SUPPORTED_EXTENSIONS = ingest.SUPPORTED_EXTENSIONS
EXTRACT_MAX_CHARS = int(os.getenv("EXTRACT_MAX_CHARS", 8000))

INSUFFICIENT_THRESHOLD = float(os.getenv("INSUFFICIENT_CONTEXT_THRESHOLD", 0.02))
MIN_QUERY_OVERLAP = float(os.getenv("MIN_QUERY_OVERLAP", 0.3))
REFUSE_ON_INSUFFICIENT = _env_bool("REFUSE_ON_INSUFFICIENT", False)

MEMORY_TURNS = int(os.getenv("MEMORY_TURNS", 6))


# ---------------------------------------------------------------------------
# Recursive, overlapping chunking
# ---------------------------------------------------------------------------
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_recursive(text: str, chunk_size: int, separators: List[str]) -> List[str]:
    """Split text on the coarsest separator possible so pieces are <= chunk_size."""
    if len(text) <= chunk_size:
        return [text]

    # Pick the first separator that actually occurs in the text
    sep = next((s for s in separators if s == "" or s in text), "")
    remaining = separators[separators.index(sep) + 1:] if sep else []

    # Hard split by characters as the last resort
    if sep == "":
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    pieces: List[str] = []
    for part in text.split(sep):
        if not part:
            continue
        part = part + sep if sep.strip() else part  # keep sentence punctuation
        if len(part) > chunk_size:
            pieces.extend(_split_recursive(part, chunk_size, remaining))
        else:
            pieces.append(part)
    return pieces


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Recursively split text into overlapping chunks.
    1. Split into small pieces along natural boundaries (paragraph > line > sentence > word).
    2. Greedily merge pieces up to chunk_size.
    3. Seed each new chunk with the tail of the previous one (chunk_overlap chars).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    pieces = _split_recursive(text, chunk_size, _SEPARATORS)

    chunks: List[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            # Start next chunk with overlap from the end of the previous one
            overlap = current[-chunk_overlap:] if chunk_overlap > 0 else ""
            current = overlap + piece
            # Guard: overlap + piece could exceed chunk_size
            if len(current) > chunk_size:
                current = piece
    if current.strip():
        chunks.append(current.strip())

    return chunks

def chunk_table(md: str, max_chars: int = CHUNK_SIZE * 2) -> List[str]:
    """Keep a table whole when possible; otherwise split by rows, repeating the header."""
    if len(md) <= max_chars:
        return [md]
    lines = md.split("\n")
    header, body = lines[:2], lines[2:]
    head_len = len("\n".join(header))
    out, cur, size = [], [], head_len
    for line in body:
        if cur and size + len(line) > max_chars:
            out.append("\n".join(header + cur))
            cur, size = [], head_len
        cur.append(line)
        size += len(line) + 1
    if cur:
        out.append("\n".join(header + cur))
    return out


def build_chunks(parsed: "ingest.ParsedDocument") -> List[Dict]:
    """Chunk page by page (keeps page numbers); tables become their own chunks."""
    out: List[Dict] = []
    for page in parsed.pages:
        base = {"page": page.number, "ocr": page.ocr}
        if page.text.strip():
            for piece in chunk_text(page.text):
                out.append({"text": piece, "content_type": "text", **base})
        for table in page.tables:
            for piece in chunk_table(table):
                out.append({"text": piece, "content_type": "table", **base})
    return out


# ---------------------------------------------------------------------------
# Embeddings & vector store (lazy singletons so imports stay fast)
# ---------------------------------------------------------------------------
_embedder = None
_collection = None


def get_embedder() -> SentenceTransformer:
    """Load the local embedding model once (CPU)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    return _embedder


def get_collection():
    """Open (or create) the persistent ChromaDB collection using cosine distance."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(
            path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False)
        )
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
    return _collection


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings into normalized vectors."""
    return get_embedder().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


# ---------------------------------------------------------------------------
# Indexing & document management
# ---------------------------------------------------------------------------
def process_and_index(filename: str, file_bytes: bytes, doc_id: str, owner_id: str) -> Dict:
    """Parse (OCR if needed) -> chunk -> embed -> store. Re-indexing a doc_id replaces it."""
    parsed = ingest.parse_document(filename, file_bytes)
    chunks = build_chunks(parsed)
    if not chunks:
        raise ValueError(f"'{filename}' produced no chunks.")

    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})  # replace any old version

    embeddings = embed_texts([c["text"] for c in chunks])
    file_type = parsed.metadata["file_type"]
    ids = [f"{doc_id}::{i}" for i in range(len(chunks))]
    metadatas = []
    for i, c in enumerate(chunks):
        m = {
            "source": filename, "doc_id": doc_id, "owner_id": owner_id,
            "chunk_index": i, "file_type": file_type,
            "content_type": c["content_type"], "ocr": c["ocr"],
        }
        if c["page"] is not None:
            m["page"] = c["page"]
        metadatas.append(m)

    batch = 500
    for start in range(0, len(chunks), batch):
        end = start + batch
        collection.add(
            ids=ids[start:end],
            documents=[c["text"] for c in chunks[start:end]],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
    _invalidate_bm25()
    return {
        "doc_id": doc_id, "filename": filename, "chunks": len(chunks),
        "file_type": file_type, "metadata": parsed.metadata,
    }


def delete_document(doc_id: str) -> int:
    """Delete all chunks for a document id. Returns number of chunks removed."""
    collection = get_collection()
    existing = collection.get(where={"doc_id": doc_id}, include=[])
    n = len(existing["ids"])
    if n:
        collection.delete(where={"doc_id": doc_id})
        _invalidate_bm25()
    return n


# ---------------------------------------------------------------------------
# Retrieval parameters
# ---------------------------------------------------------------------------
@dataclass
class RetrievalParams:
    top_k: int = TOP_K
    mode: str = RETRIEVAL_MODE            # hybrid | vector | bm25
    rerank: bool = RERANK_ENABLED
    vector_candidates: int = VECTOR_CANDIDATES
    bm25_candidates: int = BM25_CANDIDATES
    vector_weight: float = VECTOR_WEIGHT
    bm25_weight: float = BM25_WEIGHT
    min_score: float = MIN_SCORE
    neighbor_window: int = NEIGHBOR_WINDOW
    doc_ids: Optional[List[str]] = None       # access/selection filter: document ids
    file_types: Optional[List[str]] = None    # metadata filter: pdf/docx/txt
    balance_docs: bool = False                # guarantee coverage of every selected document


def _norm_types(types: List[str]) -> List[str]:
    return [t.lower().lstrip(".") for t in types]


def _build_where(p: RetrievalParams) -> Optional[Dict]:
    """Chroma metadata filter for vector search."""
    conds = []
    if p.doc_ids is not None:
        conds.append({"doc_id": {"$in": p.doc_ids}})
    if p.file_types:
        conds.append({"file_type": {"$in": _norm_types(p.file_types)}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _matches(meta: Dict, p: RetrievalParams) -> bool:
    """Same metadata filter applied in Python for BM25."""
    if p.doc_ids is not None and meta.get("doc_id") not in p.doc_ids:
        return False
    if p.file_types and meta.get("file_type") not in _norm_types(p.file_types):
        return False
    return True

# ---------------------------------------------------------------------------
# BM25 (keyword) index, cached and rebuilt after any index change
# ---------------------------------------------------------------------------
_bm25 = None
_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _invalidate_bm25() -> None:
    global _bm25
    _bm25 = None


def _get_bm25():
    global _bm25
    if _bm25 is None:
        data = get_collection().get(include=["documents", "metadatas"])
        docs = data["documents"] or []
        if not docs:
            return None
        _bm25 = {
            "ids": data["ids"],
            "docs": docs,
            "metas": data["metadatas"],
            "index": BM25Okapi([_tokenize(d) for d in docs]),
        }
    return _bm25


def _bm25_search(query: str, p: RetrievalParams) -> List[Dict]:
    idx = _get_bm25()
    if not idx:
        return []
    scores = idx["index"].get_scores(_tokenize(query))
    ranked = sorted(
        (i for i in range(len(scores)) if scores[i] > 0 and _matches(idx["metas"][i], p)),
        key=lambda i: scores[i],
        reverse=True,
    )[: p.bm25_candidates]
    return [{"id": idx["ids"][i], "text": idx["docs"][i], "meta": idx["metas"][i]} for i in ranked]


def _vector_search(query: str, p: RetrievalParams) -> List[Dict]:
    col = get_collection()
    total = col.count()
    if total == 0:
        return []
    kwargs = dict(
        query_embeddings=embed_texts([query]),
        n_results=min(p.vector_candidates, total),
        include=["documents", "metadatas"],
    )
    where = _build_where(p)
    if where:
        kwargs["where"] = where
    res = col.query(**kwargs)
    return [
        {"id": i, "text": d, "meta": m}
        for i, d, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
    ]


# ---------------------------------------------------------------------------
# Hybrid fusion (weighted Reciprocal Rank Fusion) + cross-encoder reranking
# ---------------------------------------------------------------------------
def _rrf_fuse(rankings: List[tuple]) -> List[Dict]:
    """rankings: [(weight, [candidate, ...]), ...] -> fused, score-sorted list."""
    fused: Dict[str, float] = {}
    by_id: Dict[str, Dict] = {}
    for weight, cands in rankings:
        for rank, c in enumerate(cands):
            by_id[c["id"]] = c
            fused[c["id"]] = fused.get(c["id"], 0.0) + weight / (RRF_K + rank + 1)
    order = sorted(fused, key=fused.get, reverse=True)
    return [{**by_id[i], "score": fused[i]} for i in order]


_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL, device="cpu")
    return _reranker


def _rerank(query: str, cands: List[Dict]) -> List[Dict]:
    """Score (query, chunk) pairs with the cross-encoder; scores mapped to 0-1."""
    if not cands:
        return cands
    raw = get_reranker().predict(
        [(query, c["text"]) for c in cands], show_progress_bar=False
    )
    for c, s in zip(cands, raw):
        s = max(min(float(s), 50.0), -50.0)
        c["score"] = 1.0 / (1.0 + math.exp(-s))
    return sorted(cands, key=lambda c: c["score"], reverse=True)


# ---------------------------------------------------------------------------
# Context-aware retrieval: query rewriting + neighbor chunk expansion
# ---------------------------------------------------------------------------
def _groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("GROQ_API_KEY is not set. Add it to backend/.env.")
    return Groq(api_key=api_key)


_REFERENCE_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|former|latter|"
    r"above|previous|earlier|same|also|another|more|else)\b",
    re.I,
)


def _needs_rewrite(question: str) -> bool:
    """Skip the extra LLM call when the question is clearly self-contained."""
    return len(question.split()) <= 8 or bool(_REFERENCE_RE.search(question))


def rewrite_question(question: str, history: Optional[List[Dict]]) -> str:
    """Turn a follow-up into a standalone search query using recent chat turns."""
    if not history or not _needs_rewrite(question):
        return question
    convo = "\n".join(
        f"{h['role']}: {h['content'][:500]}" for h in history[-MEMORY_TURNS * 2:]
    )
    resp = _groq_client().chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=100,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the user's latest question as a standalone search query, "
                    "resolving pronouns and references using the conversation. "
                    "Return only the rewritten query."
                ),
            },
            {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest question: {question}"},
        ],
    )
    return (resp.choices[0].message.content or "").strip() or question


def _expand_neighbors(chunks: List[Dict], window: int) -> List[Dict]:
    """Add adjacent chunks (same document) around each hit; return in reading order."""
    if window <= 0:
        return chunks
    have = {c["id"]: c for c in chunks}
    wanted = set()
    for c in chunks:
        doc, idx = c["meta"]["doc_id"], c["meta"]["chunk_index"]
        wanted.update(f"{doc}::{j}" for j in range(max(0, idx - window), idx + window + 1))
    missing = [i for i in wanted if i not in have]
    if missing:
        got = get_collection().get(ids=missing, include=["documents", "metadatas"])
        for i, d, m in zip(got["ids"], got["documents"], got["metadatas"]):
            have[i] = {"id": i, "text": d, "meta": m, "score": None}
    return sorted(have.values(), key=lambda c: (c["meta"]["doc_id"], c["meta"]["chunk_index"]))

MAX_BALANCED_DOCS = 6


def _per_doc_candidates(query: str, p: RetrievalParams, doc_id: str) -> List[Dict]:
    """Best candidates from a single document (falls back to vector search)."""
    sub = replace(p, doc_ids=[doc_id])
    vec = _vector_search(query, sub) if p.mode in ("hybrid", "vector") else []
    kw = _bm25_search(query, sub) if p.mode in ("hybrid", "bm25") else []
    fused = _rrf_fuse([(p.vector_weight, vec), (p.bm25_weight, kw)])
    return fused or _rrf_fuse([(1.0, _vector_search(query, sub))])


def _select_balanced(cands: List[Dict], top_k: int, doc_ids: List[str]) -> List[Dict]:
    """Take the best chunks from each document first, then fill by overall score."""
    per_doc = max(3, math.ceil(top_k / len(doc_ids)))
    chosen: List[Dict] = []
    seen = set()
    for d in doc_ids:
        for c in [c for c in cands if c["meta"]["doc_id"] == d][:per_doc]:
            chosen.append(c)
            seen.add(c["id"])
    for c in cands:
        if len(chosen) >= top_k:
            break
        if c["id"] not in seen:
            chosen.append(c)
            seen.add(c["id"])
    return sorted(chosen, key=lambda c: c.get("score") or 0, reverse=True)

def retrieve(question: str, p: RetrievalParams, history: Optional[List[Dict]] = None) -> Dict:
    """Full pipeline: rewrite -> vector/BM25 -> fusion -> rerank -> filter -> expand."""
    search_q = rewrite_question(question, history)
    balanced = bool(p.balance_docs and p.doc_ids and 2 <= len(p.doc_ids) <= MAX_BALANCED_DOCS)

    vec = _vector_search(search_q, p) if p.mode in ("hybrid", "vector") else []
    kw = _bm25_search(search_q, p) if p.mode in ("hybrid", "bm25") else []
    cands = _rrf_fuse([(p.vector_weight, vec), (p.bm25_weight, kw)])

    if balanced:  # make sure every selected document contributes candidates
        pool = {c["id"]: c for c in cands}
        for d in p.doc_ids:
            for c in _per_doc_candidates(search_q, p, d)[:6]:
                pool.setdefault(c["id"], c)
        cands = sorted(pool.values(), key=lambda c: c["score"], reverse=True)

    if p.rerank:
        cands = _rerank(search_q, cands)
        if not balanced:
            cands = [c for c in cands if c["score"] >= p.min_score]

    top = _select_balanced(cands, p.top_k, p.doc_ids) if balanced else cands[: p.top_k]
    return {
        "search_query": search_q,
        "top": top,
        "context": _expand_neighbors(top, p.neighbor_window),
    }
    

# ---------------------------------------------------------------------------
# Insufficient-context detection
# ---------------------------------------------------------------------------
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "what", "which", "who", "whom",
    "how", "why", "when", "where", "does", "did", "has", "have", "had", "can",
    "this", "that", "these", "those", "with", "from", "about", "into", "than",
    "then", "there", "their", "them", "you", "your", "its", "not", "any", "all",
}


def assess_context(question: str, top: List[Dict], reranked: bool) -> Dict:
    """Heuristic check of whether retrieved chunks can support an answer."""
    if not top:
        return {"sufficient": False, "confidence": 0.0}
    if reranked:
        best = max(c["score"] for c in top)
        return {"sufficient": best >= INSUFFICIENT_THRESHOLD, "confidence": round(best, 4)}
    q_terms = {t for t in _tokenize(question) if len(t) > 2 and t not in _STOPWORDS}
    ctx_terms = set(_tokenize(" ".join(c["text"] for c in top)))
    overlap = len(q_terms & ctx_terms) / len(q_terms) if q_terms else 1.0
    return {"sufficient": overlap >= MIN_QUERY_OVERLAP, "confidence": round(overlap, 4)}


# ---------------------------------------------------------------------------
# RAG query
# ---------------------------------------------------------------------------
def _label(m: Dict) -> str:
    """Context header for one chunk: source, page, and table marker."""
    parts = [f"Source: {m['source']}"]
    if m.get("page") is not None:
        parts.append(f"page {m['page']}")
    parts.append(f"chunk {m['chunk_index']}")
    if m.get("content_type") == "table":
        parts.append("table")
    return "[" + " | ".join(parts) + "]"


def _citations(top: List[Dict]) -> List[Dict]:
    """[{source, pages}] for the retrieved chunks, in retrieval order."""
    cites: Dict[str, set] = {}
    for c in top:
        pages = cites.setdefault(c["meta"]["source"], set())
        if c["meta"].get("page") is not None:
            pages.add(c["meta"]["page"])
    return [{"source": s, "pages": sorted(p)} for s, p in cites.items()]


SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's question using ONLY "
    "the provided context excerpts. Each excerpt is labeled with its source file and, "
    "when known, its page number; excerpts marked 'table' are markdown tables. "
    "Excerpts may come from several different documents; when the task compares or "
    "evaluates documents against each other (for example a CV against a job description), "
    "use the excerpts from all of them and name which document each point comes from. "
    "Earlier conversation turns are provided only to resolve references like 'it' or "
    "'that section'; never treat them as a source of facts. "
    "If the context does not contain the answer, say you could not find it in the "
    "uploaded documents.\n\n"
    "FORMAT: Write clean, scannable Markdown. Start with a one-sentence direct answer or "
    "verdict. Then use short sections with '## ' headings (for example Matched, Partial, "
    "Missing) and bullet lists with **bold** key terms. Use a table only for a compact "
    "side-by-side comparison: at most 3 columns, short cell text, no long quotes. "
    "Cite sources as (file.pdf, p. 3) only when a page number is given; never mention "
    "chunk numbers. End comparisons with a short '## Conclusion'. Be concise."
)

NOT_FOUND = "I could not find relevant information in the uploaded documents."


def query_documents(
    question: str,
    params: Optional[RetrievalParams] = None,
    history: Optional[List[Dict]] = None,
) -> Dict:
    """Retrieve relevant chunks and ask Groq. Returns answer, sources, citations, details."""
    p = params or RetrievalParams()
    if p.doc_ids is not None and not p.doc_ids:  # user has no accessible documents
        return {"answer": NOT_FOUND, "sources": [], "citations": [], "retrieved": [],
                "search_query": question, "context_sufficient": False,
                "confidence": 0.0, "context": ""}
    client = _groq_client()

    if get_collection().count() == 0:
        return {"answer": "No documents indexed yet. Upload a file first.",
                "sources": [], "citations": [], "retrieved": [], "search_query": question,
                "context_sufficient": False, "confidence": 0.0, "context": ""}

    r = retrieve(question, p, history)
    assessment = assess_context(r["search_query"], r["top"], p.rerank)
    if p.balance_docs and r["top"]:  # user chose these documents explicitly
        assessment = {"sufficient": True, "confidence": assessment["confidence"]}

    retrieved = [
        {
            "source": c["meta"]["source"],
            "chunk_index": c["meta"]["chunk_index"],
            "page": c["meta"].get("page"),
            "content_type": c["meta"].get("content_type"),
            "score": round(c["score"], 4) if c.get("score") is not None else None,
            "text": c["text"],
        }
        for c in r["top"]
    ]
    base = {
        "retrieved": retrieved,
        "search_query": r["search_query"],
        "context_sufficient": assessment["sufficient"],
        "confidence": assessment["confidence"],
        "citations": _citations(r["top"]),
        "context": "",
    }

    if not r["top"] or (REFUSE_ON_INSUFFICIENT and not assessment["sufficient"]):
        return {**base, "answer": NOT_FOUND, "sources": [], "citations": []}

    context = "\n\n".join(f"{_label(c['meta'])}\n{c['text']}" for c in r["context"])
    sources = list(dict.fromkeys(c["meta"]["source"] for c in r["top"]))

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in (history or [])[-MEMORY_TURNS * 2:]:
        messages.append({"role": h["role"], "content": h["content"][:1000]})
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})

    completion = client.chat.completions.create(
        model=GROQ_MODEL, temperature=0.2, messages=messages
    )
    return {
        **base,
        "answer": completion.choices[0].message.content.strip(),
        "sources": sources,
        "context": context,
    }


# ---------------------------------------------------------------------------
# LLM key-information extraction (on demand, one call per document)
# ---------------------------------------------------------------------------
EXTRACT_PROMPT = (
    "Extract structured information from the document text. Return ONLY JSON with keys: "
    '"document_type" (e.g. invoice, resume, contract, report, letter), "title" (string or null), '
    '"summary" (max 2 sentences), "people" (list of names), "organizations" (list), '
    '"dates" (list), "amounts" (list of strings with currency), '
    '"key_facts" (list of up to 8 short strings). '
    "Use only information present in the text; use null or [] when absent."
)


def extract_structured_info(doc_id: str) -> Dict:
    data = get_collection().get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    pairs = sorted(zip(data["metadatas"], data["documents"]), key=lambda x: x[0]["chunk_index"])
    text = "\n\n".join(d for _, d in pairs)[:EXTRACT_MAX_CHARS]
    if not text.strip():
        raise ValueError("Document not found in the index.")
    resp = _groq_client().chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=700,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return {}
    
# ---------------------------------------------------------------------------
# Quick manual test:  python rag_engine.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = b"Project Atlas launched in March 2024. Its lead engineer is Priya Nair. " * 20
    print(process_and_index("test_atlas.txt", sample))
    print(list_documents())
    print(query_documents("Who is the lead engineer of Project Atlas?"))
    print("Deleted chunks:", delete_document("test_atlas.txt"))
