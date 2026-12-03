"""
rag_engine.py
Core RAG utilities: text extraction, chunking, embeddings, vector store, LLM query.
"""

import io
import os
from typing import Dict, List

import chromadb
from chromadb.config import Settings
from docx import Document
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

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

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from all pages of a PDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract paragraph text (and table cell text) from a DOCX file."""
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                parts.append(row_text)
    return "\n".join(parts)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decode a plain-text file, trying UTF-8 first, then Latin-1."""
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore")


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Dispatch to the correct extractor based on file extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    extractors = {
        ".pdf": extract_text_from_pdf,
        ".docx": extract_text_from_docx,
        ".txt": extract_text_from_txt,
    }
    text = extractors[ext](file_bytes).strip()
    if not text:
        raise ValueError(f"No extractable text found in '{filename}'.")
    return text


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
def process_and_index(filename: str, file_bytes: bytes) -> Dict:
    """Extract -> chunk -> embed -> store. Re-uploading a filename replaces it."""
    text = extract_text(filename, file_bytes)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError(f"'{filename}' produced no chunks.")

    collection = get_collection()
    collection.delete(where={"source": filename})  # replace any old version

    embeddings = embed_texts(chunks)
    ids = [f"{filename}::{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]

    # Add in batches to stay under Chroma's max batch size
    batch = 500
    for start in range(0, len(chunks), batch):
        end = start + batch
        collection.add(
            ids=ids[start:end],
            documents=chunks[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
    return {"filename": filename, "chunks": len(chunks)}


def list_documents() -> List[Dict]:
    """Return [{'filename': str, 'chunks': int}, ...] sorted by filename."""
    data = get_collection().get(include=["metadatas"])
    counts: Dict[str, int] = {}
    for meta in data["metadatas"] or []:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    return [{"filename": n, "chunks": c} for n, c in sorted(counts.items())]


def delete_document(filename: str) -> int:
    """Delete all chunks for a filename. Returns number of chunks removed."""
    collection = get_collection()
    existing = collection.get(where={"source": filename}, include=[])
    n = len(existing["ids"])
    if n:
        collection.delete(where={"source": filename})
    return n


# ---------------------------------------------------------------------------
# RAG query
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's question using ONLY "
    "the provided context excerpts. Each excerpt is labeled with its source file. "
    "If the context does not contain the answer, say you could not find it in the "
    "uploaded documents. Be concise, and mention source filenames when relevant."
)


def query_documents(question: str, top_k: int = TOP_K) -> Dict:
    """Retrieve relevant chunks and ask Groq. Returns {'answer', 'sources'}."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("GROQ_API_KEY is not set. Add it to backend/.env.")

    collection = get_collection()
    total = collection.count()
    if total == 0:
        return {"answer": "No documents indexed yet. Upload a file first.", "sources": []}

    results = collection.query(
        query_embeddings=embed_texts([question]),
        n_results=min(top_k, total),
        include=["documents", "metadatas"],
    )
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    # Build labeled context and a de-duplicated, order-preserving source list
    context = "\n\n".join(
        f"[Source: {m['source']}]\n{d}" for d, m in zip(docs, metas)
    )
    sources = list(dict.fromkeys(m["source"] for m in metas))

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return {"answer": completion.choices[0].message.content.strip(), "sources": sources}


# ---------------------------------------------------------------------------
# Quick manual test:  python rag_engine.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = b"Project Atlas launched in March 2024. Its lead engineer is Priya Nair. " * 20
    print(process_and_index("test_atlas.txt", sample))
    print(list_documents())
    print(query_documents("Who is the lead engineer of Project Atlas?"))
    print("Deleted chunks:", delete_document("test_atlas.txt"))
