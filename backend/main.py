"""
main.py
FastAPI server exposing the RAG engine.
Run:  uvicorn main:app --reload --port 8000
"""

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic import BaseModel, Field, model_validator

import evaluation
import rag_engine

import rag_engine

MAX_FILE_MB = 20


# ---------------------------------------------------------------------------
# App lifecycle: warm up the embedding model + vector store at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    rag_engine.get_embedder()
    rag_engine.get_collection()
    if rag_engine.RERANK_ENABLED:
        rag_engine.get_reranker()
    yield


app = FastAPI(title="Intelligent Document Q&A", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=rag_engine.TOP_K, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = rag_engine.RETRIEVAL_MODE
    rerank: bool = rag_engine.RERANK_ENABLED
    vector_candidates: int = Field(default=rag_engine.VECTOR_CANDIDATES, ge=1, le=100)
    bm25_candidates: int = Field(default=rag_engine.BM25_CANDIDATES, ge=1, le=100)
    vector_weight: float = Field(default=rag_engine.VECTOR_WEIGHT, ge=0, le=10)
    bm25_weight: float = Field(default=rag_engine.BM25_WEIGHT, ge=0, le=10)
    min_score: float = Field(default=rag_engine.MIN_SCORE, ge=0, le=1)
    neighbor_window: int = Field(default=rag_engine.NEIGHBOR_WINDOW, ge=0, le=3)
    sources: Optional[List[str]] = None
    file_types: Optional[List[str]] = None
    history: Optional[List[ChatTurn]] = None
    verify: bool = False


class RetrievedChunk(BaseModel):
    source: str
    chunk_index: int
    score: Optional[float] = None
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    retrieved: List[RetrievedChunk] = []
    search_query: Optional[str] = None
    context_sufficient: Optional[bool] = None
    confidence: Optional[float] = None
    verification: Optional[dict] = None


# ---------------------------------------------------------------------------
# Endpoints (plain `def` so FastAPI runs CPU-heavy work in a threadpool)
# ---------------------------------------------------------------------------
@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload(files: List[UploadFile] = File(...)):
    """Upload and index one or more files. Returns per-file results/errors."""
    indexed, errors = [], []

    for f in files:
        # Strip any path components for safety
        name = os.path.basename(f.filename or "")
        try:
            if not name:
                raise ValueError("Missing filename.")
            data = f.file.read()
            if len(data) > MAX_FILE_MB * 1024 * 1024:
                raise ValueError(f"File exceeds {MAX_FILE_MB} MB limit.")
            indexed.append(rag_engine.process_and_index(name, data))
        except ValueError as e:
            errors.append({"filename": name or "unknown", "error": str(e)})
        except Exception as e:  # corrupt PDFs, etc.
            errors.append({"filename": name or "unknown", "error": f"Processing failed: {e}"})

    if not indexed and errors:
        raise HTTPException(status_code=400, detail=errors)
    return {"indexed": indexed, "errors": errors}


@app.get("/documents")
def documents():
    """List indexed documents with chunk counts."""
    return {"documents": rag_engine.list_documents()}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    """Delete a document (all its chunks) by filename."""
    removed = rag_engine.delete_document(filename)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"'{filename}' not found.")
    return {"deleted": filename, "chunks_removed": removed}


@app.get("/retrieval-config")
def retrieval_config():
    """Default retrieval parameters (from .env)."""
    return asdict(rag_engine.RetrievalParams())


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Answer a question using the advanced RAG pipeline."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    params = rag_engine.RetrievalParams(
        **req.model_dump(exclude={"question", "history", "verify"})
    )
    history = [t.model_dump() for t in req.history] if req.history else None
    try:
        result = rag_engine.query_documents(question, params, history)
        if req.verify and result.get("context"):
            try:
                result["verification"] = evaluation.verify_answer(
                    question, result["answer"], result["context"]
                )
            except Exception:
                result["verification"] = None
        return result
    except RuntimeError as e:  # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:  # Groq/network/rate-limit errors
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")



# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
class EvalCase(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    expected_answer: str = Field(default="", max_length=2000)
    expected_sources: List[str] = []
    evidence_keywords: List[str] = []
    answerable: bool = True

    @model_validator(mode="after")
    def needs_ground_truth(self):
        if self.answerable and not (self.expected_sources or self.evidence_keywords):
            raise ValueError("Answerable cases need expected_sources or evidence_keywords.")
        return self


class GenerateRequest(BaseModel):
    filename: str
    n: int = Field(default=5, ge=1, le=10)


class EvalRunRequest(BaseModel):
    use_judge: bool = True
    case_ids: Optional[List[str]] = None
    delay: float = Field(default=2.0, ge=0, le=30)
    top_k: int = Field(default=rag_engine.TOP_K, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = rag_engine.RETRIEVAL_MODE
    rerank: bool = rag_engine.RERANK_ENABLED
    neighbor_window: int = Field(default=rag_engine.NEIGHBOR_WINDOW, ge=0, le=3)
    min_score: float = Field(default=rag_engine.MIN_SCORE, ge=0, le=1)


@app.get("/eval/dataset")
def eval_dataset():
    return {"cases": evaluation.load_dataset()}


@app.post("/eval/dataset")
def eval_add(case: EvalCase):
    return evaluation.add_case(case.model_dump())


@app.delete("/eval/dataset/{case_id}")
def eval_delete(case_id: str):
    if not evaluation.delete_case(case_id):
        raise HTTPException(status_code=404, detail="Test case not found.")
    return {"deleted": case_id}


@app.post("/eval/dataset/generate")
def eval_generate(req: GenerateRequest):
    try:
        added = evaluation.generate_cases(req.filename, req.n)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Generation failed: {e}")
    return {"added": len(added), "cases": added}


@app.post("/eval/run")
def eval_run(req: EvalRunRequest):
    params = rag_engine.RetrievalParams(
        **req.model_dump(exclude={"use_judge", "case_ids", "delay"})
    )
    try:
        return evaluation.run_evaluation(params, req.use_judge, req.case_ids, req.delay)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/eval/runs")
def eval_runs():
    return {"runs": evaluation.list_runs()}


@app.get("/eval/runs/{run_id}")
def eval_run_detail(run_id: str):
    run = evaluation.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run