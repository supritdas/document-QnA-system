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

    params = rag_engine.RetrievalParams(**req.model_dump(exclude={"question", "history"}))
    history = [t.model_dump() for t in req.history] if req.history else None
    try:
        return rag_engine.query_documents(question, params, history)
    except RuntimeError as e:  # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:  # Groq/network/rate-limit errors
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")
