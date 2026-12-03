"""
main.py
FastAPI server exposing the RAG engine.
Run:  uvicorn main:app --reload --port 8000
"""

import os
from contextlib import asynccontextmanager
from typing import List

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
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=rag_engine.TOP_K, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    sources: List[str]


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


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Answer a question using RAG over the indexed documents."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return rag_engine.query_documents(question, top_k=req.top_k)
    except RuntimeError as e:  # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:  # Groq/network/rate-limit errors
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")
