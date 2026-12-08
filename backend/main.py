"""
main.py
FastAPI server exposing the RAG engine.
Run:  uvicorn main:app --reload --port 8000
"""

import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

import access
import auth
import evaluation
import memory
import rag_engine

MAX_FILE_MB = 20


# ---------------------------------------------------------------------------
# App lifecycle: warm up the embedding model + vector store at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    auth.init_db()
    access.init_db()
    memory.init_db()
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
    doc_ids: Optional[List[str]] = None
    file_types: Optional[List[str]] = None
    history: Optional[List[ChatTurn]] = None
    verify: bool = False


class Citation(BaseModel):
    source: str
    pages: List[int] = []


class RetrievedChunk(BaseModel):
    source: str
    chunk_index: int
    page: Optional[int] = None
    content_type: Optional[str] = None
    score: Optional[float] = None
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    citations: List[Citation] = []
    retrieved: List[RetrievedChunk] = []
    search_query: Optional[str] = None
    context_sufficient: Optional[bool] = None
    confidence: Optional[float] = None
    verification: Optional[dict] = None
    
    

# ---------------------------------------------------------------------------
# User Dependency
# ---------------------------------------------------------------------------
def current_user(user: dict = Depends(auth.current_user)) -> str:
    """User id for the per-user memory endpoints (JWT-authenticated)."""
    return user["id"]




# ---------------------------------------------------------------------------
# Endpoints (plain `def` so FastAPI runs CPU-heavy work in a threadpool)
# ---------------------------------------------------------------------------
@app.get("/")
def health():
    return {"status": "ok"}


def _require_access(user: dict, doc_id: str, levels: tuple) -> str:
    level = access.access_level(user, doc_id)
    if level is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if level not in levels:
        raise HTTPException(status_code=403, detail="You do not have permission to do that.")
    return level


@app.post("/upload")
def upload(files: List[UploadFile] = File(...), user: dict = Depends(auth.current_user)):
    """Upload and index files (PDF, DOCX, TXT, images). Scanned content is OCR'd."""
    indexed, errors = [], []

    for f in files:
        name = os.path.basename(f.filename or "")
        try:
            if not name:
                raise ValueError("Missing filename.")
            data = f.file.read()
            if len(data) > MAX_FILE_MB * 1024 * 1024:
                raise ValueError(f"File exceeds {MAX_FILE_MB} MB limit.")
            existing = access.find_owned(user["id"], name)
            doc_id = existing["id"] if existing else uuid.uuid4().hex
            info = rag_engine.process_and_index(name, data, doc_id, user["id"])
            meta = info["metadata"]
            access.upsert_document(
                doc_id, user["id"], name, info["chunks"], info["file_type"], meta
            )
            indexed.append({
                "id": doc_id, "filename": name, "chunks": info["chunks"],
                "pages": meta.get("page_count"), "ocr_pages": meta.get("ocr_pages", 0),
                "tables": meta.get("table_count", 0), "warnings": meta.get("warnings", []),
            })
        except ValueError as e:
            errors.append({"filename": name or "unknown", "error": str(e)})
        except Exception as e:  # corrupt files, missing Tesseract, etc.
            errors.append({"filename": name or "unknown", "error": f"Processing failed: {e}"})

    if not indexed and errors:
        raise HTTPException(status_code=400, detail=errors)
    return {"indexed": indexed, "errors": errors}


@app.get("/documents")
def documents(scope: Literal["mine", "all"] = "mine", user: dict = Depends(auth.current_user)):
    """Documents you own or that were shared with you. Admins may pass scope=all."""
    if scope == "all" and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return {"documents": access.list_documents(user, include_all=(scope == "all"))}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, user: dict = Depends(auth.current_user)):
    _require_access(user, doc_id, ("owner", "admin", "write"))
    removed = rag_engine.delete_document(doc_id)
    access.delete_document_record(doc_id)
    memory.remove_document_references(doc_id)
    return {"deleted": doc_id, "chunks_removed": removed}


@app.get("/retrieval-config")
def retrieval_config(_: dict = Depends(auth.current_user)):
    """Default retrieval parameters (from .env)."""
    return asdict(rag_engine.RetrievalParams())


def _answer(user_id: str, question: str, req: AskRequest, history: Optional[List[dict]],
            scope: Optional[List[str]] = None) -> dict:
    """Retrieval is always limited to documents this user may read; collection and
    request selections can only narrow that set."""
    allowed = set(access.readable_doc_ids(user_id))
    if scope is not None:
        allowed &= set(scope)
    if req.doc_ids:
        allowed &= set(req.doc_ids)

    if not allowed:
        return {"answer": rag_engine.NOT_FOUND, "sources": [], "retrieved": [],
                "search_query": question, "context_sufficient": False, "confidence": 0.0}

    # Balance retrieval across documents when the user picked several or uses a collection
    balance = (bool(req.doc_ids) or scope is not None) and len(allowed) >= 2
    params = rag_engine.RetrievalParams(
        **req.model_dump(exclude={"question", "history", "verify", "doc_ids"}),
        doc_ids=sorted(allowed),
        balance_docs=balance,
    )
    result = rag_engine.query_documents(question, params, history)
    if req.verify and result.get("context"):
        try:
            result["verification"] = evaluation.verify_answer(
                question, result["answer"], result["context"]
            )
        except Exception:
            result["verification"] = None
    return result


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, user: str = Depends(current_user)):
    """Stateless Q&A (history supplied by the caller)."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    history = [t.model_dump() for t in req.history] if req.history else None
    try:
        return _answer(user, question, req, history)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")
# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
eval_router = APIRouter(prefix="/eval", dependencies=[Depends(auth.require_admin)])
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
    doc_id: str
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


@eval_router.get("/dataset")
def eval_dataset():
    return {"cases": evaluation.load_dataset()}


@eval_router.post("/dataset")
def eval_add(case: EvalCase):
    return evaluation.add_case(case.model_dump())


@eval_router.delete("/dataset/{case_id}")
def eval_delete(case_id: str):
    if not evaluation.delete_case(case_id):
        raise HTTPException(status_code=404, detail="Test case not found.")
    return {"deleted": case_id}


@eval_router.post("/dataset/generate")
def eval_generate(req: GenerateRequest):
    doc = access.get_document(req.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        added = evaluation.generate_cases(doc["id"], doc["filename"], req.n)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Generation failed: {e}")
    return {"added": len(added), "cases": added}


@eval_router.post("/run")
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


@eval_router.get("/runs")
def eval_runs():
    return {"runs": evaluation.list_runs()}


@eval_router.get("/runs/{run_id}")
def eval_run_detail(run_id: str):
    run = evaluation.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


# ---------------------------------------------------------------------------
# Collections & conversations (scoped per user)
# ---------------------------------------------------------------------------
class CollectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    filenames: List[str] = []


class CollectionDocs(BaseModel):
    filenames: List[str]


class ConversationCreate(BaseModel):
    collection_id: Optional[str] = None
    title: str = Field(default="New chat", max_length=100)


class CollectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    doc_ids: List[str] = []


class CollectionDocs(BaseModel):
    doc_ids: List[str]

def _check_docs(user_id: str, doc_ids: List[str]) -> None:
    readable = set(access.readable_doc_ids(user_id))
    bad = [d for d in doc_ids if d not in readable]
    if bad:
        raise HTTPException(status_code=400, detail=f"Unknown or inaccessible documents: {bad}")
    
@app.post("/collections")
def collection_create(body: CollectionCreate, user: str = Depends(current_user)):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name cannot be empty.")
    _check_docs(user, body.doc_ids)
    try:
        return memory.create_collection(user, name, body.doc_ids)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.get("/collections")
def collection_list(user: str = Depends(current_user)):
    return {"collections": memory.list_collections(user)}


@app.put("/collections/{collection_id}/documents")
def collection_set_docs(collection_id: str, body: CollectionDocs,
                        user: str = Depends(current_user)):
    _check_docs(user, body.doc_ids)
    col = memory.set_collection_documents(user, collection_id, body.doc_ids)
    if not col:
        raise HTTPException(status_code=404, detail="Collection not found.")
    return col


@app.delete("/collections/{collection_id}")
def collection_delete(collection_id: str, user: str = Depends(current_user)):
    if not memory.delete_collection(user, collection_id):
        raise HTTPException(status_code=404, detail="Collection not found.")
    return {"deleted": collection_id}


@app.post("/conversations")
def conversation_create(body: ConversationCreate, user: str = Depends(current_user)):
    try:
        return memory.create_conversation(user, body.collection_id, body.title)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/conversations")
def conversation_list(collection_id: Optional[str] = None, user: str = Depends(current_user)):
    """collection_id: omit for all, 'none' for no collection, or a collection id."""
    return {"conversations": memory.list_conversations(user, collection_id)}


@app.get("/conversations/{conv_id}")
def conversation_get(conv_id: str, user: str = Depends(current_user)):
    conv = memory.get_conversation(user, conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@app.delete("/conversations/{conv_id}")
def conversation_delete(conv_id: str, user: str = Depends(current_user)):
    if not memory.delete_conversation(user, conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": conv_id}


@app.post("/conversations/{conv_id}/ask", response_model=AskResponse)
def conversation_ask(conv_id: str, req: AskRequest, user: str = Depends(current_user)):
    """Ask within a conversation: history is loaded from, and saved to, the database."""
    conv = memory.get_conversation(user, conv_id, with_messages=False)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    scope = None
    if conv["collection_id"]:
        col = memory.get_collection(user, conv["collection_id"])
        scope = col["documents"] if col else []

    history = memory.recent_history(conv_id, rag_engine.MEMORY_TURNS)
    try:
        result = _answer(user, question, req, history, scope)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")

    memory.add_message(user, conv_id, "user", question)
    memory.add_message(
        user, conv_id, "assistant", result["answer"],
         {k: result.get(k) for k in
         ("sources", "citations", "confidence", "context_sufficient", "verification")},
    )
    if conv["title"] == "New chat":
        memory.set_title(conv_id, question[:60])
    return result



# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
class Credentials(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=72)


def _token_response(user: dict) -> dict:
    return {"access_token": auth.create_token(user), "token_type": "bearer", "user": user}


@app.post("/auth/register")
def register(body: Credentials):
    if not auth.ALLOW_REGISTRATION:
        raise HTTPException(status_code=403, detail="Registration is disabled.")
    try:
        user = auth.create_user(body.username, body.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _token_response(user)


@app.post("/auth/login")
def login(body: Credentials):
    user = auth.authenticate(body.username, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect username or password.")
    return _token_response(user)


@app.get("/auth/me")
def me(user: dict = Depends(auth.current_user)):
    return user


# ---------------------------------------------------------------------------
# Document-level permissions
# ---------------------------------------------------------------------------
class ShareRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    permission: Literal["read", "write"] = "read"


@app.get("/documents/{doc_id}/permissions")
def doc_permissions(doc_id: str, user: dict = Depends(auth.current_user)):
    _require_access(user, doc_id, ("owner", "admin"))
    doc = access.get_document(doc_id)
    return {"owner": doc["owner"], "permissions": access.list_permissions(doc_id)}


@app.put("/documents/{doc_id}/permissions")
def doc_share(doc_id: str, body: ShareRequest, user: dict = Depends(auth.current_user)):
    _require_access(user, doc_id, ("owner", "admin"))
    target = auth.get_user_by_username(body.username)
    if not target or not target["is_active"]:
        raise HTTPException(status_code=404, detail="User not found.")
    if target["id"] == access.get_document(doc_id)["owner_id"]:
        raise HTTPException(status_code=400, detail="The owner already has full access.")
    access.grant(doc_id, target["id"], body.permission)
    return {"permissions": access.list_permissions(doc_id)}


@app.delete("/documents/{doc_id}/permissions/{username}")
def doc_revoke(doc_id: str, username: str, user: dict = Depends(auth.current_user)):
    _require_access(user, doc_id, ("owner", "admin"))
    target = auth.get_user_by_username(username)
    if not target or not access.revoke(doc_id, target["id"]):
        raise HTTPException(status_code=404, detail="Permission not found.")
    return {"permissions": access.list_permissions(doc_id)}

@app.get("/documents/{doc_id}/info")
def doc_info(doc_id: str, user: dict = Depends(auth.current_user)):
    _require_access(user, doc_id, ("owner", "admin", "write", "read"))
    doc = access.get_document(doc_id)
    return {
        "id": doc_id,
        "filename": doc["filename"],
        "chunks": doc["chunks"],
        "metadata": access.get_metadata(doc_id),
    }


@app.post("/documents/{doc_id}/extract")
def doc_extract(doc_id: str, user: dict = Depends(auth.current_user)):
    """LLM key-information extraction (one Groq call); cached in document metadata."""
    _require_access(user, doc_id, ("owner", "admin", "write", "read"))
    try:
        extracted = rag_engine.extract_structured_info(doc_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")
    meta = access.get_metadata(doc_id)
    meta["extracted"] = extracted
    access.set_metadata(doc_id, meta)
    return {"extracted": extracted}


# ---------------------------------------------------------------------------
# Admin: user management
# ---------------------------------------------------------------------------
class UserUpdate(BaseModel):
    role: Optional[Literal["admin", "user"]] = None
    is_active: Optional[bool] = None


class AdminCreateUser(Credentials):
    role: Literal["admin", "user"] = "user"


@app.get("/admin/users")
def admin_users(_: dict = Depends(auth.require_admin)):
    return {"users": auth.list_users()}


@app.post("/admin/users")
def admin_create_user(body: AdminCreateUser, _: dict = Depends(auth.require_admin)):
    try:
        return auth.create_user(body.username, body.password, body.role)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.put("/admin/users/{user_id}")
def admin_update_user(user_id: str, body: UserUpdate, admin: dict = Depends(auth.require_admin)):
    if user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="You cannot change your own role or status.")
    updated = auth.update_user(user_id, body.role, body.is_active)
    if not updated:
        raise HTTPException(status_code=404, detail="User not found.")
    return updated

app.include_router(eval_router)