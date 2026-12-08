# Intelligent Document Q&A System

A full-stack Retrieval-Augmented Generation (RAG) application. Users register, upload PDFs, Word files, text files and scanned images, then ask natural-language questions and get streamed, cited answers grounded only in their own documents.

**Stack:** FastAPI · sentence-transformers (`all-MiniLM-L6-v2`, local CPU) · ChromaDB · BM25 · cross-encoder reranker · Groq (`llama-3.3-70b-versatile`) · Tesseract OCR · SQLite · Redis + RQ · React (Vite) · Docker Compose

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Prerequisites](#prerequisites)
5. [Quick Start (Local, No Docker)](#quick-start-local-no-docker)
6. [Quick Start (Docker)](#quick-start-docker)
7. [Using the App](#using-the-app)
8. [Configuration Reference](#configuration-reference)
9. [How It Works](#how-it-works)
10. [Roles and Permissions](#roles-and-permissions)
11. [API Reference](#api-reference)
12. [Evaluation and Hallucination Detection](#evaluation-and-hallucination-detection)
13. [Security](#security)
14. [Monitoring and Logging](#monitoring-and-logging)
15. [Data Storage and Backups](#data-storage-and-backups)
16. [Troubleshooting](#troubleshooting)
17. [Free-Tier Tips](#free-tier-tips)
18. [Limitations](#limitations)
19. [Packaging](#packaging)

---

## Features

**Document processing**
- Upload multiple files at once: `.pdf`, `.docx`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp`
- OCR for scanned PDFs and images with Tesseract (automatic for pages without text)
- Table extraction from PDFs and DOCX, indexed as separate markdown-table chunks
- Page numbers and document metadata (title, author, creation date, page count, OCR pages) preserved
- Regex entity extraction (emails, phones, links, dates, amounts) and optional AI key-information extraction
- Recursive, overlapping chunking, applied page by page
- Asynchronous ingestion with live status (queued, processing, done, error)

**Advanced RAG**
- Hybrid search: BM25 keyword search plus vector search, merged with weighted Reciprocal Rank Fusion
- Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`)
- Metadata filtering by document and file type
- Configurable retrieval parameters (mode, top-k, candidates, weights, minimum score, neighbor chunks), changeable per request from the UI
- Context-aware retrieval: follow-up questions are rewritten into standalone queries, and neighboring chunks are added around each hit
- Balanced retrieval across several selected documents (for example a CV against a job description)

**Conversations**
- Persistent chat history per user, with follow-up questions and reference resolution ("what about its deadline?")
- Document collections: named groups of documents, each with its own separate conversations
- Streaming answers (Server-Sent Events) rendered as Markdown (tables, lists, headings)
- Source badges with page numbers on every answer

**Multi-user security**
- JWT authentication with registration and login
- Each user sees only their own documents, plus documents explicitly shared with them
- Roles: Admin and User
- Document-level permissions: read, write (read and delete), owner
- Admin panel for managing users

**Evaluation**
- Test dataset with expected answers (manual or auto-generated from a document)
- Retrieval precision, recall, MRR and hit rate
- LLM-judged faithfulness, answer relevance and correctness
- Insufficient-context detection and hallucination flags on live answers
- Optional RAGAS evaluation script

**Production engineering**
- Docker and Docker Compose (frontend, backend, worker, Redis, Chroma server, optional Prometheus)
- Redis for the job queue, answer cache and shared rate limits (optional, with in-process fallbacks)
- Per-user and per-IP rate limiting, login lockout, security headers, strict CORS
- Structured JSON logging with request IDs, Prometheus metrics, health and readiness endpoints

---

## Architecture

```
Browser (React)
   │
   ▼
nginx (Docker) / Vite dev server ──► FastAPI backend ──► Groq API (LLM)
                                        │   │
                       ┌────────────────┘   └───────────────┐
                       ▼                                    ▼
                SQLite (chat.db)                     ChromaDB (vectors)
        users, documents, permissions,                       ▲
        collections, conversations, jobs                     │
                       ▲                                     │
                       │            Redis ◄── queue ──► RQ worker
                       └────────────────────────────── (OCR, chunking, embeddings)
```

- The **backend** serves the API, runs retrieval, and calls Groq.
- The **worker** performs ingestion (OCR, chunking, embedding) in the background, so uploads return immediately.
- **Redis** is optional. Without it, ingestion runs in a background thread, rate limits are held in memory, and the answer cache is off.
- **ChromaDB** runs in-process locally, or as its own server in Docker (so the API and worker can share it).

---

## Project Structure

```
doc-qa-system/
├── backend/
│   ├── main.py                 # FastAPI app: all endpoints, streaming, middleware wiring
│   ├── rag_engine.py           # chunking, embeddings, ChromaDB, hybrid search, reranking, Groq
│   ├── ingest.py               # PDF/DOCX/TXT/image parsing, OCR, tables, entities
│   ├── auth.py                 # users, bcrypt passwords, JWT, auth dependencies
│   ├── access.py               # document registry and document-level permissions
│   ├── memory.py               # collections, conversations, messages
│   ├── evaluation.py           # test dataset, metrics, LLM judge, hallucination check
│   ├── ragas_eval.py           # optional RAGAS evaluation
│   ├── db.py                   # shared SQLite helper (WAL mode)
│   ├── jobs.py                 # asynchronous ingestion jobs
│   ├── worker.py               # RQ worker entry point
│   ├── cache.py                # Redis connection, answer cache, index version
│   ├── ratelimit.py            # rate limiting and login lockout
│   ├── metrics.py              # Prometheus metrics
│   ├── logging_config.py       # text/JSON logging, request ids
│   ├── observability.py        # request middleware: logs, metrics, security headers
│   ├── requirements.txt
│   ├── requirements-eval.txt   # optional: RAGAS
│   ├── .env.example
│   ├── Dockerfile
│   └── .dockerignore
├── frontend/
│   ├── src/
│   │   ├── main.jsx
│   │   ├── App.jsx             # session handling
│   │   ├── Workspace.jsx       # main UI: sidebar, chat, settings
│   │   ├── AuthScreen.jsx      # login / register
│   │   ├── ShareDialog.jsx     # document sharing
│   │   ├── AdminPanel.jsx      # user management
│   │   ├── DocInfoDialog.jsx   # document metadata and AI extraction
│   │   ├── Markdown.jsx        # Markdown renderer for answers
│   │   ├── api.js              # fetch helper, JWT handling, SSE client
│   │   └── App.css
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   ├── nginx.conf
│   ├── Dockerfile
│   └── .dockerignore
├── monitoring/
│   └── prometheus.yml
├── docker-compose.yml
├── generate_zip.py
├── .gitignore
└── README.md
```

---

## Prerequisites

| Requirement | Needed for | Notes |
|---|---|---|
| Python 3.10+ | Local backend | 3.12 or 3.13 recommended (the Docker image uses 3.12) |
| Node.js 18+ | Local frontend | |
| Groq API key | Answers | Free at https://console.groq.com/keys |
| Tesseract OCR | Scanned PDFs and images | Optional for text-only documents |
| Docker + Docker Compose | Docker deployment | Optional |

**Installing Tesseract**

- **Windows:** `winget install UB-Mannheim.TesseractOCR`, or download the installer from https://github.com/UB-Mannheim/tesseract/wiki. Keep the default path `C:\Program Files\Tesseract-OCR`. Tick extra languages in the installer if needed.
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`
- **Docker:** already included in the backend image.

---

## Quick Start (Local, No Docker)

### 1. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
```

Edit `backend/.env` and set **at least**:

```env
GROQ_API_KEY=your_real_groq_key
JWT_SECRET=<64 random characters>
ADMIN_USERNAME=admin
ADMIN_PASSWORD=<8+ characters, not starting with "change_me">
```

Generate a secret with:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

On Windows, if Tesseract is not on your PATH, also add:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Start the server:

```bash
uvicorn main:app --reload --port 8000
```

The first start downloads the embedding model (about 90 MB) and the reranker (about 90 MB), so it takes a minute. Interactive API docs are at http://localhost:8000/docs.

The admin account is created automatically on first start if no user with `ADMIN_USERNAME` exists.

> Changes to `.env` are not picked up by `--reload`. Stop and restart uvicorn after editing it.

### 2. Frontend (new terminal)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and register an account (or log in as the admin).

If the backend is not at `http://localhost:8000`, create `frontend/.env` containing `VITE_API_URL=http://your-host:8000`.

### Local mode behavior

With `REDIS_URL` and `CHROMA_HOST` empty (the default):
- ChromaDB stores vectors in `backend/chroma_db/`
- Uploads are processed by one background thread inside the API process
- Rate limits are kept in memory (reset on restart)
- The answer cache is disabled
- RQ workers are not used (they need Linux; use Docker or WSL for the full setup)

### Verify the install

```bash
curl http://localhost:8000/health                  # {"status":"ok"}
curl http://localhost:8000/ready                   # database, vector store, redis checks
python -c "import ingest; ingest._tesseract(); print('Tesseract OK')"   # from backend/
```

---

## Quick Start (Docker)

```bash
cp backend/.env.example backend/.env     # set GROQ_API_KEY, JWT_SECRET, ADMIN_USERNAME, ADMIN_PASSWORD
docker compose up --build -d
```

Open **http://localhost:8080**.

```bash
docker compose ps                         # all services should be healthy
docker compose logs -f backend worker     # follow logs
docker compose --profile monitoring up -d # add Prometheus at http://localhost:9090
docker compose down                       # stop (data is kept)
docker compose down -v                    # stop and DELETE all data
```

| Service | Role | Exposed |
|---|---|---|
| `frontend` | nginx serving the built UI and proxying `/api` to the backend | `localhost:8080` |
| `backend` | FastAPI API | internal only |
| `worker` | RQ worker for background ingestion | internal only |
| `redis` | job queue, answer cache, shared rate limits | internal only |
| `chroma` | ChromaDB vector store server | internal only |
| `prometheus` | metrics (profile `monitoring`) | `localhost:9090` |

Docker overrides these settings automatically: `REDIS_URL`, `CHROMA_HOST`, `CHROMA_PORT`, `DATA_DIR`, `TESSERACT_CMD`, `TRUST_PROXY`, `LOG_FORMAT=json`, `ENABLE_DOCS=false`, `CORS_ORIGINS=http://localhost:8080`. A Windows `TESSERACT_CMD` in your `.env` is ignored inside containers.

Persistent data lives in two named volumes: `appdata` (SQLite, Chroma data, uploads, model cache, evaluation data) and `redisdata`.

**Deploying to a server:** put a TLS-terminating reverse proxy (Caddy, Traefik, nginx) in front of port 8080, and set `CORS_ORIGINS` to your public URL. Keep `TRUST_PROXY=true` only when a trusted proxy sets `X-Forwarded-For`.

---

## Using the App

1. **Register or log in.** The first screen is a login/register form. The role badge (USER or ADMIN) appears in the sidebar.
2. **Upload documents.** Drag and drop or click the upload area. Each file appears in the sidebar as *Queued*, then *Processing*, then *Indexed*, and then moves into the document list. Scanned pages are OCR'd automatically.
3. **Choose what to search.** With no checkboxes ticked, all documents you can access are searched. Tick one or more documents to restrict the search. When you tick two or more, retrieval is balanced so every ticked document contributes.
4. **Ask questions.** Answers stream in, formatted as Markdown, with source badges (for example `report.pdf · p. 3, 5`). A yellow warning appears when retrieval looks too weak to support an answer.
5. **Follow up.** Conversations keep history, so you can ask "when did it launch?" after asking about a project. Past conversations are listed in the sidebar.
6. **Use collections.** Tick documents and click **+ From ticked**, name the collection, and select it from the dropdown. Chats in a collection search only that collection's documents, and each collection has its own conversation list. **Set docs** replaces a collection's contents with the ticked documents.
7. **Adjust retrieval settings.** Open **Retrieval settings** to change the search mode (hybrid, vector, BM25), reranking, Top K, neighbor chunks, and answer verification.
8. **Inspect a document.** The ⓘ button shows its metadata (pages, OCR pages, tables, title, author), detected emails, dates and amounts, and an on-demand AI extraction (document type, summary, people, organizations, key facts).
9. **Share a document.** The ⇪ button (owners and admins) grants another user read or write access by username.
10. **Admin features.** Admins see a **Users** button (change roles, deactivate accounts), an **Evaluation** panel, and a "Show all users' documents" toggle for management.

**Tip:** for comparison tasks (a CV against a job description), set Top K to 8 so the model sees enough of both documents.

---

## Configuration Reference

All settings go in `backend/.env`. Only the first group is required.

### Required

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Groq API key |
| `JWT_SECRET` | Signing key, at least 32 characters. The server refuses to start without a strong one |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Admin account created on first start (password 8+ characters) |

### Models and chunking

| Variable | Default | Description |
|---|---|---|
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | LLM used for answers and query rewriting |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `4` | Chunks retrieved per question |
| `MEMORY_TURNS` | `6` | Past exchanges sent to the LLM |

### Retrieval

| Variable | Default | Description |
|---|---|---|
| `RETRIEVAL_MODE` | `hybrid` | `hybrid`, `vector`, or `bm25` |
| `VECTOR_CANDIDATES` | `20` | Candidates from vector search |
| `BM25_CANDIDATES` | `20` | Candidates from BM25 |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | `1.0` / `1.0` | Weights in rank fusion |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RERANK_ENABLED` | `true` | Cross-encoder reranking |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `MIN_SCORE` | `0.0` | Drop reranked chunks scoring below this (0 to 1) |
| `NEIGHBOR_WINDOW` | `1` | Adjacent chunks added around each hit |

### Evaluation and hallucination detection

| Variable | Default | Description |
|---|---|---|
| `INSUFFICIENT_CONTEXT_THRESHOLD` | `0.02` | Reranker score below this flags low context |
| `MIN_QUERY_OVERLAP` | `0.3` | Same check when reranking is off |
| `REFUSE_ON_INSUFFICIENT` | `false` | Skip the LLM call and answer "not found" |
| `JUDGE_MODEL` | `llama-3.3-70b-versatile` | Model used for judging |
| `FAITHFULNESS_THRESHOLD` | `0.7` | Below this, a hallucination is flagged |
| `EVAL_MAX_CONTEXT_CHARS` | `6000` | Context length sent to the judge |

### Authentication

| Variable | Default | Description |
|---|---|---|
| `JWT_EXPIRE_MINUTES` | `720` | Token lifetime |
| `ALLOW_REGISTRATION` | `true` | Allow self-registration (role `user`) |

### OCR and document processing

| Variable | Default | Description |
|---|---|---|
| `OCR_MODE` | `auto` | `auto` (OCR pages without text), `always`, or `off` |
| `OCR_LANG` | `eng` | Tesseract languages, for example `eng+hin` (language data must be installed) |
| `OCR_DPI` | `200` | Render resolution for scanned PDF pages |
| `OCR_MAX_PAGES` | `30` | Maximum pages OCR'd per document |
| `OCR_MIN_CHARS` | `30` | Pages with less text than this are treated as scanned |
| `EXTRACT_TABLES` | `true` | Detect tables in PDFs and DOCX |
| `MAX_TABLE_PAGES` | `100` | Pages scanned for tables |
| `TESSERACT_CMD` | auto | Full path to the Tesseract executable |
| `EXTRACT_MAX_CHARS` | `8000` | Text sent to the LLM for AI extraction |

### Infrastructure

| Variable | Default | Description |
|---|---|---|
| `REDIS_URL` | empty | Enables the job queue, answer cache and shared rate limits |
| `CHROMA_HOST` / `CHROMA_PORT` | empty / `8001` | Use a Chroma server instead of a local folder |
| `DATA_DIR` | backend folder | Location of `chat.db`, uploads and evaluation data |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed origins |
| `ENABLE_DOCS` | `true` | Serve `/docs` (disabled in Docker) |
| `TRUST_PROXY` | `false` | Read the client IP from `X-Forwarded-For` |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` | Use `json` for structured logs |
| `CACHE_ENABLED` / `CACHE_TTL_SECONDS` | `true` / `3600` | Answer cache (needs Redis) |
| `INGEST_TIMEOUT` | `1800` | Seconds before a background ingestion job is aborted |
| `MAX_FILE_MB` / `MAX_FILES_PER_UPLOAD` | `20` / `10` | Upload limits |

### Rate limiting and metrics

| Variable | Default | Description |
|---|---|---|
| `RATE_LIMIT_ENABLED` | `true` | Master switch |
| `RATE_GLOBAL_PER_MIN` | `300` | Per-IP cap across all endpoints |
| `RATE_ASK_PER_MIN` | `20` | Per-user questions |
| `RATE_UPLOAD_PER_MIN` | `10` | Per-user uploads |
| `RATE_AUTH_PER_MIN` | `10` | Per-IP login and register attempts |
| `LOGIN_MAX_FAILURES` / `LOGIN_LOCKOUT_SECONDS` | `5` / `900` | Per-username lockout after repeated failures |
| `METRICS_TOKEN` | empty | If set, `/metrics` requires `Authorization: Bearer <token>` |

---

## How It Works

### Ingestion

1. `POST /upload` validates each file (type, size, not empty), saves it temporarily, creates a job and returns `202` immediately.
2. A worker (RQ in Docker, a background thread locally) parses the file:
   - **PDF:** text extraction per page; pages with little or no text are rendered and OCR'd; tables are detected with pdfplumber
   - **DOCX:** paragraphs and tables (tables become markdown)
   - **Images:** OCR (multi-page TIFFs supported, EXIF rotation handled)
   - **TXT:** UTF-8 with Latin-1 fallback
3. Text is chunked page by page with overlap, so page numbers are kept. Tables become their own chunks (split by rows with the header repeated if large).
4. Chunks are embedded locally with `all-MiniLM-L6-v2` and stored in ChromaDB with metadata: filename, document id, owner, page, content type, OCR flag, file type.
5. The temporary upload is deleted. Re-uploading a filename replaces the previous version.

### Question answering

1. **Access scoping:** the set of searchable documents is computed from what the user owns or was granted. Collection and ticked-document selections can only narrow it.
2. **Query rewriting:** follow-ups that contain references or are very short are rewritten into standalone queries using recent chat history (one small LLM call, skipped for self-contained questions).
3. **Candidate retrieval:** vector search and BM25 run in parallel with the metadata filter applied.
4. **Fusion:** weighted Reciprocal Rank Fusion merges the two rankings.
5. **Balancing:** when several documents are selected, each is guaranteed candidates and a share of the final chunks.
6. **Reranking:** the cross-encoder scores each (query, chunk) pair; scores below `MIN_SCORE` are dropped.
7. **Context expansion:** neighboring chunks from the same document are added around each hit.
8. **Generation:** Groq answers using only the labeled context (source, page, table markers), streams tokens to the browser, and cites sources as `(file.pdf, p. 3)`.
9. **Checks:** a context-sufficiency heuristic flags weak retrieval; optional verification asks a judge model to score faithfulness and list unsupported claims.
10. The conversation turn is saved; identical questions can be served from the Redis answer cache (the cache key includes the user, history, settings and an index version, so it is invalidated whenever documents change).

---

## Roles and Permissions

**Roles**

| | User | Admin |
|---|---|---|
| Upload, search and delete own documents | Yes | Yes |
| Search documents shared with them | Yes | Yes |
| View, share and delete **any** document (management) | No | Yes (via "Show all users' documents") |
| Manage users (roles, activate/deactivate, create) | No | Yes |
| Run and manage evaluations | No | Yes |

Admins do not search other users' private documents in chat. Retrieval always covers only documents they own or were granted.

**Document-level permissions**

| Level | Ask questions | Delete | Share |
|---|---|---|---|
| `read` | Yes | No | No |
| `write` | Yes | Yes | No |
| `owner` | Yes | Yes | Yes |

Conversations and collections are always private to the user who created them.

---

## API Reference

All endpoints except `/`, `/health`, `/ready`, `/metrics` and `/auth/*` require `Authorization: Bearer <token>`. Interactive docs: `http://localhost:8000/docs` (local mode).

### Authentication

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/register` | `{"username","password"}`; returns `access_token` and user |
| POST | `/auth/login` | Returns `access_token` and user |
| GET | `/auth/me` | Current user |

### Documents and ingestion

| Method | Endpoint | Description |
|---|---|---|
| POST | `/upload` | Multipart `files`; returns `202` with job ids |
| GET | `/jobs?ids=a,b` | Job status: `queued`, `processing`, `done`, `error` |
| GET | `/documents?scope=mine\|all` | Accessible documents (`all` is admin only) |
| DELETE | `/documents/{doc_id}` | Owner, admin, or `write` grantee |
| GET | `/documents/{doc_id}/info` | Metadata, pages, OCR pages, tables, entities |
| POST | `/documents/{doc_id}/extract` | AI key-information extraction (one Groq call, cached) |
| GET | `/documents/{doc_id}/permissions` | List grants (owner/admin) |
| PUT | `/documents/{doc_id}/permissions` | `{"username","permission":"read\|write"}` |
| DELETE | `/documents/{doc_id}/permissions/{username}` | Revoke access |

### Question answering

| Method | Endpoint | Description |
|---|---|---|
| POST | `/ask` | Stateless Q&A (caller supplies `history`) |
| POST | `/conversations/{id}/ask` | Q&A with stored memory (JSON response) |
| POST | `/conversations/{id}/ask/stream` | Same, streamed as SSE: `meta`, `token`, `done`, `error` |
| GET | `/retrieval-config` | Default retrieval parameters |

Request body for the ask endpoints (all but `question` optional):

```json
{
  "question": "Who leads Project Atlas?",
  "top_k": 4,
  "mode": "hybrid",
  "rerank": true,
  "vector_candidates": 20,
  "bm25_candidates": 20,
  "vector_weight": 1.0,
  "bm25_weight": 1.0,
  "min_score": 0.0,
  "neighbor_window": 1,
  "doc_ids": ["<document id>"],
  "file_types": ["pdf"],
  "verify": false
}
```

### Collections and conversations

| Method | Endpoint | Description |
|---|---|---|
| POST | `/collections` | `{"name","doc_ids"}` |
| GET | `/collections` | List your collections |
| PUT | `/collections/{id}/documents` | Replace a collection's documents |
| DELETE | `/collections/{id}` | Delete a collection and its conversations |
| POST | `/conversations` | Start a conversation (optional `collection_id`) |
| GET | `/conversations?collection_id=` | List (`none` = no collection, omit = all) |
| GET | `/conversations/{id}` | Full message history |
| DELETE | `/conversations/{id}` | Delete a conversation |

### Admin

| Method | Endpoint | Description |
|---|---|---|
| GET | `/admin/users` | List users |
| POST | `/admin/users` | Create a user with a role |
| PUT | `/admin/users/{id}` | Change `role` or `is_active` (not your own) |

### Evaluation (admin only)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/eval/dataset` | List test cases |
| POST | `/eval/dataset` | Add a test case |
| DELETE | `/eval/dataset/{id}` | Delete a test case |
| POST | `/eval/dataset/generate` | Auto-generate cases from a document |
| POST | `/eval/run` | Run an evaluation and save the report |
| GET | `/eval/runs` | List past runs |
| GET | `/eval/runs/{run_id}` | Full report |

### Operations

| Method | Endpoint | Description |
|---|---|---|
| GET | `/`, `/health` | Liveness |
| GET | `/ready` | Readiness: database, vector store, Redis (`503` if degraded) |
| GET | `/metrics` | Prometheus metrics (token-protected if `METRICS_TOKEN` is set) |

---

## Evaluation and Hallucination Detection

**On live answers:** enable **Verify answers** in Retrieval settings. A judge model scores faithfulness (the fraction of claims supported by the context) and lists unsupported claims. Answers below `FAITHFULNESS_THRESHOLD` are flagged as possible hallucinations. Weak retrieval is flagged separately as low confidence.

**Test dataset:** stored in `backend/eval_dataset.json`. A test case has a question, an expected answer, expected source files, evidence keywords, and an `answerable` flag (set it to `false` to test that the system correctly detects insufficient context).

- Tick one document and use **Generate test cases** in the Evaluation panel (admin) to build cases automatically from random chunks.
- Add custom cases with `POST /eval/dataset`:

```bash
curl -X POST http://localhost:8000/eval/dataset \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"What is the CEO'\''s favorite color?","answerable":false}'
```

**Running an evaluation:** **Run evaluation** (or `POST /eval/run`) reports:

| Metric | Meaning |
|---|---|
| precision / recall / MRR / hit rate | Retrieval quality against expected sources and keywords |
| faithfulness | Share of answer claims supported by the retrieved context |
| relevance | How directly the answer addresses the question |
| correctness | Agreement with the reference answer |
| hallucination rate | Share of answers below the faithfulness threshold |
| insufficient-detection accuracy | How often the system correctly judged whether context was sufficient |

Reports are saved in `backend/eval_results/`.

**RAGAS (optional):**

```bash
pip install -r requirements-eval.txt
python ragas_eval.py --limit 5     # writes ragas_results.csv
```

Each evaluated case costs two Groq calls (answer and judge). Set `JUDGE_MODEL=llama-3.1-8b-instant` to save quota.

---

## Security

Built in:
- Passwords hashed with bcrypt; constant-time-style handling for unknown usernames
- JWT (HS256) with expiry; the user's role and active status are re-read from the database on every request
- The server refuses to start with a missing or weak `JWT_SECRET`
- Per-user data isolation enforced in every query and in the vector filter
- Rate limiting (global per IP, per-user for questions and uploads, per IP for auth) and per-username login lockout
- Upload validation: allowed extensions, size cap, file-count cap, sanitized filenames
- Strict CORS allow-list, restricted methods and headers
- Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, and a Content-Security-Policy in nginx)
- `/metrics` and `/ready` are blocked at the nginx layer in Docker
- API docs disabled in Docker (`ENABLE_DOCS=false`)
- The backend container runs as a non-root user; Redis and Chroma are not exposed to the host

Before exposing the app to the internet:
- Serve it over HTTPS (TLS-terminating reverse proxy)
- Use a long random `JWT_SECRET` and a strong `ADMIN_PASSWORD`
- Set `ALLOW_REGISTRATION=false` if you do not want open sign-ups
- Set `CORS_ORIGINS` to your real origin and `METRICS_TOKEN` if `/metrics` is reachable

---

## Monitoring and Logging

- **Logs:** every request is logged with method, path, status, duration and an `X-Request-ID`, which is also returned in the response header. Set `LOG_FORMAT=json` for structured output (the Docker default).
- **Metrics (`/metrics`):** HTTP request counts and latency by route, answer-cache hits and misses, rate-limit rejections, LLM call duration, ingestion jobs queued and pending.
- **Prometheus:** `docker compose --profile monitoring up -d`, then open http://localhost:9090.
- **Health checks:** `/health` (liveness) and `/ready` (database, Chroma, Redis).

---

## Data Storage and Backups

| Data | Local location | Docker location |
|---|---|---|
| Users, document registry, permissions, collections, conversations, ingestion jobs | `backend/chat.db` (SQLite) | `appdata` volume |
| Vectors and chunk text | `backend/chroma_db/` | `appdata` volume (`/data/chroma`) |
| Temporary uploads | `backend/uploads/` | `appdata` volume |
| Evaluation dataset and reports | `backend/eval_dataset.json`, `backend/eval_results/` | `appdata` volume |
| Cache, queue, rate-limit counters | in memory | `redisdata` volume |

To back up, stop the services and copy `chat.db` and `chroma_db/` (or the Docker volumes) together, since the SQLite registry and the vector store must stay in sync.

**Reset everything:**

```bash
# Local: stop the server, then delete
backend/chroma_db/  backend/chat.db  backend/chat.db-*
# Docker:
docker compose down -v
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'jwt'` (or `bcrypt`) | `pip install -r requirements.txt` inside the activated venv. If `jwt` still fails: `pip uninstall -y jwt && pip install --force-reinstall PyJWT` |
| `JWT_SECRET is missing or too weak` at startup | Set a 32+ character `JWT_SECRET` in `backend/.env` (not `.env.example`), then restart uvicorn |
| `ADMIN_PASSWORD` error at startup | Set it to 8+ characters that do not start with `change_me` |
| `.env` changes have no effect | Restart uvicorn; `--reload` does not watch `.env`. On Windows, make sure the file is not `.env.txt` |
| `tesseract is not recognized` / "Tesseract is not installed or not found" | Install Tesseract and either add it to PATH or set `TESSERACT_CMD` to the full `tesseract.exe` path |
| Scanned PDF shows "No extractable text" | Check Tesseract is installed and `OCR_MODE` is not `off`; for other languages install language data and set `OCR_LANG` |
| `Cannot reach backend` in the UI | Confirm uvicorn is on port 8000 and the frontend on 5173 (CORS allow-list), or set `VITE_API_URL` |
| `no such column: doc_id` when creating a collection | Restart the server; the startup migration fixes the old table. Delete `chat.db` only if you accept losing users and chats |
| Old documents do not filter, show no pages, or are missing | Re-upload them; documents indexed before the OCR and auth steps lack the newer metadata |
| Answer says the CV/second document was not found | Tick both documents, start a **new chat**, and raise Top K to 8 |
| `429` from the app | You hit the app's rate limit; wait for the `Retry-After` period or raise the `RATE_*` values |
| LLM errors or "rate-limited" messages | The Groq free-tier limit was reached. Wait and retry, lower `TOP_K`, or use a smaller `GROQ_MODEL` |
| Answers formatted as raw text with `**` and `\|` | Ensure `npm install react-markdown remark-gfm` was run in `frontend/` and the dev server was restarted |
| Same question returns an old-format answer | It came from the answer cache (Docker); wait for `CACHE_TTL_SECONDS` or rephrase |
| pip SSL certificate errors on a managed network | Retry, or use `pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org <package>` |
| RQ worker fails on Windows | RQ needs Linux. Use Docker or WSL, or leave `REDIS_URL` empty for the in-process worker |
| Docker backend slow to become healthy | The first start downloads models; the healthcheck allows 3 minutes |

---

## Free-Tier Tips

Groq's free tier has daily request and token limits. Per question, the app uses:

- 1 answer call
- +1 small rewrite call, only for follow-ups that contain references or are very short
- +1 judge call if **Verify answers** is on

To save quota: keep verification off by default, keep `TOP_K` low for simple questions, use Redis so repeated questions are cached, use a smaller `JUDGE_MODEL` for evaluation, and keep the evaluation `delay` at 2 seconds or more.

---

## Limitations

- **Single node:** SQLite and one Chroma instance suit small teams and prototypes, not horizontal scaling
- **Tokens in `localStorage`:** standard for SPAs, but exposed to XSS; there are no refresh tokens
- **No password reset or email verification**
- **No built-in HTTPS:** use a reverse proxy
- **OCR quality** depends on scan quality and installed languages; handwriting is not supported
- **Documents are identified per owner by filename;** re-uploading the same name replaces it
- **Answer quality** is bounded by the LLM and by what is in the documents; verification reduces but does not eliminate hallucinations
- **Admins** can delete and share any document but still search only documents they own or were granted

---

## Packaging

```bash
python generate_zip.py     # creates doc-qa-system.zip in the project root
```

The archive excludes `node_modules`, `venv`, `.env`, `chroma_db`, `chat.db`, `uploads`, `eval_results`, caches and the zip itself, and keeps `.env.example`. Before sharing, confirm the archive contains no `.env`.
