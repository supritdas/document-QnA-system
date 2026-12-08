# Intelligent Document Q&A System

A RAG app: upload PDF, DOCX, and TXT files, then ask natural-language questions and get answers with source citations.

**Stack:** FastAPI, sentence-transformers (`all-MiniLM-L6-v2`, local CPU), ChromaDB, Groq (`llama-3.3-70b-versatile or openai/gpt-oss-20b`), React (Vite)

## Project Structure

```
doc-qa-system/
├── backend/
│   ├── main.py            # FastAPI endpoints
│   ├── rag_engine.py      # extraction, chunking, embeddings, ChromaDB, Groq
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/ (main.jsx, App.jsx, App.css)
├── generate_zip.py
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.10+
- Node.js 18+
- A free Groq API key: https://console.groq.com/keys

## Run Locally

### 1. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
```

Open `backend/.env` and set your `GROQ_API_KEY`, then start the server:

```bash
uvicorn main:app --reload --port 8000
```

The first start downloads the embedding model (~90 MB). API docs: http://localhost:8000/docs

### 2. Frontend (new terminal)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

## Usage

1. Drag and drop (or click to select) one or more `.pdf`, `.docx`, or `.txt` files in the sidebar.
2. Wait for "Indexed N file(s)". The files appear in the document list.
3. Ask a question in the chat. Answers include badges for the source files used.
4. Delete a document with the ✕ button. Re-uploading a filename replaces the old version.

## API Reference

| Method | Endpoint                | Description                                          |
|--------|-------------------------|------------------------------------------------------|
| POST   | `/upload`               | Multipart upload (`files`), indexes each file        |
| GET    | `/documents`            | List indexed files with chunk counts                 |
| DELETE | `/documents/{filename}` | Remove a file and all its chunks                     |
| POST   | `/ask`                  | `{"question": "...", "top_k": 4}` returns answer + sources |

### Authentication

| Variable             | Default  | Purpose                                         |
|----------------------|----------|-------------------------------------------------|
| `JWT_SECRET`         | required | 32+ char signing key (`secrets.token_hex(32)`)  |
| `JWT_EXPIRE_MINUTES` | `720`    | Token lifetime                                  |
| `ALLOW_REGISTRATION` | `true`   | Allow self-registration (role `user`)           |
| `ADMIN_USERNAME`     | none     | Admin account created on first start           |
| `ADMIN_PASSWORD`     | required with admin | Admin password (8+ chars)             |

Roles: `user` (own and shared documents) and `admin` (manage all documents and users, run evaluations).
Document permissions: `owner` (full), `write` (read + delete), `read` (ask only). Admins search only documents they own or were granted.

| Method | Endpoint                                  | Description                          |
|--------|-------------------------------------------|--------------------------------------|
| POST   | `/auth/register`, `/auth/login`           | Returns `access_token` + user        |
| GET    | `/auth/me`                                | Current user                         |
| GET    | `/documents?scope=mine\|all`              | Accessible documents (`all`: admin)  |
| DELETE | `/documents/{doc_id}`                     | Owner, admin, or `write` grantee     |
| GET    | `/documents/{doc_id}/permissions`         | List grants (owner/admin)            |
| PUT    | `/documents/{doc_id}/permissions`         | `{"username", "permission"}`         |
| DELETE | `/documents/{doc_id}/permissions/{user}`  | Revoke access                        |
| GET/POST/PUT | `/admin/users`, `/admin/users/{id}` | List, create, change role/active     |

All endpoints except `/` and `/auth/*` require `Authorization: Bearer <token>`.

## Configuration (`backend/.env`)

| Variable            | Default                                   | Purpose                                        |                    
|---------------------|-------------------------------------------|------------------------------------------------|                    
| `GROQ_API_KEY`      | none (required)                           | Groq credentials                               |                    
| `GROQ_MODEL`        | `openai/gpt-oss-20b`                      | LLM used for answers                           |                   
| `CHUNK_SIZE`        | `1000`                                    | Characters per chunk                           |                    
| `CHUNK_OVERLAP`     | `200`                                     | Overlap between chunks                         |                    
| `TOP_K`             | `4`                                       | Chunks retrieved per question                  | 
| `RETRIEVAL_MODE`    | `hybrid`                                  | `hybrid`, `vector`, or `bm25`                  |
| `VECTOR_CANDIDATES` | `20`                                      | Candidates from vector search                  |
| `BM25_CANDIDATES`   | `20`                                      | Candidates from BM25 search                    |
| `VECTOR_WEIGHT`     | `1.0`                                     | Vector weight in rank fusion                   |
| `BM25_WEIGHT`       | `1.0`                                     | BM25 weight in rank fusion                     |
| `RERANK_ENABLED`    | `true`                                    | Cross-encoder reranking                        |
| `RERANK_MODEL`      | `cross-encoder/ms-marco-MiniLM-L-6-v2`    | Reranker model                                 |
| `MIN_SCORE`         | `0.0`                                     | Drop reranked chunks scoring below this (0-1)  |
| `NEIGHBOR_WINDOW`   | `1`                                       | Adjacent chunks added around each hit          |

Frontend: set `VITE_API_URL` in `frontend/.env` if the backend is not at `http://localhost:8000`.

### Conversational memory

| Variable       | Default | Purpose                                     |
|----------------|---------|---------------------------------------------|
| `MEMORY_TURNS` | `6`     | Past exchanges sent to the LLM per question |

Conversations and collections are stored in `backend/chat.db` (SQLite), scoped by the `X-User-Id` header.

| Method | Endpoint                             | Description                                      |
|--------|--------------------------------------|--------------------------------------------------|
| POST   | `/collections`                       | Create a collection from filenames               |
| GET    | `/collections`                       | List your collections                            |
| PUT    | `/collections/{id}/documents`        | Replace a collection's documents                 |
| DELETE | `/collections/{id}`                  | Delete a collection and its conversations        |
| POST   | `/conversations`                     | Start a conversation (optional `collection_id`)  |
| GET    | `/conversations?collection_id=`      | List (`none` = no collection)                    |
| GET    | `/conversations/{id}`                | Full message history                             |
| DELETE | `/conversations/{id}`                | Delete a conversation                            |
| POST   | `/conversations/{id}/ask`            | Ask with memory; saves both messages             |

### Evaluation settings (`backend/.env`)

| Variable                         | Default                   | Purpose                                      |
|----------------------------------|---------------------------|----------------------------------------------|
| `INSUFFICIENT_CONTEXT_THRESHOLD` | `0.02`                    | Reranker score below this flags low context  |
| `MIN_QUERY_OVERLAP`              | `0.3`                     | Same check when reranking is off             |
| `REFUSE_ON_INSUFFICIENT`         | `false`                   | Skip the LLM call when context is insufficient |
| `JUDGE_MODEL`                    | `llama-3.3-70b-versatile` | Model used for judging                       |
| `FAITHFULNESS_THRESHOLD`         | `0.7`                     | Below this, a hallucination is flagged       |

### Evaluation endpoints

| Method | Endpoint                 | Description                                    |
|--------|--------------------------|------------------------------------------------|
| GET    | `/eval/dataset`          | List test cases                                |
| POST   | `/eval/dataset`          | Add a test case                                |
| DELETE | `/eval/dataset/{id}`     | Delete a test case                             |
| POST   | `/eval/dataset/generate` | Auto-generate cases from an indexed document   |
| POST   | `/eval/run`              | Run evaluation and save the report             |
| GET    | `/eval/runs`             | List past runs                                 |
| GET    | `/eval/runs/{run_id}`    | Full report for one run                        |

Optional RAGAS run: `pip install -r requirements-eval.txt && python ragas_eval.py --limit 5`

### OCR and document processing

Requires the Tesseract program (Windows: UB-Mannheim installer) plus `pip install -r requirements.txt`.

| Variable            | Default | Purpose                                              |
|---------------------|---------|------------------------------------------------------|
| `OCR_MODE`          | `auto`  | `auto` (OCR pages with no text), `always`, or `off`  |
| `OCR_LANG`          | `eng`   | Tesseract languages, e.g. `eng+hin`                  |
| `OCR_DPI`           | `200`   | Render resolution for scanned PDF pages              |
| `OCR_MAX_PAGES`     | `30`    | Max pages OCR'd per document                         |
| `OCR_MIN_CHARS`     | `30`    | Text length below which a PDF page is treated as scanned |
| `EXTRACT_TABLES`    | `true`  | Detect tables in PDFs and DOCX                       |
| `TESSERACT_CMD`     | auto    | Full path to `tesseract.exe` if not on PATH          |
| `EXTRACT_MAX_CHARS` | `8000`  | Text sent to the LLM for key-info extraction         |

Supported: `.pdf` (text and scanned), `.docx`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp`.

| Method | Endpoint                     | Description                                         |
|--------|------------------------------|-----------------------------------------------------|
| GET    | `/documents/{id}/info`       | Title, author, pages, OCR pages, tables, entities   |
| POST   | `/documents/{id}/extract`    | AI key-info extraction (one Groq call, cached)      |

## Troubleshooting

- **"Cannot reach backend"**: confirm uvicorn is running on port 8000 and the frontend on port 5173 (CORS allow-list).
- **"GROQ_API_KEY is not set"**: check that `backend/.env` exists (not just `.env.example`) and restart uvicorn.
- **502 / rate limit errors**: you hit the Groq free-tier limit. Wait and retry, or lower `TOP_K`.
- **"No extractable text"**: scanned or image-only PDFs are not supported (no OCR).
- **Reset the index**: stop the server and delete `backend/chroma_db/`.

## Limitations (prototype)

- No authentication or multi-user separation.
- No OCR for scanned documents.
- Single-turn Q&A: each question is answered independently, with no chat memory.
- Documents are identified by filename only.

