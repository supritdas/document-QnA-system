"""
memory.py
Conversation memory + document collections (SQLite), scoped per user.
"""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chat.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  name TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (user_id, name)
);
CREATE TABLE IF NOT EXISTS collection_documents (
  collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
  filename TEXT NOT NULL,
  PRIMARY KEY (collection_id, filename)
);
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  collection_id TEXT REFERENCES collections(id) ON DELETE CASCADE,
  title TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  meta TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# Collections (named groups of documents)
# ---------------------------------------------------------------------------
def _collection_row(c, user_id: str, cid: str) -> Optional[Dict]:
    row = c.execute(
        "SELECT * FROM collections WHERE id = ? AND user_id = ?", (cid, user_id)
    ).fetchone()
    if not row:
        return None
    files = [
        r["filename"]
        for r in c.execute(
            "SELECT filename FROM collection_documents WHERE collection_id = ? ORDER BY filename",
            (cid,),
        )
    ]
    return {"id": row["id"], "name": row["name"], "created_at": row["created_at"], "documents": files}


def create_collection(user_id: str, name: str, filenames: List[str]) -> Dict:
    cid = uuid.uuid4().hex[:12]
    with _conn() as c:
        try:
            c.execute(
                "INSERT INTO collections (id, user_id, name, created_at) VALUES (?, ?, ?, ?)",
                (cid, user_id, name, _now()),
            )
        except sqlite3.IntegrityError:
            raise ValueError(f"Collection '{name}' already exists.")
        c.executemany(
            "INSERT OR IGNORE INTO collection_documents VALUES (?, ?)",
            [(cid, f) for f in set(filenames)],
        )
        return _collection_row(c, user_id, cid)


def get_collection(user_id: str, cid: str) -> Optional[Dict]:
    with _conn() as c:
        return _collection_row(c, user_id, cid)


def list_collections(user_id: str) -> List[Dict]:
    with _conn() as c:
        ids = [r["id"] for r in c.execute(
            "SELECT id FROM collections WHERE user_id = ? ORDER BY name", (user_id,))]
        return [_collection_row(c, user_id, i) for i in ids]


def set_collection_documents(user_id: str, cid: str, filenames: List[str]) -> Optional[Dict]:
    with _conn() as c:
        if not _collection_row(c, user_id, cid):
            return None
        c.execute("DELETE FROM collection_documents WHERE collection_id = ?", (cid,))
        c.executemany(
            "INSERT OR IGNORE INTO collection_documents VALUES (?, ?)",
            [(cid, f) for f in set(filenames)],
        )
        return _collection_row(c, user_id, cid)


def delete_collection(user_id: str, cid: str) -> bool:
    """Also deletes the collection's conversations (ON DELETE CASCADE)."""
    with _conn() as c:
        return c.execute(
            "DELETE FROM collections WHERE id = ? AND user_id = ?", (cid, user_id)
        ).rowcount > 0


def remove_document_references(filename: str) -> None:
    """Called when a document is deleted from the index."""
    with _conn() as c:
        c.execute("DELETE FROM collection_documents WHERE filename = ?", (filename,))


# ---------------------------------------------------------------------------
# Conversations & messages
# ---------------------------------------------------------------------------
def create_conversation(user_id: str, collection_id: Optional[str] = None,
                        title: str = "New chat") -> Dict:
    cid = uuid.uuid4().hex[:12]
    now = _now()
    with _conn() as c:
        if collection_id and not _collection_row(c, user_id, collection_id):
            raise ValueError("Collection not found.")
        c.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)",
            (cid, user_id, collection_id, title, now, now),
        )
    return get_conversation(user_id, cid)


def list_conversations(user_id: str, collection_id: Optional[str] = None) -> List[Dict]:
    """collection_id: None = all, 'none' = no collection, otherwise a collection id."""
    q = ("SELECT id, collection_id, title, created_at, updated_at "
         "FROM conversations WHERE user_id = ?")
    args: list = [user_id]
    if collection_id == "none":
        q += " AND collection_id IS NULL"
    elif collection_id:
        q += " AND collection_id = ?"
        args.append(collection_id)
    q += " ORDER BY updated_at DESC"
    with _conn() as c:
        return [dict(r) for r in c.execute(q, args)]


def get_conversation(user_id: str, cid: str, with_messages: bool = True) -> Optional[Dict]:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?", (cid, user_id)
        ).fetchone()
        if not row:
            return None
        conv = dict(row)
        if with_messages:
            conv["messages"] = [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "created_at": m["created_at"],
                    **(json.loads(m["meta"]) if m["meta"] else {}),
                }
                for m in c.execute(
                    "SELECT role, content, meta, created_at FROM messages "
                    "WHERE conversation_id = ? ORDER BY id", (cid,))
            ]
        return conv


def add_message(user_id: str, cid: str, role: str, content: str,
                meta: Optional[Dict] = None) -> None:
    with _conn() as c:
        if not c.execute("SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                         (cid, user_id)).fetchone():
            raise ValueError("Conversation not found.")
        c.execute(
            "INSERT INTO messages (conversation_id, role, content, meta, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (cid, role, content, json.dumps(meta) if meta else None, _now()),
        )
        c.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), cid))


def set_title(cid: str, title: str) -> None:
    with _conn() as c:
        c.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, cid))


def delete_conversation(user_id: str, cid: str) -> bool:
    with _conn() as c:
        return c.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?", (cid, user_id)
        ).rowcount > 0


def recent_history(cid: str, turns: int) -> List[Dict]:
    """Last `turns` exchanges (2 messages each) in chronological order."""
    with _conn() as c:
        rows = c.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? "
            "ORDER BY id DESC LIMIT ?", (cid, turns * 2)).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]