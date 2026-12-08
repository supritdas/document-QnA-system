"""
access.py
Document registry + document-level permissions.
Access levels: owner > admin (role) > write > read.
  read  : search/ask
  write : read + delete
  owner/admin : read + delete + share
"""
import json
from typing import Dict, List, Optional

import db

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  owner_id TEXT NOT NULL REFERENCES users(id),
  filename TEXT NOT NULL,
  chunks INTEGER NOT NULL,
  file_type TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (owner_id, filename)
);
CREATE TABLE IF NOT EXISTS document_permissions (
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  permission TEXT NOT NULL CHECK (permission IN ('read', 'write')),
  granted_at TEXT NOT NULL,
  PRIMARY KEY (doc_id, user_id)
);
"""


def init_db() -> None:
    with db.conn() as c:
        c.executescript(SCHEMA)
        cols = [r["name"] for r in c.execute("PRAGMA table_info(documents)")]
        if "metadata" not in cols:
            c.execute("ALTER TABLE documents ADD COLUMN metadata TEXT")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_DOC_SELECT = (
    "SELECT d.id, d.owner_id, d.filename, d.chunks, d.file_type, d.created_at, "
    "u.username AS owner FROM documents d JOIN users u ON u.id = d.owner_id "
)


def get_document(doc_id: str) -> Optional[Dict]:
    with db.conn() as c:
        row = c.execute(_DOC_SELECT + "WHERE d.id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def find_owned(owner_id: str, filename: str) -> Optional[Dict]:
    with db.conn() as c:
        row = c.execute(
            _DOC_SELECT + "WHERE d.owner_id = ? AND d.filename = ?", (owner_id, filename)
        ).fetchone()
    return dict(row) if row else None


def _load_meta(raw: Optional[str]) -> Dict:
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def upsert_document(doc_id: str, owner_id: str, filename: str, chunks: int,
                    file_type: str, metadata: Optional[Dict] = None) -> None:
    with db.conn() as c:
        c.execute(
            "INSERT INTO documents (id, owner_id, filename, chunks, file_type, created_at, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET chunks = excluded.chunks, "
            "file_type = excluded.file_type, created_at = excluded.created_at, "
            "metadata = excluded.metadata",
            (doc_id, owner_id, filename, chunks, file_type, db.now(), json.dumps(metadata or {})),
        )


def get_metadata(doc_id: str) -> Dict:
    with db.conn() as c:
        row = c.execute("SELECT metadata FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return _load_meta(row["metadata"]) if row else {}


def set_metadata(doc_id: str, metadata: Dict) -> None:
    with db.conn() as c:
        c.execute("UPDATE documents SET metadata = ? WHERE id = ?",
                  (json.dumps(metadata), doc_id))


def delete_document_record(doc_id: str) -> None:
    with db.conn() as c:
        c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


# ---------------------------------------------------------------------------
# Access checks
# ---------------------------------------------------------------------------
def access_level(user: Dict, doc_id: str) -> Optional[str]:
    """'owner' | 'admin' | 'write' | 'read' | None (no access / not found)."""
    with db.conn() as c:
        doc = c.execute("SELECT owner_id FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not doc:
            return None
        if doc["owner_id"] == user["id"]:
            return "owner"
        if user["role"] == "admin":
            return "admin"
        row = c.execute(
            "SELECT permission FROM document_permissions WHERE doc_id = ? AND user_id = ?",
            (doc_id, user["id"]),
        ).fetchone()
    return row["permission"] if row else None


def list_documents(user: Dict, include_all: bool = False) -> List[Dict]:
    """Owned + shared documents. Admins may pass include_all to manage every document."""
    sql = """
    SELECT d.id, d.filename, d.chunks, d.file_type, d.created_at, d.metadata,
           u.username AS owner,
           CASE WHEN d.owner_id = :uid THEN 'owner'
                WHEN :admin = 1 THEN 'admin'
                ELSE p.permission END AS access
    FROM documents d
    JOIN users u ON u.id = d.owner_id
    LEFT JOIN document_permissions p ON p.doc_id = d.id AND p.user_id = :uid
    WHERE d.owner_id = :uid OR p.user_id IS NOT NULL OR :all = 1
    ORDER BY d.filename
    """
    is_admin = user["role"] == "admin"
    args = {"uid": user["id"], "admin": int(is_admin), "all": int(include_all and is_admin)}
    with db.conn() as c:
        rows = [dict(r) for r in c.execute(sql, args)]
    for r in rows:
        meta = _load_meta(r.pop("metadata"))
        r["page_count"] = meta.get("page_count")
        r["ocr_pages"] = meta.get("ocr_pages", 0)
        r["table_count"] = meta.get("table_count", 0)
    return rows


def readable_doc_ids(user_id: str) -> List[str]:
    """Documents a user may search: owned + explicitly shared (admins included)."""
    with db.conn() as c:
        rows = c.execute(
            "SELECT id FROM documents WHERE owner_id = ? "
            "UNION SELECT doc_id FROM document_permissions WHERE user_id = ?",
            (user_id, user_id),
        ).fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------
def list_permissions(doc_id: str) -> List[Dict]:
    with db.conn() as c:
        return [
            dict(r)
            for r in c.execute(
                "SELECT u.username, p.permission, p.granted_at FROM document_permissions p "
                "JOIN users u ON u.id = p.user_id WHERE p.doc_id = ? ORDER BY u.username",
                (doc_id,),
            )
        ]


def grant(doc_id: str, user_id: str, permission: str) -> None:
    with db.conn() as c:
        c.execute(
            "INSERT INTO document_permissions (doc_id, user_id, permission, granted_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(doc_id, user_id) DO UPDATE SET "
            "permission = excluded.permission, granted_at = excluded.granted_at",
            (doc_id, user_id, permission, db.now()),
        )


def revoke(doc_id: str, user_id: str) -> bool:
    with db.conn() as c:
        return c.execute(
            "DELETE FROM document_permissions WHERE doc_id = ? AND user_id = ?",
            (doc_id, user_id),
        ).rowcount > 0