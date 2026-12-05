"""
auth.py
Users, password hashing, JWT issuing/verification, FastAPI auth dependencies.
"""

import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import bcrypt
import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import db

load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", 720))
ALLOW_REGISTRATION = os.getenv("ALLOW_REGISTRATION", "true").strip().lower() in ("1", "true", "yes")
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "").strip().lower()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  username TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
  is_active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------
def hash_password(pw: str) -> str:
    data = pw.encode("utf-8")
    if len(data) > 72:
        raise ValueError("Password must be at most 72 bytes.")
    return bcrypt.hashpw(data, bcrypt.gensalt()).decode()


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode("utf-8")[:72], hashed.encode())
    except ValueError:
        return False


_DUMMY_HASH = hash_password("dummy-password-for-timing")  # equalizes unknown-user timing


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def _public(row) -> Dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "is_active": bool(row["is_active"]),
        "created_at": row["created_at"],
    }


def init_db() -> None:
    if len(JWT_SECRET) < 32 or JWT_SECRET.startswith("change_me"):
        raise RuntimeError(
            "JWT_SECRET is missing or too weak. Set it in backend/.env: "
            "python -c \"import secrets; print(secrets.token_hex(32))\""
        )
    with db.conn() as c:
        c.executescript(SCHEMA)
    _bootstrap_admin()


def _bootstrap_admin() -> None:
    if not ADMIN_USERNAME:
        return
    if not ADMIN_PASSWORD or ADMIN_PASSWORD.startswith("change_me"):
        raise RuntimeError("Set ADMIN_PASSWORD in backend/.env (8+ characters).")
    with db.conn() as c:
        exists = c.execute("SELECT 1 FROM users WHERE username = ?", (ADMIN_USERNAME,)).fetchone()
    if not exists:
        create_user(ADMIN_USERNAME, ADMIN_PASSWORD, role="admin")


def create_user(username: str, password: str, role: str = "user") -> Dict:
    username = username.strip().lower()
    if not USERNAME_RE.match(username):
        raise ValueError("Username must be 3-32 characters: letters, numbers, . _ -")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    uid = uuid.uuid4().hex
    pw_hash = hash_password(password)
    with db.conn() as c:
        try:
            c.execute(
                "INSERT INTO users (id, username, password_hash, role, is_active, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (uid, username, pw_hash, role, db.now()),
            )
        except sqlite3.IntegrityError:
            raise ValueError("Username already taken.")
        return _public(c.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone())


def authenticate(username: str, password: str) -> Optional[Dict]:
    with db.conn() as c:
        row = c.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip().lower(),)
        ).fetchone()
    ok = verify_password(password, row["password_hash"] if row else _DUMMY_HASH)
    if not row or not ok or not row["is_active"]:
        return None
    return _public(row)


def get_user(user_id: str) -> Optional[Dict]:
    with db.conn() as c:
        row = c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _public(row) if row else None


def get_user_by_username(username: str) -> Optional[Dict]:
    with db.conn() as c:
        row = c.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip().lower(),)
        ).fetchone()
    return _public(row) if row else None


def list_users() -> List[Dict]:
    with db.conn() as c:
        return [_public(r) for r in c.execute("SELECT * FROM users ORDER BY username")]


def update_user(user_id: str, role: Optional[str] = None,
                is_active: Optional[bool] = None) -> Optional[Dict]:
    with db.conn() as c:
        if not c.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone():
            return None
        if role is not None:
            c.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
        if is_active is not None:
            c.execute("UPDATE users SET is_active = ? WHERE id = ?", (int(is_active), user_id))
        return _public(c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


# ---------------------------------------------------------------------------
# JWT + dependencies
# ---------------------------------------------------------------------------
def create_token(user: Dict) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["id"],
        "role": user["role"],
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


_bearer = HTTPBearer(auto_error=False)


def current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> Dict:
    """Validates the bearer token; role and status always come from the database."""
    if not creds:
        raise HTTPException(
            status_code=401, detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token.")
    user = get_user(str(payload.get("sub", "")))
    if not user or not user["is_active"]:
        raise HTTPException(status_code=401, detail="Account not found or disabled.")
    return user


def require_admin(user: Dict = Depends(current_user)) -> Dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user