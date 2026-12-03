"""Shared FastAPI dependencies."""
from __future__ import annotations

from app.core.config import get_settings
from app.core.db import connect, init_db


def get_conn():
    """One SQLite connection per request; schema is ensured (idempotent)."""
    conn = connect(get_settings().db_path)
    init_db(conn)
    try:
        yield conn
    finally:
        conn.close()
