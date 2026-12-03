"""SQLite schema and connection helpers (see docs/ARCHITECTURE.md §3.3)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from app.core.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    symptoms TEXT,
    application TEXT,
    affected_service TEXT,
    environment TEXT,
    category TEXT,
    subcategory TEXT,
    priority TEXT,
    intent TEXT,
    status TEXT,
    assignment_group TEXT,
    created_at TEXT,
    resolved_at TEXT,
    resolution_notes TEXT,
    root_cause TEXT,
    kb_refs TEXT,              -- JSON list
    cluster_id TEXT,           -- gold duplicate group (evaluation only)
    sensitivity TEXT NOT NULL DEFAULT 'internal',
    split TEXT NOT NULL DEFAULT 'history',   -- history | val | test
    is_synthetic INTEGER NOT NULL DEFAULT 1,
    label_source TEXT NOT NULL DEFAULT 'generated',
    hard_case TEXT             -- decoy | vague | conflicting | out_of_scope | near_priority | NULL
);

CREATE TABLE IF NOT EXISTS kb_articles (
    kb_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    application TEXT,
    category TEXT,
    subcategory TEXT,
    approved INTEGER NOT NULL DEFAULT 1,
    sensitivity TEXT NOT NULL DEFAULT 'internal',
    is_synthetic INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    user_role TEXT NOT NULL,
    input_redacted TEXT NOT NULL,     -- JSON
    classification TEXT,              -- JSON
    retrieved TEXT,                   -- JSON
    evidence_pack TEXT,               -- JSON
    recommendation TEXT,              -- JSON
    gate TEXT,                        -- JSON
    llm_meta TEXT,                    -- JSON
    latency_ms INTEGER
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id),
    target_type TEXT NOT NULL,        -- classification | match | recommendation
    target_id TEXT,
    verdict TEXT NOT NULL,            -- useful | incorrect | unresolved
    corrected_value TEXT,
    comment TEXT,
    reviewer TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tickets_split ON tickets(split);
CREATE INDEX IF NOT EXISTS idx_tickets_app ON tickets(application);
CREATE INDEX IF NOT EXISTS idx_feedback_run ON feedback(run_id);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or get_settings().db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


@contextmanager
def session(db_path: Path | None = None):
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()
