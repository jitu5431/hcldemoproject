"""Build the retrieval index (docs/ARCHITECTURE.md §4 step 3).

1. (Re)load `tickets.csv` and `kb.jsonl` into SQLite, replacing existing rows and redacting
   free-text fields at load time.
2. Build FTS5 tables: `tickets_fts` (history tickets) and `kb_fts` (approved KB).
3. Embed history tickets (`ticket_text`) and approved KB with MiniLM and write
   `ticket_emb.npy` / `ticket_ids.json` / `kb_emb.npy` / `kb_ids.json` to the artifacts dir.

Run: `uv run python -m app.retrieval.index_build [--db PATH] [--data-dir DIR] [--artifacts DIR]`
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.db import connect, init_db
from app.core.embeddings import embed, ticket_text
from app.core.redaction import redact

TICKET_COLUMNS = [
    "ticket_id", "title", "description", "symptoms", "application", "affected_service", "environment",
    "category", "subcategory", "priority", "intent", "status", "assignment_group", "created_at",
    "resolved_at", "resolution_notes", "root_cause", "kb_refs", "cluster_id", "sensitivity", "split",
    "is_synthetic", "label_source", "hard_case",
]
KB_COLUMNS = ["kb_id", "title", "body", "application", "category", "subcategory", "approved", "sensitivity", "is_synthetic"]
TICKET_REDACT_FIELDS = ("title", "description", "symptoms", "resolution_notes")
KB_REDACT_FIELDS = ("title", "body")

TICKETS_FTS_DDL = (
    "CREATE VIRTUAL TABLE tickets_fts USING fts5("
    "ticket_id UNINDEXED, title, description, symptoms, application, tokenize='porter unicode61')"
)
KB_FTS_DDL = "CREATE VIRTUAL TABLE kb_fts USING fts5(kb_id UNINDEXED, title, body, tokenize='porter unicode61')"

TICKET_EMB_FILE, TICKET_IDS_FILE = "ticket_emb.npy", "ticket_ids.json"
KB_EMB_FILE, KB_IDS_FILE = "kb_emb.npy", "kb_ids.json"


def _none_if_blank(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    s = str(v)
    return s if s.strip() != "" else None


def _as_int(v, default: int) -> int:
    v = _none_if_blank(v)
    if v is None:
        return default
    if isinstance(v, str) and v.strip().lower() in {"true", "false"}:
        return int(v.strip().lower() == "true")
    return int(float(v))


def load_tickets(conn: sqlite3.Connection, csv_path: Path) -> int:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    rows = []
    for rec in df.to_dict(orient="records"):
        r = {c: _none_if_blank(rec.get(c)) for c in TICKET_COLUMNS}
        for f in TICKET_REDACT_FIELDS:
            if r[f] is not None:
                r[f] = redact(r[f])
        r["title"] = r["title"] or ""
        r["description"] = r["description"] or ""
        r["kb_refs"] = r["kb_refs"] or "[]"
        r["sensitivity"] = r["sensitivity"] or "internal"
        r["split"] = r["split"] or "history"
        r["is_synthetic"] = _as_int(rec.get("is_synthetic"), 1)
        r["label_source"] = r["label_source"] or "generated"
        rows.append(r)
    conn.execute("DELETE FROM tickets")
    cols = ", ".join(TICKET_COLUMNS)
    ph = ", ".join(f":{c}" for c in TICKET_COLUMNS)
    conn.executemany(f"INSERT INTO tickets ({cols}) VALUES ({ph})", rows)
    return len(rows)


def load_kb(conn: sqlite3.Connection, jsonl_path: Path) -> int:
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            r = {c: _none_if_blank(rec.get(c)) for c in KB_COLUMNS}
            for fld in KB_REDACT_FIELDS:
                r[fld] = redact(r[fld] or "")
            r["approved"] = _as_int(rec.get("approved"), 1) if not isinstance(rec.get("approved"), bool) else int(rec["approved"])
            r["sensitivity"] = r["sensitivity"] or "internal"
            r["is_synthetic"] = _as_int(rec.get("is_synthetic"), 1) if not isinstance(rec.get("is_synthetic"), bool) else int(rec["is_synthetic"])
            rows.append(r)
    conn.execute("DELETE FROM kb_articles")
    cols = ", ".join(KB_COLUMNS)
    ph = ", ".join(f":{c}" for c in KB_COLUMNS)
    conn.executemany(f"INSERT INTO kb_articles ({cols}) VALUES ({ph})", rows)
    return len(rows)


def build_fts(conn: sqlite3.Connection) -> tuple[int, int]:
    conn.execute("DROP TABLE IF EXISTS tickets_fts")
    conn.execute(TICKETS_FTS_DDL)
    conn.execute(
        "INSERT INTO tickets_fts (ticket_id, title, description, symptoms, application) "
        "SELECT ticket_id, title, description, COALESCE(symptoms, ''), COALESCE(application, '') "
        "FROM tickets WHERE split = 'history'"
    )
    conn.execute("DROP TABLE IF EXISTS kb_fts")
    conn.execute(KB_FTS_DDL)
    conn.execute("INSERT INTO kb_fts (kb_id, title, body) SELECT kb_id, title, body FROM kb_articles WHERE approved = 1")
    n_t = conn.execute("SELECT COUNT(*) FROM tickets_fts").fetchone()[0]
    n_k = conn.execute("SELECT COUNT(*) FROM kb_fts").fetchone()[0]
    return n_t, n_k


def kb_text(a: dict) -> str:
    return ". ".join(p for p in [a.get("title") or "", a.get("body") or ""] if p.strip())


def build_embeddings(conn: sqlite3.Connection, artifacts_dir: Path) -> tuple[int, int]:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tickets = [dict(r) for r in conn.execute("SELECT * FROM tickets WHERE split = 'history' ORDER BY ticket_id")]
    t_emb = embed([ticket_text(t) for t in tickets])
    np.save(artifacts_dir / TICKET_EMB_FILE, t_emb)
    (artifacts_dir / TICKET_IDS_FILE).write_text(json.dumps([t["ticket_id"] for t in tickets]))

    kb = [dict(r) for r in conn.execute("SELECT * FROM kb_articles WHERE approved = 1 ORDER BY kb_id")]
    k_emb = embed([kb_text(a) for a in kb])
    np.save(artifacts_dir / KB_EMB_FILE, k_emb)
    (artifacts_dir / KB_IDS_FILE).write_text(json.dumps([a["kb_id"] for a in kb]))
    return len(tickets), len(kb)


def build_index(
    db_path: Path | None = None,
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    tickets_csv: Path | None = None,
    kb_jsonl: Path | None = None,
) -> dict:
    """Full rebuild. All paths default to `get_settings()`. Returns row counts."""
    s = get_settings()
    data_dir = Path(data_dir or s.processed_dir)
    artifacts_dir = Path(artifacts_dir or s.artifacts_dir)
    tickets_csv = Path(tickets_csv or data_dir / "tickets.csv")
    kb_jsonl = Path(kb_jsonl or data_dir / "kb.jsonl")

    t0 = time.perf_counter()
    conn = connect(db_path)
    try:
        init_db(conn)
        stats: dict = {}
        stats["tickets"] = load_tickets(conn, tickets_csv) if tickets_csv.exists() else 0
        stats["kb_articles"] = load_kb(conn, kb_jsonl) if kb_jsonl.exists() else 0
        stats["tickets_fts"], stats["kb_fts"] = build_fts(conn)
        conn.commit()
        stats["ticket_embeddings"], stats["kb_embeddings"] = build_embeddings(conn, artifacts_dir)
    finally:
        conn.close()
    from app.retrieval import dense

    dense.clear_cache()
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--artifacts", type=Path, default=None)
    a = p.parse_args(argv)
    data_dir = a.data_dir or get_settings().processed_dir
    if not (Path(data_dir) / "tickets.csv").exists():
        raise SystemExit(f"{data_dir}/tickets.csv not found - generate the dataset first.")
    stats = build_index(db_path=a.db, data_dir=a.data_dir, artifacts_dir=a.artifacts)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
