"""Audit trail (FR-08): every analysis run and every reviewer decision is persisted."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

VERDICTS = {"useful", "incorrect", "unresolved"}
TARGET_TYPES = {"classification", "match", "recommendation"}

_JSON_COLS = ("input_redacted", "classification", "retrieved", "evidence_pack", "recommendation", "gate", "llm_meta")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_run_id() -> str:
    return "RUN-" + uuid.uuid4().hex[:12]


def save_run(conn: sqlite3.Connection, run: dict) -> str:
    run_id = run.get("run_id") or new_run_id()
    conn.execute(
        """INSERT INTO analysis_runs (run_id, created_at, user_role, input_redacted, classification, retrieved,
               evidence_pack, recommendation, gate, llm_meta, latency_ms)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            run_id,
            run.get("created_at") or _now(),
            run["user_role"],
            *(json.dumps(run.get(c), default=str) for c in _JSON_COLS),
            run.get("latency_ms"),
        ),
    )
    conn.commit()
    return run_id


def _decode(row: sqlite3.Row) -> dict:
    d = dict(row)
    for c in _JSON_COLS:
        if d.get(c) is not None:
            d[c] = json.loads(d[c])
    return d


def get_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM analysis_runs WHERE run_id=?", (run_id,)).fetchone()
    if not row:
        return None
    run = _decode(row)
    run["feedback"] = [dict(r) for r in conn.execute(
        "SELECT * FROM feedback WHERE run_id=? ORDER BY created_at", (run_id,))]
    return run


def list_runs(conn: sqlite3.Connection, limit: int = 50, offset: int = 0) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM analysis_runs ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return [_decode(r) for r in rows]


def save_feedback(conn: sqlite3.Connection, fb: dict) -> str:
    if fb["verdict"] not in VERDICTS:
        raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
    if fb["target_type"] not in TARGET_TYPES:
        raise ValueError(f"target_type must be one of {sorted(TARGET_TYPES)}")
    if not conn.execute("SELECT 1 FROM analysis_runs WHERE run_id=?", (fb["run_id"],)).fetchone():
        raise KeyError(fb["run_id"])
    fid = "FB-" + uuid.uuid4().hex[:12]
    conn.execute(
        """INSERT INTO feedback (feedback_id, run_id, target_type, target_id, verdict, corrected_value,
               comment, reviewer, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
        (fid, fb["run_id"], fb["target_type"], fb.get("target_id"), fb["verdict"],
         fb.get("corrected_value"), fb.get("comment"), fb.get("reviewer"), _now()),
    )
    conn.commit()
    return fid
