"""Audit export (FR-08). Exports respect role clearance: evidence above the caller's clearance is withheld."""
from __future__ import annotations

import csv
import io
import json
import sqlite3

from app.audit.runs import list_runs
from app.core.config import SENSITIVITY_ORDER, clearance_for_role


def _filter_run(run: dict, clearance: int) -> dict:
    def allowed(item: dict) -> bool:
        return SENSITIVITY_ORDER.get(item.get("sensitivity", "internal"), 1) <= clearance

    run = dict(run)
    for key in ("retrieved", "evidence_pack"):
        items = run.get(key) or []
        if isinstance(items, list):
            kept = [i for i in items if allowed(i)]
            withheld = len(items) - len(kept)
            run[key] = kept + ([{"withheld": withheld, "reason": "above caller clearance"}] if withheld else [])
    return run


def export_runs(conn: sqlite3.Connection, role: str, fmt: str = "jsonl", limit: int = 10_000) -> str:
    clearance = clearance_for_role(role)
    runs = [_filter_run(r, clearance) for r in list_runs(conn, limit=limit)]
    for r in runs:
        r["feedback"] = [dict(f) for f in conn.execute("SELECT * FROM feedback WHERE run_id=?", (r["run_id"],))]
    if fmt == "jsonl":
        return "\n".join(json.dumps(r, default=str) for r in runs) + ("\n" if runs else "")
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["run_id", "created_at", "user_role", "title", "category", "category_conf", "priority",
                    "gate_decision", "gate_score", "recommendation_mode", "top_match_ids", "reviewer_verdicts"])
        for r in runs:
            cls = r.get("classification") or {}
            gate = r.get("gate") or {}
            rec = r.get("recommendation") or {}
            w.writerow([
                r["run_id"], r["created_at"], r["user_role"],
                (r.get("input_redacted") or {}).get("title", ""),
                (cls.get("category") or {}).get("label", ""),
                (cls.get("category") or {}).get("confidence", ""),
                (cls.get("priority") or {}).get("label", ""),
                gate.get("decision", ""), gate.get("score", ""), rec.get("mode", ""),
                ";".join(m.get("ticket_id", "") for m in (r.get("retrieved") or []) if "ticket_id" in m),
                ";".join(f"{f['target_type']}:{f['verdict']}" for f in r["feedback"]),
            ])
        return buf.getvalue()
    raise ValueError("fmt must be jsonl or csv")
