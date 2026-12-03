"""Hybrid ticket / KB search: SQL pre-filter + ACL -> BM25 (FTS5) + dense -> RRF -> metadata re-rank.

See docs/ARCHITECTURE.md §3.2 step 3. Access control is enforced in the SQL that defines the
candidate set, and re-checked when result rows are fetched, so rows above the caller's
clearance are never scored or returned.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from app.core.config import SENSITIVITY_ORDER, clearance_for_role, get_settings
from app.core.embeddings import ticket_text
from app.core.redaction import redact
from app.retrieval import dense
from app.retrieval.bm25 import BM25_TOP_N, bm25_kb, bm25_tickets, content_tokens, tokenize
from app.retrieval.dense import DENSE_TOP_N
from app.retrieval.fusion import RRF_K, ranks, rrf
from app.retrieval.rerank import age_days, metadata_bonus

MODES = ("bm25", "dense", "hybrid")
FILTER_KEYS = ("application", "category", "status", "assignment_group", "environment", "date_from", "date_to")
DUPLICATE_STATUSES = ("open", "in_progress")
FREE_TEXT_MAX_RESULTS = 100
MAX_SHARED_TERMS = 8

RESULT_FIELDS = (
    "ticket_id", "title", "status", "application", "category", "subcategory", "priority", "environment",
    "assignment_group", "created_at", "resolution_notes", "sensitivity",
)


# ----------------------------------------------------------------------------- helpers
def allowed_sensitivities(role: str) -> list[str]:
    clearance = clearance_for_role(role)
    return [lvl for lvl, n in SENSITIVITY_ORDER.items() if n <= clearance]


def _in_clause(col: str, values: list) -> tuple[str, list]:
    if not values:
        return "0", []
    return f"{col} IN ({', '.join('?' * len(values))})", list(values)


def candidate_where(role: str, filters: dict | None = None, alias: str = "t") -> tuple[str, list]:
    """WHERE clause (and params) defining the searchable, ACL-filtered ticket set."""
    clauses = [f"{alias}.split = 'history'"]
    params: list = []
    sql, p = _in_clause(f"{alias}.sensitivity", allowed_sensitivities(role))
    clauses.append(sql)
    params += p
    for key, value in (filters or {}).items():
        if value is None or value == "" or value == []:
            continue
        if key not in FILTER_KEYS:
            raise ValueError(f"unknown filter: {key}")
        if key == "date_from":
            clauses.append(f"{alias}.created_at >= ?")
            params.append(str(value))
        elif key == "date_to":
            v = str(value)
            clauses.append(f"{alias}.created_at <= ?")
            params.append(v + "T23:59:59" if len(v) == 10 else v)
        else:
            values = list(value) if isinstance(value, (list, tuple, set)) else [value]
            sql, p = _in_clause(f"{alias}.{key}", values)
            clauses.append(sql)
            params += p
    return " AND ".join(clauses), params


def _normalise_query(query: dict) -> dict:
    q = {k: (query.get(k) or None) for k in ("title", "description", "symptoms", "application", "environment")}
    for f in ("title", "description", "symptoms"):
        if q[f]:
            q[f] = redact(q[f])
    return q


def _lexical_text(q: dict) -> str:
    return " ".join(x for x in (q["title"], q["description"], q["symptoms"], q["application"]) if x)


def _norm_term(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def shared_terms(query_tokens: list[str], *texts: str | None) -> list[str]:
    doc = {_norm_term(t) for x in texts for t in tokenize(x)}
    return [t for t in query_tokens if _norm_term(t) in doc][:MAX_SHARED_TERMS]


def _parse_kb_refs(v) -> list:
    if not v:
        return []
    try:
        out = json.loads(v)
        return out if isinstance(out, list) else [out]
    except (TypeError, ValueError):
        return [s.strip() for s in str(v).split(",") if s.strip()]


def _fetch_rows(conn, table: str, id_col: str, ids: list[str], where: str, params: list) -> dict[str, dict]:
    if not ids:
        return {}
    alias = "t" if table == "tickets" else "k"
    ph = ", ".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT * FROM {table} {alias} WHERE {alias}.{id_col} IN ({ph}) AND {where}", [*ids, *params]
    ).fetchall()
    return {r[id_col]: dict(r) for r in rows}


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def _result_from_row(row: dict) -> dict:
    out = {f: row.get(f) for f in RESULT_FIELDS}
    out["kb_refs"] = _parse_kb_refs(row.get("kb_refs"))
    return out


# ----------------------------------------------------------------------------- tickets
def search_tickets(
    conn: sqlite3.Connection,
    query: dict,
    role: str,
    filters: dict | None = None,
    k: int = 10,
    category_hint: str | None = None,
    mode: str = "hybrid",
    now: datetime | None = None,
    rerank: bool = True,
    artifacts_dir: Path | None = None,
) -> list[dict]:
    """Rank history tickets similar to `query` (keys: title, description, symptoms, application, environment).

    `rerank=False` disables the metadata re-rank (ablation). `artifacts_dir` overrides where the dense
    matrices are read from (defaults to settings.artifacts_dir).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if k <= 0 or not _has_table(conn, "tickets"):
        return []
    s = get_settings()
    now = now or datetime.now()
    q = _normalise_query(query)
    where, params = candidate_where(role, filters)

    candidate_ids = [r[0] for r in conn.execute(f"SELECT t.ticket_id FROM tickets t WHERE {where}", params)]
    if not candidate_ids:
        return []

    # Lexical
    lex_text = _lexical_text(q)
    bm25_list: list[str] = []
    if mode in ("bm25", "hybrid") and _has_table(conn, "tickets_fts"):
        bm25_list = [i for i, _ in bm25_tickets(conn, lex_text, where, params, BM25_TOP_N)]

    # Dense (similarities over the whole candidate set; also used for explanations / dup flag)
    qvec = dense.embed_query(ticket_text(q))
    sims = dense.ticket_index(artifacts_dir).similarities(qvec, candidate_ids) if qvec is not None else {}
    dense_ranked = dense.rank_by_similarity(sims, DENSE_TOP_N)
    dense_list = [i for i, _ in dense_ranked] if mode in ("dense", "hybrid") else []

    lists = [lst for lst in (bm25_list, dense_list) if lst]
    fused = rrf(lists, RRF_K)
    if not fused:
        return []
    bm25_rank = ranks(bm25_list)
    dense_rank = ranks([i for i, _ in dense_ranked])

    rows = _fetch_rows(conn, "tickets", "ticket_id", list(fused), where, params)  # ACL re-check
    q_tokens = content_tokens(" ".join(x for x in (q["title"], q["description"], q["symptoms"]) if x))

    scored = []
    for tid, rrf_score in fused.items():
        row = rows.get(tid)
        if row is None:
            continue
        bonus, meta_reasons, flags = (
            metadata_bonus(row, q["application"], category_hint, q["environment"], now) if rerank else (0.0, [], {})
        )
        scored.append((rrf_score + bonus, rrf_score, tid, row, meta_reasons, flags))
    scored.sort(key=lambda x: (-x[0], x[2]))

    results = []
    for final, rrf_score, tid, row, meta_reasons, flags in scored[:k]:
        sim = sims.get(tid)
        terms = shared_terms(q_tokens, row.get("title"), row.get("description"), row.get("symptoms"))
        reasons: list[str] = []
        if sim is not None:
            reasons.append(f"semantic similarity {sim:.2f}")
        if tid in bm25_rank:
            reasons.append(f"keyword match rank #{bm25_rank[tid]}")
        if terms:
            reasons.append("shared terms: " + ", ".join(terms))
        reasons += meta_reasons
        same_app = bool(q["application"]) and (row.get("application") or "").lower() == q["application"].lower()
        age = age_days(row.get("created_at"), now)
        is_dup = (
            (row.get("status") or "").lower() in DUPLICATE_STATUSES
            and age is not None
            and age <= s.dup_window_days
            and sim is not None
            and sim >= s.tau_dup
            and same_app
        )
        if is_dup:
            reasons.append(
                f"possible duplicate: {row.get('status')} ticket created {age:.0f} day(s) ago, similarity {sim:.2f}"
            )
        out = _result_from_row(row)
        out.update(
            scores={
                "final": round(final, 6),
                "rrf": round(rrf_score, 6),
                "dense": round(sim, 4) if sim is not None else None,
                "bm25_rank": bm25_rank.get(tid),
                "dense_rank": dense_rank.get(tid),
            },
            reasons=reasons,
            shared_terms=terms,
            is_duplicate_candidate=bool(is_dup),
        )
        results.append(out)
    return results


# ----------------------------------------------------------------------------- KB
def search_kb(
    conn: sqlite3.Connection,
    query: dict,
    role: str,
    k: int = 3,
    category_hint: str | None = None,
    artifacts_dir: Path | None = None,
) -> list[dict]:
    """Hybrid search over approved KB articles visible to `role`."""
    if k <= 0 or not _has_table(conn, "kb_articles"):
        return []
    q = _normalise_query(query)
    sql, params = _in_clause("k.sensitivity", allowed_sensitivities(role))
    where = f"k.approved = 1 AND {sql}"
    candidate_ids = [r[0] for r in conn.execute(f"SELECT k.kb_id FROM kb_articles k WHERE {where}", params)]
    if not candidate_ids:
        return []

    bm25_list = []
    if _has_table(conn, "kb_fts"):
        bm25_list = [i for i, _ in bm25_kb(conn, _lexical_text(q), where, params, BM25_TOP_N)]
    qvec = dense.embed_query(ticket_text(q))
    sims = dense.kb_index(artifacts_dir).similarities(qvec, candidate_ids) if qvec is not None else {}
    dense_list = [i for i, _ in dense.rank_by_similarity(sims, DENSE_TOP_N)]
    fused = rrf([lst for lst in (bm25_list, dense_list) if lst], RRF_K)
    if not fused:
        return []
    bm25_rank, dense_rank = ranks(bm25_list), ranks(dense_list)
    rows = _fetch_rows(conn, "kb_articles", "kb_id", list(fused), where, params)
    q_tokens = content_tokens(" ".join(x for x in (q["title"], q["description"], q["symptoms"]) if x))

    scored = []
    for kid, rrf_score in fused.items():
        row = rows.get(kid)
        if row is None:
            continue
        # kb_articles has no created_at, so only the application/category bonuses apply
        bonus, meta_reasons, _ = metadata_bonus(row, q["application"], category_hint, None, datetime.now())
        scored.append((rrf_score + bonus, rrf_score, kid, row, meta_reasons))
    scored.sort(key=lambda x: (-x[0], x[2]))

    results = []
    for final, rrf_score, kid, row, meta_reasons in scored[:k]:
        sim = sims.get(kid)
        terms = shared_terms(q_tokens, row.get("title"), row.get("body"))
        reasons = []
        if sim is not None:
            reasons.append(f"semantic similarity {sim:.2f}")
        if kid in bm25_rank:
            reasons.append(f"keyword match rank #{bm25_rank[kid]}")
        if terms:
            reasons.append("shared terms: " + ", ".join(terms))
        reasons += meta_reasons
        results.append(
            {
                "kb_id": kid,
                "title": row.get("title"),
                "body": row.get("body"),
                "application": row.get("application"),
                "category": row.get("category"),
                "subcategory": row.get("subcategory"),
                "sensitivity": row.get("sensitivity"),
                "scores": {
                    "final": round(final, 6),
                    "rrf": round(rrf_score, 6),
                    "dense": round(sim, 4) if sim is not None else None,
                    "bm25_rank": bm25_rank.get(kid),
                    "dense_rank": dense_rank.get(kid),
                },
                "reasons": reasons,
                "shared_terms": terms,
            }
        )
    return results


# ----------------------------------------------------------------------------- free text (API)
def free_text_search(
    conn: sqlite3.Connection,
    q: str | None,
    role: str,
    filters: dict | None = None,
    limit: int = 20,
    offset: int = 0,
    artifacts_dir: Path | None = None,
    now: datetime | None = None,
) -> dict:
    """Paginated search for GET /tickets/search. Blank `q` lists filtered tickets, newest first.

    Returns {"total", "limit", "offset", "items"}; with a query, `total` is the number of hybrid matches
    (capped at FREE_TEXT_MAX_RESULTS).
    """
    limit = max(0, int(limit))
    offset = max(0, int(offset))
    if not _has_table(conn, "tickets"):
        return {"total": 0, "limit": limit, "offset": offset, "items": []}
    if q and q.strip():
        hits = search_tickets(
            conn, {"title": q}, role, filters=filters, k=FREE_TEXT_MAX_RESULTS, mode="hybrid",
            now=now, artifacts_dir=artifacts_dir,
        )
        return {"total": len(hits), "limit": limit, "offset": offset, "items": hits[offset : offset + limit]}
    where, params = candidate_where(role, filters)
    total = conn.execute(f"SELECT COUNT(*) FROM tickets t WHERE {where}", params).fetchone()[0]
    rows = conn.execute(
        f"SELECT * FROM tickets t WHERE {where} ORDER BY t.created_at DESC, t.ticket_id LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()
    items = []
    for r in rows:
        out = _result_from_row(dict(r))
        out.update(scores=None, reasons=[], shared_terms=[], is_duplicate_candidate=False)
        items.append(out)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


def get_ticket(conn: sqlite3.Connection, ticket_id: str) -> dict | None:
    """Raw ticket row (any split) with kb_refs parsed, or None. Caller enforces ACL."""
    if not _has_table(conn, "tickets"):
        return None
    r = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    if r is None:
        return None
    row = dict(r)
    row["kb_refs"] = _parse_kb_refs(row.get("kb_refs"))
    return row


def can_view(role: str, sensitivity: str | None) -> bool:
    level = SENSITIVITY_ORDER.get(sensitivity or "internal")
    return level is not None and level <= clearance_for_role(role)
