"""Lexical retrieval via SQLite FTS5 `bm25()`, plus shared tokenisation helpers."""
from __future__ import annotations

import re
import sqlite3

BM25_TOP_N = 50
MAX_QUERY_TOKENS = 40
# FTS5 column weights for bm25(tickets_fts, ticket_id, title, description, symptoms, application)
TICKET_BM25_WEIGHTS = (0.0, 2.0, 1.0, 1.0, 0.5)
KB_BM25_WEIGHTS = (0.0, 2.0, 1.0)  # kb_id, title, body

STOPWORDS = frozenset(
    """
    a an the and or but if then else of to in on at by for with from into onto over under is are was were be been
    being am do does did doing have has had having i me my we our you your he she it its they them their this that
    these those there here what which who whom when where why how all any both each few more most other some such
    no nor not only own same so than too very can will just should now also again once please pls thanks thank hi
    hello team user users getting get gets got unable cannot cant can't im i'm ive it's dont don't doesnt doesn't
    since after before while still issue issues problem problems help need needs needed trying tried keep keeps
    """.split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str | None) -> list[str]:
    """Lower-case alphanumeric tokens (len >= 2), stopwords removed, order kept, duplicates kept."""
    if not text:
        return []
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in STOPWORDS]


def content_tokens(text: str | None) -> list[str]:
    """Distinct content tokens in first-seen order."""
    seen: dict[str, None] = {}
    for t in tokenize(text):
        seen.setdefault(t, None)
    return list(seen)


def build_match_query(text: str, max_tokens: int = MAX_QUERY_TOKENS) -> str | None:
    """Safe FTS5 MATCH expression: distinct tokens, each double-quoted, OR-ed. None if no tokens.

    Tokens are [a-z0-9]+ only, and each is quoted (with any '"' doubled), so FTS operators such as
    NEAR, AND, '*', ':' or '-' in user input cannot change the query syntax.
    """
    toks = content_tokens(text)[:max_tokens]
    if not toks:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)


def bm25_tickets(
    conn: sqlite3.Connection,
    text: str,
    where_sql: str,
    params: list,
    top_n: int = BM25_TOP_N,
) -> list[tuple[str, float]]:
    """Rank candidate tickets (t.* satisfying `where_sql`) by BM25. Returns [(ticket_id, bm25)] best first.

    FTS5's bm25() is lower-is-better; we return it negated (higher-is-better).
    """
    match = build_match_query(text)
    if match is None:
        return []
    w = ", ".join(str(x) for x in TICKET_BM25_WEIGHTS)
    sql = (
        f"SELECT f.ticket_id AS id, bm25(tickets_fts, {w}) AS s "
        "FROM tickets_fts f JOIN tickets t ON t.ticket_id = f.ticket_id "
        f"WHERE tickets_fts MATCH ? AND {where_sql} ORDER BY s LIMIT ?"
    )
    try:
        rows = conn.execute(sql, [match, *params, top_n]).fetchall()
    except sqlite3.OperationalError:  # index not built yet
        return []
    return [(r[0], -float(r[1])) for r in rows]


def bm25_kb(
    conn: sqlite3.Connection,
    text: str,
    where_sql: str,
    params: list,
    top_n: int = BM25_TOP_N,
) -> list[tuple[str, float]]:
    match = build_match_query(text)
    if match is None:
        return []
    w = ", ".join(str(x) for x in KB_BM25_WEIGHTS)
    sql = (
        f"SELECT f.kb_id AS id, bm25(kb_fts, {w}) AS s "
        "FROM kb_fts f JOIN kb_articles k ON k.kb_id = f.kb_id "
        f"WHERE kb_fts MATCH ? AND {where_sql} ORDER BY s LIMIT ?"
    )
    try:
        rows = conn.execute(sql, [match, *params, top_n]).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(r[0], -float(r[1])) for r in rows]
