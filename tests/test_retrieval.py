import json

import numpy as np
import pytest

from app.core.db import connect, init_db
from app.retrieval.bm25 import build_match_query
from app.retrieval.fusion import rrf
from app.retrieval.search import free_text_search, search_kb, search_tickets
from tests.retrieval_fixtures import NOW, built_index  # noqa: F401  (fixture)

RESTRICTED_ID = "INC100007"


@pytest.fixture
def conn(built_index):  # noqa: F811
    c = connect(built_index["db"])
    yield c
    c.close()


def _search(conn, built_index, query, role="l1_analyst", **kw):  # noqa: F811
    kw.setdefault("now", NOW)
    return search_tickets(conn, query, role, artifacts_dir=built_index["artifacts"], **kw)


# ---------------------------------------------------------------- index build
def test_index_counts(built_index, conn):  # noqa: F811
    s = built_index["stats"]
    assert s["tickets"] == 14 and s["kb_articles"] == 4
    assert s["tickets_fts"] == 12  # history only
    assert s["kb_fts"] == 3  # approved only
    assert s["ticket_embeddings"] == 12 and s["kb_embeddings"] == 3
    ids = json.loads((built_index["artifacts"] / "ticket_ids.json").read_text())
    emb = np.load(built_index["artifacts"] / "ticket_emb.npy")
    assert emb.shape == (12, 384) and len(ids) == 12 and "INC200001" not in ids


def test_redaction_applied_at_load(conn):
    row = conn.execute("SELECT description, resolution_notes FROM tickets WHERE ticket_id = ?", (RESTRICTED_ID,)).fetchone()
    assert "555-123-4567" not in row["description"] and "[PHONE]" in row["description"]
    assert "Leaked123" not in row["resolution_notes"]
    notes = conn.execute("SELECT resolution_notes FROM tickets WHERE ticket_id='INC100001'").fetchone()[0]
    assert "help@corp.com" not in notes and "[EMAIL]" in notes


def test_rebuild_replaces_rows(built_index):  # noqa: F811
    from app.retrieval.index_build import build_index

    stats = build_index(db_path=built_index["db"], data_dir=built_index["root"] / "data",
                        artifacts_dir=built_index["artifacts"])
    assert stats["tickets"] == 14 and stats["tickets_fts"] == 12


# ---------------------------------------------------------------- units
def test_match_query_is_safe():
    q = build_match_query('NEAR(a b) "quoted" OR col:val -x * AND')
    assert q is not None
    for part in q.split(" OR "):
        assert part.startswith('"') and part.endswith('"')
    assert build_match_query("the and of") is None
    assert build_match_query("") is None


def test_rrf():
    s = rrf([["a", "b"], ["b", "c"]], k=60)
    assert s["b"] > s["a"] > s["c"]
    assert s["a"] == pytest.approx(1 / 61)


# ---------------------------------------------------------------- ACL
@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_acl_never_leaks_restricted_to_l1(conn, built_index, mode):  # noqa: F811
    q = {"title": "Suspicious password phishing email received",
         "description": "fake login page credential harvesting", "application": "Outlook"}
    res = _search(conn, built_index, q, role="l1_analyst", k=50, mode=mode)
    assert res, "expected some non-restricted results"
    assert RESTRICTED_ID not in {r["ticket_id"] for r in res}
    assert all(r["sensitivity"] != "restricted" for r in res)
    hi = _search(conn, built_index, q, role="security_analyst", k=50, mode=mode)
    assert hi[0]["ticket_id"] == RESTRICTED_ID


def test_unknown_role_sees_public_only(conn, built_index):  # noqa: F811
    assert _search(conn, built_index, {"title": "password expired"}, role="intern", k=50) == []


def test_acl_free_text_and_kb(conn, built_index):  # noqa: F811
    page = free_text_search(conn, "phishing password", "l1_analyst", artifacts_dir=built_index["artifacts"], limit=100)
    assert RESTRICTED_ID not in {r["ticket_id"] for r in page["items"]}
    browse = free_text_search(conn, "", "l1_analyst", limit=100)
    assert browse["total"] == 11 and RESTRICTED_ID not in {r["ticket_id"] for r in browse["items"]}
    kb = search_kb(conn, {"title": "phishing password playbook"}, "l1_analyst", k=10,
                   artifacts_dir=built_index["artifacts"])
    ids = {a["kb_id"] for a in kb}
    assert "KB-004" not in ids and "KB-003" not in ids  # restricted / unapproved
    kb_sec = search_kb(conn, {"title": "phishing password playbook"}, "security_analyst", k=10,
                       artifacts_dir=built_index["artifacts"])
    assert kb_sec[0]["kb_id"] == "KB-004" and "KB-003" not in {a["kb_id"] for a in kb_sec}


# ---------------------------------------------------------------- filters
def test_filters(conn, built_index):  # noqa: F811
    q = {"title": "password expired cannot connect"}
    res = _search(conn, built_index, q, filters={"application": "GlobalProtect VPN"}, k=20)
    assert res and all(r["application"] == "GlobalProtect VPN" for r in res)
    res = _search(conn, built_index, q, filters={"category": ["Network"], "status": "closed"}, k=20)
    assert [r["ticket_id"] for r in res] == ["INC100012"]
    res = _search(conn, built_index, q, filters={"environment": "dev"}, k=20)
    assert [r["ticket_id"] for r in res] == ["INC100010"]
    res = _search(conn, built_index, q, filters={"date_from": "2026-11-01", "date_to": "2026-11-25"}, k=20)
    assert [r["ticket_id"] for r in res] == ["INC100004"]
    res = _search(conn, built_index, q, filters={"assignment_group": "Nobody"}, k=20)
    assert res == []
    with pytest.raises(ValueError):
        _search(conn, built_index, q, filters={"bogus": 1})


# ---------------------------------------------------------------- ranking quality
def test_hybrid_ranks_paraphrase_over_decoy(conn, built_index):  # noqa: F811
    q = {"title": "Mail app asks for my credentials again and again",
         "description": "Since my password expired the mail client prompts for the password repeatedly.",
         "application": "Outlook", "environment": "prod"}
    res = _search(conn, built_index, q, k=5, mode="hybrid", category_hint="Email & Collaboration")
    assert res[0]["ticket_id"] == "INC100001"
    top = res[0]
    assert top["scores"]["final"] >= top["scores"]["rrf"] > 0
    assert any(r.startswith("same application: Outlook") for r in top["reasons"])
    assert any(r.startswith("semantic similarity") for r in top["reasons"])
    assert "password" in top["shared_terms"]
    assert top["kb_refs"] == ["KB-001"]
    assert set(top) >= {"ticket_id", "title", "status", "application", "category", "subcategory", "priority",
                        "environment", "assignment_group", "created_at", "resolution_notes", "kb_refs",
                        "sensitivity", "scores", "reasons", "shared_terms", "is_duplicate_candidate"}
    assert set(top["scores"]) == {"final", "rrf", "dense", "bm25_rank", "dense_rank"}
    # the VPN decoy shares "password expired" but must rank below the true match
    ids = [r["ticket_id"] for r in res]
    if "INC100002" in ids:
        assert ids.index("INC100002") > ids.index("INC100001")


def test_modes_return_results(conn, built_index):  # noqa: F811
    q = {"title": "SAP transactions extremely slow", "application": "SAP ERP"}
    for mode in ("bm25", "dense", "hybrid"):
        res = _search(conn, built_index, q, k=3, mode=mode)
        assert res[0]["ticket_id"] == "INC100004", mode
    with pytest.raises(ValueError):
        _search(conn, built_index, q, mode="nope")


# ---------------------------------------------------------------- duplicates
def test_duplicate_flag(conn, built_index):  # noqa: F811
    q = {"title": "Microsoft Teams crashes on startup after update",
         "description": "Teams desktop app crashes immediately on launch since the latest update was installed.",
         "application": "Microsoft Teams"}
    res = _search(conn, built_index, q, k=5)
    top = res[0]
    assert top["ticket_id"] == "INC100008" and top["is_duplicate_candidate"] is True
    assert any(r.startswith("possible duplicate") for r in top["reasons"])
    assert not any(r["is_duplicate_candidate"] for r in res[1:])
    # outside the window -> not a duplicate
    from datetime import timedelta
    later = _search(conn, built_index, q, k=1, now=NOW + timedelta(days=30))
    assert later[0]["ticket_id"] == "INC100008" and later[0]["is_duplicate_candidate"] is False
    # different application -> not a duplicate
    other = _search(conn, built_index, {**q, "application": "Outlook"}, k=5)
    assert not any(r["is_duplicate_candidate"] for r in other)


# ---------------------------------------------------------------- KB + empty index
def test_search_kb(conn, built_index):  # noqa: F811
    res = search_kb(conn, {"title": "Outlook keeps asking for password", "application": "Outlook"}, "l1_analyst",
                    k=3, artifacts_dir=built_index["artifacts"])
    assert res[0]["kb_id"] == "KB-001"
    assert {"kb_id", "title", "body", "scores", "reasons"} <= set(res[0])


def test_empty_index_is_graceful(tmp_path):
    c = connect(tmp_path / "empty.db")
    init_db(c)
    q = {"title": "anything at all"}
    assert search_tickets(c, q, "l1_analyst", artifacts_dir=tmp_path / "none") == []
    assert search_kb(c, q, "l1_analyst", artifacts_dir=tmp_path / "none") == []
    assert free_text_search(c, "x", "l1_analyst", artifacts_dir=tmp_path / "none")["items"] == []
    c.close()
    bare = connect(tmp_path / "bare.db")  # no schema at all
    assert search_tickets(bare, q, "l1_analyst", artifacts_dir=tmp_path / "none") == []
    bare.close()


# ---------------------------------------------------------------- eval harness smoke test
def test_eval_retrieval_runs(built_index):  # noqa: F811
    from eval.eval_retrieval import evaluate

    res = evaluate("val", built_index["db"], built_index["artifacts"])
    assert res["n_queries"] == 2
    h = res["overall"]["hybrid"]
    assert h["recall@10"] == 1.0 and h["mrr"] == 1.0 and h["decoy_rate"] == 0.0
    assert set(res["by_hard_case"]["hybrid"]) == {"decoy", "none"}
