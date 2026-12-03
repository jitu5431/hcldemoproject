"""End-to-end /analyze tests on the retrieval fixture corpus (classifier stubbed; it has its own tests)."""
from __future__ import annotations

import functools

import pytest
from fastapi.testclient import TestClient

import app.pipeline as pipeline
from app.api.deps import get_conn
from app.api.main import app
from app.core.db import connect
from app.retrieval import search
from tests.retrieval_fixtures import NOW, built_index  # noqa: F401  (fixture)


def _stub_cls(category, conf=0.9):
    def classify(ticket):
        return {
            "category": {"label": category, "confidence": conf, "margin": 0.5, "top3": [[category, conf]]},
            "subcategory": {"label": "x", "confidence": conf, "margin": 0.5, "top3": []},
            "priority": {"label": "P3", "confidence": 0.8, "ml_label": "P3", "rule_hits": []},
            "intent": {"label": "incident", "confidence": 0.9},
            "needs_llm_review": conf < 0.55, "model_version": "stub",
        }
    return classify


@pytest.fixture
def env(built_index, monkeypatch):  # noqa: F811
    art = built_index["artifacts"]
    monkeypatch.setattr(pipeline, "search_tickets", functools.partial(search.search_tickets, artifacts_dir=art))
    monkeypatch.setattr(pipeline, "search_kb", functools.partial(search.search_kb, artifacts_dir=art))
    monkeypatch.setattr(pipeline, "classify", _stub_cls("Email & Collaboration"))
    conn = connect(built_index["db"])
    yield conn
    conn.close()


OUTLOOK = {"title": "Outlook asks for my password over and over",
           "description": "After password expiry Outlook keeps prompting for credentials and mail will not sync. "
                          "Contact me at jane.doe@corp-example.com", "application": "Outlook"}


def test_analyze_traceable_recommendation(env):
    r = pipeline.analyze(env, OUTLOOK, role="l1_analyst", now=NOW, use_llm=False)
    assert "[EMAIL]" in r["input"]["description"]                       # redaction before anything else
    assert r["matches"][0]["ticket_id"] == "INC100001"
    rec = r["recommendation"]
    assert rec["mode"] == "extractive" and rec["status"] == "recommended"
    pack_ids = {i["source_id"] for i in r["evidence_pack"]}
    for path in rec["paths"]:
        for step in path["steps"]:
            for c in step["citations"]:                                   # FR-04: every citation traceable
                assert c["source_id"] in pack_ids
                src = next(i for i in r["evidence_pack"] if i["source_id"] == c["source_id"])
                assert c["excerpt"] in src["excerpt"]
    assert r["gate"]["decision"] in {"RECOMMEND", "VERIFY", "ESCALATE"}
    assert r["gate"]["signals"]["top_match_sim"] > 0.5


def test_acl_restricted_evidence_never_reaches_l1(env):
    q = {"title": "phishing email asking for password", "description": "fake login page credential harvesting"}
    r = pipeline.analyze(env, q, role="l1_analyst", now=NOW, use_llm=False)
    ids = {m["ticket_id"] for m in r["matches"]} | {i["source_id"] for i in r["evidence_pack"]}
    assert "INC100007" not in ids and "KB-004" not in ids
    r2 = pipeline.analyze(env, q, role="security_analyst", now=NOW, use_llm=False)
    assert "INC100007" in {m["ticket_id"] for m in r2["matches"]}


def test_vague_ticket_escalates(env, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", _stub_cls("Application", conf=0.2))
    r = pipeline.analyze(env, {"title": "not working", "description": "pls help asap"}, role="l1_analyst",
                         now=NOW, use_llm=False)
    assert r["gate"]["decision"] == "ESCALATE"
    assert r["gate"]["reasons"] and r["recommendation"]["clarifying_questions"]
    assert r["gate"]["suggested_assignment_group"]


def test_audit_and_feedback_via_api(env, built_index):  # noqa: F811
    def conn_override():
        c = connect(built_index["db"])
        try:
            yield c
        finally:
            c.close()

    app.dependency_overrides[get_conn] = conn_override
    try:
        client = TestClient(app)
        r = client.post("/analyze", json={**OUTLOOK, "role": "l1_analyst", "use_llm": False})
        assert r.status_code == 200, r.text
        run_id = r.json()["run_id"]
        fb = client.post("/feedback", json={"run_id": run_id, "target_type": "recommendation", "verdict": "useful"})
        assert fb.status_code == 200
        assert client.post("/feedback", json={"run_id": "RUN-x", "target_type": "match",
                                              "verdict": "useful"}).status_code == 404
        run = client.get(f"/runs/{run_id}").json()
        # FR-08: input, classification, evidence, recommendation, gate and reviewer decision all captured
        for key in ("input_redacted", "classification", "retrieved", "evidence_pack", "recommendation", "gate"):
            assert run[key], key
        assert run["feedback"][0]["verdict"] == "useful"
        assert "jane.doe" not in client.get("/runs/export?role=l1_analyst").text
    finally:
        app.dependency_overrides.clear()
