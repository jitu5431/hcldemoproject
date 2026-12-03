"""Tests for the analyst UI: ui/api_client.py against httpx.MockTransport, and a headless
Streamlit AppTest run of ui/streamlit_app.py with the API mocked and with the API unreachable."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import httpx
import pytest

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
sys.path.insert(0, str(UI_DIR))
import api_client  # noqa: E402
from api_client import ApiClient, ApiError  # noqa: E402

# ----------------------------------------------------------------------------- fake API
TAXONOMY = {
    "categories": {"Network": ["VPN", "WiFi"], "Email & Collaboration": ["Outlook"]},
    "priorities": {"P1": "x", "P2": "x", "P3": "x", "P4": "x"},
    "applications": ["GlobalProtect VPN", "Outlook"],
    "environments": ["prod", "uat", "dev"],
    "assignment_groups": ["Network Ops", "Messaging Team"],
}

MATCH = {
    "ticket_id": "INC0001", "title": "VPN drops after connect", "status": "resolved",
    "application": "GlobalProtect VPN", "category": "Network", "subcategory": "VPN", "priority": "P3",
    "environment": "prod", "assignment_group": "Network Ops", "created_at": "2026-01-02T10:00:00",
    "resolution_notes": "1. Reset VPN profile. 2. Reinstall client.", "kb_refs": ["KB001"],
    "sensitivity": "internal",
    "scores": {"final": 0.81, "rrf": 0.03, "dense": 0.78, "bm25_rank": 1, "dense_rank": 2},
    "reasons": ["same application", "dense similarity 0.78"], "shared_terms": ["vpn", "drops"],
    "is_duplicate_candidate": True,
}


def analyze_result(decision: str = "RECOMMEND", status: str = "recommended") -> dict:
    path = {"title": "Resolution used in INC0001", "applies_when": "Symptoms match",
            "steps": [{"action": "Reset VPN profile",
                       "citations": [{"source_id": "INC0001", "excerpt": "Reset VPN profile",
                                      "reason": "Step taken in resolved ticket INC0001"}]}],
            "supporting_ids": ["INC0001"], "kb_reference": {"source_id": "KB001", "title": "VPN guide"}}
    return {
        "run_id": "RUN-abc123",
        "input": {"title": "VPN drops"},
        "classification": {
            "category": {"label": "Network", "confidence": 0.91, "margin": 0.6,
                         "top3": [{"label": "Network", "confidence": 0.91}, {"label": "Access", "confidence": 0.05}]},
            "subcategory": {"label": "VPN", "confidence": 0.88, "margin": 0.5, "top3": [["VPN", 0.88], ["WiFi", 0.1]]},
            "priority": {"label": "P2", "confidence": 0.7, "ml_label": "P3",
                         "rule_hits": [{"rule_id": "many_users", "reason": "multiple users affected"}]},
            "intent": {"label": "incident", "confidence": 0.95},
            "needs_llm_review": decision != "RECOMMEND", "model_version": "test-1",
        },
        "matches": [MATCH],
        "possible_duplicates": ["INC0001"],
        "evidence_pack": [{"source_id": "INC0001", "source_type": "ticket", "title": "VPN drops",
                           "similarity": 0.78, "excerpt": "1. Reset VPN profile."}],
        "recommendation": {"status": status, "mode": "extractive", "groups": [],
                           "paths": [path, {**path, "title": "Alt path"}] if status == "conflicting_evidence" else [path],
                           "clarifying_questions": ["Which application?"] if decision == "ESCALATE" else []},
        "gate": {"decision": decision, "score": 0.77,
                 "signals": {"cls_conf": 0.91, "top_match_sim": 0.78, "evidence_agreement": 1.0, "citation_validity": 1.0},
                 "reasons": ["Combined confidence 0.77 >= 0.70"], "suggested_assignment_group": "Network Ops"},
        "llm_meta": {"used": False, "reason": "LLM disabled"},
        "latency_ms": 123,
    }


class FakeApi:
    """Records requests; routes them to canned responses."""

    def __init__(self, decision: str = "RECOMMEND", status: str = "recommended"):
        self.requests: list[httpx.Request] = []
        self.decision, self.status = decision, status

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        p = req.url.path
        if p == "/health":
            return httpx.Response(200, json={"status": "ok", "db_exists": True, "llm_enabled": False})
        if p == "/taxonomy":
            return httpx.Response(200, json=TAXONOMY)
        if p == "/analyze":
            body = json.loads(req.content)
            if len(body.get("title", "")) < 3:
                return httpx.Response(422, json={"detail": [{"loc": ["body", "title"], "msg": "too short"}]})
            return httpx.Response(200, json=analyze_result(self.decision, self.status))
        if p == "/feedback":
            body = json.loads(req.content)
            if body["run_id"] == "RUN-missing":
                return httpx.Response(404, json={"detail": "run RUN-missing not found"})
            return httpx.Response(200, json={"feedback_id": "FB-1"})
        if p == "/tickets/search":
            return httpx.Response(200, json={"total": 1, "results": [MATCH]})
        if p == "/tickets/INC0001":
            return httpx.Response(200, json={**MATCH, "description": "VPN drops"})
        if p == "/tickets/SEC0001":
            return httpx.Response(403, json={"detail": "restricted"})
        if p == "/runs":
            return httpx.Response(200, json=[{"run_id": "RUN-abc123", "created_at": "2026-12-01T10:00:00",
                                              "user_role": "l1_analyst", "title": "VPN drops", "decision": "RECOMMEND"}])
        if p == "/runs/export":
            fmt = req.url.params.get("format")
            return httpx.Response(200, text="run_id\nRUN-abc123\n" if fmt == "csv" else '{"run_id": "RUN-abc123"}\n')
        if p == "/runs/RUN-abc123":
            r = analyze_result()
            return httpx.Response(200, json={"run_id": "RUN-abc123", "created_at": "2026-12-01T10:00:00",
                                             "user_role": "l1_analyst", "input_redacted": r["input"],
                                             "classification": r["classification"], "retrieved": [MATCH],
                                             "evidence_pack": r["evidence_pack"], "recommendation": r["recommendation"],
                                             "gate": r["gate"], "llm_meta": r["llm_meta"], "latency_ms": 123,
                                             "feedback": []})
        if p == "/boom":
            return httpx.Response(500, text="Internal Server Error")
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def fake():
    return FakeApi()


@pytest.fixture
def client(fake):
    return ApiClient("http://api.test", transport=httpx.MockTransport(fake))


# ----------------------------------------------------------------------------- client unit tests
def test_base_url_from_env(monkeypatch):
    monkeypatch.setenv("API_URL", "http://example:9000/")
    assert ApiClient().base_url == "http://example:9000"
    monkeypatch.delenv("API_URL")
    assert ApiClient().base_url == api_client.DEFAULT_API_URL


def test_analyze_sends_role_filters_and_llm(client, fake):
    res = client.analyze({"title": "VPN drops", "description": "drops often", "symptoms": "", "application": None},
                         role="l2_engineer", filters={"application": "GlobalProtect VPN", "status": ""}, use_llm=False)
    assert res["gate"]["decision"] == "RECOMMEND"
    body = json.loads(fake.requests[-1].content)
    assert fake.requests[-1].method == "POST"
    assert body["role"] == "l2_engineer" and body["use_llm"] is False
    assert body["filters"] == {"application": "GlobalProtect VPN"}
    assert "symptoms" not in body and "application" not in body


def test_analyze_validation_error_is_readable(client):
    with pytest.raises(ApiError) as ei:
        client.analyze({"title": "x", "description": "abc"}, role="l1_analyst")
    assert ei.value.status == 422 and "title: too short" in str(ei.value)


def test_feedback(client, fake):
    assert client.feedback("RUN-abc123", "match", "useful", target_id="INC0001", comment="good")["feedback_id"]
    body = json.loads(fake.requests[-1].content)
    assert body == {"run_id": "RUN-abc123", "target_type": "match", "verdict": "useful",
                    "target_id": "INC0001", "comment": "good"}
    with pytest.raises(ApiError) as ei:
        client.feedback("RUN-missing", "recommendation", "incorrect")
    assert ei.value.status == 404 and "not found" in str(ei.value).lower()


def test_search_params_and_ticket_detail(client, fake):
    resp = client.search("vpn", role="security_analyst", filters={"category": "Network", "environment": None,
                                                                   "date_from": "2026-01-01"}, limit=10)
    assert resp["results"][0]["ticket_id"] == "INC0001"
    params = dict(fake.requests[-1].url.params)
    assert params == {"q": "vpn", "role": "security_analyst", "limit": "10", "offset": "0",
                      "category": "Network", "date_from": "2026-01-01"}
    assert client.ticket("INC0001", "l1_analyst")["ticket_id"] == "INC0001"
    assert fake.requests[-1].url.params["role"] == "l1_analyst"
    with pytest.raises(ApiError) as ei:
        client.ticket("SEC0001", "l1_analyst")
    assert ei.value.status == 403 and "restricted for your role" in str(ei.value).lower()


def test_runs_detail_and_export(client, fake):
    assert client.runs()[0]["run_id"] == "RUN-abc123"
    assert client.run("RUN-abc123")["gate"]["decision"] == "RECOMMEND"
    assert client.export_runs("l2_engineer", "csv").startswith("run_id")
    assert dict(fake.requests[-1].url.params) == {"role": "l2_engineer", "format": "csv"}
    assert "RUN-abc123" in client.export_runs("l1_analyst", "jsonl")
    with pytest.raises(ApiError) as ei:
        client.run("RUN-nope")
    assert ei.value.status == 404


def test_server_error_and_non_json(client):
    with pytest.raises(ApiError) as ei:
        client._request("GET", "/boom")
    assert ei.value.status == 500 and "500" in str(ei.value)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_unreachable_api_raises_friendly_error():
    c = ApiClient(f"http://127.0.0.1:{_free_port()}", timeout=2)
    with pytest.raises(ApiError) as ei:
        c.health()
    assert ei.value.unreachable and "not reachable" in str(ei.value)


def test_timeout_is_friendly():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)
    c = ApiClient("http://api.test", transport=httpx.MockTransport(handler))
    with pytest.raises(ApiError) as ei:
        c.health()
    assert ei.value.unreachable and "timed out" in str(ei.value)


# ----------------------------------------------------------------------------- Streamlit AppTest
APP = str(UI_DIR / "streamlit_app.py")


@pytest.fixture
def apptest_factory(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    def make(fake: FakeApi | None):
        st.cache_resource.clear()
        st.cache_data.clear()
        if fake is None:
            monkeypatch.setenv("API_URL", f"http://127.0.0.1:{_free_port()}")
        else:
            orig = ApiClient.__init__

            def patched(self, base_url=None, timeout=60.0, transport=None):
                orig(self, "http://api.test", timeout, httpx.MockTransport(fake))
            monkeypatch.setattr(api_client.ApiClient, "__init__", patched)
        return AppTest.from_file(APP, default_timeout=30)
    yield make
    st.cache_resource.clear()
    st.cache_data.clear()


def _all_text(at) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.error] + [e.value for e in at.warning]
    parts += [e.value for e in at.success] + [e.value for e in at.info] + [e.value for e in at.caption]
    return "\n".join(str(p) for p in parts)


def test_app_loads_when_api_unreachable(apptest_factory):
    at = apptest_factory(None).run()
    assert not at.exception
    assert any("not reachable" in e.value for e in at.error)
    for page in ("Search tickets", "Audit log"):
        at.sidebar.radio(key="nav").set_value(page).run()
        assert not at.exception


@pytest.mark.parametrize("decision,status", [("RECOMMEND", "recommended"), ("VERIFY", "recommended"),
                                             ("ESCALATE", "conflicting_evidence")])
def test_app_analyze_flow_with_mocked_api(apptest_factory, decision, status):
    fake = FakeApi(decision, status)
    at = apptest_factory(fake).run()
    assert not at.exception
    at.selectbox(key="sample_choice").set_value("VPN connects then drops (clean)").run()
    assert at.text_input(key="f_title").value.startswith("GlobalProtect")
    at.button(key="FormSubmitter:analyze_form-Analyze").click().run()
    assert not at.exception, at.exception
    text = _all_text(at)
    assert decision in text and "RUN-abc123" in text and "INC0001" in text
    if status == "conflicting_evidence":
        assert "conflicting" in text.lower()

    # feedback on the recommendation: result must persist across the rerun, POST /feedback sent
    at.button(key="fbb:RUN-abc123:recommendation:-:useful").click().run()
    assert not at.exception
    fb = [r for r in fake.requests if r.url.path == "/feedback"]
    assert fb and json.loads(fb[-1].content)["verdict"] == "useful"
    assert at.session_state["feedback_sent"]["RUN-abc123:recommendation:-"] == "useful"
    assert "RUN-abc123" in _all_text(at)

    # match feedback with a distinct key
    at.button(key="fbb:RUN-abc123:match:INC0001:incorrect").click().run()
    assert json.loads([r for r in fake.requests if r.url.path == "/feedback"][-1].content)["target_id"] == "INC0001"

    # jump to audit page
    at.button(key="audit_link:RUN-abc123").click().run()
    assert not at.exception
    assert at.session_state["nav"] == "Audit log"
    assert any(r.url.path == "/runs/RUN-abc123" for r in fake.requests)


def test_app_search_and_audit_pages_with_mocked_api(apptest_factory):
    fake = FakeApi()
    at = apptest_factory(fake).run()
    at.sidebar.radio(key="nav").set_value("Search tickets").run()
    at.text_input(key="s_q").set_value("vpn")
    at.button(key="FormSubmitter:search_form-Search").click().run()
    assert not at.exception
    assert any(r.url.path == "/tickets/search" for r in fake.requests)
    at.selectbox(key="s_detail_pick").set_value("INC0001").run()
    assert not at.exception
    assert any(r.url.path == "/tickets/INC0001" for r in fake.requests)

    at.sidebar.radio(key="nav").set_value("Audit log").run()
    assert not at.exception
    at.button(key="prep_csv").click().run()
    assert not at.exception
    assert any(r.url.path == "/runs/export" and r.url.params.get("format") == "csv" for r in fake.requests)
