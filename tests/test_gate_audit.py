import json

import pytest

from app.audit.export import export_runs
from app.audit.runs import get_run, save_feedback, save_run
from app.core.db import connect, init_db
from app.gate.confidence import ESCALATE, RECOMMEND, VERIFY, GateInput, decide


def _g(**kw):
    base = dict(cls_conf=0.9, top_match_sim=0.9, evidence_agreement=1.0, citation_validity=1.0,
                recommendation_status="recommended", citation_repairs=0, n_resolved_matches=5)
    base.update(kw)
    return GateInput(**base)


def test_strong_evidence_recommends():
    assert decide(_g()).decision == RECOMMEND


def test_middle_score_verifies():
    r = decide(_g(cls_conf=0.5, top_match_sim=0.6, evidence_agreement=0.6))
    assert r.decision == VERIFY


def test_citation_repairs_force_verify():
    assert decide(_g(citation_repairs=1)).decision == VERIFY


@pytest.mark.parametrize("status", ["insufficient_evidence", "none"])
def test_llm_doubt_escalates_even_with_high_score(status):
    r = decide(_g(recommendation_status=status))
    assert r.decision == ESCALATE and r.reasons


def test_conflicting_evidence_never_recommends():
    assert decide(_g(recommendation_status="conflicting_evidence")).decision == VERIFY
    weak = decide(_g(recommendation_status="conflicting_evidence", cls_conf=0.1, top_match_sim=0.2,
                     evidence_agreement=0.2, citation_validity=0.3))
    assert weak.decision == ESCALATE


def test_no_matches_escalates():
    assert decide(_g(n_resolved_matches=0)).decision == ESCALATE


def test_weak_evidence_escalates():
    assert decide(_g(cls_conf=0.2, top_match_sim=0.3, evidence_agreement=0.2, citation_validity=0.5)).decision == ESCALATE


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    init_db(c)
    yield c
    c.close()


def test_run_and_feedback_roundtrip(conn):
    rid = save_run(conn, {"user_role": "l1_analyst", "input_redacted": {"title": "VPN down"},
                          "classification": {"category": {"label": "Network", "confidence": 0.8}},
                          "retrieved": [{"ticket_id": "INC1", "sensitivity": "internal"},
                                        {"ticket_id": "INC2", "sensitivity": "restricted"}],
                          "gate": {"decision": "RECOMMEND", "score": 0.8}, "recommendation": {"mode": "extractive"},
                          "latency_ms": 12})
    save_feedback(conn, {"run_id": rid, "target_type": "match", "target_id": "INC1", "verdict": "useful"})
    run = get_run(conn, rid)
    assert run["classification"]["category"]["label"] == "Network"
    assert run["feedback"][0]["verdict"] == "useful"

    with pytest.raises(ValueError):
        save_feedback(conn, {"run_id": rid, "target_type": "match", "verdict": "great"})
    with pytest.raises(KeyError):
        save_feedback(conn, {"run_id": "RUN-nope", "target_type": "match", "verdict": "useful"})

    # export withholds restricted evidence from an L1 analyst but not from security
    l1 = json.loads(export_runs(conn, "l1_analyst").strip())
    assert [m.get("ticket_id") for m in l1["retrieved"]] == ["INC1", None]
    sec = json.loads(export_runs(conn, "security_analyst").strip())
    assert len(sec["retrieved"]) == 2
    assert "RECOMMEND" in export_runs(conn, "l1_analyst", fmt="csv")


def test_weak_precedent_never_recommends():
    # high classifier confidence + agreement + valid citations, but the closest precedent is a different problem
    r = decide(_g(top_match_sim=0.51))
    assert r.decision == VERIFY and any("precedent" in x for x in r.reasons)
