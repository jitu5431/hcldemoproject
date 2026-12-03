"""LLM recommender + validator + adjudicator, with the Anthropic client faked (no network)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.recommender.llm as llm
from app.classifier import llm_adjudicator
from app.recommender.validator import validate_recommendation

PACK = [
    {"source_id": "INC1", "source_type": "ticket", "title": "Outlook password loop", "application": "Outlook",
     "category": "Email & Collaboration", "subcategory": "Outlook", "sensitivity": "internal", "similarity": 0.9,
     "match_reasons": [], "excerpt": "1. Cleared cached credentials in Credential Manager. 2. Re-created the Outlook "
                                     "profile and restarted Outlook."},
    {"source_id": "KB-001", "source_type": "kb", "title": "Fix Outlook prompts", "application": "Outlook",
     "category": "Email & Collaboration", "subcategory": "Outlook", "sensitivity": "internal", "similarity": 0.8,
     "match_reasons": [], "excerpt": "Clear cached credentials in Credential Manager, then recreate the Outlook profile."},
]


def _rec(steps, status="recommended"):
    return {"status": status, "clarifying_questions": [],
            "paths": [{"title": "Reset cached creds", "applies_when": "prompt loop", "supporting_ids": ["INC1"],
                       "steps": steps}]}


def _step(action, *cites):
    return {"action": action, "citations": [{"source_id": s, "excerpt": e, "reason": "r"} for s, e in cites]}


def test_validator_keeps_grounded_steps():
    rec = validate_recommendation(_rec([_step("Clear creds", ("INC1", "Cleared cached credentials in Credential Manager"))]), PACK)
    assert rec["status"] == "recommended" and rec["citation_repairs"] == 0
    assert len(rec["paths"][0]["steps"]) == 1


@pytest.mark.parametrize("cite", [
    ("INC999", "Cleared cached credentials in Credential Manager"),   # forged source id
    ("INC1", "Reinstall Windows and reimage the laptop"),             # invented excerpt
    ("KB-001", "ok"),                                                 # too short to verify
])
def test_validator_drops_forged_citations(cite):
    rec = validate_recommendation(_rec([_step("good", ("INC1", "Re-created the Outlook profile")),
                                        _step("bad", cite)]), PACK)
    assert rec["citation_repairs"] == 1
    assert [s["action"] for s in rec["paths"][0]["steps"]] == ["good"]
    assert rec["invalid_citations"]


def test_validator_all_steps_invalid_becomes_insufficient():
    rec = validate_recommendation(_rec([_step("bad", ("INC1", "format the hard drive completely"))]), PACK)
    assert rec["paths"] == [] and rec["status"] == "insufficient_evidence"


class _FakeMessages:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed, self.stop_reason, self.calls = parsed, stop_reason, []

    def parse(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(parsed_output=self.parsed, stop_reason=self.stop_reason, model=kw["model"],
                               stop_details=None,
                               usage=SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=0))


def _install(monkeypatch, parsed, stop_reason="end_turn"):
    fake = _FakeMessages(parsed, stop_reason)
    monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(beta=SimpleNamespace(messages=fake)))
    return fake


CLS = {"category": {"label": "Email & Collaboration", "confidence": 0.9, "top3": [["Email & Collaboration", 0.9]]},
       "subcategory": {"label": "Outlook", "confidence": 0.9}, "priority": {"label": "P3"}}


def test_recommend_with_llm_validates_and_reports(monkeypatch):
    parsed = llm.LLMRecommendation.model_validate(_rec([
        _step("Clear cached credentials", ("INC1", "Cleared cached credentials in Credential Manager")),
        _step("Invented step", ("INC1", "Disable the firewall entirely")),
    ]))
    fake = _install(monkeypatch, parsed)
    rec, meta = llm.recommend_with_llm({"title": "Outlook loop"}, CLS, PACK)
    call = fake.calls[0]
    assert call["output_format"] is llm.LLMRecommendation
    assert call["fallbacks"] == "default" and llm.FALLBACK_BETA in call["betas"]
    assert "INC1" in call["messages"][0]["content"]                     # evidence is in the prompt
    assert rec["mode"] == "llm" and rec["citation_repairs"] == 1 and meta["used"]


def test_refusal_raises_so_pipeline_falls_back(monkeypatch):
    _install(monkeypatch, None, stop_reason="refusal")
    with pytest.raises(llm.LLMRefusal):
        llm.recommend_with_llm({"title": "x"}, CLS, PACK)


def test_adjudicator_only_accepts_candidates(monkeypatch):
    cls = {"category": {"label": "Access", "confidence": 0.4, "top3": [["Access", 0.4], ["Security", 0.35]]},
           "subcategory": {"label": "Password Reset", "confidence": 0.4}, "priority": {"label": "P3"}}
    _install(monkeypatch, llm_adjudicator.Adjudication(category="Security", subcategory="Phishing", rationale="r"))
    out = llm_adjudicator.adjudicate({"title": "phishing mail asks for password"}, cls)
    assert out["category"]["label"] == "Security" and out["category"]["confidence"] == 0.35  # not inflated
    assert out["llm_adjudication"]["accepted"]

    _install(monkeypatch, llm_adjudicator.Adjudication(category="Hardware", subcategory="Laptop", rationale="r"))
    out = llm_adjudicator.adjudicate({"title": "x"}, cls)
    assert out["category"]["label"] == "Access" and not out["llm_adjudication"]["accepted"]
