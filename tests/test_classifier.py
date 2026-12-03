"""Classifier tests (FR-01): train on a small in-test fixture, check schema and invariants."""
from __future__ import annotations

import csv
import hashlib
import random

import numpy as np
import pytest

from app.classifier.priority_rules import PRIORITY_ORDER, apply_rules
from app.core.config import get_settings, get_taxonomy

SPECS = {
    ("Access", "Password Reset"): ("password reset", "forgot my password and need a reset", "Okta SSO"),
    ("Access", "Account Lockout"): ("account locked out", "account is locked after failed attempts", "Active Directory"),
    ("Network", "VPN"): ("vpn not connecting", "GlobalProtect vpn tunnel drops on connect", "GlobalProtect VPN"),
    ("Network", "WiFi"): ("wifi keeps dropping", "corporate wireless signal disconnects", "Corporate WiFi"),
    ("Hardware", "Printer"): ("printer jammed", "printer shows paper jam and toner error", "Printers"),
    ("Hardware", "Laptop"): ("laptop will not boot", "laptop screen black, battery not charging", "Windows Laptop"),
}
FILLER = ["since this morning", "please help", "urgent-ish", "on floor 3", "after the update", "again today"]


def _fake_embed(texts, batch_size=64):
    """Deterministic hashed bag-of-words embedding (avoids loading MiniLM in unit tests)."""
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1.0
        n = np.linalg.norm(out[i])
        if n:
            out[i] /= n
    return out


def _make_csv(path, n_per_sub=10, seed=0):
    rng = random.Random(seed)
    rows = []
    k = 0
    for (cat, sub), (title, desc, app) in SPECS.items():
        for j in range(n_per_sub):
            k += 1
            prio = ["P2", "P3", "P3", "P4"][j % 4]
            intent = "service_request" if sub in ("Password Reset",) else ("question" if j % 5 == 0 else "incident")
            rows.append({
                "ticket_id": f"INC{k:06d}", "title": f"{title} {rng.choice(FILLER)}",
                "description": f"{desc}. {rng.choice(FILLER)}", "symptoms": desc.split(",")[0],
                "application": app, "environment": rng.choice(["prod", "uat", "dev"]),
                "category": cat, "subcategory": sub, "priority": prio, "intent": intent,
                "split": "val" if j >= n_per_sub - 2 else "history", "hard_case": "",
            })
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    import app.core.embeddings as emb
    from app.classifier.predict import load_classifier
    from app.classifier.train import train

    mp = pytest.MonkeyPatch()
    mp.setattr(emb, "embed", _fake_embed)
    d = tmp_path_factory.mktemp("clf")
    rows = _make_csv(d / "tickets.csv")
    assert len(rows) >= 40
    res = train(d / "tickets.csv", d / "classifier.joblib", verbose=False)
    assert res["val_metrics"]["category"]["accuracy"] >= 0.8
    b = load_classifier(d / "classifier.joblib")
    yield b
    mp.undo()


TICKETS = [
    {"title": "vpn not connecting", "description": "GlobalProtect tunnel drops", "symptoms": "",
     "application": "GlobalProtect VPN", "environment": "prod"},
    {"title": "printer jammed", "description": "paper jam on floor 3", "symptoms": "toner error",
     "application": "Printers", "environment": "dev"},
    {"title": "help", "description": "something is weird", "symptoms": "", "application": "", "environment": ""},
]


def test_output_schema_and_ranges(bundle):
    from app.classifier.predict import classify

    for t in TICKETS:
        r = classify(t, bundle=bundle)
        for head in ("category", "subcategory"):
            assert set(r[head]) >= {"label", "confidence", "margin", "top3"}
            assert 0.0 <= r[head]["confidence"] <= 1.0
            assert 0.0 <= r[head]["margin"] <= 1.0
            assert 1 <= len(r[head]["top3"]) <= 3
            assert all(0.0 <= p <= 1.0 for _, p in r[head]["top3"])
            assert r[head]["top3"][0][0] == r[head]["label"]
        assert set(r["priority"]) >= {"label", "confidence", "ml_label", "rule_hits"}
        assert r["priority"]["label"] in PRIORITY_ORDER
        assert 0.0 <= r["priority"]["confidence"] <= 1.0
        assert all({"rule_id", "reason"} <= set(h) for h in r["priority"]["rule_hits"])
        assert set(r["intent"]) == {"label", "confidence"}
        assert r["intent"]["label"] in get_taxonomy()["intents"]
        assert 0.0 <= r["intent"]["confidence"] <= 1.0
        assert isinstance(r["needs_llm_review"], bool)
        assert r["model_version"].startswith("clf-")
        assert isinstance(r.get("explanation", []), list)


def test_known_tickets_classified(bundle):
    from app.classifier.predict import classify

    assert classify(TICKETS[0], bundle=bundle)["category"]["label"] == "Network"
    assert classify(TICKETS[1], bundle=bundle)["subcategory"]["label"] == "Printer"


def test_subcategory_is_child_of_category(bundle):
    from app.classifier.predict import predict_batch

    children = get_taxonomy()["categories"]
    for r in predict_batch(bundle, TICKETS):
        assert r["subcategory"]["label"] in children[r["category"]["label"]]
        assert all(s in children[r["category"]["label"]] for s, _ in r["subcategory"]["top3"])
        assert sum(p for _, p in r["subcategory"]["top3"]) <= 1.0 + 1e-6


def test_needs_llm_review_respects_tau(bundle):
    from app.classifier.predict import classify

    for t in TICKETS:
        r = classify(t, bundle=bundle)
        assert r["needs_llm_review"] == (r["category"]["confidence"] < get_settings().tau_cls)
        assert classify(t, bundle=bundle, tau_cls=1.01)["needs_llm_review"] is True
        assert classify(t, bundle=bundle, tau_cls=0.0)["needs_llm_review"] is False


def test_rule_raises_production_outage(bundle):
    final, hits = apply_rules("Production down for all users", "P3")
    assert final in ("P1", "P2") and hits
    assert all(h["reason"] for h in hits)
    from app.classifier.predict import classify

    r = classify({"title": "SAP production down for all users", "description": "nobody can log in",
                  "symptoms": "", "application": "SAP ERP", "environment": "prod"}, bundle=bundle)
    assert r["priority"]["label"] in ("P1", "P2")
    assert r["priority"]["rule_hits"]


@pytest.mark.parametrize("text", [
    "Production down for all users", "security breach detected", "entire team cannot print",
    "printer jammed", "data loss on the share", "",
])
@pytest.mark.parametrize("ml", PRIORITY_ORDER)
def test_rules_never_lower(text, ml):
    final, _ = apply_rules(text, ml)
    assert PRIORITY_ORDER.index(final) <= PRIORITY_ORDER.index(ml)


def test_rules_specific_floors():
    assert apply_rules("ransomware on file server", "P4")[0] == "P1"
    assert apply_rules("entire team cannot access Jira", "P4")[0] == "P2"
    assert apply_rules("my mouse is broken", "P4") == ("P4", [])
    assert apply_rules("production down for all users", "P1")[0] == "P1"
