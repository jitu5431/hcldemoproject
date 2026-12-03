"""Checks that the generated synthetic dataset follows docs/DATA_CONTRACT.md."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TICKETS = PROCESSED / "tickets.csv"
KB = PROCESSED / "kb.jsonl"
REF_NOW = "2026-11-30T12:00:00"

COLUMNS = ["ticket_id", "title", "description", "symptoms", "application", "affected_service",
           "environment", "category", "subcategory", "priority", "intent", "status",
           "assignment_group", "created_at", "resolved_at", "resolution_notes", "root_cause",
           "kb_refs", "cluster_id", "sensitivity", "split", "is_synthetic", "label_source",
           "hard_case"]
KB_KEYS = {"kb_id", "title", "body", "application", "category", "subcategory", "approved",
           "sensitivity", "is_synthetic"}
HARD_CASES = {"decoy", "vague", "conflicting", "out_of_scope", "near_priority"}
DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")

pytestmark = pytest.mark.skipif(not TICKETS.exists(),
                                reason="run `uv run python -m data.generate.gen_synthetic` first")


@pytest.fixture(scope="module")
def taxonomy():
    return yaml.safe_load((ROOT / "app" / "core" / "taxonomy.yaml").read_text())


@pytest.fixture(scope="module")
def header():
    with open(TICKETS, newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


@pytest.fixture(scope="module")
def rows():
    with open(TICKETS, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def kb():
    return [json.loads(line) for line in KB.read_text(encoding="utf-8").splitlines() if line]


def test_columns_exact(header):
    assert header == COLUMNS


def test_split_sizes(rows):
    c = Counter(r["split"] for r in rows)
    assert set(c) == {"history", "val", "test"}
    assert 1300 <= c["history"] <= 1700
    assert 120 <= c["val"] <= 180 and 120 <= c["test"] <= 180


def test_ticket_ids(rows):
    ids = [r["ticket_id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert re.fullmatch(r"(INC|REQ)\d{6}", r["ticket_id"]), r["ticket_id"]


def test_labels_in_taxonomy(rows, taxonomy):
    cats = taxonomy["categories"]
    for r in rows:
        assert r["category"] in cats, r["ticket_id"]
        assert r["subcategory"] in cats[r["category"]], r["ticket_id"]
        assert r["priority"] in taxonomy["priorities"]
        assert r["intent"] in taxonomy["intents"]
        assert r["environment"] in taxonomy["environments"]
        assert r["assignment_group"] in taxonomy["assignment_groups"]
        assert r["sensitivity"] in taxonomy["sensitivity_levels"]
        assert r["status"] in {"resolved", "closed", "open", "in_progress"}
        assert r["hard_case"] in HARD_CASES | {""}
        assert r["is_synthetic"] == "1" and r["label_source"] == "generated"
        # application may only be empty on out-of-scope / undeterminable vague tickets
        if r["application"]:
            assert r["application"] in taxonomy["applications"], r["application"]
        else:
            assert r["hard_case"] in {"out_of_scope", "vague"} and not r["cluster_id"]


def test_all_subcategories_covered(rows, taxonomy):
    seen = {(r["category"], r["subcategory"]) for r in rows if r["split"] == "history"}
    for cat, subs in taxonomy["categories"].items():
        for sub in subs:
            assert (cat, sub) in seen, (cat, sub)


def test_query_clusters_have_history(rows):
    hist = Counter(r["cluster_id"] for r in rows if r["split"] == "history")
    for r in rows:
        if r["split"] in ("val", "test") and r["cluster_id"]:
            assert hist[r["cluster_id"]] >= 2, r["ticket_id"]
    # every cluster has 3-12 history tickets
    assert min(hist.values()) >= 3 and max(hist.values()) <= 12
    assert all(re.fullmatch(r"C\d{3}", c) for c in hist)


def test_hard_cases_present(rows):
    q = [r for r in rows if r["split"] in ("val", "test")]
    c = Counter(r["hard_case"] for r in q)
    for hc in HARD_CASES:
        assert c[hc] > 0, hc
        assert 0.05 <= c[hc] / len(q) <= 0.20, (hc, c[hc])
    for r in q:
        if r["hard_case"] == "out_of_scope":
            assert r["cluster_id"] == ""


def test_dates(rows):
    for r in rows:
        assert DT_RE.match(r["created_at"]) and r["created_at"] <= REF_NOW, r["ticket_id"]
        if r["resolved_at"]:
            assert DT_RE.match(r["resolved_at"])
            assert r["created_at"] <= r["resolved_at"] <= REF_NOW, r["ticket_id"]


def test_recent_open_history_for_duplicate_demo(rows):
    recent = [r for r in rows if r["split"] == "history" and r["status"] in ("open", "in_progress")
              and r["created_at"] >= "2026-11-23T12:00:00"]
    assert len(recent) >= 5


def test_status_and_resolution_fields(rows):
    for r in rows:
        resolved = r["status"] in ("resolved", "closed")
        if r["split"] in ("val", "test"):
            assert r["status"] == "open"
        if resolved:
            assert r["resolution_notes"] and r["root_cause"] and r["resolved_at"], r["ticket_id"]
        else:
            assert not (r["resolution_notes"] or r["root_cause"] or r["resolved_at"]), r["ticket_id"]


def test_kb_refs_valid(rows, kb):
    kb_ids = {k["kb_id"] for k in kb}
    for r in rows:
        refs = json.loads(r["kb_refs"])
        assert isinstance(refs, list)
        assert set(refs) <= kb_ids, r["ticket_id"]


def test_kb_articles(kb):
    assert len({k["kb_id"] for k in kb}) == len(kb)
    approved = [k for k in kb if k["approved"] == 1]
    assert len(approved) >= 35 and any(k["approved"] == 0 for k in kb)
    for k in kb:
        assert set(k) == KB_KEYS
        assert re.fullmatch(r"KB-\d{3}", k["kb_id"])
        assert 150 <= len(k["body"].split()) <= 400


def test_priority_distribution(rows):
    c = Counter(r["priority"] for r in rows)
    n = len(rows)
    assert 0.04 <= c["P1"] / n <= 0.09
    assert 0.15 <= c["P4"] / n <= 0.28


def test_sensitivity(rows):
    sec = [r for r in rows if r["category"] == "Security"]
    assert sum(r["sensitivity"] == "restricted" for r in sec) / len(sec) > 0.8
    other = [r for r in rows if r["category"] != "Security"]
    share = sum(r["sensitivity"] == "restricted" for r in other) / len(other)
    assert 0.01 <= share <= 0.08


def test_conflicting_clusters_have_two_resolutions(rows):
    by_cluster: dict[str, set[str]] = {}
    for r in rows:
        if r["split"] == "history" and r["hard_case"] == "conflicting" and r["root_cause"]:
            by_cluster.setdefault(r["cluster_id"], set()).add(r["root_cause"])
    assert len(by_cluster) >= 5
    assert all(len(v) == 2 for v in by_cluster.values())
