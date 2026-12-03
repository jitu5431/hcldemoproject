"""Light tests for evaluation metric helpers (toy inputs, no index or model needed)."""
from __future__ import annotations

import pytest

from eval.eval_fallback import calibration_bins, case_of
from eval.eval_recommendation import best_coverage, review_sample, source_correct, step_coverage, traceability

T2C = {"T1": "C001", "T2": "C001", "T3": "C002", "T4": "C003"}
KB = {"C001": {"KB-001"}}


def _rec(ids):
    return {"paths": [{"supporting_ids": ids, "steps": [{"action": "x", "citations": [{"source_id": ids[0]}]}]}]}


def test_source_correct_majority():
    assert source_correct(_rec(["T1", "T2", "T3"]), "C001", T2C, KB)
    assert not source_correct(_rec(["T1", "T3"]), "C001", T2C, KB)          # 50 % is not a strict majority
    assert not source_correct(_rec(["T3", "T4", "T1"]), "C001", T2C, KB)
    assert source_correct(_rec(["KB-001"]), "C001", T2C, KB)                  # KB referenced by the cluster
    assert not source_correct(_rec(["KB-009"]), "C001", T2C, KB)


def test_source_correct_without_gold_or_path():
    assert not source_correct(_rec(["T1"]), "", T2C, KB)                       # out-of-scope: no correct fix
    assert not source_correct({"paths": []}, "C001", T2C, KB)


def test_step_coverage_exact_and_partial():
    canon = ["Restart the Print Spooler service", "Purge the local spool folder", "Re-add the printer"]
    m = step_coverage(canon, canon)
    assert m == {"recall": 1.0, "precision": 1.0, "f1": 1.0}
    m = step_coverage(["Restart the print spooler service", "Called the user back to chat"], canon)
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["precision"] == pytest.approx(1 / 2)
    assert m["f1"] == pytest.approx(2 * (1 / 3) * (1 / 2) / (1 / 3 + 1 / 2))


def test_step_coverage_edge_cases():
    assert step_coverage([], ["a step"]) == {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    assert step_coverage(["a step"], [])["f1"] is None
    assert step_coverage(["something unrelated entirely"], ["Reset the Okta Verify factor"])["f1"] == 0.0


def test_best_coverage_picks_better_path():
    main = ["Clear the Teams cache", "Reinstall Teams"]
    alt = ["Disable GPU hardware acceleration in Teams settings", "Update the graphics driver"]
    rec = ["Update the graphics driver", "Disable GPU hardware acceleration in Teams settings"]
    assert best_coverage(rec, [main, alt])["f1"] == 1.0
    assert best_coverage(rec, [main])["f1"] == 0.0


def test_traceability_counts():
    pack = [{"source_id": "T1", "excerpt": "1. Restart the Print Spooler service. 2. Purge the local spool folder."}]
    rec = {"paths": [{"steps": [
        {"action": "a", "citations": [{"source_id": "T1", "excerpt": "Restart the Print Spooler service"}]},
        {"action": "b", "citations": [{"source_id": "T9", "excerpt": "Restart the Print Spooler service"}]},
        {"action": "c", "citations": []},
    ]}]}
    assert traceability(rec, pack) == {"n_steps": 3, "n_cited": 2, "n_valid": 1}


def test_calibration_bins_and_ece():
    ece, bins = calibration_bins([0.0, 0.05, 0.95, 1.0], [0, 0, 1, 1], n_bins=10)
    assert [b["n"] for b in bins] == [2, 0, 0, 0, 0, 0, 0, 0, 0, 2]   # 0.0 lands in the first bin, 1.0 in the last
    assert bins[0]["accuracy"] == 0.0 and bins[-1]["accuracy"] == 1.0
    assert ece == pytest.approx(0.5 * 0.025 + 0.5 * 0.025)
    ece, bins = calibration_bins([0.8, 0.8], [1, 0], n_bins=5)
    assert bins[3]["n"] == 2 and bins[3]["accuracy"] == 0.5          # (0.6, 0.8] is right-inclusive
    assert ece == pytest.approx(0.3)
    assert calibration_bins([], []) == (None, [])


def test_case_of_splits_vague():
    assert case_of({"hard_case": "vague", "cluster_id": "C001"}) == "vague_with_cluster"
    assert case_of({"hard_case": "vague", "cluster_id": ""}) == "vague_no_cluster"
    assert case_of({"hard_case": "", "cluster_id": "C001"}) == "none"


def test_review_sample_is_stratified_and_deterministic():
    rows = [{"gold": {"ticket_id": f"T{i:02d}", "hard_case": hc}, "result": {"gate": {"decision": d}}}
            for i, (hc, d) in enumerate([("", "RECOMMEND")] * 10 + [("vague", "ESCALATE")] * 3 + [("decoy", "VERIFY")] * 2)]
    s = review_sample(rows, n=6)
    assert [r["gold"]["ticket_id"] for r in s] == [r["gold"]["ticket_id"] for r in review_sample(rows, n=6)]
    cases = [r["gold"]["hard_case"] for r in s]
    assert cases.count("decoy") == 2 and cases.count("vague") == 2 and cases.count("") == 2
