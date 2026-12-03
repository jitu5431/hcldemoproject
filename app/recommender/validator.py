"""Citation validator (FR-04/FR-05): the server, not the LLM, decides whether a step is evidence-backed.

A citation is valid if its source_id is in the evidence pack AND its excerpt fuzzy-matches text in that source.
Steps with no valid citation are dropped and counted as repairs; the gate downgrades on any repair.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

EXCERPT_MIN_SCORE = 90.0


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip(" .…\"'")


def citation_valid(citation: dict, pack_by_id: dict[str, dict]) -> bool:
    src = pack_by_id.get(citation.get("source_id"))
    if not src:
        return False
    excerpt, text = _norm(citation.get("excerpt", "")), _norm(src["excerpt"])
    if len(excerpt) >= 3 and excerpt in text:
        return True
    if len(excerpt) < 8:          # too short to verify by fuzzy matching
        return False
    return fuzz.partial_ratio(excerpt, text) >= EXCERPT_MIN_SCORE


def validate_recommendation(rec: dict, pack: list[dict]) -> dict:
    by_id = {i["source_id"]: i for i in pack}
    repairs, invalid = 0, []
    paths = []
    for path in rec.get("paths", []):
        steps = []
        for step in path.get("steps", []):
            good = [c for c in step.get("citations", []) if citation_valid(c, by_id)]
            bad = [c for c in step.get("citations", []) if c not in good]
            invalid.extend({"step": step.get("action"), **c} for c in bad)
            if good:
                steps.append({**step, "citations": good})
            else:
                repairs += 1
        if steps:
            cited = sorted({c["source_id"] for s in steps for c in s["citations"]})
            paths.append({**path, "steps": steps,
                          "supporting_ids": sorted(set(path.get("supporting_ids") or []) & set(by_id) | set(cited))})
    status = rec.get("status", "recommended")
    if status == "recommended" and not paths:
        status = "insufficient_evidence"
    return {**rec, "paths": paths, "status": status, "citation_repairs": repairs, "invalid_citations": invalid}
