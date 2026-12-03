"""Extractive recommender — the no-LLM path and the LLM fallback (Option A in the architecture).

Picks the dominant resolution group among resolved similar tickets and returns its steps verbatim,
so every step is trivially traceable to a source ticket.
"""
from __future__ import annotations

from app.recommender.evidence import extract_cause, group_resolutions, is_conflicting, split_steps

MIN_SIM = 0.45     # below this, the "similar" tickets are not similar enough to reuse their fix


def clarifying_questions(ticket: dict) -> list[str]:
    qs = []
    if not ticket.get("application"):
        qs.append("Which application or service is affected?")
    if not (ticket.get("symptoms") or "").strip():
        qs.append("What exactly happens (exact error message, screenshot, or steps to reproduce)?")
    if len((ticket.get("description") or "").split()) < 12:
        qs.append("When did it start, and is it affecting only you or other users too?")
    if not ticket.get("environment"):
        qs.append("Which environment is affected (production, UAT, dev)?")
    qs.append("Has anything changed recently (password change, new device, software update, network move)?")
    return qs[:4]


def recommend_extractive(ticket: dict, pack: list[dict]) -> dict:
    by_id = {i["source_id"]: i for i in pack}
    tickets = [i for i in pack if i["source_type"] == "ticket" and i["similarity"] >= MIN_SIM]
    kb = [i for i in pack if i["source_type"] == "kb" and i["similarity"] >= MIN_SIM]
    groups = group_resolutions(tickets)
    base = {"mode": "extractive", "groups": groups, "clarifying_questions": []}

    if not tickets and not kb:
        return {**base, "status": "insufficient_evidence", "paths": [],
                "clarifying_questions": clarifying_questions(ticket)}
    if is_conflicting(groups):
        status = "conflicting_evidence"
    else:
        status = "recommended"

    paths = []
    for g in groups[:2] if status == "conflicting_evidence" else groups[:1]:
        rep = max((by_id[s] for s in g["source_ids"]), key=lambda i: i["similarity"])
        steps = [{
            "action": step[:1].upper() + step[1:],
            "citations": [{"source_id": rep["source_id"], "excerpt": step,
                           "reason": f"Step taken in resolved ticket {rep['source_id']} "
                                     f"(similarity {rep['similarity']:.2f}); same fix used in "
                                     f"{len(g['source_ids'])} of {len(tickets)} similar resolved tickets."}],
        } for step in split_steps(rep["excerpt"])]
        paths.append({
            "title": f"Resolution used in {', '.join(g['source_ids'])}",
            "applies_when": f"Symptoms match {rep['title']!r}",
            "likely_cause": extract_cause(rep["excerpt"]),
            "steps": steps,
            "supporting_ids": g["source_ids"],
        })

    if not paths and kb:   # only KB evidence
        top = kb[0]
        paths.append({
            "title": f"Follow knowledge article {top['source_id']}: {top['title']}",
            "applies_when": "No sufficiently similar resolved ticket; approved KB article matches.",
            "steps": [{"action": s[:1].upper() + s[1:], "citations": [{"source_id": top["source_id"], "excerpt": s,
                                                    "reason": f"Step from approved KB article {top['source_id']}."}]}
                      for s in split_steps(top["excerpt"])[:8]],
            "supporting_ids": [top["source_id"]],
        })

    for p in paths:   # attach the most relevant KB article as supporting reference
        if kb and kb[0]["source_id"] not in p["supporting_ids"]:
            p["kb_reference"] = {"source_id": kb[0]["source_id"], "title": kb[0]["title"]}

    if status != "recommended":
        base["clarifying_questions"] = clarifying_questions(ticket)
    return {**base, "status": status, "paths": paths}
