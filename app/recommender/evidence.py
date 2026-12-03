"""Evidence pack builder (FR-03/FR-04).

Turns ranked matches + KB hits into a small, ID-addressable set of evidence items, and groups the
resolved tickets by *how they were resolved* so we can measure agreement / detect contradictions.
"""
from __future__ import annotations

import re

import numpy as np

from app.core.embeddings import embed

MAX_TICKETS = 5
MAX_KB = 3
EXCERPT_CHARS = 900
GROUP_SIM = 0.65          # tuned on val: same-fix notes p05=0.64, different-fix median=0.61
CONFLICT_SECOND_SHARE = 0.30
CONFLICT_TOP_SHARE = 0.65

RESOLVED = {"resolved", "closed"}


def _trim(text: str, n: int = EXCERPT_CHARS) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[: n].rsplit(" ", 1)[0] + " …"


def build_evidence_pack(matches: list[dict], kb_hits: list[dict]) -> list[dict]:
    items: list[dict] = []
    for m in matches:
        if (m.get("status") or "").lower() not in RESOLVED or not (m.get("resolution_notes") or "").strip():
            continue
        items.append({
            "source_id": m["ticket_id"],
            "source_type": "ticket",
            "title": m.get("title", ""),
            "application": m.get("application"),
            "category": m.get("category"),
            "subcategory": m.get("subcategory"),
            "sensitivity": m.get("sensitivity", "internal"),
            "similarity": float((m.get("scores") or {}).get("dense", 0.0)),
            "match_reasons": m.get("reasons", []),
            "excerpt": _trim(m["resolution_notes"]),
        })
        if len([i for i in items if i["source_type"] == "ticket"]) >= MAX_TICKETS:
            break
    for kb in kb_hits[:MAX_KB]:
        items.append({
            "source_id": kb["kb_id"],
            "source_type": "kb",
            "title": kb.get("title", ""),
            "application": kb.get("application"),
            "category": kb.get("category"),
            "subcategory": kb.get("subcategory"),
            "sensitivity": kb.get("sensitivity", "internal"),
            "similarity": float((kb.get("scores") or {}).get("dense", 0.0)),
            "match_reasons": kb.get("reasons", []),
            "excerpt": _trim(kb.get("body", "")),
        })
    return items


def group_resolutions(pack: list[dict]) -> list[dict]:
    """Greedy clustering of ticket evidence by resolution-note similarity, weighted by match similarity.

    Returns groups sorted by weight: [{"source_ids": [...], "share": float, "weight": float}]
    """
    tickets = [i for i in pack if i["source_type"] == "ticket"]
    if not tickets:
        return []
    vecs = embed([t["excerpt"] for t in tickets])
    weights = np.array([max(t["similarity"], 0.05) for t in tickets])
    groups: list[list[int]] = []
    for i in range(len(tickets)):
        for g in groups:
            if float(vecs[i] @ vecs[g[0]]) >= GROUP_SIM:
                g.append(i)
                break
        else:
            groups.append([i])
    total = float(weights.sum())
    out = [{
        "source_ids": [tickets[i]["source_id"] for i in g],
        "weight": round(float(weights[g].sum()), 4),
        "share": round(float(weights[g].sum()) / total, 4),
    } for g in groups]
    return sorted(out, key=lambda g: -g["weight"])


def is_conflicting(groups: list[dict]) -> bool:
    """Two substantially different fixes, each backed by more than one ticket."""
    if len(groups) < 2:
        return False
    top, second = groups[0], groups[1]
    return (top["share"] < CONFLICT_TOP_SHARE and second["share"] >= CONFLICT_SECOND_SHARE
            and len(second["source_ids"]) >= 2)


def agreement_for(source_ids: set[str], groups: list[dict]) -> float:
    """Share of resolved-ticket evidence weight in groups that the chosen path cites."""
    if not groups:
        return 0.0
    return round(sum(g["share"] for g in groups if source_ids & set(g["source_ids"])), 4)


_STEP_SPLIT = re.compile(r"(?:^|\n|\s)(?:\d+[.)]|[-•*])\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_LEAD = re.compile(r"^(?:steps?:|first,?|then,?|next,?|finally,?|after that,?|and)\s+", re.I)
# Analyst chatter that is not a resolution action (kept out of recommended steps).
_FILLER = re.compile(
    r"^(?:called (?:the )?user back|user (?:happy|confirmed|satisfied)|closing|fixed|resolved|confirmed working|"
    r"reproduced (?:the )?issue|checked with l2|advised (?:the )?user to raise|issue resolved|works now|"
    r"monitored for|no further action|ticket closed|cause:|root cause:|picked up from queue|"
    r"remote session with (?:the )?user|took over via|assigned to me|updated the ticket)", re.I)


def _clean(step: str) -> str:
    step = step.strip(" .;:\n")
    while (m := _LEAD.match(step)):
        step = step[m.end():].strip()
    return step


def _drop_trailing_filler(step: str) -> str:
    """'Disable startup apps. Fixed.' -> 'Disable startup apps'"""
    sents = _SENT_SPLIT.split(step)
    while len(sents) > 1 and _FILLER.match(sents[-1].strip()):
        sents.pop()
    return " ".join(sents)


def split_steps(text: str) -> list[str]:
    """Extract actionable steps from free-text resolution notes.

    Handles numbered/bulleted lists, 'Steps: a; b; c' and 'First, ... Then ...' prose. Steps are verbatim
    substrings of the source (only trimmed), so citations to them stay verifiable.
    """
    text = text or ""
    if "->" in text:
        body = re.split(r"(?:performed|actions?|done):", text, maxsplit=1, flags=re.I)[-1]
        body = re.split(r"\bcause:", body, maxsplit=1, flags=re.I)[0]
        parts = [_drop_trailing_filler(p) for p in body.split("->")]
    elif len(_STEP_SPLIT.findall(text)) >= 2:
        parts = _STEP_SPLIT.split(text)[1:]          # drop chatter before the first marker
        parts = [_drop_trailing_filler(p) for p in parts]
    elif re.search(r"steps?:", text, re.I):
        body = re.split(r"steps?:", text, maxsplit=1, flags=re.I)[1]
        body = re.split(r"\bcause:", body, maxsplit=1, flags=re.I)[0]
        parts = re.split(r";\s*|(?<=[.!?])\s+", body)
    else:
        parts = _SENT_SPLIT.split(text)
    steps = [_clean(p) for p in parts]
    return [st for st in steps if len(st) > 3 and not _FILLER.match(st)]


def extract_cause(text: str) -> str | None:
    m = re.search(r"(?:root )?cause:\s*([^.]*)", text or "", re.I)
    return m.group(1).strip() if m else None
