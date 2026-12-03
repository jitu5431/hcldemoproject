"""LLM adjudication for low-confidence classifications (FR-01 + FR-05).

The LLM may only choose among the classifier's top-3 categories and that category's taxonomy children.
Confidence stays the classifier's calibrated probability for the chosen label: the LLM's opinion changes
the label, never inflates the confidence, so the gate still sees an honest (low) number.
"""
from __future__ import annotations

from pydantic import BaseModel

from app.core.config import get_taxonomy
from app.recommender.llm import call_structured
from app.recommender.prompts import ADJUDICATOR_SYSTEM, render_ticket


class Adjudication(BaseModel):
    category: str
    subcategory: str
    rationale: str


def adjudicate(ticket: dict, cls: dict) -> dict:
    from app.core.config import get_settings

    if not get_settings().llm_enabled:
        return cls
    candidates = [c for c, _ in cls["category"]["top3"]]
    user = (render_ticket(ticket) + "\n\nClassifier candidates (most likely first): "
            + ", ".join(f"{c} ({p:.2f})" for c, p in cls["category"]["top3"])
            + "\nChoose one of these categories and one of its subcategories.")
    parsed, meta = call_structured(ADJUDICATOR_SYSTEM, user, Adjudication, max_tokens=1500)

    children = get_taxonomy()["categories"]
    out = {**cls, "llm_adjudication": {"category": parsed.category, "subcategory": parsed.subcategory,
                                       "rationale": parsed.rationale, "accepted": False, **meta}}
    if parsed.category in candidates and parsed.subcategory in children.get(parsed.category, []):
        probs = dict(cls["category"]["top3"])
        out["category"] = {**cls["category"], "label": parsed.category,
                           "confidence": float(probs.get(parsed.category, cls["category"]["confidence"])),
                           "source": "llm_adjudicated"}
        out["subcategory"] = {**cls["subcategory"], "label": parsed.subcategory, "source": "llm_adjudicated"}
        out["llm_adjudication"]["accepted"] = True
    return out
