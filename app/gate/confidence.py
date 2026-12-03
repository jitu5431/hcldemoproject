"""Confidence gate (FR-05) — see docs/ARCHITECTURE.md §3.5.

Combines independent signals into one score and maps it to RECOMMEND / VERIFY / ESCALATE.
The LLM's own opinion is never used as a confidence signal; it can only *lower* the decision
(by returning insufficient/conflicting evidence or by producing citations that fail validation).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.core.config import get_settings

W_CLS = 0.30
W_SIM = 0.35
W_AGREE = 0.20
W_CITE = 0.15

RECOMMEND, VERIFY, ESCALATE = "RECOMMEND", "VERIFY", "ESCALATE"


@dataclass
class GateInput:
    cls_conf: float                 # calibrated category confidence
    top_match_sim: float            # dense cosine of best *resolved* match (0 if none)
    evidence_agreement: float       # share of top resolved matches agreeing with chosen path
    citation_validity: float        # share of recommended steps whose citations validated (1.0 if extractive)
    recommendation_status: str      # recommended | insufficient_evidence | conflicting_evidence | none
    citation_repairs: int = 0       # steps dropped by the validator
    n_resolved_matches: int = 0


@dataclass
class GateResult:
    decision: str
    score: float
    signals: dict
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _clip(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def decide(g: GateInput) -> GateResult:
    s = get_settings()
    signals = {
        "cls_conf": round(_clip(g.cls_conf), 4),
        "top_match_sim": round(_clip(g.top_match_sim), 4),
        "evidence_agreement": round(_clip(g.evidence_agreement), 4),
        "citation_validity": round(_clip(g.citation_validity), 4),
    }
    score = (
        W_CLS * signals["cls_conf"]
        + W_SIM * signals["top_match_sim"]
        + W_AGREE * signals["evidence_agreement"]
        + W_CITE * signals["citation_validity"]
    )
    score = round(score, 4)
    reasons: list[str] = []

    # Hard escalation conditions first: weak or contradictory evidence must never produce a fix.
    if g.n_resolved_matches == 0:
        reasons.append("No resolved historical ticket or approved KB article matched this ticket.")
    if g.recommendation_status == "insufficient_evidence":
        reasons.append("The evidence retrieved is not sufficient to support a resolution.")
    if g.recommendation_status == "none":
        reasons.append("No recommendation could be produced.")
    if score < s.gate_verify:
        reasons.append(f"Combined confidence {score:.2f} is below the escalation threshold {s.gate_verify:.2f}.")

    if reasons:
        return GateResult(ESCALATE, score, signals, reasons)

    # Contradictory evidence is never a confident answer: show the competing paths with clarifying
    # questions and require the analyst to verify (brief §4: "low-confidence response, clarification request").
    if g.recommendation_status == "conflicting_evidence":
        return GateResult(VERIFY, score, signals, [
            "Similar historical tickets were resolved in different ways; the competing fixes are shown. "
            "Answer the clarifying questions to decide which applies before acting."])

    if g.top_match_sim < s.gate_min_sim:
        reasons.append(f"Closest resolved precedent has similarity {g.top_match_sim:.2f} (< {s.gate_min_sim:.2f}): "
                       "it may be a different problem. Verify before acting.")
        return GateResult(VERIFY, score, signals, reasons)

    if score >= s.gate_recommend and g.citation_repairs == 0:
        return GateResult(RECOMMEND, score, signals, [f"Combined confidence {score:.2f} ≥ {s.gate_recommend:.2f} with validated evidence."])

    if g.citation_repairs:
        reasons.append(f"{g.citation_repairs} recommended step(s) were removed because their citations failed validation.")
    if score < s.gate_recommend:
        reasons.append(f"Combined confidence {score:.2f} is between {s.gate_verify:.2f} and {s.gate_recommend:.2f}: verify before acting.")
    return GateResult(VERIFY, score, signals, reasons)
