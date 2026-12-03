"""Grounded LLM recommender (Claude) with structured output + server-side citation validation.

Only called when settings.llm_enabled; any exception is caught by the pipeline, which then falls back
to the extractive recommender, so the demo never depends on API availability.
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.recommender.prompts import RECOMMENDER_SYSTEM, render_recommender_user
from app.recommender.validator import validate_recommendation

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class Citation(BaseModel):
    source_id: str = Field(description="source_id from the evidence pack")
    excerpt: str = Field(description="short verbatim quote from that source's text")
    reason: str = Field(description="why this source supports the step for the new ticket")


class ResolutionStep(BaseModel):
    action: str
    citations: list[Citation]


class ResolutionPath(BaseModel):
    title: str
    applies_when: str
    steps: list[ResolutionStep]
    supporting_ids: list[str] = Field(description="all evidence source_ids consistent with this path")


class LLMRecommendation(BaseModel):
    status: Literal["recommended", "insufficient_evidence", "conflicting_evidence"]
    paths: list[ResolutionPath]
    clarifying_questions: list[str]


class LLMRefusal(RuntimeError):
    pass


@lru_cache
def get_client():
    import anthropic

    return anthropic.Anthropic()


def call_structured(system: str, user: str, schema: type[BaseModel], max_tokens: int = 4000):
    """One structured-output call. Returns (parsed, meta). Raises on refusal / missing output."""
    s = get_settings()
    t0 = time.perf_counter()
    resp = get_client().beta.messages.parse(
        model=s.llm_model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_format=schema,
        output_config={"effort": s.llm_effort},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
    usage = getattr(resp, "usage", None)
    meta = {
        "used": True,
        "model": getattr(resp, "model", s.llm_model),
        "stop_reason": resp.stop_reason,
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }
    if resp.stop_reason == "refusal":
        raise LLMRefusal(f"model declined: {getattr(resp, 'stop_details', None)}")
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        raise RuntimeError(f"no structured output (stop_reason={resp.stop_reason})")
    return resp.parsed_output, meta


def recommend_with_llm(ticket: dict, cls: dict, pack: list[dict]) -> tuple[dict, dict]:
    parsed, meta = call_structured(RECOMMENDER_SYSTEM, render_recommender_user(ticket, cls, pack), LLMRecommendation)
    rec = validate_recommendation(parsed.model_dump(), pack)
    rec["mode"] = "llm"
    meta["citation_repairs"] = rec["citation_repairs"]
    return rec, meta
