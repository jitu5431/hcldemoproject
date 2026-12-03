"""Optional LLM-as-judge for recommendation usefulness (Claude, structured output).

    uv run python -m eval.judge_llm --split test [--n 20]

Scores the same stratified sample as the manual review template (reports/review_sample_{split}.csv) on
relevance / actionability / support (1-5) using app.recommender.llm.call_structured. Writes
reports/judge_{split}.json. Requires Claude credentials (`ant auth login` or ANTHROPIC_API_KEY); without
them it prints a message and exits with status 0 and writes nothing, so no judge numbers are ever faked.
LLM judges are a proxy; treat their scores as a complement to, not a substitute for, analyst review.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from pydantic import BaseModel, Field

from eval.eval_recommendation import REPORTS, rec_steps, review_sample, run_pipeline

JUDGE_SYSTEM = """You are a senior IT service-desk lead reviewing an assistant's suggested resolution for a ticket.
Score strictly from the ticket and the evidence shown; do not assume facts that are not there.
Rubric (integers 1-5):
- relevance: does the suggested fix address the problem described in the ticket? 1 = unrelated, 5 = exactly the issue.
- actionability: could an L1/L2 analyst follow the steps as written? 1 = vague or not actions, 5 = clear concrete steps.
- support: is every step backed by the cited evidence excerpts? 1 = unsupported, 5 = every step clearly supported.
If no fix was suggested (escalated), score relevance/actionability 1 and support 5 if escalation was the right call
given the evidence, otherwise 1, and explain in the rationale."""


class JudgeScores(BaseModel):
    relevance: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    support: int = Field(ge=1, le=5)
    rationale: str


def render(row: dict) -> str:
    res = row["result"]
    t = res["input"]
    steps = rec_steps(res["recommendation"])
    lines = [f"TICKET\nTitle: {t.get('title')}\nDescription: {t.get('description')}\nSymptoms: {t.get('symptoms')}",
             f"Application: {t.get('application')}  Environment: {t.get('environment')}",
             f"\nGATE DECISION: {res['gate']['decision']} (score {res['gate']['score']})",
             "\nSUGGESTED STEPS:"]
    lines += [f"{k}. {s['action']}  [cites: " + ", ".join(c["source_id"] for c in s["citations"]) + "]"
              for k, s in enumerate(steps, 1)] or ["(none)"]
    lines.append("\nEVIDENCE:")
    lines += [f"- {e['source_id']} ({e['source_type']}): {e['title']} :: {e['excerpt']}" for e in res["evidence_pack"]]
    return "\n".join(lines)


def _is_credentials_error(e: Exception) -> bool:
    msg = str(e).lower()
    try:
        import anthropic
        if isinstance(e, anthropic.AuthenticationError):
            return True
    except ImportError:
        return True
    return "authentication method" in msg or "api_key" in msg or "auth_token" in msg or "credential" in msg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    from app.recommender.llm import call_structured

    sample = review_sample(run_pipeline(a.split), a.n)
    scored = []
    for row in sample:
        try:
            parsed, meta = call_structured(JUDGE_SYSTEM, render(row), JudgeScores, max_tokens=2000)
        except Exception as e:  # noqa: BLE001
            if _is_credentials_error(e):
                print("LLM judge skipped: no Claude credentials found (run `ant auth login` or set "
                      "ANTHROPIC_API_KEY). No judge scores were produced.")
                return 0
            print(f"LLM judge failed on {row['gold']['ticket_id']}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        scored.append({"ticket_id": row["gold"]["ticket_id"], "decision": row["result"]["gate"]["decision"],
                       **parsed.model_dump(), "model": meta.get("model")})
    if not scored:
        print("LLM judge produced no scores.")
        return 0
    mean = {k: round(sum(s[k] for s in scored) / len(scored), 3) for k in ("relevance", "actionability", "support")}
    out = REPORTS / f"judge_{a.split}.json"
    out.write_text(json.dumps({"split": a.split, "n": len(scored), "mean": mean, "items": scored,
                               "generated_at": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"judge {a.split}: n={len(scored)} mean={mean}\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
