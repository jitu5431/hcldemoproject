"""End-to-end analysis pipeline (docs/ARCHITECTURE.md §3.2).

redact → classify → retrieve (ACL + filters) → evidence pack → recommend (LLM or extractive)
→ validate citations → confidence gate → persist audit run.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime

from app.audit.runs import new_run_id, save_run
from app.classifier.predict import classify
from app.core.config import get_settings, get_taxonomy
from app.core.redaction import redact
from app.gate.confidence import GateInput, decide
from app.recommender.evidence import agreement_for, build_evidence_pack, group_resolutions
from app.recommender.extractive import recommend_extractive
from app.retrieval.search import search_kb, search_tickets

log = logging.getLogger(__name__)

TEXT_FIELDS = ("title", "description", "symptoms")
TOP_K = 10


def _assignment_group_hint(category: str, matches: list[dict]) -> str | None:
    groups = [m.get("assignment_group") for m in matches[:5] if m.get("assignment_group")]
    if groups:
        return max(set(groups), key=groups.count)
    return {"Security": "Security Ops", "Access": "Identity & Access", "Network": "Network Ops"}.get(category)


def _llm_recommend(ticket: dict, cls: dict, pack: list[dict]) -> tuple[dict | None, dict]:
    """Returns (recommendation or None, llm_meta). Never raises: failures fall back to extractive."""
    s = get_settings()
    if not s.llm_enabled:
        return None, {"used": False, "reason": "LLM disabled"}
    try:
        from app.recommender.llm import recommend_with_llm  # step 8
    except ImportError:
        return None, {"used": False, "reason": "LLM recommender not installed"}
    global _LLM_UNAVAILABLE
    if _LLM_UNAVAILABLE:
        return None, {"used": False, "reason": _LLM_UNAVAILABLE}
    try:
        return recommend_with_llm(ticket, cls, pack)
    except Exception as e:  # network, auth, refusal, schema — the demo must keep working
        reason = f"LLM error: {type(e).__name__}: {str(e)[:300]}"
        if _is_credentials_error(e):   # don't retry (and add latency) on every request
            _LLM_UNAVAILABLE = "No Claude credentials found (run `ant auth login` or set ANTHROPIC_API_KEY)"
            reason = _LLM_UNAVAILABLE
        log.warning("LLM recommendation failed, falling back to extractive: %s", reason)
        return None, {"used": False, "reason": reason}


_LLM_UNAVAILABLE: str | None = None


def _is_credentials_error(e: Exception) -> bool:
    try:
        import anthropic
        if isinstance(e, anthropic.AuthenticationError):
            return True
    except ImportError:
        return False
    msg = str(e).lower()
    return "api_key" in msg or "credential" in msg or "auth_token" in msg


def analyze(conn: sqlite3.Connection, ticket_in: dict, role: str, filters: dict | None = None,
            now: datetime | None = None, persist: bool = True, use_llm: bool | None = None) -> dict:
    t0 = time.perf_counter()
    ticket = {k: (redact(v) if k in TEXT_FIELDS and v else v) for k, v in ticket_in.items()}

    # 1. classify
    cls = classify(ticket)
    if cls.get("needs_llm_review") and get_settings().llm_classifier_enabled and use_llm is not False:
        try:
            from app.classifier.llm_adjudicator import adjudicate  # step 8
            cls = adjudicate(ticket, cls)
        except ImportError:
            pass
        except Exception as e:
            log.warning("LLM classifier adjudication failed: %s", e)
    category = cls["category"]["label"]

    # 2. retrieve
    matches = search_tickets(conn, ticket, role=role, filters=filters, k=TOP_K, category_hint=category, now=now)
    kb_hits = search_kb(conn, ticket, role=role, k=3, category_hint=category)

    # 3. evidence + recommendation
    pack = build_evidence_pack(matches, kb_hits)
    llm_meta: dict = {"used": False, "reason": "not attempted"}
    rec = None
    if use_llm is not False and pack:
        rec, llm_meta = _llm_recommend(ticket, cls, pack)
    if rec is None:
        rec = recommend_extractive(ticket, pack)
    rec.setdefault("groups", group_resolutions(pack))

    # 4. gate
    resolved = [i for i in pack if i["source_type"] == "ticket"]
    cited = {c["source_id"] for p in rec.get("paths", [])[:1] for st in p["steps"] for c in st["citations"]}
    cited |= set((rec.get("paths") or [{}])[0].get("supporting_ids", []))
    n_steps = sum(len(p["steps"]) for p in rec.get("paths", []))
    repairs = int(rec.get("citation_repairs", 0))
    status = rec.get("status", "none")
    if status == "recommended" and not rec.get("paths"):
        status = "none"
    gate = decide(GateInput(
        cls_conf=cls["category"]["confidence"],
        top_match_sim=max((i["similarity"] for i in resolved), default=0.0),
        evidence_agreement=agreement_for(cited, rec["groups"]) if resolved else 0.0,
        citation_validity=(n_steps / (n_steps + repairs)) if (n_steps + repairs) else 0.0,
        recommendation_status=status,
        citation_repairs=repairs,
        n_resolved_matches=len(pack),
    )).to_dict()
    gate["suggested_assignment_group"] = _assignment_group_hint(category, matches)
    if gate["decision"] == "ESCALATE" and not rec.get("clarifying_questions"):
        from app.recommender.extractive import clarifying_questions
        rec["clarifying_questions"] = clarifying_questions(ticket)

    duplicates = [m["ticket_id"] for m in matches if m.get("is_duplicate_candidate")]
    result = {
        "run_id": new_run_id(),
        "input": ticket,
        "classification": cls,
        "matches": matches,
        "possible_duplicates": duplicates,
        "evidence_pack": pack,
        "recommendation": rec,
        "gate": gate,
        "llm_meta": llm_meta,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }
    if persist:
        save_run(conn, {
            "run_id": result["run_id"], "user_role": role, "input_redacted": ticket,
            "classification": cls,
            "retrieved": [{k: m.get(k) for k in ("ticket_id", "title", "status", "sensitivity", "scores",
                                                 "reasons", "is_duplicate_candidate")} for m in matches],
            "evidence_pack": pack, "recommendation": rec, "gate": gate, "llm_meta": llm_meta,
            "latency_ms": result["latency_ms"],
        })
    return result


def taxonomy_children(category: str) -> list[str]:
    return get_taxonomy()["categories"].get(category, [])
