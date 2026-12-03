"""Priority rules (FR-01). Rules can only RAISE priority to a floor, never lower it.

P1 is the highest priority. Each rule has a stable id and a human-readable reason that is
recorded in the classification output whenever the rule changes or confirms the priority.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

PRIORITY_ORDER = ["P1", "P2", "P3", "P4"]  # index 0 = most severe
_RANK = {p: i for i, p in enumerate(PRIORITY_ORDER)}

_OUTAGE = r"(down|outage|unavailable|offline|not\s+responding|unreachable|crash(?:ed|ing)?|inaccessible|not\s+working)"
_EVERYONE = (
    r"(all\s+(?:the\s+)?(?:users|staff|employees)|every(?:one|body)|company[\s-]?wide|"
    r"organi[sz]ation[\s-]?wide|whole\s+(?:company|organi[sz]ation)|entire\s+(?:company|organi[sz]ation)|"
    r"all\s+(?:sites|offices|branches|locations))"
)
_GROUP = (
    r"(entire\s+(?:team|department|floor|office|site)|whole\s+(?:team|department|floor|office)|"
    r"multiple\s+users|many\s+users|several\s+users|\d{2,}\s+users|all\s+(?:of\s+)?(?:my|our|the)\s+team|"
    r"(?:whole|entire|all\s+of)\s+(?:finance|hr|sales|it|support)\b)"
)
_NEG = r"(?<!not\s)(?<!no\s)"


@dataclass(frozen=True)
class Rule:
    rule_id: str
    floor: str
    reason: str
    pattern: re.Pattern
    env: str | None = None  # if set, the ticket's environment must match


def _rx(p: str) -> re.Pattern:
    return re.compile(p, re.IGNORECASE)


RULES: list[Rule] = [
    Rule("R_PROD_OUTAGE_ALL", "P1", "Production outage affecting all users",
         _rx(rf"(\b(prod|production)\b.{{0,60}}\b{_OUTAGE}\b.{{0,60}}{_EVERYONE}|{_EVERYONE}.{{0,60}}\b{_OUTAGE}\b)")),
    Rule("R_PROD_OUTAGE", "P1", "Production system outage",
         _rx(rf"(\b(prod|production)\b[^.]{{0,50}}\b{_OUTAGE}\b|\b(complete|total|full|major)\s+outage\b)")),
    Rule("R_SECURITY_BREACH", "P1", "Security breach / compromise / ransomware reported",
         _rx(r"\b(security\s+breach|data\s+breach|breached|compromised\s+(?:account|server|host|credentials)|"
             r"ransomware|data\s+exfiltration|unauthori[sz]ed\s+access)\b")),
    Rule("R_DATA_LOSS", "P1", "Data loss or corruption reported",
         _rx(r"\b(data\s+loss|lost\s+(?:all\s+)?data|data\s+(?:was\s+|got\s+)?(?:deleted|wiped)|data\s+corruption|corrupted\s+database)\b")),
    Rule("R_ALL_USERS", "P2", "Impact reported for all users / company-wide",
         _rx(_NEG + _EVERYONE)),
    Rule("R_TEAM_IMPACT", "P2", "Impact reported for an entire team or multiple users",
         _rx(_NEG + _GROUP)),
]


def raise_to(priority: str, floor: str) -> str:
    """Return the more severe of `priority` and `floor` (never lowers)."""
    if priority not in _RANK:
        return floor
    return floor if _RANK[floor] < _RANK[priority] else priority


def apply_rules(text: str, ml_priority: str, environment: str | None = None) -> tuple[str, list[dict]]:
    """Apply raise-only rules. Returns (final_priority, rule_hits).

    rule_hits lists every rule that fired (rule_id, reason, floor), even if the ML priority
    was already at or above the floor; the final priority is never lower than ml_priority.
    """
    text = text or ""
    env = (environment or "").strip().lower()
    final = ml_priority
    hits: list[dict] = []
    for r in RULES:
        if r.env and r.env != env:
            continue
        if r.pattern.search(text):
            hits.append({"rule_id": r.rule_id, "reason": r.reason, "floor": r.floor})
            final = raise_to(final, r.floor)
    return final, hits
