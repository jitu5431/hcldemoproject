"""Deterministic synthetic IT-ticket dataset generator.

Run:  uv run python -m data.generate.gen_synthetic

Writes data/processed/tickets.csv, kb.jsonl and DATASET_CARD.md (see docs/DATA_CONTRACT.md).
Pure stdlib, seed 42, no wall-clock time, no network: re-running gives byte-identical files.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

from data.generate import content as K

SEED = 42
REF_NOW = datetime(2026, 11, 30, 12, 0, 0)
HIST_START = datetime(2025, 6, 1, 8, 0, 0)
OUT_DIR = Path(__file__).resolve().parents[1] / "processed"

COLUMNS = ["ticket_id", "title", "description", "symptoms", "application", "affected_service",
           "environment", "category", "subcategory", "priority", "intent", "status",
           "assignment_group", "created_at", "resolved_at", "resolution_notes", "root_cause",
           "kb_refs", "cluster_id", "sensitivity", "split", "is_synthetic", "label_source",
           "hard_case"]
KB_COLUMNS = ["kb_id", "title", "body", "application", "category", "subcategory", "approved",
              "sensitivity", "is_synthetic"]

# Priority = f(impact, urgency); both are expressed as explicit phrases in the description.
PRIORITY_MATRIX = {
    ("low", "low"): "P4", ("low", "normal"): "P4", ("low", "high"): "P3",
    ("single", "low"): "P4", ("single", "normal"): "P3", ("single", "high"): "P2",
    ("team", "low"): "P3", ("team", "normal"): "P2", ("team", "high"): "P2",
    ("org", "low"): "P2", ("org", "normal"): "P1", ("org", "high"): "P1",
}
IMPACT_GIVEN_BASE = {
    "P1": [("org", 0.72), ("team", 0.28)],
    "P2": [("team", 0.55), ("single", 0.35), ("org", 0.10)],
    "P3": [("single", 0.82), ("team", 0.11), ("low", 0.05), ("org", 0.02)],
    "P4": [("low", 0.62), ("single", 0.38)],
}
URGENCY_DIST = [("low", 0.1), ("normal", 0.74), ("high", 0.16)]
RESOLVE_HOURS = {"P1": (1, 8), "P2": (3, 30), "P3": (6, 96), "P4": (12, 240)}

# Clusters with a currently ongoing burst of open tickets (duplicate-of-open-incident demo).
BURST_CLUSTERS = ["vpn_gateway_outage", "wifi_ap_floor", "printer_queue_stuck", "phish_campaign",
                  "server_disk_full", "salesforce_sso_login"]

TYPO_SUBS = {"please": "pls", "password": "pwd", "cannot": "cant", "because": "bcoz", "you": "u",
             "working": "workin", "again": "agian", "laptop": "laptp", "outlook": "outlok",
             "access": "acess", "error": "eror", "since": "sinc"}


# --------------------------------------------------------------------------- helpers
def wchoice(rng: Random, pairs):
    r = rng.random() * sum(w for _, w in pairs)
    for v, w in pairs:
        r -= w
        if r <= 0:
            return v
    return pairs[-1][0]


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def fmt_dt(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S")


def rand_dt(rng: Random, start: datetime, end: datetime) -> datetime:
    span = int((end - start).total_seconds())
    d = start + timedelta(seconds=rng.randint(0, max(span, 1)))
    if rng.random() < 0.75:  # mostly business hours
        cand = d.replace(hour=rng.randint(8, 18), minute=rng.randint(0, 59), second=rng.randint(0, 59))
        if start <= cand <= end:
            d = cand
    return d


def add_typos(rng: Random, text: str) -> str:
    out = []
    for w in text.split(" "):
        if rng.random() < 0.12:
            low = w.lower()
            if low in TYPO_SUBS:
                w = TYPO_SUBS[low]
            elif len(w) > 4 and w.isalpha():
                i = rng.randint(1, len(w) - 2)
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out)


def fake_pii(rng: Random) -> str:
    first, last = rng.choice(K.FIRST), rng.choice(K.LAST)
    kind = wchoice(rng, [("email", 3), ("phone", 2), ("ip", 2), ("host", 2), ("fqdn", 1), ("pwd", 0.6)])
    if kind == "email":
        return rng.choice(["My email is {e}.", "Contact: {e}", "Please reply to {e}."]).format(
            e=f"{first}.{last}@corp-example.com")
    if kind == "phone":
        return rng.choice(["Call me back on {p}.", "Mobile: {p}", "Reachable at {p}."]).format(
            p=f"+1-555-01{rng.randint(0, 99):02d}")
    if kind == "ip":
        ip = rng.choice([f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
                         f"192.0.2.{rng.randint(1, 254)}"])
        return rng.choice(["IP address {i}.", "My IP shows {i}.", "Laptop IP: {i}"]).format(i=ip)
    if kind == "host":
        h = f"LT-{rng.choice(['PUN', 'LON', 'DAL', 'FRA', 'SGP', 'NOI'])}-{rng.randint(10000, 99999)}"
        return rng.choice(["Hostname {h}.", "Asset tag / hostname: {h}", "Device {h}."]).format(h=h)
    if kind == "fqdn":
        return f"Server: srv-app-{rng.randint(1, 40):02d}.corp-example.local."
    return f"temp password: {rng.choice(['Xyz123!', 'Welcome#2026', 'Passw0rd!Test'])}"


# --------------------------------------------------------------------------- generator
class Generator:
    def __init__(self) -> None:
        self.rng = Random(SEED)
        self.clusters = K.CLUSTERS
        self.by_key = {}
        for i, c in enumerate(self.clusters, start=1):
            c["cluster_id"] = f"C{i:03d}"
            c["kb_ids"] = []
            self.by_key[c["key"]] = c
        self.kb_rows = self._build_kb()
        self.rows: list[dict] = []
        self.query_mode = False
        self.siblings = {
            c["key"]: [o for o in self.clusters if o is not c and
                       (o["subcategory"] == c["subcategory"] or o["application"] == c["application"])]
            for c in self.clusters}
        self.synonyms = [(re.compile(p, re.IGNORECASE), reps) for p, reps in K.TEXT_SYNONYMS]

    def paraphrase(self, text: str) -> str:
        """Randomly swap words/phrases for synonyms (stronger for query tickets)."""
        r = self.rng
        prob = 0.7 if self.query_mode else 0.2

        def sub(m: re.Match, reps: list[str]) -> str:
            if r.random() >= prob:
                return m.group(0)
            rep = r.choice(reps)
            return cap(rep) if m.group(0)[:1].isupper() else rep

        for pat, reps in self.synonyms:
            text = pat.sub(lambda m, reps=reps: sub(m, reps), text)
        return text

    # ------------------------------------------------------------------ KB
    def _build_kb(self) -> list[dict]:
        rows = []
        for i, (title, keys, approved, sens) in enumerate(K.KB_DEFS, start=1):
            kb_id = f"KB-{i:03d}"
            cls = [self.by_key[k] for k in keys]
            for c in cls:
                c["kb_ids"].append(kb_id)
            first = cls[0]
            app = first["application"]
            parts = [f"Summary: {title}. Applies to {app} ({first['affected_service']}). "
                     f"Use this article when a user reports one of the symptoms below."]
            for c in cls:
                issue = c["issues"][0].replace("{a}", app)
                syms = "; ".join(s.replace("{a}", app) for s in c["symptoms"][:3])
                steps = " ".join(f"{n}. {s}." for n, s in enumerate(c["steps"], start=1))
                parts.append(f"Scenario - {issue}. Symptoms: {syms}. Cause: {c['root_cause']} "
                             f"Resolution: {steps}")
                if c["alt"]:
                    alt = " ".join(f"{n}. {s}." for n, s in enumerate(c["alt"]["steps"], start=1))
                    parts.append(f"Alternative cause seen in some cases: {c['alt']['root_cause']} "
                                 f"Alternative resolution: {alt}")
            grp = first["assignment_group"]
            parts.append("Verification: confirm with the user that the original symptom is gone, "
                         "ask them to repeat the action that failed, and record the outcome in the ticket.")
            parts.append(f"Escalation: if the steps do not resolve the issue, or more than one user is "
                         f"affected, escalate to {grp} with the error text, time of occurrence, "
                         f"hostname and the steps already performed.")
            body = "\n\n".join(parts)
            pads = ["Notes: never ask users to share passwords over chat or email; use the approved "
                    "identity verification process before making account changes.",
                    "Record the knowledge article number in the resolution notes so that it can be "
                    "reused and its usefulness tracked over time.",
                    "If the same issue recurs within 7 days for the same user, link the tickets and "
                    "consider raising a problem record."]
            for p in pads:
                if len(body.split()) >= 150:
                    break
                body += "\n\n" + p
            n_words = len(body.split())
            assert 150 <= n_words <= 400, (kb_id, n_words)
            rows.append({"kb_id": kb_id, "title": title, "body": body, "application": app,
                         "category": first["category"], "subcategory": first["subcategory"],
                         "approved": approved, "sensitivity": sens, "is_synthetic": 1})
        return rows

    # ------------------------------------------------------------------ text
    def alias(self, app: str) -> str:
        return self.rng.choice(K.APP_ALIASES[app]) if app in K.APP_ALIASES else app

    def context(self) -> str:
        r = self.rng
        role = r.choice(K.ROLES)
        return r.choice(K.CONTEXT_TEMPLATES).format(
            role=role, Role=cap(role), loc=r.choice(K.LOCATIONS), device=r.choice(K.DEVICES),
            dept=r.choice(K.DEPTS))

    def closing(self) -> str:
        return self.rng.choice(K.CLOSINGS).format(First=cap(self.rng.choice(K.FIRST)))

    def sensitivity(self, cl_category: str, app: str) -> tuple[str, bool]:
        """Return (level, add_restricted_note)."""
        r = self.rng.random()
        if cl_category == "Security":
            return ("restricted" if r < 0.9 else "internal"), False
        if app == "Payroll Portal" and r < 0.25:
            return "restricted", True
        if r < 0.03:
            return "restricted", True
        if r < 0.14:
            return "public", False
        return "internal", False

    def impact_urgency(self, base: str, intent: str) -> tuple[str, str]:
        r = self.rng
        if intent == "question":
            return "low", wchoice(r, [("low", 0.4), ("normal", 0.6)])
        return wchoice(r, IMPACT_GIVEN_BASE[base]), wchoice(r, URGENCY_DIST)

    def title_for(self, cl: dict, urgency: str) -> str:
        r = self.rng
        a = self.alias(cl["application"])
        pool = cl["issues"] if self.query_mode else cl["issues"][:-1]
        issue = r.choice(pool).replace("{a}", a)
        has_app = a in issue
        opts = [cap(issue), cap(issue), issue.lower()]
        if not has_app:
            opts += [f"{cap(a)} - {issue}", f"{cap(a)}: {issue}", f"Issue with {a}: {issue}"]
        opts += [f"{cap(issue)} {r.choice(K.WHEN)}", f"Help - {issue}"]
        t = r.choice(opts)
        if urgency == "high" and r.random() < 0.4:
            t = "URGENT: " + t
        if r.random() < 0.03:
            t = f"Problem with {a}"
        return self.paraphrase(t)[:120]

    def description(self, cl: dict, impact: str, urgency: str, pii: bool, note: bool,
                    path: str) -> tuple[str, str]:
        r = self.rng
        a = self.alias(cl["application"])
        if self.query_mode and r.random() < 0.2:
            a = r.choice(K.GENERIC_APP_REFS)
        # The last issue phrase and last symptom of every cluster are held out for val/test
        # queries, so a query never shares its exact phrasing with its history matches.
        issues, symptoms = cl["issues"], cl["symptoms"]
        if self.query_mode:
            issue = issues[-1] if r.random() < 0.7 else r.choice(issues[:-1])
            n_sym = wchoice(r, [(1, 0.6), (2, 0.4)])
            syms = [symptoms[-1]] if r.random() < 0.7 else [r.choice(symptoms[:-1])]
            if n_sym == 2:
                syms.append(r.choice([x for x in symptoms[:-1] if x not in syms]))
        else:
            issue = r.choice(issues[:-1])
            n_sym = min(len(symptoms) - 1, wchoice(r, [(1, 0.35), (2, 0.4), (3, 0.25)]))
            syms = r.sample(symptoms[:-1], n_sym)
        issue = issue.replace("{a}", a)
        syms = [x.replace("{a}", a) for x in syms]
        style = wchoice(r, [("first", 0.5), ("third", 0.22), ("terse", 0.15), ("long", 0.13)])
        impact_txt = r.choice(K.IMPACT_PHRASES[impact])
        urg_txt = r.choice(K.URGENCY_PHRASES[urgency])
        err_p = 0.2 if self.query_mode else 0.45
        err = r.choice(cl["errors"]) if cl["errors"] and r.random() < err_p else ""
        parts: list[str] = []
        if style == "terse":
            parts = [cap(issue) + ".", cap(syms[0]) + ".", impact_txt, urg_txt]
            if err:
                parts.insert(1, f"error: {err}")
        else:
            g = r.choice(K.GREETINGS)
            if g and style != "third":
                parts.append(g)
            if style == "third":
                parts.append(f"{r.choice(['User', 'Caller', 'Customer', 'Requester'])} reports that {issue}.")
                if r.random() < 0.6:
                    parts.append(self.context())
            else:
                if r.random() < 0.65:
                    parts.append(self.context())
                parts.append(f"{cap(issue)} {r.choice(K.WHEN)}." if r.random() < 0.5 else f"{cap(issue)}.")
            if r.random() < 0.5:
                parts.append(" ".join(cap(s) + "." for s in syms))
            else:
                parts.append("Symptoms: " + "; ".join(syms) + ".")
            if err:
                parts.append(r.choice(["Error message: \"{e}\"", "Getting '{e}'.", "It says: {e}"]).format(e=err))
            if style == "long":
                parts.append(r.choice(K.TRIED))
                parts.append(f"This started {r.choice(K.WHEN)} and is getting in the way of daily work.")
            elif r.random() < 0.4:
                parts.append(r.choice(K.TRIED))
            parts.append(impact_txt)
            if urg_txt:
                parts.append(urg_txt)
        if r.random() < (0.2 if self.query_mode else 0.12) and self.siblings[cl["key"]]:
            other = r.choice(self.siblings[cl["key"]])
            x = r.choice(other["issues"]).replace("{a}", self.alias(other["application"]))
            parts.insert(max(1, len(parts) - 2), r.choice(K.SIBLING_NOISE).format(x=x))
        if note:
            parts.append(r.choice(K.RESTRICTED_NOTES))
        if pii:
            parts.insert(max(1, len(parts) - 1), fake_pii(r))
        if style != "terse":
            parts.append(self.closing())
        text = self.paraphrase(" ".join(p for p in parts if p))
        if r.random() < 0.10:
            text = text.lower().rstrip(".")
        if r.random() < 0.08:
            text = add_typos(r, text)
        return text, "; ".join(syms)

    def resolution_notes(self, steps: list[str], root_cause: str) -> str:
        r = self.rng
        steps = list(steps)
        if len(steps) > 3 and r.random() < 0.25:
            del steps[r.randint(1, len(steps) - 1)]
        if len(steps) > 3 and r.random() < 0.15:
            i = r.randint(1, len(steps) - 2)
            steps[i], steps[i + 1] = steps[i + 1], steps[i]
        out = []
        for s in steps:
            for k, syns in K.STEP_SYNONYMS.items():
                if s.startswith(k + " ") and r.random() < 0.4:
                    s = r.choice(syns) + s[len(k):]
                    break
            out.append(s)
        fmt = r.choice(["numbered", "numbered", "semi", "arrow", "prose"])
        if fmt == "numbered":
            body = "\n".join(f"{i}. {s}." for i, s in enumerate(out, start=1))
        elif fmt == "semi":
            body = "Steps: " + "; ".join(out) + "."
        elif fmt == "arrow":
            body = "Performed: " + " -> ".join(out) + "."
        else:
            body = "First, " + out[0][:1].lower() + out[0][1:] + ". " + " ".join(
                ("Then " if i < len(out) - 1 else "Finally ") + s[:1].lower() + s[1:] + "."
                for i, s in enumerate(out[1:]))
        pre, suf = r.choice(K.NOTE_PREFIX), r.choice(K.NOTE_SUFFIX)
        cause = f" Cause: {root_cause}" if r.random() < 0.35 else ""
        return " ".join(x for x in [pre, body] if x) + cause + " " + suf

    # ------------------------------------------------------------------ rows
    def base_row(self, **kw) -> dict:
        row = {c: "" for c in COLUMNS}
        row.update(is_synthetic=1, label_source="generated", kb_refs="[]")
        row.update(kw)
        return row

    def cluster_row(self, cl: dict, split: str, created: datetime, status: str, hard_case: str = "",
                    impact: str | None = None, urgency: str | None = None, path: str = "main",
                    text: tuple[str, str] | None = None) -> dict:
        r = self.rng
        iu = self.impact_urgency(cl["priority"], cl["intent"])
        impact = impact or iu[0]
        urgency = urgency or iu[1]
        if impact == "low" and urgency == "high":  # "no rush" + "urgent" would contradict itself
            urgency = "normal"
        priority = PRIORITY_MATRIX[(impact, urgency)]
        sens, note = self.sensitivity(cl["category"], cl["application"])
        pii = sens != "public" and r.random() < 0.27
        if text is None:
            title = self.title_for(cl, urgency)
            desc, syms = self.description(cl, impact, urgency, pii, note, path)
        else:
            title, desc = text
            syms = r.choice(cl["symptoms"]).replace("{a}", cl["application"])
            if hard_case != "vague":  # vague tickets carry no impact signal on purpose
                extra = [r.choice(K.IMPACT_PHRASES[impact]), r.choice(K.URGENCY_PHRASES[urgency]),
                         self.closing()]
                desc = " ".join(x for x in [desc] + extra if x)
            if pii:
                desc += " " + fake_pii(r)
        row = self.base_row(
            title=title, description=desc, symptoms=syms, application=cl["application"],
            affected_service=cl["affected_service"], environment=r.choice(cl["envs"]),
            category=cl["category"], subcategory=cl["subcategory"], priority=priority,
            intent=cl["intent"], status=status, assignment_group=cl["assignment_group"],
            created_at=fmt_dt(created), cluster_id=cl["cluster_id"], sensitivity=sens,
            split=split, hard_case=hard_case)
        if status in ("resolved", "closed"):
            lo, hi = RESOLVE_HOURS[priority]
            resolved = created + timedelta(minutes=r.randint(lo * 60, hi * 60))
            if resolved > REF_NOW:
                resolved = REF_NOW - timedelta(minutes=r.randint(5, 120))
            if status == "closed" and resolved > REF_NOW - timedelta(days=7):
                status = "resolved"
            src = cl["alt"] if path == "alt" else cl
            row.update(status=status, resolved_at=fmt_dt(resolved),
                       resolution_notes=self.resolution_notes(src["steps"], src["root_cause"]),
                       root_cause=src["root_cause"])
            if path == "main" and cl["kb_ids"] and r.random() < 0.8:
                row["kb_refs"] = json.dumps(cl["kb_ids"])
        return row

    # ------------------------------------------------------------------ splits
    def history(self) -> None:
        r = self.rng
        hist_end = REF_NOW - timedelta(days=2)
        burst_n = {k: r.randint(2, 4) for k in BURST_CLUSTERS}
        extra = Counter(t for t, *_ in K.DECOYS)
        extra.update(burst_n)
        for cl in self.clusters:
            # 3-12 history tickets per cluster in total, including burst and decoy-style ones
            n = max(3, min(12 - extra[cl["key"]], round(r.gauss(9.6, 2.4))))
            paths = ["main"] * n
            if cl["alt"]:
                paths = ["main" if i % 2 == 0 else "alt" for i in range(n)]
                r.shuffle(paths)
            for path in paths:
                if r.random() < 0.06:
                    created = rand_dt(r, REF_NOW - timedelta(days=21), REF_NOW - timedelta(hours=2))
                    status = r.choice(["open", "in_progress"])
                else:
                    created = rand_dt(r, HIST_START, hist_end)
                    status = "closed" if r.random() < 0.45 else "resolved"
                hc = "conflicting" if cl["alt"] else ""
                self.rows.append(self.cluster_row(cl, "history", created, status, hc, path=path))
        # ongoing bursts: several open tickets for the same cluster in the last 5 days
        for key in BURST_CLUSTERS:
            cl = self.by_key[key]
            for _ in range(burst_n[key]):
                created = rand_dt(r, REF_NOW - timedelta(days=5), REF_NOW - timedelta(hours=1))
                self.rows.append(self.cluster_row(cl, "history", created,
                                                  r.choice(["open", "in_progress"])))
        # decoy-style history tickets (true cluster, wording of another cluster)
        for true_key, _decoy, titles, cores in K.DECOYS:
            cl = self.by_key[true_key]
            created = rand_dt(r, HIST_START, hist_end)
            desc = " ".join(x for x in [self.context() if r.random() < 0.5 else "", cores[1]] if x)
            self.rows.append(self.cluster_row(cl, "history", created, "resolved", "decoy",
                                              text=(titles[2], desc)))

    def query_created(self, recent: bool = False) -> datetime:
        days = 3 if recent else 30
        return rand_dt(self.rng, REF_NOW - timedelta(days=days), REF_NOW - timedelta(minutes=30))

    def queries(self) -> None:
        r = self.rng
        self.query_mode = True
        normal_pool = [c for c in self.clusters if not c["alt"] and c["key"] not in BURST_CLUSTERS]
        r.shuffle(normal_pool)
        # P1-base clusters describe outages in their own wording, so they cannot be "single user"
        near_pool = [c for c in normal_pool if c["priority"] != "P1"]
        r.shuffle(near_pool)
        conflicting = [c for c in self.clusters if c["alt"]]
        decoys = list(K.DECOYS)
        r.shuffle(decoys)
        bursts = [self.by_key[k] for k in BURST_CLUSTERS]
        for si, split in enumerate(["val", "test"]):
            # normal: 3 recent duplicates of ongoing open incidents + 77 from distinct clusters
            for cl in bursts[si * 3:(si + 1) * 3]:
                self.rows.append(self.cluster_row(cl, split, self.query_created(True), "open"))
            start = si * 72
            for i in range(77):
                cl = normal_pool[(start + i) % len(normal_pool)]
                self.rows.append(self.cluster_row(cl, split, self.query_created(), "open"))
            # decoy (16)
            for i in range(16):
                true_key, _dk, titles, cores = decoys[(si * 6 + i) % len(decoys)]
                cl = self.by_key[true_key]
                desc = " ".join(x for x in [r.choice(K.GREETINGS), self.context() if r.random() < 0.6 else "",
                                            cores[0], r.choice(K.TRIED)] if x)
                if r.random() < 0.15:
                    desc = desc.lower()
                self.rows.append(self.cluster_row(cl, split, self.query_created(), "open", "decoy",
                                                  text=(r.choice(titles[:2]), desc)))
            # vague (7 determinable + 7 undeterminable)
            for key, title, desc in K.VAGUE_DETERMINABLE[si * 7:(si + 1) * 7]:
                cl = self.by_key[key]
                row = self.cluster_row(cl, split, self.query_created(), "open", "vague",
                                       impact="low" if cl["priority"] == "P4" else "single",
                                       urgency="normal", text=(title, desc))
                row.update(symptoms="", priority="P4" if cl["priority"] == "P4" else "P3")
                self.rows.append(row)
            for title, desc, cat, sub in K.VAGUE_GENERIC[si * 7:(si + 1) * 7]:
                self.rows.append(self.base_row(
                    title=title, description=desc, category=cat, subcategory=sub, priority="P3",
                    intent="incident", status="open", assignment_group="Service Desk L1",
                    environment="prod", created_at=fmt_dt(self.query_created()),
                    sensitivity="internal", split=split, hard_case="vague"))
            # conflicting (13)
            for i in range(13):
                cl = conflicting[(i + si * 3) % len(conflicting)]
                self.rows.append(self.cluster_row(cl, split, self.query_created(), "open", "conflicting"))
            # out of scope (14)
            for title, desc, cat, sub, intent, prio, app, svc in K.OUT_OF_SCOPE[si * 14:(si + 1) * 14]:
                ctx = self.context() if r.random() < 0.5 else ""
                self.rows.append(self.base_row(
                    title=title, description=" ".join(x for x in [ctx, desc, self.closing()] if x),
                    application=app, affected_service=svc, environment="prod", category=cat,
                    subcategory=sub, priority=prio, intent=intent, status="open",
                    assignment_group="Service Desk L1", created_at=fmt_dt(self.query_created()),
                    sensitivity="public" if r.random() < 0.3 else "internal", split=split,
                    hard_case="out_of_scope"))
            # near priority (13): same issue, impact pushes priority away from the cluster base
            for i in range(13):
                cl = near_pool[(si * 13 + i) % len(near_pool)]
                if cl["priority"] in ("P1", "P2"):
                    imp, urg = "single", r.choice(["low", "normal"])
                elif r.random() < 0.5:
                    imp, urg = "org", r.choice(["normal", "high"])
                else:
                    imp, urg = "team", r.choice(["normal", "high"])
                self.rows.append(self.cluster_row(cl, split, self.query_created(), "open",
                                                  "near_priority", impact=imp, urgency=urg))

    # ------------------------------------------------------------------ ids + output
    def assign_ids(self) -> None:
        r = self.rng
        order = sorted(range(len(self.rows)), key=lambda i: (self.rows[i]["created_at"], i))
        counters = {"INC": 100000 + r.randint(0, 900), "REQ": 200000 + r.randint(0, 900)}
        for i in order:
            row = self.rows[i]
            prefix = "INC" if row["intent"] == "incident" else "REQ"
            counters[prefix] += r.randint(1, 9)
            row["ticket_id"] = f"{prefix}{counters[prefix]:06d}"

    def run(self) -> None:
        self.history()
        self.queries()
        self.assign_ids()
        split_order = {"history": 0, "val": 1, "test": 2}
        self.rows.sort(key=lambda x: (split_order[x["split"]], x["ticket_id"]))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUT_DIR / "tickets.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        with open(OUT_DIR / "kb.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for kb in sorted(self.kb_rows, key=lambda x: x["kb_id"]):
                f.write(json.dumps({k: kb[k] for k in KB_COLUMNS}, ensure_ascii=False) + "\n")
        (OUT_DIR / "DATASET_CARD.md").write_text(self.card(), encoding="utf-8")

    # ------------------------------------------------------------------ dataset card
    def card(self) -> str:
        rows = self.rows

        def table(title: str, field: str, splits=("history", "val", "test")) -> str:
            vals = sorted({x[field] or "(none)" for x in rows})
            lines = [f"### {title}", "", "| value | " + " | ".join(splits) + " | total |",
                     "|---|" + "---|" * (len(splits) + 1)]
            for v in vals:
                cnt = [sum(1 for x in rows if x["split"] == s and (x[field] or "(none)") == v) for s in splits]
                lines.append(f"| {v} | " + " | ".join(map(str, cnt)) + f" | {sum(cnt)} |")
            return "\n".join(lines) + "\n"

        split_c = Counter(x["split"] for x in rows)
        hist = [x for x in rows if x["split"] == "history"]
        per_cluster = Counter(x["cluster_id"] for x in hist)
        pii_re = re.compile(r"corp-example\.com|\+1-555-|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|LT-[A-Z]{3}-|password:")
        pii_n = sum(1 for x in rows if pii_re.search(x["description"]))
        approved = sum(1 for k in self.kb_rows if k["approved"] == 1)
        open_recent = sum(1 for x in hist if x["status"] in ("open", "in_progress")
                          and x["created_at"] >= fmt_dt(REF_NOW - timedelta(days=7)))
        return f"""# Dataset card: synthetic IT tickets (seed {SEED})

**Everything in this dataset is synthetic.** No real tickets, people, hosts or credentials are
included. Every row has `is_synthetic=1` and `label_source=generated`. Generated by
`uv run python -m data.generate.gen_synthetic` (pure Python stdlib, `random.Random({SEED})`, no LLM,
no network). Re-running produces byte-identical files. Reference "now" is `{fmt_dt(REF_NOW)}`;
every date is on or before it. Contract: `docs/DATA_CONTRACT.md`.

## Files
- `tickets.csv`: {len(rows)} tickets ({split_c['history']} history, {split_c['val']} val, {split_c['test']} test).
- `kb.jsonl`: {len(self.kb_rows)} KB articles ({approved} approved, {len(self.kb_rows) - approved} drafts with `approved=0`).

## How the data and labels were produced
- {len(self.clusters)} hand-written **root-cause clusters** spread over all {len(K.SUBCAT_TO_CAT)} subcategories
  of `app/core/taxonomy.yaml`. Each cluster fixes application, affected service, environment(s),
  category/subcategory, assignment group, base priority, intent, root cause, a canonical 3-6 step
  resolution and linked KB article(s). `cluster_id` (`C###`) is the gold label for duplicate retrieval.
- History: {min(per_cluster.values())}-{max(per_cluster.values())} tickets per cluster. Titles and descriptions are composed
  from per-cluster issue/symptom/error phrase pools, application aliases (e.g. "SAP GUI", "the ERP"),
  reporter context (role, site, device), several writing styles (first person, analyst-logged,
  terse, long), occasional lowercase and typos. Resolution notes paraphrase the canonical steps
  (synonyms, an occasional omitted or swapped step, analyst remarks).
- **Priority** is computed from two explicit textual signals: impact (request/"when you get a chance",
  single user, "entire team", "all users"/"production down") x urgency ("not urgent", none,
  "urgent - CEO presentation"). The impact is sampled conditional on the cluster's base priority, so
  priority is learnable from text but not a pure function of the cluster.
- **Sensitivity**: Security tickets are ~90% `restricted`; ~3% of other tickets are `restricted` and
  carry an HR/payroll note (Payroll Portal more often); ~11% `public`; the rest `internal`.
- **PII-like strings** (fake emails `@corp-example.com`, `+1-555-01xx` phones, `10.x`/`192.0.2.x` IPs,
  hostnames, rare fake "temp password") appear in {pii_n} descriptions ({pii_n / len(rows):.0%}); they exist to
  exercise the redaction layer. Public tickets never contain them.
- Ongoing incidents: {open_recent} open/in-progress history tickets were created in the 7 days before
  reference-now (bursts in {len(BURST_CLUSTERS)} clusters), and 6 val/test queries duplicate those bursts.
- val/test are open query tickets (no resolution), never indexed for retrieval.

## Hard cases (`hard_case`)
- `decoy`: wording overlaps a different cluster (e.g. "Outlook password expired" vs VPN password
  expired, "Teams slow" vs SAP slow, certificate errors on VPN vs on a web portal), but the true
  cluster is determinable from application/symptoms. {len(K.DECOYS)} decoy-style history tickets are seeded too.
- `vague`: very little information. Half keep a `cluster_id` (determinable, e.g. "sap says locked
  again??"), half have an empty `cluster_id` and no application.
- `conflicting`: from {sum(1 for c in self.clusters if c['alt'])} clusters whose history is split between two different
  resolution paths/root causes (history rows of those clusters are tagged too).
- `out_of_scope`: no matching cluster (empty `cluster_id`): facilities requests, unseen apps
  (Workday, Tableau, AutoCAD...). Category is the closest taxonomy value; application may be empty.
- `near_priority`: a known issue whose stated impact differs from the cluster's usual impact, so the
  priority differs from the cluster's base priority.

## Counts
{table('Split', 'split', ('history', 'val', 'test'))}
{table('Category', 'category')}
{table('Priority', 'priority')}
{table('Intent', 'intent')}
{table('Status', 'status')}
{table('Hard case', 'hard_case')}
{table('Sensitivity', 'sensitivity')}

## Known limitations
- Template-based text: vocabulary is richer than a single template but far narrower than real
  tickets; models may still overfit phrase pools. Metrics on this data are optimistic upper bounds.
- One canonical root cause per cluster (except the conflicting ones); real incidents are messier.
- Priority follows a clean impact x urgency rule; real priority labels are noisier.
- Decoy, vague and out-of-scope tickets are hand-written and few (~15-30 per split), so per-type
  metrics have wide confidence intervals.
- Timestamps are uniform over the history window with business-hour bias; no seasonality beyond
  that. English only.
"""


def main() -> None:
    g = Generator()
    g.run()
    rows = g.rows
    print(f"tickets: {len(rows)}  kb: {len(g.kb_rows)}  clusters: {len(g.clusters)}")
    for field in ("split", "category", "priority", "hard_case", "sensitivity", "intent", "status"):
        c = Counter(r[field] or "(none)" for r in rows)
        print(f"{field:12s} " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    q = [r for r in rows if r["split"] != "history"]
    c = Counter(r["hard_case"] or "(none)" for r in q)
    print("val+test hard_case " + ", ".join(f"{k}={v} ({v / len(q):.0%})" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
