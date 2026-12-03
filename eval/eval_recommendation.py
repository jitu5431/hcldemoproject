"""Resolution-recommendation evaluation (FR-03 / FR-04): automatic *proxies* for usefulness + traceability.

    uv run python -m eval.eval_recommendation --split val|test [--refresh]

Each split ticket is run through the full pipeline ONCE
(`analyze(..., role="security_analyst", now=REF_NOW, persist=False, use_llm=False)`) and the result is
cached in reports/cache/pipeline_{split}.jsonl; eval_fallback and report.py reuse the cache. `--refresh`
re-runs the pipeline. use_llm=False means the extractive recommender is evaluated (the LLM path is not).

Metrics (definitions are load-bearing; see EVAL_REPORT.md):
- Source accuracy: a ticket's recommendation is *source-correct* when its first path exists and a strict
  majority (> 50 %) of the path's supporting sources belong to the query's gold cluster. A supporting
  ticket belongs to the cluster iff its cluster_id matches; a supporting KB article belongs to it iff some
  history ticket of the cluster references it in kb_refs. Queries without a gold cluster (out-of-scope,
  half the vague ones) can never be source-correct. Headline: share of *recommended* tickets (gate
  decision != ESCALATE) that are source-correct.
- Step coverage vs the gold cluster's canonical steps (data/generate/content.py). Strings are normalised
  with rapidfuzz `default_process`. A canonical step is *covered* if some recommended step (any path) has
  `token_set_ratio >= 70` with it; a recommended step is *on-target* if it reaches >= 70 with some canonical
  step. recall = covered / canonical, precision = on-target / recommended, F1 = harmonic mean. For
  clusters with two resolution paths (conflicting) the better F1 of the two canonical paths is used.
  Computed on recommended tickets that have a gold cluster.
- Traceability: share of recommended steps with >= 1 citation, and share whose citations ALL validate
  with app.recommender.validator.citation_valid against the run's own evidence pack.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from app.core.config import get_settings
from app.recommender.validator import citation_valid

ROOT = get_settings().root
REPORTS = ROOT / "reports"
CACHE = REPORTS / "cache"
REF_NOW = datetime(2026, 11, 30, 12, 0, 0)
EVAL_ROLE = "security_analyst"
STEP_MATCH = 70.0
INPUT_FIELDS = ("title", "description", "symptoms", "application", "environment")
GOLD_FIELDS = ("ticket_id", "cluster_id", "hard_case", "category", "subcategory", "priority", "intent",
               "sensitivity", "application")


# --------------------------------------------------------------------------- data
def load_split(split: str) -> list[dict]:
    with open(get_settings().processed_dir / "tickets.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return sorted(rows, key=lambda r: r["ticket_id"])


def ticket_input(row: dict) -> dict:
    return {k: (row.get(k) or None) for k in INPUT_FIELDS}


def canonical_paths() -> dict[str, list[list[str]]]:
    """cluster_id -> [main steps, alt steps?]; ids follow gen_synthetic (C001 = first CLUSTERS entry)."""
    from data.generate.content import CLUSTERS, _split  # noqa: PLC0415

    out = {}
    for i, c in enumerate(CLUSTERS, start=1):
        paths = [list(c["steps"])]
        if c.get("alt"):
            alt = c["alt"]["steps"]
            paths.append(list(alt) if isinstance(alt, list) else _split(alt))
        out[f"C{i:03d}"] = paths
    return out


def history_maps() -> tuple[dict[str, str], dict[str, set[str]]]:
    """(ticket_id -> cluster_id for history, cluster_id -> KB ids referenced by its history tickets)."""
    t2c, kb = {}, defaultdict(set)
    for r in load_split("history"):
        t2c[r["ticket_id"]] = r["cluster_id"]
        if r["cluster_id"]:
            kb[r["cluster_id"]].update(json.loads(r["kb_refs"] or "[]"))
    return t2c, dict(kb)


# --------------------------------------------------------------------------- pipeline cache
def cache_path(split: str) -> Path:
    return CACHE / f"pipeline_{split}.jsonl"


def run_pipeline(split: str, refresh: bool = False, limit: int | None = None) -> list[dict]:
    """[{gold: {...}, result: analyze(...)}] for every ticket of the split, cached on disk."""
    p = cache_path(split)
    if p.exists() and not refresh:
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if limit is None or len(rows) >= limit:
            return rows[:limit] if limit else rows
    from app.core.db import connect  # noqa: PLC0415
    from app.pipeline import analyze  # noqa: PLC0415

    tickets = load_split(split)[:limit] if limit else load_split(split)
    conn = connect()
    out = []
    try:
        for i, row in enumerate(tickets, 1):
            res = analyze(conn, ticket_input(row), role=EVAL_ROLE, now=REF_NOW, persist=False, use_llm=False)
            out.append({"gold": {k: row.get(k, "") for k in GOLD_FIELDS}, "result": res})
            if i % 25 == 0:
                print(f"  pipeline {split}: {i}/{len(tickets)}", flush=True)
    finally:
        conn.close()
    if limit is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, default=str) + "\n" for r in out))
    return out


# --------------------------------------------------------------------------- metric helpers
def source_in_cluster(source_id: str, cluster: str, t2c: dict[str, str], kb_by_cluster: dict[str, set[str]]) -> bool:
    if not cluster:
        return False
    if source_id.startswith("KB-"):
        return source_id in kb_by_cluster.get(cluster, set())
    return t2c.get(source_id) == cluster


def source_correct(rec: dict, cluster: str, t2c: dict[str, str], kb_by_cluster: dict[str, set[str]]) -> bool:
    """First path's supporting sources are a strict majority in the gold cluster."""
    paths = rec.get("paths") or []
    if not cluster or not paths:
        return False
    ids = paths[0].get("supporting_ids") or sorted({c["source_id"] for s in paths[0]["steps"] for c in s["citations"]})
    if not ids:
        return False
    hits = sum(source_in_cluster(s, cluster, t2c, kb_by_cluster) for s in ids)
    return hits / len(ids) > 0.5


def _best(a: str, cands: list[str]) -> float:
    a = default_process(a)
    return max((fuzz.token_set_ratio(a, default_process(c)) for c in cands), default=0.0)


def step_coverage(recommended: list[str], canonical: list[str], threshold: float = STEP_MATCH) -> dict:
    if not canonical:
        return {"recall": None, "precision": None, "f1": None}
    if not recommended:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    recall = sum(_best(c, recommended) >= threshold for c in canonical) / len(canonical)
    precision = sum(_best(r, canonical) >= threshold for r in recommended) / len(recommended)
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {"recall": recall, "precision": precision, "f1": f1}


def best_coverage(recommended: list[str], canonical_options: list[list[str]]) -> dict:
    scored = [step_coverage(recommended, c) for c in canonical_options if c]
    return max(scored, key=lambda m: m["f1"] or 0.0) if scored else {"recall": None, "precision": None, "f1": None}


def rec_steps(rec: dict) -> list[dict]:
    return [s for p in rec.get("paths") or [] for s in p.get("steps", [])]


def traceability(rec: dict, pack: list[dict]) -> dict:
    by_id = {i["source_id"]: i for i in pack}
    steps = rec_steps(rec)
    cited = [s for s in steps if s.get("citations")]
    valid = [s for s in cited if all(citation_valid(c, by_id) for c in s["citations"])]
    return {"n_steps": len(steps), "n_cited": len(cited), "n_valid": len(valid)}


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


# --------------------------------------------------------------------------- evaluation
def per_ticket(rows: list[dict]) -> list[dict]:
    t2c, kb = history_maps()
    canon = canonical_paths()
    out = []
    for r in rows:
        g, res = r["gold"], r["result"]
        rec = res["recommendation"]
        cluster = g["cluster_id"]
        steps = [s["action"] for s in rec_steps(rec)]
        cov = best_coverage(steps, canon.get(cluster, [])) if cluster and steps else \
            ({"recall": 0.0, "precision": 0.0, "f1": 0.0} if cluster else {"recall": None, "precision": None, "f1": None})
        tr = traceability(rec, res["evidence_pack"])
        out.append({
            "ticket_id": g["ticket_id"], "cluster_id": cluster, "hard_case": g["hard_case"] or "none",
            "decision": res["gate"]["decision"], "score": res["gate"]["score"],
            "status": rec.get("status"), "has_path": bool(rec.get("paths")),
            "recommended": res["gate"]["decision"] != "ESCALATE",
            "source_correct": source_correct(rec, cluster, t2c, kb),
            "coverage": cov, **tr,
        })
    return out


def _aggregate(items: list[dict]) -> dict:
    recd = [i for i in items if i["recommended"]]
    recd_gold = [i for i in recd if i["cluster_id"]]
    n_steps = sum(i["n_steps"] for i in recd)
    return {
        "n": len(items),
        "n_recommended": len(recd),
        "recommended_rate": round(len(recd) / len(items), 4) if items else None,
        "source_accuracy": _mean([float(i["source_correct"]) for i in recd]),
        "source_accuracy_gold_cluster_only": _mean([float(i["source_correct"]) for i in recd_gold]),
        "n_recommended_without_gold_cluster": len(recd) - len(recd_gold),
        "step_recall": _mean([i["coverage"]["recall"] for i in recd_gold]),
        "step_precision": _mean([i["coverage"]["precision"] for i in recd_gold]),
        "step_f1": _mean([i["coverage"]["f1"] for i in recd_gold]),
        "n_steps": n_steps,
        "steps_with_citation": round(sum(i["n_cited"] for i in recd) / n_steps, 4) if n_steps else None,
        "steps_citation_valid": round(sum(i["n_valid"] for i in recd) / n_steps, 4) if n_steps else None,
    }


def evaluate(split: str = "val", refresh: bool = False) -> dict:
    rows = run_pipeline(split, refresh)
    items = per_ticket(rows)
    by_case = defaultdict(list)
    for i in items:
        by_case[i["hard_case"]].append(i)
    all_steps = sum(i["n_steps"] for i in items)
    return {
        "split": split,
        "n": len(items),
        "role": EVAL_ROLE,
        "now": REF_NOW.isoformat(),
        "recommender_mode": dict(Counter(r["result"]["recommendation"].get("mode", "none") for r in rows)),
        "llm_used": sum(bool(r["result"]["llm_meta"].get("used")) for r in rows),
        "step_match_threshold": STEP_MATCH,
        "overall": _aggregate(items),
        "by_hard_case": {c: _aggregate(v) for c, v in sorted(by_case.items())},
        # traceability over every produced step, including escalated tickets' candidate paths
        "all_steps_citation_valid": round(sum(i["n_valid"] for i in items) / all_steps, 4) if all_steps else None,
        "per_ticket": items,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- manual review template
REVIEW_COLS = ["ticket_id", "hard_case", "gate_decision", "gate_score", "title", "description",
               "recommended_steps", "citations", "relevant_1to5", "actionable_1to5", "supported_1to5", "comment"]


def review_sample(rows: list[dict], n: int = 20) -> list[dict]:
    """Deterministic stratified sample: round-robin over (hard_case, decision) strata, ticket_id order."""
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["gold"]["ticket_id"]):
        strata[(r["gold"]["hard_case"] or "none", r["result"]["gate"]["decision"])].append(r)
    keys = sorted(strata)
    picked: list[dict] = []
    while len(picked) < n and any(strata[k] for k in keys):
        for k in keys:
            if strata[k] and len(picked) < n:
                picked.append(strata[k].pop(0))
    return picked


def write_review_csv(rows: list[dict], path: Path, n: int = 20) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for r in review_sample(rows, n):
            res = r["result"]
            steps = rec_steps(res["recommendation"])
            w.writerow({
                "ticket_id": r["gold"]["ticket_id"], "hard_case": r["gold"]["hard_case"] or "none",
                "gate_decision": res["gate"]["decision"], "gate_score": res["gate"]["score"],
                "title": res["input"].get("title") or "", "description": res["input"].get("description") or "",
                "recommended_steps": "\n".join(f"{k}. {s['action']}" for k, s in enumerate(steps, 1)),
                "citations": "\n".join(f"{k}. {c['source_id']}: \"{c['excerpt']}\""
                                       for k, s in enumerate(steps, 1) for c in s["citations"]),
                "relevant_1to5": "", "actionable_1to5": "", "supported_1to5": "", "comment": "",
            })
    return path


def save(results: dict, out: Path) -> None:
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing[results["split"]] = results
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(existing, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--refresh", action="store_true", help="re-run the pipeline instead of using the cache")
    ap.add_argument("--out", type=Path, default=REPORTS / "recommendation_metrics.json")
    a = ap.parse_args(argv)
    r = evaluate(a.split, a.refresh)
    save(r, a.out)
    rows = run_pipeline(a.split)
    csv_path = write_review_csv(rows, REPORTS / f"review_sample_{a.split}.csv")
    o = r["overall"]
    print(f"split={a.split} n={r['n']} modes={r['recommender_mode']} llm_used={r['llm_used']}")
    for k, v in o.items():
        print(f"  {k:<36} {v}")
    print("by hard_case:")
    for c, m in r["by_hard_case"].items():
        print(f"  {c:<14} n={m['n']:<3} rec={m['n_recommended']:<3} src_acc={m['source_accuracy']} "
              f"step_f1={m['step_f1']} valid={m['steps_citation_valid']}")
    print(f"wrote {a.out} and {csv_path}")


if __name__ == "__main__":
    main()
