"""Confidence-gate / fallback evaluation (FR-05), computed from the cached pipeline runs.

    uv run python -m eval.eval_fallback --split val|test [--refresh]

- Decision distribution (RECOMMEND / VERIFY / ESCALATE) per hard_case.
- Fallback rate (decision != RECOMMEND) on the hard cases where a confident fix is NOT appropriate:
  out_of_scope, vague tickets without a gold cluster, and conflicting-resolution tickets; versus the
  false-fallback rate on clean tickets (hard_case empty).
- Conflict detection: share of conflicting tickets whose recommendation status is conflicting_evidence
  (and the false-conflict rate on clean tickets).
- Calibration of the gate score against "recommendation correct" (= source-correct as defined in
  eval_recommendation: first path's supporting sources are a majority in the gold cluster; tickets without
  a path or without a gold cluster count as incorrect). Equal-width bins, ECE, reliability PNG.
- Accuracy per decision bucket (higher-confidence buckets should be more accurate).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval.eval_recommendation import REPORTS, ROOT, history_maps, run_pipeline, source_correct  # noqa: E402

FIGURES = REPORTS / "figures"
DECISIONS = ("RECOMMEND", "VERIFY", "ESCALATE")
N_BINS = 10


def case_of(gold: dict) -> str:
    """hard_case, with vague split by whether a gold cluster exists."""
    c = gold.get("hard_case") or "none"
    if c == "vague":
        return "vague_with_cluster" if gold.get("cluster_id") else "vague_no_cluster"
    return c


FALLBACK_EXPECTED = ("out_of_scope", "vague_no_cluster", "conflicting")


def calibration_bins(scores, correct, n_bins: int = N_BINS) -> tuple[float | None, list[dict]]:
    """Equal-width bins over [0, 1]; bin i holds lo < s <= hi (first bin includes 0). Returns (ECE, bins)."""
    s, c = np.asarray(scores, dtype=float), np.asarray(correct, dtype=float)
    if len(s) == 0:
        return None, []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (s >= lo) & (s <= hi) if k == 0 else (s > lo) & (s <= hi)
        if not m.any():
            bins.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "n": 0, "mean_score": None, "accuracy": None})
            continue
        ms, acc = float(s[m].mean()), float(c[m].mean())
        ece += m.sum() / len(s) * abs(ms - acc)
        bins.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "n": int(m.sum()),
                     "mean_score": round(ms, 4), "accuracy": round(acc, 4)})
    return round(float(ece), 4), bins


def plot_reliability(bins: list[dict], ece: float, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", linewidth=1, label="Perfect calibration")
    pts = [b for b in bins if b["n"]]
    ax.bar([(b["lo"] + b["hi"]) / 2 for b in pts], [b["accuracy"] for b in pts], width=0.09,
           color="#3b82f6", alpha=0.75, label="Share correct in bin")
    ax.plot([b["mean_score"] for b in pts], [b["accuracy"] for b in pts], marker="o", color="#1e3a8a",
            linewidth=1.2, label="Mean gate score vs share correct")
    for b in pts:
        ax.annotate(f"n={b['n']}", ((b["lo"] + b["hi"]) / 2, b["accuracy"]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=6, color="#374151")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Gate score")
    ax.set_ylabel("Recommendation source-correct")
    ax.set_title(f"{title}  (ECE={ece:.3f})", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def evaluate(split: str = "val", refresh: bool = False) -> dict:
    rows = run_pipeline(split, refresh)
    t2c, kb = history_maps()
    items = []
    for r in rows:
        g, res = r["gold"], r["result"]
        items.append({
            "ticket_id": g["ticket_id"], "case": case_of(g), "decision": res["gate"]["decision"],
            "score": float(res["gate"]["score"]), "status": res["recommendation"].get("status"),
            "correct": source_correct(res["recommendation"], g["cluster_id"], t2c, kb),
            "has_duplicate_flag": bool(res.get("possible_duplicates")),
        })

    by_case: dict[str, list[dict]] = defaultdict(list)
    for i in items:
        by_case[i["case"]].append(i)
    dist = {c: {"n": len(v), **{d: sum(i["decision"] == d for i in v) for d in DECISIONS}}
            for c, v in sorted(by_case.items())}

    hard = [i for i in items if i["case"] in FALLBACK_EXPECTED]
    clean = by_case.get("none", [])
    fallback = {
        "hard_case_definition": list(FALLBACK_EXPECTED),
        "fallback_rate_hard": _rate([i["decision"] != "RECOMMEND" for i in hard]),
        "n_hard": len(hard),
        "fallback_rate_by_hard_case": {c: _rate([i["decision"] != "RECOMMEND" for i in by_case.get(c, [])])
                                        for c in FALLBACK_EXPECTED},
        "escalate_rate_by_hard_case": {c: _rate([i["decision"] == "ESCALATE" for i in by_case.get(c, [])])
                                       for c in FALLBACK_EXPECTED},
        "false_fallback_rate_clean": _rate([i["decision"] != "RECOMMEND" for i in clean]),
        "false_escalate_rate_clean": _rate([i["decision"] == "ESCALATE" for i in clean]),
        "n_clean": len(clean),
        "conflict_detection_rate": _rate([i["status"] == "conflicting_evidence" for i in by_case.get("conflicting", [])]),
        "false_conflict_rate_clean": _rate([i["status"] == "conflicting_evidence" for i in clean]),
        "out_of_scope_recommended": sorted(i["ticket_id"] for i in by_case.get("out_of_scope", [])
                                           if i["decision"] == "RECOMMEND"),
        "out_of_scope_not_escalated": sorted(i["ticket_id"] for i in by_case.get("out_of_scope", [])
                                             if i["decision"] != "ESCALATE"),
        "clean_not_recommended": sorted(i["ticket_id"] for i in clean if i["decision"] != "RECOMMEND"),
    }

    ece, bins = calibration_bins([i["score"] for i in items], [i["correct"] for i in items])
    FIGURES.mkdir(parents=True, exist_ok=True)
    png = FIGURES / f"reliability_gate_{split}.png"
    plot_reliability(bins, ece, f"Gate score reliability ({split})", png)

    buckets = {}
    for d in DECISIONS:
        v = [i for i in items if i["decision"] == d]
        buckets[d] = {"n": len(v), "share_correct": _rate([i["correct"] for i in v]),
                      "mean_score": round(float(np.mean([i["score"] for i in v])), 4) if v else None}
    acc = [buckets[d]["share_correct"] for d in DECISIONS if buckets[d]["share_correct"] is not None]
    return {
        "split": split,
        "n": len(items),
        "decision_counts": dict(Counter(i["decision"] for i in items)),
        "decision_by_case": dist,
        "fallback": fallback,
        "calibration": {"correct_definition": "first path's supporting sources are a majority in the gold cluster",
                        "ece_10bins": ece, "bins": bins, "reliability_png": str(png.relative_to(ROOT))},
        "bucket_accuracy": buckets,
        "buckets_monotonic": all(a >= b for a, b in zip(acc, acc[1:])),
        "per_ticket": items,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", type=Path, default=REPORTS / "fallback_metrics.json")
    a = ap.parse_args(argv)
    r = evaluate(a.split, a.refresh)
    existing = json.loads(a.out.read_text()) if a.out.exists() else {}
    existing[a.split] = r
    a.out.write_text(json.dumps(existing, indent=2))
    print(f"split={a.split} n={r['n']} decisions={r['decision_counts']}")
    for c, d in r["decision_by_case"].items():
        print(f"  {c:<20} " + "  ".join(f"{k}={d[k]}" for k in ("n",) + DECISIONS))
    print(json.dumps({k: v for k, v in r["fallback"].items()}, indent=1))
    print(f"ECE={r['calibration']['ece_10bins']}  buckets={r['bucket_accuracy']}  monotonic={r['buckets_monotonic']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

hello