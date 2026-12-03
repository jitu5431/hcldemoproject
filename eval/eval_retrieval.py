"""Retrieval evaluation: BM25 vs dense vs hybrid (with and without metadata re-rank).

Run: `uv run python -m eval.eval_retrieval --split val|test [--db PATH] [--artifacts DIR] [--out FILE]`
Requires the index (`uv run python -m app.retrieval.index_build`).

Queries: every ticket of the chosen split with a non-empty cluster_id. The query is built from the
ticket's title / description / symptoms / application / environment (no gold category hint, so the
classifier is not leaked). role = security_analyst, so ACL never hides gold tickets.

Relevance: history ticket h is relevant to q iff h.cluster_id == q.cluster_id (binary).

Metrics (k = 10 retrieved per query):
- Recall@5 / Recall@10: |relevant in top-k| / |relevant|, averaged over queries.
- MRR: 1 / rank of the first relevant ticket within the top 10 (0 if none), averaged.
- nDCG@10: binary gains, DCG = sum rel_i / log2(i + 1); ideal over min(|relevant|, 10).
- Hit@1 / Hit@5: 1 if a relevant ticket is at rank 1 / in the top 5. Precision@5: |relevant in top 5| / 5.
  (Recall@5 is capped below 1 because clusters hold up to 12 relevant tickets; hit@k and precision@5 are
  the user-facing view: "is a correct precedent on screen?")
- Decoy rate: share of queries where some *decoy* ranks strictly above the first relevant
  ticket in the top 10 (if no relevant ticket is in the top 10, any decoy in the top 10 counts).
  A decoy is a non-relevant history ticket (different cluster) whose title + description +
  symptoms share >= 2 distinct content tokens with the query *title* (lower-cased alphanumeric
  tokens of length >= 2, stopwords removed, `app.retrieval.bm25.content_tokens`).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.db import connect
from app.retrieval.bm25 import content_tokens
from app.retrieval.search import search_tickets

EVAL_ROLE = "security_analyst"
EVAL_NOW = datetime(2026, 11, 30, 12, 0, 0)  # data reference "now" (docs/DATA_CONTRACT.md)
TOP_K = 10
DECOY_MIN_SHARED_TOKENS = 2
CONFIGS = {  # name -> (mode, metadata re-rank)
    "bm25": ("bm25", True),
    "dense": ("dense", True),
    "hybrid_no_rerank": ("hybrid", False),
    "hybrid": ("hybrid", True),
}
METRICS = ("recall@5", "recall@10", "mrr", "ndcg@10", "decoy_rate", "hit@1", "hit@5", "precision@5")


def _query_metrics(ranked: list[str], relevant: set[str], decoys: set[str]) -> dict:
    top = ranked[:TOP_K]
    first_rel = next((i for i, t in enumerate(top) if t in relevant), None)
    dcg = sum(1.0 / math.log2(i + 2) for i, t in enumerate(top) if t in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), TOP_K)))
    above = top[:first_rel] if first_rel is not None else top
    return {
        "recall@5": len(relevant & set(top[:5])) / len(relevant),
        "recall@10": len(relevant & set(top)) / len(relevant),
        "mrr": 1.0 / (first_rel + 1) if first_rel is not None else 0.0,
        "ndcg@10": dcg / idcg if idcg else 0.0,
        "decoy_rate": 1.0 if any(t in decoys for t in above) else 0.0,
        "hit@1": 1.0 if top[:1] and top[0] in relevant else 0.0,
        "hit@5": 1.0 if relevant & set(top[:5]) else 0.0,
        "precision@5": len(relevant & set(top[:5])) / 5,
    }


def _mean(rows: list[dict]) -> dict:
    if not rows:
        return {m: None for m in METRICS} | {"n": 0}
    return {m: round(sum(r[m] for r in rows) / len(rows), 4) for m in METRICS} | {"n": len(rows)}


def evaluate(split: str = "val", db_path: Path | None = None, artifacts_dir: Path | None = None,
             limit: int | None = None) -> dict:
    conn = connect(db_path)
    try:
        history = [dict(r) for r in conn.execute(
            "SELECT ticket_id, cluster_id, title, description, symptoms FROM tickets WHERE split = 'history'")]
        if not history:
            raise SystemExit("No history tickets in the DB - run `uv run python -m app.retrieval.index_build` first.")
        by_cluster: dict[str, set[str]] = defaultdict(set)
        hist_tokens = {}
        for h in history:
            if h["cluster_id"]:
                by_cluster[h["cluster_id"]].add(h["ticket_id"])
            hist_tokens[h["ticket_id"]] = set(content_tokens(
                " ".join(x for x in (h["title"], h["description"], h["symptoms"]) if x)))
        queries = [dict(r) for r in conn.execute(
            "SELECT * FROM tickets WHERE split = ? AND cluster_id IS NOT NULL AND cluster_id != '' ORDER BY ticket_id",
            (split,))]
        queries = [q for q in queries if by_cluster.get(q["cluster_id"])]
        if limit:
            queries = queries[:limit]

        per_cfg: dict[str, list[dict]] = {c: [] for c in CONFIGS}
        per_cfg_case: dict[str, dict[str, list[dict]]] = {c: defaultdict(list) for c in CONFIGS}
        for q in queries:
            relevant = by_cluster[q["cluster_id"]]
            qt = set(content_tokens(q["title"]))
            decoys = {h for h, toks in hist_tokens.items()
                      if h not in relevant and len(qt & toks) >= DECOY_MIN_SHARED_TOKENS}
            case = q.get("hard_case") or "none"
            for name, (mode, rerank) in CONFIGS.items():
                res = search_tickets(conn, q, EVAL_ROLE, k=TOP_K, mode=mode, now=EVAL_NOW, rerank=rerank,
                                     artifacts_dir=artifacts_dir)
                m = _query_metrics([r["ticket_id"] for r in res], relevant, decoys)
                per_cfg[name].append(m)
                per_cfg_case[name][case].append(m)
    finally:
        conn.close()

    return {
        "split": split,
        "n_queries": len(queries),
        "role": EVAL_ROLE,
        "now": EVAL_NOW.isoformat(),
        "top_k": TOP_K,
        "decoy_definition": (
            f"query counted if a non-relevant history ticket sharing >= {DECOY_MIN_SHARED_TOKENS} distinct content "
            "tokens with the query title ranks above the first relevant ticket in the top 10 (or anywhere in the top "
            "10 if none is relevant)"
        ),
        "overall": {name: _mean(rows) for name, rows in per_cfg.items()},
        "by_hard_case": {
            name: {case: _mean(rows) for case, rows in sorted(cases.items())} for name, cases in per_cfg_case.items()
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def _table(results: dict) -> str:
    header = f"{'config':<18}" + "".join(f"{m:>12}" for m in METRICS) + f"{'n':>6}"
    lines = [header, "-" * len(header)]
    for name, m in results["overall"].items():
        lines.append(f"{name:<18}" + "".join(f"{(m[k] if m[k] is not None else float('nan')):>12.3f}" for k in METRICS)
                     + f"{m['n']:>6}")
    lines.append("")
    lines.append("hybrid by hard_case:")
    for case, m in results["by_hard_case"].get("hybrid", {}).items():
        lines.append(f"  {case:<16}" + "".join(f"{m[k]:>12.3f}" for k in METRICS) + f"{m['n']:>6}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--db", type=Path, default=None)
    p.add_argument("--artifacts", type=Path, default=None)
    p.add_argument("--out", type=Path, default=get_settings().root / "reports" / "retrieval_metrics.json")
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N queries")
    a = p.parse_args(argv)
    results = evaluate(a.split, a.db, a.artifacts, a.limit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # keep other splits' results if the file already exists
    existing = {}
    if a.out.exists():
        try:
            existing = json.loads(a.out.read_text())
        except ValueError:
            existing = {}
    if not isinstance(existing, dict) or "split" in existing:
        existing = {}
    existing[a.split] = results
    a.out.write_text(json.dumps(existing, indent=2))
    print(f"split={a.split}  queries={results['n_queries']}  role={EVAL_ROLE}")
    print(_table(results))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
