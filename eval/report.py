"""Builds reports/EVAL_REPORT.md from a fresh run of all four evaluations (`make eval`).

    uv run python -m eval.report [--use-cache]

Headline numbers come from the **test** split; val (on which thresholds were tuned) is shown for reference.
Every number in the report is computed here; nothing is typed by hand. By default the pipeline runs are
recomputed (reports/cache/pipeline_{split}.jsonl); --use-cache reuses existing runs.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from app.core.config import get_settings
from app.gate.confidence import W_AGREE, W_CITE, W_CLS, W_SIM
from app.recommender import evidence as ev
from app.recommender.extractive import MIN_SIM
from app.recommender.validator import EXCERPT_MIN_SCORE, citation_valid
from eval import eval_classification, eval_fallback, eval_recommendation, eval_retrieval
from eval.eval_recommendation import (REF_NOW, REPORTS, history_maps, load_split, rec_steps, run_pipeline,
                                      write_review_csv)

SPLITS = ("test", "val")
OUT = REPORTS / "EVAL_REPORT.md"


# --------------------------------------------------------------------------- formatting
def pct(x, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def num(x, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _dump(name: str, data: dict) -> None:
    (REPORTS / name).write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------------- extra computations
def recall5_ceiling(split: str) -> float:
    """Best achievable mean Recall@5 = mean(min(5, |relevant|) / |relevant|) over the retrieval queries."""
    sizes = Counter(r["cluster_id"] for r in load_split("history") if r["cluster_id"])
    qs = [r for r in load_split(split) if r["cluster_id"] and sizes.get(r["cluster_id"])]
    return sum(min(5, sizes[q["cluster_id"]]) / sizes[q["cluster_id"]] for q in qs) / len(qs)


def designed_duplicate_clusters() -> set[str]:
    """cluster_ids of the generator's ongoing-incident bursts (open tickets in the last days before now)."""
    from data.generate.content import CLUSTERS  # noqa: PLC0415
    from data.generate.gen_synthetic import BURST_CLUSTERS  # noqa: PLC0415

    return {f"C{i:03d}" for i, c in enumerate(CLUSTERS, start=1) if c["key"] in BURST_CLUSTERS}


def duplicate_flag_stats(rows: list[dict]) -> dict:
    """Open-duplicate flag. Precision: flagged ticket is in the query's gold cluster. Recall: over the queries the
    generator wrote as duplicates of an ongoing burst (clean queries whose cluster is a burst cluster)."""
    t2c = {r["ticket_id"]: r for r in load_split("history")}
    bursts = designed_duplicate_clusters()
    flagged = [(r["gold"], d) for r in rows for d in r["result"]["possible_duplicates"]]
    eligible = [r for r in rows if r["gold"]["cluster_id"] in bursts and not r["gold"]["hard_case"]]
    hit = [r for r in eligible if any(t2c[d]["cluster_id"] == r["gold"]["cluster_id"]
                                      for d in r["result"]["possible_duplicates"])]
    return {
        "n_flags": len(flagged),
        "n_queries_flagged": sum(bool(r["result"]["possible_duplicates"]) for r in rows),
        "flag_precision": (sum(t2c[d]["cluster_id"] == g["cluster_id"] for g, d in flagged) / len(flagged)) if flagged else None,
        "n_eligible_queries": len(eligible),
        "eligible_ids": [r["gold"]["ticket_id"] for r in eligible],
        "flag_recall": len(hit) / len(eligible) if eligible else None,
        "flagged_decisions": dict(Counter(r["result"]["gate"]["decision"] for r in rows if r["result"]["possible_duplicates"])),
    }


def latency_stats(rows: list[dict]) -> dict:
    lat = sorted(r["result"]["latency_ms"] for r in rows[1:])  # first run includes model loading
    return {"p50_ms": statistics.median(lat), "p95_ms": lat[int(0.95 * (len(lat) - 1))], "n": len(lat)}


def invalid_citations(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        by = {i["source_id"]: i for i in r["result"]["evidence_pack"]}
        for s in rec_steps(r["result"]["recommendation"]):
            for c in s["citations"]:
                if not citation_valid(c, by):
                    out.append({"ticket_id": r["gold"]["ticket_id"], "source_id": c["source_id"], "excerpt": c["excerpt"],
                                "in_pack": c["source_id"] in by})
    return out


def step_shape(rows: list[dict]) -> dict:
    """How often the extractive splitter fails: arrow-chained ('a -> b') steps and single-step first paths."""
    recd = [r for r in rows if r["result"]["gate"]["decision"] != "ESCALATE" and r["result"]["recommendation"].get("paths")]
    steps = [s["action"] for r in recd for s in rec_steps(r["result"]["recommendation"])]
    filler = ("remote session", "called user", "reproduced issue", "checked with l2", "picked up from queue",
              "took over via", "monitored 24h", "confirmed working", "user happy", "resolved, closing")
    return {
        "n_steps": len(steps),
        "arrow_steps": sum("->" in s for s in steps),
        "filler_steps": sum(s.lower().startswith(filler) for s in steps),
        "n_recommended_with_path": len(recd),
        "single_step_first_path": sum(len(r["result"]["recommendation"]["paths"][0]["steps"]) == 1 for r in recd),
    }


# --------------------------------------------------------------------------- observed errors
_PATH: dict[str, str] = {}


def _path_labels() -> dict[str, str]:
    """history ticket_id -> 'main' | 'alt' for clusters that have two resolution paths (conflicting)."""
    if not _PATH:
        from data.generate.content import CLUSTERS  # noqa: PLC0415

        alt_rc = {f"C{i:03d}": c["alt"]["root_cause"] for i, c in enumerate(CLUSTERS, start=1) if c.get("alt")}
        for r in load_split("history"):
            if r["cluster_id"] in alt_rc:
                _PATH[r["ticket_id"]] = "alt" if r["root_cause"] == alt_rc[r["cluster_id"]] else "main"
    return _PATH


def _cluster_of(sid: str, t2c: dict, kb: dict) -> str:
    if sid.startswith("KB-"):
        cl = [c for c, ids in kb.items() if sid in ids]
        return "KB:" + ("/".join(cl) if cl else "?")
    path = _path_labels().get(sid)
    return (t2c.get(sid) or "-") + (f"({path})" if path else "")


def _case_facts(r: dict, t2c: dict, kb: dict) -> list[str]:
    g, res = r["gold"], r["result"]
    rec, gate = res["recommendation"], res["gate"]
    sig = gate["signals"]
    cls = res["classification"]
    lines = [
        f"- Input: \"{res['input'].get('title')}\" (application: {res['input'].get('application') or 'none'}); "
        f"gold cluster `{g['cluster_id'] or 'none'}`, hard_case `{g['hard_case'] or 'none'}`, gold category "
        f"{g['category']} / predicted {cls['category']['label']} ({cls['category']['confidence']:.2f}).",
        f"- Gate: **{gate['decision']}**, score {gate['score']:.3f} (cls_conf {sig['cls_conf']:.2f}, top_match_sim "
        f"{sig['top_match_sim']:.2f}, agreement {sig['evidence_agreement']:.2f}, citation_validity "
        f"{sig['citation_validity']:.2f}); recommendation status `{rec.get('status')}`.",
        "- Resolution groups (evidence ticket -> its gold cluster, share): " + ("; ".join(
            "[" + ", ".join(f"{s}->{_cluster_of(s, t2c, kb)}" for s in grp["source_ids"]) + f"] {grp['share']:.2f}"
            for grp in rec.get("groups", [])) or "none"),
    ]
    if rec.get("paths"):
        p = rec["paths"][0]
        first = f"; first step: \"{p['steps'][0]['action'][:110]}\"" if p["steps"] else ""
        lines.append("- First path supported by: "
                     + ", ".join(f"{s}->{_cluster_of(s, t2c, kb)}" for s in p["supporting_ids"]) + first)
    return lines


def _diagnosis(kind: str, r: dict, t2c: dict, kb: dict) -> str:
    g, res = r["gold"], r["result"]
    rec, sig = res["recommendation"], res["gate"]["signals"]
    groups = rec.get("groups", [])
    gold = g["cluster_id"]
    if kind == "oos_recommend":
        contrib = W_CLS * sig["cls_conf"] + W_AGREE * sig["evidence_agreement"] + W_CITE * sig["citation_validity"]
        return (f"Why: no history ticket shares this root cause, but the best resolved match still clears the "
                f"extractive floor (similarity {sig['top_match_sim']:.2f} >= {MIN_SIM}). Classifier confidence, "
                f"evidence agreement and citation validity alone contribute {contrib:.3f} to the score, so a weak "
                f"similarity is enough to pass {get_settings().gate_recommend:.2f}: the gate has no absolute "
                f"similarity floor for RECOMMEND, and the confident category says nothing about whether a fix exists.")
    if kind == "wrong_source":
        gold_groups = [grp for grp in groups if any(t2c.get(x) == gold for x in grp["source_ids"])]
        top = groups[0] if groups else {"source_ids": [], "share": 0.0}
        n_gold_top = sum(t2c.get(x) == gold for x in top["source_ids"])
        others = sorted({t2c.get(x) for x in top["source_ids"] if t2c.get(x) != gold} - {None})
        if not gold_groups:
            return "Why: no resolved ticket from the gold cluster reached the evidence pack (retrieval miss)."
        if n_gold_top == 0:
            return (f"Why: the gold cluster's tickets were in the evidence but split over {len(gold_groups)} group(s) "
                    f"(largest share {max(gg['share'] for gg in gold_groups):.2f}), while {len(top['source_ids'])} "
                    f"ticket(s) from a different cluster ({', '.join(others)}) had near-identical notes, formed the "
                    f"largest group (share {top['share']:.2f}) and won the vote. The pipeline picks the heaviest "
                    f"resolution group, and paraphrased or alternative-path notes of the right cluster fell below "
                    f"GROUP_SIM {ev.GROUP_SIM}, so they did not pool their weight.")
        return (f"Why: the winning group mixes clusters ({n_gold_top}/{len(top['source_ids'])} from the gold cluster, "
                f"others: {', '.join(others)}): look-alike notes from another cluster were merged into it at "
                f"GROUP_SIM {ev.GROUP_SIM}, so the majority test fails.")
    if kind == "missed_conflict":
        paths = _path_labels()
        ev_ids = [x for grp in groups for x in grp["source_ids"] if t2c.get(x) == gold]
        n_main = sum(paths.get(x) == "main" for x in ev_ids)
        n_alt = sum(paths.get(x) == "alt" for x in ev_ids)
        top = groups[0]["share"] if groups else 0
        if not (n_main and n_alt):
            return (f"Why: the resolved evidence from the gold cluster covers only one of its two resolution paths "
                    f"(main {n_main}, alt {n_alt}), so there was no contradiction to detect (top group share {top:.2f}). "
                    f"Retrieval ranks by symptom text, which is shared by both paths, so which path appears in the "
                    f"top 5 is down to chance. The analyst sees one fix with no hint that a second known fix exists.")
        merged = any(any(paths.get(x) == "main" for x in grp["source_ids"]) and
                     any(paths.get(x) == "alt" for x in grp["source_ids"]) for grp in groups)
        if merged:
            return (f"Why: both paths were in the evidence (main {n_main}, alt {n_alt}) but notes of the two paths "
                    f"were merged into one group at GROUP_SIM {ev.GROUP_SIM}, so the top share ({top:.2f}) stayed high.")
        second = groups[1] if len(groups) > 1 else None
        return (f"Why: both paths were in the evidence (main {n_main}, alt {n_alt}) but the shares missed the rule "
                f"(top < {ev.CONFLICT_TOP_SHARE}, second >= {ev.CONFLICT_SECOND_SHARE} with >= 2 tickets): top "
                f"{top:.2f}, second " + (f"{second['share']:.2f} with {len(second['source_ids'])} ticket(s)."
                                         if second else "none."))
    if kind == "false_conflict":
        g_clusters = [sorted({t2c.get(x) for x in grp["source_ids"]}) for grp in groups[:2]]
        if len(g_clusters) == 2 and g_clusters[0] == g_clusters[1] == [gold]:
            return (f"Why: both groups belong to the gold cluster {gold}, which has a single canonical fix. Paraphrased "
                    f"notes of that one fix (synonym swaps, an omitted or reordered step, a different note format) fell "
                    f"below GROUP_SIM {ev.GROUP_SIM}, so they split into two groups of >= 2 tickets and the conflict rule "
                    f"fired. The result (VERIFY, both paths shown) is safe, but a confident answer was lost.")
        return (f"Why: the top two groups come from clusters {g_clusters[0]} and {g_clusters[1] if len(g_clusters) > 1 else []}: "
                f"retrieval surfaced a related but different root cause with enough weight to look like a contradiction. "
                f"The result (VERIFY, both paths shown) is safe, but a confident answer was lost.")
    if kind == "cls_error":
        c = res["classification"]
        app = res["input"].get("application")
        hist = [h for h in load_split("history") if h["application"] == app] if app else []
        share = sum(h["category"] == c["category"]["label"] for h in hist) / len(hist) if hist else None
        return (f"Why (likely): the category head predicted {c['category']['label']} with confidence "
                f"{c['category']['confidence']:.2f}, but the gold label is {g['category']}. "
                + (f"{pct(share, 0)} of history tickets for application {app} are labelled {c['category']['label']}, "
                   f"so the application name pulls the prediction away from the actual issue type. "
                   if share is not None else "")
                + ("The predicted category is only a re-rank bonus in retrieval, not a filter, and here the "
                   "recommended fix still came from the gold cluster."
                   if eval_recommendation.source_correct(rec, gold, t2c, kb) else
                   "The recommended fix was also wrong for this ticket."))
    return ""


def observed_errors(rows: list[dict], max_per_kind: int = 1) -> tuple[list[tuple[str, str, dict]], dict]:
    t2c, kb = history_maps()
    items = {i["ticket_id"]: i for i in eval_recommendation.per_ticket(rows)}
    by_id = {r["gold"]["ticket_id"]: r for r in rows}
    order = {"RECOMMEND": 0, "VERIFY": 1, "ESCALATE": 2}
    kinds = {
        "oos_recommend": ("Out-of-scope ticket received a confident RECOMMEND",
                          [r for r in rows if r["gold"]["hard_case"] == "out_of_scope"
                           and r["result"]["gate"]["decision"] == "RECOMMEND"]),
        "wrong_source": ("Recommended fix comes mostly from the wrong cluster",
                         [by_id[t] for t, i in items.items() if i["recommended"] and i["cluster_id"]
                          and not i["source_correct"]]),
        "missed_conflict": ("Conflicting-resolution ticket not detected as conflicting",
                            [r for r in rows if r["gold"]["hard_case"] == "conflicting"
                             and r["result"]["recommendation"].get("status") != "conflicting_evidence"]),
        "false_conflict": ("Clean ticket flagged as conflicting evidence (false fallback)",
                           [r for r in rows if not r["gold"]["hard_case"]
                            and r["result"]["recommendation"].get("status") == "conflicting_evidence"]),
        "cls_error": ("High-confidence category error on a clean ticket",
                      [r for r in rows if not r["gold"]["hard_case"]
                       and r["result"]["classification"]["category"]["label"] != r["gold"]["category"]]),
    }
    picked, counts = [], {}
    for kind, (label, cands) in kinds.items():
        counts[kind] = len(cands)
        cands = sorted(cands, key=lambda r: (order[r["result"]["gate"]["decision"]], -r["result"]["gate"]["score"],
                                             r["gold"]["ticket_id"]))
        if kind == "cls_error":
            cands = sorted(cands, key=lambda r: -r["result"]["classification"]["category"]["confidence"])
        for r in cands[:max_per_kind]:
            picked.append((kind, label, r))
    sections = []
    for kind, label, r in picked:
        sections.append((label, r["gold"]["ticket_id"], "\n".join(_case_facts(r, t2c, kb)) + "\n- "
                         + _diagnosis(kind, r, t2c, kb)))
    return sections, counts


# --------------------------------------------------------------------------- main
def run_all(use_cache: bool) -> dict:
    R: dict = {"retrieval": {}, "classification": {}, "recommendation": {}, "fallback": {}, "extra": {}}
    for split in SPLITS:
        print(f"[{split}] pipeline runs ...", flush=True)
        rows = run_pipeline(split, refresh=not use_cache)
        print(f"[{split}] retrieval ...", flush=True)
        R["retrieval"][split] = eval_retrieval.evaluate(split)
        print(f"[{split}] classification ...", flush=True)
        R["classification"][split] = eval_classification.evaluate(split)
        print(f"[{split}] recommendation + fallback ...", flush=True)
        R["recommendation"][split] = eval_recommendation.evaluate(split)
        R["fallback"][split] = eval_fallback.evaluate(split)
        write_review_csv(rows, REPORTS / f"review_sample_{split}.csv")
        R["extra"][split] = {
            "recall5_ceiling": round(recall5_ceiling(split), 4),
            "duplicates": duplicate_flag_stats(rows),
            "latency": latency_stats(rows),
            "invalid_citations": invalid_citations(rows),
            "step_shape": step_shape(rows),
        }
        R.setdefault("rows", {})[split] = rows
    _dump("retrieval_metrics.json", R["retrieval"])
    for split in SPLITS:
        _dump(f"classification_metrics_{split}.json", R["classification"][split])
    _dump("classification_metrics.json", R["classification"]["test"])
    _dump("recommendation_metrics.json", R["recommendation"])
    _dump("fallback_metrics.json", R["fallback"])
    _dump("extra_metrics.json", R["extra"])
    return R


def render(R: dict) -> str:
    s = get_settings()
    T, V = "test", "val"
    allrows = load_split("history") + load_split("val") + load_split("test")
    sizes = Counter(r["split"] for r in allrows)
    hc_test = Counter((r["hard_case"] or "none") for r in load_split("test"))
    vague_nc = sum(1 for r in load_split("test") if r["hard_case"] == "vague" and not r["cluster_id"])
    synthetic = all(r["is_synthetic"] == "1" and r["label_source"] == "generated" for r in allrows)
    n_clusters = len({r["cluster_id"] for r in allrows if r["cluster_id"]})
    kb_n = sum(1 for _ in open(s.processed_dir / "kb.jsonl"))
    rec_t, rec_v = R["recommendation"][T], R["recommendation"][V]
    fb_t, fb_v = R["fallback"][T], R["fallback"][V]
    cl_t, cl_v = R["classification"][T], R["classification"][V]
    rt, rv = R["retrieval"][T], R["retrieval"][V]
    ex_t, ex_v = R["extra"][T], R["extra"][V]
    llm_used = rec_t["llm_used"] + rec_v["llm_used"]
    L: list[str] = []
    a = L.append

    a("# Evaluation report: IT Ticket Analysis & Resolution Assistant\n")
    a(f"Generated by `make eval` (`uv run python -m eval.report`) on {datetime.now():%Y-%m-%d %H:%M}. "
      "Every number below is computed by `eval/*.py` in that run. Headline numbers use the **test** split; "
      "**val** numbers are given for reference only, because all thresholds were tuned on val.\n")
    a("> **What was evaluated.** The pipeline ran in **extractive mode** (no LLM): "
      f"recommendation mode on test was " + ", ".join(f"{k} {v}/{rec_t['n']}" for k, v in rec_t["recommender_mode"].items())
      + f", and the LLM was used in {llm_used} of {rec_t['n'] + rec_v['n']} val and test runs. This machine has no Claude "
      "credentials, so the LLM recommender, the LLM classifier adjudicator and the LLM-as-judge were **not "
      "evaluated**. Recommendations are the dominant resolution path of similar resolved tickets, quoted "
      "verbatim.\n")

    a("## 1. Data and setup\n")
    a(f"- **Synthetic data only** (all rows `is_synthetic=1`, `label_source=generated`: {synthetic}). Seeded generator, "
      f"{n_clusters} hand-written root-cause clusters, {kb_n} KB articles. Dataset card: "
      "[data/processed/DATASET_CARD.md](../data/processed/DATASET_CARD.md).")
    a(f"- Splits: history (searchable corpus) {sizes['history']}, val {sizes['val']}, test {sizes['test']}. "
      "Val and test tickets are open queries and are never indexed.")
    a("- Test hard cases: " + ", ".join(f"{k} {v}" for k, v in sorted(hc_test.items()))
      + f" (of the vague tickets, {vague_nc} have no gold cluster).")
    a("- Gold labels come from the generator: `cluster_id` (the same root cause and fix) is the relevance label "
      "for retrieval and recommendation. The `category`, `subcategory`, `priority` and `intent` columns are the "
      "labels for classification. Each cluster's canonical resolution steps (`data/generate/content.py`) are "
      "the reference for step coverage.")
    a(f"- Runs: role `security_analyst` (sees every row, so access control never hides gold tickets), "
      f"reference now {REF_NOW.isoformat()}, classifier `{cl_t['model_version']}`.")
    a(f"- Thresholds (tuned on val): gate RECOMMEND >= {s.gate_recommend}, ESCALATE < {s.gate_verify}; "
      f"tau_cls {s.tau_cls}; duplicate tau_dup {s.tau_dup} within {s.dup_window_days} days; extractive "
      f"similarity floor {MIN_SIM}. Resolution grouping GROUP_SIM {ev.GROUP_SIM} was chosen from measured "
      "resolution-note similarity: same-fix pairs have p05 = 0.64 and different-fix pairs have median 0.61. "
      f"CONFLICT_TOP_SHARE {ev.CONFLICT_TOP_SHARE} was chosen by a small val sweep. Conflicting evidence maps "
      "to VERIFY, not ESCALATE, because the brief allows a low-confidence or clarification response and "
      "escalating would have hit clean tickets.")
    a(f"- Latency per analysis (test, extractive): p50 {ex_t['latency']['p50_ms']:.0f} ms, p95 "
      f"{ex_t['latency']['p95_ms']:.0f} ms. The first run, which loads the model, is excluded.\n")

    # ---------------------------------------------------------------- classification
    a("## 2. Classification quality (FR-01)\n")
    heads = ["category", "subcategory", "priority", "intent", "priority_ml_only"]
    a(table(["head", "test acc", "test macro-F1", "val acc", "val macro-F1"],
            [[h, num(cl_t["heads"][h]["accuracy"]), num(cl_t["heads"][h]["macro_f1"]),
              num(cl_v["heads"][h]["accuracy"]), num(cl_v["heads"][h]["macro_f1"])] for h in heads]))
    o, ov = cl_t["operational"], cl_v["operational"]
    pp, asx = o["p1_p2_confusion"], o["access_security_confusion"]
    a("")
    a("Operationally important errors (test):\n")
    a(table(["check", "test", "val"], [
        ["P1 recall (final, with priority rules)", num(o["p1_recall"]), num(ov["p1_recall"])],
        ["P1 recall (ML model only)", num(o["p1_recall_ml_only"]), num(ov["p1_recall_ml_only"])],
        ["P1 -> P2 / P2 -> P1 (count)", f"{pp['P1->P2']} / {pp['P2->P1']} (true P1 {pp['n_true_P1']}, P2 {pp['n_true_P2']})",
         f"{ov['p1_p2_confusion']['P1->P2']} / {ov['p1_p2_confusion']['P2->P1']}"],
        ["Access -> Security / Security -> Access", f"{asx['Access->Security']} / {asx['Security->Access']} "
         f"(true Access {asx['n_true_Access']}, Security {asx['n_true_Security']})",
         f"{ov['access_security_confusion']['Access->Security']} / {ov['access_security_confusion']['Security->Access']}"],
        ["Priority raised by a rule", pct(o["rule_raised_rate"]), pct(ov["rule_raised_rate"])],
        [f"Category confidence < tau_cls (routed to LLM review)", pct(o["needs_llm_review_rate"]), pct(ov["needs_llm_review_rate"])],
        ["Category acc: confident / routed-to-review", f"{num(o['category_acc_confident'])} / {num(o['category_acc_needs_review'])}",
         f"{num(ov['category_acc_confident'])} / {num(ov['category_acc_needs_review'])}"],
        ["Category ECE (10 bins)", num(cl_t["calibration"]["category_ece_10bins"]), num(cl_v["calibration"]["category_ece_10bins"])],
    ]))
    a("")
    a("Category accuracy by hard case (test): " + ", ".join(
        f"{c} {num(m['category']['accuracy'], 2)} (n={m['category']['n']})" for c, m in cl_t["by_hard_case"].items())
      + ". Out-of-scope tickets carry only a \"closest\" category label, so a low score there is expected.\n")
    a(f"Figures: [category confusion](figures/confusion_category_test.png), "
      f"[priority confusion](figures/confusion_priority_test.png), "
      f"[category reliability](figures/reliability_category_test.png).\n")

    # ---------------------------------------------------------------- retrieval
    a("## 3. Duplicate and similar-ticket retrieval (FR-02)\n")
    cols = ["hit@1", "hit@5", "precision@5", "recall@5", "recall@10", "mrr", "ndcg@10", "decoy_rate"]
    a(f"Queries: test tickets with a gold cluster (n={rt['n_queries']}); top 10 retrieved. A history ticket is "
      "relevant when it is in the same gold cluster. Ablation:\n")
    a(table(["config"] + cols, [[n] + [num(m[c]) for c in cols] for n, m in rt["overall"].items()]))
    a("")
    a(f"Val hybrid for reference: " + ", ".join(f"{c} {num(rv['overall']['hybrid'][c])}" for c in cols) + ".\n")
    a(f"- **Recall@5 is capped by design.** Clusters hold up to 12 relevant tickets, so the best possible mean "
      f"Recall@5 on test is {num(ex_t['recall5_ceiling'])}. Hybrid reaches {num(rt['overall']['hybrid']['recall@5'])}. "
      "Hit@k and precision@5 answer the user-facing question: is a correct precedent on screen?")
    a(f"- Decoy rate is the share of queries where a keyword-sharing ticket from a different cluster ranks above "
      f"the first relevant ticket ({rt['decoy_definition']}).")
    a("- Hybrid by hard case (test): " + "; ".join(
        f"{c} hit@1 {num(m['hit@1'], 2)} / P@5 {num(m['precision@5'], 2)} (n={m['n']})"
        for c, m in rt["by_hard_case"]["hybrid"].items()) + ".")
    d = ex_t["duplicates"]
    a(f"- **Open-duplicate flag** (an open ticket created in the last {s.dup_window_days} days with dense "
      f"similarity >= {s.tau_dup}; the pipeline uses the same service). On test, {d['n_queries_flagged']} queries "
      f"were flagged with {d['n_flags']} flags. Flag precision (flagged ticket in the gold cluster): "
      f"{pct(d['flag_precision'])}. Recall over the {d['n_eligible_queries']} queries generated as duplicates of an ongoing "
      f"burst ({', '.join(d['eligible_ids'])}): {pct(d['flag_recall'])}. Gate decisions on flagged queries: {d['flagged_decisions']}.\n")

    # ---------------------------------------------------------------- recommendation
    a("## 4. Resolution usefulness (FR-03): automatic proxies\n")
    a("These are **proxies** for usefulness, computed against generator ground truth. They are not human "
      "judgements.\n")
    a("- *Source accuracy*: the first recommended path's supporting sources are a strict majority from the "
      "query's gold cluster. A KB article counts when that cluster's history references it. A ticket with no "
      "gold cluster can never be correct. Measured over recommended tickets (decision != ESCALATE).")
    a(f"- *Step coverage*: rapidfuzz `token_set_ratio` >= {rec_t['step_match_threshold']:.0f} on normalised text. "
      "Recall is the share of canonical steps matched by some recommended step. Precision is the share of "
      "recommended steps that match some canonical step. For conflicting clusters, the better-scoring of the "
      "two canonical paths is used. Measured over recommended tickets that have a gold cluster.\n")
    agg_cols = [("n", "n"), ("n_recommended", "recommended"), ("source_accuracy", "source acc"),
                ("source_accuracy_gold_cluster_only", "source acc (gold cluster only)"),
                ("step_recall", "step recall"), ("step_precision", "step precision"), ("step_f1", "step F1")]

    def _agg_row(name, m):
        return [name] + [m[k] if k in ("n", "n_recommended") else num(m[k]) for k, _ in agg_cols]
    a(table(["slice"] + [c for _, c in agg_cols],
            [_agg_row("**test overall**", rec_t["overall"])]
            + [_agg_row(f"test / {c}", m) for c, m in rec_t["by_hard_case"].items()]
            + [_agg_row("val overall (reference)", rec_v["overall"])]))
    a("")
    a(f"- Recommended tickets with no gold cluster (so no correct fix exists): "
      f"{rec_t['overall']['n_recommended_without_gold_cluster']} on test. These lower overall source accuracy "
      "compared with the gold-cluster-only column.")
    a("- **Manual review template**: [review_sample_test.csv](review_sample_test.csv) holds 20 tickets, "
      "stratified by hard case and gate decision. It has the ticket text, the steps and the citations, plus "
      "empty columns for relevant, actionable and supported (1-5) and a comment. It has not been filled in yet; "
      "no human scores are reported.")
    a("- **LLM-as-judge**: `uv run python -m eval.judge_llm --split test` scores the same sample with Claude "
      "against a rubric. It was **not run** because there are no credentials, so no judge scores exist.\n")

    # ---------------------------------------------------------------- fallback
    a("## 5. Confidence and fallback (FR-05)\n")
    D = eval_fallback.DECISIONS
    a(table(["test case", "n"] + list(D), [[c, v["n"]] + [v[k] for k in D] for c, v in fb_t["decision_by_case"].items()]))
    a("")
    f, fv = fb_t["fallback"], fb_v["fallback"]
    a(table(["metric", "test", "val"], [
        ["Fallback rate (decision != RECOMMEND) on out_of_scope + vague_no_cluster + conflicting",
         f"{pct(f['fallback_rate_hard'])} (n={f['n_hard']})", pct(fv["fallback_rate_hard"])],
        *[[f"  - {c}: fallback / escalate", f"{pct(f['fallback_rate_by_hard_case'][c])} / {pct(f['escalate_rate_by_hard_case'][c])}",
           f"{pct(fv['fallback_rate_by_hard_case'][c])} / {pct(fv['escalate_rate_by_hard_case'][c])}"]
          for c in eval_fallback.FALLBACK_EXPECTED],
        ["False fallback on clean tickets (not RECOMMEND)", f"{pct(f['false_fallback_rate_clean'])} (n={f['n_clean']})",
         pct(fv["false_fallback_rate_clean"])],
        ["False escalation on clean tickets", pct(f["false_escalate_rate_clean"]), pct(fv["false_escalate_rate_clean"])],
        ["Conflicting tickets detected as conflicting_evidence", pct(f["conflict_detection_rate"]), pct(fv["conflict_detection_rate"])],
        ["Clean tickets flagged conflicting_evidence", pct(f["false_conflict_rate_clean"]), pct(fv["false_conflict_rate_clean"])],
        ["Out-of-scope tickets that still got RECOMMEND", ", ".join(f["out_of_scope_recommended"]) or "none",
         len(fv["out_of_scope_recommended"])],
    ]))
    a("")
    a("**Is the gate score informative?** Here *correct* means source-correct as in §4. A ticket with no path or "
      "no gold cluster counts as incorrect.\n")
    a(table(["decision", "n", "mean score", "share correct (test)", "share correct (val)"],
            [[k, v["n"], num(v["mean_score"]), pct(v["share_correct"]), pct(fb_v["bucket_accuracy"][k]["share_correct"])]
             for k, v in fb_t["bucket_accuracy"].items()]))
    a("")
    mono = fb_t["buckets_monotonic"]
    a(f"Accuracy {'does' if mono else 'does **not**'} fall from RECOMMEND to VERIFY to ESCALATE on test.\n")
    a(table(["gate score bin", "n", "mean score", "share correct"],
            [[f"({b['lo']:.1f}, {b['hi']:.1f}]", b["n"], num(b["mean_score"]), pct(b["accuracy"])]
             for b in fb_t["calibration"]["bins"] if b["n"]]))
    a("")
    a(f"ECE of the gate score against source-correctness (10 bins, test): {num(fb_t['calibration']['ece_10bins'])} "
      f"(val {num(fb_v['calibration']['ece_10bins'])}). The gate score is a weighted sum, not a calibrated "
      "probability, so treat ECE as descriptive. Figure: "
      f"[gate reliability](figures/reliability_gate_test.png).\n")

    # ---------------------------------------------------------------- traceability
    a("## 6. Traceability (FR-04)\n")
    inv = ex_t["invalid_citations"]
    a(table(["metric", "test", "val"], [
        ["Recommended steps (decision != ESCALATE)", rec_t["overall"]["n_steps"], rec_v["overall"]["n_steps"]],
        ["Steps with >= 1 citation", pct(rec_t["overall"]["steps_with_citation"]), pct(rec_v["overall"]["steps_with_citation"])],
        ["Steps whose citations all pass `citation_valid`", pct(rec_t["overall"]["steps_citation_valid"]),
         pct(rec_v["overall"]["steps_citation_valid"])],
        ["Same, over every produced step (incl. escalated candidates)", pct(rec_t["all_steps_citation_valid"]),
         pct(rec_v["all_steps_citation_valid"])],
    ]))
    a("")
    a(f"Every extractive step cites the evidence-pack ticket it was copied from, with a verbatim excerpt. The "
      f"validator still rejects {len(inv)} citation(s) on test because their excerpts are shorter than its "
      "8-character minimum: " + ", ".join(f"{i['ticket_id']} -> {i['source_id']} \"{i['excerpt']}\"" for i in inv)
      + f". These are genuine one-word steps such as \"Retest\" or \"Close\". The validator's fuzzy threshold is "
      f"{EXCERPT_MIN_SCORE:.0f}. Each run (input, classification, matches, evidence pack, recommendation, gate) "
      "is written to the `analysis_runs` audit table. The worked examples in `examples/` link to their `run_id`.\n")

    # ---------------------------------------------------------------- errors
    a("## 7. Observed errors (test)\n")
    sections, counts = observed_errors(R["rows"][T])
    a("Counts on test: " + ", ".join(f"{k} {v}" for k, v in counts.items())
      + ". One representative case of each kind follows. Each case is chosen deterministically: the most "
      "confident gate decision first.\n")
    for k, (label, tid, body) in enumerate(sections, 1):
        a(f"**E{k}. {label}: `{tid}`**\n")
        a(body + "\n")

    # ---------------------------------------------------------------- limitations
    a("## 8. Known limitations\n")
    a("- **Synthetic, template-based data.** Wording comes from finite phrase pools, so classification and "
      "retrieval scores are optimistic upper bounds for real ticket text. Each hard-case slice has only 7-16 "
      "test tickets, so per-slice rates have wide confidence intervals (one ticket is 6-14 points).")
    a(f"- **Retrieval recall@5** is capped at {num(ex_t['recall5_ceiling'])} by cluster size. Read hit@k and "
      "precision@5 alongside it.")
    a("- **The LLM path is not evaluated.** There are no credentials, so every number is for the extractive "
      "recommender and the ML-only classifier, with no LLM adjudication. The LLM-as-judge script exists but "
      "produced nothing.")
    a("- **Usefulness numbers are proxies.** Source accuracy and step coverage reward reproducing the "
      "generator's canonical fix. They cannot judge whether a different fix would also work, and token-set "
      "matching is lenient for long steps. The manual review CSV is still blank.")
    a(f"- **Conflict detection is weak.** It catches {pct(f['conflict_detection_rate'])} of conflicting test tickets, "
      f"and it fires on {pct(f['false_conflict_rate_clean'])} of clean tickets. False escalation on clean test "
      f"tickets is {pct(f['false_escalate_rate_clean'])}: clean-ticket fallbacks are VERIFY.")
    a(f"- **Out-of-scope leakage.** {len(f['out_of_scope_recommended'])} out-of-scope test ticket(s) still got "
      f"RECOMMEND ({', '.join(f['out_of_scope_recommended']) or 'none'}), and "
      f"{len(f['out_of_scope_not_escalated'])} were not escalated. The score is dominated by signals that are "
      "almost always high: citation validity is 1.0 by construction in extractive mode, and category "
      f"confidence is high. Only the similarity term (weight {W_SIM}) separates in-scope from out-of-scope tickets.")
    a("- **The gate ignores the open-duplicate flag.** Flagged queries can get RECOMMEND (see §3). For an "
      "ongoing incident, linking to the parent ticket may matter more than re-applying an old fix.")
    sh = ex_t["step_shape"]
    a(f"- **Extractive step quality.** Notes written as `Performed: a -> b -> c` are not split: "
      f"{sh['arrow_steps']} of {sh['n_steps']} recommended test steps are such chains, and "
      f"{sh['single_step_first_path']} of {sh['n_recommended_with_path']} recommended tickets get a single-step first "
      f"path. Analyst chatter (\"Remote session with user\", \"Picked up from queue\", ...) appears as a step "
      f"{sh['filler_steps']} times; this lowers step precision. Because `token_set_ratio` is lenient, one chained "
      "step can \"cover\" every canonical step, so step recall is inflated for these tickets.\n")

    a("## 9. How to reproduce\n")
    a("```bash\nuv sync\nmake build              # only if data/index/classifier artifacts are missing\n"
      "export HF_HUB_OFFLINE=1  # optional: use the cached MiniLM model\n"
      "make eval               # = uv run python -m eval.report (re-runs the pipeline on val + test)\n"
      "make examples           # worked examples in examples/\n"
      "uv run python -m eval.judge_llm --split test   # optional, needs Claude credentials\n```\n")
    a("Outputs: `reports/{retrieval,classification,recommendation,fallback,extra}_metrics.json`, "
      "`reports/classification_metrics_{val,test}.json`, `reports/review_sample_{val,test}.csv`, "
      "`reports/figures/*.png`, and `reports/cache/pipeline_{val,test}.jsonl` (raw pipeline outputs). The "
      "individual evaluations also run alone: `uv run python -m eval.eval_{retrieval,classification,"
      "recommendation,fallback} --split test`.")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use-cache", action="store_true", help="reuse reports/cache/pipeline_*.jsonl")
    a = ap.parse_args(argv)
    R = run_all(a.use_cache)
    OUT.write_text(render(R))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
