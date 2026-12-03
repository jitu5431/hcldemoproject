"""Classification evaluation (FR-01).

    uv run python -m eval.eval_classification --split val|test [--data ...] [--model ...]

Writes reports/classification_metrics.json and PNGs in reports/figures/:
confusion matrices per head and a reliability diagram for category.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score  # noqa: E402

from app.classifier.predict import load_classifier, predict_batch  # noqa: E402
from app.classifier.train import HEADS, df_to_tickets, load_tickets  # noqa: E402
from app.core.config import get_settings  # noqa: E402

REPORTS = get_settings().root / "reports"
FIGURES = REPORTS / "figures"


def _acc_f1(y, p) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro", zero_division=0)), 4),
        "n": len(y),
    }


def ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error with equal-width bins over [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if m.sum() == 0:
            bins.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": 0, "conf": None, "acc": None})
            continue
        conf, acc = float(confidences[m].mean()), float(correct[m].mean())
        total += m.sum() / len(confidences) * abs(conf - acc)
        bins.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": int(m.sum()), "conf": round(conf, 4), "acc": round(acc, 4)})
    return round(float(total), 4), bins


def _pair_confusion(y, p, a: str, b: str) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        f"{a}->{b}": int(((y == a) & (p == b)).sum()),
        f"{b}->{a}": int(((y == b) & (p == a)).sum()),
        f"n_true_{a}": int((y == a).sum()),
        f"n_true_{b}": int((y == b).sum()),
    }


def plot_confusion(y, p, title: str, path: Path) -> list[list[int]]:
    labels = sorted(set(y) | set(p))
    cm = confusion_matrix(y, p, labels=labels)
    size = max(4.5, 0.38 * len(labels) + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    vmax = cm.max() if cm.size else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > vmax / 2 else "#1f2937")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return cm.tolist()


def plot_reliability(bins: list[dict], ece_val: float, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", linewidth=1, label="Perfect calibration")
    pts = [b for b in bins if b["n"]]
    ax.bar([(b["lo"] + b["hi"]) / 2 for b in pts], [b["acc"] for b in pts], width=0.09,
           color="#3b82f6", alpha=0.75, label="Accuracy in bin")
    ax.plot([b["conf"] for b in pts], [b["acc"] for b in pts], marker="o", color="#1e3a8a", linewidth=1.2,
            label="Mean confidence vs accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence (calibrated top-1 probability)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title}  (ECE={ece_val:.3f})", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(split: str = "val", data: Path | None = None, model: Path | None = None) -> dict:
    s = get_settings()
    df = load_tickets(Path(data or s.processed_dir / "tickets.csv"))
    df = df[df["split"] == split].reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"No rows with split=={split!r}")
    bundle = load_classifier(model)
    preds = predict_batch(bundle, df_to_tickets(df))
    FIGURES.mkdir(parents=True, exist_ok=True)

    out: dict = {"split": split, "n": len(df), "model_version": bundle["model_version"], "tau_cls": s.tau_cls, "heads": {}}
    pred_cols = {h: [p[h]["label"] for p in preds] for h in HEADS}
    pred_cols["priority_ml"] = [p["priority"]["ml_label"] for p in preds]

    for h in HEADS:
        m = _acc_f1(df[h], pred_cols[h])
        fig = FIGURES / f"confusion_{h}_{split}.png"
        m["confusion_matrix"] = plot_confusion(df[h].tolist(), pred_cols[h], f"{h} ({split})", fig)
        m["confusion_png"] = str(fig.relative_to(s.root))
        out["heads"][h] = m
    out["heads"]["priority_ml_only"] = _acc_f1(df["priority"], pred_cols["priority_ml"])

    # Operationally important confusions.
    y_pr = df["priority"].to_numpy()
    out["operational"] = {
        "p1_recall": round(float(recall_score(y_pr, pred_cols["priority"], labels=["P1"], average="macro", zero_division=0)), 4)
        if (y_pr == "P1").any() else None,
        "p1_recall_ml_only": round(float(recall_score(y_pr, pred_cols["priority_ml"], labels=["P1"], average="macro", zero_division=0)), 4)
        if (y_pr == "P1").any() else None,
        "p1_p2_confusion": _pair_confusion(y_pr, pred_cols["priority"], "P1", "P2"),
        "access_security_confusion": _pair_confusion(df["category"], pred_cols["category"], "Access", "Security"),
        "rule_raised_rate": round(float(np.mean([p["priority"]["raised_by_rule"] for p in preds])), 4),
        "needs_llm_review_rate": round(float(np.mean([p["needs_llm_review"] for p in preds])), 4),
    }
    # Accuracy on the confident (no LLM review) subset vs the routed-to-LLM subset.
    review = np.array([p["needs_llm_review"] for p in preds])
    correct = np.array(pred_cols["category"]) == df["category"].to_numpy()
    out["operational"]["category_acc_confident"] = round(float(correct[~review].mean()), 4) if (~review).any() else None
    out["operational"]["category_acc_needs_review"] = round(float(correct[review].mean()), 4) if review.any() else None

    # Calibration for category.
    conf = np.array([p["category"]["confidence"] for p in preds])
    ece_val, bins = ece(conf, correct.astype(float), 10)
    rel = FIGURES / f"reliability_category_{split}.png"
    plot_reliability(bins, ece_val, f"Category reliability ({split})", rel)
    out["calibration"] = {"category_ece_10bins": ece_val, "bins": bins, "reliability_png": str(rel.relative_to(s.root))}

    # Breakdown by hard_case.
    hc = df["hard_case"].replace("", "none") if "hard_case" in df.columns else None
    out["by_hard_case"] = {}
    if hc is not None:
        for case in sorted(hc.unique()):
            m = (hc == case).to_numpy()
            out["by_hard_case"][case] = {
                h: _acc_f1(df[h][m], np.array(pred_cols[h])[m]) for h in HEADS
            }
    return out


def _print(r: dict) -> None:
    print(f"Classification eval: split={r['split']} n={r['n']} model={r['model_version']}")
    for h, m in r["heads"].items():
        print(f"  {h:<17} acc={m['accuracy']:.3f}  macro_f1={m['macro_f1']:.3f}")
    o = r["operational"]
    print(f"  P1 recall={o['p1_recall']}  (ML only {o['p1_recall_ml_only']})  P1<->P2={o['p1_p2_confusion']}")
    print(f"  Access<->Security={o['access_security_confusion']}")
    print(f"  rule_raised_rate={o['rule_raised_rate']}  needs_llm_review_rate={o['needs_llm_review_rate']}"
          f"  acc confident={o['category_acc_confident']} / needs review={o['category_acc_needs_review']}")
    print(f"  category ECE(10)={r['calibration']['category_ece_10bins']}")
    for case, hm in r["by_hard_case"].items():
        n = hm["category"]["n"]
        print(f"  hard_case={case:<13} n={n:<4} " + "  ".join(f"{h}={hm[h]['accuracy']:.2f}" for h in HEADS))


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the ticket classifier")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPORTS / "classification_metrics.json")
    args = ap.parse_args()
    r = evaluate(args.split, args.data, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=2))
    _print(r)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
