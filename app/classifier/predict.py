"""Classifier inference (FR-01).

    from app.classifier.predict import classify
    classify({"title": ..., "description": ..., "symptoms": ..., "application": ..., "environment": ...})

Input text is assumed to be redacted upstream.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from app.classifier.priority_rules import apply_rules
from app.core.config import get_settings
from app.core.embeddings import ticket_text

N_EXPLAIN_TOKENS = 5


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Classifier artifact not found at {p}. Run: uv run python -m app.classifier.train")
    return joblib.load(p)


def load_classifier(path: Path | str | None = None) -> dict:
    """Load (and cache) the trained bundle. Default: artifacts/classifier.joblib."""
    return _load(str(Path(path or get_settings().artifacts_dir / "classifier.joblib").resolve()))


def _top(classes: np.ndarray, p: np.ndarray, k: int = 3) -> tuple[str, float, float, list]:
    order = np.argsort(-p, kind="stable")
    top1 = float(p[order[0]])
    top2 = float(p[order[1]]) if len(order) > 1 else 0.0
    topk = [[str(classes[i]), round(float(p[i]), 4)] for i in order[:k]]
    return str(classes[order[0]]), top1, top1 - top2, topk


def _restrict_to_children(sub_classes: np.ndarray, p: np.ndarray, allowed: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Keep only subcategories that are children of the predicted category; renormalise."""
    allowed_set = set(allowed)
    mask = np.array([c in allowed_set for c in sub_classes])
    if mask.any() and p[mask].sum() > 0:
        q = p[mask]
        return sub_classes[mask], q / q.sum()
    # Category has no trained children (unseen in training): uniform over the taxonomy children.
    if allowed:
        return np.array(allowed, dtype=object), np.full(len(allowed), 1.0 / len(allowed))
    return sub_classes, p


def _explain(bundle: dict, xw_row, label: str) -> list[str]:
    expl = bundle.get("explainer")
    if expl is None or label not in list(expl.classes_):
        return []
    coef = expl.coef_
    if coef.shape[0] == 1:  # binary LR: single row is for classes_[1]
        w = coef[0] if label == expl.classes_[1] else -coef[0]
    else:
        w = coef[list(expl.classes_).index(label)]
    row = xw_row.tocoo()
    contrib = row.data * w[row.col]
    order = np.argsort(-contrib)
    vocab = bundle["explainer_vocab"]
    return [str(vocab[row.col[i]]) for i in order[:N_EXPLAIN_TOKENS] if contrib[i] > 0]


def predict_batch(bundle: dict, tickets: list[dict], tau_cls: float | None = None) -> list[dict]:
    """Classify many tickets with an already-loaded bundle (see `classify` for the output schema)."""
    if not tickets:
        return []
    tau = get_settings().tau_cls if tau_cls is None else tau_cls
    feat, heads = bundle["featurizer"], bundle["heads"]
    texts = [ticket_text(t) for t in tickets]
    X = feat.transform(tickets, texts=texts)
    P = {name: h.predict_proba(X) for name, h in heads.items()}
    Xw = feat.word_features(tickets) if bundle.get("explainer") is not None else None

    out = []
    for i, t in enumerate(tickets):
        cat, cat_conf, cat_margin, cat_top3 = _top(heads["category"].classes_, P["category"][i])

        sub_classes, sub_p = _restrict_to_children(
            heads["subcategory"].classes_, P["subcategory"][i], bundle["children"].get(cat, [])
        )
        sub, sub_conf, sub_margin, sub_top3 = _top(sub_classes, sub_p)

        pr_classes, pr_p = heads["priority"].classes_, P["priority"][i]
        ml_pr, ml_pr_conf, _, _ = _top(pr_classes, pr_p)
        final_pr, hits = apply_rules(texts[i], ml_pr, environment=t.get("environment"))
        pr_idx = {str(c): j for j, c in enumerate(pr_classes)}
        final_conf = float(pr_p[pr_idx[final_pr]]) if final_pr in pr_idx else 0.0

        intent, intent_conf, _, _ = _top(heads["intent"].classes_, P["intent"][i])

        res = {
            "category": {"label": cat, "confidence": round(cat_conf, 4), "margin": round(cat_margin, 4), "top3": cat_top3},
            "subcategory": {"label": sub, "confidence": round(sub_conf, 4), "margin": round(sub_margin, 4), "top3": sub_top3},
            "priority": {
                "label": final_pr,
                # Calibrated model probability of the final label (low if a rule overrode the model).
                "confidence": round(final_conf, 4),
                "ml_label": ml_pr,
                "ml_confidence": round(ml_pr_conf, 4),
                "raised_by_rule": final_pr != ml_pr,
                "rule_hits": hits,
            },
            "intent": {"label": intent, "confidence": round(intent_conf, 4)},
            "needs_llm_review": bool(cat_conf < tau),
            "model_version": bundle["model_version"],
        }
        if Xw is not None:
            res["explanation"] = _explain(bundle, Xw[i], cat)
        out.append(res)
    return out


def classify(ticket: dict, tau_cls: float | None = None, bundle: dict | None = None) -> dict:
    """Classify one (redacted) ticket.

    Returns {category{label,confidence,margin,top3}, subcategory{...}, priority{label,confidence,
    ml_label,ml_confidence,raised_by_rule,rule_hits[{rule_id,reason,floor}]}, intent{label,confidence},
    needs_llm_review, model_version, explanation[str]}.
    """
    return predict_batch(bundle or load_classifier(), [ticket], tau_cls=tau_cls)[0]
