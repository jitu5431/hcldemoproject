"""Train the ticket classifier (FR-01).

    uv run python -m app.classifier.train [--data data/processed/tickets.csv] [--out artifacts/classifier.joblib]

Trains on split == 'history'. Separate heads for category, subcategory (flat over all
subcategories; restricted to children of the predicted category at predict time), priority
and intent. Each head is LogisticRegression(class_weight='balanced') inside
CalibratedClassifierCV(method='sigmoid', cv=3). Prints validation metrics if a 'val' split exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from app.classifier.features import TicketFeaturizer
from app.classifier.heads import Head
from app.core.config import get_settings, get_taxonomy

HEADS = ("category", "subcategory", "priority", "intent")
TICKET_FIELDS = ("ticket_id", "title", "description", "symptoms", "application", "environment")

DEFAULT_PARAMS = {
    "C": 4.0,
    "cv": 3,
    "calibration": "sigmoid",
    "max_iter": 3000,
    "features": {"use_embeddings": True, "word_weight": 1.0, "char_weight": 1.0, "emb_weight": 1.0, "meta_weight": 0.5},
}


def load_tickets(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"split", *HEADS, *TICKET_FIELDS[1:]} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df


def df_to_tickets(df: pd.DataFrame) -> list[dict]:
    cols = [c for c in TICKET_FIELDS if c in df.columns]
    return df[cols].to_dict(orient="records")


def model_version(train_df: pd.DataFrame, params: dict) -> str:
    h = hashlib.sha256()
    cols = [c for c in (*TICKET_FIELDS, *HEADS) if c in train_df.columns]
    h.update(train_df[cols].to_csv(index=False).encode())
    h.update(json.dumps(params, sort_keys=True).encode())
    h.update(get_settings().embedding_model.encode())
    return "clf-" + h.hexdigest()[:12]


def train(
    data_path: Path | str | None = None,
    out_path: Path | str | None = None,
    params: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Train all heads, save the bundle to `out_path`, return {'model_version', 'out_path', 'val_metrics'}."""
    s = get_settings()
    data_path = Path(data_path or s.processed_dir / "tickets.csv")
    out_path = Path(out_path or s.artifacts_dir / "classifier.joblib")
    params = {**DEFAULT_PARAMS, **(params or {})}
    params["features"] = {**DEFAULT_PARAMS["features"], **(params.get("features") or {})}

    df = load_tickets(data_path)
    hist = df[df["split"] == "history"].reset_index(drop=True)
    if len(hist) == 0:
        raise ValueError(f"No split=='history' rows in {data_path}")
    tickets = df_to_tickets(hist)

    feat = TicketFeaturizer(**params["features"])
    X = feat.fit_transform(tickets)

    heads = {}
    for name in HEADS:
        heads[name] = Head(params["C"], params["cv"], params["calibration"], params["max_iter"]).fit(X, hist[name].values)
        if verbose:
            print(f"  trained head {name:<12} classes={len(heads[name].classes_)}")

    # Parallel plain LR on word TF-IDF only: cheap per-token explanations for the category.
    Xw = feat.word_features(tickets)
    explainer = None
    if hist["category"].nunique() > 1:
        explainer = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=params["max_iter"]).fit(
            Xw, hist["category"].values
        )

    tax = get_taxonomy()
    bundle = {
        "featurizer": feat,
        "heads": heads,
        "explainer": explainer,
        "explainer_vocab": feat.word_.get_feature_names_out(),
        "children": {c: list(subs) for c, subs in tax["categories"].items()},
        "params": params,
        "model_version": model_version(hist, params),
        "n_train": len(hist),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    if verbose:
        print(f"Saved {out_path} (model_version={bundle['model_version']}, n_train={len(hist)})")

    val_metrics = {}
    val = df[df["split"] == "val"].reset_index(drop=True)
    if len(val):
        from app.classifier.predict import predict_batch

        preds = predict_batch(bundle, df_to_tickets(val))
        for name in HEADS:
            y_pred = [p[name]["label"] for p in preds]
            val_metrics[name] = {
                "accuracy": round(float(accuracy_score(val[name], y_pred)), 4),
                "macro_f1": round(float(f1_score(val[name], y_pred, average="macro", zero_division=0)), 4),
            }
        if verbose:
            print(f"Validation metrics (n={len(val)}):")
            for name, m in val_metrics.items():
                print(f"  {name:<12} acc={m['accuracy']:.3f}  macro_f1={m['macro_f1']:.3f}")
    elif verbose:
        print("No split=='val' rows; skipping validation metrics.")
    return {"model_version": bundle["model_version"], "out_path": str(out_path), "val_metrics": val_metrics}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the ticket classifier")
    ap.add_argument("--data", type=Path, default=None, help="tickets.csv (default data/processed/tickets.csv)")
    ap.add_argument("--out", type=Path, default=None, help="output joblib (default artifacts/classifier.joblib)")
    ap.add_argument("--no-embeddings", action="store_true", help="TF-IDF + meta features only")
    args = ap.parse_args()
    params = {"features": {"use_embeddings": not args.no_embeddings}}
    train(args.data, args.out, params=params)


if __name__ == "__main__":
    main()
