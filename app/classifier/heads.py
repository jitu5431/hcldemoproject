"""Calibrated classification head (kept in its own module so pickled bundles load from anywhere)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class Head:
    """One calibrated classification head. predict_proba columns follow `self.classes_`."""

    def __init__(self, C: float, cv: int, method: str, max_iter: int, seed: int = 42):
        self.C, self.cv, self.method, self.max_iter, self.seed = C, cv, method, max_iter, seed

    def fit(self, X, y) -> "Head":
        y = np.asarray(y, dtype=object)
        self.classes_ = np.array(sorted(set(y)), dtype=object)
        if len(self.classes_) == 1:  # degenerate: constant predictor
            self.model_ = None
            return self
        # Small classes: CV calibration needs >= cv members per class. Duplicate rows of tiny
        # classes up to the fold count (only affects classes that would otherwise break CV).
        counts = pd.Series(y).value_counts()
        idx = np.arange(len(y))
        extra = []
        for cls, n in counts.items():
            if n < self.cv:
                members = idx[y == cls]
                extra.extend(np.resize(members, self.cv - n))
        if extra:
            idx = np.concatenate([idx, np.array(extra, dtype=int)])
            X, y = X[idx], y[idx]
        lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=self.max_iter)
        folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.seed)
        self.model_ = CalibratedClassifierCV(lr, method=self.method, cv=folds).fit(X, y)
        assert list(self.model_.classes_) == list(self.classes_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.model_ is None:
            return np.ones((X.shape[0], 1))
        P = self.model_.predict_proba(X)
        return P / P.sum(axis=1, keepdims=True)
