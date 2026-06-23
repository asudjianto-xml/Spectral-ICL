"""Learnability filtering for synthetic priors.

A broad generator produces many tasks with no learnable signal, and training on them is training on
noise. A quick ExtraTrees out-of-bag test keeps a task only when a simple model beats a constant
baseline. Filtering a regression prior to learnable tasks measurably improves zero-shot transfer
(it closed the California gap to gradient boosting in our experiments). Classification rarely needs
it, because balanced class labels are already learnable.
"""
from __future__ import annotations
import numpy as np

from .model import _unpack


def is_learnable(X, y, task: str, *, reg_min_r2: float = 0.10,
                 cls_min_acc: float = 0.60, cls_margin: float = 0.10, max_rows: int = 1000) -> bool:
    """Return True if a fast ExtraTrees model beats a constant/chance baseline out-of-bag.

    Regression keeps tasks with OOB R^2 > ``reg_min_r2``; classification keeps tasks with OOB
    accuracy above ``max(1/n_classes + cls_margin, cls_min_acc)``. Subsamples to ``max_rows`` to
    stay cheap. On any fitting failure it returns True (do not filter)."""
    from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
    X = np.asarray(X); y = np.asarray(y)
    n = len(X)
    if n < 20:
        return True
    if n > max_rows:
        idx = np.random.default_rng(0).choice(n, size=max_rows, replace=False)
        X, y = X[idx], y[idx]
    X = np.nan_to_num(X, nan=0.0)
    common = dict(n_estimators=15, max_depth=6, bootstrap=True, oob_score=True,
                  random_state=0, n_jobs=1)
    try:
        if task == "regression":
            m = ExtraTreesRegressor(**common).fit(X, y.astype(np.float64))
            return bool(m.oob_score_ > reg_min_r2)
        m = ExtraTreesClassifier(**common).fit(X, y.astype(np.int64))
        n_classes = len(np.unique(y))
        return bool(m.oob_score_ > max(1.0 / max(n_classes, 2) + cls_margin, cls_min_acc))
    except Exception:
        return True


def filtered(prior, *, reg_min_r2: float = 0.10, cls_min_acc: float = 0.60,
             cls_margin: float = 0.10, max_tries: int = 8):
    """Wrap a prior so it only emits learnable tasks.

    Returns a new sampler ``sample(rng) -> <same type as prior returns>`` that redraws (up to
    ``max_tries`` times) until the drawn task passes :func:`is_learnable`, then returns the last draw
    regardless. Works with priors that return a :class:`~spectral_pfkm.Task` or a tuple
    ``(X, y, n_classes)``.
    """
    def sample(rng):
        out = prior(rng)
        for _ in range(max_tries):
            X, y, _, task = _unpack(out)
            if is_learnable(X, y, task, reg_min_r2=reg_min_r2,
                            cls_min_acc=cls_min_acc, cls_margin=cls_margin):
                return out
            out = prior(rng)
        return out
    return sample
