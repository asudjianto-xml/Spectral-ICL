"""Ergonomic, scikit-learn-style wrappers around the construction.

The two phases of a zero-shot in-context learner map onto familiar methods:

  ``meta_train(prior)``  amortized, done once: train Theta on a synthetic prior (or ``load`` a
                         checkpoint). This is the only step that takes gradients.
  ``fit(X, y)``          cheap, no gradient: hand the model a labeled table to use as context.
  ``predict(X)``         one closed-form pass to label query rows (the seam).

Example
-------
>>> from spectral_pfkm import SpectralRegressor
>>> reg = SpectralRegressor().meta_train(steps=2000)      # broad default prior
>>> reg.fit(X_context, y_context)                          # no gradient -- just the context table
>>> y_hat = reg.predict(X_query)
>>> lo, hi = reg.predict_interval(X_query, alpha=0.1)
"""
from __future__ import annotations
import numpy as np
import torch

from .model import SpectralPFKM, default_device, meta_train as _meta_train, predict as _predict, \
    conformal_interval as _conformal_interval
from .priors import default_prior


class _BaseSpectral:
    _task = "regression"

    def __init__(self, R: int = 12, M: int = 32, D: int = 32, K: int = 4, device=None):
        self.device = torch.device(device) if device is not None else default_device()
        self.model_ = SpectralPFKM(R=R, M=M, D=D, K=K).to(self.device)
        self._trained = False

    def meta_train(self, prior=None, steps: int = 4000, lr: float = 2e-3, n_ctx: int = 128,
                   seed: int = 0, progress: bool = False):
        """Meta-train Theta on a prior (defaults to a broad task-appropriate prior). Done once."""
        if prior is None:
            prior = default_prior(self._task)
        _meta_train(self.model_, prior, steps=steps, lr=lr, n_ctx=n_ctx, seed=seed, progress=progress)
        self._trained = True
        return self

    def save(self, path):
        """Save the meta-trained weights."""
        torch.save(self.model_.state_dict(), path)
        return self

    def load(self, path):
        """Load meta-trained weights from a checkpoint."""
        self.model_.load_state_dict(torch.load(path, map_location=self.device))
        self._trained = True
        return self

    def _check_context(self):
        if not hasattr(self, "Xc_"):
            raise RuntimeError("call fit(X, y) with a labeled context table before predict()")


class SpectralRegressor(_BaseSpectral):
    """Zero-shot in-context regressor."""
    _task = "regression"

    def fit(self, X, y):
        """Provide the labeled context table. No gradient step is taken."""
        self.Xc_ = np.asarray(X, dtype=np.float32)
        self.yc_ = np.asarray(y, dtype=np.float32)
        return self

    def predict(self, X, return_std: bool = False):
        self._check_context()
        mean, var = _predict(self.model_, self.Xc_, self.yc_, np.asarray(X, dtype=np.float32),
                             task="regression")
        return (mean, np.sqrt(var)) if return_std else mean

    def predict_interval(self, X, alpha: float = 0.1, seed: int = 0):
        """Split-conformal interval with finite-sample coverage. Returns (low, high) arrays."""
        self._check_context()
        mean, radius = _conformal_interval(self.model_, self.Xc_, self.yc_,
                                           np.asarray(X, dtype=np.float32), alpha=alpha, seed=seed)
        return mean - radius, mean + radius


class SpectralClassifier(_BaseSpectral):
    """Zero-shot in-context classifier."""
    _task = "classification"

    def fit(self, X, y):
        """Provide the labeled context table. No gradient step is taken."""
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self._code = {c: i for i, c in enumerate(self.classes_)}
        self.Xc_ = np.asarray(X, dtype=np.float32)
        self.yc_ = np.array([self._code[v] for v in y], dtype=np.int64)
        return self

    def predict_proba(self, X):
        self._check_context()
        return _predict(self.model_, self.Xc_, self.yc_, np.asarray(X, dtype=np.float32),
                       task="classification", n_classes=len(self.classes_))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
