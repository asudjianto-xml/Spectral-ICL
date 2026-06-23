"""Synthetic task priors -- the fuel the meta-learner burns.

Every prior is callable, ``prior(rng) -> Task``, returning a context-plus-query table that
:func:`spectral_pfkm.meta_train` splits at train time. Priors come in two flavors set by ``task``:
``"classification"`` (integer labels) and ``"regression"`` (continuous targets). All priors here are
pure NumPy and run offline, so a model can be meta-trained out of the box with no data downloads.

For meta-training across several priors at once, wrap them with :func:`mixture`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

_ACTS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.0), "sin": np.sin}


@dataclass
class Task:
    """One synthetic table. ``n_classes`` is 1 for regression."""
    X: np.ndarray
    y: np.ndarray
    n_classes: int
    task: str               # "classification" | "regression"

    @property
    def d(self) -> int:
        return self.X.shape[1]


def _labels_from_score(t, k, task):
    """Turn a continuous score into integer classes (quantile bins) or a standardized target."""
    if task == "regression":
        return ((t - t.mean()) / (t.std() + 1e-6)).astype(np.float32), 1
    qs = np.quantile(t, np.linspace(0, 1, k + 1)[1:-1])
    return np.digitize(t, qs).astype(np.int64), k


class SparsePrior:
    """Fixed width. A few relevant columns drive a nonlinear label; the rest are pure noise."""

    def __init__(self, d=12, n_rel=3, k_range=(2, 5), n=256, task="classification"):
        self.d, self.n_rel, self.k_range, self.n, self.task = d, n_rel, k_range, n, task

    def __call__(self, rng):
        k = int(rng.integers(*self.k_range))
        X = rng.standard_normal((self.n, self.d)).astype(np.float32)
        W = rng.standard_normal((self.n_rel, k))
        H = np.tanh(X[:, : self.n_rel] @ W) + 0.3 * rng.standard_normal((self.n, k))
        if self.task == "regression":
            y, nc = _labels_from_score(H[:, 0], k, self.task)
        else:
            y, nc = H.argmax(1).astype(np.int64), k
        return Task(X.astype(np.float32), y, nc, self.task)


class SymmetricPrior:
    """Variable width. Label is a quantile bucket of a permutation-symmetric order statistic."""

    def __init__(self, d_range=(4, 14), k_range=(2, 5), n=256, task="classification"):
        self.d_range, self.k_range, self.n, self.task = d_range, k_range, n, task

    def __call__(self, rng):
        d = int(rng.integers(*self.d_range)); k = int(rng.integers(*self.k_range))
        X = rng.standard_normal((self.n, d)).astype(np.float32)
        s = X.max(1) + 0.5 * X.std(1) + 0.1 * rng.standard_normal(self.n)
        y, nc = _labels_from_score(s, k, self.task)
        return Task(X.astype(np.float32), y, nc, self.task)


class GaussianPrior:
    """Broad transfer prior: Gaussian features, heterogeneous column warps, random mechanism."""

    def __init__(self, d_range=(4, 20), k_range=(2, 5), n=256, task="classification"):
        self.d_range, self.k_range, self.n, self.task = d_range, k_range, n, task

    def __call__(self, rng):
        d = int(rng.integers(*self.d_range)); k = int(rng.integers(*self.k_range))
        X = rng.standard_normal((self.n, d)).astype(np.float32)
        # per-column scale and skew: monotone warps a distribution-aware fingerprint can exploit
        X = np.sign(X) * np.abs(X) ** rng.uniform(0.5, 2.0, size=d) * rng.uniform(0.5, 3.0, size=d)
        n_rel = int(rng.integers(2, max(3, d // 2 + 1)))
        cols = rng.choice(d, n_rel, replace=False)
        h = np.tanh(X[:, cols] @ rng.standard_normal((n_rel, 16)))
        if self.task == "regression":
            t = np.tanh(h @ rng.standard_normal(16)) + 0.1 * rng.standard_normal(self.n)
            y, nc = _labels_from_score(t, k, self.task)
        else:
            H = np.tanh(h @ rng.standard_normal((16, k))) + 0.3 * rng.standard_normal((self.n, k))
            y, nc = H.argmax(1).astype(np.int64), k
        return Task(X.astype(np.float32), y, nc, self.task)


class SCMPrior:
    """Structural causal model: a random multi-layer causal net mixing smooth and tree mechanisms.

    Hidden units become features and a tree-structured node becomes the target, so features are
    causally entangled and heterogeneously distributed, as in TabPFN and TabICL.
    """

    def __init__(self, d_range=(4, 20), k_range=(2, 5), n=256, task="classification"):
        self.d_range, self.k_range, self.n, self.task = d_range, k_range, n, task

    def __call__(self, rng):
        d = int(rng.integers(*self.d_range)); k = int(rng.integers(*self.k_range)); n = self.n
        L = int(rng.integers(12, 24)); depth = int(rng.integers(2, 5))
        h = rng.standard_normal((n, L)).astype(np.float32); pool = [h]
        for _ in range(depth):
            c = h.shape[1]; out = np.empty((n, L), np.float32)
            for j in range(L):
                par = int(rng.integers(1, min(c, 4) + 1)); ps = rng.choice(c, par, replace=False)
                if rng.random() < 0.5:                      # tree mechanism (axis-aligned)
                    col = h[:, ps[0]]; n_th = int(rng.integers(1, 4))
                    th = np.sort(np.quantile(col, rng.uniform(0.2, 0.8, size=n_th)))
                    out[:, j] = rng.standard_normal(n_th + 1)[np.digitize(col, th)]
                else:                                       # smooth mechanism
                    W = rng.standard_normal(par).astype(np.float32)
                    out[:, j] = _ACTS[rng.choice(list(_ACTS))](
                        h[:, ps] @ W + 0.1 * rng.standard_normal(n)).astype(np.float32)
            h = out; pool.append(h)
        P = np.concatenate(pool, 1); tot = P.shape[1]
        X = P[:, rng.permutation(tot)[:d]].astype(np.float32)
        X = np.sign(X) * np.abs(X) ** rng.uniform(0.5, 2, size=d) * rng.uniform(0.5, 3, size=d)
        src = rng.choice(d, int(rng.integers(2, min(5, d) + 1)), replace=False)
        t = 0.1 * rng.standard_normal(n)
        for s in src:
            t = t + (X[:, s] > np.quantile(X[:, s], rng.uniform(0.3, 0.7))) * rng.standard_normal()
        y, nc = _labels_from_score(t, k, self.task)
        return Task(X.astype(np.float32), y, nc, self.task)


def mixture(*priors):
    """Combine priors into one sampler that draws uniformly among them at each step."""
    priors = list(priors)
    if not priors:
        raise ValueError("mixture() needs at least one prior")

    def sample(rng):
        return priors[rng.integers(len(priors))](rng)
    return sample


def default_prior(task: str = "regression", n: int = 256):
    """A broad default: Gaussian + structural-causal + sparse generators for the given task.

    This is the recommended starting prior for meta-training a general-purpose checkpoint.
    """
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")
    kw = dict(n=n, task=task)
    return mixture(GaussianPrior(**kw), SCMPrior(**kw), SparsePrior(d=12, **kw))
