"""Optional bridge to TabICL's structural-causal prior (``pip install spectral-pfkm[tabicl]``).

TabICL ships a broad structural-causal generator. Borrowing it -- rather than hand-building a prior --
reaches the same zero-shot quality once the model is trained long enough and, for regression, the
tasks are filtered to learnable ones (see :mod:`spectral_pfkm.filter`).

Two gotchas this module handles:
  * TabICL's generator emits a continuous target that it then bins into classes. To use it for
    regression we monkeypatch the class assigners to pass the continuous target through and relax the
    class-balance sanity check. This patch is global to the imported ``tabicl`` module, so do not mix
    :func:`regression_prior` and :func:`classification_prior` in the same process.
  * The patch only reaches in-process generation, so the regression prior forces ``n_jobs=1``.
"""
from __future__ import annotations
import numpy as np

from .priors import Task


def _require_tabicl():
    try:
        import tabicl  # noqa: F401
    except ImportError as e:                       # pragma: no cover
        raise ImportError(
            "the TabICL bridge needs the 'tabicl' package; install with "
            "`pip install spectral-pfkm[tabicl]` or `pip install tabicl`."
        ) from e


class _BufferedPrior:
    """Drain a TabICL PriorDataset batch-by-batch and hand out one Task per call."""

    def __init__(self, make_dataset, parse):
        self._pd = make_dataset()
        self._parse = parse
        self._buf = []

    def __call__(self, rng):
        while not self._buf:
            X, y, a, *_ = self._pd.get_batch()
            for i in range(X.shape[0]):
                task = self._parse(X, y, a, i)
                if task is not None:
                    self._buf.append(task)
        return self._buf.pop()


def classification_prior(max_features: int = 30, max_classes: int = 5, batch: int = 128,
                         min_seq_len: int = 600, max_seq_len: int = 800, n_jobs: int = 4):
    """A sampler over TabICL's native classification prior. Returns ``sample(rng) -> Task``."""
    _require_tabicl()
    from tabicl.prior import PriorDataset

    def make():
        return PriorDataset(batch_size=batch, batch_size_per_gp=4, min_features=4,
                            max_features=max_features, max_classes=max_classes,
                            min_seq_len=min_seq_len, max_seq_len=max_seq_len,
                            prior_type="mlp_scm", device="cpu", n_jobs=n_jobs)

    def parse(X, y, a, i):
        d = int(a[i]); Xi = X[i, :, :d].numpy().astype(np.float32)
        yi = y[i].numpy().astype(np.int64); nc = int(yi.max()) + 1
        if nc >= 2 and np.isfinite(Xi).all() and len(np.unique(yi)) >= 2:
            return Task(Xi, yi, nc, "classification")
        return None

    return _BufferedPrior(make, parse)


def _patch_for_regression():
    """Make TabICL's generator emit continuous targets (global patch on the tabicl module)."""
    import tabicl.prior._reg2cls as RC
    import tabicl.prior._dataset as DS
    import torch

    def reg_sanity(X, y, train_size, n_attempts=10, min_classes=2):
        for yi in y:
            if not torch.isfinite(yi).all():
                return False
            tr, te = yi[:train_size], yi[train_size:]
            if tr.numel() == 0 or te.numel() == 0 or tr.std() < 1e-6 or te.std() < 1e-6:
                return False
        return True

    RC.BalancedBinarize.forward = lambda self, y, *a, **k: y
    RC.MulticlassAssigner.forward = lambda self, y, *a, **k: y
    if hasattr(RC, "permute_classes"):
        RC.permute_classes = lambda y, *a, **k: y
    DS.Prior.sanity_check = staticmethod(reg_sanity)
    if "sanity_check" in DS.SCMPrior.__dict__:
        DS.SCMPrior.sanity_check = staticmethod(reg_sanity)


def regression_prior(max_features: int = 30, batch: int = 256,
                     min_seq_len: int = 600, max_seq_len: int = 800):
    """A sampler over TabICL's prior read as regression (continuous targets).

    Applies the global continuous-target patch and forces ``n_jobs=1``. Pair with
    :func:`spectral_pfkm.filter.filtered` to drop unlearnable tasks.
    """
    _require_tabicl()
    _patch_for_regression()
    from tabicl.prior import PriorDataset

    def make():
        return PriorDataset(batch_size=batch, batch_size_per_gp=4, min_features=4,
                            max_features=max_features, max_classes=5,
                            min_seq_len=min_seq_len, max_seq_len=max_seq_len,
                            prior_type="mlp_scm", device="cpu", n_jobs=1)

    def parse(X, y, a, i):
        d = int(a[i]); Xi = X[i, :, :d].numpy().astype(np.float32)
        yi = y[i].numpy().astype(np.float32)
        if np.isfinite(Xi).all() and np.isfinite(yi).all() and yi.std() > 1e-6:
            return Task(Xi, yi, 1, "regression")
        return None

    return _BufferedPrior(make, parse)
