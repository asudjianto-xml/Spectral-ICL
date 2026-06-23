"""Spectral Prior-Fitted Kernel Machines.

A minimalist zero-shot in-context learner for tabular data: a single Fourier bank, a hypernetwork
router, a tag-then-pool encoder and a closed-form Laplace kernel head. Everything except the solve
is meta-trained once on a synthetic prior and frozen; on a new table nothing is trained.

Quickstart
----------
>>> from spectral_pfkm import SpectralRegressor
>>> reg = SpectralRegressor().meta_train(steps=2000)   # amortized once, on a broad default prior
>>> reg.fit(X_context, y_context)                       # no gradient -- just the context table
>>> y_hat = reg.predict(X_query)
"""
from .model import (
    SpectralPFKM,
    meta_train,
    predict,
    conformal_interval,
    standardize,
    default_device,
)
from .priors import (
    Task,
    SparsePrior,
    SymmetricPrior,
    GaussianPrior,
    SCMPrior,
    mixture,
    default_prior,
)
from .filter import is_learnable, filtered
from .estimator import SpectralRegressor, SpectralClassifier

__version__ = "0.1.0"

__all__ = [
    "SpectralPFKM", "meta_train", "predict", "conformal_interval", "standardize", "default_device",
    "Task", "SparsePrior", "SymmetricPrior", "GaussianPrior", "SCMPrior", "mixture", "default_prior",
    "is_learnable", "filtered",
    "SpectralRegressor", "SpectralClassifier",
    "__version__",
]
