# User Guide

This guide walks through `spectral-pfkm` from the ideas to the practical recipes. For exact
signatures see the [API reference](API_REFERENCE.md).

## Contents

1. [What the library does](#1-what-the-library-does)
2. [Installation](#2-installation)
3. [The two phases: amortize, then predict](#3-the-two-phases-amortize-then-predict)
4. [Your first model](#4-your-first-model)
5. [Priors: the fuel for meta-training](#5-priors-the-fuel-for-meta-training)
6. [Learnability filtering](#6-learnability-filtering)
7. [Saving and loading checkpoints](#7-saving-and-loading-checkpoints)
8. [Classification](#8-classification)
9. [Uncertainty: conformal intervals](#9-uncertainty-conformal-intervals)
10. [Borrowing TabICL's prior](#10-borrowing-tabicls-prior)
11. [The low-level functional API](#11-the-low-level-functional-api)
12. [Practical tips](#12-practical-tips)

## 1. What the library does

A tabular predictor normally trains on the table in front of it. A *zero-shot in-context* learner
does not. It learns once, in advance, on a distribution of synthetic tables (a *prior*), and then
predicts on a new table without any further training: it reads a handful of labeled rows (the
*context*) and labels the rest (the *query*) through a forward pass and a closed-form solve.

`spectral-pfkm` is a small, transparent model of this kind. It describes each column by its empirical
characteristic function, encodes values against a shared Fourier bank, pools columns into a
fixed-length row vector and predicts with a Laplace kernel-ridge head. The construction is the
subject of the accompanying paper; this library is the implementation.

## 2. Installation

```bash
pip install spectral-pfkm
```

Add the optional TabICL bridge with `pip install "spectral-pfkm[tabicl]"`. The core depends on
`numpy`, `torch` and `scikit-learn`. A GPU is used automatically when `torch.cuda.is_available()`,
otherwise the model runs on CPU.

## 3. The two phases: amortize, then predict

Keep two costs separate in your mind.

- **Amortized, once.** Meta-training fits the model's parameters on a prior by gradient descent. This
  is the only step that takes gradients, and you do it once. The result is a frozen checkpoint.
- **Per table, no training.** Given a new table, you hand the model a labeled context with `fit`, then
  call `predict`. No gradient step is taken. `fit` simply stores and standardizes the context table.

This is why the estimator's `fit` is instantaneous: the work was paid for during meta-training.

## 4. Your first model

```python
import numpy as np
from spectral_pfkm import SpectralRegressor

# amortized phase: meta-train on the broad default prior
reg = SpectralRegressor().meta_train(steps=3000, progress=True)

# a new table, split into a labeled context and an unlabeled query
X = np.random.randn(500, 8).astype("float32")
y = np.tanh(X @ np.random.randn(8)).astype("float32")
reg.fit(X[:200], y[:200])            # context — no gradient
y_hat = reg.predict(X[200:])         # query — one closed-form pass
```

`SpectralRegressor` and `SpectralClassifier` take the model-size hyperparameters `R, M, D, K` and an
optional `device`. The defaults are a good starting point.

## 5. Priors: the fuel for meta-training

Meta-training draws synthetic tasks from a *prior*: a callable `prior(rng) -> Task`, where a
[`Task`](API_REFERENCE.md#class-task) holds features `X`, targets `y`, the number of classes and the
task type. The bundled priors are pure NumPy and run offline.

| prior | what it generates |
|---|---|
| `GaussianPrior` | Gaussian features with heterogeneous monotone warps, a random mechanism |
| `SCMPrior` | a structural causal model mixing smooth and axis-aligned (tree) mechanisms |
| `SparsePrior` | a few relevant columns drive the label, the rest are noise |
| `SymmetricPrior` | a permutation-symmetric order statistic as the label |

Combine priors with `mixture`, or use the recommended broad default:

```python
from spectral_pfkm import GaussianPrior, SCMPrior, mixture, default_prior, SpectralRegressor

prior = mixture(GaussianPrior(task="regression"), SCMPrior(task="regression"))
reg = SpectralRegressor().meta_train(prior=prior, steps=4000)

# default_prior(task) is the broad Gaussian + SCM + Sparse mixture used when no prior is passed
reg = SpectralRegressor().meta_train(prior=default_prior("regression"), steps=4000)
```

Each prior is a small class with knobs for table width (`d_range`), number of classes (`k_range`),
rows per task (`n`) and `task` (`"regression"` or `"classification"`). Writing your own prior is just
writing a callable that returns a `Task`.

## 6. Learnability filtering

A broad generator produces many tasks with no learnable signal, and training on them is training on
noise. The library ships the filter that fixes this: a fast ExtraTrees out-of-bag test that keeps a
task only when a simple model beats a constant or chance baseline.

```python
from spectral_pfkm import SCMPrior, filtered, SpectralRegressor

prior = filtered(SCMPrior(task="regression"))   # redraws until the task is learnable
reg = SpectralRegressor().meta_train(prior=prior, steps=4000)
```

Filtering measurably improves zero-shot regression transfer — in our experiments it closed the gap to
gradient boosting on a smooth target. Classification rarely needs it, because balanced class labels
are already learnable. You can also call the test directly with `is_learnable(X, y, task)`.

## 7. Saving and loading checkpoints

Meta-training is the expensive step, so save the result and reuse it:

```python
reg.save("checkpoint.pt")

reg2 = SpectralRegressor().load("checkpoint.pt")
reg2.fit(X_context, y_context)
y_hat = reg2.predict(X_query)
```

A checkpoint stores the meta-trained weights. Reuse it across as many tables as you like; only `fit`
and `predict` change from table to table.

## 8. Classification

```python
from spectral_pfkm import SpectralClassifier

clf = SpectralClassifier().meta_train(steps=3000)   # broad classification prior
clf.fit(X_context, y_context)                        # labels may be any hashable values
proba = clf.predict_proba(X_query)                   # (n_query, n_classes), rows sum to 1
labels = clf.predict(X_query)                        # original label values, via clf.classes_
```

Labels are mapped to contiguous integers internally and mapped back on `predict`, so your original
class values are preserved.

## 9. Uncertainty: conformal intervals

For regression, `predict_interval` returns a split-conformal interval with finite-sample coverage at
level `1 - alpha`. It splits the context into a fit part and a calibration part, so the interval is
calibrated without any distributional assumption.

```python
lo, hi = reg.predict_interval(X_query, alpha=0.1)    # ~90% coverage
```

For point predictions with a model-based spread, use `predict(X_query, return_std=True)`, which
returns `(mean, std)` from the Gaussian-process variance of the kernel head.

## 10. Borrowing TabICL's prior

Instead of a hand-built prior you can borrow TabICL's broad structural-causal generator (requires the
`[tabicl]` extra). For regression, pair it with the learnability filter and train longer.

```python
from spectral_pfkm import SpectralRegressor, filtered
from spectral_pfkm.tabicl_bridge import regression_prior, classification_prior

reg = SpectralRegressor().meta_train(prior=filtered(regression_prior()), steps=30000)

clf_prior = classification_prior()       # classification is native; no filter needed
```

Two caveats, both handled for you but worth knowing. The TabICL generator emits a continuous target
that it normally bins into classes; the regression bridge patches it to pass the target through, which
is a global change to the imported `tabicl` module, so do not mix the regression and classification
bridges in one process. The patch only reaches in-process generation, so the regression bridge runs
single-process.

## 11. The low-level functional API

The estimators are thin wrappers over a functional core you can use directly:

```python
from spectral_pfkm import SpectralPFKM, meta_train, predict, conformal_interval, default_prior
import torch

model = SpectralPFKM(R=12, M=32, D=32, K=4).to("cuda" if torch.cuda.is_available() else "cpu")
meta_train(model, default_prior("regression"), steps=4000)
mean, var = predict(model, X_context, y_context, X_query, task="regression")
mean_q, radius = conformal_interval(model, X_context, y_context, X_query, alpha=0.1)
```

`meta_train` accepts any sampler returning a `Task` or a `(X, y, n_classes)` tuple, and reads the task
type from each sample. The device is inferred from the model's parameters.

## 12. Practical tips

- **Steps over size.** More training steps help more than a larger model. Start at the default size and
  train longer before widening `R, M, D, K`. A larger model can overfit a finite synthetic pool.
- **Filter regression priors.** It is the cheapest reliable gain for regression. Leave classification
  unfiltered unless you see degenerate tasks.
- **Context size.** Predictions use the labeled context you pass to `fit`. A context of a few hundred
  to ~1000 rows is the regime these models target. The kernel solve is quadratic in context size, so
  very large contexts are slower.
- **Standardization is automatic.** `fit`/`predict` standardize features and targets internally; pass
  raw columns.
- **Reproducibility.** Set `seed` in `meta_train` and seed NumPy/PyTorch globally for repeatable runs.
