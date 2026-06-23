# API Reference

`spectral-pfkm` version 0.1.0. All names below are importable from the top-level `spectral_pfkm`
package unless noted otherwise.

```python
from spectral_pfkm import (
    SpectralRegressor, SpectralClassifier,            # estimators
    SpectralPFKM, meta_train, predict, conformal_interval, standardize, default_device,  # core
    Task, GaussianPrior, SCMPrior, SparsePrior, SymmetricPrior, mixture, default_prior,  # priors
    is_learnable, filtered,                            # learnability filter
)
```

Conventions: `X` is a 2-D array of shape `(n_rows, n_features)`, `y` is a 1-D array of length
`n_rows`. Arrays are accepted as NumPy arrays or anything `np.asarray` accepts. Features and targets
are standardized internally, so pass raw columns.

---

## Estimators (`spectral_pfkm.estimator`)

The scikit-learn-style entry points. Both share the base methods `meta_train`, `save` and `load`.

### `class SpectralRegressor`

```python
SpectralRegressor(R=12, M=32, D=32, K=4, device=None)
```

Zero-shot in-context regressor.

**Constructor parameters**

| name | type | default | meaning |
|---|---|---|---|
| `R` | int | 12 | number of characteristic-function probe frequencies |
| `M` | int | 32 | Fourier bank size |
| `D` | int | 32 | per-seed embedding width |
| `K` | int | 4 | number of pooling seeds; row-vector dimension is `K*D` |
| `device` | str or torch.device or None | None | compute device; defaults to CUDA if available |

**Methods**

- `meta_train(prior=None, steps=4000, lr=2e-3, n_ctx=128, seed=0, progress=False) -> self`
  Meta-train the model's parameters on `prior` (a callable `rng -> Task`). If `prior is None`, uses
  `default_prior("regression")`. `n_ctx` is the context size used per training step. Set
  `progress=True` to print loss every ~10% of steps. This is the only step that takes gradients.
- `fit(X, y) -> self` Store the labeled context table. No gradient step is taken.
- `predict(X, return_std=False) -> np.ndarray | (np.ndarray, np.ndarray)`
  Predict targets for query rows `X`. With `return_std=True`, returns `(mean, std)` where `std` is the
  square root of the kernel head's Gaussian-process variance.
- `predict_interval(X, alpha=0.1, seed=0) -> (low, high)`
  Split-conformal interval arrays with finite-sample coverage `1 - alpha`.
- `save(path) -> self` / `load(path) -> self` Save or load meta-trained weights.

Calling `predict` before `fit` raises `RuntimeError`.

### `class SpectralClassifier`

```python
SpectralClassifier(R=12, M=32, D=32, K=4, device=None)
```

Zero-shot in-context classifier. Same constructor and `meta_train`/`save`/`load` as the regressor
(`meta_train` defaults to `default_prior("classification")`).

**Methods**

- `fit(X, y) -> self` Store the context. Labels may be any hashable values; they are mapped to
  contiguous integers and exposed as `self.classes_` (a sorted array of the unique labels).
- `predict_proba(X) -> np.ndarray` Class probabilities of shape `(n_query, n_classes)`; rows sum to 1.
- `predict(X) -> np.ndarray` Predicted labels in the original label space.

---

## Core model and functions (`spectral_pfkm.model`)

### `class SpectralPFKM`

```python
SpectralPFKM(R=12, M=32, D=32, K=4, hid=96, fmax=6.0)
```

A `torch.nn.Module` implementing the six-block construction. `hid` is the hypernetwork hidden width;
`fmax` is the top probe/bank frequency. The row-vector dimension is `P = K*D`.

**Methods** (used internally by `meta_train`/`predict`; available for custom loops)

- `fingerprint(Xc, yc) -> Tensor` Block 1: per-column joint characteristic-function descriptor of the
  context, shape `(n_features, 2R)`.
- `row_vectors(Xall, c) -> Tensor` Blocks 2–4: map rows to fixed vectors `H` of shape `(n_rows, P)`.
- `head(Hc, yc, Hq) -> (mean, var)` Block 5, regression: kernel-ridge mean and GP variance for query
  rows.
- `clf_proba(Hc, yc_int, Hq, n_classes) -> Tensor` Block 5, classification: normalized-kernel class
  probabilities.
- `forward(Xc, yc, Xq) -> (mean, var)` Regression convenience: fingerprint, encode, solve.

All tensors are expected on the model's device with standardized inputs.

### `default_device() -> torch.device`

Returns `cuda` if available, else `cpu`.

### `standardize(Xc, Xq, yc) -> (Xc_s, Xq_s, yc_s, y_mean, y_std)`

Standardize features by the context mean and standard deviation, and standardize the context targets.
Returns the standardized tensors plus the target mean and standard deviation for de-standardizing
predictions.

### `meta_train(model, sample_task, steps=4000, lr=2e-3, n_ctx=128, seed=0, progress=False) -> model`

Train `model` in place on a prior.

| name | type | default | meaning |
|---|---|---|---|
| `model` | SpectralPFKM | — | the model to train (already on the desired device) |
| `sample_task` | callable | — | `rng -> Task` or `rng -> (X, y, n_classes)`; task type read per sample |
| `steps` | int | 4000 | number of gradient steps |
| `lr` | float | 2e-3 | Adam learning rate (cosine-annealed to 0) |
| `n_ctx` | int | 128 | context size per step; the rest of the table is the query |
| `seed` | int | 0 | seed for the task sampler |
| `progress` | bool | False | print loss every ~10% of steps |

The device is inferred from `model`'s parameters. Gradients are clipped at norm 5.

### `predict(model, Xc, yc, Xq, task="regression", n_classes=1)`

One closed-form pass on a new table — no gradient step.

- `task="regression"` returns `(mean, var)`, both arrays of length `len(Xq)`.
- `task="classification"` returns a `(len(Xq), n_classes)` probability array; pass `n_classes`.

### `conformal_interval(model, Xc, yc, Xq, alpha=0.1, seed=0) -> (mean_query, radius)`

Split-conformal calibration for regression. Splits the context 75/25 into fit and calibration parts,
fits on the first, calibrates residuals on the second, and returns the query mean and a scalar
`radius`. The interval is `mean_query ± radius` with coverage `1 - alpha`.

---

## Priors (`spectral_pfkm.priors`)

### `class Task`

```python
Task(X, y, n_classes, task)
```

A dataclass holding one synthetic table. `n_classes` is 1 for regression. `task` is `"regression"` or
`"classification"`. Property `.d` is the number of features.

### Prior generators

Each is a callable class returning a `Task`. Shared keyword arguments: `n` (rows per task) and `task`
(`"regression"` or `"classification"`).

```python
SparsePrior(d=12, n_rel=3, k_range=(2, 5), n=256, task="classification")
SymmetricPrior(d_range=(4, 14), k_range=(2, 5), n=256, task="classification")
GaussianPrior(d_range=(4, 20), k_range=(2, 5), n=256, task="classification")
SCMPrior(d_range=(4, 20), k_range=(2, 5), n=256, task="classification")
```

| name | character |
|---|---|
| `SparsePrior` | fixed width `d`; `n_rel` relevant columns, the rest noise |
| `SymmetricPrior` | label is a quantile bucket of a permutation-symmetric order statistic |
| `GaussianPrior` | Gaussian features with per-column monotone warps; broad transfer prior |
| `SCMPrior` | structural causal model mixing smooth and axis-aligned tree mechanisms |

`d_range` and `k_range` are `(low, high)` integer ranges sampled per task. For classification, the
number of classes is drawn from `k_range`.

### `mixture(*priors) -> callable`

Combine priors into one sampler that draws uniformly among them each step. Returns
`sample(rng) -> Task`. Raises `ValueError` if given no priors.

### `default_prior(task="regression", n=256) -> callable`

The recommended broad mixture: `GaussianPrior + SCMPrior + SparsePrior` for the given task. Used by the
estimators' `meta_train` when no prior is passed.

---

## Learnability filter (`spectral_pfkm.filter`)

### `is_learnable(X, y, task, *, reg_min_r2=0.10, cls_min_acc=0.60, cls_margin=0.10, max_rows=1000) -> bool`

Fit a fast ExtraTrees model and test whether it beats a constant or chance baseline out-of-bag.
Regression keeps tasks with OOB R² above `reg_min_r2`. Classification keeps tasks with OOB accuracy
above `max(1/n_classes + cls_margin, cls_min_acc)`. Subsamples to `max_rows` for speed. Returns `True`
on any fitting failure (does not filter). Requires `scikit-learn`.

### `filtered(prior, *, reg_min_r2=0.10, cls_min_acc=0.60, cls_margin=0.10, max_tries=8) -> callable`

Wrap a prior so it only emits learnable tasks. Returns `sample(rng) -> Task` that redraws up to
`max_tries` times until `is_learnable` passes, then returns the last draw regardless.

---

## TabICL bridge (`spectral_pfkm.tabicl_bridge`, optional)

Requires the `[tabicl]` extra. Both functions return a sampler `sample(rng) -> Task`.

### `classification_prior(max_features=30, max_classes=5, batch=128, min_seq_len=600, max_seq_len=800, n_jobs=4)`

A sampler over TabICL's native classification prior.

### `regression_prior(max_features=30, batch=256, min_seq_len=600, max_seq_len=800)`

A sampler over TabICL's prior read as regression. Applies a global continuous-target patch to the
imported `tabicl` module and runs single-process (`n_jobs=1`). Do not mix this with
`classification_prior` in the same process. Pair with `filtered(...)` for best results.

Both raise `ImportError` with installation instructions if `tabicl` is not installed.
