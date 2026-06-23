# Spectral-ICL — `spectral-pfkm`

**Spectral Prior-Fitted Kernel Machines**: a minimalist zero-shot in-context learner for tabular
regression and classification.

The model is a single learnable Fourier bank, a hypernetwork router, a tag-then-pool encoder and a
closed-form Laplace kernel head. Everything except the final solve is meta-trained once on a
synthetic prior and then frozen. On a new table nothing is trained — prediction is one forward pass
and one linear solve.

- **User guide:** [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **API reference:** [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)
- **Paper:** [`paper/spectral_icl_complete.pdf`](paper/spectral_icl_complete.pdf) — *Spectral Prior-Fitted
  Kernel Machines: A Minimalist, Self-Contained Construction of a Zero-Shot In-Context Learner for
  Tabular Data*, A. Sudjianto and A. Zhang.

## Install

```bash
pip install spectral-pfkm
# optional: borrow TabICL's structural-causal prior
pip install "spectral-pfkm[tabicl]"
```

From source:

```bash
git clone https://github.com/asudjianto-xml/Spectral-ICL
cd Spectral-ICL
pip install -e .
```

## Quickstart

```python
from spectral_pfkm import SpectralRegressor

reg = SpectralRegressor().meta_train(steps=3000)   # amortized once, on a broad default prior
reg.fit(X_context, y_context)                        # no gradient — just the context table
y_hat = reg.predict(X_query)
lo, hi = reg.predict_interval(X_query, alpha=0.1)    # calibrated split-conformal interval
```

Classification mirrors this with `SpectralClassifier`, `predict_proba` and `predict`.

## The seam

A zero-shot in-context learner separates a one-time amortized cost from per-table prediction:

| phase | method | cost |
|---|---|---|
| amortized (once) | `meta_train(prior)` or `load(path)` | gradient descent on a synthetic prior |
| per table | `fit(X, y)` | none — stores the context table |
| per query | `predict(X)` | one forward pass + one linear solve |

## What the experiments show

- Meta-trained on the task's own data the construction beats gradient boosting in the small-context
  regime and is far better calibrated.
- Zero-shot quality is governed by the **prior**, not the architecture. Two levers carry a broad
  synthetic prior to match or beat gradient boosting and a hand-built prior: enough **training steps**,
  and a **learnability filter** that drops synthetic tasks a simple model cannot learn (see
  [`spectral_pfkm.filter`](docs/API_REFERENCE.md#module-spectral_pfkmfilter)).

## Requirements

Python ≥ 3.9, with `numpy`, `torch` and `scikit-learn`. The optional TabICL bridge needs `tabicl`.

## License

MIT — see [`LICENSE`](LICENSE).
