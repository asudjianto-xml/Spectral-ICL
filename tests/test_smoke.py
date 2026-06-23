"""Smoke tests: the package imports, meta-trains briefly, and predicts on held-out tables."""
import numpy as np
import spectral_pfkm as sp


def _toy_regression(rng, n=256):
    d = int(rng.integers(4, 10)); X = rng.standard_normal((n, d)).astype("float32")
    w = rng.standard_normal(d); y = np.tanh(X @ w) + 0.1 * rng.standard_normal(n)
    return sp.Task(X, ((y - y.mean()) / (y.std() + 1e-6)).astype("float32"), 1, "regression")


def test_regressor_end_to_end():
    reg = sp.SpectralRegressor().meta_train(prior=_toy_regression, steps=300)
    rng = np.random.default_rng(1); t = _toy_regression(rng, n=400)
    reg.fit(t.X[:200], t.y[:200])
    yhat = reg.predict(t.X[200:])
    rmse = float(np.sqrt(((yhat - t.y[200:]) ** 2).mean()))
    assert yhat.shape == (200,)
    assert rmse < 1.1                      # beats predicting the (unit-variance) mean
    lo, hi = reg.predict_interval(t.X[200:], alpha=0.1)
    assert (hi >= lo).all()


def test_classifier_end_to_end():
    prior = sp.GaussianPrior(task="classification", n=256)
    clf = sp.SpectralClassifier().meta_train(prior=prior, steps=300)
    rng = np.random.default_rng(2); t = prior(rng)
    clf.fit(t.X[:180], t.y[:180])
    proba = clf.predict_proba(t.X[180:])
    assert proba.shape[0] == len(t.X) - 180
    assert np.allclose(proba.sum(1), 1.0, atol=1e-3)
    assert set(np.unique(clf.predict(t.X[180:]))).issubset(set(clf.classes_.tolist()))


def test_learnability_filter():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5)).astype("float32")
    y_signal = (X[:, 0] + X[:, 1]).astype("float32")
    y_noise = rng.standard_normal(300).astype("float32")
    assert sp.is_learnable(X, y_signal, "regression") is True
    assert sp.is_learnable(X, y_noise, "regression") is False


def test_filtered_accepts_tuple_prior():
    """filtered() must work with priors that return a (X, y, n_classes) tuple, not only a Task."""
    def tuple_prior(rng):
        X = rng.standard_normal((256, 6)).astype("float32")
        yv = (X[:, 0] + X[:, 1]).astype("float32")
        return X, ((yv - yv.mean()) / (yv.std() + 1e-6)).astype("float32"), 1
    out = sp.filtered(tuple_prior)(np.random.default_rng(0))
    assert isinstance(out, tuple) and len(out) == 3


def test_meta_train_handles_small_tables():
    """n_ctx larger than a task's row count must not crash or poison params with NaN."""
    def small(rng):
        X = rng.standard_normal((40, 5)).astype("float32"); w = rng.standard_normal(5)
        yv = (X @ w).astype("float32")
        return sp.Task(X, ((yv - yv.mean()) / (yv.std() + 1e-6)).astype("float32"), 1, "regression")
    m = sp.SpectralPFKM().to(sp.default_device())
    sp.meta_train(m, small, steps=10, n_ctx=128)
    assert not any(np.isnan(p.detach().cpu().numpy()).any() for p in m.parameters())


def test_conformal_rejects_tiny_context():
    import pytest
    reg = sp.SpectralRegressor().meta_train(prior=_toy_regression, steps=50)
    reg.fit(np.random.randn(3, 4).astype("float32"), np.random.randn(3).astype("float32"))
    with pytest.raises(ValueError):
        reg.predict_interval(np.random.randn(5, 4).astype("float32"))
