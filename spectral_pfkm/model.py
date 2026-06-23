"""The Spectral Prior-Fitted Kernel Machine -- the minimalist, single-bank construction.

The model maps one-to-one onto the six blocks of the paper:

  Block 1  fingerprint        joint characteristic-function descriptor per column (reads y_C)
  Block 2  the shared Fourier bank (omega, bphase)
  Block 3  router             fingerprint -> per-column atom weights + bandwidth
  Block 4  row_vectors        tag-then-pool (PMA) -> fixed row vector H in R^{KD}
  Block 5  head / clf_proba   Laplace kernel-ridge (regression) or normalized NW (classification)
  Block 6  conformal_interval split-conformal calibrated interval

Everything except the closed-form solve is meta-trained once and frozen; on a new table nothing is
trained -- prediction is one forward pass and one linear solve (the seam).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _unpack(out):
    """Normalize a prior sample to (X, y, n_classes, task). Accepts a Task or a tuple."""
    if hasattr(out, "X"):                       # a Task-like object
        return out.X, out.y, out.n_classes, out.task
    if len(out) == 4:
        return out
    X, y, nc = out                              # (X, y, n_classes); task inferred from nc
    return X, y, nc, ("regression" if nc == 1 else "classification")


class SpectralPFKM(nn.Module):
    """Single Fourier bank, hypernetwork router, tag-then-pool encoder, Laplace kernel head."""

    def __init__(self, R: int = 12, M: int = 32, D: int = 32, K: int = 4, hid: int = 96, fmax: float = 6.0):
        super().__init__()
        self.R, self.M, self.D, self.K, self.P = R, M, D, K, K * D
        # Block 1: fixed probe frequencies for the joint CF (xi over x, eta over y)
        self.register_buffer("xi", torch.linspace(0.2, fmax, R))
        self.register_buffer("eta", torch.linspace(0.2, fmax, R)[torch.randperm(R)])
        # Block 2: shared learnable Fourier bank
        self.omega = nn.Parameter(torch.randn(M) * 1.5)
        self.bphase = nn.Parameter(torch.rand(M) * 6.283)
        # Block 3: router from fingerprint (2R) -> atom weights (M) + bandwidth (1)
        self.router = nn.Sequential(nn.Linear(2 * R, hid), nn.GELU(), nn.Linear(hid, M + 1))
        # Block 4: tag-then-pool. lift [z (2M); fingerprint (2R)] -> D; PMA with K learnable seeds
        self.lift = nn.Sequential(nn.Linear(2 * M + 2 * R, hid), nn.GELU(), nn.Linear(hid, D))
        self.seeds = nn.Parameter(torch.randn(K, D) * 0.05)
        self.attn = nn.MultiheadAttention(D, num_heads=4, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        # Block 5: Laplace head -- per-coordinate lengthscales, signal scale, ridge regularizer
        self.log_ell = nn.Parameter(torch.full((self.P,), float(np.log(self.P))))
        self.log_sf = nn.Parameter(torch.zeros(()))
        self.log_lam = nn.Parameter(torch.tensor(np.log(1e-2), dtype=torch.float32))

    def fingerprint(self, Xc, yc):                       # Block 1: joint CF, a statistic of context
        ang = self.xi[None, None, :] * Xc[:, :, None] + self.eta[None, None, :] * yc[:, None, None]
        return torch.cat([torch.cos(ang).mean(0), torch.sin(ang).mean(0)], dim=-1)   # (d, 2R)

    def row_vectors(self, Xall, c):                      # Blocks 2-4: row -> H in R^{KD}
        N, d = Xall.shape
        a = F.softplus(self.router(c))                   # (d, M+1)
        gamma, aw = a[:, :1], a[:, 1:]                   # per-column bandwidth, atom weights
        arg = self.omega[None, None, :] * (Xall * gamma[:, 0][None, :])[:, :, None] + self.bphase
        z = torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1) * aw.repeat(1, 2)[None]   # (N,d,2M)
        u = self.lift(torch.cat([z, c[None].expand(N, -1, -1)], dim=-1))                  # tag+lift
        S = self.seeds[None].expand(N, -1, -1)
        h, _ = self.attn(S, u, u)                        # seeds attend over columns (PMA)
        h = self.ln1(S + h); h = self.ln2(h + self.ff(h))
        return h.reshape(N, self.P)

    def _kernel(self, A, B):                             # Block 5: per-coordinate Laplace kernel
        inv = torch.exp(-self.log_ell); sf2 = torch.exp(2 * self.log_sf)
        d1 = (A[:, None, :] - B[None, :, :]).abs() * inv
        return sf2 * torch.exp(-d1.sum(-1) / self.P)     # width-invariant exponent

    def head(self, Hc, yc, Hq):                          # regression: KRR mean + GP variance
        sf2 = torch.exp(2 * self.log_sf); lam = F.softplus(self.log_lam) + 1e-4
        Kcc = self._kernel(Hc, Hc) + lam * torch.eye(len(Hc), device=Hc.device)
        Kqc = self._kernel(Hq, Hc); L = torch.linalg.cholesky(Kcc)
        alpha = torch.cholesky_solve(yc[:, None], L)
        mean = (Kqc @ alpha).squeeze(1)
        v = torch.cholesky_solve(Kqc.t(), L)
        return mean, (sf2 - (Kqc * v.t()).sum(1)).clamp_min(1e-6)

    def clf_proba(self, Hc, yc_int, Hq, n_classes):      # classification: normalized NW on one-hot
        W = (k := self._kernel(Hq, Hc)) / (k.sum(1, keepdim=True) + 1e-9)
        return (W @ F.one_hot(yc_int, n_classes).float()).clamp_min(1e-8)

    def forward(self, Xc, yc, Xq):
        c = self.fingerprint(Xc, yc)
        H = self.row_vectors(torch.cat([Xc, Xq], 0), c)
        return self.head(H[:len(Xc)], yc, H[len(Xc):])


def standardize(Xc, Xq, yc):
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    return (Xc - mu) / sd, (Xq - mu) / sd, (yc - yc.mean()) / (yc.std() + 1e-6), yc.mean(), yc.std() + 1e-6


def meta_train(model, sample_task, steps: int = 4000, lr: float = 2e-3, n_ctx: int = 128,
               seed: int = 0, progress: bool = False):
    """Amortized side of the seam: train Theta so the closed-form head works from context alone.

    sample_task(rng) returns either a Task or a tuple (X, y, n_classes). The task type (regression
    or classification) is read from each sample, so a single call can mix priors of either kind.
    """
    device = _model_device(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(seed); model.train()
    for step in range(steps):
        X, y, nc, task = _unpack(sample_task(rng))
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        if len(X) < 2:                               # need at least one context and one query row
            continue
        n = min(n_ctx, len(X) - 1)                   # context size for this task; query is the rest
        perm = torch.randperm(len(X), device=device); ctx, qry = perm[:n], perm[n:]
        if task == "regression":
            y = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
            Xc, Xq, yc, _, _ = standardize(X[ctx], X[qry], y[ctx])
            yq = (y[qry] - y[ctx].mean()) / (y[ctx].std() + 1e-6)
            mean, _ = model(Xc, yc, Xq); loss = ((mean - yq) ** 2).mean()
        else:
            y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
            mu, sd = X[ctx].mean(0), X[ctx].std(0) + 1e-6
            Xc, Xq = (X[ctx] - mu) / sd, (X[qry] - mu) / sd
            c = model.fingerprint(Xc, y[ctx].float())
            H = model.row_vectors(torch.cat([Xc, Xq], 0), c)
            p = model.clf_proba(H[:n], y[ctx], H[n:], nc); loss = F.nll_loss(p.log(), y[qry])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if progress and (step + 1) % max(1, steps // 10) == 0:
            print(f"  step {step + 1}/{steps}  loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, Xc, yc, Xq, task: str = "regression", n_classes: int = 1):
    """One closed-form pass on a new table -- no gradient step (the seam).

    Regression returns (mean, variance); classification returns class probabilities (n_query, n_classes).
    """
    device = _model_device(model); model.eval()
    Xc = torch.as_tensor(np.asarray(Xc), dtype=torch.float32, device=device)
    Xq = torch.as_tensor(np.asarray(Xq), dtype=torch.float32, device=device)
    if task == "regression":
        yc = torch.as_tensor(np.asarray(yc), dtype=torch.float32, device=device)
        Xc_s, Xq_s, yc_s, ymu, ysd = standardize(Xc, Xq, yc)
        mean, var = model(Xc_s, yc_s, Xq_s)
        return (mean * ysd + ymu).cpu().numpy(), (var * ysd ** 2).cpu().numpy()
    yc = torch.as_tensor(np.asarray(yc), dtype=torch.long, device=device)
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6; Xc_s, Xq_s = (Xc - mu) / sd, (Xq - mu) / sd
    c = model.fingerprint(Xc_s, yc.float())
    return model.clf_proba(model.row_vectors(Xc_s, c), yc, model.row_vectors(Xq_s, c), n_classes).cpu().numpy()


def conformal_interval(model, Xc, yc, Xq, alpha: float = 0.1, seed: int = 0):
    """Block 6: split-conformal radius for a (1 - alpha) interval (regression).

    Returns (mean_query, radius); the interval is mean_query +/- radius with finite-sample coverage.
    The query mean comes from the model fit on the proper-training split (not the full context), so
    that the calibration residuals and the test prediction use the same model -- this is what the
    split-conformal guarantee requires.
    """
    Xc = np.asarray(Xc); yc = np.asarray(yc)
    if len(Xc) < 4:
        raise ValueError(f"conformal_interval needs at least 4 context rows; got {len(Xc)}")
    rng = np.random.default_rng(seed); idx = rng.permutation(len(Xc))
    cut = min(max(len(idx) * 3 // 4, 1), len(idx) - 1)        # both splits non-empty
    tr, cal = idx[:cut], idx[cut:]
    res = np.abs(yc[cal] - predict(model, Xc[tr], yc[tr], Xc[cal])[0])
    q = min(np.ceil((len(res) + 1) * (1 - alpha)) / len(res), 1.0)
    return predict(model, Xc[tr], yc[tr], Xq)[0], float(np.quantile(res, q, method="higher"))
