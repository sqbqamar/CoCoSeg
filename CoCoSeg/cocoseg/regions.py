"""Joint prediction regions for the measurement vector.

Every method sees the same inputs z (features of the prediction) and residuals r = (T(Y) - centre) /
scale of part D, returns a score on part H, and a volume as a function of the threshold. The learned
scores and the baselines are the implementations of the CoCoNet repository.
"""
import itertools
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2] / "CoCoNet-code"
sys.path.insert(0, str(REPO))

from baselines.ellipsoid import GlobalEllipsoid, LocalEllipsoid          # noqa: E402
from baselines.empirical_copula import EmpiricalCopula                   # noqa: E402
from baselines.train_mvcs import MvcsConfig, train_mvcs                  # noqa: E402
from coconet.conformal.calibration import conformal_threshold            # noqa: E402
from coconet.data.splits import train_val_split                          # noqa: E402
from coconet.models.icnn import ICNN, sobol_directions                   # noqa: E402
from coconet.models.spline import SplineScore, compute_knots             # noqa: E402
from coconet.training.lambda_search import search_lambdas                # noqa: E402
from coconet.training.train_score import TrainSettings                   # noqa: E402

CFG = yaml.safe_load((REPO / "configs" / "experiment.yaml").read_text())
F32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)


class Zero(torch.nn.Module):
    """Point predictor of the residual regression: the centre is already subtracted, so F = 0."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        return x.new_zeros(len(x), self.d)


class Region:
    """score(z, r) -> (n,), volume(z, tau) -> (n,)."""

    def __init__(self, score, volume, model=None, info=None):
        self.score, self.volume, self.model, self.info = score, volume, model, info or {}


def absolute(Z, R, Zv, Rv, alpha, seed):
    d = R.shape[1]
    return Region(lambda z, r: np.abs(r).max(1), lambda z, t: np.full(len(z), (2 * t) ** d))


def global_ellipsoid(Z, R, Zv, Rv, alpha, seed):
    m = GlobalEllipsoid(R.shape[1], CFG["ellipsoid"]["covariance_ridge"]).fit(Z, R)
    return Region(lambda z, r: m.score(z, r), lambda z, t: m.volume(z, t), m)


def local_ellipsoid(Z, R, Zv, Rv, alpha, seed):
    """Neighbourhood and covariance weight tuned on D only, with the rule of the repository."""
    e = CFG["ellipsoid"]
    fit, held = train_val_split(len(Z), 0.2, seed=0)
    a, b = train_val_split(len(held), 0.5, seed=0)
    a, b = held[a], held[b]
    best = None
    for nf, lw in itertools.product(e["neighbor_fraction_grid"], e["local_weight_grid"]):
        m = LocalEllipsoid(R.shape[1], e["covariance_ridge"], lw, nf).fit(Z[fit], R[fit])
        q = conformal_threshold(m.score(Z[a], R[a]), alpha)
        if not np.isfinite(q):
            continue
        cov, lv = float(np.mean(m.score(Z[b], R[b]) <= q)), np.asarray(m.log_volume(Z[b], q), float)
        lv = lv[np.isfinite(lv)]
        size, gap = float(np.logaddexp.reduce(lv) - np.log(len(lv))), abs(cov - 1 + alpha)
        key = (0, size, gap) if cov >= 1 - alpha - 0.02 else (1, gap, size)
        if best is None or key < best[0]:
            best = (key, nf, lw)
    best = best or (None, 0.05, 0.95)       # too few rows to tune: the setting of the original paper
    m = LocalEllipsoid(R.shape[1], e["covariance_ridge"], best[2], best[1]).fit(Z, R)
    return Region(lambda z, r: m.score(z, r), lambda z, t: m.volume(z, t), m, dict(fraction=best[1], weight=best[2]))


def mvcs(Z, R, Zv, Rv, alpha, seed):
    """Authors' grid, with the epoch budget reduced to 1500 (early stopping is unchanged in kind)."""
    m, g, best = CFG["mvcs"], CFG["mvcs"]["grid"], None
    for nl, mlr, bs, plr in itertools.product(g["n_layers"], [1e-4, 1e-3, 4e-3, 1e-2], [100, 1000], g["p_learning_rate"]):
        c = MvcsConfig(output_dim=R.shape[1], alpha=alpha, hidden_dim=256, n_layers=nl, ridge=m["ridge"],
                       p_init=m["p_init"], matrix_learning_rate=mlr, p_learning_rate=plr, batch_size=min(bs, len(Z)),
                       max_epochs=1500, patience=150, grad_clip_norm=m["grad_clip_norm"],
                       nonfinite_batch_tolerance=m["nonfinite_batch_tolerance"], seed=seed, convex=True, p_min=m["p_min"])
        try:
            s, _, obj, _ = train_mvcs(Z, R, Zv, Rv, c)
        except Exception as exc:                                     # a diverged candidate is skipped
            warnings.warn(f"mvcs candidate failed: {exc!r}"[:200])
            continue
        if np.isfinite(obj) and (best is None or obj < best[0]):
            best = (obj, s, dict(layers=nl, lr=mlr, batch=bs, p_lr=plr))
    s = best[1]
    return Region(lambda z, r: s.score(z, r), lambda z, t: s.volume(z, t), s, dict(p=float(np.mean(s.p)), **best[2]))


class CopulaRegion:
    """The copula method calibrates a vector of levels, so it needs the calibration rows themselves."""

    def __init__(self, Z, R, Zv, Rv):
        c = CFG["empirical_copula"]
        self.m = EmpiricalCopula(R.shape[1], c["beta"], c["log_epsilon"], c["normalizer"])
        self.m.fit(Z, R, Zv, Rv)

    def split(self, zc, rc, zt, rt, alpha):
        self.m.calibrate(zc, rc, alpha)
        return np.asarray(self.m.contains(zt, rt)), np.asarray(self.m.volume(zt))


def _learned(build, kind, Z, R, Zv, Rv, alpha, seed, lr, batch, device, gammas, max_epochs, patience):
    s = CFG["score_learning"]
    st = TrainSettings(learning_rate=lr, batch_size=min(batch, len(Z)), max_epochs=max_epochs, patience=patience,
                       grad_clip_norm=s["grad_clip_norm"], coverage_tolerance=s["coverage_tolerance"],
                       checkpoint_every=s["checkpoint_every"], min_selection_epoch=s["min_selection_epoch"],
                       tau=s["tau"], kappa_cov=s["kappa_cov"], seed=seed)
    f = np.float32
    best, cands = search_lambdas(build, Z.astype(f), R.astype(f), Zv.astype(f), Rv.astype(f), alpha, st,
                                 gammas[0], gammas[1], device)
    return best["result"].model.to("cpu").eval(), best


def spline(Z, R, Zv, Rv, alpha, seed, norm="l1", device="cpu"):
    """CoCoNet-Spline; knots and encoder chosen at neutral weights, then the weight grid."""
    d, out = R.shape[1], []
    for k, enc in itertools.product([2, 4, 8], [(64, 32)]):
        kn = [compute_knots(R[:, j], k) for j in range(d)]
        build = lambda kn=kn, enc=enc: SplineScore(Z.shape[1], d, Zero(d), [a[0] for a in kn], [a[1] for a in kn],
                                                   encoder_hidden_dims=list(enc),
                                                   minimum_slope=CFG["spline"]["minimum_slope"], norm=norm,
                                                   **CFG["spline"]["learned_p"])
        _, b = _learned(build, "spline", Z, R, Zv, Rv, alpha, seed, 2e-3, 64, device, ([1.0], [1.0]), 200, 50)
        out.append((abs(b["val_coverage"] - 1 + alpha) > 0.02, b["val_size"], build, k))
    _, _, build, k = min(out, key=lambda o: o[:2])
    m, b = _learned(build, "spline", Z, R, Zv, Rv, alpha, seed, 2e-3, 64, device,
                    (CFG["score_learning"]["gamma_miss"], CFG["score_learning"]["gamma_cov"]), 300, 80)

    @torch.no_grad()
    def vol(z, t):
        return torch.exp(m.log_volume(F32(z), t)).numpy().reshape(-1)

    @torch.no_grad()
    def sc(z, r):
        return m.score(F32(z), F32(r)).numpy().reshape(-1)

    return Region(sc, vol, m, dict(knots=k, gamma=(b["gamma_miss"], b["gamma_cov"])))


def build_icnn(dz, d, enc=(64, 32)):
    c = CFG["icnn"]
    return ICNN(dz, d, point_predictor=Zero(d), encoder_input="xf", encoder_hidden_dims=list(enc),
                hidden_dim=c["hidden_dim"], depth=c["depth"], epsilon=c["strong_convexity"],
                train_area_directions=256, eval_area_directions=1024, train_volume_directions=256,
                eval_volume_directions=2048, whiten_momentum=c["whiten"]["momentum"],
                whiten_shrink=c["whiten"]["shrink"], whiten_warmup_steps=c["whiten"]["warmup_steps"],
                root_finding=c["root_finding"], set_boundary=c["set_boundary"])


def icnn(Z, R, Zv, Rv, alpha, seed, device="cuda", enc=(64, 32), gammas=None, max_epochs=250, patience=50):
    d = R.shape[1]
    g = gammas or (CFG["score_learning"]["gamma_miss"], CFG["score_learning"]["gamma_cov"])
    m, b = _learned(lambda: build_icnn(Z.shape[1], d, enc), "icnn", Z, R, Zv, Rv, alpha, seed, 2e-3, 64, device, g,
                    max_epochs, patience)
    return wrap_icnn(m, device, dict(gamma=(b["gamma_miss"], b["gamma_cov"])))


def wrap_icnn(m, device="cuda", info=None):
    d = m.residual_dim

    @torch.no_grad()
    def vol(z, t, n_dir=1 << 14, chunk=32):
        m.to(device)
        out = []
        for i in range(0, len(z), chunk):
            x = F32(z[i:i + chunk]).to(device)
            out.append(m.area(x, t, 2048) if d == 2 else torch.exp(m.log_volume(x, t, n_dir, 0, update=False)))
        return torch.cat(out).cpu().numpy().reshape(-1).astype(float)

    def sc(z, r):
        m.to(device)
        with torch.no_grad():
            return m.score(F32(z).to(device), F32(r).to(device)).cpu().numpy().reshape(-1).astype(float)

    return Region(sc, vol, m, info)


@torch.no_grad()
def extremes(m, z, tau, fns, device="cuda", n_dir=1024, rounds=5, n_local=96, chunk=24, seed=0):
    """Smallest and largest value of every function in fns over {r : S(z_i, r) <= tau}.

    A linear or quasi-linear function attains its extremes over a compact convex set on the boundary.
    Boundary points are found along Sobol directions, and around the best one of every function a
    cloud of directions is refined with halving width. A function maps residuals (rows, points, d)
    and the row numbers to values (rows, points). Returns two arrays (rows, functions)."""
    m.to(device)
    d, F = m.residual_dim, len(fns)
    base = sobol_directions(d, n_dir, seed, torch.float32, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    LO, HI = np.empty((len(z), F)), np.empty((len(z), F))

    def boundary(x, dirs):                                     # dirs (rows, points, d)
        b, k, _ = dirs.shape
        rho = m._solve_rays(x.repeat_interleave(k, 0), dirs.reshape(-1, d), float(tau))
        return rho.view(b, k, 1) * dirs

    for i in range(0, len(z), chunk):
        x = F32(z[i:i + chunk]).to(device)
        rows, b = torch.arange(i, i + len(x), device=device), len(x)
        pts = boundary(x, base.expand(b, -1, -1))
        v = torch.stack([s * f(pts, rows) for f in fns for s in (1.0, -1.0)], 1)      # (b, 2F, n_dir)
        best, j = v.max(2)
        u, width = base[j], 0.25                                                      # (b, 2F, d)
        for _ in range(rounds):
            c = u[:, :, None] + width * torch.randn(b, 2 * F, n_local, d, device=device, generator=gen)
            c = c / c.norm(dim=-1, keepdim=True)
            q = boundary(x, c.reshape(b, -1, d)).view(b, 2 * F, n_local, d)
            w = torch.stack([s * f(q[:, 2 * k + e], rows) for k, f in enumerate(fns) for e, s in enumerate((1.0, -1.0))], 1)
            top, j = w.max(2)
            better = top > best
            best = torch.where(better, top, best)
            u = torch.where(better[..., None], torch.gather(c, 2, j[..., None, None].expand(-1, -1, 1, d))[:, :, 0], u)
            width *= 0.5
        HI[i:i + b], LO[i:i + b] = best[:, 0::2].cpu().numpy(), -best[:, 1::2].cpu().numpy()
    return LO, HI
