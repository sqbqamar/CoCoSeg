"""Independent check of the certified ranges in results/conformal/<name>/certified.npz.

It shares no code with certify.py: the score is evaluated through the methods of the CoCoNet model itself,
the maxima are found by a general solver (SciPy's SLSQP), and membership of the region is decided, as in
calibration, by the single-precision score. On a random sample of pairs of unit and threshold it reports
  convexity  the smallest eigenvalue of the Hessian of S_M - eps |r|^2 at the optima and at interior
             points; the certificate needs it to be nonnegative
  optimum    the solver's maximum and minimum of every coordinate, and of the ratio where there is one,
             over the double-precision region; it must not pass the certified end (that would be a
             counterexample), and the margin shows how tight the end is
  rounding   the farthest point of the single-precision region {S32 <= tau} on rays in a narrow cone
             around each optimum; it too must lie within the certified end. Also the largest difference
             between the single- and the double-precision score there, relative to max(tau, 1)
and over all units and all thresholds of all splits
  units      every held-out unit whose stored single-precision score is at most the threshold lies
             within its certified ranges.
Added before submission, 2026-12-22.

    python -m cocoseg.verify_cert camus [--pairs 60]
writes results/conformal/<name>/verify_cert.json
"""
import argparse
import copy
import json
import time

import numpy as np
import torch
from scipy.optimize import minimize

from .run_conformal import DEV, OUT

F64 = torch.float64


def load(name):
    from . import regions as G
    out = OUT / name
    m, r, j, z = (np.load(out / f) for f in ("measures.npz", "region_icnn.npz", "joint.npz", "certified.npz"))
    model = G.build_icnn(m["ZD"].shape[1], m["scale"].size)
    model.load_state_dict(torch.load(out / "icnn.pt", weights_only=True))
    return out, m, r, j, z, model.eval()


class Row:
    """S_M(x_i, .) of one unit in double precision on the CPU, through the model's own methods."""

    def __init__(self, m64, x):
        G0, t, h = m64._tangent(torch.as_tensor(np.asarray(x)[None], dtype=F64))
        self.m, self.h, self.G0, self.t, self.eps = m64, h.detach(), G0.detach(), t.detach(), m64.epsilon

    def __call__(self, r):                                    # (B, d) -> (B,)
        B = len(r)
        return self.m._score_core(r, self.h.expand(B, -1), self.G0.expand(B, -1), self.t.expand(B, -1))[:, 0]

    def fg(self, r):
        key = np.asarray(r, float).tobytes()
        if getattr(self, "_key", None) != key:                # the solver asks for value and gradient separately
            t = torch.as_tensor(np.asarray(r, float)[None], dtype=F64).requires_grad_(True)
            with torch.enable_grad():
                s = self(t)[0]
                (g,) = torch.autograd.grad(s, t)
            self._key, self._val = key, (float(s), g[0].numpy())
        return self._val

    def ray(self, U, tau, steps=60):
        """Largest radius along each unit row of U with S <= tau (S >= eps |r|^2 bounds the search)."""
        U = torch.as_tensor(U, dtype=F64)
        lo = torch.zeros(len(U), dtype=F64)
        hi = torch.full((len(U),), (tau / self.eps) ** 0.5 * (1 + 1e-9) + 1e-12, dtype=F64)
        with torch.no_grad():
            for _ in range(steps):
                mid = (lo + hi) / 2
                ok = self(mid[:, None] * U) <= tau
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        return lo.numpy()

    def hess_G(self, r):
        """Hessian of S - eps |r|^2 = Hessian of G at r."""
        f = lambda v: self(v[None])[0] - self.eps * (v ** 2).sum()
        return torch.autograd.functional.hessian(f, torch.as_tensor(r, dtype=F64)).numpy()


def maximise(row, tau, obj, x0):
    """A feasible point near the maximiser of obj over {S <= tau}: SLSQP from x0, then onto the region
    along the ray from 0. obj(r) -> (value, gradient)."""
    cons = {"type": "ineq", "fun": lambda r: tau - row.fg(r)[0], "jac": lambda r: -row.fg(r)[1]}
    res = minimize(lambda r: tuple(-v for v in obj(r)), x0, jac=True, method="SLSQP", constraints=[cons],
                   options=dict(maxiter=400, ftol=1e-15))
    x = res.x if np.all(np.isfinite(res.x)) else x0
    n = np.linalg.norm(x)
    if n == 0:
        return x
    u = x / n
    return u * min(row.ray(u[None], tau)[0], n) if row.fg(x)[0] > tau else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--cone", type=int, default=48)
    a = ap.parse_args()
    t0 = time.time()
    out, m, r, j, z, model = load(a.name)
    d = m["scale"].size
    C, sc, HT, sH = m["cH"], m["scale"], m["H_T"], r["sH"]
    assert np.all(sc > 0)
    ratio = "rhi_joint" in z.files
    tags = [t for t in ("joint", "alone", "tuned") if f"lev_{t}" in z.files]
    res = {"name": a.name, "slack": float(z["slack"]), "pairs": a.pairs}

    # the stored single-precision scores are reproduced by the model as used in calibration
    m32 = copy.deepcopy(model).to(DEV).float()
    Z32 = torch.as_tensor(m["ZH"], dtype=torch.float32, device=DEV)
    with torch.no_grad():
        s32 = m32.score(Z32, torch.as_tensor((HT - C) / sc, dtype=torch.float32, device=DEV)).double().cpu().numpy()[:, 0]
    res["stored_score_reproduced"] = float(np.max(np.abs(s32 - sH)))

    # units: every unit in the single-precision region lies within its certified ranges
    out_u, n_u, out_r = 0, 0, 0
    for tag in tags:
        lev = z[f"lev_{tag}"]
        inside = sH[:, None] <= lev[None]
        lo, hi = z[f"lo_{tag}"], z[f"hi_{tag}"]
        bad = inside[..., None] & ((HT[:, None] < lo) | (HT[:, None] > hi))
        out_u += int(bad.any(-1).sum())
        n_u += int(inside.sum())
        if ratio:
            rho = (HT[:, 1] / HT[:, 0])[:, None]
            out_r += int((inside & ((rho < z[f"rlo_{tag}"]) | (rho > z[f"rhi_{tag}"]))).sum())
    res.update(units_in_region=n_u, units_outside_ranges=out_u, units_outside_ratio=out_r)

    # rounding on the boundaries of all units' regions, at the smallest and the largest threshold
    g64 = copy.deepcopy(model).to(DEV).double()
    levs = np.concatenate([z[f"lev_{t}"] for t in tags])
    U = torch.as_tensor(np.random.default_rng(3).standard_normal((32, d)), dtype=F64, device=DEV)
    U = U / U.norm(dim=1, keepdim=True)
    n = len(sH)
    worst = 0.0
    for tv in (levs.min(), levs.max()):
        Zr = torch.as_tensor(np.repeat(m["ZH"], len(U), 0), dtype=F64, device=DEV)
        Ur = U.repeat(n, 1)
        lo = torch.zeros(len(Ur), dtype=F64, device=DEV)
        hi = torch.full_like(lo, (tv / model.epsilon) ** 0.5 * (1 + 1e-9) + 1e-12)
        with torch.no_grad():
            for _ in range(56):
                mid = (lo + hi) / 2
                ok = g64.score(Zr, mid[:, None] * Ur)[:, 0] <= tv
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
            pts = lo[:, None] * Ur
            e = (m32.score(Zr.float(), pts.float()).double() - g64.score(Zr, pts.float().double())).abs()[:, 0]
        worst = max(worst, float(e.max()) / max(tv, 1.0))
    res["rounding_all_units_rel_max"] = worst
    del g64
    torch.cuda.empty_cache()

    # sampled pairs
    rng = np.random.default_rng(7)
    m64 = copy.deepcopy(model).cpu().double()
    U0 = rng.standard_normal((512, d))
    U0 /= np.linalg.norm(U0, axis=1, keepdims=True)
    probs = []                                                # (unit, tau, objective, certified end, point)
    eig = []
    for _ in range(a.pairs):
        tag = tags[rng.integers(len(tags))]
        i, k = int(rng.integers(len(sH))), int(rng.integers(len(z[f"lev_{tag}"])))
        tau = float(z[f"lev_{tag}"][k])
        row = Row(m64, m["ZH"][i])
        first = len(probs)
        P = U0 * row.ray(U0, tau)[:, None]                    # boundary points, starting points
        for kk in range(d):
            for sg, key in ((1.0, "hi"), (-1.0, "lo")):
                cert = sg * (float(z[f"{key}_{tag}"][i, k, kk]) - C[i, kk]) / sc[kk]   # bound on sg * r_k
                obj = lambda v, kk=kk, sg=sg: (sg * v[kk], sg * np.eye(d)[kk])
                x = maximise(row, tau, obj, P[np.argmax(sg * P[:, kk])])
                probs.append((i, tau, ("c", kk, sg), cert, x, obj(x)[0]))
        if ratio and np.isfinite(z[f"rhi_{tag}"][i, k]) and np.isfinite(z[f"rlo_{tag}"][i, k]):
            T = C[i] + sc * P
            for sg, key in ((1.0, "rhi"), (-1.0, "rlo")):
                def obj(v, sg=sg):
                    T0, T1 = C[i, 0] + sc[0] * v[0], C[i, 1] + sc[1] * v[1]
                    g = np.zeros(d)
                    g[0], g[1] = -T1 * sc[0] / T0 ** 2, sc[1] / T0
                    return sg * T1 / T0, sg * g
                cert = sg * float(z[f"{key}_{tag}"][i, k])
                x = maximise(row, tau, obj, P[np.argmax(sg * T[:, 1] / T[:, 0])])
                probs.append((i, tau, ("r", 0, sg), cert, x, obj(x)[0]))
        for x in [p[4] for p in probs[first:]] + [P[q] * rng.uniform(0, 1) for q in rng.integers(512, size=2)]:
            eig.append(float(np.linalg.eigvalsh(row.hess_G(x)).min()))
    margin = np.array([p[3] - p[5] for p in probs])           # certified end minus the solver's optimum
    res.update(problems=len(probs), convexity_min_eigenvalue=min(eig),
               optimum_margin_min=float(margin.min()), optimum_margin_max=float(margin.max()))

    # rounding: farthest points of the single-precision region on rays around each optimum
    K = a.cone
    u = np.array([p[4] / max(np.linalg.norm(p[4]), 1e-300) for p in probs])
    D = u[:, None] + np.logspace(-6, -1.5, K)[None, :, None] * rng.standard_normal((len(probs), K, d))
    D[:, 0] = u
    D /= np.linalg.norm(D, axis=2, keepdims=True)
    idx = np.repeat([p[0] for p in probs], K)
    tau = np.repeat([p[1] for p in probs], K)
    Dt = torch.as_tensor(D.reshape(-1, d), dtype=F64, device=DEV)
    Zi = Z32[torch.as_tensor(idx, device=DEV)]
    taut = torch.as_tensor(tau, dtype=F64, device=DEV)

    def ok32(rad):                                            # -> feasibility and the points tested
        pts = (rad[:, None] * Dt).float()
        with torch.no_grad():
            return m32.score(Zi, pts).double()[:, 0] <= taut, pts.double()
    lo = torch.zeros(len(Dt), dtype=F64, device=DEV)
    hi = torch.sqrt(taut / model.epsilon) * 1.01 + 1e-9
    for _ in range(60):
        mid = (lo + hi) / 2
        ok, _ = ok32(mid)
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    best = lo.clone()
    for s in range(1, 129):                                   # rounding can leave feasible points beyond the first crossing
        rad = lo * (1 + s * 4e-6)
        ok, _ = ok32(rad)
        best = torch.where(ok, rad, best)
    ok, pts = ok32(best)
    assert bool(ok.all())
    pts = pts.cpu().numpy()
    exc = np.empty(len(pts))
    for q, pr in enumerate(np.repeat(np.arange(len(probs)), K)):
        i, _, (kind, kk, sg), cert, _, _ = probs[pr]
        v = pts[q]
        val = sg * v[kk] if kind == "c" else sg * (C[i, 1] + sc[1] * v[1]) / (C[i, 0] + sc[0] * v[0])
        exc[q] = val - cert
    with torch.no_grad():
        s64 = m64.score(torch.as_tensor(m["ZH"][idx], dtype=F64), torch.as_tensor(pts, dtype=F64)).numpy()[:, 0]
        p32 = torch.as_tensor(pts, dtype=torch.float32, device=DEV)
        s32p = m32.score(Zi, p32).double().cpu().numpy()[:, 0]
    res.update(rounding_points=len(pts), single_region_excess_max=float(exc.max()),
               rounding_rel_max=float(np.max(np.abs(s32p - s64) / np.maximum(tau, 1.0))),
               tau_min=float(min(z[f"lev_{t}"].min() for t in tags)), tau_max=float(max(z[f"lev_{t}"].max() for t in tags)),
               seconds=round(time.time() - t0, 1))
    res["pass"] = bool(res["units_outside_ranges"] == 0 and res["units_outside_ratio"] == 0
                       and res["convexity_min_eigenvalue"] >= -1e-9 and res["optimum_margin_min"] >= -1e-10
                       and res["single_region_excess_max"] <= 0
                       and max(res["rounding_all_units_rel_max"], res["rounding_rel_max"]) < res["slack"])
    for k, v in res.items():
        print(f"  {k}: {v:.3e}" if isinstance(v, float) else f"  {k}: {v}", flush=True)
    (out / "verify_cert.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
