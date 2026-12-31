"""Certified ranges of every measurement and of the clinical index over the calibrated region.

The region is R = {r : S_M(x, r) <= tau} in standardised residuals; the measurements are T = c + s * r.
S_M minus eps |r|^2 is convex (eq. (6) of the paper), so for a linear function a.r, every lambda > 0 and
every point r0, weak duality gives

    max_{r in R} a.r  <=  lambda tau + a.r0 - lambda S(r0) + |a - lambda grad S(r0)|^2 / (4 lambda eps),

because a.r - lambda S(r) is (2 lambda eps)-strongly concave. Newton's method on the optimality conditions
supplies lambda and r0, but the bound holds for any values, so an inexact solve can only widen it. A ratio
rho = T1 / T0 with T0 > 0 on R satisfies rho < c on all of R exactly when max (T1 - c T0) < 0, and rho > c
exactly when max (c T0 - T1) < 0: Dinkelbach's iteration locates the two ends and the bound certifies them.
Feasible points at tau, found by bisection along rays from the prediction, give the inner ends, so the
exact range lies between the inner and the certified one. Where the certificate fails, interval arithmetic
on the certified ranges of T0 and T1 is used, and where T0 > 0 is not certified, the ratio is left unbounded
(the index then covers [0, 1]).

Rounding. Coverage was decided by the single-precision score; the bound uses the double-precision one. On
the boundaries of the regions the two differ by at most 1.1e-5 * max(tau, 1) (all data sets, see
verify_cert.py), so the bound is computed for the threshold tau + SLACK * max(tau, 1) with SLACK = 1e-4,
and the certified range then also contains the single-precision region. A first version used a relative
1e-6, which is too small; verify_cert.py found single-precision points up to 3e-5 beyond its ends.

Every threshold used by one of the 200 calibration splits is computed exactly, nothing is interpolated:
  joint     kappa * t, t the joint threshold of each split
  alone     the measurement threshold at alpha / 2 (two separate calibrations)
  tuned     the measurement threshold at alpha - alpha_B, alpha_B from budget.json
Added after the main results, 2026-12-22, at a reviewer's request. Replaces the directional search of
regions.extremes for every range in the tables (that search returns inner ends only).

    python -m cocoseg.certify camus
writes results/conformal/<name>/certified.npz
"""
import argparse
import json
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import splits, threshold
from .run_conformal import DEV, OUT

DT = torch.float64
SLACK = 1e-4


class Score:
    """S_M(x_i, r) of fixed units in double precision, with gradient and Hessian in r."""

    def __init__(self, model, Z):
        m = model.to(DEV).to(DT).eval()
        self.eps, self.d, nh = m.epsilon, m.residual_dim, len(m.hidden_dims)
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(Z), dtype=DT, device=DEV)
            h = m.encode(x)
            self.A = [m.a_nets[k](h).view(len(x), m.hidden_dims[k], self.d) for k in range(nh)]
            self.shift = [m.b[k] + m.V[k](h) for k in range(nh)]
            self.W = [F.softplus(w) for w in m.W_raw]
            self.w = F.softplus(m.w_raw)
        r0 = torch.zeros(len(x), 1, self.d, dtype=DT, device=DEV, requires_grad=True)
        G0 = self.body(r0, slice(None))[:, 0]
        (g0,) = torch.autograd.grad(G0.sum(), r0)
        self.G0, self.g0 = G0.detach(), g0[:, 0].detach()

    def body(self, r, idx):                                   # r (B, K, d) -> (B, K); the order of _body
        z = None
        for k in range(len(self.A)):
            p = torch.einsum("bhd,bkd->bkh", self.A[k][idx], r) + self.shift[k][idx][:, None]
            z = F.softplus(p if k == 0 else z @ self.W[k - 1].T + p)
        return z @ self.w

    def S(self, r, idx):                                      # r (B, K, d) -> (B, K)
        return (self.body(r, idx) - self.G0[idx][:, None] - (r * self.g0[idx][:, None]).sum(-1)
                + self.eps * (r ** 2).sum(-1))

    def grad(self, r, idx, hess=False):                       # r (B, d)
        r = r.detach().requires_grad_(True)
        with torch.enable_grad():
            s = self.S(r[:, None], idx)[:, 0]
            (g,) = torch.autograd.grad(s.sum(), r, create_graph=hess)
            H = torch.stack([torch.autograd.grad(g[:, k].sum(), r, retain_graph=True)[0] for k in range(self.d)], 1) \
                if hess else None
        return s.detach(), g.detach(), (H.detach() if hess else None)


def cool(limit=93, resume=88, most=300):
    """The laptop GPU idles near 88 C and throttles itself when hot; above `limit` wait until it is back at
    `resume`, for at most `most` seconds."""
    def temp():
        try:
            return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                      capture_output=True, text=True, timeout=10).stdout.strip())
        except Exception:
            return 0
    t0 = time.time()
    if temp() >= limit:
        while temp() > resume and time.time() - t0 < most:
            time.sleep(15)


def to_boundary(S, idx, U, tau, steps=56):
    """Feasible points rho * u (S <= tau) on the rays u (R, K, d), rho within 2^-steps of the boundary."""
    lo = torch.zeros(U.shape[:2] + (1,), dtype=DT, device=DEV)
    hi = (torch.sqrt(tau / S.eps) * (1 + 1e-9) + 1e-12)[:, None, None].expand_as(lo).clone()   # S > tau there
    with torch.no_grad():
        for _ in range(steps):
            mid = (lo + hi) / 2
            ok = (S.S(mid * U, idx) <= tau[:, None])[..., None]
            lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    return lo * U


def project(S, idx, r, tau):
    """Feasible point on the ray through r."""
    n = r.norm(dim=1, keepdim=True).clamp_min(1e-300)
    return to_boundary(S, idx, (r / n)[:, None], tau)[:, 0]


def linmax(S, idx, tau, a, r0, lam0=None, iters=30):
    """max a.r over {S <= tau}, row by row: (certified upper bound, feasible lower bound, feasible point,
    final lambda). r0 must be feasible."""
    d, eps = S.d, S.eps
    r = r0.clone()
    s, g, H = S.grad(r, idx, hess=True)
    lam = lam0.clone() if lam0 is not None else ((a * g).sum(1) / (g * g).sum(1).clamp_min(1e-300)).clamp_min(1e-12)
    na2 = (a * a).sum(1).clamp_min(1e-300)

    def res(rows, s_, g_, l_):
        return torch.sqrt(((a[rows] - l_[:, None] * g_) ** 2).sum(1) / na2[rows] + ((s_ - tau[rows]) / tau[rows]) ** 2)
    allr = torch.arange(len(a), device=DEV)
    cur = res(allr, s, g, lam)
    for _ in range(iters):
        act = torch.nonzero(cur > 1e-12)[:, 0]
        if len(act) == 0:
            break
        Hm = H[act]
        M = torch.zeros(len(act), d + 1, d + 1, dtype=DT, device=DEV)
        M[:, :d, :d], M[:, :d, d], M[:, d, :d] = lam[act, None, None] * Hm, g[act], g[act]
        rhs = torch.cat([a[act] - lam[act, None] * g[act], (tau[act] - s[act])[:, None]], 1)
        sol = torch.linalg.lstsq(M, rhs[..., None]).solution[..., 0]
        dr, dl = sol[:, :d], sol[:, d]
        todo, step, moved = act, 1.0, torch.zeros(len(a), dtype=torch.bool, device=DEV)
        pos = torch.arange(len(act), device=DEV)
        for _ in range(7):                                    # backtracking on the rows that did not improve
            rn = r[todo] + step * dr[pos]
            ln = (lam[todo] + step * dl[pos]).clamp_min(1e-12)
            sn, gn, _ = S.grad(rn, idx[todo])
            cn = res(todo, sn, gn, ln)
            ok = torch.isfinite(cn) & (cn < cur[todo])
            k = todo[ok]
            r[k], lam[k], s[k], g[k], cur[k] = rn[ok], ln[ok], sn[ok], gn[ok], cn[ok]
            moved[k] = True
            todo, pos, step = todo[~ok], pos[~ok], step / 2
            if len(todo) == 0:
                break
        if not bool(moved.any()):
            break
        mv = torch.nonzero(moved)[:, 0]
        _, _, Hn = S.grad(r[mv], idx[mv], hess=True)
        H[mv] = Hn
    s, g, _ = S.grad(r, idx)
    upper = lam * tau + (a * r).sum(1) - lam * s + ((a - lam[:, None] * g) ** 2).sum(1) / (4 * lam * eps)
    rf = project(S, idx, r, tau)
    better = (a * rf).sum(1) >= (a * r0).sum(1)
    rf = torch.where(better[:, None], rf, r0)
    return upper, (a * rf).sum(1), rf, lam


def ascend(S, idx, tau, a, p, iters=80):
    """Feasible ascent of a.r on the boundary {S = tau}: Newton steps of the optimality conditions (or the
    tangential part of a where they point the wrong way), limited by a trust radius and mapped back onto the
    boundary along the ray from 0, accepted only if a.r grows. For a convex region every local maximum on
    the boundary is the global one, so this converges where plain Newton, started on a flat part of the
    boundary far from a sharply curved optimum, overshoots."""
    R, d = a.shape
    p = p.clone()
    f = (a * p).sum(1)
    D = p.norm(dim=1).clamp_min(1e-3) / 4
    done = torch.zeros(R, dtype=torch.bool, device=DEV)
    na = a.norm(dim=1)
    for _ in range(iters):
        act = torch.nonzero(~done)[:, 0]
        if len(act) == 0:
            break
        s, g, H = S.grad(p[act], idx[act], hess=True)
        aa, gn = a[act], g.norm(dim=1).clamp_min(1e-300)
        cos = (aa * g).sum(1) / (na[act] * gn)
        conv = cos > 1 - 1e-13                                # normal parallel to a: optimum
        done[act[conv]] = True
        keep = ~conv
        act, s, g, H, aa, gn = act[keep], s[keep], g[keep], H[keep], aa[keep], gn[keep]
        if len(act) == 0:
            break
        lam = ((aa * g).sum(1) / (gn * gn)).clamp_min(1e-12)
        M = torch.zeros(len(act), d + 1, d + 1, dtype=DT, device=DEV)
        M[:, :d, :d], M[:, :d, d], M[:, d, :d] = lam[:, None, None] * H, g, g
        rhs = torch.cat([aa - lam[:, None] * g, (tau[act] - s)[:, None]], 1)
        dr = torch.linalg.lstsq(M, rhs[..., None]).solution[..., 0][:, :d]
        at = aa - ((aa * g).sum(1) / (gn * gn))[:, None] * g  # tangential part of a
        wrong = ((aa * g).sum(1) <= 0) | ~torch.isfinite(dr).all(1) | ((dr * at).sum(1) <= 0)
        dr = torch.where(wrong[:, None], at / at.norm(dim=1, keepdim=True).clamp_min(1e-300) * D[act, None], dr)
        dr = dr * (D[act] / dr.norm(dim=1).clamp_min(1e-300)).clamp(max=1.0)[:, None]
        todo, pos = act, torch.arange(len(act), device=DEV)
        for _ in range(12):                                   # shrink the step on the rows that did not gain
            pn = project(S, idx[todo], p[todo] + dr[pos], tau[todo])
            fn = (a[todo] * pn).sum(1)
            ok = fn > f[todo]
            k = todo[ok]
            p[k], f[k] = pn[ok], fn[ok]
            D[k] = (2 * dr[pos[ok]].norm(dim=1)).clamp(max=p[k].norm(dim=1).clamp_min(1e-3))
            todo, pos = todo[~ok], pos[~ok]
            if len(todo) == 0:
                break
            dr[pos] = dr[pos] / 4
            D[todo] = dr[pos].norm(dim=1)
        done[todo] = True                                     # no gain at 4^-12 of the step: at precision
    return p


def closed_bound(S, idx, tau, a, r):
    """The bound of linmax at the point r with the best lambda, in closed form:
    lambda* = sqrt(|a|^2 / (|g|^2 + 4 eps (tau - S(r))))."""
    s, g, _ = S.grad(r, idx)
    eps = S.eps
    lam = torch.sqrt((a * a).sum(1) / ((g * g).sum(1) + 4 * eps * (tau - s)).clamp_min(1e-300))
    return lam * tau + (a * r).sum(1) - lam * s + ((a - lam[:, None] * g) ** 2).sum(1) / (4 * lam * eps)


def solve(S, idx, tau, tc, a, r0, lam0=None):
    """max a.r over {S <= tau}: (certified upper bound at tc, feasible lower bound at tau, feasible point,
    lambda). Newton first; where its bound is not tight, feasible ascent and Newton again from there. The
    smallest of the valid bounds is kept, with the ball |r| <= sqrt(tc / eps) as the last resort."""
    up, low, rf, lam = linmax(S, idx, tc, a, r0, lam0)
    bad = torch.nonzero((up - low) > 1e-7 * low.abs().clamp_min(1.0))[:, 0]
    if len(bad):
        pa = ascend(S, idx[bad], tau[bad], a[bad], rf[bad])
        u2, l2, r2, lam2 = linmax(S, idx[bad], tc[bad], a[bad], pa)
        u3 = closed_bound(S, idx[bad], tc[bad], a[bad], pa)
        u4 = torch.sqrt(tc[bad] / S.eps) * a[bad].norm(dim=1)
        l3 = (a[bad] * pa).sum(1)
        up[bad] = torch.minimum(torch.minimum(up[bad], u2), torch.minimum(u3, u4))
        better = torch.maximum(l2, l3) > low[bad]
        nl = torch.where(l2 >= l3, l2, l3)
        npnt = torch.where((l2 >= l3)[:, None], r2, pa)
        low[bad] = torch.where(better, nl, low[bad])
        rf[bad] = torch.where(better[:, None], npnt, rf[bad])
        lam[bad] = lam2
    return up, low, rf, lam


def ranges(S, idx, tau, C, sc, ratio, n_dir=96, seed=0, chunk=2000):
    """Certified and inner ranges of every coordinate T_k and, if ratio, of T1 / T0, for rows (unit idx,
    threshold tau). C (R, d) centres of the rows, sc (d,) scales."""
    from coconet.models.icnn import sobol_directions
    d, R = S.d, len(idx)
    tc = tau + SLACK * tau.clamp_min(1.0)                     # certify the slightly larger region (rounding)
    U = sobol_directions(d, n_dir, seed, DT, DEV)
    U = torch.cat([U, torch.eye(d, dtype=DT, device=DEV), -torch.eye(d, dtype=DT, device=DEV)])
    P = torch.cat([to_boundary(S, idx[i:i + chunk], U.expand(len(idx[i:i + chunk]), -1, -1), tau[i:i + chunk])
                   for i in range(0, R, chunk)])               # (R, K, d), feasible at tau
    out = {k: torch.empty(R, d, dtype=DT, device=DEV) for k in ("lo", "hi", "lo_in", "hi_in")}
    gap = 0.0                                                 # tightness of the bound at tc
    rows = torch.arange(R, device=DEV)
    for k in range(d):
        for sign, key in ((1.0, "hi"), (-1.0, "lo")):
            a = torch.zeros(R, d, dtype=DT, device=DEV)
            a[:, k] = sign
            r0 = P[rows, (sign * P[..., k]).argmax(1)]
            up, low, rf, _ = solve(S, idx, tau, tc, a, r0)
            inner = torch.maximum((a * project(S, idx, rf, tau)).sum(1), (a * r0).sum(1))   # feasible at tau
            out[key][:, k], out[key + "_in"][:, k] = sign * up, sign * inner
            gap = max(gap, float((up - low).max()))
    for k in ("lo", "hi", "lo_in", "hi_in"):                  # to measurement units
        out[k] = C + sc * out[k]
    out["lo"], out["hi"] = torch.minimum(out["lo"], out["lo_in"]), torch.maximum(out["hi"], out["hi_in"])
    res = {k: v.cpu().numpy() for k, v in out.items()}
    res["gap"] = gap
    if not ratio:
        return res
    T = C[:, None] + sc * P
    pos = out["lo"][:, 0] > 0
    rho = T[..., 1] / T[..., 0].clamp_min(1e-300)
    for side, sg in (("hi", 1.0), ("lo", -1.0)):
        j = (sg * torch.where(T[..., 0] > 0, rho, torch.full_like(rho, -sg * float("inf")))).argmax(1)
        c, r, lam = rho[rows, j], P[rows, j], None

        def obj(cv, sel):                                     # a, b of sg * (T1 - c T0) on rows sel
            a = torch.zeros(len(sel), d, dtype=DT, device=DEV)
            a[:, 1], a[:, 0] = sg * sc[1], -sg * cv * sc[0]
            return a, sg * (C[sel, 1] - cv * C[sel, 0])
        for _ in range(10):                                   # Dinkelbach
            a, _ = obj(c, rows)
            up, low, rf, lam = solve(S, idx, tau, tc, a, r, lam)
            tf = C + sc * rf
            cn = torch.where(tf[:, 0] > 0, tf[:, 1] / tf[:, 0].clamp_min(1e-300), c)
            cn = torch.maximum(c, cn) if sg > 0 else torch.minimum(c, cn)
            done = float(((cn - c).abs() / c.abs().clamp_min(1.0)).max()) < 1e-13
            c, r = cn, rf
            if done:
                break
        cert = torch.full_like(c, float("nan"))
        for delta in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            sel = torch.nonzero(torch.isnan(cert) & pos)[:, 0]
            if len(sel) == 0:
                break
            cv = c[sel] + sg * delta * c[sel].abs().clamp_min(1.0)
            a, b = obj(cv, sel)
            up, _, _, _ = linmax(S, idx[sel], tc[sel], a, r[sel], lam[sel])
            ok = b + up < 0
            if not bool(ok.all()):                            # the closed-form bound at the maximiser
                nb = torch.nonzero(~ok)[:, 0]
                up[nb] = torch.minimum(up[nb], closed_bound(S, idx[sel[nb]], tc[sel[nb]], a[nb], r[sel[nb]]))
                ok = b + up < 0
            cert[sel[ok]] = cv[ok]
        lo0, hi0, lo1, hi1 = (res[k][:, i] for k, i in (("lo", 0), ("hi", 0), ("lo", 1), ("hi", 1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            q4 = np.stack([lo1 / lo0, lo1 / hi0, hi1 / lo0, hi1 / hi0])
        box = q4.max(0) if sg > 0 else q4.min(0)                # interval arithmetic where the certificate failed
        cert, p = cert.cpu().numpy(), pos.cpu().numpy()
        status = np.where(np.isnan(cert), 1, 0)
        cert = np.where(np.isnan(cert), box, cert)
        res["r" + side] = np.where(p, cert, sg * np.inf)
        rt = C + sc * project(S, idx, r, tau)                 # inner end at tau, not at tc
        ct = torch.where(rt[:, 0] > 0, rt[:, 1] / rt[:, 0].clamp_min(1e-300), c)
        c0 = rho[rows, j]                                     # best boundary point of the rays
        ct = torch.maximum(ct, c0) if sg > 0 else torch.minimum(ct, c0)
        res["r" + side + "_in"] = ct.cpu().numpy()
        res["rstat_" + side] = np.where(p, status, 2)
    res["rstat"] = np.maximum(res.pop("rstat_hi"), res.pop("rstat_lo"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--rows", type=int, default=20000)
    a = ap.parse_args()
    from . import regions as G
    out, nm = OUT / a.name, a.name.split("_")[0]
    m, r, j = np.load(out / "measures.npz"), np.load(out / "region_icnn.npz"), np.load(out / "joint.npz")
    q, n = m["scale"].size, len(j["s"])
    model = G.build_icnn(m["ZD"].shape[1], q)
    model.load_state_dict(torch.load(out / "icnn.pt", weights_only=True))
    S = Score(model, m["ZH"])
    Cu = torch.as_tensor(m["cH"], dtype=DT, device=DEV)
    sc = torch.as_tensor(m["scale"], dtype=DT, device=DEV)
    RH = torch.as_tensor((m["H_T"] - m["cH"]) / m["scale"], dtype=DT, device=DEV)
    with torch.no_grad():
        s64 = S.S(RH[:, None], slice(None))[:, 0].cpu().numpy()
    diff = float(np.max(np.abs(s64 - r["sH"]) / np.maximum(np.abs(r["sH"]), 1)))
    print(f"{a.name}: double-precision score against the stored one: largest relative difference {diff:.2e}", flush=True)
    assert diff < 1e-4
    kappa = float(j["kappa"])
    tags = {"joint": sorted({float(kappa * threshold(j["s"][c], a.alpha)) for c, _ in splits(n, a.splits)}),
            "alone": sorted({float(threshold(r["sH"][c], a.alpha / 2)) for c, _ in splits(n, a.splits)})}
    bud = out / "budget.json"
    if bud.exists():
        ab = json.loads(bud.read_text())["alpha_band"]
        tags["tuned"] = sorted({float(threshold(r["sH"][c], a.alpha - ab)) for c, _ in splits(n, a.splits)})
    levels = np.array(sorted({t for v in tags.values() for t in v}))
    unit, lev = np.repeat(np.arange(n), len(levels)), np.tile(np.arange(len(levels)), n)       # all pairs
    ratio = nm in ("camus", "refuge")
    acc, t0 = {}, time.time()
    for i in range(0, len(unit), a.rows):
        cool()
        u = torch.as_tensor(unit[i:i + a.rows], device=DEV)
        tau = torch.as_tensor(levels[lev[i:i + a.rows]], dtype=DT, device=DEV)
        o = ranges(S, u, tau, Cu[u], sc, ratio)
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
        print(f"  {a.name}: {min(i + a.rows, len(unit))} of {len(unit)} (unit, threshold) pairs, {time.time() - t0:.0f}s", flush=True)
    allv = {k: (max(v) if k == "gap" else np.concatenate(v)) for k, v in acc.items()}
    res = dict(kappa=kappa, slack=SLACK, score_diff=diff, gap=allv.pop("gap"), levels=levels)
    for tag, tl in tags.items():
        cols = np.searchsorted(levels, tl)
        res[f"lev_{tag}"] = np.array(tl)
        for k, v in allv.items():
            res[f"{k}_{tag}"] = v.reshape((n, len(levels)) + v.shape[1:])[:, cols]
        inside = (r["sH"][:, None] <= np.array(tl)[None]) | (s64[:, None] <= np.array(tl)[None])   # either precision
        T = m["H_T"][:, None]
        bad = inside[..., None] & ((T < res[f"lo_{tag}"] - 1e-9) | (T > res[f"hi_{tag}"] + 1e-9))
        msg = f"{a.name} {tag}: {len(tl)} thresholds; units in the region outside a certified range: {int(bad.any(-1).sum())}"
        if ratio:
            rho = m["H_T"][:, 1] / m["H_T"][:, 0]
            badr = inside & ((rho[:, None] < res[f"rlo_{tag}"] - 1e-12) | (rho[:, None] > res[f"rhi_{tag}"] + 1e-12))
            st, w_c = res[f"rstat_{tag}"], res[f"rhi_{tag}"] - res[f"rlo_{tag}"]
            w_in = res[f"rhi_in_{tag}"] - res[f"rlo_in_{tag}"]
            fin = np.isfinite(w_c)
            msg += f"; ratio certified {np.mean(st == 0):.4f}, interval arithmetic {np.mean(st == 1):.4f}, " \
                   f"unbounded {np.mean(st == 2):.4f}, largest widening over the inner range {np.max((w_c - w_in)[fin]):.2e}, " \
                   f"outside {int(badr.sum())}"
        print(msg, flush=True)
    print(f"{a.name}: largest gap between certified and inner end {res['gap']:.2e} (standardised units)", flush=True)
    np.savez(out / "certified.npz", **res)


if __name__ == "__main__":
    main()
