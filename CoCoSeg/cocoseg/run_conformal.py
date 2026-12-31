"""Learn the scores on part D and tabulate everything the evaluation needs on part H.

Stages (each is cached under results/conformal/<name>/):
    bands      cross-fitted field networks; price fields on D (out of fold) and on H (ensemble)
    tables     per band method: unit scores, and outer/inner pixel counts at every candidate threshold
    measures   centres, features, residuals of the measurement vector
    regions    scores and volumes of every joint-region method; ranges of the clinical index
    joint      the joint score max(S_band, S_icnn / kappa) with kappa chosen on D

No threshold is computed here: calibration happens in evaluate.py over random splits of H.

    python -m cocoseg.run_conformal polyp [--alpha 0.1] [--stages bands,tables,...]
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from . import band, measures, units
from .prepare import ROOT

DEV = "cuda"
OUT = ROOT / "results" / "conformal"
FLIP = {"polyp": (True, True), "isic": (True, True), "camus": (False, False), "refuge": (True, False)}
EPOCHS = {"polyp": 40, "isic": 30, "camus": 60, "refuge": 60}
K_FOLDS = 4

# ablation variants of the band score
VARIANTS = {
    "full": {},
    "no_shift": dict(use_shift=False),
    "image_scale": dict(use_scale=False),
    "constant": dict(adaptive=False),
    "symmetric": dict(symmetric=True),
    "proportional": None,           # the fields of "full" with proportional growth also past the threshold 1
}


def build_tensors(part, log):
    """Network inputs, half-resolution distance and masks of a part, in host memory (half / uint8)."""
    X, P, Y = [], [], []
    for i in range(0, len(part.images), 64):
        s = slice(i, i + 64)
        prob = part.prob[s]
        X.append(band.make_inputs(part.images[s], prob, part.spread[s], part.dist[s]))
        P.append(np.stack([[band.boundary_distance(p.astype(np.float32))[::2, ::2] for p in q]
                           for q in prob]).astype(np.float16))
        Y.append(part.masks[s][:, :, ::2, ::2])
    log(f"  tensors for {len(part.images)} images")
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(P)), torch.from_numpy(np.concatenate(Y))


def unit_folds(n, k, seed=0):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


def learn_bands(name, D, H, alpha, out, log, variants):
    XD, PD, YD = build_tensors(D, log)
    XH, _, _ = build_tensors(H, log)
    v = D.views
    rows = lambda u: torch.from_numpy((np.sort(u)[:, None] * v + np.arange(v)).ravel())
    for key in variants:
        if VARIANTS[key] is None:
            continue
        f_d, f_h = out / f"fields_{key}_D.npy", out / f"fields_{key}_H.npy"
        if f_h.exists():
            continue
        t0, nets, oof = time.time(), [], None
        for j, hold in enumerate(unit_folds(D.n, K_FOLDS)):
            r = rows(np.setdiff1d(np.arange(D.n), hold))
            net = band.train_fields(XD[r].to(DEV), PD[r].to(DEV), YD[r].to(DEV), alpha=alpha, views=v,
                                    flips=FLIP[name], epochs=EPOCHS[name], seed=j, log=log if j == 0 else None,
                                    **VARIANTS[key])
            nets.append(net)
            h = rows(hold)
            part = band.fields([net], XD[h])
            if oof is None:
                oof = np.empty((len(XD),) + tuple(part.shape[1:]), np.float16)
            oof[h.numpy()] = part.numpy()
            torch.cuda.empty_cache()
        np.save(f_d, oof)
        np.save(f_h, band.fields(nets, XH).numpy())
        torch.save([n.state_dict() for n in nets], out / f"nets_{key}.pt")
        log(f"  fields '{key}' learned in {time.time() - t0:.0f}s")


# ---- price fields of every band method ---------------------------------------------------------
class Fields:
    """Stored fields of one variant together with the growth law chosen for it."""

    def __init__(self, out, key, part):
        src = "full" if VARIANTS[key] is None else key
        self.f = np.load(out / f"fields_{src}_{part}.npy", mmap_mode="r")
        t = out / f"tail_{key}.txt"
        self.tail = t.read_text().strip() if t.exists() else "const"

    def __getitem__(self, i):
        return self.f[i]


def choose_tail(key, D, out, log, alpha):
    """Growth step past the threshold 1: one unit or a tenth of the object size, whichever gives the
    smaller mean band on D at the level alpha (fields on D are out of fold, so this uses no held-out image)."""
    t, size = out / f"tail_{key}.txt", {}
    if VARIANTS[key] is None:
        t.write_text("none")
        return
    per = geometry(D)[:, 2].clip(1)
    for tail in ("const", "size"):
        t.write_text(tail)
        F = Fields(out, key, "D")
        so, si = side_scores(key, D, F)
        q = np.quantile(np.maximum(so, si), 1 - alpha)
        o, i = counts(key, D, [q], F)
        size[tail] = float(np.mean((o - i)[:, 0] / per))
    t.write_text(min(size, key=size.get))
    log(f"  growth step of '{key}': " + ", ".join(f"{k} {v:.2f}" for k, v in size.items()) + f" -> {t.read_text()}")


def prices(method, part, i, F=None):
    """(a, b) of image i at full resolution as (K, H, W) tensors on the GPU."""
    prob = part.prob[i].astype(np.float32)
    p = torch.from_numpy(prob).to(DEV)
    if method == "threshold":                              # outer {p >= 1 - t}, inner {p > t}
        return 1 - p, p
    phi = torch.from_numpy(np.stack([band.boundary_distance(q) for q in prob])).to(DEV)
    unit = band.SCALE * prob.shape[-1]
    if method == "margin":                                 # dilation / erosion by a fixed distance
        return phi / unit, -phi / unit
    if method == "scaled_margin":                          # margin relative to the object size
        r = (p > 0.5).sum((1, 2), keepdim=True).clamp_min(25).sqrt() / 10
        return phi / r, -phi / r
    if method == "mixed":                                  # Davenport: probability inside, distance outside
        return phi / unit, p
    return band.full_resolution(torch.from_numpy(np.array(F[i])), phi, F.tail)


def side_scores(method, part, F=None):
    """Per unit: smallest thresholds for outer and inner containment (max over views and structures)."""
    so, si = np.full(part.n, -np.inf), np.full(part.n, -np.inf)
    for u in range(part.n):
        for i in part.rows(u):
            a, b = prices(method, part, i, F)
            y = torch.from_numpy(part.masks[i]).to(DEV) > 0
            if y.any():
                so[u] = max(so[u], float(a[y].max()))
            if (~y).any():
                si[u] = max(si[u], float(b[~y].max()))
    return so, si


def counts(method, part, grid, F=None):
    """Outer and inner pixel counts of every unit at every threshold of the grid, (n, G) each, plus
    the symmetric 'band width' numerators; also predicted area, true area and boundary length."""
    g = torch.from_numpy(np.asarray(grid, np.float32)).to(DEV)
    No, Ni = np.zeros((part.n, len(grid)), np.float32), np.zeros((part.n, len(grid)), np.float32)
    for u in range(part.n):
        for i in part.rows(u):
            a, b = prices(method, part, i, F)
            a, b = a.reshape(-1).sort().values, b.reshape(-1).sort().values
            No[u] += torch.searchsorted(a, g, right=True).float().cpu().numpy()             # #{a <= t}
            Ni[u] += (len(b) - torch.searchsorted(b, g, right=True)).float().cpu().numpy()   # #{b > t}
    return No, Ni


def geometry(part):
    """Per unit: predicted area, true area, perimeter of the prediction (pixels, summed over maps)."""
    out = np.zeros((part.n, 3))
    for u in range(part.n):
        for i in part.rows(u):
            for p, y in zip(part.prob[i], part.masks[i]):
                m = (p > 0.5).astype(np.uint8)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                out[u] += m.sum(), y.sum(), sum(cv2.arcLength(c, True) for c in cs)
    return out


BAND_METHODS = ["threshold", "margin", "scaled_margin", "mixed"]


def tabulate(name, D, H, out, log, variants, alpha=0.1):
    np.save(out / "geometry.npy", geometry(H))
    for m in BAND_METHODS + list(variants):
        f = out / f"band_{m}.npz"
        if f.exists():
            continue
        t0 = time.time()
        if m in variants:
            choose_tail(m, D, out, log, alpha)
        FH, FD = (Fields(out, m, q) if m in variants else None for q in "HD")
        so, si = side_scores(m, H, FH)
        do, di = side_scores(m, D, FD)
        grid = np.unique(np.nextafter(np.concatenate([so, si]).astype(np.float32), np.float32(np.inf)))
        No, Ni = counts(m, H, grid, FH)
        np.savez(f, s_out=so, s_in=si, d_out=do, d_in=di, grid=grid, n_out=No, n_in=Ni)
        log(f"  {m}: tabulated in {time.time() - t0:.0f}s")


# ---- measurements ------------------------------------------------------------------------------
LEVELS = np.array([0.5, 0.6, 0.7, 0.75, 0.8, 0.84, 0.87, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99])


def measure_part(name, part, F, taus):
    """Per unit: T(Y), T(prediction), T at four probability levels, T of the band at each tau, and
    summaries of the fields on the predicted boundary."""
    q = len(measures.NAMES[name])
    T, That = np.empty((part.n, q)), np.empty((part.n, q))
    Tp, To, Ti = np.empty((part.n, 4, q)), np.empty((part.n, len(taus), q)), np.empty((part.n, len(taus), q))
    side = []
    for u in range(part.n):
        r, meta = part.rows(u), part.meta[u]
        prob = np.stack([part.prob[i] for i in r]).astype(np.float32)
        T[u] = measures.measure(name, np.stack([part.masks[i] for i in r]) > 0, meta)
        That[u] = measures.measure(name, prob > 0.5, meta)
        for j, lev in enumerate((0.1, 0.3, 0.7, 0.9)):
            Tp[u, j] = measures.measure(name, prob > lev, meta)
        ab = [prices("learned", part, i, F) for i in r]
        A, B = torch.stack([a for a, _ in ab]), torch.stack([b for _, b in ab])
        for j, t in enumerate(taus):
            To[u, j] = measures.measure(name, (A <= t).cpu().numpy(), meta)
            Ti[u, j] = measures.measure(name, (B > t).cpu().numpy(), meta)
        s = []
        for i in r:
            f = np.asarray(F[i]).astype(np.float32)                      # (3, K, h, w)
            for k in range(prob.shape[1]):
                phi = band.boundary_distance(part.prob[i][k].astype(np.float32))[::2, ::2]
                edge = np.abs(phi) <= 3
                s += [f[0, k][edge].mean(), f[1, k][edge].mean(), f[2, k][edge].mean(), f[1, k][edge].max(),
                      part.spread[i][k].astype(np.float32)[edge].mean()]
        side.append(s)
    return dict(T=T, That=That, Tp=Tp, To=To, Ti=Ti, side=np.array(side, np.float32))


def features(M, j1):
    """Inputs of the region scores. j1 indexes the threshold tau = 1."""
    t = M["That"]
    return np.concatenate([t, (M["Tp"] - t[:, None]).reshape(len(t), -1), M["To"][:, j1] - t, M["Ti"][:, j1] - t,
                           M["side"]], 1)


def centre_and_scale(MD, MH, ZD, ZH, log, use_ridge=True):
    """Recentre the plug-in measurement with a ridge regression cross-fitted on D; a coordinate keeps the
    correction only if it lowers the out-of-fold absolute error. Residuals are scaled by their D spread."""
    RD, q = MD["T"] - MD["That"], MD["T"].shape[1]
    cD, cH, gain = np.zeros_like(RD), np.zeros_like(MH["T"]), []
    n = len(RD)
    lim = np.percentile(np.abs(RD), 98, axis=0)
    for j in range(q):
        y = np.clip(RD[:, j], -lim[j], lim[j])
        oof = np.empty(n)
        for hold in unit_folds(n, 5, seed=1):
            tr = np.setdiff1d(np.arange(n), hold)
            oof[hold] = RidgeCV(np.logspace(0, 4, 15)).fit(ZD[tr], y[tr]).predict(ZD[hold])
        before, after = np.abs(RD[:, j]).mean(), np.abs(RD[:, j] - oof).mean()
        gain.append((before, after))
        if use_ridge and after < before:
            cD[:, j] = oof
            cH[:, j] = RidgeCV(np.logspace(0, 4, 15)).fit(ZD, y).predict(ZH)
    scale = (RD - cD).std(0)
    log("  measurement MAE on D before/after recentring: " + ", ".join(f"{a:.3f}/{b:.3f}" for a, b in gain))
    return MD["That"] + cD, MH["That"] + cH, scale


def measurement_stage(name, D, H, out, log):
    b = np.load(out / "band_full.npz")
    sH, sD = np.maximum(b["s_out"], b["s_in"]), np.maximum(b["d_out"], b["d_in"])
    taus = np.unique(np.concatenate([[1.0], np.quantile(sD, LEVELS), np.quantile(sH, LEVELS)]))
    FD, FH = Fields(out, "full", "D"), Fields(out, "full", "H")
    t0 = time.time()
    j1 = int(np.flatnonzero(taus == 1.0)[0])
    MD, MH = measure_part(name, D, FD, [1.0]), measure_part(name, H, FH, taus)
    ZD, ZH = features(MD, 0), features(MH, j1)
    sc = StandardScaler().fit(ZD)
    ZD, ZH = sc.transform(ZD).clip(-6, 6), sc.transform(ZH).clip(-6, 6)
    cD, cH, scale = centre_and_scale(MD, MH, ZD, ZH, log)
    np.savez(out / "measures.npz", taus=taus, ZD=ZD, ZH=ZH, cD=cD, cH=cH, scale=scale, sD=sD, sH=sH,
             **{f"D_{k}": v for k, v in MD.items()}, **{f"H_{k}": v for k, v in MH.items()})
    log(f"  measurements in {time.time() - t0:.0f}s")


# ---- joint regions -----------------------------------------------------------------------------
RANGE_LEVELS = np.array([0.80, 0.85, 0.88, 0.90, 0.92, 0.945, 0.97, 0.99])      # thresholds with tabulated ranges
REGION_METHODS = ["absolute", "copula", "global_ellipsoid", "local_ellipsoid", "mvcs", "spline_l1", "icnn"]


def index_fn(name, c, scale):
    """Clinical index as a function of standardised residuals (rows, points, d) and row numbers."""
    if name not in ("camus", "refuge"):
        return None
    C = torch.as_tensor(c, dtype=torch.float32, device=DEV)
    S = torch.as_tensor(scale, dtype=torch.float32, device=DEV)

    def fn(r, i):
        t = C[i][:, None] + r * S
        ratio = t[..., 1].clamp_min(0) / t[..., 0].clamp_min(1e-3)
        return 1 - ratio if name == "camus" else ratio
    return fn


def region_stage(name, D, H, out, log, alpha, methods, seed=0):
    from . import regions as G
    m = np.load(out / "measures.npz")
    RD, RH = (m["D_T"] - m["cD"]) / m["scale"], (m["H_T"] - m["cH"]) / m["scale"]
    n = len(RD)
    perm = np.random.default_rng(seed).permutation(n)
    tr, va = perm[: int(0.75 * n)], perm[int(0.75 * n):]
    ZD, ZH = m["ZD"], m["ZH"]
    args = (ZD[tr], RD[tr], ZD[va], RD[va], alpha, seed)
    for key in methods:
        f = out / f"region_{key}.npz"
        if f.exists():
            continue
        t0 = time.time()
        if key == "copula":                                   # calibrated per split: store the fitted spreads
            c = G.CopulaRegion(ZD[tr], RD[tr], ZD[va], RD[va])
            torch.save(c, out / "copula.pt")
            np.savez(f, RH=RH, ZH=ZH)
            log(f"  copula fitted in {time.time() - t0:.0f}s")
            continue
        fit = {"absolute": G.absolute, "global_ellipsoid": G.global_ellipsoid, "local_ellipsoid": G.local_ellipsoid,
               "mvcs": G.mvcs, "spline_l1": G.spline, "icnn": G.icnn}[key]
        g = fit(*args)
        sH, sV = g.score(ZH, RH), g.score(ZD[va], RD[va])
        lev = np.unique(np.quantile(sH, LEVELS[4:]))
        V = np.stack([g.volume(ZH, float(t)) for t in lev], 1)
        np.savez(f, sH=sH, sV=sV, levels=lev, V=V, val=va)
        if key == "icnn":
            torch.save(g.model.state_dict(), out / "icnn.pt")
        log(f"  {key}: {time.time() - t0:.0f}s {g.info}")


def joint_stage(name, D, H, out, log, alpha, seed=0):
    """kappa balances the two components. On the validation part of D the joint threshold for each kappa is
    the (1 - alpha) quantile of max(S_band, S_icnn / kappa); the kappa with the smallest sum of the two log
    sizes wins. Then everything depending on the joint threshold is tabulated on H."""
    from . import regions as G
    m, b, r = np.load(out / "measures.npz"), np.load(out / "band_full.npz"), np.load(out / "region_icnn.npz")
    q = m["scale"].size
    model = G.build_icnn(m["ZD"].shape[1], q)
    model.load_state_dict(torch.load(out / "icnn.pt", weights_only=True))
    g = G.wrap_icnn(model.eval(), DEV)
    va, sV, sB = r["val"], r["sV"], m["sD"][r["val"]]
    sub = np.random.default_rng(seed).choice(len(va), min(60, len(va)), replace=False)
    FD = Fields(out, "full", "D")

    def band_size(t):                                          # mean band area / sqrt(predicted area), on D
        tot = []
        for u in va[sub]:
            for i in D.rows(u):
                a, bb = prices("learned", D, i, FD)
                ar = torch.from_numpy((D.prob[i] > 0.5).sum((1, 2)).astype(np.float32)).to(DEV).clamp_min(25).sqrt()
                tot.append(float((((a <= t) & (bb <= t)).sum((1, 2)) / ar).mean()))
        return float(np.mean(tot))

    base = np.quantile(sV, 1 - alpha) / np.quantile(sB, 1 - alpha)
    rows = []
    for c in (0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0):
        k = base * c
        t = float(np.quantile(np.maximum(sB, sV / k), 1 - alpha))
        v = float(np.mean(g.volume(m["ZD"][va[sub]], t * k, n_dir=1 << 12)))
        rows.append((np.log(band_size(t)) + np.log(v) / q, k, t))
    _, kappa, _ = min(rows)
    s_joint = np.maximum(m["sH"], r["sH"] / kappa)
    log(f"  kappa = {kappa:.3f} ({kappa / base:.2f} x balanced); candidates "
        + ", ".join(f"{k / base:.2f}:{o:.3f}" for o, k, _ in rows))
    lev = np.unique(np.quantile(s_joint, RANGE_LEVELS))
    alone = np.unique(np.quantile(r["sH"], RANGE_LEVELS))
    FH = Fields(out, "full", "H")
    grid = np.unique(np.nextafter(s_joint.astype(np.float32), np.float32(np.inf)))
    No, Ni = counts("learned", H, grid, FH)
    V = np.stack([g.volume(m["ZH"], float(t * kappa)) for t in lev], 1)
    res = dict(kappa=kappa, s=s_joint, grid=grid, n_out=No, n_in=Ni, levels=lev, levels_alone=alone, V=V)
    # ranges over the region: every single measurement (linear) and, where there is one, the index
    idx = index_fn(name, m["cH"], m["scale"])
    fns = [lambda x, i, k=k: x[..., k] for k in range(q)] + ([idx] if idx else [])
    for tag, taus in (("joint", lev * kappa), ("alone", alone)):
        lo, hi = (np.stack(e, 1) for e in zip(*[G.extremes(model, m["ZH"], float(t), fns) for t in taus]))
        res[f"lin_lo_{tag}"], res[f"lin_hi_{tag}"] = lo[..., :q], hi[..., :q]              # (n, levels, q)
        if idx:
            res[f"idx_lo_{tag}"], res[f"idx_hi_{tag}"] = lo[..., q], hi[..., q]
    np.savez(out / "joint.npz", **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--held", default="ens")
    ap.add_argument("--stages", default="bands,tables,measures,regions,joint")
    ap.add_argument("--variants", default="full,proportional,no_shift,image_scale,constant,symmetric")
    ap.add_argument("--methods", default=",".join(REGION_METHODS))
    a = ap.parse_args()
    tag = a.name + a.suffix + ("" if a.alpha == 0.1 else f"_a{a.alpha:g}")
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    log = lambda *x, **k: print(*x, flush=True)
    D, H = units.load(a.name, a.suffix, a.held)
    log(f"{tag}: {D.n} score-learning units, {H.n} held-out units, {D.views} view(s) each")
    (out / "info.json").write_text(json.dumps(dict(nD=D.n, nH=H.n, views=D.views, alpha=a.alpha)))
    np.savez(out / "groups.npz", group=H.group, ids=H.ids, **H.extra)
    v, st = a.variants.split(","), a.stages.split(",")
    if "bands" in st:
        learn_bands(a.name, D, H, a.alpha, out, log, v)
    if "tables" in st:
        tabulate(a.name, D, H, out, log, v, a.alpha)
    if "measures" in st:
        measurement_stage(a.name, D, H, out, log)
    if "regions" in st:
        region_stage(a.name, D, H, out, log, a.alpha, a.methods.split(","))
    if "joint" in st:
        joint_stage(a.name, D, H, out, log, a.alpha)


if __name__ == "__main__":
    main()
