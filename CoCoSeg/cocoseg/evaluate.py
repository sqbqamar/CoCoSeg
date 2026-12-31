"""Calibrate and test every method on random splits of the held-out units.

Each split draws half of the units for calibration and tests on the rest; all methods share the
splits. Reported values are means over splits, with the standard deviation over splits. Because the
splits reuse the same units, that deviation describes split-to-split variation; it is not a standard
error for a new population.

    python -m cocoseg.evaluate polyp [--alpha 0.1 --splits 200]
"""
import argparse
import json
import math

import numpy as np

from .measures import NAMES
from .run_conformal import BAND_METHODS, OUT, VARIANTS


def threshold(cal, alpha):
    """k-th smallest calibration score, k = ceil((n + 1)(1 - alpha)); +inf if k > n."""
    k = math.ceil((len(cal) + 1) * (1 - alpha) - 1e-9)
    return np.inf if k > len(cal) else np.partition(cal, max(k, 1) - 1)[max(k, 1) - 1]


def splits(n, n_splits, seed=0, frac=0.5):
    for s in range(n_splits):
        p = np.random.default_rng(seed + s).permutation(n)
        yield p[: int(round(frac * n))], p[int(round(frac * n)):]


# An empty prediction has no contour, so its band has no width. Contours shorter than the perimeter of a
# disc of 25 pixels count as that long; 25 pixels is the floor for the object size in the training
# objective and in the scaled margin. Changed on 2026-12-20 AFTER the polyp results were seen and before
# those of any other dataset: the first version divided by at least 1 pixel, and one polyp image with an
# empty prediction then had a "width" of 16646 px. The first version is kept as width_raw. The median was
# added at the same time.
MIN_PER = 2 * math.sqrt(math.pi * 25)


class Band:
    """Tabulated band method: containment from exact scores, sizes from the count tables."""

    def __init__(self, f, geometry, n_pix=None):
        z = np.load(f)
        self.g, self.No, self.Ni = z["grid"], z["n_out"], z["n_in"]
        self.so, self.si = (z["s_out"], z["s_in"]) if "s_out" in z.files else (None, None)
        self.d = (z["d_out"], z["d_in"]) if "d_out" in z.files else None
        self.area, self.true, self.per = geometry.T
        self.raw, self.per = self.per.clip(1), np.maximum(self.per, MIN_PER)
        self.full = self.No.max()                       # everything: used when the threshold is infinite

    def at(self, t, te, side):
        if not np.isfinite(t):
            return np.full(len(te), self.No[te, -1].max()) if side == "o" else np.zeros(len(te))
        j = min(int(np.searchsorted(self.g, np.float32(t), side="left")), len(self.g) - 1)
        return (self.No if side == "o" else self.Ni)[te, j]

    def sizes(self, to, ti, te):
        o, i = self.at(to, te, "o"), np.minimum(self.at(ti, te, "i"), self.at(to, te, "o"))
        band = o - i
        return dict(width=float(np.mean(band / self.per[te])),                  # mean full width in pixels
                    median=float(np.median(band / self.per[te])), width_raw=float(np.mean(band / self.raw[te])),
                    area=float(100 * np.mean(band / self.true[te].clip(1))),    # band area, % of the true area
                    stretch=float(np.mean(o / self.true[te].clip(1))),          # |outer| / |Y|
                    core=float(100 * np.mean(i / self.true[te].clip(1))),       # |inner| / |Y|
                    pix=float(np.mean(band)))                                    # band area in pixels

    def fast(self, to, ti, te):
        """The sizes that enter paired comparisons."""
        o, i = self.at(to, te, "o"), np.minimum(self.at(ti, te, "i"), self.at(to, te, "o"))
        band = o - i
        w = band / self.per[te]
        return dict(width=float(w.mean()), median=float(np.median(w)), width_raw=float(np.mean(band / self.raw[te])),
                    pix=float(band.mean()))

    def unit_band(self, to, ti, te):
        o = self.at(to, te, "o")
        return o - np.minimum(self.at(ti, te, "i"), o)


def interp_log(levels, V, t):
    """Volume at threshold t by log-log interpolation of the tabulated curve, per unit."""
    if not np.isfinite(t):
        return np.full(len(V), np.inf)
    x, lx = np.log(max(t, 1e-12)), np.log(levels)
    j = int(np.clip(np.searchsorted(lx, x) - 1, 0, len(lx) - 2))
    w = (x - lx[j]) / (lx[j + 1] - lx[j])
    return np.exp((1 - w) * np.log(V[:, j].clip(1e-300)) + w * np.log(V[:, j + 1].clip(1e-300)))


def interp_lin(levels, A, t):
    """Same for signed quantities (region extremes), linear in log t and monotone by construction."""
    x, lx = np.log(max(min(t, levels[-1] * 4), 1e-12)), np.log(levels)
    j = int(np.clip(np.searchsorted(lx, x) - 1, 0, len(lx) - 2))
    w = (x - lx[j]) / (lx[j + 1] - lx[j])
    return (1 - w) * A[:, j] + w * A[:, j + 1]


def summarise(rows):
    keys = rows[0].keys()
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in keys}


def alpha_share(d, alpha):
    """Share of alpha given to the outer side, chosen on D by the smaller relative threshold growth.
    Davenport recommends choosing this weight on the learning data; candidates are 0.2 ... 0.8."""
    so, si = d
    best = None
    for w in (0.2, 0.35, 0.5, 0.65, 0.8):
        to, ti = np.quantile(so, 1 - w * alpha), np.quantile(si, 1 - (1 - w) * alpha)
        rel = (to - np.median(so)) / (np.std(so) + 1e-9) + (ti - np.median(si)) / (np.std(si) + 1e-9)
        if best is None or rel < best[0]:
            best = (rel, w)
    return best[1]


def bands_of(out, names):
    """The stored band methods among `names`, each with its rule cal -> (outer, inner) threshold."""
    geo = np.load(out / "geometry.npy")

    def rule(m, b, alpha):
        if m == "mixed":                              # two scales: one threshold per side, union bound
            w = alpha_share(b.d, alpha)
            return lambda cal: (threshold(b.so[cal], w * alpha), threshold(b.si[cal], (1 - w) * alpha))
        joint = np.maximum(b.so, b.si)
        return lambda cal: (threshold(joint[cal], alpha),) * 2
    for m in names:
        f = out / f"band_{m}.npz"
        if f.exists():
            b = Band(f, geo)
            yield m, b, lambda alpha, m=m, b=b: rule(m, b, alpha)


def covered(b, t, te):
    return (b.so[te] <= t[0]) & (b.si[te] <= t[1])


def band_table(out, alpha, n_splits):
    res = {}
    for m, b, rule in bands_of(out, BAND_METHODS + list(VARIANTS)):
        fit, rows = rule(alpha), []
        for cal, te in splits(len(b.so), n_splits):
            t = fit(cal)
            rows.append(dict(coverage=100 * covered(b, t, te).mean(), **b.sizes(*t, te)))
        res[m] = summarise(rows)
    return res


N_SPLITS_BOOT = 20


def draws(n, n_splits, n_boot, units=None):
    """Lists of (calibration, test) units: first the splits of the tables, then for every bootstrap draw of
    the units (with replacement) N_SPLITS_BOOT random halvings of that draw."""
    u0 = np.arange(n) if units is None else np.asarray(units)
    yield [(u0[c], u0[t]) for c, t in splits(len(u0), n_splits)]
    for i in range(n_boot):
        u = u0[np.random.default_rng(10_000 + i).integers(0, len(u0), len(u0))]
        yield [(u[c], u[t]) for c, t in splits(len(u), N_SPLITS_BOOT, seed=50_000 + 100 * i)]


def budget(out):
    f = out / "budget.json"
    return json.loads(f.read_text())["alpha_band"] if f.exists() else None


def size_fns(out, alpha, only_bands=False):
    """Functions (cal, te) -> {metric: value} for every method that enters a paired comparison."""
    fns = {}
    for m, b, rule in bands_of(out, BAND_METHODS + list(VARIANTS)):
        fit = rule(alpha)
        fns[("band", m)] = lambda cal, te, b=b, fit=fit: b.fast(*fit(cal), te)
    if only_bands or not (out / "region_icnn.npz").exists():
        return fns
    q = np.load(out / "measures.npz")["scale"].size
    cube = lambda lev, V, t, te: float(np.mean(interp_log(lev, V[te], t))) ** (1 / q)
    for m in ("absolute", "global_ellipsoid", "local_ellipsoid", "mvcs", "spline_l1", "icnn"):
        if (out / f"region_{m}.npz").exists():
            z = {k: v for k, v in np.load(out / f"region_{m}.npz").items()}
            fns[("region", m)] = lambda cal, te, z=z: dict(size=cube(z["levels"], z["V"], threshold(z["sH"][cal], alpha), te))
    if (out / "joint.npz").exists():
        j, geo = {k: v for k, v in np.load(out / "joint.npz").items()}, np.load(out / "geometry.npy")
        r = {k: v for k, v in np.load(out / "region_icnn.npz").items()}
        B, J, sB = Band(out / "band_full.npz", geo), Band(out / "joint.npz", geo), np.load(out / "measures.npz")["sH"]

        def joint(cal, te):
            t = threshold(j["s"][cal], alpha)
            return dict(width=J.fast(t, t, te)["width"], size=cube(j["levels"], j["V"], t, te))

        def separate(ab):
            def fn(cal, te):
                tb, tr = threshold(sB[cal], ab), threshold(r["sH"][cal], alpha - ab)
                return dict(width=B.fast(tb, tb, te)["width"], size=cube(r["levels"], r["V"], tr, te))
            return fn
        fns[("report", "joint")], fns[("report", "separate")] = joint, separate(alpha / 2)
        if budget(out) is not None:
            fns[("report", "tuned")] = separate(budget(out))
    return fns


def paired_table(out, alpha, n_splits, n_boot=2000, units=None, only_bands=False):
    """How much smaller our sets are than those of each other method: 100 (1 - mean ours / mean other),
    each mean taken over the calibration/test splits, so that the point estimate is the ratio of the means
    reported in the tables. 95% percentile interval: units drawn with replacement 2000 times; every draw
    is halved N_SPLITS_BOOT times, all methods are calibrated on the same halves, and the same ratio is
    computed. Copies of one unit can fall on both sides of a halving of a draw; sizes do not involve the
    reference, so this affects the thresholds only. share = test units whose band is narrower with ours,
    mean over the splits of the tables. (Until 2026-12-22 the point estimate calibrated once on all
    held-out units and could differ from the ratio of the table means by up to two points.)"""
    fns = size_fns(out, alpha, only_bands)
    n = len(np.load(out / "geometry.npy"))
    stats = []
    for sp in draws(n, n_splits, n_boot, units):
        acc = {}
        for cal, te in sp:
            for k, fn in fns.items():
                for mk, v in fn(cal, te).items():
                    acc.setdefault(k, {}).setdefault(mk, []).append(v)
        stats.append({k: {mk: float(np.mean(v)) for mk, v in d.items()} for k, d in acc.items()})

    def compare(ours, other, metric):
        r = np.array([100 * (1 - s[ours][metric] / max(s[other][metric], 1e-12)) for s in stats])
        lo, hi = np.percentile(r[1:], [2.5, 97.5])
        return dict(reduction=[float(r[0]), 0.0], lo=[float(lo), 0.0], hi=[float(hi), 0.0])
    res = {k: {} for k in ("band", "band_raw", "band_median", "band_area")}
    bands = {m: (b, rule(alpha)) for m, b, rule in bands_of(out, BAND_METHODS + list(VARIANTS))}
    first = next(draws(n, n_splits, 0, units))
    for m in bands:
        if m == "full":
            continue
        for key, metric in (("band", "width"), ("band_raw", "width_raw"), ("band_median", "median"), ("band_area", "pix")):
            res[key][m] = compare(("band", "full"), ("band", m), metric)
        share = [np.mean(bands["full"][0].unit_band(*bands["full"][1](cal), te) < bands[m][0].unit_band(*bands[m][1](cal), te))
                 for cal, te in first]
        res["band"][m]["share"] = [float(100 * np.mean(share)), 0.0]
    regions = [k[1] for k in fns if k[0] == "region" and k[1] != "icnn"]
    if regions:
        res["region"] = {m: compare(("region", "icnn"), ("region", m), "size") for m in regions}
    for other in ("separate", "tuned"):
        if ("report", other) in fns:
            res["joint" if other == "separate" else "joint_tuned"] = dict(
                width=compare(("report", "joint"), ("report", other), "width"),
                region=compare(("report", "joint"), ("report", other), "size"))
    return res


SHIFT = {"polyp": ("Kvasir", "CVC-ClinicDB"), "camus": ("Good", "Medium")}      # the calibration population


def shift_table(name, out, alpha, n_splits):
    """What the guarantee is worth when the test population differs from the calibration population:
    unseen polyp sources, or echocardiograms of poor quality.
      same    calibrated on 80% of the first population, tested on the rest of it
      moved   the same threshold, tested on the other population
      again   recalibrated on half of the other population, tested on its other half"""
    grp = np.load(out / "groups.npz", allow_pickle=False)["group"]
    home = np.isin(grp, SHIFT.get(name, ()))
    A, Bu = np.flatnonzero(home), np.flatnonzero(~home)
    res = {}
    if min(len(A), len(Bu)) < 20:
        return res
    for m, b, rule in bands_of(out, BAND_METHODS + ["full"]):
        fit, rows = rule(alpha), {"same": [], "moved": [], "again": []}
        for s in range(n_splits):
            rng = np.random.default_rng(20_000 + s)
            a, u = rng.permutation(A), rng.permutation(Bu)
            c, h = int(round(0.8 * len(a))), len(u) // 2
            for key, cal, te in (("same", a[:c], a[c:]), ("moved", a[:c], u), ("again", u[:h], u[h:])):
                t = fit(cal)
                rows[key].append(dict(coverage=100 * covered(b, t, te).mean(), width=b.sizes(*t, te)["width"]))
        res[m] = {k: summarise(v) for k, v in rows.items()}
    return res


def region_table(out, alpha, n_splits):
    m = np.load(out / "measures.npz")
    q, scale = m["scale"].size, m["scale"]
    unit = float(np.exp(np.log(scale).mean()))            # (prod scale)^(1/q): back to measurement units
    res = {}
    for key in ["absolute", "copula", "global_ellipsoid", "local_ellipsoid", "mvcs", "spline_l1", "icnn"]:
        f = out / f"region_{key}.npz"
        if not f.exists():
            continue
        z, rows = np.load(f), []
        if key == "copula":
            import torch
            c = torch.load(out / "copula.pt", weights_only=False)
        for cal, te in splits(len(m["sH"]), n_splits):
            if key == "copula":
                cov, v = c.split(z["ZH"][cal], z["RH"][cal], z["ZH"][te], z["RH"][te], alpha)
            else:
                t = threshold(z["sH"][cal], alpha)
                cov, v = z["sH"][te] <= t, interp_log(z["levels"], z["V"][te], t)
            rows.append(dict(coverage=100 * np.mean(cov), size=unit * float(np.mean(v)) ** (1 / q)))
        res[key] = summarise(rows)
    return res


def box_index(name, lo, hi):
    """Range of the index when only a box [lo, hi] for the measurements is known."""
    lo, hi = np.maximum(lo, 0), np.maximum(hi, 1e-3)
    if name == "camus":
        return 1 - hi[:, 1] / np.maximum(lo[:, 0], 1e-3), 1 - lo[:, 1] / hi[:, 0]
    return lo[:, 1] / hi[:, 0], hi[:, 1] / np.maximum(lo[:, 0], 1e-3)


DECISION = {"camus": (0.40, 0.50), "refuge": (0.6, 0.7)}       # EF categories (ESC 2021); vCDR referral levels


def joint_table(name, out, alpha, n_splits):
    """One guarantee for the contour, the measurement vector and every index derived from it.

    joint      the proposed score, one threshold
    separate   band and region calibrated separately at alpha / 2
    tuned      the same with the split of alpha chosen on D like kappa (budget.json)
    band_only  measurements from the band alone: T(inner) <= T(Y) <= T(outer)
    marginal   split conformal on each measurement at alpha / q (box), plus the index on its own at
               alpha: the last one has no joint guarantee and serves as a reference

    Ranges over the region are the certified ones of certify.py, computed at the exact threshold of each
    split. Measurements are nonnegative and denominators at least 1e-3 for every admissible reference, and
    every reference index lies in [0, 1], so the ranges may be cut accordingly. The ranges of the former
    directional search (inner ends, interpolated between tabulated levels) are kept as *_dir."""
    m, b, j, r = (np.load(out / f) for f in ("measures.npz", "band_full.npz", "joint.npz", "region_icnn.npz"))
    geo, nm = np.load(out / "geometry.npy"), name.split("_")[0]
    B, J = Band(out / "band_full.npz", geo), Band(out / "joint.npz", geo)
    T, c, s = m["H_T"], m["cH"], m["scale"]
    q, n, taus = s.size, len(T), m["taus"]
    sB, sR, sJ, kappa = m["sH"], r["sH"], j["s"], float(j["kappa"])
    unit = float(np.exp(np.log(s).mean()))
    cert = {k: v for k, v in np.load(out / "certified.npz").items()} if (out / "certified.npz").exists() else None
    has_idx = "idx_lo_joint" in j.files
    truth = None
    if has_idx:
        truth = 1 - T[:, 1] / T[:, 0].clip(1e-6) if nm == "camus" else T[:, 1] / T[:, 0].clip(1e-6)
        point = 1 - c[:, 1] / c[:, 0].clip(1e-6) if nm == "camus" else c[:, 1] / c[:, 0].clip(1e-6)

    # T(inner) <= T(Y) <= T(outer) needs measurements that grow with the mask. Diameters and areas do;
    # Simpson volumes do not (their long axis moves), so there the band gives no bound on T.
    monotone = nm != "camus"

    def band_box(t, te, force=False):
        if not (monotone or force):
            return np.full((len(te), q), -np.inf), np.full((len(te), q), np.inf)
        k = min(int(np.searchsorted(taus, t, side="left")), len(taus) - 1)      # next larger tabulated level
        return m["H_Ti"][te, k], m["H_To"][te, k]

    def region_dir(tag, levels, t, te):
        lo = np.stack([interp_lin(levels, j[f"lin_lo_{tag}"][te][:, :, k], t) for k in range(q)], 1)
        hi = np.stack([interp_lin(levels, j[f"lin_hi_{tag}"][te][:, :, k], t) for k in range(q)], 1)
        idx = [interp_lin(levels, j[f"idx_{e}_{tag}"][te], t) for e in ("lo", "hi")] if has_idx else None
        return c[te] + s * lo, c[te] + s * hi, idx

    def region_cert(tag, tau, te):
        lev = cert[f"lev_{tag}"]
        k = int(np.argmin(np.abs(lev - tau)))
        assert abs(lev[k] - tau) <= 1e-9 * max(1.0, abs(tau)), (tag, tau, lev[k])
        rr = None
        if has_idx:
            rl, rh = cert[f"rlo_{tag}"][te, k], cert[f"rhi_{tag}"][te, k]
            rr = (1 - rh, 1 - rl) if nm == "camus" else (rl, rh)
        return cert[f"lo_{tag}"][te, k], cert[f"hi_{tag}"][te, k], rr

    lab = list(NAMES[nm]) + ["index"] * (q - len(NAMES[nm]))       # ef_variant.py adds the index as a coordinate

    def index_range(lo, hi, idx=None):
        a, bb = box_index(nm, lo, hi)
        if q > len(NAMES[nm]):                                     # the index's own coordinate bounds it too
            a, bb = np.maximum(a, lo[:, -1]), np.minimum(bb, hi[:, -1])
        if idx is not None:
            a, bb = np.maximum(a, idx[0]), np.minimum(bb, idx[1])
        return a.clip(0, 1), bb.clip(0, 1)

    def measures_row(lo, hi, te, idx=None, suffix="", precision=True):
        row = {f"len_{lab[k]}{suffix}": float(np.mean(np.maximum(hi[:, k] - lo[:, k], 0))) for k in range(q)}
        ok = np.ones(len(te), bool)
        if has_idx:
            a, bb = index_range(lo, hi, idx)
            ln = np.maximum(bb - a, 0)
            ok = (truth[te] >= a - 1e-9) & (truth[te] <= bb + 1e-9)
            row[f"index_len{suffix}"], row[f"index_cov{suffix}"] = 100 * float(np.mean(ln)), 100 * float(np.mean(ok))
            if precision:
                row["index_median"], row["index_q1"], row["index_q3"] = (100 * float(np.quantile(ln, p)) for p in (.5, .25, .75))
                for d in DECISION[nm]:
                    row[f"cross_{round(100 * d)}"] = 100 * float(np.mean((a <= d) & (bb >= d)))
        return row, ok

    def report(tb, tr, regtag, levtag, te, ok_main, tau_region):
        """Rows shared by the joint and the separate reports. ok_main: units whose band and region hold."""
        bl, bh = band_box(tb, te)
        dl, dh, di = region_dir(levtag, j["levels"] if levtag == "joint" else j["levels_alone"], tr, te)
        rl, rh, rr = region_cert(regtag, tau_region, te) if cert is not None else (dl, dh, di)
        row, ok = measures_row(np.maximum(bl, rl), np.minimum(bh, rh), te, rr)
        rd, okd = measures_row(np.maximum(bl, dl), np.minimum(bh, dh), te, di, "_dir", precision=False)
        row.update(rd)
        row["cov_all"] = 100 * float(np.mean(ok_main & ok))
        return row

    ab = budget(out)
    res = {k: [] for k in ("joint", "separate", "band_only", "marginal") + (("tuned",) if ab is not None else ())}
    for cal, te in splits(n, n_splits):
        # proposed
        t = threshold(sJ[cal], alpha)
        okb, okr = sB[te] <= t, sR[te] / kappa <= t
        row = dict(coverage=100 * np.mean(sJ[te] <= t), cov_band=100 * np.mean(okb), cov_region=100 * np.mean(okr),
                   region=unit * float(np.mean(interp_log(j["levels"], j["V"][te], t))) ** (1 / q))
        row.update(J.sizes(t, t, te))
        row.update(report(t, t, "joint", "joint", te, okb & okr, float(kappa * t)))
        res["joint"].append(row)
        # two separate calibrations: alpha / 2 each, and the split chosen on D
        for key, a_b in (("separate", alpha / 2),) + ((("tuned", ab),) if ab is not None else ()):
            tb, tr = threshold(sB[cal], a_b), threshold(sR[cal], alpha - a_b)
            okb, okr = sB[te] <= tb, sR[te] <= tr
            row = dict(coverage=100 * np.mean(okb & okr), cov_band=100 * np.mean(okb), cov_region=100 * np.mean(okr),
                       region=unit * float(np.mean(interp_log(r["levels"], r["V"][te], tr))) ** (1 / q))
            row.update(B.sizes(tb, tb, te))
            row.update(report(tb, tr, "alone" if key == "separate" else "tuned", "alone", te, okb & okr, float(tr)))
            res[key].append(row)
        # band alone
        tb = threshold(sB[cal], alpha)
        bl, bh = band_box(tb, te, force=True)      # for Simpson volumes: empirical only, see measure_cov
        ok = np.all((T[te] >= bl - 1e-9) & (T[te] <= bh + 1e-9), 1)
        row = dict(coverage=100 * np.mean((sB[te] <= tb)), region=float(np.mean(np.prod(np.maximum(bh - bl, 1e-9), 1))) ** (1 / q))
        row.update(B.sizes(tb, tb, te))
        row["measure_cov"] = 100 * float(ok.mean())
        row.update(measures_row(bl, bh, te)[0])
        res["band_only"].append(row)
        # one interval per measurement
        e = np.abs(T - c)
        w = np.array([threshold(e[cal, k], alpha / q) for k in range(q)])
        ok = np.all(e[te] <= w, 1)
        row = dict(coverage=100 * ok.mean(), region=float(np.prod(2 * w)) ** (1 / q))
        row.update(measures_row(np.maximum(c[te] - w, 0), c[te] + w, te)[0])
        if has_idx:
            wi = threshold(np.abs(truth - point)[cal], alpha)
            a, bb = np.maximum(point[te] - wi, 0), np.minimum(point[te] + wi, 1)
            row["own_index_len"] = 100 * float(np.mean(bb - a))
            row["own_index_cov"] = 100 * float(np.mean(np.abs(truth - point)[te] <= wi))
            row["own_index_median"], row["own_index_q1"], row["own_index_q3"] = (100 * float(np.quantile(bb - a, p)) for p in (.5, .25, .75))
            for d in DECISION[nm]:
                row[f"own_cross_{round(100 * d)}"] = 100 * float(np.mean((a <= d) & (bb >= d)))
        res["marginal"].append(row)
    out_ = {k: summarise(v) for k, v in res.items()}
    if cert is not None:                                   # how exact the certified ranges are
        tags = [k[4:] for k in cert if k.startswith("lev_")]
        d = dict(gap=float(cert["gap"]), score_diff=float(cert["score_diff"]), pairs=float(sum(cert[f"lev_{g}"].size for g in tags) * n))
        if has_idx:
            st = np.concatenate([cert[f"rstat_{g}"].ravel() for g in tags])
            wid = np.concatenate([(cert[f"rhi_{g}"] - cert[f"rlo_{g}"] - cert[f"rhi_in_{g}"] + cert[f"rlo_in_{g}"]).ravel() for g in tags])
            d.update(certified=100 * float(np.mean(st == 0)), arithmetic=100 * float(np.mean(st == 1)),
                     unbounded=100 * float(np.mean(st == 2)), widening=float(np.max(wid[np.isfinite(wid)])))
        out_["certify"] = {k: [v, 0.0] for k, v in d.items()}
    return out_


SUBSETS = {"polyp": {"no_clinicdb": lambda g: g != "CVC-ClinicDB",
                     "unseen": lambda g: np.isin(g, ["CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]),
                     "CVC-ColonDB": lambda g: g == "CVC-ColonDB", "CVC-300": lambda g: g == "CVC-300",
                     "ETIS-LaribPolypDB": lambda g: g == "ETIS-LaribPolypDB"}}


def subset_table(name, out, alpha, n_splits, n_boot=2000):
    """Bands on subsets of the held-out units, calibrated and tested within the subset (random halvings):
    polyps without CVC-ClinicDB, whose test frames neighbour training frames, and the sources not seen in
    training, pooled and one by one. Added 2026-12-22 at a reviewer's request. The bootstrap has as many draws
    as that of the main comparisons (a first version used 1000)."""
    grp = np.load(out / "groups.npz", allow_pickle=False)["group"]
    res = {}
    for key, sel in SUBSETS.get(name, {}).items():
        units = np.flatnonzero(sel(grp))
        rows = {}
        for m, b, rule in bands_of(out, BAND_METHODS + ["full"]):
            fit, rr = rule(alpha), []
            for cal, te in splits(len(units), n_splits):
                cal, te = units[cal], units[te]
                tt = fit(cal)
                rr.append(dict(coverage=100 * covered(b, tt, te).mean(), width=b.sizes(*tt, te)["width"]))
            rows[m] = summarise(rr)
        res[key] = dict(n=[float(len(units)), 0.0], bands=rows)
        if key in ("no_clinicdb", "unseen"):                       # intervals for the pooled subsets only
            res[key]["paired"] = paired_table(out, alpha, n_splits, n_boot, units=units, only_bands=True)["band"]
    return res


def floor_info(out):
    """Units whose contour is counted at the floor length MIN_PER, and empty predictions."""
    area, _, per = np.load(out / "geometry.npy").T
    return dict(floored=[float((per < MIN_PER).sum()), 0.0], empty=[float((area == 0).sum()), 0.0],
                n=[float(len(per)), 0.0], min_per=[float(MIN_PER), 0.0])


def conditional_table(out, alpha, n_splits):
    """Coverage and width by predicted object size (tertiles) and by group, for marginal calibration and
    for calibration within size tertiles (tertile limits taken from D are not needed: the size of the
    prediction is a function of the input, so the limits are fixed before calibration from all inputs)."""
    geo, grp = np.load(out / "geometry.npy"), np.load(out / "groups.npz", allow_pickle=False)["group"]
    lim = np.quantile(geo[:, 0], [1 / 3, 2 / 3])
    ter = np.digitize(geo[:, 0], lim)
    res = {}
    for m in ["margin", "scaled_margin", "full"]:
        b = Band(out / f"band_{m}.npz", geo)
        s = np.maximum(b.so, b.si)
        acc = {}
        for cal, te in splits(len(s), n_splits):
            t = threshold(s[cal], alpha)
            tt = np.array([threshold(s[cal][ter[cal] == g], alpha) for g in range(3)])
            for g, nm in enumerate(("small", "medium", "large")):
                w = te[ter[te] == g]
                acc.setdefault(nm, []).append(dict(coverage=100 * np.mean(s[w] <= t), width=b.sizes(t, t, w)["width"],
                                                   group_coverage=100 * np.mean(s[w] <= tt[g]),
                                                   group_width=b.sizes(tt[g], tt[g], w)["width"]))
            for g in np.unique(grp):
                w = te[grp[te] == g]
                if g and len(w):
                    acc.setdefault(str(g), []).append(dict(coverage=100 * np.mean(s[w] <= t), width=b.sizes(t, t, w)["width"]))
        res[m] = {k: summarise(v) for k, v in acc.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    out = OUT / a.name
    res = dict(band=band_table(out, a.alpha, a.splits), conditional=conditional_table(out, a.alpha, a.splits),
               floor=floor_info(out), subsets=subset_table(a.name, out, a.alpha, a.splits))
    res["band_levels"] = {f"{x:g}": band_table(out, x, a.splits) for x in (0.05, 0.2)}
    res["shift"] = shift_table(a.name, out, a.alpha, a.splits)
    if (out / "region_icnn.npz").exists():
        res["region"] = region_table(out, a.alpha, a.splits)
    if (out / "joint.npz").exists():
        res["joint"] = joint_table(a.name, out, a.alpha, a.splits)
    res["paired"] = paired_table(out, a.alpha, a.splits)
    (out / "tables.json").write_text(json.dumps(res, indent=1))
    show = lambda d: "  ".join(f"{k}={v[0]:.2f}±{v[1]:.2f}" for k, v in d.items())
    for sec in ("band", "region", "joint"):
        for m, d in res.get(sec, {}).items():
            print(f"{sec:7s} {m:16s} {show(d)}")
    for sec, t in res["paired"].items():
        for m, d in t.items():
            print(f"smaller than {sec:7s} {m:16s} " + "  ".join(f"{k}={v[0]:.1f}" for k, v in d.items()))
    for m, t in res["shift"].items():
        for k, d in t.items():
            print(f"shift   {m:16s} {k:6s} {show(d)}")


if __name__ == "__main__":
    main()
