"""Which units decide the threshold at high coverage, and do wide bands go to the difficult units?
Descriptive only, for the text of the paper; nothing is chosen from it.

    python -m cocoseg.diagnose polyp [...]      ->  results/conformal/<name>/diagnosis.json
"""
import json
import sys

import cv2
import numpy as np
from scipy.stats import spearmanr

from . import units
from .evaluate import Band, splits, threshold
from .run_conformal import OUT


def overlooked(a, b, least=25):
    """Does a have a connected object of at least `least` pixels that does not touch b at all?"""
    k, lab = cv2.connectedComponents(a.astype(np.uint8))
    return any(not b[lab == c].any() for c in range(1, k) if (lab == c).sum() >= least)


def main(name):
    H, out = units.load(name)[1], OUT / name
    z = np.load(out / "band_full.npz")
    so, si = z["s_out"], z["s_in"]
    s, n = np.maximum(so, si), len(so)
    dice, missed = np.zeros(n), np.zeros(n, bool)
    for u in range(n):
        d = []
        for i in H.rows(u):
            for p, y in zip(H.prob[i] > 0.5, H.masks[i] > 0):
                d.append(2 * (p & y).sum() / max(p.sum() + y.sum(), 1))
                missed[u] |= overlooked(y, p)
        dice[u] = np.mean(d)
    res, v = {}, lambda x: [float(x), 0.0]
    for key, sel in (("above95", s > np.quantile(s, 0.95)), ("below80", s <= np.quantile(s, 0.8))):
        res[key] = dict(n=v(sel.sum()), outer=v(100 * np.mean(so[sel] >= si[sel])), missed=v(100 * missed[sel].mean()),
                        dice=v(100 * np.median(dice[sel])))
    b, A = Band(out / "band_full.npz", np.load(out / "geometry.npy")), np.arange(n)
    w = (b.at(1.0, A, "o") - b.at(1.0, A, "i")).clip(0) / b.per                  # learned width, at the threshold 1
    lo, hi = w <= np.quantile(w, 0.1), w >= np.quantile(w, 0.9)
    res["width"] = dict(spearman=v(spearmanr(w, dice).statistic), dice_narrow=v(100 * dice[lo].mean()), dice_wide=v(100 * dice[hi].mean()),
                        px_narrow=v(w[lo].mean()), px_wide=v(w[hi].mean()))
    # How well do the learned fields carry over to units they were not trained on?  Training aims at a miss
    # rate alpha at the threshold 1; d_* are out-of-fold scores on D, s_* scores on H.
    for key in ("full", "no_shift", "image_scale", "constant", "symmetric"):
        f = out / f"band_{key}.npz"
        if f.exists():
            z = np.load(f)
            sd, sh = np.maximum(z["d_out"], z["d_in"]), np.maximum(z["s_out"], z["s_in"])
            t = np.array([threshold(sh[c], 0.1) for c, _ in splits(len(sh), 200)])
            res[f"fit_{key}"] = dict(oof_miss=v(100 * np.mean(sd > 1)), held_miss=v(100 * np.mean(sh > 1)),
                                     tau90=[float(t.mean()), float(t.std())])
    # Balance of the joint score: kappa is chosen on the development units set aside for it (smallest sum of the
    # two log sizes). How do the 90 % quantiles of the two parts compare there and on H, and are the measurement
    # errors themselves larger on H?
    if (out / "joint.npz").exists():
        m, r, jz = (np.load(out / f) for f in ("measures.npz", "region_icnn.npz", "joint.npz"))
        k, va = float(jz["kappa"]), r["val"]
        q90 = lambda s: v(np.quantile(s, 0.9))
        norm = lambda T, c: np.linalg.norm((T - c) / m["scale"], axis=1)
        res["balance"] = dict(band_dev=q90(m["sD"][va]), band_held=q90(m["sH"]), meas_dev=q90(r["sV"] / k),
                              meas_held=q90(r["sH"] / k), error_dev=q90(norm(m["D_T"], m["cD"])),
                              error_held=q90(norm(m["H_T"], m["cH"])))
    (out / "diagnosis.json").write_text(json.dumps(res, indent=1))
    print(name, {k: {a: round(x[0], 2) for a, x in d.items()} for k, d in res.items()})


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(arg)