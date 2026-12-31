"""Error budget of the two separate calibrations, chosen on D by the rule that chooses kappa.

The joint score needs kappa; two separate calibrations need a split of alpha into alpha_B for the band and
alpha - alpha_B for the measurements. The main comparison splits alpha equally. For a comparison on equal
terms the split is also chosen like kappa: on the quarter of D set aside for kappa, every candidate
alpha_B in 1, 2, ..., 9 % of alpha / 0.1 gives a band threshold (the 1 - alpha_B quantile of the band
scores) and a region threshold (the 1 - alpha + alpha_B quantile of the measurement scores), and the split
with the smallest sum of the log band size and the log region size per dimension wins. The same 60 units
and the same size estimates as for kappa are used (run_conformal.joint_stage). Added after the main results,
2026-12-22, at a reviewer's request; it uses no held-out unit.

    python -m cocoseg.budget polyp
writes results/conformal/<name>/budget.json
"""
import argparse
import json

import numpy as np
import torch

from . import units
from .run_conformal import DEV, OUT, Fields, prices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--alpha", type=float, default=0.1)
    a = ap.parse_args()
    from . import regions as G
    out = OUT / a.name
    D, _ = units.load(a.name.split("_")[0])
    m, r, j = np.load(out / "measures.npz"), np.load(out / "region_icnn.npz"), np.load(out / "joint.npz")
    q = m["scale"].size
    model = G.build_icnn(m["ZD"].shape[1], q)
    model.load_state_dict(torch.load(out / "icnn.pt", weights_only=True))
    g = G.wrap_icnn(model.eval(), DEV)
    va, sV, sB = r["val"], r["sV"], m["sD"][r["val"]]
    sub = np.random.default_rng(0).choice(len(va), min(60, len(va)), replace=False)
    FD = Fields(out, "full", "D")

    def band_size(t):                                          # as in joint_stage
        tot = []
        for u in va[sub]:
            for i in D.rows(u):
                aa, bb = prices("learned", D, i, FD)
                ar = torch.from_numpy((D.prob[i] > 0.5).sum((1, 2)).astype(np.float32)).to(DEV).clamp_min(25).sqrt()
                tot.append(float((((aa <= t) & (bb <= t)).sum((1, 2)) / ar).mean()))
        return float(np.mean(tot))

    def volume(t):
        return float(np.mean(g.volume(m["ZD"][va[sub]], t, n_dir=1 << 12)))

    kappa = float(j["kappa"])                                  # check: the objective of the chosen kappa
    tk = float(np.quantile(np.maximum(sB, sV / kappa), 1 - a.alpha))
    check = float(np.log(band_size(tk)) + np.log(volume(tk * kappa)) / q)
    rows = []
    for ab in np.arange(1, 10) * a.alpha / 10:
        tb, tr = float(np.quantile(sB, 1 - ab)), float(np.quantile(sV, 1 - (a.alpha - ab)))
        bs, v = band_size(tb), volume(tr)
        rows.append(dict(alpha_band=float(ab), t_band=tb, t_region=tr, band=bs, volume=v,
                         objective=float(np.log(bs) + np.log(v) / q)))
        print(f"{a.name}: alpha_B={ab:.3f} band {bs:.3f} volume {v:.4g} objective {rows[-1]['objective']:.3f}", flush=True)
    best = min(rows, key=lambda x: x["objective"])
    res = dict(alpha=a.alpha, alpha_band=best["alpha_band"], kappa=kappa, kappa_objective=check,
               joint_objective_note="objective of the chosen kappa, recomputed; compare with the log of the joint stage",
               candidates=rows)
    (out / "budget.json").write_text(json.dumps(res, indent=1))
    print(f"{a.name}: chosen alpha_B = {best['alpha_band']:.3f}; objective of kappa recomputed {check:.3f}", flush=True)


if __name__ == "__main__":
    main()
