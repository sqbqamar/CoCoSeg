"""Echo, added after the main results: the ejection fraction as a fifth coordinate of the measurement vector.

The discussion of the paper suggests making an index a coordinate of the measurement vector, so that the
learned region can be narrow along it. This script tests that suggestion and nothing else. The bands, the
inputs of the measurement score, the recentring rule, the ICNN and the rule for kappa are those of the
camus run; only the measurement score and kappa are learned anew. Nothing in the main results was chosen
with it.

    python -m cocoseg.ef_variant        # results/conformal/camus_ef/, tables.json there
"""
import json
import os
import shutil
import time

import numpy as np

from . import evaluate as ev
from . import run_conformal as rc
from . import units

SRC, OUT = rc.OUT / "camus", rc.OUT / "camus_ef"
LINK = ["fields_full_D.npy", "fields_full_H.npy"]                  # large and only read: hard links
COPY = ["band_full.npz", "tail_full.txt", "geometry.npy", "groups.npz", "info.json"]


def ef(t):
    """EF as a fraction from (EDV, ESV, ...) in the last axis."""
    return 1 - np.clip(t[..., 1], 0, None) / np.clip(t[..., 0], 1e-3, None)


def with_ef(m, part):
    M = {k: m[f"{part}_{k}"] for k in ("T", "That", "Tp", "To", "Ti", "side")}
    for k in ("T", "That", "Tp", "To", "Ti"):
        M[k] = np.concatenate([M[k], ef(M[k])[..., None]], -1)
    return M


def main():
    log = lambda *x: print(*x, flush=True)
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    if (OUT / "joint.npz").exists():                       # learned already (or unpacked from the archive): evaluate only
        D = H = None
    else:
        for f in LINK:
            if not (OUT / f).exists():
                os.link(SRC / f, OUT / f)
        for f in COPY:
            shutil.copy2(SRC / f, OUT / f)
        D, H = units.load("camus")
        log(f"camus_ef: {D.n} score-learning units, {H.n} held-out units")
    if not (OUT / "measures.npz").exists():
        m = np.load(SRC / "measures.npz")
        MD, MH = with_ef(m, "D"), with_ef(m, "H")
        cD, cH, scale = rc.centre_and_scale(MD, MH, m["ZD"], m["ZH"], log)
        # the four volumes must come out exactly as in the main run
        assert np.allclose(cD[:, :4], m["cD"]) and np.allclose(cH[:, :4], m["cH"]) and np.allclose(scale[:4], m["scale"])
        np.savez(OUT / "measures.npz", taus=m["taus"], ZD=m["ZD"], ZH=m["ZH"], cD=cD, cH=cH, scale=scale,
                 sD=m["sD"], sH=m["sH"], **{f"D_{k}": v for k, v in MD.items()}, **{f"H_{k}": v for k, v in MH.items()})
    if not (OUT / "region_icnn.npz").exists():
        rc.region_stage("camus", D, H, OUT, log, 0.1, ["icnn"])
    if not (OUT / "joint.npz").exists():
        t1 = time.time()
        rc.joint_stage("camus", D, H, OUT, log, 0.1)
        log(f"  joint tabulated in {time.time() - t1:.0f}s")
    res = dict(region=ev.region_table(OUT, 0.1, 200), joint=ev.joint_table("camus_ef", OUT, 0.1, 200))
    (OUT / "tables.json").write_text(json.dumps(res, indent=1))
    show = lambda d: "  ".join(f"{k}={v[0]:.2f}±{v[1]:.2f}" for k, v in d.items())
    for sec in ("region", "joint"):
        for k, d in res[sec].items():
            log(f"{sec:7s} {k:16s} {show(d)}")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
