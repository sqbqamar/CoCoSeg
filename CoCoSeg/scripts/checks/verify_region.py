"""Independent check of the ICNN region: scores, coverage, joint coverage and size.
Volume by uniform sampling in a bounding box (own code), not by integrating rays as in the main code.

    python verify_region.py camus refuge
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cocoseg import regions as G                                        # noqa: E402  (only the network itself)

torch.set_num_threads(4)


def quant(v, a):
    """Order statistic of split conformal prediction, written out again."""
    k = math.ceil((len(v) + 1) * (1 - a))
    return np.sort(v)[k - 1] if k <= len(v) else np.inf


@torch.no_grad()
def check(name, units=20, samples=200_000, seed=123):
    t0, out = time.time(), ROOT / "results" / "conformal" / name
    m, r, j = (np.load(out / f) for f in ("measures.npz", "region_icnn.npz", "joint.npz"))
    Z, scale, kappa = m["ZH"].astype(np.float32), m["scale"], float(j["kappa"])
    R = ((m["H_T"] - m["cH"]) / scale).astype(np.float32)
    n, q = R.shape
    net = G.build_icnn(Z.shape[1], q)
    net.load_state_dict(torch.load(out / "icnn.pt", weights_only=True, map_location="cpu"))
    net.eval()
    score = lambda z, x: net.score(torch.from_numpy(z), torch.from_numpy(x.astype(np.float32))).numpy().reshape(-1)
    at = lambda u, x: np.concatenate([score(np.repeat(Z[u:u + 1], len(p), 0), p) for p in np.array_split(x, max(1, len(x) // 50_000))])

    s, sB = score(Z, R), m["sH"]
    sj = np.maximum(sB, s / kappa)
    print(f"{name}: largest difference to the stored scores: region {np.abs(s - r['sH']).max():.1e}, joint {np.abs(sj - j['s']).max():.1e}")

    rng, cov, covj = np.random.default_rng(seed), [], []                 # other splits than the paper
    for _ in range(400):
        p = rng.permutation(n)
        a, te = p[:n // 2], p[n // 2:]
        cov.append((s[te] <= quant(s[a], 0.1)).mean())
        t = quant(sj[a], 0.1)
        covj.append(((sB[te] <= t) & (s[te] <= kappa * t)).mean())       # both events counted separately
    print(f"  coverage over 400 new splits: region {100 * np.mean(cov):.2f} %, joint {100 * np.mean(covj):.2f} %")

    k = int(np.argmin(np.abs(r["levels"] - np.quantile(r["sH"], 0.9))))
    t, ratio = float(r["levels"][k]), []
    for u in np.sort(rng.choice(n, units, replace=False)):
        lo, hi = np.full(q, -4.0), np.full(q, 4.0)
        for _ in range(60):                                              # box: grow until free, then shrink to fit
            ax = [np.linspace(lo[d], hi[d], 13) for d in range(q)]
            P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, q)
            In, step = P[at(u, P) <= t], (hi - lo) / 12
            if not len(In):
                lo, hi = lo / 2, hi / 2
                continue
            touch_lo, touch_hi = In.min(0) <= lo + 1e-9, In.max(0) >= hi - 1e-9
            if touch_lo.any() or touch_hi.any():
                lo, hi = np.where(touch_lo, lo * 1.6 - 0.1, lo), np.where(touch_hi, hi * 1.6 + 0.1, hi)
                continue
            new = np.maximum(lo, In.min(0) - 1.05 * step), np.minimum(hi, In.max(0) + 1.05 * step)
            done = np.all(new[1] - new[0] > 0.8 * (hi - lo))
            lo, hi = new
            if done:
                break
        X = rng.uniform(lo, hi, (samples, q))
        ratio.append((at(u, X) <= t).mean() * np.prod(hi - lo) / r["V"][u, k])
    ratio = np.array(ratio)
    print(f"  volume, sampled / tabulated over {units} cases: median {np.median(ratio):.4f}, range {ratio.min():.4f} to {ratio.max():.4f}"
          f"   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        check(arg)
