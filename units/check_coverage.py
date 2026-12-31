"""Split-conformal coverage of every score column, from the CSV files alone: 200 random halvings, level 90 %."""
import csv
import glob
import math
import os

import numpy as np

for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.csv"))):
    rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["role"] == "held-out"]
    print(os.path.basename(f), len(rows), "held-out units")
    for c in rows[0]:
        if c.split("_")[0] not in ("band", "region", "joint") or c.startswith("band_mixed"):
            continue
        s, cov = np.array([float(r[c]) for r in rows]), []
        for seed in range(200):
            p, n = np.random.default_rng(seed).permutation(len(s)), round(0.5 * len(s))
            t = np.sort(s[p[:n]])[math.ceil((n + 1) * 0.9 - 1e-9) - 1]
            cov.append(100 * np.mean(s[p[n:]] <= t))
        print(f"   {c:26s} {np.mean(cov):5.1f} +- {np.std(cov):.1f} %")
