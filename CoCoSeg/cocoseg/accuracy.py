"""Segmentation accuracy at the native resolution of every dataset, for the comparison with published
tables. Per-image values go to results/accuracy/<name>.npz, means with 95 % bootstrap intervals to
results/accuracy/<name>.json.

polyp    mean Dice / IoU with the evaluation of the PraNet benchmark (prediction resized to the size of
         the reference, min-max normalised, averaged over 256 thresholds), and at the single threshold
         0.5 without normalisation; HD95 in pixels
isic     Dice, Jaccard and the challenge's thresholded Jaccard (values below 0.65 count as 0)
camus    Dice, Hausdorff and mean surface distance (mm) per structure and phase; volumes and ejection
         fraction against the reference contours
refuge   Dice of disc and cup on the full image, absolute error of the vertical cup-to-disc ratio

    python -m cocoseg.accuracy polyp isic camus refuge
"""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import measures, prepare
from .run_seg import PRED, PROC
from .units import POLYP_SETS, unpack

OUT = prepare.ROOT / "results" / "accuracy"
KINDS = ("singleplain", "single", "ens")


def overlap(a, b):
    i, s = np.count_nonzero(a & b), np.count_nonzero(a) + np.count_nonzero(b)
    return (2 * i / s, i / (s - i)) if s else (1.0, 1.0)


def threshold_mean(p, y):
    """Dice and IoU averaged over the thresholds 0, 1/255, ..., 1 as in the PraNet evaluation code."""
    q = np.clip((p * 255).astype(np.int32), 0, 255)
    fg, al = np.bincount(q[y], minlength=256)[::-1].cumsum()[::-1], np.bincount(q.ravel(), minlength=256)[::-1].cumsum()[::-1]
    n = max(int(y.sum()), 1)
    return float(np.mean(2 * fg / np.maximum(al + n, 1))), float(np.mean(fg / np.maximum(al + n - fg, 1)))


def border(m):
    m = m.astype(np.uint8)
    pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    e = pad - cv2.erode(pad, np.ones((3, 3), np.uint8))
    return np.argwhere(e[1:-1, 1:-1])


def surface(a, b, spacing=(1.0, 1.0)):
    """Hausdorff distance, its 95th percentile and the mean surface distance (symmetric)."""
    pa, pb = border(a) * spacing, border(b) * spacing
    if len(pa) == 0 or len(pb) == 0:
        return np.nan, np.nan, np.nan
    d1, d2 = cKDTree(pb).query(pa)[0], cKDTree(pa).query(pb)[0]
    return max(d1.max(), d2.max()), max(np.percentile(d1, 95), np.percentile(d2, 95)), (d1.mean() + d2.mean()) / 2


def mean_ci(v, n_boot=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    r = np.random.default_rng(seed)
    b = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return [float(v.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), int(len(v))]


def finish(name, per_image, extra=None):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}.npz", **per_image)
    s = {k: mean_ci(v) for k, v in per_image.items()}
    s.update(extra or {})
    (OUT / f"{name}.json").write_text(json.dumps(s, indent=1))
    for k, v in s.items():
        print(f"{name} {k:44s} " + (f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}] n={v[3]}" if len(v) == 4 else str(np.round(v, 4))), flush=True)


def polyp(suffix=""):
    res = {}
    for key in POLYP_SETS:
        z = np.load(PROC / f"polyp_test_{key}.npz")
        off, bits, shapes = z["native_offsets"], z["native_bits"], z["native_shapes"]
        for kind in KINDS:
            f = PRED / f"polyp{suffix}" / f"{kind}_{key}.npz"
            if not f.exists():
                continue
            prob, rows = unpack(f)["prob"], []
            for i, (h, w) in enumerate(shapes):
                y = np.unpackbits(bits[off[i]:off[i + 1]])[: h * w].reshape(h, w).astype(bool)
                p = cv2.resize(np.asarray(prob[i, 0], np.float32), (int(w), int(h)), interpolation=cv2.INTER_LINEAR)
                q = (p - p.min()) / (p.max() - p.min() + 1e-8)
                m = p > 0.5
                rows.append([*threshold_mean(q, y), *overlap(m, y), surface(m, y)[1]])
            for j, c in enumerate(("mDice", "mIoU", "Dice", "IoU", "HD95")):
                res[f"{kind}/{key}/{c}"] = np.array(rows)[:, j]
    finish(f"polyp{suffix}", res)


def isic():
    d, res = prepare.RAW / "isic2018", {}
    ids = np.load(PROC / "isic_test.npz")["ids"]
    with zipfile.ZipFile(d / "ISIC2018_Task1_Test_GroundTruth.zip") as fm:
        names = {Path(n).stem.replace("_segmentation", ""): n for n in fm.namelist() if n.endswith(".png") and "__MACOSX" not in n}
        maps = {k: unpack(PRED / "isic" / f"{k}_test.npz")["prob"] for k in KINDS if (PRED / "isic" / f"{k}_test.npz").exists()}
        rows = {k: [] for k in maps}
        for i, name in enumerate(ids):
            y = prepare._read(fm.read(names[str(name)]), cv2.IMREAD_GRAYSCALE) >= 128
            for k, prob in maps.items():
                p = cv2.resize(np.asarray(prob[i, 0], np.float32), y.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
                a, j = overlap(p, y)
                rows[k].append([a, j, j if j >= 0.65 else 0.0])
    for k, r in rows.items():
        for j, c in enumerate(("Dice", "Jaccard", "ThresholdedJaccard")):
            res[f"{k}/{c}"] = np.array(r)[:, j]
    finish("isic", res)


def camus(official=True):
    import pandas as pd
    z = unpack(PROC / "camus_all.npz")
    if official:
        rows, tag, kinds = np.load(PRED / "camus_official_rows.npy"), "camus_official", ("singleplain_test", "single_test")
    else:
        from .run_seg import camus_dev_mask
        rows, tag, kinds = np.flatnonzero(~camus_dev_mask(np.asarray(z["patient_id"]))), "camus", ("single_held", "ens_held")
    frames = []
    for split in ("train", "validation", "test"):
        df = pd.read_parquet(prepare.RAW / "camus" / f"{split}.parquet")
        frames.append(df.drop(columns=[c for c in df.columns if c.startswith("image") and c != "image_quality"]))
    df = pd.concat(frames, ignore_index=True)
    col = next(c for c in df.columns if c.startswith("mask") or c.startswith("label"))
    ref = {f"{a}_{b}_{c}": m for a, b, c, m in zip(df["patient_id"], df["view"], df["phase"], df[col])}
    spacing = np.stack([z["spacing_y"], z["spacing_x"]], 1)
    S, res, extra = z["images"].shape[1], {}, {}
    where = {str(z["ids"][r]): j for j, r in enumerate(rows)}
    pats = np.unique(z["patient_id"][rows])
    for kind in kinds:
        f = PRED / tag / f"{kind}.npz"
        if not f.exists():
            continue
        prob, short = unpack(f)["prob"], kind.split("_")[0]
        for j, r in enumerate(rows):
            b = ref[str(z["ids"][r])]
            lb = prepare._read(b["bytes"] if isinstance(b, dict) else b, cv2.IMREAD_GRAYSCALE)
            for k, (s, y) in enumerate(zip(("endo", "epi", "LA"), (lb == 1, (lb == 1) | (lb == 2), lb == 3))):
                p = cv2.resize(np.asarray(prob[j, k], np.float32), lb.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
                h, _, m = surface(p, y, spacing[r])
                for c, v in zip(("Dice", "HD", "MAD"), (overlap(p, y)[0], h, m)):
                    res.setdefault(f"{short}/{s}/{z['phase'][r]}/{c}", []).append(v)
        # clinical indices, one value per patient, from the stored grid
        T, P = [], []
        for p in pats:
            j = np.array([where[f"{p}_{v}"] for v in measures.CAMUS_VIEWS])
            r = rows[j]
            sp = np.stack([spacing[r][:, 0] * z["height"][r] / S, spacing[r][:, 1] * z["width"][r] / S], 1)
            T.append(measures.camus(np.stack([z["masks"][i] for i in r]) > 0, sp))
            P.append(measures.camus(np.stack([prob[i] for i in j]) > 0.5, sp))
        T, P = np.array(T), np.array(P)
        for c, a, b in (("EF", 100 * measures.ef(T), 100 * measures.ef(P)), ("EDV", T[:, 0], P[:, 0]), ("ESV", T[:, 1], P[:, 1])):
            res[f"{short}/{c}/abs_error"] = np.abs(a - b)
            extra[f"{short}/{c}/corr_bias"] = [float(np.corrcoef(a, b)[0, 1]), float((b - a).mean())]
    finish(tag, {k: np.array(v) for k, v in res.items()}, extra)


def refuge(official=True):
    z, tag = np.load(PROC / "refuge_test.npz"), "refuge_official" if official else "refuge"
    d, res, s = prepare.RAW / "refuge" / "test" / "mask", {}, prepare.SIZE["refuge"]
    files = {p.stem: p for p in d.iterdir()}
    maps = {k: unpack(PRED / tag / f"{k}_test.npz")["prob"] for k in KINDS if (PRED / tag / f"{k}_test.npz").exists()}
    for i, name in enumerate(z["ids"]):
        lb = cv2.imread(str(files[str(name)]), cv2.IMREAD_GRAYSCALE)
        cx, cy, side = z["boxes"][i]
        a = s / side                                                  # native pixel -> crop pixel
        M = np.array([[a, 0, (0.5 - cx + side / 2) * a - 0.5], [0, a, (0.5 - cy + side / 2) * a - 0.5]])
        ext = {}
        for c, sel in (("disc", lb < 200), ("cup", lb < 64)):
            ext["ref", c] = np.ptp(np.nonzero(sel.any(1))[0]) + 1.0 if sel.any() else 0.0
            for k, prob in maps.items():
                p = cv2.warpAffine(np.asarray(prob[i, int(c == "cup")], np.float32), M, lb.shape[::-1],
                                   flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR) > 0.5
                ext[k, c] = np.ptp(np.nonzero(p.any(1))[0]) + 1.0 if p.any() else 0.0
                res.setdefault(f"{k}/{c}/Dice", []).append(overlap(p, sel)[0])
        for k in maps:
            res.setdefault(f"{k}/vCDR/abs_error", []).append(
                abs(ext[k, "cup"] / max(ext[k, "disc"], 1) - ext["ref", "cup"] / max(ext["ref", "disc"], 1)))
    finish(tag, {k: np.array(v) for k, v in res.items()})


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"polyp": polyp, "isic": isic, "camus": lambda: camus(False), "camus_official": camus,
         "refuge": lambda: refuge(False), "refuge_official": refuge}[arg]()
