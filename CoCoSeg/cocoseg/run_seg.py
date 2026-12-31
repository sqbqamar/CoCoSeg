"""Train the segmenters of one dataset and store their predictions.

Development images T are split into K folds. Fold models give out-of-fold predictions on T (used to
learn the conformity scores) and their average gives the prediction on the held-out images H (used
for conformal calibration and test). H is never used for training or model selection. One extra
model trained on all of T ("single") is what we compare with published single-model results.

    python -m cocoseg.run_seg polyp [--epochs 60 --folds 5]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import prepare
from .train_seg import DEV, fit, predict

PROC, PRED = prepare.OUT, prepare.ROOT / "results" / "predictions"
CKPT = prepare.ROOT / "checkpoints"

# epochs, batch, learning rate, training scales
RECIPE = {
    "polyp": dict(epochs=50, batch=8, lr=1.5e-4, multiscale=(0.75, 1.0, 1.25)),
    "isic": dict(epochs=25, batch=12, lr=2e-4, multiscale=(1.0,)),
    "camus": dict(epochs=45, batch=16, lr=2e-4, multiscale=(1.0,)),
    "refuge": dict(epochs=60, batch=12, lr=2e-4, multiscale=(1.0,)),
}


def load(name):
    """Returns (images, masks, groups) of T and loaders of the held-out images (read when needed)."""
    def rd(f):
        z = np.load(PROC / f, allow_pickle=False)
        return z["images"], z["masks"]

    if name == "polyp":
        x, y = rd("polyp_train.npz")
        held = {k: (lambda k=k: rd(f"polyp_test_{k}.npz")[0])
                for k in ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]}
        return x, y, np.arange(len(x)), held
    if name == "isic":
        x, y = rd("isic_train.npz")
        return x, y, np.arange(len(x)), {k: (lambda k=k: rd(f"isic_{k}.npz")[0]) for k in ["val", "test"]}
    if name == "camus":
        z = np.load(PROC / "camus_all.npz", allow_pickle=False)
        dev = camus_dev_mask(z["patient_id"])
        return z["images"][dev], z["masks"][dev], z["patient_id"][dev], {"held": lambda: z["images"][~dev]}
    if name == "refuge":
        a, b = rd("refuge_train.npz"), rd("refuge_val.npz")
        x, y = np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
        return x, y, np.arange(len(x)), {"test": lambda: rd("refuge_test.npz")[0]}
    raise KeyError(name)


def camus_dev_mask(patient_ids, n_dev=300, seed=2027):
    """300 development patients, 200 held-out patients (a fixed random draw of patients)."""
    pats = np.unique(patient_ids)
    dev = np.random.default_rng(seed).permutation(pats)[:n_dev]
    return np.isin(patient_ids, dev)


def folds(groups, k, seed=0):
    u = np.random.default_rng(seed).permutation(np.unique(groups))
    return [np.isin(groups, part) for part in np.array_split(u, k)]


def store(path, p, u, d):
    """Probability at working resolution; its between-view spread and the distance map at half."""
    half = lambda a: np.stack([[cv2.resize(m.astype(np.float32), (a.shape[-1] // 2,) * 2,
                                           interpolation=cv2.INTER_AREA) for m in s] for s in a]).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, prob=p, spread=half(u), dist=half(d))


def dice(p, y):
    a, b = p > 0.5, y > 0
    i, s = (a & b).sum((2, 3)), a.sum((2, 3)) + b.sum((2, 3))
    return np.where(s > 0, 2 * i / np.maximum(s, 1), 1.0)


def run(name, epochs=None, k=5, backbone="pvt_v2_b2", suffix=""):
    x, y, g, held = load(name)
    cfg = dict(RECIPE[name], backbone=backbone)
    if epochs:
        cfg["epochs"] = epochs
    out, ck = PRED / (name + suffix), CKPT / (name + suffix)
    oof, models, log = None, [], {}
    for f, val in enumerate(folds(g, k)):
        path = ck / f"fold{f}.pt"
        if path.exists():
            from .segnet import SegNet
            m = SegNet(y.shape[1], backbone, pretrained=False).to(DEV).to(memory_format=torch.channels_last)
            m.load_state_dict(torch.load(path, weights_only=True))
            m.eval()
        else:
            m = fit(x[~val], y[~val], name, seed=f, tag=f"{name}{suffix} fold{f}", checkpoint=path, **cfg)
        p = predict([m], x[val], name)
        if oof is None:
            oof = [np.empty((len(x),) + a.shape[1:], np.float16) for a in p]
        for o, a in zip(oof, p):
            o[val] = a
        models.append(m)
        log[f"fold{f}"] = dice(p[0], y[val]).mean(0).tolist()
        print(f"fold {f}: out-of-fold Dice {np.round(log[f'fold{f}'], 4)}", flush=True)
    store(out / "oof.npz", *oof)
    del oof
    for key, xh in held.items():
        store(out / f"ens_{key}.npz", *predict(models, xh(), name))
    del models
    torch.cuda.empty_cache()
    single = fit(x, y, name, seed=100, tag=f"{name}{suffix} single", checkpoint=ck / "single.pt", **cfg)
    for key, xh in held.items():
        store(out / f"single_{key}.npz", *predict([single], xh(), name))
        store(out / f"singleplain_{key}.npz", *predict_plain(single, xh()))
    (out / "log.json").write_text(json.dumps(log, indent=1))


def run_official(name):
    """Official training split only, official test split only: the protocol of published tables.
    (The conformal study needs more held-out units, hence the other split in run().)"""
    out, ck = PRED / f"{name}_official", CKPT / f"{name}_official"
    if name == "camus":
        z = np.load(PROC / "camus_all.npz", allow_pickle=False)
        tr, te = z["split"] == "train", z["split"] == "test"
        x, y, xh = z["images"][tr], z["masks"][tr], z["images"][te]
        np.save(PRED / "camus_official_rows.npy", np.flatnonzero(te))
    elif name == "refuge":
        a, b = (np.load(PROC / f"refuge_{s}.npz", allow_pickle=False) for s in ("train", "test"))
        x, y, xh = a["images"], a["masks"], b["images"]
    else:
        raise KeyError(name)
    m = fit(x, y, name, seed=100, tag=f"{name} official", checkpoint=ck / "single.pt", **RECIPE[name])
    store(out / "single_test.npz", *predict([m], xh, name))
    store(out / "singleplain_test.npz", *predict_plain(m, xh))

@torch.no_grad()
def predict_plain(model, images, batch=16):
    """One forward pass, no test-time augmentation: the protocol of most published tables."""
    from .train_seg import MEAN, STD
    P, D = [], []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(DEV).permute(0, 3, 1, 2).float() / 255
        x = ((x - MEAN.to(DEV)) / STD.to(DEV)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, sd = model(x)
        P.append(torch.sigmoid(lo.float()).half().cpu().numpy())
        D.append(torch.tanh(sd.float()).half().cpu().numpy())
    p = np.concatenate(P)
    return p, np.zeros_like(p), np.concatenate(D)


def prepare_refuge_crops(epochs=30):
    """Localise the disc on the full image, then cut a square of 2.2 predicted disc heights."""
    full = {s: np.load(PROC / f"refuge_{s}_full.npz", allow_pickle=False) for s in ["train", "val", "test"]}
    down = lambda a: np.stack([cv2.resize(i, (352, 352), interpolation=cv2.INTER_AREA) for i in a])
    xt = down(full["train"]["images"])
    yt = np.stack([prepare._resize_mask(m, 352) for m in full["train"]["masks"][:, 0]])[:, None]
    loc = fit(xt, yt, "refuge", epochs=epochs, batch=12, lr=2e-4, tag="refuge localiser",
              checkpoint=CKPT / "refuge" / "localiser.pt")
    s = prepare.SIZE["refuge"]
    for split, z in full.items():
        p = predict([loc], down(z["images"]), "refuge")[0][:, 0]
        n = len(p)
        images, masks = np.empty((n, s, s, 3), np.uint8), np.empty((n, 2, s, s), np.uint8)
        boxes = np.empty((n, 3))
        for i, name in enumerate(z["ids"]):
            h, w = z["shapes"][i]
            nc, lab, st, ce = cv2.connectedComponentsWithStats((p[i] > 0.5).astype(np.uint8))
            j = 1 + int(st[1:, 4].argmax()) if nc > 1 else 0
            cx, cy = (ce[j] + 0.5) / 352 * (w, h)
            side = 2.2 * max(st[j, 3] / 352 * h, st[j, 2] / 352 * w) if nc > 1 else 0.35 * h
            side = float(np.clip(side, 0.12 * h, 0.6 * h))
            boxes[i] = cx, cy, side
            d = prepare.RAW / "refuge" / split
            im = cv2.imread(str(d / "images" / f"{name}.jpg"))[:, :, ::-1]
            lb = next((d / "mask").glob(f"{name}.*"))
            lb = cv2.imread(str(lb), cv2.IMREAD_GRAYSCALE)
            # target pixel (u, v) <- source (cx + ((u + .5)/s - .5) side, ...)
            a = side / s
            M = np.array([[a, 0, cx - side / 2 + 0.5 * a - 0.5], [0, a, cy - side / 2 + 0.5 * a - 0.5]])
            fl = cv2.WARP_INVERSE_MAP
            blur = cv2.GaussianBlur(im, (0, 0), max(0.1, 0.4 * a)) if a > 1 else im
            images[i] = cv2.warpAffine(blur, M, (s, s), flags=fl | cv2.INTER_LINEAR)
            for c, sel in enumerate([lb < 200, lb < 64]):
                masks[i, c] = cv2.warpAffine(sel.astype(np.float32), M, (s, s), flags=fl | cv2.INTER_LINEAR) >= 0.5
        inside = np.array([m[0, [0, -1]].sum() + m[0][:, [0, -1]].sum() == 0 for m in masks])
        print(f"refuge {split}: disc fully inside the crop in {inside.sum()}/{n}", flush=True)
        prepare.save("refuge", split, images=images, masks=masks, ids=z["ids"], boxes=boxes, shapes=z["shapes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--backbone", default="pvt_v2_b2")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--official", action="store_true")
    a = ap.parse_args()
    if a.name == "refuge" and not (PROC / "refuge_test.npz").exists():
        prepare_refuge_crops()
    if a.official:
        run_official(a.name)
    else:
        run(a.name, a.epochs, a.folds, a.backbone, a.suffix)
