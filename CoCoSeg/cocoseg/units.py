"""Assemble the conformal "units" of a dataset from the stored predictions.

Part D (score learning) uses out-of-fold predictions on the development images, part H (calibration
and test) uses the fold ensemble on the held-out images. Large arrays are memory-mapped.
"""
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import measures
from .run_seg import PRED, PROC, camus_dev_mask


def unpack(npz):
    """Open an uncompressed .npz as memory-mapped arrays (its members are unzipped once)."""
    npz = Path(npz)
    d = npz.with_suffix("")
    if not d.exists() or any(not (d / n).exists() for n in zipfile.ZipFile(npz).namelist()):
        d.mkdir(exist_ok=True)
        with zipfile.ZipFile(npz) as z:
            z.extractall(d)
    return {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in d.glob("*.npy")}


class Concat:
    """Read-only concatenation of memory-mapped arrays along the first axis, with fancy row access."""

    def __init__(self, parts, rows=None):
        self.parts = parts
        ends = np.cumsum([len(p) for p in parts])
        self.part = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
        self.local = np.arange(ends[-1]) - np.concatenate([[0], ends[:-1]])[self.part]
        if rows is not None:
            self.part, self.local = self.part[rows], self.local[rows]
        self.shape = (len(self.part),) + parts[0].shape[1:]

    def __len__(self):
        return len(self.part)

    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)):
            return np.asarray(self.parts[self.part[i]][self.local[i]])
        if isinstance(i, slice):
            i = np.arange(len(self))[i]
        i = np.asarray(i)
        if i.dtype == bool:
            i = np.flatnonzero(i)
        return np.stack([self.parts[self.part[j]][self.local[j]] for j in i])


@dataclass
class Part:
    images: Concat          # (units * views, H, W, 3)
    masks: Concat           # (units * views, K, H, W)
    prob: Concat
    spread: Concat          # half resolution
    dist: Concat            # half resolution
    views: int
    meta: list              # per unit: what measures.measure needs
    ids: np.ndarray
    group: np.ndarray       # per unit: source dataset, image quality ...
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.images) // self.views

    def rows(self, u):
        return np.arange(u * self.views, (u + 1) * self.views)


POLYP_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]


def load(name, suffix="", held="ens"):
    pr = lambda key: unpack(PRED / (name + suffix) / f"{key}.npz")
    pc = lambda key: unpack(PROC / f"{name}_{key}.npz")

    def part(datas, preds, views=1, rows=None, meta=None, group=None, extra=None):
        c = lambda arrs: Concat(arrs, rows)
        ids = np.concatenate([np.asarray(d["ids"]) for d in datas])
        ids = ids if rows is None else ids[rows]
        n = len(ids) // views
        return Part(c([d["images"] for d in datas]), c([d["masks"] for d in datas]), c([p["prob"] for p in preds]),
                    c([p["spread"] for p in preds]), c([p["dist"] for p in preds]), views,
                    meta if meta is not None else [None] * n, ids[::views],
                    group if group is not None else np.zeros(n, "U1"), extra or {})

    if name == "polyp":
        D = part([pc("train")], [pr("oof")])
        sets = [pc(f"test_{k}") for k in POLYP_SETS]
        H = part(sets, [pr(f"{held}_{k}") for k in POLYP_SETS],
                 group=np.repeat(POLYP_SETS, [len(s["ids"]) for s in sets]))
        return D, H
    if name == "isic":
        return part([pc("train")], [pr("oof")]), part([pc("test")], [pr(f"{held}_test")])
    if name == "refuge":
        tr, va, te = pc("train"), pc("val"), pc("test")
        ratio = lambda z: [float(b[2] / s[0]) for b, s in zip(z["boxes"], z["shapes"])]
        D = part([tr, va], [pr("oof")], meta=ratio(tr) + ratio(va),
                 group=np.array(["train"] * len(tr["ids"]) + ["val"] * len(va["ids"])))
        return D, part([te], [pr(f"{held}_test")], meta=ratio(te))
    if name == "camus":
        z = pc("all")
        dev = camus_dev_mask(np.asarray(z["patient_id"]))
        S = z["images"].shape[1]
        out = []
        for sel, key in [(dev, "oof"), (~dev, f"{held}_held")]:
            idx = np.flatnonzero(sel)                         # rows of this part in the full table
            where = {f"{z['patient_id'][i]}_{z['view'][i]}_{z['phase'][i]}": j for j, i in enumerate(idx)}
            pats = np.unique(z["patient_id"][idx])
            order = np.array([where[f"{p}_{v}"] for p in pats for v in measures.CAMUS_VIEWS])
            full = idx[order]
            sp = np.stack([z["spacing_y"][full] * z["height"][full] / S,
                           z["spacing_x"][full] * z["width"][full] / S], 1).reshape(-1, 4, 2)
            zz = {k: Concat([z[k]], full) for k in ("images", "masks")}
            p = pr(key)
            pp = {k: Concat([p[k]], order) for k in ("prob", "spread", "dist")}
            out.append(Part(zz["images"], zz["masks"], pp["prob"], pp["spread"], pp["dist"], 4, list(sp),
                            pats, part_quality(z, full), dict(ef=np.asarray(z["ef"])[full[::4]])))
        return tuple(out)
    raise KeyError(name)


def part_quality(z, rows):
    """Worst image quality over the views of each patient, if the table has it."""
    if "image_quality" not in z:
        return np.zeros(len(rows) // 4, "U1")
    rank = {"Good": 0, "Medium": 1, "Poor": 2}
    q = np.array([rank[str(v)] for v in z["image_quality"][rows]]).reshape(-1, 4).max(1)
    return np.array(["Good", "Medium", "Poor"])[q]
