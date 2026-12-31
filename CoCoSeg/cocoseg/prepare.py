"""Turn the raw downloads into one compact .npz per dataset and split.

Every file holds
    images  (n, H, W, 3) uint8
    masks   (n, K, H, W) uint8 in {0, 1}; structures are stored as nested or disjoint binary maps
    ids     (n,) str
plus dataset-specific arrays (pixel spacing, patient ids, crop boxes ...).

    python -m cocoseg.prepare polyp|isic|camus|refuge
"""
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

STRUCTURES = {
    "polyp": ["polyp"],
    "isic": ["lesion"],
    "camus": ["LV endo", "LV epi", "LA"],
    "refuge": ["disc", "cup"],
}
SIZE = {"polyp": 352, "isic": 352, "camus": 256, "refuge": 352}


def _read(buf, flag=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), flag)
    if img is None:
        raise ValueError("undecodable image")
    return img[:, :, ::-1] if flag == cv2.IMREAD_COLOR else img


def _resize_img(img, s):
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > s else cv2.INTER_LINEAR
    return cv2.resize(img, (s, s), interpolation=interp)


def _resize_mask(m, s):
    """Area-average the binary mask, then threshold: less aliasing than nearest neighbour."""
    return (cv2.resize(m.astype(np.float32), (s, s), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)


def save(name, part, **arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_{part}.npz"
    np.savez(path, **arrays)
    print(f"{path.name}: " + ", ".join(f"{k}{v.shape}" for k, v in arrays.items()), flush=True)


# ---------------------------------------------------------------------------------------------
def polyp():
    s = SIZE["polyp"]

    def load(zf, names_img, names_mask, with_native):
        imgs, masks, ids, native, shapes = [], [], [], [], []
        for a, b in zip(names_img, names_mask):
            m = _read(zf.read(b), cv2.IMREAD_GRAYSCALE)
            imgs.append(_resize_img(_read(zf.read(a)), s))
            masks.append(_resize_mask(m >= 128, s)[None])
            ids.append(Path(a).stem)
            if with_native:                       # GT at its native size, bit-packed
                native.append(np.packbits((m >= 128).ravel()))
                shapes.append(m.shape)
        out = dict(images=np.stack(imgs), masks=np.stack(masks), ids=np.array(ids))
        if with_native:
            out["native_offsets"] = np.cumsum([0] + [len(x) for x in native])
            out["native_bits"] = np.concatenate(native)
            out["native_shapes"] = np.array(shapes)
        return out

    def pairs(zf, key):
        files = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n and key in n]
        img = {Path(n).stem: n for n in files if "/images/" in n or "/image/" in n}
        msk = {Path(n).stem: n for n in files if "/masks/" in n or "/mask/" in n}
        keys = sorted(set(img) & set(msk))
        return [img[k] for k in keys], [msk[k] for k in keys]

    with zipfile.ZipFile(RAW / "polyp" / "TrainDataset.zip") as zf:
        save("polyp", "train", **load(zf, *pairs(zf, "TrainDataset"), with_native=False))
    with zipfile.ZipFile(RAW / "polyp" / "TestDataset.zip") as zf:
        for key in ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]:
            save("polyp", "test_" + key, **load(zf, *pairs(zf, f"/{key}/"), with_native=True))


def isic():
    """Validation and test images come from the official archives. The training images are read from
    data/raw/isic2018/ISIC2018_Task1-2_Training_Input.zip if it is there, otherwise from a local copy
    of ISIC 2019 (environment variable ISIC2019_DIR), which contains the same pictures under the same
    ids; the masks are always the official Task 1 masks."""
    s = SIZE["isic"]
    d = RAW / "isic2018"
    if not (d / "ISIC2018_Task1-2_Training_Input.zip").exists():
        return isic_from_archive_copy(s, d)
    for split, zi, zm in [
        ("val", "ISIC2018_Task1-2_Validation_Input.zip", "ISIC2018_Task1_Validation_GroundTruth.zip"),
        ("test", "ISIC2018_Task1-2_Test_Input.zip", "ISIC2018_Task1_Test_GroundTruth.zip"),
        ("train", "ISIC2018_Task1-2_Training_Input.zip", "ISIC2018_Task1_Training_GroundTruth.zip"),
    ]:
        with zipfile.ZipFile(d / zi) as fi, zipfile.ZipFile(d / zm) as fm:
            img = {Path(n).stem: n for n in fi.namelist() if n.lower().endswith(".jpg") and "__MACOSX" not in n}
            msk = {Path(n).stem.replace("_segmentation", ""): n for n in fm.namelist()
                   if n.lower().endswith(".png") and "__MACOSX" not in n}
            keys = sorted(set(img) & set(msk))
            images = np.empty((len(keys), s, s, 3), np.uint8)
            masks = np.empty((len(keys), 1, s, s), np.uint8)
            shapes = np.empty((len(keys), 2), np.int32)
            for i, k in enumerate(keys):
                im = _read(fi.read(img[k]))
                shapes[i] = im.shape[:2]
                images[i] = _resize_img(im, s)
                masks[i, 0] = _resize_mask(_read(fm.read(msk[k]), cv2.IMREAD_GRAYSCALE) >= 128, s)
                if i % 400 == 0:
                    print(f"  isic {split} {i}/{len(keys)}", flush=True)
            save("isic", split, images=images, masks=masks, ids=np.array(keys), shapes=shapes)


def isic_from_archive_copy(s, d):
    """Training split from a local ISIC 2019 folder, validation and test from the official archives."""
    local = Path(os.environ.get("ISIC2019_DIR", RAW / "isic2019"))
    files = {p.stem.replace("_downsampled", ""): p for p in local.rglob("ISIC_*.jpg")}
    files.update({p.stem: p for p in (d / "extra").glob("*.jpg")})
    for split, zi, zm in [("train", None, "ISIC2018_Task1_Training_GroundTruth.zip"),
                          ("val", "ISIC2018_Task1-2_Validation_Input.zip", "ISIC2018_Task1_Validation_GroundTruth.zip"),
                          ("test", "ISIC2018_Task1-2_Test_Input.zip", "ISIC2018_Task1_Test_GroundTruth.zip")]:
        if (OUT / f"isic_{split}.npz").exists():
            continue
        with zipfile.ZipFile(d / zm) as fm:
            msk = {Path(n).stem.replace("_segmentation", ""): n for n in fm.namelist()
                   if n.lower().endswith(".png") and "__MACOSX" not in n}
            fi = zipfile.ZipFile(d / zi) if zi else None
            src = files if fi is None else {Path(n).stem: n for n in fi.namelist()
                                            if n.lower().endswith(".jpg") and "__MACOSX" not in n}
            keys = sorted(set(src) & set(msk))
            if len(keys) != len(msk):
                print(f"  isic {split}: {len(msk) - len(keys)} masks without an image", flush=True)
            images = np.empty((len(keys), s, s, 3), np.uint8)
            masks = np.empty((len(keys), 1, s, s), np.uint8)
            shapes = np.empty((len(keys), 2), np.int32)
            for i, k in enumerate(keys):
                im = _read(src[k].read_bytes() if fi is None else fi.read(src[k]))
                m = _read(fm.read(msk[k]), cv2.IMREAD_GRAYSCALE)
                shapes[i] = m.shape
                images[i] = _resize_img(im, s)
                masks[i, 0] = _resize_mask(m >= 128, s)
            save("isic", split, images=images, masks=masks, ids=np.array(keys), shapes=shapes)


def camus():
    import pandas as pd
    s = SIZE["camus"]
    frames = []
    for split in ["train", "validation", "test"]:
        df = pd.read_parquet(RAW / "camus" / f"{split}.parquet")
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(df.drop(columns=[c for c in df.columns if df[c].map(type).eq(dict).any()]).head(4).to_string())

    def raw(x):
        return x["bytes"] if isinstance(x, dict) else x

    img_col = next(c for c in df.columns if c.startswith("image"))
    msk_col = next(c for c in df.columns if c.startswith("mask") or c.startswith("label"))
    df = df.sort_values(["patient_id", "view", "phase"]).reset_index(drop=True)
    n = len(df)
    images, masks = np.empty((n, s, s, 3), np.uint8), np.empty((n, 3, s, s), np.uint8)
    shapes = np.empty((n, 2), np.int32)
    for i, row in df.iterrows():
        im = _read(raw(row[img_col]), cv2.IMREAD_GRAYSCALE)
        lb = _read(raw(row[msk_col]), cv2.IMREAD_GRAYSCALE)
        shapes[i] = im.shape
        images[i] = _resize_img(im, s)[..., None]
        for k, sel in enumerate([lb == 1, (lb == 1) | (lb == 2), lb == 3]):
            masks[i, k] = _resize_mask(sel, s)
    meta = {c: df[c].astype(str).to_numpy(dtype="U") for c in ["patient_id", "view", "phase", "split", "image_quality"]}
    extra = {c: df[c].to_numpy() for c in df.columns
             if c not in meta and pd.api.types.is_numeric_dtype(df[c])}
    save("camus", "all", images=images, masks=masks, shapes=shapes,
         ids=np.array([f"{a}_{b}_{c}" for a, b, c in zip(*[meta[k] for k in ("patient_id", "view", "phase")])]),
         **meta, **extra)


def refuge():
    """Full images at 512 for the localiser; the disc crops are cut later from its predictions."""
    d = RAW / "refuge"
    s = 512
    for split in ["train", "val", "test"]:
        files = sorted((d / split / "images").glob("*.jpg"))
        mdir = {p.stem: p for p in (d / split / "mask").iterdir()}
        files = [f for f in files if f.stem in mdir]
        n = len(files)
        images, masks = np.empty((n, s, s, 3), np.uint8), np.empty((n, 2, s, s), np.uint8)
        shapes = np.empty((n, 2), np.int32)
        for i, f in enumerate(files):
            im = _read(f.read_bytes())
            lb = _read(mdir[f.stem].read_bytes(), cv2.IMREAD_GRAYSCALE)
            shapes[i] = lb.shape
            images[i] = _resize_img(im, s)
            masks[i, 0] = _resize_mask(lb < 200, s)       # disc, including the cup
            masks[i, 1] = _resize_mask(lb < 64, s)        # cup
        save("refuge", f"{split}_full", images=images, masks=masks, shapes=shapes,
             ids=np.array([f.stem for f in files]))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"polyp": polyp, "isic": isic, "camus": camus, "refuge": refuge}[name]()
