"""How similar are held-out polyp images to development images? (near-duplicate audit)

Every image is reduced to 44 x 44 grey values (means over 8 x 8 blocks), centred and scaled to unit norm;
the similarity of two images is the correlation of these vectors. For each held-out image we report the
most similar development image, and for CVC-ClinicDB also the distance in the original frame numbering and
the share of frames whose direct neighbour in that numbering is a development frame (adjacent_share).
Kvasir-SEG and CVC-ClinicDB occur in development; the three other sources serve as a reference for
unrelated images. Added after the main results, 2026-12-22, at a reviewer's request.

    python -m cocoseg.dupcheck
writes results/conformal/polyp/duplicates.json
"""
import json

import numpy as np

from .prepare import ROOT
from .run_conformal import OUT

PROC = ROOT / "data" / "processed"
SOURCES = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]


def vectors(images, chunk=64):
    out = []
    for i in range(0, len(images), chunk):
        g = np.asarray(images[i:i + chunk], np.float32).mean(-1)                # (b, 352, 352)
        g = g.reshape(len(g), 44, 8, 44, 8).mean((2, 4)).reshape(len(g), -1)
        g -= g.mean(1, keepdims=True)
        out.append(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6))
    return np.concatenate(out)


def main():
    tr = np.load(PROC / "polyp_train.npz", mmap_mode="r")
    ids = tr["ids"]
    clinic = np.char.isdigit(ids)                             # CVC-ClinicDB frames are numbered, Kvasir ids are hashes
    V = vectors(tr["images"])
    res = {"development": dict(kvasir=int((~clinic).sum()), clinicdb=int(clinic.sum()))}
    frame = np.where(clinic, np.char.zfill(np.where(clinic, ids, "0"), 4), "0").astype(int)
    for src in SOURCES:
        te = np.load(PROC / f"polyp_test_{src}.npz", mmap_mode="r")
        W = vectors(te["images"])
        C = W @ V.T                                           # (test, development)
        best = C.max(1)
        same = C[:, clinic].max(1) if src == "CVC-ClinicDB" else C[:, ~clinic].max(1) if src == "Kvasir" else best
        row = dict(n=len(W), max_corr_median=float(np.median(best)), max_corr_q10=float(np.quantile(best, 0.1)),
                   max_corr_q90=float(np.quantile(best, 0.9)), above_095=float(np.mean(best > 0.95)),
                   above_090=float(np.mean(best > 0.90)), same_source_median=float(np.median(same)))
        if src == "CVC-ClinicDB":
            j = np.argmax(np.where(clinic[None], C, -np.inf), 1)
            gap = np.abs(te["ids"].astype(int) - frame[j])
            row.update(nearest_frame_gap_median=float(np.median(gap)), nearest_frame_gap_le2=float(np.mean(gap <= 2)))
            dev = set(frame[clinic].tolist())                 # a development frame directly before or after
            row["adjacent_share"] = float(np.mean([(f - 1 in dev) or (f + 1 in dev) for f in te["ids"].astype(int)]))
            Wc = W @ W.T                                      # pairs within the held-out ClinicDB frames
            np.fill_diagonal(Wc, -1)
            row["within_test_max_corr_median"] = float(np.median(Wc.max(1)))
        res[src] = row
        print(src, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    (OUT / "polyp" / "duplicates.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
