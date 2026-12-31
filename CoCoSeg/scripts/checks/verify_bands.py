"""Independent check of the band results: rebuild inner and outer contours pixel by pixel with scipy and
numpy only (none of the project's scoring code), count containment directly, compare with tables.json."""
import sys, json, math, pathlib, numpy as np
from scipy.ndimage import distance_transform_edt as edt
import cv2
R = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from cocoseg import units                                  # only the loader of the stored arrays
name, n_splits = sys.argv[1], int(sys.argv[2])
_, H = units.load(name)
out = R / "results" / "conformal" / name
F, tail = np.load(out / "fields_full_H.npy", mmap_mode="r"), (out / "tail_full.txt").read_text().strip()
tab = json.loads((out / "tables.json").read_text())["band"] if (out / "tables.json").exists() else None
S = H.masks[0].shape[-1]; U = 0.02 * S
def phi_of(p):
    m = p > 0.5
    if not m.any(): m.flat[int(np.argmax(p))] = True
    return edt(~m) - edt(m)
h = lambda e, w, s: np.where(e <= w, e / w, 1 + (e - w) / s)
def price(i):
    prob, A, B, C, D = H.prob[i].astype(np.float32), [], [], [], []
    for k, p in enumerate(prob):
        phi = phi_of(p) / U
        mu, lo, li = (cv2.resize(np.asarray(F[i][j, k], np.float32), (S, S), interpolation=cv2.INTER_LINEAR) for j in range(3))
        s = 1.0 if tail == "const" else max(math.sqrt(max((phi <= 0).mean(), 25 / 352 ** 2)) / 10 / 0.02, 1e-9)
        A.append(h(phi - mu, np.exp(lo), s)); B.append(h(mu - phi, np.exp(li), s)); C.append(phi); D.append(-phi)
    return dict(full=(np.stack(A), np.stack(B)), margin=(np.stack(C), np.stack(D)))
n, M = H.n, ("full", "margin")
score, per = {m: np.zeros(n) for m in M}, np.zeros(n)
for u in range(n):                                         # first pass: the score of every unit
    for i in H.rows(u):
        p, y = price(i), H.masks[i] > 0
        for m in M:
            score[m][u] = max(score[m][u], p[m][0][y].max() if y.any() else 0, p[m][1][~y].max() if (~y).any() else 0)
        for q in H.prob[i]:
            cs, _ = cv2.findContours((q > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            per[u] += sum(cv2.arcLength(c, True) for c in cs)
thr, test = {m: [] for m in M}, []
for sp in range(n_splits):
    perm = np.random.default_rng(sp).permutation(n)
    cal = perm[: round(.5 * n)]; test.append(np.isin(np.arange(n), perm[round(.5 * n):]))
    for m in M:
        thr[m].append(np.sort(score[m][cal])[math.ceil((len(cal) + 1) * .9 - 1e-9) - 1])
ok, area = {m: np.ones((n, n_splits), bool) for m in M}, {m: np.zeros((n, n_splits)) for m in M}
for u in range(n):                                         # second pass: build both contours and look
    for i in H.rows(u):
        p, y = price(i), H.masks[i] > 0
        for m in M:
            for sp in range(n_splits):
                O, I = p[m][0] <= thr[m][sp], p[m][1] > thr[m][sp]
                ok[m][u, sp] &= bool((O | ~y).all() and (y | ~I).all()); area[m][u, sp] += int((O & ~I).sum())
for m in M:
    z = np.load(out / f"band_{m}.npz"); s0 = np.maximum(np.maximum(z["s_out"], z["s_in"]), 0)
    cov = [100 * ok[m][te, sp].mean() for sp, te in enumerate(test)]
    wid = [(area[m][te, sp] / np.maximum(per[te], 1)).mean() for sp, te in enumerate(test)]
    print(f"{m}: max difference of unit scores {np.abs(score[m] - s0).max():.2e}; direct coverage {np.mean(cov):.2f} %, width {np.mean(wid):.2f} px over {n_splits} splits")
    from cocoseg import evaluate as ev
    r = [(100 * ev.covered(b, rule(0.1)(c), te).mean(), b.sizes(*rule(0.1)(c), te)["width"]) for _, b, rule in ev.bands_of(out, [m]) for c, te in ev.splits(n, n_splits)]
    print("   evaluate.py on the same splits:", np.round(np.mean(r, 0), 2))