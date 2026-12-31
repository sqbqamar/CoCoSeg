import sys, numpy as np, cv2
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from cocoseg import units
tr, te = units.unpack(units.PROC / "polyp_train.npz"), units.unpack(units.PROC / "polyp_test_CVC-ClinicDB.npz")
ids_tr, ids_te = [str(x) for x in tr["ids"]], [str(x) for x in te["ids"]]
print(ids_tr[:5], ids_tr[-5:], ids_te[:12])
num = sorted(int(x) for x in ids_tr if x.isdigit()); t = sorted(int(x) for x in ids_te if x.isdigit())
print("numeric train ids", len(num), "range", num[:1], num[-1:], "| test", len(t), t[:8], t[-3:])
s = set(num); print("test frames whose direct neighbour (id +-1) is a training frame:", sum((x - 1 in s) or (x + 1 in s) for x in t), "of", len(t))
th = lambda im: cv2.resize(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
z = lambda a: (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
A = z(np.stack([th(tr["images"][i]) for i in range(len(ids_tr))]))
for name in units.POLYP_SETS:
    d = units.unpack(units.PROC / f"polyp_test_{name}.npz")
    B = z(np.stack([th(d["images"][i]) for i in range(len(d["ids"]))]))
    c = (B @ A.T / 1024).max(1)
    print(f"{name:20s} highest thumbnail correlation with any training image: median {np.median(c):.3f}, share above 0.95: {100*np.mean(c>.95):.0f}%")