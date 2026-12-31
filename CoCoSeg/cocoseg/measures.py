"""Clinical measurements T(Y) computed from masks, and the indices derived from them.

lesion / polyp   equivalent diameter, longest extent, shortest caliper width (percent of image side)
camus (patient)  EDV, ESV, LA volume at ES, epicardial volume at ED (ml, biplane Simpson)
                 -> ejection fraction 1 - ESV/EDV, stroke volume EDV - ESV, LV mass 1.05 (Vepi - EDV)
refuge (eye)     vertical diameters and areas of disc and cup, relative to the image height
                 -> vertical cup-to-disc ratio
"""
import cv2
import numpy as np

NAMES = {
    "polyp": ["eq. diameter", "max extent", "min width"],
    "isic": ["eq. diameter", "max extent", "min width"],
    "camus": ["EDV", "ESV", "LAV", "Vepi"],
    "refuge": ["disc height", "cup height", "disc area", "cup area"],
}


def blob(m):
    """(equivalent diameter, longest extent, minimum width of the convex hull) in pixels."""
    m = m.astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return np.zeros(3)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = cv2.convexHull(np.concatenate(cs))[:, 0].astype(np.float64)
    ang = np.linspace(0, np.pi, 180, endpoint=False)
    pr = pts @ np.stack([np.cos(ang), np.sin(ang)])
    ext = pr.max(0) - pr.min(0) + 1.0
    return np.array([np.sqrt(4 * area / np.pi), ext.max(), ext.min()])


def lesion(masks):
    """masks (K=1, H, W) -> 3 values in percent of the image side."""
    return 100.0 * blob(masks[0]) / masks.shape[-1]


# ---- echocardiography -------------------------------------------------------------------------
def _disks(m, spacing, n=20):
    """Diameters (mm) of n slices perpendicular to the long axis, and the long-axis length (mm).

    spacing = (row, column) size of a pixel in mm. The long axis is the first principal axis."""
    ys, xs = np.nonzero(m)
    if len(ys) < 10:
        return np.zeros(n), 0.0
    p = np.stack([ys * spacing[0], xs * spacing[1]], 1)
    c = p.mean(0)
    _, v = np.linalg.eigh(np.cov((p - c).T))
    t, q = (p - c) @ v[:, 1], (p - c) @ v[:, 0]
    lo, hi = t.min(), t.max()
    length = hi - lo + float(np.mean(spacing))
    k = np.clip(((t - lo) / (hi - lo + 1e-9) * n).astype(int), 0, n - 1)
    area = np.bincount(k, minlength=n) * spacing[0] * spacing[1]
    d = area / (length / n)                                   # slice area / slice thickness
    if t[np.argmax(np.abs(q))] > 0:                           # same end first in both views
        d = d[::-1]
    return d, length


CAMUS_VIEWS = ["2CH_ED", "2CH_ES", "4CH_ED", "4CH_ES"]        # order of the four views of a patient


def biplane(a, b, length):
    """Biplane Simpson volume in ml from the slice diameters of the two views (mm)."""
    if not a.any() or not b.any():
        a, b = (a, a) if a.any() else (b, b)
    return float(np.pi / 4 * (a * b).sum() * length / len(a) / 1000.0)


def camus(masks, spacing):
    """masks (4 views, 3 structures, H, W), spacing (4, 2) -> EDV, ESV, LAV, Vepi (ml).

    The disk height of the left ventricle is the longest of the four long axes, for both phases.
    This is the convention of the official CAMUS script, so ef() reproduces its reference values."""
    lv = [_disks(masks[i, 0], spacing[i]) for i in range(4)]
    length = max(l for _, l in lv)
    la2, la4 = _disks(masks[1, 2], spacing[1]), _disks(masks[3, 2], spacing[3])
    ep2, ep4 = _disks(masks[0, 1], spacing[0]), _disks(masks[2, 1], spacing[2])
    return np.array([biplane(lv[0][0], lv[2][0], length), biplane(lv[1][0], lv[3][0], length),
                     biplane(la2[0], la4[0], max(la2[1], la4[1])), biplane(ep2[0], ep4[0], max(ep2[1], ep4[1]))])

def ef(t):
    return 1 - t[..., 1] / np.maximum(t[..., 0], 1e-6)


# ---- fundus -----------------------------------------------------------------------------------
def refuge(masks, side_over_height):
    """masks (disc, cup) on the crop -> heights and areas in percent (areas as square roots, so that
    all four numbers are lengths)."""
    h = masks.shape[-1]
    c = 100.0 * side_over_height / h
    ext = [np.ptp(np.nonzero(m.any(1))[0]) + 1.0 if m.any() else 0.0 for m in masks]
    return c * np.array([ext[0], ext[1], np.sqrt(masks[0].sum()), np.sqrt(masks[1].sum())])


def cdr(t):
    return t[..., 1] / np.maximum(t[..., 0], 1e-6)


def measure(name, masks, meta):
    """Measurement vector of one unit. masks (views, K, H, W) bool."""
    if name in ("polyp", "isic"):
        return lesion(masks[0])
    if name == "camus":
        return camus(masks, meta)
    return refuge(masks[0], meta)
