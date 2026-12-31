"""Draw every figure of the paper from the stored predictions and score tables.

    python paper/make_figures.py [workflow overview bands levels ef groups s_adapt s_failures] [--cpu]

Every figure is written as PDF, SVG (text stays text) and PNG, and the plotted values as CSV in
figures/source_data. export_editable.py turns the PDFs into PowerPoint slides made of native shapes.

Nothing is picked by hand. Examples are drawn at the median threshold of the 200 random splits (a single split
can be a lucky one: the first gives echo bands of 24 px, the average is 32 px); the example units are the
held-out unit with the median band width of our method ("typical") and the one at its 90th percentile ("hard"),
and the example patients of the ejection fraction figure sit at the 10th, 50th and 90th percentile of the
predicted ejection fraction.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                    # noqa: E402
from matplotlib.lines import Line2D                                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle  # noqa: E402
from scipy.spatial import ConvexHull                                     # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "CoCoSeg"))
from cocoseg import evaluate as ev, run_conformal as rc, units           # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHODS = [("margin", "Margin", ORANGE), ("scaled_margin", "Scaled margin", AQUA), ("full", "Learned band (ours)", BLUE)]
TITLE = {"polyp": "Colonoscopy", "isic": "Dermoscopy", "camus": "Echocardiography", "refuge": "Fundus"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#a9cdf6", "#257de0", "#0d3f7a"])
COL, FULL = 3.45, 7.1                                                    # widths of one and two IEEE columns, inches

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.fallback": "stixsans", "svg.fonttype": "none", "image.composite_image": False, "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 400})


class Ctx:
    """One dataset: its score tables and, when an image is needed, its held-out units."""

    def __init__(self, name, out=None, part=None):
        self.name, self.out, self._part = name, Path(out or rc.OUT / name), part
        self.geo = np.load(self.out / "geometry.npy")
        self.te, self.half = np.arange(len(self.geo)), next(ev.splits(len(self.geo), 1))[1]

    @property
    def H(self):
        if self._part is None:
            self._part = units.load(self.name)[1]
        return self._part

    def band(self, m):
        return ev.Band(self.out / f"band_{m}.npz", self.geo)

    def tau(self, m, alpha=0.1):
        b = self.band(m)
        return self.median_threshold(np.maximum(b.so, b.si), alpha)

    def median_threshold(self, s, alpha=0.1, n_splits=200):
        return float(np.median([ev.threshold(s[cal], alpha) for cal, _ in ev.splits(len(s), n_splits)]))

    def widths(self, m, t):
        """Mean band width (px) of every held-out unit at the threshold t."""
        b = self.band(m)
        return (b.at(t, self.te, "o") - b.at(t, self.te, "i")).clip(0) / b.per[self.te]

    def example(self, share, pool=None):
        """Held-out unit whose band width under our method sits at the given quantile."""
        w = self.widths("full", self.tau("full"))
        return int(self.te[np.argsort(w)[int(round(share * (len(w) - 1)))]])

    def sets(self, m, i, t):
        """Inner and outer masks (K, H, W) of image i, and for our method the fields."""
        F = rc.Fields(self.out, m, "H") if m in rc.VARIANTS else None
        a, b = rc.prices(m, self.H, i, F)
        return (b > t).cpu().numpy(), (a <= t).cpu().numpy()


def save(fig, name, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "svg", "png"):
        fig.savefig(dst / f"{name}.{e}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", dst / f"{name}.pdf", flush=True)


def source(name, head, rows):
    """The plotted values, for readers and for redrawing a figure in another program."""
    d = HERE / "figures" / "source_data"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([[f"{v:.4g}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])


def upright(name, *arrays):
    """Echo images are stored with the beam pointing right; swap the axes so that the apex is on top."""
    if name != "camus":
        return arrays
    return tuple(a.swapaxes(0, 1) if a.ndim == 3 and a.shape[-1] == 3 else a.swapaxes(-2, -1) for a in arrays)


def outline(ax, m, **kw):
    if m.any() and not m.all():
        ax.contour(np.pad(m.astype(float), 1), levels=[0.5], extent=(-1.5, m.shape[1] + 0.5, -1.5, m.shape[0] + 0.5), **kw)


def region(ax, m, color, alpha):
    """Filled mask as one vector shape, so that it can be recoloured."""
    if m.any():
        ax.contourf(np.pad(m.astype(float), 1), levels=[0.5, 1.5], colors=[color], alpha=alpha, antialiased=True,
                    extent=(-1.5, m.shape[1] + 0.5, -1.5, m.shape[0] + 0.5))


def window(sets, pad=0.12):
    """Square crop that holds all given masks."""
    u = np.any([s.any(0) if s.ndim == 3 else s for s in sets], 0)
    n = u.shape[0]
    ys, xs = np.nonzero(u)
    side = min(n, (1 + 2 * pad) * max(np.ptp(ys) + 1, np.ptp(xs) + 1))
    c = [np.clip((v.min() + v.max()) / 2, side / 2, n - side / 2) for v in (xs, ys)]
    return c[0] - side / 2, c[0] + side / 2, c[1] + side / 2, c[1] - side / 2


def picture(ax, img, win=None):
    ax.imshow(img, interpolation="bilinear")
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if win:
        ax.set_xlim(win[0], win[1]), ax.set_ylim(win[2], win[3])


def draw_band(ax, inner, outer, ref, color=BLUE, lw=0.9):
    for i, o, y in zip(inner, outer, ref):
        region(ax, o & ~i, color, 0.38)
        for m in (i, o):
            outline(ax, m, colors=[color], linewidths=lw)
        outline(ax, y > 0, colors=["#191919"], linewidths=lw + 0.7)
        outline(ax, y > 0, colors=["#ffffff"], linewidths=lw)


SHOWN = {"polyp": (0, [0]), "isic": (0, [0]), "camus": (2, [0, 2]), "refuge": (0, [0, 1])}      # view, structures drawn


def fig_bands(ctx, dst):
    """Margin against learned band on a typical and a hard unit of every dataset."""
    n, rows = 2 * len(ctx), []
    fig, ax = plt.subplots(2, n, figsize=(FULL, FULL / n * 2 + 0.42), squeeze=False)
    for d, c in enumerate(ctx):
        view, ks = SHOWN[c.name]
        for e, share in enumerate((0.5, 0.9)):
            u = c.example(share)
            i = c.H.rows(u)[view]
            img, ref = upright(c.name, np.asarray(c.H.images[int(i)]), np.asarray(c.H.masks[int(i)])[ks])
            S = {m: upright(c.name, *(s[ks] for s in c.sets(m, int(i), c.tau(m)))) for m in ("margin", "full")}
            win = window([S["margin"][1], S["full"][1], ref > 0], 0.04)
            for r, m in enumerate(("margin", "full")):
                a = ax[r, 2 * d + e]
                picture(a, img, win)
                draw_band(a, *S[m], ref)
                w = c.widths(m, c.tau(m))[np.flatnonzero(c.te == u)[0]]
                a.set_xlabel(f"{w:.0f} px", labelpad=2, color=INK)
                rows.append((c.name, ("typical", "hard")[e], str(c.H.ids[u]), m, float(w)))
            ax[0, 2 * d + e].set_title(("typical", "hard")[e], fontsize=7, color=MUTED, pad=2)
    for r, t in enumerate(("Margin", "Learned (ours)")):
        ax[r, 0].set_ylabel(t, labelpad=3)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.86, bottom=0.12, wspace=0.05, hspace=0.16)
    for d, c in enumerate(ctx):
        p, q = ax[0, 2 * d].get_position(), ax[0, 2 * d + 1].get_position()
        fig.text((p.x0 + q.x1) / 2, p.y1 + 0.062, TITLE[c.name], ha="center", fontsize=8)
    fig.legend(handles=[Patch(facecolor=BLUE, alpha=0.4, edgecolor=BLUE, label="between inner and outer contour at 90 %"),
                        Line2D([], [], color="#191919", lw=2.2, label="reference contour",
                               path_effects=[matplotlib.patheffects.withStroke(linewidth=2.2, foreground="#191919"),
                                             matplotlib.patheffects.Stroke(linewidth=1.1, foreground="#ffffff")])],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.035))
    source("bands", ("data", "example", "unit", "method", "band_width_px"), rows)
    save(fig, "bands", dst)


ALPHAS = np.array([0.3, 0.25, 0.2, 0.15, 0.1, 0.075, 0.05, 0.03])


def fig_levels(ctx, dst, n_splits=200):
    """Width and coverage error of the bands against the target coverage."""
    fig, ax = plt.subplots(2, len(ctx), figsize=(FULL, 2.0), squeeze=False, sharex=True,
                           gridspec_kw=dict(height_ratios=(2.4, 1), hspace=0.16, wspace=0.24))
    x, rows = 100 * (1 - ALPHAS), []
    for d, c in enumerate(ctx):
        for m, label, color in METHODS:
            b = c.band(m)
            s, W, C = np.maximum(b.so, b.si), [], []
            for cal, te in ev.splits(len(s), n_splits):
                t = [ev.threshold(s[cal], a) for a in ALPHAS]
                W.append([b.sizes(v, v, te)["width"] for v in t])
                C.append([100 * np.mean(s[te] <= v) for v in t])
            W, C = np.array(W), np.array(C) - x
            rows += [(c.name, m, *r) for r in zip(x.round(1), W.mean(0), W.std(0), (C + x).mean(0), C.std(0))]
            for a, v in ((ax[0, d], W), (ax[1, d], C)):
                mean, sd = v.mean(0), v.std(0)
                if v is W:                                  # the spread of the coverage is in the tables
                    a.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.13, lw=0)
                a.plot(x, mean, color=color, lw=1.5, marker="o", ms=4, mec="white", mew=0.7, label=label, clip_on=False, zorder=3)
        ax[0, d].set_title(TITLE[c.name], pad=5)
        ax[0, d].set_ylim(0, None)
        ax[1, d].axhline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax[1, d].set_ylim(-4, 4), ax[1, d].set_yticks([-3, 0, 3], ["−3", "0", "+3"])
        ax[1, d].set_xticks([70, 80, 90, 97]), ax[1, d].set_xlim(69, 98)
    ax[0, 0].set_ylabel("mean band width (px)"), ax[1, 0].set_ylabel("coverage\n− target")
    fig.supxlabel("target coverage (%)", fontsize=7.5, y=-0.05)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    source("levels", ("data", "method", "target_coverage", "width_px", "width_sd", "coverage", "coverage_sd"), rows)
    save(fig, "levels", dst)


def ef_context(c):
    """Everything the ejection fraction figure needs, at the median joint threshold of the splits."""
    m, j, z = np.load(c.out / "measures.npz"), np.load(c.out / "joint.npz"), np.load(c.out / "certified.npz")
    kappa = float(j["kappa"])                            # the split threshold nearest the median, so that the
    lev = z["lev_joint"]                                 # certified ranges of certify.py apply exactly
    k = int(np.argmin(np.abs(lev - kappa * c.median_threshold(j["s"]))))
    t = float(lev[k]) / kappa
    T, ctr, q = m["H_T"], m["cH"], m["scale"].size
    w = np.array([c.median_threshold(np.abs(T - ctr)[:, k], 0.1 / q) for k in range(q)])
    lo, hi = (1 - z["rhi_joint"][:, k]).clip(0, 1), (1 - z["rlo_joint"][:, k]).clip(0, 1)   # EF = 1 - ESV/EDV
    blo, bhi = (v.clip(0, 1) for v in ev.box_index("camus", np.maximum(ctr - w, 0), ctr + w))
    ratio = lambda v: 1 - v[:, 1] / v[:, 0].clip(1e-6)
    own = c.median_threshold(np.abs(ratio(T) - ratio(ctr)))
    return dict(m=m, own=own, t=t, kappa=kappa, T=T, ctr=ctr, w=w, lo=lo, hi=hi, blo=blo, bhi=bhi, ref=ratio(T), point=ratio(ctr))


def projection(c, E, u, n_dir=1 << 15):
    """Projection of the joint region of patient u on the (EDV, ESV) plane, as a convex polygon."""
    import torch
    from cocoseg import regions as G
    m, d = E["m"], E["m"]["scale"].size
    g = G.build_icnn(m["ZH"].shape[1], d)
    g.load_state_dict(torch.load(c.out / "icnn.pt", weights_only=True, map_location="cpu"))
    g.eval()
    with torch.no_grad():
        dirs = G.sobol_directions(d, n_dir, 0, torch.float32, "cpu")
        x = G.F32(m["ZH"][u:u + 1]).expand(n_dir, -1)
        r = (g._solve_rays(x, dirs, float(E["kappa"] * E["t"])).view(-1, 1) * dirs).numpy()
    p = (E["ctr"][u] + r * m["scale"])[:, :2]
    return p[ConvexHull(p).vertices]


def ef_plane(a, c, E, u, title=None, labels=True):
    """Joint region and box of one patient in the (EDV, ESV) plane with lines of equal ejection fraction."""
    P, ctr, w = projection(c, E, u), E["ctr"][u], E["w"]
    x0, x1 = max(0, min(P[:, 0].min(), ctr[0] - w[0])), max(P[:, 0].max(), ctr[0] + w[0])
    y0, y1 = max(0, min(P[:, 1].min(), ctr[1] - w[1])), max(P[:, 1].max(), ctr[1] + w[1])
    px, py = 0.08 * (x1 - x0), 0.12 * (y1 - y0)
    x0, x1, y0, y1 = max(0, x0 - px), x1 + px, max(0, y0 - py), y1 + py
    for e in (0.2, 0.4, 0.6, 0.8):
        a.plot([0, x1], [0, (1 - e) * x1], color=AXIS, lw=0.7, ls=(0, (4, 3)), zorder=1)
        ye = (1 - e) * x1
        if labels == "all":                                  # every line, where it leaves the plot
            if ye <= y1:
                a.text(x1, ye, f" {100 * e:.0f}%", fontsize=6, color=MUTED, va="center", ha="left", clip_on=False)
            else:
                a.text(y1 / (1 - e), y1, f"{100 * e:.0f}%", fontsize=6, color=MUTED, va="bottom", ha="center", clip_on=False)
        elif labels and y0 + 0.04 * (y1 - y0) < ye < y1 - 0.03 * (y1 - y0):
            a.text(x1, ye, f" {100 * e:.0f}%", fontsize=6, color=MUTED, va="center", ha="left", clip_on=False)
    a.add_patch(Rectangle(ctr[:2] - w[:2], 2 * w[0], 2 * w[1], fill=False, ec=ORANGE, lw=1.5, zorder=4))
    a.add_patch(Polygon(P, closed=True, fc=matplotlib.colors.to_rgba(BLUE, 0.18), ec=BLUE, lw=1.5, zorder=3))
    a.plot(*E["T"][u, :2], "o", ms=5, color=INK, mec="white", mew=0.8, zorder=6)
    a.plot(*ctr[:2], "+", ms=6, color=INK, mew=1.0, zorder=5)
    a.set_xlim(x0, x1), a.set_ylim(y0, y1), a.grid(False)
    if title:
        a.set_title(title, pad=4)


def fig_ef(c, dst):
    E = ef_context(c)
    order = c.half[np.argsort(E["point"][c.half])]
    pick = [int(order[int(round(s * (len(order) - 1)))]) for s in (0.1, 0.5, 0.9)]
    fig = plt.figure(figsize=(FULL, 1.95))
    g = fig.add_gridspec(1, 5, width_ratios=(1, 1, 1, 0.02, 2.1), wspace=0.72)
    for k, u in enumerate(pick):
        a = fig.add_subplot(g[k])
        ef_plane(a, c, E, u, f"joint: {100 * E['lo'][u]:.0f}–{100 * E['hi'][u]:.0f} %\nintervals: {100 * E['blo'][u]:.0f}–{100 * E['bhi'][u]:.0f} %")
        a.title.set_fontsize(7)
        a.set_xlabel("EDV (mL)")
        if k == 0:
            a.set_ylabel("ESV (mL)")
    a = fig.add_subplot(g[4])
    x = np.arange(len(order))
    a.vlines(x, 100 * E["blo"][order], 100 * E["bhi"][order], color=ORANGE, lw=1.7, alpha=0.4, zorder=1)
    a.vlines(x, 100 * E["lo"][order], 100 * E["hi"][order], color=BLUE, lw=0.8, zorder=2)
    for e in (-1, 1):
        a.plot(x, 100 * (E["point"][order] + e * E["own"]).clip(0, 1), color=INK, lw=0.9, zorder=4)
    a.plot(x, 100 * E["ref"][order], "o", ms=2.6, color=INK, mec="white", mew=0.35, zorder=5)
    source("ef", ("rank", "EF_predicted", "EF_reference", "joint_low", "joint_high", "intervals_low", "intervals_high", "alone_low", "alone_high"),
           [(k + 1, *(100 * float(v) for v in (E["point"][u], E["ref"][u], E["lo"][u], E["hi"][u], E["blo"][u], E["bhi"][u],
                                               max(0, E["point"][u] - E["own"]), min(1, E["point"][u] + E["own"])))) for k, u in enumerate(order)])
    a.set_ylim(0, 100), a.set_xlim(-1.5, len(order) + 0.5)
    a.set_xlabel("test patients, ordered by predicted EF"), a.set_ylabel("ejection fraction (%)")
    fig.legend(handles=[Patch(facecolor=matplotlib.colors.to_rgba(BLUE, 0.18), edgecolor=BLUE, label="joint region (ours)"),
                        Patch(facecolor="none", edgecolor=ORANGE, label="one interval per volume"),
                        Line2D([], [], color=INK, lw=0.9, label="EF calibrated alone"),
                        Line2D([], [], marker="o", ls="", ms=4.5, color=INK, label="reference"),
                        Line2D([], [], marker="+", ls="", ms=6, color=INK, label="prediction"),
                        Line2D([], [], color=AXIS, lw=0.9, ls=(0, (4, 3)), label="equal EF")],
               loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.2), columnspacing=1.4, handletextpad=0.5)
    save(fig, "ef", dst)


def fig_groups(ctx, dst, n_splits=200):
    """Coverage inside groups when the threshold is calibrated on all units together, and on a population
    that took no part in the calibration (section "shift" of the result tables)."""
    rows, moved = [], []
    for c in ctx:
        T = ev.conditional_table(c.out, 0.1, n_splits)
        for g in ("small", "medium", "large"):
            rows.append((TITLE[c.name] + ", object size", g, [T[m][g]["coverage"] for m, _, _ in METHODS]))
        known = {"polyp": units.POLYP_SETS, "camus": ["Good", "Medium", "Poor"]}.get(c.name, [])
        for g in [k for k in known if k in T["full"]]:
            rows.append((TITLE[c.name] + (", source" if c.name == "polyp" else ", image quality"),
                         g.replace("-LaribPolypDB", "").replace("CVC-C", "C").lower() if c.name == "camus" else g.replace("-LaribPolypDB", ""),
                         [T[m][g]["coverage"] for m, _, _ in METHODS]))
        S = json.loads((c.out / "tables.json").read_text()).get("shift")
        if S:
            moved.append(("Calibrated on other data", {"polyp": "unseen sources", "camus": "poor echo"}[c.name],
                          [S[m]["moved"]["coverage"] for m, _, _ in METHODS]))
    rows += moved
    y, ticks, heads, last = 0.0, [], [], None
    fig, a = plt.subplots(figsize=(COL, 0.128 * len(rows) + 0.95))
    lo = min(v[0] - v[1] for _, _, r in rows for v in r)
    for head, g, r in rows:
        if head != last:
            y += 1.35 if last else 0.9
            heads.append((y - 0.92, head))
            last = head
        a.axhline(y, color=GRID, lw=0.5, zorder=0)
        for k, ((_, label, color), v) in enumerate(zip(METHODS, r)):
            yy = y + 0.24 * (k - 1)
            a.plot([v[0] - v[1], min(100, v[0] + v[1])], [yy, yy], color=color, lw=1.0, alpha=0.6, zorder=2)
            a.plot(v[0], yy, "o", ms=3.8, color=color, mec="white", mew=0.6, zorder=3, label=label if y < 1 else None)
        ticks.append((y, g))
        y += 1
    a.axvline(90, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    a.set_ylim(y - 0.3, -0.4), a.set_xlim(max(0, np.floor(lo / 5) * 5), 101)
    a.set_yticks([t for t, _ in ticks], [g for _, g in ticks]), a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False), a.grid(False, axis="y")
    for yy, h in heads:
        a.text(a.get_xlim()[0], yy, " " + h, fontsize=7, fontweight="bold", va="center")
    a.set_xlabel("coverage within the group (%)")
    h = [Line2D([], [], marker="o", ls="", ms=5, color=c, mec="white", label=l) for _, l, c in METHODS]
    a.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.44, 1.0), handletextpad=0.2, columnspacing=1.0)
    source("groups", ("block", "group", "method", "coverage", "sd"),
           [(h_, g, m, *v) for h_, g, r in rows for (m, _, _), v in zip(METHODS, r)])
    save(fig, "groups", dst)


def fig_overview(c, dst):
    """The construction on one patient: prediction, learned fields, calibrated band, calibrated region."""
    E, t = ef_context(c), c.tau("full")
    u = c.example(0.5)
    view, ks = SHOWN[c.name]
    i = int(c.H.rows(u)[view])
    img, ref, prob = np.asarray(c.H.images[i]), np.asarray(c.H.masks[i]), np.asarray(c.H.prob[i]).astype(np.float32)
    j = np.load(c.out / "joint.npz")
    inner, outer = (s[ks] for s in c.sets("full", i, E["t"]))
    # a pixel lies in the band at threshold tau exactly if max(a, b) <= tau; a and b are never both positive
    a_, b_ = rc.prices("full", c.H, i, rc.Fields(c.out, "full", "H"))
    price = np.maximum(a_.cpu().numpy(), b_.cpu().numpy()).clip(0)
    img, ref, prob, inner, outer, price = upright(c.name, img, ref, prob, inner, outer, price)
    win = window([outer, ref[ks] > 0], 0.08)
    fig = plt.figure(figsize=(FULL, 2.05))
    g = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 1.12), wspace=0.34, left=0.005, right=0.955, top=0.88, bottom=0.2)
    ax = [fig.add_subplot(g[k]) for k in range(4)]
    picture(ax[0], img, win)
    for k in ks:
        outline(ax[0], prob[k] > 0.5, colors=[BLUE], linewidths=1.4)
    # learned prices around the contours, up to twice the calibrated threshold
    grey = np.repeat(img.mean(2, keepdims=True), 3, 2).astype(np.uint8)
    picture(ax[1], grey, win)
    P = price[ks].min(0) / E["t"]
    im = ax[1].imshow(np.where(P <= 2, P, np.nan), cmap=SEQ, vmin=0, vmax=2, interpolation="nearest")
    for k in ks:
        outline(ax[1], prob[k] > 0.5, colors=[INK], linewidths=0.8)
    fig.canvas.draw()                                                     # fixes the positions of the square panels
    p = ax[1].get_position()
    cb = fig.colorbar(im, cax=fig.add_axes((p.x0 + 0.02, p.y0 - 0.06, p.width - 0.04, 0.03)), orientation="horizontal")
    cb.outline.set_visible(False), cb.ax.tick_params(length=0, labelsize=6.5), cb.set_ticks([0, 1, 2], labels=["0", r"$\hat\tau$", r"$2\hat\tau$"]), cb.set_label("price of a pixel, max($a$, $b$)", fontsize=6.5, labelpad=1)
    picture(ax[2], img, win)
    draw_band(ax[2], inner, outer, ref[ks])
    ef_plane(ax[3], c, E, u, labels="all")
    ax[3].set_xlabel("EDV (mL)", labelpad=1), ax[3].set_ylabel("ESV (mL)", labelpad=1)
    A, Q = ax[0].get_position(), ax[3].get_position()                    # the plot exactly as high as the images
    ax[3].set_position([Q.x0, A.y0, Q.width, A.height])
    for k, s in enumerate(("(a) Segmenter's prediction", r"(b) Learned prices $a$, $b$",
                           r"(c) Band $\{S_\mathrm{B}\leq\hat\tau\}$", r"(d) Region $\{S_\mathrm{M}\leq\kappa\hat\tau\}$")):
        ax[k].set_title(s, fontsize=7.5, pad=9)                          # room for the EF labels above (d)
    for p, q in ((0, 1), (1, 2)):
        A, B = ax[p].get_position(), ax[q].get_position()
        y = (A.y0 + A.y1) / 2
        fig.add_artist(FancyArrowPatch((A.x1 + 0.008, y), (B.x0 - 0.008, y), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=8, color=MUTED, lw=1.0))
    save(fig, "overview", dst)


def fig_workflow(dst):
    """The three stages of the method: learning, calibration, report."""
    fig = plt.figure(figsize=(FULL, 2.3))
    a = fig.add_axes((0, 0, 1, 1))
    a.set_xlim(0, 100), a.set_ylim(0, 32.4), a.axis("off")
    W, TINT = 15.4, "#eaf2fd"
    X = [11.2 + 18.05 * k for k in range(5)]

    def lane(y, h, title, sub_):
        a.add_patch(Rectangle((0, y), 100, h, fc="#f6f6f6", ec="none", zorder=0))
        a.text(1, y + h / 2 + 0.95, title, fontsize=7.5, fontweight="bold", va="center")
        a.text(1, y + h / 2 - 1.25, sub_, fontsize=6.5, color=MUTED, va="center")

    def box(k, y, h, head, body, ours=False, w=W):
        a.add_patch(Rectangle((X[k], y), w, h, fc=TINT if ours else "white", ec=BLUE if ours else AXIS, lw=0.9, zorder=2))
        n = body.count("\n") + 1
        a.text(X[k] + w / 2, y + h / 2 + 0.92 * n, head, fontsize=7, fontweight="bold", ha="center", va="center", zorder=3)
        a.text(X[k] + w / 2, y + h / 2 - 1.05, body, fontsize=6.5, ha="center", va="center", zorder=3, linespacing=1.15)

    def arrow(p, q):
        a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=0.9, shrinkA=0, shrinkB=0, zorder=4))
    lane(18.6, 13.8, "Learning", "once"), lane(9.3, 8.5, "Calibration", "at each site"), lane(0, 8.5, "Report", "new patient")
    c1, c2, c3, h = 25.5, 13.55, 4.25, 5.6                                 # centre lines of the lanes, height of a box
    box(0, c1 - h / 2, h, "Development cases", "images and masks")
    box(1, c1 - h / 2, h, "Segmentation", "$K$ networks, $K$ folds")
    box(2, c1 - h / 2, h, "Predictions", "out of fold")
    box(3, 26.1, h, r"Band score $S_\mathrm{B}$", "learned prices $a$, $b$", True)
    box(3, 19.3, h, r"Region score $S_\mathrm{M}$", "input-convex network", True)
    box(4, c1 - h / 2, h, "Joint score $S$", r"max($S_\mathrm{B}$, $S_\mathrm{M}/\kappa$)", True)
    box(0, c2 - h / 2, h, "Local cases", "$n$ images and masks")
    box(1, c2 - h / 2, h, "Mean of $K$ networks", "predictions")
    box(3, c2 - h / 2, h, "Scores", "$S_1$, ..., $S_n$", True)
    box(4, c2 - h / 2, h, r"One threshold $\hat\tau$", r"level $1-\alpha$", True)
    box(0, c3 - h / 2, h, "New case", "image only")
    box(1, c3 - h / 2, h, "Mean of $K$ networks", "contour, measurements")
    box(3, c3 - h / 2, h, r"All with $S\leq\hat\tau$", "masks, measurements", True)
    a.add_patch(Rectangle((X[4], c3 - 3.85), W, 7.7, fc=TINT, ec=BLUE, lw=0.9, zorder=2))
    for dy, s, w in ((2.55, "All hold together", "bold"), (0.55, "inner and outer contour", "normal"), (-1.0, "measurement region", "normal"),
                     (-2.55, "range of every index", "normal")):
        a.text(X[4] + W / 2, c3 + dy, s, fontsize=7 if w == "bold" else 6.5, fontweight=w, ha="center", va="center", zorder=3)
    for k in (0, 1):
        arrow((X[k] + W, c1), (X[k + 1], c1))
    for y in (28.9, 22.1):
        arrow((X[2] + W, c1 + 0.12 * (y - c1)), (X[3], y)), arrow((X[3] + W, y), (X[4], c1 + 0.12 * (y - c1)))
    for c_ in (c2, c3):
        arrow((X[0] + W, c_), (X[1], c_)), arrow((X[1] + W, c_), (X[3], c_)), arrow((X[3] + W, c_), (X[4], c_))
    arrow((X[1] + W / 2, c1 - h / 2), (X[1] + W / 2, c2 + h / 2))
    for top, gap, end in ((c1 - h / 2, 18.2, c2 + h / 2), (c2 - h / 2, 8.9, c3 + h / 2)):      # S to the scores, threshold to the new case
        a.plot([X[4] + W / 2, X[4] + W / 2, X[3] + W / 2], [top, gap, gap], color=MUTED, lw=0.9, zorder=4, solid_joinstyle="miter")
        arrow((X[3] + W / 2, gap), (X[3] + W / 2, end))
    save(fig, "workflow", dst)


def dice_of(c, us):
    """Mean Dice of each unit over its images and structures."""
    out = []
    for u in us:
        d = [2 * (p & y).sum() / max(p.sum() + y.sum(), 1) for i in c.H.rows(u) for p, y in zip(c.H.prob[int(i)] > 0.5, c.H.masks[int(i)] > 0)]
        out.append(100 * float(np.mean(d)))
    return np.array(out)


def fig_adapt(ctx, dst):
    """Supplement: width of the learned 90 % band against the accuracy of the segmentation."""
    from scipy.stats import spearmanr
    fig, ax = plt.subplots(1, len(ctx), figsize=(FULL, 2.2), squeeze=False)
    rows = []
    for a, c in zip(ax[0], ctx):
        t, b = c.tau("full"), c.band("full")
        w, d, ok = c.widths("full", t), dice_of(c, c.te), np.maximum(b.so, b.si)[c.te] <= t
        for sel, color, l in ((ok, BLUE, "reference inside the band"), (~ok, ORANGE, "reference not covered")):
            a.plot(d[sel], w[sel], "o", ms=3.4, color=color, alpha=0.75, mec="white", mew=0.4, label=l, zorder=3 if color == ORANGE else 2)
        a.axhline(c.widths("margin", c.tau("margin")).mean(), color=MUTED, lw=0.9, ls=(0, (4, 3)), label="mean width of the fixed margin")
        a.set_title(f"{TITLE[c.name]}\nrank correlation {spearmanr(d, w).statistic:.2f}".replace("-", "\u2212"), pad=5, fontsize=7.5)
        a.set_xlabel("mean Dice of the case (%)")
        if w.max() > 10 * np.median(w):                                   # one empty prediction dwarfs all others
            a.set_yscale("log"), a.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"]), a.minorticks_off()
        else:
            a.set_ylim(0, None)
        rows += [(c.name, str(c.H.ids[u]), *v) for u, *v in zip(c.te, d, w, ok.astype(int))]
    ax[0, 0].set_ylabel("width of the learned band (px)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
    fig.subplots_adjust(wspace=0.22)
    source("s_adapt", ("data", "unit", "dice", "width_px", "covered"), rows)
    save(fig, "s_adapt", dst)


STRUCTURE = {"polyp": ["polyp"], "isic": ["lesion"], "camus": ["endocardium", "epicardium", "left atrium"], "refuge": ["disc", "cup"]}


def fig_failures(ctx, dst):
    """Supplement: test units that the learned band does not cover, the one with the median excess and the worst one."""
    n, rows = 2 * len(ctx), []
    fig, ax = plt.subplots(1, n, figsize=(FULL, FULL / n + 0.5), squeeze=False)
    for d, c in enumerate(ctx):
        b, t = c.band("full"), c.tau("full")
        s = np.maximum(b.so, b.si)
        miss = sorted((u for u in c.te if s[u] > t), key=lambda u: s[u])
        for e, u in enumerate((miss[len(miss) // 2], miss[-1])):
            best = None
            for i in map(int, c.H.rows(int(u))):
                inner, outer = c.sets("full", i, t)
                y = np.asarray(c.H.masks[i]) > 0
                bad = (y & ~outer) | (inner & ~y)
                k = int(bad.sum((1, 2)).argmax())
                if best is None or bad[k].sum() > best[0]:
                    best = (int(bad[k].sum()), i, k, inner[k:k + 1], outer[k:k + 1], y[k:k + 1], bad[k:k + 1])
            m, i, k, inner, outer, y, bad = best
            img, inner, outer, y, bad = upright(c.name, np.asarray(c.H.images[i]), inner, outer, y, bad)
            a = ax[0, 2 * d + e]
            picture(a, img, window([outer, y], 0.06))
            draw_band(a, inner, outer, y)
            region(a, bad[0], ORANGE, 0.85)
            a.set_xlabel(f"{STRUCTURE[c.name][k]}, {m} px", labelpad=2, color=INK, fontsize=6.5)
            a.set_title(("median excess", "worst case")[e], fontsize=7, color=MUTED, pad=2)
            rows.append((c.name, ("median", "worst")[e], str(c.H.ids[u]), STRUCTURE[c.name][k], m))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.78, bottom=0.12, wspace=0.05)
    for d, c in enumerate(ctx):
        p, q = ax[0, 2 * d].get_position(), ax[0, 2 * d + 1].get_position()
        fig.text((p.x0 + q.x1) / 2, p.y1 + 0.115, TITLE[c.name], ha="center", fontsize=8)
    fig.legend(handles=[Patch(facecolor=BLUE, alpha=0.4, edgecolor=BLUE, label="90 % band"), Patch(facecolor=ORANGE, label="pixels on the wrong side of the band"),
                        Line2D([], [], color="#191919", lw=2.2, label="reference contour",
                               path_effects=[matplotlib.patheffects.withStroke(linewidth=2.2, foreground="#191919"),
                                             matplotlib.patheffects.Stroke(linewidth=1.1, foreground="#ffffff")])],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    source("s_failures", ("data", "case", "unit", "structure", "pixels_outside"), rows)
    save(fig, "s_failures", dst)


import matplotlib.patheffects                                            # noqa: E402,F401


def main(argv):
    if "--cpu" in argv:
        rc.DEV = rc.band.DEV = "cpu"
    want = [a for a in argv if not a.startswith("--")] or \
        ["workflow", "overview", "bands", "levels", "ef", "groups", "s_adapt", "s_failures"]
    ctx = {n: Ctx(n) for n in TITLE if (rc.OUT / n / "joint.npz").exists()}
    dst = HERE / "figures"
    print("datasets with results:", ", ".join(ctx) or "none")
    many = list(ctx.values())
    if "workflow" in want:
        fig_workflow(dst)
    if many and "s_adapt" in want:
        fig_adapt(many, dst)
    if many and "s_failures" in want:
        fig_failures(many, dst)
    if many and "bands" in want:
        fig_bands(many, dst)
    if many and "levels" in want:
        fig_levels(many, dst)
    if many and "groups" in want:
        fig_groups(many, dst)
    if "camus" in ctx and "ef" in want:
        fig_ef(ctx["camus"], dst)
    if "camus" in ctx and "overview" in want:
        fig_overview(ctx["camus"], dst)


if __name__ == "__main__":
    main(sys.argv[1:])
