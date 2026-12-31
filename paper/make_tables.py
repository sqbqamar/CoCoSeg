"""Write every results table of the paper from the stored result files, so that no number is typed by
hand. Published values of other papers are the only literals; their source is given next to them.

    python paper/make_tables.py [results-folder output-folder]      (the two arguments are for tests)
"""
import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES, OUT = map(Path, sys.argv[1:3]) if len(sys.argv) > 2 else (HERE.parent / "CoCoSeg" / "results", HERE / "tables")
OUT.mkdir(exist_ok=True, parents=True)

DATA = [("polyp", "Polyp"), ("isic", "Skin lesion"), ("camus", "Echo"), ("refuge", "Fundus")]
BANDS = [("threshold", "Probability"), ("margin", "Margin~\\cite{mossina2025morphological}"), ("scaled_margin", "Scaled margin"),
         ("mixed", "Mixed~\\cite{davenport2024conformal}"), ("full", "Learned band (ours)")]
REGIONS = [("absolute", "Absolute residual"), ("copula", "Empirical copula~\\cite{messoudi2021copula}"),
           ("global_ellipsoid", "Global ellipsoid"), ("local_ellipsoid", "Local ellipsoid"),
           ("mvcs", "Minimum volume~\\cite{braun2025mvcs}"), ("spline_l1", "CoCoNet spline~\\cite{moradi2027coconet}"),
           ("icnn", "CoCoNet ICNN, $S_{\\mathrm{M}}$")]
JOINT = [("marginal", "Interval per measurement"), ("band_only", "Band only"), ("separate", "Separate, $\\alpha/2$ each"),
         ("tuned", "Separate, tuned split"), ("joint", "Joint (ours)")]


def budget(k):
    """Share of alpha given to the band by the tuned split, or None (budget.json of cocoseg/budget.py)."""
    f = RES / "conformal" / k / "budget.json"
    return json.loads(f.read_text())["alpha_band"] if f.exists() else None


def show(k, m, J):
    """Rows of the joint tables: the tuned split only where it differs from the equal one."""
    return m in J and not (m == "tuned" and abs((budget(k) or 0.05) - 0.05) < 1e-9)
ABLATION = [("constant", "Ours, no image dependence"), ("image_scale", "Ours, one scale per image"), ("no_shift", "Ours, no displacement $\\mu$"),
            ("symmetric", "Ours, equal inner and outer width"), ("proportional", "Ours, proportional growth only"), ("full", "Full band score")]


def load(name):
    f = RES / "conformal" / name / "tables.json"
    return json.loads(f.read_text()) if f.exists() else None


def acc(name):
    f = RES / "accuracy" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def write(name, text, ready=True):
    """Tables without any result of ours are not written, so that the paper shows them as pending."""
    if not ready:
        (OUT / f"{name}.tex").unlink(missing_ok=True)
        return
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")
    print(f"--- {name}\n{text}")


def cell(v, best=False, d=1):
    s = f"{v[0]:.{d}f}"
    s = f"\\mathbf{{{s}}}" if best else s
    return f"${s}{{\\scriptstyle\\,\\pm\\,{v[1]:.{d}f}}}$"


def grid(section, methods, size, caption_cols, d=1, key=None, fname="", min_cov=88.0):
    """Rows = methods; per dataset the coverage and one size. The smallest size is bold among the
    methods that keep their coverage (mean over splits at least min_cov)."""
    T = {k: load(k) for k, _ in DATA}
    have = [(k, n) for k, n in DATA if T[k] and section in T[k]]
    lines = ["\\begin{tabular}{@{}l" + "cc" * len(have) + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in have) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(have))),
             "Method & " + " & ".join(["Cov.\\ (\\%) & " + caption_cols] * len(have)) + " \\\\", "\\midrule"]
    best = {}
    for k, _ in have:
        ok = [(T[k][section][m][size][0], m) for m, _ in methods if m in T[k][section] and T[k][section][m]["coverage"][0] >= min_cov]
        best[k] = min(ok)[1] if ok else None
    for m, n in methods:
        row = []
        for k, _ in have:
            r = T[k][section].get(m)
            row.append(f"{r['coverage'][0]:.1f} & " + cell(r[size], best[k] == m, d) if r else "-- & --")
        if m in ("full", "constant"):
            lines.append("\\midrule")
        lines.append(f"{n} & " + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(fname or section, "\n".join(lines), bool(have))


def bands():
    """Fixed constructions, variants of our score and our score in one table."""
    grid("band", BANDS[:-1] + ABLATION[:-1] + BANDS[-1:], "width", "Width (px)", fname="bands")


def regions():
    """Size and coverage of every method (the caption also gives the range of the coverages)."""
    T = {k: load(k) for k, _ in DATA}
    have = [(k, n) for k, n in DATA if T[k] and "region" in T[k]]
    best = {k: min((r["size"][0], m) for m, r in T[k]["region"].items() if r["coverage"][0] >= 88)[1] for k, _ in have}
    f = lambda k, m: "-- & --" if m not in T[k]["region"] else (lambda s: f"\\textbf{{{s}}}" if best[k] == m else s)(
        f"{T[k]['region'][m]['size'][0]:.2f}") + f" & {T[k]['region'][m]['coverage'][0]:.1f}"
    short = {"Empirical copula": "Copula", "Minimum volume": "Min.\\ volume", "CoCoNet spline": "Spline", "CoCoNet ICNN, $S_{\\mathrm{M}}$": "ICNN, $S_{\\mathrm{M}}$ (ours)",
             "Absolute residual": "Abs.\\ residual", "Global ellipsoid": "Global ellips.", "Local ellipsoid": "Local ellips."}
    lines = ["\\begin{tabular}{@{}l" + "rr" * len(have) + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n.replace('Skin lesion', 'Skin')}}}" for _, n in have) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(have))),
             "Method" + " & Size & Cov." * len(have) + " \\\\", "\\midrule"]
    for m, n in REGIONS:
        name = n.split("~")[0]
        name = short.get(name, name) + ("~" + n.split("~")[1] if "~" in n else "")
        lines += ["\\midrule"] * (m == "icnn") + [f"{name} & " + " & ".join(f(k, m) for k, _ in have) + " \\\\"]
    write("regions", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(have))


def joint():
    T = {k: load(k) for k, _ in DATA}
    lines = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
             "Data & Guarantee & Cov. & Band & $V^{1/q}$ & Index \\\\", "\\midrule"]
    plain = lambda v, best=False, d=1: (lambda s: f"\\textbf{{{s}}}" if best else s)(f"{v[0]:.{d}f}")
    first = True
    for k, n in DATA:
        if not T[k] or "joint" not in T[k]:
            continue
        J = T[k]["joint"]
        # bold: the smallest value among the reports that guarantee the contour and the measurements
        full = [m for m in (("separate", "tuned", "joint") if k == "camus" else ("band_only", "separate", "tuned", "joint"))
                if show(k, m, J) and J[m]["coverage"][0] >= 88]
        top = {s: min(full, key=lambda m: J[m][s][0]) for s in ("width", "region", "index_len") if full and s in J["joint"]}
        if not first:
            lines.append("\\addlinespace")
        first = False
        for i, (m, t) in enumerate([x for x in JOINT if show(k, x[0], J)]):
            r = J[m]
            cov = r["coverage"][0]
            if m == "tuned":
                t = f"Separate, $\\alpha_{{\\mathrm{{B}}}}={100 * budget(k):.0f}\\,\\%$"
            c = [f"{cov:.1f}", plain(r["width"], m == top.get("width")) if "width" in r else "--",
                 plain(r["region"], m == top.get("region"), 2),
                 plain(r["index_len"], m == top.get("index_len")) if "index_len" in r else "--"]
            if m == "band_only" and k == "camus":                  # no valid bound for Simpson volumes
                c[2] = c[3] = "--"
            if m == "marginal":
                c[1] = "--"
            lines.append((n.replace("Skin lesion", "Skin") if i == 0 else "") + f" & {t} & " + " & ".join(c) + " \\\\")  # one column wide
        r = J["marginal"]
        if "own_index_len" in r:                                   # the index alone: no contour, no measurements
            lines.append(f" & Index alone & {r['own_index_cov'][0]:.1f} & -- & -- & {plain(r['own_index_len'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("joint", "\n".join(lines), not first)


def paired():
    """Reduction in size with our score, in %, with the 95% bootstrap interval over units."""
    T = {k: load(k) for k, _ in DATA}
    have = [(k, n) for k, n in DATA if T[k] and "paired" in T[k]]

    def entry(k, sec, m):
        r = T[k]["paired"].get(sec, {}).get(m)
        num = lambda x: f"{x:.{1 if abs(x) < 0.5 else 0}f}".replace("-", "$-$")      # keep the sign of small values
        return f"{num(r['reduction'][0])} [{num(r['lo'][0])}, {num(r['hi'][0])}]" if r else "--"
    lines = ["\\begin{tabular}{@{}l" + "c" * len(have) + "@{}}", "\\toprule",
             "Compared with & " + " & ".join(n for _, n in have) + " \\\\", "\\midrule"]
    for title, sec, ms in (("Width of the learned band", "band", BANDS[1:-1] + [("constant", "Ours, no image dependence")]), ("Size of the ICNN region", "region", REGIONS[:-1]),
                           ("One threshold instead of two at $\\alpha/2$", "joint", [("width", "Band width"), ("region", "Measurement region")]),
                           ("One threshold instead of two with a tuned split", "joint_tuned", [("width", "Band width"), ("region", "Measurement region")])):
        rows = [f"\\quad {n} & " + " & ".join(entry(k, sec, m) for k, _ in have) + " \\\\" for m, n in ms if m != "copula"]
        lines += [f"\\multicolumn{{{1 + len(have)}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\", *rows, "\\addlinespace"]
    lines[-1:] = ["\\bottomrule", "\\end{tabular}"]
    write("paired", "\n".join(lines), bool(have))


def shift():
    """Coverage and width when the test population is not the calibration population."""
    names = {"polyp": "Polyp: two seen $\\to$ three unseen sources", "camus": "Echo: good or medium $\\to$ poor quality"}
    lines = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
             " & \\multicolumn{2}{c}{Same} & \\multicolumn{2}{c}{Moved} & \\multicolumn{2}{c}{Recalibrated} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}", "Method" + " & Cov. & Width" * 3 + " \\\\"]
    for k, n in names.items():
        S = (load(k) or {}).get("shift")
        if not S:
            continue
        lines += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{n}}}}} \\\\"]
        lines += [f"{t.split('~')[0]} & " + " & ".join(f"{S[m][c]['coverage'][0]:.1f} & {S[m][c]['width'][0]:.1f}" for c in ("same", "moved", "again")) + " \\\\"
                  for m, t in BANDS if m in S]
    write("s_shift", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), "\\midrule" in lines)


def s_levels():
    """Supplement: width of every band at three target levels."""
    T = {k: load(k) for k, _ in DATA}
    have = [(k, n) for k, n in DATA if T[k]]
    get = lambda k, m, a: (T[k]["band"] if a == "0.1" else T[k]["band_levels"][a]).get(m)
    rows, levels = BANDS[:-1] + ABLATION[:-1] + BANDS[-1:], ("0.2", "0.1", "0.05")
    best = {(k, a): min((get(k, m, a)["width"][0], m) for m, _ in rows if get(k, m, a))[1] for k, _ in have for a in levels}
    f = lambda k, m, a: "--" if not get(k, m, a) else (lambda s: f"\\textbf{{{s}}}" if best[k, a] == m else s)(f"{get(k, m, a)['width'][0]:.1f}")
    lines = ["\\begin{tabular}{@{}l" + "ccc" * len(have) + "@{}}", "\\toprule", " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in have) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(have))), "Target coverage (\\%)" + " & 80 & 90 & 95" * len(have) + " \\\\", "\\midrule"]
    for m, n in rows:
        lines += ["\\midrule"] * (m in ("full", "constant")) + [f"{n} & " + " & ".join(f(k, m, a) for k, _ in have for a in levels) + " \\\\"]
    write("s_levels", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(have))


LENGTHS = {"polyp": "equivalent diameter, longest extent, smallest caliper (\\% of the image side)", "isic": "equivalent diameter, longest extent, smallest caliper (\\% of the image side)",
           "camus": "EDV, ESV, left atrial volume, epicardial volume (mL)", "refuge": "height of disc, height of cup, root of disc area, root of cup area (\\% of the image height)"}


def s_joint():
    """Supplement: the reports with their spread and the range of every single measurement."""
    lines, any_ = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule", "Guarantee & Cov.\\ (\\%) & Band (px) & $V^{1/q}$ & \\multicolumn{4}{c}{Range of each measurement} \\\\"], False
    for k, n in DATA:
        T = load(k)
        if not T or "joint" not in T:
            continue
        any_ = True
        lines += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{n}:}} {LENGTHS[k]}}} \\\\"]
        for m, t in [x for x in JOINT if show(k, x[0], T["joint"])]:
            r = T["joint"][m]
            hide = m == "band_only" and k == "camus"                      # the band gives no valid bound on Simpson volumes
            L = [v for q, v in r.items() if q.startswith("len_") and not q.endswith("_dir")]
            c = [cell(r["coverage"]), cell(r["width"]) if "width" in r else "--", "--" if hide else cell(r["region"], d=2)]
            c += ["--" if hide else f"{v[0]:.1f}" for v in L] + [""] * (4 - len(L))
            lines.append(f"{t} & " + " & ".join(c) + " \\\\")
    write("s_joint", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), any_)

def best_fixed(T):
    """The fixed construction with the smallest mean width among those that keep 88 % coverage."""
    B = T["band"]
    ok = {m: B[m]["width"][0] for m in ("threshold", "margin", "scaled_margin", "mixed") if B[m]["coverage"][0] >= 88}
    return min(ok, key=ok.get)


NICE = {"threshold": "probability", "margin": "margin", "scaled_margin": "scaled margin", "mixed": "mixed"}
num = lambda x, d=1: f"{x:.{d}f}".replace("-", "$-$")
ci = lambda r: f"{num(r['reduction'][0])} [{num(r['lo'][0], 0)}, {num(r['hi'][0], 0)}]"


def s_index():
    """Supplement: certified index ranges against the former directional search."""
    lines = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", " & & \\multicolumn{2}{c}{Mean length} & \\multicolumn{2}{c}{Coverage of the index (\\%)} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}", "Data & Report & Certified & Search & Certified & Search \\\\"]
    any_ = False
    for k, n in (("camus", "Echo, EF (points)"), ("refuge", "Fundus, vCDR ($\\times100$)")):
        J = (load(k) or {}).get("joint")
        if not J or "index_len_dir" not in J["joint"]:
            continue
        any_ = True
        lines.append("\\midrule")
        for i, (m, lab) in enumerate([x for x in JOINT if x[0] in ("separate", "tuned", "joint") and show(k, x[0], J)]):
            r = J[m]
            lines.append(f"{n if i == 0 else ''} & {lab} & {r['index_len'][0]:.1f} & {r['index_len_dir'][0]:.1f} & {r['index_cov'][0]:.1f} & {r['index_cov_dir'][0]:.1f} \\\\")
    write("s_index", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), any_)


def s_precision():
    """Supplement: how precise the index ranges are, and how often they straddle a decision level."""
    lev = {"camus": ("40", "50"), "refuge": ("60", "70")}
    lines = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
             " & & \\multicolumn{3}{c}{Length} & \\multicolumn{2}{c}{Contains (\\%)} & \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}", "Report & Cov.\\ (\\%) & Mean & Median & IQR & \\multicolumn{2}{c}{level} & Guarantee \\\\"]
    any_ = False
    for k, n in (("camus", "Echo: EF in points; levels 40 and 50\\,\\%"), ("refuge", "Fundus: vCDR $\\times100$; levels 0.6 and 0.7")):
        J = (load(k) or {}).get("joint")
        if not J or "index_median" not in J["joint"]:
            continue
        any_ = True
        a, b = lev[k]
        lines += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{n}}}}} \\\\"]
        rows = [x for x in JOINT if show(k, x[0], J) and not (k == "camus" and x[0] == "band_only")]
        what = {"marginal": "measurements", "band_only": "contour, measurements", "separate": "all", "tuned": "all", "joint": "all"}
        for m, lab in rows:
            r = J[m]
            lines.append(f"{lab} & {r['index_cov'][0]:.1f} & {r['index_len'][0]:.1f} & {r['index_median'][0]:.1f} & "
                         f"{r['index_q1'][0]:.0f}--{r['index_q3'][0]:.0f} & {r['cross_' + a][0]:.0f} & {r['cross_' + b][0]:.0f} & {what[m]} \\\\")
        r = J["marginal"]
        lines.append(f"Index alone & {r['own_index_cov'][0]:.1f} & {r['own_index_len'][0]:.1f} & {r['own_index_median'][0]:.1f} & "
                     f"{r['own_index_q1'][0]:.0f}--{r['own_index_q3'][0]:.0f} & {r['own_cross_' + a][0]:.0f} & {r['own_cross_' + b][0]:.0f} & index only \\\\")
    write("s_precision", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), any_)


def s_subsets():
    """Supplement: polyp bands on subsets of the held-out images, calibrated and tested within each subset."""
    T = load("polyp")
    if not T or "subsets" not in T:
        return write("s_subsets", "", False)
    rows = [("all", "All held-out images"), ("no_clinicdb", "Without CVC-ClinicDB"), ("unseen", "Three unseen sources"),
            ("CVC-ColonDB", "\\quad CVC-ColonDB"), ("CVC-300", "\\quad CVC-300"), ("ETIS-LaribPolypDB", "\\quad ETIS")]
    ms = [("margin", "Margin"), ("scaled_margin", "Scaled margin"), ("mixed", "Mixed"), ("full", "Learned")]
    lines = ["\\begin{tabular}{@{}lr" + "cc" * len(ms) + "c@{}}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in ms) + " & Narrower than \\\\",
             "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(ms))),
             "Images & $n$" + " & Cov. & Width" * len(ms) + " & best fixed (\\%) \\\\", "\\midrule"]
    for key, lab in rows:
        if key == "all":
            B, P, n = T["band"], T["paired"]["band"], json.loads((RES / "conformal" / "polyp" / "info.json").read_text())["nH"]
        else:
            S = T["subsets"][key]
            B, P, n = S["bands"], S.get("paired"), int(S["n"][0])
        ok = {m: B[m]["width"][0] for m, _ in ms[:-1] if B[m]["coverage"][0] >= 88}
        best = min(ok, key=ok.get)
        red = ci(P[best]) if P else num(100 * (1 - B["full"]["width"][0] / B[best]["width"][0]))
        lines.append(f"{lab} & {n} & " + " & ".join(f"{B[m]['coverage'][0]:.1f} & {B[m]['width'][0]:.1f}" for m, _ in ms) + f" & {red} ({NICE[best]}) \\\\")
    write("s_subsets", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]))


def s_measures():
    """Supplement: the gain of the learned band under other measures of size, against the same comparator."""
    have = [(k, n) for k, n in DATA if load(k)]
    lines = ["\\begin{tabular}{@{}l" + "c" * len(have) + "@{}}", "\\toprule", "Measure & " + " & ".join(n for _, n in have) + " \\\\",
             "\\midrule", "Fixed comparator & " + " & ".join(NICE[best_fixed(load(k))] for k, _ in have) + " \\\\", "\\midrule"]
    for sec, lab in (("band", "Mean width, contour of at least 17.7\\,px"), ("band_raw", "Mean width, uncorrected"),
                     ("band_median", "Median width"), ("band_area", "Mean band area")):
        lines.append(f"{lab} & " + " & ".join(ci(load(k)["paired"][sec][best_fixed(load(k))]) for k, _ in have) + " \\\\")
    lines += ["\\midrule", "Units at the floor / empty predictions & " + " & ".join(
        f"{load(k)['floor']['floored'][0]:.0f} / {load(k)['floor']['empty'][0]:.0f}" for k, _ in have) + " \\\\"]
    write("s_measures", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(have))



def s_diag():
    """Supplement: how the learned scores carry over from development to held-out units."""
    W = {k: json.loads(f.read_text()) for k, _ in DATA if (f := RES / "conformal" / k / "diagnosis.json").exists()}
    have = [(k, n) for k, n in DATA if k in W]
    g = lambda k, a, b, d: f"{W[k][a][b][0]:.{d}f}".replace("-", "$-$") if a in W[k] else "--"
    rows = [("\\emph{Units missed at $\\tau=1$ (\\%), trained for 10}", None),
            ("\\quad Learned band, development, out of fold", ("fit_full", "oof_miss", 1)), ("\\quad Learned band, held-out", ("fit_full", "held_miss", 1)),
            ("\\quad No image dependence, development, out of fold", ("fit_constant", "oof_miss", 1)), ("\\quad No image dependence, held-out", ("fit_constant", "held_miss", 1)),
            ("\\emph{Mean threshold $\\hat\\tau$ at 90\\,\\%}", None), ("\\quad Learned band", ("fit_full", "tau90", 2)), ("\\quad No image dependence", ("fit_constant", "tau90", 2)),
            ("\\emph{90\\,\\% quantiles, development / held-out}", None), ("\\quad Band score $S_{\\mathrm{B}}$", ("band", 1)), ("\\quad Region score $S_{\\mathrm{M}}/\\kappa$", ("meas", 1)),
            ("\\quad Norm of the standardized measurement errors", ("error", 1)),
            ("\\emph{Rank correlation of learned width and Dice}", ("width", "spearman", 2))]
    lines = ["\\begin{tabular}{@{}l" + "c" * len(have) + "@{}}", "\\toprule", " & " + " & ".join(n for _, n in have) + " \\\\", "\\midrule"]
    for t, q in rows:
        v = [""] * len(have) if q is None else [g(k, *q) if len(q) == 3 else f"{g(k, 'balance', q[0] + '_dev', q[1])} / {g(k, 'balance', q[0] + '_held', q[1])}" for k, _ in have]
        lines.append(f"{t} & " + " & ".join(v) + " \\\\")
    write("s_diag", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(have))


def s_calib():
    """Supplement: coverage as a function of the number of calibration cases, and our splits against the theory.
    Given the calibration set the coverage follows Beta(k, n + 1 - k); on a test set of m further cases the number
    of covered ones is beta-binomial, so the spread over random splits is known in advance."""
    from scipy.stats import beta, betabinom
    lines = ["\\begin{tabular}{@{}rrccc@{}}", "\\toprule", "$n$ & $k$ & Mean (\\%) & SD (points) & 90\\,\\% of calibrations (\\%) \\\\", "\\midrule"]
    for n in (20, 50, 100, 200, 400, 1000):
        k = math.ceil((n + 1) * 0.9 - 1e-9)
        d = beta(k, n + 1 - k)
        lines.append(f"{n} & {k} & {100 * d.mean():.1f} & {100 * d.std():.1f} & {100 * d.ppf(0.05):.1f} to {100 * d.ppf(0.95):.1f} \\\\")
    write("s_calib", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]))
    lines, any_ = ["\\begin{tabular}{@{}lrrcc@{}}", "\\toprule", " & & & \\multicolumn{2}{c}{Coverage, mean $\\pm$ SD (\\%)} \\\\", "\\cmidrule(l){4-5}", "Data & $n$ & $m$ & Theory & Observed \\\\", "\\midrule"], False
    for name, label in DATA:
        T, f = load(name), RES / "conformal" / name / "info.json"
        if T and f.exists():
            any_, N = True, json.loads(f.read_text())["nH"]
            n = round(0.5 * N)
            m, k, r = N - n, math.ceil((n + 1) * 0.9 - 1e-9), T["band"]["full"]["coverage"]
            d = betabinom(m, k, n + 1 - k)
            lines.append(f"{label} & {n} & {m} & ${100 * d.mean() / m:.1f}\\pm{100 * d.std() / m:.1f}$ & ${r[0]:.1f}\\pm{r[1]:.1f}$ \\\\")
    write("s_splits", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), any_)


def s_width():
    """Supplement: the same bands described by the median width and by their area."""
    T = {k: load(k) for k, _ in DATA}
    have = [(k, n) for k, n in DATA if T[k]]
    raw = [k for k, _ in have if any(abs(r["width_raw"][0] - r["width"][0]) > 0.05 for r in T[k]["band"].values())]
    span = {k: 3 if k in raw else 2 for k, _ in have}
    lines, rule, c = ["\\begin{tabular}{@{}l" + "".join("c" * span[k] for k, _ in have) + "@{}}", "\\toprule"], "", 2
    for k, _ in have:
        rule, c = rule + f"\\cmidrule(lr){{{c}-{c + span[k] - 1}}}", c + span[k]
    lines += [" & " + " & ".join(f"\\multicolumn{{{span[k]}}}{{c}}{{{n}}}" for k, n in have) + " \\\\", rule,
              "Method & " + " & ".join("Median & Area" + " & Uncorr." * (k in raw) for k, _ in have) + " \\\\", "\\midrule"]
    for m, n in BANDS[:-1] + ABLATION[:-1] + BANDS[-1:]:
        row = []
        for k, _ in have:
            r = T[k]["band"].get(m)
            row += ["--"] * span[k] if not r else [f"{r['median'][0]:.1f}", f"{r['area'][0]:.0f}"] + [f"{r['width_raw'][0]:.1f}"] * (k in raw)
        lines += ["\\midrule"] * (m in ("full", "constant")) + [f"{n} & " + " & ".join(row) + " \\\\"]
    write("s_width", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(have))


def s_chosen():
    """Supplement: what was chosen on the development data, read from the logs of the runs."""
    L = {k: f.read_text(encoding="utf-8", errors="replace").replace("\x00", "") for k, _ in DATA if (f := RES.parent / "logs" / f"conf_{k}.log").exists()}
    have = [(k, n) for k, n in DATA if k in L and "kappa = " in L[k]]

    def info(k, m):
        return ast.literal_eval(re.search(rf"  {m}: \d+s (\{{.*\}})", L[k])[1])
    step = lambda k: {"const": "image", "size": "object"}[re.search(r"'full': .* -> (\w+)", L[k])[1]]
    pair = lambda t: ", ".join(f"{v:g}" for v in t)
    rows = [("Growth step $s$ of the band, share of", step), ("$\\kappa$", lambda k: re.search(r"kappa = ([\d.]+)", L[k])[1]),
            ("Tuned split: share $\\alpha_{\\mathrm{B}}$ of the band (\\%)", lambda k: f"{100 * budget(k):.0f}" if budget(k) else "--"),
            ("ICNN: weights of the miss and coverage terms", lambda k: pair(info(k, "icnn")["gamma"])),
            ("Spline: knots; weights", lambda k: f"{info(k, 'spline_l1')['knots']}; {pair(info(k, 'spline_l1')['gamma'])}"),
            ("Minimum volume: layers, exponent $p$", lambda k: f"{info(k, 'mvcs')['layers']}, {info(k, 'mvcs')['p']:.2f}"),
            ("Local ellipsoid: share of neighbors, local weight", lambda k: f"{info(k, 'local_ellipsoid')['fraction']:g}, {info(k, 'local_ellipsoid')['weight']:g}")]
    lines = ["\\begin{tabular}{@{}l" + "c" * len(have) + "@{}}", "\\toprule", " & " + " & ".join(n for _, n in have) + " \\\\", "\\midrule"]
    lines += [f"{t} & " + " & ".join(f(k) for k, _ in have) + " \\\\" for t, f in rows]
    write("s_chosen", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(have))


def s_accuracy():
    """Supplement: accuracy in more detail than in the paper."""
    a = acc("polyp")
    kinds = [("singleplain", "One network"), ("single", "One network, averaged views"), ("ens", "Five networks, averaged views")]
    ci = lambda v: f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"
    lines = ["\\begin{tabular}{@{}lr" + "cc" * 3 + "@{}}", "\\toprule", " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in kinds) + " \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}", "Source & Images" + " & Dice & IoU" * 3 + " \\\\", "\\midrule"]
    for s in SETS:
        if f"ens/{s}/mDice" in a:
            lines.append(f"{s} & {a[f'ens/{s}/mDice'][3]} & " + " & ".join(f"{ci(a[f'{k}/{s}/mDice'])} & {100 * a[f'{k}/{s}/mIoU'][0]:.1f}" for k, _ in kinds) + " \\\\")
    write("s_acc_polyp", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(a))
    o, h = acc("camus_official"), acc("camus")
    lines = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule", " & & \\multicolumn{3}{c}{Official test set, 50 patients} & \\multicolumn{3}{c}{Our held-out set, 200 patients} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}", "Structure & Phase" + " & Dice (\\%) & HD (mm) & MAD (mm)" * 2 + " \\\\", "\\midrule"]
    if o and h:
        for s, n in (("endo", "Endocardium"), ("epi", "Epicardium"), ("LA", "Left atrium")):
            for p in ("ED", "ES"):
                f = lambda d, k: f"{100 * d[f'{k}/{s}/{p}/Dice'][0]:.1f} & {d[f'{k}/{s}/{p}/HD'][0]:.1f} & {d[f'{k}/{s}/{p}/MAD'][0]:.1f}"
                lines.append(f"{n if p == 'ED' else ''} & {p} & {f(o, 'singleplain')} & {f(h, 'ens')} \\\\")
        lines += ["\\midrule", " & & \\multicolumn{3}{c}{MAE; correlation; bias} & \\multicolumn{3}{c}{MAE; correlation; bias} \\\\"]
        for q, n in (("EDV", "EDV (mL)"), ("ESV", "ESV (mL)"), ("EF", "EF (points)")):
            f = lambda d, k: f"\\multicolumn{{3}}{{c}}{{{d[f'{k}/{q}/abs_error'][0]:.1f}; {d[f'{k}/{q}/corr_bias'][0]:.3f}; ${d[f'{k}/{q}/corr_bias'][1]:+.1f}$}}"
            lines.append(f"{n} & & {f(o, 'singleplain')} & {f(h, 'ens')} \\\\")
    write("s_acc_echo", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]), bool(o and h))


# mean Dice on the PraNet benchmark: Kvasir, ClinicDB, ColonDB, CVC-300, ETIS (training on the same 1450 images)
POLYP_PUB = [
    ("Polyp-PVT~\\cite{dong2023polyppvt}, 2023", [91.7, 93.7, 80.8, 90.0, 78.7]),          # same tables and the original paper
    ("CTNet~\\cite{xiao2024ctnet}$^{\\P}$, 2024", [91.7, 93.6, 81.3, 90.8, 81.0]),        # values as reported in the WACV 2026 paper
    ("SAM-Mamba~\\cite{dutta2024sammamba}, 2025", [92.4, 94.2, 85.3, 92.0, 84.8]),         # WACV 2026 paper
    ("EMCADNet+DiFoM~\\cite{agnihotri2026distill}, 2026", [90.9, 95.8, 77.6, 88.9, 75.9]),
    ("SD-SAM~\\cite{yang2026sdsam}, 2026", [94.5, 94.5, 78.1, 91.3, None]),                # MICCAI 2026, Table 1
]
SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]


def polyp():
    a = acc("polyp")
    rows = [(n, v) for n, v in POLYP_PUB]
    ours = [(n, [100 * a[f"{k}/{s}/mDice"][0] if f"{k}/{s}/mDice" in a else None for s in SETS])
            for k, n in (("singleplain", "Ours, one network"), ("ens", "Ours, five networks"))]
    best = [max(v[i] for _, v in rows + ours if v[i] is not None) for i in range(5)]
    f = lambda v, i: "--" if v is None else (f"\\textbf{{{v:.1f}}}" if abs(v - best[i]) < 0.05 else f"{v:.1f}")
    body = [f"{n} & " + " & ".join(f(x, i) for i, x in enumerate(v)) + " \\\\" for n, v in rows]
    body += ["\\midrule"] + [f"{n} & " + " & ".join(f(x, i) for i, x in enumerate(v)) + " \\\\" for n, v in ours]
    write("acc_polyp", "\n".join(["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
                                  " & \\multicolumn{2}{c}{seen sources} & \\multicolumn{3}{c}{unseen sources} \\\\",
                                  "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}",
                                  "Polyp, Dice & Kvasir & ClinicDB & ColonDB & CVC-300 & ETIS \\\\", "\\midrule", *body,
                                  "\\bottomrule", "\\end{tabular}"]))


# Ling et al., FIMH 2023, Tables 2-3 (rows CS/CS): LV endocardium Dice ED, ES; Hausdorff ED, ES (mm); EF corr., MAE (%)
CAMUS_PUB = [("nnU-Net 2D~\\cite{ling2023extraction}", [".952", ".935", "4.3", "4.2", ".857", "4.7"]),
             ("CLAS~\\cite{ling2023extraction}", [".947", ".929", "4.6", "4.6", ".926", "4.0"]),
             ("GUDU~\\cite{ling2023extraction}", [".946", ".929", "4.7", "4.7", ".897", "4.0"])]


def camus():
    a, b = acc("camus_official"), acc("camus")
    z = lambda v: f"{v:.3f}".lstrip("0")

    def ours(t, k):
        if f"{k}/EF/abs_error" not in t:
            return None
        return [z(t[f"{k}/endo/ED/Dice"][0]), z(t[f"{k}/endo/ES/Dice"][0]), f"{t[f'{k}/endo/ED/HD'][0]:.1f}",
                f"{t[f'{k}/endo/ES/HD'][0]:.1f}", z(t[f"{k}/EF/corr_bias"][0]), f"{t[f'{k}/EF/abs_error'][0]:.1f}"]
    rows = [(n, ours(t, k)) for n, t, k in (("Ours, one network", a, "singleplain"), ("Ours$^{\\S}$, five networks", b, "ens"))]
    body = [f"{n} & " + " & ".join(v) + " \\\\" for n, v in CAMUS_PUB] + ["\\midrule"]
    body += [f"{n} & " + " & ".join(v or ["--"] * 6) + " \\\\" for n, v in rows]
    write("acc_camus", "\n".join(["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
                                  " & \\multicolumn{2}{c}{Dice} & \\multicolumn{2}{c}{HD (mm)} & \\multicolumn{2}{c}{EF} \\\\",
                                  "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
                                  "Echo & ED & ES & ED & ES & corr. & MAE \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]), any(v for _, v in rows))


# ISIC 2018 Task 1, official 1000 test images: Dice, Jaccard, thresholded Jaccard
ISIC_PUB = [("Challenge winner~\\cite{codella2019isic}, 2018", [None, 83.8, 80.2]),              # arXiv 1902.03368, Table 1
            ("Mamba-SUDS~\\cite{ionete2026mambasuds}, 2026", [None, 80.8, None]),                 # text of the paper, mean of 3 seeds
            ("MDSkin-Net$^{\\ast}$~\\cite{li2026mdskin}, 2026", [88.8, 81.3, None])]              # Table III, trained on ISIC 2017
# REFUGE, official 400 test images: disc Dice, cup Dice, mean absolute error of the vertical cup-to-disc ratio
REFUGE_PUB = [("CUHKMED~\\cite{orlando2020refuge}, 2018", [96.0, 88.3, .045]),                    # challenge paper, segmentation table
              ("Masker~\\cite{orlando2020refuge}, 2018", [94.6, 88.4, .041]),
              ("nnU-Net~\\cite{yu2025fundusam}, 2024", [94.7, 84.9, None]),                       # FunduSAM paper, Table I
              ("FunduSAM~\\cite{yu2025fundusam}, 2024", [96.1, 86.7, None]),
              ("SAMURAI$^{\\dagger}$~\\cite{perez2026samurai}, 2026", [96.6, 92.0, None])]         # Table 2, nine training sets


def accuracy_table(name, head, pub, ours, digits, low=(), skip=0):
    """Published rows above ours; the best value of a column is bold (rows with extra training data count)."""
    cols = range(len(digits))
    best = [(min if i in low else max)([round(v[i], digits[i]) for _, v in pub + ours if v[i] is not None] or [None]) for i in cols]

    def f(v, i):
        if v is None:
            return "--"
        s = f"{v:.{digits[i]}f}"
        return f"\\textbf{{{s}}}" if round(v, digits[i]) == best[i] else s
    row = lambda r: f"{r[0]} & " + " & ".join(f(v, i) for i, v in enumerate(r[1])) + " \\\\"
    write(name, "\n".join(["\\begin{tabular}{@{}l" + "c" * len(digits) + "@{}}", "\\toprule", head + " \\\\", "\\midrule",
                           *map(row, pub), "\\midrule", *map(row, ours), "\\bottomrule", "\\end{tabular}"]), bool(ours))


def isic():
    a = acc("isic")
    ours = [(n, [100 * a[f"{k}/{c}"][0] for c in ("Dice", "Jaccard", "ThresholdedJaccard")])
            for k, n in (("singleplain", "Ours, one network"), ("ens", "Ours, three networks")) if f"{k}/Dice" in a]
    accuracy_table("acc_isic", "Skin lesion & Dice & Jaccard & Thr.\\ Jaccard", ISIC_PUB, ours, (1, 1, 1))


def refuge():
    a, b = acc("refuge_official"), acc("refuge")
    ours = [(n, [100 * t[f"{k}/disc/Dice"][0], 100 * t[f"{k}/cup/Dice"][0], t[f"{k}/vCDR/abs_error"][0]])
            for t, k, n in ((a, "singleplain", "Ours, one network"), (b, "ens", "Ours$^{\\ddagger}$, five networks")) if f"{k}/disc/Dice" in t]
    accuracy_table("acc_refuge", "Fundus & Disc Dice & Cup Dice & vCDR error", REFUGE_PUB, ours, (1, 1, 3), low=(2,))


def numbers():
    """Every stored value as a TeX macro, \\res{key}, so that the text quotes the files and nothing else.
    Keys: <data>.<section>.<method>.<quantity>; 'sd.' in front gives the deviation over the splits."""
    out = ["% generated by make_tables.py"]
    put = lambda k, v: out.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v.replace('-', '$-$') if v[1:2].isdigit() else v}}}")

    def walk(prefix, d):
        for k, v in d.items():
            key = f"{prefix}.{k}".replace("_", "-").replace(" ", "-")
            if isinstance(v, dict):
                walk(key, v)
            else:
                small = any(s in key for s in ("region", "len-eq", "len-m")) and "coverage" not in key and ".paired." not in key and abs(v[0]) < 10
                put(key, f"{v[0]:.{2 if small else 1}f}"), put("sd." + key, f"{v[1]:.{2 if small else 1}f}")
    for k, _ in DATA:
        T = load(k)
        if not T:
            continue
        walk(k, T)
        f = RES / "conformal" / k / "diagnosis.json"
        if f.exists():
            walk(f"{k}.why", json.loads(f.read_text()))
        B = T["band"]
        others = {m: B[m]["width"][0] for m in ("threshold", "margin", "scaled_margin", "mixed") if B[m]["coverage"][0] >= 88}
        m = min(others, key=others.get)
        put(f"{k}.gain.best", {"threshold": "probability", "margin": "margin", "scaled_margin": "scaled margin", "mixed": "mixed"}[m])
        put(f"{k}.gain.bestwidth", f"{others[m]:.1f}")
        put(f"{k}.gain.best-pct", f"{100 * (1 - B['full']['width'][0] / others[m]):.0f}")
        put(f"{k}.gain.margin-pct", f"{100 * (1 - B['full']['width'][0] / B['margin']['width'][0]):.0f}")
        if "joint" in T:
            J = T["joint"]
            put(f"{k}.gain.joint-width-pct", f"{100 * (1 - J['joint']['width'][0] / J['separate']['width'][0]):.0f}")
            put(f"{k}.gain.joint-region-pct", f"{100 * (1 - J['joint']['region'][0] / J['separate']['region'][0]):.0f}")
            if "index_len" in J["joint"]:
                put(f"{k}.gain.index-box-pct", f"{100 * (1 - J['joint']['index_len'][0] / J['marginal']['index_len'][0]):.0f}")
        if budget(k) is not None:
            put(f"{k}.budget.alpha-band", f"{100 * budget(k):.0f}")
        put(f"{k}.gain.best-red", f"{T['paired']['band'][m]['reduction'][0]:.1f}")
        if "joint_tuned" in T["paired"]:                  # the same as a positive number, "larger by"
            put(f"{k}.gain.tuned-region-larger", f"{-T['paired']['joint_tuned']['region']['reduction'][0]:.1f}")
            put(f"{k}.gain.tuned-width-larger", f"{-T['paired']['joint_tuned']['width']['reduction'][0]:.1f}")
            put(f"{k}.gain.joint-width-larger", f"{-T['paired']['joint']['width']['reduction'][0]:.1f}")
    f = RES / "conformal" / "polyp" / "duplicates.json"
    if f.exists():                                     # near-duplicate audit of the polyp images
        for src, d in json.loads(f.read_text()).items():
            for q, v in d.items():
                key = f"polyp.dup.{src}.{q}".replace("_", "-")
                put(key, f"{100 * v:.0f}" if any(s in q for s in ("above", "le2", "share")) else f"{v:.0f}" if q in ("n", "kvasir", "clinicdb") or "gap" in q else f"{v:.3f}")
    if load("camus_ef"):                               # EF as a fifth coordinate, added after the main results
        walk("camus-ef", load("camus_ef"))
    EX, GAP = [], []                                   # how far the certified ranges exceed values attained in the region
    for k in ("polyp", "isic", "camus", "refuge"):
        f = RES / "conformal" / k / "certified.npz"
        if not f.exists():
            continue
        z = np.load(f)
        GAP.append(float(z["gap"]))
        for tag in [n[4:] for n in z.files if n.startswith("lev_")]:
            if f"rhi_{tag}" not in z.files:
                continue
            lo, hi, li, hn = (z[f"{e}_{tag}"] for e in ("rlo", "rhi", "rlo_in", "rhi_in"))
            if k == "camus":                           # EF = 1 - ESV / EDV
                lo, hi, li, hn = 1 - hi, 1 - lo, 1 - hn, 1 - li
            fin = np.isfinite(lo) & np.isfinite(hi)    # unbounded ranges are all of [0, 1] either way
            c = lambda v: np.clip(v, 0, 1)
            EX.append(100 * ((c(hi) - c(lo)) - (c(hn) - c(li)))[fin])
    if EX:
        ex = np.concatenate(EX)
        put("certify.excess-mean", f"{math.ceil(1000 * ex.mean()) / 1000:.3f}")
        put("certify.excess-max", f"{math.ceil(100 * ex.max()) / 100:.2f}")
        put("certify.gap", f"\\ensuremath{{10^{{{math.ceil(math.log10(max(max(GAP), 1e-300)))}}}}}")
    V = [json.loads(f.read_text()) for f in sorted((RES / "conformal").glob("*/verify_cert.json"))]
    if V:                                              # the independent check of the certified ranges (verify_cert.py)
        bad = [v["name"] for v in V if not v["pass"]]
        assert not bad, f"verify_cert.py failed for {bad}: the certified ranges must not be reported"

        def sci(x):
            m, e = f"{x:.1e}".split("e")
            return f"\\ensuremath{{{m}\\cdot10^{{{int(e)}}}}}"
        put("certify.verify-sets", str(len(V)))
        put("certify.verify-pairs", str(min(v["pairs"] for v in V)))
        put("certify.verify-problems", str(sum(v["problems"] for v in V)))
        put("certify.verify-eig", sci(min(v["convexity_min_eigenvalue"] for v in V)))
        put("certify.verify-margin", sci(max(v["optimum_margin_max"] for v in V)))
        put("certify.verify-rounding", sci(max(max(v["rounding_all_units_rel_max"], v["rounding_rel_max"]) for v in V)))
        put("certify.verify-units", f"{sum(v['units_in_region'] for v in V):,}".replace(",", "\\,"))
        put("certify.slack", f"\\ensuremath{{10^{{{round(math.log10(V[0]['slack']))}}}}}")
    J = [load(k)["joint"]["joint"]["coverage"][0] for k, _ in DATA if load(k) and "joint" in load(k)]
    put("joint.cov-min", f"{min(J):.1f}"), put("joint.cov-max", f"{max(J):.1f}")
    C = [r["coverage"][0] for k, _ in DATA if load(k) for r in load(k)["region"].values()]
    put("region.cov-min", f"{min(C):.1f}"), put("region.cov-max", f"{max(C):.1f}")
    # largest shortfall of any band at any level, rounded up so that "at most" stays true
    S = [100 * (1 - float(a)) - r["coverage"][0] for k, _ in DATA if load(k)
         for a, L in {"0.1": load(k)["band"], **load(k)["band_levels"]}.items() for r in L.values()]
    put("band.shortfall", f"{math.ceil(10 * max(S) - 1e-9) / 10:.1f}")
    for name in ("polyp", "isic", "camus", "camus_official", "refuge", "refuge_official"):
        for k, v in acc(name).items():
            ratio = any(s in k for s in ("Dice", "IoU", "Jaccard"))
            put(f"acc.{name}.{k}".replace("_", "-").replace("/", "."), f"{100 * v[0]:.1f}" if ratio else f"{v[0]:.3f}" if abs(v[0]) < 1 else f"{v[0]:.1f}")
    (OUT / "numbers.tex").write_text("\n".join(out), encoding="utf-8")
    print(f"--- numbers: {len(out) - 1} values")


if __name__ == "__main__":
    for f in (bands, regions, joint, paired, polyp, camus, isic, refuge, shift, s_levels, s_joint, s_index, s_precision, s_subsets, s_measures,
              s_diag, s_calib, s_width, s_chosen, s_accuracy, numbers):
        f()
