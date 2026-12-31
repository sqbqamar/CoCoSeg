"""Turn the figure PDFs into PowerPoint slides made of native shapes, lines, pictures and text boxes.

    python paper/export_editable.py [figure ...]      ->  paper/editable/Figures_editable.pptx

One slide per figure, in the order of the paper, caption in the notes. Every curve, marker, band, box and label
can be moved, recoloured or retyped; photographs stay pictures. The same figures as SVG and PDF, and the plotted
values as CSV, are in paper/figures.
"""
import io
import math
import re
import sys
from pathlib import Path

import pymupdf
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
ORDER = ["workflow", "overview", "bands", "ef", "groups", "levels", "s_adapt", "s_failures"]
SUPP = {"levels", "s_adapt", "s_failures"}                               # figures of the Supplementary Material
SLIDE = (13.333, 7.5)                                                    # inches
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def segments(items):
    """Drawing commands of one path as polylines; curves are flattened."""
    out, cur = [], []
    for it in items:
        if it[0] == "l":
            pts = [it[1], it[2]]
        elif it[0] == "c":
            p0, p1, p2, p3 = it[1:5]
            k = 6
            pts = [p0 * (1 - s) ** 3 + p1 * (3 * s * (1 - s) ** 2) + p2 * (3 * s * s * (1 - s)) + p3 * s ** 3 for s in (i / k for i in range(k + 1))]
        elif it[0] == "re":
            r = it[1]
            pts = [r.tl, r.tr, r.br, r.bl, r.tl]
        elif it[0] == "qu":
            q = it[1]
            pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
        if cur and it[0] in "lc" and abs(cur[-1] - pts[0]) < 1e-3:
            cur += pts[1:]
        else:
            if cur:
                out.append(cur)
            cur = list(pts)
    return out + ([cur] if cur else [])


def clip_line(pts, r):
    """Parts of a polyline inside the rectangle r (Liang-Barsky per piece)."""
    out, cur = [], []
    for p, q in zip(pts, pts[1:]):
        d, t0, t1 = q - p, 0.0, 1.0
        for a, b in ((-d.x, p.x - r.x0), (d.x, r.x1 - p.x), (-d.y, p.y - r.y0), (d.y, r.y1 - p.y)):
            if abs(a) < 1e-9:
                if b < -1e-6:
                    t0, t1 = 1.0, 0.0
            elif a < 0:
                t0 = max(t0, b / a)
            else:
                t1 = min(t1, b / a)
        if t0 > t1:
            if cur:
                out.append(cur)
            cur = []
            continue
        a, b = p + d * t0, p + d * t1
        if not cur or abs(cur[-1] - a) > 1e-3:
            if cur:
                out.append(cur)
            cur = [a]
        cur.append(b)
    return out + ([cur] if len(cur) > 1 else [])


def clip_area(pts, r):
    """Polygon cut to the rectangle r (Sutherland-Hodgman)."""
    for f in (lambda p: p.x - r.x0, lambda p: r.x1 - p.x, lambda p: p.y - r.y0, lambda p: r.y1 - p.y):
        out = []
        for i, q in enumerate(pts):
            p = pts[i - 1]
            u, v = f(p), f(q)
            if (u < 0) != (v < 0):
                out.append(p + (q - p) * (u / (u - v)))
            if v >= 0:
                out.append(q)
        pts = out
        if not pts:
            return []
    return pts


class Slide:
    def __init__(self, prs, page, name):
        self.s = prs.slides.add_slide(prs.slide_layouts[6])
        w, h = page.rect.width, page.rect.height
        self.k = min((SLIDE[0] - 0.8) * 72 / w, (SLIDE[1] - 0.8) * 72 / h)
        self.dx, self.dy = (SLIDE[0] * 72 - self.k * w) / 2, (SLIDE[1] * 72 - self.k * h) / 2
        self.page, self.name, self.count = page, name, {}

    def x(self, v):
        return int(12700 * (self.dx + self.k * v))

    def y(self, v):
        return int(12700 * (self.dy + self.k * v))

    def label(self, shape, kind):
        self.count[kind] = self.count.get(kind, 0) + 1
        for style in shape._element.findall(qn("p:style")):              # theme shadow and theme colours
            shape._element.remove(style)
        shape.name = f"{kind} {self.count[kind]}"

    def style(self, shape, d):
        for part, colour, alpha in ((shape.fill if hasattr(shape, "fill") else None, d.get("fill"), d.get("fill_opacity")),
                                    (shape.line, d.get("color"), d.get("stroke_opacity"))):
            if part is None:
                continue
            f = part if part is not shape.line else part.fill
            if colour is None or (part is shape.line and "s" not in d["type"]) or (part is not shape.line and "f" not in d["type"]):
                f.background()
                continue
            f.solid()
            f.fore_color.rgb = RGBColor(*(round(255 * c) for c in colour))
            if alpha is not None and alpha < 0.999:
                c = f._xPr.find(qn("a:solidFill"))[0]
                c.append(c.makeelement(f"{{{A}}}alpha", {"val": str(round(1e5 * alpha))}))
        if "s" in d["type"] and d.get("color") is not None:
            shape.line.width = Emu(int(12700 * max(0.25, self.k * (d.get("width") or 0.5))))
            dash = re.search(r"\[\s*([\d.]+)", d.get("dashes") or "")
            if dash:
                ln = shape.line._get_or_add_ln()
                for old in ln.findall(qn("a:prstDash")):
                    ln.remove(old)
                e = ln.makeelement(f"{{{A}}}prstDash", {"val": "dash"})
                fill = [c for c in ln if c.tag in (qn("a:solidFill"), qn("a:noFill"))]
                fill[-1].addnext(e)

    def freeform(self, parts, close, d):
        """One custom shape that may have several contours (holes stay holes)."""
        X = [self.x(p.x) for c in parts for p in c]
        Y = [self.y(p.y) for c in parts for p in c]
        x0, y0, w, h = min(X), min(Y), max(1, max(X) - min(X)), max(1, max(Y) - min(Y))
        shape = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x0, y0, w, h)
        shape.shadow.inherit = False
        sp = shape._element.spPr
        geom = sp.find(qn("a:prstGeom"))
        mk = lambda tag, **a: sp.makeelement(f"{{{A}}}{tag}", {k: str(v) for k, v in a.items()})
        g = mk("custGeom")
        for t in ("avLst", "gdLst", "ahLst", "cxnLst"):
            g.append(mk(t))
        g.append(mk("rect", l=0, t=0, r="r", b="b"))
        lst, path = mk("pathLst"), mk("path", w=w, h=h, **({} if close else {"fill": "none"}))
        for c in parts:
            for i, p in enumerate(c):
                e = mk("lnTo" if i else "moveTo")
                e.append(mk("pt", x=self.x(p.x) - x0, y=self.y(p.y) - y0))
                path.append(e)
            if close:
                path.append(mk("close"))
        lst.append(path), g.append(lst)
        geom.addprevious(g), sp.remove(geom)
        self.style(shape, d)
        return shape

    def drawing(self, d, area):
        items, r = d["items"], d["rect"]
        fills, inside = "f" in d["type"] and d.get("fill") is not None, area is None or area.contains(r)
        lines = segments(items)
        if fills and "s" in d["type"] and all(len(c) < 3 for c in lines):    # ticks and crosses are "filled" lines in the PDF
            fills, d = False, dict(d, type="s", fill=None)
        if d["type"] == "f" and tuple(d["fill"]) == (1, 1, 1) and min(r.width, r.height) > 30:
            return                                                       # white background of the page or of a panel
        curves = [i for i in items if i[0] == "c"]
        if fills and len(curves) == len(items) >= 4 and max(r.width, r.height) < 12 and abs(r.width - r.height) < 0.05 * r.width:
            m = self.s.shapes.add_shape(MSO_SHAPE.OVAL, self.x(r.x0), self.y(r.y0), self.x(r.x1) - self.x(r.x0), self.y(r.y1) - self.y(r.y0))
            m.shadow.inherit = False
            self.style(m, d), self.label(m, "Marker")
            return
        box = lines[0] if len(lines) == 1 else []
        if inside and len(box) in (4, 5) and all(abs(p.x - q.x) < 0.01 or abs(p.y - q.y) < 0.01 for p, q in zip(box, box[1:])) and r.width > 1 and r.height > 1 \
                and (fills or d.get("closePath") or abs(box[0] - box[-1]) < 0.01):
            m = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, self.x(r.x0), self.y(r.y0), self.x(r.x1) - self.x(r.x0), self.y(r.y1) - self.y(r.y0))
            m.shadow.inherit = False
            self.style(m, d), self.label(m, "Box")
            return
        if fills:
            parts = [c if inside else clip_area(c, area) for c in lines]
            parts = [c for c in parts if len(c) > 2]
            if parts:
                self.label(self.freeform(parts, True, d), "Area")
            return
        if d.get("closePath"):
            lines = [c + [c[0]] if abs(c[0] - c[-1]) > 1e-3 else c for c in lines]
        for c in lines:
            for part in ([c] if inside else clip_line(c, area)):
                if len(part) == 2:
                    m = self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, self.x(part[0].x), self.y(part[0].y), self.x(part[1].x), self.y(part[1].y))
                    self.style(m, d), self.label(m, "Line")
                elif len(part) > 2:
                    self.label(self.freeform([part], False, d), "Curve")

    def picture(self, info):
        doc, x = self.page.parent, info["xref"]
        im = Image.open(io.BytesIO(pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(doc, x)).tobytes("png"))).convert("RGB")
        mask = doc.extract_image(x).get("smask")
        if mask:
            im.putalpha(Image.open(io.BytesIO(pymupdf.Pixmap(doc, mask).tobytes("png"))).convert("L").resize(im.size))
        a, _, _, d_, _, _ = info["transform"]
        im = im.transpose(Image.FLIP_LEFT_RIGHT) if a < 0 else im
        im = im.transpose(Image.FLIP_TOP_BOTTOM) if d_ < 0 else im
        f, b = io.BytesIO(), pymupdf.Rect(info["bbox"])
        im.save(f, "PNG"), f.seek(0)
        p = self.s.shapes.add_picture(f, self.x(b.x0), self.y(b.y0), self.x(b.x1) - self.x(b.x0), self.y(b.y1) - self.y(b.y0))
        self.label(p, "Image")

    def text(self, spans):
        """One text box per line of text; subscripts, italics and bold are kept."""
        d = spans[0]["dir"]
        size = max(s["size"] for s in spans)
        box = pymupdf.Rect(spans[0]["bbox"])
        for s in spans[1:]:
            box |= s["bbox"]
        flat = abs(d[1]) < 0.1
        length, k = (box.width if flat else box.height), self.k
        w, h = int(12700 * k * (length + 0.6 * size)), int(12700 * k * 1.2 * size)
        if flat:
            base = sorted(s["origin"][1] for s in spans if s["size"] > 0.9 * size)[0]
            left, top = self.x((box.x0 + box.x1) / 2) - w // 2, self.y(base - 0.93 * size)
        else:
            left, top = self.x((box.x0 + box.x1) / 2) - w // 2, self.y((box.y0 + box.y1) / 2) - h // 2
        t = self.s.shapes.add_textbox(left, top, w, h)
        if not flat:
            t.rotation = -90 if d[1] < 0 else 90
        f = t.text_frame
        f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
        f.word_wrap, f.vertical_anchor = False, MSO_ANCHOR.TOP
        par = f.paragraphs[0]
        par.alignment = PP_ALIGN.CENTER
        for s in spans:
            r = par.add_run()
            r.text = s["text"]
            r.font.name, r.font.size = "Arial", Pt(round(2 * k * size) / 2)
            r.font.bold, r.font.italic = "Bold" in s["font"], "Italic" in s["font"] or "Oblique" in s["font"]
            r.font.color.rgb = RGBColor.from_string(f"{s['color']:06X}")
            if s["size"] < 0.85 * size and flat:
                r.font._element.set("baseline", "-25000" if s["origin"][1] > base + 0.02 * size else "30000")
        self.label(t, "Text")


def text_lines(page):
    """Spans grouped into lines. Pieces of one formula (sub- and superscripts, hats) are joined again."""
    chars, hats = [], []
    for b in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT)["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                for c in s["chars"]:
                    e = dict(text=c["c"], bbox=c["bbox"], origin=c["origin"], font=s["font"], size=s["size"], color=s["color"], dir=l["dir"])
                    (hats if c["c"] in "\u02c6^\u0302" else chars).append(e)
    for h in hats:                                                       # put each accent back on its letter
        x = (h["bbox"][0] + h["bbox"][2]) / 2
        near = min((c for c in chars if c["text"] == "\u03c4"), key=lambda c: abs((c["bbox"][0] + c["bbox"][2]) / 2 - x) + abs(c["origin"][1] - h["origin"][1]))
        near["text"] = "\u03c4\u0302"
    spans = []
    for c in chars:
        s = spans[-1] if spans else None
        ax = 0 if abs(c["dir"][1]) < 0.1 else 1
        same = s and all(s[k] == c[k] for k in ("font", "size", "color", "dir")) and abs(s["origin"][1 - ax] - c["origin"][1 - ax]) < 0.05 * c["size"]
        gap = 0 if not s else (c["bbox"][0] - s["bbox"][2] if ax == 0 else (s["bbox"][1] - c["bbox"][3] if c["dir"][1] < 0 else c["bbox"][1] - s["bbox"][3]))
        if same and -0.4 * c["size"] < gap < 0.15 * c["size"]:
            s["text"] += c["text"]
            s["bbox"] = tuple(pymupdf.Rect(s["bbox"]) | c["bbox"])
        elif c["text"].strip():
            spans.append(c)
    flat = sorted((s for s in spans if abs(s["dir"][1]) < 0.1), key=lambda s: s["bbox"][0])
    lines = [[s] for s in spans if abs(s["dir"][1]) >= 0.1]
    open_ = []
    for s in flat:
        for l in open_:
            e, size = l[-1], max(v["size"] for v in l)
            if -0.35 * size < s["bbox"][0] - e["bbox"][2] < 0.45 * size and abs(s["origin"][1] - l[0]["origin"][1]) < 0.35 * size:
                gap = s["bbox"][0] - e["bbox"][2]
                if gap > 0.15 * size and not e["text"].endswith(" ") and not s["text"].startswith(" "):
                    s["text"] = " " + s["text"]
                l.append(s)
                break
        else:
            open_.append([s])
    return lines + open_


def convert(prs, name):
    page = pymupdf.open(HERE / "figures" / f"{name}.pdf")[0]
    s = Slide(prs, page, name)
    images = page.get_image_info(xrefs=True)
    at = [i for i, e in enumerate(page.get_bboxlog()) if e[0] == "fill-image"]
    todo, stack = [(q, 0, im) for q, im in zip(at, images)], []
    for d in page.get_drawings(extended=True):
        while stack and stack[-1][0] >= d["level"]:
            stack.pop()
        if d["type"] == "clip":
            stack.append((d["level"], d["scissor"]))
        elif d["type"] != "group":
            area = None
            for _, r in stack:
                area = pymupdf.Rect(r) if area is None else area & r
            todo.append((d["seqno"], 1, (d, area)))
    for _, kind, v in sorted(todo, key=lambda t: t[:2]):
        s.drawing(*v) if kind else s.picture(v)
    for l in text_lines(page):
        s.text(l)
    return s


def captions():
    """Caption of every figure, taken from the LaTeX sources and freed of commands."""
    out = {}
    num = {}
    f = HERE / "tables" / "numbers.tex"
    if f.exists():
        num = dict(re.findall(r"res@(.+?)\\endcsname\{(.*)\}", f.read_text(encoding="utf-8")))
    for f in ("method.tex", "results.tex", "supplement.tex"):
        if not (HERE / f).exists():
            continue
        for name, cap in re.findall(r"\\paperfig\{(\w+)\}\{[^}]*\}\s*\\caption\{(.*?)\}\s*\\label", (HERE / f).read_text(encoding="utf-8"), re.S):
            cap = re.sub(r"\\res\{([^}]*)\}", lambda m: num.get(m[1], "?"), cap)
            for a, b in ((r"\\,\\%", " %"), (r"\\hat\\tau", "\u03c4\u0302"), (r"\\times", "\u00d7"), (r"\\alpha", "\u03b1"), (r"\\%", "%"), (r"~", " "), (r"``|''", '"'),
                         (r"--", "\u2013"), (r"\\(?:cite|ref|label)\{[^}]*\}", ""), (r"\\[a-zA-Z]+\s?", ""), (r"[${}\\]", ""), (r"\s+", " ")):
                cap = re.sub(a, b, cap)
            out[name] = cap.strip()
    return out


def main(names):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(int(914400 * SLIDE[0])), Emu(int(914400 * SLIDE[1]))
    caps, main_, supp = captions(), 0, 0
    for n in names:
        if not (HERE / "figures" / f"{n}.pdf").exists():
            print("missing:", n)
            continue
        s = convert(prs, n)
        supp, main_ = (supp + 1, main_) if n in SUPP else (supp, main_ + 1)
        head = f"Fig. S{supp}." if n in SUPP else f"Fig. {main_}."
        s.s.notes_slide.notes_text_frame.text = f"{head} {caps.get(n, '')}"
        print(f"{head:8s}{n:12s}", ", ".join(f"{v} {k.lower()}" for k, v in s.count.items()))
    out = HERE / "editable"
    out.mkdir(exist_ok=True)
    prs.core_properties.title, prs.core_properties.author = "Editable figures", ""
    prs.save(out / "Figures_editable.pptx")
    print("wrote", out / "Figures_editable.pptx")


if __name__ == "__main__":
    main(sys.argv[1:] or ORDER)
