"""Figures of the study; see docs/method.md.

    uv run --with numpy --with matplotlib python scripts/make_figures.py

Writes SVGs to docs/figures/.  The block diagrams are drawn by hand (plain SVG) but the
equations they show are the ones in ffa_model.fast2/fast3; the matrix figures are rendered
from the transcribed slide matrices (ffa_model.P2_SLIDE, P3_SLIDE, P4_SLIDE); the cost chart
is counted from graphs built by ffa_model.build() and asserted equal to closed_form().
Figures 10 and 11 draw docs/generated/search-fronts.json (scripts/search_run.py), figure 12 draws
docs/generated/adapt-points.json (scripts/adapt_run.py report).
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffa_model as fm  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

# Palette (dataviz reference palette, light mode): slot 1 blue, slot 2 orange.
INK = "#191919"
INK2 = "#666666"
GRID = "#d9d9d9"
BLUE = "#257de0"
ORANGE = "#f47230"
FILL_PRE = "#eaf2fc"  # pre-addition region
FILL_SUB = "#ffffff"
FILL_POST = "#fdeee6"  # post-addition region


# --------------------------------------------------------------------------- tiny SVG kit


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.items: list[str] = []

    def add(self, s: str):
        self.items.append(s)

    def text(self, x, y, s, size=13, anchor="middle", color=INK, weight="normal", italic=False):
        style = "font-style:italic;" if italic else ""
        self.add(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}" style="{style}" dominant-baseline="middle">{s}</text>'
        )

    def rect(self, x, y, w, h, fill=FILL_SUB, stroke=INK, sw=1.4, rx=4, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def box(self, cx, cy, s, w=70, h=30, fill=FILL_SUB, size=13):
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=fill)
        self.text(cx, cy + 1, s, size=size)

    def delay(self, cx, cy, s="D"):
        self.rect(cx - 13, cy - 11, 26, 22, fill="#f4f4f4", rx=2)
        self.text(cx, cy + 1, s, size=12)

    def adder(self, cx, cy, r=10, sym="+"):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{INK}" stroke-width="1.4"/>')
        self.text(cx, cy + 1, sym, size=15)

    def mult(self, cx, cy, r=10):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{INK}" stroke-width="1.4"/>')
        self.text(cx, cy + 1, "×", size=15)

    def wire(self, pts, arrow=True, color=INK, sw=1.3, sign=None, dash=None):
        p = " ".join(f"{x},{y}" for x, y in pts)
        m = ' marker-end="url(#arr)"' if arrow else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{sw}"{m}{d}/>')
        if sign:  # sign label next to the arrow head
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            dx, dy = x1 - x0, y1 - y0
            n = max(abs(dx), abs(dy)) or 1
            self.text(x1 - 16 * dx / n + (8 if dy else 0), y1 - 16 * dy / n - (8 if dx else 0), sign, size=13, color=INK, weight="bold")

    def dot(self, x, y):
        self.add(f'<circle cx="{x}" cy="{y}" r="2.6" fill="{INK}"/>')

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="Helvetica, Arial, sans-serif">'
            '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" '
            f'orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="{INK}"/></marker></defs>'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>'
        )
        (OUT / name).write_text(head + "\n".join(self.items) + "</svg>\n")
        print("wrote", OUT / name)


def sub(s: str) -> str:
    """'X_0' / 'T_m' / 's_{012}' -> SVG tspan subscripts (digits run, one letter, or braces)."""
    out, i = [], 0
    while i < len(s):
        if s[i] == "_":
            j = i + 1
            if s[j] == "{":
                k = s.index("}", j)
                body, i = s[j + 1:k], k + 1
            elif s[j].isdigit():
                k = j
                while k < len(s) and s[k].isdigit():
                    k += 1
                body, i = s[j:k], k
            else:
                body, i = s[j], j + 1
            out.append(f'<tspan baseline-shift="sub" font-size="72%">{body}</tspan>')
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


# --------------------------------------------------------------------------- fig 1: direct vs transposed


def fig_direct_transposed():
    N = 4
    s = Svg(900, 360)
    xs = [150 + 150 * k for k in range(N)]
    # direct form
    s.text(20, 22, "(a) Direct form: delays on the input (input word length)", size=14, anchor="start", weight="bold")
    yl, ym, ya = 70, 120, 175
    s.text(50, yl, sub("x(n)"), anchor="middle")
    s.wire([(75, yl), (xs[0], yl)], arrow=False)
    for k in range(N):
        if k:
            s.delay((xs[k - 1] + xs[k]) / 2, yl)
            s.wire([(xs[k - 1], yl), ((xs[k - 1] + xs[k]) / 2 - 13, yl)], arrow=False)
            s.wire([((xs[k - 1] + xs[k]) / 2 + 13, yl), (xs[k], yl)], arrow=False)
        s.dot(xs[k], yl)
        s.wire([(xs[k], yl), (xs[k], ym - 10)])
        s.mult(xs[k], ym)
        s.text(xs[k] + 26, ym, sub(f"h_{k}"), size=13)
        if k == 0:
            s.wire([(xs[k], ym + 10), (xs[k], ya), (xs[1] - 10, ya)])
        else:
            s.wire([(xs[k], ym + 10), (xs[k], ya - 10)])
            s.adder(xs[k], ya)
            if k < N - 1:
                s.wire([(xs[k] + 10, ya), (xs[k + 1] - 10, ya)])
    s.wire([(xs[-1] + 10, ya), (xs[-1] + 80, ya)])
    s.text(xs[-1] + 105, ya, sub("y(n)"))
    s.wire([(xs[0], ym + 12), (xs[0], ya), (xs[1] - 10, ya)], arrow=False, color="#c0392b", sw=3, dash="1,0")
    s.wire([(xs[1] + 10, ya), (xs[-1] + 10, ya)], arrow=False, color="#c0392b", sw=3)
    s.text(xs[-1] + 40, ya + 24, sub("critical path T_m + (N−1)T_a"), size=12, color="#c0392b", anchor="end")

    # transposed form
    y0 = 200
    s.text(20, y0 + 22, "(b) Transposed form: delays on the accumulation chain (product word length)", size=14, anchor="start", weight="bold")
    yl, ym, ya = y0 + 55, y0 + 85, y0 + 115
    s.text(50, yl, sub("x(n)"))
    s.wire([(75, yl), (xs[-1], yl)], arrow=False)
    for k in range(N):
        s.dot(xs[k], yl)
        s.wire([(xs[k], yl), (xs[k], ym - 10)])
        s.mult(xs[k], ym)
        s.text(xs[k] + 26, ym, sub(f"h_{N - 1 - k}"), size=13)
        if k == 0:
            s.wire([(xs[k], ym + 10), (xs[k], ya), ((xs[0] + xs[1]) / 2 - 13, ya)])
        else:
            s.wire([(xs[k], ym + 10), (xs[k], ya - 10)])
            s.adder(xs[k], ya)
        if k < N - 1:
            mid = (xs[k] + xs[k + 1]) / 2
            s.delay(mid, ya)
            if k > 0:
                s.wire([(xs[k] + 10, ya), (mid - 13, ya)])
            s.wire([(mid + 13, ya), (xs[k + 1] - 10, ya)])
    s.wire([(xs[-1] + 10, ya), (xs[-1] + 80, ya)])
    s.text(xs[-1] + 105, ya, sub("y(n)"))
    s.text(xs[-1] + 40, ya + 22, sub("critical path T_m + T_a"), size=12, color="#c0392b", anchor="end")
    s.save("fig1-direct-vs-transposed.svg")


# --------------------------------------------------------------------------- fig 2: traditional 2-parallel


def fig_trad2():
    s = Svg(640, 300)
    s.text(20, 20, "Traditional 2-parallel FIR: L² = 4 sub-filters of N/2 taps", size=14, anchor="start", weight="bold")
    xin, xb, xa, xo = 70, 260, 420, 560
    rows = {  # (input, coef, output)
        0: ("X_0", "H_0", 0, 70),
        1: ("X_1", "H_1", 0, 115),
        2: ("X_0", "H_1", 1, 185),
        3: ("X_1", "H_0", 1, 230),
    }
    yx = {"X_0": 150, "X_1": 150}
    bus = {"X_0": 160, "X_1": 200}
    s.text(xin - 30, 128, sub("X_0"))
    s.text(xin - 30, 172, sub("X_1"))
    s.wire([(xin - 10, 128), (bus["X_0"], 128)], arrow=False)
    s.wire([(xin - 10, 172), (bus["X_1"], 172)], arrow=False)
    s.wire([(bus["X_0"], 70), (bus["X_0"], 185)], arrow=False)
    s.wire([(bus["X_1"], 115), (bus["X_1"], 230)], arrow=False)
    s.dot(bus["X_0"], 128)
    s.dot(bus["X_1"], 172)
    for r, (xn, hn, out, y) in rows.items():
        s.wire([(bus[xn], y), (xb - 35, y)])
        s.box(xb, y, sub(hn))
    # Y0 = H0X0 + D H1X1
    ya0, ya1 = 92, 207
    s.adder(xa, ya0)
    s.adder(xa, ya1)
    s.wire([(xb + 35, 70), (xa, 70), (xa, ya0 - 10)])
    s.delay(340, 115)
    s.wire([(xb + 35, 115), (327, 115)], arrow=False)
    s.wire([(353, 115), (xa, 115), (xa, ya0 + 10)])
    s.wire([(xb + 35, 185), (xa, 185), (xa, ya1 - 10)])
    s.wire([(xb + 35, 230), (xa, 230), (xa, ya1 + 10)])
    s.wire([(xa + 10, ya0), (xo, ya0)])
    s.wire([(xa + 10, ya1), (xo, ya1)])
    s.text(xo + 25, ya0, sub("Y_0"))
    s.text(xo + 25, ya1, sub("Y_1"))
    s.text(320, 275, sub("Y_0 = H_0X_0 + D·H_1X_1,   Y_1 = H_0X_1 + H_1X_0   (D = one block clock = z⁻²)"), size=12.5, color=INK2)
    s.save("fig2-traditional-2parallel.svg")


# --------------------------------------------------------------------------- fig 3: Fast-2


def fig_fast2():
    s = Svg(720, 330)
    s.text(20, 20, "Fast-2 (Parker–Parhi, reconstruct form): 3 sub-filters, 1 pre-add, 3 post-adds, 1 post delay",
           size=14, anchor="start", weight="bold")
    s.rect(110, 45, 110, 250, fill=FILL_PRE, stroke=GRID, dash="4,3")
    s.text(165, 60, "pre-add", size=11, color=INK2)
    s.rect(400, 45, 230, 250, fill=FILL_POST, stroke=GRID, dash="4,3")
    s.text(515, 60, "post-add", size=11, color=INK2)
    yx0, yx1 = 100, 240
    yp = {0: 100, 1: 170, 2: 240}
    s.text(40, yx0, sub("X_0"))
    s.text(40, yx1, sub("X_1"))
    s.wire([(60, yx0), (310 - 45, yx0)])
    s.wire([(60, yx1), (310 - 45, yx1)])
    s.dot(140, yx0)
    s.dot(140, yx1)
    s.adder(175, 170)
    s.wire([(140, yx0), (140, 150), (175, 150), (175, 160)])
    s.wire([(140, yx1), (140, 190), (175, 190), (175, 180)])
    s.wire([(185, 170), (310 - 45, 170)])
    s.box(310, yp[0], sub("H_0"), w=90)
    s.box(310, yp[1], sub("H_0+H_1"), w=90)
    s.box(310, yp[2], sub("H_1"), w=90)
    # Y0 = p0 + D p2
    s.adder(580, 100)
    s.wire([(355, 100), (570, 100)])
    s.dot(430, 100)
    s.dot(450, 240)
    s.delay(480, 240)
    s.wire([(355, 240), (467, 240)], arrow=False)
    s.wire([(493, 240), (540, 240), (540, 130), (580, 130), (580, 110)])
    # p0 + p2 (in parallel with long branch)
    s.adder(470, 205)
    s.wire([(430, 100), (430, 205), (460, 205)])
    s.wire([(450, 240), (450, 225), (470, 225), (470, 215)])
    # Y1 = p1 - (p0 + p2)
    s.adder(580, 170, sym="−")
    s.wire([(355, 170), (570, 170)])
    s.wire([(480, 205), (580, 205), (580, 180)])
    s.wire([(590, 100), (660, 100)])
    s.wire([(590, 170), (660, 170)])
    s.text(680, 100, sub("Y_0"))
    s.text(680, 170, sub("Y_1"))
    s.text(360, 312, sub("Y_0 = H_0X_0 + D·H_1X_1,   Y_1 = (H_0+H_1)(X_0+X_1) − (H_0X_0 + H_1X_1);   critical path (n=1) T_m + 2T_a"),
           size=12.5, color=INK2)
    s.save("fig3-fast2.svg")


# --------------------------------------------------------------------------- fig 4: Fast-3 (three-stage view)


def fig_fast3():
    s = Svg(900, 380)
    s.text(20, 20, "Fast-3 (Parker–Parhi): 3 pre-adds → 6 sub-filters → 7 post-adds (2 post delays)",
           size=14, anchor="start", weight="bold")
    # pre block
    s.rect(30, 45, 230, 310, fill=FILL_PRE, stroke=GRID)
    s.text(145, 62, "pre-addition (3 adders)", size=12, color=INK2, weight="bold")
    pre = ["s_{01} = X_0 + X_1", "s_{12} = X_1 + X_2", "s_{012} = s_{01} + X_2   (shares s_{01})"]
    for i, t in enumerate(pre):
        s.text(45, 100 + 30 * i, sub(t), size=13.5, anchor="start")
    # sub-filters
    subs = [("p_0", "H_0", "X_0"), ("p_1", "H_1", "X_1"), ("p_2", "H_2", "X_2"),
            ("p_3", "H_0+H_1", "s_{01}"), ("p_4", "H_1+H_2", "s_{12}"), ("p_5", "H_0+H_1+H_2", "s_{012}")]
    for i, (p, h, x) in enumerate(subs):
        y = 85 + 46 * i
        s.text(300, y, sub(x), size=13, anchor="middle", color=INK2)
        s.wire([(325, y), (360, y)])
        s.box(420, y, sub(h), w=120, h=30)
        s.wire([(480, y), (515, y)])
        s.text(533, y, sub(p), size=13.5)
    # post block
    s.rect(560, 45, 320, 310, fill=FILL_POST, stroke=GRID)
    s.text(720, 62, "post-addition (7 adders, 2 delays)", size=12, color=INK2, weight="bold")
    post = ["t_1 = p_0 − D·p_2", "t_2 = p_3 − p_1", "t_3 = p_4 − p_1", "Y_0 = t_1 + D·t_3", "Y_1 = t_2 − t_1",
            "Y_2 = (p_5 − t_2) − t_3   (2 adders)"]
    for i, t in enumerate(post):
        s.text(578, 100 + 32 * i, sub(t), size=13.5, anchor="start")
    s.text(720, 320, sub("D = one block clock (z⁻³);  path (n=1) T_m + 4T_a"), size=11.5, color=INK2)
    s.save("fig4-fast3.svg")


# --------------------------------------------------------------------------- fig 5: Fast-4 cascade


def fig_cascade():
    s = Svg(1030, 430)
    s.text(20, 20, "Fast-4 = Fast-2 ∘ Fast-2: outer Fast-2 on 2-lane streams, each of its 3 sub-filters an inner Fast-2",
           size=14, anchor="start", weight="bold")
    # outer inputs (2-lane buses drawn thick)
    s.text(55, 120, sub("X′_0 = (X_0, X_2)"), size=12.5)
    s.text(55, 330, sub("X′_1 = (X_1, X_3)"), size=12.5)
    s.rect(110, 45, 90, 360, fill=FILL_PRE, stroke=GRID, dash="4,3")
    s.text(155, 60, "outer pre-add", size=11, color=INK2)
    s.text(155, 74, "2 adders", size=11, color=INK2)
    ys = [120, 225, 330]
    s.wire([(105, 120), (255, 120)], sw=3.2)
    s.wire([(105, 330), (255, 330)], sw=3.2)
    s.adder(155, 225)
    s.wire([(130, 120), (130, 200), (155, 200), (155, 215)], sw=3.2)
    s.wire([(130, 330), (130, 250), (155, 250), (155, 235)], sw=3.2)
    s.wire([(165, 225), (255, 225)], sw=3.2)
    labels = ["H′_0 = (h_0, h_2, h_4, …)", "H′_0 + H′_1", "H′_1 = (h_1, h_3, h_5, …)"]
    for y, lab in zip(ys, labels):
        s.rect(260, y - 45, 340, 90, fill="#fafafa", stroke=INK, sw=1.6)
        s.text(430, y - 33, sub("inner Fast-2 on " + lab), size=12, color=INK2)
        s.rect(268, y - 22, 40, 52, fill=FILL_PRE, stroke=GRID, rx=2)
        s.text(288, y + 4, "+", size=13)
        for dy, hl in zip((-14, 4, 22), ("even taps", "even + odd", "odd taps")):
            s.box(395, y + dy, "leaf: " + hl, w=120, h=16, size=10.5)
        s.rect(468, y - 22, 120, 52, fill=FILL_POST, stroke=GRID, rx=2)
        s.text(528, y + 4, "+ − D", size=12)
    s.text(430, 395, "9 leaf sub-filters of N/4 taps; leaves can be direct or transposed", size=11.5, color=INK2)
    s.rect(620, 45, 180, 360, fill=FILL_POST, stroke=GRID, dash="4,3")
    s.text(710, 60, "outer post-add", size=11, color=INK2)
    s.text(710, 74, "3 × 2 lanes = 6 adders", size=11, color=INK2)
    s.text(710, 88, "outer D = 1 register + lane rotation", size=11, color=INK2)
    for y in ys:
        s.wire([(600, y), (640, y)], sw=3.2)
    s.box(710, 225, sub("Y′_0, Y′_1"), w=110, h=150, fill="#fff")
    s.wire([(765, 180), (885, 180)], sw=3.2)
    s.wire([(765, 270), (885, 270)], sw=3.2)
    s.text(895, 180, sub("Y′_0 = (Y_0, Y_2)"), size=12.5, anchor="start")
    s.text(895, 270, sub("Y′_1 = (Y_1, Y_3)"), size=12.5, anchor="start")
    s.save("fig5-fast4-cascade.svg")


# --------------------------------------------------------------------------- fig 6/7: matrix form


def matrix_panel(s: Svg, x0, y0, M: np.ndarray, rowlab, collab, title, cell=26):
    s.text(x0 + M.shape[1] * cell / 2, y0 - 34, title, size=13, weight="bold")
    for j, c in enumerate(collab):
        s.text(x0 + j * cell + cell / 2, y0 - 12, c, size=10.5, color=INK2)
    for i, r in enumerate(rowlab):
        s.text(x0 - 8, y0 + i * cell + cell / 2, r, size=10.5, color=INK2, anchor="end")
        for j in range(M.shape[1]):
            v = int(M[i, j])
            fill = "#ffffff" if v == 0 else ("#cfe3fa" if v > 0 else "#fbd5c4")
            s.rect(x0 + j * cell, y0 + i * cell, cell, cell, fill=fill, stroke=GRID, sw=1, rx=0)
            if v:
                s.text(x0 + j * cell + cell / 2, y0 + i * cell + cell / 2 + 1,
                       ("+" if v > 0 else "−") + ("" if abs(v) == 1 else str(abs(v))), size=13, weight="bold",
                       color=BLUE if v > 0 else "#b3471a")


def offs_labels(m: fm.Mat):
    lab = []
    for o in m.offs:
        lab.append(f"X{-o}m" if o < 0 else f"X{o}")
    return [lab_.replace("X", "X") for lab_ in lab]


def fig_matrix(m: fm.Mat, name, title, note):
    R, K = m.A.shape
    L = m.L
    cell = 26
    w = 120 + (K + L + L) * cell + 2 * 90
    s = Svg(int(w), 110 + R * cell + 40)
    s.text(20, 20, title, size=14, anchor="start", weight="bold")
    rows = [f"p{r}" for r in range(R)]
    x = 80
    matrix_panel(s, x, 80, m.A, rows, offs_labels(m), "A (pre-add)", cell)
    x += K * cell + 90
    matrix_panel(s, x, 80, m.B, rows, [f"H{j}" for j in range(L)], "B (coef. sum)", cell)
    x += L * cell + 90
    matrix_panel(s, x, 80, m.C, rows, [f"Y{c}" for c in range(L)], "C (post-add)", cell)
    s.text(20, 80 + R * cell + 25, note, size=11.5, color=INK2, anchor="start")
    s.save(name)


# --------------------------------------------------------------------------- fig 8: cost per output sample


def best_ffa(L: int, N: int):
    """All orderings of F2/F3 levels with product L; return (plan, counts) with fewest adders."""
    f = []
    r = L
    for p in (2, 3):
        while r % p == 0:
            f.append(p)
            r //= p
    if r != 1:
        return None
    best = None
    for perm in sorted(set(itertools.permutations(f))):
        plan = [f"F{p}" for p in perm]
        b = fm.build(plan, N)
        c = b.g.counts()
        cf = fm.closed_form(plan, N)
        assert (c["mul"], c["add"]) == (cf["mul"], cf["add"]), (plan, c, cf)
        if best is None or c["add"] < best[1]["add"]:
            best = (plan, c)
    return best


def fig_cost(N=144):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ls = [1, 2, 3, 4, 6, 8, 9, 12, 16]
    rows = []
    for L in Ls:
        if L == 1:
            c = fm.build([], N).g.counts()
            rows.append((L, c["mul"], c["add"], c["mul"], c["add"], "—"))
            continue
        bt = fm.build([f"T{L}"], N).g.counts()
        plan, cf = best_ffa(L, N)
        rows.append((L, bt["mul"], bt["add"], cf["mul"], cf["add"], "∘".join(plan)))

    plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, idx, title in ((axes[0], (1, 3), "Multipliers per output sample (M / L)"),
                           (axes[1], (2, 4), "Adders per output sample (A / L)")):
        trad = [r[idx[0]] / r[0] for r in rows]
        ffa = [r[idx[1]] / r[0] for r in rows]
        ax.plot(Ls, trad, color=BLUE, lw=2, marker="o", ms=5, label="Traditional L-parallel")
        ax.plot(Ls, ffa, color=ORANGE, lw=2, marker="o", ms=5, label="FFA (F2/F3 cascade)")
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.set_xlabel("parallelism L", color=INK2)
        ax.set_xticks(Ls)
        ax.set_ylim(0, None)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2)
        ax.annotate(f"{ffa[-1]:.0f}", (Ls[-1], ffa[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
        ax.annotate(f"{trad[-1]:.0f}", (Ls[-1], trad[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle(f"N = {N} taps, direct-form leaves; counted from the model's graphs", fontsize=10, color=INK2,
                 x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig8-cost-per-sample.svg")
    print("wrote", OUT / "fig8-cost-per-sample.svg")
    # table view of the same data (accessibility + doc)
    lines = ["| L | FFA plan (fewest adders) | trad M | trad A | FFA M | FFA A | FFA M/L | FFA A/L |",
             "|---|---|---|---|---|---|---|---|"]
    for L, tm, ta, m, a, plan in rows:
        lines.append(f"| {L} | {plan} | {tm} | {ta} | {m} | {a} | {m / L:.1f} | {a / L:.1f} |")
    (OUT / "fig8-cost-per-sample.md").write_text(
        f"<!-- generated by scripts/make_figures.py; N = {N} -->\n" + "\n".join(lines) + "\n")
    print("wrote", OUT / "fig8-cost-per-sample.md")


# --------------------------------------------------------------------------- figs 10, 11: structure search

FRONTS = OUT.parent / "generated" / "search-fronts.json"
AQUA, YELLOW = "#00b894", "#f2a600"
TIE = 0.03  # same band as the reports: no conclusion within 1 +- TIE


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "fast-fir"})
    return plt


def _save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, metadata={"Date": None})
    print("wrote", OUT / name)


def fig_search_ratio(points: dict, name="fig10-search-energy-ratio.svg"):
    """Energy of the best FFA over direct form at every (N, L)."""
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    Ns, Ls = (sorted({p[k] for p in points.values() if p["L"] <= 64}) for k in ("N", "L"))
    ratio = lambda p, c: p["designs"][p["best_fast"][c]]["E"][c]["total"] / p["designs"]["direct"]["E"][c]["total"]
    vals = [ratio(p, c) for p in points.values() for c in ("sparse7", "dense1")]
    cmap = LinearSegmentedColormap.from_list("d", ["#1b64be", "#84b9f3", "#efefef", "#f3a3a3", "#c93536"])
    norm = TwoSlopeNorm(1.0, vmin=min(0.4, *vals), vmax=max(1.6, *vals))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
    for ax, c, title in zip(axes, ("sparse7", "dense1"), ("Sparse coefficients (sparse7)", "Dense coefficients (dense1)")):
        for p in points.values():
            if p["L"] > 64:
                continue
            x, y, r = Ns.index(p["N"]), Ls.index(p["L"]), ratio(p, c)
            tie = abs(r - 1) <= TIE
            fill = cmap(norm(r)) if not tie else "#ffffff"
            ax.add_patch(plt.Rectangle((x - 0.47, y - 0.46), 0.94, 0.92, facecolor=fill, edgecolor=INK2 if tie else "none",
                                       lw=1, ls=(0, (3, 2)) if tie else "-"))
            dark = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] < 0.55 if not tie else False
            ax.text(x, y, f"{r:.2f}" + ("\ntie" if tie else ""), ha="center", va="center", fontsize=9.5, color="#ffffff" if dark else INK)
        ax.set(xlim=(-0.5, len(Ns) - 0.5), ylim=(-0.5, len(Ls) - 0.5), xticks=range(len(Ns)), yticks=range(len(Ls)),
               xticklabels=Ns, yticklabels=Ls)
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.set_xlabel("taps N", color=INK2)
        ax.tick_params(colors=INK2, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("parallelism L", color=INK2)
    fig.suptitle("Energy of the best FFA structure / energy of direct form (below 1 = FFA saves; E1 estimate)", fontsize=10,
                 color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, name)


def fig_search_cost(points: dict, at=("N32_L64", "N48_L64"), name="fig11-search-cost-split.svg"):
    """Where the energy goes, direct form against the best FFA, in percent of direct form."""
    plt = _style()
    parts = (("mul", "multipliers", BLUE), ("pre", "pre-adders", ORANGE), ("post", "post-adders", AQUA), ("top", "registers and clock", YELLOW))
    fig, axes = plt.subplots(1, len(at), figsize=(9.2, 3.3), sharex=True)
    for ax, key in zip(axes, at):
        p, y, ticks = points[key], 0.0, []
        for c, cname in (("sparse7", "sparse"), ("dense1", "dense")):
            base = p["designs"]["direct"]["E"][c]["total"]
            for d, dname in (("direct", "direct"), (p["best_fast"][c], "best FFA")):
                e, left = p["designs"][d]["E"][c], 0.0
                for part, label, color in parts:
                    v = sum(e["split"][part] if part in e["split"] else e[part]) / base * 100
                    ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="#ffffff", lw=1.2,
                            label=label if ax is axes[0] and not ticks else None)
                    if v >= 7:
                        ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                                color=INK if color == YELLOW else "#ffffff")
                    left += v
                ax.text(left + 1.5, y, f"{left:.0f}", va="center", fontsize=9, color=INK)
                ticks.append((y, f"{cname}: {dname}"))
                y -= 0.75
            y -= 0.35
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.set_xlim(0, 112)
        ax.set_title(f"N = {p['N']}, L = {p['L']}", fontsize=11, loc="left", color=INK)
        ax.set_xlabel("energy per block, direct form = 100", color=INK2)
        ax.tick_params(colors=INK2, length=0)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, name)


ADAPT = OUT.parent / "generated" / "adapt-points.json"


def fig_adapt_cost(points: dict, at=("N32_L32", "N32_L64", "N48_L64"), name="fig12-adapt-cost-split.svg"):
    """Where the energy of the whole adaptive equaliser goes, direct form against the best FFA."""
    plt = _style()
    parts = (("mul", "multipliers", BLUE), ("pre", "pre-adders", ORANGE), ("post", "post-adders", AQUA), ("reg", "filter registers", YELLOW),
             ("store", "tap accumulators", "#ee7fac"), ("grad", "gradient", "#008a17"), ("tree", "combined-tap adder tree", "#6a4ce2"))
    modes = (("LMS all phases", "LMS"), ("sign-sign 4 phases K=16", "sign-sign"))
    fig, axes = plt.subplots(1, len(at), figsize=(10.4, 3.5), sharex=True, sharey=True)
    for ax, key in zip(axes, at):
        y, ticks = 0.0, []
        for mode, mname in modes:
            base = sum(points[key][mode]["direct"]["E"].values())
            for d, dname in (("direct", "direct"), ("best", "best FFA")):
                e, left = points[key][mode][d]["E"], 0.0
                for part, label, color in parts:
                    v = e[part] / base * 100
                    ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="#ffffff", lw=0.6,
                            label=label if ax is axes[0] and not ticks else None)
                    if v >= 8:
                        ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                                color=INK if color == YELLOW else "#ffffff")
                    left += v
                ax.text(left + 1.5, y, f"{left:.0f}", va="center", fontsize=9, color=INK)
                ticks.append((y, f"{mname}: {dname}"))
                y -= 0.75
            y -= 0.35
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.set_xlim(0, 113)
        n, l = key.split("_")
        ax.set_title(f"N = {n[1:]}, L = {l[1:]}", fontsize=11, loc="left", color=INK)
        ax.set_xlabel("energy per block, direct = 100", color=INK2)
        ax.tick_params(colors=INK2, length=0)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=7, frameon=False, fontsize=8.5, columnspacing=1.2, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, name)


def main():
    fig_direct_transposed()
    fig_trad2()
    fig_fast2()
    fig_fast3()
    fig_cascade()
    fig_matrix(fm.P2_SLIDE, "fig6-matrix-p2.svg", "Matrix form, Fast-2: Y = ((A·X)ᵀ ⊙ (B·H)ᵀ)·C",
               "Columns of A: X1m = D·X1 (all delays on the input side).  Each row p_r is one sub-filter.")
    fig_matrix(fm.P3_SLIDE, "fig6b-matrix-p3.svg", "Matrix form, Fast-3",
               "Coefficient sums use at most two taps (no H0+H1+H2): +1 coefficient bit instead of +2.")
    fig_matrix(fm.P4_SLIDE, "fig7-matrix-p4-flat.svg", "Flattened Fast-4 = kron(P2, P2): 9 sub-filters, 7 input offsets",
               "Flat cost: Σ(nnz−1) per row of A and per column of C = 28 adders (n=1) vs 20 for the hierarchical cascade.")
    fig_cost()
    if FRONTS.exists():
        points = json.loads(FRONTS.read_text())
        fig_search_ratio(points)
        fig_search_cost(points)
    if ADAPT.exists():
        fig_adapt_cost(json.loads(ADAPT.read_text())["points"])


if __name__ == "__main__":
    main()
