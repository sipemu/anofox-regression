#!/usr/bin/env python3
"""Generate the README header banners (header.svg, header-mobile.svg).

Text is set with Typst (Lato) and embedded as outlined glyphs, so the SVGs
render identically on GitHub without web fonts. Requires `typst` on PATH and
the Lato font (pass its directory via LATO_DIR, default ~/.local/share/fonts).

    python3 assets/readme/make_header.py  (from the repo root)
"""
import math
import os
import random
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.environ.get("LATO_DIR", os.path.expanduser("~/.local/share/fonts"))

NAVY = "#14293A"
WHITE = "#F4F7F8"
TEAL = "#4FB8A3"
ORANGE = "#E8874A"
GREY = "#A9B6BF"
PANEL = "#1C3549"

WORD = "anofox-regression"
TAGLINE = "Regression with full inference, in Rust."
SUBLINE = "GLMs · Splines · Mixed models · Survival · Validated against R"
TITLE = "anofox-regression · Regression with full inference, in Rust"
DESC = (
    "The anofox-regression wordmark on navy with the line 'Regression with "
    "full inference, in Rust.' Beside it, a grid of eight small panels, one "
    "model each: a linear fit with confidence and prediction bands, a "
    "logistic curve, a restricted cubic spline with its knots, a quantile "
    "regression fan, a robust fit ignoring two outliers, a coefficient forest "
    "plot, Kaplan–Meier survival curves and an elastic-net coefficient path."
)


# -------------------------------------------------------------- panels ----
def p_ols(X, Y, rnd):
    """OLS: scatter, fitted line, confidence band and prediction band."""
    f = lambda t: 0.2 + 0.6 * t
    ts = [k / 20 for k in range(21)]
    ci = lambda t: 0.04 + 0.1 * (t - 0.5) ** 2
    band = lambda w: ribbon([(X(t), Y(f(t) + w(t))) for t in ts], [(X(t), Y(f(t) - w(t))) for t in ts])
    pts = [(X(t), Y(f(t) + rnd.gauss(0, 0.08))) for t in (rnd.uniform(0.03, 0.97) for _ in range(18))]
    return (
        f'<path d="{band(lambda t: 0.18 + ci(t))}" fill="{TEAL}" fill-opacity="0.12"/>'
        f'<path d="{band(ci)}" fill="{ORANGE}" fill-opacity="0.3"/>'
        + dots(pts, TEAL, 2.2, 0.85)
        + stroke(curve(X, Y, f, 2), ORANGE, 2.0)
    )


def p_logistic(X, Y, rnd):
    """Logistic regression: 0/1 outcomes and the fitted probability."""
    p = lambda t: 1 / (1 + math.exp(-12 * (t - 0.5)))
    o = []
    for _ in range(26):
        t = rnd.uniform(0.02, 0.98)
        y = 1 if rnd.random() < p(t) else 0
        o.append(dots([(X(t), Y(0.96 if y else 0.04) + rnd.uniform(-2.5, 2.5))], TEAL, 2.0, 0.7))
    o.append(stroke(curve(X, Y, lambda t: 0.04 + 0.92 * p(t), 40), ORANGE, 2.2))
    return "".join(o)


def p_spline(X, Y, rnd):
    """Restricted cubic spline: nonlinear fit, knots at quantiles."""
    f = lambda t: 0.25 + 0.5 * t + 0.22 * math.sin(2.6 * math.pi * t) * (1 - t)
    o = [
        f'<line x1="{X(k):.1f}" y1="{Y(0):.1f}" x2="{X(k):.1f}" y2="{Y(1):.1f}" stroke="{ORANGE}" stroke-opacity="0.45" stroke-dasharray="2 3"/>'
        for k in (0.05, 0.28, 0.5, 0.72, 0.95)
    ]
    o.append(dots([(X(t), Y(f(t) + rnd.gauss(0, 0.06))) for t in (k / 24 + 0.01 for k in range(24))], TEAL, 2.0, 0.75))
    o.append(stroke(curve(X, Y, f, 40), WHITE, 2.0))
    return "".join(o)


def p_quantile(X, Y, rnd):
    """Quantile regression: fan of 10%, 50% and 90% lines over heteroscedastic data."""
    o = []
    for _ in range(40):
        t = rnd.uniform(0.02, 0.98)
        o.append(dots([(X(t), Y(0.12 + 0.5 * t + rnd.gauss(0, 0.03 + 0.12 * t)))], TEAL, 1.8, 0.6))
    for q, c, w in ((-1.28, ORANGE, 1.4), (0.0, WHITE, 2.0), (1.28, ORANGE, 1.4)):
        o.append(stroke(curve(X, Y, lambda t, q=q: 0.12 + 0.5 * t + q * (0.03 + 0.12 * t), 2), c, w))
    return "".join(o)


def p_robust(X, Y, rnd):
    """Robust (Huber) fit vs OLS pulled by two outliers."""
    pts = [(t, 0.15 + 0.5 * t + rnd.gauss(0, 0.04)) for t in (k / 13 + 0.02 for k in range(13))]
    out = [(0.8, 0.12), (0.9, 0.06)]
    return (
        stroke(curve(X, Y, lambda t: 0.25 + 0.22 * t, 2), GREY, 1.4, 0.7).replace("/>", ' stroke-dasharray="4 3"/>')
        + stroke(curve(X, Y, lambda t: 0.15 + 0.5 * t, 2), TEAL, 2.0)
        + dots([(X(t), Y(v)) for t, v in pts], TEAL, 2.2, 0.85)
        + dots([(X(t), Y(v)) for t, v in out], ORANGE, 3.0)
    )


def p_forest(X, Y, rnd):
    """Coefficient forest plot: estimates with 95% intervals around zero."""
    o = [f'<line x1="{X(0.42):.1f}" y1="{Y(0):.1f}" x2="{X(0.42):.1f}" y2="{Y(1):.1f}" stroke="{GREY}" stroke-opacity="0.6" stroke-dasharray="3 3"/>']
    rows = [(0.5, 0.12), (0.72, 0.1), (0.36, 0.09), (0.47, 0.15), (0.18, 0.08), (0.55, 0.16)]
    for k, (est, se) in enumerate(rows):
        v = 0.92 - k * 0.168
        sig = abs(est - 0.42) > se
        c = ORANGE if sig else TEAL
        o.append(f'<line x1="{X(est - se):.1f}" y1="{Y(v):.1f}" x2="{X(est + se):.1f}" y2="{Y(v):.1f}" stroke="{c}" stroke-width="1.6"/>')
        o.append(f'<rect x="{X(est) - 3:.1f}" y="{Y(v) - 3:.1f}" width="6" height="6" fill="{c}"/>')
    return "".join(o)


def p_survival(X, Y, rnd):
    """Kaplan–Meier curves for two groups with censoring ticks."""
    o = []
    for c, haz in ((TEAL, 1.0), (ORANGE, 2.4)):
        s, t, pts, ticks = 1.0, 0.0, [(X(0), Y(0.95))], []
        while t < 1:
            t += rnd.expovariate(14)
            if t >= 1:
                break
            if rnd.random() < 0.25:
                ticks.append((X(t), Y(0.95 * s)))
                continue
            s *= 1 - 0.07 * haz
            pts += [(X(t), pts[-1][1]), (X(t), Y(0.95 * s))]
        pts.append((X(1), pts[-1][1]))
        o.append(f'<path d="{poly(pts)}" fill="none" stroke="{c}" stroke-width="1.8"/>')
        o += [f'<line x1="{x:.1f}" y1="{y - 3:.1f}" x2="{x:.1f}" y2="{y + 3:.1f}" stroke="{c}" stroke-width="1.2"/>' for x, y in ticks]
    return "".join(o)


def p_path(X, Y, rnd):
    """Elastic-net coefficient paths as the penalty is relaxed."""
    o = [hline(X, Y, 0.5)]
    for k, (end, start) in enumerate(((0.95, 0.08), (0.12, 0.2), (0.8, 0.35), (0.3, 0.5), (0.68, 0.62), (0.4, 0.8))):
        ramp = lambda t, end=end, start=start: 0.5 + (end - 0.5) * max(0.0, (t - start) / (1 - start)) ** 0.8
        c = ORANGE if k == 0 else TEAL
        o.append(stroke(curve(X, Y, ramp, 40), c, 2.0 if k == 0 else 1.5, 1.0 if k == 0 else 0.8))
    return "".join(o)


PANELS = [p_ols, p_logistic, p_spline, p_quantile, p_robust, p_forest, p_survival, p_path]


# ---------------------------------------------------------------- text ----
def typst_svg(markup, size, color, weight="regular"):
    """Render one line of text with Typst; return (inner_svg, width, height) in pt."""
    src = (
        '#set page(width: auto, height: auto, margin: 0pt, fill: none)\n'
        f'#set text(font: "Lato", size: {size}pt, fill: rgb("{color}"), '
        f'weight: "{weight}", top-edge: "cap-height", bottom-edge: "descender")\n'
        f"{markup}\n"
    )
    with tempfile.TemporaryDirectory() as d:
        typ, out = os.path.join(d, "t.typ"), os.path.join(d, "t.svg")
        open(typ, "w").write(src)
        subprocess.run(
            ["typst", "compile", "--font-path", FONT_DIR, typ, out], check=True
        )
        svg = open(out).read()
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    w, h = float(m.group(1)), float(m.group(2))
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg).strip()
    return svg, w, h


def place(svg, w, h, x, y):
    """Position a Typst SVG with its top-left corner at (x, y)."""
    return re.sub(
        r"<svg ",
        f'<svg x="{x:.1f}" y="{y:.1f}" ',
        re.sub(r' (width|height)="[^"]*pt"', "", svg, count=2),
        count=1,
    ).replace("<svg ", f'<svg width="{w:.1f}" height="{h:.1f}" ', 1)


def fit_typst(markup, size, color, weight, max_w):
    """typst_svg, shrunk so the line is at most max_w wide."""
    svg, w, h = typst_svg(markup, size, color, weight)
    if w > max_w:
        svg, w, h = typst_svg(markup, size * max_w / w, color, weight)
    return svg, w, h


def text_block(x, y, mobile):
    s = 0.82 if mobile else 1.0
    max_w = 532 if mobile else 480
    word, ww, wh = fit_typst(
        f'{WORD}#text(fill: rgb("{ORANGE}"))[.]', 64 * s, WHITE, "bold", max_w
    )
    tag, tw, th = fit_typst(TAGLINE, 23 * s, TEAL, "regular", max_w)
    parts = [place(word, ww, wh, x, y), place(tag, tw, th, x, y + wh + 12 * s)]
    if not mobile:
        sub, sw, sh = fit_typst(SUBLINE, 16, GREY, "regular", max_w)
        parts.append(place(sub, sw, sh, x, y + wh + 12 + th + 12))
    return "".join(parts)


# ------------------------------------------------------------- graphic ----
def smooth_path(pts):
    """Catmull-Rom through pts as cubic Béziers."""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0 = pts[max(i - 1, 0)]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def ribbon(upper, lower):
    d = smooth_path(upper)
    d += f" L{lower[-1][0]:.1f},{lower[-1][1]:.1f}"
    d += smooth_path(lower[::-1])[len(f"M{lower[-1][0]:.1f},{lower[-1][1]:.1f}"):]
    return d + " Z"


def graphic(x0, x1, y0, y1, cols=4, rows=2, seed=7):
    """A grid of small panels, one PANELS entry each (a mini gallery)."""
    rnd = random.Random(seed)
    gap = 12
    pw = (x1 - x0 - gap * (cols - 1)) / cols
    ph = (y1 - y0 - gap * (rows - 1)) / rows
    panels = PANELS
    out = []
    for k, draw in enumerate(panels[: cols * rows]):
        px = x0 + (k % cols) * (pw + gap)
        py = y0 + (k // cols) * (ph + gap)
        out.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3" fill="{PANEL}"/>')
        for i in range(1, 4):
            gx = px + pw * i / 4
            gy = py + ph * i / 4
            out.append(f'<line x1="{gx:.1f}" y1="{py:.1f}" x2="{gx:.1f}" y2="{py + ph:.1f}" stroke="{WHITE}" stroke-opacity="0.06"/>')
            out.append(f'<line x1="{px:.1f}" y1="{gy:.1f}" x2="{px + pw:.1f}" y2="{gy:.1f}" stroke="{WHITE}" stroke-opacity="0.06"/>')
        m = 8  # inner margin
        X = lambda t, px=px: px + m + t * (pw - 2 * m)
        Y = lambda v, py=py: py + ph - m - v * (ph - 2 * m)
        out.append(draw(X, Y, rnd))
    return "".join(out)


def curve(X, Y, f, n=30):
    return smooth_path([(X(k / n), Y(f(k / n))) for k in range(n + 1)])


def stroke(d, c, w=1.6, op=1.0):
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-opacity="{op}" stroke-linejoin="round"/>'


def dots(pts, c, r=2.2, op=1.0):
    return "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" fill-opacity="{op}"/>' for x, y in pts)


def hline(X, Y, v, c=GREY, op=0.5, dash="3 3"):
    return f'<line x1="{X(0):.1f}" y1="{Y(v):.1f}" x2="{X(1):.1f}" y2="{Y(v):.1f}" stroke="{c}" stroke-opacity="{op}" stroke-dasharray="{dash}"/>'


def box(X, Y, t0, v0, t1, v1, c, op=1.0, rx=1.5, extra=""):
    """Rectangle spanning (t0, v0)–(t1, v1) in panel units."""
    x, y = X(t0), Y(max(v0, v1))
    w, h = X(t1) - X(t0), abs(Y(v0) - Y(v1))
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{c}" fill-opacity="{op}"{extra}/>'


def poly(pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


# ---------------------------------------------------------------- page ----
def banner(width, height, mobile):
    if mobile:
        gx0, gx1, gy0, gy1 = 34, 566, 132, 298
        text = text_block(34, 34, True)
    else:
        gx0, gx1, gy0, gy1 = 570, 1166, 28, 228
        text = text_block(66, 66, False)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="title description"><title id="title">{TITLE}</title>'
        f'<desc id="description">{DESC}</desc>'
        f'<rect width="{width}" height="{height}" fill="{NAVY}"/>'
        f'{graphic(gx0, gx1, gy0, gy1)}{text}</svg>\n'
    )


if __name__ == "__main__":
    for name, (w, h, mobile) in {
        "header.svg": (1200, 256, False),
        "header-mobile.svg": (600, 318, True),
    }.items():
        with open(os.path.join(HERE, name), "w") as fh:
            fh.write(banner(w, h, mobile))
        print("wrote", name)
