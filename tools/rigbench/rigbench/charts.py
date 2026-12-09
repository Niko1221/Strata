"""Self-contained SVG charts (no libraries). Colors are CSS variables set by the report page, so light and dark
mode both work; every mark carries a data-tip that the page's small script shows on hover."""
from __future__ import annotations

import html
import math

W, H = 640, 300
L, R, T, B = 64, 20, 16, 44


def esc(v) -> str:
    return html.escape(str(v), quote=True)


def fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float) and not v.is_integer():
        if abs(v) < 1:
            return f"{v:.3g}"
        return f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}"
    return f"{int(v):,}"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while True:
        ticks.append(round(v, 10))
        if v >= hi - step * 0.001:
            return ticks
        v += step


def _frame(xticks, xpos, xlabels, yticks, ypos, xlabel, ylabel):
    p = []
    for v in yticks:
        y = ypos(v)
        p.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="tick" x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{esc(fmt(v))}</text>')
    for v, lab in zip(xticks, xlabels):
        x = xpos(v)
        p.append(f'<text class="tick" x="{x:.1f}" y="{H - B + 16}" text-anchor="middle">{esc(lab)}</text>')
    p.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}"/>')
    p.append(f'<text class="label" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">{esc(xlabel)}</text>')
    p.append(f'<text class="label" transform="translate(14,{(T + H - B) / 2}) rotate(-90)" '
             f'text-anchor="middle">{esc(ylabel)}</text>')
    return p


def legend(names: list[str]) -> str:
    if len(names) < 2:
        return ""
    items = "".join(f'<span class="key"><i style="background:var(--s{i % 8 + 1})"></i>{esc(n)}</span>'
                    for i, n in enumerate(names))
    return f'<div class="legend">{items}</div>'


def line(series: dict[str, list[tuple]], xlabel: str, ylabel: str, logx: bool = False, unit: str = "",
         xfmt=None, marks: list[dict] | None = None, dots: bool = True, y0: bool = True,
         ymax: float | None = None) -> str:
    """series: name -> [(x, y), ...]. Missing y values break nothing; they are skipped."""
    pts = [(x, y) for s in series.values() for x, y in s if y is not None]
    if not pts:
        return '<p class="empty">No data.</p>'
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    tx = (lambda v: math.log2(v)) if logx else (lambda v: v)
    xlo, xhi = tx(min(xs)), tx(max(xs))
    if xhi == xlo:
        xlo, xhi = xlo - 1, xhi + 1
    yt = nice_ticks(0 if y0 else min(ys), ymax or max(ys) * 1.05 or 1)
    ylo, yhi = yt[0], yt[-1]
    xpos = lambda v: L + (tx(v) - xlo) / (xhi - xlo) * (W - L - R)
    ypos = lambda v: H - B - (v - ylo) / (yhi - ylo or 1) * (H - T - B)
    if logx or len(set(xs)) <= 12:
        xticks = sorted(set(xs))
    else:
        xticks = nice_ticks(min(xs), max(xs), 6)
    xfmt = xfmt or fmt
    p = _frame(xticks, xpos, [xfmt(v) for v in xticks], yt, ypos, xlabel, ylabel)
    for m in marks or []:
        x = xpos(m["t"])
        p.append(f'<line class="mark" x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}"/>'
                 f'<text class="marklabel" x="{x + 3:.1f}" y="{T + 10}">{esc(m["label"])}</text>')
    for i, (name, s) in enumerate(series.items()):
        s = sorted((x, y) for x, y in s if y is not None)
        if not s:
            continue
        color = f"var(--s{i % 8 + 1})"
        d = " ".join(f"{'M' if j == 0 else 'L'}{xpos(x):.1f},{ypos(y):.1f}" for j, (x, y) in enumerate(s))
        p.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        if dots:
            for x, y in s:
                tip = f"{name}: {fmt(y)}{unit} at {xfmt(x)}"
                p.append(f'<circle class="dot" cx="{xpos(x):.1f}" cy="{ypos(y):.1f}" r="4" fill="{color}" '
                         f'data-tip="{esc(tip)}"/><circle class="hit" cx="{xpos(x):.1f}" cy="{ypos(y):.1f}" r="12" '
                         f'data-tip="{esc(tip)}"/>')
        else:
            step = max(1, len(s) // 120)
            for x, y in s[::step]:
                p.append(f'<rect class="hit" x="{xpos(x) - 3:.1f}" y="{T}" width="6" height="{H - T - B}" '
                         f'data-tip="{esc(f"{name}: {fmt(y)}{unit} at {xfmt(x)}")}"/>')
    return legend(list(series)) + f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(ylabel)}">{"".join(p)}</svg>'


def bars(categories: list[str], series: dict[str, list], ylabel: str, unit: str = "", ymax: float | None = None) -> str:
    """Grouped vertical bars; series: name -> one value per category."""
    vals = [v for s in series.values() for v in s if v is not None]
    if not vals:
        return '<p class="empty">No data.</p>'
    yt = nice_ticks(0, ymax or max(vals) * 1.05 or 1)
    yhi = yt[-1]
    n, k = len(categories), len(series)
    slot = (W - L - R) / max(n, 1)
    bw = min(48, (slot * 0.75 - 2 * (k - 1)) / k)
    ypos = lambda v: H - B - v / (yhi or 1) * (H - T - B)
    xpos = lambda i: L + slot * (i + 0.5)
    p = _frame(list(range(n)), xpos, categories, yt, ypos, "", ylabel)
    for j, (name, s) in enumerate(series.items()):
        color = f"var(--s{j % 8 + 1})"
        for i, v in enumerate(s):
            if v is None:
                continue
            x = xpos(i) - (k * bw + 2 * (k - 1)) / 2 + j * (bw + 2)
            y = ypos(v)
            h = max(H - B - y, 0.5)
            r = min(4, bw / 2, h)
            tip = f"{name} · {categories[i]}: {fmt(v)}{unit}"
            # rounded top, square at the baseline
            p.append(f'<path class="bar" fill="{color}" data-tip="{esc(tip)}" d="M{x:.1f},{H - B} V{y + r:.1f} '
                     f'Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + bw - r:.1f} Q{x + bw:.1f},{y:.1f} {x + bw:.1f},'
                     f'{y + r:.1f} V{H - B} Z"/>')
            if n * k <= 16:
                p.append(f'<text class="val" x="{x + bw / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle">{esc(fmt(v))}</text>')
    return legend(list(series)) + f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(ylabel)}">{"".join(p)}</svg>'
