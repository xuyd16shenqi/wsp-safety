"""Minimal dependency-free SVG line/scatter plot with vertical CI bars and an optional log x-axis (for report figures on
machines without matplotlib). Metrics only."""
from __future__ import annotations

import math
from html import escape

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f"]


def _ticks(lo: float, hi: float, log: bool) -> list[float]:
    if log:
        return [10.0 ** k for k in range(math.floor(lo), math.ceil(hi) + 1)]
    span = hi - lo or 1.0
    step = 10 ** math.floor(math.log10(span / 4))
    for m in (1, 2, 5, 10):
        if span / (step * m) <= 6:
            step *= m
            break
    first = math.ceil(lo / step) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step) + 1)]


def plot(series: list[dict], title: str, xlabel: str, ylabel: str, xlog: bool = True, w: int = 760, h: int = 440,
         hline: float | None = None) -> str:
    """series: [{"name", "points": [(x, y, lo, hi) ...], "line": bool, "marker": "o"|"s"|"*", "hollow": bool, "color"?}];
    points with x <= 0 (log axis) or None are skipped."""
    pts = [(x, y, lo, hi) for s in series for (x, y, lo, hi) in s["points"] if x is not None and y is not None and (x > 0 or not xlog)]
    if not pts:
        return ""
    fx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    xs = [fx(p[0]) for p in pts]
    ys = [v for p in pts for v in (p[1], p[2], p[3]) if v is not None] + ([hline] if hline is not None else [])
    x0, x1 = min(xs), max(xs)
    if xlog:
        x0, x1 = math.floor(x0), math.ceil(x1)
    pad = (x1 - x0) * 0.05 or 0.5
    x0, x1 = (x0, x1) if xlog else (x0 - pad, x1 + pad)
    y0, y1 = min(ys), max(ys)
    yp = (y1 - y0) * 0.08 or 0.05
    y0, y1 = y0 - yp, y1 + yp
    L, R, T, B = 70, 190, 36, 52
    sx = lambda v: L + (fx(v) - x0) / (x1 - x0 or 1) * (w - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0 or 1) * (h - T - B)  # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="white"/>',
         f'<text x="{w / 2}" y="18" text-anchor="middle" font-size="13">{escape(title)}</text>']
    for t in _ticks(x0, x1, xlog):
        v = t if not xlog else t
        if not (x0 - 1e-9 <= fx(v) <= x1 + 1e-9):
            continue
        X = sx(v)
        lab = (f"1e{int(round(math.log10(v)))}" if xlog else f"{v:g}")
        o.append(f'<line x1="{X:.1f}" y1="{T}" x2="{X:.1f}" y2="{h - B}" stroke="#eee"/>'
                 f'<text x="{X:.1f}" y="{h - B + 14}" text-anchor="middle">{lab}</text>')
    for t in _ticks(y0, y1, False):
        Y = sy(t)
        o.append(f'<line x1="{L}" y1="{Y:.1f}" x2="{w - R}" y2="{Y:.1f}" stroke="#eee"/>'
                 f'<text x="{L - 6}" y="{Y + 4:.1f}" text-anchor="end">{t:g}</text>')
    if hline is not None:
        o.append(f'<line x1="{L}" y1="{sy(hline):.1f}" x2="{w - R}" y2="{sy(hline):.1f}" stroke="#999" stroke-dasharray="4 3"/>')
    o.append(f'<rect x="{L}" y="{T}" width="{w - L - R}" height="{h - T - B}" fill="none" stroke="#333"/>')
    o.append(f'<text x="{(L + w - R) / 2}" y="{h - 12}" text-anchor="middle">{escape(xlabel)}</text>')
    o.append(f'<text x="16" y="{(T + h - B) / 2}" text-anchor="middle" transform="rotate(-90 16 {(T + h - B) / 2})">{escape(ylabel)}</text>')
    for i, s in enumerate(series):
        c = s.get("color") or PALETTE[i % len(PALETTE)]
        p = sorted([q for q in s["points"] if q[0] is not None and q[1] is not None and (q[0] > 0 or not xlog)], key=lambda q: q[0])
        if not p:
            continue
        if s.get("line") and len(p) > 1:
            o.append('<polyline fill="none" stroke="{}" stroke-width="1.5"{} points="{}"/>'.format(
                c, ' stroke-dasharray="3 3"' if s.get("hollow") else "", " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _, _ in p)))
        for x, y, lo, hi in p:
            X, Y = sx(x), sy(y)
            if lo is not None and hi is not None:
                o.append(f'<line x1="{X:.1f}" y1="{sy(lo):.1f}" x2="{X:.1f}" y2="{sy(hi):.1f}" stroke="{c}" stroke-width="1"/>')
            fill = "white" if s.get("hollow") else c
            mk = s.get("marker", "o")
            if mk == "*":
                r1, r2 = 8, 3.4
                pts_ = " ".join(f"{X + (r1 if k % 2 == 0 else r2) * math.sin(k * math.pi / 5):.1f},"
                                f"{Y - (r1 if k % 2 == 0 else r2) * math.cos(k * math.pi / 5):.1f}" for k in range(10))
                o.append(f'<polygon points="{pts_}" fill="{fill}" stroke="{c}"/>')
            elif mk == "s":
                o.append(f'<rect x="{X - 4:.1f}" y="{Y - 4:.1f}" width="8" height="8" fill="{fill}" stroke="{c}"/>')
            else:
                o.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="4" fill="{fill}" stroke="{c}"/>')
        ly = T + 14 + 16 * i
        o.append(f'<circle cx="{w - R + 14}" cy="{ly - 4}" r="4" fill="{"white" if s.get("hollow") else c}" stroke="{c}"/>'
                 f'<text x="{w - R + 24}" y="{ly}">{escape(s["name"])}</text>')
    o.append("</svg>")
    return "\n".join(o)
