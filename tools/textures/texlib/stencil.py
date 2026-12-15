"""Procedural industrial stencil letterforms (no font files).

Glyphs are built from stroke centre-lines (polylines; curves are sampled rounded-square 'superellipse'
arcs) rendered as a signed distance field: each segment is a flat-ended box of half-width SW/2, internal
vertices get round joins, the glyph is clipped to the cap band [0, 1], and stencil bridges (the thin
gaps that hold a stencil's islands in place) are subtracted as rectangles.

Units: em (cap height = 1), x right, y up, baseline y = 0.
"""
import math
import numpy as np

F32 = np.float32
SW = 0.17                 # stroke width
E = SW / 2
GAP = 0.06                # bridge width
TRACK = 0.13              # letter spacing
P_ARC = 2.6               # superellipse exponent for curves (2 = ellipse, higher = squarer)


def arc(cx, cy, rx, ry, a0, a1, n=28, p=P_ARC):
    """Superellipse arc from angle a0 to a1 (degrees, ccw positive; a1 < a0 runs clockwise)."""
    t = np.radians(np.linspace(a0, a1, n))
    c, s = np.cos(t), np.sin(t)
    x = cx + rx * np.sign(c) * np.abs(c) ** (2.0 / p)
    y = cy + ry * np.sign(s) * np.abs(s) ** (2.0 / p)
    return [(float(a), float(b)) for a, b in zip(x, y)]


def _vslit(x, y0, y1, g=GAP):
    return (x, (y0 + y1) / 2, g / 2, (y1 - y0) / 2)


def _hslit(y, x0, x1, g=GAP):
    return ((x0 + x1) / 2, y, (x1 - x0) / 2, g / 2)


def _glyphs():
    G = {}
    x0 = SW + GAP                     # where bowls/arms start after the stem bridge
    # A: split apex
    W = 0.70
    G['A'] = (W, [[(0.085, -0.06), (W / 2, 1.08)], [(W - 0.085, -0.06), (W / 2, 1.08)],
                  [(0.16, 0.30), (W - 0.16, 0.30)]], [_vslit(W / 2, 0.52, 1.0)])
    # B
    W = 0.64
    ym = 0.515
    cu = ((1 - E) + ym) / 2
    cl = (ym + E) / 2
    up = [(x0, 1 - E), (0.34, 1 - E)] + arc(0.34, cu, W - 0.03 - E - 0.34, (1 - E) - cu, 90, -90) + [(x0, ym)]
    lo = [(x0, ym), (0.34, ym)] + arc(0.34, cl, W - E - 0.34, ym - cl, 90, -90) + [(x0, E)]
    G['B'] = (W, [[(E, 0), (E, 1)], up, lo], [])
    # C
    W = 0.64
    G['C'] = (W, [arc(W / 2, 0.5, W / 2 - E, 0.5 - E, 42, 318, n=48)], [])
    # D
    W = 0.66
    G['D'] = (W, [[(E, 0), (E, 1)],
                  [(x0, 1 - E), (0.30, 1 - E)] + arc(0.30, 0.5, W - E - 0.30, 0.5 - E, 90, -90, n=40) + [(x0, E)]], [])
    # E
    W = 0.58
    G['E'] = (W, [[(E, 0), (E, 1)], [(x0, 1 - E), (W, 1 - E)], [(x0, 0.5), (W - 0.06, 0.5)], [(x0, E), (W, E)]], [])
    # G
    W = 0.66
    G['G'] = (W, [arc(W / 2, 0.5, W / 2 - E, 0.5 - E, 45, 335, n=48), [(0.37, 0.43), (W - E, 0.43), (W - E, 0.12)]], [])
    # I
    G['I'] = (SW, [[(E, 0), (E, 1)]], [])
    # K
    W = 0.66
    G['K'] = (W, [[(E, 0), (E, 1)], [(x0 + 0.04, 0.40), (W - 0.03, 1.07)], [(x0 + 0.17, 0.60), (W - 0.01, -0.07)]],
              [_vslit(SW + GAP / 2, 0.0, 1.0)])
    # L
    W = 0.54
    G['L'] = (W, [[(E, 0), (E, 1)], [(x0, E), (W, E)]], [])
    # M
    W = 0.84
    G['M'] = (W, [[(E, 0), (E, 1)], [(W - E, 0), (W - E, 1)],
                  [(E + 0.01, 1.05), (W / 2, 0.24), (W - E - 0.01, 1.05)]], [])
    # N
    W = 0.68
    G['N'] = (W, [[(E, 0), (E, 1)], [(W - E, 0), (W - E, 1)], [(E + 0.02, 1.06), (W - E - 0.02, -0.06)]], [])
    # O
    W = 0.68
    G['O'] = (W, [arc(W / 2, 0.5, W / 2 - E, 0.5 - E, 0, 360, n=64)],
              [_vslit(W / 2, 0.75, 1.0), _vslit(W / 2, 0.0, 0.25)])
    # R
    W = 0.66
    ym = 0.47
    cu = ((1 - E) + ym) / 2
    G['R'] = (W, [[(E, 0), (E, 1)],
                  [(x0, 1 - E), (0.34, 1 - E)] + arc(0.34, cu, W - 0.02 - E - 0.34, (1 - E) - cu, 90, -90) + [(x0, ym)],
                  [(0.36, ym), (W - 0.04, -0.06)]], [])
    # S
    W = 0.62
    cu = (1 - E + 0.5) / 2
    cl = (0.5 + E) / 2
    ry = (1 - E) - cu
    G['S'] = (W, [arc(W / 2, cu, W / 2 - E, ry, 22, 270, n=36) + arc(W / 2, cl, W / 2 - E, ry, 90, -158, n=36)[1:]], [])
    # T
    W = 0.62
    G['T'] = (W, [[(0, 1 - E), (W, 1 - E)], [(W / 2, 0), (W / 2, 1 - SW - GAP)]], [])
    # Y
    W = 0.68
    G['Y'] = (W, [[(0.07, 1.07), (W / 2, 0.46)], [(W - 0.07, 1.07), (W / 2, 0.46)], [(W / 2, 0), (W / 2, 0.48)]], [])
    # hyphen / space
    G['-'] = (0.40, [[(0.03, 0.45), (0.37, 0.45)]], [])
    G[' '] = (0.34, [], [])
    # digits
    W = 0.58
    G['0'] = (W, [arc(W / 2, 0.5, W / 2 - E, 0.5 - E, 0, 360, n=64)], [_vslit(W / 2, 0.75, 1.0), _vslit(W / 2, 0.0, 0.25)])
    G['1'] = (0.42, [[(0.29, 0), (0.29, 1)], [(0.29, 0.955), (0.03, 0.76)]], [])
    G['2'] = (W, [arc(W / 2, 0.70, W / 2 - E, 0.30 - E + 0.0, 160, -38, n=36) + [(0.05, 0.08)], [(0, E), (W, E)]], [])
    c3 = 0.25
    G['3'] = (W, [arc(c3, 0.715, W - E - c3 - 0.02, 0.715 - (0.5), 150, -90, n=36),
                  arc(c3, 0.285, W - E - c3, 0.5 - 0.285, 90, -150, n=36), [(0.14, 0.5), (c3 + 0.02, 0.5)]], [])
    xs = W + 0.04 - 0.17
    G['4'] = (W + 0.04, [[(xs, 0), (xs, 1)], [(xs - 0.01, 0.99), (0.035, 0.30)], [(0, 0.30), (W + 0.04, 0.30)]],
              [_vslit(xs - E - GAP / 2, 0.42, 1.0)])
    G['5'] = (W, [[(W - 0.01, 1 - E), (E, 1 - E), (E, 0.56)],
                  [(E, 0.575), (0.25, 0.575)] + arc(0.25, 0.33, W - E - 0.25, 0.575 - 0.33, 90, -145, n=36)], [])
    six = [arc(W / 2, 0.5, W / 2 - E, 0.5 - E, 52, 205, n=28), arc(W / 2, 0.30, W / 2 - E, 0.30 - E, 0, 360, n=56)]
    G['6'] = (W, six, [_vslit(W / 2 + 0.05, 0.43, 0.62)])
    G['7'] = (W, [[(0, 1 - E), (W - 0.07, 1 - E), (0.17, -0.07)]], [])
    G['8'] = (0.60, [arc(0.30, 0.735, 0.30 - E - 0.025, 0.265 - 0.0, 0, 360, n=56),
                     arc(0.30, 0.27, 0.30 - E, 0.27 - 0.0, 0, 360, n=56)],
              [_vslit(0.30, 0.86, 1.0), _vslit(0.30, 0.0, 0.14)])
    # 9 = 6 rotated by 180 degrees
    nine = [[(W - x, 1 - y) for (x, y) in s] for s in six]
    G['9'] = (W, nine, [(W - (W / 2 + 0.05), 1 - 0.525, GAP / 2, 0.095)])
    return G


GLYPHS = _glyphs()


def _box_sdf(X, Y, ax, ay, bx, by, hw):
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy) + 1e-9
    ux, uy = dx / L, dy / L
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    u = (X - cx) * ux + (Y - cy) * uy
    v = -(X - cx) * uy + (Y - cy) * ux
    qx = np.abs(u) - L / 2
    qy = np.abs(v) - hw
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def glyph_sdf(ch, X, Y, sw=SW):
    """Signed distance (em, negative inside) of glyph `ch` at em coordinates X, Y (y up)."""
    W, strokes, gaps = GLYPHS[ch]
    d = np.full(X.shape, 10.0, F32)
    hw = sw / 2
    for st in strokes:
        for i in range(len(st) - 1):
            (ax, ay), (bx, by) = st[i], st[i + 1]
            if abs(ax - bx) + abs(ay - by) < 1e-6:
                continue
            np.minimum(d, _box_sdf(X, Y, ax, ay, bx, by, hw), out=d)
        for (px, py) in st[1:-1]:
            np.minimum(d, np.hypot(X - px, Y - py) - hw, out=d)
    d = np.maximum(d, np.maximum(-Y, Y - 1.0))
    for (cx, cy, gw, gh) in gaps:
        qx = np.abs(X - cx) - gw
        qy = np.abs(Y - cy) - gh
        g = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
        d = np.maximum(d, -g)
    return d.astype(F32)


def text_width(text, track=TRACK):
    ws = [GLYPHS[c][0] for c in text]
    return sum(ws) + track * (len(ws) - 1)


def render_text_sdf(text, h, w, cap_px, x0_px, base_px, track=TRACK, slant=0.0):
    """SDF in pixels (negative inside) of `text` laid out on an (h, w) image: cap height cap_px, left edge
    x0_px, baseline at row base_px (pixels from the top). Each glyph is evaluated in its own window."""
    out = np.full((h, w), 1e3, F32)
    xe = 0.0
    for c in text:
        W = GLYPHS[c][0]
        if GLYPHS[c][1]:
            gx0 = int(max(0, math.floor(x0_px + (xe - 0.15) * cap_px)))
            gx1 = int(min(w, math.ceil(x0_px + (xe + W + 0.15) * cap_px)))
            gy0 = int(max(0, math.floor(base_px - 1.15 * cap_px)))
            gy1 = int(min(h, math.ceil(base_px + 0.15 * cap_px)))
            yy, xx = np.mgrid[gy0:gy1, gx0:gx1].astype(F32)
            Y = (base_px - (yy + 0.5)) / cap_px
            X = ((xx + 0.5) - x0_px) / cap_px - xe - Y * slant
            d = glyph_sdf(c, X, Y) * cap_px
            np.minimum(out[gy0:gy1, gx0:gx1], d, out=out[gy0:gy1, gx0:gx1])
        xe += W + track
    return out
