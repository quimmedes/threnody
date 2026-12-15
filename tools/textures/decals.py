"""Decals — RGBA albedo (sRGB, straight alpha, colour bled under transparent texels) + tangent normal.

blood_splat_1..6   impact splatters: metaball body, spines ending in bulbs, satellite drops (elongated
                   radially, with tails), aerosol mist, optional gravity drips; meniscus normal
blood_smear_1..3   drag / finger-drag / wipe smears: striated along the stroke, dry-brush break-up
blood_drag_1..2    straight 2 m drag-trail segments (torso band, limb streaks, snags, drops) whose ragged ends chain
blood_pool_1..2    viscous pools (fresh; older with clot + serum halo)
blood_drip_1..3    vertical wall runs from a splash band, beads and terminal bulbs
blood_handprint_1  procedural hand silhouette, uneven transfer with creases, dragged downwards
blood_boot_1..4    work-boot prints (L heavy, R, L, R fading): lugged outsole, pressure-weighted mottled transfer,
                   heel slip and squeeze-out on the soaked one; toe toward +x, walker's left toward +y
paper_litter_1..2  dropped sheets: aged paper, print rows/tables/headers, folds, dog-ears, torn edges, rings, scuffs
scorch_1..2        radial blast soot (blistered paint) / rising soot plume
impact_metal_1..3  rivet hits: dented crater + lip, chipped paint & primer, cracks, heat tint, soot;
                   glancing gouge; puncture with torn petals
leak_streak_1..3   rust run-off from a bolt / water stain from a seam / rust + mineral crust
grime_1..3         dirt patch / oil stain with tide lines / kick-up mud at a wall base
stencil_*          procedural bridged stencil letterforms, sprayed paint (soft underspray, overspray
                   specks, runs, chips, fading); hazard stripe band (tiles horizontally)

Colours are physical (linear) albedo, already 'final' (tint 1). Stencils are neutral off-white so they can
be tinted; the hazard stripe is yellow/black.
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy import ndimage as ndi
from texlib.core import *
from texlib.dfield import Field, noise, coords, iso, inner_dist, outer_dist, blur, save_decal
from texlib import stencil

TAU = 2 * math.pi
B_THICK = np.array([0.040, 0.0025, 0.0021], F32)
B_MID = np.array([0.095, 0.0060, 0.0048], F32)
B_THIN = np.array([0.20, 0.020, 0.013], F32)


def periodic_1d(r, kmin, kmax, beta=1.5, m=4096):
    """random smooth periodic function of an angle (returns callable, unit std)."""
    t = np.linspace(0, TAU, m, endpoint=False)
    ks = np.arange(kmin, kmax + 1)
    a = r.normal(0, 1, ks.size) * ks ** (-beta / 2)
    ph = r.uniform(0, TAU, ks.size)
    v = (a[:, None] * np.cos(ks[:, None] * t[None, :] + ph[:, None])).sum(0)
    v = (v - v.mean()) / (v.std() + 1e-9)
    tt = np.r_[t, TAU]
    vv = np.r_[v, v[0]]
    return lambda th: np.interp(np.mod(th, TAU), tt, vv).astype(F32)


def edge_warp(F, seed, amp=2.0, k=(30, 160)):
    h, w = F.shape
    dx = noise(h, w, seed, kmin=k[0], kmax=k[1], beta=1.6) * amp
    dy = noise(h, w, seed + 1, kmin=k[0], kmax=k[1], beta=1.6) * amp
    X, Y = coords(h, w)
    return ndi.map_coordinates(F, [Y - 0.5 + dy, X - 0.5 + dx], order=1, mode='nearest').astype(F32)


def blood_shade(F, alpha, px_m, seed, thick_m=0.0006, menis_px=4.0, old=0.0):
    """colour / alpha / height for a blood coverage built from a metaball field F (threshold 0.5)."""
    h, w = F.shape
    r = rng(seed)
    edt = inner_dist(alpha)
    T = np.clip((F - 0.5) / 1.6, 0, 1) ** 0.7
    mott = noise(h, w, int(r.integers(1 << 30)), kmin=6, kmax=120, beta=1.4)
    col = B_MID + (B_THICK - B_MID) * T[..., None]
    rim = np.exp(-edt / 2.5)
    col = col + (B_THIN - col) * (rim * 0.45 * (1 - old))[..., None]
    col *= (1 + mott * 0.08)[..., None]
    if old > 0:   # drying: darker, browner, coffee-ring rim
        brown = np.array([0.055, 0.012, 0.008], F32)
        col = col + (brown - col) * (old * 0.6)
        col *= (1 - old * 0.35 * np.exp(-edt / 3.0))[..., None]
    a = alpha * (0.80 + 0.20 * smoothstep(0.0, 4.0, edt))
    hgt = thick_m * (1 - np.exp(-edt / menis_px)) * (0.45 + 0.55 * T)
    hgt = blur(hgt, 0.8)
    return np.clip(col, 0, 1), np.clip(a, 0, 1), hgt


# ------------------------------------------------------------------------------------ blood splat
def blood_splat(seed, n=1024, size=1.0, body=1.0, spines=(10, 20), sats=(80, 160), mist=600, drips=0,
                direction=None, spread=TAU, elong=1.0):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    F = Field(n, n)
    cx = n / 2 + r.normal(0, n * 0.015)
    cy = n / 2 + r.normal(0, n * 0.015) - (n * 0.08 if drips else 0)
    R0 = n * 0.11 * body
    dirv = direction if direction is not None else 0.0

    def ang():
        return dirv + r.uniform(-spread / 2, spread / 2) if direction is not None else r.uniform(0, TAU)
    # body
    for _ in range(int(r.integers(5, 10))):
        a, d = r.uniform(0, TAU), R0 * r.uniform(0, 0.55)
        ox, oy = d * math.cos(a), d * math.sin(a)
        if direction is not None:
            ox += math.cos(dirv) * R0 * 0.5 * elong * r.uniform(0, 1)
            oy += math.sin(dirv) * R0 * 0.5 * elong * r.uniform(0, 1)
        F.blob(cx + ox, cy + oy, R0 * r.uniform(0.40, 0.72), R0 * r.uniform(0.40, 0.72), r.uniform(0, math.pi), amp=1.0)
    # spines (radial fingers that end in a bulb, sometimes breaking into drops)
    for _ in range(int(r.integers(*spines))):
        th = ang()
        L = R0 * r.uniform(0.6, 2.2) * (1 + (elong - 1) * max(0.0, math.cos(th - dirv)))
        w0 = R0 * r.uniform(0.10, 0.20)
        m = 14
        t = np.linspace(0, 1, m)
        bend = r.normal(0, 0.08)
        rr = R0 * 0.55 + L * t
        thp = th + bend * t ** 2
        pts = np.c_[cx + rr * np.cos(thp), cy + rr * np.sin(thp)]
        rad = w0 * (1 - 0.75 * t) + 0.5
        F.capsule(pts, rad, amp=1.0, profile='gauss')
        tip = pts[-1]
        F.blob(tip[0], tip[1], w0 * r.uniform(0.35, 0.6), amp=1.0)
        # detached droplets beyond the tip
        dd = 0.0
        for _ in range(int(r.integers(0, 4))):
            dd += r.uniform(1.0, 3.0) * w0
            s_ = w0 * r.uniform(0.18, 0.4)
            F.blob(tip[0] + dd * math.cos(thp[-1]), tip[1] + dd * math.sin(thp[-1]), s_ * 1.6, s_, thp[-1], amp=1.0)
    # satellites: elongated radially with a tail pointing away from the origin
    for _ in range(int(r.integers(*sats))):
        th = ang()
        dist = R0 * (1.25 + r.exponential(0.9))
        if direction is not None:
            dist *= 1 + (elong - 1) * max(0.0, math.cos(th - dirv))
        s_ = R0 * 0.085 * (R0 / dist) ** 0.7 * math.exp(r.normal(0, 0.45))
        s_ = max(s_, 1.3)
        asp = 1 + min(2.5, max(0.0, dist / R0 - 1.2) * r.uniform(0.2, 0.7))
        x, y = cx + dist * math.cos(th), cy + dist * math.sin(th)
        F.blob(x, y, s_ * asp, s_, th, amp=1.0)
        if asp > 1.5 and r.random() < 0.7:
            tl = s_ * asp * r.uniform(1.2, 2.2)
            F.capsule([(x, y), (x + tl * math.cos(th), y + tl * math.sin(th))], [s_ * 0.45, s_ * 0.18], amp=1.0)
    # mist: tiny drops
    for _ in range(mist):
        th = ang()
        dist = R0 * (1.1 + r.exponential(1.1))
        s_ = r.uniform(0.7, 1.8)
        F.blob(cx + dist * math.cos(th), cy + dist * math.sin(th), s_, amp=1.0)
    # gravity drips (image down = +y)
    for _ in range(drips):
        x0 = cx + r.uniform(-0.75, 0.75) * R0
        y0 = cy + R0 * r.uniform(0.2, 0.55)
        L = n * r.uniform(0.08, 0.42)
        w0 = r.uniform(3.0, 7.0) * n / 1024
        m = 24
        t = np.linspace(0, 1, m)
        wob = np.cumsum(r.normal(0, 0.6, m)) * n / 1024
        pts = np.c_[x0 + wob, y0 + L * t]
        rad = w0 * (1 - 0.35 * t) * (1 + 0.15 * np.sin(t * r.uniform(5, 12) + r.uniform(0, 6)))
        F.capsule(pts, rad, amp=1.0)
        F.blob(pts[-1, 0], pts[-1, 1] + w0 * 0.5, w0 * 1.25, w0 * 1.5, amp=1.0)
    Fw = edge_warp(F.a, S(), amp=1.6 * n / 1024)
    alpha = iso(Fw, 0.5)
    col, a, hgt = blood_shade(Fw, alpha, size / n, S())
    return col, a, hgt


# ------------------------------------------------------------------------------------ smears
def path_coords(X, Y, pts):
    """(s, t, d): arclength of nearest point, signed lateral offset, distance to the polyline."""
    P = np.asarray(pts, F32)
    best = np.full(X.shape, np.inf, F32)
    S_ = np.zeros(X.shape, F32)
    T_ = np.zeros(X.shape, F32)
    acc = 0.0
    for i in range(len(P) - 1):
        ax, ay = P[i]
        bx, by = P[i + 1]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy) + 1e-9
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / (L * L), 0, 1)
        px_, py_ = X - ax - t * dx, Y - ay - t * dy
        d = np.hypot(px_, py_)
        m = d < best
        best = np.where(m, d, best)
        S_ = np.where(m, acc + t * L, S_)
        T_ = np.where(m, (px_ * dy - py_ * dx) / L, T_)
        acc += L
    return S_, T_, best, acc


def smear_field(h, w, r, paths, width, dens0=1.0, decay=1.0, stri_k=70, dry=0.5):
    """coverage of drag smears along paths (list of polylines), half-width px; returns (cover, density)."""
    X, Y = coords(h, w)
    cov = np.zeros((h, w), F32)
    den = np.zeros((h, w), F32)
    ns = 512
    stri = standardize(aniso_lines(ns, int(r.integers(1 << 30)), k_across=stri_k, k_along=2.0, angle=0.0, width=0.5)
                       + 0.5 * aniso_lines(ns, int(r.integers(1 << 30)), k_across=stri_k * 2.5, k_along=3.0, angle=0.0, width=0.5))
    lw = noise(h, w, int(r.integers(1 << 30)), kmin=2, kmax=10, beta=2.0)          # lateral wobble of streaks
    rag = noise(h, w, int(r.integers(1 << 30)), kmin=20, kmax=160, beta=1.3)        # ragged edges
    blot = noise(h, w, int(r.integers(1 << 30)), kmin=3, kmax=24, beta=1.8)         # density blotches
    coarse = standardize(aniso_lines(ns, int(r.integers(1 << 30)), k_across=max(6, stri_k // 5), k_along=1.5, angle=0.0, width=0.6))
    for pts in paths:
        s, t, d, L = path_coords(X, Y, pts)
        u = s / L
        wv = periodic_1d(r, 1, 6, 2.0)
        hw = width * (0.8 + 0.12 * wv(u * TAU)) * (1 - 0.35 * smoothstep(0.5, 1.0, u))
        tw = t + lw * hw * 0.12
        xs_ = (s / L) * ns * (L / (width * 30))
        st = sample_wrap(stri, xs_, tw / hw * 26 + ns / 2)
        sc = sample_wrap(coarse, xs_ * 0.5, tw / hw * 26 + ns / 2)
        stt = 0.75 * st + 0.55 * sc
        prof = 1 - (np.abs(tw) / hw) ** 2.2 + 0.12 * rag
        thr = -0.25 + 0.95 * dry * smoothstep(0.15, 1.0, u) ** decay
        c = prof + 0.38 * stt - thr
        c = np.where(np.abs(t) < hw * 1.5, c, -1.0)
        cv = smoothstep(0.0, 0.09, c)
        # both ends fade to zero (texels beyond an end all map to u = 0 or 1: a non-zero value there smeared a
        # half-alpha band out to the image border)
        cv *= smoothstep(0.0, 0.05, 1.0 - u) * smoothstep(0.0, 0.03, u)
        base = dens0 * (1 - 0.6 * u ** 0.8) * (0.78 + 0.22 * np.clip(stt, -1, 1)) * (0.8 + 0.2 * np.clip(blot, -1.5, 1.5))
        cov = np.maximum(cov, cv)
        den = np.maximum(den, np.clip(base, 0, 1) * (cv > 0.01))
    return cov, den


def blood_smear(seed, h, w, size, kind):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    px = size[0] / w
    if kind == 'drag':
        xs = np.linspace(w * 0.06, w * 0.95, 24)
        ys = h * 0.5 + np.sin(np.linspace(0, 1, 24) * 2.2 + 0.4) * h * 0.08
        paths = [np.c_[xs, ys]]
        cov, den = smear_field(h, w, r, paths, width=h * 0.2, decay=1.0, stri_k=60, dry=0.75)
        F = Field(h, w)
        for _ in range(6):        # where the body lay: heavier pooled start, smeared along the path
            F.blob(w * 0.13 + r.normal(0, w * 0.05), h * 0.5 + r.normal(0, h * 0.06), h * r.uniform(0.07, 0.13),
                   h * r.uniform(0.04, 0.08), r.normal(0, 0.3), amp=0.9)
        pool = iso(edge_warp(F.a, S(), 2.5), 0.5)
        cov = np.maximum(cov, pool)
        den = np.maximum(den, pool * 0.85)
    elif kind == 'fingers':
        F = Field(h, w)
        top = h * 0.12
        paths = []
        for i in range(4):
            x0 = w * (0.31 + i * 0.125) + r.normal(0, 3)
            y0 = top + [0.03, 0.0, 0.01, 0.05][i] * h
            L = h * r.uniform(0.5, 0.75) * (0.8 if i in (0, 3) else 1.0)
            t = np.linspace(0, 1, 20)
            xs = x0 + np.cumsum(r.normal(0, 1.0, 20)) + t ** 1.5 * r.normal(0, w * 0.05)
            paths.append(np.c_[xs, y0 + L * t])
            F.blob(x0, y0 + 10, w * 0.028, w * 0.04, 0.0, amp=0.8)
        palm = iso(edge_warp(F.a, S(), 1.2), 0.5)
        cov, den = smear_field(h, w, r, paths, width=w * 0.034, decay=1.1, stri_k=30, dry=0.85)
        cov = np.maximum(cov, palm * 0.95)
        den = np.maximum(den, palm)
    else:   # wipe arc (kept inside the image: a stroke cut by the border left a hard half-alpha edge)
        t = np.linspace(0, 1, 30)
        ang_ = math.pi * (1.0 - 1.0 * t)
        xs = w * 0.5 + np.cos(ang_) * w * 0.36
        ys = h * 0.8 - np.sin(ang_) * h * 0.58
        cov, den = smear_field(h, w, r, [np.c_[xs, ys]], width=h * 0.14, decay=0.8, dens0=0.85, stri_k=70, dry=0.9)
    edt = inner_dist(cov)
    mott = noise(h, w, S(), kmin=4, kmax=100, beta=1.5)
    T = np.clip(den, 0, 1)
    col = B_MID + (B_THICK - B_MID) * (T ** 1.2)[..., None]
    thin = 1 - T
    col = col + (B_THIN - col) * (thin * 0.3)[..., None]
    col *= (1 + 0.1 * mott)[..., None]
    a = cov * (0.68 + 0.32 * T)
    hgt = blur(0.00025 * cov * (0.3 + 0.7 * T) * (1 - np.exp(-edt / 2.0)), 0.7)
    return np.clip(col, 0, 1), np.clip(a, 0, 1), hgt


def blood_drag(seed, h=512, w=2048, size=(2.0, 0.5), limbs=2):
    """Straight, chainable drag trail: a bleeding body pulled toward +x (image right). Torso band ~0.25 m wide with
    fibre striations, dry-brush break-up toward its edges and drier stretches, heavier re-wetted patches where the
    body snagged, intermittent narrow limb streaks (heels / a trailing hand) beside it, and a few flicked drops.
    Both ends fade out raggedly, every striation ending at its own x, so overlapping copies laid end to end read as
    one continuous trail."""
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(h, w)
    u = X / w
    wv, wv2 = periodic_1d(r, 1, 3, 2.0), periodic_1d(r, 2, 6, 2.0)
    yc = h * 0.5 + h * 0.045 * wv(u * math.pi)                       # half a period: the ends don't have to match
    hw = h * 0.25 * (0.86 + 0.14 * wv2(u * math.pi))
    t = (Y - yc) / hw                                                   # -1..1 across the torso band
    ns = 512
    stri = standardize(aniso_lines(ns, S(), k_across=64, k_along=1.5, angle=0.0, width=0.5)
                       + 0.5 * aniso_lines(ns, S(), k_across=150, k_along=2.5, angle=0.0, width=0.5))
    coarse = standardize(aniso_lines(ns, S(), k_across=12, k_along=1.2, angle=0.0, width=0.6))
    xs_ = u * ns * 0.45
    ts_ = t * ns * 0.22 + ns / 2
    st = sample_wrap(stri, xs_, ts_)
    sc = sample_wrap(coarse, xs_ * 0.6, ts_)
    stt = 0.7 * st + 0.6 * sc
    rag = noise(h, w, S(), kmin=40, kmax=300, beta=1.2)
    dryx = noise(h, w, S(), kmin=2, kmax=8, beta=2.0, stretch=6.0, angle=math.pi / 2)  # drier / wetter stretches along the drag (constant across)
    blot = noise(h, w, S(), kmin=6, kmax=40, beta=1.8)
    # staggered, striation-aligned ends: the fade position depends only on the lateral coordinate
    endA = sample_wrap(standardize(aniso_lines(ns, S(), k_across=40, k_along=0.6, width=0.7)), xs_ * 0 + 7.0, ts_)
    endB = sample_wrap(standardize(aniso_lines(ns, S(), k_across=40, k_along=0.6, width=0.7)), xs_ * 0 + 7.0, ts_)
    # (fades start 1-11 % in from the border: nothing may reach the image edge, the atlas would cut it square)
    ends = smoothstep(0.0, 0.09, u - 0.06 - 0.04 * np.clip(endA, -1.25, 1.25)) * smoothstep(0.0, 0.09, 0.94 - u - 0.04 * np.clip(endB, -1.25, 1.25))
    prof = 1 - np.abs(t) ** 2.4 + 0.14 * rag
    thr = 0.02 + 0.22 * np.clip(dryx, -1.5, 1.5) + 0.25 * smoothstep(0.55, 1.0, np.abs(t))
    c = prof + 0.42 * stt - thr
    cov = smoothstep(0.0, 0.08, c) * (np.abs(t) < 1.4) * ends
    den = (0.85 + 0.15 * np.clip(stt, -1, 1)) * (0.78 + 0.22 * np.clip(blot, -1.5, 1.5)) * (0.9 - 0.25 * np.clip(dryx, -1, 1.2))
    # where the body snagged: heavier, pooled smudges on the band, smeared out toward +x
    F = Field(h, w)
    for _ in range(int(r.integers(2, 4))):
        x0 = w * r.uniform(0.18, 0.8)
        y0 = h * 0.5 + h * 0.045 * wv(x0 / w * math.pi) + r.normal(0, h * 0.05)
        for k in range(5):
            F.blob(x0 + k * h * 0.07 + r.normal(0, h * 0.02), y0 + r.normal(0, h * 0.03), h * r.uniform(0.06, 0.1) * (1 - k * 0.12),
                   h * r.uniform(0.04, 0.07), r.normal(0, 0.15), amp=0.9 - k * 0.12)
    snag = iso(edge_warp(F.a, S(), 2.0), 0.5) * ends
    cov = np.maximum(cov, snag * smoothstep(0.0, 0.3, 0.6 + 0.4 * stt))
    den = np.maximum(den, snag * (1.05 + 0.1 * np.clip(stt, -1, 1)))
    # limb streaks beside the torso: narrow, striated, intermittent (lifted off the deck now and then)
    for i in range(limbs):
        side = 1 if i % 2 == 0 else -1
        off = side * h * r.uniform(0.3, 0.38)
        lwv = periodic_1d(r, 2, 7, 1.6)
        yl = yc + off + h * 0.03 * lwv(u * math.pi)
        lw = h * r.uniform(0.025, 0.04)
        onN = noise(h, w, S(), kmin=2, kmax=6, beta=2.0, stretch=8.0, angle=math.pi / 2) + 0.3
        sl = sample_wrap(stri, xs_ * 1.3 + 91.0, (Y - yl) / lw * ns * 0.05 + ns / 2)
        # each streak lifts off at its own x (striation-staggered) and the limb mark narrows as it does
        on = smoothstep(-0.2, 0.6, onN + 0.3 * np.clip(sl, -1.5, 1.5))
        tl = (Y - yl) / (lw * (0.35 + 0.65 * smoothstep(-0.3, 0.6, onN)))
        cl = (1 - np.abs(tl) ** 2.0 + 0.2 * rag + 0.45 * sl - 0.15) * on
        lc = smoothstep(0.0, 0.1, cl) * (np.abs(tl) < 1.6) * ends
        cov = np.maximum(cov, lc)
        den = np.maximum(den, lc * (0.7 + 0.15 * np.clip(sl, -1, 1)))
    # flicked drops, elongated along the drag, mostly near the band edges
    D = Field(h, w)
    for _ in range(int(r.integers(18, 30))):
        x0 = w * r.uniform(0.08, 0.92)
        y0 = h * 0.5 + r.choice([-1, 1]) * h * r.uniform(0.28, 0.46)
        rr_ = h * r.uniform(0.006, 0.016)
        D.blob(x0, y0, rr_ * r.uniform(1.4, 3.0), rr_, r.normal(0, 0.12), amp=1.0)
    drops = iso(edge_warp(D.a, S(), 0.8), 0.5) * ends
    cov = np.maximum(cov, drops)
    den = np.maximum(den, drops * 0.95)
    edt = inner_dist(cov)
    mott = noise(h, w, S(), kmin=4, kmax=120, beta=1.5)
    T = np.clip(den, 0, 1)
    col = B_MID + (B_THICK - B_MID) * (T ** 1.2)[..., None]
    col = col + (B_THIN - col) * ((1 - T) * 0.35)[..., None]
    col *= (1 + 0.1 * mott)[..., None]
    a = cov * (0.66 + 0.34 * T)
    hgt = blur(0.00025 * cov * (0.3 + 0.7 * T) * (1 - np.exp(-edt / 2.0)), 0.7)
    return np.clip(col, 0, 1), np.clip(a, 0, 1), hgt


# ------------------------------------------------------------------------------------ pools
def blood_pool(seed, n=1024, size=1.6, old=False):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    F = Field(n, n)
    cx, cy = n / 2, n / 2
    R0 = n * 0.19
    for i in range(int(r.integers(4, 7))):
        a, d = r.uniform(0, TAU), R0 * r.uniform(0.1, 0.9) * (1 if i else 0)
        F.blob(cx + d * math.cos(a), cy + d * math.sin(a), R0 * r.uniform(0.5, 0.9), R0 * r.uniform(0.5, 0.9),
               r.uniform(0, math.pi), amp=1.0, power=2.6)
    for _ in range(int(r.integers(3, 6))):       # flow lobes
        a = r.uniform(0, TAU)
        d = R0 * r.uniform(0.9, 1.4)
        F.capsule([(cx + 0.5 * d * math.cos(a), cy + 0.5 * d * math.sin(a)), (cx + d * math.cos(a), cy + d * math.sin(a))],
                  [R0 * 0.35, R0 * r.uniform(0.15, 0.28)], amp=1.0)
    for _ in range(int(r.integers(15, 40))):     # satellite drops
        a = r.uniform(0, TAU)
        d = R0 * (1.3 + r.exponential(0.6))
        F.blob(cx + d * math.cos(a), cy + d * math.sin(a), r.uniform(2, 9) * n / 1024, amp=1.0)
    lowf = noise(n, n, S(), kmin=2, kmax=10, beta=2.5)
    Fw = edge_warp(F.a + lowf * 0.06, S(), amp=3.0, k=(8, 60))
    alpha = iso(Fw, 0.5)
    col, a, hgt = blood_shade(Fw, alpha, size / n, S(), thick_m=0.0025, menis_px=7.0, old=0.6 if old else 0.0)
    if old:
        # serum halo (pale, translucent) and dark clotted core
        halo_m = iso(edge_warp(blur(F.a, 4.0) * 1.0 + lowf * 0.04, S(), amp=3.0, k=(6, 40)), 0.40)
        halo = np.clip(halo_m - alpha, 0, 1)
        serum = np.array([0.22, 0.09, 0.045], F32)
        col = col * alpha[..., None] / np.maximum(alpha, 1e-3)[..., None]
        col = np.where(halo[..., None] > alpha[..., None], serum, col)
        a = np.maximum(a, halo * 0.16)
        clot = soft_threshold(noise(n, n, S(), kmin=3, kmax=24, beta=2.2), 0.4, 0.9) * smoothstep(4, 60, inner_dist(alpha))
        col = col * (1 - clot[..., None] * 0.45)
        hgt = hgt + blur(clot, 2.0) * 0.0006
        hgt = hgt + 0.00008 * halo
    return np.clip(col, 0, 1), np.clip(a, 0, 1), hgt


# ------------------------------------------------------------------------------------ drips
def blood_drip(seed, h=1024, w=512, size=(0.6, 1.2), ndrips=(6, 12)):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    F = Field(h, w)
    top = h * r.uniform(0.07, 0.12)
    for _ in range(int(r.integers(10, 18))):   # splash band: uneven blobs with gaps
        sz = w * r.uniform(0.02, 0.08)
        F.blob(w * r.uniform(0.1, 0.9), top + r.normal(0, h * 0.03), sz * r.uniform(1.0, 1.8), sz, r.normal(0, 0.5), amp=1.0)
    for _ in range(int(r.integers(30, 60))):
        F.blob(w * r.uniform(0.05, 0.95), top + r.normal(0, h * 0.05), r.uniform(1.5, 4.5), amp=1.0)
    for _ in range(int(r.integers(*ndrips))):
        x0 = w * r.uniform(0.16, 0.84)
        L = h * min(0.86, 0.12 + r.exponential(0.3))
        w0 = r.uniform(2.6, 6.5)
        m = 40
        t = np.linspace(0, 1, m)
        wob = np.cumsum(r.normal(0, 0.45, m)) + np.sin(t * r.uniform(2, 6)) * r.uniform(0, 4)
        pts = np.c_[x0 + wob, top + h * 0.02 + L * t]
        rad = w0 * (1 - 0.45 * t) * (1 + 0.25 * np.maximum(0, np.sin(t * r.uniform(8, 20) + r.uniform(0, 6))) ** 4)
        F.capsule(pts, rad, amp=1.0)
        F.blob(pts[-1, 0], pts[-1, 1] + w0 * 0.6, w0 * 1.2, w0 * 1.55, amp=1.0)
    Fw = edge_warp(F.a, S(), amp=1.0)
    alpha = iso(Fw, 0.5)
    col, a, hgt = blood_shade(Fw, alpha, size[0] / w, S(), thick_m=0.0012, menis_px=3.0)
    return col, a, hgt


# ------------------------------------------------------------------------------------ handprint
def blood_handprint(seed, h=1024, w=512, size=(0.3, 0.6)):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    px = size[0] / w                                 # m per px
    X, Y = coords(h, w)
    cxm, cym = w * 0.5, h * 0.36                     # palm centre (px)
    rot = r.normal(0, 0.12)
    c, s = math.cos(rot), math.sin(rot)
    # local metric coordinates: u right, v up (towards the fingers)
    u = ((X - cxm) * c + (Y - cym) * s) * px          # rotated frame, v flipped so +v points up the image
    v = ((X - cxm) * s - (Y - cym) * c) * px

    def capsule_sdf(ax, ay, bx, by, rad):
        dx, dy = bx - ax, by - ay
        t = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        return np.hypot(u - ax - t * dx, v - ay - t * dy) - rad
    # palm: rounded box
    qx = np.abs(u) - 0.034
    qy = np.abs(v + 0.004) - 0.040
    palm = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - 0.010
    d = palm
    fingers = [(-0.032, 0.045, 0.058, -0.20, 0.0085), (-0.011, 0.050, 0.070, -0.06, 0.0092),
               (0.011, 0.049, 0.066, 0.06, 0.0090), (0.031, 0.043, 0.052, 0.18, 0.0080)]
    joints = []
    for (fx, fy, L, a, rad) in fingers:
        a += r.normal(0, 0.05)
        ex, ey = fx + math.sin(a) * L, fy + math.cos(a) * L
        d = np.minimum(d, capsule_sdf(fx, fy, ex, ey, rad))
        joints += [(fx + math.sin(a) * L * f, fy + math.cos(a) * L * f, a, rad) for f in (0.38, 0.70)]
    tx, ty = -0.040, -0.012
    ta = -1.0 + r.normal(0, 0.06)
    ex, ey = tx + math.sin(ta) * 0.052, ty + math.cos(ta) * 0.052
    d = np.minimum(d, capsule_sdf(tx, ty, ex, ey, 0.0105))
    d = np.minimum(d, capsule_sdf(-0.025, -0.035, tx, ty, 0.014))   # thenar pad
    mask = np.clip(0.5 - d / px, 0, 1)
    # uneven transfer: blotches + skin ridges + palm/finger creases without blood
    blot = noise(h, w, S(), kmin=10, kmax=160, beta=1.5)
    ridge = band(1024, S(), 260, 0.35)[:h, :w] if h <= 1024 and w <= 1024 else 0
    trans = smoothstep(-1.9, -1.0, blot) * (0.8 + 0.2 * np.clip(ridge, -1, 1))
    crease = np.zeros_like(mask)
    for (jx, jy, a, rad) in joints:      # flexion creases across fingers
        ca, sa = math.cos(a), math.sin(a)
        along = (u - jx) * sa + (v - jy) * ca
        across = (u - jx) * ca - (v - jy) * sa
        crease = np.maximum(crease, np.exp(-(along / 0.0012) ** 2) * (np.abs(across) < rad * 1.2))
    for (p0, p1, p2) in [((-0.040, 0.026), (-0.005, 0.016), (0.040, 0.030)), ((-0.040, 0.008), (0.0, 0.004), (0.025, 0.018)),
                         ((-0.018, 0.040), (-0.030, 0.0), (-0.012, -0.040))]:
        tt = np.linspace(0, 1, 24)[:, None]
        q = (1 - tt) ** 2 * np.array(p0) + 2 * tt * (1 - tt) * np.array(p1) + tt ** 2 * np.array(p2)
        dd = np.full(u.shape, 1.0, F32)
        for i in range(len(q) - 1):
            ax, ay = q[i]
            bx, by = q[i + 1]
            dx, dy = bx - ax, by - ay
            t = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy), 0, 1)
            dd = np.minimum(dd, np.hypot(u - ax - t * dx, v - ay - t * dy))
        crease = np.maximum(crease, np.exp(-(dd / 0.0011) ** 2))
    cov = mask * trans * (1 - crease * 0.9)
    # drag downwards: one-sided exponential trail (image +y), striated
    trail = cov.copy()
    dec = 0.993
    for yy in range(1, h):
        np.maximum(trail[yy], trail[yy - 1] * dec, out=trail[yy])
    stri = standardize(blur_dir_nw_safe(noise(h, w, S(), kmin=60, kmax=300, beta=1.0), 30, 0.6))
    trail_c = trail * smoothstep(-0.2, 0.8, stri + (trail - 0.5) * 1.5)
    below = smoothstep(cym - 0.02 / px, cym + 0.06 / px, Y)
    cov = np.maximum(cov, trail_c * below * 0.9)
    cov = np.clip(cov, 0, 1)
    edt = inner_dist(cov)
    T = np.clip(blur(cov, 2.0), 0, 1)
    col = B_MID + (B_THIN - B_MID) * ((1 - T) * 0.35)[..., None]
    col *= (1 + 0.1 * noise(h, w, S(), kmin=8, kmax=120))[..., None]
    a = cov * (0.75 + 0.25 * T)
    hgt = blur(0.00015 * cov * T, 0.8)
    return np.clip(col, 0, 1), np.clip(a, 0, 1), hgt


def blur_dir_nw_safe(a, sigma_along_y, sigma_across):
    """vertical anisotropic blur, non-wrapping."""
    return ndi.gaussian_filter(a, (sigma_along_y, sigma_across), mode='nearest').astype(F32)


# ------------------------------------------------------------------------------------ scorch
SOOT = np.array([0.012, 0.011, 0.010], F32)
SOOT_FRINGE = np.array([0.060, 0.042, 0.030], F32)


def scorch_blast(seed, n=1024, size=1.6):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(n, n)
    cx, cy = n / 2 + r.normal(0, 10), n / 2 + r.normal(0, 10)
    dx, dy = X - cx, Y - cy
    R = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    R0 = n * 0.36
    edge = periodic_1d(r, 2, 24, 1.6)
    streak = periodic_1d(r, 30, 140, 0.8)
    streak2 = periodic_1d(r, 12, 80, 1.0)
    Rt = R0 * (1 + 0.16 * edge(th))
    q = R / Rt
    mott = noise(n, n, S(), kmin=4, kmax=120, beta=1.5)
    D = (1 - smoothstep(0.08, 1.0, q)) ** 1.2
    D *= 0.88 + 0.07 * streak(th) * smoothstep(0.3, 0.8, q) + 0.08 * streak2(th)
    D *= 0.85 + 0.15 * mott
    D = np.clip(D * 1.25, 0, 1)
    # radial spikes of soot beyond the main edge
    spikes = smoothstep(0.9, 2.6, streak2(th + 1.3)) * (1 - smoothstep(0.75, 1.12, q)) * smoothstep(0.55, 0.85, q) * 0.33 * (0.75 + 0.25 * mott)
    D = np.maximum(D, spikes)
    alpha = np.clip(D, 0, 0.97)
    col = SOOT_FRINGE + (SOOT - SOOT_FRINGE) * smoothstep(0.15, 0.75, D)[..., None]
    # burnt-off centre: grey ash flakes
    core = 1 - smoothstep(0.08, 0.3, q)
    ash = soft_threshold(noise(n, n, S(), kmin=20, kmax=220, beta=1.2), 0.35, 0.3) * core
    col = col + (np.array([0.10, 0.097, 0.092], F32) - col) * (ash * 0.8)[..., None]
    # blistered paint domes in a ring
    pts = random_points(n, 2600, S())
    dd, _ = worley(n, pts, k=1)
    dome = np.sqrt(np.clip(1 - (dd[..., 0] / r.uniform(5, 7)) ** 2, 0, 1))
    ring = smoothstep(0.15, 0.35, q) * (1 - smoothstep(0.55, 0.85, q))
    bl = dome * ring * soft_threshold(noise(n, n, S(), kmin=4, kmax=40), 0.6, 0.5)
    char = noise(n, n, S(), kmin=60, kmax=400, beta=1.0) * core
    hgt = bl * 0.0005 + char * 0.00004
    col *= (1 - 0.35 * bl * (dome > 0.8))[..., None]
    return np.clip(col, 0, 1), alpha, hgt


def scorch_plume(seed, h=1024, w=512, size=(1.0, 2.0)):
    """soot deposited by a fire at the wall base: inverted cone, darkest at the source, soft wispy top."""
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(h, w)
    ys = h * 0.93
    up = np.clip((ys - Y) / (h * 0.88), 0, 1)                 # 0 at source, 1 at the top
    lowx = noise(h, w, S(), kmin=1, kmax=5, beta=2.6) * w * 0.05 * (0.3 + up)
    xc = w * 0.5 + lowx
    width = w * (0.08 + 0.36 * up ** 0.75)
    lat = np.abs(X - xc) / width
    D = np.exp(-lat ** 2 * 1.8) * (1 - smoothstep(0.45, 1.0, up)) ** 1.2
    D *= smoothstep(-0.03, 0.03, (ys - Y) / h + 0.03)
    streaks = noise(h, w, S(), kmin=20, kmax=160, beta=1.2, stretch=10.0, angle=math.pi / 2)
    D *= 0.85 + 0.15 * streaks
    D *= 0.9 + 0.1 * noise(h, w, S(), kmin=2, kmax=16, beta=2.0)
    src = np.exp(-(((X - w * 0.5) / (w * 0.18)) ** 2 + ((Y - ys) / (h * 0.06)) ** 2))
    D = np.clip(np.maximum(D * 1.15, src), 0, 0.96)
    col = SOOT_FRINGE + (SOOT - SOOT_FRINGE) * smoothstep(0.1, 0.7, D)[..., None]
    heat = np.exp(-(((X - w * 0.5) / (w * 0.34)) ** 2 + ((Y - ys) / (h * 0.16)) ** 2))
    col = col + (np.array([0.075, 0.035, 0.016], F32) - col) * (heat * (1 - D) * 0.8)[..., None]
    alpha = np.maximum(D, heat * 0.3)
    hgt = noise(h, w, S(), kmin=60, kmax=300, beta=1.0) * 0.00003 * D
    return np.clip(col, 0, 1), np.clip(alpha, 0, 1), hgt


# ------------------------------------------------------------------------------------ impacts
STEEL_BRIGHT = np.array([0.34, 0.34, 0.345], F32)
STEEL_DULL = np.array([0.24, 0.24, 0.245], F32)
PRIMER = np.array([0.16, 0.060, 0.035], F32)


def heat_tint(t):
    """temper colours along t in [0,1]: blue -> purple -> brown -> straw."""
    keys = np.array([[0.12, 0.13, 0.20], [0.16, 0.10, 0.14], [0.19, 0.11, 0.06], [0.34, 0.27, 0.15]], F32)
    t = np.clip(t, 0, 1) * (len(keys) - 1)
    i = np.minimum(np.floor(t).astype(int), len(keys) - 2)
    f = (t - i)[..., None]
    return keys[i] * (1 - f) + keys[i + 1] * f


def impact(seed, n=256, size=0.12, kind='dent'):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    px = size / n
    X, Y = coords(n, n)
    cx, cy = n / 2 + r.normal(0, 2), n / 2 + r.normal(0, 2)
    dx, dy = X - cx, Y - cy
    R = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    Rc = 0.0115 / px * r.uniform(0.9, 1.1)
    jag = periodic_1d(r, 3, 60, 1.2)
    jag2 = periodic_1d(r, 40, 300, 0.6)
    Rp = Rc * (1.45 + 0.25 * jag(th) + 0.08 * jag2(th))
    chip = np.clip(0.5 + (Rp - R), 0, 1)
    primer_band = chip * smoothstep(Rp - Rc * 0.28, Rp - Rc * 0.12, R)
    q = R / Rc
    depth = 0.0032 if kind == 'dent' else 0.0045
    hgt = -depth * np.clip(1 - q ** 2, 0, 1) ** 1.6 + 0.0007 * np.exp(-((q - 1.0) / 0.28) ** 2)
    hgt += 0.00008 * (1 - chip)                              # paint layer edge step
    scr = noise(n, n, S(), kmin=40, kmax=128, beta=0.8, stretch=6.0, angle=0.0)
    radial_scr = periodic_1d(r, 40, 400, 0.5)
    col = STEEL_BRIGHT * (1 + 0.12 * radial_scr(th) * (q < 1))[..., None]
    col = col + (STEEL_DULL - col) * smoothstep(0.8, 1.1, q)[..., None]
    tint = heat_tint(np.clip((q - 0.15) / 1.3, 0, 1))
    tin = np.exp(-((q - 0.85) / 0.45) ** 2) * 0.35
    col = col + (tint - col) * tin[..., None]
    col = col + (PRIMER - col) * primer_band[..., None] * 0.85
    # radial cracks in the paint
    cracks = np.zeros((n, n), F32)
    F = Field(n, n)
    for _ in range(int(r.integers(5, 10))):
        a = r.uniform(0, TAU)
        L = Rc * r.uniform(0.8, 2.0)
        m = 10
        t = np.linspace(0, 1, m)
        aa = a + np.cumsum(r.normal(0, 0.12, m))
        rr = Rc * 1.2 + L * t
        F.capsule(np.c_[cx + rr * np.cos(aa), cy + rr * np.sin(aa)], np.linspace(0.9, 0.35, m), amp=1.0, profile='solid', mode='max')
    cracks = F.a
    # soot ring
    soot_streak = periodic_1d(r, 8, 60, 1.4)
    soot = np.exp(-((q - 1.7) / 1.0) ** 2) * (0.6 + 0.12 * soot_streak(th)) * (1 + 0.25 * noise(n, n, S(), kmin=4, kmax=40))
    soot = np.clip(soot, 0, 0.85) * (1 - chip * 0.6)
    if kind == 'puncture':
        hole = np.clip(0.5 + (Rc * 0.32 * (1 + 0.15 * jag(th * 3)) - R), 0, 1)
        petals = 6 + int(r.integers(0, 3))
        pet = np.abs(np.cos(th * petals / 2 + r.uniform(0, 6)))
        petal_edge = smoothstep(0.85, 0.98, pet) * smoothstep(0.3, 0.45, q) * (1 - smoothstep(0.7, 0.95, q))
        hgt += -0.0025 * np.clip(1 - (q / 0.75), 0, 1) - 0.0003 * petal_edge
        col = col * (1 - petal_edge[..., None] * 0.6)
        col = col + (np.array([0.006, 0.005, 0.005], F32) - col) * hole[..., None]
        hgt -= hole * 0.004
        soot = np.clip(soot * 1.3, 0, 0.9)
    col = col + (np.array([0.02, 0.019, 0.018], F32) - col) * (cracks * 0.9)[..., None]
    col = col * (1 - soot[..., None]) + SOOT * soot[..., None]
    alpha = np.clip(np.maximum(np.maximum(chip, soot), cracks * 0.85), 0, 1)
    hgt -= cracks * 0.00006
    hgt = blur(hgt, 0.6)
    return np.clip(col, 0, 1), alpha, hgt


def gouge(seed, h=256, w=512, size=(0.24, 0.12)):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    px = size[0] / w
    X, Y = coords(h, w)
    x0, x1 = w * 0.18, w * 0.70
    yc = h * 0.5 + (X - x0) * r.normal(0, 0.03)
    u = np.clip((X - x0) / (x1 - x0), 0, 1)
    inside_x = (X > x0) & (X < x1)
    width = (2.0 + 9.0 * np.sqrt(u)) * (0.004 / px / 9.0) * 2.2
    lat = (Y - yc) / np.maximum(width, 1e-3)
    groove = np.where(inside_x, np.clip(1 - lat ** 2, 0, 1), 0) * smoothstep(0.0, 0.1, u)
    cap = np.exp(-(((X - x1) / (width.max() * 0.9)) ** 2 + ((Y - yc) / (width.max() * 1.1)) ** 2))
    hgt = -0.0025 * groove * u ** 0.7 + 0.0012 * cap * (X > x1 - width.max() * 0.3)
    stri = noise(h, w, S(), kmin=30, kmax=200, beta=0.8, stretch=12.0, angle=0.0)
    hgt += groove * stri * 0.00012
    jag = noise(h, w, S(), kmin=10, kmax=120, beta=1.3)
    chip_w = width * (1.6 + 0.35 * jag)
    chip = np.clip(0.5 + (chip_w - np.abs(Y - yc)), 0, 1) * smoothstep(x0 - 6, x0 + 4, X) * (1 - smoothstep(x1 + 12, x1 + 30, X))
    chip = np.maximum(chip, (cap > 0.3).astype(F32))
    col = STEEL_DULL * (1 + 0.25 * stri)[..., None]
    col = col + (STEEL_BRIGHT - col) * np.exp(-((np.abs(lat) - 0.95) / 0.12) ** 2)[..., None] * 0.8
    col = col + (PRIMER - col) * (chip * smoothstep(1.0, 1.25, np.abs(Y - yc) / np.maximum(width, 1e-3)))[..., None] * 0.8
    tint = heat_tint(np.clip(1 - u, 0, 1))
    col = col + (tint - col) * (groove * 0.45 * u)[..., None]
    soot = np.exp(-((Y - yc) / (h * 0.12)) ** 2) * smoothstep(x1 - 20, x1 + 10, X) * (1 - smoothstep(x1 + 40, w * 0.98, X))
    soot = soot * (0.5 + 0.4 * noise(h, w, S(), kmin=10, kmax=100, stretch=6.0, angle=0.0)) * 0.8
    soot = np.clip(soot, 0, 0.8) * (1 - chip * 0.7)
    col = col * (1 - soot[..., None]) + SOOT * soot[..., None]
    alpha = np.clip(np.maximum(chip, soot), 0, 1)
    return np.clip(col, 0, 1), alpha, blur(hgt, 0.6)


# ------------------------------------------------------------------------------------ leaks
RUST_C = np.array([0.17, 0.062, 0.022], F32)
RUST_D = np.array([0.10, 0.050, 0.028], F32)
WATER_C = np.array([0.045, 0.043, 0.038], F32)
MINERAL = np.array([0.42, 0.41, 0.37], F32)


def runoff_field(h, w, r, sources, count, length, width0, spread=0.02, wander=0.6):
    F = Field(h, w)
    for _ in range(count):
        sx, sy, sw = sources[int(r.integers(len(sources)))]
        x0 = sx + r.normal(0, sw)
        L = h * length * r.uniform(0.35, 1.0)
        m = 36
        t = np.linspace(0, 1, m)
        xs = x0 + np.cumsum(r.normal(0, wander, m)) + t * r.normal(0, 6)
        pts = np.c_[xs, sy + L * t]
        rad = width0 * r.uniform(0.6, 1.3) + spread * L * t
        amp = r.uniform(0.5, 1.0)
        val = amp * (1 - t) ** r.uniform(0.6, 1.6)
        # capsule with decaying amplitude: draw as segments of decreasing amp
        for i in range(0, m - 1, 4):
            F.capsule(pts[i:i + 5], rad[i:i + 5], amp=float(val[i]), profile='gauss', mode='max')
    return F.a


def leak(seed, h=1024, w=512, size=(1.0, 2.0), kind='rust'):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(h, w)
    if kind == 'rust':
        src = [(w * 0.5, h * 0.07, 3.0)]
        D = runoff_field(h, w, r, src, 16, 0.9, 8.0, spread=0.045, wander=0.9)
        bloom = np.exp(-(((X - w * 0.5) / (w * 0.06)) ** 2 + ((Y - h * 0.07) / (h * 0.025)) ** 2))
        D = np.maximum(D, bloom)
    elif kind == 'water':
        src = [(w * x, h * 0.04, 10.0) for x in np.linspace(0.1, 0.9, 24)]
        D = runoff_field(h, w, r, src, 30, 0.95, 7.0, spread=0.03, wander=0.7)
    else:
        src = [(w * 0.42, h * 0.10, 8.0), (w * 0.6, h * 0.12, 5.0)]
        D = runoff_field(h, w, r, src, 16, 0.85, 7.0, spread=0.035, wander=0.8)
        bloom = np.exp(-(((X - w * 0.5) / (w * 0.12)) ** 2 + ((Y - h * 0.11) / (h * 0.035)) ** 2))
        D = np.maximum(D, bloom)
    D = ndi.gaussian_filter(D, (6.0, 2.0), mode='nearest')
    stri = noise(h, w, S(), kmin=20, kmax=200, beta=1.1, stretch=10.0, angle=math.pi / 2)
    D = np.clip(D * (0.85 + 0.25 * stri), 0, 1)
    edge = np.clip(D - ndi.gaussian_filter(D, 3.0, mode='nearest'), 0, None) * 3   # tide-line edges
    if kind == 'rust':
        col = RUST_D + (RUST_C - RUST_D) * smoothstep(0.3, 0.9, D)[..., None]
        alpha = np.clip(D * 0.95 + edge * 0.5, 0, 0.95)
        col *= (1 - 0.3 * np.clip(edge, 0, 1))[..., None]
    elif kind == 'water':
        col = WATER_C * (1 + 0.15 * stri)[..., None] * np.ones(3, F32)
        alpha = np.clip(D * 0.6 + edge * 0.25, 0, 0.7)
        mineral = np.clip(edge * 1.4, 0, 1) * soft_threshold(noise(h, w, S(), kmin=4, kmax=60), 0.5, 0.6)
        col = col + (MINERAL - col) * (mineral * 0.7)[..., None]
        alpha = np.maximum(alpha, mineral * 0.35)
    else:
        col = RUST_D + (RUST_C - RUST_D) * smoothstep(0.3, 0.9, D)[..., None]
        alpha = np.clip(D * 0.95, 0, 0.95)
        crust_src = np.exp(-(((X - w * 0.5) / (w * 0.2)) ** 2 + ((Y - h * 0.12) / (h * 0.06)) ** 2))
        crust = np.clip(edge * 1.8 + crust_src * smoothstep(-0.2, 0.6, noise(h, w, S(), kmin=10, kmax=120)), 0, 1)
        crust *= smoothstep(0.05, 0.3, D + crust_src)
        col = col + (MINERAL - col) * (crust * 0.85)[..., None]
        alpha = np.maximum(alpha, crust * 0.85)
    hgt = blur(D, 1.0) * 0.00004
    if kind == 'mixed':
        hgt += crust * 0.0002 * (0.5 + 0.5 * noise(h, w, S(), kmin=40, kmax=300, beta=0.8))
    return np.clip(col, 0, 1), np.clip(alpha, 0, 1), hgt


# ------------------------------------------------------------------------------------ grime
DIRT = np.array([0.050, 0.044, 0.036], F32)
OIL = np.array([0.016, 0.015, 0.013], F32)


def grime_patch(seed, n=1024, size=1.5):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(n, n)
    R = np.hypot(X - n / 2, Y - n / 2) / (n * 0.42)
    warpn = noise(n, n, S(), kmin=2, kmax=12, beta=2.2)
    shape = 1 - smoothstep(0.35, 1.0, R + 0.25 * warpn)
    m = noise(n, n, S(), kmin=3, kmax=120, beta=1.9)
    det = noise(n, n, S(), kmin=60, kmax=260, beta=1.0)
    a = np.clip(shape * (0.5 + 0.22 * m + 0.06 * det), 0, 0.8) * smoothstep(0.0, 0.3, shape)
    col = DIRT * (1 + 0.18 * m + 0.05 * det)[..., None]
    hgt = det * 0.00002 * a
    return np.clip(col, 0, 1), np.clip(a, 0, 1), hgt


def oil_stain(seed, n=1024, size=1.2):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(n, n)
    a = np.zeros((n, n), F32)
    rim = np.zeros((n, n), F32)
    for i in range(int(r.integers(3, 6))):
        cx = n / 2 + r.normal(0, n * 0.09)
        cy = n / 2 + r.normal(0, n * 0.09)
        Rr = n * r.uniform(0.12, 0.30)
        wob = noise(n, n, S(), kmin=2, kmax=14, beta=2.0)
        d = np.hypot(X - cx, Y - cy) / Rr + 0.12 * wob
        inside = np.clip(0.5 + (1 - d) * Rr, 0, 1)
        a = np.maximum(a, inside * r.uniform(0.35, 0.6))
        rim = np.maximum(rim, np.exp(-((1 - d) * Rr / 6.0) ** 2) * (d < 1.02) * r.uniform(0.4, 1.0))
    m = noise(n, n, S(), kmin=3, kmax=80, beta=1.5)
    alpha = np.clip(a * (0.9 + 0.2 * m) + rim * 0.18, 0, 0.9)
    col = OIL + (np.array([0.05, 0.036, 0.022], F32) - OIL) * (np.clip(1 - a * 2, 0, 1) * 0.5)[..., None]
    col = col * (1 - rim * 0.15)[..., None]
    hgt = rim * 0.00002
    return np.clip(col, 0, 1), alpha, hgt


def kickup(seed, h=512, w=1024, size=(1.5, 0.75)):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(h, w)
    yb = Y / h                                                    # 0 top .. 1 bottom
    edge = noise(h, w, S(), kmin=3, kmax=40, beta=1.8)[0:1, :] * 0.08
    dens = smoothstep(0.25, 1.0, yb + edge) ** 1.6
    m = noise(h, w, S(), kmin=6, kmax=160, beta=1.3)
    F = Field(h, w)
    for _ in range(900):
        x = r.uniform(0, w)
        y = h * (1 - r.exponential(0.25))
        if y < 0:
            continue
        s_ = r.uniform(0.8, 3.0) * (0.5 + y / h)
        F.blob(x, y, s_ * r.uniform(1, 1.6), s_, r.uniform(0, math.pi), amp=1.0)
        if r.random() < 0.08:
            L = r.uniform(10, 60)
            F.capsule([(x, y), (x + r.normal(0, 1), y + L)], [s_ * 0.6, s_ * 0.25], amp=0.8)
    specks = iso(F.a, 0.5)
    a = np.clip(dens * (0.5 + 0.3 * m) + specks * 0.8, 0, 0.9) * smoothstep(0.0, 0.02, 1 - yb + 0.02)
    col = np.array([0.062, 0.052, 0.040], F32) * (1 + 0.2 * m)[..., None]
    hgt = specks * 0.00015 + dens * 0.00003 * m
    return np.clip(col, 0, 1), np.clip(a, 0, 1), blur(hgt, 0.7)


# ------------------------------------------------------------------------------------ stencils
PAINT_W = np.array([0.70, 0.69, 0.64], F32)


def spray_paint(sdf_px, r, mask_extra=None, wear=1.0, runs=4):
    """alpha/height/colour-mod for sprayed stencil paint given a signed distance field in pixels."""
    S = lambda: int(r.integers(1 << 30))
    h, w = sdf_px.shape
    core = np.clip(0.5 - sdf_px / 1.1, 0, 1)
    bleedm = soft_threshold(noise(h, w, S(), kmin=3, kmax=30, beta=1.8), 0.25, 0.6)
    reach = 1.5 + 6.0 * bleedm
    under = np.clip(1 - sdf_px / reach, 0, 1) ** 2 * 0.45 * (sdf_px > 0)
    # overspray specks
    F = Field(h, w)
    outside = np.argwhere((sdf_px > 0.5) & (sdf_px < 26))
    if len(outside):
        pick = r.random(len(outside)) < 0.012 * np.exp(-sdf_px[outside[:, 0], outside[:, 1]] / 7.0)
        for (yy, xx) in outside[pick]:
            F.blob(xx + 0.5 + r.normal(0, 0.3), yy + 0.5 + r.normal(0, 0.3), r.uniform(0.5, 1.2), amp=r.uniform(0.5, 1.0), mode='max')
    specks = np.clip(F.a, 0, 1)
    dens = 0.86 + 0.10 * noise(h, w, S(), kmin=2, kmax=24) + 0.05 * noise(h, w, S(), kmin=200, kmax=600, beta=0.0)
    a = np.maximum(core * dens, np.maximum(under, specks * 0.8))
    # runs: drips from lower stroke edges
    runs_f = Field(h, w)
    cand = np.argwhere((core > 0.9) & (np.roll(core, -4, 0) < 0.1))
    if len(cand) and runs:
        for idx in r.choice(len(cand), size=min(runs, len(cand)), replace=False):
            yy, xx = cand[idx]
            L = r.uniform(0.04, 0.16) * h
            wd = r.uniform(1.8, 3.4)
            xe = xx + 0.5 + r.normal(0, 1.2)
            runs_f.capsule([(xx + 0.5, yy - 1.0), ((xx + xe) / 2 + 0.5, yy + L * 0.5), (xe, yy + L)], [wd * 1.9, wd * 1.05, wd * 0.8], amp=1.0, profile='solid', mode='max')
            runs_f.blob(xe, yy + L + wd * 0.9, wd * 1.45, wd * 1.95, amp=1.0, power=6.0, mode="max")
    run = np.clip(runs_f.a, 0, 1)
    a = np.maximum(a, run * dens)
    # wear: chips, scratches, faded patches
    inner = ndi.distance_transform_edt(sdf_px < 0).astype(F32)
    edge_bias = np.exp(-inner / 5.0) * (sdf_px < 0)
    chips = soft_threshold(warp_nw(noise(h, w, S(), kmin=4, kmax=160, beta=1.6), r, 6.0) + edge_bias * 1.2, 0.055 * wear, 0.25)
    fade = 1 - 0.35 * wear * soft_threshold(noise(h, w, S(), kmin=2, kmax=12, beta=2.0), 0.35, 1.0)
    sc = Field(h, w)
    for _ in range(int(7 * wear)):
        x, y = r.uniform(0, w), r.uniform(0, h)
        a_ = r.normal(0.3, 0.6)
        L = r.uniform(0.05, 0.4) * w
        sc.capsule([(x, y), (x + L * math.cos(a_), y + L * math.sin(a_))], [r.uniform(0.4, 1.1)] * 2, amp=1.0, profile='solid', mode='max')
    a = a * (1 - chips) * (1 - np.clip(sc.a, 0, 1) * 0.9) * fade
    hgt = 0.00004 * np.clip(core + run, 0, 1) * (1 - chips) + 0.00002 * np.exp(-(sdf_px / 1.5) ** 2)
    shade = 0.92 + 0.08 * noise(h, w, S(), kmin=3, kmax=50)
    return np.clip(a, 0, 1), hgt, shade


def warp_nw(a, r, amp):
    h, w = a.shape
    dx = noise(h, w, int(r.integers(1 << 30)), kmin=6, kmax=60) * amp
    dy = noise(h, w, int(r.integers(1 << 30)), kmin=6, kmax=60) * amp
    X, Y = coords(h, w)
    return ndi.map_coordinates(a, [Y - 0.5 + dy, X - 0.5 + dx], order=1, mode='nearest').astype(F32)


def stencil_text(seed, text, cap_m, max_w=2048, margin_m=0.05, track=stencil.TRACK):
    r = rng(seed)
    tw = stencil.text_width(text, track)
    width_m = tw * cap_m + 2 * margin_m
    height_m = cap_m + 2 * margin_m
    px = max(width_m / max_w, 0.00045)
    w = int(round(width_m / px / 8) * 8)
    h = int(round(height_m / px / 8) * 8)
    size = (w * px, h * px)
    cap_px = cap_m / px
    x0 = (w - tw * cap_px) / 2
    base = h / 2 + cap_px / 2
    sdf = stencil.render_text_sdf(text, h, w, cap_px, x0, base, track=track)
    a, hgt, shade = spray_paint(sdf, r)
    col = PAINT_W * shade[..., None]
    return col, a, hgt, size


def stencil_arrow(seed, w=1024, h=512):
    r = rng(seed)
    X, Y = coords(h, w)
    yc = h / 2
    shaft = np.maximum(np.maximum(w * 0.08 - X, X - w * 0.60), np.abs(Y - yc) - h * 0.15)
    # head: triangle with apex at right
    ax, hb = w * 0.92, w * 0.64
    hh = h * 0.40
    t = np.clip((X - hb) / (ax - hb), 0, 1)
    head_half = hh * (1 - t)
    head = np.maximum(np.maximum(hb - X, X - ax), np.abs(Y - yc) - head_half)
    sdf = np.minimum(shaft, head * 0.9)
    sdf = np.maximum(sdf, -(np.abs(X - w * 0.62) - w * 0.012))     # bridge between shaft and head
    a, hgt, shade = spray_paint(sdf, r, runs=3)
    col = PAINT_W * shade[..., None]
    return col, a, hgt


def hazard_stripe(seed, w=2048, h=256, size=(2.0, 0.25)):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    X, Y = coords(h, w)
    period = w / 10.0
    ph = np.mod((X + (h - Y)) / period, 1.0)                    # 45 degree stripes, tiles horizontally
    yellow = smoothstep(0.0, 0.004, ph) * (1 - smoothstep(0.5, 0.504, ph))
    nz = lambda **k: fbm(w, S(), **k)[:h, :]                    # periodic in x
    edge_n = nz(kmin=8, kmax=200, beta=1.4)
    band_top = h * 0.06 + edge_n[0:1, :] * 0.4
    band_bot = h * 0.94 + edge_n[1:2, :] * 0.4
    band = np.clip(0.5 + (Y - band_top), 0, 1) * np.clip(0.5 + (band_bot - Y), 0, 1)
    under = np.clip(1 - np.minimum(np.abs(Y - band_top), np.abs(Y - band_bot)) / 5.0, 0, 1) ** 2 * 0.3 * (1 - band)
    Yc = np.array([0.62, 0.38, 0.020], F32)
    Bk = np.array([0.022, 0.021, 0.020], F32)
    col = Bk + (Yc - Bk) * yellow[..., None]
    fade = 0.85 + 0.15 * standardize(nz(kmin=2, kmax=20, beta=2.0))
    col *= fade[..., None]
    grime = np.clip(standardize(nz(kmin=4, kmax=120, beta=1.4)) * 0.5 + (Y / h) * 0.8 - 0.3, 0, 1)
    col = col * (1 - grime[..., None] * 0.35) + DIRT * (grime[..., None] * 0.35)
    wearf = standardize(nz(kmin=8, kmax=300, beta=1.2)) + (Y / h - 0.5) * 1.4
    chips = smoothstep(1.5, 1.8, wearf)
    sc = Field(h, w)
    for _ in range(40):
        x, y = r.uniform(0, w), r.uniform(h * 0.2, h)
        a_ = r.normal(0, 0.25)
        L = r.uniform(20, 200)
        sc.capsule([(x, y), (x + L * math.cos(a_), y + L * math.sin(a_))], [r.uniform(0.5, 1.4)] * 2, amp=1.0, profile='solid', mode='max')
    a = np.clip(np.maximum(band, under) * (1 - chips) * (1 - np.clip(sc.a, 0, 1) * 0.85), 0, 1)
    hgt = 0.00005 * band * (1 - chips) + 0.00001 * yellow
    return np.clip(col, 0, 1), a, hgt


# ------------------------------------------------------------------------------------ driver
def _soft_band(x, period, duty, px):
    """Anti-aliased 0/1 stripes: 1 on the first `duty` fraction of each period (x and period in metres)."""
    f = np.mod(x, period)
    e = 0.7 * px
    return (smoothstep(-e, e, f) * (1 - smoothstep(duty * period - e, duty * period + e, f))).astype(F32)


def boot_sole(u, v, px):
    """Heavy work-boot outsole, LEFT foot: toe toward +u, lateral side +v (metres, centred on the sole).
    Shape = smooth union of a heel ellipse, a forefoot ellipse (toe box angled to the big-toe side) and a shank
    bridge pushed to the lateral side (the arch cut-out is medial). Returns (inside 0..1 anti-aliased,
    inner distance m, contact 0..1 = lugs + rim)."""
    def ell(cu, cv, ru, rv, ang=0.0):
        c, s = math.cos(ang), math.sin(ang)
        x, y = (u - cu) * c + (v - cv) * s, -(u - cu) * s + (v - cv) * c
        return (np.hypot(x / ru, y / rv) - 1.0) * min(ru, rv)
    def smin(a, b, k):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b + (a - b) * h - k * h * (1 - h)
    f = smin(ell(-0.103, 0.001, 0.052, 0.043), ell(0.062, -0.003, 0.093, 0.056, -0.07), 0.025)
    f = smin(f, ell(-0.03, 0.012, 0.06, 0.030), 0.02)
    gy, gx = np.gradient(f.astype(F32))
    d = (f / np.maximum(np.hypot(gx, gy) / px, 1e-6)).astype(F32)       # ~metric signed distance
    inside = np.clip(0.5 - d / px, 0, 1).astype(F32)
    din = ndi.distance_transform_edt(inside > 0.5).astype(F32) * px     # exact inner distance
    rim = inside * smoothstep(0.0078, 0.0058, din)
    # heel: chevron lugs pointing forward with a centre channel; breast of the heel at u = -0.066
    hz = smoothstep(-0.064, -0.069, u)
    hl = _soft_band(u + 0.32 * np.abs(v), 0.016, 0.62, px) * (1 - smoothstep(0.0035, 0.0025, np.abs(v)) * 0.95)
    # shank: recessed, only the lateral edge of the rim touches
    wz = smoothstep(-0.069, -0.064, u) * smoothstep(-0.006, -0.013, u)
    # forefoot: chevrons with a mid-lug sipe and a longitudinal flex groove
    fz = smoothstep(-0.013, -0.006, u)
    vc = v + 0.004
    q = u - 0.45 * np.abs(vc)
    fl = _soft_band(q, 0.019, 0.6, px) * (1 - _soft_band(q - 0.0052, 0.019, 0.08, px))
    fl = fl * (1 - smoothstep(0.003, 0.002, np.abs(vc)) * 0.95)
    lugs = (hz * hl + fz * fl) * smoothstep(0.0045, 0.0075, din)          # lugs stop short of the rim
    rim_w = rim * (1 - wz * (1 - smoothstep(-0.005, 0.03, v)))
    contact = np.clip(np.maximum(lugs * inside, rim_w), 0, 1).astype(F32)
    return inside, din, contact


def blood_boot(seed, h=512, w=1024, size=(0.36, 0.18), load=1.0, foot='L'):
    """One boot print: toe toward image +x, the walker's left toward image up (decal +y on a floor). Heavy
    prints (load ~1) ink the lugs solid and squeeze blood into the grooves and past the rim; light ones
    (load ~0.3) leave only the pressure points (heel strike, ball and toe push-off) with dry-brush breaks."""
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    px = size[0] / w
    X, Y = coords(h, w)
    rot = r.normal(0, 0.03)
    c, s = math.cos(rot), math.sin(rot)
    x0, y0 = (X - w * 0.5) * px, (h * 0.5 - Y) * px
    u, v = x0 * c + y0 * s, -x0 * s + y0 * c
    inside, din, contact = boot_sole(u, v, px)
    # pressure: heel strike and the ball/toe push-off carry the most blood, the arch almost none
    P = (0.35 + 0.65 * np.exp(-((u + 0.11) / 0.04) ** 2) + 0.6 * np.exp(-((u - 0.065) / 0.05) ** 2)
         + 0.25 * np.exp(-((u - 0.13) / 0.02) ** 2)) * (0.8 + 0.2 * smoothstep(-0.03, 0.04, v))
    n1 = noise(h, w, S(), kmin=5, kmax=90, beta=1.6)
    n2 = noise(h, w, S(), kmin=60, kmax=400, beta=1.0)
    F = P * 1.6 + n1 * 0.55 + n2 * 0.18
    sel = contact > 0.5
    thr = np.quantile(F[sel], float(np.clip(1.0 - load, 0.02, 0.95))) if sel.any() else 0.0
    trans = smoothstep(thr - 0.12, thr + 0.12, F)
    # a drying sole still prints its whole contact pattern, just broken: the rim and lug tops all touch, the film
    # on them is patchy (dry-brush), denser where the pressure is. Without this floor a light print collapses
    # to a few heel/ball dots that do not read as a boot at all.
    dryb = smoothstep(-0.25, 0.35, noise(h, w, S(), kmin=20, kmax=320, beta=0.9) + (P - 0.75) * 0.9 + (load - 0.5) * 1.2)
    trans = np.maximum(trans, dryb * float(np.clip(1.3 - load, 0.0, 0.8)))
    # even a soaked sole skips: thin, mottled transfer where the film is thin (never a solid stamp)
    mott = smoothstep(-1.6, 0.4, noise(h, w, S(), kmin=12, kmax=260, beta=1.1))
    cov = contact * trans * (0.75 + 0.25 * mott)
    # heavy: blood pressed into the grooves and squeezed out past the edge
    groove = inside * (1 - contact) * smoothstep(0.4, 0.9, load) * smoothstep(-0.4, 0.6, n1 + P - 0.6) * 0.85
    cov = np.maximum(cov, groove)
    if load > 0.7:
        # squeeze-out lobes just outside the rim at the ball and heel
        dout = ndi.distance_transform_edt(inside <= 0.5).astype(F32) * px
        lobe = smoothstep(0.3, 1.2, n1) * smoothstep(0.004, 0.0, dout) * (1 - inside)
        cov = np.maximum(cov, lobe * (P > 0.75) * 0.9)
        # heel slip: the strike drags the heel's blood back a centimetre or two
        heelb = cov * smoothstep(-0.07, -0.09, u)
        slip = heelb.copy()
        k = max(1, int(round(0.0006 / px)))
        for i in range(1, int(0.018 / px)):
            sh = np.zeros_like(heelb)
            sh[:, :-i] = heelb[:, i:]
            np.maximum(slip, sh * (0.97 ** (i / k)), out=slip)
        stri = smoothstep(-0.3, 0.9, noise(h, w, S(), kmin=8, kmax=200, beta=1.0, stretch=6.0, angle=0.0))
        cov = np.maximum(cov, slip * stri * 0.7)
        # a few drops shaken off the sole
        Fd = Field(h, w)
        for _ in range(int(r.integers(4, 9))):
            a_ = r.uniform(0, TAU)
            rr = r.uniform(0.07, 0.13)
            cx, cy = w * 0.5 + math.cos(a_) * rr / px * 1.25, h * 0.5 - math.sin(a_) * rr / px * 0.55
            Fd.blob(cx, cy, r.uniform(0.0012, 0.003) / px, amp=1.0, power=4)
        cov = np.maximum(cov, np.clip(Fd.a * 1.4, 0, 1))
    cov = np.clip(cov, 0, 1).astype(F32)
    T = np.clip(blur(cov, 1.5) * (0.55 + 0.45 * load), 0, 1)
    rim_dark = smoothstep(0.15, 0.5, cov) * (1 - smoothstep(0.6, 0.95, blur(cov, 3.0)))   # drying ring
    # a print is a thin transferred film: mostly the lighter, redder thin-film colour, thicker only where soaked
    col = B_THIN + (B_MID - B_THIN) * np.clip(T * load * 1.2, 0, 1)[..., None]
    col = col + (B_THICK - col) * (rim_dark * 0.4)[..., None]
    col *= (1 + 0.08 * noise(h, w, S(), kmin=8, kmax=160))[..., None]
    a = cov * (0.78 + 0.22 * T)
    hgt = blur(0.00012 * cov * T, 0.8)
    if foot == 'R':
        col, a, hgt = col[::-1].copy(), a[::-1].copy(), hgt[::-1].copy()
    return np.clip(col, 0, 1), np.clip(a, 0, 1).astype(F32), hgt.astype(F32)


def paper_litter(seed, n=1024, size=1.0, sheets=5, blood=True):
    """Loose sheets dropped on a deck: aged off-white paper with print (text rows, header bar, ruled tables),
    folds, dog-ears, torn edges, a dirty boot scuff, water rings and blood drops; each sheet casts a thin
    contact shadow on the ones below. Opaque where paper lies (decal alpha = paper coverage)."""
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    px = size / n
    X, Y = coords(n, n)
    col = np.zeros((n, n, 3), F32)
    a = np.zeros((n, n), F32)
    hgt = np.zeros((n, n), F32)
    grime = noise(n, n, S(), kmin=3, kmax=60, beta=1.8)
    placed = []
    for k in range(sheets):
        kind = ['a4', 'a4', 'half', 'memo', 'a4', 'half'][k % 6] if k else 'a4'
        W_, H_ = {'a4': (0.21, 0.297), 'half': (0.21, 0.148), 'memo': (0.105, 0.148)}[kind]
        for _try in range(20):     # spread the pile out: keep centres apart, inside the decal
            cx, cy = r.uniform(0.27, 0.73) * n, r.uniform(0.27, 0.73) * n
            if all(math.hypot(cx - p[0], cy - p[1]) * px > 0.12 for p in placed):
                break
        placed.append((cx, cy))
        ang = r.uniform(0, TAU)
        c, s = math.cos(ang), math.sin(ang)
        lu = ((X - cx) * c + (Y - cy) * s) * px
        lv = (-(X - cx) * s + (Y - cy) * c) * px
        # torn half sheets: one edge ragged
        tear = 0.0
        if kind == 'half':
            tear = np.clip(noise(n, n, S(), kmin=20, kmax=300, beta=1.2), -2.5, 2.5) * 0.0025
        dxm = np.abs(lu) - W_ / 2
        dym = np.where(lv > 0, lv - H_ / 2 + tear, -lv - H_ / 2)
        d = np.maximum(dxm, dym)
        # dog-ear: one corner folded over along a diagonal
        fold_flap = np.zeros_like(d)
        if r.random() < 0.6:
            sx, sy = r.choice([-1, 1]), r.choice([-1, 1])
            cut = r.uniform(0.025, 0.05)
            r2 = math.sqrt(2)
            dd = (sx * lu - W_ / 2 + sy * lv - H_ / 2 + cut) / r2               # > 0 beyond the fold line
            # the flap is the cut-off corner reflected across the fold line onto the sheet
            fu, fv = lu - 2 * dd * sx / r2, lv - 2 * dd * sy / r2
            fold_flap = ((dd < 0) & (np.abs(fu) <= W_ / 2) & (np.abs(fv) <= H_ / 2)).astype(F32)
            d = np.maximum(d, dd)
        m = np.clip(0.5 - d / px, 0, 1).astype(F32)
        # contact shadow of this sheet on what is already there
        sh = np.clip(blur(m, 0.004 / px) * 1.1, 0, 1) * (1 - m)
        col *= (1 - 0.45 * sh)[..., None]
        # paper: aged off-white, mottled, dirtier toward the edges, one random water ring
        age = r.uniform(0.0, 1.0)
        base = np.array([0.46, 0.445, 0.40], F32) * (1 - 0.3 * age) + np.array([0.0, -0.01, -0.035], F32) * age
        mott = 1 + 0.05 * noise(n, n, S(), kmin=10, kmax=200, beta=1.4)
        edge = smoothstep(-0.012, 0.0, d)
        pc = base[None, None, :] * mott[..., None] * (1 - 0.25 * edge - 0.18 * smoothstep(0.3, 1.8, grime))[..., None]
        # print layout (sheet-local, top = -lv)
        ty = lv + H_ / 2                          # 0 at the top edge, metres down the page
        tx = lu + W_ / 2
        margin = 0.018 if kind != 'memo' else 0.01
        body = (tx > margin) * (tx < W_ - margin) * (ty > margin + 0.03) * (ty < H_ - margin)
        pitch = 0.0062
        rows = _soft_band(ty, pitch, 0.36, px)                                      # text lines
        row = np.floor(ty / pitch)
        hsh = lambda k_: np.mod(np.sin(row * 12.9898 + k_ * 78.233 + k * 3.7) * 43758.5453, 1.0)
        ph = hsh(1) * TAU
        wf = (np.sin(tx * TAU / 0.031 + ph) + 0.7 * np.sin(tx * TAU / 0.0131 + ph * 2.3)
              + 0.5 * np.sin(tx * TAU / 0.0071 + ph * 4.1))                       # word gaps along the line
        words = smoothstep(-1.15, -0.9, wf)
        ends = tx < margin + (W_ - 2 * margin) * (0.45 + 0.55 * hsh(2))            # ragged right margin
        para = hsh(3) > 0.1                                                         # blank lines between paragraphs
        ink = body * rows * words * ends * para * 0.55
        header = (tx > margin) * (tx < W_ * 0.45) * (ty > margin) * (ty < margin + 0.011) * 0.55
        header = np.maximum(header, (tx > W_ - margin - 0.022) * (tx < W_ - margin) * (ty > margin) * (ty < margin + 0.022) * 0.7)
        ink = np.maximum(ink, header)
        if kind == 'a4' and r.random() < 0.6:     # ruled table in the lower half
            t0 = H_ * 0.55
            tb = (tx > margin) * (tx < W_ - margin) * (ty > t0) * (ty < H_ - margin - 0.01)
            grid = np.maximum(_soft_band(ty - t0, 0.012, 0.06, px), _soft_band(tx - margin, (W_ - 2 * margin) / 4, 0.015, px))
            ink = np.where(tb > 0, np.maximum(grid * 0.7, rows * words * 0.35 * (ty > t0 + 0.012)), ink)
        ink = ink * (0.7 + 0.3 * smoothstep(-1.0, 1.0, noise(n, n, S(), kmin=4, kmax=40)))   # faded toner
        pc = pc * (1 - ink * 0.78)[..., None]
        # water ring / coffee stain
        if r.random() < 0.5:
            rx, ry = r.uniform(-W_ / 3, W_ / 3), r.uniform(-H_ / 3, H_ / 3)
            rr = np.hypot(lu - rx, lv - ry)
            R0 = r.uniform(0.02, 0.035)
            ring = np.exp(-((rr - R0) / 0.0012) ** 2) * 0.6 + (rr < R0) * 0.12
            pc = pc * (1 - ring[..., None] * np.array([0.25, 0.32, 0.45], F32))
        # dog-ear flap: the paper's back, shaded (lifted), with a crease line
        pc = pc * (1 - 0.18 * fold_flap)[..., None]
        # fold creases across the sheet (letter fold in thirds or a single half fold)
        crease_h = np.zeros_like(d)
        nf = int(r.integers(0, 3))
        for j in range(nf):
            fy = (j + 1) * H_ / (nf + 1) - H_ / 2 if nf else 0
            dist = lv - fy
            crease_h += np.exp(-(dist / 0.0015) ** 2) * 0.0003
            pc = pc * (1 - 0.06 * (dist > 0) * (j % 2 == 0))[..., None]   # facets tilt: alternate panels darker
        # dirty boot scuff on a lying sheet
        if k == 1:
            ins, dd2, cont = boot_sole(lu * 1.0 - 0.01, lv * 1.0 + 0.03, px)
            scuff = cont * smoothstep(0.2, 1.2, noise(n, n, S(), kmin=6, kmax=120)) * m * 0.55
            pc = pc * (1 - scuff[..., None] * np.array([0.55, 0.57, 0.6], F32))
        col = col * (1 - m[..., None]) + pc * m[..., None]
        a = np.maximum(a, m)
        hgt = np.maximum(hgt * (1 - m), (0.0001 * (k + 1) + crease_h + 0.0002 * fold_flap) * m + hgt * (1 - m))
    if blood:      # a spatter crossing the pile
        Fd = Field(n, n)
        cx, cy = r.uniform(0.4, 0.6) * n, r.uniform(0.4, 0.6) * n
        for _ in range(int(r.integers(10, 22))):
            a_ = r.uniform(0, TAU)
            rr = abs(r.normal(0, 0.06)) / px
            Fd.blob(cx + math.cos(a_) * rr, cy + math.sin(a_) * rr, r.uniform(0.002, 0.006) / px, amp=1.0, power=4)
        bm = np.clip(Fd.a * 1.4, 0, 1) * a
        col = col * (1 - bm[..., None]) + B_MID[None, None, :] * bm[..., None]
        hgt = hgt + blur(0.0001 * bm, 0.8)
    return np.clip(col, 0, 1), np.clip(a, 0, 1).astype(F32), hgt.astype(F32)


def build_list():
    L = []
    for i, kw in enumerate([dict(spines=(10, 18), sats=(90, 150), mist=700),
                            dict(body=1.25, spines=(8, 14), sats=(60, 110), mist=400, drips=7),
                            dict(direction=0.35, spread=1.6, elong=1.9, spines=(8, 14), sats=(120, 180), mist=900),
                            dict(body=0.7, spines=(14, 22), sats=(140, 220), mist=1200),
                            dict(body=1.45, spines=(6, 10), sats=(40, 80), mist=300, drips=10),
                            dict(body=0.35, spines=(4, 8), sats=(200, 320), mist=2200)]):
        L.append((f'blood_splat_{i + 1}', (1.0, 1.0), lambda s=31000 + i, kw=kw: blood_splat(s, 1024, 1.0, **kw)))
    L.append(('blood_smear_1', (1.6, 0.8), lambda: blood_smear(31101, 512, 1024, (1.6, 0.8), 'drag')))
    L.append(('blood_smear_2', (0.5, 1.0), lambda: blood_smear(31102, 1024, 512, (0.5, 1.0), 'fingers')))
    L.append(('blood_smear_3', (1.4, 0.7), lambda: blood_smear(31103, 512, 1024, (1.4, 0.7), 'wipe')))
    L.append(('blood_drag_1', (2.0, 0.5), lambda: blood_drag(31111, 512, 2048, (2.0, 0.5), limbs=2)))
    L.append(('blood_drag_2', (2.0, 0.5), lambda: blood_drag(31112, 512, 2048, (2.0, 0.5), limbs=1)))
    L.append(('blood_pool_1', (1.6, 1.6), lambda: blood_pool(31201, 1024, 1.6, old=False)))
    L.append(('blood_pool_2', (1.6, 1.6), lambda: blood_pool(31202, 1024, 1.6, old=True)))
    for i in range(3):
        L.append((f'blood_drip_{i + 1}', (0.6, 1.2), lambda s=31301 + i, k=i: blood_drip(s, 1024, 512, (0.6, 1.2),
                                                                                     ndrips=[(6, 10), (9, 14), (3, 6)][k])))
    L.append(('blood_handprint_1', (0.3, 0.6), lambda: blood_handprint(31401, 1024, 512, (0.3, 0.6))))
    for i, (ld, ft) in enumerate([(0.95, 'L'), (0.8, 'R'), (0.62, 'L'), (0.46, 'R')]):
        L.append((f'blood_boot_{i + 1}', (0.36, 0.18), lambda s=31411 + i, ld=ld, ft=ft: blood_boot(s, 512, 1024, (0.36, 0.18),
                                                                                                 load=ld, foot=ft)))
    L.append(('scorch_1', (1.6, 1.6), lambda: scorch_blast(31501, 1024, 1.6)))
    L.append(('scorch_2', (1.0, 2.0), lambda: scorch_plume(31502, 1024, 512, (1.0, 2.0))))
    L.append(('impact_metal_1', (0.12, 0.12), lambda: impact(31601, 256, 0.12, 'dent')))
    L.append(('impact_metal_2', (0.24, 0.12), lambda: gouge(31602, 256, 512, (0.24, 0.12))))
    L.append(('impact_metal_3', (0.12, 0.12), lambda: impact(31603, 256, 0.12, 'puncture')))
    L.append(('leak_streak_1', (1.0, 2.0), lambda: leak(31701, 1024, 512, (1.0, 2.0), 'rust')))
    L.append(('leak_streak_2', (1.0, 2.0), lambda: leak(31702, 1024, 512, (1.0, 2.0), 'water')))
    L.append(('leak_streak_3', (1.0, 2.0), lambda: leak(31703, 1024, 512, (1.0, 2.0), 'mixed')))
    L.append(('grime_1', (1.5, 1.5), lambda: grime_patch(31801, 1024, 1.5)))
    L.append(('grime_2', (1.2, 1.2), lambda: oil_stain(31802, 1024, 1.2)))
    L.append(('grime_3', (1.5, 0.75), lambda: kickup(31803, 512, 1024, (1.5, 0.75))))
    L.append(('paper_litter_1', (1.0, 1.0), lambda: paper_litter(31851, 1024, 1.0, sheets=5, blood=True)))
    L.append(('paper_litter_2', (0.8, 0.8), lambda: paper_litter(31852, 1024, 0.8, sheets=3, blood=False)))
    texts = [('stencil_c7', 'C-7', 0.30), ('stencil_foundry', 'SMELTING BAY', 0.16), ('stencil_danger', 'DANGER', 0.16),
             ('stencil_noentry', 'NO ENTRY', 0.14), ('stencil_airlock', 'AIRLOCK 2', 0.14), ('stencil_numbers', '0123456789', 0.12)]
    for j, (nm, txt, cap) in enumerate(texts):
        L.append((nm, None, lambda s=31901 + j, t=txt, c=cap: stencil_text(s, t, c)))
    L.append(('stencil_arrow', (0.8, 0.4), lambda: stencil_arrow(31951, 1024, 512)))
    L.append(('stencil_hazard_stripe', (2.0, 0.25), lambda: hazard_stripe(31952, 2048, 256, (2.0, 0.25))))
    return L


def main():
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    out = {}
    for name, size, fn in build_list():
        if only and not any(name.startswith(o) for o in only):
            continue
        t0 = time.time()
        res = fn()
        if size is None:
            col, a, hgt, size = res
        else:
            col, a, hgt = res
        entry, sizes = save_decal(name, col, a, hgt, size)
        out[name] = (col, a, hgt, size)
        log('decal', name, a.shape[::-1], 'size_m', entry['size_m'], 'bytes', sizes, f'{time.time() - t0:.1f}s')
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.decal_sheet(sorted(out.keys()) if only else None)


if __name__ == '__main__':
    main()
