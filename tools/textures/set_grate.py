"""grate — welded industrial bar grating (2048², 1 m tile), albedo RGBA with alpha 0 in the holes.
Load bars run along V (vertical in the texture): 33 per metre (30.3 mm pitch, so the tile repeats exactly),
5 mm thick with rounded edges and serrated tops; twisted square cross rods every 100 mm, forge-welded on top.
Hot-dip galvanised, worn: polished walking tops, zinc spangle, white-rust blooms, red rust at welds, grime in
corners. Hole pixels carry dilated colours (no dark fringes in mips) and flat normals."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches

NAME, N, SIZE = 'grate', 2048, 1.0
NBARS, NRODS, NNOTCH = 33, 10, 84


def build(seed=5505):
    n, px = N, SIZE / N
    ppm = 1.0 / px
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    yy, xx = grid(n)
    xc, yc = xx + 0.5, yy + 0.5

    # ------------------------------------------------------------------ geometry
    pb = n / NBARS
    pr = n / NRODS
    bar_half = 0.0025 * ppm
    rod_half = 0.003 * ppm
    # slight imperfections: bar wobble along y, per-bar thickness, galvanising lumps on edges
    wob = fbm(n, S(), kmin=1, kmax=8, beta=2.0, stretch=30, angle=math.pi / 2) * 0.35
    lump = band(n, S(), 300, 0.5) * 0.28 + band(n, S(), 80, 0.5) * 0.15
    bi = np.floor((xc + wob) / pb).astype(np.int32) % NBARS
    thick = (1 + r.normal(0, 0.03, NBARS)).astype(F32)[bi]
    lb = np.mod(xc + wob, pb) - pb / 2
    d_bar = np.abs(lb)
    s_bar = bar_half * thick - d_bar + lump          # signed inside distance (px)
    rw = fbm(n, S(), kmin=1, kmax=8, beta=2.0, stretch=30, angle=0.0) * 0.45
    ri = np.floor((yc + rw) / pr).astype(np.int32) % NRODS
    lr = np.mod(yc + rw, pr) - pr / 2
    d_rod = np.abs(lr)
    s_rod = rod_half - d_rod + lump * 0.8

    a_bar = np.clip(s_bar + 0.5, 0, 1)
    a_rod = np.clip(s_rod + 0.5, 0, 1)

    # weld beads at intersections
    dx_i = lb
    dy_i = lr
    rad_w = 0.0047 * ppm
    weld_noise = band(n, S(), 200, 0.6) * 0.18 + band(n, S(), 60, 0.5) * 0.12
    dw = np.sqrt((dx_i / 1.15) ** 2 + (dy_i / 0.9) ** 2) / rad_w
    weld = np.clip(1 - dw + weld_noise, 0, 1) ** 0.6
    a_weld = np.clip((weld - 0.05) * 12, 0, 1)
    alpha = np.maximum(np.maximum(a_bar, a_rod), a_weld)

    # ------------------------------------------------------------------ height (m)
    rho = 1.6  # edge round-over radius px
    e = np.clip(s_bar / rho, 0, 1)
    h_bar = -rho * px * (1 - np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1)))
    # serrated top: shallow semicircular notches along the bar
    pn = n / NNOTCH
    yn = np.mod(yc + 0.3 * wob, pn) - pn / 2
    notch = np.sqrt(np.clip(1 - (yn / (0.0021 * ppm)) ** 2, 0, 1))
    h_bar -= notch * 0.0006 * np.clip(s_bar / 3.0, 0, 1)
    h_bar = np.where(s_bar > -0.5, h_bar, -0.004)
    # twisted square rod: rounded profile + diagonal ridges (twist)
    q = np.clip(1 - (d_rod / (rod_half + 0.5)) ** 2, 0, 1)
    twist_p = 0.0052 * ppm
    phase = (xc + lr * 0.85) / twist_p
    ridge = (np.abs(np.mod(phase, 1.0) - 0.5) * 2)       # triangle wave 0..1
    h_rod = 0.0011 + 0.0022 * np.sqrt(q) - 0.0006 * (1 - ridge) * np.sqrt(q)
    h_rod = np.where(s_rod > -0.5, h_rod, -0.004)
    h_weld = np.where(weld > 0.02, 0.0004 + 0.0018 * weld, -0.004)
    h = np.maximum(np.maximum(h_bar, h_rod), h_weld)
    h += with_slope(band(n, S(), 350, 0.5), px, 0.025) * (alpha > 0.5)     # galvanised texture
    h += with_slope(band(n, S(), 90, 0.5), px, 0.012) * (alpha > 0.5)
    h = np.where(alpha > 0.02, h, -0.004).astype(F32)
    # holes: flatten so mips don't pull strange normals in (alpha-tested anyway)
    hn = gauss_blur(h, 0.6)
    nrm = normal_from_height(hn, px)
    nrm = np.where((alpha > 0.02)[..., None], nrm, np.array([0, 0, 1], F32))

    # ------------------------------------------------------------------ material masks
    top_bar = smoothstep(0.7, 1.0, e) * (1 - notch * 0.3)
    top_rod = smoothstep(0.0015, 0.0031, h_rod) * (s_rod > 0)
    top = np.maximum(top_bar * (s_rod < 0.5), top_rod)
    walk = soft_threshold(fbm(n, S(), kmin=1, kmax=6, beta=2.0), 0.45, 0.9)
    polish = np.clip(top * (0.25 + 0.75 * walk) * (0.75 + 0.5 * norm01(band(n, S(), 40, 0.6))), 0, 1)
    # zinc spangle
    pts = random_points(n, 4500, S())
    d, idx = worley(n, pts, k=1)
    spang = (r.random(len(pts)).astype(F32)[idx[..., 0]] - 0.5)
    spang = gauss_blur(spang, 0.7)
    white_rust = soft_threshold(warp(fbm(n, S(), kmin=3, kmax=120, beta=1.6), band(n, S(), 50, 0.5) * 6, band(n, S(), 50, 0.5) * 6), 0.12, 0.25)
    white_rust *= (1 - polish)
    near_weld = np.exp(-(np.sqrt(dx_i ** 2 + dy_i ** 2) / (0.012 * ppm)) ** 2)
    red_rust = soft_threshold(fbm(n, S(), kmin=10, kmax=300, beta=1.5) + near_weld * 1.6, 0.10, 0.25) * (1 - polish)
    edge_dirt = np.clip(1 - e, 0, 1) * (s_rod < 0)
    grime = np.clip(near_weld * 0.9 + notch * 0.18 * (s_bar > 0) + edge_dirt * 0.5, 0, 1)
    grime *= 0.6 + 0.6 * norm01(fbm(n, S(), kmin=4, kmax=80))
    grime = np.clip(grime * (1 - polish * 0.8), 0, 1)
    scr = scratches(n, r, 900, length=(10, 160), width=(0.35, 0.9), angle=math.pi / 2, angle_jitter=0.6, value=(0.3, 1.0))
    scr *= top

    # ------------------------------------------------------------------ albedo / roughness / metal
    zinc = np.array([0.40, 0.41, 0.42], F32) * (1 + spang * 0.16 + fbm(n, S(), kmin=3, kmax=200) * 0.06)[..., None]
    alb = zinc
    pol = np.array([0.58, 0.58, 0.575], F32) * (1 + band(n, S(), 400, 0.5) * 0.03)[..., None]
    alb = alb * (1 - polish[..., None]) + pol * polish[..., None]
    alb = alb * (1 - white_rust[..., None] * 0.7) + np.array([0.52, 0.52, 0.49], F32) * (white_rust[..., None] * 0.7)
    rc = np.array([0.22, 0.09, 0.038], F32) * (0.7 + 0.6 * norm01(band(n, S(), 150, 0.6)))[..., None]
    alb = alb * (1 - red_rust[..., None] * 0.85) + rc * (red_rust[..., None] * 0.85)
    alb = alb * (1 - grime[..., None] * 0.8) + np.array([0.045, 0.04, 0.035], F32) * (grime[..., None] * 0.8)
    alb *= (1 + scr * 0.35)[..., None]
    alb = np.clip(alb, 0.03, 0.7)

    rough = 0.58 + spang * 0.08 + fbm(n, S(), kmin=3, kmax=100) * 0.03
    rough = rough * (1 - polish) + 0.30 * polish
    rough += white_rust * 0.2 + red_rust * 0.25 + grime * 0.25 - scr * 0.08
    rough = np.clip(rough, 0.25, 0.92)
    metal = np.ones_like(rough)
    metal -= white_rust * 0.75 + red_rust * 0.95 + grime * 0.85
    metal = np.clip(metal, 0, 1)

    ao = cavity_ao(np.where(alpha > 0.02, h, h.min()), px, radii_m=(0.001, 0.004), weights=(0.5, 0.5), gain=0.5)
    ao = np.clip(ao * (1 - near_weld * 0.15) * (1 - notch * 0.25 * (s_bar > 0)), 0, 1)
    orm = np.stack([ao, rough, metal], -1)

    # dilate colours into holes
    alb = dilate_rgb(alb, alpha, iters=40)
    orm = dilate_rgb(orm, alpha, iters=40)
    return alb.astype(F32), nrm, orm, h, alpha.astype(F32)


def main():
    alb, nrm, orm, h, alpha = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, alpha=alpha, size_m=SIZE)
    log(NAME, 'coverage %.3f' % float((alpha > 0.5).mean()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME)


if __name__ == '__main__':
    main()
