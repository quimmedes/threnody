"""diamond_plate — steel tread / checker plate (2048², 1 m tile).
Raised lens-shaped lozenges (27 x 7.5 mm, 1.7 mm high) on a 31.25 mm square lattice, alternating ±45°
orientation (32 cells per metre so the tile repeats exactly). Oxidised plate with mill-scale mottling,
polished bright lozenge tops along walking paths, dirt packed around lozenge bases, rust stains and dust in
low areas, scratches. Metal ~1 on steel, lower where dirt/rust."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches

NAME, N, SIZE = 'diamond_plate', 2048, 1.0
CELLS = 32


def lozenges(n, r, ppm):
    yy, xx = grid(n)
    cs = n / CELLS
    ci = np.floor(xx / cs).astype(np.int32)
    cj = np.floor(yy / cs).astype(np.int32)
    cid = (cj % CELLS) * CELLS + (ci % CELLS)
    par = (ci + cj) % 2
    jx = r.normal(0, 0.35, CELLS * CELLS).astype(F32)[cid]
    jy = r.normal(0, 0.35, CELLS * CELLS).astype(F32)[cid]
    js = (1 + r.normal(0, 0.025, CELLS * CELLS)).astype(F32)[cid]
    jh = (1 + r.normal(0, 0.06, CELLS * CELLS)).astype(F32)[cid]
    lx = np.mod(xx + 0.5, cs) - cs / 2 - jx
    ly = np.mod(yy + 0.5, cs) - cs / 2 - jy
    a = np.where(par == 0, math.pi / 4, -math.pi / 4).astype(F32)
    ca, sa = np.cos(a), np.sin(a)
    s = (lx * ca + ly * sa) / js
    t = (-lx * sa + ly * ca) / js
    L = 0.027 * ppm
    W = 0.0075 * ppm
    q = np.clip(1 - (2 * np.abs(s) / L) ** 2, 0, 1)
    w = (W / 2) * q ** 0.62
    over = np.abs(s) - L / 2
    inside = np.where(over > 0, -np.sqrt(over ** 2 + t * t), w - np.abs(t))
    ramp = 0.0016 * ppm
    side = smoothstep(-0.3, ramp, inside)
    dome = 1 + 0.12 * np.clip(1 - (t / (W / 2 + 1e-3)) ** 2, 0, 1) * q
    tipfall = np.clip(1 - (2 * np.abs(s) / L) ** 8, 0, 1) ** 0.5
    H = 0.0017
    h = H * jh * side * dome * tipfall
    top = smoothstep(0.62, 0.9, side * tipfall)
    base_ring = np.exp(-((inside + 0.8) / 2.2) ** 2) * (inside < 1.5)    # foot of the lozenge (dirt trap)
    return h.astype(F32), top.astype(F32), base_ring.astype(F32), cid


def build(seed=6606):
    n, px = N, SIZE / N
    ppm = 1 / px
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    hl, top, ring, cid = lozenges(n, r, ppm)
    hl = gauss_blur(hl, 0.6)

    # ------------------------------------------------------------------ height
    h = hl + with_slope(fbm(n, S(), kmin=1, kmax=8, beta=3.0), px, 0.004)
    h += with_slope(band(n, S(), 300, 0.5), px, 0.02)
    # a few dents / dings
    for _ in range(14):
        cx, cy = r.uniform(0, n, 2)
        rad = r.uniform(8, 60)
        idx, dx, dy = window(n, cx, cy, rad * 2.5)
        h[idx] -= r.uniform(0.00015, 0.0006) * np.exp(-(dx * dx + dy * dy) / (2 * (rad * 0.55) ** 2))

    # ------------------------------------------------------------------ masks
    walk = soft_threshold(warp(fbm(n, S(), kmin=1, kmax=6), band(n, S(), 6, 0.5) * 40, band(n, S(), 6, 0.5) * 40), 0.5, 1.0)
    per_loz = r.random(CELLS * CELLS).astype(F32)[cid]
    polish = np.clip(top * (0.1 + 0.9 * walk) * (0.35 + 0.65 * per_loz ** 1.5) * (0.7 + 0.5 * norm01(band(n, S(), 120, 0.6))), 0, 1)
    low = 1 - smoothstep(0.0002, 0.0012, hl)
    ao = cavity_ao(h, px, radii_m=(0.0012, 0.004, 0.012), weights=(0.4, 0.4, 0.3), gain=0.9)
    dirt_n = norm01(fbm(n, S(), kmin=3, kmax=200, beta=1.6))
    dirt = np.clip(ring * 0.75 + (1 - ao) * 1.2, 0, 1) * (0.45 + 0.75 * dirt_n)
    dirt += low * soft_threshold(fbm(n, S(), kmin=3, kmax=80), 0.25, 0.9) * 0.5
    dirt = np.clip(dirt * (1 - walk * 0.35), 0, 1)
    rust = soft_threshold(warp(fbm(n, S(), kmin=3, kmax=150, beta=1.7), band(n, S(), 40, 0.5) * 8, band(n, S(), 40, 0.5) * 8), 0.14, 1.0)
    rust *= 0.35 + 0.65 * norm01(fbm(n, S(), kmin=30, kmax=600, beta=1.2))
    rust = np.clip(rust * low * 1.2 + rust * 0.25, 0, 1) * (1 - polish)
    dust = soft_threshold(fbm(n, S(), kmin=2, kmax=40), 0.25, 0.6) * low * 0.6
    scr = scratches(n, r, 1600, length=(15, 260), width=(0.35, 1.0), angle=r.uniform(0, math.pi), angle_jitter=0.9, value=(0.3, 1.0))
    scr_top = scr * (0.35 + 0.65 * top)

    # ------------------------------------------------------------------ albedo
    m = norm01(warp(fbm(n, S(), kmin=2, kmax=150, beta=2.0, stretch=2.5, angle=0.0), band(n, S(), 10, 0.5) * 20, band(n, S(), 10, 0.5) * 8))
    plate = np.array([0.22, 0.222, 0.228], F32) + np.array([0.10, 0.095, 0.09], F32) * m[..., None]
    plate *= (1 + aniso_lines(n, S(), 60, 2, 0.0, 0.8) * 0.04 + band(n, S(), 600, 0.4) * 0.03)[..., None]
    alb = plate
    pol = np.array([0.46, 0.46, 0.455], F32) * (1 + band(n, S(), 500, 0.5) * 0.04)[..., None]
    alb = alb * (1 - polish[..., None]) + pol * polish[..., None]
    rc = np.array([0.15, 0.062, 0.028], F32) * (0.6 + 0.7 * norm01(band(n, S(), 100, 0.6)))[..., None]
    alb = alb * (1 - rust[..., None] * 0.85) + rc * (rust[..., None] * 0.85)
    alb = alb * (1 - dirt[..., None] * 0.85) + np.array([0.048, 0.044, 0.038], F32) * (dirt[..., None] * 0.85)
    alb = alb * (1 - dust[..., None]) + np.array([0.20, 0.19, 0.17], F32) * dust[..., None]
    alb *= (1 + scr_top * 0.5)[..., None]
    alb = np.clip(alb, 0.03, 0.7)

    rough = 0.58 + (m - 0.5) * 0.08 + fbm(n, S(), kmin=4, kmax=200) * 0.02
    rough = rough * (1 - polish) + (0.27 + band(n, S(), 200, 0.5) * 0.02) * polish
    rough += dirt * 0.25 + rust * 0.25 + dust * 0.3 - scr_top * 0.08
    rough = np.clip(rough, 0.22, 0.92)
    # packed dirt is a thin film over steel: keep it partly metallic so the floor does not break into
    # metal / dielectric camo patches under reflections; rust and dust are dielectric
    metal = np.clip(1 - dirt * 0.5 - rust * 0.9 - dust * 0.7, 0, 1)
    metal = np.maximum(metal, polish)

    nrm = normal_from_height(h, px)
    ao2 = 0.55 + 0.45 * ao
    orm = np.stack([ao2, rough, metal], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean', alb.reshape(-1, 3).mean(0).round(3), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME)


if __name__ == '__main__':
    main()
