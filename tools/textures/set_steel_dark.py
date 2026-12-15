"""steel_dark — blackened / oxidised structural steel with mottled mill-scale (2048², 2 m tile).
Marbled blue-black scale elongated along the rolling direction, flaked patches exposing lighter steel
(with sparse rust bloom), fine scale-crack network, rolling streaks, pits, oily smudges.
Roughness 0.45–0.8, metal 0.8–1."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches, pits

NAME, N, SIZE = 'steel_dark', 2048, 2.0


def build(seed=3303):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    # ---------------------------------------------------------------- marbled scale
    wx = band(n, S(), 10, 0.6) * 40 + band(n, S(), 60, 0.5) * 6
    wy = band(n, S(), 10, 0.6) * 16 + band(n, S(), 60, 0.5) * 3
    marb = warp(fbm(n, S(), kmin=2, kmax=200, beta=2.0, stretch=3.0, angle=0.0), wx, wy)
    marb2 = warp(fbm(n, S(), kmin=8, kmax=400, beta=1.6, stretch=2.0, angle=0.0), wx * 0.5, wy * 0.5)
    roll = aniso_lines(n, S(), k_across=50, k_along=2.0, angle=0.0, width=0.9)
    roll_f = aniso_lines(n, S(), k_across=400, k_along=6.0, angle=0.0, width=0.6)

    # flaked areas (scale popped off): jagged blobs elongated along x
    fl = fbm(n, S(), kmin=2.5, kmax=260, beta=2.1, stretch=2.0, angle=0.0)
    fl = warp(fl, band(n, S(), 160, 0.5) * 3.0, band(n, S(), 160, 0.5) * 3.0)
    flake = soft_threshold(fl, 0.06, 0.03)
    flake_edge = np.clip(gauss_blur(flake, 1.2) * (1 - gauss_blur(flake, 1.2)) * 4, 0, 1)
    rustf = soft_threshold(fbm(n, S(), kmin=10, kmax=300, beta=1.5), 0.45, 0.4) * gauss_blur(flake, 2.0)
    rust_spk = soft_threshold(fbm(n, S(), kmin=60, kmax=600, beta=1.2), 0.03, 0.25) * soft_threshold(fbm(n, S(), kmin=2, kmax=10), 0.25, 0.5)
    rust = np.clip(rustf * 0.75 + rust_spk * 0.7, 0, 1)

    # fine crack network in the scale (Worley cell borders)
    pts = random_points(n, 9000, S())
    d, _ = worley(n, pts, k=2, sx=0.6, sy=1.0)
    cell_edge = d[..., 1] - d[..., 0]
    cell_edge = warp(cell_edge, band(n, S(), 120, 0.5) * 2.0, band(n, S(), 120, 0.5) * 2.0)
    cracks = np.exp(-(cell_edge / 0.7) ** 2) * soft_threshold(fbm(n, S(), kmin=2, kmax=30), 0.2, 0.4)
    cracks *= (1 - flake) * norm01(band(n, S(), 40, 0.6))

    pit = pits(n, r, 5000, sizes=(0.6, 1.6), mask=0.15 + 0.85 * soft_threshold(fbm(n, S(), kmin=2, kmax=20), 0.4, 0.5))
    pit = np.clip(pit * 1.5, 0, 1)
    scr = scratches(n, r, 500, length=(20, 300), width=(0.4, 1.0), value=(0.3, 0.9))
    oil = soft_threshold(warp(fbm(n, S(), kmin=2, kmax=25), band(n, S(), 20, 0.5) * 20, band(n, S(), 20, 0.5) * 20), 0.12, 0.4)

    # ---------------------------------------------------------------- height
    h = with_slope(fbm(n, S(), kmin=1, kmax=8, beta=3.0), px, 0.003)
    h += with_slope(band(n, S(), 330, 0.5), px, 0.03) * (1 - flake * 0.7)        # scale grain
    h += with_slope(roll_f, px, 0.012)
    h += with_slope(marb2, px, 0.006)
    h -= gauss_blur(flake, 0.8) * 0.00006 - flake_edge * 0.00002
    h -= cracks * 0.000012 + pit * 0.00007 + scr * 0.00003
    h += rust * 0.00004 * norm01(band(n, S(), 300, 0.5))

    # ---------------------------------------------------------------- albedo (F0-ish, metal)
    m1 = norm01(marb)
    blue_black = np.array([0.085, 0.092, 0.108], F32)
    brown_grey = np.array([0.175, 0.162, 0.148], F32)
    scale = blue_black + (brown_grey - blue_black) * (m1 ** 1.3)[..., None]
    scale *= (1 + marb2 * 0.08 + roll * 0.05 + roll_f * 0.03 + band(n, S(), 700, 0.4) * 0.03)[..., None]
    scale *= (1 - cracks * 0.18)[..., None]
    steel = np.array([0.25, 0.25, 0.255], F32) * (1 + fbm(n, S(), kmin=4, kmax=300) * 0.08)[..., None]
    alb = scale * (1 - flake[..., None]) + steel * flake[..., None]
    alb = alb * (1 - flake_edge * 0.25)[..., None]
    rustcol = np.array([0.15, 0.062, 0.026], F32) * (0.75 + 0.5 * norm01(band(n, S(), 200, 0.6)))[..., None]
    alb = alb * (1 - rust[..., None] * 0.85) + rustcol * (rust[..., None] * 0.85)
    alb *= (1 - pit * 0.5)[..., None]
    alb *= (1 + scr * 0.5)[..., None]
    alb *= (1 - oil * 0.25)[..., None]
    alb = np.clip(alb, 0.03, 0.6)

    # ---------------------------------------------------------------- roughness / metal
    rough = 0.68 + (m1 - 0.5) * 0.1 + marb2 * 0.02 + roll * 0.025
    rough = rough * (1 - flake) + (0.47 + band(n, S(), 100, 0.6) * 0.02) * flake
    rough += rust * 0.18 + cracks * 0.05 + pit * 0.08
    rough -= oil * 0.16 + scr * 0.12
    rough = np.clip(rough, 0.45, 0.8)
    metal = 0.88 + (m1 - 0.5) * 0.06
    metal = metal * (1 - flake) + 1.0 * flake
    metal = np.clip(metal - rust * 0.2, 0.8, 1.0)

    nrm = normal_from_height(h, px)
    ao = cavity_ao(h, px, radii_m=(0.0015, 0.008), weights=(0.6, 0.4), gain=0.8)
    ao = 0.78 + 0.22 * ao
    orm = np.stack([ao, rough, metal], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean', alb.reshape(-1, 3).mean(0).round(3), 'rough %.2f..%.2f' % (orm[..., 1].min(), orm[..., 1].max()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME)


if __name__ == '__main__':
    main()
