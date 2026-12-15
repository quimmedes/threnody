"""steel — bare worn steel (2048², 1.5 m tile).
Brushed directional micro-lines, random scratches & scuff clusters, grinder swirls, light pitting,
faint oxidation bloom. Albedo ≈ (0.56,0.56,0.55) F0 with variation, roughness 0.25–0.55, metal 1."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches, swirls, pits

NAME, N, SIZE = 'steel', 2048, 1.5


def build(seed=2202):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    # ---------------------------------------------------------------- brushing (horizontal)
    br_fine = aniso_lines(n, S(), k_across=900, k_along=5, angle=0.0, width=0.55)
    br_mid = aniso_lines(n, S(), k_across=300, k_along=4, angle=0.0, width=0.6)
    br_band = aniso_lines(n, S(), k_across=40, k_along=2.5, angle=0.0, width=0.8)
    # brushing intensity varies over the plate (re-brushed areas)
    brush_amt = 0.6 + 0.4 * norm01(fbm(n, S(), kmin=1.5, kmax=8))

    # ---------------------------------------------------------------- scratches
    centers = r.uniform(0, n, (8, 2))
    scuff_dir = r.uniform(0, math.pi)
    def scratch_pop(k):
        a1 = scratches(n, r, int(700 * k), length=(15, 260), width=(0.35, 1.1), bend=0.025, value=(0.3, 1.0))
        a2 = scratches(n, r, int(1100 * k), length=(10, 90), width=(0.3, 0.8), angle=scuff_dir,
                       angle_jitter=0.35, bend=0.02, value=(0.25, 0.8), centers=centers, spread=90)
        a3 = scratches(n, r, int(30 * k), length=(300, 900), width=(0.5, 1.3), bend=0.012, value=(0.5, 1.0), seg=14)
        return np.maximum(np.maximum(a1, a2), a3)
    scr_b = scratch_pop(1.0)    # fresh: bright, smoother
    scr_d = scratch_pop(0.6)    # old: dirt-filled, darker, rougher
    swirl = swirls(n, r, 4, radius=(70, 190), lines=(30, 70))
    scr = np.maximum(scr_b, scr_d)

    # ---------------------------------------------------------------- pitting & oxidation
    pit_zone = soft_threshold(fbm(n, S(), kmin=2, kmax=14), 0.3, 0.5) * soft_threshold(fbm(n, S(), kmin=8, kmax=60), 0.5, 0.6)
    pit = pits(n, r, 12000, sizes=(0.35, 1.1), mask=0.03 + 0.97 * pit_zone)
    pit = np.clip(pit * 2.0, 0, 1)
    halo = np.clip(gauss_blur(pit, 2.5) * 2.5, 0, 1)
    oxf = warp(fbm(n, S(), kmin=2, kmax=40, beta=2.0), band(n, S(), 30, 0.5) * 10, band(n, S(), 30, 0.5) * 10)
    ox = soft_threshold(oxf, 0.25, 1.2)
    ox_fine = norm01(fbm(n, S(), kmin=60, kmax=700, beta=1.2))
    ox = np.clip(ox * (ox_fine * 1.6 - 0.25), 0, 1)

    # ---------------------------------------------------------------- height
    h = with_slope(fbm(n, S(), kmin=1, kmax=8, beta=3.0), px, 0.003)
    h += with_slope(br_fine, px, 0.03) * brush_amt + with_slope(br_mid, px, 0.012) * brush_amt
    h -= scr * 0.00005 + swirl * 0.00003
    h -= pit * 0.00008
    h -= gauss_blur(ox, 2.0) * 0.000006

    # ---------------------------------------------------------------- albedo
    base = np.array([0.56, 0.56, 0.55], F32)
    v = np.ones((n, n), F32)
    v += fbm(n, S(), kmin=1.5, kmax=40, beta=2.0) * 0.025
    v += (br_band * 0.022 + br_mid * 0.012 + br_fine * 0.01) * brush_amt
    v += scr_b * 0.16 - scr_d * 0.2
    v += swirl * 0.05
    v -= pit * 0.7
    alb = base * v[..., None]
    oxcol = np.array([0.80, 0.72, 0.62], F32)
    alb = alb * (1 - ox[..., None] * 0.5) + alb * oxcol * (ox[..., None] * 0.5)
    halocol = np.array([0.62, 0.45, 0.32], F32)
    alb = alb * (1 - halo[..., None] * 0.35) + alb * halocol * (halo[..., None] * 0.35)
    alb = np.clip(alb, 0.06, 0.75)

    # ---------------------------------------------------------------- roughness / metal
    rough = 0.36 + fbm(n, S(), kmin=1.5, kmax=30) * 0.03
    rough += (br_band * 0.03 + br_fine * 0.02) * brush_amt
    rough += -scr_b * 0.08 + scr_d * 0.12
    rough -= swirl * 0.05
    rough += pit * 0.2 + ox * 0.1 + halo * 0.06
    polish = soft_threshold(fbm(n, S(), kmin=1.5, kmax=10), 0.15, 0.5)
    rough -= polish * 0.07
    rough = np.clip(rough, 0.25, 0.55)
    metal = np.clip(1.0 - pit * 0.25 - ox * 0.08, 0.7, 1.0)

    nrm = normal_from_height(h, px)
    ao = cavity_ao(h, px, radii_m=(0.0015, 0.006), weights=(0.7, 0.3), gain=0.8)
    ao = 0.8 + 0.2 * ao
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
