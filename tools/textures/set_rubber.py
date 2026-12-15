"""rubber — TINTABLE black rubber (1024², 0.5 m tile). Albedo is neutral grey (linear mean ≈ 0.45) carrying
only value variation: fine moulded grain, scuff patches (lighter, rougher), polished wear (darker, smoother),
waxy bloom residue, nicks/cuts, trapped dust. Normal: grain + scuff striations + cuts. Metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches

NAME, N, SIZE = 'rubber', 1024, 0.5


def build(seed=7707):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    grain = band(n, S(), 380, 0.45)
    grain2 = band(n, S(), 160, 0.5)
    # scuff patches: clusters of short parallel abrasion strokes in random directions
    scuff = np.zeros((n, n), F32)
    for _ in range(7):
        cen = r.uniform(0, n, (1, 2))
        scuff = np.maximum(scuff, scratches(n, r, 160, length=(6, 40), width=(0.4, 1.2), angle=r.uniform(0, math.pi),
                                            angle_jitter=0.25, value=(0.3, 0.9), centers=cen, spread=r.uniform(25, 70), seg=6))
    scuff_zone = gauss_blur(scuff, 6.0)
    scuff_zone = np.clip(scuff_zone / (scuff_zone.max() + 1e-6) * 2.5, 0, 1)
    cuts = scratches(n, r, 60, length=(5, 30), width=(0.6, 1.3), value=(0.6, 1.0), seg=5, bend=0.05)
    polish = soft_threshold(fbm(n, S(), kmin=1.5, kmax=10), 0.25, 0.6)
    bloom = soft_threshold(warp(fbm(n, S(), kmin=2, kmax=40, beta=1.8), band(n, S(), 20, 0.5) * 8, band(n, S(), 20, 0.5) * 8), 0.18, 0.4)
    bloom *= 0.5 + 0.5 * norm01(band(n, S(), 120, 0.6))
    dust = gauss_blur(splat_points(n, r.uniform(0, n, 1500), r.uniform(0, n, 1500), r.uniform(0.4, 1, 1500)), 0.6)
    dust = np.clip(dust * 4, 0, 1)

    h = with_slope(grain, px, 0.05) * (1 - polish * 0.6) + with_slope(grain2, px, 0.02)
    h += with_slope(fbm(n, S(), kmin=1, kmax=6, beta=3.0), px, 0.004)
    h -= scuff * 0.00002 + cuts * 0.00012
    h += dust * 0.00002

    v = 1 + fbm(n, S(), kmin=2, kmax=60, beta=2.0) * 0.05 + grain * 0.025
    v += scuff * 0.35 + scuff_zone * 0.08
    v -= polish * 0.1
    v += bloom * 0.35
    v -= cuts * 0.25
    v += dust * 0.4
    alb = np.clip(v * (0.45 / float(v.mean())), 0.2, 0.95)

    rough = 0.74 + grain * 0.02 + scuff * 0.12 + scuff_zone * 0.04 - polish * 0.2 + bloom * 0.1 + dust * 0.1
    rough = np.clip(rough, 0.45, 0.95)
    nrm = normal_from_height(h, px)
    ao = 0.85 + 0.15 * cavity_ao(h, px, radii_m=(0.001, 0.004), weights=(0.6, 0.4), gain=0.7)
    orm = np.stack([ao, rough, np.zeros_like(rough)], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean %.3f' % float(alb.mean()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME, tint=(0.045, 0.045, 0.043))


if __name__ == '__main__':
    main()
