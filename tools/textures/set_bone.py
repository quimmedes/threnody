"""bone — yellowed bone / chitin (1024², 0.4 m tile, 0.39 mm/px).
Ivory-to-ochre base with lamellar grain, vascular pores, eroded porous (trabecular) patches, hairline cracks,
brown age stains and dried-blood blotches, grime in pores and cracks. Roughness 0.35–0.6, metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import branches, pits

NAME, N, SIZE = 'bone', 1024, 0.4


def build(seed=10101):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    ang = r.uniform(0, math.pi)
    wx = fbm(n, S(), kmin=1, kmax=4, beta=2.5) * 20
    wy = fbm(n, S(), kmin=1, kmax=4, beta=2.5) * 20
    grain = warp(aniso_lines(n, S(), k_across=160, k_along=8, angle=ang, width=0.55), wx, wy)
    grain2 = warp(aniso_lines(n, S(), k_across=420, k_along=14, angle=ang, width=0.5), wx, wy)
    growth = warp(aniso_lines(n, S(), k_across=24, k_along=2, angle=ang + math.pi / 2, width=0.6), wx, wy)

    # vascular pores (slightly elongated along the grain)
    pore = pits(n, r, 2600, sizes=(0.5, 1.3))
    pore = np.clip(blur_dir(pore, 1.4, 0.4, ang) * 3.5, 0, 1)
    # trabecular / porous eroded patches
    tz = soft_threshold(warp(fbm(n, S(), kmin=2, kmax=20, beta=2.0), band(n, S(), 20, 0.5) * 10, band(n, S(), 20, 0.5) * 10), 0.07, 0.35)
    tp = random_points(n, 26000, S())
    d, _ = worley(n, tp, k=2)
    holes = np.clip(1 - d[..., 0] / 2.6, 0, 1) ** 1.5
    trab = tz * holes
    cracks = branches(n, r, 7, steps=(30, 110), step_len=4.0, width=(0.5, 1.0), turn=0.22, branch_p=0.06,
                      decay=0.8, min_width=0.3, profile='flat', max_depth=4, angle=ang, angle_bias=0.03)
    stain = soft_threshold(warp(fbm(n, S(), kmin=1.5, kmax=16, beta=2.2), band(n, S(), 20, 0.5) * 8, band(n, S(), 20, 0.5) * 8), 0.25, 1.2)
    blood = soft_threshold(warp(fbm(n, S(), kmin=2, kmax=40, beta=2.0), band(n, S(), 40, 0.5) * 6, band(n, S(), 40, 0.5) * 6), 0.035, 0.6)
    blood *= 0.5 + 0.5 * norm01(fbm(n, S(), kmin=20, kmax=300, beta=1.3))

    h = with_slope(fbm(n, S(), kmin=1, kmax=10, beta=2.6), px, 0.02)
    h += with_slope(grain, px, 0.012) + with_slope(grain2, px, 0.008) + with_slope(growth, px, 0.004)
    h -= pore * 0.00012 + trab * 0.0004 + cracks * 0.00008
    h += with_slope(band(n, S(), 450, 0.4), px, 0.015)

    t = norm01(fbm(n, S(), kmin=1.2, kmax=6, beta=2.4))
    ivory = np.array([0.60, 0.54, 0.40], F32)
    ochre = np.array([0.46, 0.36, 0.21], F32)
    alb = ivory + (ochre - ivory) * t[..., None]
    alb *= (1 + grain * 0.05 + grain2 * 0.035 + growth * 0.03 + band(n, S(), 300, 0.5) * 0.015)[..., None]
    alb = alb * (1 - stain[..., None] * 0.3) + np.array([0.34, 0.24, 0.12], F32) * (stain[..., None] * 0.3)
    alb = alb * (1 - blood[..., None] * 0.45) + np.array([0.20, 0.075, 0.04], F32) * (blood[..., None] * 0.45)
    dirt = np.clip(pore * 0.7 + trab * 0.7 + gauss_blur(cracks, 0.8) * 0.6, 0, 1)
    alb = alb * (1 - dirt[..., None] * 0.75) + np.array([0.09, 0.06, 0.035], F32) * (dirt[..., None] * 0.75)
    alb = np.clip(alb, 0.03, 0.75)

    rough = 0.45 + fbm(n, S(), kmin=2, kmax=40) * 0.04 + trab * 0.12 + stain * 0.05 + pore * 0.05 - blood * 0.06
    gloss = soft_threshold(fbm(n, S(), kmin=1.5, kmax=8), 0.25, 0.6)
    rough -= gloss * 0.08
    rough = np.clip(rough, 0.35, 0.6)
    nrm = normal_from_height(h, px)
    ao = 0.7 + 0.3 * cavity_ao(h, px, radii_m=(0.0008, 0.003), weights=(0.6, 0.4), gain=0.8)
    orm = np.stack([ao, rough, np.zeros_like(rough)], -1)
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
