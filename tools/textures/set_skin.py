"""skin — necrotic human skin (2048², 0.5 m tile, 0.24 mm/px).
Albedo: pallid grey-blue base with yellow-grey/blue drift, livor mottling (purple-red reticulated net + soft
patches), dark branching sub-surface veins + green-black marbling, bruises (purple core, yellow-green rim),
petechiae, darkened pores/furrows, dry necrotic lesions.  Height/normal: pores, crossing micro-relief furrows,
fine wrinkle creases, lumpy swelling, raised veins, flaking lesions.  Roughness 0.35–0.65, metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import branches

NAME, N, SIZE = 'skin', 2048, 0.5


def lines_of(noise, w):
    """thin line network along zero crossings of band-limited noise"""
    return np.exp(-(noise / w) ** 2).astype(F32)


def build(seed=8808):
    n, px = N, SIZE / N
    ppm = 1 / px
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    # ---------------------------------------------------------------- micro relief
    th = r.uniform(0, math.pi)
    fam = []
    for k, (dth, kk) in enumerate([(0.0, 300), (1.05, 330), (2.1, 280)]):
        a = aniso_lines(n, S(), k_across=kk, k_along=kk / 7, angle=th + dth + r.normal(0, 0.1), width=0.5)
        fam.append(lines_of(a, 0.4) * (0.6 + 0.4 * norm01(band(n, S(), 20, 0.6))))
    furrow = np.clip(fam[0] * 0.9 + fam[1] * 0.7 + fam[2] * 0.55, 0, 1.6)
    # wrinkles: longer creases in a dominant direction, clustered
    wr_dir = th + 0.4
    wr = lines_of(aniso_lines(n, S(), k_across=55, k_along=6, angle=wr_dir, width=0.45), 0.22)
    wr2 = lines_of(aniso_lines(n, S(), k_across=120, k_along=12, angle=wr_dir + r.normal(0, 0.2), width=0.45), 0.25)
    wr_zone = soft_threshold(fbm(n, S(), kmin=1.5, kmax=8), 0.45, 0.8)
    wrink = np.clip(wr * wr_zone * 1.0 + wr2 * (0.3 + 0.7 * wr_zone) * 0.55, 0, 1)
    # pores (jittered, size varies by region)
    pts = jitter_points(n, 170000, S(), 0.95)
    psz = 0.45 + 0.55 * norm01(fbm(n, S(), kmin=2, kmax=20))
    pw = psz[(pts[:, 1].astype(int)) % n, (pts[:, 0].astype(int)) % n] * r.uniform(0.3, 1.0, len(pts))
    pores = gauss_blur(splat_points(n, pts[:, 0], pts[:, 1], pw), 0.75)
    pores = np.clip(pores / np.quantile(pores, 0.995), 0, 1)
    # necrotic dry lesions with flaking cells
    les = soft_threshold(warp(fbm(n, S(), kmin=2, kmax=40, beta=1.8), band(n, S(), 30, 0.5) * 12, band(n, S(), 30, 0.5) * 12), 0.07, 0.6)
    cpts = random_points(n, 30000, S())
    d, ci = worley(n, cpts, k=2)
    flake_edge = np.exp(-((d[..., 1] - d[..., 0]) / 1.1) ** 2)
    flake_tilt = (r.random(len(cpts)).astype(F32)[ci[..., 0]] - 0.5)
    lump = fbm(n, S(), kmin=2, kmax=24, beta=2.5)

    # ---------------------------------------------------------------- veins (sub-surface) & marbling
    veins_big = branches(n, r, 6, steps=(90, 220), step_len=7.0, width=(2.6, 5.0), turn=0.07, branch_p=0.022,
                         decay=0.68, min_width=0.9, profile='round', max_depth=4, taper=0.998)
    veins_fine = branches(n, r, 14, steps=(30, 90), step_len=5.0, width=(1.0, 2.0), turn=0.12, branch_p=0.03,
                          decay=0.72, min_width=0.5, profile='round', max_depth=3)
    marb_zone = soft_threshold(fbm(n, S(), kmin=1.5, kmax=8), 0.22, 0.6)
    marbl = branches(n, r, 30, steps=(40, 110), step_len=4.5, width=(1.2, 2.6), turn=0.22, branch_p=0.09,
                     decay=0.75, min_width=0.45, profile='round', max_depth=6)
    marbl *= marb_zone
    v_sub = np.clip(gauss_blur(veins_big, 3.5) * 0.9 + gauss_blur(veins_fine, 2.5) * 0.35, 0, 1)
    v_core = gauss_blur(veins_big, 1.2)

    # ---------------------------------------------------------------- livor, bruises, slip, petechiae
    lp = random_points(n, 6000, S())
    d2, _ = worley(n, lp, k=2)
    net = np.exp(-((d2[..., 1] - d2[..., 0]) / 5.0) ** 2)
    net = gauss_blur(warp(net, band(n, S(), 80, 0.5) * 5, band(n, S(), 80, 0.5) * 5), 3.0)
    lz = warp(fbm(n, S(), kmin=1.2, kmax=14, beta=2.2), band(n, S(), 10, 0.5) * 30, band(n, S(), 10, 0.5) * 30)
    liv_core = soft_threshold(lz, 0.22, 0.5)
    liv_edge = soft_threshold(lz, 0.40, 0.5) - liv_core
    livor = np.clip(liv_core * (0.75 + 0.25 * net) + np.clip(liv_edge, 0, 1) * net * 0.9, 0, 1)
    livor *= 0.75 + 0.25 * norm01(fbm(n, S(), kmin=10, kmax=200, beta=1.5))
    bruise = np.zeros((n, n), F32)
    bshape = fbm(n, S(), kmin=6, kmax=60, beta=1.8)
    for _ in range(3):
        cx, cy = r.uniform(0, n, 2)
        rad = r.uniform(0.02, 0.045) * ppm
        idx, dx, dy = window(n, cx, cy, rad * 2.8)
        rr_ = np.sqrt((dx / r.uniform(0.6, 1.4)) ** 2 + dy ** 2) / rad
        bruise[idx] = np.maximum(bruise[idx], np.exp(-rr_ ** 2 * 1.2))
    bruise = np.clip(bruise + bshape * 0.22 * (bruise > 0.05), 0, 1)
    b_core = smoothstep(0.5, 0.95, bruise)
    b_rim = np.clip(smoothstep(0.12, 0.45, bruise) - b_core, 0, 1)
    pet_zone = soft_threshold(fbm(n, S(), kmin=2, kmax=16), 0.12, 0.4)
    petx = r.uniform(0, n, 7000); pety = r.uniform(0, n, 7000)
    keep = r.random(7000) < pet_zone[pety.astype(int), petx.astype(int)]
    pet = gauss_blur(splat_points(n, petx[keep], pety[keep], r.uniform(0.5, 1, keep.sum())), 0.9)
    pet = np.clip(pet / (np.quantile(pet[pet > 0], 0.98) + 1e-6), 0, 1) if keep.any() else pet
    # skin slip: epidermis sloughed off, glossy dermis underneath, curled lighter rim
    sl = fbm(n, S(), kmin=1.5, kmax=24, beta=2.6) + fbm(n, S(), kmin=20, kmax=120, beta=1.8) * 0.07
    sl = warp(sl, band(n, S(), 60, 0.5) * 5, band(n, S(), 60, 0.5) * 5)
    slip = soft_threshold(sl, 0.03, 0.05)
    slip_rim = np.clip(soft_threshold(sl, 0.042, 0.05) - slip, 0, 1)

    # ---------------------------------------------------------------- height
    h = with_slope(lump, px, 0.02)
    h -= furrow * 0.000022 * (1 - slip) + wrink * 0.00006 + pores * 0.000026 * (1 - slip)
    h += gauss_blur(veins_big, 2.5) * 0.00010 + gauss_blur(veins_fine, 1.5) * 0.00002
    h += les * (flake_tilt * 0.00002 + with_slope(band(n, S(), 600, 0.5), px, 0.06))
    h += with_slope(band(n, S(), 700, 0.4), px, 0.015)
    h -= gauss_blur(slip, 1.0) * 0.00008
    h += slip_rim * 0.00005

    # ---------------------------------------------------------------- albedo
    drift = norm01(fbm(n, S(), kmin=1.2, kmax=10, beta=2.2))
    base_b = np.array([0.265, 0.29, 0.33], F32)    # bluish grey
    base_y = np.array([0.32, 0.318, 0.295], F32)   # waxy yellow-grey
    alb = base_b + (base_y - base_b) * drift[..., None]
    alb = alb * (1 + fbm(n, S(), kmin=6, kmax=200, beta=1.8) * 0.05 + band(n, S(), 500, 0.5) * 0.02)[..., None]
    green = soft_threshold(fbm(n, S(), kmin=1.5, kmax=10), 0.15, 0.6) * 0.45
    alb = alb * (1 - green[..., None]) + np.array([0.20, 0.215, 0.165], F32) * green[..., None]
    livc = np.array([0.165, 0.085, 0.115], F32) * (0.85 + 0.3 * norm01(band(n, S(), 30, 0.6)))[..., None]
    alb = alb * (1 - livor[..., None] * 0.62) + livc * (livor[..., None] * 0.62)
    veinc = np.array([0.085, 0.09, 0.13], F32)
    alb = alb * (1 - v_sub[..., None] * 0.5) + veinc * (v_sub[..., None] * 0.5)
    alb = alb * (1 - v_core[..., None] * 0.15)
    marc = np.array([0.075, 0.085, 0.06], F32)
    mb = np.clip(gauss_blur(marbl, 2.0) * 0.8, 0, 1)
    alb = alb * (1 - mb[..., None] * 0.55) + marc * (mb[..., None] * 0.55)
    alb = alb * (1 - b_rim[..., None] * 0.35) + np.array([0.25, 0.245, 0.15], F32) * (b_rim[..., None] * 0.35)
    alb = alb * (1 - b_core[..., None] * 0.6) + np.array([0.12, 0.06, 0.10], F32) * (b_core[..., None] * 0.6)
    alb = alb * (1 - pet[..., None] * 0.6) + np.array([0.15, 0.035, 0.06], F32) * (pet[..., None] * 0.6)
    lesc = np.array([0.17, 0.16, 0.13], F32) * (0.8 + 0.4 * norm01(band(n, S(), 200, 0.6)))[..., None]
    alb = alb * (1 - les[..., None] * 0.55) + lesc * (les[..., None] * 0.55)
    dermis = np.array([0.15, 0.058, 0.056], F32) * (0.72 + 0.4 * norm01(fbm(n, S(), kmin=8, kmax=200, beta=1.6)))[..., None]
    alb = alb * (1 - slip[..., None] * 0.9) + dermis * (slip[..., None] * 0.9)
    alb = alb * (1 + slip_rim * 0.35)[..., None]
    alb *= (1 - pores * 0.1 - furrow * 0.04 - wrink * 0.1)[..., None]
    alb = np.clip(alb, 0.02, 0.6)

    # ---------------------------------------------------------------- roughness
    oily = soft_threshold(fbm(n, S(), kmin=1.5, kmax=12), 0.3, 0.6)
    rough = 0.5 + fbm(n, S(), kmin=4, kmax=100) * 0.025 - oily * 0.12
    rough += les * 0.12 + furrow * 0.03 + wrink * 0.05 + pores * 0.04 + slip_rim * 0.08
    rough = rough * (1 - slip) + 0.36 * slip
    rough = np.clip(rough, 0.35, 0.65)

    nrm = normal_from_height(h, px)
    ao = 0.75 + 0.25 * cavity_ao(h, px, radii_m=(0.0004, 0.0015, 0.005), weights=(0.4, 0.4, 0.3), gain=0.8)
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
