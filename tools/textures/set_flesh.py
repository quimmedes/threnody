"""flesh — exposed wet muscle & tissue (2048², 0.4 m tile, 0.2 mm/px).
Striated muscle fibres grouped in bulging fascicles (stretched Worley cells) following a curved flow field,
pale perimysium seams, translucent silvery fascia sheets with cross-grained collagen, branching blood vessels,
near-black glossy clots, pooled blood in the seams, sparse yellow fat. Red-black palette.
Roughness 0.1–0.35 (wet), metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import branches

NAME, N, SIZE = 'flesh', 2048, 0.4


def build(seed=9909):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    # flow field: fibres run along y with gentle large-scale curvature
    dxw = fbm(n, S(), kmin=1, kmax=3, beta=2.5) * 34 + fbm(n, S(), kmin=2, kmax=8, beta=2.0) * 6
    dyw = fbm(n, S(), kmin=1, kmax=3, beta=2.5) * 10

    # fascicles: Worley cells stretched ~12x along the fibre direction
    pts = random_points(n, 1500, S())
    d, idx = worley(n, pts, k=2, sx=1.0, sy=0.08)
    border = warp(d[..., 1] - d[..., 0], dxw, dyw)
    idw = warp(idx[..., 0].astype(F32), dxw, dyw, order=0).astype(np.int64)
    fasc_v = r.random(len(pts)).astype(F32)[idw]
    seam = np.exp(-(border / 1.8) ** 2)
    seam_w = np.exp(-(border / 3.5) ** 2)
    bulge = np.sqrt(np.clip(border / 10.0, 0, 1))
    # fibre striations inside fascicles
    fib = warp(aniso_lines(n, S(), k_across=520, k_along=6, angle=math.pi / 2, width=0.45), dxw, dyw)
    fib2 = warp(aniso_lines(n, S(), k_across=180, k_along=5, angle=math.pi / 2, width=0.5), dxw, dyw)
    # big muscle-belly shading
    belly = norm01(warp(fbm(n, S(), kmin=1, kmax=6, beta=2.5, stretch=3, angle=math.pi / 2), dxw, dyw))

    # fascia: translucent silvery film with ragged torn edges and collagen streaks at an angle
    fz = warp(fbm(n, S(), kmin=1.5, kmax=30, beta=2.2, stretch=3.0, angle=math.pi / 2), dxw, dyw)
    fz = warp(fz, band(n, S(), 40, 0.5) * 6, band(n, S(), 40, 0.5) * 6)
    fascia = soft_threshold(fz, 0.10, 0.5)
    coll = warp(aniso_lines(n, S(), k_across=300, k_along=7, angle=math.pi / 2 + 0.9, width=0.5), dxw * 0.4, dyw * 0.4)
    coll2 = warp(aniso_lines(n, S(), k_across=90, k_along=4, angle=math.pi / 2 + 0.8, width=0.6), dxw * 0.4, dyw * 0.4)
    streak = np.clip(norm01(coll2) * 0.75 + np.clip(coll, 0, None) * 0.12, 0, 1)
    film = np.clip(fascia * (0.06 + 0.20 * streak ** 1.5), 0, 1)

    # fat marbling: thin creamy streaks along some fascicle seams
    fat_zone = soft_threshold(fbm(n, S(), kmin=2, kmax=10), 0.3, 0.5)
    fat = gauss_blur(np.clip(seam_w * fat_zone * norm01(fbm(n, S(), kmin=4, kmax=40)) * 1.6 - 0.3, 0, 1), 2.0) * (1 - fascia)

    vessels = branches(n, r, 5, steps=(60, 160), step_len=6.0, width=(2.5, 5.5), turn=0.08, branch_p=0.05,
                       decay=0.68, min_width=0.8, profile='round', max_depth=4, angle=math.pi / 2, angle_bias=0.04)
    capil = branches(n, r, 26, steps=(20, 60), step_len=4.0, width=(0.8, 1.6), turn=0.2, branch_p=0.08,
                     decay=0.75, min_width=0.45, profile='round', max_depth=4)
    capil *= soft_threshold(fbm(n, S(), kmin=2, kmax=12), 0.45, 0.7)
    cl = fbm(n, S(), kmin=2, kmax=30, beta=2.4) + fbm(n, S(), kmin=30, kmax=200, beta=1.7) * 0.1
    cl = warp(cl, band(n, S(), 60, 0.5) * 6, band(n, S(), 60, 0.5) * 6)
    clot = soft_threshold(cl, 0.03, 0.05)
    clot_edge = np.clip(soft_threshold(cl, 0.06, 0.06) - clot, 0, 1)
    dry = soft_threshold(fbm(n, S(), kmin=1.5, kmax=10), 0.2, 0.6)

    # ---------------------------------------------------------------- height
    h = with_slope(fbm(n, S(), kmin=1, kmax=6, beta=2.6), px, 0.03)
    h += bulge * 0.0004 + belly * 0.0006
    h -= seam * 0.00012
    h += (fib * 0.000010 + fib2 * 0.000014) * (1 - fascia * 0.6)
    h += fascia * 0.00003 + np.clip(coll, 0, None) * fascia * 0.000006
    h += gauss_blur(vessels, 1.5) * 0.00025 + gauss_blur(capil, 0.8) * 0.00003
    h += gauss_blur(clot, 2.5) * 0.00035 + with_slope(band(n, S(), 300, 0.5), px, 0.03) * clot
    h += fat * 0.00006

    # ---------------------------------------------------------------- albedo
    m_dark = np.array([0.085, 0.011, 0.011], F32)
    m_mid = np.array([0.16, 0.020, 0.018], F32)
    m_lite = np.array([0.27, 0.040, 0.032], F32)
    t = np.clip(fasc_v * 0.45 + belly * 0.35 + norm01(fbm(n, S(), kmin=3, kmax=60)) * 0.2, 0, 1)
    alb = np.where((t < 0.5)[..., None], m_dark + (m_mid - m_dark) * (t / 0.5)[..., None],
                   m_mid + (m_lite - m_mid) * ((t - 0.5) / 0.5)[..., None])
    alb = alb * (1 + fib * 0.08 + fib2 * 0.06)[..., None]
    alb = alb * (0.6 + 0.4 * bulge)[..., None]
    alb = alb * (1 - seam[..., None] * 0.7) + np.array([0.045, 0.005, 0.005], F32) * (seam[..., None] * 0.7)
    peri = np.clip(seam_w * soft_threshold(fbm(n, S(), kmin=3, kmax=40), 0.25, 0.6) * 0.5, 0, 1)
    alb = alb * (1 - peri[..., None] * 0.35) + np.array([0.36, 0.11, 0.09], F32) * (peri[..., None] * 0.35)
    alb = alb * (1 - fat[..., None] * 0.45) + np.array([0.42, 0.30, 0.17], F32) * (fat[..., None] * 0.45)
    fc = np.array([0.44, 0.31, 0.30], F32)
    alb = alb * (1 - film[..., None]) + fc * film[..., None]
    vc = np.array([0.075, 0.008, 0.02], F32)
    alb = alb * (1 - vessels[..., None] * 0.85) + vc * (vessels[..., None] * 0.85)
    alb = alb * (1 - capil[..., None] * 0.45) + np.array([0.12, 0.01, 0.016], F32) * (capil[..., None] * 0.45)
    alb = alb * (1 - clot_edge[..., None] * 0.6) + np.array([0.07, 0.006, 0.006], F32) * (clot_edge[..., None] * 0.6)
    alb = alb * (1 - clot[..., None] * 0.95) + np.array([0.022, 0.0035, 0.0035], F32) * (clot[..., None] * 0.95)
    alb = alb * (1 - dry[..., None] * 0.15)
    alb = np.clip(alb, 0.003, 0.6)

    # ---------------------------------------------------------------- roughness
    rough = 0.2 + fbm(n, S(), kmin=3, kmax=80) * 0.02 + dry * 0.12 + seam * 0.03
    rough -= fascia * 0.08 + clot * 0.1 + gauss_blur(vessels, 1.0) * 0.05
    rough += fat * 0.06
    rough = np.clip(rough, 0.1, 0.35)

    nrm = normal_from_height(h, px)
    ao = 0.6 + 0.4 * cavity_ao(h, px, radii_m=(0.0005, 0.002, 0.006), weights=(0.4, 0.4, 0.3), gain=0.9)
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
