"""rust — heavy rust over steel (2048², 2 m tile).
Layer stack driven by a jagged 'corrosion' field: pitted dark steel patches (metal 1) -> black-brown magnetite
layer -> brown/orange rust -> lifted flaking scale plates (Voronoi) with curled edges and dark gaps, bright powdery
orange blooms, pits, vertical staining. Terraced height with sharp flake edges. Rust roughness 0.75–0.95, metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import pits

NAME, N, SIZE = 'rust', 2048, 2.0


def build(seed=13131):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))

    R = equalize(fbm(n, S(), kmin=2, kmax=300, beta=1.85))
    jag = band(n, S(), 520, 0.4) * 0.018 + band(n, S(), 200, 0.5) * 0.022 + band(n, S(), 70, 0.5) * 0.02
    Rj = R + jag
    f2 = equalize(R * 0.55 + equalize(fbm(n, S(), kmin=3, kmax=300, beta=1.7)) * 0.45) + jag * 1.2
    f3 = equalize(R * 0.45 + equalize(fbm(n, S(), kmin=3, kmax=300, beta=1.6)) * 0.55) + jag * 1.4

    steel = 1 - smoothstep(0.112, 0.122, Rj)
    L1 = 1 - steel                                       # black-brown magnetite layer
    L2 = smoothstep(0.255, 0.27, f2) * L1                # main rust
    L3 = smoothstep(0.52, 0.535, f3) * L2                # thick flaky scale (top layer)

    # crazing of the thick scale into irregular plates
    pts = random_points(n, 3800, S())
    d, ci = worley(n, pts, k=2)
    edge = warp(d[..., 1] - d[..., 0], band(n, S(), 300, 0.5) * 2.0, band(n, S(), 300, 0.5) * 2.0)
    cidx = ci[..., 0]
    lift = r.uniform(0.0001, 0.0004, len(pts)).astype(F32)[cidx]
    tgx = r.normal(0, 0.01, len(pts)).astype(F32)[cidx]
    tgy = r.normal(0, 0.01, len(pts)).astype(F32)[cidx]
    yy, xx = grid(n)
    sx = pts[:, 0].astype(F32)[cidx]; sy = pts[:, 1].astype(F32)[cidx]
    ox = (xx + 0.5 - sx + n / 2) % n - n / 2
    oy = (yy + 0.5 - sy + n / 2) % n - n / 2
    tilt = (ox * tgx + oy * tgy) * px
    gap = np.exp(-(edge / 1.2) ** 2) * L3 * (0.4 + 0.6 * norm01(band(n, S(), 40, 0.6)))
    # lifted, curled rims along each layer's edge
    rim2 = np.clip(gauss_blur(L2, 1.5) * (1 - gauss_blur(L2, 1.5)) * 4, 0, 1)
    rim3 = np.clip(gauss_blur(L3, 1.5) * (1 - gauss_blur(L3, 1.5)) * 4, 0, 1)

    powder = soft_threshold(fbm(n, S(), kmin=8, kmax=300, beta=1.5), 0.06, 0.25) * L2 * (1 - L3)
    pit = pits(n, r, 12000, sizes=(0.7, 2.4), mask=0.1 + 0.9 * (1 - L2))
    pit = np.clip(pit * 1.4, 0, 1)
    vstreak = aniso_lines(n, S(), k_across=40, k_along=2, angle=math.pi / 2, width=0.8)
    gr1 = band(n, S(), 650, 0.4)
    gr2 = band(n, S(), 260, 0.5)

    # ---------------------------------------------------------------- height
    h = with_slope(fbm(n, S(), kmin=1, kmax=8, beta=3.0), px, 0.004)
    h += L1 * 0.00012 + L2 * 0.00028 + L3 * (0.00022 + lift + tilt)
    h += rim2 * 0.00008 + rim3 * 0.00012
    h -= gap * 0.00025
    h += with_slope(gr1, px, 0.06) * L1 + with_slope(gr2, px, 0.035) * L2
    h -= pit * 0.00045
    h = gauss_blur(h, 0.5)

    # ---------------------------------------------------------------- albedo
    gran = 1 + gr1 * 0.14 + gr2 * 0.1
    lv = norm01(fbm(n, S(), kmin=1.5, kmax=20, beta=2.0))
    tone = np.clip(lv * 0.55 + norm01(band(n, S(), 160, 0.6)) * 0.3 + norm01(gr2) * 0.15 + vstreak * 0.06, 0, 1)
    steel_c = np.array([0.20, 0.195, 0.195], F32) * (1 + fbm(n, S(), kmin=6, kmax=300) * 0.1)[..., None]
    c1 = np.array([0.05, 0.03, 0.02], F32)
    brown = np.array([0.12, 0.048, 0.022], F32)
    orange = np.array([0.255, 0.10, 0.034], F32)
    c2 = brown + (orange - brown) * tone[..., None]
    c3 = np.array([0.30, 0.13, 0.045], F32) * (0.75 + 0.35 * norm01(band(n, S(), 220, 0.6)))[..., None]
    # large-scale age/moisture variation: orange <-> dark chocolate brown, plus black-brown mottling
    age = equalize(fbm(n, S(), kmin=1.5, kmax=10, beta=2.4))
    dk = smoothstep(0.25, 0.95, age)
    dbrown = np.array([0.10, 0.040, 0.020], F32)
    c3 = c3 * (1 - dk[..., None] * 0.72) + dbrown * (dk[..., None] * 0.72)
    c2 = c2 * (1 - dk[..., None] * 0.55) + dbrown * 0.8 * (dk[..., None] * 0.55)
    mott = soft_threshold(fbm(n, S(), kmin=6, kmax=80, beta=1.8), 0.22, 0.5)
    c3 = c3 * (1 - mott[..., None] * 0.45) + c1 * (mott[..., None] * 0.45)
    # hue drift: yellow-ochre (lepidocrocite) <-> red-brown (hematite) at metre scale, plus vertical run-off tint
    hue = equalize(fbm(n, S(), kmin=1.5, kmax=14, beta=2.2) + vstreak * 0.15)
    red = smoothstep(0.55, 1.0, hue)[..., None]
    ochre = smoothstep(0.45, 0.0, hue)[..., None]
    shift_r = np.array([0.80, 0.62, 0.70], F32)
    shift_o = np.array([1.08, 1.16, 1.05], F32)
    c2 = c2 * (1 + (shift_r - 1) * red * 0.8 + (shift_o - 1) * ochre * 0.8)
    c3 = c3 * (1 + (shift_r - 1) * red + (shift_o - 1) * ochre)
    alb = steel_c * steel[..., None] + c1 * (L1 - L2)[..., None] + c2 * (L2 - L3)[..., None] + c3 * L3[..., None]
    alb *= gran[..., None]
    alb = alb * (1 - powder[..., None] * 0.65) + np.array([0.42, 0.18, 0.05], F32) * (powder[..., None] * 0.65)
    alb = alb * (1 - gap[..., None] * 0.8) + np.array([0.03, 0.017, 0.012], F32) * (gap[..., None] * 0.8)
    alb *= (1 + rim3 * 0.12 + rim2 * 0.06)[..., None]
    alb *= (1 - pit * 0.6)[..., None]
    alb = np.clip(alb, 0.012, 0.6)

    rough = 0.83 + tone * 0.05 + powder * 0.08 - (L1 - L2) * 0.05 + gap * 0.04 + gr1 * 0.01
    rough = rough * (1 - steel) + (0.58 + band(n, S(), 100, 0.5) * 0.03) * steel
    rough += pit * 0.1
    rough = np.clip(rough, 0.55, 0.95)
    metal = np.clip(steel - pit * 0.3, 0, 1)

    nrm = normal_from_height(h, px)
    ao = 0.6 + 0.4 * cavity_ao(h, px, radii_m=(0.0015, 0.005, 0.015), weights=(0.4, 0.4, 0.3), gain=0.9)
    orm = np.stack([ao, rough, metal], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean', alb.reshape(-1, 3).mean(0).round(3), 'metal frac %.2f' % float((orm[..., 2] > 0.5).mean()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME)


if __name__ == '__main__':
    main()
