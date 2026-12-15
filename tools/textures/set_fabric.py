"""fabric — TINTABLE ribbed rubberised technical fabric (undersuit) (1024², 0.25 m tile, 0.24 mm/px).
Raised rounded ribs (25 per tile = 10 mm pitch) running along U, a fine plain weave with a ripstop grid visible in
the grooves under the coating, compression creases (soft folds with sharper crease lines), worn rib tops,
stress-whitening on creases and dirt in grooves. Albedo neutral grey (mean ≈ 0.45), value-only."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *

NAME, N, SIZE = 'fabric', 1024, 0.25
RIBS, THREADS, RIP = 25, 256, 40


def build(seed=11111):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    yy, xx = grid(n)
    xc, yc = xx + 0.5, yy + 0.5

    # creases first (they displace the ribs a little)
    cr1 = aniso_lines(n, S(), k_across=9, k_along=2.5, angle=math.pi / 2 + r.normal(0, 0.25), width=0.6)
    cr2 = aniso_lines(n, S(), k_across=16, k_along=3, angle=math.pi / 2 + 0.7, width=0.6)
    fold = cr1 * 0.7 + cr2 * 0.45 + fbm(n, S(), kmin=1, kmax=4, beta=2.5) * 0.4
    crease_line = np.exp(-(cr1 / 0.12) ** 2) * 0.8 + np.exp(-(cr2 / 0.1) ** 2) * 0.5
    crease_line *= soft_threshold(fbm(n, S(), kmin=1, kmax=6), 0.5, 0.8)
    dy = gauss_blur(fold, 12.0) * 1.1

    # ribs along U (horizontal stripes)
    pr = n / RIBS
    v = np.mod(yc + dy, pr) / pr                 # 0..1 within a rib period
    rib = np.clip(1 - ((v - 0.5) / 0.33) ** 2, 0, 1) ** 0.5   # rounded rib ~66% of the period
    groove = 1 - smoothstep(0.0, 0.25, rib)
    # weave visible mostly in grooves
    pt = n / THREADS
    wx_ = np.sin(2 * math.pi * xc / pt)
    wy_ = np.sin(2 * math.pi * (yc + dy) / pt)
    weave = wx_ * wy_                            # plain-weave checker of bumps
    weave = weave + 0.35 * np.sin(2 * math.pi * xc / pt * 2) * 0.0
    prip = n / RIP
    rip = np.maximum(np.exp(-((np.mod(xc, prip) - prip / 2) / 0.9) ** 2), np.exp(-((np.mod(yc + dy, prip) - prip / 2) / 0.9) ** 2))
    tex = band(n, S(), 300, 0.5)

    h = rib * 0.0011
    h += (weave * 0.00006 + rip * 0.00008) * (0.35 + 0.65 * groove)
    h += with_slope(tex, px, 0.01)
    h += with_slope(fold, px, 0.05)
    h -= crease_line * 0.00012
    h = gauss_blur(h, 0.6)

    top = smoothstep(0.75, 1.0, rib)
    wear = soft_threshold(fbm(n, S(), kmin=1.5, kmax=10), 0.4, 0.8)
    dirt = groove * (0.5 + 0.5 * norm01(fbm(n, S(), kmin=3, kmax=60)))
    val = 1 + fbm(n, S(), kmin=2, kmax=40) * 0.04 + tex * 0.02
    val += top * wear * 0.18 + crease_line * 0.2
    val -= dirt * 0.22 + rip * groove * 0.05
    val += weave * groove * 0.04
    alb = np.clip(val * (0.45 / float(val.mean())), 0.18, 0.9)

    rough = 0.72 + groove * 0.1 - top * wear * 0.14 + crease_line * 0.06 + tex * 0.02
    rough = np.clip(rough, 0.5, 0.92)
    nrm = normal_from_height(h, px)
    ao = 0.7 + 0.3 * cavity_ao(h, px, radii_m=(0.0006, 0.002), weights=(0.6, 0.5), gain=0.9)
    orm = np.stack([ao, rough, np.zeros_like(rough)], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean %.3f' % float(alb.mean()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME, tint=(0.06, 0.064, 0.06))


if __name__ == '__main__':
    main()
