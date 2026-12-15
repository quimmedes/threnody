"""plastic — TINTABLE dark composite housings (1024², 1 m tile).
Moulded stipple (spark-eroded texture), faint flow/swirl marks, stress-whitened scratches and scuff clusters,
greasy smudges (smoother), a few dings. Albedo neutral grey (mean ≈ 0.45), value-only. Metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches

NAME, N, SIZE = 'plastic', 1024, 1.0


def build(seed=12121):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    st1 = band(n, S(), 250, 0.4)
    st2 = band(n, S(), 160, 0.5)
    flow = warp(fbm(n, S(), kmin=2, kmax=20, beta=2.0), band(n, S(), 6, 0.5) * 40, band(n, S(), 6, 0.5) * 40)
    scr = scratches(n, r, 500, length=(8, 160), width=(0.35, 0.9), value=(0.3, 1.0))
    cen = r.uniform(0, n, (5, 2))
    scuff = scratches(n, r, 600, length=(4, 30), width=(0.3, 0.7), angle=r.uniform(0, math.pi), angle_jitter=0.3,
                      value=(0.2, 0.7), centers=cen, spread=40, seg=5)
    grease = soft_threshold(warp(fbm(n, S(), kmin=2, kmax=30), band(n, S(), 20, 0.5) * 10, band(n, S(), 20, 0.5) * 10), 0.18, 1.3)
    h = with_slope(st1, px, 0.11) + with_slope(st2, px, 0.04) + with_slope(fbm(n, S(), kmin=1, kmax=6, beta=3), px, 0.003)
    h -= scr * 0.00004 + scuff * 0.00002
    for _ in range(10):
        cx, cy = r.uniform(0, n, 2)
        rad = r.uniform(2, 6)
        idx, dx, dy = window(n, cx, cy, rad * 3)
        h[idx] -= r.uniform(0.0001, 0.0003) * np.exp(-(dx * dx + dy * dy) / (2 * rad * rad))
    val = 1 + flow * 0.035 + st2 * 0.015 + fbm(n, S(), kmin=2, kmax=60) * 0.025
    val += scr * 0.45 + scuff * 0.3
    val -= grease * 0.06
    alb = np.clip(val * (0.45 / float(val.mean())), 0.25, 0.95)
    polish = norm01(fbm(n, S(), kmin=1, kmax=5, beta=2.5))
    rough = 0.52 + st1 * 0.03 + flow * 0.02 + scr * 0.15 + scuff * 0.12 - grease * 0.08 - polish * 0.08
    rough = np.clip(rough, 0.3, 0.75)
    nrm = normal_from_height(h, px)
    ao = 0.85 + 0.15 * cavity_ao(h, px, radii_m=(0.0015, 0.005), weights=(0.6, 0.4), gain=0.7)
    orm = np.stack([ao, rough, np.zeros_like(rough)], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean %.3f' % float(alb.mean()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME, tint=(0.1, 0.106, 0.1))


if __name__ == '__main__':
    main()
