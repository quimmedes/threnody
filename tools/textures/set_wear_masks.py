"""wear_masks — single linear RGBA mask texture (2 m tile), stored in the manifest 'albedo' field.
R = paint chips / edge damage: a continuous, equalised field whose iso-contours are ragged chip outlines at every
    level (the engine thresholds it against the vertex edge mask, so chips grow as edge-ness increases)
G = large-scale grime / stain pattern (mean ≈ 0.5; engine samples it at uv*0.25 = 4 m period)
B = vertical run-off streaks (sources with fading tails, tile vertically)
A = fine scratch lines (sparse)"""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *
from texlib.features import scratches

NAME, N, SIZE = 'wear_masks', 2048, 2.0


def chips(n, r):
    S = lambda: int(r.integers(1 << 30))
    # clustering (where damage concentrates) + mid-scale chip blobs + jagged fine edges
    base = fbm(n, S(), kmin=3, kmax=40, beta=2.0)
    mid = fbm(n, S(), kmin=20, kmax=300, beta=1.5)
    # polygonal fracture plateaus: random value per Voronoi cell
    pts = random_points(n, 22000, S())
    d, idx = worley(n, pts, k=1)
    cellv = r.random(len(pts)).astype(F32)[idx[..., 0]]
    cellv = warp(cellv, band(n, S(), 300, 0.5) * 1.2, band(n, S(), 300, 0.5) * 1.2, order=0)
    fine = band(n, S(), 500, 0.5)
    f = base * 0.9 + mid * 0.55 + (cellv - 0.5) * 1.1 + fine * 0.18
    f = warp(f, band(n, S(), 220, 0.5) * 2.0, band(n, S(), 220, 0.5) * 2.0)
    return equalize(f)


def grime(n, r):
    S = lambda: int(r.integers(1 << 30))
    g = fbm(n, S(), kmin=1, kmax=24, beta=2.2) * 0.65
    g += fbm(n, S(), kmin=8, kmax=160, beta=1.8) * 0.3
    st = warp(fbm(n, S(), kmin=2, kmax=30, beta=2.0), band(n, S(), 20, 0.5) * 18, band(n, S(), 20, 0.5) * 18)
    t = cover(st, 0.18)
    g += smoothstep(t - 0.05, t + 0.05, st) * 0.5 + np.exp(-((st - t) / 0.06) ** 2) * 0.35   # stains with tide lines
    blot = soft_threshold(fbm(n, S(), kmin=4, kmax=60, beta=1.7), 0.08, 0.3)
    g += blot * 0.45
    g = standardize(g)
    return np.clip(0.5 + g * 0.2, 0, 1)


def runoff(n, r):
    """Vertical run-off streaks with sources (tile in y; streaks run downward = +row)."""
    c = Canvas(n, pad=160, combine='max')
    for _ in range(260):
        x, y = r.uniform(0, n, 2)
        L = math.exp(r.uniform(math.log(60), math.log(1500)))
        w = math.exp(r.uniform(math.log(1.5), math.log(28)))
        m = max(3, int(L / 12))
        t = np.linspace(0, 1, m)
        ys = y + t * L
        xs = x + np.cumsum(r.normal(0, 0.35, m)) + np.sin(t * r.uniform(1, 6) + r.uniform(0, 6)) * r.uniform(0, 2)
        # strongest just below the source, fading with noise; width spreads a little
        val = (smoothstep(0.0, 0.25, t) * (1 - t) ** r.uniform(0.5, 1.6)) * r.uniform(0.3, 1.0)
        val *= 0.75 + 0.25 * np.sin(t * r.uniform(5, 20) + r.uniform(0, 6))
        rad = w * (0.55 + 0.6 * t)
        c.polyline(np.c_[xs, ys], rad, value=val, profile='gauss')
    s = c.fold()
    s = blur_dir(s, 6.0, 0.8, math.pi / 2)  # soften along y
    tex = aniso_lines(n, int(r.integers(1 << 30)), k_across=220, k_along=3, angle=math.pi / 2, width=0.6)
    tex2 = aniso_lines(n, int(r.integers(1 << 30)), k_across=40, k_along=2, angle=math.pi / 2, width=0.8)
    s = s * (0.75 + 0.25 * np.clip(tex * 0.5 + 0.5, 0, 1)) + np.clip(tex2, 0, None) * 0.08
    return np.clip(s / np.quantile(s, 0.995), 0, 1)


def build(seed=4404):
    n = N
    r = rng(seed)
    R = chips(n, r)
    G = grime(n, r)
    B = runoff(n, r)
    centers = r.uniform(0, n, (6, 2))
    A = np.maximum(scratches(n, r, 900, length=(15, 350), width=(0.35, 0.9), value=(0.35, 1.0)),
                   scratches(n, r, 700, length=(8, 60), width=(0.3, 0.7), angle=r.uniform(0, math.pi), angle_jitter=0.4,
                             value=(0.3, 0.8), centers=centers, spread=110))
    A = np.clip(A, 0, 1)
    return np.stack([R, G, B, A], -1).astype(F32)


def main():
    m = build()
    d = os.path.join(TEX_OUT, NAME)
    u8 = to_u8(m, dither=False)
    lossless = '--lossy' not in sys.argv
    size = save_webp(u8, os.path.join(d, 'albedo.webp'), quality=100 if lossless else 95, lossless=lossless, exact=True)
    update_manifest('sets', NAME, {'albedo': f'{NAME}/albedo.webp', 'size_m': SIZE})
    log(NAME, 'means R,G,B,A', m.reshape(-1, 4).mean(0).round(3), 'bytes', size, 'lossless' if lossless else 'lossy')
    if '--nopreview' not in sys.argv:
        from PIL import Image
        from texlib.preview import tile2, _fit, _u8, _label
        im = np.asarray(Image.open(os.path.join(d, 'albedo.webp'))).astype(F32) / 255
        panels = []
        for i, lab in enumerate(['R chips', 'G grime', 'B runoff', 'A scratch']):
            panels.append(_label(_u8(_fit(tile2(np.repeat(im[..., i:i + 1], 3, -1)), 768)), lab))
        # chip mask at three thresholds (what the engine produces for edge = 0.9 / 0.6 / 0.35)
        thr = []
        for e in (0.9, 0.6, 0.35):
            w = smoothstep(0.35, 0.75, e * 0.75 * 1.4 + im[..., 0] * 0.55 - 0.32)
            thr.append(w[:768, :768])
        panels.append(_label(_u8(np.stack(thr, -1)), 'chips e .9 .6 .35'))
        sheet = np.concatenate([np.concatenate(panels[:3], 1), np.concatenate(panels[3:] + [np.zeros_like(panels[0])], 1)], 0)
        Image.fromarray(sheet).save(os.path.join(PREVIEW_OUT, f'{NAME}_sheet.png'))


if __name__ == '__main__':
    main()
