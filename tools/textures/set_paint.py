"""paint — TINTABLE industrial paint over steel (2048², 2 m tile).
Albedo: neutral grey, linear mean ≈ 0.45, value-only variation (roller strokes & lap marks, sags, water-stain
tide lines, faded/chalky patches, touched-up old chips, mottling, contamination specks).
Normal/height: orange peel + roller stipple, shallow dents & dings, paint-edge ridges around repainted chips,
sag beads, lap ridges.  ORM: R cavity AO, G roughness 0.45–0.7, B metal 0."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *

NAME, N, SIZE = 'paint', 2048, 2.0


def roller_bands(n, r):
    """Vertical roller strokes (~22 cm) with wobbling boundaries. Returns (band_id, lap, along_noise)."""
    yy, xx = grid(n)
    count = 9
    bw = n / count
    bounds = np.sort((np.arange(count) + 0.5 + r.uniform(-0.22, 0.22, count)) * bw) % n
    bounds.sort()
    wob = fbm(n, int(r.integers(1 << 30)), kmin=1, kmax=6, beta=2.0, stretch=6.0, angle=math.pi / 2) * 9.0
    wob += band(n, int(r.integers(1 << 30)), 18, 0.5, stretch=4, angle=math.pi / 2) * 1.5
    xw = np.mod(xx + 0.5 + wob, n)
    idx = np.searchsorted(bounds, xw) % count
    # distance to nearest boundary (wrap)
    d = np.abs(xw[..., None] - bounds[None, None, :])
    d = np.minimum(d, n - d).min(-1)
    return idx, d, xw


def build(seed=1101):
    n, px = N, SIZE / N
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    yy, xx = grid(n)

    # ------------------------------------------------------------------ roller strokes
    bid, dbound, xw = roller_bands(n, r)
    nb = int(bid.max()) + 1
    band_val = r.normal(0, 0.022, nb).astype(F32)
    # paint load varies along each stroke: per-band 1D variation along y (features elongated along x)
    prof = fbm(n, S(), kmin=1, kmax=6, beta=2.0, stretch=60.0, angle=0.0)
    along = np.zeros((n, n), F32)
    for b in range(nb):
        m = bid == b
        along[m] = np.roll(prof, int(r.integers(n)), 0)[m] * 0.016
    # soft stroke edges (overlap zone ~3 cm)
    bandfield = blur_dir(band_val[bid] + along, 16.0, 0.6, 0.0)
    lap = np.exp(-(dbound / 10.0) ** 2).astype(F32)          # lap-mark overlap (thicker paint)
    lap *= 0.5 + 0.5 * norm01(fbm(n, S(), kmin=2, kmax=20))
    roll_streak = aniso_lines(n, S(), k_across=160, k_along=6, angle=math.pi / 2, width=0.7)

    # ------------------------------------------------------------------ height components (metres)
    wav = with_slope(fbm(n, S(), kmin=1, kmax=10, beta=3.0), px, 0.004)
    peel = with_slope(band(n, S(), 300, 0.35), px, 0.032)
    stip = with_slope(band(n, S(), 620, 0.30, stretch=1.6, angle=math.pi / 2), px, 0.026)
    h = wav + peel + stip
    h += lap * 0.00004 + gauss_blur(roll_streak, 1.0) * 0.000006

    # dents (shallow, large) and dings (small, with a raised rim)
    dent = np.zeros((n, n), F32)
    for _ in range(11):
        cx, cy = r.uniform(0, n, 2)
        rad = r.uniform(0.03, 0.14) / px
        depth = rad * px * r.uniform(0.006, 0.02)
        el = r.uniform(0.6, 1.0); a = r.uniform(0, math.pi)
        idx, dxp, dyp = window(n, cx, cy, min(rad * 1.6, n / 2 - 2))
        u = dxp * math.cos(a) + dyp * math.sin(a); v = (-dxp * math.sin(a) + dyp * math.cos(a)) / el
        dent[idx] -= depth * np.exp(-(u * u + v * v) / (2 * (rad * 0.5) ** 2))
    for _ in range(40):
        cx, cy = r.uniform(0, n, 2)
        rad = r.uniform(2.0, 7.0)
        depth = r.uniform(0.00008, 0.0003)
        idx, dxp, dyp = window(n, cx, cy, rad * 3)
        d2 = (dxp * dxp + dyp * dyp) / (rad * rad)
        dent[idx] += (-depth * np.exp(-d2 * 1.6) + depth * 0.35 * np.exp(-(np.sqrt(d2) - 1.3) ** 2 * 6))
    h += dent

    # old chips that were painted over (touch-up patches with paint-edge ridges)
    cluster = soft_threshold(fbm(n, S(), kmin=2, kmax=12), 0.22, 0.4)
    chipf = fbm(n, S(), kmin=12, kmax=420, beta=1.3)
    chipf = warp(chipf, band(n, S(), 140, 0.6) * 3, band(n, S(), 140, 0.6) * 3)
    chip = smoothstep(2.05, 2.25, chipf + cluster * 1.25)
    chip_s = gauss_blur(chip, 1.6)
    ridge = np.clip(chip_s * (1 - chip_s) * 4, 0, 1)
    h += -0.00006 * chip_s + 0.000035 * ridge
    # larger touch-up patches (brushed-on, roughly rectangular-ish blobs)
    patch = soft_threshold(warp(fbm(n, S(), kmin=3, kmax=30, beta=2.2), band(n, S(), 40, 0.5) * 8, band(n, S(), 40, 0.5) * 8), 0.06, 0.08)
    patch_ridge = np.clip(gauss_blur(patch, 2.0) * (1 - gauss_blur(patch, 2.0)) * 4, 0, 1)
    h += 0.00003 * patch_ridge + 0.00001 * patch

    # sags / drips: rows of runs with beads at the bottom
    sagc = Canvas(n, pad=200, combine='max')
    sag_rows = 9
    for _ in range(sag_rows):
        x0, y0 = r.uniform(0, n, 2)
        k = int(r.integers(2, 7))
        x = x0
        for j in range(k):
            x += r.uniform(10, 45)
            L = r.uniform(18, 120)
            w = r.uniform(2.0, 4.5)
            m = max(4, int(L / 4))
            ys_ = y0 + np.linspace(0, L, m)
            xs_ = x + np.cumsum(r.normal(0, 0.25, m))
            rad = np.linspace(w * 0.75, w, m)
            rad[-1] = w * 1.35
            sagc.polyline(np.c_[xs_, ys_], rad, value=1.0, profile='round')
            sagc.disc(xs_[-1], ys_[-1] + w * 0.3, w * 1.45, value=1.0, profile='round')
        # the sag curtain lip linking the runs
        sagc.polyline(np.c_[np.linspace(x0, x + 6, 12), y0 + r.normal(0, 1.0, 12)], 3.0, value=0.6, profile='round')
    sag = sagc.fold()
    h += sag * 0.00018

    # contamination specks (dust/grit trapped in the paint)
    spk = splat_points(n, r.uniform(0, n, 900), r.uniform(0, n, 900), r.uniform(0.5, 1.0, 900))
    spk = gauss_blur(spk, 0.7)
    spk = np.clip(spk / (spk.max() + 1e-9) * 3, 0, 1)
    h += spk * 0.00004

    # ------------------------------------------------------------------ albedo value (multiplicative around 1)
    val = np.ones((n, n), F32)
    val += bandfield
    val -= lap * 0.028
    val += roll_streak * 0.009
    val += fbm(n, S(), kmin=2, kmax=60, beta=2.2) * 0.03           # mottling
    val += band(n, S(), 90, 0.6) * 0.012
    fade = soft_threshold(warp(fbm(n, S(), kmin=1.5, kmax=10), band(n, S(), 12, 0.5) * 30, band(n, S(), 12, 0.5) * 30), 0.3, 0.6)
    val += fade * 0.085
    # water stains with darker tide lines
    st = warp(fbm(n, S(), kmin=3, kmax=40, beta=2.0), band(n, S(), 50, 0.6) * 6, band(n, S(), 50, 0.6) * 6)
    t1 = cover(st, 0.10)
    stain_in = smoothstep(t1 - 0.03, t1 + 0.03, st)
    tide = np.exp(-((st - t1) / 0.05) ** 2).astype(F32)
    t2 = cover(st, 0.05)
    tide2 = np.exp(-((st - t2) / 0.035) ** 2).astype(F32) * 0.7
    val -= stain_in * 0.035 + (tide + tide2) * 0.08
    # vertical weathering streaks (faint)
    wstreak = aniso_lines(n, S(), k_across=60, k_along=3, angle=math.pi / 2, width=0.8)
    val -= np.clip(wstreak, 0, None) * 0.012
    val += chip_s * 0.05 + chip_s * band(n, S(), 30, 0.5) * 0.04
    val += patch * 0.06
    val -= sag * 0.03
    val -= spk * 0.12
    val += band(n, S(), 700, 0.4) * 0.006
    alb = val * (0.45 / float(val.mean()))
    alb = np.clip(alb, 0.30, 0.62)

    # ------------------------------------------------------------------ roughness
    rough = 0.56 + fbm(n, S(), kmin=2, kmax=40, beta=2.0) * 0.025
    rough += fade * 0.08 + stain_in * 0.04 + (tide + tide2) * 0.03
    rough -= sag * 0.08 + lap * 0.03 + chip_s * 0.05 + patch * 0.06
    rough += np.clip(wstreak, 0, None) * 0.015
    rough += band(n, S(), 500, 0.5) * 0.012
    # occasional polished/handled zones
    pol = soft_threshold(fbm(n, S(), kmin=2, kmax=14), 0.08, 0.5)
    rough -= pol * 0.06
    rough = np.clip(rough, 0.45, 0.70)

    # ------------------------------------------------------------------ outputs
    nrm = normal_from_height(h, px)
    ao = cavity_ao(h, px, radii_m=(0.002, 0.01), weights=(0.6, 0.4), gain=0.6)
    ao = 0.86 + 0.14 * ao
    orm = np.stack([ao, rough, np.zeros_like(rough)], -1)
    return alb.astype(F32), nrm, orm, h


def main():
    alb, nrm, orm, h = build()
    entry, sizes = write_set(NAME, alb, nrm, orm, height=h, size_m=SIZE)
    log(NAME, 'albedo mean(linear)=%.3f' % float(alb.mean()), 'rough %.2f..%.2f' % (orm[..., 1].min(), orm[..., 1].max()), sizes)
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.contact_sheet(NAME, tint=(0.44, 0.47, 0.42))


if __name__ == '__main__':
    main()
