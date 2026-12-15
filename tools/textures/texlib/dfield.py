"""Helpers for non-tiling images (decals, sprites, cookies): smooth random fields, additive metaballs,
capsule trails, anti-aliased iso-contours, inside/outside distances and RGBA/normal writers.

Coordinates: arrays are (h, w) float32, x right, y down, pixel centres at +0.5.
"""
import os
import math
import numpy as np
from scipy import ndimage as ndi
from .core import (F32, fbm, standardize, smoothstep, rng, gauss_blur, normal_from_height, dilate_rgb,
                   lin_to_srgb, to_u8, save_webp, encode_normal, update_manifest, TEX_OUT)


def noise(h, w, seed, kmin=1.0, kmax=None, beta=2.0, stretch=1.0, angle=0.0):
    """Zero-mean unit-std smooth random field of shape (h, w). Frequencies k are in cycles per n pixels,
    where n = max(h, w) rounded up to a multiple of 64."""
    n = int(math.ceil(max(h, w) / 64.0) * 64)
    a = fbm(n, seed, kmin=kmin, kmax=kmax, beta=beta, stretch=stretch, angle=angle)[:h, :w]
    return standardize(a)


def coords(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    return xx + 0.5, yy + 0.5


class Field:
    """Scalar raster with local-window primitives (metaballs, capsule polylines)."""

    def __init__(self, h, w, val=0.0):
        self.h, self.w = h, w
        self.a = np.full((h, w), val, F32)

    def _window(self, x0, x1, y0, y1):
        ix0 = max(int(math.floor(x0)), 0)
        ix1 = min(int(math.ceil(x1)) + 1, self.w)
        iy0 = max(int(math.floor(y0)), 0)
        iy1 = min(int(math.ceil(y1)) + 1, self.h)
        if ix0 >= ix1 or iy0 >= iy1:
            return None
        yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(F32)
        return (slice(iy0, iy1), slice(ix0, ix1)), xx + 0.5, yy + 0.5

    def _apply(self, sl, v, mode):
        t = self.a[sl]
        if mode == 'add':
            t += v
        elif mode == 'max':
            np.maximum(t, v, out=t)
        elif mode == 'min':
            np.minimum(t, v, out=t)
        elif mode == 'sub':
            t -= v
        elif mode == 'mul':
            t *= v

    def blob(self, x, y, rx, ry=None, angle=0.0, amp=1.0, power=2.0, mode='add', reach=3.0):
        """Elliptic gaussian-like metaball: amp * exp(-d^power), d = normalised elliptic distance."""
        ry = rx if ry is None else ry
        R = max(rx, ry) * reach
        wdw = self._window(x - R, x + R, y - R, y + R)
        if wdw is None:
            return
        sl, X, Y = wdw
        c, s = math.cos(angle), math.sin(angle)
        dx, dy = X - x, Y - y
        u = (dx * c + dy * s) / rx
        v = (-dx * s + dy * c) / ry
        d2 = u * u + v * v
        val = np.exp(-d2) if power == 2 else np.exp(-np.power(d2, power / 2.0))
        self._apply(sl, (amp * val).astype(F32), mode)

    def capsule(self, pts, radii, amp=1.0, profile='gauss', mode='add', reach=3.0):
        """Polyline with per-vertex radius (px). profile: gauss exp(-dn^2) | round sqrt(1-dn^2) | cone 1-dn |
        solid (1 inside, 1-px anti-aliased edge). Overlapping segments of one call never double count."""
        P = np.asarray(pts, F32).reshape(-1, 2)
        Rr = np.broadcast_to(np.asarray(radii, F32), (len(P),)).astype(F32)
        if len(P) == 1:
            P = np.vstack([P, P + 1e-3])
            Rr = np.r_[Rr, Rr]
        Rm = float(Rr.max()) * (reach if profile == 'gauss' else 1.0) + 2.0
        x0, y0 = P.min(0) - Rm
        x1, y1 = P.max(0) + Rm
        wdw = self._window(x0, x1, y0, y1)
        if wdw is None:
            return
        sl, X, Y = wdw
        dn = np.full(X.shape, np.inf, F32)
        sd = np.full(X.shape, np.inf, F32)
        for i in range(len(P) - 1):
            ax, ay = P[i]
            bx, by = P[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy + 1e-9
            t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
            d = np.hypot(X - ax - t * dx, Y - ay - t * dy)
            r = Rr[i] + (Rr[i + 1] - Rr[i]) * t
            np.minimum(dn, d / np.maximum(r, 1e-3), out=dn)
            np.minimum(sd, d - r, out=sd)
        if profile == 'gauss':
            val = np.exp(-dn * dn)
        elif profile == 'round':
            val = np.sqrt(np.clip(1 - dn * dn, 0, 1))
        elif profile == 'cone':
            val = np.clip(1 - dn, 0, 1)
        else:
            val = np.clip(0.5 - sd, 0, 1)
        self._apply(sl, (amp * val).astype(F32), mode)


def iso(F, th, width=1.0):
    """Anti-aliased coverage of {F > th}: signed distance estimated as (F - th)/|grad F| (px)."""
    gy, gx = np.gradient(F.astype(F32))
    g = np.hypot(gx, gy)
    d = (F - th) / np.maximum(g, 1e-5)
    return np.clip(0.5 + d / width, 0, 1).astype(F32)


def inner_dist(mask, th=0.5):
    return ndi.distance_transform_edt(mask > th).astype(F32)


def outer_dist(mask, th=0.5):
    return ndi.distance_transform_edt(mask <= th).astype(F32)


def blur(a, sigma):
    """Non-wrapping gaussian blur (zero outside)."""
    if sigma <= 0:
        return a.astype(F32)
    return ndi.gaussian_filter(a.astype(F32), sigma, mode='constant').astype(F32)


def blur_dir_nw(a, sigma_along, sigma_across, angle):
    """Anisotropic blur via rotate-free separable approach for axis-aligned angles (0 or pi/2), else
    falls back to an FFT blur on a zero-padded canvas."""
    from .core import blur_dir
    h, w = a.shape
    p = int(3 * max(sigma_along, sigma_across)) + 2
    big = np.zeros((h + 2 * p, w + 2 * p), F32)
    big[p:p + h, p:p + w] = a
    n = max(big.shape)
    sq = np.zeros((n, n), F32)
    sq[:big.shape[0], :big.shape[1]] = big
    out = blur_dir(sq, sigma_along, sigma_across, angle)
    return out[p:p + h, p:p + w].astype(F32)


def save_decal(name, rgb_lin, alpha, height_m, size_m, q=90, qn=95, normal=None):
    """decals/<name>.webp (RGBA, sRGB colour, straight alpha with colour bled under transparent pixels)
    and decals/<name>_n.webp (tangent normal, OpenGL). size_m = (w, h) metres. Updates manifest.decals."""
    h, w = alpha.shape
    px_m = size_m[0] / w
    rgb = dilate_rgb(np.clip(rgb_lin, 0, 1), alpha, thresh=0.01, wrap=False)
    a8 = to_u8(lin_to_srgb(rgb), seed=11)
    a8 = np.concatenate([a8, to_u8(np.clip(alpha, 0, 1), seed=12)[..., None]], -1)
    d = os.path.join(TEX_OUT, 'decals')
    s1 = save_webp(a8, os.path.join(d, f'{name}.webp'), quality=q)
    if normal is None:
        normal = normal_from_height(height_m.astype(F32), px_m)
    s2 = save_webp(encode_normal(normal), os.path.join(d, f'{name}_n.webp'), quality=qn)
    entry = {'albedo': f'decals/{name}.webp', 'normal': f'decals/{name}_n.webp',
             'size_m': [round(float(size_m[0]), 4), round(float(size_m[1]), 4)]}
    update_manifest('decals', name, entry)
    return entry, (s1, s2)
