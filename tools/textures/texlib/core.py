"""THRENODY procedural texture core library.

Everything here is periodic (tileable) by construction:
  * spectral synthesis (white noise filtered in the frequency domain of a periodic grid)
  * wrap-mode filters / map_coordinates(mode='grid-wrap') domain warping
  * periodic Worley noise (cKDTree with boxsize)
  * a wrap-around stroke Canvas (padded raster folded back onto the torus)
All randomness is seeded -> deterministic output.

Conventions
  * arrays are float32, shape (rows, cols) = (y, x); pixel (i, j) has its centre at (x=j+0.5, y=i+0.5)
  * "k" frequencies are in cycles per tile
  * heights are in metres; normal maps are tangent space, OpenGL (+Y = up in the image)
"""
import os
import json
import math
import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from PIL import Image

F32 = np.float32
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
TEX_OUT = os.path.join(ROOT, 'public', 'assets', 'textures')
PREVIEW_OUT = os.path.join(ROOT, 'previews', 'textures')
MANIFEST = os.path.join(TEX_OUT, 'manifest.json')


def rng(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------ basic math
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(F32)


def lerp(a, b, t):
    return a + (b - a) * t


def norm01(a):
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo + 1e-12)).astype(F32)


def standardize(a):
    a = a - a.mean()
    return (a / (a.std() + 1e-12)).astype(F32)


def equalize(a):
    """Rank transform -> uniformly distributed values in [0,1] (keeps spatial structure).
    With an equalized field, thresholding at t covers exactly (1-t) of the area."""
    flat = a.ravel()
    order = np.argsort(flat, kind='stable')
    out = np.empty(flat.size, F32)
    out[order] = np.linspace(0.0, 1.0, flat.size, dtype=F32)
    return out.reshape(a.shape)


def cover(a, frac):
    """Threshold value t such that (a > t) covers `frac` of the area."""
    return float(np.quantile(a, 1.0 - frac))


def soft_threshold(a, frac, softness):
    """Mask covering ~frac of the area, with a smooth ramp of width `softness` (in units of a's std)."""
    t = cover(a, frac)
    s = softness * float(a.std())
    return smoothstep(t - s, t + s, a)


# ------------------------------------------------------------------------------- spectral noise
_FREQ = {}


def freqs(n):
    if n not in _FREQ:
        ky = (sfft.fftfreq(n) * n).astype(F32)[:, None]
        kx = (sfft.rfftfreq(n) * n).astype(F32)[None, :]
        _FREQ[n] = (kx, ky)
    return _FREQ[n]


def white(n, seed):
    return rng(seed).standard_normal((n, n), dtype=F32)


def _kmag(n, stretch=1.0, angle=0.0):
    kx, ky = freqs(n)
    if stretch == 1.0:
        return np.sqrt(kx * kx + ky * ky)
    c, s = math.cos(angle), math.sin(angle)
    # image y axis points down; use a mathematical angle with +y up
    a = kx * c - ky * s          # frequency component along the feature direction
    b = kx * s + ky * c
    return np.sqrt((a * stretch) ** 2 + b * b)


def spectral(n, seed, amp, src=None):
    """Filter periodic white noise (or `src`) with amplitude spectrum `amp` (rfft layout)."""
    W = sfft.rfft2(white(n, seed) if src is None else src.astype(F32), workers=2)
    amp = np.asarray(amp, F32).copy()
    amp[0, 0] = 0.0
    out = sfft.irfft2(W * amp, s=(n, n), workers=2).astype(F32)
    return standardize(out)


def fbm(n, seed, kmin=1.0, kmax=None, beta=2.0, stretch=1.0, angle=0.0):
    """Periodic fractal noise, power ~ k^-beta, band-limited to [kmin, kmax] cycles/tile.
    stretch > 1 elongates features along `angle` (radians, 0 = +x, ccw, image-up = +y).
    Returns zero-mean, unit-std float32."""
    kmax = kmax or n / 2
    k = np.maximum(_kmag(n, stretch, angle), 1e-3)
    amp = k ** (-beta / 2.0) * (1.0 - np.exp(-(k / kmin) ** 4)) * np.exp(-(k / kmax) ** 2)
    return spectral(n, seed, amp)


def band(n, seed, k0, width=0.45, stretch=1.0, angle=0.0):
    """Periodic band-pass noise centred at k0 cycles/tile (log-gaussian band, width in octaves-ish)."""
    k = np.maximum(_kmag(n, stretch, angle), 1e-3)
    amp = np.exp(-0.5 * (np.log2(k / k0) / width) ** 2)
    return spectral(n, seed, amp)


def aniso_lines(n, seed, k_across, k_along, angle=0.0, width=0.6):
    """Streaky noise: band-pass across the streak direction (k_across), low-pass along it (k_along).
    angle = streak direction (0 = horizontal streaks)."""
    kx, ky = freqs(n)
    c, s = math.cos(angle), math.sin(angle)
    a = np.abs(kx * c - ky * s)  # along
    b = np.abs(kx * s + ky * c)  # across
    bb = np.maximum(b, 1e-3)
    amp = np.exp(-0.5 * (np.log2(bb / k_across) / width) ** 2) * np.exp(-(a / k_along) ** 2)
    return spectral(n, seed, amp)


def gauss_blur(a, sigma):
    """Wrap-around gaussian blur (FFT for large sigma)."""
    if sigma <= 0:
        return a.astype(F32)
    if sigma < 6:
        return ndi.gaussian_filter(a.astype(F32), sigma, mode='wrap').astype(F32)
    n0, n1 = a.shape
    ky = (sfft.fftfreq(n0)).astype(F32)[:, None]
    kx = (sfft.rfftfreq(n1)).astype(F32)[None, :]
    G = np.exp(-2.0 * (math.pi * sigma) ** 2 * (kx * kx + ky * ky)).astype(F32)
    return sfft.irfft2(sfft.rfft2(a.astype(F32), workers=2) * G, s=a.shape, workers=2).astype(F32)


def blur_dir(a, sigma_along, sigma_across, angle):
    """Anisotropic gaussian blur (periodic, via FFT), long axis along `angle`."""
    n0, n1 = a.shape
    ky = (sfft.fftfreq(n0)).astype(F32)[:, None]
    kx = (sfft.rfftfreq(n1)).astype(F32)[None, :]
    c, s = math.cos(angle), math.sin(angle)
    fa = kx * c - ky * s
    fb = kx * s + ky * c
    G = np.exp(-2.0 * math.pi ** 2 * ((sigma_along * fa) ** 2 + (sigma_across * fb) ** 2)).astype(F32)
    return sfft.irfft2(sfft.rfft2(a.astype(F32), workers=2) * G, s=a.shape, workers=2).astype(F32)


_GRID = {}


def grid(n):
    if n not in _GRID:
        yy, xx = np.mgrid[0:n, 0:n].astype(F32)
        _GRID[n] = (yy, xx)
    return _GRID[n]


def warp(img, dx, dy, order=1):
    """Sample img at (x+dx, y+dy) with wrap (dx, dy in pixels)."""
    n0, n1 = img.shape
    yy, xx = grid(n0) if n0 == n1 else np.mgrid[0:n0, 0:n1].astype(F32)
    out = ndi.map_coordinates(img.astype(F32), [yy + dy, xx + dx], order=order, mode='grid-wrap', prefilter=order > 1)
    return out.astype(F32)


def sample_wrap(img, x, y, order=1):
    """Sample img at arbitrary pixel coordinates (arrays) with wrap."""
    return ndi.map_coordinates(img.astype(F32), [y, x], order=order, mode='grid-wrap', prefilter=order > 1).astype(F32)


def resize_wrap(img, n_out, order=3):
    """Periodic resample of a square tile to n_out x n_out (keeps tiling)."""
    n = img.shape[0]
    s = n / n_out
    c = (np.arange(n_out, dtype=F32) + 0.5) * s - 0.5
    yy, xx = np.meshgrid(c, c, indexing='ij')
    if img.ndim == 2:
        return ndi.map_coordinates(img.astype(F32), [yy, xx], order=order, mode='grid-wrap').astype(F32)
    return np.stack([resize_wrap(img[..., i], n_out, order) for i in range(img.shape[2])], -1)


def downsample(img, f):
    """Box downsample by integer factor (exact for tiles: keeps periodicity)."""
    if f == 1:
        return img
    n0, n1 = img.shape[:2]
    sh = (n0 // f, f, n1 // f, f) + img.shape[2:]
    return img.reshape(sh).mean(axis=(1, 3)).astype(F32)


# ---------------------------------------------------------------------------------- cellular
def jitter_points(n, count, seed, jitter=0.9):
    """~count points on a jittered grid inside [0,n)^2 (x, y)."""
    m = max(1, int(round(math.sqrt(count))))
    r = rng(seed)
    cell = n / m
    gy, gx = np.mgrid[0:m, 0:m].astype(np.float64)
    x = (gx + 0.5 + (r.random((m, m)) - 0.5) * jitter) * cell
    y = (gy + 0.5 + (r.random((m, m)) - 0.5) * jitter) * cell
    return np.mod(np.c_[x.ravel(), y.ravel()], n)


def random_points(n, count, seed):
    return rng(seed).random((count, 2)) * n


def worley(n, pts, k=2, sx=1.0, sy=1.0, workers=2):
    """Periodic Worley distances. pts: (m,2) array of (x,y) in [0,n). Coordinates are scaled by (sx, sy)
    before measuring distance (anisotropic cells). Returns (dists (n,n,k) in pixels of the scaled space, idx)."""
    bx, by = n * sx, n * sy
    P = np.c_[np.mod(pts[:, 0], n) * sx, np.mod(pts[:, 1], n) * sy]
    P[:, 0] = np.minimum(P[:, 0], np.nextafter(bx, 0))
    P[:, 1] = np.minimum(P[:, 1], np.nextafter(by, 0))
    tree = cKDTree(P, boxsize=[bx, by])
    yy, xx = grid(n)
    Q = np.c_[((xx.ravel() + 0.5) * sx) % bx, ((yy.ravel() + 0.5) * sy) % by]
    d, i = tree.query(Q, k=k, workers=workers)
    if k == 1:
        d = d[:, None]
        i = i[:, None]
    return d.reshape(n, n, k).astype(F32), i.reshape(n, n, k)


# ------------------------------------------------------------------------------ stroke canvas
class Canvas:
    """Wrap-around raster for strokes / stamps. Draw in tile coordinates (x right, y down, pixels),
    anything spilling over the border lands in the padding and is folded back by fold()."""

    def __init__(self, n, pad=128, combine='max'):
        self.n, self.p, self.combine = n, pad, combine
        self.a = np.zeros((n + 2 * pad, n + 2 * pad), F32)

    def _put(self, iy0, ix0, v):
        sl = self.a[iy0:iy0 + v.shape[0], ix0:ix0 + v.shape[1]]
        if self.combine == 'max':
            np.maximum(sl, v, out=sl)
        else:
            sl += v

    def polyline(self, pts, radii, value=1.0, profile='flat', soft=1.0):
        """pts: (m,2) (x,y) pixel coords (continuous), radii: scalar or (m,) half-widths in px.
        profile: flat (anti-aliased solid), cone (V-groove 1->0), round (half cylinder), gauss (sigma=r)."""
        pts = np.asarray(pts, np.float64)
        radii = np.broadcast_to(np.asarray(radii, np.float64), (len(pts),))
        values = np.broadcast_to(np.asarray(value, np.float64), (len(pts),))
        i = 0
        CH = 12
        while i < len(pts) - 1:
            j = min(i + CH, len(pts) - 1)
            self._chunk(pts[i:j + 1], radii[i:j + 1], values[i:j + 1], profile, soft)
            i = j

    def _chunk(self, P, R, V, profile, soft):
        n, p = self.n, self.p
        ox = math.floor(P[0, 0] / n) * n
        oy = math.floor(P[0, 1] / n) * n
        P = P - [ox, oy]
        reach = R.max() * (3.0 if profile == 'gauss' else 1.0) + soft + 1.5
        x0 = math.floor(P[:, 0].min() - reach); x1 = math.ceil(P[:, 0].max() + reach)
        y0 = math.floor(P[:, 1].min() - reach); y1 = math.ceil(P[:, 1].max() + reach)
        x0 = max(x0, -p); y0 = max(y0, -p); x1 = min(x1, n + p); y1 = min(y1, n + p)
        if x1 <= x0 or y1 <= y0:
            return
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None, None]
        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :, None]
        A = P[:-1].astype(np.float32); B = P[1:].astype(np.float32)
        d = B - A
        L2 = np.maximum((d ** 2).sum(1), 1e-9)
        t = ((xs - A[:, 0]) * d[:, 0] + (ys - A[:, 1]) * d[:, 1]) / L2
        t = np.clip(t, 0.0, 1.0)
        px = A[:, 0] + t * d[:, 0]
        py = A[:, 1] + t * d[:, 1]
        dist = np.sqrt((xs - px) ** 2 + (ys - py) ** 2)
        r = (R[:-1] + (R[1:] - R[:-1]) * t).astype(np.float32)
        vv = (V[:-1] + (V[1:] - V[:-1]) * t).astype(np.float32)
        if profile == 'flat':
            thin = r < 0.5
            val = np.where(thin, np.clip(2 * r, 0, 1) * np.clip(1.0 - dist, 0, 1), np.clip((r - dist) / soft + 0.5, 0, 1))
        elif profile == 'cone':
            val = np.clip(1.0 - dist / np.maximum(r, 0.5), 0, 1)
        elif profile == 'round':
            val = np.sqrt(np.clip(1.0 - (dist / np.maximum(r, 0.5)) ** 2, 0, 1))
        elif profile == 'gauss':
            val = np.exp(-0.5 * (dist / np.maximum(r, 0.35)) ** 2)
        else:
            raise ValueError(profile)
        val = (val * vv).max(axis=2)
        self._put(y0 + p, x0 + p, val.astype(F32))

    def disc(self, x, y, r, value=1.0, profile='flat', soft=1.0):
        self.polyline(np.array([[x, y], [x + 1e-3, y]]), r, value, profile, soft)

    def stamp(self, img, x, y):
        """Blit a small float image centred at (x, y) (integer-rounded)."""
        n, p = self.n, self.p
        h, w = img.shape
        cx = int(round(x)) % n
        cy = int(round(y)) % n
        ix0 = cx - w // 2 + p
        iy0 = cy - h // 2 + p
        if ix0 < 0 or iy0 < 0 or ix0 + w > n + 2 * p or iy0 + h > n + 2 * p:
            return
        self._put(iy0, ix0, img.astype(F32))

    def fold(self):
        n, p = self.n, self.p
        a = self.a
        op = np.maximum if self.combine == 'max' else np.add
        b = a[:, p:p + n].copy()
        b[:, n - p:] = op(b[:, n - p:], a[:, :p])
        b[:, :p] = op(b[:, :p], a[:, p + n:])
        c = b[p:p + n, :].copy()
        c[n - p:, :] = op(c[n - p:, :], b[:p, :])
        c[:p, :] = op(c[:p, :], b[p + n:, :])
        return c


def window(n, cx, cy, rad):
    """Wrapped square window around (cx, cy) with half-size rad px.
    Returns (ix_index for arr[...], dx (1,w), dy (h,1)) where dx/dy are pixel-centre offsets from the centre."""
    r = int(math.ceil(rad)) + 1
    x0 = int(math.floor(cx)) - r
    y0 = int(math.floor(cy)) - r
    w = min(2 * r + 1, n)
    xs = np.arange(x0, x0 + w)
    ys = np.arange(y0, y0 + w)
    dx = (xs + 0.5 - cx).astype(F32)[None, :]
    dy = (ys + 0.5 - cy).astype(F32)[:, None]
    return np.ix_(ys % n, xs % n), dx, dy


def splat_points(n, xs, ys, weights=1.0):
    """Accumulate point impulses (bilinear) into an n x n periodic array."""
    a = np.zeros((n, n), F32)
    xs = np.asarray(xs, np.float64) - 0.5
    ys = np.asarray(ys, np.float64) - 0.5
    w = np.broadcast_to(np.asarray(weights, np.float64), xs.shape)
    x0 = np.floor(xs).astype(np.int64); y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0; fy = ys - y0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            np.add.at(a, ((y0 + dy) % n, (x0 + dx) % n), (w * wy * wx).astype(F32))
    return a


# --------------------------------------------------------------------------- random walks
def walk(r, x, y, angle, steps, step_len, turn=0.15, persist=0.0, drift=None):
    """Smooth random walk (pixel coords). Returns (steps+1, 2). drift: (angle, strength) attractor."""
    pts = [(x, y)]
    w = 0.0
    for _ in range(steps):
        w = w * persist + r.normal(0, turn)
        angle += w
        if drift is not None:
            da = math.atan2(math.sin(drift[0] - angle), math.cos(drift[0] - angle))
            angle += da * drift[1]
        x += math.cos(angle) * step_len
        y += math.sin(angle) * step_len
        pts.append((x, y))
    return np.array(pts)


# ------------------------------------------------------------------------- surface derivation
def slope_rms(h, px_m):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px_m)
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px_m)
    return float(np.sqrt((gx * gx + gy * gy).mean()))


def with_slope(h, px_m, target):
    """Scale height field so its RMS slope (dh/dx, dimensionless) equals `target`."""
    s = slope_rms(h, px_m)
    return (h * (target / (s + 1e-12))).astype(F32)


def normal_from_height(h, px_m, strength=1.0):
    """Tangent-space normal (OpenGL, +Y up) from a periodic height field in metres. Returns (n,n,3) unit."""
    h = h.astype(F32)
    # 3x3 Sobel-weighted derivative (wrap) -> less aliasing than plain central differences
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1))
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0))
    gx = (2 * gx + np.roll(gx, 1, 0) + np.roll(gx, -1, 0)) / (8 * px_m)
    gy = (2 * gy + np.roll(gy, 1, 1) + np.roll(gy, -1, 1)) / (8 * px_m)
    nx = -gx * strength
    ny = gy * strength            # image rows go down, +Y (green) is up
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    return np.stack([nx * inv, ny * inv, inv], -1).astype(F32)


def blend_normals(base, detail):
    """Reoriented normal mapping blend (both unit tangent normals)."""
    t = base + np.array([0, 0, 1], F32)
    u = detail * np.array([-1, -1, 1], F32)
    r = t * (t * u).sum(-1, keepdims=True) / t[..., 2:3] - u
    return (r / np.linalg.norm(r, axis=-1, keepdims=True)).astype(F32)


def cavity_ao(h, px_m, radii_m=(0.002, 0.008, 0.03), weights=(0.5, 0.35, 0.25), gain=1.0):
    """Cheap periodic AO / cavity: how much a point sits below its neighbourhood (as an angle)."""
    ao = np.ones_like(h, F32)
    for r, w in zip(radii_m, weights):
        s = max(r / px_m, 0.6)
        d = gauss_blur(h, s) - h
        ao -= w * gain * np.clip(d / r * 2.0, 0, 1)
    return np.clip(ao, 0, 1).astype(F32)


def curvature(h, px_m, sigma_px=1.0):
    """Laplacian-based convexity (+ = convex ridge, - = concave), unit-less."""
    hb = gauss_blur(h, sigma_px) if sigma_px > 0 else h
    lap = (np.roll(hb, 1, 0) + np.roll(hb, -1, 0) + np.roll(hb, 1, 1) + np.roll(hb, -1, 1) - 4 * hb) / (px_m * px_m)
    return (-lap).astype(F32)


def dilate_rgb(rgb, alpha, iters=None, thresh=0.02, wrap=True):
    """Fill pixels where alpha <= thresh with the colour of the nearest covered pixel (EDT nearest fill),
    then soften the filled region -> no dark fringes when the texture is filtered / mip-mapped."""
    known = alpha > thresh
    if known.all() or not known.any():
        return rgb.astype(F32)
    if wrap:
        n0, n1 = known.shape
        kt = np.tile(known, (3, 3))
        _, (iy, ix) = ndi.distance_transform_edt(~kt, return_indices=True)
        iy = iy[n0:2 * n0, n1:2 * n1] % n0
        ix = ix[n0:2 * n0, n1:2 * n1] % n1
    else:
        _, (iy, ix) = ndi.distance_transform_edt(~known, return_indices=True)
    out = rgb[iy, ix].astype(F32)
    soft = np.stack([gauss_blur(out[..., c], 2.0) for c in range(out.shape[-1])], -1)
    out = np.where(known[..., None], rgb, soft)
    return out.astype(F32)


# ------------------------------------------------------------------------------- colour / io
def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(F32)


def srgb_to_lin(x):
    x = np.asarray(x, F32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(F32)


def to_u8(x, seed=0, dither=True):
    """[0,1] float -> uint8 with deterministic triangular dither (avoids banding in smooth areas)."""
    x = np.clip(x, 0.0, 1.0) * 255.0
    if dither:
        r = rng(seed)
        x = x + (r.random(x.shape, dtype=F32) - r.random(x.shape, dtype=F32)) * 0.5
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def save_webp(arr_u8, path, quality=90, lossless=False, exact=True, method=6):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if arr_u8.ndim == 2:
        im = Image.fromarray(arr_u8, 'L').convert('RGB')
    elif arr_u8.shape[2] == 3:
        im = Image.fromarray(arr_u8, 'RGB')
    else:
        im = Image.fromarray(arr_u8, 'RGBA')
    tmp = path + '.tmp.webp'
    im.save(tmp, 'WEBP', quality=quality, lossless=lossless, method=method, exact=exact)
    os.replace(tmp, path)
    return os.path.getsize(path)


def save_png(arr_u8, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr_u8).save(path, 'PNG', optimize=False, compress_level=6)


def encode_normal(nrm):
    return to_u8(nrm * 0.5 + 0.5, dither=False)


def write_set(name, albedo, normal, orm, height=None, alpha=None, size_m=1.0, linear_albedo=False,
              q_albedo=90, q_normal=95, q_orm=92, q_height=90):
    """Write a PBR set. albedo: linear RGB float (n,n,3) [or (n,n) grey]; normal: unit (n,n,3);
    orm: (n,n,3) floats; height: (n,n) any range (normalised to 0..1); alpha: optional (n,n) 0..1."""
    d = os.path.join(TEX_OUT, name)
    if albedo.ndim == 2:
        albedo = np.repeat(albedo[..., None], 3, -1)
    a8 = to_u8(albedo if linear_albedo else lin_to_srgb(albedo), seed=1)
    if alpha is not None:
        a8 = np.concatenate([a8, to_u8(alpha, dither=False)[..., None]], -1)
    sizes = {}
    sizes['albedo'] = save_webp(a8, os.path.join(d, 'albedo.webp'), quality=q_albedo)
    entry = {'albedo': f'{name}/albedo.webp'}
    if normal is not None:
        sizes['normal'] = save_webp(encode_normal(normal), os.path.join(d, 'normal.webp'), quality=q_normal)
        entry['normal'] = f'{name}/normal.webp'
    if orm is not None:
        sizes['orm'] = save_webp(to_u8(orm, seed=2), os.path.join(d, 'orm.webp'), quality=q_orm)
        entry['orm'] = f'{name}/orm.webp'
    if height is not None:
        log(name, 'height range %.2f mm' % ((float(height.max()) - float(height.min())) * 1000.0))
        sizes['height'] = save_webp(to_u8(norm01(height), seed=3), os.path.join(d, 'height.webp'), quality=q_height)
        entry['height'] = f'{name}/height.webp'
    entry['size_m'] = float(size_m)
    update_manifest('sets', name, entry)
    return entry, sizes


# ------------------------------------------------------------------------------------ manifest
ORDER = {
    'sets': ['paint', 'steel', 'steel_dark', 'wear_masks', 'grate', 'diamond_plate', 'rubber', 'skin', 'flesh', 'bone',
             'fabric', 'plastic', 'rust'],
}


def _load_manifest():
    if os.path.exists(MANIFEST):
        try:
            with open(MANIFEST) as f:
                m = json.load(f)
        except Exception:
            m = {}
    else:
        m = {}
    for k in ('sets', 'decals', 'sprites', 'cookies'):
        m.setdefault(k, {})
    return m


def update_manifest(section, name, entry):
    m = _load_manifest()
    m[section][name] = entry
    write_manifest(m)


def write_manifest(m):
    def order_key(sec):
        pref = ORDER.get(sec, [])
        return lambda k: (pref.index(k) if k in pref else len(pref), k)
    out = {}
    for sec in ('sets', 'decals', 'sprites', 'cookies'):
        items = m.get(sec, {})
        out[sec] = {k: items[k] for k in sorted(items, key=order_key(sec))}
    os.makedirs(TEX_OUT, exist_ok=True)
    tmp = MANIFEST + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    os.replace(tmp, MANIFEST)


def log(*a):
    print('[tex]', *a, flush=True)
