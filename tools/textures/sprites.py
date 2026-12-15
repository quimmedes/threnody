"""Particle sprites — RGBA, straight alpha, colour bled under transparent texels (premultiply-friendly,
no dark fringes), every frame fades to 0 before its cell border.

smoke         8x8 flipbook 2048² (256² frames): a puff that billows out and dissipates; density from a
              time-coherent 3-D spectral noise volume (the 3rd axis is time) sampled in coordinates that
              expand and rise with the puff; lit from above with a self-shadowing column integral.
steam         8x8 flipbook 2048²: wispy fast-rising plume, vertically stretched noise, low opacity, white.
spark         512x128: elongated hot streak, head at +x (white core -> orange tail). additive.
glow          256²: soft radial glow (gaussian core + long tail). additive.
dust          2x2 512²: soft round fuzz / fibre / clump / flake.
droplet       2x2 512²: round drop / falling teardrop / droplet cluster / motion streak (water).
blood_drop    2x2 512²: same shapes, dark arterial blood with specular glint.
muzzle_flash  2x2 1024²: rivet-driver flashes: vent-ring jets (front), forward plume (side), pressure-ring
              burst, hot-rivet spark burst. white-hot core -> yellow -> orange. additive.
debris        2x2 512²: metal flakes: painted chip / bare steel shard / rusty flake / small bits (lit).
ember         256²: glowing hot particle.
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from texlib.core import *
from texlib.dfield import Field, noise, coords, iso, blur

OUT = os.path.join(TEX_OUT, 'sprites')
TAU = 2 * math.pi


def noise3(T, n, seed, kmin=1.0, kmax=None, beta=3.4, kt_scale=1.0):
    """periodic 3-D spectral noise (T, n, n); axis 0 is time. power ~ k^-beta."""
    r = rng(seed)
    W = r.standard_normal((T, n, n), dtype=F32)
    kt = (sfft.fftfreq(T) * T).astype(F32)[:, None, None] * kt_scale
    ky = (sfft.fftfreq(n) * n).astype(F32)[None, :, None]
    kx = (sfft.rfftfreq(n) * n).astype(F32)[None, None, :]
    k = np.sqrt(kt * kt + ky * ky + kx * kx)
    k = np.maximum(k, 1e-3)
    kmax = kmax or n / 2
    amp = k ** (-beta / 2) * (1 - np.exp(-(k / kmin) ** 4)) * np.exp(-(k / kmax) ** 2)
    amp[0, 0, 0] = 0
    out = sfft.irfftn(sfft.rfftn(W, workers=2) * amp, s=(T, n, n), workers=2).astype(F32)
    return (out - out.mean()) / (out.std() + 1e-9)


def bleed_frames(rgb, alpha, cols, rows):
    """colour bleed under transparent texels per frame (EDT nearest fill)."""
    h, w = alpha.shape
    fh, fw = h // rows, w // cols
    out = rgb.copy()
    for j in range(rows):
        for i in range(cols):
            sl = (slice(j * fh, (j + 1) * fh), slice(i * fw, (i + 1) * fw))
            out[sl] = dilate_rgb(rgb[sl], alpha[sl], thresh=0.004, wrap=False)
    return out


def save_sprite(name, rgb_lin, alpha, cols=1, rows=1, frames=None, q=90):
    rgb = bleed_frames(np.clip(rgb_lin, 0, 1), np.clip(alpha, 0, 1), cols, rows)
    a8 = np.concatenate([to_u8(lin_to_srgb(rgb), seed=21), to_u8(np.clip(alpha, 0, 1), seed=22)[..., None]], -1)
    size = save_webp(a8, os.path.join(OUT, f'{name}.webp'), quality=q)
    entry = {'file': f'sprites/{name}.webp', 'cols': cols, 'rows': rows, 'frames': frames or cols * rows}
    update_manifest('sprites', name, entry)
    return entry, size


def cell_window(f, inner=0.80, outer=0.97):
    X, Y = coords(f, f)
    R = np.hypot(X - f / 2, Y - f / 2) / (f / 2)
    return 1 - smoothstep(inner, outer, R), X, Y, R


def column_light(dens, k=0.05, from_top=True):
    """transmittance towards a light above the frame (cumulative density from the top)."""
    c = np.cumsum(dens, axis=0) if from_top else np.cumsum(dens[::-1], axis=0)[::-1]
    return np.exp(-c * k)


# ------------------------------------------------------------------------------------ smoke / steam
def smoke(seed=41001, f=256, cols=8, rows=8):
    T = cols * rows
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    vol = noise3(T, 128, S(), kmin=1.2, kmax=24, beta=3.4, kt_scale=2.0)
    fine = noise3(T, 128, S(), kmin=6, kmax=48, beta=2.4, kt_scale=3.0)
    win, X, Y, Rw = cell_window(f, 0.78, 0.97)
    lobes = [(r.normal(0, 0.12), r.normal(0, 0.10), r.uniform(0.62, 0.88), r.normal(0, 0.25), r.normal(0.1, 0.2)) for _ in range(5)]
    rgb = np.zeros((rows * f, cols * f, 3), F32)
    al = np.zeros((rows * f, cols * f), F32)
    for i in range(T):
        t = i / (T - 1)
        Rt = 0.50 + 0.55 * (1 - (1 - t) ** 2.0)                    # puff radius (fraction of half-frame)
        rise = 0.08 * t
        dens = np.zeros((f, f), F32)
        for (lx, ly, lr, vx, vy) in lobes:
            cx = f / 2 + (lx + vx * t * 0.4) * f / 2 * 0.8
            cy = f / 2 + (ly - vy * t * 0.4 - rise) * f / 2 * 0.8
            rr = np.hypot(X - cx, Y - cy) / (lr * Rt * f / 2)
            dens = np.maximum(dens, np.clip(1 - rr * rr, 0, 1) ** 0.75)
        sc = 128 / (f * (0.6 + 0.8 * Rt))
        ux = (X - f / 2) * sc + 64
        uy = (Y - f / 2) * sc + 64 + t * 20
        nz = ndi.map_coordinates(vol[i], [uy, ux], order=1, mode='grid-wrap')
        nf = ndi.map_coordinates(fine[i], [uy, ux], order=1, mode='grid-wrap')
        billow = nz * 0.8 + nf * 0.25
        # soft density: lumpy interior, wispy fringe that erodes with time
        d = dens * np.exp(billow * (0.55 + 0.35 * t)) * (1 - smoothstep(0.0, 1.0, (1 - dens) * (0.6 + 0.8 * t) - billow * 0.25))
        d = d * (1.0 - 0.6 * t) * win
        a = 1 - np.exp(-d * (2.2 - 0.9 * t))
        light = column_light(d, k=0.03)
        amb = 0.6 + 0.4 * np.clip(1 - d * 0.6, 0, 1)
        v = 0.32 + 0.48 * light * amb + 0.04 * nf
        col = np.stack([v, v * 0.995, v * 0.985], -1)
        j, k_ = divmod(i, cols)
        rgb[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = col
        al[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = a
    return rgb, al


def steam(seed=41002, f=256, cols=8, rows=8):
    T = cols * rows
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    vol = noise3(T, 128, S(), kmin=1.5, kmax=28, beta=3.2, kt_scale=3.0)
    win, X, Y, Rw = cell_window(f, 0.8, 0.98)
    rgb = np.zeros((rows * f, cols * f, 3), F32)
    al = np.zeros((rows * f, cols * f), F32)
    sw = 128 / f
    for i in range(T):
        t = i / (T - 1)
        y0 = f * 0.95
        H = f * (0.25 + 0.68 * min(1.0, t * 1.4))                      # plume front height above the source
        hgt = np.clip((y0 - Y) / f, 0, 1)
        bend = ndi.map_coordinates(vol[(i + 17) % T], [Y * sw * 0.25 + t * 30, X * 0 + 20], order=1, mode='grid-wrap') * f * 0.12 * hgt
        width = f * (0.035 + 0.22 * hgt ** 0.9) * (0.8 + 0.5 * t)
        lat = np.abs(X - f / 2 - bend) / np.maximum(width, 1)
        frontn = ndi.map_coordinates(vol[(i + 31) % T], [Y * 0 + 40, X * sw * 1.2], order=1, mode='grid-wrap')
        front = smoothstep(y0 - H - f * 0.10, y0 - H + f * 0.12, Y + frontn * f * 0.07)
        plume = np.exp(-lat ** 2 * 1.5) * front * smoothstep(-0.01, 0.04, (y0 - Y) / f)
        nz = ndi.map_coordinates(vol[i], [Y * sw * 0.7 + t * 50, (X - f / 2 - bend) * sw * 1.4 + 64], order=1, mode='grid-wrap')
        wisp = np.exp(nz * 0.9)
        d = plume * wisp * (1 - t) ** 1.1 * win
        a = np.clip(1 - np.exp(-d * 0.6), 0, 0.5)
        v = 0.82 + 0.10 * column_light(d, 0.03)
        col = np.stack([v, v, v * 0.995], -1)
        j, k_ = divmod(i, cols)
        rgb[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = col
        al[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = a
    return rgb, al


# ------------------------------------------------------------------------------------ additive glows
def hot_ramp(I):
    """emission colour for intensity I in [0,1]: deep orange -> orange -> yellow -> white."""
    keys = np.array([[0.55, 0.10, 0.02], [1.0, 0.35, 0.06], [1.0, 0.70, 0.30], [1.0, 0.95, 0.85]], F32)
    t = np.clip(I, 0, 1) * (len(keys) - 1)
    i = np.minimum(np.floor(t).astype(int), len(keys) - 2)
    fr = (t - i)[..., None]
    return keys[i] * (1 - fr) + keys[i + 1] * fr


def spark(seed=41003, w=512, h=128):
    r = rng(seed)
    X, Y = coords(h, w)
    u = X / w                                                       # 0 tail .. 1 head
    yc = h / 2
    head = 0.9
    tail = np.clip((head - u) / head, 0, 1)
    width = h * (0.05 + 0.10 * (1 - tail) ** 0.5) * np.where(u > head, 1.0, 1.0)
    lat = np.abs(Y - yc) / width
    core = np.exp(-lat ** 2 * 2.5) * np.where(u <= head, (1 - tail) ** 1.4, np.exp(-((u - head) / 0.035) ** 2))
    halo = np.exp(-(np.abs(Y - yc) / (h * 0.28)) ** 2) * np.where(u <= head, (1 - tail) ** 2.2, np.exp(-((u - head) / 0.07) ** 2)) * 0.35
    I = np.clip(core + halo, 0, 1)
    flick = 1 + 0.12 * np.sin(u * 60 + r.uniform(0, 6)) * tail
    I = np.clip(I * flick, 0, 1)
    col = hot_ramp(np.clip(core * 1.1, 0, 1) * 0.7 + 0.3 * (1 - tail))
    return col, I


def glow(f=256):
    win, X, Y, R = cell_window(f, 0.7, 0.99)
    I = (np.exp(-(R / 0.16) ** 2) * 0.65 + 0.35 / (1 + (R / 0.10) ** 2)) * win
    I = I / I.max()
    col = np.ones((f, f, 3), F32)
    return col, I.astype(F32)


def ember(seed=41004, f=256):
    r = rng(seed)
    win, X, Y, R = cell_window(f, 0.6, 0.97)
    th = np.arctan2(Y - f / 2, X - f / 2)
    irr = 1 + 0.18 * np.cos(3 * th + r.uniform(0, 6)) + 0.1 * np.cos(5 * th + r.uniform(0, 6))
    Rr = R / irr
    core = np.exp(-(Rr / 0.12) ** 2)
    halo = np.exp(-(R / 0.35) ** 2) * 0.45 + 0.15 / (1 + (R / 0.12) ** 2)
    I = np.clip((core + halo) * win, 0, 1)
    col = hot_ramp(np.clip(core * 1.05 + 0.25 * halo, 0, 1) * 0.95)
    return col, I


def muzzle_flash(seed=41005, f=512):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    rgb = np.zeros((2 * f, 2 * f, 3), F32)
    al = np.zeros((2 * f, 2 * f), F32)
    win, X, Y, R = cell_window(f, 0.82, 0.98)
    th = np.arctan2(Y - f / 2, X - f / 2)
    nz = noise(f, f, S(), kmin=4, kmax=80, beta=1.4)
    frames = []
    # 1: front view, ring of compressed-air vent jets + hot core
    jets = np.zeros((f, f), F32)
    nj = 8
    off = r.uniform(0, TAU)
    for k in range(nj):
        a = off + k * TAU / nj + r.normal(0, 0.06)
        L = r.uniform(0.55, 0.85)
        da = np.angle(np.exp(1j * (th - a)))
        along = R / L
        jets = np.maximum(jets, np.exp(-(da / (0.06 + 0.10 * along)) ** 2) * np.clip(1 - along, 0, 1) ** 1.2 * smoothstep(0.08, 0.2, R))
    core = np.exp(-(R / 0.16) ** 2) + 0.5 * np.exp(-(R / 0.32) ** 2)
    I1 = np.clip(core + jets * 0.8 * (0.8 + 0.3 * nz), 0, 1.4)
    frames.append(I1)
    # 2: side view: forward plume along +x with vent puffs near the muzzle
    xm = X / f
    ym = (Y - f / 2) / f
    plume_w = 0.05 + 0.16 * np.clip(xm - 0.12, 0, 1) ** 0.8
    plume = np.exp(-(ym / plume_w) ** 2) * smoothstep(0.08, 0.16, xm) * (1 - smoothstep(0.55, 0.95, xm))
    plume *= 0.75 + 0.35 * noise(f, f, S(), kmin=6, kmax=60, beta=1.3, stretch=3.0, angle=0.0)
    puffs = np.exp(-(((xm - 0.2) / 0.06) ** 2 + ((np.abs(ym) - 0.14) / 0.07) ** 2)) * 0.6
    core2 = np.exp(-(((xm - 0.16) / 0.07) ** 2 + (ym / 0.06) ** 2)) * 1.2
    frames.append(np.clip(core2 + plume + puffs, 0, 1.4) * win)
    # 3: pressure ring burst
    ringr = 0.55 + 0.05 * nz
    ring = np.exp(-((R - ringr) / 0.06) ** 2) * (0.55 + 0.45 * noise(f, f, S(), kmin=8, kmax=60, beta=1.2))
    core3 = np.exp(-(R / 0.12) ** 2) * 1.2 + np.exp(-(R / 0.3) ** 2) * 0.35
    frames.append(np.clip(core3 + ring * 0.7, 0, 1.4))
    # 4: hot-rivet spark burst
    F = Field(f, f)
    for _ in range(26):
        a = r.uniform(0, TAU)
        L = r.uniform(0.25, 0.9) * f / 2
        st = r.uniform(0.05, 0.2) * f / 2
        F.capsule([(f / 2 + st * math.cos(a), f / 2 + st * math.sin(a)), (f / 2 + L * math.cos(a), f / 2 + L * math.sin(a))],
                  [r.uniform(1.5, 3.5), 0.6], amp=r.uniform(0.5, 1.0), profile='gauss', mode='max')
    core4 = np.exp(-(R / 0.14) ** 2) * 1.2 + np.exp(-(R / 0.28) ** 2) * 0.3
    frames.append(np.clip(core4 + F.a * 0.9, 0, 1.4))
    for i, I in enumerate(frames):
        I = np.clip(I * win, 0, None)
        col = hot_ramp(np.clip(I / 1.2, 0, 1))
        a = np.clip(I, 0, 1)
        j, k_ = divmod(i, 2)
        rgb[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = col
        al[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = a
    return rgb, al


# ------------------------------------------------------------------------------------ small sprites
def _grid2(frames_rgb, frames_a, f):
    rgb = np.zeros((2 * f, 2 * f, 3), F32)
    al = np.zeros((2 * f, 2 * f), F32)
    for i, (c, a) in enumerate(zip(frames_rgb, frames_a)):
        j, k_ = divmod(i, 2)
        rgb[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = c
        al[j * f:(j + 1) * f, k_ * f:(k_ + 1) * f] = a
    return rgb, al


def dust(seed=41006, f=256):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    win, X, Y, R = cell_window(f, 0.8, 0.97)
    base = np.array([0.72, 0.69, 0.63], F32)
    cs, as_ = [], []
    # fuzz
    nz = noise(f, f, S(), kmin=3, kmax=40, beta=1.6)
    a = np.clip(np.exp(-(R / (0.45 * (1 + 0.15 * nz))) ** 2) * 1.1, 0, 1)
    cs.append(np.broadcast_to(base, (f, f, 3)).copy()); as_.append(a * win)
    # fibre
    F = Field(f, f)
    t = np.linspace(0, 1, 30)
    a0 = r.uniform(0, TAU)
    curve = np.c_[f / 2 + np.cos(a0) * (t - 0.5) * f * 0.75 + np.sin(t * 5) * 12, f / 2 + np.sin(a0) * (t - 0.5) * f * 0.75 + np.cos(t * 4) * 14]
    F.capsule(curve, 3.0, amp=1.0, profile='gauss')
    cs.append(np.broadcast_to(base * 0.9, (f, f, 3)).copy()); as_.append(np.clip(F.a * 1.2, 0, 1) * win)
    # clump
    F = Field(f, f)
    for _ in range(7):
        F.blob(f / 2 + r.normal(0, f * 0.12), f / 2 + r.normal(0, f * 0.12), r.uniform(10, 26), amp=r.uniform(0.6, 1.0))
    cs.append(np.broadcast_to(base * 0.95, (f, f, 3)).copy()); as_.append(np.clip(blur(iso(F.a, 0.45, 3.0), 2.0), 0, 1) * win)
    # flake (irregular polygon, slightly softened)
    th = np.arctan2(Y - f / 2, X - f / 2)
    k = r.integers(5, 8)
    angs = np.sort(r.uniform(0, TAU, k))
    rad = r.uniform(0.45, 0.8, k) * f / 2
    Rr = np.interp(np.mod(th, TAU), np.r_[angs, angs[0] + TAU], np.r_[rad, rad[0]], period=TAU)
    a = np.clip((Rr - np.hypot(X - f / 2, Y - f / 2)) / 4.0, 0, 1)
    cs.append(np.broadcast_to(base * 1.05, (f, f, 3)).copy()); as_.append(blur(a, 1.5) * 0.9 * win)
    return _grid2(cs, as_, f)


def drop_frames(seed, f, body_col, body_alpha, spec_col, rim_alpha, kind='water'):
    r = rng(seed)
    win, X, Y, R = cell_window(f, 0.85, 0.98)
    cs, as_ = [], []
    L = np.array([-0.5, -0.6, 0.62], F32)
    L /= np.linalg.norm(L)

    def shade_drop(mask_sd, nx, ny):
        nz_ = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
        ndl = np.clip(nx * L[0] + ny * L[1] + nz_ * L[2], 0, 1)
        H = (L + np.array([0, 0, 1], F32))
        H /= np.linalg.norm(H)
        spec = np.clip(nx * H[0] + ny * H[1] + nz_ * H[2], 0, 1) ** 80
        fres = (1 - nz_) ** 3
        a = np.clip(mask_sd, 0, 1)
        if kind == 'water':
            alpha = a * np.clip(body_alpha + rim_alpha * fres + spec * 1.5, 0, 1)
            col = body_col * (0.6 + 0.4 * ndl)[..., None] + spec_col * np.clip(spec * 3 + fres * 0.4, 0, 1)[..., None]
        else:
            alpha = a * np.clip(body_alpha + spec, 0, 1)
            col = body_col * (0.45 + 0.55 * ndl)[..., None] + spec_col * np.clip(spec * 2.5, 0, 1)[..., None]
        return col, alpha

    # round drop
    rad = f * 0.34
    dx, dy = (X - f / 2) / rad, (Y - f / 2) / rad
    d = np.hypot(dx, dy)
    c, a = shade_drop(np.clip((1 - d) * rad, 0, 1), dx * (d < 1), dy * (d < 1))
    cs.append(c); as_.append(a * win)
    # teardrop (falling, tail up)
    yy = (Y - f * 0.62) / (f * 0.30)
    xx = (X - f / 2) / (f * 0.24)
    wprof = np.where(yy > 0, np.sqrt(np.clip(1 - yy * yy, 0, 1)), np.clip(1 + yy / 1.25, 0, 1) ** 1.6)
    inside = np.abs(xx) < wprof
    nx = np.clip(xx / np.maximum(wprof, 1e-3), -1, 1) * inside * 0.95
    ny = np.where(yy > 0, yy, yy * 0.3) * inside * 0.9
    sd = (wprof - np.abs(xx)) * f * 0.24
    c, a = shade_drop(np.clip(sd, 0, 1) * (yy > -1.25), nx, ny)
    cs.append(c); as_.append(a * win)
    # cluster of droplets
    col = np.zeros((f, f, 3), F32)
    al = np.zeros((f, f), F32)
    for _ in range(6):
        cx, cy = f / 2 + r.normal(0, f * 0.16), f / 2 + r.normal(0, f * 0.16)
        rr = r.uniform(0.06, 0.15) * f
        dx, dy = (X - cx) / rr, (Y - cy) / rr
        dd = np.hypot(dx, dy)
        c, a = shade_drop(np.clip((1 - dd) * rr, 0, 1), dx * (dd < 1), dy * (dd < 1))
        m = a > al
        col = np.where(m[..., None], c, col)
        al = np.maximum(al, a)
    cs.append(col); as_.append(al * win)
    # motion streak (vertical)
    hw = f * 0.07
    yy = (Y - f / 2) / (f * 0.42)
    prof = np.clip(1 - np.abs(yy), 0, 1) ** 0.5
    xx = (X - f / 2) / (hw * np.maximum(prof, 1e-3))
    inside = (np.abs(xx) < 1) & (prof > 0)
    c, a = shade_drop(np.clip((1 - np.abs(xx)) * hw * prof, 0, 1) * inside, np.clip(xx, -1, 1) * inside * 0.9, np.zeros_like(xx))
    cs.append(c); as_.append(a * win * np.clip(0.3 + 0.7 * (1 - np.abs(yy)), 0, 1))
    return _grid2(cs, as_, f)


def debris(seed=41007, f=256):
    r = rng(seed)
    S = lambda: int(r.integers(1 << 30))
    win, X, Y, R = cell_window(f, 0.88, 0.99)
    cs, as_ = [], []
    Ld = np.array([-0.5, -0.65, 0.58], F32)
    Ld /= np.linalg.norm(Ld)

    def shard(cx, cy, rad, k, colfn, bend=0.0, elong=1.0):
        from scipy.spatial import ConvexHull
        ang = r.uniform(0, math.pi)
        P = r.normal(0, 1, (k + 4, 2)) * [rad * 0.55 * elong, rad * 0.55 / elong]
        P = P @ np.array([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]])
        hull = P[ConvexHull(P).vertices]
        dmin = np.full(X.shape, np.inf, F32)
        c0 = hull.mean(0)
        ax, ay = hull[0]
        bx, by = hull[1]
        sgn = 1.0 if ((c0[0] - ax) * (by - ay) - (c0[1] - ay) * (bx - ax)) > 0 else -1.0
        for i in range(len(hull)):
            ax, ay = hull[i]
            bx, by = hull[(i + 1) % len(hull)]
            ex, ey = bx - ax, by - ay
            L = math.hypot(ex, ey) + 1e-9
            sd = sgn * ((X - cx - ax) * ey - (Y - cy - ay) * ex) / L     # > 0 inside
            dmin = np.minimum(dmin, sd)
        a = np.clip(dmin + 0.5, 0, 1)
        tilt = r.normal(0, 0.35, 2)
        ca = r.uniform(0, TAU)
        side = np.sign(np.cos(ca) * (X - cx) + np.sin(ca) * (Y - cy))
        nx = tilt[0] + bend * side * math.cos(ca)
        ny = tilt[1] + bend * side * math.sin(ca)
        nrm = np.stack([nx * np.ones_like(X), ny * np.ones_like(X), np.ones_like(X)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        ndl = np.clip((nrm * Ld).sum(-1), 0, 1)
        edge = np.exp(-np.clip(dmin, 0, None) / 1.8) * a
        base, metal_edge = colfn()
        col = base * (0.35 + 0.75 * ndl)[..., None] + metal_edge * (edge * 0.8)[..., None]
        return col, a

    def painted():
        return np.array([0.16, 0.18, 0.15], F32) * (1 + 0.1 * noise(f, f, S(), kmin=8, kmax=80))[..., None], np.array([0.5, 0.5, 0.5], F32)

    def steel():
        return np.array([0.45, 0.45, 0.46], F32) * (1 + 0.15 * noise(f, f, S(), kmin=40, kmax=128, stretch=8, angle=0.4))[..., None], np.array([0.7, 0.7, 0.7], F32)

    def rusty():
        m = soft_threshold(noise(f, f, S(), kmin=6, kmax=80), 0.6, 0.5)
        c = np.array([0.20, 0.08, 0.03], F32) + (np.array([0.09, 0.04, 0.02], F32) - np.array([0.20, 0.08, 0.03], F32)) * m[..., None]
        return c, np.array([0.25, 0.12, 0.06], F32)
    for fn, bend, el in ((painted, 0.5, 1.2), (steel, 0.3, 2.2), (rusty, 0.2, 1.0)):
        c, a = shard(f / 2, f / 2, f * 0.50, int(r.integers(5, 8)), fn, bend, el)
        cs.append(c); as_.append(a * win)
    col = np.zeros((f, f, 3), F32)
    al = np.zeros((f, f), F32)
    for _ in range(6):
        fn = [painted, steel, rusty][int(r.integers(3))]
        c, a = shard(f / 2 + r.normal(0, f * 0.17), f / 2 + r.normal(0, f * 0.17), f * r.uniform(0.08, 0.17), int(r.integers(4, 7)), fn, 0.3, r.uniform(1, 2.5))
        m = a > al
        col = np.where(m[..., None], c, col)
        al = np.maximum(al, a)
    cs.append(col); as_.append(al * win)
    return _grid2(cs, as_, f)


def build_list():
    return [
        ('smoke', 8, 8, lambda: smoke()),
        ('steam', 8, 8, lambda: steam()),
        ('spark', 1, 1, lambda: spark()),
        ('glow', 1, 1, lambda: glow()),
        ('dust', 2, 2, lambda: dust()),
        ('droplet', 2, 2, lambda: drop_frames(41008, 256, np.array([0.55, 0.62, 0.66], F32), 0.22, np.array([1.0, 1.0, 1.0], F32), 0.6, 'water')),
        ('blood_drop', 2, 2, lambda: drop_frames(41009, 256, np.array([0.11, 0.007, 0.005], F32), 0.96, np.array([0.75, 0.62, 0.6], F32), 0.0, 'blood')),
        ('muzzle_flash', 2, 2, lambda: muzzle_flash()),
        ('debris', 2, 2, lambda: debris()),
        ('ember', 1, 1, lambda: ember()),
    ]


def main():
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    for name, cols, rows, fn in build_list():
        if only and name not in only:
            continue
        t0 = time.time()
        rgb, a = fn()
        entry, size = save_sprite(name, rgb, a, cols, rows)
        log('sprite', name, a.shape[::-1], entry['cols'], 'x', entry['rows'], 'bytes', size, f'{time.time() - t0:.1f}s')
    if '--nopreview' not in sys.argv:
        from texlib import preview
        preview.sprite_sheet()


if __name__ == '__main__':
    main()
