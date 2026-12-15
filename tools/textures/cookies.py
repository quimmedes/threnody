"""Light cookies (grayscale projected-light masks), 512², sRGB-encoded intensity.

  flashlight — LED torch with a smooth reflector: faint image of the square LED die in a tight hot core,
               corona, the classic darker 'donut' ring + bright reflector ring, broad spill, slightly
               decentred hotspot, angular unevenness, facet ripples, out-of-focus lens dust and two
               faint scratch streaks.
  cage       — bulkhead lamp behind a wire guard: 6 meridian wires, 2 hoop rings and a cap plate, shadows
               that soften and widen with distance from the axis, plus a mounting bar.
  fan        — 5 swept fan blades, hub, 3 support struts and housing ring; soft blade edges.
  window     — barred window: frame, 5 vertical bars, 2 rails, grimy glass with run-down streaks.

The image maps onto the spot light's cone (radius 1 = cone edge = inscribed circle); every cookie
fades to black before the circle so it works with any penumbra.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from texlib.core import *

N = 512
OUT = os.path.join(TEX_OUT, 'cookies')


def _coords(n=N):
    y, x = (np.mgrid[0:n, 0:n].astype(F32) + 0.5) / n * 2 - 1
    return x, -y          # +y up


def _noise2(n, seed, kmin, kmax, beta=2.0):
    """standardised periodic noise (periodicity irrelevant here, just a smooth random field)."""
    return standardize(fbm(n, seed, kmin=kmin, kmax=kmax, beta=beta))


def _seg_dist(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
    return np.hypot(x - ax - t * dx, y - ay - t * dy)


def flashlight(seed=21001):
    r = rng(seed)
    x, y = _coords()
    R = np.hypot(x, y)
    th = np.arctan2(y, x)
    cx, cy = 0.022, -0.014                       # hotspot slightly off-axis (LED not exactly at focus)
    xh, yh = x - cx, y - cy
    rh = np.hypot(xh, yh)
    a = 0.27                                     # LED die image: rounded square, rotated
    xr = xh * math.cos(a) - yh * math.sin(a)
    yr = xh * math.sin(a) + yh * math.cos(a)
    die = (np.abs(xr) ** 4 + np.abs(yr) ** 4) ** 0.25
    core = np.exp(-(die / 0.075) ** 4) * 0.22 + np.exp(-(die / 0.11) ** 2) * 0.18
    hot = np.exp(-(rh / 0.17) ** 2) * 0.42
    corona = np.exp(-(rh / 0.36) ** 2) * 0.24
    donut = -np.exp(-((rh - 0.31) / 0.045) ** 2) * 0.045
    ring = np.exp(-((rh - 0.405) / 0.03) ** 2) * 0.06 + np.exp(-((R - 0.47) / 0.02) ** 2) * 0.02
    spill = 0.16 * (1 - smoothstep(0.62, 0.95, R)) + 0.05 * (1 - smoothstep(0.35, 0.8, R))
    halo = np.exp(-((R - 0.84) / 0.05) ** 2) * 0.025
    I = core + hot + corona + donut + ring + spill + halo

    # reflector facet ripples (concentric), strongest in the throw
    rip = np.zeros_like(R)
    for _ in range(7):
        f = r.uniform(8, 34)
        rip += r.uniform(0.3, 1.0) * np.sin(2 * math.pi * f * rh + r.uniform(0, 2 * math.pi))
    rip /= 7
    I *= 1 + rip * 0.035 * (0.4 + 0.6 * np.exp(-rh / 0.45))
    # angular unevenness (reflector not perfectly round / LED emission pattern)
    ang = np.zeros_like(R)
    for m in range(1, 7):
        ang += r.normal(0, 1) / m ** 0.8 * np.cos(m * th + r.uniform(0, 2 * math.pi))
    I *= 1 + ang * 0.022 * smoothstep(0.08, 0.55, R)
    # fine radial streaking from reflector texture, mostly in the spill
    k = np.arange(1, 160)
    amp = r.normal(0, 1, k.size) / np.sqrt(k) * (k > 30)
    ph = r.uniform(0, 2 * math.pi, k.size)
    rad = np.zeros_like(R)
    for kk, aa, pp in zip(k[30:], amp[30:], ph[30:]):
        rad += aa * np.cos(kk * th + pp)
    rad /= np.abs(rad).max() + 1e-6
    I *= 1 + rad * 0.03 * smoothstep(0.3, 0.8, R)
    # smudge: broad low-frequency transmission variation of the lens
    sm = _noise2(N, int(r.integers(1 << 30)), 1.5, 6, 2.5)
    I *= 1 + sm * 0.035
    # out-of-focus dust (soft dark discs with a faint bright diffraction rim)
    for _ in range(26):
        px_, py_ = r.uniform(-0.8, 0.8, 2)
        rr = r.uniform(0.012, 0.05)
        op = r.uniform(0.025, 0.09)
        d = np.hypot(x - px_, y - py_) / rr
        I *= 1 - op * (1 - smoothstep(0.75, 1.0, d)) + op * 0.25 * np.exp(-((d - 1.05) / 0.12) ** 2)
    # two faint lens scratches: thin light-scattering streaks (slightly brighter) with a soft shadow
    for _ in range(2):
        p0 = r.uniform(-0.6, 0.6, 2)
        ang_s = r.uniform(0, math.pi)
        L = r.uniform(0.3, 0.7)
        p1 = p0 + L * np.array([math.cos(ang_s), math.sin(ang_s)])
        d = _seg_dist(x, y, p0[0], p0[1], p1[0], p1[1])
        I *= 1 + 0.03 * np.exp(-(d / 0.006) ** 2) - 0.02 * np.exp(-(d / 0.02) ** 2)
    I *= 1 - smoothstep(0.90, 0.985, R)
    I = np.clip(I / I.max(), 0, 1)
    return I


def cage(seed=21002):
    r = rng(seed)
    x, y = _coords()
    R = np.hypot(x, y)
    th = np.arctan2(y, x)
    I = (0.55 * np.exp(-(R / 0.55) ** 2) + 0.45) * (1 - smoothstep(0.75, 0.98, R))
    I *= 1 + _noise2(N, int(r.integers(1 << 30)), 1.5, 8) * 0.03
    sh = np.zeros_like(R)
    off = r.uniform(0, math.pi)
    for k in range(6):
        a = off + k * math.pi / 3 + r.normal(0, 0.03)
        d = np.abs(-math.sin(a) * x + math.cos(a) * y)
        fwd = (math.cos(a) * x + math.sin(a) * y) > 0
        w = 0.010 + 0.035 * R                       # wire shadow widens/softens away from the axis
        s = np.exp(-(d / w) ** 2) * (0.9 - 0.45 * R) * fwd * smoothstep(0.06, 0.12, R)
        sh = 1 - (1 - sh) * (1 - s)
    for rr_, w0 in ((0.36, 0.016), (0.72, 0.028)):
        rr2 = rr_ * (1 + 0.02 * np.cos(2 * th + r.uniform(0, 6)))
        s = np.exp(-((R - rr2) / (w0 + 0.01 * R)) ** 2) * 0.8
        sh = 1 - (1 - sh) * (1 - s)
    cap = 1 - smoothstep(0.075, 0.11, R)
    sh = 1 - (1 - sh) * (1 - cap * 0.92)
    # mounting bar across the guard (thicker, softer)
    a = off + math.pi / 6
    d = np.abs(-math.sin(a) * x + math.cos(a) * y + 0.05)
    sh = 1 - (1 - sh) * (1 - np.exp(-(d / 0.05) ** 2) * 0.55)
    I *= 1 - sh
    return np.clip(I / I.max(), 0, 1)


def fan(seed=21003, blades=5):
    r = rng(seed)
    x, y = _coords()
    R = np.hypot(x, y)
    th = np.arctan2(y, x)
    I = (0.6 + 0.4 * np.exp(-(R / 0.6) ** 2)) * (1 - smoothstep(0.86, 0.97, R))
    sh = np.zeros_like(R)
    base = r.uniform(0, 2 * math.pi)
    for k in range(blades):
        a0 = base + k * 2 * math.pi / blades
        sweep = 0.5 * R ** 1.3                     # blade sweeps back with radius
        da = np.angle(np.exp(1j * (th - a0 - sweep)))
        arc = da * np.maximum(R, 1e-3)             # arc-length offset from the blade centreline
        # paddle blade: narrow root at the hub, broad rounded tip (ellipse in (radius, arc) space)
        e = ((R - 0.50) / 0.37) ** 2 + (arc / (0.07 + 0.26 * smoothstep(0.1, 0.75, R))) ** 2
        soft = 0.06 + 0.12 * R
        sh = np.maximum(sh, (1 - smoothstep(1 - soft, 1 + soft, e)) * 0.93)
    hub = 1 - smoothstep(0.12, 0.15, R)
    sh = np.maximum(sh, hub * 0.97)
    for k in range(3):
        a = base * 0.5 + k * 2 * math.pi / 3 + 0.4
        d = np.abs(-math.sin(a) * x + math.cos(a) * y)
        fwd = (math.cos(a) * x + math.sin(a) * y) > 0
        sh = np.maximum(sh, np.exp(-(d / 0.028) ** 4) * fwd * 0.9)
    ringd = np.abs(R - 0.885)
    sh = np.maximum(sh, (1 - smoothstep(0.02, 0.035, ringd)) * 0.95)
    I *= 1 - sh
    I *= 1 + _noise2(N, int(r.integers(1 << 30)), 2, 10) * 0.03
    return np.clip(I / I.max(), 0, 1)


def window(seed=21004):
    r = rng(seed)
    x, y = _coords()
    R = np.hypot(x, y)
    W, H = 0.66, 0.6                                # opening half-size

    def box(cx, cy, hw, hh, soft):
        return (smoothstep(-soft, soft, hw - np.abs(x - cx)) * smoothstep(-soft, soft, hh - np.abs(y - cy)))
    soft = 0.018
    I = box(0, 0, W, H, soft)
    bars = np.zeros_like(I)
    for i in range(5):
        bx = -W + (i + 1) * 2 * W / 6 + r.normal(0, 0.004)
        bars = np.maximum(bars, box(bx, 0, 0.022, H + 0.1, 0.012))
    for yy in (-0.2, 0.32):
        bars = np.maximum(bars, box(0, yy + r.normal(0, 0.004), W + 0.1, 0.03, 0.012))
    I *= 1 - bars * 0.96
    # grimy glass: mottling + downward run streaks + corner dirt
    g = _noise2(N, int(r.integers(1 << 30)), 2, 40, 1.8)
    streak = standardize(blur_dir(white(N, int(r.integers(1 << 30))), 40, 3.0, math.pi / 2)) * soft_threshold(g, 0.5, 0.8)
    corner = smoothstep(0.35, 0.65, np.maximum(np.abs(x) / W, np.abs(y) / H))
    trans = 0.88 + 0.05 * g - 0.03 * np.clip(streak, 0, None) - 0.12 * corner * (0.5 + 0.5 * np.clip(g, 0, 1))
    I *= np.clip(trans, 0.5, 1)
    I *= 1 - smoothstep(0.9, 0.985, R) * 0.0       # rectangle already inside the circle
    I *= 1 - smoothstep(0.93, 0.99, R)
    return np.clip(I / I.max(), 0, 1)


def preview(cookies):
    """Raw cookies + the flashlight projected onto a wall at 2 m, 30 deg incidence (rough sRGB tonemap)."""
    from PIL import Image
    tiles = [np.repeat(lin_to_srgb(c)[..., None], 3, -1) for c in cookies.values()]
    top = np.concatenate([t[::2, ::2] for t in tiles], 1)           # 4 x 256
    # projection
    res_w, res_h = 1024, 512
    u = (np.arange(res_w) + 0.5) / res_w * 4.0 - 2.0
    v = (np.arange(res_h) + 0.5) / res_h * 2.0 - 1.0
    U, V = np.meshgrid(u, v)
    inc = math.radians(30)
    # wall point P = (U, V) in the wall plane; light at distance 2 along a direction tilted by inc
    L = np.array([math.sin(inc) * 2, 0, 2 * math.cos(inc)])
    Px = U - L[0]; Py = -V - L[1]; Pz = -L[2]
    d = np.sqrt(Px ** 2 + Py ** 2 + Pz ** 2)
    # light frame: forward = -L/|L|
    f = -L / np.linalg.norm(L)
    rgt = np.cross(f, [0, 1, 0]); rgt /= np.linalg.norm(rgt)
    up = np.cross(rgt, f)
    lx = (Px * rgt[0] + Py * rgt[1] + Pz * rgt[2])
    ly = (Px * up[0] + Py * up[1] + Pz * up[2])
    lz = (Px * f[0] + Py * f[1] + Pz * f[2])
    half = math.tan(math.radians(25))
    cu = lx / lz / half; cv = ly / lz / half
    c = cookies['flashlight']
    from scipy import ndimage as ndi_
    ci = ndi_.map_coordinates(c, [(1 - (cv * 0.5 + 0.5)) * N - 0.5, (cu * 0.5 + 0.5) * N - 0.5], order=1, mode='constant')
    cosw = np.abs(Pz) / d
    E = ci * cosw / d ** 2 * 6.0
    wall = 0.35 + 0.03 * standardize(fbm(1024, 5, kmin=2, kmax=60))[:res_h, :res_w]
    col = E * wall
    col = col / (1 + col)
    proj = np.repeat(lin_to_srgb(col)[..., None], 3, -1)
    sheet = np.concatenate([top, proj], 0)
    os.makedirs(PREVIEW_OUT, exist_ok=True)
    Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).save(os.path.join(PREVIEW_OUT, 'cookies_sheet.png'))


def main():
    cookies = {'flashlight': flashlight(), 'cage': cage(), 'fan': fan(), 'window': window()}
    for name, c in cookies.items():
        size = save_webp(to_u8(lin_to_srgb(c), seed=7), os.path.join(OUT, f'{name}.webp'), quality=92)
        update_manifest('cookies', name, f'cookies/{name}.webp')
        log('cookie', name, size, 'mean', round(float(c.mean()), 3))
    if '--nopreview' not in sys.argv:
        preview(cookies)


if __name__ == '__main__':
    main()
