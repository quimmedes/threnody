"""Reusable tileable surface features: scratches, grinder swirls, pits, branching cracks / vessels."""
import math
import numpy as np
from .core import F32, Canvas, splat_points, gauss_blur, rng


def scratches(n, r, count, length=(20, 200), width=(0.3, 1.0), angle=None, angle_jitter=math.pi,
              bend=0.03, value=(0.4, 1.0), profile='cone', centers=None, spread=0.0, seg=10.0, taper=True):
    """Random polyline scratches into a wrap canvas. Returns intensity map (0..~1).
    angle: preferred direction (radians) or None (uniform); centers: optional (k,2) cluster centres with spread px."""
    pad = int(min(n // 2 - 1, max(seg * 12 + width[1] * 3 + 8, 64)))
    c = Canvas(n, pad=pad, combine='max')
    for i in range(count):
        if centers is not None and len(centers):
            cc = centers[int(r.integers(len(centers)))]
            x, y = cc[0] + r.normal(0, spread), cc[1] + r.normal(0, spread)
        else:
            x, y = r.uniform(0, n, 2)
        L = math.exp(r.uniform(math.log(length[0]), math.log(length[1])))
        a = (r.uniform(0, 2 * math.pi) if angle is None else angle + r.uniform(-angle_jitter, angle_jitter))
        m = max(2, int(L / seg) + 1)
        da = r.normal(0, bend, m).cumsum() * 0.5 + r.normal(0, bend * 0.3)
        step = L / (m - 1)
        xs = x + np.concatenate([[0], np.cumsum(np.cos(a + da[1:]) * step)])
        ys = y + np.concatenate([[0], np.cumsum(np.sin(a + da[1:]) * step)])
        w = r.uniform(*width)
        v = r.uniform(*value)
        t = np.linspace(0, 1, m)
        if taper:
            env = np.clip(np.sin(np.pi * np.clip(t * (1 + r.uniform(0, 0.6)), 0, 1)) ** 0.5, 0.05, 1)
        else:
            env = np.ones(m)
        # broken scratches: random dropouts along the length
        env = env * np.where(r.random(m) < 0.12, 0.25, 1.0)
        c.polyline(np.c_[xs, ys], w * (0.35 + 0.65 * env), value=v * env, profile=profile)
    return c.fold()


def swirls(n, r, patches, radius=(60, 200), lines=(25, 70), width=(0.4, 0.8), span=(0.3, 1.2), value=(0.3, 0.8)):
    """Angle-grinder / sanding swirl marks: clusters of concentric partial arcs."""
    pad = int(min(n // 2 - 1, radius[1] * 2.6 + 8))
    c = Canvas(n, pad=pad, combine='max')
    for _ in range(patches):
        cx, cy = r.uniform(0, n, 2)
        R0 = r.uniform(*radius)
        a0 = r.uniform(0, 2 * math.pi)
        for _ in range(int(r.integers(*lines))):
            R = R0 * r.uniform(0.75, 1.25)
            # centre jitter: the disc moved while grinding
            ox, oy = r.normal(0, R0 * 0.25, 2)
            sp = r.uniform(*span)
            st = a0 + r.normal(0, 0.5)
            m = max(3, int(R * sp / 8))
            th = np.linspace(st, st + sp, m)
            xs = cx + ox + R * np.cos(th)
            ys = cy + oy + R * np.sin(th)
            env = np.sin(np.linspace(0, np.pi, m)) ** 0.6
            c.polyline(np.c_[xs, ys], r.uniform(*width), value=r.uniform(*value) * env, profile='cone')
    return c.fold()


def pits(n, r, count, sizes=(0.6, 1.6), mask=None, weights=None):
    """Small round pits (depth map, 0..1). If mask is given, pits are accepted with probability mask."""
    xs = r.uniform(0, n, count * 3)
    ys = r.uniform(0, n, count * 3)
    if mask is not None:
        p = mask[(ys.astype(int)) % n, (xs.astype(int)) % n]
        keep = r.random(len(xs)) < p
        xs, ys = xs[keep][:count], ys[keep][:count]
    else:
        xs, ys = xs[:count], ys[:count]
    out = np.zeros((n, n), F32)
    k = len(xs)
    # several size classes, each blurred (cheap + exact wrap)
    cls = r.integers(0, 3, k)
    for i, s in enumerate(np.linspace(sizes[0], sizes[1], 3)):
        m = cls == i
        if not m.any():
            continue
        w = r.uniform(0.5, 1.0, int(m.sum())) * (2 * math.pi * s * s)
        out += gauss_blur(splat_points(n, xs[m], ys[m], w), s)
    return np.clip(out, 0, 1.5)


def branches(n, r, roots, steps=(40, 120), step_len=4.0, width=(1.0, 3.0), turn=0.12, branch_p=0.05,
             decay=0.72, min_width=0.3, angle=None, angle_bias=0.0, value=1.0, profile='flat', max_depth=5,
             pad=None, taper=0.997):
    """Branching random-walk networks (cracks, veins, vessels). Returns intensity map and a width map."""
    pad = pad or int(min(n // 2 - 1, step_len * 14 + width[1] * 4 + 8))
    c = Canvas(n, pad=pad, combine='max')
    stack = []
    for _ in range(roots):
        x, y = r.uniform(0, n, 2)
        a = r.uniform(0, 2 * math.pi) if angle is None else angle + r.normal(0, 0.3)
        stack.append((x, y, a, r.uniform(*width), int(r.integers(*steps)), 0))
    while stack:
        x, y, a, w, st, depth = stack.pop()
        pts = [(x, y)]
        ws = [w]
        for i in range(st):
            a += r.normal(0, turn)
            if angle is not None and angle_bias:
                da = math.atan2(math.sin(angle - a), math.cos(angle - a))
                a += da * angle_bias
            x += math.cos(a) * step_len
            y += math.sin(a) * step_len
            w *= taper
            pts.append((x, y)); ws.append(w)
            if depth < max_depth and r.random() < branch_p and w * decay > min_width:
                side = 1 if r.random() < 0.5 else -1
                stack.append((x, y, a + side * r.uniform(0.35, 1.1), w * decay, int(st * r.uniform(0.3, 0.7)), depth + 1))
            if w < min_width:
                break
        pts = np.array(pts)
        ws = np.array(ws)
        # taper the tip
        k = min(len(ws), 8)
        ws[-k:] *= np.linspace(1, 0.3, k)
        c.polyline(pts, ws, value=value, profile=profile)
    return c.fold()
