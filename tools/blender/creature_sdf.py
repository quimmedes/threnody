"""Creature SDF sculpting toolkit (numpy) for THRENODY creatures.

Signed distance trees of anatomical primitives (round cones, ellipsoids, boxes, tori...) combined with
smooth unions/subtractions, plus vectorised Perlin noise for wrinkles / veins / striations. Meshing is done
block-wise with skimage marching cubes on a narrow band around the surface (coarse grid -> fine blocks), so
very fine voxel sizes (2-4 mm) are affordable for a 2 m creature.

Every leaf primitive carries `tags` (dict): e.g. {'bone': 'calf_l', 'group': 'skin'} used later for material
classification (nearest-surface primitive group) and skin weights (soft ownership).
"""
import math
import numpy as np

BIG = 1e3


# =========================================================================================== noise
class Noise:
    """Vectorised improved Perlin noise (3D), deterministic per seed."""

    _G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                   [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]],
                  dtype=np.float64)

    def __init__(self, seed=0):
        rng = np.random.RandomState(seed)
        p = rng.permutation(256)
        self.perm = np.concatenate([p, p, p]).astype(np.int64)

    def noise(self, P):
        P = np.asarray(P, dtype=np.float64)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64); zi = np.floor(z).astype(np.int64)
        xf = x - xi; yf = y - yi; zf = z - zi
        xi &= 255; yi &= 255; zi &= 255
        u = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
        v = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
        w = zf * zf * zf * (zf * (zf * 6 - 15) + 10)
        pm = self.perm
        A = pm[xi] + yi; AA = pm[A] + zi; AB = pm[A + 1] + zi
        B = pm[xi + 1] + yi; BA = pm[B] + zi; BB = pm[B + 1] + zi
        G = self._G

        def grad(h, dx, dy, dz):
            g = G[h & 15]
            return g[:, 0] * dx + g[:, 1] * dy + g[:, 2] * dz

        x1 = xf - 1; y1 = yf - 1; z1 = zf - 1
        n000 = grad(pm[AA], xf, yf, zf); n100 = grad(pm[BA], x1, yf, zf)
        n010 = grad(pm[AB], xf, y1, zf); n110 = grad(pm[BB], x1, y1, zf)
        n001 = grad(pm[AA + 1], xf, yf, z1); n101 = grad(pm[BA + 1], x1, yf, z1)
        n011 = grad(pm[AB + 1], xf, y1, z1); n111 = grad(pm[BB + 1], x1, y1, z1)
        nx00 = n000 + u * (n100 - n000); nx10 = n010 + u * (n110 - n010)
        nx01 = n001 + u * (n101 - n001); nx11 = n011 + u * (n111 - n011)
        nxy0 = nx00 + v * (nx10 - nx00); nxy1 = nx01 + v * (nx11 - nx01)
        return nxy0 + w * (nxy1 - nxy0)  # ~[-1,1]

    def fbm(self, P, octaves=4, lac=2.03, gain=0.5):
        P = np.asarray(P, dtype=np.float64)
        s = np.zeros(len(P)); a = 1.0; f = 1.0; tot = 0.0
        for o in range(octaves):
            s += a * self.noise(P * f + o * 17.31)
            tot += a; a *= gain; f *= lac
        return s / tot

    def ridged(self, P, octaves=3, lac=2.1, gain=0.5, sharp=2.0):
        """1 on ridge lines (vein-like networks), 0 away."""
        P = np.asarray(P, dtype=np.float64)
        s = np.zeros(len(P)); a = 1.0; f = 1.0; tot = 0.0
        for o in range(octaves):
            n = 1.0 - np.abs(self.noise(P * f + o * 31.7))
            s += a * n ** sharp
            tot += a; a *= gain; f *= lac
        return s / tot


# =========================================================================================== math helpers
def nrm(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def frame_from(y_axis, up_hint=(0, 0, 1)):
    """Orthonormal frame (columns x,y,z) with given y axis."""
    y = nrm(y_axis)
    h = np.asarray(up_hint, dtype=np.float64)
    if abs(np.dot(h, y)) > 0.95:
        h = np.array([1.0, 0, 0]) if abs(y[0]) < 0.9 else np.array([0, 1.0, 0])
    x = nrm(np.cross(y, h))
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def rot_axis(axis, ang):
    a = nrm(axis); c, s = math.cos(ang), math.sin(ang); x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    if k <= 0: return np.maximum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


# =========================================================================================== nodes
class Node:
    tags = None
    aabb = None  # (lo, hi)
    cutter = False  # True if used subtractively / as intersection (no weight ownership)

    def eval(self, P):
        raise NotImplementedError

    def leaves(self):
        return [self]


def _box_of_points(pts, pad):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return pts.min(0) - pad, pts.max(0) + pad


class RoundCone(Node):
    """Capsule with radii r1 at a and r2 at b (iq's exact round cone)."""

    def __init__(self, a, b, r1, r2=None, tags=None):
        self.a = np.asarray(a, dtype=np.float64); self.b = np.asarray(b, dtype=np.float64)
        self.r1 = float(r1); self.r2 = float(r1 if r2 is None else r2)
        self.tags = tags or {}
        r = max(self.r1, self.r2)
        self.aabb = _box_of_points([self.a, self.b], r)
        ba = self.b - self.a
        self.l2 = float(np.dot(ba, ba))
        rr = self.r1 - self.r2
        self.a2 = self.l2 - rr * rr
        self.il2 = 1.0 / max(self.l2, 1e-12)

    def eval(self, P):
        a, b, r1, r2 = self.a, self.b, self.r1, self.r2
        ba = b - a
        if self.l2 < 1e-10:
            return np.linalg.norm(P - a, axis=1) - max(r1, r2)
        pa = P - a
        y = pa @ ba
        z = y - self.l2
        xv = pa * self.l2 - np.outer(y, ba)
        x2 = np.einsum('ij,ij->i', xv, xv)
        y2 = y * y * self.l2
        z2 = z * z * self.l2
        rr = r1 - r2
        k = np.sign(rr) * rr * rr * x2
        out = np.empty(len(P))
        c1 = np.sign(z) * self.a2 * z2 > k
        c2 = np.sign(y) * self.a2 * y2 < k
        c3 = ~(c1 | c2)
        out[c1] = np.sqrt(x2[c1] + z2[c1]) * self.il2 - r2
        c2 &= ~c1
        out[c2] = np.sqrt(x2[c2] + y2[c2]) * self.il2 - r1
        out[c3] = (np.sqrt(x2[c3] * self.a2 * self.il2) + y[c3] * rr) * self.il2 - r1
        return out


class Ellipsoid(Node):
    """Ellipsoid with radii (rx,ry,rz) in local frame R (columns = local axes in world)."""

    def __init__(self, c, radii, R=None, tags=None):
        self.c = np.asarray(c, dtype=np.float64); self.r = np.asarray(radii, dtype=np.float64)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
        self.tags = tags or {}
        ext = np.abs(self.R) @ self.r
        self.aabb = (self.c - ext, self.c + ext)

    def eval(self, P):
        q = (P - self.c) @ self.R  # local coords
        k0 = np.linalg.norm(q / self.r, axis=1)
        k1 = np.linalg.norm(q / (self.r * self.r), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


class Box(Node):
    def __init__(self, c, half, R=None, rnd=0.0, tags=None):
        self.c = np.asarray(c, dtype=np.float64); self.h = np.asarray(half, dtype=np.float64)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
        self.rnd = rnd; self.tags = tags or {}
        ext = np.abs(self.R) @ self.h
        self.aabb = (self.c - ext, self.c + ext)

    def eval(self, P):
        q = np.abs((P - self.c) @ self.R) - (self.h - self.rnd)
        out = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
        return out - self.rnd


class Plane(Node):
    """Half-space: distance to plane through c with normal n (positive on +n side). Bounded by an aabb."""

    def __init__(self, c, n, bounds, tags=None):
        self.c = np.asarray(c, dtype=np.float64); self.n = nrm(n); self.tags = tags or {}
        self.aabb = (np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64))

    def eval(self, P):
        return (P - self.c) @ self.n


class Torus(Node):
    def __init__(self, c, R_major, r_minor, frame=None, tags=None):
        self.c = np.asarray(c, dtype=np.float64); self.Rm = R_major; self.rm = r_minor
        self.F = np.eye(3) if frame is None else np.asarray(frame, dtype=np.float64)  # local z = axis
        self.tags = tags or {}
        e = R_major + r_minor
        self.aabb = (self.c - e, self.c + e)

    def eval(self, P):
        q = (P - self.c) @ self.F
        qx = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - self.Rm
        return np.sqrt(qx * qx + q[:, 2] ** 2) - self.rm


class Func(Node):
    """Arbitrary SDF function f(P)->d with given aabb."""

    def __init__(self, f, aabb, tags=None):
        self.f = f; self.aabb = (np.asarray(aabb[0], float), np.asarray(aabb[1], float)); self.tags = tags or {}

    def eval(self, P):
        return self.f(P)


class Displace(Node):
    """child + f(P) (f returns offsets; positive = shrink inward)."""

    def __init__(self, child, f, amp):
        self.child = child; self.f = f; self.amp = amp
        lo, hi = child.aabb
        self.aabb = (lo - amp, hi + amp)
        self.tags = child.tags

    def eval(self, P):
        return self.child.eval(P) + self.f(P)

    def leaves(self):
        return self.child.leaves()


class Group(Node):
    """Sequential CSG: ops = list of (mode, node, k) with mode in {'add','sub','int'}."""

    def __init__(self, ops=None, tags=None, pad=0.0):
        self.ops = []
        self.tags = tags or {}
        self.pad = pad
        self.aabb = None
        for o in (ops or []):
            self.op(*o)

    def op(self, mode, node, k=0.0):
        self.ops.append((mode, node, float(k)))
        if mode != 'add':
            for lf in node.leaves():
                lf.cutter = True
        if mode == 'add':
            lo, hi = node.aabb
            lo = lo - k; hi = hi + k
            if self.aabb is None: self.aabb = (lo, hi)
            else: self.aabb = (np.minimum(self.aabb[0], lo), np.maximum(self.aabb[1], hi))
        return node

    def add(self, node, k=0.0): return self.op('add', node, k)
    def sub(self, node, k=0.0): return self.op('sub', node, k)
    def inter(self, node, k=0.0): return self.op('int', node, k)

    def eval(self, P, margin=0.03):
        d = np.full(len(P), BIG)
        for mode, node, k in self.ops:
            lo, hi = node.aabb
            m = margin + k
            inside = np.all((P >= lo - m) & (P <= hi + m), axis=1)
            if mode == 'int':
                dn = np.full(len(P), BIG)
                if inside.any(): dn[inside] = node.eval(P[inside])
                d = smax(d, dn, k)
                continue
            if not inside.any(): continue
            idx = np.nonzero(inside)[0]
            dn = node.eval(P[idx])
            if mode == 'add':
                d[idx] = smin(d[idx], dn, k)
            else:
                d[idx] = smax(d[idx], -dn, k)
        return d

    def leaves(self):
        out = []
        for mode, node, k in self.ops:
            for lf in node.leaves():
                out.append(lf)
        return out


def chain(points, radii, tags=None, k=0.0):
    """Smooth tube through points with per-point radii -> Group of round cones."""
    g = Group(tags=tags)
    for i in range(len(points) - 1):
        g.add(RoundCone(points[i], points[i + 1], radii[i], radii[i + 1], tags=tags), k)
    return g


def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = [np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3)]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + (t ** 3) * p3


# =========================================================================================== meshing
def mesh_sdf(fn, lo, hi, h, coarse=4, band=None, block=64, verbose=True):
    """Narrow-band block-wise marching cubes of SDF fn over box [lo,hi] at voxel size h.
    Returns (verts (N,3) float64, faces (M,3) int64), outward-facing triangles (CCW seen from outside)."""
    from skimage.measure import marching_cubes
    import time
    t0 = time.time()
    lo = np.asarray(lo, dtype=np.float64); hi = np.asarray(hi, dtype=np.float64)
    H = h * coarse
    nf = np.ceil((hi - lo) / H).astype(int) * coarse + 1  # fine grid dims (points)
    nc = (nf - 1) // coarse + 1
    if band is None: band = 1.8 * H
    # ---- coarse grid
    gx = lo[0] + np.arange(nc[0]) * H; gy = lo[1] + np.arange(nc[1]) * H; gz = lo[2] + np.arange(nc[2]) * H
    C = np.empty(tuple(nc), dtype=np.float32)
    for i in range(nc[0]):
        Y, Z = np.meshgrid(gy, gz, indexing='ij')
        P = np.stack([np.full(Y.size, gx[i]), Y.ravel(), Z.ravel()], axis=1)
        C[i] = fn(P).reshape(len(gy), len(gz))
    if verbose: print(f'  coarse grid {tuple(nc)} in {time.time() - t0:.1f}s')
    # ---- fine blocks
    allv = []; allf = []; nv = 0
    nb = np.ceil((nf - 1) / block).astype(int)
    nevals = 0
    for bi in range(nb[0]):
        for bj in range(nb[1]):
            for bk in range(nb[2]):
                i0 = np.array([bi, bj, bk]) * block
                i1 = np.minimum(i0 + block, nf - 1)
                # coarse cells covering block
                c0 = i0 // coarse; c1 = np.minimum((i1 + coarse - 1) // coarse, nc - 1)
                sub = C[c0[0]:c1[0] + 1, c0[1]:c1[1] + 1, c0[2]:c1[2] + 1]
                if sub.min() > band or sub.max() < -band:
                    continue
                if not (sub.min() < band and sub.max() > -band):
                    continue
                # fine grid points in block (inclusive ends)
                fx = np.arange(i0[0], i1[0] + 1); fy = np.arange(i0[1], i1[1] + 1); fz = np.arange(i0[2], i1[2] + 1)
                # trilinear interpolation of coarse
                def interp_axis(f, n):
                    c = f / coarse
                    ci = np.minimum(np.floor(c).astype(int), n - 2)
                    return ci, c - ci
                ix, tx = interp_axis(fx, nc[0]); iy, ty = interp_axis(fy, nc[1]); iz, tz = interp_axis(fz, nc[2])
                IX, IY, IZ = np.meshgrid(ix, iy, iz, indexing='ij')
                TX, TY, TZ = np.meshgrid(tx, ty, tz, indexing='ij')
                c000 = C[IX, IY, IZ]; c100 = C[IX + 1, IY, IZ]; c010 = C[IX, IY + 1, IZ]; c110 = C[IX + 1, IY + 1, IZ]
                c001 = C[IX, IY, IZ + 1]; c101 = C[IX + 1, IY, IZ + 1]; c011 = C[IX, IY + 1, IZ + 1]; c111 = C[IX + 1, IY + 1, IZ + 1]
                F = (((c000 * (1 - TX) + c100 * TX) * (1 - TY) + (c010 * (1 - TX) + c110 * TX) * TY) * (1 - TZ) +
                     ((c001 * (1 - TX) + c101 * TX) * (1 - TY) + (c011 * (1 - TX) + c111 * TX) * TY) * TZ).astype(np.float32)
                near = np.abs(F) < band
                if not near.any():
                    continue
                NX, NY, NZ = np.nonzero(near)
                P = np.stack([lo[0] + fx[NX] * h, lo[1] + fy[NY] * h, lo[2] + fz[NZ] * h], axis=1)
                vals = np.empty(len(P), dtype=np.float32)
                CH = 300000
                for s in range(0, len(P), CH):
                    vals[s:s + CH] = fn(P[s:s + CH])
                nevals += len(P)
                F[NX, NY, NZ] = vals
                if F.min() >= 0 or F.max() <= 0:
                    continue
                try:
                    v, f, _, _ = marching_cubes(F, level=0.0, spacing=(h, h, h), allow_degenerate=False)
                except Exception:
                    continue
                v += lo + i0 * h
                allv.append(v); allf.append(f + nv); nv += len(v)
    V = np.concatenate(allv); Fc = np.concatenate(allf)
    # weld duplicates on block boundaries
    key = np.round(V / (h * 1e-3)).astype(np.int64)
    _, uidx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    V2 = V[uidx]; F2 = inv[Fc]
    good = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = F2[good]
    # skimage (gradient 'descent') winding is already CCW seen from outside for inside-negative SDFs.
    if verbose: print(f'  mesh {len(V2)} verts {len(F2)} tris, {nevals / 1e6:.2f}M fine evals, {time.time() - t0:.1f}s')
    return V2, F2


def leaf_distances(leaves, P, margin=0.05):
    """Matrix (len(P), len(leaves)) of primitive distances (BIG outside aabb+margin)."""
    D = np.full((len(P), len(leaves)), BIG, dtype=np.float32)
    for j, lf in enumerate(leaves):
        lo, hi = lf.aabb
        inside = np.all((P >= lo - margin) & (P <= hi + margin), axis=1)
        if inside.any():
            D[inside, j] = lf.eval(P[inside])
    return D
