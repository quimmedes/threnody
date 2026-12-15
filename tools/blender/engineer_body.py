"""THRENODY engineer — anatomical base body as a numpy SDF (smooth-min of muscle-group primitives).

The SDF is used (1) to mesh the undersuit (marching cubes), (2) to project/offset armor plates onto the body,
(3) to label vertices with the bone of the closest primitive (skin-weight seeds).
"""
import math
import numpy as np
from mathutils import Vector, Matrix
from skimage import measure

from engineer_skeleton import bone_matrix


# ----------------------------------------------------------------------------------------------- SDF primitives
def _len(a):
    return np.sqrt(np.einsum('ij,ij->i', a, a))


def sd_ellipsoid(P, c, r, R):
    q = (P - c) @ R
    k0 = _len(q / r)
    k1 = _len(q / (r * r))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_round_cone(P, a, b, r1, r2):
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = P - a
    y = pa @ ba
    z = y - l2
    w = pa * l2 - np.outer(y, ba)
    x2 = np.einsum('ij,ij->i', w, w)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - r1
    d1 = np.sqrt(x2 + z2) * il2 - r2
    d2 = np.sqrt(x2 + y2) * il2 - r1
    out = np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))
    return out


def sd_capsule(P, a, b, r):
    pa = P - a
    ba = b - a
    h = np.clip(pa @ ba / float(ba @ ba), 0, 1)
    return _len(pa - np.outer(h, ba)) - r


def sd_rbox(P, c, half, R, rad):
    q = np.abs((P - c) @ R) - (half - rad)
    return _len(np.maximum(q, 0)) + np.minimum(np.max(q, axis=1), 0) - rad


def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Prim:
    __slots__ = ('kind', 'args', 'bone', 'k', 'name', 'sub', 'bbox')

    def __init__(self, kind, args, bone, k=0.02, name='', sub=False):
        self.kind, self.args, self.bone, self.k, self.name, self.sub = kind, args, bone, k, name, sub
        self.bbox = self._bbox()

    def _bbox(self):
        a = self.args
        if self.kind == 'ell':
            c, r, R = a
            ext = np.abs(R) @ r
            return c - ext, c + ext
        if self.kind in ('cone', 'cap'):
            if self.kind == 'cone': p0, p1, r1, r2 = a; rm = max(r1, r2)
            else: p0, p1, rm = a
            return np.minimum(p0, p1) - rm, np.maximum(p0, p1) + rm
        if self.kind == 'box':
            c, half, R, rad = a
            ext = np.abs(R) @ half
            return c - ext, c + ext

    def eval(self, P):
        a = self.args
        if self.kind == 'ell': return sd_ellipsoid(P, *a)
        if self.kind == 'cone': return sd_round_cone(P, *a)
        if self.kind == 'cap': return sd_capsule(P, *a)
        if self.kind == 'box': return sd_rbox(P, *a)

    def mirrored(self):
        M = np.diag([-1.0, 1.0, 1.0])
        a = self.args
        if self.kind == 'ell': args = (a[0] * [-1, 1, 1], a[1], M @ a[2])
        elif self.kind == 'cone': args = (a[0] * [-1, 1, 1], a[1] * [-1, 1, 1], a[2], a[3])
        elif self.kind == 'cap': args = (a[0] * [-1, 1, 1], a[1] * [-1, 1, 1], a[2])
        elif self.kind == 'box': args = (a[0] * [-1, 1, 1], a[1], M @ a[2], a[3])
        bone = self.bone[:-2] + '_r' if self.bone.endswith('_l') else self.bone
        return Prim(self.kind, args, bone, self.k, self.name.replace('_l', '_r'), self.sub)


def A(v):
    return np.array(v, dtype=np.float64)


def frame_of(B, name):
    """(head, X, Y, Z) of a rest bone as numpy arrays."""
    b = B[name]
    M = bone_matrix(b['head'], b['tail'], b['z'])
    R = np.array(M.to_3x3())
    return A(b['head']), R[:, 0], R[:, 1], R[:, 2], float((b['tail'] - b['head']).length)


def rot_cols(x, y, z):
    """3x3 with given (orthonormalized) columns."""
    y = y / np.linalg.norm(y)
    x = x - y * (x @ y); x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def ell(c, r, R, bone, k=0.02, name='', sub=False):
    return Prim('ell', (A(c), A(r), A(R)), bone, k, name, sub)


def cone(a, b, r1, r2, bone, k=0.02, name=''):
    return Prim('cone', (A(a), A(b), float(r1), float(r2)), bone, k, name)


def cap(a, b, r, bone, k=0.02, name=''):
    return Prim('cap', (A(a), A(b), float(r)), bone, k, name)


def rbox(c, half, R, rad, bone, k=0.02, name=''):
    return Prim('box', (A(c), A(half), A(R), float(rad)), bone, k, name)


I3 = np.eye(3)


def Rx(deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, 'X'))


def Ry(deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, 'Y'))


def Rz(deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, 'Z'))


# ----------------------------------------------------------------------------------------------- anatomy
def body_primitives(B):
    """Primitive list for the whole body (without hands). Left side built, then mirrored."""
    C, L = [], []   # centre, left
    # ---------------- torso
    C += [
        ell((0, 0.024, 1.405), (0.150, 0.106, 0.128), I3, 'spine_03', 0.04, 'chest_up'),
        ell((0, 0.032, 1.282), (0.141, 0.106, 0.118), I3, 'spine_02', 0.05, 'chest_lo'),
        ell((0, 0.078, 1.432), (0.118, 0.052, 0.105), I3, 'spine_03', 0.04, 'upperback'),
        ell((0, 0.004, 1.168), (0.121, 0.092, 0.100), I3, 'spine_01', 0.05, 'abdomen'),
        ell((0, -0.052, 1.172), (0.066, 0.040, 0.130), I3, 'spine_01', 0.03, 'rectus'),
        ell((0, 0.020, 1.003), (0.158, 0.098, 0.102), I3, 'pelvis', 0.05, 'pelvis'),
        ell((0, -0.030, 0.915), (0.055, 0.050, 0.055), I3, 'pelvis', 0.03, 'groin'),
        cap((0, 0.036, 1.50), (0, 0.020, 1.70), 0.056, 'neck_01', 0.035, 'neck'),
        ell((0, 0.004, 1.752), (0.077, 0.097, 0.108), I3, 'head', 0.03, 'head'),
        ell((0, -0.040, 1.680), (0.058, 0.055, 0.048), I3, 'head', 0.02, 'jaw'),
        ell((0, 0.112, 1.20), (0.022, 0.012, 0.16), I3, 'spine_01', 0.02, 'spinegroove', True),
    ]
    L += [
        ell((0.067, -0.062, 1.394), (0.083, 0.040, 0.064), Ry(-14), 'spine_03', 0.022, 'pec_l'),
        ell((0.104, 0.058, 1.318), (0.054, 0.066, 0.132), Ry(12), 'spine_02', 0.035, 'lat_l'),
        ell((0.080, 0.098, 1.412), (0.062, 0.026, 0.078), Ry(-8), 'spine_03', 0.025, 'scap_l'),
        cap((0.0, 0.058, 1.566), (0.150, 0.042, 1.516), 0.040, 'spine_03', 0.035, 'trap_l'),
        ell((0.094, 0.014, 1.135), (0.056, 0.074, 0.088), Ry(6), 'spine_01', 0.035, 'oblique_l'),
        ell((0.033, 0.093, 1.185), (0.031, 0.030, 0.150), I3, 'spine_01', 0.02, 'erector_l'),
        ell((0.071, 0.072, 0.950), (0.086, 0.071, 0.099), Rx(-10), 'pelvis', 0.03, 'glute_l'),
        cap((0.045, 0.030, 1.665), (0.019, -0.040, 1.536), 0.016, 'neck_01', 0.015, 'scm_l'),
    ]
    # ---------------- arm (left)
    sh, X, Y, Z, lu = frame_of(B, 'upperarm_l')
    el, Xf, Yf, Zf, lf = frame_of(B, 'lowerarm_l')
    wr = el + Yf * lf
    out = -X  # lateral/superior side of the left arm
    Rua = np.stack([out, Y, Z], 1)
    L += [
        ell(sh + Y * 0.040 + out * 0.020 + Z * 0.004, (0.060, 0.092, 0.064), Rua, 'upperarm_l', 0.035, 'delt_l'),
        cone(sh, el, 0.050, 0.039, 'upperarm_l', 0.02, 'uarm_l'),
        ell(sh + Y * (0.55 * lu) + Z * 0.020, (0.033, 0.095, 0.031), Rua, 'upperarm_l', 0.02, 'biceps_l'),
        ell(sh + Y * (0.42 * lu) - Z * 0.022, (0.037, 0.120, 0.033), Rua, 'upperarm_l', 0.02, 'triceps_l'),
        ell(el, (0.036, 0.034, 0.034), Rua, 'lowerarm_l', 0.02, 'elbow_l'),
    ]
    Rfa = np.stack([-Xf, Yf, Zf], 1)
    L += [
        cone(el, wr, 0.040, 0.027, 'lowerarm_l', 0.02, 'farm_l'),
        ell(el + Yf * (0.27 * lf) + Zf * 0.006 + (-Xf) * 0.004, (0.041, 0.095, 0.033), Rfa, 'lowerarm_l', 0.025, 'farm_flex_l'),
        ell(el + Yf * (0.62 * lf), (0.032, 0.080, 0.025), Rfa, 'lowerarm_twist_01_l', 0.02, 'farm_lo_l'),
    ]
    hw, Xh, Yh, Zh, _ = frame_of(B, 'hand_l')
    L += [ell(hw + Yh * 0.006, (0.030, 0.022, 0.019), np.stack([Xh, Yh, Zh], 1), 'hand_l', 0.015, 'wrist_l')]

    # ---------------- leg (left)
    hip, Xt, Yt, Zt, lt = frame_of(B, 'thigh_l')
    kn, Xc, Yc, Zc, lc = frame_of(B, 'calf_l')
    an = kn + Yc * lc
    lat = np.array([1.0, 0, 0])
    lat_t = lat - Yt * (lat @ Yt); lat_t /= np.linalg.norm(lat_t)
    Rth = np.stack([lat_t, Yt, Zt], 1)
    lat_c = lat - Yc * (lat @ Yc); lat_c /= np.linalg.norm(lat_c)
    Rca = np.stack([lat_c, Yc, Zc], 1)
    L += [
        cone(hip, kn, 0.080, 0.050, 'thigh_l', 0.035, 'thigh_l'),
        ell(hip + Yt * (0.45 * lt) + Zt * 0.028 + lat_t * 0.006, (0.057, 0.200, 0.045), Rth, 'thigh_l', 0.025, 'quad_l'),
        ell(hip + Yt * (0.80 * lt) + Zt * 0.016 - lat_t * 0.026, (0.034, 0.066, 0.030), Rth, 'thigh_l', 0.02, 'vmed_l'),
        ell(hip + Yt * (0.45 * lt) - Zt * 0.030, (0.054, 0.190, 0.042), Rth, 'thigh_l', 0.025, 'hams_l'),
        ell(hip + Yt * (0.28 * lt) - lat_t * 0.036, (0.046, 0.140, 0.050), Rth, 'thigh_l', 0.03, 'adduct_l'),
        ell(hip + Yt * 0.06 + lat_t * 0.060, (0.042, 0.085, 0.052), Rth, 'thigh_l', 0.035, 'tfl_l'),
        ell(kn + Zc * 0.004, (0.049, 0.052, 0.047), Rca, 'calf_l', 0.025, 'knee_l'),
        ell(kn + Zc * 0.040 - Yc * 0.012, (0.025, 0.028, 0.012), Rca, 'calf_l', 0.015, 'patella_l'),
        cone(kn, an, 0.047, 0.030, 'calf_l', 0.025, 'calf_l'),
        ell(kn + Yc * (0.30 * lc) - Zc * 0.030, (0.050, 0.130, 0.038), Rca, 'calf_l', 0.025, 'gastroc_l'),
        ell(kn + Yc * (0.36 * lc) + Zc * 0.018 + lat_c * 0.012, (0.024, 0.140, 0.022), Rca, 'calf_l', 0.02, 'tib_l'),
        ell(an, (0.036, 0.040, 0.035), Rca, 'foot_l', 0.02, 'ankle_l'),
    ]
    prims = C + L + [p.mirrored() for p in L]
    return prims


def hand_primitives(B, side='l'):
    """Gloved hand (undersuit glove) primitives for the left hand; mirror for the right."""
    hw, Xh, Yh, Zh, _ = frame_of(B, 'hand_l')
    Rh = np.stack([Xh, Yh, Zh], 1)

    def hp(x, y, z):
        return hw + Xh * x + Yh * y + Zh * z
    P = []
    P += [
        rbox(hp(-0.002, 0.052, -0.003), (0.041, 0.046, 0.0145), Rh, 0.011, 'hand_l', 0.012, 'palm'),
        ell(hp(0.024, 0.036, -0.013), (0.020, 0.032, 0.015), Rh @ Rz(-20), 'hand_l', 0.012, 'thenar'),
        ell(hp(-0.030, 0.050, -0.010), (0.014, 0.036, 0.013), Rh, 'hand_l', 0.01, 'hypothenar'),
        cone(hp(0, -0.04, 0), hp(0, 0.012, -0.002), 0.030, 0.026, 'hand_l', 0.01, 'wriststub'),
        ell(hp(0.0, 0.004, -0.001), (0.031, 0.022, 0.019), Rh, 'hand_l', 0.012, 'wrist'),
        cap(hp(0.024, 0.090, 0.0), hp(-0.031, 0.081, -0.004), 0.0125, 'hand_l', 0.008, 'knuckles'),
    ]
    radii = {'index': (0.0108, 0.0100, 0.0094, 0.0087), 'middle': (0.0112, 0.0104, 0.0097, 0.0090),
             'ring': (0.0105, 0.0098, 0.0092, 0.0085), 'pinky': (0.0095, 0.0089, 0.0084, 0.0079),
             'thumb': (0.0135, 0.0122, 0.0113, 0.0103)}
    for f, rr in radii.items():
        for i in range(3):
            nm = f'{f}_0{i + 1}_l'
            b = B[nm]
            a, t = A(b['head']), A(b['tail'])
            if i == 2:  # rounded fingertip: shorten so cap ends at tip
                d = (t - a) / np.linalg.norm(t - a)
                t = t - d * rr[3] * 0.8
            P.append(cone(a, t, rr[i], rr[i + 1], nm, 0.003 if i else (0.012 if f == 'thumb' else 0.006), nm))
    if side == 'r':
        P = [p.mirrored() for p in P]
    return P


# ----------------------------------------------------------------------------------------------- evaluation
def sdf_eval(P, prims, labels=False, margin=0.06):
    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    d = np.full(n, 1.0)
    best = np.full(n, 1e9)
    lab = np.full(n, -1, dtype=np.int32)
    for i, pr in enumerate(prims):
        lo, hi = pr.bbox
        m = np.all((P > lo - margin) & (P < hi + margin), axis=1)
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        di = pr.eval(P[idx])
        if pr.sub:
            d[idx] = smax(d[idx], -di, pr.k)
        else:
            d[idx] = smin(d[idx], di, pr.k)
            if labels:
                b = di < best[idx]
                best[idx[b]] = di[b]
                lab[idx[b]] = i
    if labels:
        return d, lab
    return d


def sdf_grid(prims, lo, hi, h, chunk_z=24):
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    nx, ny, nz = [int(math.ceil((hi[i] - lo[i]) / h)) + 1 for i in range(3)]
    xs = lo[0] + np.arange(nx) * h
    ys = lo[1] + np.arange(ny) * h
    zs = lo[2] + np.arange(nz) * h
    vol = np.empty((nx, ny, nz), dtype=np.float32)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    for z0 in range(0, nz, chunk_z):
        zz = zs[z0:z0 + chunk_z]
        Pc = np.stack([np.repeat(X[:, :, None], len(zz), 2), np.repeat(Y[:, :, None], len(zz), 2),
                       np.broadcast_to(zz, (nx, ny, len(zz)))], -1).reshape(-1, 3)
        vol[:, :, z0:z0 + len(zz)] = sdf_eval(Pc, prims).reshape(nx, ny, len(zz))
    return vol, lo


def marching(prims, lo, hi, h):
    vol, lo = sdf_grid(prims, lo, hi, h)
    verts, faces, normals, _ = measure.marching_cubes(vol, level=0.0, spacing=(h, h, h))
    verts = verts + lo
    return verts, faces


def sdf_normal(P, prims, eps=0.0015):
    P = np.asarray(P, float)
    g = np.zeros_like(P)
    for i in range(3):
        e = np.zeros(3); e[i] = eps
        g[:, i] = sdf_eval(P + e, prims) - sdf_eval(P - e, prims)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    return g / np.maximum(n, 1e-9)


def ray_to_level(origins, dirs, prims, level, tmax=0.4, iters=28):
    """For each ray (origin inside the body), find t where sdf == level (marching then bisection)."""
    O = np.asarray(origins, float); D = np.asarray(dirs, float)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    n = len(O)
    steps = 48
    ts = np.linspace(0, tmax, steps)
    prev = sdf_eval(O, prims) - level
    t_lo = np.zeros(n); t_hi = np.full(n, tmax); found = np.zeros(n, bool)
    for k in range(1, steps):
        cur = sdf_eval(O + D * ts[k], prims) - level
        hit = (~found) & (prev < 0) & (cur >= 0)
        t_lo[hit] = ts[k - 1]; t_hi[hit] = ts[k]; found |= hit
        prev = np.where(found, prev, cur)
        if found.all(): break
    for _ in range(iters):
        tm = 0.5 * (t_lo + t_hi)
        v = sdf_eval(O + D * tm[:, None], prims) - level
        inside = v < 0
        t_lo = np.where(inside, tm, t_lo)
        t_hi = np.where(inside, t_hi, tm)
    t = 0.5 * (t_lo + t_hi)
    t[~found] = np.nan
    return t
