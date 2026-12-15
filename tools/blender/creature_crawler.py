"""THRENODY — Crawler: skeleton, SDF anatomy, auxiliary parts and animation clips.

Layout (Blender: Z up, creature faces -Y, origin on the floor under the body centre):
a human torso turned upside down and carried prone, lengthwise, torn waist forward: the back with its spine ridge
and shoulder blades on top, the chest split open along the sternum underneath with the sternum halves peeled outward.
The ribs have been pulled out of the split chest and walk the body: six heavy rib-legs, fleshy and muscle-wrapped at
the root, exposed bone further out: a flat, twisting rib section (sharp lower border, rounded crest, costal groove),
snapped twice into three pieces with jagged splintered ends, hinged by lumpy gristle knots with a dark pit at each
break, cracked along and across, tapering into a hooked claw; every leg bowed differently (one broken mid-shaft and
held together by sinew). The head is sunk into the belly at the front, facing forward, jaw dislocated and hanging.
Torn neck stump at the rear, arms torn off at the shoulders, viscera hanging out underneath, sores and stretch tears
all over the skin.
"""
import math
import numpy as np
from creature_sdf import Noise, Node, Group, RoundCone, Ellipsoid, Displace, chain, bezier, nrm, rot_axis
from creature_mesh import needle, tube
from creature_husk_parts import blunt_tooth
from creature_rig import E, keys, ease, lerp, smoothstep


def V3(x, y, z):
    return np.array([x, y, z], dtype=np.float64)


SIDES = (('l', 1.0), ('r', -1.0))
LEGS = ('f', 'm', 'b')
LEG_NAMES = [k + s for k in LEGS for s, _ in SIDES]  # fl fr ml mr bl br
BODY_Z = 0.39


def T(bone, grp='skin', **kw):
    d = {'bone': bone, 'grp': grp}
    d.update(kw)
    return d


# =========================================================================================== skeleton
# left-side base layout: rib root on the split-chest edge (underneath), arch joint, floor contact, shaft lengths
LEGBASE = {
    'f': dict(p0=V3(0.120, -0.035, 0.300), p1=V3(0.270, -0.130, 0.450), c=V3(0.420, -0.400, 0.0), L2=0.29, L3=0.31),
    'm': dict(p0=V3(0.135, 0.090, 0.290), p1=V3(0.305, 0.080, 0.460), c=V3(0.500, 0.020, 0.0), L2=0.29, L3=0.32),
    'b': dict(p0=V3(0.125, 0.205, 0.300), p1=V3(0.270, 0.300, 0.450), c=V3(0.410, 0.540, 0.0), L2=0.28, L3=0.31),
}
# asymmetry: scale (0.88..1.12), rib bow, shaft bows, claw hook size; 'mr' is broken mid-shaft (and the shortest)
LEGVAR = {
    'fl': dict(s=1.04, bow=0.050, b2=0.020, b3=-0.012, hook=0.014),
    'fr': dict(s=0.95, bow=0.035, b2=0.030, b3=-0.006, hook=0.021),
    'ml': dict(s=1.12, bow=0.060, b2=0.012, b3=-0.016, hook=0.011),
    'mr': dict(s=0.88, bow=0.045, b2=0.000, b3=-0.010, hook=0.017, broken=True),
    'bl': dict(s=0.96, bow=0.040, b2=0.024, b3=-0.004, hook=0.023),
    'br': dict(s=1.08, bow=0.055, b2=0.016, b3=-0.018, hook=0.012),
}
LEG_PARENT = {'f': 'pelvis', 'm': 'spine_02', 'b': 'spine_03'}


def leg_points(n):
    """[P0 root, P1 arch joint, P2 outer joint, P3 claw base, P4 floor contact] for leg n ('fl', 'mr', ...)."""
    k = n[0]; sx = 1.0 if n[1] == 'l' else -1.0
    b = LEGBASE[k]; v = LEGVAR[n]; m = V3(sx, 1, 1); s = v['s']
    p0 = b['p0'] * m
    p1 = p0 + (b['p1'] * m - p0) * V3(s, s, 1.0)
    c = p0 + (b['c'] * m - p0) * V3(s, s, 0.0); c[2] = 0.0
    p3 = c + V3(-0.006 * sx, 0.0, 0.045)
    L2 = b['L2'] * s; L3 = b['L3'] * s
    d = p3 - p1; D = min(np.linalg.norm(d), L2 + L3 - 1e-3); dn = nrm(d)
    a = (L2 * L2 - L3 * L3 + D * D) / (2 * D)
    h = math.sqrt(max(L2 * L2 - a * a, 0.0))
    pole = V3(sx * 0.6, 0, 1.0)
    pole = nrm(pole - dn * np.dot(pole, dn))
    p2 = p1 + dn * a + pole * h
    return [p0, p1, p2, p3, c]


def crawler_bones():
    B = []

    def add(name, h, t, parent=None, connect=False, roll=0.0):
        B.append(dict(name=name, head=tuple(h), tail=tuple(t), parent=parent, connect=connect, roll=roll))

    add('root', V3(0, 0, 0), V3(0, -0.15, 0))
    add('pelvis', V3(0, 0.030, BODY_Z), V3(0, -0.090, BODY_Z), 'root')
    add('spine_01', V3(0, -0.090, BODY_Z), V3(0, -0.200, BODY_Z - 0.005), 'pelvis', True)
    add('head', V3(0, -0.215, 0.330), V3(0, -0.340, 0.315), 'spine_01')
    add('jaw', V3(0, -0.258, 0.285), V3(0.004, -0.325, 0.168), 'head')
    add('spine_02', V3(0, 0.030, BODY_Z), V3(0, 0.160, BODY_Z + 0.005), 'pelvis')
    add('spine_03', V3(0, 0.160, BODY_Z + 0.005), V3(0, 0.280, BODY_Z + 0.010), 'spine_02', True)
    add('neck_01', V3(0, 0.280, 0.415), V3(0, 0.365, 0.430), 'spine_03')
    for j, sx in ((1, 1.0), (2, -1.0)):  # dangling viscera
        a = V3(0.03 * sx, -0.165, 0.285)
        add(f'tendril_{j}_01', a, a + V3(0.004 * sx, -0.010, -0.080), 'spine_01')
        add(f'tendril_{j}_02', a + V3(0.004 * sx, -0.010, -0.080), a + V3(0.008 * sx, -0.016, -0.160), f'tendril_{j}_01', True)
    for k in LEGS:
        for s, sx in SIDES:
            P = leg_points(k + s)
            n = f'leg_{k}{s}'
            add(n + '_1', P[0], P[1], LEG_PARENT[k])
            add(n + '_2', P[1], P[2], n + '_1', True)
            add(n + '_3', P[2], P[3], n + '_2', True)
            add(n + '_tip', P[3], P[4], n + '_3', True)
    return B


def _frame(n, along=V3(0, 1, 0)):
    n = nrm(n)
    t2 = along - n * np.dot(along, n)
    if np.linalg.norm(t2) < 1e-6: t2 = V3(1, 0, 0) - n * n[0]
    t2 = nrm(t2); t1 = np.cross(t2, n)
    return np.stack([t1, t2, n], 1)


def _ybone(y):
    return 'spine_01' if y < -0.09 else ('pelvis' if y < 0.03 else ('spine_02' if y < 0.16 else 'spine_03'))


# =========================================================================================== flat rib bone
# Cross-section of a rib, in units of the half-width W (u) and half-thickness T (v), counter-clockwise: a sharp lower
# border at u = -1, a blunt upper border at u = +1, the outer face (v > 0) in two flat facets meeting at a crest, the
# inner face flatter. Under a camera-side light a flat, twisting band shades in bands along its length and changes
# width in silhouette, where a round tube shows one even highlight.
RIB_PROFILE = np.array([(-1.00, 0.00), (-0.90, -0.20), (-0.55, -0.55), (0.10, -0.80), (0.70, -0.78), (0.97, -0.42),
                        (1.00, 0.00), (0.97, 0.42), (0.70, 0.78), (0.15, 1.12), (-0.55, 0.62), (-0.90, 0.24)])


def _sd_profile(u, v, W, T, prof=RIB_PROFILE):
    """Signed distance (negative inside) from points (u, v) to the polygon prof scaled per point by (W, T)."""
    d2 = np.full(len(u), np.inf); sg = np.ones(len(u))
    for i in range(len(prof)):
        j = i - 1
        viu = prof[i, 0] * W; viv = prof[i, 1] * T
        eu = prof[j, 0] * W - viu; ev = prof[j, 1] * T - viv
        wu = u - viu; wv = v - viv
        t = np.clip((wu * eu + wv * ev) / np.maximum(eu * eu + ev * ev, 1e-14), 0.0, 1.0)
        bu = wu - eu * t; bv = wv - ev * t
        d2 = np.minimum(d2, bu * bu + bv * bv)
        c1 = v >= viv; c2 = v < viv + ev; c3 = eu * wv > ev * wu
        sg = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -sg, sg)
    return sg * np.sqrt(d2)


def _seg2d_dist(s, u, Q, wq):
    """Distance from points (s, u) to the 2D polyline Q (k, 2), and the polyline half-width wq interpolated there."""
    best = np.full(len(s), np.inf); wb = np.zeros(len(s))
    for a in range(len(Q) - 1):
        es = Q[a + 1, 0] - Q[a, 0]; eu = Q[a + 1, 1] - Q[a, 1]
        ws = s - Q[a, 0]; wu = u - Q[a, 1]
        t = np.clip((ws * es + wu * eu) / max(es * es + eu * eu, 1e-14), 0.0, 1.0)
        d = np.hypot(ws - es * t, wu - eu * t)
        m = d < best
        best = np.where(m, d, best); wb = np.where(m, wq[a] + (wq[a + 1] - wq[a]) * t, wb)
    return best, wb


class SweptBone(Node):
    """A flat bone swept along a dense centreline C (~1 mm spacing): the RIB_PROFILE section scaled by per-sample
    half-width W and half-thickness T, turned by a per-sample twist (radians) about a parallel-transported frame that
    starts with the wide axis along U0. Optional jagged fracture cuts at either end (cut = (s, jag(un, vn)): the end
    face recedes by jag metres from arc length s) and cracks: dicts with face (+1 outer, -1 inner, 0 both), Q (k, 2)
    polyline in (arc length m, u / W), w (k,) half-widths m, depth m. Distances are taken in the frame of the nearest
    centreline sample, which is accurate near the surface (the centreline bends gently)."""

    def __init__(self, C, U0, W, T, twist, tags, cut0=None, cut1=None, cracks=(), noise=None, bump=0.0, rnd=0.0010,
                 groove=True):
        from scipy.spatial import cKDTree
        C = np.asarray(C, float)
        S = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        tan = np.gradient(C, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        U = np.zeros_like(C)
        u = np.asarray(U0, float) - tan[0] * np.dot(U0, tan[0]); U[0] = u / np.linalg.norm(u)
        for i in range(1, len(C)):
            u = U[i - 1] - tan[i] * np.dot(U[i - 1], tan[i]); U[i] = u / np.linalg.norm(u)
        Vb = np.cross(tan, U)
        th = np.broadcast_to(np.asarray(twist, float), (len(C),))
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        self.C, self.S, self.tan = C, S, tan
        self.U = c * U + s * Vb; self.V = -s * U + c * Vb
        self.W = np.broadcast_to(np.asarray(W, float), (len(C),)).copy()
        self.T = np.broadcast_to(np.asarray(T, float), (len(C),)).copy()
        self.L = float(S[-1]); self.tree = cKDTree(C)
        self.cut0, self.cut1, self.cracks = cut0, cut1, list(cracks)
        self.nz, self.bump, self.rnd, self.groove = noise, bump, rnd, groove
        self.tags = tags
        ext = max(self.W.max(), self.T.max()) + 0.006
        self.aabb = (C.min(0) - ext, C.max(0) + ext)

    def at(self, s):
        """Centreline point, tangent, wide axis, thin axis, W, T at arc length s."""
        i = int(np.clip(np.searchsorted(self.S, s), 0, len(self.S) - 1))
        return self.C[i], self.tan[i], self.U[i], self.V[i], self.W[i], self.T[i]

    def local(self, P):
        _, i = self.tree.query(P)
        d = P - self.C[i]
        u = np.einsum('ij,ij->i', d, self.U[i]); v = np.einsum('ij,ij->i', d, self.V[i])
        s = self.S[i] + np.einsum('ij,ij->i', d, self.tan[i])
        return i, s, u, v

    def _crack_d(self, s, u, cr):
        Wc = cr['W']
        d2, w = _seg2d_dist(s, u, np.column_stack([cr['Q'][:, 0], cr['Q'][:, 1] * Wc]), cr['w'])
        return d2, w

    def eval(self, P):
        i, s, u, v = self.local(P)
        W = self.W[i]; T = self.T[i]
        d = _sd_profile(u, v, W, T) - self.rnd
        if self.groove:  # costal groove along the inner face, above the sharp border
            d = np.maximum(d, -(np.hypot(u + 0.50 * W, v + 0.66 * T) - 0.30 * T))
        un = u / W; vn = v / T
        if self.cut0 is not None: d = np.maximum(d, self.cut0[0] + self.cut0[1](un, vn) - s)
        else: d = np.maximum(d, -s)
        if self.cut1 is not None: d = np.maximum(d, s - (self.cut1[0] - self.cut1[1](un, vn)))
        else: d = np.maximum(d, s - self.L)
        for cr in self.cracks:
            m = (s > cr['Q'][:, 0].min() - 0.01) & (s < cr['Q'][:, 0].max() + 0.01)
            if not m.any(): continue
            d2, w = self._crack_d(s[m], u[m], cr)
            cut = np.minimum(w - d2, d[m] + cr['depth'])
            if cr['face']: cut = np.minimum(cut, cr['face'] * v[m])
            d[m] = np.maximum(d[m], cut)
        if self.bump: d = d + self.bump * self.nz.noise(P * 95.0)
        return d

    def crack_amount(self, P, fall=0.0035):
        """0..1: how far inside (or how close to) a crack each point lies (for the Mask)."""
        i, s, u, v = self.local(P)
        out = np.zeros(len(P))
        for cr in self.cracks:
            m = (s > cr['Q'][:, 0].min() - 0.01) & (s < cr['Q'][:, 0].max() + 0.01)
            if cr['face']: m &= cr['face'] * v > -0.3 * self.T[i]
            if not m.any(): continue
            d2, w = self._crack_d(s[m], u[m], cr)
            out[m] = np.maximum(out[m], np.clip(1.0 - (d2 - w) / fall, 0, 1))
        return out


def _jag(seed, depth, slant):
    """Fracture-face recession (m) over the section (un, vn in -1..1): a slanted break with sharp teeth."""
    nzj = Noise(seed)
    ph = (seed * 0.618) % 1.0

    def f(un, vn):
        tri = 4.0 * np.abs(((un * 1.7 + vn * 0.4 + ph) % 1.0) - 0.5) - 1.0
        n = nzj.noise(np.stack([un * 2.6, vn * 1.3, np.full_like(un, 0.37)], 1))
        return depth * np.clip(0.5 + 0.38 * slant * un + 0.34 * tri + 0.30 * n, 0.0, 1.0)
    return f


def _bowed(A, B, n, terms):
    """Centreline from A to B (n samples) offset by sum of amp * dir * shape(t) terms (all zero at both ends)."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    C = A[None] + (B - A)[None] * t
    for amp, dirv, shape in terms:
        C = C + amp * np.asarray(dirv, float)[None] * shape(t)
    return C


def _cracks_for(rs, s_lo, s_hi, n_long, n_trans, W_at):
    """Random cracks on a bone piece between arc lengths s_lo..s_hi (m); W_at(s) = half-width there."""
    out = []
    for _ in range(n_long):
        ln = rs.uniform(0.040, 0.085)
        s0 = rs.uniform(s_lo, max(s_lo + 1e-3, s_hi - ln))
        k = rs.randint(6, 10)
        ss = np.linspace(s0, min(s0 + ln, s_hi), k)
        uu = np.clip(rs.uniform(-0.45, 0.55) + np.cumsum(rs.uniform(-0.13, 0.13, k)), -0.8, 0.85)
        w = rs.uniform(0.0019, 0.0025) * np.concatenate([[0.45], np.ones(k - 2), [0.45]])
        out.append(dict(face=int(rs.choice([-1, 1, 1])), Q=np.column_stack([ss, uu]), w=w,
                        depth=rs.uniform(0.0040, 0.0060), W=W_at(ss.mean())))
    for _ in range(n_trans):
        sc = rs.uniform(s_lo + 0.25 * (s_hi - s_lo), s_lo + 0.75 * (s_hi - s_lo))
        uu = np.linspace(-1.25, 1.25, 7)
        ss = sc + np.cumsum(rs.uniform(-0.004, 0.004, 7))
        out.append(dict(face=0, Q=np.column_stack([ss, uu]), w=np.full(7, rs.uniform(0.0016, 0.0020)),
                        depth=rs.uniform(0.0030, 0.0042), W=W_at(sc)))
    return out


# =========================================================================================== sculpt
REFS = {}
CLS = []  # (node, group, bias)


def crawler_sdf(seed=3):
    CLS.clear(); REFS.clear()
    nz, nz2, nz3 = Noise(seed), Noise(seed + 5), Noise(seed + 9)
    rng = np.random.RandomState(seed + 1)
    root = Group()
    Z = BODY_Z

    # ------------------------------------------------------------------ torso, prone: back up, chest down
    torso = Group()
    bc = V3(0, 0.100, Z + 0.005)
    barrel = Ellipsoid(bc, (0.150, 0.185, 0.118), tags=T('spine_02'))

    def rib_disp(P):
        q = P - bc
        th = np.arctan2(q[:, 0], -q[:, 2])  # 0 = underside (sternum), +-pi = top (spine)
        fa = 1.0 - np.abs(th) / math.pi
        s = (P[:, 1] + 0.075 * fa - 0.02) / 0.034 + 0.18 * nz2.noise(P * V3(3, 1, 3))
        prof = (0.5 + 0.5 * np.cos(2 * math.pi * s)) ** 5.0
        m_open = np.clip((np.abs(th) - 0.55) / 0.3, 0, 1)
        m_spine = np.clip((math.pi - np.abs(th)) / 0.75, 0, 1)
        m_y = np.clip((P[:, 1] + 0.06) / 0.04, 0, 1) * np.clip((0.29 - P[:, 1]) / 0.04, 0, 1)
        return (-0.010 * prof + 0.0035 * (1 - prof)) * m_open * m_spine * m_y * (0.7 + 0.3 * nz.noise(P * 9.0))

    torso.add(Displace(barrel, rib_disp, 0.011))
    torso.add(Ellipsoid(V3(0, -0.115, Z - 0.005), (0.124, 0.118, 0.104), tags=T('spine_01')), 0.06)  # belly / waist
    torso.add(Ellipsoid(V3(0, -0.010, Z), (0.118, 0.08, 0.100), tags=T('pelvis')), 0.05)

    def ztop(y):
        zb = bc[2] + 0.118 * math.sqrt(max(0.0, 1 - ((y - bc[1]) / 0.185) ** 2))
        za = Z - 0.005 + 0.104 * math.sqrt(max(0.0, 1 - ((y + 0.115) / 0.118) ** 2))
        return max(zb, za)

    for s, sx in SIDES:
        torso.add(Ellipsoid(V3(0.040 * sx, 0.035, Z + 0.099), (0.033, 0.240, 0.026), tags=T('spine_02')), 0.024)  # erector (spine furrow between)
        torso.add(Ellipsoid(V3(0.035 * sx, -0.150, Z + 0.083), (0.030, 0.075, 0.024), tags=T('spine_01')), 0.02)  # lumbar erector
        torso.add(RoundCone(V3(0.030 * sx, 0.330, Z + 0.075), V3(0.135 * sx, 0.268, Z + 0.088), 0.022, 0.014, tags=T('spine_03')), 0.03)  # trapezius
        torso.add(Ellipsoid(V3(0.122 * sx, 0.120, Z + 0.030), (0.040, 0.120, 0.060), R=rot_axis((0, 1, 0), 0.5 * sx), tags=T('spine_02')), 0.035)  # latissimus
        R = rot_axis((0, 1, 0), 0.38 * sx) @ rot_axis((0, 0, 1), -0.18 * sx)
        torso.add(Ellipsoid(V3(0.088 * sx, 0.200, Z + 0.102), (0.066, 0.085, 0.019), R=R, tags=T('spine_03')), 0.014)  # scapula
        torso.add(RoundCone(V3(0.050 * sx, 0.118, Z + 0.104), V3(0.115 * sx, 0.165, Z + 0.088), 0.0075, 0.0065, tags=T('spine_03')), 0.008)  # inferior angle edge
        torso.add(RoundCone(V3(0.034 * sx, 0.150, Z + 0.112), V3(0.050 * sx, 0.262, Z + 0.108), 0.0075, 0.0070, tags=T('spine_03')), 0.010)  # medial border
        torso.add(RoundCone(V3(0.044 * sx, 0.226, Z + 0.118), V3(0.140 * sx, 0.252, Z + 0.080), 0.0110, 0.0095, tags=T('spine_03')), 0.010)  # scapular spine
        torso.add(Ellipsoid(V3(0.140 * sx, 0.258, Z + 0.078), (0.017, 0.014, 0.011), tags=T('spine_03')), 0.008)  # acromion
        torso.add(Ellipsoid(V3(0.155 * sx, 0.262, Z + 0.010), (0.055, 0.056, 0.066), tags=T('spine_03')), 0.04)  # shoulder
        if sx > 0:  # left: upper-arm stump dangling from the shoulder
            torso.add(RoundCone(V3(0.165, 0.280, Z - 0.005), V3(0.215, 0.318, Z - 0.125), 0.037, 0.029, tags=T('spine_03')), 0.03)
            torso.add(Ellipsoid(V3(0.190, 0.296, Z - 0.055), (0.030, 0.034, 0.045), R=rot_axis((0, 1, 0), 0.35), tags=T('spine_03')), 0.02)  # biceps/deltoid
        else:
            torso.add(RoundCone(V3(0.165 * sx, 0.280, Z - 0.005), V3(0.212 * sx, 0.292, Z - 0.045), 0.038, 0.034, tags=T('spine_03')), 0.03)  # arm torn off
        for y in (-0.10, 0.03, 0.15):  # skin sagging between the leg roots
            torso.add(Ellipsoid(V3(0.128 * sx, y, Z - 0.088), (0.034, 0.048, 0.040), tags=T(_ybone(y))), 0.035)
    for y in np.linspace(-0.19, 0.285, 16):  # spinous processes in the furrow, under taut skin
        r = 0.0115 if y < 0.0 else 0.0095
        torso.add(Ellipsoid(V3(0, y, ztop(y) + 0.003), (r * 0.8, r, r * 1.1), tags=T(_ybone(y))), 0.006)
    torso.add(RoundCone(V3(0, 0.265, Z + 0.035), V3(0, 0.352, Z + 0.045), 0.052, 0.046, tags=T('neck_01')), 0.04)  # neck stump

    # sores, ulcers and stretch tears: raised rim (skin) + pit (flesh / gore)
    Ps = np.stack([rng.uniform(-0.17, 0.17, 80000), rng.uniform(-0.24, 0.32, 80000), rng.uniform(Z - 0.12, Z + 0.15, 80000)], 1)
    Ps = Ps[np.abs(torso.eval(Ps)) < 0.0015]
    hh = 0.002
    G = np.stack([torso.eval(Ps + V3(hh, 0, 0)) - torso.eval(Ps - V3(hh, 0, 0)),
                  torso.eval(Ps + V3(0, hh, 0)) - torso.eval(Ps - V3(0, hh, 0)),
                  torso.eval(Ps + V3(0, 0, hh)) - torso.eval(Ps - V3(0, 0, hh))], 1)
    Ns = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    ok = (Ns[:, 2] > -0.3) & (np.abs(Ps[:, 0]) > 0.012)
    roots = [leg_points(n)[0] for n in LEG_NAMES]
    for r0 in roots: ok &= np.linalg.norm(Ps - r0, axis=1) > 0.06
    Ps, Ns = Ps[ok], Ns[ok]
    picked = []
    for i in rng.permutation(len(Ps)):
        if all(np.linalg.norm(Ps[i] - Ps[j]) > 0.052 for j in picked): picked.append(i)
        if len(picked) >= 24: break
    rims = Group(); pits = []
    for j, i in enumerate(picked):
        c, n = Ps[i], Ns[i]
        bone = _ybone(c[1])
        if j % 8 == 5:  # flayed patch: skin torn away, raw muscle underneath
            R = _frame(n, V3(rng.uniform(-1, 1), 1, 0)); r = rng.uniform(0.022, 0.034)
            rims.add(Ellipsoid(c - n * 0.0005, (r * 1.25, r * 1.05, 0.004), R=R, tags=T(bone)), 0.005)
            pit = Ellipsoid(c + n * 0.0022, (r, r * 0.8, 0.0045), R=R, tags=T(bone, 'flesh', cutpen=1))
            pits.append((pit, 'flesh'))
        elif j % 3 == 2:  # stretch tear: long, narrow, along the body
            R = _frame(n, V3(0, 1, 0)); L = rng.uniform(0.022, 0.040); w = rng.uniform(0.0035, 0.0055)
            rims.add(Ellipsoid(c - n * 0.001, (w * 1.9, L * 1.1, 0.004), R=R, tags=T(bone)), 0.004)
            pit = Ellipsoid(c + n * 0.0025, (w, L, 0.0075), R=R, tags=T(bone, 'flesh', cutpen=1))
            pits.append((pit, 'flesh'))
        else:  # ulcer / sore
            R = _frame(n, V3(1, 0, 0)); r = rng.uniform(0.008, 0.017)
            rims.add(Ellipsoid(c - n * 0.0005, (r * 1.55, r * 1.4, 0.0045), R=R, tags=T(bone)), 0.004)
            pit = Ellipsoid(c + n * 0.003, (r, r * 0.85, 0.0075), R=R, tags=T(bone, 'gore', cutpen=1))
            pits.append((pit, 'gore'))
    torso.add(rims, 0.003)

    hc = V3(0, -0.262, 0.322)  # where the head is sunk into the belly

    def skin_detail(P):
        veins = np.clip((nz2.ridged(P * V3(9, 5, 9), 2, sharp=10.0) - 0.70) / 0.30, 0, 1) * np.clip(nz3.noise(P * 2.5) * 1.6 + 0.2, 0, 1)
        sag = nz.fbm(P * 7.0, 3)
        crease = nz3.ridged(P * V3(16, 30, 16) + 2.0, 2, sharp=7.0)  # fine wrinkles, mostly across the body
        # hanging folds on the flanks and lower sides, puckered skin around the leg roots and around the sunk head
        flank = np.clip((np.abs(P[:, 0]) - 0.05) / 0.05, 0, 1) * np.clip((Z + 0.06 - P[:, 2]) / 0.08, 0, 1)
        folds = np.sin(P[:, 2] * 2 * math.pi / 0.020 + 5.0 * nz.noise(P * 9.0) + 2.0 * np.sin(P[:, 1] * 30.0)) * flank
        folds *= np.clip(nz3.noise(P * 5.0 + 4.0) * 1.5 + 0.55, 0, 1)  # in patches, not a uniform accordion
        pucker = np.zeros(len(P))
        for r0 in roots:
            d = np.linalg.norm(P - r0, axis=1)
            pucker += np.sin(d * 2 * math.pi / 0.016 + 3.0 * nz2.noise(P * 20.0)) * np.clip(1 - d / 0.12, 0, 1)
        dh = np.linalg.norm((P - hc) * V3(1.0, 0.8, 1.0), axis=1)
        pucker += 1.2 * np.sin(dh * 2 * math.pi / 0.017 + 3.0 * nz2.noise(P * 18.0)) * np.clip((dh - 0.07) / 0.02, 0, 1) * np.clip(1 - (dh - 0.07) / 0.09, 0, 1)
        # stretch marks: thin parallel grooves where the skin is pulled tight over the ribs and around the leg roots
        dirn = P[:, 1] * 0.8 + P[:, 2] * 0.6
        striae = (0.5 + 0.5 * np.sin(dirn * 2 * math.pi / 0.0065 + 2.0 * nz.noise(P * 25.0))) ** 8 * np.clip(nz3.noise(P * 6.0) * 2.0 - 0.2, 0, 1)
        bump = nz3.fbm(P * 24.0, 2)
        return (-0.0030 * veins - 0.0026 * sag + 0.0024 * crease + 0.0028 * folds + 0.0020 * pucker + 0.0012 * striae
                - 0.0012 * bump)

    # scars: raised, slightly twisted welts
    scars = Group()
    for k in range(10):
        i = rng.randint(len(Ps))
        c, n = Ps[i], Ns[i]
        if any(np.linalg.norm(c - r0) < 0.07 for r0 in roots): continue
        R = _frame(n, V3(rng.uniform(-1, 1), rng.uniform(-1, 1), 0.2))
        L = rng.uniform(0.03, 0.07)
        pts = np.array([c + R @ V3(0.006 * math.sin(t * 5 + k), L * (t - 0.5), 0.0) for t in np.linspace(0, 1, 6)])
        scars.add(chain(pts, np.linspace(0.0024, 0.0018, 6), tags=T(_ybone(c[1]))), 0.002)
    torso.add(scars, 0.002)

    # wounds: split chest (underneath), torn neck, arm sockets, torn waist (pelvis ripped off)
    opening = Group()
    opening.add(Ellipsoid(V3(0, 0.110, Z - 0.135), (0.076, 0.178, 0.072), tags=T('spine_02', 'gore', cutpen=1)))
    cav = Ellipsoid(V3(0, 0.110, Z - 0.055), (0.098, 0.156, 0.062), tags=T('spine_02', 'flesh', cutpen=1))
    opening.add(cav, 0.03)
    neck_cut = Ellipsoid(V3(0, 0.372, Z + 0.047), (0.040, 0.030, 0.038), tags=T('neck_01', 'gore', cutpen=1))
    arm_cuts = [Ellipsoid(V3(0.222, 0.322, Z - 0.140), (0.030, 0.030, 0.016), R=rot_axis((1, 0, 0), 0.3), tags=T('spine_03', 'gore', cutpen=1)),
                Ellipsoid(V3(-0.226, 0.296, Z - 0.058), (0.022, 0.030, 0.030), R=rot_axis((0, 1, 0), -0.75), tags=T('spine_03', 'gore', cutpen=1))]
    waist_cut = Ellipsoid(V3(0, -0.226, Z + 0.045), (0.075, 0.035, 0.052), tags=T('spine_01', 'gore', cutpen=1))

    def ragged(P):
        return 0.008 * nz3.fbm(P * V3(30, 12, 30), 2) + 0.004 * nz.noise(P * 70)

    open_d = Displace(opening, ragged, 0.012)
    waist_d = Displace(Group([('add', waist_cut, 0.0)]), ragged, 0.012)
    skin = Displace(torso, skin_detail, 0.006)
    body = Group()
    body.add(skin)
    body.sub(open_d, 0.012)
    body.sub(neck_cut, 0.01)
    body.sub(waist_d, 0.01)
    arm_cuts = [Displace(Group([('add', c, 0.0)]), ragged, 0.012) for c in arm_cuts]
    for c in arm_cuts: body.sub(c, 0.008)
    for pit, g in pits: body.sub(pit, 0.003)
    root.add(body)
    CLS.append((skin, 'skin', 0.0))
    CLS.append((Displace(Group([('add', cav, 0.0)]), ragged, 0.012), 'flesh', 0.0015))
    CLS.append((open_d, 'gore', -0.0035))
    CLS.append((waist_d, 'gore', -0.003))
    CLS.append((neck_cut, 'gore', -0.0035))
    for c in arm_cuts: CLS.append((c, 'gore', -0.0045))
    for pit, g in pits: CLS.append((pit, g, -0.0025))

    # ------------------------------------------------------------------ viscera sagging out of the split chest
    vis = Group()
    for s, sx in SIDES:
        vis.add(Ellipsoid(V3(0.056 * sx, 0.130, Z - 0.090), (0.042, 0.092, 0.042), tags=T('spine_02', 'flesh')), 0.02)  # lung
    vis.add(Ellipsoid(V3(0.012, 0.030, Z - 0.098), (0.038, 0.048, 0.040), R=rot_axis((0, 1, 0), 0.4), tags=T('spine_02', 'flesh')), 0.02)  # heart
    vis.add(chain(bezier(V3(0.012, 0.060, Z - 0.125), V3(0.0, 0.11, Z - 0.140), V3(-0.01, 0.18, Z - 0.125), V3(0.0, 0.245, Z - 0.085), 7),
                  np.linspace(0.013, 0.010, 7), tags=T('spine_02', 'gore')), 0.008)  # aorta
    for k in range(5):
        a = k * 1.3
        vis.add(RoundCone(V3(0.04 * math.cos(a), -0.060 + 0.012 * k, Z - 0.095 - 0.01 * math.sin(a)),
                          V3(-0.04 * math.cos(a + 0.8), -0.045 + 0.012 * k, Z - 0.105), 0.016, 0.015, tags=T('pelvis', 'flesh')), 0.01)

    def vis_d(P):
        return 0.003 * nz.fbm(P * 40, 2) + 0.0015 * nz2.noise(P * V3(120, 30, 120))

    visd = Displace(vis, vis_d, 0.005)
    root.add(visd, 0.012)
    CLS.append((visd, 'flesh', 0.0005))

    # ------------------------------------------------------------------ exposed bone
    bones = Group()
    for s, sx in SIDES:
        # sternum halves peeled outward / downward along the split
        st = bezier(V3(0.068 * sx, -0.055, Z - 0.100), V3(0.100 * sx, 0.040, Z - 0.132), V3(0.106 * sx, 0.150, Z - 0.132), V3(0.086 * sx, 0.252, Z - 0.104), 9)
        for o in (0.0, 0.010):
            bones.add(chain(st + V3(o * sx, 0, -o * 0.4), np.linspace(0.0105, 0.009, 9), tags=T('spine_02', 'bone')), 0.004)
        for y0, dn in ((0.035, 0.075), (0.145, 0.09), (-0.065, 0.055)):  # broken short ribs hanging out
            p0 = V3(0.098 * sx, y0, Z - 0.108)
            pts = bezier(p0, p0 + V3(0.03 * sx, 0.0, -dn * 0.5), p0 + V3(0.055 * sx, 0.01, -dn * 0.9), p0 + V3(0.065 * sx, 0.018, -dn), 5)
            bones.add(chain(pts, np.linspace(0.0088, 0.0022, 5), tags=T('spine_02', 'bone')), 0.003)
        if sx > 0:
            bones.add(RoundCone(V3(0.212, 0.314, Z - 0.110), V3(0.226, 0.330, Z - 0.168), 0.0125, 0.0100, tags=T('spine_03', 'bone')), 0.004)  # humerus out of the stump
            bones.add(RoundCone(V3(0.226, 0.330, Z - 0.168), V3(0.222, 0.336, Z - 0.184), 0.0095, 0.0030, tags=T('spine_03', 'bone')), 0.002)  # splintered end
        else:
            bones.add(RoundCone(V3(0.200 * sx, 0.290, Z - 0.040), V3(0.236 * sx, 0.298, Z - 0.075), 0.0125, 0.0105, tags=T('spine_03', 'bone')), 0.004)  # humerus head
        bones.add(RoundCone(V3(0.060 * sx, 0.300, Z - 0.080), V3(0.128 * sx, 0.335, Z - 0.105), 0.0092, 0.0058, tags=T('spine_03', 'bone')), 0.004)  # clavicle stump
    bones.add(RoundCone(V3(0, 0.340, Z + 0.055), V3(0.004, 0.402, Z + 0.065), 0.013, 0.010, tags=T('neck_01', 'bone')), 0.004)  # cervical vertebra
    bones.add(Ellipsoid(V3(0.004, 0.402, Z + 0.065), (0.022, 0.010, 0.012), tags=T('neck_01', 'bone')), 0.004)
    bones.add(RoundCone(V3(0, -0.170, Z + 0.070), V3(0.0, -0.238, Z + 0.078), 0.015, 0.011, tags=T('spine_01', 'bone')), 0.004)  # lumbar stub
    root.add(bones, 0.004)
    CLS.append((bones, 'bone', 0.001))

    # ------------------------------------------------------------------ head sunk into the belly, facing forward
    hd = Group()
    hd.add(Ellipsoid(V3(0, -0.232, 0.330), (0.068, 0.078, 0.080), tags=T('head')))
    hd.add(Ellipsoid(V3(0, -0.292, 0.358), (0.054, 0.030, 0.028), tags=T('head')), 0.03)  # brow
    hd.add(Ellipsoid(V3(0, -0.292, 0.318), (0.050, 0.034, 0.044), tags=T('head')), 0.03)  # face
    hd.add(Ellipsoid(V3(0, -0.300, 0.286), (0.036, 0.026, 0.019), tags=T('head')), 0.02)  # maxilla
    for s, sx in SIDES:
        hd.add(Ellipsoid(V3(0.046 * sx, -0.300, 0.318), (0.016, 0.016, 0.011), tags=T('head')), 0.014)  # cheekbone
        hd.add(Ellipsoid(V3(0.030 * sx, -0.318, 0.352), (0.021, 0.010, 0.0075), tags=T('head')), 0.012)  # brow ridge
        hd.add(RoundCone(V3(0.085 * sx, -0.180, 0.300), V3(0.052 * sx, -0.288, 0.345), 0.011, 0.007, tags=T('head')), 0.02)  # belly skin over skull
    hd.add(RoundCone(V3(0, -0.322, 0.342), V3(0, -0.344, 0.310), 0.0075, 0.0105, tags=T('head')), 0.010)  # nose bridge -> tip
    for s, sx in SIDES:
        hd.add(Ellipsoid(V3(0.011 * sx, -0.336, 0.306), (0.0085, 0.007, 0.006), tags=T('head')), 0.006)  # nostril wing
    jaw = Group()
    for s, sx in SIDES:
        dl = 0.012 if sx > 0 else 0.0  # dislocated: left side hangs lower
        pts = bezier(V3(0.054 * sx, -0.258, 0.290 - dl * 0.3), V3(0.051 * sx, -0.270, 0.235 - dl * 0.6), V3(0.042 * sx, -0.300, 0.190 - dl), V3(0.004, -0.325, 0.168 - dl * 0.5), 7)
        jaw.add(chain(pts, np.linspace(0.0125, 0.0135, 7), tags=T('jaw')), 0.01)
    jaw.add(Ellipsoid(V3(0.002, -0.290, 0.197), (0.028, 0.034, 0.011), tags=T('jaw', 'flesh')), 0.012)  # tongue
    hd.add(jaw, 0.012)
    hcarve = Group()
    sock = Ellipsoid(V3(0.027, -0.322, 0.335), (0.016, 0.020, 0.0145), tags=T('head', 'gore', cutpen=1))  # left: empty socket
    lid = Ellipsoid(V3(-0.027, -0.327, 0.336), (0.015, 0.010, 0.010), tags=T('head', 'skin'))             # right: sunken lid
    slit = Ellipsoid(V3(-0.027, -0.336, 0.336), (0.012, 0.004, 0.0016), tags=T('head', 'gore', cutpen=1))
    nostr = [Ellipsoid(V3(0.006 * sx, -0.346, 0.302), (0.003, 0.005, 0.0032), tags=T('head', 'gore', cutpen=1)) for s, sx in SIDES]
    mouth = Ellipsoid(V3(0, -0.310, 0.268), (0.032, 0.040, 0.016), tags=T('head', 'gore', cutpen=1))
    for c in [sock, lid, slit, mouth] + nostr: hcarve.add(c)
    for s, sx in SIDES:
        hcarve.add(Ellipsoid(V3(0.055 * sx, -0.288, 0.296), (0.012, 0.024, 0.016), tags=T('head', 'skin')), 0.012)  # sunken cheek
    for c, b in ((sock, -0.0015), (slit, -0.001), (mouth, -0.001)): CLS.append((c, 'gore', b))
    for c in nostr: CLS.append((c, 'gore', -0.001))

    def head_d(P):
        wr = nz3.ridged(P * V3(40, 22, 60) + 1.0, 2, sharp=6.0)  # wrinkles, mostly horizontal across the face
        return -0.0016 * nz2.ridged(P * 18.0, 2, sharp=8.0) - 0.0013 * nz.fbm(P * 14, 3) + 0.0014 * wr

    head_g = Group()
    head_g.add(Displace(hd, head_d, 0.003))
    head_g.sub(hcarve, 0.004)
    eye = Ellipsoid(V3(0.027, -0.319, 0.334), (0.0095, 0.0075, 0.0085), tags=T('head', 'flesh'))  # shrivelled eye
    head_g.add(eye, 0.002)
    root.add(head_g, 0.03)
    CLS.append((head_g, 'skin', 0.0))
    CLS.append((jaw, 'skin', 0.0))
    CLS.append((eye, 'flesh', 0.001))

    # ------------------------------------------------------------------ rib legs
    # Each leg is a rib pulled out of the split chest and snapped twice. The three bone pieces are flat (RIB_PROFILE:
    # wide and thin, a crest on the outer face, a sharp lower border, a groove on the inner face), taper, twist and bow
    # differently on every leg. Every break is a jagged fracture with a hollow marrow pit in each bone end, long
    # splinters, and a lumpy knot of gristle that hinges the pieces and gapes in a dark pit between the bone ends.
    legs = Group(); tend = Group(); wrap = Group(); knots = Group(); pits = Group(); marrow = Group()
    REFS['leg_bones'] = []
    up = V3(0, 0, 1)

    def piece(C, U0, W, Th, tw, bn, rs, cut0=None, cut1=None, n_long=3, n_trans=1, lo=0.08, hi=0.92, flare0=False,
              flare1=False):
        Cn = np.asarray(C)
        L = float(np.sum(np.linalg.norm(np.diff(Cn, axis=0), axis=1)))
        t = np.linspace(0.0, 1.0, len(Cn)); sarr = t * L
        nzp = Noise(int(rs.randint(1, 10 ** 6)))
        irr = 1.0 + 0.09 * nzp.noise(np.stack([sarr * 14.0, np.full_like(t, 0.3), np.full_like(t, 0.7)], 1))
        fl = np.ones_like(t)  # bone flares toward a fracture (thickness change at the break)
        if flare0: fl = fl + 0.28 * np.exp(-(sarr / 0.034) ** 2)
        if flare1: fl = fl + 0.28 * np.exp(-((L - sarr) / 0.034) ** 2)
        sb = SweptBone(Cn, U0, W * irr * fl, Th * (0.94 + 0.06 * irr) * fl, tw, tags=T(bn, 'bone'), cut0=cut0, cut1=cut1,
                       noise=nz3, bump=0.0004)
        s_lo = max(lo * sb.L, cut0[0] + 0.012 if cut0 else 0.0)
        s_hi = min(hi * sb.L, cut1[0] - 0.014 if cut1 else sb.L)
        if s_hi > s_lo + 0.02:
            sb.cracks = _cracks_for(rs, s_lo, s_hi, n_long, n_trans, lambda x: sb.at(x)[4])
        legs.add(sb, 0.002)
        REFS['leg_bones'].append(sb)
        return sb

    def fracture(sb, s_end, sign, bn, rs, n_spl, toward):
        """Marrow pit in a fracture face and splinters out of it. sign = +1: the piece ends at s_end (bone runs toward
        +s), -1: the piece starts there."""
        c, tn, U, Vv, W, Th = sb.at(s_end)
        ax = tn * sign
        R = np.stack([U, Vv, tn], 1)
        marrow.add(Ellipsoid(c - ax * 0.003, (0.46 * W, 0.42 * Th, 0.010), R=R, tags=T(bn, 'gore', cutpen=1)), 0.002)
        for _ in range(n_spl):
            base = c - ax * 0.010 + U * W * rs.uniform(-0.65, 0.65) + Vv * Th * rs.uniform(-0.5, 0.5)
            side = rs.normal(0, 1, 3) + toward * 0.9
            side = nrm(side - ax * np.dot(side, ax))
            d = nrm(ax * rs.uniform(0.3, 0.8) + side * rs.uniform(0.55, 1.15))
            L = rs.uniform(0.036, 0.062)
            legs.add(RoundCone(base, base + d * L, rs.uniform(0.0052, 0.0070), 0.0008, tags=T(bn, 'bone')), 0.002)
        return c

    def knot(J, r, bn, axis, convex, rs):
        """Gristle knot at a break: a lumpy sleeve along the bone, wider than it, hanging toward the concave side, with
        torn ligament cords around it; a dark pit gapes on its outer side between the two bone ends."""
        g = Group()
        e1 = nrm(axis); e2 = nrm(np.cross(e1, convex)); e3 = np.cross(e1, e2)
        g.add(Ellipsoid(J - convex * r * 0.12, (r * rs.uniform(1.15, 1.35), r * rs.uniform(0.80, 0.95), r * rs.uniform(0.72, 0.88)),
                        R=np.stack([e1, e2, e3], 1), tags=T(bn, 'flesh')))
        for _ in range(rs.randint(4, 6)):
            dd = nrm(rs.normal(0, 1, 3) - convex * 0.3)
            rr = r * rs.uniform(0.35, 0.55)
            g.add(Ellipsoid(J + dd * r * rs.uniform(0.55, 0.85), (rr, rr * rs.uniform(0.7, 1.0), rr * rs.uniform(0.6, 0.9)),
                            R=rot_axis(rs.normal(0, 1, 3), rs.uniform(0, math.pi)), tags=T(bn, 'flesh')), 0.010)
        for o in (-1.0, 1.0):  # torn ligaments wound around the bone ends
            a = J - e1 * r * 1.15 + e2 * o * r * 0.55; b = J + e1 * r * 1.15 - e2 * o * r * 0.55
            mid = J + (e3 * 0.85 * rs.choice([-1.0, 1.0]) + e2 * o * 0.25) * r * 0.9
            g.add(chain(np.array([a, mid, b]), [r * 0.20, r * 0.25, r * 0.19], tags=T(bn, 'flesh')), 0.006)
        knots.add(g, 0.010)
        npit = nrm(convex + up * 0.7 + rs.normal(0, 0.12, 3))
        f1 = nrm(e1 - npit * np.dot(e1, npit)); f2 = np.cross(npit, f1)
        pits.add(Ellipsoid(J + npit * r * 0.62, (r * 0.72, r * 0.46, r * 0.62), R=np.stack([f1, f2, npit], 1),
                           tags=T(bn, 'gore', cutpen=1)))
        return npit

    def face_chain(sb, s_a, s_b, toward, r_a, r_b, bn, nseg=4, u_off=0.0):
        """Tendon lying on the face of a bone piece that turns toward `toward` (flesh)."""
        pts = []
        for x in np.linspace(s_a, s_b, nseg + 1):
            c, tn, U, Vv, W, Th = sb.at(x)
            f = Vv if np.dot(Vv, toward) >= 0 else -Vv
            pts.append(c + f * (Th * 0.85 + 0.0015) + U * W * u_off)
        tend.add(chain(np.array(pts), np.linspace(r_a, r_b, nseg + 1), tags=T(bn, 'flesh')), 0.004)

    def sin_t(t): return np.sin(math.pi * t)
    def s_t(t): return np.sin(2 * math.pi * t)

    for k in LEGS:
        for s, sx in SIDES:
            nm = k + s; li = LEG_NAMES.index(nm)
            P = leg_points(nm); v = LEGVAR[nm]
            n = f'leg_{nm}'
            rs = np.random.RandomState(140 + li)
            tw_sign = 1.0 if li in (0, 3, 4) else -1.0  # twist sense differs between legs
            out = nrm(V3(sx, 0, 0) + (P[1] - P[0]) * V3(0, 1, 0) * 2.0)
            # segment 1: the rib, bowed out around the flank (muscle-wrapped at the root)
            flat = nrm(np.cross(P[1] - P[0], out))
            cps = (P[0], P[0] + (P[1] - P[0]) * 0.28 + out * v['bow'] + up * 0.01,
                   P[0] + (P[1] - P[0]) * 0.68 + out * v['bow'] * 0.9 + up * 0.03, P[1])
            rib = bezier(*cps, 10)
            pn = nrm(np.cross(P[2] - P[1], P[3] - P[2]))  # normal of the leg's bending plane: the rib's wide axis
            c1 = nrm((P[0] + P[2]) * 0.5 - P[1]); c2 = nrm((P[1] + P[3]) * 0.5 - P[2])  # concave sides at the joints
            r1 = 0.036 * rs.uniform(0.90, 1.15); r2 = 0.031 * rs.uniform(0.90, 1.15)
            g1 = 0.44 * r1; g2 = 0.44 * r2  # bone ends stop this far short of the joint, inside the knot
            Cr = bezier(*cps, 200)
            t1 = np.linspace(0, 1, len(Cr))
            L1 = float(np.sum(np.linalg.norm(np.diff(Cr, axis=0), axis=1)))
            j1 = (L1 - g1, _jag(1000 + li, rs.uniform(0.007, 0.011), rs.choice([-1.0, 1.0])))
            rib_sb = piece(Cr, flat, 0.0245 - 0.0030 * t1, 0.0094 - 0.0010 * t1, tw_sign * rs.uniform(0.45, 0.75) * t1,
                           n + '_1', rs, cut1=j1, n_long=1, n_trans=1, lo=0.66, flare1=True)
            # muscle wrapping the proximal rib (torn intercostal / serratus), ending in a bloody frayed cuff
            for i in range(7):
                rr = 0.036 - 0.0030 * i
                wrap.add(Ellipsoid(rib[i] + flat * 0.003 * (i % 2) + up * 0.002 * (i % 3), (rr, rr * 1.15, rr * 0.85), tags=T(n + '_1', 'flesh')), 0.014)
            wrap.add(Ellipsoid(rib[7], (0.024, 0.024, 0.019), tags=T(n + '_1', 'gore')), 0.008)
            for uo in (-0.35, 0.3):  # torn tendon strips running on from the muscle cuff onto the bare bone
                face_chain(rib_sb, 0.64 * L1, L1 - g1 - 0.012, up + out * 0.3 * uo, 0.0048, 0.0028, n + '_1', nseg=3, u_off=uo)
            # segment 2 (P1 -> P2): bowed in and out of the leg plane, an S-bend, a kink on some legs
            b2 = nrm(np.cross(np.cross(P[2] - P[1], up), P[2] - P[1]))
            asym = rs.uniform(-0.6, 0.6)
            terms = [(v['b2'] * 1.15 * rs.uniform(0.8, 1.3), b2, lambda t, a=asym: np.sin(math.pi * t) * (1 + a * (t - 0.5))),
                     (rs.uniform(0.008, 0.022) * rs.choice([-1, 1]), pn, sin_t),
                     (rs.uniform(0.004, 0.011) * rs.choice([-1, 1]), b2, s_t)]
            if rs.rand() < 0.6:
                tk = rs.uniform(0.35, 0.65); dk = nrm(b2 * rs.uniform(-1, 1) + pn * rs.uniform(-1, 1))
                terms.append((rs.uniform(0.006, 0.013), dk, lambda t, tk=tk: np.minimum(t / tk, (1 - t) / (1 - tk))))
            C2 = _bowed(P[1], P[2], 240, terms)
            t2 = np.linspace(0, 1, len(C2))
            L2 = float(np.sum(np.linalg.norm(np.diff(C2, axis=0), axis=1)))
            W2 = 0.0225 * (1 - 0.13 * np.sin(math.pi * t2)); Th2 = 0.0082 * (1 - 0.10 * np.sin(math.pi * t2))
            tw2 = rs.uniform(-0.25, 0.25) + tw_sign * -1.0 * rs.uniform(0.8, 1.3) * t2
            j21 = (g1, _jag(1100 + li, rs.uniform(0.007, 0.011), rs.choice([-1.0, 1.0])))
            j22 = (L2 - g2, _jag(1200 + li, rs.uniform(0.006, 0.010), rs.choice([-1.0, 1.0])))
            if v.get('broken'):  # broken mid-shaft, the halves displaced and held together by sinew
                S2 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(C2, axis=0), axis=1))])
                sK = 0.50 * L2; gK = 0.011
                iA = int(np.searchsorted(S2, sK + 0.02)); iB = int(np.searchsorted(S2, sK - 0.02)); sB0 = float(S2[iB])
                side = nrm(np.cross(nrm(P[2] - P[1]), up))
                offB = (side * -0.010 + b2 * 0.012)[None] * np.clip((L2 - S2) / (L2 - sK), 0, 1)[:, None] ** 1.5
                CB = (C2 + offB)[iB:]
                LB = float(np.sum(np.linalg.norm(np.diff(CB, axis=0), axis=1)))
                seg2a = piece(C2[:iA], pn, W2[:iA], Th2[:iA], tw2[:iA], n + '_2', rs, cut0=j21,
                              cut1=(sK - gK, _jag(1300 + li, 0.010, 1.0)), n_long=2, n_trans=0, flare0=True, flare1=True)
                seg2b = piece(CB, pn, W2[iB:], Th2[iB:], tw2[iB:], n + '_2', rs, cut0=(sK + gK - sB0, _jag(1400 + li, 0.010, -1.0)),
                              cut1=(LB - g2, j22[1]), n_long=2, n_trans=0, flare0=True, flare1=True)
                K1 = fracture(seg2a, sK - gK, 1.0, n + '_2', rs, 3, up)
                K2 = fracture(seg2b, sK + gK - sB0, -1.0, n + '_2', rs, 3, up)
                d2 = nrm(P[2] - P[1])
                tend.add(chain(np.array([K1 - d2 * 0.016, (K1 + K2) / 2 + b2 * 0.013, K2 + d2 * 0.016]), [0.0115, 0.0140, 0.0115],
                               tags=T(n + '_2', 'gore')), 0.006)
                REFS.setdefault('sinew', []).append(tend.ops[-1][1])
                REFS['break'] = ((K1 + K2) / 2, n + '_2')
                seg2_first, seg2_last = seg2a, seg2b
            else:
                seg2_first = seg2_last = piece(C2, pn, W2, Th2, tw2, n + '_2', rs, cut0=j21, cut1=j22, flare0=True, flare1=True)
            # segment 3 (P2 -> P3): tapers toward the claw
            b3 = nrm(np.cross(np.cross(P[3] - P[2], V3(sx, 0, 0)), P[3] - P[2]))
            terms = [(v['b3'] * 1.15 * rs.uniform(0.8, 1.4), b3, sin_t),
                     (rs.uniform(0.006, 0.016) * rs.choice([-1, 1]), pn, sin_t),
                     (rs.uniform(0.003, 0.008) * rs.choice([-1, 1]), b3, s_t)]
            if rs.rand() < 0.5:
                tk = rs.uniform(0.3, 0.6); dk = nrm(b3 * rs.uniform(-1, 1) + pn * rs.uniform(-1, 1))
                terms.append((rs.uniform(0.005, 0.010), dk, lambda t, tk=tk: np.minimum(t / tk, (1 - t) / (1 - tk))))
            C3 = _bowed(P[2], P[3], 240, terms)
            t3 = np.linspace(0, 1, len(C3))
            W3 = 0.0195 - 0.0090 * t3 ** 0.9; Th3 = 0.0077 - 0.0020 * t3
            tw3 = rs.uniform(-0.25, 0.25) + tw_sign * rs.uniform(0.6, 1.1) * t3
            j31 = (g2, _jag(1500 + li, rs.uniform(0.006, 0.010), rs.choice([-1.0, 1.0])))
            seg3 = piece(C3, pn, W3, Th3, tw3, n + '_3', rs, cut0=j31, hi=0.86, flare0=True)
            # hooked claw: laterally flattened (wide in the hook plane), tapering to a point on the contact
            d3 = nrm(P[3] - P[2]); inward = nrm(V3(-sx, 0, 0) - d3 * np.dot(V3(-sx, 0, 0), d3)); hk = v['hook']
            Cc = bezier(P[3] - d3 * 0.004, P[3] + d3 * 0.02, P[4] + inward * hk + up * hk, P[4] + inward * hk * 0.45 + up * 0.002, 70)
            tc = np.linspace(0, 1, len(Cc))
            Ue = seg3.U[-1]; tn0 = nrm(Cc[1] - Cc[0]); Vc0 = np.cross(tn0, Ue)
            phi = math.atan2(np.dot(inward, Vc0), np.dot(inward, Ue))
            phi = (phi + math.pi / 2) % math.pi - math.pi / 2  # shortest turn to the hook plane (either face)
            claw = SweptBone(Cc, Ue, 0.0108 - 0.0096 * tc ** 0.8, 0.0058 - 0.0049 * tc ** 0.8, phi * np.clip(tc / 0.4, 0, 1),
                             tags=T(n + '_tip', 'bone'), noise=nz3, bump=0.0002, groove=False)
            legs.add(claw, 0.004)
            # the breaks: marrow pits, splinters, gristle knots with a dark pit between the ends, sinew across the gap
            ax1 = nrm(nrm(P[1] - P[0]) + nrm(P[2] - P[1])); ax2 = nrm(nrm(P[2] - P[1]) + nrm(P[3] - P[2]))
            npit1 = knot(P[1] + c1 * 0.004, r1, n + '_2', ax1, -c1, rs)
            npit2 = knot(P[2] + c2 * 0.003, r2, n + '_3', ax2, -c2, rs)
            Ea = fracture(rib_sb, L1 - g1, 1.0, n + '_1', rs, 3, npit1)
            Eb = fracture(seg2_first, g1, -1.0, n + '_2', rs, 4, npit1)
            Ec = fracture(seg2_last, seg2_last.L - g2, 1.0, n + '_2', rs, 3, npit2)
            Ed = fracture(seg3, g2, -1.0, n + '_3', rs, 3, npit2)
            for (ea, eb, sa, sb_, npit, bn) in ((Ea, Eb, rib_sb, seg2_first, npit1, n + '_2'), (Ec, Ed, seg2_last, seg3, npit2, n + '_3')):
                side = nrm(np.cross(nrm(eb - ea), npit))
                for o in (-1.0, 1.0):
                    if rs.rand() < 0.25: continue
                    a_ = ea + side * o * 0.009 + npit * 0.004; b_ = eb + side * o * 0.009 + npit * 0.004
                    mid = (a_ + b_) * 0.5 + npit * 0.004
                    tend.add(chain(np.array([a_, mid, b_]), [0.0040, 0.0034, 0.0038], tags=T(bn, 'flesh')), 0.003)
            # tendons lying on the concave faces of the shafts
            face_chain(seg2_first, 0.06 * L2, 0.40 * L2 if not v.get('broken') else 0.36 * L2, c1, 0.0062, 0.0036, n + '_2')
            face_chain(seg3, 0.07 * seg3.L, 0.36 * seg3.L, c2, 0.0050, 0.0030, n + '_3')
    legs_c = Group()
    legs_c.add(legs)
    legs_c.sub(marrow, 0.002)
    root.add(legs_c, 0.01)

    def fiber(P):
        return 0.0016 * np.sin(nz.noise(P * 30.0) * 6.0 + P[:, 2] * 260.0) + 0.0012 * nz3.noise(P * 90)

    wrapd = Displace(wrap, fiber, 0.003)
    root.add(wrapd, 0.012)

    def tend_d(P):
        return 0.0012 * nz3.noise(P * V3(90, 90, 90))

    tendd = Displace(tend, tend_d, 0.002)
    root.add(tendd, 0.006)

    def knot_d(P):
        return 0.0032 * nz.fbm(P * 55.0, 3) + 0.0014 * np.sin(nz2.noise(P * 40.0) * 7.0)

    knotd = Displace(knots, knot_d, 0.005)
    knot_c = Group()
    knot_c.add(knotd)
    knot_c.sub(pits, 0.003)
    root.add(knot_c, 0.006)
    CLS.append((pits, 'gore', 0.0040))
    CLS.append((marrow, 'gore', 0.0030))
    CLS.append((knotd, 'flesh', 0.0012))
    CLS.append((legs_c, 'bone', 0.0012))
    CLS.append((wrapd, 'flesh', 0.001))
    CLS.append((tendd, 'flesh', 0.0008))
    REFS['legflesh'] = Group([('add', wrapd, 0.0), ('add', tendd, 0.0), ('add', knot_c, 0.0)])
    REFS['cuffs'] = Group([('add', wrapd, 0.0), ('add', knot_c, 0.0)] + [('add', g_, 0.0) for g_ in REFS.get('sinew', [])])
    REFS['legs'] = legs_c
    REFS['pits'] = Group([('add', pits, 0.0), ('add', marrow, 0.0)])
    REFS['knots'] = knotd
    REFS['leg_all'] = Group([('add', legs_c, 0.0), ('add', knot_c, 0.0), ('add', wrapd, 0.0), ('add', tendd, 0.0)])
    return root


# =========================================================================================== parts
class Part:
    def __init__(self, V, F, mat, widx, wval, name=''):
        self.V = np.asarray(V, float); self.F = np.asarray(F, np.int64); self.mat = mat
        self.widx = np.asarray(widx, np.int64); self.wval = np.asarray(wval, float); self.name = name


def rigid(n, bi):
    widx = np.zeros((n, 4), np.int64); wval = np.zeros((n, 4))
    widx[:, 0] = bi; wval[:, 0] = 1.0
    return widx, wval


def crawler_teeth(bidx, seed=4):
    """Human teeth gone wrong: crowded, broken, too long, gums receded."""
    rng = np.random.RandomState(seed)
    parts = []
    for bone, c, R, z_dir, n in (('head', V3(0, -0.296, 0.276), 0.029, -1.0, 15), ('jaw', V3(0.003, -0.296, 0.188), 0.032, 1.0, 13)):
        Vs = []; Fs = []; off = 0
        for i in range(n):
            if rng.rand() < 0.13: continue
            a = math.radians(-78 + 156 * i / (n - 1) + rng.uniform(-4, 4))
            p = c + V3(R * math.sin(a), -R * math.cos(a), 0)
            back = abs(math.sin(a))
            L = (0.0105 - 0.0035 * back) * rng.uniform(0.8, 1.35)
            r0 = 0.0030 + 0.0020 * back
            d = nrm(V3(0, 0, z_dir) + V3(math.sin(a), -math.cos(a), 0) * rng.uniform(0.15, 0.45) + rng.normal(0, 0.12, 3))
            rt = r0 * rng.uniform(0.55, 0.85)
            if rng.rand() < 0.25: L *= 0.55; rt = r0 * 0.9
            if back < 0.55:  # incisors / canines: blunt, flat, chipped
                v, f = blunt_tooth(p - d * 0.003, d, L, r0, labial=V3(math.sin(a), -math.cos(a), 0), chip=rng.uniform(0, 0.5))
            else:            # molars: stubby, rotten
                v, f = blunt_tooth(p - d * 0.003, d, L * 0.6, r0 * 1.15, flat=0.9, chip=rng.uniform(0.2, 0.6))
            Vs.append(v); Fs.append(f + off); off += len(v)
        parts.append(Part(np.vstack(Vs), np.vstack(Fs), 'M_Teeth', *rigid(off, bidx[bone]), name='teeth_' + bone))
    return parts


def _sag(a, b, sag, n, down=(0, 0, -1)):
    t = np.linspace(0, 1, n)
    P = a[None] + (b - a)[None] * t[:, None] + np.asarray(down, float)[None] * (sag * 4 * t * (1 - t))[:, None]
    return P, t


def _blend_w(t, bi_a, bi_b, sides, caps=True):
    tt = np.repeat(t, sides)
    if caps: tt = np.concatenate([tt, [0.0, 1.0]])
    widx = np.zeros((len(tt), 4), np.int64); wval = np.zeros((len(tt), 4))
    widx[:, 0] = bi_a; widx[:, 1] = bi_b
    wval[:, 0] = 1 - tt; wval[:, 1] = tt
    return widx, wval


def crawler_strands(bidx, seed=8):
    rng = np.random.RandomState(seed)
    parts = []
    Z = BODY_Z

    def strand(a, b, ra, rb, ba, bb, sag, mat='M_Flesh', n=9, sides=5, down=(0, 0, -1)):
        P, t = _sag(a, b, sag, n, down)
        r = (ra + (rb - ra) * t) * (0.7 + 0.3 * np.abs(np.cos(t * math.pi)))
        V, F = tube(P, r, sides=sides)
        parts.append(Part(V, F, mat, *_blend_w(t, bidx[ba], bidx[bb], sides), name='strand'))

    # across the split chest underneath (sagging toward the floor)
    for y in (-0.03, 0.06, 0.13, 0.205):
        y = y + rng.uniform(-0.01, 0.01)
        a = V3(0.070, y, Z - 0.118); b = V3(-0.070, y + rng.uniform(-0.02, 0.02), Z - 0.118)
        bone = 'pelvis' if y < 0.03 else ('spine_02' if y < 0.16 else 'spine_03')
        strand(a, b, 0.0040, 0.0034, bone, bone, rng.uniform(0.03, 0.06), mat='M_Gore' if rng.rand() < 0.6 else 'M_Flesh')
    # from each rib leg back into the flank (stretch as the legs move)
    for k in LEGS:
        for s, sx in SIDES:
            P = leg_points(k + s)
            n = f'leg_{k}{s}_1'
            for j in range(2):
                a = P[0] + (P[1] - P[0]) * rng.uniform(0.45, 0.65) + V3(0, rng.uniform(-0.015, 0.015), -0.006)
                b = V3(0.150 * sx, P[0][1] + rng.uniform(-0.05, 0.05), Z - 0.02 + rng.uniform(-0.03, 0.02))
                strand(a, b, 0.0036, 0.0045, n, LEG_PARENT[k], 0.014, sides=4, n=8, mat='M_Gore' if j else 'M_Flesh')
    # dangling viscera on the tendril chains (wet)
    for j, sx in ((1, 1.0), (2, -1.0)):
        a = V3(0.03 * sx, -0.165, 0.290)
        pts = np.array([a + V3(0.004 * sx * t + 0.01 * math.sin(t * 7), -0.016 * t, -0.17 * t) for t in np.linspace(0, 1, 12)])
        r = np.linspace(0.011, 0.008, 12) * (1 + 0.15 * np.sin(np.linspace(0, 1, 12) * 19))
        V, F = tube(pts, r, sides=7)
        tt = np.concatenate([np.repeat(np.linspace(0, 1, 12), 7), [0.0, 1.0]])
        widx = np.zeros((len(V), 4), np.int64); wval = np.zeros((len(V), 4))
        widx[:, 0] = bidx['spine_01']; widx[:, 1] = bidx[f'tendril_{j}_01']; widx[:, 2] = bidx[f'tendril_{j}_02']
        wval[:, 0] = np.clip(1 - tt * 4, 0, 1)
        wval[:, 2] = np.clip((tt - 0.45) / 0.4, 0, 1)
        wval[:, 1] = 1 - wval[:, 0] - wval[:, 2]
        parts.append(Part(V, F, 'M_Gore', widx, wval, name='gut'))
    for s, sx in SIDES:
        strand(V3(0.05 * sx, -0.255, 0.292), V3(0.04 * sx, -0.296, 0.196), 0.0035, 0.003, 'head', 'jaw', -0.008, sides=4, down=(sx, 0, 0), mat='M_Gore')
        strand(V3(0.03 * sx, 0.355, Z + 0.02), V3(0.02 * sx, 0.395, Z - 0.06), 0.004, 0.0028, 'neck_01', 'neck_01', 0.01, sides=4, mat='M_Gore')
    return parts


def crawler_tatters(V, F, fmat, Widx, Wval, seed=12):
    """Shredded skin flaps hanging from the split-chest edges, the torn waist and the flanks."""
    from creature_husk_parts import _ribbon
    rng = np.random.RandomState(seed); nz = Noise(seed)
    from scipy.spatial import cKDTree
    tree = cKDTree(V)
    parts = []
    Z = BODY_Z
    anchors = [V3(0.085, -0.02, Z - 0.12), V3(-0.09, 0.07, Z - 0.125), V3(0.09, 0.16, Z - 0.12), V3(-0.08, 0.23, Z - 0.11),
               V3(0.06, -0.225, Z + 0.02), V3(-0.05, -0.23, Z + 0.04), V3(0.15, 0.10, Z - 0.06), V3(-0.15, -0.05, Z - 0.05)]
    for p in anchors:
        _, i = tree.query(p)
        q = V[i]
        side = nrm(np.cross(V3(0, 0, 1), V3(np.sign(q[0]) or 1.0, 0, 0)))
        down = nrm(V3(np.sign(q[0]) * 0.5, 0, -1.0))
        Vr, Fr = _ribbon(q + down * 0.002, down, side, rng.uniform(0.05, 0.11), rng.uniform(0.025, 0.04), 5, rng, nz)
        wi = tree.query(Vr)[1]
        parts.append(Part(Vr, Fr, 'M_SkinDead', Widx[wi], Wval[wi], name='tatter'))
    return parts


class CrawlerPoser:
    def __init__(self, rig):
        self.rig = rig
        M0 = rig.fk({})
        self.M0 = M0
        self.contact = {}
        self.claw = {}
        self.pole = {}
        self.lift_axis = {}
        self.sx = {}
        for k in LEGS:
            for s, sx in SIDES:
                n = k + s
                P = leg_points(n)
                self.contact[n] = P[4].copy()
                self.claw[n] = P[3] - P[4]
                line = P[3] - P[1]
                pr = (P[2] - P[1]) - nrm(line) * np.dot(P[2] - P[1], nrm(line))
                self.pole[n] = nrm(pr)
                self.lift_axis[n] = nrm(np.cross(P[1] - P[0], V3(0, 0, 1)))
                self.sx[n] = sx

    def solve(self, P):
        """P: Q (dict bone -> 3x3), off (pelvis offset), tips (leg -> contact point or None),
        lift (leg -> deg), swing (leg -> deg, + = forward), fk (leg -> (q1, q2, q3)) optional."""
        rig = self.rig
        Q = dict(P.get('Q', {}))
        lift = P.get('lift', {}); swing = P.get('swing', {}); fk = P.get('fk', {})
        for n in LEG_NAMES:
            sx = self.sx[n]
            q1 = rot_axis(V3(0, 0, 1), -math.radians(swing.get(n, 0.0)) * sx) @ rot_axis(self.lift_axis[n], math.radians(lift.get(n, 0.0)))
            if n in fk:
                a, b, c = fk[n]
                Q[f'leg_{n}_1'] = q1 @ a; Q[f'leg_{n}_2'] = b; Q[f'leg_{n}_3'] = c
            else:
                Q[f'leg_{n}_1'] = q1
        M = rig.fk(Q, offsets={'pelvis': P.get('off', V3(0, 0, 0))})
        tips = P.get('tips', {})
        for n in LEG_NAMES:
            if n in fk or tips.get(n) is None: continue
            tgt = np.asarray(tips[n], float)
            i1 = rig.i(f'leg_{n}_1'); i2 = rig.i(f'leg_{n}_2'); i3 = rig.i(f'leg_{n}_3'); it = rig.i(f'leg_{n}_tip')
            par = rig.parent[i1]
            Rb = M[par, :3, :3] @ rig.R[par].T  # body rotation relative to rest
            claw = tgt + self.claw[n] * V3(1, 1, 1)
            rig.ik_two_bone(M, i2, i3, claw, Rb @ self.pole[n])
            rig.aim(M, it, tgt - rig.head_pos(M, it))
        return M


def clip_idle(ps, t, D=3.0):
    w = 2 * math.pi / D
    Q = {}
    br = math.sin(w * 2 * t)  # two breaths per loop
    Q['spine_02'] = E(pitch=1.6 * br)
    Q['spine_03'] = E(pitch=1.2 * br, roll=0.8 * math.sin(w * t))
    Q['spine_01'] = E(pitch=-1.0 * br)
    tic = math.exp(-((t - 2.1) / 0.06) ** 2)
    Q['head'] = E(pitch=2.5 * math.sin(w * t + 1.0), yaw=8 * tic + 2 * math.sin(w * t))
    jaw = 14 + 6 * math.sin(w * t * 1) + 14 * math.exp(-((t - 1.2) / 0.08) ** 2) - 6 * math.exp(-((t - 1.32) / 0.05) ** 2)
    Q['jaw'] = E(pitch=-jaw * 0.6)
    Q['neck_01'] = E(pitch=4 * math.sin(w * t + 2), yaw=5 * math.sin(w * 2 * t))
    for j in (1, 2):
        Q[f'tendril_{j}_01'] = E(pitch=6 * math.sin(w * 2 * t + j), roll=4 * math.sin(w * t + j))
        Q[f'tendril_{j}_02'] = E(pitch=8 * math.sin(w * 2 * t + j - 0.8))
    off = V3(0.004 * math.sin(w * t), 0.006 * math.sin(w * t + 1), -0.004 + 0.007 * br)
    tips = {}; lift = {}
    twitch = {'fr': (0.55, 0.30, 0.055), 'bl': (1.75, 0.25, 0.035), 'ml': (2.45, 0.20, 0.03)}
    for n in LEG_NAMES:
        c = ps.contact[n].copy()
        if n in twitch:
            t0, dur, h = twitch[n]
            u = (t - t0) / dur
            if 0 < u < 1:
                c = c + V3(0, -0.02 * math.sin(math.pi * u), h * math.sin(math.pi * u) ** 0.8)
                lift[n] = 6 * math.sin(math.pi * u)
        tips[n] = c
    return dict(Q=Q, off=off, tips=tips, lift=lift)


TRIPOD = {'fl': 0.0, 'mr': 0.0, 'bl': 0.0, 'fr': 0.5, 'ml': 0.5, 'br': 0.5}


CRAWL_DUTY = 0.3
CRAWL_CENTRE = {'f': 0.05, 'm': 0.0, 'b': -0.05}  # stance centre shift per leg pair (reach)


def clip_crawl(ps, t, P_=10 / 30, v=3.2, duty=CRAWL_DUTY, lift_h=0.09, swing_gain=30.0, centre=CRAWL_CENTRE):
    """Alternating-tripod skitter. Stance: the claw moves backward (+Y) at exactly v relative to the root, so with the
    root translated forward at v the contact is fixed on the ground. duty < 0.5 -> short aerial phase between tripods."""
    S = v * P_ * duty
    w = 2 * math.pi / P_
    Q = {}
    Q['pelvis'] = E(roll=3.0 * math.sin(w * t), yaw=2.0 * math.sin(w * t + 0.6), pitch=2.0)
    Q['spine_02'] = E(roll=-1.5 * math.sin(w * t), yaw=-1.5 * math.sin(w * t + 0.6))
    Q['spine_03'] = E(roll=-1.0 * math.sin(w * t))
    Q['head'] = E(pitch=-3 + 2 * math.sin(2 * w * t), yaw=-2.0 * math.sin(w * t + 0.6))
    Q['jaw'] = E(pitch=-(10 + 8 * abs(math.sin(w * t * 1.5))) * 0.8)
    Q['neck_01'] = E(yaw=6 * math.sin(w * t - 1.0), pitch=4 * math.sin(2 * w * t))
    for j in (1, 2):
        Q[f'tendril_{j}_01'] = E(pitch=-25 + 6 * math.sin(2 * w * t + j), roll=8 * math.sin(w * t + j))
        Q[f'tendril_{j}_02'] = E(pitch=-15 + 10 * math.sin(2 * w * t + j - 1.0))
    off = V3(0, 0, -0.02 - 0.012 * math.cos(2 * w * (t - duty * P_ * 0.5)))  # lowest at mid-stance, highest airborne
    tips = {}; lift = {}; swing = {}
    for n in LEG_NAMES:
        u = ((t / P_) - TRIPOD[n]) % 1.0
        c = ps.contact[n].copy() + V3(0, centre.get(n[0], 0.0), 0)
        if u < duty:  # stance: planted, sliding backward relative to the body at v
            s_ = u / duty
            dy = -S * 0.5 + S * s_
            c = c + V3(0, dy, 0)
            lf = 0.0
        else:  # swing: lift and carry forward
            s_ = (u - duty) / (1 - duty)
            e = s_ * s_ * (3 - 2 * s_)
            dy = S * 0.5 - S * e
            c = c + V3(0, dy, lift_h * math.sin(math.pi * s_) ** 0.9)
            lf = 16 * math.sin(math.pi * s_)
        tips[n] = c; lift[n] = lf; swing[n] = -dy / S * swing_gain
    return dict(Q=Q, off=off, tips=tips, lift=lift, swing=swing)


def clip_attack_leap(ps, t, D=1.0):
    Q = {}
    z = keys(t, [(0.0, 0.0), (0.22, -0.11), (0.31, -0.125), (0.42, 0.10), (0.55, 0.30), (0.68, 0.24), (0.80, -0.02), (0.86, -0.07), (1.0, 0.0)])
    y = keys(t, [(0.0, 0.0), (0.25, 0.04), (0.38, -0.02), (0.6, -0.03), (0.85, 0.02), (1.0, 0.0)])
    pitch = keys(t, [(0.0, 0.0), (0.25, -9.0), (0.36, -4.0), (0.5, 8.0), (0.7, 12.0), (0.82, 4.0), (1.0, 0.0)])
    Q['pelvis'] = E(pitch=pitch)
    Q['spine_02'] = E(pitch=keys(t, [(0.0, 0.0), (0.25, 5.0), (0.45, -4.0), (0.75, 3.0), (1.0, 0.0)]))
    Q['head'] = E(pitch=keys(t, [(0.0, 0.0), (0.3, -10.0), (0.55, -6.0), (0.66, 6.0), (1.0, 0.0)]))
    jaw = keys(t, [(0.0, 12.0), (0.25, 30.0), (0.45, 52.0), (0.6, 58.0), (0.64, 6.0), (0.75, 18.0), (1.0, 14.0)], 'linear')
    Q['jaw'] = E(pitch=-jaw * 0.8)
    Q['neck_01'] = E(pitch=keys(t, [(0.0, 0.0), (0.4, 15.0), (0.7, -10.0), (1.0, 0.0)]))
    for j in (1, 2):
        Q[f'tendril_{j}_01'] = E(pitch=keys(t, [(0.0, 0.0), (0.4, 40.0), (0.6, -20.0), (0.85, 30.0), (1.0, 0.0)]))
        Q[f'tendril_{j}_02'] = E(pitch=keys(t, [(0.0, 0.0), (0.45, 30.0), (0.65, -25.0), (0.9, 20.0), (1.0, 0.0)]))
    off = V3(0, y, z)
    air = smoothstep(0.34, 0.44, t) * (1 - smoothstep(0.74, 0.84, t))
    tips = {}; lift = {}; swing = {}
    body = off + V3(0, 0, BODY_Z)
    for n in LEG_NAMES:
        k = n[0]; sx = ps.sx[n]
        g = ps.contact[n].copy()
        if k == 'f':  # front legs rear up to strike during the crouch, reach forward in flight
            raise_ = smoothstep(0.08, 0.28, t) * (1 - smoothstep(0.34, 0.42, t))
            g = g + V3(-0.04 * sx, 0.06, 0.22) * raise_
            a = body + V3(0.30 * sx, -0.55, -0.12)
            lift[n] = 25 * raise_ + 20 * air
            swing[n] = 12 * air
        elif k == 'm':
            a = body + V3(0.50 * sx, -0.08, -0.25)
            lift[n] = 10 * air
            swing[n] = 0.0
        else:
            a = body + V3(0.38 * sx, 0.55, -0.20)
            lift[n] = 5 * air
            swing[n] = -12 * air
        # landing: feet re-plant slightly forward of rest
        land = smoothstep(0.78, 0.92, t)
        g = lerp(g, ps.contact[n] + V3(0, -0.03, 0), land * (1 - smoothstep(0.92, 1.0, t)))
        tips[n] = lerp(g, a, air)
    return dict(Q=Q, off=off, tips=tips, lift=lift, swing=swing)


def clip_hit_react(ps, t, D=0.45):
    k = math.exp(-((t - 0.07) / 0.09) ** 2) if t > 0.07 else (t / 0.07) ** 1.5
    k2 = math.exp(-((t - 0.12) / 0.12) ** 2)
    Q = {}
    Q['pelvis'] = E(roll=-9 * k, pitch=-5 * k)
    Q['spine_02'] = E(pitch=-6 * k2, roll=4 * k2)
    Q['head'] = E(yaw=14 * k2, pitch=-8 * k)
    Q['jaw'] = E(pitch=-(14 + 26 * k2) * 0.8)
    Q['neck_01'] = E(yaw=-15 * k2)
    for j in (1, 2):
        Q[f'tendril_{j}_01'] = E(pitch=30 * k2 * (1 if j == 1 else -1))
    off = V3(0.02 * k, 0.05 * k, -0.035 * k)
    tips = {n: ps.contact[n].copy() for n in LEG_NAMES}
    lift = {}
    u = (t - 0.04) / 0.25
    if 0 < u < 1:
        tips['fl'] = tips['fl'] + V3(0, 0.02, 0.06 * math.sin(math.pi * u)); lift['fl'] = 10 * math.sin(math.pi * u)
        tips['mr'] = tips['mr'] + V3(0, 0, 0.04 * math.sin(math.pi * u)); lift['mr'] = 8 * math.sin(math.pi * u)
    return dict(Q=Q, off=off, tips=tips, lift=lift)


def clip_death(ps, t, D=1.6):
    Q = {}
    shud = math.exp(-((t - 0.08) / 0.1) ** 2)
    drop = smoothstep(0.18, 0.62, t)
    curl = smoothstep(0.55, 1.35, t)
    twitch = math.exp(-((t - 1.42) / 0.04) ** 2)
    Q['pelvis'] = E(roll=-7 * shud + 9 * drop, pitch=-4 * shud + 4 * drop)
    Q['spine_02'] = E(pitch=-6 * shud - 5 * drop, roll=-3 * drop)
    Q['head'] = E(pitch=10 * drop, yaw=18 * drop + 6 * shud)
    Q['jaw'] = E(pitch=-(16 + 30 * drop) * 0.8)
    Q['neck_01'] = E(pitch=-20 * drop, yaw=10 * drop)
    for j in (1, 2):
        Q[f'tendril_{j}_01'] = E(pitch=-40 * drop, roll=15 * shud)
        Q[f'tendril_{j}_02'] = E(pitch=-30 * drop)
    off = V3(0.015 * drop, 0.02 * shud, -0.15 * drop + 0.012 * twitch)
    tips = {}; lift = {}; swing = {}
    body = off + V3(0, 0, BODY_Z)
    for n in LEG_NAMES:
        sx = ps.sx[n]; c = ps.contact[n]
        splay = c + V3(0.10 * sx, 0.06 * np.sign(c[1]) if abs(c[1]) > 0.1 else 0.0, 0.0)
        g = lerp(c, splay, drop)
        # curled: claws pulled up and in over the body
        cu = body + V3(0.20 * sx, c[1] * 0.5, 0.18 + 0.04 * (n[0] == 'm'))
        cu = cu + V3(0, 0, 0.02 * twitch * (n in ('fr', 'bl')))
        tips[n] = lerp(g, cu, curl)
        lift[n] = 38 * curl - 6 * drop * (1 - curl)
        swing[n] = 0.0
    return dict(Q=Q, off=off, tips=tips, lift=lift, swing=swing)
