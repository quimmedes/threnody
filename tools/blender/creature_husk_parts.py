"""Husk secondary parts: needle teeth, torn crew-suit cloth, embedded metal, sinew strands.
Each generator returns a list of Part(V, F, mat, weights) where weights = (idx (n,4), val (n,4)) in bone index
space of the rig, so they can be cut/assigned to dismemberment pieces like the body."""
import math
import numpy as np
from creature_sdf import Noise, nrm, rot_axis, leaf_distances
from creature_mesh import needle, tube, shell, boundary_loops
from creature_rig import vertex_normals

V3 = lambda *a: np.array(a, dtype=np.float64)


class Part:
    def __init__(self, V, F, mat, widx, wval, name=''):
        self.V = np.asarray(V, float); self.F = np.asarray(F, np.int64); self.mat = mat
        self.widx = np.asarray(widx, np.int64); self.wval = np.asarray(wval, float); self.name = name


def rigid(n, bi):
    widx = np.zeros((n, 4), np.int64); wval = np.zeros((n, 4))
    widx[:, 0] = bi; wval[:, 0] = 1.0
    return widx, wval


def blend2(n_or_t, bi, bj):
    """weights blending bone bi -> bj with parameter t in [0,1] per vertex."""
    t = np.asarray(n_or_t, float)
    widx = np.zeros((len(t), 4), np.int64); wval = np.zeros((len(t), 4))
    widx[:, 0] = bi; widx[:, 1] = bj
    wval[:, 0] = 1 - t; wval[:, 1] = t
    return widx, wval


def poisson(points, min_d, rng, max_n=None):
    order = rng.permutation(len(points))
    keep = []
    for i in order:
        p = points[i]
        if all(np.linalg.norm(p - points[j]) >= min_d for j in keep):
            keep.append(i)
            if max_n and len(keep) >= max_n: break
    return points[keep]


# =========================================================================================== teeth
def husk_teeth(REFS, bidx, seed=5):
    rng = np.random.RandomState(seed)
    parts = []
    gap = REFS['gap']
    cav = REFS['cavity']
    # ---- rows along the cut face of each half, near the cavity edge (interlocking when closed)
    for s, sx in (('l', 1.0), ('r', -1.0)):
        shell_g = REFS['shell_' + s]
        ys = np.arange(-0.135, 0.11, 0.0028); zs = np.arange(1.70, 2.02, 0.0028)
        Y, Z = np.meshgrid(ys, zs, indexing='ij')
        P = np.stack([np.full(Y.size, sx * (gap + 0.0012)), Y.ravel(), Z.ravel()], 1)
        ds = shell_g.eval(P); dc = cav.eval(P)
        sel = (ds < -0.0022) & (dc > 0.0012) & (dc < 0.010) & (P[:, 2] > 1.735)
        cand = P[sel]
        if 'half_' + s in REFS and len(cand):  # root inside the actual cut half (not floating in a seam tear)
            cand = cand[REFS['half_' + s].eval(cand + np.array([sx * 0.0016, 0, 0])) < -0.0004]
        pts = poisson(cand, 0.0098, rng)
        Vs = []; Fs = []
        off = 0
        for p in pts:
            if rng.rand() < 0.12: continue                      # gaps where teeth fell out
            c = V3(0, -0.01, 1.85)
            inward = nrm(c - p); inward[0] *= 0.3
            d = nrm(V3(-sx, 0, 0) * 1.0 + inward * 0.55 + rng.normal(0, 0.22, 3))
            u = rng.rand()
            if u < 0.08:   L, r0 = rng.uniform(0.026, 0.034), rng.uniform(0.0022, 0.0027)   # fang
            elif u < 0.45: L, r0 = rng.uniform(0.006, 0.011), rng.uniform(0.0009, 0.0014)   # small
            else:          L, r0 = rng.uniform(0.011, 0.021), rng.uniform(0.0012, 0.0019)
            rt = 0.0003
            if rng.rand() < 0.15: L *= 0.45; rt = r0 * 0.55                                   # broken stump
            ax = nrm(np.cross(d, inward)) if np.linalg.norm(np.cross(d, inward)) > 1e-3 else V3(0, 0, 1)
            v, f = needle(p - d * 0.004, d, L, r0, bend_axis=ax, bend=rng.uniform(0.1, 0.8), sides=4, segs=3, r_tip=rt)
            Vs.append(v); Fs.append(f + off); off += len(v)
        if Vs:
            V = np.vstack(Vs); F = np.vstack(Fs)
            parts.append(Part(V, F, 'M_Teeth', *rigid(len(V), bidx['jaw_' + s]), name='teeth_' + s))
    # ---- hooked teeth scattered over the wet inner walls of each valve, raking toward the throat
    for s, sx in (('l', 1.0), ('r', -1.0)):
        P = np.stack([sx * rng.uniform(0.008, 0.06, 90000), rng.uniform(-0.09, 0.07, 90000), rng.uniform(1.75, 1.96, 90000)], 1)
        d = cav.eval(P)
        P = P[(np.abs(d) < 0.0008)]
        P = P[REFS['core'].eval(P) > 0.012]
        P = P[sx * P[:, 0] > 0.012]
        pts = poisson(P, 0.0165, rng)
        Vs = []; Fs = []; off = 0
        h = 0.0015
        for p in pts:
            if rng.rand() < 0.2: continue
            g = np.array([cav.eval((p + V3(h, 0, 0))[None])[0] - cav.eval((p - V3(h, 0, 0))[None])[0],
                          cav.eval((p + V3(0, h, 0))[None])[0] - cav.eval((p - V3(0, h, 0))[None])[0],
                          cav.eval((p + V3(0, 0, h))[None])[0] - cav.eval((p - V3(0, 0, h))[None])[0]])
            inn = -nrm(g)  # into the cavity
            to_throat = nrm(V3(0, 0.02, 1.83) - p)
            dd = nrm(inn * 0.8 + to_throat * 0.45 + rng.normal(0, 0.18, 3))
            L = float(np.clip(rng.lognormal(math.log(0.009), 0.4), 0.004, 0.022))
            r0 = 0.0009 + L * 0.075
            v, f = needle(p - dd * 0.002, dd, L, r0, bend_axis=nrm(np.cross(dd, to_throat + V3(0, 0, 0.01))),
                          bend=rng.uniform(0.3, 0.9), sides=4, segs=3)
            Vs.append(v); Fs.append(f + off); off += len(v)
        if Vs:
            parts.append(Part(np.vstack(Vs), np.vstack(Fs), 'M_Teeth', *rigid(off, bidx['jaw_' + s]), name='teeth_wall_' + s))
    # ---- lamprey rings in the maw funnel
    a, b, r1, r2 = REFS['funnel']
    ax = nrm(b - a); Lf = np.linalg.norm(b - a)
    e1 = V3(1, 0, 0); e2 = nrm(np.cross(ax, e1))
    Vs = []; Fs = []; off = 0
    rings = [(0.14, 21, 0.022), (0.30, 17, 0.019), (0.46, 14, 0.016), (0.62, 10, 0.012), (0.76, 7, 0.009)]
    for ri, (t, n, L) in enumerate(rings):
        n = n + rng.randint(-2, 3)
        ph = rng.uniform(0, 2 * math.pi)
        wob = rng.uniform(0.0, 0.25, 3)  # ring is not a circle: low-frequency radius wobble
        for k in range(n):
            if rng.rand() < 0.14: continue
            ang = ph + 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
            tt = t + rng.uniform(-0.05, 0.05)
            cpos = a + ax * (Lf * tt)
            rr = (r1 + (r2 - r1) * tt) * (1 + wob[0] * math.sin(2 * ang + wob[1] * 9) * 0.6)
            radial = math.cos(ang) * e1 + math.sin(ang) * e2
            p = cpos + radial * (rr + 0.0015)
            d = nrm(-radial * 0.85 + ax * rng.uniform(0.35, 0.8) + rng.normal(0, 0.14, 3))
            Lk = L * float(np.clip(rng.lognormal(0.0, 0.32), 0.35, 1.7))
            r0 = rng.uniform(0.0011, 0.0021) * (0.8 + 0.4 * Lk / L)
            rt = 0.0003
            if rng.rand() < 0.12: Lk *= 0.5; rt = r0 * 0.5
            v, f = needle(p, d, Lk, r0, bend_axis=nrm(np.cross(d, ax)) if abs(np.dot(d, ax)) < 0.99 else e1,
                          bend=rng.uniform(0.15, 0.6), sides=5 if Lk > 0.016 else 4, segs=3, r_tip=rt)
            Vs.append(v); Fs.append(f + off); off += len(v)
    # scattered small teeth between the rows (gum papillae with tooth tips)
    for k in range(16):
        tt = rng.uniform(0.1, 0.75); ang = rng.uniform(0, 2 * math.pi)
        cpos = a + ax * (Lf * tt); rr = r1 + (r2 - r1) * tt
        radial = math.cos(ang) * e1 + math.sin(ang) * e2
        p = cpos + radial * (rr + 0.001)
        d = nrm(-radial + ax * 0.5 + rng.normal(0, 0.2, 3))
        v, f = needle(p, d, rng.uniform(0.004, 0.008), rng.uniform(0.0008, 0.0012), bend=rng.uniform(0, 0.4), sides=4, segs=2)
        Vs.append(v); Fs.append(f + off); off += len(v)
    V = np.vstack(Vs); F = np.vstack(Fs)
    parts.append(Part(V, F, 'M_Teeth', *rigid(len(V), bidx['maw']), name='teeth_maw'))
    return parts


# =========================================================================================== cloth
def _smooth_patch(Vp, Fp, iters=6, lam=0.5, pin=None):
    """Uniform Laplacian smoothing on an open patch (boundary included unless pinned)."""
    nV = len(Vp)
    e = np.vstack([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=nV).astype(float)
    w = np.full(nV, lam) if pin is None else np.where(pin, 0.0, lam)
    for _ in range(iters):
        acc = np.zeros_like(Vp)
        np.add.at(acc, e[:, 0], Vp[e[:, 1]])
        Vp = Vp + w[:, None] * (acc / np.maximum(deg, 1)[:, None] - Vp)
    return Vp


def _drape(Vs, Fs, Ns, sdf, off, slack, nz, folds=0.004, fold_freq=(16, 16, 44), pin_edges=False):
    """Loose cloth: offset, smooth (bridges hollows, sags over convexities), keep >= off outside the body SDF,
    then add bunching folds. pin_edges keeps torn edges where they were cut (smoothing would round them off)."""
    Vo = Vs + Ns * (off + slack)
    pin = None
    if pin_edges:
        pin = np.zeros(len(Vo), bool); pin[_boundary_verts(Fs)] = True
    for it in range(4):
        Vo = _smooth_patch(Vo, Fs, iters=5, lam=0.45, pin=pin)
        if sdf is not None:
            d = sdf(Vo)
            push = np.clip(off - d, 0, None)
            # gradient by central differences (normal of the body field)
            h = 0.002
            g = np.stack([sdf(Vo + np.array([h, 0, 0])) - sdf(Vo - np.array([h, 0, 0])),
                          sdf(Vo + np.array([0, h, 0])) - sdf(Vo - np.array([0, h, 0])),
                          sdf(Vo + np.array([0, 0, h])) - sdf(Vo - np.array([0, 0, h]))], 1)
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            Vo = Vo + g * push[:, None]
    Nn = vertex_normals(Vo, Fs)
    fq = np.array(fold_freq, float)
    f1 = 1.0 - np.abs(nz.noise(Vo * fq))           # sharp-crested bunching folds
    f2 = nz.noise(Vo * fq * 0.45 + 3.0)
    Vo = Vo + Nn * (folds * (f1 ** 3) + folds * 0.5 * f2)[:, None]
    return Vo


def _ribbon(p0, down, side, L, w, nseg, rng, nz, curl=0.3):
    """Hanging torn strip: points sag/twist downward, width tapers; returns V, F (double-sided)."""
    pts = [p0]; ws = []
    d = nrm(down)
    for k in range(1, nseg + 1):
        t = k / nseg
        sway = side * (0.012 * math.sin(t * 3.0 + rng.uniform(0, 6))) + np.cross(d, side) * (curl * 0.02 * t * t)
        pts.append(p0 + d * L * t + sway)
    V = []; F = []
    for k, p in enumerate(pts):
        t = k / nseg
        ww = w * (1.0 - 0.75 * t) * (0.8 + 0.4 * rng.rand())
        tw = rot_axis(d, 0.5 * t * rng.uniform(-1, 1)) @ side
        V.append(p - tw * ww * 0.5); V.append(p + tw * ww * 0.5)
    V = np.array(V)
    for k in range(nseg):
        a = 2 * k
        F.append([a, a + 2, a + 1]); F.append([a + 1, a + 2, a + 3])
    F = np.array(F)
    nv = len(V)
    Nf = vertex_normals(V, F)
    V2 = np.vstack([V, V - Nf * 0.0015]); F2 = np.vstack([F, F[:, [0, 2, 1]] + nv])
    return V2, F2


_LAG = {'thigh_l': 'pelvis', 'thigh_r': 'pelvis', 'calf_l': 'thigh_l', 'calf_r': 'thigh_r', 'upperarm_l': 'clavicle_l',
        'upperarm_r': 'clavicle_r', 'spine_01': 'pelvis'}


def _strip_weights(Vr, p0, L, wi0, wv0, bidx):
    """A hanging strip follows its anchor at the top; toward the free end the weights shift to the parent bone, so the
    end lags behind the limb swing and stays nearer vertical (reads as swaying cloth without extra bones)."""
    names = {v: k for k, v in bidx.items()}
    t = np.clip(np.linalg.norm(Vr - p0, axis=1) / max(L, 1e-3), 0, 1)
    W = np.zeros((len(Vr), max(bidx.values()) + 1))
    for j in range(4):
        if wv0[j] <= 0: continue
        b = names[int(wi0[j])]
        lag = _LAG.get(b)
        k = 0.55 * t ** 1.2 if lag in bidx else 0 * t
        W[:, wi0[j]] += wv0[j] * (1 - k)
        if lag in bidx: W[:, bidx[lag]] += wv0[j] * k
    order = np.argsort(-W, axis=1)[:, :4]
    wv = np.take_along_axis(W, order, 1); wv /= np.maximum(wv.sum(1, keepdims=True), 1e-9)
    return order.astype(np.int64), wv


def blunt_tooth(base, d, L, w, labial=None, flat=0.62, sides=7, chip=0.0):
    """Human-like tooth: short rounded crown (capped tube), flattened front-to-back; `chip` bevels the biting edge."""
    d = nrm(d)
    t = np.linspace(0, 1, 5)
    pts = base[None] + d[None] * (L * t)[:, None]
    radii = w * np.array([0.80, 1.0, 1.0, 0.92, 0.62])
    V, F = tube(pts, radii, sides=sides, cap_start=True, cap_end=True)
    if labial is not None:
        e = nrm(labial - d * np.dot(labial, d))
        rel = V - base
        V = V - e[None] * (rel @ e)[:, None] * (1 - flat)
    if chip > 0:
        side = nrm(np.cross(d, labial if labial is not None else np.array([0, 0, 1.0])))
        rel = V - base
        along = rel @ d
        V = V - d[None] * (np.clip(along - L * (1 - chip), 0, None) * np.clip(rel @ side / w, 0, 1))[:, None]
    return V, F


def husk_face_teeth(REFS, bidx, gap, seed=31):
    """Human front teeth bared by the shrunken lips: blunt, uneven, a few missing or broken; each valve carries its half."""
    rng = np.random.RandomState(seed)
    parts = []
    for key, dz in (('upper', -1.0), ('lower', 1.0)):
        pts = REFS['mouth_gum'][key]
        g_row = gap if key == 'upper' else max(gap, REFS.get('split_gap', gap) + 0.0012)  # split chin: own gums + teeth
        xs = np.linspace(pts[0, 0], pts[-1, 0], 13)
        for s, sx in (('l', 1.0), ('r', -1.0)):
            Vs = []; Fs = []; off = 0
            for x in xs:
                if sx * x < g_row + 0.0022: continue
                if rng.rand() < 0.15: continue  # missing tooth
                i = np.argmin(np.abs(pts[:, 0] - x))
                p = np.array([x, pts[i, 1] - 0.0012, pts[i, 2] + dz * 0.0018])
                d = nrm(np.array([0, -0.25, dz]) + rng.normal(0, 0.12, 3))
                w = 0.0026 + 0.0008 * (abs(x) < 0.012)
                L = rng.uniform(0.0055, 0.0085) * (1.15 if abs(x) < 0.014 else 0.95)
                rt = w * rng.uniform(0.7, 0.9)
                if rng.rand() < 0.2: L *= 0.55; rt = w * 0.95  # broken
                v, f = blunt_tooth(p - d * 0.002, d, L, w, labial=np.array([0, -1.0, 0]), chip=rng.uniform(0, 0.45) if rt > w * 0.9 else 0.0)
                Vs.append(v); Fs.append(f + off); off += len(v)
            if Vs:
                parts.append(Part(np.vstack(Vs), np.vstack(Fs), 'M_Teeth', *rigid(off, bidx['jaw_' + s]), name='teeth_face_' + s))
    return parts


def husk_split_teeth(REFS, bidx, seed=43):
    """Blunt teeth set in the gum ridges along the split chin, pointing across the cut (each valve carries its row; the
    rows alternate so they close like a zipper). Rigid to jaw_l / jaw_r."""
    rng = np.random.RandomState(seed)
    parts = []
    for s, sx in (('l', 1.0), ('r', -1.0)):
        pts = REFS['split_gum'][s][0]  # chin segment, z ascending
        Vs = []; Fs = []; off = 0
        z0 = 1.7590 + (0.0 if s == 'l' else 0.0034)
        for z in np.arange(z0, 1.7810, 0.0068):
            if rng.rand() < 0.1: continue  # missing
            y = float(np.interp(z, pts[:, 2], pts[:, 1]))
            x = float(np.interp(z, pts[:, 2], pts[:, 0]))
            p = np.array([x - sx * 0.0010, y - 0.0006, z])
            d = nrm(np.array([-sx, -0.28, rng.uniform(-0.12, 0.12)]))
            w = rng.uniform(0.0019, 0.0023)
            L = (abs(x) - 0.0004) / 0.96 * rng.uniform(0.92, 1.0)
            chip = rng.uniform(0.0, 0.4)
            if rng.rand() < 0.18: L *= 0.6; chip = 0.0  # broken
            v, f = blunt_tooth(p - d * 0.0012, d, L, w, labial=np.array([0, -1.0, 0]), chip=chip)
            Vs.append(v); Fs.append(f + off); off += len(v)
        if Vs:
            parts.append(Part(np.vstack(Vs), np.vstack(Fs), 'M_Teeth', *rigid(off, bidx['jaw_' + s]), name='teeth_split_' + s))
    return parts


def husk_eye(REFS, bidx, seed=41):
    """Shrunken dead eye sunk at the back of the left socket under the drooping lid (the right socket is empty): a
    flattened, wrinkled, sagging ball. M_EyeDead (clouded, dull grey-green); rigid to jaw_l."""
    nz = Noise(seed)
    c, r = REFS['eye']
    nu, nv = 16, 10
    V = []
    for i in range(1, nv):
        th = math.pi * i / nv
        for j in range(nu):
            ph = 2 * math.pi * j / nu
            V.append([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    V.append([0, 0, 1.0]); V.append([0, 0, -1.0])
    V = np.array(V)
    F = []
    for i in range(nv - 2):
        for j in range(nu):
            a = i * nu + j; b = i * nu + (j + 1) % nu; c2 = a + nu; d2 = b + nu
            F += [[a, c2, b], [b, c2, d2]]
    top = len(V) - 2; bot = len(V) - 1; last = (nv - 2) * nu
    for j in range(nu):
        F.append([top, j, (j + 1) % nu])
        F.append([bot, last + (j + 1) % nu, last + j])
    F = np.array(F, np.int64)
    # wrinkled, collapsed: radial noise, flattened front (-y), sagging toward the bottom
    w = 1.0 + 0.10 * nz.noise(V * 2.6 + 3.0) + 0.06 * nz.noise(V * 6.0 + 1.0)
    V = V * w[:, None]
    V[:, 1] = np.where(V[:, 1] < 0, V[:, 1] * 0.75, V[:, 1])
    V[:, 2] -= 0.18 * np.clip(-V[:, 2], 0, None) * np.clip(-V[:, 1], 0, None)
    V = V * np.asarray(r)[None] + np.asarray(c)[None]
    # winding: make faces point outward
    C = V[F].mean(1); Nf = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (np.einsum('ij,ij->i', Nf, C - np.asarray(c)) < 0).mean() > 0.5: F = F[:, ::-1]
    return [Part(V, F, 'M_EyeDead', *rigid(len(V), bidx['jaw_l']), name='eye_l')]


# torn trousers: the left leg ripped away high on the hip, the right leg hanging ragged to mid-thigh, holes / gashes
# showing skin, a V torn open at the back of the waistband, the right side of the waistband rolled down into a bunched
# roll, three hanging strips rigid to the thigh / pelvis they hang from (so they follow the legs)
TROUSER_HOLES = (  # ellipsoids (centre, radii) in m, with a ragged edge
    ((-0.098, -0.075, 0.910), (0.020, 0.035, 0.046)),  # long gash down the front of the right thigh
    ((-0.085, 0.095, 0.930), (0.036, 0.035, 0.036)),   # hole over the right buttock
    ((-0.032, -0.095, 1.010), (0.034, 0.035, 0.027)),  # hole under the waistband, front
    ((0.070, 0.100, 1.005), (0.050, 0.035, 0.017)),    # gash across the left buttock
)
TROUSER_STRIPS = (  # (anchor: nearest torn edge to this point, length m, width m, bone it is rigid to)
    ((-0.150, -0.040, 0.760), 0.17, 0.040, 'thigh_r'),  # off the right hem
    ((0.165, -0.010, 0.985), 0.12, 0.035, 'thigh_l'),   # off the torn left hip
    ((-0.025, 0.105, 1.000), 0.10, 0.032, 'pelvis'),    # off the torn back of the waistband
)


def _boundary_verts(F):
    """Vertices on open edges (edges used by one face); robust to bow-tie vertices on ragged edges."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(E, axis=0, return_counts=True)
    return np.unique(u[cnt == 1])


def _waist_roll(Vo, Fs, nz):
    """The rolled-down right side of the waistband: a bunched tube along the top edge of the trousers."""
    P = Vo[_boundary_verts(Fs)]
    P = P[(P[:, 0] < -0.035) & (P[:, 2] > 1.040)]
    if len(P) < 6:
        return None
    phi = np.arctan2(P[:, 0], -(P[:, 1] - 0.02))  # 0 front, -pi/2 right side, -pi back
    P = P[np.argsort(phi)][::-1]  # front -> back around the right hip
    # resample by arc length, smooth
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(8, int(d[-1] / 0.012))
    t = np.linspace(0, d[-1], n)
    Q = np.stack([np.interp(t, d, P[:, k]) for k in range(3)], 1)
    for _ in range(3):
        Q[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
    out = np.stack([Q[:, 0], Q[:, 1] - 0.02, np.zeros(n)], 1)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    Q = Q + out * 0.008 + V3(0, 0, -0.002)
    u = t / max(t[-1], 1e-6)
    r = 0.0125 * (1 + 0.35 * np.abs(np.sin(t * 48.0)) + 0.15 * nz.noise(Q * 40.0)) * np.clip(np.minimum(u, 1 - u) / 0.12, 0.35, 1)
    return tube(Q, r, sides=7)


def husk_cloth(V, F, fmat, Widx, Wval, bidx, seed=9, sdf=None):
    """Torn crew-suit remnants: ragged trousers (one leg ripped away high on the hip, the other ragged to mid-thigh,
    holes, a torn-open back, a rolled waistband) with hanging strips, and a right sleeve remnant."""
    nz = Noise(seed); rng = np.random.RandomState(seed)
    N = vertex_normals(V, F)
    C = V[F].mean(1)
    dom = Widx[:, 0]  # dominant bone per vertex
    fdom = dom[F[:, 0]]

    def in_bones(bones):
        ids = np.array([bidx[b] for b in bones if b in bidx])
        return np.isin(fdom, ids)

    n1 = nz.fbm(C * 9.0, 3); n2 = nz.fbm(C * 26.0 + 5.0, 2)
    x, y, z = C[:, 0], C[:, 1], C[:, 2]
    masks = []
    # trousers: waistband (rolled down on the right) to ragged hems: the left leg ripped away high on the hip, the right
    # hanging to mid-thigh (lower at the back); jagged tongues along the hems; holes and a V torn open at the back
    roll_side = np.clip((-x - 0.045) / 0.05, 0, 1)
    waist = 1.085 + 0.02 * (y > 0.0) - 0.030 * roll_side
    jag = 0.032 * nz.noise(np.stack([x * 26.0, y * 26.0, np.full_like(x, 0.37)], 1)) + 0.010 * n2
    hem_r = 0.768 + 0.022 * n1 - 0.018 * np.clip(y / 0.06, 0, 1)
    hem_l = 0.905 + 0.095 * np.clip((x - 0.06) / 0.11, 0, 1)
    hem = np.where(x < 0.0, hem_r, hem_l) + jag
    m_tr = (z < waist + 0.012 * n2) & (z > hem) & in_bones(['pelvis', 'thigh_l', 'thigh_r', 'spine_01'])
    m_tr &= ~((y > 0.04) & (np.abs(x - 0.012 + 0.008 * n2) < 0.058 * np.clip((z - 0.972) / 0.125, 0, 1)))
    for c, r in TROUSER_HOLES:
        m_tr &= np.linalg.norm((C - np.asarray(c)) / np.asarray(r), axis=1) > 1.0 + 0.3 * nz.noise(C * 38.0 + 2.0)
    masks.append(('trousers', m_tr, 0.0065, 0.013, 0.0055))
    # shirt rag: left shoulder + upper back, torn diagonally
    m_co = (z > 1.40 + 0.03 * n1 + 0.25 * np.clip(-x, 0, None)) & (z < 1.585 + 0.015 * n2)
    m_co &= in_bones(['spine_03', 'spine_02', 'clavicle_l', 'upperarm_l'])
    m_co &= (x > -0.02 + 0.03 * n2)
    m_co &= (n1 + 0.25 * n2) < 0.10
    # (shirt rag dropped: at game distance it read as cracked plates on the chest)
    # right sleeve remnant on upper arm
    m_sl = in_bones(['upperarm_r']) & ((n1 + 0.25 * n2) < 0.22) & (z < 1.50)
    masks.append(('sleeve', m_sl, 0.004, 0.008, 0.0035))
    parts = []
    skin_face = fmat == 0
    from creature_mesh import decimate
    from scipy.spatial import cKDTree
    tree_body = cKDTree(V)
    for name, m, off, slack, folds in masks:
        m = m & skin_face
        if m.sum() < 20: continue
        sub = F[m]
        used = np.unique(sub)
        remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        Vs = V[used]; Fs = remap[sub]; Ns = N[used]
        if len(Fs) > 300:
            Vd, Fd = decimate(Vs, Fs, int(len(Fs) * 0.36))
            nn_i = cKDTree(Vs).query(Vd)[1]
            used = used[nn_i]; Vs = Vd; Fs = Fd; Ns = Ns[nn_i]
        Vo = _drape(Vs, Fs, Ns, sdf, off, slack, nz, folds=folds, pin_edges=(name == 'trousers'))
        if name == 'trousers':  # flare away from the thighs toward the ragged hem (gravity + slack)
            zz = Vo[:, 2]
            fl = np.clip((0.98 - zz) / 0.22, 0, 1) ** 1.3
            Nd = vertex_normals(Vo, Fs)
            outw = Nd * np.array([1.0, 1.0, 0.0])
            Vo = Vo + outw * (0.016 * fl)[:, None] + np.array([0, 0, -0.008]) * fl[:, None]
        Vsh, Fsh = shell(Vo, Fs, 0.0022)
        # weights from the nearest body vertex of the draped position
        wi = tree_body.query(Vo)[1]
        widx = np.vstack([Widx[wi], Widx[wi]]); wval = np.vstack([Wval[wi], Wval[wi]])
        parts.append(Part(Vsh, Fsh, 'M_ClothTorn', widx, wval, name='cloth_' + name))
        if name == 'trousers':
            roll = _waist_roll(Vo, Fs, nz)
            if roll is not None:
                Vt, Ft = roll
                wi = tree_body.query(Vt)[1]
                parts.append(Part(Vt, Ft, 'M_ClothTorn', Widx[wi], Wval[wi], name='cloth_roll'))
            bv = _boundary_verts(Fs)
            Nn = vertex_normals(Vo, Fs)
            for tgt, L, w, bone in TROUSER_STRIPS:
                cb = bv[Vo[bv, 2] < tgt[2] + 0.02]  # a torn hem / gap edge, not the waistband above it
                vi = cb[np.argmin(np.linalg.norm(Vo[cb] - np.asarray(tgt), axis=1))]
                p0 = Vo[vi] + Nn[vi] * 0.002
                side = nrm(np.cross(Nn[vi], [0, 0, 1]))
                down = nrm(np.array([0, 0, -1.0]) + Nn[vi] * 0.15)
                Vr, Fr = _ribbon(p0, down, side, L, w, 7, rng, nz)
                if sdf is not None:  # keep the strip outside the body
                    d = sdf(Vr); Vr = Vr + Nn[vi] * np.clip(0.004 - d, 0, None)[:, None]
                parts.append(Part(Vr, Fr, 'M_ClothTorn', *rigid(len(Vr), bidx[bone]), name='cloth_strip'))
                print(f'[husk] cloth strip {L * 100:.0f} cm on {bone} from {np.round(p0, 3)} to {np.round(Vr[len(Vr) // 2 - 1], 3)}')
        # hanging strips from the lowest boundary points of the sleeve
        if name == 'sleeve':
            loops = boundary_loops(Fs)
            cand = []
            for lp in loops:
                if len(lp) < 12: continue
                cand += list(lp)
            cand = np.array(cand)
            if not len(cand): continue
            nstrip = 2
            zc = Vo[cand, 2]
            order = cand[np.argsort(zc)]
            picked = []
            for vi in order:
                if all(np.linalg.norm(Vo[vi] - Vo[p]) > 0.06 for p in picked): picked.append(vi)
                if len(picked) >= nstrip: break
            Nn = vertex_normals(Vo, Fs)
            for vi in picked:
                p0 = Vo[vi] + Nn[vi] * 0.002
                side = nrm(np.cross(Nn[vi], [0, 0, 1]))
                down = nrm(np.array([0, 0, -1.0]) + Nn[vi] * 0.15)
                L = rng.uniform(0.06, 0.12)
                Vr, Fr = _ribbon(p0, down, side, L, rng.uniform(0.022, 0.04), 7, rng, nz)
                # keep strips outside the body
                if sdf is not None:
                    d = sdf(Vr); Vr = Vr + Nn[vi] * np.clip(0.004 - d, 0, None)[:, None]
                wi = tree_body.query(Vr[:1])[1][0]
                parts.append(Part(Vr, Fr, 'M_ClothTorn', *_strip_weights(Vr, p0, L, Widx[wi], Wval[wi], bidx), name='cloth_strip'))
    return parts


# =========================================================================================== metal
def husk_metal(V, F, Widx, Wval, bidx, J, seed=13, fmat=None):
    rng = np.random.RandomState(seed)
    N = vertex_normals(V, F)
    okv = np.zeros(len(V), bool)
    if fmat is not None: okv[F[fmat == 0].ravel()] = True
    else: okv[:] = True
    parts = []
    targets = [
        ('plate', J['shoulder_l'] + V3(0.01, -0.03, 0.04), (0.030, 0.022, 0.0025)),
        ('shard', J['hip_l'] + (J['knee_l'] - J['hip_l']) * 0.62 + V3(0.04, -0.03, 0), (0.012, 0.028, 0.004)),
        # (v10: the skull is lower, so the plate moved up onto the convex left parietal; on the ear-root
        #  ridge it stood out as a tab above the ear)
        ('plate', J['head'] + V3(0.058, 0.035, 0.168), (0.016, 0.012, 0.002)),
        ('shard', V3(-0.11, -0.07, 1.30), (0.01, 0.022, 0.003)),
        ('plate', J['knee_r'] + (J['ankle_r'] - J['knee_r']) * 0.35 + V3(0, -0.02, 0), (0.012, 0.022, 0.0025)),
    ]
    # rivet row on right forearm
    for t in np.linspace(0.25, 0.6, 4):
        p = J['elbow_r'] + (J['wrist1_r'] - J['elbow_r']) * t + V3(-0.01, -0.02, 0.0)
        targets.append(('rivet', p, (0.0045, 0.0045, 0.004)))
    for kind, p, size in targets:
        i = np.argmin(np.linalg.norm(V - p, axis=1) + 10.0 * (~okv))
        q = V[i]; n = N[i]
        t1 = nrm(np.cross(n, [0, 0, 1]) if abs(n[2]) < 0.9 else np.cross(n, [1, 0, 0]))
        t1 = rot_axis(n, rng.uniform(0, math.pi)) @ t1
        t2 = np.cross(n, t1)
        if kind == 'rivet':
            # domed rivet head + shank
            sides = 8; Vr = []; Fr = []
            ring = [q + n * 0.0005 + (math.cos(a) * t1 + math.sin(a) * t2) * size[0] for a in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
            ring2 = [q + n * 0.0025 + (math.cos(a) * t1 + math.sin(a) * t2) * size[0] * 0.75 for a in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
            Vr = np.array(ring + ring2 + [q + n * 0.0038, q - n * 0.006])
            for k in range(sides):
                j = (k + 1) % sides
                Fr += [[k, j, sides + j], [k, sides + j, sides + k], [sides + k, sides + j, 2 * sides]]
                Fr += [[j, k, 2 * sides + 1]]
            Vm, Fm = Vr, np.array(Fr)
        else:
            # bent plate / shard: subdivided box, jagged outline, half buried
            a, b, c = size
            nx, ny = 4, 4
            top = []; bot = []
            for iy in range(ny + 1):
                for ix in range(nx + 1):
                    u = (ix / nx - 0.5) * 2; v = (iy / ny - 0.5) * 2
                    jag = 1.0 - (0.25 * rng.rand() if (ix in (0, nx) or iy in (0, ny)) else 0)
                    if kind == 'shard': jag *= (1 - 0.6 * abs(u) * (1 - abs(v)))
                    bend = 0.004 * (u * u)
                    pos = q + t1 * (u * a * jag) + t2 * (v * b * jag) - n * (0.6 * c + bend) + n * (0.003 if kind == 'shard' else 0.0)
                    if kind == 'shard': pos = pos + n * (0.012 * (v + 1) * 0.5)
                    top.append(pos + n * c); bot.append(pos - n * c)
            Vm = np.array(top + bot); off = len(top); Fm = []
            W = nx + 1
            for iy in range(ny):
                for ix in range(nx):
                    a0 = iy * W + ix; a1 = a0 + 1; a2 = a0 + W + 1; a3 = a0 + W
                    Fm += [[a0, a1, a2], [a0, a2, a3], [off + a0, off + a2, off + a1], [off + a0, off + a3, off + a2]]
            # rims
            border = [iy * W + 0 for iy in range(ny + 1)][::-1] + [0 * W + ix for ix in range(1, nx + 1)]
            ring = [(0 * W + ix) for ix in range(nx + 1)] + [(iy * W + nx) for iy in range(1, ny + 1)] + \
                   [(ny * W + ix) for ix in range(nx - 1, -1, -1)] + [(iy * W) for iy in range(ny - 1, 0, -1)]
            for k in range(len(ring)):
                i0 = ring[k]; i1 = ring[(k + 1) % len(ring)]
                Fm += [[i1, i0, off + i0], [i1, off + i0, off + i1]]
            Fm = np.array(Fm)
            fn = np.cross(Vm[Fm[0, 1]] - Vm[Fm[0, 0]], Vm[Fm[0, 2]] - Vm[Fm[0, 0]])
            if np.dot(fn, n) < 0: Fm = Fm[:, [0, 2, 1]]
        w = (np.tile(Widx[i], (len(Vm), 1)), np.tile(Wval[i], (len(Vm), 1)))
        parts.append(Part(Vm, Fm, 'M_BareSteel', w[0], w[1], name='metal_' + kind))
    return parts


# =========================================================================================== strands
def sag_curve(a, b, sag, n=9, side=None):
    a = np.asarray(a, float); b = np.asarray(b, float)
    t = np.linspace(0, 1, n)[:, None]
    P = a + (b - a) * t
    down = V3(0, 0, -1) if side is None else nrm(side)
    P = P + down * (sag * 4 * t * (1 - t))
    return P, t.ravel()


def husk_strands(REFS, J, bidx, seed=21):
    rng = np.random.RandomState(seed)
    yb, wd = REFS['yback'], REFS['wid']
    parts = []

    def strand(a, b, ra, rb, bone_a, bone_b, sag, mat='M_Flesh', n=9, side=None, sides=5):
        P, t = sag_curve(a, b, sag, n=n, side=side)
        r = ra + (rb - ra) * t
        r = r * (0.75 + 0.25 * np.abs(np.cos(t * math.pi)))  # thinner in the middle (stretched)
        V, F = tube(P, r, sides=sides)
        tt = np.repeat(t, sides)
        tt = np.concatenate([tt, [0.0, 1.0]])
        parts.append(Part(V, F, mat, *blend2(tt, bidx[bone_a], bidx[bone_b]), name='strand'))

    # across the spine split
    for z in np.linspace(1.20, 1.64, 7):
        z = float(z + rng.uniform(-0.012, 0.012)); w = float(wd(z)); y0 = float(yb(z))
        bone = 'spine_01' if z < 1.26 else ('spine_02' if z < 1.42 else ('spine_03' if z < 1.58 else 'neck_01'))
        a = V3(w * 0.9, y0 - 0.006, z + rng.uniform(-0.01, 0.01)); b = V3(-w * 0.9, y0 - 0.006, z + rng.uniform(-0.01, 0.01))
        strand(a, b, 0.0035, 0.003, bone, bone, sag=0.012, side=V3(0, -1, -0.4), mat='M_Gore' if rng.rand() < 0.5 else 'M_Flesh')
    # head: halves inner faces -> maw core (stretch when the pod opens)
    for s, sx in (('l', 1.0), ('r', -1.0)):
        # (thin valve->core wires removed: the mucus webs near the hinge replace them)
        # elbow sinew (outer/back side)
        el = J['elbow_' + s]; d1 = J['d1_' + s]; d2 = J['d2_' + s]
        back = nrm(np.cross(d1, V3(sx, 0, 0))) if False else V3(0, 1, 0)
        a = el - d1 * 0.07 + back * 0.03; b = el + d2 * 0.08 + back * 0.022
        strand(a, b, 0.004, 0.0035, 'upperarm_' + s, 'lowerarm_' + s, sag=-0.008, side=back)
        # extra joint sinew across the bony knuckle
        w1 = J['wrist1_' + s]; d3 = J['d3_' + s]
        for k in range(2):
            o = V3(sx * 0.012 * (k * 2 - 1), 0.012, 0)
            a = w1 - d2 * 0.06 + o; b = w1 + d3 * 0.06 + o
            strand(a, b, 0.0032, 0.0028, 'lowerarm_' + s, 'lowerarm_ext_' + s, sag=-0.006, side=V3(0, 1, 0.2))
        # behind knee
        kn = J['knee_' + s]
        a = kn + V3(sx * 0.02, 0.06, 0.09); b = kn + V3(sx * 0.015, 0.045, -0.08)
        strand(a, b, 0.0042, 0.0035, 'thigh_' + s, 'calf_' + s, sag=-0.006, side=V3(0, 1, 0))
        # neck: from skull base to the neck
        a = V3(sx * 0.035, 0.035, 1.79); b = V3(sx * 0.03, 0.04, 1.69)
        strand(a, b, 0.0045, 0.004, 'jaw_' + s, 'neck_01', sag=-0.005, side=V3(0, 1, 0))
    husk_mucus(REFS, bidx, parts, rng)
    return parts


def husk_mucus(REFS, bidx, parts, rng):
    """Mucus / tissue strands between the two head valves. Interior strands: left wall -> (middle follows the maw
    core) -> right wall, forming stretched V-webs when the pod opens. Front strands bridge the seam lips and stretch
    straight across the opening."""
    cav = REFS['cavity']; gap = REFS['gap']

    def surface_pts(sx, n, ylim, zlim, xmin):
        P = np.stack([sx * rng.uniform(xmin, 0.065, 60000), rng.uniform(*ylim, 60000), rng.uniform(*zlim, 60000)], 1)
        d = cav.eval(P)
        P = P[np.abs(d) < 0.0012]
        return P[rng.choice(len(P), min(n, len(P)), replace=False)] if len(P) else P

    def add(a, b, r_end, r_mid, sag, three):
        Pc, t = sag_curve(a, b, sag, n=11, side=V3(0, 0, -1))
        r = r_mid + (r_end - r_mid) * np.abs(2 * t - 1) ** 1.6
        V, F = tube(Pc, r, sides=4)
        tt = np.concatenate([np.repeat(t, 4), [0.0, 1.0]])
        widx = np.zeros((len(V), 4), np.int64); wval = np.zeros((len(V), 4))
        widx[:, 0] = bidx['jaw_l']; widx[:, 1] = bidx['jaw_r']; widx[:, 2] = bidx['maw']; widx[:, 3] = bidx['head']
        if three:
            wl = np.clip(1 - 2 * tt, 0, 1) ** 0.7; wr = np.clip(2 * tt - 1, 0, 1) ** 0.7
            wval[:, 0] = wl; wval[:, 1] = wr; wval[:, 2] = 1 - wl - wr
        else:
            wval[:, 0] = 1 - tt; wval[:, 1] = tt
        parts.append(Part(V, F, 'M_Flesh', widx, wval, name='strand'))

    L = surface_pts(1.0, 40, (-0.02, 0.05), (1.77, 1.93), 0.018)
    R = surface_pts(-1.0, 40, (-0.02, 0.05), (1.77, 1.93), 0.018)
    used = set()
    k = 0
    for a in L:
        if k >= 4 or not len(R): break
        dd = np.linalg.norm((R - a)[:, 1:], axis=1) + 0.5 * np.abs(R[:, 0] + a[0])
        for j in np.argsort(dd):
            if j not in used and dd[j] < 0.03:
                used.add(j)
                add(a, R[j], rng.uniform(0.0026, 0.0036), rng.uniform(0.0009, 0.0014), rng.uniform(0.006, 0.014), True)
                k += 1
                break
    # (no strands across the front lips: they stretch to 30 cm when the pod opens)
    for z in []:
        a = b = None
        pass
