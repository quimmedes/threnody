"""THRENODY architecture kit -- geometry kernel + kit/export pipeline.

All modeling is done in G-space = three.js space (x right, y UP, z forward). Conversion to Blender happens only
when the final mesh is created: Blender (X, Y, Z) = (x, -z, y). glTF export (+Y up) maps it back exactly.

Primitives (all return Part objects in G-space, faces outward):
  rbox(b0, b1, r)            rounded box (grid surface projected onto rounded edges) + support loops for vertex masks
  lathe(profile, segs)       revolve (radius, height) profile around local +Y (bolts, flanges, lamps, wheels)
  sweep(profile, path)       sweep a closed 2D profile along a polyline (mitred joints) -> pipes, ducts, beams
  plate_poly(...)            extruded polygon slab (rounded vertical edges via profile)
Kit: accumulates parts per material under a transform stack, builds ONE Blender mesh (material slots), collision
child, mask bake (with neighbour occluders so AO matches across module joints), cache to .blend, GLB export.
"""
import bpy, bmesh, math, os, sys, random, time, tempfile
import numpy as np
from contextlib import contextmanager
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

TAU = 2.0 * math.pi
CACHE = os.environ.get('ARCH_CACHE', os.path.join(tempfile.gettempdir(), 'threnody_arch_cache'))
MODELS = C.MODELS
PREV = os.path.join(C.PREVIEWS, 'architecture')

# ============================================================================================ matrices (G-space)
def T(x=0.0, y=0.0, z=0.0):
    M = np.eye(4); M[:3, 3] = (x, y, z); return M

def Sc(x=1.0, y=None, z=None):
    M = np.eye(4); M[0, 0] = x; M[1, 1] = x if y is None else y; M[2, 2] = x if z is None else z; return M

def Rx(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[1, 1] = c; M[1, 2] = -s; M[2, 1] = s; M[2, 2] = c; return M

def Ry(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0] = c; M[0, 2] = s; M[2, 0] = -s; M[2, 2] = c; return M

def Rz(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0] = c; M[0, 1] = -s; M[1, 0] = s; M[1, 1] = c; return M

def mul(*Ms):
    R = np.eye(4)
    for M in Ms: R = R @ M
    return R

MIRROR_X = Sc(-1, 1, 1)

def nrm(v):
    v = np.asarray(v, float); L = np.linalg.norm(v); return v / L if L > 1e-12 else v

def basis_y_to(d, pos=(0, 0, 0), roll_ref=None):
    """Matrix whose local +Y maps to direction d (local X/Z chosen stably), translated to pos."""
    y = nrm(d)
    ref = np.array(roll_ref if roll_ref is not None else ((0, 0, 1) if abs(y[2]) < 0.9 else (1, 0, 0)), float)
    x = np.cross(y, ref); x = nrm(x) if np.linalg.norm(x) > 1e-9 else nrm(np.cross(y, (1, 0, 0)))
    z = np.cross(x, y)
    M = np.eye(4); M[:3, 0] = x; M[:3, 1] = y; M[:3, 2] = z; M[:3, 3] = pos
    return M

# ============================================================================================ Part
class Part:
    """Mesh fragment: V (n,3) float, loops (flat int), sizes (per-face int), uv (n_loops,2) or None (box-project)."""
    __slots__ = ('V', 'loops', 'sizes', 'uv')

    def __init__(self, V, loops, sizes, uv=None):
        self.V = np.asarray(V, float).reshape(-1, 3)
        self.loops = np.asarray(loops, np.int64).ravel()
        self.sizes = np.asarray(sizes, np.int64).ravel()
        self.uv = None if uv is None else np.asarray(uv, float).reshape(-1, 2)

    def copy(self):
        return Part(self.V.copy(), self.loops.copy(), self.sizes.copy(), None if self.uv is None else self.uv.copy())

    def xf(self, M):
        """Return transformed copy (reverses winding for mirrored matrices)."""
        M = np.asarray(M, float)
        V = self.V @ M[:3, :3].T + M[:3, 3]
        p = Part(V, self.loops.copy(), self.sizes.copy(), None if self.uv is None else self.uv.copy())
        if np.linalg.det(M[:3, :3]) < 0: p.flip()
        return p

    def flip(self):
        starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]])
        fid = np.repeat(np.arange(len(self.sizes)), self.sizes)
        j = np.arange(len(self.loops)) - starts[fid]
        idx = starts[fid] + self.sizes[fid] - 1 - j
        self.loops = self.loops[idx]
        if self.uv is not None: self.uv = self.uv[idx]
        return self

    def ntris(self):
        return int(np.sum(self.sizes - 2))


def merge_parts(parts):
    parts = [p for p in parts if p is not None and len(p.sizes)]
    if not parts: return None
    Vs, Ls, Ss, UVs, off = [], [], [], [], 0
    anyuv = any(p.uv is not None for p in parts)
    for p in parts:
        Vs.append(p.V); Ls.append(p.loops + off); Ss.append(p.sizes); off += len(p.V)
        if anyuv: UVs.append(p.uv if p.uv is not None else box_uv(p))
    return Part(np.concatenate(Vs), np.concatenate(Ls), np.concatenate(Ss), np.concatenate(UVs) if anyuv else None)


def face_normals(p):
    """Newell normals per face (numpy)."""
    starts = np.concatenate([[0], np.cumsum(p.sizes)[:-1]])
    fid = np.repeat(np.arange(len(p.sizes)), p.sizes)
    li = np.arange(len(p.loops))
    nxt = li + 1
    wrap = li == (starts[fid] + p.sizes[fid] - 1)
    nxt[wrap] = starts[fid][wrap]
    a = p.V[p.loops]; b = p.V[p.loops[nxt]]
    c = np.stack([(a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2]),
                  (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0]),
                  (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])], 1)
    N = np.zeros((len(p.sizes), 3))
    np.add.at(N, fid, c)
    L = np.linalg.norm(N, axis=1); L[L < 1e-15] = 1
    return N / L[:, None]


def box_uv(p, scale=1.0, offset=(0.0, 0.0)):
    """Per-loop box projection in G-space, 1 UV unit = 1 m. Vertical axis of wall faces maps to v (texture up = up)."""
    N = face_normals(p)
    fid = np.repeat(np.arange(len(p.sizes)), p.sizes)
    n = N[fid]
    P = p.V[p.loops]
    ax = np.argmax(np.abs(n), axis=1)
    u = np.where(ax == 0, -P[:, 2] * np.sign(n[:, 0] + 1e-12), np.where(ax == 1, P[:, 0], P[:, 0] * np.sign(n[:, 2] + 1e-12)))
    v = np.where(ax == 0, P[:, 1], np.where(ax == 1, -P[:, 2] * np.sign(n[:, 1] + 1e-12), P[:, 1]))
    return np.stack([u * scale + offset[0], v * scale + offset[1]], 1)


# ============================================================================================ primitives
def _grid_loops(nu, nv, base=0, flip=False, closed_u=False):
    """Quads for a (nu x nv) vertex grid indexed i*nv + j (i along u, j along v)."""
    iu = nu if closed_u else nu - 1
    i, j = np.meshgrid(np.arange(iu), np.arange(nv - 1), indexing='ij')
    i = i.ravel(); j = j.ravel()
    i1 = (i + 1) % nu
    a = i * nv + j; b = i1 * nv + j; c = i1 * nv + j + 1; d = i * nv + j + 1
    q = np.stack([a, b, c, d], 1) if not flip else np.stack([a, d, c, b], 1)
    return q + base


def _axis_lines(h, r, support, cell, seg=2):
    pts = [-h, h]
    if r > 1e-6:
        pts += [-h + r, h - r]
        if seg >= 4:
            d = r * (1 - math.tan(math.radians(22.5))); pts += [-h + d, h - d]
    a, b = -h + r, h - r
    if support and support > 0 and 2 * h > 0.25 and (b - a) > 3.0 * support:
        pts += [a + support, b - support]; a, b = a + support, b - support
    if cell and (b - a) > cell * 1.05:
        n = int(math.ceil((b - a) / cell)); pts += list(np.linspace(a, b, n + 1)[1:-1])
    return np.unique(np.round(np.array(pts), 7))


def rbox(b0, b1=None, r=0.008, seg=2, support=0.022, cell=0.5, M=None, drop=()):
    """Rounded box between corners b0,b1 (or size tuple centered at origin if b1 None).
    drop: faces to omit, e.g. ('+x',) for a hidden back side (bevel strips are kept)."""
    if b1 is None:
        s = np.asarray(b0, float); b0 = -s / 2; b1 = s / 2
    b0 = np.asarray(b0, float); b1 = np.asarray(b1, float)
    lo, hi = np.minimum(b0, b1), np.maximum(b0, b1)
    c = (lo + hi) / 2; h = (hi - lo) / 2
    r = max(0.0, min(r, 0.49 * float(h.min()) * 2 * 0.5))
    lines = [_axis_lines(h[k], r, support, cell, seg) for k in range(3)]
    Vs, Qs, off = [], [], 0
    for a in range(3):
        b_, c_ = (a + 1) % 3, (a + 2) % 3
        for s in (-1, 1):
            U, W = np.meshgrid(lines[b_], lines[c_], indexing='ij')
            P = np.zeros((U.size, 3)); P[:, a] = s * h[a]; P[:, b_] = U.ravel(); P[:, c_] = W.ravel()
            Vs.append(P)
            q = _grid_loops(len(lines[b_]), len(lines[c_]), off, flip=(s < 0))
            if ('+' if s > 0 else '-') + 'xyz'[a] in drop:
                # keep only the outer ring of quads (bevel/support strips) on dropped faces
                nb, nc = len(lines[b_]) - 1, len(lines[c_]) - 1
                ii, jj = np.meshgrid(np.arange(nb), np.arange(nc), indexing='ij')
                ring = ((ii == 0) | (ii == nb - 1) | (jj == 0) | (jj == nc - 1)).ravel()
                q = q[ring] if r > 1e-6 else q[:0]
            Qs.append(q)
            off += len(P)
    V = np.concatenate(Vs); Q = np.concatenate(Qs)
    key = np.round(V * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = V[first]; Q = inv.ravel()[Q]
    if r > 0:
        q = np.clip(V, -h + r, h - r); n = V - q; L = np.linalg.norm(n, axis=1)
        m = L > 1e-9
        V[m] = q[m] + n[m] / L[m, None] * r
    V = V + c
    p = Part(V, Q.ravel(), np.full(len(Q), 4))
    return p.xf(M) if M is not None else p


def lathe(profile, segs=16, a0=0.0, a1=TAU, uv_r=None, M=None, phase=0.0):
    """Revolve [(radius, height), ...] around local +Y. Profile should run counter-clockwise in (r,h) (e.g. bottom
    centre -> outer -> top centre) for outward faces. r==0 points become poles."""
    prof = [(float(r), float(y)) for r, y in profile]
    full = abs((a1 - a0) - TAU) < 1e-9
    nseg = segs
    ncol = nseg if full else nseg + 1
    ang = a0 + phase + (a1 - a0) * np.arange(ncol) / nseg
    Vs, rings, idx = [], [], 0
    for r, y in prof:
        if r < 1e-9:
            Vs.append([[0.0, y, 0.0]]); rings.append(('pole', idx)); idx += 1
        else:
            P = np.stack([r * np.cos(ang), np.full(ncol, y), r * np.sin(ang)], 1)
            Vs.append(P); rings.append(('ring', idx)); idx += ncol
    V = np.concatenate(Vs)
    # cumulative profile length for v
    plen = [0.0]
    for k in range(1, len(prof)):
        plen.append(plen[-1] + math.hypot(prof[k][0] - prof[k - 1][0], prof[k][1] - prof[k - 1][1]))
    R = uv_r if uv_r is not None else max(r for r, _ in prof)
    loops, sizes, uvs = [], [], []
    ncell = nseg
    for k in range(len(prof) - 1):
        (ta, ia), (tb, ib) = rings[k], rings[k + 1]
        for j in range(ncell):
            j1 = (j + 1) % ncol if full else j + 1
            ua = (a1 - a0) * j / nseg * R; ub = (a1 - a0) * (j + 1) / nseg * R
            va, vb = plen[k], plen[k + 1]
            if ta == 'ring' and tb == 'ring':
                loops += [ia + j, ib + j, ib + j1, ia + j1]; sizes.append(4)
                uvs += [(ua, va), (ua, vb), (ub, vb), (ub, va)]
            elif ta == 'ring' and tb == 'pole':
                loops += [ia + j, ib, ia + j1]; sizes.append(3)
                uvs += [(ua, va), ((ua + ub) / 2, vb), (ub, va)]
            elif ta == 'pole' and tb == 'ring':
                loops += [ia, ib + j, ib + j1]; sizes.append(3)
                uvs += [((ua + ub) / 2, va), (ua, vb), (ub, vb)]
    # orientation: with x=r cos, z=r sin the above order is outward for CCW profiles? verify & fix by test below
    p = Part(V, loops, sizes, uvs)
    return p.xf(M) if M is not None else p


def circle(r, n=16, phase=0.0):
    a = phase + TAU * np.arange(n) / n
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def rrect(w, h, r=0.01, cx=0.0, cy=0.0, support=0.0, cell=0.0, arc=2):
    """Rounded rectangle profile (CCW), optional support points near corners and subdivision of long sides."""
    r = min(r, w / 2 * 0.98, h / 2 * 0.98)
    hw, hh = w / 2, h / 2
    pts = []
    corners = [(hw - r, -hh + r, -90), (hw - r, hh - r, 0), (-hw + r, hh - r, 90), (-hw + r, -hh + r, 180)]
    side_len = [h - 2 * r, w - 2 * r, h - 2 * r, w - 2 * r]
    for k, (ccx, ccy, a0) in enumerate(corners):
        if r > 1e-6:
            for s in range(arc + 1):
                a = math.radians(a0 + 90 * s / arc)
                pts.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
        else:
            pts.append((ccx + (0 if k in (0, 1) else 0), ccy))
        # side from this corner's end to next corner's start
        L = side_len[(k + 1) % 4] if False else None
        a_end = math.radians(a0 + 90)
        p0 = np.array([ccx + r * math.cos(a_end), ccy + r * math.sin(a_end)])
        nx, ny, na = corners[(k + 1) % 4]
        a_st = math.radians(na)
        p1 = np.array([nx + r * math.cos(a_st), ny + r * math.sin(a_st)])
        L = np.linalg.norm(p1 - p0)
        ts = []
        if support and L > 3 * support: ts += [support / L, 1 - support / L]
        if cell and L > cell * 1.05:
            n = int(math.ceil(L / cell)); ts += list(np.linspace(0, 1, n + 1)[1:-1])
        for t in sorted(set(round(t, 6) for t in ts)):
            pts.append(tuple(p0 + (p1 - p0) * t))
    P = np.array(pts) + (cx, cy)
    # remove consecutive duplicates
    keep = [0] + [i for i in range(1, len(P)) if np.linalg.norm(P[i] - P[i - 1]) > 1e-7]
    P = P[keep]
    if np.linalg.norm(P[0] - P[-1]) < 1e-7: P = P[:-1]
    return P


def poly_profile(points, r=0.0, arc=2, support=0.0):
    """Arbitrary CCW polygon profile with rounded corners (radius r)."""
    P = np.asarray(points, float)
    n = len(P)
    if r <= 0: return P
    out = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        d0 = nrm(b - a); d1 = nrm(c - b)
        cosang = np.clip(np.dot(-d0, d1), -1, 1)
        theta = math.acos(cosang)  # interior angle
        if theta > math.pi - 1e-3: out.append(b); continue
        t = r / math.tan(theta / 2)
        t = min(t, np.linalg.norm(b - a) * 0.45, np.linalg.norm(c - b) * 0.45)
        p0 = b - d0 * t; p1 = b + d1 * t
        if support and support > 0:
            if np.linalg.norm(b - a) > 2 * (t + support) + 1e-6: pass
        # quadratic bezier-ish arc between p0 and p1 with control b
        for s in range(arc + 1):
            u = s / arc
            out.append((1 - u) ** 2 * p0 + 2 * (1 - u) * u * b + u ** 2 * p1)
    return np.array(out)


def _rot_between(a, b):
    a = nrm(a); b = nrm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(np.dot(a, b))
    if s < 1e-12:
        if c > 0: return np.eye(3)
        # 180 deg: any perpendicular axis
        ax = nrm(np.cross(a, (1, 0, 0) if abs(a[0]) < 0.9 else (0, 1, 0)))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + 2 * K @ K
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


def subdivide_path(path, max_len):
    P = np.asarray(path, float); out = [P[0]]
    for i in range(1, len(P)):
        L = np.linalg.norm(P[i] - P[i - 1]); n = max(1, int(math.ceil(L / max_len - 1e-9)))
        for k in range(1, n + 1): out.append(P[i - 1] + (P[i] - P[i - 1]) * k / n)
    return np.array(out)


def fillet_path(path, radius, seg=6):
    """Replace interior corners of a polyline with circular arcs."""
    P = np.asarray(path, float)
    if len(P) < 3 or radius <= 0: return P
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        d0 = nrm(b - a); d1 = nrm(c - b)
        cosang = np.clip(np.dot(d0, d1), -1, 1); ang = math.acos(cosang)
        if ang < 1e-4: out.append(b); continue
        t = radius * math.tan(ang / 2)
        t = min(t, np.linalg.norm(b - a) * 0.5, np.linalg.norm(c - b) * 0.5)
        rr = t / math.tan(ang / 2)
        p0 = b - d0 * t
        # centre of arc
        nvec = nrm(d1 - d0)  # points toward centre
        ctr = p0 + nrm(nvec - np.dot(nvec, d0) * d0) * rr
        v0 = p0 - ctr; axis = nrm(np.cross(d0, d1))
        for s in range(seg + 1):
            th = ang * s / seg
            R = _rodrigues(axis, th)
            out.append(ctr + R @ v0)
    out.append(P[-1])
    # dedupe
    res = [out[0]]
    for q in out[1:]:
        if np.linalg.norm(q - res[-1]) > 1e-7: res.append(q)
    return np.array(res)


def _rodrigues(axis, th):
    k = nrm(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def sweep(profile, path, ref=(0, 1, 0), cap0=False, cap1=False, uv_mode='sweep', scales=None, closed=True,
          v_offset=None, M=None):
    """Sweep CCW profile (px -> frame B, py -> frame N) along polyline path with mitred joints.
    For a path along +z with ref +y: px -> +x, py -> +y. uv_mode: 'sweep' (u = profile arc length,
    v = path length + v_offset (defaults to path start z)) or 'box' (box projection at build)."""
    P = np.asarray(path, float); prof = np.asarray(profile, float)
    k = len(P); m = len(prof)
    D = P[1:] - P[:-1]; L = np.linalg.norm(D, axis=1); D = D / L[:, None]
    t0 = D[0]; r = np.asarray(ref, float)
    if abs(np.dot(nrm(r), t0)) > 0.98: r = np.array((1.0, 0, 0)) if abs(t0[0]) < 0.9 else np.array((0, 0, 1.0))
    N0 = nrm(r - np.dot(r, t0) * t0)
    frames = [N0]
    for j in range(1, k - 1):
        R = _rot_between(D[j - 1], D[j]); frames.append(nrm(R @ frames[-1]))
    rings = []
    for i in range(k):
        if i == 0: d, N = D[0], frames[0]; mplane = d
        elif i == k - 1: d, N = D[-1], frames[-1]; mplane = d
        else: d, N = D[i - 1], frames[i - 1]; mplane = nrm(D[i - 1] + D[i])
        B = np.cross(N, d)
        sc = 1.0 if scales is None else scales[i]
        off = (prof[:, :1] * B + prof[:, 1:2] * N) * sc
        s = -(off @ mplane) / max(np.dot(d, mplane), 1e-6)
        rings.append(P[i] + off + s[:, None] * d)
    V = np.concatenate(rings)
    Q = _grid_loops(k, m, 0, closed_u=False)  # i along path, j along profile  -> need (i*m + j)
    # build quads explicitly: ring i, profile j
    jj = np.arange(m) if closed else np.arange(m - 1)
    quads = []
    for i in range(k - 1):
        a = i * m + jj; b = i * m + (jj + 1) % m; c = (i + 1) * m + (jj + 1) % m; d_ = (i + 1) * m + jj
        quads.append(np.stack([a, b, c, d_], 1))
    Q = np.concatenate(quads)
    loops = list(Q.ravel()); sizes = [4] * len(Q)
    uv = None
    if uv_mode == 'sweep':
        plen = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(prof, -1, 0) - prof, axis=1))])
        vlen = np.concatenate([[0], np.cumsum(L)]) + (P[0][2] if v_offset is None else v_offset)
        uvl = []
        for i in range(k - 1):
            for j in jj:
                uvl += [(plen[j], vlen[i]), (plen[j + 1], vlen[i]), (plen[j + 1], vlen[i + 1]), (plen[j], vlen[i + 1])]
        uv = uvl
    if cap0 or cap1:
        if uv is not None: uv = list(uv)
        if cap0:
            loops += list(range(m - 1, -1, -1)); sizes.append(m)
            if uv is not None: uv += [tuple(prof[j]) for j in range(m - 1, -1, -1)]
        if cap1:
            base = (k - 1) * m
            loops += [base + j for j in range(m)]; sizes.append(m)
            if uv is not None: uv += [tuple(prof[j]) for j in range(m)]
    p = Part(V, loops, sizes, uv)
    # orientation check: quads (i,j),(i,j+1),(i+1,j+1),(i+1,j) are outward for CCW profiles
    return p.xf(M) if M is not None else p


def tube(path, r, n=12, fillet=0.0, fseg=6, max_len=0.5, cap0=False, cap1=False, M=None, ref=(0, 1, 0), v_offset=None):
    P = np.asarray(path, float)
    if fillet > 0: P = fillet_path(P, fillet, fseg)
    if max_len: P = subdivide_path(P, max_len)
    return sweep(circle(r, n), P, ref=ref, cap0=cap0, cap1=cap1, M=M, v_offset=v_offset)


def catmull(points, samples=8):
    P = np.asarray(points, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for s in range(samples):
            t = s / samples
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def catenary(a, b, sag, n=10):
    a = np.asarray(a, float); b = np.asarray(b, float)
    t = np.linspace(0, 1, n + 1)
    P = a[None] + (b - a)[None] * t[:, None]
    P[:, 1] -= sag * 4 * t * (1 - t)
    return P


def quad(p0, p1, p2, p3):
    return Part(np.array([p0, p1, p2, p3], float), [0, 1, 2, 3], [4])


def slab(poly, y0, y1, r=0.0, arc=2):
    """Vertical extrusion of a CCW (seen from +y, in x/z... using (x, -z) CCW) polygon between y0 and y1."""
    prof = poly_profile(poly, r, arc) if r > 0 else np.asarray(poly, float)
    # sweep along +y: frame for path along +y with ref +z ... simpler to construct directly
    n = len(prof)
    bot = np.stack([prof[:, 0], np.full(n, y0), prof[:, 1]], 1)
    top = np.stack([prof[:, 0], np.full(n, y1), prof[:, 1]], 1)
    V = np.concatenate([bot, top])
    loops, sizes = [], []
    # orientation: polygon given CCW in (x, z) seen from -y? decide by signed area
    area = 0.5 * np.sum(prof[:, 0] * np.roll(prof[:, 1], -1) - np.roll(prof[:, 0], -1) * prof[:, 1])
    order = list(range(n)) if area < 0 else list(range(n - 1, -1, -1))
    # with x right and z forward, seen from +y (top) a CCW polygon has negative area in (x,z)
    for a_, b_ in zip(order, order[1:] + order[:1]):
        loops += [a_, b_, n + b_, n + a_]; sizes.append(4)
    loops += [n + i for i in order]; sizes.append(n)
    loops += [i for i in reversed(order)]; sizes.append(n)
    return Part(V, loops, sizes)


# ============================================================================================ small hardware
_PROTO = {}

def proto(name):
    if name in _PROTO: return _PROTO[name]
    if name == 'hex':      # M16-ish hex bolt head + washer, axis +Y, sits on y=0
        p = merge_parts([lathe([(0.021, 0.0), (0.021, 0.003), (0.0, 0.003)], 12),
                         lathe([(0.0145, 0.003), (0.0145, 0.0095), (0.0115, 0.0125), (0.0, 0.0125)], 6, phase=math.pi / 6)])
    elif name == 'hex_s':  # small hex head, no washer (30 tris)
        p = lathe([(0.0095, 0.0), (0.0095, 0.0062), (0.0068, 0.0086), (0.0, 0.0086)], 6, phase=math.pi / 6)
    elif name == 'hex_l':  # big structural bolt with protruding thread stub
        p = merge_parts([lathe([(0.034, 0.0), (0.034, 0.005), (0.0, 0.005)], 14),
                         lathe([(0.024, 0.005), (0.024, 0.017), (0.019, 0.021), (0.0, 0.021)], 6, phase=math.pi / 6),
                         lathe([(0.011, 0.021), (0.011, 0.034), (0.008, 0.037), (0.0, 0.037)], 8)])
    elif name == 'rivet':  # domed rivet head
        p = lathe([(0.0125, 0.0), (0.0112, 0.0042), (0.0068, 0.0078), (0.0, 0.0088)], 7)
    elif name == 'rivet_s':
        p = lathe([(0.008, 0.0), (0.0068, 0.0034), (0.0, 0.0052)], 6)
    elif name == 'screw':  # countersunk-ish flat screw with slot impression
        p = lathe([(0.009, 0.0), (0.0085, 0.0015), (0.0, 0.002)], 8)
    else:
        raise KeyError(name)
    _PROTO[name] = p
    return p


# ============================================================================================ Kit
class Kit:
    def __init__(self, name, seed=1):
        self.name = name
        self.parts = {}
        self.col = []
        self.stack = [np.eye(4)]
        self.rng = random.Random(seed)
        self.nrng = np.random.default_rng(seed)
        self.subnodes = []  # (name, Kit, local matrix G)

    # ---- transform stack
    @contextmanager
    def at(self, M):
        self.stack.append(self.stack[-1] @ np.asarray(M, float))
        try: yield self
        finally: self.stack.pop()

    @property
    def M(self): return self.stack[-1]

    def add(self, part, mat, M=None):
        if part is None: return None
        X = self.M if M is None else self.M @ np.asarray(M, float)
        p = part.xf(X)
        self.parts.setdefault(mat, []).append(p)
        return p

    # ---- conveniences
    def box(self, b0, b1, mat, r=0.008, seg=2, support=0.022, cell=0.5, M=None, drop=()):
        return self.add(rbox(b0, b1, r=r, seg=seg, support=support, cell=cell, drop=drop), mat, M)

    def plane(self, p0, du, dv, nu, nv, mat):
        """Grid quad patch p0 + i/nu*du + j/nv*dv (one-sided, normal = du x dv)."""
        p0, du, dv = (np.asarray(a, float) for a in (p0, du, dv))
        I, J = np.meshgrid(np.arange(nu + 1) / nu, np.arange(nv + 1) / nv, indexing='ij')
        V = p0 + I.ravel()[:, None] * du + J.ravel()[:, None] * dv
        return self.add(Part(V, _grid_loops(nu + 1, nv + 1).ravel(), np.full(nu * nv, 4)), mat)

    def obox(self, size, mat, M, r=0.008, seg=2, support=0.022, cell=0.5):
        return self.add(rbox(size, None, r=r, seg=seg, support=support, cell=cell), mat, M)

    def tube(self, path, r, mat, n=12, fillet=0.0, fseg=6, max_len=0.5, cap0=False, cap1=False, ref=(0, 1, 0), v_offset=None):
        return self.add(tube(path, r, n, fillet, fseg, max_len, cap0, cap1, ref=ref, v_offset=v_offset), mat)

    def sweep(self, profile, path, mat, **kw):
        return self.add(sweep(profile, path, **kw), mat)

    def lathe(self, profile, mat, segs=16, M=None, **kw):
        return self.add(lathe(profile, segs, **kw), mat, M)

    def hw(self, kind, pos, normal, mat='M_DarkSteel', spin=None, scale=1.0):
        """Place a hardware prototype (bolt/rivet) at pos with axis along normal (local frame)."""
        rot = spin if spin is not None else self.rng.random() * TAU
        Mb = basis_y_to(normal, pos) @ Ry(rot) @ Sc(scale)
        return self.add(proto(kind), mat, Mb)

    def bolt_row(self, p0, p1, n, normal, kind='hex', mat='M_DarkSteel', skip=0.0, scale=1.0):
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        for i in range(n):
            if skip and self.rng.random() < skip: continue
            t = 0.5 if n == 1 else i / (n - 1)
            self.hw(kind, p0 + (p1 - p0) * t, normal, mat, scale=scale)

    def col_box(self, b0, b1):
        b0 = np.asarray(b0, float); b1 = np.asarray(b1, float)
        lo, hi = np.minimum(b0, b1), np.maximum(b0, b1)
        V = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                      [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
        F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]]
        self.col.append(Part(V, np.array(F).ravel(), [4] * 6).xf(self.M))

    def sub(self, name, kit, M=np.eye(4)):
        self.subnodes.append((name, kit, np.asarray(M, float)))

    def tris(self):
        return sum(p.ntris() for ps in self.parts.values() for p in ps)


# ============================================================================================ Blender conversion
P_G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)

def g2b_matrix(MG):
    return Matrix((P_G2B @ np.asarray(MG, float) @ P_G2B.T).tolist())


def make_mesh_object(name, mat_parts, smooth_angle=52, weighted=True, mats_order=None):
    """mat_parts: dict mat -> list[Part] (G-space). Returns Blender object (Blender space) with material slots."""
    keys = mats_order or sorted(mat_parts.keys())
    Vs, Ls, Ss, UVs, MI, off = [], [], [], [], [], 0
    for mi, mk in enumerate(keys):
        p = merge_parts(mat_parts[mk])
        if p is None: continue
        uv = p.uv if p.uv is not None else box_uv(p)
        if p.uv is not None:
            # parts without explicit uv were box-projected inside merge_parts already
            pass
        Vs.append(p.V); Ls.append(p.loops + off); Ss.append(p.sizes); UVs.append(uv); MI.append(np.full(len(p.sizes), mi))
        off += len(p.V)
    V = np.concatenate(Vs); loops = np.concatenate(Ls); sizes = np.concatenate(Ss); UV = np.concatenate(UVs); mi = np.concatenate(MI)
    VB = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(VB)); me.vertices.foreach_set('co', VB.astype(np.float32).ravel())
    me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops.astype(np.int32))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    me.polygons.add(len(sizes)); me.polygons.foreach_set('loop_start', starts)
    me.update(calc_edges=True)
    uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', UV.astype(np.float32).ravel())
    me.polygons.foreach_set('material_index', mi.astype(np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(sizes), bool))
    for mk in keys: me.materials.append(C.mat(mk))
    me.validate(clean_customdata=False)
    obj = bpy.data.objects.new(name, me)
    C.link(obj)
    me.set_sharp_from_angle(angle=math.radians(smooth_angle))
    if weighted:
        m = obj.modifiers.new('WN', 'WEIGHTED_NORMAL'); m.keep_sharp = True; m.weight = 50; m.mode = 'FACE_AREA'
        C.apply_all(obj)
    obj.data.name = name
    return obj


def make_collision(name, parts):
    p = merge_parts(parts)
    VB = np.stack([p.V[:, 0], -p.V[:, 2], p.V[:, 1]], 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(VB)); me.vertices.foreach_set('co', VB.astype(np.float32).ravel())
    me.loops.add(len(p.loops)); me.loops.foreach_set('vertex_index', p.loops.astype(np.int32))
    starts = np.concatenate([[0], np.cumsum(p.sizes)[:-1]]).astype(np.int32)
    me.polygons.add(len(p.sizes)); me.polygons.foreach_set('loop_start', starts)
    me.update(calc_edges=True)
    me.materials.append(C.mat('M_Plastic'))
    o = bpy.data.objects.new(name, me); C.link(o)
    ca = me.color_attributes.new('Mask', 'FLOAT_COLOR', 'POINT')
    col = np.tile(np.array([1.0, 0.0, 0.0, 0.5], np.float32), len(me.vertices))
    ca.data.foreach_set('color', col)
    me.color_attributes.active_color = ca
    return o


def obj_tris(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def bake_ao(obj, distance, samples):
    """Cycles AO bake to the 'Mask' color attribute; returns per-vertex AO (0..1)."""
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples
    sc.render.bake.target = 'VERTEX_COLORS'; sc.render.bake.use_selected_to_active = False
    if sc.world is None: sc.world = bpy.data.worlds.new('World')
    sc.world.light_settings.distance = distance
    ca = C._ensure_mask(obj)
    C.activate(obj)
    try:
        bpy.ops.object.bake(type='AO', target='VERTEX_COLORS')
        vals = np.zeros(len(obj.data.vertices) * 4, np.float32); ca.data.foreach_get('color', vals)
        return vals.reshape(-1, 4)[:, 0].astype(float)
    except Exception as ex:
        print('AO bake failed', obj.name, ex); return np.ones(len(obj.data.vertices))


def mesh_topology(me):
    nV, nE, nF = len(me.vertices), len(me.edges), len(me.polygons)
    co = np.zeros(nV * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    ev = np.zeros(nE * 2, np.int64); me.edges.foreach_get('vertices', ev); ev = ev.reshape(-1, 2)
    fn = np.zeros(nF * 3); me.polygons.foreach_get('normal', fn); fn = fn.reshape(-1, 3)
    fa = np.zeros(nF); me.polygons.foreach_get('area', fa)
    fc = np.zeros(nF * 3); me.polygons.foreach_get('center', fc); fc = fc.reshape(-1, 3)
    le = np.zeros(len(me.loops), np.int64); me.loops.foreach_get('edge_index', le)
    lt = np.zeros(nF, np.int64); me.polygons.foreach_get('loop_total', lt)
    lf = np.repeat(np.arange(nF), lt)
    return co, ev, fn, fa, fc, le, lf


def edge_cavity_masks(me, g_lo=25.0, g_hi=100.0, c_lo=12.0, c_hi=70.0):
    """Scale-aware convex (G) / concave (B) masks: per-edge curvature = dihedral angle / mean adjacent face width."""
    co, ev, fn, fa, fc, le, lf = mesh_topology(me)
    nV, nE = len(co), len(ev)
    order = np.argsort(le, kind='stable'); le_s = le[order]; lf_s = lf[order]
    cnt = np.bincount(le, minlength=nE); first = np.searchsorted(le_s, np.arange(nE))
    E = np.nonzero(cnt == 2)[0]
    f1 = lf_s[first[E]]; f2 = lf_s[first[E] + 1]
    n1, n2 = fn[f1], fn[f2]
    theta = np.arccos(np.clip((n1 * n2).sum(1), -1, 1))
    L = np.linalg.norm(co[ev[E, 0]] - co[ev[E, 1]], axis=1) + 1e-9
    w = np.maximum((fa[f1] + fa[f2]) / (2 * L), 1e-5)
    kap = theta / w
    convex = ((fc[f2] - fc[f1]) * n1).sum(1) < -1e-7
    ge = _smoothstep(kap, g_lo, g_hi) * convex * _smoothstep(theta, 0.12, 0.35)
    ce = _smoothstep(kap, c_lo, c_hi) * (~convex) * _smoothstep(theta, 0.12, 0.35)
    G = np.zeros(nV); B = np.zeros(nV)
    for k in (0, 1):
        np.maximum.at(G, ev[E, k], ge); np.maximum.at(B, ev[E, k], ce)
    # boundary edges (open sweeps/ends) count as mildly exposed
    Eb = np.nonzero(cnt == 1)[0]
    return G, B, ev


def smooth_vertex(vals, ev, iters=1, keep=0.5):
    v = vals.copy()
    for _ in range(iters):
        acc = np.zeros_like(v); cnt = np.zeros_like(v)
        np.add.at(acc, ev[:, 0], v[ev[:, 1]]); np.add.at(acc, ev[:, 1], v[ev[:, 0]])
        np.add.at(cnt, ev[:, 0], 1); np.add.at(cnt, ev[:, 1], 1)
        m = cnt > 0
        v[m] = keep * v[m] + (1 - keep) * acc[m] / cnt[m]
    return v


def compute_masks(objs, ao_far=0.7, ao_near=0.12, samples=40):
    """Write 'Mask' RGBA: R = AO (far), G = convex edge, B = cavity (near AO + concave edges), A = per-part random."""
    for o in objs:
        if not o.data.materials: C.assign(o, 'M_PaintedSteel')
    res = {}
    for o in objs:
        r = bake_ao(o, ao_far, samples)
        rn = bake_ao(o, ao_near, max(16, samples // 2))
        res[o.name] = (r, rn)
    for o in objs:
        me = o.data
        r, rn = res[o.name]
        G, Bc, ev = edge_cavity_masks(me)
        r = smooth_vertex(r, ev, 1, 0.6)
        cav_ao = np.clip((0.93 - smooth_vertex(rn, ev, 1, 0.6)) / 0.5, 0, 1)
        Bm = np.maximum(Bc * 0.8, cav_ao)
        A = C._part_random(o)
        col = np.stack([r, G, Bm, A], 1).astype(np.float32)
        ca = C._ensure_mask(o)
        ca.data.foreach_set('color', col.ravel())


def build_kit_objects(kit, occluders=(), ao_distance=0.6, ao_samples=40, bake=True, extra_occluder_objs=()):
    """Create piece object (+ __col child + sub nodes), bake Mask with neighbour occluders. Returns root object."""
    t0 = time.time()
    root = make_mesh_object(kit.name, kit.parts)
    subs = []
    for sname, skit, SM in kit.subnodes:
        so = make_mesh_object(sname, skit.parts)
        subs.append((so, SM, skit))
    if bake:
        occ = []
        for MG in occluders:
            oc = root.copy(); oc.data = root.data.copy(); C.link(oc)
            oc.matrix_world = g2b_matrix(MG); occ.append(oc)
        occ += list(extra_occluder_objs)
        # sub nodes are occluders for the root and vice versa: place them at their local transform
        for so, SM, _ in subs: so.matrix_world = g2b_matrix(SM)
        compute_masks([root] + [s for s, _, _ in subs], ao_far=ao_distance, samples=ao_samples)
        for oc in occ:
            if oc.name in bpy.data.objects and oc not in extra_occluder_objs:
                me = oc.data; bpy.data.objects.remove(oc);
                if me.users == 0: bpy.data.meshes.remove(me)
    for so, SM, _ in subs:
        so.parent = root; so.matrix_parent_inverse = Matrix.Identity(4); so.matrix_basis = g2b_matrix(SM)
    if kit.col:
        co = make_collision(kit.name + '__col', kit.col)
        co.parent = root
    print(f'[kit] {kit.name}: {obj_tris(root)} tris (+subs {sum(obj_tris(s) for s, _, _ in subs)}) in {time.time() - t0:.1f}s')
    return root


# ============================================================================================ cache / export
def cache_path(group, name):
    d = os.path.join(CACHE, group); os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + '.blend')


def save_piece(group, root):
    objs = {root} | set(root.children_recursive)
    path = cache_path(group, root.name)
    bpy.data.libraries.write(path, objs, fake_user=False, compress=False)
    return path


def load_pieces(group, names):
    roots = []
    for nm in names:
        path = cache_path(group, nm)
        if not os.path.exists(path): print('[cache] missing', path); continue
        with bpy.data.libraries.load(path) as (df, dt):
            dt.objects = list(df.objects)
        for o in dt.objects:
            if o is None: continue
            C.link(o)
            if o.parent is None: roots.append(o)
    return roots


def clean_materials(objs):
    """Remap 'M_X.001' style duplicates (from merged caches) back to the exact names."""
    import re
    for o in objs:
        if o.type != 'MESH': continue
        for i, m in enumerate(o.data.materials):
            if m is None: continue
            base = re.sub(r'\.\d+$', '', m.name)
            if base != m.name:
                tgt = bpy.data.materials.get(base)
                if tgt is None: m.name = base; continue
                o.data.materials[i] = tgt


def export_group(group, names, out_name, meta=None):
    C.reset_scene()
    roots = load_pieces(group, names)
    order = {n: i for i, n in enumerate(names)}
    roots.sort(key=lambda o: order.get(o.name, 999))
    objs = []
    for r in roots: objs += [r] + list(r.children_recursive)
    clean_materials(objs)
    for o in objs:
        if meta and o.name in meta:
            for k, v in meta[o.name].items(): o[k] = v
    path = os.path.join(MODELS, out_name)
    C.export_glb(path, objs)
    rep = []
    for r in roots:
        rep.append((r.name, obj_tris(r), {c.name: obj_tris(c) for c in r.children_recursive}))
    return path, rep


def piece_report(root):
    import mathutils
    pts = [root.matrix_world @ Vector(c) for c in root.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    # to G: x, y=Bz, z=-By
    return (mn.x, mn.z, -mx.y), (mx.x, mx.z, -mn.y)
