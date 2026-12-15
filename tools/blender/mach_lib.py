"""mach_lib — hard-surface toolkit for THRENODY machinery & props (owned by the machinery agent).

Builds parts as lightweight mesh data (MD) -> Blender objects with bevel modifiers, merges all parts of a glTF
node into one mesh whose origin is the node pivot, wires the node hierarchy, then UVs (1 UV = 1 m), Mask bake
(common.bake_mask) and GLB export (common.export_glb).

Coordinates: everything here is Blender space (Z up, -Y = forward = three.js +Z). Pitch about X is identical in
both spaces, Blender yaw about Z == three.js yaw about Y.

Usage pattern (see build_mach_*.py):
    import mach_lib as L
    L.begin()
    base = L.Node('arm_base')
    base.box((2, 2, 0.5), loc=(0, 0, 0.25), mat='M_DarkSteel', bev=0.03)
    ...
    objs = L.finalize()                  # merge parts -> node objects (hierarchy, pivots)
    L.uv_and_mask(objs, ao_distance=1.2) # UV0 meters + Mask vertex colours
    L.export(path, objs)
"""
import os, sys, math, random

# common._part_random uses hash() -> make it deterministic across runs (fixed seeds requirement)
if os.environ.get('PYTHONHASHSEED') != '0' and sys.argv and sys.argv[0].endswith('.py'):
    os.environ['PYTHONHASHSEED'] = '0'
    os.execv(sys.executable, [sys.executable] + sys.argv)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
from mathutils import Vector, Matrix, Euler, Quaternion
import numpy as np
import common as C
from common import mat, MODELS, PREVIEWS, ROOT

V = Vector
TAU = math.tau
PI = math.pi


# ============================================================================================ math helpers
def rad(d): return math.radians(d)


def T(x=0.0, y=0.0, z=0.0):
    if isinstance(x, (tuple, list, Vector)): return Matrix.Translation(V(x))
    return Matrix.Translation(V((x, y, z)))


def R(angle_deg, axis='X'):
    return Matrix.Rotation(rad(angle_deg), 4, axis)


def S(sx, sy=None, sz=None):
    if sy is None: sy = sz = sx
    m = Matrix.Identity(4); m[0][0] = sx; m[1][1] = sy; m[2][2] = sz
    return m


def frame(origin, z_axis, x_hint=(1, 0, 0)):
    """4x4 matrix with local Z along z_axis (and local X as close as possible to x_hint)."""
    z = V(z_axis).normalized()
    xh = V(x_hint)
    if abs(xh.normalized().dot(z)) > 0.999: xh = V((0, 1, 0)) if abs(z.y) < 0.9 else V((1, 0, 0))
    x = (xh - z * xh.dot(z)).normalized()
    y = z.cross(x)
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = x[i], y[i], z[i], origin[i]
    return m


def axis_matrix(axis):
    """Rotation taking local +Z to the given axis ('X','Y','Z','-X','-Y','-Z' or vector)."""
    if isinstance(axis, str):
        sgn = -1 if axis.startswith('-') else 1
        a = axis[-1]
        vec = {'X': V((1, 0, 0)), 'Y': V((0, 1, 0)), 'Z': V((0, 0, 1))}[a] * sgn
    else:
        vec = V(axis)
    hint = (0, 0, 1) if abs(vec.normalized().z) < 0.9 else (1, 0, 0)
    if isinstance(axis, str) and axis[-1] == 'X': hint = (0, 0, 1)
    if isinstance(axis, str) and axis[-1] == 'Y': hint = (1, 0, 0)
    return frame((0, 0, 0), vec, hint)


def PM(o, u, v):
    """Plate matrix: plate-local x -> u, y -> v, thickness (z) -> u x v, origin o."""
    u = V(u).normalized(); v = V(v).normalized(); w = u.cross(v).normalized()
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = u[i], v[i], w[i], o[i]
    return m


def lerp(a, b, t): return a + (b - a) * t


def smooth01(t): t = max(0.0, min(1.0, t)); return t * t * (3 - 2 * t)


# ============================================================================================ mesh data
class MD:
    """Minimal mesh accumulator: verts, faces, per-face material name (None -> part default)."""
    __slots__ = ('v', 'f', 'fm')

    def __init__(self):
        self.v = []; self.f = []; self.fm = []

    def vert(self, co):
        self.v.append((float(co[0]), float(co[1]), float(co[2]))); return len(self.v) - 1

    def face(self, idx, m=None):
        if len(set(idx)) < 3: return
        self.f.append(tuple(idx)); self.fm.append(m)

    def extend(self, o, M=None, m=None):
        off = len(self.v)
        if M is None: self.v.extend(o.v)
        else:
            for co in o.v: self.v.append(tuple(M @ V(co)))
        for f, fm in zip(o.f, o.fm):
            self.f.append(tuple(i + off for i in f)); self.fm.append(m if m is not None else fm)
        return self

    def xf(self, M):
        if M is None: return self
        a = np.array(self.v, dtype=np.float64).reshape(-1, 3)
        if len(a):
            mm = np.array(M)
            a = a @ mm[:3, :3].T + mm[:3, 3]
            self.v = [tuple(r) for r in a]
        # mirror matrices flip winding
        if M.to_3x3().determinant() < 0:
            self.f = [tuple(reversed(f)) for f in self.f]
        return self

    def deform(self, fn):
        self.v = [tuple(fn(V(c))) for c in self.v]; return self

    def ntris(self): return sum(len(f) - 2 for f in self.f)

    def to_bm(self):
        bm = bmesh.new()
        vs = [bm.verts.new(c) for c in self.v]
        for f in self.f:
            try: bm.faces.new([vs[i] for i in f])
            except ValueError: pass
        return bm

    @staticmethod
    def from_bm(bm):
        d = MD(); bm.verts.index_update()
        d.v = [tuple(v.co) for v in bm.verts]
        d.f = [tuple(v.index for v in f.verts) for f in bm.faces]
        d.fm = [None] * len(d.f)
        return d

    def copy(self):
        d = MD(); d.v = list(self.v); d.f = list(self.f); d.fm = list(self.fm); return d


# ------------------------------------------------------------------------------------ primitive builders
def _axis_coords(L, dens, sl):
    h = L / 2
    if sl and L > 3.0 * sl:
        inner = L - 2 * sl
        n = max(1, int(math.ceil(inner / dens - 1e-6))) if dens else 1
        return [-h] + [-h + sl + inner * k / n for k in range(n + 1)] + [h]
    n = max(1, int(math.ceil(L / dens - 1e-6))) if dens else 1
    return [-h + L * k / n for k in range(n + 1)]


def md_box(size, M=None, dens=None, deform=None, sl=None):
    """Axis-aligned box centred at origin (quads; faces subdivided to <= dens metres; support loops at sl from
    every edge so vertex masks (edge wear / AO) stay crisp)."""
    sx, sy, sz = size
    cx, cy, cz = _axis_coords(sx, dens, sl), _axis_coords(sy, dens, sl), _axis_coords(sz, dens, sl)
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    d = MD(); index = {}
    def vid(p):
        k = (round(p[0], 6), round(p[1], 6), round(p[2], 6))
        if k not in index: index[k] = d.vert(p)
        return index[k]
    def grid(fix_axis, fix_val, ua, uc, va, vc, flip):
        ids = []
        for u in uc:
            row = []
            for w in vc:
                p = [0.0, 0.0, 0.0]; p[fix_axis] = fix_val; p[ua] = u; p[va] = w
                row.append(vid(p))
            ids.append(row)
        for i in range(len(uc) - 1):
            for j in range(len(vc) - 1):
                q = [ids[i][j], ids[i + 1][j], ids[i + 1][j + 1], ids[i][j + 1]]
                d.face(q[::-1] if flip else q)
    grid(0, hx, 1, cy, 2, cz, False); grid(0, -hx, 1, cy, 2, cz, True)
    grid(1, hy, 2, cz, 0, cx, False); grid(1, -hy, 2, cz, 0, cx, True)
    grid(2, hz, 0, cx, 1, cy, False); grid(2, -hz, 0, cx, 1, cy, True)
    if deform: d.deform(deform)
    return d.xf(M)


def support_profile(prof, sl, closed=False, min_len=0.1, ang=25.0):
    """Insert support points `sl` away from sharp profile corners on segments longer than min_len
    (2D (r,z) lathe profiles or sweep profiles) so baked edge wear stays a thin band."""
    P = [V((float(p[0]), float(p[1]))) for p in prof]
    n = len(P)
    if n < 3: return prof
    cosl = math.cos(math.radians(ang))
    sharp = [False] * n
    for i in range(n):
        if not closed and (i == 0 or i == n - 1): continue
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, w = b - a, c - b
        if u.length < 1e-9 or w.length < 1e-9: continue
        if u.normalized().dot(w.normalized()) < cosl: sharp[i] = True
    out = []
    m = n if closed else n - 1
    for i in range(m):
        a, b = P[i], P[(i + 1) % n]
        out.append((a.x, a.y))
        L = (b - a).length
        if L < max(min_len, sl * 3.2): continue
        d = (b - a) / L
        if sharp[i] and a.x > 1e-6: out.append(tuple(a + d * sl))
        if sharp[(i + 1) % n] and b.x > 1e-6: out.append(tuple(b - d * sl))
    if not closed: out.append((P[-1].x, P[-1].y))
    return out


def md_lathe(prof, segs=32, M=None, closed=False, phase=0.0, arc=None, cap_start=False, cap_end=False):
    """Revolve (r, z) profile about local Z. CCW profile in (r,z) => outward normals.
    Points with r==0 become poles. closed=True connects last->first (rings, tubes).
    arc=(a0, a1) in radians for partial revolution (open)."""
    d = MD()
    full = arc is None
    if full:
        angs = [phase + TAU * k / segs for k in range(segs)]
    else:
        angs = [arc[0] + (arc[1] - arc[0]) * k / segs for k in range(segs + 1)]
    rings = []
    for (r, z) in prof:
        if r <= 1e-7: rings.append([d.vert((0, 0, z))])
        else: rings.append([d.vert((r * math.cos(a), r * math.sin(a), z)) for a in angs])
    n = len(rings)
    pairs = [(i, i + 1) for i in range(n - 1)]
    if closed: pairs.append((n - 1, 0))
    nseg = len(angs) if full else len(angs) - 1
    for (i, j) in pairs:
        A, B = rings[i], rings[j]
        if len(A) == 1 and len(B) == 1: continue
        for k in range(nseg):
            k1 = (k + 1) % len(angs)
            if len(A) == 1: d.face([A[0], B[k1], B[k]])
            elif len(B) == 1: d.face([A[k], A[k1], B[0]])
            else: d.face([A[k], A[k1], B[k1], B[k]])
    if not full:
        # cap the radial cut planes is not needed for our uses (arcs are used for open bands)
        pass
    if cap_start and len(rings[0]) > 1: d.face(list(reversed(rings[0])))
    if cap_end and len(rings[-1]) > 1: d.face(list(rings[-1]))
    return d.xf(M)


def md_cyl(r, h, M=None, segs=32, r2=None, chamfer=0.0, center=True, caps=True, cap_ring=None, sl=None):
    """Cylinder along local Z (optionally cone r->r2, chamfered rims). center: z in [-h/2,h/2] else [0,h].
    sl: support ring distance near rims (keeps edge-wear masks crisp)."""
    r2 = r if r2 is None else r2
    z0, z1 = (-h / 2, h / 2) if center else (0.0, h)
    c = chamfer
    sl = sl if (sl and h > 3 * sl + 2 * c and min(r, r2) > 2 * sl + c) else None
    prof = []
    if caps:
        prof.append((0, z0))
        if cap_ring: prof.append((r * cap_ring, z0))
        if sl: prof.append((r - c - sl, z0))
    if c > 0: prof += [(r - c, z0), (r, z0 + c)]
    else: prof += [(r, z0)]
    if sl: prof += [(lerp(r, r2, (c + sl) / h), z0 + c + sl), (lerp(r, r2, 1 - (c + sl) / h), z1 - c - sl)]
    if c > 0: prof += [(r2, z1 - c), (r2 - c, z1)]
    else: prof += [(r2, z1)]
    if caps:
        if sl: prof.append((r2 - c - sl, z1))
        if cap_ring: prof.append((r2 * cap_ring, z1))
        prof.append((0, z1))
    return md_lathe(prof, segs, M)


def md_tube(r_out, r_in, h, M=None, segs=32, center=True, chamfer=0.0):
    z0, z1 = (-h / 2, h / 2) if center else (0.0, h)
    c = chamfer
    if c > 0:
        prof = [(r_in + c, z0), (r_out - c, z0), (r_out, z0 + c), (r_out, z1 - c), (r_out - c, z1),
                (r_in + c, z1), (r_in, z1 - c), (r_in, z0 + c)]
    else:
        prof = [(r_in, z0), (r_out, z0), (r_out, z1), (r_in, z1)]
    return md_lathe(prof, segs, M, closed=True)


def md_torus(R_, r, M=None, segs=24, rsegs=8):
    prof = [(R_ + r * math.cos(TAU * k / rsegs), r * math.sin(TAU * k / rsegs)) for k in range(rsegs)]
    return md_lathe(prof, segs, M, closed=True)


def _densify_bm(bm, max_len, iters=10):
    for _ in range(iters):
        long_e = [e for e in bm.edges if e.calc_length() > max_len]
        if not long_e: break
        bmesh.ops.subdivide_edges(bm, edges=long_e, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])


def poly_area(pts):
    return 0.5 * sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))


def ccw(pts):
    return list(pts) if poly_area(pts) > 0 else list(reversed(pts))


def resample_loop(pts, max_len):
    if not max_len: return list(pts)
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        k = max(1, int(math.ceil(L / max_len - 1e-6)))
        for j in range(k):
            t = j / k
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def md_plate(outline, t, M=None, holes=(), dens=None, center=False, sl=None):
    """Extruded 2D polygon (local XY, thickness along +Z from 0..t, or centred). Holes: list of loops.
    sl: support loop inset (outline) / outset (holes) so edge masks stay crisp; dens: max cap edge length."""
    O = ccw(outline); Hs = [ccw(h) for h in holes]
    if dens:
        O = resample_loop(O, dens); Hs = [resample_loop(h, dens) for h in Hs]
    bm = bmesh.new()
    loop_edges = []
    def mk_loop(pts):
        vs = [bm.verts.new((p[0], p[1], 0.0)) for p in pts]
        es = [bm.edges.new((vs[i], vs[(i + 1) % len(vs)])) for i in range(len(vs))]
        return vs, es
    fill_edges = []
    protect = set()
    for loop, grow in [(O, -1.0)] + [(h, 1.0) for h in Hs]:
        if sl:
            vs, es = mk_loop(loop)
            vi, ei = mk_loop(offset_poly(loop, grow * sl))
            n = len(vs)
            for k in range(n):
                k1 = (k + 1) % n
                try: bm.faces.new((vs[k], vs[k1], vi[k1], vi[k]))
                except ValueError: pass
            fill_edges += ei; protect.update(ei)
        else:
            vs, es = mk_loop(loop)
            fill_edges += es; protect.update(es)
    res = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=fill_edges, normal=V((0, 0, 1)))
    if dens:
        for _ in range(10):
            long_e = [e for e in bm.edges if e not in protect and e.calc_length() > dens * 1.05 and len(e.link_faces) == 2
                      and all(len(f.verts) == 3 for f in e.link_faces)]
            if not long_e: break
            bmesh.ops.subdivide_edges(bm, edges=long_e, cuts=1, use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    for f in bm.faces:
        f.normal_update()
        if f.normal.z < 0: f.normal_flip()
    bm.verts.index_update(); bm.edges.index_update()
    nv = len(bm.verts)
    z0, z1 = (-t / 2, t / 2) if center else (0.0, t)
    d = MD()
    for v in bm.verts: d.vert((v.co.x, v.co.y, z0))
    for v in bm.verts: d.vert((v.co.x, v.co.y, z1))
    for f in bm.faces:
        ids = [v.index for v in f.verts]
        d.face(ids[::-1])                     # bottom (faces -Z)
        d.face([i + nv for i in ids])         # top
    for e in bm.edges:
        if len(e.link_faces) == 1:
            f = e.link_faces[0]
            a, b = e.verts[0].index, e.verts[1].index
            fv = [v.index for v in f.verts]
            ia = fv.index(a)
            if fv[(ia + 1) % len(fv)] != b: a, b = b, a
            d.face([b, a, a + nv, b + nv])
    bm.free()
    return d.xf(M)


def md_sweep(path, profile, M=None, closed_path=False, caps=True, up=None, scale=None, twist=0.0):
    """Sweep 2D profile (x,y) (CCW => outward normals) along 3D polyline with parallel-transport frames.
    scale: optional list/callable of per-point profile scale."""
    P = [V(p) for p in path]
    n = len(P)
    tans = []
    for i in range(n):
        if closed_path:
            t = (P[(i + 1) % n] - P[i - 1])
        else:
            t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)])
        tans.append(t.normalized())
    upv = V(up) if up else (V((0, 0, 1)) if abs(tans[0].z) < 0.9 else V((1, 0, 0)))
    nrm = (upv - tans[0] * upv.dot(tans[0])).normalized()
    frames = []
    for i in range(n):
        if i > 0:
            # parallel transport
            a, b = tans[i - 1], tans[i]
            ax = a.cross(b)
            if ax.length > 1e-8:
                ang = a.angle(b)
                nrm = (Matrix.Rotation(ang, 3, ax.normalized()) @ nrm)
            nrm = (nrm - b * nrm.dot(b)).normalized()
        bin_ = tans[i].cross(nrm)
        frames.append((nrm.copy(), bin_.normalized()))
    d = MD()
    rings = []
    for i in range(n):
        nn, bb = frames[i]
        sc = scale(i / max(1, n - 1)) if callable(scale) else (scale[i] if scale else 1.0)
        tw = twist * i / max(1, n - 1)
        ct, st = math.cos(tw), math.sin(tw)
        ring = []
        for (x, y) in profile:
            xr, yr = (x * ct - y * st) * sc, (x * st + y * ct) * sc
            # frame (n, b, t): x along n, y along b = t x n  (so n x b = t, CCW profile => outward normals)
            ring.append(d.vert(P[i] + nn * xr + bb * yr))
        rings.append(ring)
    m = len(profile)
    segs = n if closed_path else n - 1
    for i in range(segs):
        A, B = rings[i], rings[(i + 1) % n]
        for k in range(m):
            k1 = (k + 1) % m
            d.face([A[k], A[k1], B[k1], B[k]])
    if caps and not closed_path:
        d.face(list(reversed(rings[0])))
        d.face(list(rings[-1]))
    return d.xf(M)


def spline(pts, n=8, closed=False):
    """Catmull-Rom spline through pts (n samples per segment)."""
    P = [V(p) for p in pts]
    if len(P) < 3: return [P[0].lerp(P[-1], k / (n)) for k in range(n + 1)] if len(P) == 2 else P
    out = []
    m = len(P)
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0 = P[i - 1] if (i > 0 or closed) else P[0] * 2 - P[1]
        p1 = P[i]; p2 = P[(i + 1) % m]
        p3 = P[(i + 2) % m] if (i + 2 < m or closed) else P[-1] * 2 - P[-2]
        for k in range(n):
            t = k / n; t2 = t * t; t3 = t2 * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed: out.append(P[-1].copy())
    return out


def catenary(p0, p1, sag, n=16):
    """Hanging curve between p0 and p1 with mid sag (m, downward along -Z)."""
    p0, p1 = V(p0), V(p1)
    return [p0.lerp(p1, k / n) - V((0, 0, sag * 4 * (k / n) * (1 - k / n))) for k in range(n + 1)]


def circle_profile(r, segs=8, phase=0.0):
    return [(r * math.cos(phase + TAU * k / segs), r * math.sin(phase + TAU * k / segs)) for k in range(segs)]


def rect_profile(w, h, cx=0.0, cy=0.0, sl=None):
    """CCW rectangle profile; sl adds support points that distance from each corner on sides long enough
    (keeps the baked edge-wear a thin band instead of smearing across flat faces)."""
    c = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    if not sl: return c
    out = []
    for i in range(4):
        a, b = V(c[i]), V(c[(i + 1) % 4])
        out.append(tuple(a))
        L = (b - a).length
        if L > sl * 3.2:
            d = (b - a) / L
            out.append(tuple(a + d * sl)); out.append(tuple(b - d * sl))
    return out


def rounded_rect(w, h, r, segs=4, cx=0.0, cy=0.0):
    """CCW rounded rectangle outline."""
    r = min(r, w / 2 - 1e-4, h / 2 - 1e-4)
    pts = []
    for (ox, oy, a0) in [(w / 2 - r, -h / 2 + r, -PI / 2), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, PI / 2), (-w / 2 + r, -h / 2 + r, PI)]:
        for k in range(segs + 1):
            a = a0 + (PI / 2) * k / segs
            pts.append((cx + ox + r * math.cos(a), cy + oy + r * math.sin(a)))
    return pts


def circle_pts(r, segs=24, cx=0.0, cy=0.0, phase=0.0):
    return [(cx + r * math.cos(phase + TAU * k / segs), cy + r * math.sin(phase + TAU * k / segs)) for k in range(segs)]


def slot_pts(length, w, segs=6, cx=0.0, cy=0.0, ang=0.0):
    """Stadium/obround outline along local x, CCW."""
    r = w / 2; L2 = max(0.0, length / 2 - r)
    pts = []
    for k in range(segs + 1):
        a = -PI / 2 + PI * k / segs
        pts.append((L2 + r * math.cos(a), r * math.sin(a)))
    for k in range(segs + 1):
        a = PI / 2 + PI * k / segs
        pts.append((-L2 + r * math.cos(a), r * math.sin(a)))
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]


def rounded_poly(pts, r, segs=4):
    """Fillet every corner of a polygon with radius r (clamped to edge lengths)."""
    n = len(pts); out = []
    for i in range(n):
        p0, p1, p2 = V((*pts[i - 1], 0)), V((*pts[i], 0)), V((*pts[(i + 1) % n], 0))
        d1 = (p0 - p1); d2 = (p2 - p1)
        l1, l2 = d1.length, d2.length
        d1.normalize(); d2.normalize()
        ang = d1.angle(d2)
        if ang < 1e-3 or ang > PI - 1e-3: out.append(pts[i]); continue
        t = min(r / math.tan(ang / 2), l1 * 0.45, l2 * 0.45)
        rr = t * math.tan(ang / 2)
        a = p1 + d1 * t; b = p1 + d2 * t
        bis = (d1 + d2).normalized()
        c = p1 + bis * (rr / math.sin(ang / 2))
        va, vb = a - c, b - c
        a0 = math.atan2(va.y, va.x); a1 = math.atan2(vb.y, vb.x)
        da = a1 - a0
        while da > PI: da -= TAU
        while da < -PI: da += TAU
        for k in range(segs + 1):
            aa = a0 + da * k / segs
            out.append((c.x + rr * math.cos(aa), c.y + rr * math.sin(aa)))
    return out


def offset_poly(pts, d):
    """Offset a CCW polygon outward by d (miter)."""
    n = len(pts); out = []
    for i in range(n):
        p0, p1, p2 = V((*pts[i - 1], 0)), V((*pts[i], 0)), V((*pts[(i + 1) % n], 0))
        e1 = (p1 - p0).normalized(); e2 = (p2 - p1).normalized()
        n1 = V((e1.y, -e1.x, 0)); n2 = V((e2.y, -e2.x, 0))
        nm = (n1 + n2)
        if nm.length < 1e-6: nm = n1
        nm.normalize()
        k = d / max(0.3, nm.dot(n1))
        out.append((p1.x + nm.x * k, p1.y + nm.y * k))
    return out


# ------------------------------------------------------------------------------------ hardware
def md_bolt(size=0.03, washer=True, segs_w=8, M=None, length=0.0):
    """Hex bolt head (+washer) standing on local XY plane, axis +Z (open bottom: sits on a surface)."""
    r = size; hh = size * 0.75; tw = size * 0.16
    d = MD()
    z = 0.0
    if washer:
        d.extend(md_lathe([(r * 1.55, -0.002), (r * 1.55, tw)], segs_w, cap_end=True))
        z = tw
    d.extend(md_lathe([(r, z - 0.002), (r, z + hh * 0.78), (r * 0.82, z + hh)], 6, phase=PI / 6, cap_end=True))
    if length > 0:  # protruding threaded stub (for nuts)
        d.extend(md_lathe([(r * 0.55, z + hh - 0.002), (r * 0.55, z + hh + length * 0.85), (r * 0.42, z + hh + length)], 8, cap_end=True))
    return d.xf(M)


def md_rivet(r=0.012, M=None, segs=6):
    h = r * 0.6
    return md_lathe([(r, -0.002), (r, h * 0.3), (r * 0.7, h * 0.85), (0, h)], segs, M)


def md_nut_cap(r=0.05, h=0.05, M=None):
    """Big castellated-ish nut + stud on a pin end (axis +Z)."""
    d = MD()
    d.extend(md_lathe([(r * 1.5, -0.002), (r * 1.5, h * 0.18), (r * 1.25, h * 0.2)], 12, cap_end=True))
    d.extend(md_lathe([(r * 1.15, h * 0.15), (r * 1.15, h * 0.85), (r * 0.95, h), (0, h)], 6, phase=PI / 6))
    d.extend(md_lathe([(r * 0.6, h * 0.95), (r * 0.6, h * 1.35), (r * 0.45, h * 1.45), (0, h * 1.45)], 10))
    return d.xf(M)


def bolt_circle_mats(center, normal, radius, count, phase=0.0, x_hint=(1, 0, 0)):
    F = frame(center, normal, x_hint)
    out = []
    for k in range(count):
        a = phase + TAU * k / count
        out.append(F @ T(radius * math.cos(a), radius * math.sin(a), 0))
    return out


def line_mats(p0, p1, normal, count, x_hint=(1, 0, 0), ends=True):
    p0, p1 = V(p0), V(p1)
    out = []
    for k in range(count):
        t = k / (count - 1) if count > 1 else 0.5
        if not ends: t = (k + 0.5) / count
        out.append(frame(p0.lerp(p1, t), normal, x_hint))
    return out


# ============================================================================================ objects & nodes
_COUNTER = [0]
PROFILE = os.environ.get('MACH_PROFILE') == '1'
PROF_HW = {}


def _caller():
    import inspect
    for fr in inspect.stack()[2:8]:
        if os.path.basename(fr.filename).startswith('build_mach'):
            return f'{os.path.basename(fr.filename)}:{fr.lineno}'
    return 'lib'


def obj_from_md(name, d, material, mats_extra=None):
    me = bpy.data.meshes.new(name)
    if not d.v:
        d = md_box((0.001, 0.001, 0.001))
    verts = np.array(d.v, dtype=np.float32).reshape(-1, 3)
    me.vertices.add(len(verts))
    me.vertices.foreach_set('co', verts.ravel())
    lens = np.array([len(f) for f in d.f], dtype=np.int32)
    me.loops.add(int(lens.sum()))
    me.polygons.add(len(d.f))
    loops = np.array([i for f in d.f for i in f], dtype=np.int32)
    me.loops.foreach_set('vertex_index', loops)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int32)
    me.polygons.foreach_set('loop_start', starts)
    # material slots
    names = [material]
    for fm in d.fm:
        if fm and fm not in names: names.append(fm)
    for nm in names: me.materials.append(mat(nm))
    idx = np.array([names.index(fm) if fm else 0 for fm in d.fm], dtype=np.int32)
    me.polygons.foreach_set('material_index', idx)
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


class Node:
    """A glTF node under construction. Parts are modelled in node-local space (origin = pivot)."""
    registry = []

    def __init__(self, name, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), extras=None):
        self.name = name; self.parent = parent
        self.loc = V(loc); self.rot = Euler(rot, 'XYZ') if not isinstance(rot, Euler) else rot
        self.parts = []; self.hw = {}  # hardware MD per material (no bevel)
        self.extras = dict(extras or {})
        self.obj = None
        self.children = []
        if parent: parent.children.append(self)
        Node.registry.append(self)

    # ---- transforms
    def local_matrix(self):
        return Matrix.Translation(self.loc) @ self.rot.to_matrix().to_4x4()

    def world_matrix(self):
        return (self.parent.world_matrix() if self.parent else Matrix.Identity(4)) @ self.local_matrix()

    def to_local(self, p_world):
        return self.world_matrix().inverted() @ V(p_world)

    def to_world(self, p_local):
        return self.world_matrix() @ V(p_local)

    # ---- part creation
    def add(self, d, material='M_PaintedSteel', bev=0.0, seg=2, angle=30, smooth=35, profile=0.6, harden=True, M=None):
        if M is not None: d = d.copy().xf(M)
        _COUNTER[0] += 1
        ob = obj_from_md(f'_p{_COUNTER[0]}_{self.name}', d, material)
        if PROFILE: ob['_src'] = _caller()
        me = ob.data
        me.shade_smooth()
        if bev > 0:
            m = ob.modifiers.new('Bevel', 'BEVEL')
            m.width = bev; m.segments = seg; m.limit_method = 'ANGLE'; m.angle_limit = rad(angle)
            m.profile = profile; m.use_clamp_overlap = True; m.harden_normals = harden
            m.miter_outer = 'MITER_ARC'
            me.set_sharp_from_angle(angle=rad(max(smooth, angle + 1)))
        else:
            me.set_sharp_from_angle(angle=rad(smooth))
        self.parts.append(ob)
        return ob

    def hardware(self, d, material='M_BareSteel', M=None):
        """Small un-bevelled hardware (bolts, rivets, nuts) merged per material."""
        if PROFILE:
            k = ('hw', _caller()); PROF_HW[k] = PROF_HW.get(k, 0) + d.ntris()
        h = self.hw.setdefault(material, MD())
        h.extend(d, M)
        return h

    # convenience wrappers ------------------------------------------------------------------
    def box(self, size, loc=(0, 0, 0), rot=None, mat='M_PaintedSteel', bev=0.02, seg=2, dens=None, deform=None, M=None, sl='auto', **kw):
        if min(size) < 0.045 and max(size) < 0.4: bev = 0.0          # tiny parts: no bevel
        if bev and bev < 0.012: seg = 1
        if sl == 'auto': sl = (bev * 1.8 + 0.006) if bev > 0 else None
        d = md_box(size, None, dens, deform, sl)
        Mx = M if M is not None else (T(loc) @ (rot if isinstance(rot, Matrix) else (Euler([rad(a) for a in rot]).to_matrix().to_4x4() if rot else Matrix.Identity(4))))
        return self.add(d.xf(Mx), mat, bev, seg, **kw)

    def cyl(self, r, h, loc=(0, 0, 0), axis='Z', mat='M_PaintedSteel', bev=0.0, seg=2, segs=32, r2=None, chamfer=0.0, M=None, cap_ring=None, sl='auto', **kw):
        if sl == 'auto': sl = (max(bev, chamfer * 0.5) * 1.8 + 0.006) if (bev > 0 or chamfer > 0) else None
        d = md_cyl(r, h, None, segs, r2, chamfer, cap_ring=cap_ring, sl=sl)
        Mx = M if M is not None else T(loc) @ axis_matrix(axis)
        return self.add(d.xf(Mx), mat, bev, seg, **kw)

    def tube(self, ro, ri, h, loc=(0, 0, 0), axis='Z', mat='M_PaintedSteel', bev=0.0, seg=2, segs=32, chamfer=0.0, M=None, **kw):
        d = md_tube(ro, ri, h, None, segs, True, chamfer)
        Mx = M if M is not None else T(loc) @ axis_matrix(axis)
        return self.add(d.xf(Mx), mat, bev, seg, **kw)

    def lathe(self, prof, M=None, mat='M_PaintedSteel', segs=32, bev=0.0, closed=False, sl='auto', **kw):
        if sl == 'auto': sl = max(bev * 1.8 + 0.006, 0.012)
        if sl: prof = support_profile(prof, sl, closed)
        d = md_lathe(prof, segs, None, closed=closed)
        return self.add(d.xf(M), mat, bev, **kw)

    def plate(self, outline, t, M=None, holes=(), mat='M_PaintedSteel', bev=0.01, seg=2, dens=None, center=False, sl='auto', **kw):
        if sl == 'auto': sl = (bev * 1.8 + 0.006) if bev > 0 else None
        d = md_plate(outline, t, None, holes, dens, center, sl)
        return self.add(d.xf(M), mat, bev, seg, **kw)

    def sweep(self, path, profile, M=None, mat='M_Rubber', bev=0.0, closed_path=False, caps=True, up=None, scale=None, **kw):
        d = md_sweep(path, profile, None, closed_path, caps, up, scale)
        return self.add(d.xf(M), mat, bev, **kw)

    def bolts(self, mats, size=0.03, mat='M_BareSteel', washer=True, length=0.0):
        b = md_bolt(size, washer, length=length)
        for M in mats: self.hardware(b, mat, M)

    def rivets(self, mats, r=0.012, mat='M_BareSteel'):
        b = md_rivet(r)
        for M in mats: self.hardware(b, mat, M)


# ============================================================================================ finalize
def begin():
    Node.registry = []
    _COUNTER[0] = 0
    C.reset_scene()
    sc = bpy.context.scene
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 3


def _join(objs, name):
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if any(o.modifiers for o in objs):
        bpy.ops.object.convert(target='MESH')
    if len(objs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name; ob.data.name = name
    return ob


def _profile(nodes):
    acc = dict(PROF_HW)
    dg = bpy.context.evaluated_depsgraph_get()
    for n in nodes:
        for ob in n.parts:
            ev = ob.evaluated_get(dg)
            t = sum(len(p.vertices) - 2 for p in ev.data.polygons)
            k = ('part', ob.get('_src', '?')); acc[k] = acc.get(k, 0) + t
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1])[:45]:
        print(f'   {v:7d}  {k[0]:4s} {k[1]}')


def finalize(nodes=None):
    """Merge parts per node, create node objects with pivots & parenting. Returns list of node objects."""
    nodes = nodes or Node.registry
    if PROFILE: _profile(nodes)
    out = []
    for n in nodes:
        objs = list(n.parts)
        for m_name, h in n.hw.items():
            if h.v:
                ob = obj_from_md(f'_hw_{n.name}_{m_name}', h, m_name)
                ob.data.shade_smooth(); ob.data.set_sharp_from_angle(angle=rad(40))
                objs.append(ob)
        if objs:
            ob = _join(objs, n.name)
            # deterministic material order: keep as joined
        else:
            ob = bpy.data.objects.new(n.name, None)
            ob.empty_display_type = 'PLAIN_AXES'; ob.empty_display_size = 0.3
            bpy.context.scene.collection.objects.link(ob)
        ob.name = n.name
        for k, v in n.extras.items(): ob[k] = v
        n.obj = ob
        out.append(ob)
    for n in nodes:
        ob = n.obj
        if n.parent is not None:
            ob.parent = n.parent.obj
            ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.location = n.loc
        ob.rotation_mode = 'XYZ'
        ob.rotation_euler = n.rot
    bpy.context.view_layer.update()
    return out


def mesh_objs(objs): return [o for o in objs if o.type == 'MESH']


def tri_count(ob):
    if ob.type != 'MESH': return 0
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def edge_cavity(ob, blur=1, edge_scale=1.0, cavity_scale=1.0, k0=9.0, k1=36.0):
    """Per-vertex convexity/concavity from discrete curvature in 1/m:
    k_ij = (n_i - n_j).(p_i - p_j) / |p_i - p_j|^2  (= 1/R on a sphere of radius R), averaged per vertex.
    Mapped with smoothstep(k0, k1): broad curved surfaces (pipes/barrels, R > ~11 cm) stay clean,
    bevels and hard edges (R < ~3 cm) read as worn; independent of tessellation density."""
    me = ob.data
    n = len(me.vertices)
    co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    nr = np.zeros(n * 3); me.vertex_normals.foreach_get('vector', nr); nr = nr.reshape(-1, 3)
    E = np.zeros(len(me.edges) * 2, np.int64); me.edges.foreach_get('vertices', E); E = E.reshape(-1, 2)
    d = co[E[:, 0]] - co[E[:, 1]]; L2 = (d * d).sum(1); ok = L2 > 1e-12
    E = E[ok]; d = d[ok]; L2 = L2[ok]
    k = ((nr[E[:, 0]] - nr[E[:, 1]]) * d).sum(1) / L2
    acc = np.zeros(n); deg = np.zeros(n)
    np.add.at(acc, E[:, 0], k); np.add.at(acc, E[:, 1], k)
    np.add.at(deg, E[:, 0], 1); np.add.at(deg, E[:, 1], 1)
    curv = acc / np.maximum(deg, 1)
    for _ in range(blur):
        sm = np.zeros(n); np.add.at(sm, E[:, 0], curv[E[:, 1]]); np.add.at(sm, E[:, 1], curv[E[:, 0]])
        curv = 0.6 * curv + 0.4 * sm / np.maximum(deg, 1)

    def ss(x):
        t = np.clip((x - k0) / (k1 - k0), 0, 1)
        return t * t * (3 - 2 * t)
    return np.clip(ss(curv) * edge_scale, 0, 1), np.clip(ss(-curv) * cavity_scale, 0, 1)


PAINTED = ('PaintedSteel', 'ArmorAccent')     # coatings whose edge channel drives paint wear in the engine


def thin_member_factor(ob, d0=0.035, d1=0.11, floor=0.32):
    """Per-vertex edge-wear multiplier for painted faces of thin members.
    Curvature alone cannot tell a 22 mm handrail tube from the bevel of a big panel (both are 'all edge'),
    so painted rails, cage hoops, stencil glyphs and paint bands came out as bare metal over their whole
    length. Probe the wall thickness instead: a ray from each vertex along -normal hits the opposite face
    after ~2r on a tube or bar, but runs deep into the part on a real outside edge. Thickness < d0 keeps
    only `floor` of the edge value (patchy wear from the engine noise), > d1 keeps all of it."""
    from mathutils.bvhtree import BVHTree
    me = ob.data
    paint = [i for i, m in enumerate(me.materials) if m and any(k in m.name for k in PAINTED)]
    n = len(me.vertices)
    f = np.ones(n, np.float32)
    if not paint or not me.polygons: return f
    flag = np.zeros(n, bool)
    for p in me.polygons:
        if p.material_index in paint: flag[list(p.vertices)] = True
    if not flag.any(): return f
    bvh = BVHTree.FromPolygons([v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons], epsilon=0.0)
    vn = me.vertex_normals
    for i in np.nonzero(flag)[0]:
        no = vn[i].vector
        if no.length < 0.5: continue
        hit = bvh.ray_cast(me.vertices[i].co - no * 2e-4, -no, d1)
        d = hit[3] if hit[0] is not None else d1
        t = min(1.0, max(0.0, (d - d0) / (d1 - d0)))
        f[i] = floor + (1.0 - floor) * t * t * (3 - 2 * t)
    return f


def uv_and_mask(objs, ao_distance=1.0, ao_samples=16, skip=None, edge_scale=1.0, cavity_scale=1.0,
                isolate=True, groups=None, occluders=None):
    """UV0 world-metre box projection + Mask bake.
    isolate: bake AO of every mesh with all other meshes hidden (self-occlusion only) so that moving parts
             (piston rods inside barrels, folded joints) do not carry pose-dependent dark patches.
    groups:  optional list of object lists baked together (contact AO inside a rigid assembly).
    occluders: optional {obj_or_None: [extra occluder objects]} visible while that object's group bakes
             (e.g. a temporary floor/wall plane); key None = for every group. Occluders are removed afterwards.
    skip:    objects (collision hulls) that get a constant mask and never occlude."""
    skip = set(skip or [])
    ms = [o for o in mesh_objs(objs) if o not in skip]
    for o in mesh_objs(objs): C.uv_meters(o)
    sc = bpy.context.scene
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 3
    occluders = occluders or {}
    all_occ = set(o for v in occluders.values() for o in v)
    for o in skip: o.hide_render = True
    if not isolate:
        C.bake_mask(ms, ao_samples=ao_samples, ao_distance=ao_distance, edge_scale=edge_scale, cavity_scale=cavity_scale)
    else:
        grouped = set(o for g in (groups or []) for o in g)
        todo = [list(g) for g in (groups or [])] + [[o] for o in ms if o not in grouped]
        everything = [o for o in bpy.context.scene.objects if o.type == 'MESH']
        for g in todo:
            extra = set(occluders.get(None, []))
            for o in g: extra |= set(occluders.get(o, []))
            vis = set(g) | extra
            for o in everything: o.hide_render = o not in vis
            C.bake_mask(g, ao_samples=ao_samples, ao_distance=ao_distance, edge_scale=edge_scale, cavity_scale=cavity_scale)
        for o in everything: o.hide_render = False
    for o in ms:  # crisper edge/cavity than common's 2x blur (support loops do the rest)
        ca = o.data.color_attributes.get('Mask')
        n = len(o.data.vertices)
        col = np.zeros(n * 4, np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
        e, c = edge_cavity(o, 1, edge_scale, cavity_scale)
        col[:, 1] = e * thin_member_factor(o); col[:, 2] = c
        ca.data.foreach_set('color', col.ravel())
    for o in skip:
        o.hide_render = False
        ca = C._ensure_mask(o)
        n = len(o.data.vertices)
        ca.data.foreach_set('color', np.tile(np.array([1, 0, 0, 0.5], np.float32), n))
    for o in all_occ:
        if o.name in bpy.data.objects: bpy.data.objects.remove(o, do_unlink=True)


def temp_plane(size=6.0, loc=(0, 0, 0), normal='Z'):
    """Temporary AO occluder plane (floor / wall) - pass via uv_and_mask(occluders=...)."""
    bpy.ops.mesh.primitive_plane_add(size=size, location=loc)
    o = bpy.context.active_object
    if normal == 'Y': o.rotation_euler = (math.pi / 2, 0, 0)
    elif normal == 'X': o.rotation_euler = (0, math.pi / 2, 0)
    o.name = '_ao_occluder'
    return o


def export(path, objs, extra=None):
    """Atomic export: write _tmp_<name>.glb next to the target, then os.replace() it over the target,
    so a running game never loads a half-written file."""
    d, f = os.path.split(path)
    tmp = os.path.join(d, '_tmp_' + f)
    C.export_glb(tmp, objs, anim=False, extra=extra)
    os.replace(tmp, path)
    print('published', path)


def out_path(name, only):
    """Full builds publish to public/assets/models/<name>; partial (--only) builds go to a scratch path
    (previews/machinery/_iter/<name>) so the game always gets every finished piece."""
    if only:
        return os.path.join(PREVIEWS, 'machinery', '_iter', name)
    return os.path.join(MODELS, name)


def report(objs, title=''):
    total = 0
    lines = []
    for o in objs:
        t = tri_count(o); total += t
        par = o.parent.name if o.parent else '-'
        lines.append(f'  {o.name:32s} parent={par:24s} tris={t:7d} loc={tuple(round(x, 3) for x in o.location)}')
    print(f'== {title} total tris {total}')
    print('\n'.join(lines))
    return total


# ============================================================================================ collision
def node_bounds(node, pred=None, children=False):
    """Node-local AABB (lo, hi) of a node's own geometry (parts + hardware; optionally its non-collision
    children too), only points where pred(p) if given. Call before finalize()."""
    pts = []
    def gather(nd, M):
        for ob in nd.parts:
            pts.extend(M @ v.co for v in ob.data.vertices)
        for d in nd.hw.values():
            pts.extend(M @ V(q) for q in d.v)
        if children:
            for c in nd.children:
                if '__col' not in c.name: gather(c, M @ c.local_matrix())
    gather(node, Matrix.Identity(4))
    if pred: pts = [q for q in pts if pred(q)]
    if not pts: return None
    lo = V((min(q.x for q in pts), min(q.y for q in pts), min(q.z for q in pts)))
    hi = V((max(q.x for q in pts), max(q.y for q in pts), max(q.z for q in pts)))
    return lo, hi


def col_box(lo, hi, M=None):
    """Closed box (12 tris) spanning corners lo..hi (node-local, optionally transformed by M)."""
    lo, hi = V(lo), V(hi)
    d = md_box(tuple(hi - lo), sl=None).xf(T((lo + hi) / 2))
    return d.xf(M) if M is not None else d


def col_prism(r, z0, z1, cx=0.0, cy=0.0, segs=8, r_top=None, phase=0.0, inscribed=True):
    """Closed convex prism / frustum along Z (poles on the caps). inscribed: r is the inscribed radius (the prism
    encloses a cylinder of radius r); else r is the corner (circum) radius."""
    k = 1.0 / math.cos(PI / segs) if inscribed else 1.0
    r2 = r if r_top is None else r_top
    return md_lathe([(0, z0), (r * k, z0), (r2 * k, z1), (0, z1)], segs, phase=phase).xf(T(cx, cy, 0))


def add_col(node, shapes):
    """Collision meshes moving with `node`: one child per closed convex shape (MD in node-local coordinates),
    named <node>__col (single shape) or <node>__col_<k>; M_Plastic, extras collision=1. The engine hides them
    and builds physics from them (kinematic when the node moves)."""
    out = []
    for k, d in enumerate(shapes):
        nm = node.name + ('__col' if len(shapes) == 1 else '__col_%d' % k)
        c = Node(nm, node, (0, 0, 0), extras={'collision': 1})
        c.add(d, 'M_Plastic', bev=0.0)
        out.append(c)
    return out


def is_col(o):
    return '__col' in o.name
