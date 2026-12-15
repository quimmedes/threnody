"""THRENODY engineer — geometry helpers (numpy -> bpy meshes): lathe, tubes, beveled boxes, conforming plates, rivets.
All functions return bpy objects linked to the scene, with `obj['bone']` set when a rigid bone is given."""
import math
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix

import common as CM


def _link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def mesh(name, verts, faces, mat=None, smooth=True, bone=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    o = bpy.data.objects.new(name, me)
    _link(o)
    if mat: CM.assign(o, mat)
    if smooth:
        for p in me.polygons: p.use_smooth = True
    if bone: o['bone'] = bone
    return o


def set_bone(o, bone):
    o['bone'] = bone
    return o


def frame_matrix(origin, x=None, y=None, z=None):
    """4x4 from origin + two axes (third derived)."""
    o = Vector(origin)
    if z is not None and y is not None:
        y = Vector(y).normalized(); z = Vector(z); z = (z - y * z.dot(y)).normalized(); x = y.cross(z)
    elif z is not None and x is not None:
        z = Vector(z).normalized(); x = Vector(x); x = (x - z * x.dot(z)).normalized(); y = z.cross(x)
    elif x is not None and y is not None:
        x = Vector(x).normalized(); y = Vector(y); y = (y - x * y.dot(x)).normalized(); z = x.cross(y)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = o
    return M


def transform(o, M):
    o.data.transform(M)
    o.data.update()
    return o


# ----------------------------------------------------------------------------------------------- lathe
def lathe(name, profile, seg=24, mat=None, M=None, cap0=True, cap1=True, bone=None, smooth=True, phase=0.0):
    """Revolve profile [(r, z), ...] around local Z. Caps close r>0 ends with a center vertex."""
    prof = [(float(r), float(z)) for r, z in profile]
    verts, faces = [], []
    n = len(prof)
    for i, (r, z) in enumerate(prof):
        for j in range(seg):
            a = 2 * math.pi * j / seg + phase
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(n - 1):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            c, d = (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j
            faces.append((a, b, c, d))
    if cap0 and prof[0][0] > 1e-6:
        verts.append((0, 0, prof[0][1])); ci = len(verts) - 1
        for j in range(seg):
            faces.append((ci, (j + 1) % seg, j))
    if cap1 and prof[-1][0] > 1e-6:
        verts.append((0, 0, prof[-1][1])); ci = len(verts) - 1
        base = (n - 1) * seg
        for j in range(seg):
            faces.append((ci, base + j, base + (j + 1) % seg))
    o = mesh(name, verts, faces, mat, smooth, bone)
    if M is not None: transform(o, M)
    return o


def chamfer_cyl(r, z0, z1, ch=0.002, inner=None):
    """Profile for a closed cylinder with chamfered edges (optionally a recessed inner disc on top)."""
    p = [(r - ch, z0), (r, z0 + ch), (r, z1 - ch), (r - ch, z1)]
    if inner:
        ri, depth = inner
        p += [(ri + ch * 0.5, z1), (ri, z1 - depth)]
    return p


# ----------------------------------------------------------------------------------------------- tubes
def parallel_frames(pts, up=None):
    pts = np.asarray(pts, float)
    n = len(pts)
    T = np.gradient(pts, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    if up is None:
        up = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N = np.zeros_like(pts); Bn = np.zeros_like(pts)
    nrm = up - T[0] * (up @ T[0]); nrm /= np.linalg.norm(nrm)
    for i in range(n):
        if i > 0:
            nrm = nrm - T[i] * (nrm @ T[i])
            ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln > 1e-9 else N[i - 1]
        N[i] = nrm
        Bn[i] = np.cross(T[i], nrm)
    return T, N, Bn


def tube(name, pts, radius, sides=10, mat=None, caps=True, bone=None, ribs=None, up=None, smooth=True, scale_xy=None):
    """Sweep a circle along pts. radius: float or array per point. ribs: (pitch_m, depth) corrugation."""
    pts = np.asarray(pts, float)
    n = len(pts)
    T, N, Bn = parallel_frames(pts, up)
    r = np.full(n, radius, float) if np.isscalar(radius) else np.asarray(radius, float)
    if ribs:
        pitch, depth = ribs
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        r = r - depth * (0.5 - 0.5 * np.cos(2 * math.pi * s / pitch))
    verts, faces = [], []
    sx, sy = (1.0, 1.0) if scale_xy is None else scale_xy
    for i in range(n):
        for j in range(sides):
            a = 2 * math.pi * j / sides
            v = pts[i] + r[i] * (math.cos(a) * N[i] * sx + math.sin(a) * Bn[i] * sy)
            verts.append(v)
    for i in range(n - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    if caps:
        verts.append(pts[0]); c0 = len(verts) - 1
        for j in range(sides): faces.append((c0, (j + 1) % sides, j))
        verts.append(pts[-1]); c1 = len(verts) - 1
        base = (n - 1) * sides
        for j in range(sides): faces.append((c1, base + j, base + (j + 1) % sides))
    return mesh(name, verts, faces, mat, smooth, bone)


def bezier_pts(p0, p1, p2, p3, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = [np.asarray(p, float) for p in (p0, p1, p2, p3)]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


# ----------------------------------------------------------------------------------------------- boxes
def box(name, size, M=None, bevel=0.003, segs=2, mat=None, bone=None, subdiv=None):
    """Axis box centered at origin with real bevels (applied). subdiv: (nx,ny,nz) cuts for bendable boxes."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); _link(o)
    if bevel > 0:
        m = o.modifiers.new('Bevel', 'BEVEL'); m.width = bevel; m.segments = segs; m.limit_method = 'ANGLE'
        m.angle_limit = math.radians(30); m.profile = 0.6; m.use_clamp_overlap = True; m.harden_normals = False
        CM.apply_all(o)
    if mat: CM.assign(o, mat)
    for p in o.data.polygons: p.use_smooth = True
    if M is not None: transform(o, M)
    if bone: o['bone'] = bone
    return o


def bevel_obj(o, width=0.002, segs=2, angle=30, profile=0.6, clamp=True):
    m = o.modifiers.new('Bevel', 'BEVEL'); m.width = width; m.segments = segs; m.limit_method = 'ANGLE'
    m.angle_limit = math.radians(angle); m.profile = profile; m.use_clamp_overlap = clamp; m.harden_normals = False
    CM.apply_all(o)
    for p in o.data.polygons: p.use_smooth = True
    return o


def solidify(o, thick, offset=-1.0, rim=True, even=True):
    m = o.modifiers.new('Solid', 'SOLIDIFY'); m.thickness = thick; m.offset = offset
    m.use_rim = rim; m.use_even_offset = even; m.use_quality_normals = True
    CM.apply_all(o)
    return o


def boolean(o, cutter, op='DIFFERENCE', solver='EXACT', keep=False):
    m = o.modifiers.new('Bool', 'BOOLEAN'); m.operation = op; m.object = cutter; m.solver = solver
    CM.apply_all(o)
    if not keep:
        bpy.data.objects.remove(cutter, do_unlink=True)
    return o


# ----------------------------------------------------------------------------------------------- plates
def outline_superellipse(w, h, n=2.6, pts=48, cx=0.0, cy=0.0):
    t = np.linspace(0, 2 * math.pi, pts, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = np.sign(c) * np.abs(c) ** (2 / n) * w * 0.5 + cx
    y = np.sign(s) * np.abs(s) ** (2 / n) * h * 0.5 + cy
    return np.stack([x, y], 1)


def outline_poly(points, radius=0.01, seg=4):
    """Closed polygon with rounded corners (2D)."""
    P = np.asarray(points, float)
    n = len(P)
    out = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        d1 = (a - b); l1 = np.linalg.norm(d1); d1 /= l1
        d2 = (c - b); l2 = np.linalg.norm(d2); d2 /= l2
        r = min(radius, 0.45 * l1, 0.45 * l2)
        if r <= 1e-5:
            out.append(b); continue
        p0 = b + d1 * r; p1 = b + d2 * r
        for k in range(seg + 1):
            t = k / seg
            q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t * t * p1
            out.append(q)
    return np.array(out)


def resample_closed(P, n):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    x = np.interp(t, s, Q[:, 0]); y = np.interp(t, s, Q[:, 1])
    return np.stack([x, y], 1)


PLATE_DETAIL = 0.52   # global multiplier on plate outline resolution (budget control)


def plate(name, outline, mapper, thick=0.009, rings=(0.0, 0.42, 0.72, 0.9, 0.965, 1.0), center=None,
          profile=None, chamfer=0.0025, mat='M_ArmorPlate', bone=None, groove=None, rim_roll=0.0, smooth_iters=0,
          bevel=True, n_out=None):
    """Conforming armor plate.
    outline: (M,2) closed 2D polygon in mapper param space. mapper(uv (K,2)) -> (pos (K,3), normal (K,3)) on the base
    (inner) surface. Builds rings from center to outline; outer surface = base + n*(thick + profile(f)), last ring
    chamfered down. groove: (f, width_f, depth) panel-line groove ring. rim_roll: raised rolled border height."""
    O = np.asarray(outline, float)
    if n_out: O = resample_closed(O, max(12, int(round(n_out * PLATE_DETAIL / 2)) * 2))
    M = len(O)
    c = O.mean(0) if center is None else np.asarray(center, float)
    rings = list(rings)
    if groove:
        gf, gw, gd = groove
        rings = sorted(set([round(r, 4) for r in rings] + [round(gf - gw, 4), round(gf, 4), round(gf + gw, 4)]))
    uv = [c[None, :]]
    for f in rings[1:]:
        uv.append(c + (O - c) * f)
    UV = np.vstack(uv)
    pos, nrm = mapper(UV)
    # optional smoothing of the base surface (removes body bumps) - laplacian on ring structure
    nR = len(rings) - 1
    if smooth_iters:
        for _ in range(smooth_iters):
            P2 = pos.copy()
            for ri in range(1, nR + 1):
                s = 1 + (ri - 1) * M
                ring = pos[s:s + M]
                inner = pos[s - M:s] if ri > 1 else np.repeat(pos[0:1], M, 0)
                outer = pos[s + M:s + 2 * M] if ri < nR else ring
                nb = (np.roll(ring, 1, 0) + np.roll(ring, -1, 0) + inner + outer) * 0.25
                P2[s:s + M] = ring * 0.5 + nb * 0.5
            P2[0] = pos[1:1 + M].mean(0) * 0.5 + pos[0] * 0.5
            # keep displacement along normal only (don't slide)
            d = P2 - pos
            pos = pos + nrm * np.einsum('ij,ij->i', d, nrm)[:, None]
    fs = np.concatenate([[0.0]] + [[f] * M for f in rings[1:]])
    h = np.full(len(fs), thick)
    if profile is not None: h = h + profile(fs, UV)
    if groove:
        gf, gw, gd = groove
        h = h - gd * (np.abs(fs - gf) < 1e-4)
    if rim_roll:
        h = h + rim_roll * np.clip((fs - 0.86) / 0.1, 0, 1) * (fs < 0.999)
    # chamfer on the outermost ring
    last = fs >= 0.9999
    h = np.where(last, h - chamfer, h)
    outer = pos + nrm * h[:, None]
    # pull last outer ring slightly inward (in-plane) to create a 45deg chamfer
    if chamfer > 0:
        prev = slice(1 + (nR - 2) * M, 1 + (nR - 1) * M)
        lastsl = slice(1 + (nR - 1) * M, 1 + nR * M)
        dirin = outer[prev] - outer[lastsl]
        dl = np.linalg.norm(dirin, axis=1, keepdims=True)
        outer[lastsl] += dirin / np.maximum(dl, 1e-9) * np.minimum(chamfer, dl * 0.6)
    inner_ring = pos[1 + (nR - 1) * M:1 + nR * M]
    inner_c = pos[0]
    # inner surface: a reduced copy (center + 2 rings) to save tris
    inner_rings = [0.55, 1.0]
    in_uv = np.vstack([c[None, :]] + [c + (O - c) * f for f in inner_rings[:-1]])
    in_pos, in_n = mapper(in_uv)
    verts = list(outer) + list(in_pos) + list(inner_ring)
    nO = len(outer)
    faces = []
    for j in range(M):
        faces.append((0, 1 + j, 1 + (j + 1) % M))
    for ri in range(1, nR):
        a0 = 1 + (ri - 1) * M; b0 = 1 + ri * M
        for j in range(M):
            faces.append((a0 + j, b0 + j, b0 + (j + 1) % M, a0 + (j + 1) % M))
    # inner: center, ring 0.55, then inner_ring (base positions of last ring)
    ic = nO; ir = nO + 1; il = nO + 1 + M
    for j in range(M):
        faces.append((ic, ir + (j + 1) % M, ir + j))
        faces.append((ir + j, ir + (j + 1) % M, il + (j + 1) % M, il + j))
    # side wall: outer last ring -> inner last ring
    ol = 1 + (nR - 1) * M
    for j in range(M):
        faces.append((ol + j, il + j, il + (j + 1) % M, ol + (j + 1) % M))
    o = mesh(name, verts, faces, mat, True, bone)
    # normalized plate radius per vertex (0 centre .. 1 outline; underside rim 0.9): survives bevel/join, read by the
    # mask bake to put edge wear on the rolled rim of every plate (engineer_mask), removed before export
    pf = np.concatenate([fs, np.concatenate([[0.0], np.full(M, inner_rings[0])]), np.full(M, 0.9)])
    o.data.attributes.new('plate_f', 'FLOAT', 'POINT').data.foreach_set('value', pf.astype(np.float32))
    if bevel:
        bevel_obj(o, width=min(0.0016, thick * 0.22), segs=1, angle=50)
    o['outline_uv'] = O.ravel().tolist()
    return o


def rivets_on(name, pts, nrms, r=0.0035, h=0.0022, seg=6, mat='M_ArmorMetal', bone=None, head='dome'):
    """Small domed rivet heads (or hex bolts) at points, oriented along normals. Returns one joined object."""
    verts, faces = [], []
    for p, n in zip(pts, nrms):
        n = Vector(n).normalized(); p = Vector(p)
        t = n.orthogonal().normalized(); b = n.cross(t)
        base = len(verts)
        if head == 'hex':
            prof = [(r, -0.0008), (r, h * 0.7), (r * 0.8, h)]
            seg_ = 6
        else:
            prof = [(r, -0.0008), (r, h * 0.25), (r * 0.8, h * 0.75), (r * 0.4, h)]
            seg_ = seg
        for (rr, zz) in prof:
            for j in range(seg_):
                a = 2 * math.pi * j / seg_
                verts.append(p + (t * math.cos(a) + b * math.sin(a)) * rr + n * zz)
        for i in range(len(prof) - 1):
            for j in range(seg_):
                a0 = base + i * seg_ + j; a1 = base + i * seg_ + (j + 1) % seg_
                faces.append((a0, a1, a1 + seg_, a0 + seg_))
        verts.append(p + n * h); ci = len(verts) - 1
        top = base + (len(prof) - 1) * seg_
        for j in range(seg_):
            faces.append((top + j, top + (j + 1) % seg_, ci))
    if not verts: return None
    return mesh(name, verts, faces, mat, True, bone)


def plate_border_points(o, mapper, outline, inset=0.08, count=8, thick=0.009, center=None, skip=None):
    """Points along an inset outline of a plate (for rivets), positioned on the plate's outer surface."""
    O = np.asarray(outline, float)
    c = O.mean(0) if center is None else np.asarray(center, float)
    Q = resample_closed(c + (O - c) * (1 - inset), count)
    if skip is not None: Q = Q[skip(Q)]
    pos, nrm = mapper(Q)
    return pos + nrm * thick, nrm


# ----------------------------------------------------------------------------------------------- misc
def join(objs, name):
    objs = [o for o in objs if o is not None]
    if len(objs) == 1:
        objs[0].name = name; objs[0].data.name = name
        return objs[0]
    return CM.join(objs, name)


def mirror_obj(o, name=None, bone=None):
    """Duplicate mirrored across X (flips normals back)."""
    me = o.data.copy()
    me.transform(Matrix.Scale(-1, 4, (1, 0, 0)))
    me.flip_normals()
    me.update()
    o2 = bpy.data.objects.new(name or (o.name + '_mir'), me); _link(o2)
    if 'skin' in o: o2['skin'] = o['skin']
    if bone: o2['bone'] = bone
    elif 'bone' in o:
        b = o['bone']
        o2['bone'] = b[:-2] + ('_r' if b.endswith('_l') else '_l') if (b.endswith('_l') or b.endswith('_r')) else b
    return o2


def tri_count(objs):
    n = 0
    for o in objs:
        if o.type != 'MESH': continue
        for p in o.data.polygons: n += len(p.vertices) - 2
    return n


# ----------------------------------------------------------------------------------------------- decals / stencils
def bvh_of(o):
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    t = BVHTree.FromBMesh(bm); bm.free()
    return t


def decal(name, targets, mapper, quads_uv, lift=0.0006, mat='M_ArmorAccent', bone=None, step=0.006):
    """Paint-like decal geometry (stencils, hazard stripes) laid on the OUTER surface of `targets` (raycast from
    outside along the mapper normal). quads_uv: list of 4-corner quads in the mapper's param space."""
    if not isinstance(targets, (list, tuple)): targets = [targets]
    trees = [bvh_of(t) for t in targets]
    verts, faces = [], []
    for q in quads_uv:
        q = np.asarray(q, float)
        lu = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
        lv = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
        nu = max(1, int(math.ceil(lu / step))); nv = max(1, int(math.ceil(lv / step)))
        s = np.linspace(0, 1, nu + 1)[:, None, None]; t = np.linspace(0, 1, nv + 1)[None, :, None]
        UV = ((1 - s) * (1 - t) * q[0] + s * (1 - t) * q[1] + s * t * q[2] + (1 - s) * t * q[3]).reshape(-1, 2)
        P, N = mapper(UV)
        base = len(verts)
        for p, n in zip(P, N):
            o = Vector(p + n * 0.09); d = Vector(-n)
            best = None
            for T in trees:
                hit = T.ray_cast(o, d, 0.2)
                if hit[0] is not None and (best is None or hit[3] < best[3]): best = hit
            if best is None:
                hp, hn = Vector(p), Vector(n)
            else:
                hp, hn = best[0], best[1]
                if hn.dot(Vector(n)) < 0: hn = -hn
            verts.append(hp + hn * lift)
        fq = []
        for i in range(nu):
            for j in range(nv):
                a = base + i * (nv + 1) + j
                fq.append((a, a + nv + 1, a + nv + 2, a + 1))
        # orient faces along the surface normal
        a, b, c = (Vector(verts[k]) for k in fq[0][:3])
        if (b - a).cross(c - a).dot(Vector(N[0])) < 0: fq = [f[::-1] for f in fq]
        faces += fq
    if not verts: return None
    return mesh(name, verts, faces, mat, True, bone)


# 7-segment stencil glyphs (gaps at the corners read as stencil bridges). Glyph box: width 0.62, height 1.0.
_SEG = {'a': (0.16, 0.86, 0.46, 1.00), 'b': (0.48, 0.56, 0.62, 0.86), 'c': (0.48, 0.14, 0.62, 0.44),
        'd': (0.16, 0.00, 0.46, 0.14), 'e': (0.00, 0.14, 0.14, 0.44), 'f': (0.00, 0.56, 0.14, 0.86),
        'g': (0.16, 0.43, 0.46, 0.57)}
_GLYPH = {'0': 'abcdef', '1': 'bc', '2': 'abged', '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgecd', '7': 'abc',
          '8': 'abcdefg', '9': 'abcdfg', '-': 'g', ' ': ''}


def stencil_quads(text, origin, height, right=(1.0, 0.0), up=(0.0, 1.0), spacing=0.86, slant=0.0):
    """Quads (param space) spelling `text` with stencil 7-segment glyphs. origin = bottom-left; right/up = param
    directions (unit). Returns list of 4-corner quads."""
    O = np.asarray(origin, float); R = np.asarray(right, float); U = np.asarray(up, float)
    out = []
    for k, ch in enumerate(text):
        x0 = k * spacing
        for sname in _GLYPH.get(ch, ''):
            a, b, c, d = _SEG[sname]
            corners = [(a, b), (c, b), (c, d), (a, d)]
            q = [O + R * height * (x0 + x + slant * y) + U * height * y for (x, y) in corners]
            out.append(q)
    return out


def stripe_quads(origin, along, across, length, width, count, pitch):
    """Parallel parallelogram stripes (hazard bands). along/across are param-space vectors (unit)."""
    O = np.asarray(origin, float); A_ = np.asarray(along, float); C_ = np.asarray(across, float)
    out = []
    for k in range(count):
        o = O + A_ * pitch * k
        out.append([o, o + A_ * width, o + A_ * width + C_ * length, o + C_ * length])
    return out


# ----------------------------------------------------------------------------------------------- prisms / sectors
def prism(name, poly_yz, x0, x1, mat=None, bevel=0.0, segs=2, angle=30, bone=None, axis='X'):
    """Extrude a closed (y, z) polygon along X from x0 to x1 (axis='X'), with optional applied angle bevel."""
    bm = bmesh.new()
    vs = [bm.verts.new((x0, float(y), float(z))) for (y, z) in poly_yz]
    f = bm.faces.new(vs)
    ret = bmesh.ops.extrude_face_region(bm, geom=[f])
    ev = [e for e in ret['geom'] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ev, vec=(x1 - x0, 0, 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); _link(o)
    if bevel > 0:
        m = o.modifiers.new('Bevel', 'BEVEL'); m.width = bevel; m.segments = segs; m.limit_method = 'ANGLE'
        m.angle_limit = math.radians(angle); m.profile = 0.6; m.use_clamp_overlap = True; m.harden_normals = False
        CM.apply_all(o)
    tri = o.modifiers.new('Tri', 'TRIANGULATE'); tri.quad_method = 'BEAUTY'; tri.ngon_method = 'BEAUTY'
    CM.apply_all(o)
    if mat: CM.assign(o, mat)
    for p in o.data.polygons: p.use_smooth = True
    if bone: o['bone'] = bone
    return o


def weld(o, dist=1e-5):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=dist)
    bm.to_mesh(o.data); bm.free(); o.data.update()
    return o


def lobed_lathe(name, profile, seg, lobes, amp, r_from, mat=None, M=None, bone=None, cap0=True, cap1=True,
                closed=False, phase=0.0):
    """Lathe whose radius is modulated around the axis (scalloped hand-wheel rims, knurled knobs): every vertex with
    profile radius > r_from gets r += amp * w * cos(lobes*angle), w ramping 0..1 from r_from to the max radius.
    closed: profile is a closed loop (first point repeated implicitly) -> seam welded."""
    prof = list(profile) + ([profile[0]] if closed else [])
    o = lathe(name, prof, seg=seg, mat=mat, M=None, cap0=cap0 and not closed, cap1=cap1 and not closed, bone=bone,
              phase=phase)
    rmax = max(r for r, _ in profile)
    co = np.zeros(len(o.data.vertices) * 3); o.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1]); a = np.arctan2(co[:, 1], co[:, 0])
    w = np.clip((r - r_from) / max(rmax - r_from, 1e-6), 0, 1)
    k = np.where(r > 1e-7, (r + amp * w * np.cos(lobes * (a - phase))) / np.maximum(r, 1e-7), 1.0)
    co[:, 0] *= k; co[:, 1] *= k
    o.data.vertices.foreach_set('co', co.ravel()); o.data.update()
    if closed: weld(o)
    for p in o.data.polygons: p.use_smooth = True
    if M is not None: transform(o, M)
    return o


def hex_nut(name, r, h, M, mat='M_ArmorMetal', bone=None, hole=0.0, chamfer=0.25):
    """Hex nut / bolt head along local +Z from 0..h (flats chamfered at both ends)."""
    c = r * chamfer * 0.35
    prof = [(r - c, 0.0), (r, c), (r, h - c), (r - c, h)]
    if hole > 0: prof += [(hole, h)]
    return lathe(name, prof, seg=6, mat=mat, M=M, bone=bone, cap0=True, cap1=hole <= 0, phase=math.pi / 6)


def ring_path(c, x, y, R, a0=0.0, a1=2 * math.pi, n=24):
    """Points on a circular arc (centre c, plane axes x/y)."""
    c = np.asarray(c, float); x = np.asarray(x, float); y = np.asarray(y, float)
    t = np.linspace(a0, a1, n)
    return c + R * (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y)


def torus(name, c, x, y, R, r, n=20, sides=8, mat='M_ArmorMetal', bone=None, a0=0.0, a1=2 * math.pi):
    """Closed torus (or an open arc of one when a1-a0 < 2pi, capped) of tube radius r around centre c in plane x/y."""
    c = np.asarray(c, float); x = nz_(x); y = np.asarray(y, float); y = nz_(y - x * (y @ x)); z = np.cross(x, y)
    full = abs(a1 - a0 - 2 * math.pi) < 1e-6
    m = n if full else n + 1
    verts, faces = [], []
    for i in range(m):
        t = a0 + (a1 - a0) * i / n
        rad = math.cos(t) * x + math.sin(t) * y
        for j in range(sides):
            b = 2 * math.pi * j / sides
            verts.append(c + rad * (R + r * math.cos(b)) + z * r * math.sin(b))
    for i in range(n):
        i2 = (i + 1) % m
        for j in range(sides):
            j2 = (j + 1) % sides
            faces.append((i * sides + j, i2 * sides + j, i2 * sides + j2, i * sides + j2))
    if not full:
        for k, i in ((0, 0), (1, m - 1)):
            t = a0 + (a1 - a0) * i / n
            verts.append(c + (math.cos(t) * x + math.sin(t) * y) * R); ci = len(verts) - 1
            for j in range(sides):
                f = (ci, i * sides + (j + 1) % sides, i * sides + j)
                faces.append(f if k == 0 else f[::-1])
    o = mesh(name, verts, faces, mat, True, bone)
    # outward normals
    me = o.data; p0 = np.array(me.polygons[0].center); n0 = np.array(me.polygons[0].normal)
    tm = a0 + (a1 - a0) * 0.5 / n
    rad0 = c + (math.cos(tm) * x + math.sin(tm) * y) * R
    if n0 @ (p0 - rad0) < 0: me.flip_normals()
    return o


def nz_(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def sector(name, profile, a0, a1, seg, mat=None, M=None, bone=None):
    """Open lathe sector: profile [(r, z)] revolved about local Z from angle a0 to a1 (radians)."""
    verts, faces = [], []
    n = len(profile)
    for (r, z) in profile:
        for j in range(seg + 1):
            a = a0 + (a1 - a0) * j / seg
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(n - 1):
        for j in range(seg):
            a = i * (seg + 1) + j; b = a + 1
            faces.append((a, b, b + seg + 1, a + seg + 1))
    o = mesh(name, verts, faces, mat, True, bone)
    if M is not None: transform(o, M)
    return o
