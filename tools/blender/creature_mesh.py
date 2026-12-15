"""Mesh utilities for THRENODY creature generators (numpy <-> Blender): fast mesh I/O, decimation, face
classification, tubes/needles, boundary loops, gore caps, thin shells."""
import math
import numpy as np
import bpy

from creature_sdf import nrm, rot_axis, leaf_distances, BIG


# =========================================================================================== blender I/O
def fast_mesh(name, V, F, link=True):
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', np.arange(0, len(F) * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    ob = bpy.data.objects.new(name, me)
    if link: bpy.context.scene.collection.objects.link(ob)
    return ob


def read_mesh(ob):
    me = ob.data
    V = np.empty(len(me.vertices) * 3, dtype=np.float32); me.vertices.foreach_get('co', V)
    lt = np.empty(len(me.polygons), dtype=np.int32); me.polygons.foreach_get('loop_total', lt)
    assert (lt == 3).all(), 'mesh must be triangulated'
    L = np.empty(len(me.loops), dtype=np.int32); me.loops.foreach_get('vertex_index', L)
    return V.reshape(-1, 3).astype(np.float64), L.reshape(-1, 3).astype(np.int64)


def decimate(V, F, target_tris, symmetry=False, protect=None):
    """Quadric collapse to ~target_tris. protect: optional bool per vertex; edges touching those vertices are not
    collapsed (Blender's decimate vertex group, inverted), so only the rest of the mesh is reduced toward the target."""
    ob = fast_mesh('_dec', V, F)
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    ratio = min(1.0, target_tris / max(len(F), 1))
    if ratio < 1.0:
        m = ob.modifiers.new('dec', 'DECIMATE'); m.decimate_type = 'COLLAPSE'; m.ratio = ratio
        m.use_collapse_triangulate = True
        if symmetry: m.use_symmetry = True; m.symmetry_axis = 'X'
        if protect is not None and np.any(protect):
            vg = ob.vertex_groups.new(name='_protect')
            vg.add(np.nonzero(protect)[0].tolist(), 1.0, 'REPLACE')
            m.vertex_group = vg.name; m.vertex_group_factor = 1.0; m.invert_vertex_group = True
        bpy.ops.object.modifier_apply(modifier=m.name)
    tri = ob.modifiers.new('tri', 'TRIANGULATE')
    bpy.ops.object.modifier_apply(modifier=tri.name)
    V2, F2 = read_mesh(ob)
    me = ob.data
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    return V2, F2


def remove_small_components(V, F, min_faces=40):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    nV = len(V)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    G = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nV, nV))
    nc, lab = connected_components(G, directed=False)
    flab = lab[F[:, 0]]
    cnt = np.bincount(flab, minlength=nc)
    keepF = cnt[flab] >= min_faces
    F = F[keepF]
    used = np.zeros(nV, bool); used[F.ravel()] = True
    remap = -np.ones(nV, np.int64); remap[used] = np.arange(used.sum())
    return V[used], remap[F]


# =========================================================================================== classification
def classify_faces(V, F, leaves, groups, default=0, prefer=None):
    """Assign each face the group of the leaf primitive whose surface is nearest (min |d|) to its centroid.
    groups: list of group names (index = material slot). prefer: dict grp->bias (subtracted from |d|)."""
    C = V[F].mean(1)
    D = np.abs(leaf_distances(leaves, C, margin=0.02))
    bias = np.zeros(len(leaves))
    gi = np.array([groups.index(lf.tags.get('grp', 'skin')) if lf.tags.get('grp', 'skin') in groups else default for lf in leaves])
    if prefer:
        for j, lf in enumerate(leaves):
            bias[j] = prefer.get(lf.tags.get('grp', 'skin'), 0.0)
    for j, lf in enumerate(leaves):
        if lf.tags.get('cutpen'): bias[j] -= 0.0015 * lf.tags['cutpen']
    best = np.argmin(D - bias[None, :], axis=1)
    lab = gi[best]
    far = D[np.arange(len(C)), best] > 0.5
    lab[far] = default
    return lab


def face_adjacency(F):
    nF = len(F)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(nF), 3)
    E = np.sort(E, axis=1)
    key = E[:, 0] * (F.max() + 2) + E[:, 1]
    o = np.argsort(key); key = key[o]; fid = fid[o]
    same = key[1:] == key[:-1]
    return fid[:-1][same], fid[1:][same]


def majority_smooth(F, lab, iters=2, n_groups=None):
    a, b = face_adjacency(F)
    n_groups = n_groups or (lab.max() + 1)
    for _ in range(iters):
        cnt = np.zeros((len(F), n_groups))
        np.add.at(cnt, (a, lab[b]), 1); np.add.at(cnt, (b, lab[a]), 1)
        new = cnt.argmax(1)
        own = cnt[np.arange(len(F)), lab]
        change = cnt.max(1) >= 2 + own  # only flip clear minorities
        lab = np.where(change, new, lab)
    return lab


# =========================================================================================== primitives
def tube(points, radii, sides=6, cap_start=True, cap_end=True, twist=0.0):
    """Generalised cylinder along a polyline. Returns V, F (outward winding)."""
    P = np.asarray(points, dtype=np.float64); n = len(P)
    radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n,))
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]; T[0] = P[1] - P[0]; T[-1] = P[-1] - P[-2]
    T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
    # parallel transport frame
    ref = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N0 = nrm(np.cross(T[0], ref)); Ns = [N0]
    for i in range(1, n):
        v = np.cross(T[i - 1], T[i]); s = np.linalg.norm(v)
        if s < 1e-9: Ns.append(Ns[-1]); continue
        ang = math.atan2(s, np.dot(T[i - 1], T[i]))
        Ns.append(rot_axis(v / s, ang) @ Ns[-1])
    V = []
    for i in range(n):
        Nn = Ns[i]; Bn = np.cross(T[i], Nn)
        for k in range(sides):
            a = 2 * math.pi * k / sides + twist * i
            V.append(P[i] + radii[i] * (math.cos(a) * Nn + math.sin(a) * Bn))
    F = []
    for i in range(n - 1):
        for k in range(sides):
            a = i * sides + k; b = i * sides + (k + 1) % sides
            c = (i + 1) * sides + (k + 1) % sides; d = (i + 1) * sides + k
            F.append([a, b, c]); F.append([a, c, d])
    V = np.array(V)
    if cap_start:
        V = np.vstack([V, P[0] - T[0] * radii[0] * 0.3]); ci = len(V) - 1
        for k in range(sides): F.append([ci, (k + 1) % sides, k])
    if cap_end:
        V = np.vstack([V, P[-1] + T[-1] * radii[-1] * 0.3]); ci = len(V) - 1
        base = (n - 1) * sides
        for k in range(sides): F.append([ci, base + k, base + (k + 1) % sides])
    return V, np.array(F, dtype=np.int64)


def needle(base, direction, length, r0, bend_axis=None, bend=0.0, sides=6, segs=5, r_tip=0.0003, flat=1.0):
    """Curved needle tooth/spike: from base along direction, curling by `bend` radians about bend_axis."""
    d = nrm(direction)
    pts = [np.asarray(base, float)]; cur = d.copy(); p = pts[0].copy()
    if bend_axis is None: bend_axis = nrm(np.cross(d, [0, 0, 1]) if abs(d[2]) < 0.9 else np.cross(d, [1, 0, 0]))
    for i in range(1, segs + 1):
        t = i / segs
        cur = rot_axis(bend_axis, bend / segs) @ cur
        p = p + cur * (length / segs); pts.append(p.copy())
    t = np.linspace(0, 1, segs + 1)
    radii = r_tip + (r0 - r_tip) * (1 - t) ** 1.25
    V, F = tube(pts, radii, sides=sides, cap_start=True, cap_end=False)
    # close the tip: collapse last ring to a point
    last = segs * sides
    tip = pts[-1] + nrm(pts[-1] - pts[-2]) * r_tip * 2
    V[last:last + sides] = tip
    return V, F


def merge(meshes):
    """meshes: list of (V, F, extra) -> V, F, list of per-face extra index."""
    Vs = []; Fs = []; off = 0; ids = []
    for i, (V, F) in enumerate(meshes):
        Vs.append(V); Fs.append(F + off); off += len(V); ids.append(np.full(len(F), i))
    return np.vstack(Vs), np.vstack(Fs), np.concatenate(ids)


# =========================================================================================== loops & caps
def boundary_loops(F):
    """Ordered boundary vertex loops of a triangle mesh (edges used once)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(E, axis=1)
    k2 = key[:, 0] * (F.max() + 2) + key[:, 1]
    u, inv, cnt = np.unique(k2, return_inverse=True, return_counts=True)
    bmask = cnt[inv] == 1
    BE = E[bmask]  # directed boundary edges (face winding)
    nxt = {}
    for a, b in BE: nxt[int(a)] = int(b)
    loops = []; seen = set()
    for s in list(nxt.keys()):
        if s in seen: continue
        loop = [s]; seen.add(s); c = nxt.get(s)
        while c is not None and c != s and c not in seen:
            loop.append(c); seen.add(c); c = nxt.get(c)
        if c == s and len(loop) >= 3: loops.append(loop)
    return loops


def _loop_params(P):
    seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    s = np.concatenate([[0], np.cumsum(seg)[:-1]]) / seg.sum()
    return s


def _resample_loop(P, m):
    s = _loop_params(P)
    Pc = np.vstack([P, P[:1]]); sc = np.concatenate([s, [1.0]])
    u = np.arange(m) / m
    return np.stack([np.interp(u, sc, Pc[:, k]) for k in range(3)], 1), u


def zip_loops(ia, ua, ib, ub):
    """Triangulate the band between two closed loops (vertex index lists + params in [0,1))."""
    F = []
    na, nb = len(ia), len(ib)
    i = j = 0
    # align start: choose b start closest in param to a[0]
    while i < na or j < nb:
        a0 = ia[i % na]; a1 = ia[(i + 1) % na]; b0 = ib[j % nb]; b1 = ib[(j + 1) % nb]
        ua1 = ua[(i + 1) % na] + (1.0 if i + 1 >= na else 0.0)
        ub1 = ub[(j + 1) % nb] + (1.0 if j + 1 >= nb else 0.0)
        if j >= nb or (i < na and ua1 <= ub1):
            F.append([a0, a1, b0]); i += 1
        else:
            F.append([a0, b1, b0]); j += 1
    return F


def gore_cap(loop_pts, normal, bone_center, bone_r, rng, protrude=1.0, rings=(0.95, 0.80, 0.58, 0.34),
             lip=0.006, bulge=0.016, bone_len=0.03, flip=False, ring_n=26):
    """Stump cross-section cap from an ordered boundary loop. Ring 0 = exact loop copy (seamless with the body
    rim), inner rings resampled to ring_n verts. Returns V, F, face_group (0 skin,1 flesh,2 gore,3 bone), ringid.
    Faces point along +normal."""
    P = np.asarray(loop_pts, float); n = len(P)
    nn = nrm(normal)
    c = P.mean(0)
    Vs = [P]; ringid = [np.full(n, -1)]
    params = [_loop_params(P)]
    idx = [np.arange(n)]
    off = n
    for k, s in enumerate(rings):
        R, u = _resample_loop(P, ring_n)
        q = c + (R - c) * s
        q = q + (bone_center - c) * (1 - s) * 0.6
        h = (lip if k == 0 else bulge * math.sin(math.pi * min(1.0, (k + 0.5) / len(rings))) ** 0.7) * protrude
        noise = rng.uniform(-0.35, 0.35, ring_n) * h * (0.4 if k == 0 else 1.0)
        q = q + nn[None, :] * (h + noise)[:, None]
        if k == 0:
            q = q + (R - c) * 0.06
        Vs.append(q); ringid.append(np.full(ring_n, k)); params.append(u)
        idx.append(np.arange(off, off + ring_n)); off += ring_n
    ctr = bone_center + nn * (bulge * 0.45 * protrude)
    Vs.append(ctr[None, :]); ringid.append(np.array([len(rings)]))
    V = np.vstack(Vs); ringid = np.concatenate(ringid)
    F = []; G = []
    for k in range(len(rings)):
        tris = zip_loops(list(idx[k]), params[k], list(idx[k + 1]), params[k + 1])
        g = 0 if k == 0 else (2 if k == 1 else 1)
        F += tris; G += [g] * len(tris)
    ci = len(V) - 1
    last = idx[-1]
    for i in range(len(last)):
        F.append([last[i], last[(i + 1) % len(last)], ci]); G.append(2)
    F = np.array(F, dtype=np.int64); G = np.array(G)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.sum(fn @ nn) < 0: F = F[:, [0, 2, 1]]
    if flip: F = F[:, [0, 2, 1]]
    if bone_r > 0:
        sides = 9
        e1 = nrm(np.cross(nn, [0, 0, 1]) if abs(nn[2]) < 0.9 else np.cross(nn, [1, 0, 0])); e2 = np.cross(nn, e1)
        bl = bone_len * protrude
        base_c = bone_center + nn * (bulge * 0.3 * protrude)
        ring0 = []; ring1 = []; ring2 = []
        for k in range(sides):
            a = 2 * math.pi * k / sides
            dirv = math.cos(a) * e1 + math.sin(a) * e2
            jag = bl * (0.55 + 0.45 * rng.rand())
            ring0.append(base_c - nn * 0.01 + dirv * bone_r * 1.08)
            ring1.append(base_c + nn * jag + dirv * bone_r)
            ring2.append(base_c + nn * (jag - 0.004) + dirv * bone_r * 0.55)
        o = len(V)
        BV = np.array(ring0 + ring1 + ring2 + [base_c + nn * (bl * 0.4)])
        BF = []; BG = []
        for k in range(sides):
            j = (k + 1) % sides
            BF += [[o + k, o + j, o + sides + j], [o + k, o + sides + j, o + sides + k]]; BG += [3, 3]
            BF += [[o + sides + k, o + sides + j, o + 2 * sides + j], [o + sides + k, o + 2 * sides + j, o + 2 * sides + k]]; BG += [3, 3]
            BF += [[o + 2 * sides + k, o + 2 * sides + j, o + 3 * sides]]; BG += [2]
        BF = np.array(BF, dtype=np.int64)
        fn = np.cross(BV[BF[0, 1] - o] - BV[BF[0, 0] - o], BV[BF[0, 2] - o] - BV[BF[0, 0] - o])
        outward = (BV[BF[0, 0] - o] - base_c); outward -= nn * np.dot(outward, nn)
        if np.dot(fn, outward) < 0: BF = BF[:, [0, 2, 1]]
        V = np.vstack([V, BV]); F = np.vstack([F, BF]); G = np.concatenate([G, BG])
        ringid = np.concatenate([ringid, np.full(len(BV), 99)])
    return V, F, G, ringid


def shell(V, F, thickness, normals=None):
    """Thin solid from an open surface: offset copy inward by thickness (flipped) + rim quads on boundaries."""
    from creature_rig import vertex_normals
    N = vertex_normals(V, F) if normals is None else normals
    nV = len(V)
    V2 = np.vstack([V, V - N * thickness])
    F2 = [F, F[:, [0, 2, 1]] + nV]
    loops = boundary_loops(F)
    rim = []
    for lp in loops:
        m = len(lp)
        for i in range(m):
            a = lp[i]; b = lp[(i + 1) % m]
            rim.append([b, a, a + nV]); rim.append([b, a + nV, b + nV])
    if rim: F2.append(np.array(rim, dtype=np.int64))
    return V2, np.vstack(F2)
