"""THRENODY engineer — vertex 'Mask' channels tuned for the engine's painted-armor shader.

common.bake_mask gives R (Cycles AO) and A (per-part random).  Its curvature-based G/B spread over whole small
parts and big triangles, which the engine turns into bare steel (wear = smoothstep(.35,.75, G*wear*1.4+chip*.55-.32)).
Here G (edge wear) comes from the dihedral angle of genuinely convex hard edges only and B (cavity) from concave
creases, both written per vertex with no blur, so chipping stays on rims/bevels and grime in grooves.
"""
import math
import bmesh
import numpy as np

import common as CM


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def edge_cavity(obj, convex=(22.0, 62.0), concave=(14.0, 55.0), gmax=0.78, bmax=0.8, boundary=0.45,
                long_edge=0.035):
    """Per-vertex (edge, cavity) from dihedral angles. Long incident edges damp the value so that the linear
    interpolation across large faces does not smear wear far from the edge."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    n = len(bm.verts)
    g = np.zeros(n)
    c = np.zeros(n)
    lsum = np.zeros(n)
    lcnt = np.zeros(n)
    for e in bm.edges:
        i0, i1 = e.verts[0].index, e.verts[1].index
        L = e.calc_length()
        lsum[i0] += L; lsum[i1] += L; lcnt[i0] += 1; lcnt[i1] += 1
        if len(e.link_faces) != 2:
            g[i0] = max(g[i0], boundary); g[i1] = max(g[i1], boundary)
            continue
        ang = math.degrees(e.calc_face_angle(0.0))
        if ang < 5:
            continue
        if e.is_convex:
            v = float(_smooth(ang, *convex))
            if v > g[i0]: g[i0] = v
            if v > g[i1]: g[i1] = v
        else:
            v = float(_smooth(ang, *concave))
            if v > c[i0]: c[i0] = v
            if v > c[i1]: c[i1] = v
    bm.free()
    mean_len = lsum / np.maximum(lcnt, 1)
    damp = np.clip(long_edge / np.maximum(mean_len, 1e-4), 0.45, 1.0)
    return np.clip(g * gmax * damp, 0, 1), np.clip(c * bmax, 0, 1)


def write_mask(obj, r=None, g=None, b=None, a=None):
    ca = CM._ensure_mask(obj)
    n = len(obj.data.vertices)
    col = np.zeros(n * 4, np.float32)
    ca.data.foreach_get('color', col)
    col = col.reshape(-1, 4)
    for k, v in enumerate((r, g, b, a)):
        if v is not None:
            col[:, k] = v
    ca.data.foreach_set('color', col.ravel())
    return col


def read_mask(obj):
    ca = CM._ensure_mask(obj)
    col = np.zeros(len(obj.data.vertices) * 4, np.float32)
    ca.data.foreach_get('color', col)
    return col.reshape(-1, 4)


def _value_noise(P, freq, seed):
    """Deterministic smooth 3D value noise in [0,1] (trilinear, smoothstep-faded lattice)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    vals = rng.random(256)
    X = P * freq
    i0 = np.floor(X).astype(np.int64); f = X - i0
    f = f * f * (3 - 2 * f)
    out = np.zeros(len(P))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = perm[(perm[(perm[(i0[:, 0] + dx) & 255] + i0[:, 1] + dy) & 255] + i0[:, 2] + dz) & 255]
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += w * vals[h]
    return out


def dirt_term(obj, seed=11, base=0.07, leg=0.34, up=0.10):
    """Baked dirt for the B (cavity / dirt) channel: mud and grime climbing the boots and shins, dust on up-facing
    surfaces, broken into patches by low-frequency noise. Object must be at its rest/world placement."""
    me = obj.data
    n = len(me.vertices)
    co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    nr = np.zeros(n * 3); me.vertices.foreach_get('normal', nr); nr = nr.reshape(-1, 3)
    M = np.array(obj.matrix_world)
    co = co @ M[:3, :3].T + M[:3, 3]
    nz = (nr @ M[:3, :3].T)[:, 2]
    z = co[:, 2]
    legm = 1.0 - _smooth(z, 0.04, 0.62)
    upm = np.clip(nz, 0, 1) ** 2
    pn = 0.65 * _value_noise(co, 6.5, seed) + 0.35 * _value_noise(co, 17.0, seed + 1)
    d = (base + leg * legm + up * upm) * (0.45 + 1.1 * pn)
    return np.clip(d, 0, 0.62)


def vertex_edge(obj, convex=(12.0, 40.0), gmax=0.85, boundary=0.3, near=0.004, far=0.012, rim=(0.92, 0.975),
                rim_g=0.78, ao=None, seed=7):
    """Edge wear (G) per vertex, kept on the edges themselves: a vertex takes the convexity of its sharpest convex
    edge, but only if every face around it is narrow (face width = 2*area/perimeter below `near`..`far`).  So the
    middle loop of a two-segment bevel, chamfer bands and plate rims carry the wear, while the loops that border a
    large flat face stay at 0 and the face is not smeared (vertex colours interpolate across whole triangles).
    Plates carry 'plate_f' (0 centre .. 1 outline): their rolled rims get up to rim_g.  The result is broken up along
    the edges by low-frequency noise and reduced where the edge is occluded (ao = remapped R), so the engine's chip
    noise produces worn stretches and nearly intact ones instead of an even steel outline; 'scuff' patches are added
    on top."""
    me = obj.data
    bm = bmesh.new(); bm.from_mesh(me); bm.normal_update()
    bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    fw = np.zeros(len(bm.faces))
    for f in bm.faces:
        per = sum(e.calc_length() for e in f.edges)
        fw[f.index] = 2.0 * f.calc_area() / max(per, 1e-9)
    n = len(bm.verts)
    D = np.zeros(n)
    for v in bm.verts:
        if v.link_faces: D[v.index] = max(fw[f.index] for f in v.link_faces)
    g = np.zeros(n)
    for e in bm.edges:
        if len(e.link_faces) != 2:
            c = boundary
        elif e.is_convex:
            c = float(_smooth(math.degrees(e.calc_face_angle(0.0)), *convex))
        else:
            continue
        for v in e.verts:
            if c > g[v.index]: g[v.index] = c
    bm.free()
    g = np.clip(g * gmax * (1.0 - _smooth(D, near, far)), 0, 1)
    if 'plate_f' in me.attributes:
        pf = np.zeros(n); me.attributes['plate_f'].data.foreach_get('value', pf)
        g = np.maximum(g, rim_g * _smooth(pf, *rim))
    co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
    nse = 0.7 * _value_noise(co, 20.0, seed) + 0.3 * _value_noise(co, 55.0, seed + 1)
    g = g * (0.5 + 0.5 * _smooth(nse, 0.3, 0.7))
    if ao is not None:
        g = g * (0.7 + 0.3 * _smooth(np.asarray(ao), 0.35, 0.8))
    if 'scuff' in me.attributes:
        sc = np.zeros(n); me.attributes['scuff'].data.foreach_get('value', sc)
        g = np.maximum(g, sc)
    return g


def tag_scuff(obj, centre, radius, strength=0.8, seed=5, band=(0.62, 0.9)):
    """Scuffed edge patch: raises G (via a 'scuff' point attribute read by vertex_edge) on the rim band of a plate
    within `radius` of world point `centre`, broken up by noise.  Call before joining."""
    me = obj.data
    n = len(me.vertices)
    co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
    d = np.linalg.norm(co - np.asarray(centre, float), axis=1)
    fall = 1.0 - _smooth(d, radius * 0.35, radius)
    pf = np.ones(n)
    if 'plate_f' in me.attributes: me.attributes['plate_f'].data.foreach_get('value', pf)
    edge = _smooth(pf, *band)
    noise = _smooth(_value_noise(co, 90.0, seed) * 0.7 + _value_noise(co, 260.0, seed + 3) * 0.3, 0.35, 0.7)
    val = np.clip(strength * fall * edge * (0.35 + 0.65 * noise), 0, 1)
    a = me.attributes.get('scuff') or me.attributes.new('scuff', 'FLOAT', 'POINT')
    old = np.zeros(n); a.data.foreach_get('value', old)
    a.data.foreach_set('value', np.maximum(old, val).astype(np.float32))
    return obj


def tag_face_scuff(obj, strength=0.30, seed=31, edge_band=(0.55, 0.78, 0.9, 0.97), crest_w=0.034, crest_k=0.9,
                   density=(0.6, 0.8), freq=34.0, extra=()):
    """Sparse, subtle scuffs on the wide faces of a plate (raises G via the 'scuff' attribute, well below rim wear):
    noise patches that mostly sit in a band just inside the plate outline (plate_f in edge_band, ramping up and back
    down before the rim) and along the helmet crest (|x| < crest_w), plus optional extra (centre, radius) spots.
    The engine turns G ~0.2-0.3 into faint scratches (it scales its scratch map by G + 0.3) and a few small chips.
    Call before joining."""
    me = obj.data
    n = len(me.vertices)
    co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
    pf = np.zeros(n)
    if 'plate_f' in me.attributes: me.attributes['plate_f'].data.foreach_get('value', pf)
    a0, a1, b0, b1 = edge_band
    w = _smooth(pf, a0, a1) * (1.0 - _smooth(pf, b0, b1))
    if crest_w: w = np.maximum(w, crest_k * (1.0 - _smooth(np.abs(co[:, 0]), crest_w * 0.5, crest_w)) * (pf < b1))
    for c, r in extra:
        w = np.maximum(w, 1.0 - _smooth(np.linalg.norm(co - np.asarray(c, float), axis=1), r * 0.4, r))
    nse = 0.65 * _value_noise(co, freq, seed) + 0.35 * _value_noise(co, freq * 3.1, seed + 7)
    val = np.clip(strength * w * _smooth(nse, *density), 0, 1)
    a = me.attributes.get('scuff') or me.attributes.new('scuff', 'FLOAT', 'POINT')
    old = np.zeros(n); a.data.foreach_get('value', old)
    a.data.foreach_set('value', np.maximum(old, val).astype(np.float32))
    return obj


def tag_attr(obj, name, values):
    """Max-merge per-vertex values into a POINT float attribute ('scuff' -> G, 'grime' -> B). Call before joining."""
    me = obj.data
    n = len(me.vertices)
    a = me.attributes.get(name) or me.attributes.new(name, 'FLOAT', 'POINT')
    old = np.zeros(n); a.data.foreach_get('value', old)
    a.data.foreach_set('value', np.maximum(old, np.clip(np.asarray(values, float), 0, 1)).astype(np.float32))
    return obj


def bake(objs, ao_samples=24, ao_distance=0.1, ao_gamma=0.75, ao_floor=0.18, edge_kw=None, dirt=(), rim_wear=()):
    """Cycles AO (R) + seeded per-part random (A) via common.bake_mask, then our own G/B and an AO remap.
    `dirt`: names of objects that also get the baked dirt term in B (DESIGN: B = cavity / dirt).
    `rim_wear`: names of objects whose G comes from vertex_edge (edge-only wear, plate rims, scuffs)."""
    CM.bake_mask(objs, ao_samples=ao_samples, ao_distance=ao_distance)
    for o in objs:
        if o.type != 'MESH':
            continue
        col = read_mask(o)
        g, b = edge_cavity(o, **(edge_kw or {}).get(o.name, {}))
        r = ao_floor + (1 - ao_floor) * np.clip(col[:, 0], 0, 1) ** ao_gamma
        if o.name in rim_wear:
            g = vertex_edge(o, ao=r)
        # occluded verts also collect a little cavity grime
        b = np.clip(np.maximum(b, (1 - r) * 0.35), 0, 1)
        if o.name in dirt:
            b = np.clip(np.maximum(b, dirt_term(o)), 0, 1)
        if 'grime' in o.data.attributes:
            gr = np.zeros(len(o.data.vertices)); o.data.attributes['grime'].data.foreach_get('value', gr)
            b = np.clip(np.maximum(b, gr), 0, 1)
        write_mask(o, r=r, g=g, b=b)
        for nm in ('plate_f', 'scuff', 'grime'):
            if nm in o.data.attributes: o.data.attributes.remove(o.data.attributes[nm])
    return objs
