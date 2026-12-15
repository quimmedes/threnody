"""THRENODY engineer — Mk.IV Foundry Hardsuit armor (rigid plates conforming to an offset body hull).
Every returned object has obj['bone'] (rigid, 100% weight) or obj['skin']='smooth' (weights transferred from body).
"""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix

import engineer_body as BD
import engineer_geo as G
import engineer_mask as EM
from engineer_body import A, frame_of

PI = math.pi


def nz(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Hull:
    """Smoothed body hull used to conform armor."""
    DETAIL = ('spinegroove', 'scm_l', 'scm_r', 'patella_l', 'patella_r', 'erector_l', 'erector_r', 'scap_l', 'scap_r',
              'rectus', 'vmed_l', 'vmed_r', 'tib_l', 'tib_r', 'jaw', 'head')

    def __init__(self, B, body_prims, bones=None):
        self.B = B
        self.prims = []
        for p in body_prims:
            if p.name in self.DETAIL or p.sub: continue
            if bones is not None and p.bone not in bones: continue
            q = BD.Prim(p.kind, p.args, p.bone, p.k * 2.2 + 0.01, p.name)
            self.prims.append(q)

    def sdf(self, P):
        return BD.sdf_eval(P, self.prims)

    def normal(self, P):
        return BD.sdf_normal(P, self.prims, eps=0.003)

    def ray(self, O, D, level, tmax=0.45):
        return BD.ray_to_level(O, D, self.prims, level, tmax)


def _finish(pos_fn):
    """Wrap a position mapper so it also returns normals from param-space derivatives."""
    def mp(UV):
        UV = np.asarray(UV, float)
        e = 0.002
        p0 = pos_fn(UV)
        pu = pos_fn(UV + [e, 0]) - pos_fn(UV - [e, 0])
        pv = pos_fn(UV + [0, e]) - pos_fn(UV - [0, e])
        n = np.cross(pu, pv)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return p0, n
    return mp


def limb_hull(hull, side, kind):
    """Hull of one limb only, so rays cast from the limb axis never run into the torso or the other limb."""
    if kind == 'leg':
        bones = {f'thigh_{side}', f'thigh_twist_01_{side}', f'calf_{side}', f'foot_{side}'}
    else:
        bones = {f'upperarm_{side}', f'upperarm_twist_01_{side}', f'lowerarm_{side}', f'lowerarm_twist_01_{side}',
                 f'hand_{side}'}
    h = Hull.__new__(Hull)
    h.B = hull.B
    h.prims = [p for p in hull.prims if p.bone in bones]
    return h


def torso_hull(hull):
    """Body hull without the arms (rays from the torso axis must not run into the deltoids/upper arms)."""
    h = Hull.__new__(Hull)
    h.B = hull.B
    h.prims = [p for p in hull.prims if not p.bone.startswith(('upperarm', 'lowerarm', 'hand'))]
    return h


def limb_mapper(hull, a, b, ref, gap, R0=0.06, flip=False, rmin=0.0, rmax=0.20):
    """u = arc length (angle*R0) around axis a->b from `ref` direction, v = distance along axis from a."""
    a = A(a); b = A(b)
    Y = nz(b - a)
    Z0 = nz(A(ref) - Y * (A(ref) @ Y))
    X0 = np.cross(Y, Z0)
    sgn = -1.0 if flip else 1.0

    def pos(UV):
        ang = UV[:, 0] / R0 * sgn
        d = np.cos(ang)[:, None] * Z0 + np.sin(ang)[:, None] * X0
        o = a + np.outer(UV[:, 1], Y)
        t = hull.ray(o, d, gap)
        t = np.where(np.isnan(t), 0.08, t)
        t = np.clip(t, rmin, rmax)
        return o + d * t[:, None]
    mp = _finish(pos)
    if flip:  # keep outward normals when orientation flips
        def mp2(UV):
            p, n = mp(UV); return p, -n
        return mp2
    return mp


def sphere_mapper(hull, c, fwd, up, gap, R0=0.08, rmin=0.0, scale=None, rmax=0.25):
    """u, v = arc lengths on a sphere around c: direction = rotate(fwd) by yaw u/R0 about up and pitch v/R0."""
    c = A(c); F = nz(fwd); U = nz(A(up) - F * (A(up) @ F)); Rt = np.cross(F, U)

    def pos(UV):
        yaw = UV[:, 0] / R0; pit = UV[:, 1] / R0
        d = (np.cos(pit) * np.cos(yaw))[:, None] * F + (np.cos(pit) * np.sin(yaw))[:, None] * Rt + np.sin(pit)[:, None] * U
        if hull is None:
            t = np.full(len(d), rmin)
        else:
            t = hull.ray(np.repeat(c[None], len(d), 0), d, gap)
            t = np.where(np.isnan(t), rmin, t)
            t = np.clip(t, rmin, rmax)
        if scale is not None: t = t * scale(UV)
        return c + d * t[:, None]
    m = _finish(pos)

    def mp(UV):
        p, n = m(UV)
        # outward = away from c
        s = np.sign(np.einsum('ij,ij->i', n, p - c))
        return p, n * s[:, None]
    return mp


def plane_mapper(hull, o, ex, ey, d, gap, flip_n=False):
    o = A(o); ex = A(ex); ey = A(ey); d = nz(d)

    def pos(UV):
        org = o + np.outer(UV[:, 0], ex) + np.outer(UV[:, 1], ey)
        t = hull.ray(org, np.repeat(d[None], len(org), 0), gap)
        t = np.where(np.isnan(t), 0.0, t)
        return org + d * t[:, None]
    m = _finish(pos)

    def mp(UV):
        p, n = m(UV)
        s = np.sign(n @ d)
        s[s == 0] = 1
        return p, n * s[:, None]
    return mp


def cyl_mapper(hull, axis_pt, gap, R0=0.14, fwd=(0, -1, 0), extra=0.0):
    """Torso cylinder: u = angle*R0 measured from `fwd` toward +X (character left), v = z height.
    extra: additional radial stand-off added along the ray (the hull SDF is only reliable to ~35 mm outside the body,
    so larger stand-offs are built as gap <= 0.03 + extra)."""
    c = A(axis_pt); F = nz(fwd); Lx = np.array([1.0, 0, 0])

    def pos(UV):
        ang = UV[:, 0] / R0
        d = np.cos(ang)[:, None] * F + np.sin(ang)[:, None] * Lx
        o = np.stack([np.full(len(UV), c[0]), np.full(len(UV), c[1]), UV[:, 1]], 1)
        t = hull.ray(o, d, gap, tmax=0.5)
        t = np.where(np.isnan(t), 0.12, t)
        t = np.minimum(t, 0.27) + extra
        return o + d * t[:, None]
    m = _finish(pos)

    def mp(UV):
        p, n = m(UV)
        o = np.stack([np.full(len(UV), c[0]), np.full(len(UV), c[1]), UV[:, 1]], 1)
        s = np.sign(np.einsum('ij,ij->i', n, p - o))
        return p, n * s[:, None]
    return mp


def rivet_row(name, mapper, uv_pts, lift, bone, r=0.0032, mat='M_ArmorMetal', head='dome'):
    p, n = mapper(np.asarray(uv_pts, float))
    return G.rivets_on(name, p + n * lift, n, r=r, h=r * 0.7, bone=bone, mat=mat, head=head)


def rivets_cast(name, targets, mapper, uv_pts, bone, r=0.0032, mat='M_ArmorMetal', head='dome', sink=0.0006):
    """Rivets seated on the actual outer surface of `targets` (ray cast from outside along the mapper normal), so
    crowned / rolled plates never bury them."""
    if not isinstance(targets, (list, tuple)): targets = [targets]
    trees = [G.bvh_of(t) for t in targets]
    P, N = mapper(np.asarray(uv_pts, float))
    pts, nrm = [], []
    for p, n in zip(P, N):
        best = None
        for T in trees:
            hit = T.ray_cast(Vector(p + n * 0.09), Vector(-n), 0.2)
            if hit[0] is not None and (best is None or hit[3] < best[3]): best = hit
        if best is None: continue
        hn = np.array(best[1])
        if hn @ n < 0: hn = -hn
        pts.append(np.array(best[0]) - hn * sink); nrm.append(hn)
    assert pts, f'rivets_cast {name}: no surface hit'
    return G.rivets_on(name, pts, nrm, r=r, h=r * 0.7, bone=bone, mat=mat, head=head)


def mirror_all(objs):
    out = []
    for o in objs:
        if o is None: continue
        nm = o.name
        if nm.endswith('_l'): nm2 = nm[:-2] + '_r'
        else: nm2 = nm + '_R'
        out.append(G.mirror_obj(o, nm2))
    return out


def lin(a, b, n):
    return np.linspace(a, b, n)


# =============================================================================================== shared helpers
def orient_uv(mapper, uv0, want_right, want_up):
    """Param-space unit vectors (right, up) whose mapped directions best match the given world directions."""
    uv0 = np.asarray(uv0, float); e = 0.003
    p_u = mapper(np.array([uv0 + [e, 0], uv0 - [e, 0]]))[0]
    p_v = mapper(np.array([uv0 + [0, e], uv0 - [0, e]]))[0]
    J = np.stack([(p_u[0] - p_u[1]) / (2 * e), (p_v[0] - p_v[1]) / (2 * e)], 1)   # 3x2
    r = np.linalg.lstsq(J, np.asarray(want_right, float), rcond=None)[0]; r /= np.linalg.norm(r)
    up = np.array([-r[1], r[0]])
    if (J @ up) @ np.asarray(want_up, float) < 0: up = -up
    return r, up


def sleeve(name, mapper, u0, u1, v0, v1, nu, pitch, depth, closed=False, mat='M_SuitFabric'):
    """Ribbed rubberized undersuit sleeve conforming to the hull (3 rings per rib: groove, crest, crest).
    Smooth-skinned (weights transferred from the body)."""
    nr = max(2, int(round((v1 - v0) / pitch)))
    nv = nr * 3
    vs = np.linspace(v0, v1, nv + 1)
    us = np.linspace(u0, u1, nu, endpoint=False) if closed else np.linspace(u0, u1, nu + 1)
    nU = len(us)
    UU, VV = np.meshgrid(us, vs)
    UV = np.stack([UU.ravel(), VV.ravel()], 1)
    P, N = mapper(UV)
    ph = np.tile(np.arange(nv + 1) % 3, (nU, 1)).T.ravel()
    off = np.where(ph == 0, 0.0, depth)
    if not closed:   # fade ribs out toward the open edges
        iu = np.tile(np.arange(nU), nv + 1)
        fade = np.clip(np.minimum(iu, nU - 1 - iu) / 2.0, 0, 1)
        off = off * fade
    P = P + N * off[:, None]
    faces = []
    for j in range(nv):
        for i in range(nU if closed else nU - 1):
            a = j * nU + i; b = j * nU + (i + 1) % nU
            faces.append((a, b, b + nU, a + nU))
    f0 = faces[len(faces) // 2]
    n0 = np.cross(P[f0[1]] - P[f0[0]], P[f0[3]] - P[f0[0]])
    if n0 @ N[f0[0]] < 0: faces = [f[::-1] for f in faces]
    o = G.mesh(name, P, faces, mat, True)
    o['skin'] = 'smooth'
    return o


# =============================================================================================== torso
def build_torso(B, hull):
    objs = []
    hull = torso_hull(hull)
    cm = cyl_mapper(hull, (0, 0.03, 0), gap=0.024, R0=0.14)
    # --- pectoral plates (left; mirrored): thick, crowned, panel groove + rivets
    pec = G.outline_poly([(0.010, 1.262), (0.122, 1.256), (0.186, 1.330), (0.190, 1.456), (0.124, 1.504), (0.040, 1.494),
                          (0.010, 1.446)], radius=0.024)
    prof = lambda f, uv: 0.008 * (1 - f ** 2)
    pec_l = G.plate('chest_pec_l', pec, cm, thick=0.012, mat='M_ArmorPlate', bone='spine_03', profile=prof,
                    groove=(0.80, 0.012, 0.0022), smooth_iters=3, n_out=60, rim_roll=0.0016)
    objs.append(pec_l)
    rv = G.resample_closed(np.asarray(pec).mean(0) + (pec - np.asarray(pec).mean(0)) * 0.91, 14)
    objs.append(rivet_row('chest_pec_rv_l', cm, rv, 0.0125, 'spine_03'))
    # --- sternum ridge plate (centre, layered on top)
    cm2 = cyl_mapper(hull, (0, 0.03, 0), gap=0.034, R0=0.14)
    st = G.outline_poly([(-0.032, 1.256), (0.032, 1.256), (0.046, 1.330), (0.040, 1.482), (0.0, 1.498), (-0.040, 1.482),
                         (-0.046, 1.330)], radius=0.010)
    ridge = lambda f, uv: 0.008 * np.clip(1 - np.abs(uv[:, 0]) / 0.034, 0, 1) * (1 - f ** 4)
    sternum = G.plate('chest_sternum', st, cm2, thick=0.010, mat='M_ArmorPlate', bone='spine_03', profile=ridge,
                      smooth_iters=2, n_out=44)
    objs.append(sternum)
    objs.append(rivet_row('sternum_rv', cm2, [(0, z) for z in (1.27, 1.30, 1.45)], 0.0105, 'spine_03', head='hex',
                          r=0.0042))
    # --- side rib plates
    side = G.outline_poly([(0.150, 1.205), (0.262, 1.215), (0.272, 1.345), (0.212, 1.398), (0.150, 1.364)], radius=0.016)
    objs.append(G.plate('chest_side_l', side, cyl_mapper(hull, (0, 0.03, 0), gap=0.020, R0=0.14), thick=0.010,
                        bone='spine_02', smooth_iters=3, n_out=44, groove=(0.8, 0.012, 0.0016)))
    # --- abdomen faulds: three lames overlapping 10 mm (lower ones tucked under upper) with a 12.5 mm radial step, so
    # they slide over each other instead of intersecting; each rides its own fractional helper (fauld_0/1/2). The top
    # lame stops short of the chest plates: a strip of ribbed undersuit shows there and takes the chest's rotation.
    for i, (z0, z1, w, bone, gap, ex) in enumerate([(1.188, 1.238, 0.158, 'fauld_0', 0.026, 0.012),
                                                    (1.142, 1.206, 0.152, 'fauld_1', 0.026, 0.0),
                                                    (1.094, 1.160, 0.146, 'fauld_2', 0.0115, 0.0)]):
        ol = G.outline_poly([(-w, z0 + 0.008), (w, z0 + 0.008), (w + 0.006, z1), (-w - 0.006, z1)], radius=0.012)
        mpp = cyl_mapper(hull, (0, 0.03, 0), gap=gap, R0=0.14, extra=ex)
        # crown fades out over the top 13-21 mm of the tucked lames (the zone that slides under the lame above)
        crown = (lambda f, uv: 0.003 * (1 - f ** 2)) if i == 0 else \
            (lambda f, uv, zt=z1: 0.003 * (1 - f ** 2) * np.clip((zt - 0.013 - uv[:, 1]) / 0.008, 0, 1))
        objs.append(G.plate(f'abd_{i}', ol, mpp, thick=0.0065, bone=bone, smooth_iters=3, profile=crown, n_out=60,
                            rim_roll=0.0012))
        objs.append(rivet_row(f'abd_rv_{i}', mpp, [(s * (w - 0.012), (z0 + z1) / 2 + 0.004) for s in (-1, 1)],
                              0.0083, bone, head='hex', r=0.0034))
    # --- back plate (under the backpack)
    bm = cyl_mapper(hull, (0, 0.03, 0), gap=0.022, R0=0.14, fwd=(0, 1, 0))
    bk = G.outline_poly([(-0.175, 1.230), (0.175, 1.230), (0.192, 1.40), (0.155, 1.508), (0.05, 1.538), (-0.05, 1.538),
                         (-0.155, 1.508), (-0.192, 1.40)], radius=0.02)
    back = G.plate('back_plate', bk, bm, thick=0.011, bone='spine_03', smooth_iters=3, n_out=52,
                   groove=(0.85, 0.012, 0.0018), rim_roll=0.0016)
    objs.append(back)
    # lateral back plates layered over the back plate (read either side of the backpack) + hex rivets
    bm2 = cyl_mapper(hull, (0, 0.03, 0), gap=0.033, R0=0.14, fwd=(0, 1, 0))
    lat = G.outline_poly([(0.116, 1.286), (0.174, 1.272), (0.190, 1.390), (0.164, 1.470), (0.120, 1.452)], radius=0.012)
    objs.append(G.plate('back_lat_l', lat, bm2, thick=0.009, bone='spine_03', smooth_iters=3, n_out=40,
                        profile=lambda f, uv: 0.004 * (1 - f ** 2), groove=(0.78, 0.010, 0.0014), rim_roll=0.0014))
    objs.append(rivet_row('back_lat_rv_l', bm2, [(0.168, 1.300), (0.178, 1.384), (0.130, 1.302), (0.152, 1.448)],
                          0.0098, 'spine_03', head='hex', r=0.0036))
    # lower back lames
    # (on the fauld helpers; upper lame ~15 mm further out and stopping 8 mm below the back plate so nothing shears)
    for i, (z0, z1, bone, gap, ex) in enumerate([(1.152, 1.222, 'fauld_0', 0.022, 0.012),
                                                 (1.094, 1.164, 'fauld_1', 0.019, 0.0)]):
        ol = G.outline_poly([(-0.158, z0), (0.158, z0), (0.163, z1), (-0.163, z1)], radius=0.012)
        lm = cyl_mapper(hull, (0, 0.03, 0), gap=gap, R0=0.14, fwd=(0, 1, 0), extra=ex)
        lame = G.plate(f'back_lame_{i}', ol, lm, thick=0.007, bone=bone, smooth_iters=3, n_out=56, rim_roll=0.0012)
        objs.append(lame)
        zm = (z0 + z1) / 2
        us = (0.146, 0.064) if i == 1 else (0.150,)
        objs.append(rivets_cast(f'back_lame_rv_{i}', lame, lm, [(sg * u, zm) for sg in (-1, 1) for u in us], bone,
                                r=0.0034, head='hex'))
        if i == 1:
            # hazard bars at both ends of the exposed lower lame
            for sg in (-1, 1):
                r_, u_ = orient_uv(lm, (sg * 0.112, zm), (-1, 0, 0), (0, 0, 1))
                acr = nz(u_ - r_ * 0.55)
                o0 = np.array([sg * 0.112, zm]) - r_ * 0.020 - acr * 0.021
                objs.append(G.decal(f'back_lame_haz_{i}_{"l" if sg > 0 else "r"}x', lame, lm,
                                    G.stripe_quads(o0, r_, acr, 0.040, 0.0075, 3, 0.016), mat='M_ArmorAccent',
                                    bone=bone))
            for u, rr in ((-0.040, 0.042), (0.034, 0.034)):     # between the hazard bars, on the bottom edge
                EM.tag_scuff(lame, lm(np.array([[u, z0 + 0.002]]))[0][0], rr, strength=0.85, seed=31 + int(u * 100))
        else:
            EM.tag_scuff(lame, lm(np.array([[-0.150, z0 + 0.004]]))[0][0], 0.04, strength=0.8, seed=41)
    # mirror left-only pieces
    mir = mirror_all([o for o in objs if o.name.endswith('_l')])
    objs += mir
    pec_r = [o for o in mir if o.name == 'chest_pec_r'][0]
    # --- paint: hazard-orange unit tag (left chest) + stencil unit number (right chest)
    objs.append(G.decal('chest_tag', pec_l, cm, [[(0.064, 1.418), (0.138, 1.418), (0.138, 1.445), (0.064, 1.445)]],
                        mat='M_ArmorAccent', bone='spine_03'))
    r_, u_ = orient_uv(cm, (-0.095, 1.41), (1, 0, 0), (0, 0, 1))
    o = np.array([-0.095, 1.412]) - r_ * 0.0295 - u_ * 0.020
    objs.append(G.decal('chest_stencil', pec_r, cm, G.stencil_quads('07', o, 0.040, right=r_, up=u_),
                        mat='M_ArmorAccent', bone='spine_03'))
    # --- collar / gorget ring (metal) + neck bellows (smooth skinned)
    Mc = G.frame_matrix((0, 0.028, 1.524), x=(1, 0, 0), z=(0, -0.16, 1))
    objs.append(G.set_bone(G.lathe('collar', [(0.070, -0.014), (0.075, 0.008), (0.086, 0.018), (0.118, 0.016),
                                              (0.136, 0.004), (0.140, -0.012), (0.132, -0.026), (0.084, -0.026)],
                                   seg=44, mat='M_ArmorMetal', M=Mc, cap0=False, cap1=False), 'spine_03'))
    # collar bolts
    pts, nrm = [], []
    for k in range(12):
        a = 2 * PI * (k + 0.5) / 12
        d = np.array([math.cos(a), math.sin(a), 0.0])
        pts.append(Mc @ Vector(d * 0.127 + np.array([0, 0, 0.0098])))
        nrm.append(Mc.to_3x3() @ Vector(d * 0.555 + np.array([0, 0, 0.832])))
    objs.append(G.rivets_on('collar_bolts', [np.array(p) for p in pts], [np.array(n) for n in nrm], r=0.0045, h=0.003,
                            bone='spine_03', head='hex'))
    pts = G.bezier_pts((0, 0.030, 1.505), (0, 0.028, 1.56), (0, 0.022, 1.60), (0, 0.020, 1.640), n=34)
    nb = G.tube('neck_bellows', pts, 0.067, sides=18, mat='M_Rubber', caps=False, ribs=(0.0115, 0.0045))
    nb['skin'] = 'smooth'
    objs.append(nb)
    # --- ribbed undersuit waist (shows between abdomen lames, side plates and belt)
    wm = cyl_mapper(hull, (0, 0.03, 0), gap=0.005, R0=0.14)
    objs.append(sleeve('waist_ribs', wm, 0.0, 2 * PI * 0.14, 1.050, 1.236, 28, 0.0135, 0.0032, closed=True))
    return objs


# =============================================================================================== arms
def build_arm(B, hull):
    """Left arm armor (mirrored by caller)."""
    objs = []
    sh, X, Y, Z, lu = frame_of(B, 'upperarm_l')
    el, Xf, Yf, Zf, lf = frame_of(B, 'lowerarm_l')
    out = -X
    # --- pauldron: big crowned cap + 2 layered lames (rigid to upperarm); cap carries hazard stripes
    a0 = sh - Y * 0.05
    for i, (gap, v0, v1, w, thick) in enumerate([(0.044, -0.050, 0.082, 0.122, 0.013),
                                                 (0.035, 0.050, 0.122, 0.112, 0.011),
                                                 (0.028, 0.098, 0.160, 0.102, 0.010)]):
        mp = limb_mapper(hull, a0, sh + Y * 0.3, out, gap, R0=0.07)
        ol = G.outline_poly([(-w, v0 + 0.05), (w, v0 + 0.05), (w * 0.93, v1 + 0.05), (-w * 0.93, v1 + 0.05)],
                            radius=0.022 if i == 0 else 0.018)
        crown = (lambda f, uv: 0.014 * (1 - f ** 2)) if i == 0 else (lambda f, uv: 0.004 * (1 - f ** 2))
        pb = 'pauldron_l' if i == 0 else 'pauldron_lames_l'
        o = G.plate(f'pauldron_{i}_l', ol, mp, thick=thick, bone=pb, profile=crown, smooth_iters=4,
                    n_out=64 if i == 0 else 56, rim_roll=0.0026 if i == 0 else 0.0016,
                    groove=(0.84, 0.010, 0.0018) if i == 0 else None)
        objs.append(o)
        if i == 0:
            cap, cap_mp = o, mp
            # rivets along the rear border of the cap (seated by ray cast; the old crown row sat inside the crown)
            rv = G.resample_closed(ol.mean(0) + (ol - ol.mean(0)) * 0.86, 22)
            rv = rv[(rv[:, 0] < -0.035)]
            objs.append(rivets_cast('pauldron_rv_l', o, mp, rv, 'pauldron_l', r=0.0034))
            # scuffed lower-rear rim (rubs on the pack straps)
            EM.tag_scuff(o, mp(np.array([[-0.112, 0.124]]))[0][0], 0.050, strength=0.85, seed=21)
        else:
            objs.append(rivet_row(f'pauldron_rv{i}_l', mp, [(s * (w - 0.016), (v0 + v1) / 2 + 0.05) for s in (-1, 1)],
                                  thick + 0.003, 'pauldron_lames_l', head='hex', r=0.0036))
    # hazard stripes (diagonal) on the cap
    r_, u_ = orient_uv(cap_mp, (0.0, 0.066), -Z, -Y)
    along = r_; across = nz(u_ * 1.0 + r_ * 0.55)
    o0 = np.array([0.0, 0.066]) - r_ * 0.034 - across * 0.031
    acc = [G.decal('pauldron_acc_front_l', cap, cap_mp, G.stripe_quads(o0, along, across, 0.062, 0.013, 3, 0.027),
                   mat='M_ArmorAccent', bone='pauldron_l')]
    # rear face of the left cap: short three-bar hazard tag (left-only, like the front stripes)
    ub = np.array([-0.080, 0.084])
    r_, u_ = orient_uv(cap_mp, ub, (-1, 0, 0), (0, 0, 1))
    acr = nz(u_ + r_ * 0.6)
    acc.append(G.decal('pauldron_acc_back_l', cap, cap_mp,
                       G.stripe_quads(ub - r_ * 0.024 - acr * 0.014, r_, acr, 0.028, 0.0075, 3, 0.017),
                       mat='M_ArmorAccent', bone='pauldron_l'))
    objs.append(G.join(acc, 'pauldron_acc_l'))
    # --- clavicle yoke (top of shoulder, between collar and pauldron)
    cl, Xc, Yc, Zc, lc = frame_of(B, 'clavicle_l')
    # rays only against the trunk (no neck/head/arm prims), from inside the shoulder girdle straight up
    sh_hull = Hull.__new__(Hull); sh_hull.B = hull.B
    sh_hull.prims = [p for p in hull.prims if not p.bone.startswith(('upperarm', 'lowerarm', 'hand', 'neck', 'head'))]
    ym = sphere_mapper(sh_hull, np.array([0.152, 0.012, 1.385]), np.array([0, 0, 1.0]), np.array([0, -1.0, 0]),
                       0.024, R0=0.12, rmin=0.115, rmax=0.165)
    yo = G.outline_poly([(-0.030, -0.060), (0.046, -0.060), (0.054, 0.048), (-0.034, 0.048)], radius=0.014)
    objs.append(G.plate('yoke_l', yo, ym, thick=0.010, bone='clavicle_l', smooth_iters=3, n_out=48, rim_roll=0.0015,
                        profile=lambda f, uv: 0.004 * (1 - f ** 2)))
    ah = limb_hull(hull, 'l', 'arm')
    # --- upper arm plate (outer, lower half)
    mp = limb_mapper(ah, sh, el, out, 0.020, R0=0.05, rmax=0.11)
    ua = G.outline_poly([(-0.066, 0.150), (0.066, 0.150), (0.060, 0.288), (-0.060, 0.288)], radius=0.014)
    objs.append(G.plate('rerebrace_l', ua, mp, thick=0.010, bone='upperarm_l', smooth_iters=3, n_out=48,
                        groove=(0.78, 0.012, 0.0016), profile=lambda f, uv: 0.003 * (1 - f ** 2)))
    # --- elbow cop (sphere around elbow, facing back/out)
    back = nz(-Zf * 0.8 + out * 0.4)
    em = sphere_mapper(ah, el, back, Yf, 0.009, R0=0.072, rmax=0.095)
    eo = G.outline_superellipse(0.096, 0.104, n=2.4, pts=48)
    objs.append(G.plate('elbow_cop_l', eo, em, thick=0.011, bone='elbow_l', smooth_iters=2, n_out=52,
                        profile=lambda f, uv: 0.008 * (1 - f ** 2), rim_roll=0.0018))
    objs.append(G.set_bone(G.lathe('elbow_boss_l', G.chamfer_cyl(0.014, 0, 0.007, 0.0015, inner=(0.007, 0.002)), seg=16,
                                   mat='M_ArmorMetal', M=G.frame_matrix(el + back * 0.061, x=Yf, z=back)), 'elbow_l'))
    # --- forearm bracer (wraps ~300deg, open on inner/palm side), on twist bone
    mp = limb_mapper(ah, el, el + Yf * lf, -Zf * 0.3 + out, 0.022, R0=0.045, rmax=0.10)
    br = G.outline_poly([(-0.110, 0.058), (0.110, 0.058), (0.115, 0.236), (-0.115, 0.236)], radius=0.012)
    bracer = G.plate('bracer_l', br, mp, thick=0.011, bone='lowerarm_twist_01_l', smooth_iters=3, n_out=64,
                     groove=(0.85, 0.01, 0.0018), rim_roll=0.0016)
    objs.append(bracer)
    # bracer top module (wrist gauge housing) + recessed window (accent)
    mp2 = limb_mapper(ah, el, el + Yf * lf, -Zf * 0.3 + out, 0.036, R0=0.045, rmax=0.11)
    bmo = G.outline_poly([(-0.034, 0.105), (0.034, 0.105), (0.034, 0.195), (-0.034, 0.195)], radius=0.008)
    module = G.plate('bracer_mod_l', bmo, mp2, thick=0.013, bone='lowerarm_twist_01_l', smooth_iters=2, n_out=40,
                     groove=(0.75, 0.02, 0.002))
    objs.append(module)
    objs.append(rivet_row('bracer_mod_rv_l', mp2, [(sx * 0.026, vy) for sx in (-1, 1) for vy in (0.113, 0.187)],
                          0.0135, 'lowerarm_twist_01_l', head='hex', r=0.0030))
    objs.append(rivet_row('bracer_rv_l', mp, [(s, 0.072) for s in lin(-0.090, 0.090, 6)] +
                          [(s, 0.224) for s in lin(-0.090, 0.090, 6)], 0.0115, 'lowerarm_twist_01_l'))
    # --- wrist bellows (smooth)
    wr = el + Yf * lf
    pts = G.bezier_pts(el + Yf * (lf - 0.045), el + Yf * (lf - 0.02), wr + Yf * 0.0, wr + Yf * 0.022, n=14)
    wb = G.tube('wrist_bellows_l', pts, 0.031, sides=16, mat='M_Rubber', caps=False, ribs=(0.008, 0.003),
                up=Zf, scale_xy=(1.0, 0.75))
    wb['skin'] = 'smooth'
    objs.append(wb)
    # --- elbow bellows (inner elbow, smooth)
    pts = G.bezier_pts(sh + Y * (lu - 0.085), el - Y * 0.02, el + Yf * 0.02, el + Yf * 0.07, n=22)
    eb = G.tube('elbow_bellows_l', pts, 0.043, sides=16, mat='M_SuitFabric', caps=False, ribs=(0.0105, 0.004))
    eb['skin'] = 'smooth'
    objs.append(eb)
    # --- ribbed undersuit sleeve on the upper arm (under pauldron lames / rerebrace)
    sm = limb_mapper(ah, sh, el, out, 0.005, R0=0.05, rmax=0.085)
    objs.append(sleeve('uarm_ribs_l', sm, 0.0, 2 * PI * 0.05, 0.050, lu - 0.060, 12, 0.0120, 0.0030, closed=True))
    return objs


def arm_decals_r(B, hull, cap_r):
    """Right pauldron: stencil unit number (built on the mirrored cap so digits read correctly)."""
    sh, X, Y, Z, lu = frame_of(B, 'upperarm_l')
    out_l = -X
    m = np.array([-1.0, 1.0, 1.0])
    shr, Yr, outr = sh * m, Y * m, out_l * m
    a = shr - Yr * 0.05
    mp0 = limb_mapper(hull, a, shr + Yr * 0.3, outr, 0.044, R0=0.07)

    def mp(UV):
        p, n = mp0(UV)
        ax = a + ((p - a) @ Yr)[:, None] * Yr[None, :]
        s = np.sign(np.einsum('ij,ij->i', n, p - ax)); s[s == 0] = 1
        return p, n * s[:, None]
    r_, u_ = orient_uv(mp, (0.0, 0.066), (0, -1, 0), -Yr)
    o = np.array([0.0, 0.066]) - r_ * 0.0295 - u_ * 0.022
    q = G.stencil_quads('07', o, 0.044, right=r_, up=u_)
    # rear face: small '04' (pack-unit marking), reading upright for a viewer behind the hero
    ub = None
    for u in (-0.080, 0.080):
        if mp(np.array([[u, 0.084]]))[0][0][1] > 0.05: ub = np.array([u, 0.084])
    if ub is not None:
        r2, u2 = orient_uv(mp, ub, (-1, 0, 0), (0, 0, 1))
        h2 = 0.024; w2 = (0.86 + 0.62) * h2
        q += G.stencil_quads('04', ub - r2 * w2 / 2 - u2 * h2 / 2, h2, right=r2, up=u2)
    return G.decal('pauldron_stencil_r', cap_r, mp, q, mat='M_ArmorAccent', bone='pauldron_r')


# =============================================================================================== hands
def build_gauntlet(B, hull_hand):
    """Left gauntlet plates (hand + finger segments)."""
    objs = []
    hw, Xh, Yh, Zh, _ = frame_of(B, 'hand_l')
    pm = plane_mapper(hull_hand, hw + Zh * 0.06, Xh, Yh, -Zh, 0.004)
    ho = G.outline_poly([(-0.040, 0.010), (0.036, 0.010), (0.044, 0.070), (0.031, 0.091), (-0.037, 0.085), (-0.046, 0.060)],
                        radius=0.010)
    hp = G.plate('hand_plate_l', ho, pm, thick=0.008, bone='hand_l', smooth_iters=2, n_out=44,
                 profile=lambda f, uv: 0.004 * (1 - f ** 2), groove=(0.78, 0.02, 0.0012))
    objs.append(hp)
    objs.append(rivet_row('hand_rv_l', pm, [(-0.030, 0.022), (0.026, 0.022), (-0.030, 0.074), (0.026, 0.078)], 0.0085,
                          'hand_l', head='hex', r=0.0028))
    pk = plane_mapper(hull_hand, hw + Zh * 0.06, Xh, Yh, -Zh, 0.011)
    ko = G.outline_poly([(-0.044, 0.079), (0.037, 0.085), (0.037, 0.099), (-0.044, 0.093)], radius=0.005)
    objs.append(G.plate('knuckle_l', ko, pk, thick=0.009, bone='hand_l', smooth_iters=1, n_out=32,
                        profile=lambda f, uv: 0.002 * (1 - f ** 2)))
    for f in ('index', 'middle', 'ring', 'pinky', 'thumb'):
        for i in range(3):
            nm = f'{f}_0{i + 1}_l'
            a, Xb, Yb, Zb, lb = frame_of(B, nm)
            if f == 'thumb' and i == 0: continue
            mp = plane_mapper(hull_hand, a + Zb * 0.04, Xb, Yb, -Zb, 0.0025)
            w = 0.0105 if f != 'pinky' else 0.009
            if f == 'thumb': w = 0.012
            L0, L1 = 0.004, lb - (0.004 if i < 2 else 0.002)
            fo = G.outline_poly([(-w, L0), (w, L0), (w * 0.9, L1), (-w * 0.9, L1)], radius=0.004)
            objs.append(G.plate(f'fplate_{nm}', fo, mp, thick=0.0038, bone=nm, rings=(0.0, 0.5, 0.85, 1.0), n_out=24,
                                chamfer=0.0012, profile=lambda f_, uv: 0.002 * (1 - f_ ** 2)))
    # cuff (flared ring over wrist, on hand bone)
    Mcuff = G.frame_matrix(hw - Yh * 0.008, x=Xh, z=Yh)
    cuff = G.lathe('cuff_l', [(0.039, -0.036), (0.044, -0.034), (0.045, -0.012), (0.042, 0.006), (0.037, 0.008),
                              (0.034, 0.004), (0.034, -0.036)], seg=28, mat='M_ArmorPlate', M=Mcuff, cap0=False, cap1=False)
    cuff.data.transform(Mcuff.inverted())
    cuff.data.transform(Matrix.Diagonal((1.0, 0.78, 1.0, 1.0)))
    cuff.data.transform(Mcuff)
    objs.append(G.set_bone(cuff, 'hand_l'))
    return objs


# =============================================================================================== legs
def build_leg(B, hull):
    objs = []
    hip, Xt, Yt, Zt, lt = frame_of(B, 'thigh_l')
    kn, Xc, Yc, Zc, lc = frame_of(B, 'calf_l')
    lat = np.array([1.0, 0, 0])
    lh = limb_hull(hull, 'l', 'leg')
    # thigh front plate (two-part: upper cuisse + lower lame)
    mp = limb_mapper(lh, hip, kn, Zt, 0.021, R0=0.075, flip=True, rmax=0.14)
    # (lateral edge stops ~47 deg round from the front so it never slides under the tasset)
    th = G.outline_poly([(-0.064, 0.125), (0.062, 0.117), (0.058, 0.300), (-0.058, 0.305)], radius=0.018)
    objs.append(G.plate('thigh_plate_l', th, mp, thick=0.011, bone='thigh_l', smooth_iters=4, n_out=60,
                        groove=(0.82, 0.012, 0.0018), profile=lambda f, uv: 0.006 * (1 - f ** 2), rim_roll=0.0016))
    objs.append(rivet_row('thigh_rv_l', mp, [(s, 0.140) for s in lin(-0.045, 0.046, 5)], 0.0115, 'thigh_l'))
    mpl = limb_mapper(lh, hip, kn, Zt, 0.017, R0=0.075, flip=True, rmax=0.13)
    tl = G.outline_poly([(-0.056, 0.292), (0.074, 0.292), (0.064, 0.385), (0.006, 0.398), (-0.050, 0.385)], radius=0.016)
    objs.append(G.plate('thigh_lame_l', tl, mpl, thick=0.010, bone='thigh_l', smooth_iters=3, n_out=52,
                        rim_roll=0.0016, profile=lambda f, uv: 0.003 * (1 - f ** 2)))
    # outer thigh / hip tasset (hangs from belt) + hazard-free stencil
    mp2 = limb_mapper(lh, hip, kn, lat, 0.028, R0=0.075, rmax=0.15)
    # u > 0 = front: the plate sits on the outer / rear-outer thigh (front edge ~32 deg from lateral) so that it neither
    # overlaps the cuisse nor lifts its front corner into the belt when the hip flexes
    ts = G.outline_poly([(-0.080, 0.036), (0.042, 0.036), (0.040, 0.198), (-0.020, 0.218), (-0.072, 0.192)], radius=0.018)
    objs.append(G.plate('tasset_l', ts, mp2, thick=0.010, bone='tasset_l', smooth_iters=4, n_out=56, rim_roll=0.0018,
                        groove=(0.8, 0.012, 0.0016)))
    objs.append(rivet_row('tasset_rv_l', mp2, [(s, 0.054) for s in lin(-0.064, 0.024, 3)], 0.0105, 'tasset_l', head='hex',
                          r=0.0038))
    # knee cop
    km = sphere_mapper(lh, kn, Zc, -Yc, 0.011, R0=0.085, rmax=0.11)
    ko = G.outline_superellipse(0.112, 0.124, n=2.3, pts=52, cy=0.006)
    # upper half flares outward so the cop rides over the thigh lame's lower edge (poleyn over cuisse)
    objs.append(G.plate('knee_cop_l', ko, km, thick=0.012, bone='knee_l', smooth_iters=2, n_out=60,
                        profile=lambda f, uv: 0.010 * (1 - f ** 2) + 0.022 * np.clip(uv[:, 1] / 0.055, 0, 1) ** 2,
                        rim_roll=0.0022, groove=(0.7, 0.02, 0.0016)))
    objs.append(G.set_bone(G.lathe('knee_boss_l', G.chamfer_cyl(0.016, 0, 0.008, 0.0015, inner=(0.008, 0.0025)),
                                   seg=16, mat='M_ArmorMetal',
                                   M=G.frame_matrix(kn + Zc * 0.079 - Yc * 0.004, x=lat, z=Zc)), 'knee_l'))
    # shin greave
    mp = limb_mapper(lh, kn, kn + Yc * lc, Zc, 0.021, R0=0.05, rmax=0.11)
    sg = G.outline_poly([(-0.080, 0.068), (0.080, 0.068), (0.066, 0.302), (-0.066, 0.302)], radius=0.016)
    objs.append(G.plate('greave_l', sg, mp, thick=0.011, bone='calf_l', smooth_iters=3, n_out=56,
                        groove=(0.80, 0.012, 0.0018), profile=lambda f, uv: 0.005 * (1 - f ** 2), rim_roll=0.0016))
    objs.append(rivet_row('greave_rv_l', mp, [(s, 0.090) for s in (-0.058, 0.058)] + [(s, 0.282) for s in (-0.048, 0.048)],
                          0.0118, 'calf_l', head='hex', r=0.0036))
    # calf back plate
    mp = limb_mapper(lh, kn, kn + Yc * lc, -Zc, 0.018, R0=0.05, rmax=0.11)
    cb = G.outline_poly([(-0.064, 0.115), (0.064, 0.115), (0.054, 0.272), (-0.054, 0.272)], radius=0.014)
    objs.append(G.plate('calf_plate_l', cb, mp, thick=0.009, bone='calf_l', smooth_iters=3, n_out=44, rim_roll=0.0014))
    # knee bellows (behind knee, smooth)
    pts = G.bezier_pts(hip + Yt * (lt - 0.09), kn - Yt * 0.03, kn + Yc * 0.03, kn + Yc * 0.09, n=24)
    kb = G.tube('knee_bellows_l', pts, 0.056, sides=16, mat='M_SuitFabric', caps=False, ribs=(0.012, 0.0045))
    kb['skin'] = 'smooth'
    objs.append(kb)
    # ribbed undersuit sleeve on the thigh (visible at the back / inner thigh)
    sm = limb_mapper(lh, hip, kn, Zt, 0.005, R0=0.075, flip=True, rmax=0.12)
    objs.append(sleeve('thigh_ribs_l', sm, 0.0, 2 * PI * 0.075, 0.075, lt - 0.075, 14, 0.0140, 0.0032, closed=True))
    return objs


def _grid_shell(name, nu, nv, fn, mat, bone, thick, M, bev=0.0015):
    verts, faces = [], []
    for j in range(nv + 1):
        for i in range(nu + 1):
            verts.append(fn(-1 + 2 * i / nu, j / nv))
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            faces.append((a, a + 1, a + nu + 2, a + nu + 1))
    o = G.mesh(name, verts, faces, mat, True, bone)
    G.solidify(o, thick, offset=1.0)
    G.bevel_obj(o, bev, 2, angle=40)
    G.transform(o, M)
    return o


def build_boot(B):
    """Left mag-boot (heavy). foot shell + heel counter on foot_l, toe cap + toe sole on ball_l, shaft on calf_l."""
    objs = []
    an, Xf, Yf, Zf, lfoot = frame_of(B, 'foot_l')
    ball, Xb, Yb, Zb, lb = frame_of(B, 'ball_l')
    kn, Xc, Yc, Zc, lc = frame_of(B, 'calf_l')
    fwd = nz(np.array([ball[0] - an[0], ball[1] - an[1], 0]))
    side = np.cross(fwd, [0, 0, 1.0])
    lat = np.array([1.0, 0, 0])
    if side @ lat < 0: side = -side
    cx = an[0]
    yb = (ball - an) @ fwd
    Mw = G.frame_matrix((cx, an[1], 0), y=fwd, z=(0, 0, 1))
    SOLE = 0.044

    def sole_piece(name, y0, y1, bone, w0, w1, mat='M_Rubber', h=SOLE, z0=0.0, round_heel=False, round_toe=False,
                   n=10, tread=False):
        L = y1 - y0
        verts, faces = [], []
        prof = [(-1, z0), (1, z0), (1, z0 + h), (-1, z0 + h)]
        if tread:   # lugged outsole: bottom edge chamfer
            prof = [(-0.9, z0), (0.9, z0), (1, z0 + 0.006), (1, z0 + h), (-1, z0 + h), (-1, z0 + 0.006)]
        m = len(prof)
        for i in range(n + 1):
            t = i / n
            y = y0 + L * t
            w = w0 + (w1 - w0) * t
            if round_heel: w *= 0.72 + 0.28 * min(1.0, t * 3.0) ** 0.5
            if round_toe: w *= 0.55 + 0.45 * min(1.0, (1 - t) * 2.4) ** 0.5
            for (sx, zz) in prof:
                verts.append((sx * w * 0.5, y, zz))
        for i in range(n):
            for k in range(m):
                a, b = i * m + k, i * m + (k + 1) % m
                faces.append((a, a + m, b + m, b))
        faces.append(tuple(range(m))); e = n * m; faces.append(tuple(e + k for k in range(m - 1, -1, -1)))
        ob = G.mesh(name, verts, faces, mat, True, bone)
        G.bevel_obj(ob, 0.004, 2, angle=30)
        G.transform(ob, Mw)
        return ob
    objs.append(sole_piece('sole_heel_l', -0.098, yb - 0.010, 'foot_l', 0.112, 0.124, round_heel=True, tread=True,
                           z0=0.004, h=SOLE - 0.004))
    objs.append(sole_piece('sole_toe_l', yb - 0.012, yb + 0.118, 'ball_l', 0.124, 0.106, round_toe=True, tread=True,
                           z0=0.004, h=SOLE - 0.004))
    # tread lugs (transverse bars under the sole)
    lugs = []
    for k, y in enumerate(np.concatenate([np.linspace(-0.080, -0.020, 3), np.linspace(yb + 0.012, yb + 0.090, 4)])):
        bone = 'foot_l' if y < yb - 0.01 else 'ball_l'
        w = 0.100 if y < yb else 0.096 - 0.25 * max(0, y - yb - 0.05)
        lugs.append(G.box(f'lug{k}_l', (w, 0.012, 0.007), M=Mw @ Matrix.Translation((0, y, 0.0035)), bevel=0.002,
                          segs=1, mat='M_Rubber', bone=bone))
    lh = [l for l in lugs if l['bone'] == 'foot_l']; lt_ = [l for l in lugs if l['bone'] == 'ball_l']
    objs.append(G.set_bone(G.join(lh, 'lugs_heel_l'), 'foot_l'))
    objs.append(G.set_bone(G.join(lt_, 'lugs_toe_l'), 'ball_l'))
    # mag plate (metal slab proud at the sides) + coil housings on both sides
    objs.append(sole_piece('magplate_l', -0.060, yb - 0.026, 'foot_l', 0.132, 0.136, mat='M_ArmorMetal', h=0.022,
                           z0=0.010))
    for s in (-1, 1):
        prof = [(0.0, -0.040)]
        for k in range(5):
            z = -0.032 + k * 0.016
            prof += [(0.0105, z - 0.006), (0.0125, z - 0.004), (0.0125, z + 0.004), (0.0105, z + 0.006)]
        prof += [(0.0, 0.040)]
        coil = G.lathe(f'magcoil_{"o" if s > 0 else "i"}_l', [(r, z) for r, z in prof if r > 0], seg=10,
                       mat='M_ArmorMetal', cap0=True, cap1=True)
        coil.data.transform(Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0))).to_4x4())
        coil.data.transform(Mw @ Matrix.Translation((s * 0.068, (yb - 0.086) / 2 - 0.004, 0.024)))
        objs.append(G.set_bone(coil, 'foot_l'))
    # --- foot shell (dome over the instep)
    Mfs = Mw @ Matrix.Translation((0, 0, SOLE - 0.004))
    L = yb + 0.092

    def shell_fn(u, v):
        yy = -0.092 + L * v
        w = 0.066 * (1 - 0.12 * max(0.0, v - 0.6))
        hgt = 0.098 * (1 - 0.55 * v ** 1.6) * (1 - abs(u) ** 2.6) ** 0.5
        return (u * w, yy, hgt)
    objs.append(_grid_shell('foot_shell_l', 11, 11, shell_fn, 'M_ArmorPlate', 'foot_l', 0.009, Mfs))
    # instep straps (rubber) over the shell
    for k, v in enumerate((0.52, 0.72)):
        pts = []
        for i in range(17):
            u = -1 + 2 * i / 16
            x, y, z = shell_fn(u * 0.98, v)
            nrm = np.array([x / 0.066 * 0.6, 0, 1.0]); nrm /= np.linalg.norm(nrm)
            pts.append(np.array([x, y, z]) + nrm * 0.0115)
        st = G.tube(f'boot_strap{k}_l', pts, 0.0065, sides=8, mat='M_Rubber', caps=True, scale_xy=(1.6, 0.45),
                    up=(0, 1, 0))
        G.transform(st, Mfs)
        objs.append(G.set_bone(st, 'foot_l'))
        bk = G.box(f'strap_buckle{k}_l', (0.016, 0.018, 0.006), M=Mfs @ Matrix.Translation(
            (pts[13][0], pts[13][1], pts[13][2] + 0.002)) @ Matrix.Rotation(-0.5, 4, 'Y'), bevel=0.0015, segs=1,
            mat='M_ArmorMetal', bone='foot_l')
        objs.append(bk)

    # heel counter (U-shaped armor around the heel)
    def heel_fn(u, v):
        a = (u + 1) * 0.5 * PI          # 0..pi around the heel
        x = math.cos(a) * (0.078 + 0.003 * v); y = -0.030 - math.sin(a) * (0.068 + 0.003 * v)
        return (x, y, 0.006 + 0.062 * v)
    objs.append(_grid_shell('heel_counter_l', 12, 3, heel_fn, 'M_ArmorPlate', 'foot_l', 0.008, Mfs))
    # toe cap (ball) — big, rounded, with a raised bumper rim
    Mtc = Mw @ Matrix.Translation((0, 0, SOLE - 0.006))

    def toe_fn(u, v):
        yy = yb - 0.024 + 0.130 * v
        w = 0.064 * (1 - 0.42 * v ** 2)
        hgt = (0.060 - 0.022 * v ** 1.5) * (1 - abs(u) ** 2.2) ** 0.5 * (1 - v ** 6) ** 0.5
        return (u * w, yy, hgt)
    objs.append(_grid_shell('toe_cap_l', 11, 11, toe_fn, 'M_ArmorPlate', 'ball_l', 0.009, Mtc))
    # ankle hinge bosses (calf bone, so foot rotates under them)
    for s in (-1, 1):
        objs.append(G.set_bone(G.lathe(f'ankle_boss_{"o" if s > 0 else "i"}_l',
                                       [(0.030, 0), (0.032, 0.005), (0.032, 0.012), (0.024, 0.018), (0.012, 0.019),
                                        (0.008, 0.016), (0.0, 0.016)],
                                       seg=20, mat='M_ArmorMetal', M=G.frame_matrix(an + side * s * 0.058, x=fwd, z=side * s)),
                               'calf_l'))
    # boot shaft (rigid on calf): lathe around calf axis, flared cuff at top
    Ms = G.frame_matrix(an + np.array([0, 0.004, 0.0]), x=lat, z=-Yc)
    shaft = G.lathe('boot_shaft_l', [(0.068, 0.012), (0.070, 0.030), (0.068, 0.150), (0.074, 0.196), (0.078, 0.224),
                                     (0.076, 0.232), (0.066, 0.230), (0.060, 0.222)], seg=34, mat='M_ArmorPlate', M=None,
                    cap0=False, cap1=False)
    shaft.data.transform(Matrix.Diagonal((0.92, 1.08, 1.0, 1.0)))
    G.transform(shaft, Ms)
    objs.append(G.set_bone(shaft, 'calf_l'))
    for zz in (0.070, 0.140):
        st = G.lathe(f'boot_strap_{int(zz * 1000)}_l', [(0.0695, zz - 0.012), (0.0745, zz - 0.010), (0.0745, zz + 0.010),
                                                         (0.0695, zz + 0.012)], seg=34, mat='M_Rubber', cap0=False,
                     cap1=False)
        st.data.transform(Matrix.Diagonal((0.92, 1.08, 1.0, 1.0)))
        G.transform(st, Ms)
        objs.append(G.set_bone(st, 'calf_l'))
        bx = G.box(f'shaft_buckle_{int(zz * 1000)}_l', (0.020, 0.010, 0.026),
                   M=Ms @ Matrix.Translation((0.0745 * 0.92, 0.0, zz)) @ Matrix.Rotation(PI / 2, 4, 'Z'), bevel=0.002,
                   segs=1, mat='M_ArmorMetal', bone='calf_l')
        objs.append(bx)
    return objs


# =============================================================================================== belt
def build_belt(B, hull):
    objs = []
    n = 60
    zs = [1.008, 1.018, 1.062, 1.072]
    gaps = [0.014, 0.020, 0.020, 0.014]
    rings = []
    for z, g in zip(zs, gaps):
        ang = np.linspace(0, 2 * PI, n, endpoint=False)
        d = np.stack([np.sin(ang), -np.cos(ang), np.zeros(n)], 1)
        o = np.tile([0, 0.02, z], (n, 1))
        t = hull.ray(o, d, 0.012 + g, tmax=0.4)
        rings.append(o + d * t[:, None])
    verts = np.vstack(rings)
    faces = []
    for r in range(len(zs) - 1):
        for j in range(n):
            a, b = r * n + j, r * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    belt = G.mesh('belt', verts, faces, 'M_Rubber', True, 'pelvis')
    G.solidify(belt, 0.007, offset=-1)
    objs.append(belt)
    # buckle (metal) with a raised centre boss
    Mb = G.frame_matrix((0, -0.128, 1.040), x=(1, 0, 0), z=(0, -1, 0.0))
    objs.append(G.box('buckle', (0.078, 0.054, 0.016), M=Mb, bevel=0.004, mat='M_ArmorMetal', bone='pelvis'))
    objs.append(G.set_bone(G.lathe('buckle_boss', G.chamfer_cyl(0.014, 0.008, 0.014, 0.0015, inner=(0.008, 0.002)),
                                   seg=16, mat='M_ArmorMetal', M=Mb), 'pelvis'))

    def on_belt(ang_deg, lift):
        a = math.radians(ang_deg)
        d = np.array([math.sin(a), -math.cos(a), 0])
        t = hull.ray(np.array([[0, 0.02, 1.04]]), d[None], 0.034, tmax=0.4)[0]
        p = np.array([0, 0.02, 1.04]) + d * (t + lift)
        x = np.cross([0, 0, 1.0], d)
        return p, d, x
    # hard-shell utility cases on the hips (lid seam + latch), a canister on the back
    for s in (-1, 1):
        sd = 'l' if s > 0 else 'r'
        for k, (ang, (w, h, dep), zoff) in enumerate([(70, (0.070, 0.082, 0.036), -0.008), (112, (0.058, 0.070, 0.032), -0.008)]):
            p, d, x = on_belt(ang * s, dep * 0.5)
            M = G.frame_matrix(p + np.array([0, 0, zoff]), x=x, z=d)
            objs.append(G.box(f'case_{k}_{sd}', (w, h, dep), M=M, bevel=0.006, segs=2, mat='M_ArmorPlate', bone='pelvis'))
            # lid (slightly larger, top part)
            objs.append(G.box(f'case_lid_{k}_{sd}', (w + 0.004, h * 0.32, dep + 0.004),
                              M=M @ Matrix.Translation((0, h * 0.36, 0)), bevel=0.004, segs=2, mat='M_ArmorPlate',
                              bone='pelvis'))
            objs.append(G.box(f'case_latch_{k}_{sd}', (0.014, 0.020, 0.006),
                              M=M @ Matrix.Translation((0, h * 0.22, dep * 0.5 + 0.002)), bevel=0.0015, segs=1,
                              mat='M_ArmorMetal', bone='pelvis'))
    # back canister (tool roll) horizontal across the lower back
    p, d, x = on_belt(180, 0.030)
    Mk = G.frame_matrix(p + np.array([0, 0, -0.016]), x=(0, 1, 0), z=(1, 0, 0))
    objs.append(G.set_bone(G.lathe('belt_canister', [(0.0, -0.075), (0.020, -0.075), (0.024, -0.071), (0.024, -0.058),
                                                     (0.022, -0.055), (0.022, 0.055), (0.024, 0.058), (0.024, 0.071),
                                                     (0.020, 0.075), (0.0, 0.075)], seg=18, mat='M_ArmorMetal', M=Mk,
                                   cap0=False, cap1=False), 'pelvis'))
    for sx in (-1, 1):
        st = G.lathe(f'canister_strap_{sx}', [(0.0235, -0.010), (0.0265, -0.008), (0.0265, 0.008), (0.0235, 0.010)],
                     seg=18, mat='M_Rubber', cap0=False, cap1=False, M=Mk @ Matrix.Translation((0, 0, sx * 0.035)))
        objs.append(G.set_bone(st, 'pelvis'))
    # groin plate
    gm2 = cyl_mapper(hull, (0, 0.02, 0), 0.022, R0=0.12)
    go = G.outline_poly([(-0.064, 0.994), (0.064, 0.994), (0.048, 0.902), (0.0, 0.886), (-0.048, 0.902)], radius=0.012)
    objs.append(G.plate('groin_plate', go, gm2, thick=0.010, bone='pelvis', smooth_iters=3, n_out=44,
                        rim_roll=0.0016, profile=lambda f, uv: 0.004 * (1 - f ** 2)))
    # rear plate (over glutes) + stencil
    bm = cyl_mapper(hull, (0, 0.02, 0), 0.020, R0=0.12, fwd=(0, 1, 0))
    bo = G.outline_poly([(-0.125, 1.000), (0.125, 1.000), (0.105, 0.896), (-0.105, 0.896)], radius=0.016)
    rp = G.plate('rear_plate', bo, bm, thick=0.010, bone='pelvis', smooth_iters=4, n_out=56,
                 groove=(0.82, 0.012, 0.0016), rim_roll=0.0016)
    objs.append(rp)
    r_, u_ = orient_uv(bm, (0.0, 0.945), (-1, 0, 0), (0, 0, 1))
    hgt = 0.026; wid = (3 * 0.86 + 0.62) * hgt
    o = np.array([0.0, 0.938]) - r_ * wid / 2 - u_ * hgt / 2
    objs.append(G.decal('rear_stencil', rp, bm, G.stencil_quads('4-07', o, hgt, right=r_, up=u_), mat='M_ArmorAccent',
                        bone='pelvis'))
    return objs
