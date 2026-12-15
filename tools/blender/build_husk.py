"""THRENODY — Husk generator (bipedal stalker, dismemberment-ready, rigged & animated).

    python3 tools/blender/build_husk.py [--h 0.0035] [--tris 46000] [--reuse] [--no-bake] [--preview]

Pipeline: numpy SDF anatomy sculpt (creature_husk_anatomy) -> narrow-band marching cubes -> Blender decimation ->
face materials by nearest primitive group -> soft-ownership + heat-diffused skin weights -> split into
dismemberment pieces (husk_body/head/arm_l/arm_r/leg_l/leg_r) with seamless custom normals -> gore stumps (hidden by
default) + limb-end caps -> teeth / cloth / metal / sinew parts -> Mask bake -> armature + 9 clips -> GLB + anim.json.
Deterministic (fixed seeds).
"""
import sys, os, math, time, json, argparse, hashlib, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from common import reset_scene, mat, link, activate, bake_mask, export_glb, uv_meters, MODELS, ROOT
from creature_publish import publish
from creature_sdf import mesh_sdf, leaf_distances, nrm
from creature_mesh import (fast_mesh, read_mesh, decimate, classify_faces, majority_smooth, gore_cap, boundary_loops,
                           remove_small_components)
from creature_rig import (build_armature, RigMath, write_action, soft_ownership, diffuse_weights, limit_weights,
                          cut_mesh, vertex_normals, write_anim_json, FPS)
import creature_husk_anatomy as A
import creature_husk_parts as HP
import creature_husk_anim as HA

GROUPS = ['skin', 'flesh', 'gore', 'bone']
GMAT = {'skin': 'M_SkinDead', 'flesh': 'M_Flesh', 'gore': 'M_Gore', 'bone': 'M_Bone'}
MATS = ['M_SkinDead', 'M_Flesh', 'M_Gore', 'M_Bone', 'M_Teeth', 'M_ClothTorn', 'M_BareSteel', 'M_EyeDead']
SKIN_A = 0.20  # Mask A of all dead skin, every piece: one bruise tint, no tint step at the dismemberment cuts
# Mask R/B darkening inside the face openings: (depth under the uncarved face where it starts, where it is full), m
DARK_RANGE = {'socket': (0.0025, 0.013), 'nose': (0.002, 0.012), 'mouth': (0.003, 0.012)}
LID_DARK = 0.85  # the drooping lid over the dead eye: livid, in the socket's shade
CACHE = os.path.join(tempfile.gettempdir(), 'threnody_husk_cache')


def log(*a):
    print('[husk]', *a, flush=True)


# =========================================================================================== mesh stage
def sculpt_mesh(J, h, tris, reuse):
    """Body (+ neck/maw core) and the two seed-pod head valves are meshed separately: the valves are independent
    closed shells overlapping the neck (rigid to jaw_l / jaw_r, nothing stretches when the pod opens).
    Returns root SDF, V, F, vpart (0 body, 1 left valve, 2 right valve)."""
    os.makedirs(CACHE, exist_ok=True)
    src = ''.join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)).read()
                  for f in ('creature_husk_anatomy.py', 'creature_sdf.py'))
    key = hashlib.md5((src + f'{h}{tris}').encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f'husk_{key}.npz')
    root = A.husk_sdf(J)
    if reuse and os.path.exists(path):
        d = np.load(path); log('reusing cached mesh', path)
        return root, d['V'], d['F'], d['vpart']
    t0 = time.time()
    V, F = mesh_sdf(root.eval, (-1.12, -0.42, -0.02), (1.12, 0.36, 2.07), h, coarse=4)
    V, F = remove_small_components(V, F, 60)
    hv = A.REFS['halves']
    Vh, Fh = mesh_sdf(hv.eval, (-0.13, -0.16, 1.66), (0.13, 0.14, 2.06), h * 0.85, coarse=4)
    Vh, Fh = remove_small_components(Vh, Fh, 60)
    log(f'dense mesh {len(F)} + valves {len(Fh)} tris ({time.time() - t0:.0f}s); decimating to {tris}')
    t_h = int(tris * 0.2)
    V, F = decimate(V, F, tris - t_h)
    Vh, Fh = decimate(Vh, Fh, t_h)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([Fh[:, [0, 1]], Fh[:, [1, 2]], Fh[:, [2, 0]]])
    nc, lab_c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(Vh), len(Vh))), directed=False)
    cx = np.array([Vh[lab_c == c, 0].mean() for c in range(nc)])
    vpart = np.concatenate([np.zeros(len(V), np.int64), np.where(cx[lab_c] > 0, 1, 2)])
    F = np.vstack([F, Fh + len(V)]); V = np.vstack([V, Vh])
    log(f'decimated {len(F)} tris')
    np.savez(path, V=V, F=F, vpart=vpart)
    return root, V, F, vpart


def body_materials(root, V, F):
    """Face material = group whose classifier SDF surface is nearest the face centroid."""
    C = V[F].mean(1)
    D = np.full((len(C), len(A.CLS)), 1e3)
    for j, (node, grp, bias) in enumerate(A.CLS):
        lo, hi = node.aabb
        m = np.all((C >= lo - 0.02) & (C <= hi + 0.02), axis=1)
        if m.any(): D[m, j] = np.abs(node.eval(C[m])) - bias
    best = np.argmin(D, axis=1)
    lab = np.array([GROUPS.index(A.CLS[j][1]) for j in best])
    lab = majority_smooth(F, lab, iters=2, n_groups=len(GROUPS))
    return lab


def body_weights(root, V, F, bidx, nb, vpart):
    leaves = [lf for lf in root.leaves() if not lf.cutter and lf.tags.get('bone') in bidx]
    body = vpart == 0
    D = leaf_distances(leaves, V, margin=0.06)
    for j, lf in enumerate(leaves):
        sd = lf.tags.get('side')
        if sd: D[V[:, 0] * sd < 0.0, j] = 1e3
    lb = [bidx[lf.tags['bone']] for lf in leaves]
    W = soft_ownership(D, lb, nb, sigma=0.010)
    fixed = np.zeros(len(V), bool)
    # valves: rigid
    for k, bn in ((1, 'jaw_l'), (2, 'jaw_r')):
        sel = vpart == k
        W[sel] = 0; W[sel, bidx[bn]] = 1.0; fixed[sel] = True
    # maw core surface (part of the body mesh) rigid to maw above the throat
    hreg = body & (V[:, 2] > 1.80) & (np.abs(V[:, 0]) < 0.07) & (V[:, 1] > -0.12) & (V[:, 1] < 0.08)
    idx = np.nonzero(hreg)[0]
    if len(idx):
        dc = np.abs(A.REFS['core'].eval(V[idx]))
        sel = idx[dc < 0.004]
        W[sel] = 0; W[sel, bidx['maw']] = 1.0; fixed[sel] = True
    W = diffuse_weights(W, F, V, t=4.0, fixed=fixed)
    return W


# =========================================================================================== parts / splitting
CUTS = {
    # piece: (cut bone, fraction along bone, distal bones, radius)
    'husk_arm_l': ('upperarm_l', 0.50, None, 0.075),
    'husk_arm_r': ('upperarm_r', 0.50, None, 0.075),
    'husk_leg_l': ('thigh_l', 0.42, None, 0.095),
    'husk_leg_r': ('thigh_r', 0.42, None, 0.095),
    'husk_head': ('neck_02', 0.45, None, 0.085),
}
STUMP = {'husk_arm_l': 'husk_stump_arm_l', 'husk_arm_r': 'husk_stump_arm_r', 'husk_leg_l': 'husk_stump_leg_l',
         'husk_leg_r': 'husk_stump_leg_r', 'husk_head': 'husk_stump_neck'}


def distal_bones(rig, bone):
    i = rig.i(bone)
    return set(rig.names[c] for c in rig._desc(i))


def cut_planes(rig):
    planes = {}
    for piece, (bone, frac, _, rad) in CUTS.items():
        i = rig.i(bone)
        a = rig.head[i]; b = rig.tail[i]
        c = a + (b - a) * frac
        n = nrm(b - a)
        planes[piece] = (c, n, rad, bone)
    return planes


def split_pieces(rig, V, F, fattr, vattr, Widx, Wval, planes):
    """Cut mesh at all planes and assign faces to pieces. fattr: dict name->per-face arrays; vattr: per-vertex.
    Returns dict piece -> (V, F, fattr, vattr, widx, wval) and per-piece on-cut vertex flags."""
    nb = len(rig.names)
    dom = Widx[:, 0]
    attrs = dict(vattr)
    attrs['_w'] = np.zeros((len(V), nb)); np.add.at(attrs['_w'], (np.repeat(np.arange(len(V)), Widx.shape[1]), Widx.ravel()), Wval.ravel())
    on_cut_all = np.zeros(len(V), bool)
    for piece, (c, n, rad, bone) in planes.items():
        chain = {bone} | distal_bones(rig, bone)
        par = rig.parent[rig.i(bone)]
        if par >= 0: chain.add(rig.names[par])
        chain_ids = np.array([rig.i(b) for b in chain])
        domv = np.argmax(attrs['_w'], axis=1)
        # radial distance from cut axis
        d_ax = V - c; d_ax = d_ax - np.outer(d_ax @ n, n)
        rv = np.linalg.norm(d_ax, axis=1)
        okv = np.isin(domv, chain_ids) & (rv < rad) & (np.abs((V - c) @ n) < 0.08)
        face_ok = okv[F].any(1)
        V, F, attrs, on_cut, src = cut_mesh(V, F, attrs, c, n, face_ok)
        for k in fattr: fattr[k] = fattr[k][src]
        on_cut_all = np.concatenate([on_cut_all, np.zeros(len(V) - len(on_cut_all), bool)]) | on_cut
    W = attrs.pop('_w')
    # assign faces: piece by plane side + distal membership
    nF = len(F)
    piece_of = np.array(['husk_body'] * nF, dtype=object)
    C = V[F].mean(1)
    fw = W[F].sum(1)
    fdom = np.argmax(fw, axis=1)
    for piece, (c, n, rad, bone) in planes.items():
        chain = distal_bones(rig, bone) | {bone}
        ids = np.array([rig.i(b) for b in chain])
        par = rig.parent[rig.i(bone)]
        reg_ids = np.array([rig.i(b) for b in chain] + ([par] if par >= 0 else []))
        side = (C - c) @ n > 0
        d_ax = C - c; axial = d_ax @ n; d_ax = d_ax - np.outer(axial, n)
        region = (np.linalg.norm(d_ax, axis=1) < rad * 1.3) & (np.abs(axial) < 0.10) & np.isin(fdom, reg_ids)
        member = np.where(region, side, np.isin(fdom, ids) & side)
        piece_of[member] = piece
    # re-limit weights
    widx, wval = limit_weights(W, 4)
    out = {}
    for piece in ['husk_body'] + list(planes.keys()):
        m = piece_of == piece
        sub = F[m]
        used = np.unique(sub)
        remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        out[piece] = dict(V=V[used], F=remap[sub], fattr={k: v[m] for k, v in fattr.items()},
                          vattr={k: v[used] for k, v in attrs.items()}, widx=widx[used], wval=wval[used],
                          on_cut=on_cut_all[used])
    return out


def assign_part_to_pieces(rig, part, planes):
    """Split an auxiliary Part across pieces using the same planes (cuts faces too)."""
    nb = len(rig.names)
    W = np.zeros((len(part.V), nb)); np.add.at(W, (np.repeat(np.arange(len(part.V)), part.widx.shape[1]), part.widx.ravel()), part.wval.ravel())
    V, F = part.V, part.F
    attrs = {'_w': W}
    for piece, (c, n, rad, bone) in planes.items():
        d_ax = V - c; d_ax = d_ax - np.outer(d_ax @ n, n)
        okv = (np.linalg.norm(d_ax, axis=1) < rad * 1.3)
        face_ok = okv[F].any(1)
        V, F, attrs, on_cut, src = cut_mesh(V, F, attrs, c, n, face_ok)
    W = attrs['_w']
    C = V[F].mean(1)
    fdom = np.argmax(W[F].sum(1), axis=1)
    piece_of = np.array(['husk_body'] * len(F), dtype=object)
    for piece, (c, n, rad, bone) in planes.items():
        ids = np.array([rig.i(b) for b in distal_bones(rig, bone) | {bone}])
        side = (C - c) @ n > 0
        piece_of[np.isin(fdom, ids) & side] = piece
    widx, wval = limit_weights(W, 4)
    out = {}
    for piece in set(piece_of):
        m = piece_of == piece
        sub = F[m]; used = np.unique(sub)
        remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        out[piece] = HP.Part(V[used], remap[sub], part.mat, widx[used], wval[used], part.name)
    return out


def make_stumps(rig, pieces, planes, seed=3):
    """Gore caps: body-side stump (hidden by default) + limb-end cap (inside limb piece)."""
    rng = np.random.RandomState(seed)
    stumps = {}
    caps = {}
    bone_r = {'upperarm': 0.0135, 'thigh': 0.0175, 'neck_02': 0.016}
    for piece, (c, n, rad, bone) in planes.items():
        for side_piece, normal, protrude, flip, store in (('husk_body', n, 1.0, False, stumps), (piece, -n, 0.35, False, caps)):
            P = pieces[side_piece]
            V, F = P['V'], P['F']
            loops = boundary_loops(F)
            best = None
            for lp in loops:
                pts = V[lp]
                if np.abs((pts - c) @ n).max() < 0.004 and np.linalg.norm(pts.mean(0) - c) < rad:
                    if best is None or len(lp) > len(best): best = lp
            if best is None:
                log('WARNING: no boundary loop for', piece, side_piece); continue
            loop = best
            pts = V[loop]
            # bone centre: bone axis at plane (neck: spine column sits back)
            i = rig.i(bone)
            bc = c.copy()
            if bone == 'neck_02': bc = bc + np.array([0, 0.012, 0])
            br = bone_r['neck_02' if bone == 'neck_02' else bone.split('_')[0]]
            Vc, Fc, Gc, ring = gore_cap(pts, normal, bc, br, rng, protrude=protrude,
                                        bone_len=0.035 if side_piece == 'husk_body' else 0.006,
                                        bulge=0.016 if side_piece == 'husk_body' else 0.004,
                                        lip=0.006 if side_piece == 'husk_body' else 0.001)
            # loop winding: cap must face along `normal`; gore_cap orients by normal already
            # weights: copy nearest loop vertex weights
            lw_i = P['widx'][loop]; lw_v = P['wval'][loop]
            nearest = np.argmin(((Vc[:, None, :] - pts[None, :, :]) ** 2).sum(-1), axis=1)
            widx = lw_i[nearest]; wval = lw_v[nearest]
            mats = np.array([['M_SkinDead', 'M_Flesh', 'M_Gore', 'M_Bone'][g] for g in Gc])
            store[piece] = dict(V=Vc, F=Fc, mats=mats, widx=widx, wval=wval)
    return stumps, caps


# =========================================================================================== blender objects
def sdf_cavity(fn, V, N, scales=((0.004, 0.55), (0.014, 0.6), (0.035, 0.35))):
    """Cavity (0..1) from the sculpt SDF: how much the field 'closes in' along the normal at several radii."""
    c = np.zeros(len(V))
    for r, w in scales:
        d = fn(V + N * r)
        c += w * np.clip((r - d) / r, 0.0, 1.0)
    return np.clip(c, 0.0, 1.0) ** 0.85


def stable_part_random(ob, seed=0):
    """Deterministic random value in [0,1) per loose part (common._part_random seeds from Python's salted hash(), so
    its per-part constants change from build to build). Parts are ordered by centroid, the RNG is seeded by crc32."""
    import zlib
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    me = ob.data; n = len(me.vertices)
    E = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get('vertices', E); E = E.reshape(-1, 2)
    nc, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    V = np.empty(n * 3); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
    cnt = np.maximum(np.bincount(lab, minlength=nc), 1)
    cent = np.stack([np.bincount(lab, V[:, k], minlength=nc) / cnt for k in range(3)], 1)
    order = np.lexsort((np.round(cent[:, 2], 4), np.round(cent[:, 1], 4), np.round(cent[:, 0], 4)))
    rng = np.random.RandomState((zlib.crc32(ob.name.encode()) + seed) & 0x7fffffff)
    vals = np.empty(nc); vals[order] = rng.rand(nc)
    return vals[lab]


def apply_sdf_cavity(objs, fn, J, seed=5):
    """Mask B = cavity + dirt. Cavity from the sculpt SDF (creases, rib gaps, wound edges); dirt = necrotic blotches,
    lividity toward the feet, filth on hands/feet, grimy cloth. The engine darkens/roughens albedo by B."""
    from creature_sdf import Noise
    nz = Noise(seed)
    hands = [J['wrist2_l'], J['wrist2_r']]
    for ob in objs:
        me = ob.data
        ca = me.color_attributes.get('Mask')
        if ca is None: continue
        nv = len(me.vertices)
        V = np.empty(nv * 3); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
        N = np.empty(nv * 3); me.vertices.foreach_get('normal', N); N = N.reshape(-1, 3)
        col = np.empty(nv * 4, dtype=np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
        # per-vertex material (all faces are triangles, loops in polygon order)
        pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', pm)
        lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
        vmat = np.full(nv, -1); vmat[lv] = np.repeat(pm, 3)[:len(lv)]
        names = [m.name for m in me.materials]
        kind = np.array([names[i] if i >= 0 else '' for i in range(len(names))] + [''])[vmat]
        on = np.abs(fn(V)) < 0.0025
        cav = sdf_cavity(fn, V, N)
        B = col[:, 2].copy()
        B[on] = np.maximum(B[on] * 0.5, cav[on])
        blot = np.clip((nz.fbm(V * 5.5, 3) + 0.08) * 2.2, 0, 1) ** 1.5
        speck = np.clip((nz.noise(V * 38.0) - 0.25) * 2.5, 0, 1)
        livid = np.clip((0.62 - V[:, 2]) / 0.55, 0, 1)
        dh = np.min([np.linalg.norm(V - h, axis=1) for h in hands], axis=0)
        filth = np.clip((0.20 - dh) / 0.12, 0, 1) + np.clip((0.22 - V[:, 2]) / 0.15, 0, 1)
        sk = kind == 'M_SkinDead'
        # front of the throat under the jaw: no big necrotic blotch there, so the jaw line reads against the neck
        throat = (np.clip(1 - np.abs(V[:, 0]) / 0.045, 0, 1) * np.clip((V[:, 2] - 1.56) / 0.03, 0, 1)
                  * np.clip((1.74 - V[:, 2]) / 0.03, 0, 1) * (V[:, 1] < -0.02))
        blot_s = blot * (1 - 0.85 * throat)
        B[sk] = np.clip(B[sk] + 0.30 + 0.30 * blot_s[sk] + 0.12 * speck[sk] + 0.22 * livid[sk] + 0.35 * filth[sk], 0, 1)
        B[sk] *= 1 - 0.35 * throat[sk]
        cl = kind == 'M_ClothTorn'
        B[cl] = np.clip(B[cl] + 0.45 + 0.35 * blot[cl] + 0.25 * livid[cl] + 0.15 * speck[cl], 0, 1)  # filthy, stained
        bo = (kind == 'M_Bone') | (kind == 'M_Teeth')
        B[bo] = np.clip(B[bo] + 0.10 + 0.25 * blot[bo] + 0.25 * filth[bo], 0, 1)
        col[:, 2] = B
        u = stable_part_random(ob)
        col[:, 3] = 0.06 + 0.24 * u  # per-part variation (deterministic), biased dark (necrotic)
        col[sk, 3] = SKIN_A  # all skin one tone (the engine's bruise tint is steep in A)
        col[cl, 3] = 0.01 + 0.06 * col[cl, 3] / 0.30  # cloth: darkest variation
        if 'husk_head' in ob.name:  # teeth deep in the maw: keep some indirect light
            th = kind == 'M_Teeth'
            col[th, 0] = np.maximum(col[th, 0], 0.4)
            ft = th & (V[:, 1] < -0.088) & (V[:, 2] > 1.735) & (V[:, 2] < 1.82) & (np.abs(V[:, 0]) < 0.04)  # bared face teeth
            col[ft, 0] = np.maximum(col[ft, 0], 0.55); col[ft, 2] = np.clip(0.16 + 0.22 * blot[ft] + 0.10 * speck[ft], 0, 1)
            # sockets, nasal aperture, mouth: AO and dirt fall off with depth under the uncarved face (the head before
            # the openings were cut), so the openings read as dark holes: the engine darkens albedo by (1 - R) and by B,
            # and a camera-mounted light casts no shadow there. The skin inside them bruises darker (lower A).
            oL, oR = A.REFS['outer_l'], A.REFS['outer_r']
            depth = -np.maximum(oL.eval(V), oR.eval(V))
            s = np.zeros(nv)
            for key, node in A.REFS['dark_carves']:
                d0, d1 = DARK_RANGE[key]
                near = np.clip(1.0 - np.abs(node.eval(V)) / 0.004, 0, 1)
                s = np.maximum(s, near * np.clip((depth - d0) / (d1 - d0), 0, 1) ** 0.8)
            s = np.maximum(s, LID_DARK * np.clip(1.0 - A.REFS['lid'].eval(V) / 0.004, 0, 1))  # the lid, in the socket
            dk = (s > 0) & np.isin(kind, ('M_SkinDead', 'M_Flesh', 'M_Gore'))
            col[dk, 0] = col[dk, 0] * (1.0 - 0.92 * s[dk])
            col[dk, 2] = col[dk, 2] + (1.0 - col[dk, 2]) * np.minimum(1.0, 1.6 * s[dk])
            dsk = dk & sk
            col[dsk, 3] = SKIN_A * (1.0 - 0.7 * s[dsk])
            # sunken dead eye under the lid: crusted and dull (grime also roughens it), little indirect light
            ey = kind == 'M_EyeDead'
            col[ey, 0] = 0.05 + 0.06 * blot[ey]; col[ey, 2] = 0.94 + 0.06 * blot[ey]; col[ey, 3] = 0.0
        ca.data.foreach_set('color', col.ravel())


def bake_ao_open_head(arm_ob, head_ob, rig, open_deg=55.0):
    """Re-bake AO of the head interior with the pod opened (closed-pose AO would leave the maw black)."""
    from creature_rig import E
    me = head_ob.data
    sc = bpy.context.scene
    pb = arm_ob.pose.bones
    from mathutils import Matrix
    for nm, ang in (('jaw_l', open_deg), ('jaw_r', -open_deg)):
        i = rig.i(nm)
        Rb = rig.R[i].T @ E(yaw=ang) @ rig.R[i]
        pb[nm].rotation_quaternion = Matrix(Rb.tolist()).to_quaternion()
    bpy.context.view_layer.update()
    tmp = me.color_attributes.new('_ao', 'FLOAT_COLOR', 'POINT')
    old_active = me.color_attributes.active_color_name
    me.color_attributes.active_color = tmp
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = head_ob; head_ob.select_set(True)
    bpy.ops.object.bake(type='AO', target='VERTEX_COLORS')
    ao = np.empty(len(me.vertices) * 4, dtype=np.float32); tmp.data.foreach_get('color', ao); ao = ao.reshape(-1, 4)[:, 0]
    me.color_attributes.remove(tmp)
    me.color_attributes.active_color = me.color_attributes.get('Mask')
    ca = me.color_attributes.get('Mask')
    col = np.empty(len(me.vertices) * 4, dtype=np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
    # interior verts: those on faces with flesh/gore/teeth/bone materials
    inner = np.zeros(len(me.vertices), bool)
    names = [m.name for m in me.materials]
    for p in me.polygons:
        if names[p.material_index] in ('M_Flesh', 'M_Gore', 'M_Teeth', 'M_Bone'):
            for v in p.vertices: inner[v] = True
    col[inner, 0] = np.maximum(col[inner, 0], ao[inner] * 0.9)
    ca.data.foreach_set('color', col.ravel())
    for nm in ('jaw_l', 'jaw_r'): pb[nm].rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()


def build_object(name, arm_ob, rig, V, F, face_mats, widx, wval, normals=None):
    from creature_rig import make_skinned_object
    mats_used = [m for m in MATS if m in set(face_mats)]
    fm = np.array([mats_used.index(m) for m in face_mats], dtype=np.int32)
    ob = make_skinned_object(name, V, F, fm, mats_used, rig.names, widx, wval, arm_ob, normals=normals)
    return ob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=float, default=0.0035)
    ap.add_argument('--tris', type=int, default=42000)
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--no-bake', action='store_true')
    ap.add_argument('--out', default=os.path.join(MODELS, 'husk.glb'))
    ap.add_argument('--blend', default='')
    args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
    t0 = time.time()
    reset_scene()
    J = A.husk_joints()
    arm_ob = build_armature('husk_rig', A.husk_bones(J))
    rig = RigMath(arm_ob)
    assert all(p < i for i, p in enumerate(rig.parent)), 'bones not parent-ordered'
    bidx = rig.idx; nb = len(rig.names)
    log('bones', nb)
    # ---------------- body sculpt
    root, V, F, vpart = sculpt_mesh(J, args.h, args.tris, args.reuse)
    lab = body_materials(root, V, F)
    W = body_weights(root, V, F, bidx, nb, vpart)
    widx, wval = limit_weights(W, 4)
    N = vertex_normals(V, F)
    log(f'materials/weights done ({time.time() - t0:.0f}s)')
    # ---------------- parts (built on unsplit body)
    parts = []
    parts += HP.husk_teeth(A.REFS, bidx)
    parts += HP.husk_face_teeth(A.REFS, bidx, A.REFS['gap'])
    parts += HP.husk_split_teeth(A.REFS, bidx)
    parts += HP.husk_eye(A.REFS, bidx)
    parts += HP.husk_cloth(V, F, lab, widx, wval, bidx, sdf=root.eval)
    parts += HP.husk_metal(V, F, widx, wval, bidx, J, fmat=lab)
    parts += HP.husk_strands(A.REFS, J, bidx)
    # ---------------- split into dismemberment pieces
    planes = cut_planes(rig)
    fmat = np.array([GMAT[GROUPS[g]] for g in lab], dtype=object)
    pieces = split_pieces(rig, V, F, {'mat': fmat}, {'n': N}, widx, wval, planes)
    for k, p in pieces.items():
        log(f'  piece {k}: {len(p["F"])} tris')
    stumps, caps = make_stumps(rig, pieces, planes)
    # distribute parts
    extra = {k: [] for k in pieces}
    from collections import Counter
    pc = Counter()
    for p in parts: pc[p.name.split('_')[0] + '_' + p.mat] += len(p.F)
    log('part tris:', dict(pc))
    for part in parts:
        for piece, sub in assign_part_to_pieces(rig, part, planes).items():
            extra[piece].append(sub)
    # ---------------- blender objects
    objs = []
    for piece, p in pieces.items():
        Vs = [p['V']]; Fs = [p['F']]; Ms = [p['fattr']['mat']]; Wi = [p['widx']]; Wv = [p['wval']]; Ns = [p['vattr']['n']]
        off = len(p['V'])
        for sub in extra[piece]:
            Vs.append(sub.V); Fs.append(sub.F + off); Ms.append(np.array([sub.mat] * len(sub.F), dtype=object))
            Wi.append(sub.widx); Wv.append(sub.wval); Ns.append(vertex_normals(sub.V, sub.F)); off += len(sub.V)
        if piece in caps:
            cp = caps[piece]
            Vs.append(cp['V']); Fs.append(cp['F'] + off); Ms.append(cp['mats']); Wi.append(cp['widx']); Wv.append(cp['wval'])
            Ns.append(vertex_normals(cp['V'], cp['F'])); off += len(cp['V'])
        ob = build_object(piece, arm_ob, rig, np.vstack(Vs), np.vstack(Fs), np.concatenate(Ms), np.vstack(Wi), np.vstack(Wv),
                          normals=np.vstack(Ns))
        objs.append(ob)
    stump_objs = []
    for piece, sp in stumps.items():
        ob = build_object(STUMP[piece], arm_ob, rig, sp['V'], sp['F'], sp['mats'], sp['widx'], sp['wval'],
                          normals=vertex_normals(sp['V'], sp['F']))
        ob['hiddenByDefault'] = True
        stump_objs.append(ob)
    for ob in objs + stump_objs:
        uv_meters(ob)
    tri_total = sum(len(o.data.polygons) for o in objs)
    log(f'objects built: visible tris {tri_total}, stumps {sum(len(o.data.polygons) for o in stump_objs)}')
    # ---------------- mask bake (stumps baked separately so they don't occlude the body)
    if not args.no_bake:
        for o in stump_objs: o.hide_render = True
        bake_mask(objs, ao_samples=16, ao_distance=0.25)
        for o in stump_objs: o.hide_render = False
        for o in objs: o.hide_render = True
        bake_mask(stump_objs, ao_samples=8, ao_distance=0.1)
        for o in objs: o.hide_render = False
        for o in stump_objs: o.hide_render = True
        bake_ao_open_head(arm_ob, bpy.data.objects['husk_head'], rig)
        for o in stump_objs: o.hide_render = False
    else:
        bake_mask(objs + stump_objs, use_cycles_ao=False)
    hv = A.REFS['halves']
    apply_sdf_cavity(objs, lambda P: np.minimum(root.eval(P), hv.eval(P)), J)
    for o in stump_objs:  # deterministic per-part variation on the stumps as well; the skin lip matches the body
        me = o.data
        ca = me.color_attributes.get('Mask')
        if ca is None: continue
        col = np.empty(len(me.vertices) * 4, dtype=np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
        col[:, 3] = 0.06 + 0.24 * stable_part_random(o)
        pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', pm)
        lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
        vm = np.full(len(me.vertices), -1); vm[lv] = np.repeat(pm, 3)[:len(lv)]
        names = [m.name for m in me.materials]
        col[np.array([i >= 0 and names[i] == 'M_SkinDead' for i in vm]), 3] = SKIN_A
        ca.data.foreach_set('color', col.ravel())
    log(f'mask baked ({time.time() - t0:.0f}s)')
    # ---------------- animation
    anim_meta = build_animations(arm_ob, rig, J)
    arm_ob.animation_data.action = None
    for pb in arm_ob.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
    # ---------------- export
    bpy.context.scene.frame_set(0)
    publish(lambda path: export_glb(path, objs=[arm_ob] + objs + stump_objs, anim=True), args.out, anim_meta,
            list(anim_meta), min_tris=30000, log=log)
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.blend)
    log(f'done in {time.time() - t0:.0f}s')


def build_animations(arm_ob, rig, J):
    ps = HA.HuskPoser(rig, J)
    meta = {}

    def bake(name, fn, dur, loop, speed=0.0, extras=None, contacts=None, hits=None):
        n = int(round(dur * FPS))
        Ms = []
        ps.ik_err = 0.0
        for f in range(n + 1):
            t = f / FPS
            if loop: t = t % dur
            Ms.append(ps.solve(fn(t)))
        ex = {'speed': speed, 'loop': loop}
        write_action(arm_ob, rig, name, Ms, loop, extras=ex, loc_bones=('pelvis', 'maw'))
        m = {'duration': round(n / FPS, 4), 'loop': loop, 'speed': speed}
        if contacts: m['footContacts'] = contacts
        if hits: m['hitFrames'] = hits
        meta[name] = m
        log(f'  clip {name}: {dur:.2f}s loop={loop} ik_err={ps.ik_err * 1000:.1f}mm')

    bake('idle', lambda t: HA.clip_idle(ps, t, 4.0), 4.0, True)
    wc = {}
    bake('walk', lambda t: HA.clip_walk(ps, t)[0], 1.4, True, speed=1.1, contacts=HA.clip_walk(ps, 0)[1])
    bake('run', lambda t: HA.clip_run(ps, t)[0], 19 / 30, True, speed=4.6, contacts=HA.clip_run(ps, 0)[1])
    bake('attack_swipe', lambda t: HA.clip_attack_swipe(ps, t), 1.1, False, hits=[0.47])
    bake('attack_lunge', lambda t: HA.clip_attack_lunge(ps, t), 1.4, False, hits=[0.72])
    bake('hit_react', lambda t: HA.clip_hit_react(ps, t), 0.5, False)
    bake('death', lambda t: HA.clip_death(ps, t), 2.0, False)
    bake('emerge', lambda t: HA.clip_emerge(ps, t), 2.5, False)
    bake('scream', lambda t: HA.clip_scream(ps, t), 1.8, False)
    return meta


if __name__ == '__main__':
    main()
