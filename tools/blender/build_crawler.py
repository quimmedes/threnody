"""THRENODY — Crawler generator (a mutilated human torso, carried prone, walking on its own pulled-out ribs).

    python3 tools/blender/build_crawler.py [--h 0.0025] [--tris 35800] [--leg-tris 14300] [--reuse] [--no-bake]
                                           [--out crawler.glb] [--blend out.blend]

Pipeline: numpy SDF sculpt (creature_crawler) -> narrow-band marching cubes -> two-pass decimation (body to
tris - leg-tris with the legs protected, then the rib-legs to leg-tris with the body protected) -> face materials
from group classifier SDFs (+ blood where bone leaves flesh, dried-blood rings on the rib-legs, gore in the break
pits) -> soft-ownership + heat-diffused skin weights -> teeth / sinew / viscera / skin tatters -> Mask (Cycles AO +
SDF cavity + bruising / dirt / two-state bone staining) -> armature (36 bones) + 5 clips -> checks (IK reach,
stance-foot slide, floor penetration) -> atomic publish of crawler.glb + crawler.anim.json.
"""
import sys, os, math, time, argparse, hashlib, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from common import reset_scene, bake_mask, export_glb, uv_meters, MODELS
from creature_publish import publish
from creature_sdf import mesh_sdf, leaf_distances, Noise
from creature_mesh import decimate, majority_smooth, remove_small_components
from creature_rig import (build_armature, RigMath, write_action, soft_ownership, diffuse_weights, limit_weights,
                          vertex_normals, write_anim_json, make_skinned_object, FPS)
import creature_crawler as C

GROUPS = ['skin', 'flesh', 'gore', 'bone']
GMAT = {'skin': 'M_SkinDead', 'flesh': 'M_Flesh', 'gore': 'M_Gore', 'bone': 'M_Bone'}
MATS = ['M_SkinDead', 'M_Flesh', 'M_Gore', 'M_Bone', 'M_Teeth']
CACHE = os.path.join(tempfile.gettempdir(), 'threnody_crawler_cache')


def log(*a):
    print('[crawler]', *a, flush=True)


def leg_region(V):
    return np.abs(C.REFS['leg_all'].eval(V)) < 0.003


def sculpt(h, tris, leg_tris, reuse):
    os.makedirs(CACHE, exist_ok=True)
    src = ''.join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)).read()
                  for f in ('creature_crawler.py', 'creature_sdf.py', 'creature_mesh.py'))
    key = hashlib.md5((src + f'{h}{tris}{leg_tris}').encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f'crawler_{key}.npz')
    root = C.crawler_sdf()
    if reuse and os.path.exists(path):
        d = np.load(path); log('reusing cached mesh'); return root, d['V'], d['F']
    t0 = time.time()
    V, F = mesh_sdf(root.eval, (-0.72, -0.50, -0.02), (0.72, 0.65, 0.60), h, coarse=4)
    V, F = remove_small_components(V, F, 80)
    log(f'dense {len(F)} tris ({time.time() - t0:.0f}s)')
    # two passes, so the legs keep their own budget (flat-bone edges, cracks, splinters, knots) instead of competing
    # with the skin detail: 1) the body down to its share with the legs protected, 2) the legs with the body protected
    lm = leg_region(V)
    V, F = decimate(V, F, (tris - leg_tris) + int(lm[F].any(1).sum()), protect=lm)
    lm = leg_region(V)
    log(f'body pass: {len(F)} tris ({int(lm[F].all(1).sum())} on the legs)')
    V, F = decimate(V, F, int((~lm[F]).any(1).sum()) + leg_tris, protect=~lm)
    lm = leg_region(V)
    log(f'leg pass: {len(F)} tris ({int(lm[F].all(1).sum())} on the legs)')
    np.savez(path, V=V, F=F)
    return root, V, F


def face_materials(V, F):
    Cc = V[F].mean(1)
    D = np.full((len(Cc), len(C.CLS)), 1e3)
    for j, (node, grp, bias) in enumerate(C.CLS):
        lo, hi = node.aabb
        m = np.all((Cc >= lo - 0.02) & (Cc <= hi + 0.02), axis=1)
        if m.any(): D[m, j] = np.abs(node.eval(Cc[m])) - bias
    best = np.argmin(D, axis=1)
    lab = np.array([GROUPS.index(C.CLS[j][1]) for j in best])
    lab = majority_smooth(F, lab, iters=2, n_groups=len(GROUPS))
    # bone is blood-soaked where it leaves the flesh (rib roots, muscle cuffs, joint tissue, the break): on the rib-legs
    # the edge runs out in fingers along the shaft. Under a camera light Mask grime on M_Bone only moves the bone ~1.4x
    # (the coaxial specular is albedo-independent), so the stain rings are M_Gore faces, made a matte dried crust in
    # the Mask; the break pits and marrow show gore, never a lit bone end
    nz = Noise(21)
    bo = np.nonzero(lab == GROUPS.index('bone'))[0]
    if len(bo):
        dfl = C.REFS['cuffs'].eval(Cc[bo])
        j, s, u, v = bone_local(Cc[bo])
        band = 0.005 + 0.010 * np.clip(nz.noise(Cc[bo] * 60.0) + 0.5, 0, 1)
        on = j >= 0
        fing = nz.noise(np.stack([u[on] * 140.0 + 2.3 * j[on], v[on] * 140.0, s[on] * 10.0], 1))
        band[on] = 0.006 + 0.022 * np.clip(fing + 0.40, 0, 1) ** 1.5
        lab[bo[(dfl < band) | dried_rings(Cc[bo], j, s, u, v)]] = GROUPS.index('gore')
    pit = (C.REFS['pits'].eval(Cc) < 0.0025) & (lab == GROUPS.index('bone'))
    lab[pit] = GROUPS.index('gore')
    # gristle knots: mottled, dark clotted patches over the red
    fl = np.nonzero(lab == GROUPS.index('flesh'))[0]
    if len(fl):
        kn = np.abs(C.REFS['knots'].eval(Cc[fl])) < 0.004
        clot = nz.noise(Cc[fl] * 38.0 + 4.0) + 0.5 * nz.noise(Cc[fl] * 90.0) > 0.10
        lab[fl[kn & clot]] = GROUPS.index('gore')
    return lab


def weights(root, V, F, bidx, nb):
    leaves = [lf for lf in root.leaves() if not lf.cutter and lf.tags.get('bone') in bidx]
    D = leaf_distances(leaves, V, margin=0.05)
    lb = [bidx[lf.tags['bone']] for lf in leaves]
    W = soft_ownership(D, lb, nb, sigma=0.007)
    # legs: vertices clearly on a leg segment are pinned rigid (bone does not bend)
    fixed = np.zeros(len(V), bool)
    leg_cols = [j for j, lf in enumerate(leaves) if lf.tags['bone'].startswith('leg_')]
    if leg_cols:
        Dl = D[:, leg_cols]
        jbest = np.argmin(D, axis=1)
        dmin = D[np.arange(len(V)), jbest]
        for j in leg_cols:
            sel = (jbest == j) & (dmin < 0.004)
            # keep joints soft: skip vertices near a second segment
            Dsorted = np.sort(D[sel], axis=1)
            ok = (Dsorted[:, 1] - Dsorted[:, 0]) > 0.012 if Dsorted.shape[1] > 1 else np.ones(sel.sum(), bool)
            idx = np.nonzero(sel)[0][ok]
            # different leaves of the same bone are fine
            W[idx] = 0; W[idx, lb[j]] = 1.0; fixed[idx] = True
    W = diffuse_weights(W, F, V, t=2.5, fixed=fixed)
    return W


def mask_dirt(ob, fn, seed=5):
    """Mask: B = SDF cavity + dirt/bruising (skin), staining (bone: dirty ivory, dark in cracks, brown near flesh);
    A = dark, mottled variation."""
    nz = Noise(seed); nz2 = Noise(seed + 3)
    me = ob.data
    ca = me.color_attributes.get('Mask')
    nv = len(me.vertices)
    V = np.empty(nv * 3); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
    N = np.empty(nv * 3); me.vertices.foreach_get('normal', N); N = N.reshape(-1, 3)
    col = np.empty(nv * 4, dtype=np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
    pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', pm)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
    vmat = np.full(nv, -1); vmat[lv] = np.repeat(pm, 3)[:len(lv)]
    names = [m.name for m in me.materials] + ['']
    kind = np.array(names)[vmat]
    on = np.abs(fn(V)) < 0.0025
    cav = np.zeros(nv)
    for r, w in ((0.003, 0.6), (0.010, 0.6), (0.028, 0.35)):
        d = fn(V + N * r); cav += w * np.clip((r - d) / r, 0, 1)
    cav = np.clip(cav, 0, 1) ** 0.85
    B = col[:, 2].copy()
    B[on] = np.maximum(B[on] * 0.5, cav[on])
    blot = np.clip((nz.fbm(V * 6.0, 3) + 0.08) * 2.2, 0, 1) ** 1.5
    bruise = np.clip((nz2.fbm(V * 11.0, 3) - 0.05) * 3.0, 0, 1) ** 1.2
    speck = np.clip((nz.noise(V * 40.0) - 0.25) * 2.5, 0, 1)
    low = np.clip((0.12 - V[:, 2]) / 0.12, 0, 1)
    under = np.clip((0.33 - V[:, 2]) / 0.08, 0, 1) * (np.abs(V[:, 0]) < 0.22)
    sk = kind == 'M_SkinDead'
    B[sk] = np.clip(B[sk] + 0.33 + 0.28 * blot[sk] + 0.30 * bruise[sk] + 0.12 * speck[sk] + 0.20 * under[sk], 0, 1)
    # bone: two-state, so it survives a camera light at 2-4 m (a soft all-over grime read as uniform ivory): clean ivory
    # (low B, high A) broken by dark stain rings around the shafts, blood-brown where it leaves the flesh, dark fracture
    # ends and cracks, filthy toward the floor; stains use max(), not a sum, so the clean parts stay clean
    bo = kind == 'M_Bone'
    streak = np.clip((nz.noise(V * np.array([55.0, 55.0, 9.0])) + 0.1) * 1.8, 0, 1)
    stain = np.zeros(0)
    if bo.any():
        dfl = C.REFS['cuffs'].eval(V[bo])
        near = np.clip(1 - (dfl - 0.008) / 0.024, 0, 1) ** 0.7
        band, crack, endz, other = bone_fields(V[bo])  # other: splinters, claws and the body's bones
        low6 = np.clip((0.06 - V[bo, 2]) / 0.06, 0, 1)
        stain = np.maximum.reduce([band, near, 0.9 * endz, 0.75 * low6, 0.35 * other * blot[bo]])
        B[bo] = np.clip(0.03 + 0.25 * B[bo] + 0.10 * streak[bo] * (1 - stain) + 0.97 * stain, 0, 1)
        B[bo] = np.maximum(B[bo], 0.95 * crack)
    R = col[:, 0]
    if bo.any():
        R[bo] = R[bo] * (1.0 - 0.75 * crack) * (1.0 - 0.45 * stain)
    # the dark pits at the breaks (gristle knot gaps, marrow): little light gets in (the engine's cavity occlusion
    # turns flesh / gore with R below ~0.35 near black)
    pit = np.clip(1.0 - C.REFS['pits'].eval(V) / 0.003, 0, 1) * np.isin(kind, ('M_Gore', 'M_Flesh', 'M_Bone'))
    R[:] = R * (1.0 - 0.95 * pit)
    B[:] = np.maximum(B, pit)
    # dried-blood rings on the shafts (M_Gore faces): a dark crust, not a wet gloss (R ~0.2 sets the engine's cavity
    # occlusion half on: darker, rougher)
    go = np.nonzero(kind == 'M_Gore')[0]
    if len(go):
        j, s, u, v = bone_local(V[go])
        dr = dried_rings(V[go], j, s, u, v, thr=0.20) & (C.REFS['cuffs'].eval(V[go]) > 0.006)
        R[go[dr]] = np.minimum(R[go[dr]], 0.22)
        B[go[dr]] = np.maximum(B[go[dr]], 0.5)
    col[:, 0] = R
    te = kind == 'M_Teeth'
    B[te] = np.clip(B[te] + 0.22 + 0.3 * blot[te], 0, 1)
    col[:, 2] = B
    mott = np.clip(0.5 + 0.9 * nz2.fbm(V * 4.0, 3), 0, 1)
    col[:, 3] = np.clip(0.01 + 0.10 * col[:, 3] + 0.18 * mott - 0.10 * bruise, 0, 1)  # dark, mottled variation tint
    # bone: clean ivory at the top of the engine's variation tint (x0.82..x1.12), the stains at the bottom
    if bo.any():
        mott_b = np.clip(0.5 + 1.2 * nz2.fbm(V[bo] * 7.0, 3), 0, 1)
        col[bo, 3] = np.clip((0.70 + 0.27 * mott_b) * (1 - stain) + 0.04 * stain, 0.02, 0.97)
    col[:, 3] = np.where(pit > 0.5, np.minimum(col[:, 3], 0.05), col[:, 3])
    col[te, 0] = np.maximum(col[te, 0], 0.45)
    ca.data.foreach_set('color', col.ravel())


def bone_local(P, reach=0.004):
    """Nearest rib-leg bone piece within reach, per point: piece index (-1: none), arc length s along it and the
    section coordinates u (across the flat), v (through the thickness)."""
    j = np.full(len(P), -1); best = np.full(len(P), reach)
    s = np.zeros(len(P)); u = np.zeros(len(P)); v = np.zeros(len(P))
    for k, sb in enumerate(C.REFS['leg_bones']):
        lo, hi = sb.aabb
        m = np.nonzero(np.all((P >= lo) & (P <= hi), axis=1))[0]
        if not len(m): continue
        d = np.abs(sb.eval(P[m]))
        ok = d < best[m]
        if not ok.any(): continue
        m = m[ok]; best[m] = d[ok]; j[m] = k
        _, s[m], u[m], v[m] = sb.local(P[m])
    return j, s, u, v


def dried_rings(P, j, s, u, v, seed=29, thr=0.24):
    """Dried-blood rings around the rib-leg shafts (bool per point, from bone_local): sparse along each piece, about
    2-4 cm wide, ragged edges."""
    nzr = Noise(seed)
    out = np.zeros(len(P), bool)
    on = j >= 0
    if on.any():
        jj = j[on].astype(float)
        n1 = nzr.noise(np.stack([s[on] * 9.0 + 3.1 * jj, 0.53 * jj, u[on] * 4.0], 1))
        n2 = nzr.noise(np.stack([s[on] * 34.0 + 1.7 * jj, v[on] * 40.0, u[on] * 40.0], 1))
        out[on] = n1 + 0.30 * n2 > thr
    return out


def bone_fields(Vb, seed=17):
    """Per bone vertex: stain bands around the shaft (0..1, varying along each piece's length), crack proximity (0..1)
    and closeness to a fracture end (0..1), from the nearest rib-leg bone piece."""
    nzb = Noise(seed)
    j, s, u, v = bone_local(Vb)
    band = np.zeros(len(Vb)); crack = np.zeros(len(Vb)); endz = np.zeros(len(Vb))
    for k, sb in enumerate(C.REFS['leg_bones']):
        m = np.nonzero(j == k)[0]
        if not len(m): continue
        sm, um, vm = s[m], u[m], v[m]
        # rings: slow along the length, nearly constant across the width; the second octave rags the edges
        n1 = nzb.noise(np.stack([sm * 13.0 + 3.7 * k, np.full_like(sm, 0.31 * k), um * 10.0], 1))
        n2 = nzb.noise(np.stack([sm * 41.0 + 1.3 * k, vm * 25.0 + 5.0 + 0.7 * k, um * 20.0], 1))
        band[m] = np.clip((n1 + 0.28 * n2 - 0.01) * 5.0, 0, 1)
        crack[m] = sb.crack_amount(Vb[m])
        e = np.zeros(len(m))
        if sb.cut0 is not None: e = np.maximum(e, np.exp(-((sm - sb.cut0[0]) / 0.016) ** 2))
        if sb.cut1 is not None: e = np.maximum(e, np.exp(-((sb.cut1[0] - sm) / 0.016) ** 2))
        endz[m] = e
    return band, crack, endz, j < 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=float, default=0.0025)
    ap.add_argument('--tris', type=int, default=35800)
    ap.add_argument('--leg-tris', type=int, default=14300)
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--no-bake', action='store_true')
    ap.add_argument('--out', default=os.path.join(MODELS, 'crawler.glb'))
    ap.add_argument('--blend', default='')
    args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
    t0 = time.time()
    reset_scene()
    arm_ob = build_armature('crawler_rig', C.crawler_bones())
    rig = RigMath(arm_ob)
    assert all(p < i for i, p in enumerate(rig.parent))
    bidx = rig.idx; nb = len(rig.names)
    log('bones', nb)
    root, V, F = sculpt(args.h, args.tris, args.leg_tris, args.reuse)
    lab = face_materials(V, F)
    W = weights(root, V, F, bidx, nb)
    widx, wval = limit_weights(W, 4)
    log(f'body {len(F)} tris, materials/weights ({time.time() - t0:.0f}s)')
    parts = C.crawler_teeth(bidx) + C.crawler_strands(bidx) + C.crawler_tatters(V, F, lab, widx, wval)
    Vs = [V]; Fs = [F]; Ms = [np.array([GMAT[GROUPS[g]] for g in lab], dtype=object)]; Wi = [widx]; Wv = [wval]
    Ns = [vertex_normals(V, F)]
    off = len(V)
    for p in parts:
        Vs.append(p.V); Fs.append(p.F + off); Ms.append(np.array([p.mat] * len(p.F), dtype=object))
        Wi.append(p.widx); Wv.append(p.wval); Ns.append(vertex_normals(p.V, p.F)); off += len(p.V)
    face_mats = np.concatenate(Ms)
    used = [m for m in MATS if m in set(face_mats)]
    fm = np.array([used.index(m) for m in face_mats], dtype=np.int32)
    ob = make_skinned_object('crawler_body', np.vstack(Vs), np.vstack(Fs), fm, used, rig.names, np.vstack(Wi), np.vstack(Wv),
                             arm_ob, normals=np.vstack(Ns))
    uv_meters(ob)
    log(f'object: {len(ob.data.polygons)} tris (parts {sum(len(p.F) for p in parts)})')
    if not args.no_bake:
        bake_mask([ob], ao_samples=16, ao_distance=0.2)
    else:
        bake_mask([ob], use_cycles_ao=False)
    mask_dirt(ob, root.eval)
    log(f'mask ({time.time() - t0:.0f}s)')
    meta = build_animations(arm_ob, rig)
    floor_check(arm_ob, ob, meta)
    arm_ob.animation_data.action = None
    for pb in arm_ob.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
    bpy.context.scene.frame_set(0)
    publish(lambda path: export_glb(path, objs=[arm_ob, ob], anim=True), args.out, meta, list(meta), min_tris=20000, log=log)
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.blend)
    log(f'done in {time.time() - t0:.0f}s')


def build_animations(arm_ob, rig):
    ps = C.CrawlerPoser(rig)
    meta = {}

    def bake(name, fn, dur, loop, speed=0.0, extra=None):
        n = int(round(dur * FPS))
        Ms = []; err = 0.0; tips = []
        for f in range(n + 1):
            t = f / FPS
            if loop: t = t % dur
            P = fn(t)
            M = ps.solve(P)
            Ms.append(M)
            tp = {}
            for leg in C.LEG_NAMES:
                it = rig.i(f'leg_{leg}_tip')
                tp[leg] = rig.tail_pos(M, it)
                tg = P.get('tips', {}).get(leg)
                if tg is not None: err = max(err, float(np.linalg.norm(tp[leg] - np.asarray(tg))))
            tips.append(tp)
        write_action(arm_ob, rig, name, Ms, loop, extras={'speed': speed, 'loop': loop}, loc_bones=('pelvis',))
        m = {'duration': round(n / FPS, 4), 'loop': loop, 'speed': speed}
        if extra: m.update(extra)
        meta[name] = m
        zmin = min(min(tp[leg][2] for leg in C.LEG_NAMES) for tp in tips)
        log(f'  clip {name}: {n / FPS:.3f}s loop={loop}  max IK error {err * 1000:.1f} mm  lowest claw z {zmin * 1000:.1f} mm')
        return tips

    bake('idle', lambda t: C.clip_idle(ps, t, 3.0), 3.0, True)
    duty = C.CRAWL_DUTY
    tips = bake('crawl', lambda t: C.clip_crawl(ps, t), 10 / 30, True, speed=3.2,
                extra={'gait': 'tripod', 'duty': duty, 'legPhase': C.TRIPOD})
    # foot-slide check: a planted claw must move backward (+Y) at exactly the clip speed in root space and stay on the
    # floor, so with root motion at 3.2 m/s it is fixed on the ground
    P_ = 10 / 30; n = len(tips) - 1; worst = 0.0; zs = 0.0
    for leg in C.LEG_NAMES:
        for f in range(n):
            u0 = ((f / n) - C.TRIPOD[leg]) % 1.0; u1 = (((f + 1) / n) - C.TRIPOD[leg]) % 1.0
            if u0 < duty and u1 < duty and u1 > u0:
                vel = (tips[f + 1][leg] - tips[f][leg]) * FPS
                worst = max(worst, float(np.linalg.norm(vel - np.array([0.0, 3.2, 0.0]))))
                zs = max(zs, abs(float(tips[f][leg][2])))
    log(f'  crawl stance check: max |v_claw - (0, 3.2, 0)| = {worst:.3f} m/s, max |z| planted = {zs * 1000:.1f} mm')
    bake('attack_leap', lambda t: C.clip_attack_leap(ps, t), 1.0, False,
         extra={'hitFrames': [0.62], 'leapDistance': 3.0, 'airborne': [0.36, 0.80]})
    bake('hit_react', lambda t: C.clip_hit_react(ps, t), 0.45, False)
    bake('death', lambda t: C.clip_death(ps, t), 1.6, False)
    return meta


def floor_check(arm_ob, ob, meta, step=3):
    """Evaluate the skinned mesh through each clip: lowest vertex and how much of the body sinks below the floor."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    for name, m in meta.items():
        act = bpy.data.actions.get(name)
        if act is None: continue
        arm_ob.animation_data.action = act
        try: arm_ob.animation_data.action_slot = act.slots[0]
        except Exception: pass
        n = int(round(m['duration'] * FPS)); worst = (9.0, 0); below = 0.0
        for f in range(0, n + 1, step):
            sc.frame_set(f)
            dg.update()
            me = ob.evaluated_get(dg).to_mesh()
            co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); z = co[2::3]
            ob.evaluated_get(dg).to_mesh_clear()
            if z.min() < worst[0]: worst = (float(z.min()), f)
            below = max(below, float((z < -0.01).mean()))
        log(f'  floor {name}: lowest vertex {worst[0] * 1000:.0f} mm at frame {worst[1]}, max share below -10 mm {below * 100:.2f}%')
    arm_ob.animation_data.action = None


if __name__ == '__main__':
    main()
