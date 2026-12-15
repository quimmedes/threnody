"""THRENODY — build the protagonist engineer (Mk.IV Foundry Hardsuit) + Rivet Driver.

Run:  python3 tools/blender/build_engineer.py [--no-anim] [--previews] [--quick]
Out:  public/assets/models/engineer.glb, engineer.anim.json, rivet_driver.glb, previews/engineer/*.png
Deterministic (no randomness except the seeded per-part Mask.A).
"""
import sys, os, time, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from scipy.spatial import cKDTree
import scipy.sparse as sps

import common as CM
import engineer_skeleton as SK
import engineer_body as BD
import engineer_geo as G
import engineer_armor as AR
import engineer_gear as GR
import engineer_weapon as WP
import engineer_anim as AN
import engineer_clips as CL
import engineer_mask as EM

ARGS = sys.argv[1:]
QUICK = '--quick' in ARGS
OUT_DIR = CM.MODELS
if '--out' in ARGS:
    OUT_DIR = ARGS[ARGS.index('--out') + 1]
elif '--no-anim' in ARGS:
    # never let a clip-less build land in public/assets/models (the game loads it live)
    OUT_DIR = '/tmp/claude-0/s/601066911843/scratchpad/eng/out'
os.makedirs(OUT_DIR, exist_ok=True)
PREV = os.path.join(CM.PREVIEWS, 'engineer')
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def export_atomic(final_path, anim):
    """Export to a temp file in the same folder, then atomically rename over the final file."""
    d, b = os.path.split(final_path)
    tmp = os.path.join(d, '_tmp_' + b)
    CM.export_glb(tmp, objs=None, anim=anim)
    os.replace(tmp, final_path)
    log('exported (atomic)', final_path)


def write_json_atomic(final_path, data):
    tmp = final_path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, final_path)


# =============================================================================================== grip definitions
def grip_frames():
    """Gun-space matrices: right-hand bone frame on pistol grip, left hand on foregrip/mag, weapon/mag bone frames."""
    r16 = math.radians(WP.GRIP_RAKE)
    g = Vector((0, -math.sin(r16), math.cos(r16)))           # pistol grip axis bottom->top
    Xr = -g; Zr = Vector((-1, 0, 0)); Yr = Zr.cross(Xr)        # right hand: thumb side = -X
    wr = -Yr * 0.060 + Zr * 0.030 + Xr * 0.004
    Hr = Matrix((Xr, Yr, Zr)).transposed().to_4x4(); Hr.translation = wr
    r10 = math.radians(WP.FOREGRIP_RAKE)
    f = Vector((0, math.sin(r10), math.cos(r10)))
    Xl = f; Zl = Vector((1, 0, 0)); Yl = Zl.cross(Xl)
    fg = Vector(WP.FOREGRIP)
    wl = fg - Yl * 0.058 + Zl * 0.030 - Xl * 0.004
    Hl = Matrix((Xl, Yl, Zl)).transposed().to_4x4(); Hl.translation = wl
    # left hand on drum (palm on drum's left face, fingers up over the top, thumb to rear)
    c = Vector(WP.MAG_C)
    Zm = Vector((1, 0, 0)); Ym = Vector((0, -0.25, 1)).normalized(); Xm = Ym.cross(Zm)
    wm = c + Vector((0.050, 0.012, -0.052))
    Hm = Matrix((Xm, Ym, Zm)).transposed().to_4x4(); Hm.translation = wm
    # weapon_r bone frame in gun space: Y = barrel (-Y gun), Z = up, X = -X gun
    Bg = Matrix(((-1, 0, 0), (0, -1, 0), (0, 0, 1))).to_4x4()
    Mg = Bg.copy(); Mg.translation = c
    return dict(Hr=Hr, Hl=Hl, Hm=Hm, Bg=Bg, Mg=Mg)


CLIP_NAMES = ['idle', 'idle_aim', 'walk', 'walk_b', 'walk_l', 'walk_r', 'run', 'turn_l', 'turn_r', 'fire', 'reload',
              'melee', 'stomp', 'hit_front', 'hit_back', 'death', 'interact']

GRIP_R = {'thumb': (18, 28, 22, 0, -8), 'index': (28, 42, 22), 'middle': (66, 84, 44), 'ring': (70, 84, 44),
          'pinky': (74, 80, 40)}
GRIP_L = {'thumb': (18, 30, 24, 0, -8), 'index': (58, 78, 40), 'middle': (64, 84, 44), 'ring': (68, 84, 44),
          'pinky': (72, 80, 40)}


# =============================================================================================== armature
def build_armature(B, GF):
    arm = bpy.data.armatures.new('EngineerRig')
    ob = bpy.data.objects.new('Engineer', arm)
    CM.link(ob)
    CM.activate(ob)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = {}
    for n in SK.bone_order(B):
        b = B[n]
        e = arm.edit_bones.new(n)
        e.head = b['head']; e.tail = b['tail']
        e.align_roll(b['z'])
        e.use_deform = True
        eb[n] = e
    for n in eb:
        p = B[n]['parent']
        if p: eb[n].parent = eb[p]
    # weapon socket: from rest hand_r frame and grip definition
    Mh = SK.bone_matrix(B['hand_r']['head'], B['hand_r']['tail'], B['hand_r']['z'])
    Mw = Mh @ GF['Hr'].inverted() @ GF['Bg']
    e = arm.edit_bones.new('weapon_r')
    e.head = Mw.translation; e.tail = Mw.translation + Mw.to_3x3().col[1] * 0.12
    e.align_roll(Mw.to_3x3().col[2]); e.parent = eb['hand_r']; e.use_deform = True
    Mm = Mw @ GF['Bg'].inverted() @ GF['Mg']
    e2 = arm.edit_bones.new('weapon_mag')
    e2.head = Mm.translation; e2.tail = Mm.translation + Mm.to_3x3().col[1] * 0.06
    e2.align_roll(Mm.to_3x3().col[2]); e2.parent = e; e2.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ob.pose.bones: pb.rotation_mode = 'QUATERNION'
    ob.show_in_front = True
    return ob


# =============================================================================================== weights
def chain_weights(P, chains):
    """P (N,3); chains: list of (bones[k], planes[k-1] as (point, normal, hw)). Returns dict bone -> weights (N,)."""
    out = {}
    for bones, planes in chains:
        n = len(P)
        acc = np.ones(n)
        for i, b in enumerate(bones):
            if i < len(planes):
                p, nrm, hw = planes[i]
                s = (P - np.asarray(p)) @ np.asarray(nrm)
                r = np.clip((s + hw) / (2 * hw), 0, 1); r = r * r * (3 - 2 * r)
                w = acc * (1 - r)
                acc = acc * r
            else:
                w = acc
            out[b] = out.get(b, 0) + w
    return out


def frame(B, n):
    M = SK.bone_matrix(B[n]['head'], B[n]['tail'], B[n]['z'])
    return np.array(M.translation), np.array(M.to_3x3().col[1])


def body_chains(B, side=None):
    def nrm(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
    ch = {}
    tor = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head']
    pl = []
    for b, hw in zip(tor[1:], (0.05, 0.06, 0.06, 0.03, 0.03)):
        h, y = frame(B, b); pl.append((h, y, hw))
    ch['torso'] = (tor, pl)
    for s in 'lr':
        sh, yua = frame(B, f'upperarm_{s}'); el, yfa = frame(B, f'lowerarm_{s}'); tw, ytw = frame(B, f'lowerarm_twist_01_{s}')
        wr, yh = frame(B, f'hand_{s}')
        sgn = 1 if s == 'l' else -1
        ch[f'arm_{s}'] = ([f'clavicle_{s}', f'upperarm_{s}', f'lowerarm_{s}', f'lowerarm_twist_01_{s}', f'hand_{s}'],
                          [(sh - yua * 0.025, yua, 0.035), (el, nrm(yua + yfa), 0.028), (tw, yfa, 0.05),
                           (wr, nrm(yfa + yh), 0.018)])
        hp, yt = frame(B, f'thigh_{s}'); kn, yc = frame(B, f'calf_{s}'); an, yf = frame(B, f'foot_{s}')
        ch[f'leg_{s}'] = (['pelvis', f'thigh_{s}', f'calf_{s}', f'foot_{s}'],
                          [(hp + np.array([0, 0, 0.015]), yt, 0.045), (kn, nrm(yt + yc), 0.035), (an, nrm(yc + yf), 0.02)])
    return ch


def chain_of(bone):
    if bone.startswith(('pelvis', 'spine', 'neck', 'head')): return 'torso'
    for s in 'lr':
        if bone.endswith('_' + s):
            if bone.startswith(('clavicle', 'upperarm', 'lowerarm', 'hand')): return f'arm_{s}'
            if bone.startswith(('thigh', 'calf', 'foot', 'ball')): return f'leg_{s}'
            return f'hand_{s}'
    return 'torso'


def adjacency(nv, faces):
    f = np.asarray(faces)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = sps.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    A.data[:] = 1
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    return sps.diags(1 / deg) @ A


def diffuse(Wm, An, iters, lam=0.5):
    for _ in range(iters):
        Wm = (1 - lam) * Wm + lam * (An @ Wm)
    return Wm


def finalize_weights(Wm, names, maxinf=4, floor=0.01):
    Wm = np.asarray(Wm)
    idx = np.argsort(-Wm, axis=1)[:, :maxinf]
    top = np.take_along_axis(Wm, idx, 1)
    top[top < floor] = 0
    s = top.sum(1, keepdims=True); s[s == 0] = 1
    top = top / s
    return idx, top


def body_weights(verts, faces, prims, B, names):
    d, lab = BD.sdf_eval(verts, prims, labels=True)
    lab_bone = np.array([prims[i].bone if i >= 0 else 'pelvis' for i in lab])
    chains = body_chains(B)
    W = {}
    for cname, (bones, planes) in chains.items():
        mask = np.array([chain_of(b) == cname for b in lab_bone])
        if not mask.any(): continue
        cw = chain_weights(verts[mask], [(bones, planes)])
        for b, w in cw.items():
            if b not in W: W[b] = np.zeros(len(verts))
            W[b][mask] += w
    Wm = np.zeros((len(verts), len(names)))
    for b, w in W.items(): Wm[:, names.index(b)] = w
    An = adjacency(len(verts), faces)
    Wm = diffuse(Wm, An, 30)
    return Wm


def joint_helper_weights(verts, Wm, B, names):
    """Volume-preserving outer joint corners: part of the limb weights on the outer corner of each knee (anterior)
    and elbow (posterior) moves to the half-angle helper bones knee_* / elbow_*. LBS then keeps that corner round
    instead of collapsing it, so the bellows stay seated under the rigid knee/elbow cops."""
    Wm = Wm.copy()
    for s in 'lr':
        for up, lo, tw, hb, sign, ax_r in ((f'thigh_{s}', f'calf_{s}', f'thigh_twist_01_{s}', f'knee_{s}', 1.0, 0.065),
                                           (f'upperarm_{s}', f'lowerarm_{s}', f'upperarm_twist_01_{s}', f'elbow_{s}',
                                            -1.0, 0.055)):
            if hb not in names: continue
            M = SK.bone_matrix(B[lo]['head'], B[lo]['tail'], B[lo]['z'])
            j = np.array(M.translation); y = np.array(M.to_3x3().col[1]); zf = np.array(M.to_3x3().col[2])
            d = verts - j
            a = d @ y
            z = (d @ zf) * sign
            t = np.clip((z + 0.012) / 0.034, 0, 1)
            f = np.exp(-(a / ax_r) ** 2) * t * t * (3 - 2 * t)
            cols = [names.index(n) for n in (up, lo, tw) if n in names]
            tot = Wm[:, cols].sum(1)
            Wm[:, cols] *= (1 - f)[:, None]
            Wm[:, names.index(hb)] += f * tot
    return Wm


def hand_weights(verts, faces, prims, B, side, names):
    d, lab = BD.sdf_eval(verts, prims, labels=True)
    lab_bone = [prims[i].bone if i >= 0 else f'hand_{side}' for i in lab]

    def nrm(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
    wr, yh = frame(B, f'hand_{side}')
    Wm = np.zeros((len(verts), len(names)))
    groups = {}
    for i, b in enumerate(lab_bone):
        f = b.split('_')[0]
        groups.setdefault(f if f in ('thumb', 'index', 'middle', 'ring', 'pinky') else 'hand', []).append(i)
    for f, ids in groups.items():
        ids = np.array(ids)
        Pp = verts[ids]
        if f == 'hand':
            bones = [f'lowerarm_twist_01_{side}', f'hand_{side}']
            planes = [(wr - yh * 0.012, yh, 0.016)]
        else:
            bones = [f'hand_{side}'] + [f'{f}_0{k}_{side}' for k in (1, 2, 3)]
            planes = []
            prev_y = yh
            for k in (1, 2, 3):
                h, y = frame(B, f'{f}_0{k}_{side}')
                hw = (0.012 if f == 'thumb' else 0.008) if k == 1 else (0.0055 if k == 2 else 0.0045)
                planes.append((h, nrm(prev_y + y), hw))
                prev_y = y
        cw = chain_weights(Pp, [(bones, planes)])
        for b, w in cw.items():
            Wm[ids, names.index(b)] += w
    An = adjacency(len(verts), faces)
    Wm = diffuse(Wm, An, 4)
    return Wm


def assign_groups(obj, idx, top, names):
    vgs = {}
    for vi in range(len(idx)):
        for k in range(idx.shape[1]):
            w = float(top[vi, k])
            if w <= 0: continue
            n = names[idx[vi, k]]
            if n not in vgs: vgs[n] = obj.vertex_groups.get(n) or obj.vertex_groups.new(name=n)
            vgs[n].add([vi], w, 'REPLACE')


def transfer_weights(obj, src_pts, src_W, names, k=6, fn=None):
    """IDW transfer from dense weight field; or explicit fn(pos)->dict."""
    P = np.array([v.co for v in obj.data.vertices])
    if fn is not None:
        Wm = np.zeros((len(P), len(names)))
        for i, p in enumerate(P):
            for b, w in fn(p).items(): Wm[i, names.index(b)] += w
    else:
        tree = cKDTree(src_pts)
        d, ii = tree.query(P, k=k)
        wgt = 1.0 / np.maximum(d, 1e-5) ** 2
        wgt /= wgt.sum(1, keepdims=True)
        Wm = np.einsum('nk,nkb->nb', wgt, src_W[ii])
    idx, top = finalize_weights(Wm, names)
    assign_groups(obj, idx, top, names)


def rigid(obj, bone):
    vg = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
    vg.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')


# =============================================================================================== mesh helpers
def np_mesh(name, v, f, mat):
    o = G.mesh(name, v, f, mat, True)
    return o


def decimate(o, ratio):
    m = o.modifiers.new('Dec', 'DECIMATE'); m.decimate_type = 'COLLAPSE'; m.ratio = ratio
    m.use_collapse_triangulate = True
    CM.apply_all(o)
    return o


def cut_faces(v, f, keep_vert_mask):
    kf = keep_vert_mask[f].all(1)
    f2 = f[kf]
    used = np.unique(f2)
    remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
    return v[used], remap[f2], used


def auto_sharp(o, angle=38):
    bm = bmesh.new(); bm.from_mesh(o.data)
    thr = math.radians(angle)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if e.calc_face_angle(0) > thr: e.smooth = False
        elif len(e.link_faces) != 2:
            e.smooth = False
    bm.to_mesh(o.data); bm.free()
    for p in o.data.polygons: p.use_smooth = True


# =============================================================================================== build
def build(do_anim=True, previews=False):
    CM.reset_scene()
    B = SK.build_joints()
    GF = grip_frames()
    arm = build_armature(B, GF)
    names = [b.name for b in arm.data.bones]
    log('armature', len(names), 'bones')

    # ---------------- body
    prims = BD.body_primitives(B)
    prims.append(BD.cap(B['clavicle_l']['head'], B['clavicle_l']['tail'], 0.018, 'clavicle_l', 0.02, 'clav_l'))
    prims.append(BD.cap(B['clavicle_r']['head'], B['clavicle_r']['tail'], 0.018, 'clavicle_r', 0.02, 'clav_r'))
    h = 0.0062 if QUICK else 0.0048
    v, f = BD.marching(prims, (-0.66, -0.21, 0.20), (0.66, 0.23, 1.80), h)
    f = f[:, ::-1].copy()  # outward winding
    # cut hidden regions: inside boots, neck/head (under collar+bellows+helmet), beyond wrists (gauntlet cuffs)
    keep = v[:, 2] > 0.262
    neck_axis = np.array([0, 0.03])
    rr = np.linalg.norm(v[:, :2] - neck_axis, axis=1)
    keep &= ~((v[:, 2] > 1.545) & (rr < 0.105))
    keep &= ~(v[:, 2] > 1.62)
    for s in 'lr':
        wr, yf = frame(B, f'lowerarm_{s}')
        hw_, yh = frame(B, f'hand_{s}')
        keep &= ((v - hw_) @ yh) < -0.018
    v, f, _ = cut_faces(v, f, keep)
    log('body mc', len(v), 'verts', len(f), 'tris')
    Wd = body_weights(v, f, prims, B, names)
    Wd = joint_helper_weights(v, Wd, B, names)
    body = np_mesh('Engineer_Body', v, f, 'M_SuitFabric')
    target = 10000 if QUICK else 11000
    decimate(body, min(1.0, target / len(f)))
    transfer_weights(body, v, Wd, names, k=4)
    dense_pts = [v]; dense_W = [Wd]
    log('body decimated', len(body.data.polygons))

    # ---------------- hands (glove)
    hands = []
    for s in 'lr':
        hp = BD.hand_primitives(B, s)
        lo = np.min([p.bbox[0] for p in hp], 0) - 0.01; hi = np.max([p.bbox[1] for p in hp], 0) + 0.01
        hv, hf = BD.marching(hp, lo, hi, 0.0026 if QUICK else 0.0021)
        hf = hf[:, ::-1].copy()
        Wh = hand_weights(hv, hf, hp, B, s, names)
        ho = np_mesh(f'Engineer_Hand_{s}', hv, hf, 'M_SuitFabric')
        decimate(ho, min(1.0, (2400 if QUICK else 2800) / len(hf)))
        transfer_weights(ho, hv, Wh, names, k=4)
        hands.append(ho)
        dense_pts.append(hv); dense_W.append(Wh)
    DP = np.vstack(dense_pts); DW = np.vstack(dense_W)
    log('hands done')

    # ---------------- armor & gear
    hull = AR.Hull(B, prims)
    pieces = []
    pieces += AR.build_torso(B, hull)
    arm_l = AR.build_arm(B, hull)
    arm_r = AR.mirror_all([o for o in arm_l if o.name != 'pauldron_acc_l'])
    pieces += arm_l + arm_r
    pieces.append(AR.arm_decals_r(B, hull, [o for o in arm_r if o.name == 'pauldron_0_r'][0]))
    hand_hull = AR.Hull(B, BD.hand_primitives(B, 'l'))
    hand_hull.prims = [BD.Prim(p.kind, p.args, p.bone, p.k, p.name) for p in BD.hand_primitives(B, 'l')]
    gl = AR.build_gauntlet(B, hand_hull)
    pieces += gl + AR.mirror_all(gl)
    leg_l = AR.build_leg(B, hull)
    pieces += leg_l + AR.mirror_all(leg_l)
    bt = AR.build_boot(B)
    pieces += bt + AR.mirror_all(bt)
    pieces += AR.build_belt(B, hull)
    pieces += GR.build_helmet()
    bp, cells = GR.build_backpack(hull)
    pieces += bp
    log('armor pieces', len(pieces), 'tris', G.tri_count(pieces))

    # weights for armor pieces
    def neck_fn(p):
        z = p[2]
        if z < 1.535: return {'spine_03': 1.0}
        if z < 1.575:
            u = (z - 1.535) / 0.04; return {'spine_03': 1 - u, 'neck_01': u}
        if z < 1.615:
            u = (z - 1.575) / 0.04; return {'neck_01': 1 - u, 'head': u}
        return {'head': 1.0}

    def hose_fn(p):
        # O2 hoses run from the valve ferrules (y ~0.32, rigid with the pack) forward over the shoulders to the helmet
        # ports (y ~0.09): weight along the run (back-to-front), not by height
        y = p[1]
        if y > 0.26: return {'spine_03': 1.0}
        if y > 0.18:
            u = (0.26 - y) / 0.08; return {'spine_03': 1 - u, 'neck_01': u}
        if y > 0.125:
            u = (0.18 - y) / 0.055; return {'neck_01': 1 - u, 'head': u}
        return {'head': 1.0}
    for o in pieces + cells:
        if o.get('skin') == 'smooth':
            nm = o.name
            if nm.startswith('neck_bellows'): transfer_weights(o, DP, DW, names, fn=neck_fn)
            elif nm.startswith('hose_'): transfer_weights(o, DP, DW, names, fn=hose_fn)
            else: transfer_weights(o, DP, DW, names, k=8)
        else:
            rigid(o, o['bone'])
    for o in pieces:
        if o.data.materials and o.data.materials[0].name not in ('M_SuitFabric',) and o.get('skin') != 'smooth':
            auto_sharp(o, 40)

    # ---------------- weapon
    gun_body, gun_mag = WP.build_rivet_driver('RivetDriver')
    for o in gun_body + gun_mag: auto_sharp(o, 40)
    gb = G.join(gun_body, 'RivetDriver')
    gm = G.join(gun_mag, 'RivetDriver_Mag')

    # ---------------- assemble skinned meshes
    fabric = [o for o in pieces if o.data.materials[0].name == 'M_SuitFabric']
    others = [o for o in pieces if o not in fabric]
    suit = G.join([body] + hands + fabric, 'Engineer_Suit')
    for o in cells:
        a = o.data.attributes.new('cell_id', 'FLOAT', 'POINT')
        a.data.foreach_set('value', [float(o['cell'])] * len(o.data.vertices))
    cells_o = G.join(cells, 'Engineer_SpineCells')
    armor = G.join(others, 'Engineer_Armor')
    skinned = [suit, armor, cells_o]
    for o in skinned:
        o.parent = arm
        m = o.modifiers.new('Armature', 'ARMATURE'); m.object = arm
        CM.uv_meters(o)
    log('tris suit', G.tri_count([suit]), 'armor', G.tri_count([armor]), 'cells', G.tri_count([cells_o]),
        'gun', G.tri_count([gb, gm]))

    # ---------------- place weapon (bone-parented) + empties
    bpy.context.view_layer.update()
    rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}
    Wg = rest['weapon_r'] @ GF['Bg'].inverted()      # gun space -> world (rest)
    Wmg = rest['weapon_mag'] @ GF['Mg'].inverted()
    for o in (gb, gm):
        CM.uv_meters(o)
    gb.data.transform(Wg); gm.data.transform(Wmg)
    CM.uv_meters(gb); CM.uv_meters(gm)
    gb.data.transform(Wg.inverted()); gm.data.transform(Wmg.inverted())
    # UVs computed in gun-space orientation consistent with standalone export; recompute in gun space
    for o in (gb, gm): CM.uv_meters(o)
    for o, bn, Mw in ((gb, 'weapon_r', Wg), (gm, 'weapon_mag', Wmg)):
        o.parent = arm; o.parent_type = 'BONE'; o.parent_bone = bn
        bpy.context.view_layer.update()
        o.matrix_world = Mw
    C4 = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0))).to_4x4()   # blender->three axis conversion
    empties = {}
    for nm, p in WP.gun_points().items():
        e = bpy.data.objects.new(nm, None); CM.link(e)
        e.empty_display_size = 0.03
        e.parent = arm; e.parent_type = 'BONE'; e.parent_bone = 'weapon_r'
        bpy.context.view_layer.update()
        R = Matrix.Identity(4)
        if nm == 'eject':
            vd = Vector((-1, 0, 0.35)).normalized()
            Y = -vd; Z = Vector((0, 0, 1)); Z = (Z - Y * Z.dot(Y)).normalized(); X = Y.cross(Z)
            R = Matrix((X, Y, Z)).transposed().to_4x4()
        e.matrix_world = Wg @ Matrix.Translation(p) @ R
        empties[nm] = e
    e = bpy.data.objects.new('foregrip_ik', None); CM.link(e); e.empty_display_size = 0.03
    e.parent = arm; e.parent_type = 'BONE'; e.parent_bone = 'weapon_r'
    bpy.context.view_layer.update()
    e.matrix_world = Wg @ GF['Hl'] @ C4
    empties['foregrip_ik'] = e
    bpy.context.view_layer.update()
    for nm, e in empties.items():
        log('empty', nm, tuple(round(x, 4) for x in e.matrix_world.translation))

    # ---------------- masks
    allm = skinned + [gb, gm]
    EM.bake(allm, ao_samples=16 if QUICK else 24, ao_distance=0.1, dirt={'Engineer_Suit', 'Engineer_Armor'},
            rim_wear={'Engineer_Armor'})
    # spine cells: A = (k+0.5)/10
    me = cells_o.data
    cid = np.zeros(len(me.vertices)); me.attributes['cell_id'].data.foreach_get('value', cid)
    ca = me.color_attributes['Mask']
    col = np.zeros(len(me.vertices) * 4, np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
    col[:, 3] = (cid + 0.5) / 10.0
    col[:, 0] = np.maximum(col[:, 0], 0.6)
    ca.data.foreach_set('color', col.ravel())
    me.attributes.remove(me.attributes['cell_id'])
    log('masks baked')

    # ---------------- animation
    meta = {}
    if do_anim:
        grip = dict(weapon_rel=rest['hand_r'].inverted() @ rest['weapon_r'],
                    hand_l_on_fg=GF['Bg'].inverted() @ GF['Hl'],
                    hand_l_on_mag=GF['Bg'].inverted() @ GF['Hm'],
                    mag_in_hand_l=GF['Hm'].inverted() @ GF['Mg'],
                    grip_r=GRIP_R, grip_l=GRIP_L)
        rig = AN.Rig(arm, grip)
        clips = CL.build_clips(rig, grip)
        for name, fn, nf, loop, extra in clips:
            act, frames = AN.bake_action(rig, name, fn, nf, loop, extra)
            m = dict(duration=round(nf / AN.FPS, 4), loop=loop, speed=0.0)
            for k, val in extra.items():
                if k == 'footContacts': m[k] = [val.get('l', []), val.get('r', [])]
                else: m[k] = val
            meta[name] = m
            log('clip', name, nf, 'frames')
        bpy.context.scene.frame_start = 0; bpy.context.scene.frame_end = 120
        arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0)
    # ---------------- export
    for o in bpy.data.objects:
        if o.name.startswith('_'): bpy.data.objects.remove(o, do_unlink=True)
    path = os.path.join(OUT_DIR, 'engineer.glb')
    if do_anim:
        names = sorted(a.name for a in bpy.data.actions)
        missing = [c for c in CLIP_NAMES if c not in names]
        assert not missing, f'missing clips {missing}'
    export_atomic(path, do_anim)
    if do_anim:
        write_json_atomic(os.path.join(OUT_DIR, 'engineer.anim.json'), meta)
    tris = G.tri_count(skinned + [gb, gm])
    log('engineer.glb tris', tris)
    return arm, skinned, gb, gm, meta, tris


def build_standalone_gun():
    CM.reset_scene()
    body, mag = WP.build_rivet_driver('RivetDriver')
    for o in body + mag: auto_sharp(o, 40)
    gb = G.join(body, 'RivetDriver'); gm = G.join(mag, 'RivetDriver_Mag')
    for o in (gb, gm): CM.uv_meters(o)
    EM.bake([gb, gm], ao_samples=24, ao_distance=0.1)
    gm.parent = gb
    for nm, p in WP.gun_points().items():
        e = bpy.data.objects.new(nm, None); CM.link(e); e.location = p; e.parent = gb
    for o in bpy.data.objects:
        if o.name.startswith('_'): bpy.data.objects.remove(o, do_unlink=True)
    export_atomic(os.path.join(OUT_DIR, 'rivet_driver.glb'), False)
    log('rivet_driver.glb tris', G.tri_count([gb, gm]))


def anim_dev(path):
    """Fast animation iteration: armature + clips only; dumps armature-space bone matrices per frame (npz)."""
    import json
    CM.reset_scene()
    B = SK.build_joints()
    GF = grip_frames()
    arm = build_armature(B, GF)
    rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}
    grip = dict(weapon_rel=rest['hand_r'].inverted() @ rest['weapon_r'],
                hand_l_on_fg=GF['Bg'].inverted() @ GF['Hl'],
                hand_l_on_mag=GF['Bg'].inverted() @ GF['Hm'],
                mag_in_hand_l=GF['Hm'].inverted() @ GF['Mg'],
                grip_r=GRIP_R, grip_l=GRIP_L)
    rig = AN.Rig(arm, grip)
    names = [b.name for b in arm.data.bones]
    out = {'__rest': np.array([np.array(rest[n]) for n in names])}
    meta = {}
    for name, fn, nf, loop, extra in CL.build_clips(rig, grip):
        mats = []
        for f in range(nf + 1):
            W = rig.solve(fn(f / AN.FPS))
            mats.append([np.array(W[n]) for n in names])
        out[name] = np.array(mats)
        m = dict(duration=round(nf / AN.FPS, 4), loop=loop, speed=0.0)
        m.update({k: v for k, v in extra.items() if k != 'footContacts'})
        meta[name] = m
    np.savez(path, names=np.array(names), meta=json.dumps(meta), **out)
    log('anim-dev dump', path)


if __name__ == '__main__':
    os.makedirs(PREV, exist_ok=True)
    if '--anim-dev' in ARGS:
        anim_dev(ARGS[ARGS.index('--anim-dev') + 1])
        sys.exit(0)
    build(do_anim='--no-anim' not in ARGS)
    if '--no-gun' not in ARGS:
        build_standalone_gun()
    log('done')
