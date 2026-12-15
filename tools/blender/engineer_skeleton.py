"""THRENODY engineer — skeleton definition (joint layout + bone frames).

Blender world space, meters. Character faces -Y, +X is the character's LEFT, +Z up, origin on the floor between feet.
Rest pose: A-pose (upper arms 45 deg below horizontal, 10 deg forward, elbows bent 18 deg, palms down, fingers relaxed).
Body barefoot height 1.82 m standing on a 0.035 m mag-boot sole -> top of head 1.855 m (helmet top ~1.925 m).

Bone frame convention (Blender bone axes, kept as-is in glTF/three.js):
  local +Y : along the bone (head -> tail)
  local +Z : anterior (forward) for spine/limb bones, dorsal (back of hand / nail side) for hand/fingers,
             up for foot/ball, gun-up for weapon_r
  local +X : = Y x Z, the main hinge axis (knee / elbow / finger curl)
"""
from mathutils import Vector, Matrix
import math

LIFT = 0.035          # mag-boot sole thickness
FWD = Vector((0, -1, 0))
UP = Vector((0, 0, 1))


def V(x, y, z):
    return Vector((x, y, z))


def _n(v):
    v = Vector(v)
    return v.normalized()


def rot_about(v, axis, deg):
    return Matrix.Rotation(math.radians(deg), 3, _n(axis)) @ Vector(v)


# ----------------------------------------------------------------------------------------------- joints
def build_joints():
    """Returns dict name -> (head, tail, zaxis_hint, parent). Left side (+X) built then mirrored."""
    B = {}

    def add(name, parent, head, tail, z):
        B[name] = dict(head=Vector(head), tail=Vector(tail), z=_n(z), parent=parent)

    add('root', None, V(0, 0, 0), V(0, -0.25, 0), UP)
    # torso (spine joints sit ~40% from the back of the torso)
    add('pelvis', 'root', V(0, 0.022, 1.005), V(0, 0.030, 1.098), FWD)
    add('spine_01', 'pelvis', V(0, 0.030, 1.098), V(0, 0.040, 1.222), FWD)
    add('spine_02', 'spine_01', V(0, 0.040, 1.222), V(0, 0.040, 1.352), FWD)
    add('spine_03', 'spine_02', V(0, 0.040, 1.352), V(0, 0.030, 1.540), FWD)
    # abdomen fauld helpers (children of spine_01, pivots on the torso axis at each lame's centre): their rotation is
    # 75 / 50 / 25 % of the pelvis -> chest rotation, so the three overlapping lames fan evenly instead of shearing
    for i, zc in enumerate((1.217, 1.178, 1.131)):
        add(f'fauld_{i}', 'spine_01', V(0, 0.035, zc), V(0, 0.035, zc + 0.04), FWD)
    add('neck_01', 'spine_03', V(0, 0.030, 1.548), V(0, 0.016, 1.660), FWD)
    add('head', 'neck_01', V(0, 0.016, 1.660), V(0, 0.016, 1.840), FWD)

    # ---- left arm (A-pose)
    sc = V(0.024, -0.040, 1.500)          # sternoclavicular joint
    sh = V(0.188, 0.022, 1.474)           # gleno-humeral joint centre
    add('clavicle_l', 'spine_03', sc, sh, FWD)
    d_ua = _n((math.sin(math.radians(45)), -0.10, -math.cos(math.radians(45))))
    el = sh + d_ua * 0.335
    # elbow bent 18 deg forward (towards -Y) around the hinge
    hinge = _n(d_ua.cross(FWD))  # axis about which forearm flexes forward
    d_fa = _n(Matrix.Rotation(math.radians(-18), 3, hinge) @ d_ua)
    if d_fa.y > d_ua.y:  # make sure the forearm goes forward, not back
        d_fa = _n(Matrix.Rotation(math.radians(18), 3, hinge) @ d_ua)
    wr = el + d_fa * 0.265
    add('upperarm_l', 'clavicle_l', sh, el, FWD)
    add('upperarm_twist_01_l', 'upperarm_l', sh.lerp(el, 0.5), sh.lerp(el, 0.5) + d_ua * 0.08, FWD)
    add('lowerarm_l', 'upperarm_l', el, wr, FWD)
    add('lowerarm_twist_01_l', 'lowerarm_l', el.lerp(wr, 0.6), el.lerp(wr, 0.6) + d_fa * 0.07, FWD)
    # half-angle elbow helper (carries the rigid elbow cop; rotates half the elbow flexion)
    add('elbow_l', 'lowerarm_l', el, el + d_fa * 0.06, FWD)
    # pauldron helpers (children of upperarm, at the shoulder joint): the cap follows 55 % and the lames 80 % of the
    # upper arm's motion relative to the clavicle, so the layered shells slide instead of cutting into the chest
    add('pauldron_l', 'upperarm_l', sh, sh + d_ua * 0.06, FWD)
    add('pauldron_lames_l', 'upperarm_l', sh, sh + d_ua * 0.05, FWD)

    # hand frame: Yh along forearm (wrist straight), Zh dorsal (= world up projected), Xh = Yh x Zh (thumb side, left hand)
    Yh = d_fa.copy()
    Zh = _n(UP - Yh * UP.dot(Yh))
    Xh = _n(Yh.cross(Zh))

    def hp(x, y, z):  # hand-local -> world
        return wr + Xh * x + Yh * y + Zh * z

    add('hand_l', 'lowerarm_l', wr, hp(0.004, 0.092, -0.002), Zh)
    # fingers: (mcp local pos, spread deg toward thumb, lengths)
    FING = {
        'index': ((0.026, 0.092, -0.003), 5.0, (0.046, 0.027, 0.024)),
        'middle': ((0.005, 0.096, -0.001), 0.0, (0.050, 0.031, 0.025)),
        'ring': ((-0.015, 0.091, -0.003), -6.0, (0.047, 0.029, 0.024)),
        'pinky': ((-0.033, 0.082, -0.007), -13.0, (0.037, 0.022, 0.021)),
    }
    relax = (12.0, 14.0, 9.0)  # rest curl per joint (deg)
    for fn, (mcp, spread, lens) in FING.items():
        p = hp(*mcp)
        d = _n(Matrix.Rotation(math.radians(spread), 3, Zh) @ Yh)
        # spread rotates toward +Xh (thumb side) for positive values
        if (d - Yh).dot(Xh) * spread < 0:
            d = _n(Matrix.Rotation(math.radians(-spread), 3, Zh) @ Yh)
        axis = _n(d.cross(Zh))   # curl axis (= bone X)
        z = Zh.copy()
        parent = 'hand_l'
        for i in range(3):
            d = _n(Matrix.Rotation(math.radians(-relax[i]), 3, axis) @ d)
            z = _n(Matrix.Rotation(math.radians(-relax[i]), 3, axis) @ z)
            q = p + d * lens[i]
            nm = f'{fn}_0{i + 1}_l'
            add(nm, parent, p, q, z)
            parent = nm
            p = q
    # thumb: CMC at palm base, metacarpal points forward/down-ish toward index
    p = hp(0.021, 0.024, -0.017)
    d = _n(Xh * 0.62 + Yh * 0.70 - Zh * 0.36)
    z = _n(Xh * 0.55 + Zh * 0.8 - Yh * 0.2)
    z = _n(z - d * z.dot(d))
    lens = (0.047, 0.034, 0.030)
    parent = 'hand_l'
    for i in range(3):
        axis = _n(d.cross(z))
        if i > 0:
            d = _n(Matrix.Rotation(math.radians(-10), 3, axis) @ d)
            z = _n(Matrix.Rotation(math.radians(-10), 3, axis) @ z)
        q = p + d * lens[i]
        nm = f'thumb_0{i + 1}_l'
        add(nm, parent, p, q, z)
        parent = nm
        p = q

    # ---- left leg
    hip = V(0.092, 0.012, 0.976)
    knee = V(0.100, -0.004, 0.546)
    ankle = V(0.108, 0.018, 0.110)
    ball = V(0.122, -0.128, 0.060)
    toe = V(0.128, -0.190, 0.058)
    add('thigh_l', 'pelvis', hip, knee, FWD)
    add('thigh_twist_01_l', 'thigh_l', hip.lerp(knee, 0.5), hip.lerp(knee, 0.5) + _n(knee - hip) * 0.08, FWD)
    add('calf_l', 'thigh_l', knee, ankle, FWD)
    add('foot_l', 'calf_l', ankle, ball, UP)
    # half-angle knee helper (carries the rigid knee cop; rotates half the knee flexion)
    add('knee_l', 'calf_l', knee, knee + _n(ankle - knee) * 0.06, FWD)
    # tasset helper (child of thigh, at the hip joint): follows 55 % of the thigh's swing relative to the pelvis, so the
    # hanging hip plate is pushed along by the leg instead of driving its top edge into the belt
    add('tasset_l', 'thigh_l', hip, hip + _n(knee - hip) * 0.06, FWD)
    add('ball_l', 'foot_l', ball, toe, UP)

    # ---- mirror to right side
    for nm in list(B.keys()):
        if nm.endswith('_l'):
            b = B[nm]
            mir = lambda v: Vector((-v.x, v.y, v.z))
            par = b['parent']
            if par and par.endswith('_l'):
                par = par[:-2] + '_r'
            B[nm[:-2] + '_r'] = dict(head=mir(b['head']), tail=mir(b['tail']), z=mir(b['z']), parent=par)

    # weapon socket under right hand: set later from the grip definition (placeholder)
    return B


ORDER_HINT = ['root', 'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head']


def bone_order(B):
    """Parents before children."""
    out, seen = [], set()

    def visit(n):
        if n in seen: return
        p = B[n]['parent']
        if p: visit(p)
        seen.add(n); out.append(n)
    for n in ORDER_HINT: visit(n)
    for n in sorted(B.keys()): visit(n)
    return out


def bone_matrix(head, tail, z):
    """Rest matrix (armature space) with Y along bone and Z aligned to hint (like EditBone.align_roll)."""
    y = _n(tail - head)
    zz = _n(z - y * z.dot(y))
    x = _n(y.cross(zz))
    zz = x.cross(y)
    M = Matrix((x, y, zz)).transposed().to_4x4()
    M.translation = head
    return M


def finger_names(side):
    out = []
    for f in ('thumb', 'index', 'middle', 'ring', 'pinky'):
        for i in (1, 2, 3):
            out.append(f'{f}_0{i}_{side}')
    return out
