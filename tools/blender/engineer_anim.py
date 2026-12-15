"""THRENODY engineer — procedural animation core: pose specs, FK/IK solver, gait generator, keyframe tracks, baking.

Character space = armature space: +X left, -Y forward, +Z up. Rotations given as character-axis Euler degrees
(pitch=+X tips forward, lean=+Y tips to the left, yaw=+Z turns left) applied at each joint in its rest orientation.
"""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix, Quaternion, Euler

FPS = 30


def qe(p=0.0, l=0.0, y=0.0):
    """character-axis rotation quaternion from degrees (pitch fwd, lean left, yaw left). Order: yaw * lean * pitch."""
    return (Quaternion((0, 0, 1), math.radians(y)) @ Quaternion((0, 1, 0), math.radians(l)) @
            Quaternion((1, 0, 0), math.radians(p)))


def V(*a):
    return Vector(a)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)


def lerp(a, b, t):
    return a + (b - a) * t


def mat_from(pos, q):
    M = Quaternion(q).to_matrix().to_4x4()
    M.translation = Vector(pos)
    return M


def blend_mat(A, B, t):
    pa, qa, _ = A.decompose(); pb, qb, _ = B.decompose()
    return mat_from(pa.lerp(pb, t), qa.slerp(qb, t))


# =============================================================================================== tracks
def _q_log(q):
    q = q.normalized()
    if q.w < 0: q = -q
    ang = 2 * math.acos(max(-1, min(1, q.w)))
    s = math.sqrt(max(1e-12, 1 - q.w * q.w))
    return Vector((q.x / s, q.y / s, q.z / s)) * ang if ang > 1e-9 else Vector((0, 0, 0))


def _q_exp(v):
    ang = v.length
    if ang < 1e-9: return Quaternion()
    return Quaternion(v / ang, ang)


class Track:
    """Keyed channel with Catmull-Rom interpolation. Values: float | Vector | Quaternion (log-map) | Matrix."""

    def __init__(self, keys, mode='cr'):
        self.keys = sorted(keys, key=lambda k: k[0])
        self.mode = mode
        v0 = self.keys[0][1]
        self.kind = 'f' if isinstance(v0, (int, float)) else ('q' if isinstance(v0, Quaternion) else (
            'm' if isinstance(v0, Matrix) else 'v'))
        if self.kind == 'q':
            ref = None
            vals = []
            for t, q in self.keys:
                q = q.normalized()
                if ref is not None and ref.dot(q) < 0: q = -q
                ref = q
                vals.append(_q_log(q))
            self.vals = vals
        elif self.kind == 'm':
            ps, qs = [], []
            ref = None
            for t, M in self.keys:
                p, q, _ = M.decompose()
                if ref is not None and ref.dot(q) < 0: q = -q
                ref = q
                ps.append(p.copy()); qs.append(q)
            self.ps = ps
            # rotations relative to first key for log-map interpolation
            self.q0 = qs[0]
            self.vals = [_q_log(self.q0.inverted() @ q) for q in qs]
        else:
            self.vals = [(float(v) if self.kind == 'f' else Vector(v)) for t, v in self.keys]

    @staticmethod
    def _cr(vals, ts, t, mode):
        n = len(ts)
        if t <= ts[0]: return vals[0]
        if t >= ts[-1]: return vals[-1]
        i = max(k for k in range(n - 1) if ts[k] <= t)
        t0, t1 = ts[i], ts[i + 1]
        u = (t - t0) / (t1 - t0)
        p0, p1 = vals[i], vals[i + 1]
        if mode == 'step': return p0
        if mode == 'ease':
            return p0 + (p1 - p0) * smooth(u)
        if mode == 'lin':
            return p0 + (p1 - p0) * u
        pm = vals[i - 1] if i > 0 else p0
        pn = vals[i + 2] if i + 2 < n else p1
        tm = ts[i - 1] if i > 0 else t0 - (t1 - t0)
        tn = ts[i + 2] if i + 2 < n else t1 + (t1 - t0)
        # non-uniform catmull-rom tangents (scaled to segment)
        m0 = (p1 - pm) * ((t1 - t0) / (t1 - tm))
        m1 = (pn - p0) * ((t1 - t0) / (tn - t0))
        if i == 0: m0 = m0 * 0.0
        if i + 2 >= n: m1 = m1 * 0.0
        u2, u3 = u * u, u * u * u
        return p0 * (2 * u3 - 3 * u2 + 1) + m0 * (u3 - 2 * u2 + u) + p1 * (-2 * u3 + 3 * u2) + m1 * (u3 - u2)

    def __call__(self, t):
        ts = [k[0] for k in self.keys]
        if self.kind == 'm':
            p = self._cr(self.ps, ts, t, self.mode)
            q = self.q0 @ _q_exp(self._cr(self.vals, ts, t, self.mode))
            return mat_from(p, q)
        v = self._cr(self.vals, ts, t, self.mode)
        if self.kind == 'q': return _q_exp(v)
        return v


# =============================================================================================== rig solver
class Rig:
    def __init__(self, arm_obj, grip_info):
        self.obj = arm_obj
        bones = arm_obj.data.bones
        self.names = [b.name for b in bones]
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in bones}
        self.rest = {b.name: b.matrix_local.copy() for b in bones}
        self.rrot = {n: M.to_quaternion() for n, M in self.rest.items()}
        self.rel = {}
        for n in self.names:
            p = self.parent[n]
            self.rel[n] = (self.rest[p].inverted() @ self.rest[n]) if p else self.rest[n].copy()
        self.len = {b.name: b.length for b in bones}
        self.order = []
        seen = set()

        def visit(n):
            if n in seen: return
            if self.parent[n]: visit(self.parent[n])
            seen.add(n); self.order.append(n)
        for n in self.names: visit(n)
        self.grip = grip_info  # dict with 'weapon_rel' (hand_r->weapon_r), 'hand_l_on_fg' (gun space), finger presets
        # hinge sign per chain
        self.hsign = {}
        for up, lo in [('upperarm_l', 'lowerarm_l'), ('upperarm_r', 'lowerarm_r'), ('thigh_l', 'calf_l'), ('thigh_r', 'calf_r')]:
            Y1 = self.rest[up].to_3x3().col[1]; Y2 = self.rest[lo].to_3x3().col[1]
            h = Y1.cross(Y2)
            X1 = self.rest[up].to_3x3().col[0]
            self.hsign[up] = 1.0 if h.dot(X1) >= 0 else -1.0
        # foot ground frames
        self.foot_rel = {}
        for s in 'lr':
            F = self.rest[f'foot_{s}']
            a = F.translation
            ground = Matrix.Translation((a.x, a.y, 0.0))
            self.foot_rel[s] = ground.inverted() @ F   # foot in its ground frame
            self.foot_rel[s + '_ball'] = ground.inverted() @ self.rest[f'ball_{s}']

    # ---- helpers
    def fk(self, W, n, qchar=None):
        p = self.parent[n]
        base = W[p] @ self.rel[n] if p else self.rel[n].copy()
        if qchar is not None:
            r = self.rrot[n]
            ql = r.inverted() @ qchar @ r
            base = base @ ql.to_matrix().to_4x4()
        W[n] = base
        return base

    def world_head(self, W, n):
        p = self.parent[n]
        return (W[p] @ self.rel[n]).translation if p else self.rel[n].translation

    def ik2(self, W, up, lo, end, target, pole, end_rot=None, soft=0.998):
        """Two-bone IK. target: armature-space position for end-bone head. pole: direction (world) toward which the
        middle joint points. end_rot: Quaternion world rotation of end bone (else keep FK)."""
        A = self.world_head(W, up)
        L1, L2 = self.len[up], self.len[lo]
        T = Vector(target)
        d_vec = T - A
        d = d_vec.length
        dmax = (L1 + L2) * soft
        dmin = abs(L1 - L2) + 1e-3
        dc = min(max(d, dmin), dmax)
        u = d_vec.normalized()
        p = Vector(pole) - u * Vector(pole).dot(u)
        if p.length < 1e-6:
            p = u.orthogonal()
        p.normalize()
        ca = (L1 * L1 + dc * dc - L2 * L2) / (2 * L1 * dc)
        al = math.acos(max(-1, min(1, ca)))
        E = A + (u * math.cos(al) + p * math.sin(al)) * L1
        Wp = A + u * dc
        h = p.cross(u).normalized() * self.hsign[up]
        for bn, a, b in ((up, A, E), (lo, E, Wp)):
            Y = (b - a).normalized()
            X = (h - Y * h.dot(Y)).normalized()
            Z = X.cross(Y)
            M = Matrix((X, Y, Z)).transposed().to_4x4()
            M.translation = a
            W[bn] = M
        q = end_rot if end_rot is not None else (W[lo] @ self.rel[end]).to_quaternion()
        W[end] = mat_from(Wp, q)
        return d > dmax

    def finger_pose(self, W, side, curls, spread=None):
        """curls: dict finger -> (c1,c2,c3) degrees toward palm; thumb uses (abd, c1, c2, c3) optional."""
        for f in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            c = curls.get(f, (0, 0, 0))
            for i in range(3):
                n = f'{f}_0{i + 1}_{side}'
                p = self.parent[n]
                base = W[p] @ self.rel[n]
                ang = c[i] if i < len(c) else 0
                R = Matrix.Rotation(math.radians(-ang), 4, 'X')
                if i == 0 and f == 'thumb' and len(c) > 3:
                    R = Matrix.Rotation(math.radians(c[3]), 4, 'Z') @ Matrix.Rotation(math.radians(c[4] if len(c) > 4 else 0), 4, 'Y') @ R
                if i == 0 and spread and f in spread:
                    R = Matrix.Rotation(math.radians(spread[f]), 4, 'Z') @ R
                W[n] = base @ R

    def twist(self, W, side):
        la, tw, hd = f'lowerarm_{side}', f'lowerarm_twist_01_{side}', f'hand_{side}'
        rel_now = W[la].to_quaternion().inverted() @ W[hd].to_quaternion()
        rel_rest = self.rrot[la].inverted() @ self.rrot[hd]
        d = rel_now @ rel_rest.inverted()   # hand delta in lowerarm frame
        # twist about lowerarm local Y
        tw_q = Quaternion((d.w, 0, d.y, 0)).normalized() if abs(d.w) + abs(d.y) > 1e-9 else Quaternion()
        ang = 2 * math.atan2(tw_q.y, tw_q.w)
        if ang > math.pi: ang -= 2 * math.pi
        if ang < -math.pi: ang += 2 * math.pi
        W[tw] = W[la] @ self.rel[tw] @ Matrix.Rotation(ang * 0.5, 4, 'Y')
        for n in (f'upperarm_twist_01_{side}',):
            W[n] = W[f'upperarm_{side}'] @ self.rel[n]
        W[f'thigh_twist_01_{side}'] = W[f'thigh_{side}'] @ self.rel[f'thigh_twist_01_{side}']
        # half-angle joint helpers: halfway (slerp) between the lower limb bone as carried rigidly by the upper bone at its
        # rest joint angle and the actual lower bone -> knee / elbow cops ride the joint instead of poking out
        for up, lo, hb, k in ((f'thigh_{side}', f'calf_{side}', f'knee_{side}', 0.5),
                              (f'upperarm_{side}', f'lowerarm_{side}', f'elbow_{side}', 0.5),
                              (f'clavicle_{side}', f'upperarm_{side}', f'pauldron_{side}', 0.55),
                              (f'clavicle_{side}', f'upperarm_{side}', f'pauldron_lames_{side}', 0.8),
                              ('pelvis', f'thigh_{side}', f'tasset_{side}', 0.55)):
            if hb not in self.rel: continue
            qs = (W[up] @ self.rel[lo]).to_quaternion()
            ql = W[lo].to_quaternion()
            if qs.dot(ql) < 0: ql = -ql
            M = qs.slerp(ql, k).to_matrix().to_4x4()
            M.translation = W[lo].translation
            R = self.rel[hb].copy(); R.translation = (0, 0, 0)
            W[hb] = M @ R
            W[hb].translation = (W[lo] @ self.rel[hb]).translation

    def foot_matrix(self, s, pos_xy, yaw_deg, lift=0.0, pitch_deg=0.0, pivot=(0, 0, 0), roll_deg=0.0):
        """World matrix of foot bone: ground frame at (x,y,lift) rotated yaw about Z; then pitch (+ = heel up / toes
        down) about lateral axis through `pivot` (in ground frame: y>0 back (heel), y<0 front (ball))."""
        G = Matrix.Translation((pos_xy[0], pos_xy[1], lift)) @ Matrix.Rotation(math.radians(yaw_deg), 4, 'Z')
        pv = Vector(pivot)
        R = Matrix.Translation(pv) @ Matrix.Rotation(math.radians(pitch_deg), 4, 'X') @ \
            Matrix.Rotation(math.radians(roll_deg), 4, 'Y') @ Matrix.Translation(-pv)
        return G @ R @ self.foot_rel[s]

    def ball_world_rot(self, s, yaw_deg, toe_pitch=0.0):
        G = Matrix.Rotation(math.radians(yaw_deg), 4, 'Z') @ Matrix.Rotation(math.radians(toe_pitch), 4, 'X')
        return (G @ self.foot_rel[s + '_ball']).to_quaternion()

    # ---- full pose
    def solve(self, P):
        """P: dict pose spec -> dict of armature-space matrices for every bone."""
        W = {}
        W['root'] = self.rel['root'].copy()
        # pelvis
        pr = self.rest['pelvis']
        q = P.get('pelvis_rot', Quaternion())
        M = (q.to_matrix().to_4x4() @ pr)
        M.translation = pr.translation + Vector(P.get('pelvis_off', (0, 0, 0)))
        W['pelvis'] = M
        sp = P.get('spine', [Quaternion()] * 3)
        self.fk(W, 'spine_01', sp[0]); self.fk(W, 'spine_02', sp[1]); self.fk(W, 'spine_03', sp[2])
        self.fk(W, 'neck_01', P.get('neck', Quaternion()))
        self.fk(W, 'head', P.get('head', Quaternion()))
        self.fk(W, 'clavicle_l', P.get('clav_l', Quaternion()))
        self.fk(W, 'clavicle_r', P.get('clav_r', Quaternion()))
        # gun world transform (weapon_r frame)
        if 'gun' in P and P['gun'] is not None:
            Gw = P['gun']
        else:
            Gw = W['spine_03'] @ P['gun_chest']
        # right arm to gun
        Hr = Gw @ self.grip['weapon_rel'].inverted()
        if P.get('hand_r') is not None:
            Hr = blend_mat(Hr, P['hand_r'], P.get('hand_r_w', 1.0))
        self.fk(W, 'upperarm_r'); self.fk(W, 'lowerarm_r')
        self.ik2(W, 'upperarm_r', 'lowerarm_r', 'hand_r', Hr.translation, P.get('pole_r', V(-0.6, 0.6, -0.4)),
                 end_rot=Hr.to_quaternion())
        W['weapon_r'] = W['hand_r'] @ self.rel['weapon_r'] if not P.get('gun_free') else Gw
        Gw_actual = W['weapon_r']
        # left arm to foregrip (or override)
        Hl = Gw_actual @ self.grip['hand_l_on_fg']
        if P.get('hand_l') is not None:
            Hl = blend_mat(Hl, P['hand_l'], P.get('hand_l_w', 1.0))
        self.fk(W, 'upperarm_l'); self.fk(W, 'lowerarm_l')
        self.ik2(W, 'upperarm_l', 'lowerarm_l', 'hand_l', Hl.translation, P.get('pole_l', V(0.6, 0.5, -0.5)),
                 end_rot=Hl.to_quaternion())
        # magazine
        Mg = W['weapon_r'] @ self.rel['weapon_mag']
        if P.get('mag_hand', 0.0) > 0:
            Mh = W['hand_l'] @ self.grip['mag_in_hand_l']
            Mg = blend_mat(Mg, Mh, P['mag_hand'])
        W['weapon_mag'] = Mg
        # legs
        for s in 'lr':
            Fm = P[f'foot_{s}']
            self.fk(W, f'thigh_{s}'); self.fk(W, f'calf_{s}')
            self.ik2(W, f'thigh_{s}', f'calf_{s}', f'foot_{s}', Fm.translation, P.get(f'knee_{s}', V(0, -1, 0)),
                     end_rot=Fm.to_quaternion(), soft=0.9995)
            bq = P.get(f'ball_{s}')
            base = W[f'foot_{s}'] @ self.rel[f'ball_{s}']
            W[f'ball_{s}'] = mat_from(base.translation, bq) if bq is not None else base
        # fingers
        self.finger_pose(W, 'r', P.get('fingers_r', self.grip['grip_r']))
        self.finger_pose(W, 'l', P.get('fingers_l', self.grip['grip_l']))
        for s in 'lr': self.twist(W, s)
        self.faulds(W)
        return W

    def faulds(self, W):
        """Abdomen lame helpers. The pelvis -> chest rotation (as seen in the helper's frame, Y = up the spine) is split
        into swing (bend) and twist: the lames take 75 / 50 / 25 % of the bend but only 15 / 10 / 5 % of the twist (a
        twist would slide the elliptical lames round each other and push them through). The pivot (on the torso axis at
        the lame's centre) follows spine_01, so adjacent lames only slide tangentially over each other."""
        for hb, ks, kt in (('fauld_0', 0.75, 0.15), ('fauld_1', 0.5, 0.10), ('fauld_2', 0.25, 0.05)):
            if hb not in self.rest: continue
            qa = (W['pelvis'] @ (self.rest['pelvis'].inverted() @ self.rest[hb])).to_quaternion()
            qb = (W['spine_03'] @ (self.rest['spine_03'].inverted() @ self.rest[hb])).to_quaternion()
            d = qa.inverted() @ qb
            if d.w < 0: d = -d
            tw = Quaternion((d.w, 0.0, d.y, 0.0))
            tw = tw.normalized() if tw.magnitude > 1e-9 else Quaternion()
            sw = d @ tw.inverted()
            q = qa @ Quaternion().slerp(sw, ks) @ Quaternion().slerp(tw, kt)
            M = q.to_matrix().to_4x4()
            M.translation = (W['spine_01'] @ self.rel[hb]).translation
            W[hb] = M

    def to_basis(self, W):
        out = {}
        for n in self.order:
            p = self.parent[n]
            if p:
                B = (W[p] @ self.rel[n]).inverted() @ W[n]
            else:
                B = self.rel[n].inverted() @ W[n]
            loc, q, _ = B.decompose()
            out[n] = (loc, q)
        return out


# =============================================================================================== baking
def bake_action(rig, name, pose_fn, nframes, loop, extra=None):
    """Sample pose_fn(t) for frames 0..nframes (inclusive) and write a layered action; push to NLA."""
    arm = rig.obj
    frames = []
    for f in range(nframes + 1):
        t = f / FPS
        W = rig.solve(pose_fn(t))
        frames.append(rig.to_basis(W))
    if loop:
        frames[-1] = frames[0]
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    slot = act.slots.new('OBJECT', arm.name)
    layer = act.layers.new('Layer')
    strip = layer.strips.new(type='KEYFRAME')
    cb = strip.channelbag(slot, ensure=True)
    for n in rig.order:
        locs = [fr[n][0] for fr in frames]
        qs = [fr[n][1] for fr in frames]
        for i in range(1, len(qs)):
            if qs[i].dot(qs[i - 1]) < 0: qs[i] = -qs[i]
        dp = f'pose.bones["{n}"]'
        moving = any(l.length > 1e-5 for l in locs)
        chans = [('rotation_quaternion', 4, lambda i, k: qs[i][k])]
        if moving or n in ('pelvis',):
            chans.append(('location', 3, lambda i, k: locs[i][k]))
        for path, cnt, get in chans:
            for k in range(cnt):
                fc = cb.fcurves.new(f'{dp}.{path}', index=k, group_name=n)
                fc.keyframe_points.add(len(frames))
                co = []
                for i in range(len(frames)):
                    co += [float(i), float(get(i, k))]
                fc.keyframe_points.foreach_set('co', co)
                for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'
                fc.update()
    act['duration'] = nframes / FPS
    act['loop'] = bool(loop)
    if extra:
        for k, v in extra.items(): act[k] = v
    if arm.animation_data is None: arm.animation_data_create()
    tr = arm.animation_data.nla_tracks.new(); tr.name = name
    st = tr.strips.new(name, 0, act)
    try: st.action_slot = slot
    except Exception: pass
    tr.mute = False
    return act, frames


def apply_frame(rig, basis):
    """Pose the armature with a basis dict (for previews)."""
    for n, (loc, q) in basis.items():
        pb = rig.obj.pose.bones[n]
        pb.rotation_mode = 'QUATERNION'
        pb.location = loc
        pb.rotation_quaternion = q
    bpy.context.view_layer.update()
