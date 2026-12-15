"""THRENODY engineer — the 17 gameplay clips (procedural gait + keyed action poses) built on engineer_anim.Rig."""
import math
import numpy as np
from mathutils import Vector, Matrix, Quaternion

from engineer_anim import qe, V, Track, smooth, smoother, lerp, mat_from, blend_mat, FPS

STANCE_X = 0.122       # half stance width (ankle x)
TOE_OUT = 7.0          # deg
HEEL = (0, 0.084, 0)   # heel contact pivot in foot ground frame (behind ankle; boot heel edge is at 0.088)
BALL = (0, -0.146, 0)  # ball contact pivot (ground point under the toe joint)
BALL_J = (0, -0.146, 0.060)  # toe (ball) joint itself: heel-raise about it keeps the flat toe segment planted
TOE = (0, -0.205, 0)


def step_shape(w, h, lift_pow=1.0, push=10.0, reach=4.0):
    """Single discrete step, w in [0,1] over the step window. Returns (progress, lift, pitch, pivot).
    Horizontal progress only while airborne (w 0.15..0.80) so the sole never drags; heel-up push-off about the toe
    joint, slight toes-up reach before a flat, vertical set-down."""
    w = min(max(w, 0.0), 1.0)
    prog = smoother((w - 0.15) / 0.65)
    lift = h * math.sin(math.pi * w) ** lift_pow
    if w < 0.5:
        pitch = push * math.sin(math.pi * w / 0.5); pivot = BALL_J
    else:
        pitch = -reach * math.sin(math.pi * (w - 0.5) / 0.5); pivot = HEEL
    return prog, lift, pitch, pivot


def foot_yaw(s, extra=0.0):
    return (TOE_OUT if s == 'l' else -TOE_OUT) + extra


class Base:
    """Shared poses: low-ready gun (chest relative), aim gun (world)."""

    def __init__(self, rig):
        self.rig = rig
        R = rig.rest
        # rest spine_03 world matrix
        self.sp3_rest = R['spine_03']
        # low-ready gun: grip at chest/belly height, muzzle down-left
        self.gun_low_world = self.gun_frame((-0.100, -0.272, 1.160), yaw=25, pitch=-25, roll=-12)
        self.gun_low_chest = self.sp3_rest.inverted() @ self.gun_low_world
        self.gun_aim_world = self.gun_frame((-0.112, -0.318, 1.335), yaw=4, pitch=1.5, roll=-4)

    @staticmethod
    def gun_frame(pos, yaw=0, pitch=0, roll=0):
        """weapon_r frame (bone Y = barrel). yaw left +, pitch up +, roll (cant) right-side-down +."""
        q = qe(0, 0, yaw) @ qe(-pitch, 0, 0) @ Quaternion((0, 1, 0), math.radians(roll))
        # base: bone Y = forward (-Y world), bone Z = up, bone X = Y x Z = (-1,0,0)?  -> X = -X world
        base = Matrix(((-1, 0, 0), (0, -1, 0), (0, 0, 1))).to_4x4()
        M = q.to_matrix().to_4x4() @ base
        M.translation = Vector(pos)
        return M

    def feet_idle(self, P, dx=0.0, dy=0.0):
        rig = self.rig
        P['foot_l'] = rig.foot_matrix('l', (STANCE_X + dx, 0.018 + dy), foot_yaw('l'))
        P['foot_r'] = rig.foot_matrix('r', (-STANCE_X - dx, 0.018 - dy), foot_yaw('r'))
        P['knee_l'] = V(0.12, -1, 0); P['knee_r'] = V(-0.12, -1, 0)

    def idle_pose(self, t, breathe=1.0, sway=1.0):
        P = {}
        b = math.sin(2 * math.pi * t / 4.0)          # 4 s breath
        w = math.sin(2 * math.pi * t / 8.0)          # slow weight shift (period 8 s -> use 4s loop multiples)
        P['pelvis_off'] = V(0.008 * w * sway, 0.004, -0.028 + 0.002 * b)
        P['pelvis_rot'] = qe(3.0, -0.8 * w * sway, 1.0 * w * sway)
        P['spine'] = [qe(2.0 - 0.6 * b * breathe, 0.4 * w, -0.4 * w), qe(1.5 - 0.8 * b * breathe, 0.3 * w, -0.3 * w),
                      qe(1.0 - 1.0 * b * breathe, 0, 0)]
        P['neck'] = qe(4.0 + 0.6 * b, 0, 0)
        P['head'] = qe(-4.0, 0, 1.5 * math.sin(2 * math.pi * t / 4.0 + 1.0))
        P['clav_l'] = qe(0, -0.8 * b * breathe, 0); P['clav_r'] = qe(0, 0.8 * b * breathe, 0)
        P['gun_chest'] = self.gun_low_chest
        self.feet_idle(P)
        P['pole_l'] = V(0.75, 0.35, -0.55); P['pole_r'] = V(-0.7, 0.45, -0.55)
        return P

    def aim_pose(self, t, breathe=1.0):
        P = {}
        b = math.sin(2 * math.pi * t / 3.0)
        rig = self.rig
        P['pelvis_off'] = V(0.0, 0.012, -0.040 + 0.0015 * b)
        P['pelvis_rot'] = qe(4.0, 0.0, -14.0)
        P['spine'] = [qe(2.0 - 0.4 * b * breathe, 0.0, 4.5), qe(2.0 - 0.5 * b * breathe, 0.0, 4.5),
                      qe(1.0 - 0.6 * b * breathe, 1.0, 4.5)]
        P['neck'] = qe(2.0, 0, 0)
        P['head'] = qe(4.0, -2.0, -1.0)
        P['clav_l'] = qe(0, 0, -6.0); P['clav_r'] = qe(0, 0.5, 3.0)
        g = self.gun_aim_world.copy()
        g.translation += Vector((0.0015 * math.sin(2 * math.pi * t / 3.0 + 0.4), 0, 0.002 * b))
        P['gun'] = g
        P['foot_l'] = rig.foot_matrix('l', (0.135, -0.075), 2.0)
        P['foot_r'] = rig.foot_matrix('r', (-0.115, 0.105), -26.0)
        P['knee_l'] = V(0.15, -1, 0); P['knee_r'] = V(-0.45, -1, 0)
        P['pole_l'] = V(0.55, 0.15, -0.8); P['pole_r'] = V(-0.75, 0.25, -0.55)
        return P


# =============================================================================================== gait
class Gait:
    """Periodic locomotion. Feet planted move opposite to travel at exactly `speed` (no sliding)."""

    def __init__(self, base, speed, nframes, direction=(0, -1), stance=0.6, hs_deg=14.0, to_deg=32.0, lift=0.07,
                 lift_peak=0.45, bob=0.022, bob_phase='walk', yaw_amp=4.0, roll_amp=3.0, sway=0.022, lean=3.0,
                 body_yaw=0.0, foot_yaw_follow=0.85, width=STANCE_X * 0.86, z_base=-0.045, spine_lean=2.0,
                 gun_bob=1.0, arm_pump=0.0, knee_out=0.10):
        self.b = base; self.rig = base.rig
        self.v = speed; self.N = nframes; self.T = nframes / FPS
        d = np.array(direction, float); self.d = d / np.linalg.norm(d)
        self.beta = stance; self.hs = hs_deg; self.to = to_deg; self.lift = lift; self.lift_peak = lift_peak
        self.bob = bob; self.bob_phase = bob_phase; self.yaw_amp = yaw_amp; self.roll_amp = roll_amp; self.sway = sway
        self.lean = lean; self.body_yaw = body_yaw; self.fyf = foot_yaw_follow; self.width = width; self.z_base = z_base
        self.spine_lean = spine_lean; self.gun_bob = gun_bob; self.knee_out = knee_out
        self.Ts = self.beta * self.T               # stance duration
        self.sweep = self.v * self.Ts               # distance foot travels backward while planted
        self._pelvis_z = None
        self._prep()

    def lateral(self):
        # unit perpendicular (to the left of travel direction): rotate d by +90deg: (x,y)->(-y,x)
        return np.array([-self.d[1], self.d[0]])

    def foot_state(self, s, t):
        """Returns (pos_xy (flat-reference ankle ground point), yaw, lift, pitch, pivot, toe_pitch, contact)."""
        off = 0.0 if s == 'l' else 0.5
        psi = ((t / self.T) - off) % 1.0
        side = 1.0 if s == 'l' else -1.0
        lat = self.lateral()
        # lateral lane offset: left foot on +X side of the body irrespective of direction
        lane = np.array([side * self.width, 0.018])
        yaw = foot_yaw(s) + self.body_yaw * self.fyf
        # travel axis coordinate of flat reference: +ahead
        ahead_hs = self.sweep * 0.5 + 0.06 * (self.hs / 14.0) * 0.5
        beta = self.beta
        if psi < beta:
            u = psi / beta
            a = ahead_hs - self.sweep * u
            # roll phases: heel rocker 0..0.16, flat .. 0.55, heel-off to toe-off
            if u < 0.16:
                k = smooth(u / 0.16)
                pitch = -self.hs * (1 - k); pivot = HEEL
            elif u < 0.55:
                pitch = 0.0; pivot = HEEL
            else:
                k = (u - 0.55) / 0.45
                pitch = self.to * (k ** 1.6); pivot = BALL_J
            lift = 0.0
            toe = -pitch if pivot == BALL_J else 0.0
            contact = True
        else:
            u = (psi - beta) / (1 - beta)
            a0 = ahead_hs - self.sweep; a1 = ahead_hs + 0.0
            # hermite with end tangents = -v (ground speed zero at both ends)
            Tsw = (1 - beta) * self.T
            m = -self.v * Tsw
            h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
            a = h00 * a0 + h10 * m + h01 * a1 + h11 * m
            # pitch: toe-off angle -> slightly toes up -> heel-strike toes-up
            p0, p1 = self.to, -self.hs
            k = smooth(u)
            pitch = lerp(p0, p1, k) - 10.0 * math.sin(math.pi * u) * (self.lift / 0.07) * 0.6
            # pivot blends from ball to heel
            pivot = tuple(lerp(BALL_J[i], HEEL[i], smooth(u * 1.4)) for i in range(3))
            # lift: asymmetric bump
            pk = self.lift_peak
            if u < pk: lf = math.sin(0.5 * math.pi * u / pk)
            else: lf = math.cos(0.5 * math.pi * (u - pk) / (1 - pk))
            lift = self.lift * max(lf, 0) ** 1.2
            # toes leave the floor flat (world pitch 0 == foot pitch - toe-off angle), relax to follow the foot
            toe = -self.to * (1 - smooth(u / 0.35))
            contact = False
        pos = lane + self.d * a
        return pos, yaw, lift, pitch, pivot, toe, contact, psi

    def _prep(self):
        """Precompute pelvis height per frame so neither leg overextends, then smooth (circular)."""
        rig = self.rig
        n = self.N
        z = np.zeros(n)
        for f in range(n):
            t = f / FPS
            ph = (t / self.T) % 1.0
            if self.bob_phase == 'walk':
                zz = self.z_base + self.bob * 0.5 * math.cos(4 * math.pi * (ph - 0.30 * self.beta / 0.6))
            else:  # run: lowest at mid-stance
                zz = self.z_base - self.bob * 0.5 * math.cos(4 * math.pi * (ph - self.beta * 0.5))
            z[f] = zz
        # reach check
        for it in range(3):
            for f in range(n):
                t = f / FPS
                P = self.pose(t, pelvis_z=z[f], fingers=False)
                W = rig.solve(P)
                for s in 'lr':
                    hip = W[f'thigh_{s}'].translation
                    ank = P[f'foot_{s}'].translation
                    L = rig.len[f'thigh_{s}'] + rig.len[f'calf_{s}']
                    dd = (ank - hip).length
                    lim = L * 0.985
                    if dd > lim:
                        # lower pelvis by vertical amount needed
                        dz = hip.z - ank.z
                        horiz = math.sqrt(max(dd * dd - dz * dz, 0))
                        need = dz - math.sqrt(max(lim * lim - horiz * horiz, 0))
                        z[f] -= need + 0.001
            # circular smoothing
            k = np.array([1, 4, 6, 4, 1], float); k /= k.sum()
            zp = np.concatenate([z[-2:], z, z[:2]])
            z = np.convolve(zp, k, mode='valid')
        self._pelvis_z = z

    def pelvis_z(self, t):
        if self._pelvis_z is None: return self.z_base
        f = (t * FPS) % self.N
        i0 = int(math.floor(f)) % self.N; i1 = (i0 + 1) % self.N
        u = f - math.floor(f)
        return self._pelvis_z[i0] * (1 - u) + self._pelvis_z[i1] * u

    def pose(self, t, pelvis_z=None, fingers=True):
        b = self.b; rig = self.rig
        ph = (t / self.T) % 1.0
        P = {}
        c1 = math.cos(2 * math.pi * ph); s1 = math.sin(2 * math.pi * (ph - 0.05 * self.beta / 0.6))
        z = self.pelvis_z(t) if pelvis_z is None else pelvis_z
        lat = self.lateral()
        sway = self.sway * s1
        P['pelvis_off'] = V(sway * 1.0, 0.004, z)
        yaw = -self.yaw_amp * c1
        roll = -self.roll_amp * s1
        P['pelvis_rot'] = qe(self.lean, roll, yaw + self.body_yaw)
        # spine counter-rotation keeps chest/gun facing forward
        cy = -(yaw + self.body_yaw)
        sl = self.spine_lean
        P['spine'] = [qe(sl * 0.5, -roll * 0.5, cy * 0.35), qe(sl * 0.3, -roll * 0.3, cy * 0.35),
                      qe(sl * 0.2 - 1.0 * math.cos(4 * math.pi * ph) * self.gun_bob, -roll * 0.2, cy * 0.30)]
        P['neck'] = qe(2.0, 0, 0)
        P['head'] = qe(-self.lean - sl + 2.0 + 1.0 * math.cos(4 * math.pi * ph), -roll * 0.1, 0)
        P['clav_l'] = qe(0, 0.6 * math.cos(4 * math.pi * ph) * self.gun_bob, 0)
        P['clav_r'] = qe(0, -0.6 * math.cos(4 * math.pi * ph) * self.gun_bob, 0)
        g = b.gun_low_chest.copy()
        # tiny gun lag (vertical, twice per cycle)
        g = g @ Matrix.Translation((0, 0.0, 0.004 * math.sin(4 * math.pi * ph - 0.6) * self.gun_bob))
        P['gun_chest'] = g
        P['pole_l'] = V(0.75, 0.35, -0.55); P['pole_r'] = V(-0.7, 0.45, -0.55)
        for s in 'lr':
            pos, fy, lift, pitch, pivot, toe, contact, psi = self.foot_state(s, t)
            P[f'foot_{s}'] = rig.foot_matrix(s, pos, fy, lift, pitch, pivot)
            if not contact: tp = pitch + toe          # swing: continuous from flat toes at toe-off
            elif pivot == BALL_J: tp = 0.0            # toe-off: toe segment flat & planted
            else: tp = pitch                          # heel rocker / flat: rigid boot follows the foot
            P[f'ball_{s}'] = rig.ball_world_rot(s, fy, toe_pitch=tp)
            side = 1 if s == 'l' else -1
            ky = math.radians(fy)
            P[f'knee_{s}'] = V(-math.sin(ky) * -1 * 0 + side * self.knee_out, -1, 0)
        return P


def gait_contacts(g):
    out = {}
    for s in 'lr':
        off = 0.0 if s == 'l' else 0.5
        t0 = (off * g.T) % g.T
        t1 = (t0 + g.beta * g.T)
        if t1 <= g.T: out[s] = [[round(t0, 4), round(t1, 4)]]
        else: out[s] = [[round(t0, 4), round(g.T, 4)], [0.0, round(t1 - g.T, 4)]]
    return out


# =============================================================================================== keyed clip helper
class Keyed:
    """Pose from tracks on top of a base pose function. channels: dict name -> Track (values replace/compose)."""

    def __init__(self, base_fn, tracks, compose=None):
        self.base_fn = base_fn; self.tr = tracks; self.compose = compose or {}

    def __call__(self, t):
        P = self.base_fn(t)
        for k, tr in self.tr.items():
            v = tr(t)
            if k in ('spine',):
                continue
            if k.startswith('d_'):   # additive rotation on a quaternion channel
                key = k[2:]
                if key.startswith('spine'):
                    i = int(key[-1]); P['spine'][i] = v @ P['spine'][i]
                else:
                    P[key] = v @ P.get(key, Quaternion())
            elif k.startswith('o_'):  # additive offset on vector channel
                key = k[2:]
                P[key] = P.get(key, V(0, 0, 0)) + v
            else:
                P[k] = v
        if 'spine' in self.tr:
            P['spine'] = self.tr['spine'](t)
        return P


def keyed_feet(rig, keys_l, keys_r):
    """keys: [(t, (x, y, yaw, lift, pitch, pivot))]"""
    def mk(s, keys):
        tr = Track([(t, rig.foot_matrix(s, (k[0], k[1]), k[2], k[3], k[4], k[5] if len(k) > 5 else (0, 0, 0)))
                    for t, k in keys], mode='ease')
        return tr
    return mk('l', keys_l), mk('r', keys_r)


# =============================================================================================== clip set
def build_clips(rig, grip):
    """Returns list of (name, pose_fn, nframes, loop, extra_meta)."""
    B = Base(rig)
    clips = []

    # ---- idle (4 s loop)
    clips.append(('idle', lambda t: B.idle_pose(t), 120, True, {}))
    # ---- idle_aim (3 s loop)
    clips.append(('idle_aim', lambda t: B.aim_pose(t), 90, True, {}))

    # ---- locomotion
    walk = Gait(B, 1.45, 34, stance=0.60, hs_deg=15, to_deg=30, lift=0.075, bob=0.026, yaw_amp=4.5, roll_amp=3.0,
                sway=0.020, lean=4.0, spine_lean=1.5)
    clips.append(('walk', walk.pose, 34, True, dict(speed=1.45, footContacts=gait_contacts(walk))))
    run = Gait(B, 4.2, 21, stance=0.36, hs_deg=10, to_deg=38, lift=0.20, lift_peak=0.38, bob=0.045, bob_phase='run',
               yaw_amp=6.0, roll_amp=3.0, sway=0.012, lean=10.0, spine_lean=6.0, z_base=-0.075, gun_bob=1.6,
               width=STANCE_X * 0.62)
    clips.append(('run', run.pose, 21, True, dict(speed=4.2, footContacts=gait_contacts(run))))
    # backward: time-reversed forward walk at 1.2 m/s (toe lands first, rolls to heel)
    wb = Gait(B, 1.2, 34, stance=0.62, hs_deg=8, to_deg=22, lift=0.06, bob=0.018, yaw_amp=3.5, roll_amp=2.5, sway=0.018,
              lean=-1.0, spine_lean=0.5)
    Tb = 34 / FPS
    cb = gait_contacts(wb)
    cbr = {s: [[round(Tb - b_, 4), round(Tb - a_, 4)] for a_, b_ in v] for s, v in cb.items()}
    clips.append(('walk_b', lambda t: wb.pose((Tb - t) % Tb), 34, True, dict(speed=1.2, footContacts=cbr, direction='backward')))
    # strafes: hips turned ~32 deg toward travel, chest counter-rotated to keep gun forward
    wl = Gait(B, 1.2, 34, direction=(1, 0), stance=0.60, hs_deg=8, to_deg=22, lift=0.065, bob=0.018, yaw_amp=3.0,
              roll_amp=2.5, sway=0.016, lean=3.0, body_yaw=32.0, foot_yaw_follow=0.8, width=STANCE_X * 0.9)
    clips.append(('walk_l', wl.pose, 34, True, dict(speed=1.2, footContacts=gait_contacts(wl), direction='left')))
    wr = Gait(B, 1.2, 34, direction=(-1, 0), stance=0.60, hs_deg=8, to_deg=22, lift=0.065, bob=0.018, yaw_amp=3.0,
              roll_amp=2.5, sway=0.016, lean=3.0, body_yaw=-32.0, foot_yaw_follow=0.8, width=STANCE_X * 0.9)
    clips.append(('walk_r', wr.pose, 34, True, dict(speed=1.2, footContacts=gait_contacts(wr), direction='right')))

    # ---- turns (90 deg in place, 1.2 s)
    for name, sgn in (('turn_l', 1.0), ('turn_r', -1.0)):
        clips.append((name, make_turn(B, sgn), 36, False, dict(turnDeg=90.0 * sgn)))

    # ---- actions
    clips.append(('fire', make_fire(B), 12, False, dict(upperBodyOnly=True)))
    clips.append(('reload', make_reload(B), 54, False, dict(magDetach=0.40, magAttach=1.18)))
    clips.append(('melee', make_melee(B), 24, False, dict(hitTime=0.37)))
    clips.append(('stomp', make_stomp(B), 27, False, dict(hitTime=0.43)))
    clips.append(('hit_front', make_hit(B, front=True), 18, False, {}))
    clips.append(('hit_back', make_hit(B, front=False), 18, False, {}))
    clips.append(('death', make_death(B), 66, False, {}))
    clips.append(('interact', make_interact(B), 45, False, dict(actionTime=0.72)))
    return clips


# =============================================================================================== turns
def make_turn(B, sgn):
    rig = B.rig
    D = 1.2

    def rot2(p, deg):
        a = math.radians(deg)
        return (p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a))
    lead, trail = ('l', 'r') if sgn > 0 else ('r', 'l')
    home = {'l': (STANCE_X, 0.018), 'r': (-STANCE_X, 0.018)}
    # three discrete steps, never two feet airborne: lead 0.10-0.42 to 50deg; trail 0.46-0.82 to 90; lead 0.86-1.14
    steps = {lead: [(0.10, 0.42, 0, 50), (0.86, 1.14, 50, 90)], trail: [(0.46, 0.82, 0, 90)]}

    def foot(s, t):
        ang = 0.0; lift = 0.0; pitch = 0.0; pivot = HEEL
        for (t0, t1, a0, a1) in steps[s]:
            if t >= t1:
                ang = a1
            elif t > t0:
                pr, lift, pitch, pivot = step_shape((t - t0) / (t1 - t0), 0.055, lift_pow=1.2, push=9.0, reach=3.0)
                ang = lerp(a0, a1, pr)
                break
            else:
                break
        a = ang * sgn
        p = rot2(home[s], a)
        return rig.foot_matrix(s, p, foot_yaw(s) + a, lift, pitch, pivot), a, lift, min(pitch, 0.0)

    def pose(t):
        P = B.idle_pose(0.0 if t < D else 0.0, breathe=0.0, sway=0.0)
        u = t / D
        body = 90.0 * sgn * smoother((u - 0.08) / 0.9)
        chest = 90.0 * sgn * smoother((u - 0.02) / 0.82)
        head = 90.0 * sgn * smoother((u - 0.0) / 0.7)
        P['pelvis_rot'] = qe(3.0, 0, body) @ qe(0, 0, 0)
        # weight shift toward planted foot
        w = math.sin(math.pi * min(max((u - 0.1) / 0.8, 0), 1))
        offs = Vector((0, 0.004, -0.028 - 0.012 * w))
        P['pelvis_off'] = offs
        d1 = (chest - body) * 0.5
        P['spine'] = [qe(2.0, 0, d1 * 0.3), qe(1.5, 0, d1 * 0.35), qe(1.0, 0, d1 * 0.35)]
        P['head'] = qe(-4.0, 0, (head - chest) * 0.8)
        for s in 'lr':
            M, a, lift, tp = foot(s, t)
            P[f'foot_{s}'] = M
            P[f'ball_{s}'] = rig.ball_world_rot(s, foot_yaw(s) + a, tp)
            side = 1 if s == 'l' else -1
            kr = math.radians(a)
            P[f'knee_{s}'] = V(math.sin(kr) * -1 * -1 + side * 0.12 * math.cos(kr), -math.cos(kr), 0)
            P[f'knee_{s}'] = V(side * 0.12 * math.cos(kr) + math.sin(kr), -math.cos(kr) + side * 0.12 * math.sin(kr), 0)
        return P
    return pose


# =============================================================================================== fire
def make_fire(B):
    rig = B.rig
    g0 = B.gun_aim_world
    kick = Track([(0.0, 0.0), (0.033, 1.0), (0.10, 0.55), (0.20, -0.12), (0.28, 0.03), (0.40, 0.0)])

    def pose(t):
        P = B.aim_pose(0.0)
        k = kick(t)
        g = g0.copy()
        # recoil: back + muzzle climb about grip
        R = Matrix.Rotation(math.radians(6.0 * k), 4, 'X')   # bone X = -X world: + rotates barrel up
        g = g @ R
        g.translation = g0.translation + Vector((0.004 * k, 0.045 * k, 0.012 * k))
        P['gun'] = g
        sp = P['spine']
        P['spine'] = [sp[0], qe(-1.6 * k, 0, 0) @ sp[1], qe(-2.6 * k, 0, -1.0 * k) @ sp[2]]
        P['clav_r'] = qe(-3 * k, 0, -4 * k) @ P['clav_r']
        P['head'] = qe(-1.5 * k, 0, 0) @ P['head']
        P['pelvis_off'] = P['pelvis_off'] + Vector((0, 0.004 * k, 0))
        return P
    return pose


# =============================================================================================== reload
def make_reload(B):
    rig = B.rig
    g_low = B.gun_low_world
    # gun presented tilted (drum toward left hand), then back
    g_pres = B.gun_frame((-0.092, -0.300, 1.230), yaw=22, pitch=8, roll=-30)
    g_seat = B.gun_frame((-0.096, -0.296, 1.222), yaw=22, pitch=6, roll=-28)
    gun = Track([(0.0, g_low), (0.25, g_pres), (0.55, g_pres), (0.95, B.gun_frame((-0.094, -0.296, 1.226), yaw=24, pitch=9, roll=-32)),
                 (1.16, g_seat), (1.26, B.gun_frame((-0.096, -0.300, 1.214), yaw=22, pitch=4, roll=-26)), (1.42, g_pres),
                 (1.80, g_low)])
    # left hand: foregrip -> mag grab -> pull up/away -> down to belt pouch (swap) -> back up -> seat -> slap -> foregrip
    def hand_on_mag(gw):
        return gw @ rig.grip['hand_l_on_mag']
    mag_grab_t, mag_seat_t = 0.40, 1.18

    def pose(t):
        P = B.idle_pose(t * 0.5, breathe=0.4)
        gw = gun(t)
        P['gun'] = gw
        # hand weights
        Hm = hand_on_mag(gw)
        # spent drum lowered to the left hip, held just clear of the belt (drum sits medial of the wrist)
        pouch = mat_from((0.215, -0.150, 1.035), Hm.to_quaternion())
        lifted = Hm.copy(); lifted.translation = Hm.translation + Vector((0.08, 0.02, 0.13))
        hand_track = Track([(0.40, Hm), (0.55, lifted), (0.80, pouch), (0.92, pouch), (1.05, lifted), (1.18, Hm)])
        if t < 0.18:
            P['hand_l_w'] = 0.0
        elif t < 0.40:
            u = smooth((t - 0.18) / 0.22)
            P['hand_l'] = Hm; P['hand_l_w'] = u
        elif t <= 1.18:
            P['hand_l'] = hand_track(t); P['hand_l_w'] = 1.0
        elif t < 1.30:  # slap/press then return
            Hs = Hm.copy(); Hs.translation = Hm.translation + (gw.to_3x3() @ Vector((0, 0, -0.012))) * math.sin(math.pi * (t - 1.18) / 0.12)
            P['hand_l'] = Hs; P['hand_l_w'] = 1.0
        else:
            u = smooth((t - 1.30) / 0.30)
            P['hand_l'] = Hm; P['hand_l_w'] = 1.0 - u
        P['mag_hand'] = 1.0 if (mag_grab_t + 0.02 <= t <= mag_seat_t - 0.02) else 0.0
        # fingers: open before grabbing, grip during carry
        o = smooth((t - 0.15) / 0.12) * (1 - smooth((t - 0.36) / 0.06))
        o2 = smooth((t - 1.18) / 0.06) * (1 - smooth((t - 1.36) / 0.12))
        op = max(o, o2)
        P['fingers_l'] = {k: tuple(c * (1 - op) - 8 * op for c in v) for k, v in rig.grip['grip_l'].items()}
        # body: lean/look at gun
        lk = smooth(t / 0.3) * (1 - smooth((t - 1.45) / 0.35))
        P['spine'] = [qe(2.0, 0, 3 * lk), qe(2.0 + 3 * lk, 0, 3 * lk), qe(1.0 + 4 * lk, 0, 2 * lk)]
        P['neck'] = qe(4.0 + 6 * lk, 0, 0)
        P['head'] = qe(-2.0 + 14 * lk, 0, 8 * lk * (1 - 0.6 * smooth((t - 0.5) / 0.3) * (1 - smooth((t - 1.0) / 0.2))))
        P['pole_l'] = V(0.9, 0.1, -0.4)
        return P
    return pose


# =============================================================================================== melee
def make_melee(B):
    rig = B.rig
    g_low = B.gun_low_world
    # two-handed drum shove: gun swung across the chest (barrel up-left, drum leading), pulled in tight, then driven
    # forward with a lunge step; both hands stay on the gun, nothing passes through the helmet or chest
    g_wind = B.gun_frame((-0.14, -0.30, 1.26), yaw=70, pitch=14, roll=-8)
    g_hit = B.gun_frame((-0.07, -0.60, 1.25), yaw=74, pitch=8, roll=0)
    g_follow = B.gun_frame((-0.06, -0.57, 1.24), yaw=76, pitch=7, roll=4)
    gun = Track([(0.0, g_low), (0.18, g_wind), (0.37, g_hit), (0.47, g_follow), (0.80, g_low)])
    spine = Track([(0.0, Quaternion()), (0.18, qe(-3, 0, -14)), (0.37, qe(13, 0, 9)), (0.47, qe(14, 0, 11)),
                   (0.80, Quaternion())])
    def step_l(t):
        """left foot: lifted step forward into the strike, planted through follow-through, lifted step back"""
        if t < 0.45:
            return step_shape((t - 0.14) / 0.20, 0.05)
        pr, lf, pt, pv = step_shape((t - 0.55) / 0.24, 0.04, push=0.0, reach=0.0)
        return 1.0 - pr, lf, pt, pv
    pel = Track([(0.0, V(0, 0, 0)), (0.2, V(-0.02, 0.02, -0.01)), (0.37, V(0.03, -0.06, -0.04)), (0.55, V(0.03, -0.05, -0.04)),
                 (0.8, V(0, 0, 0))])

    def pose(t):
        P = B.idle_pose(0.0, breathe=0.3)
        P['gun'] = gun(t)
        s = spine(t)
        P['spine'] = [qe(2, 0, 0) @ Quaternion((0, 0, 0, 1)).slerp(s, 0.3) if False else s.slerp(Quaternion(), 0.65) @ qe(2, 0, 0),
                      s.slerp(Quaternion(), 0.6) @ qe(1.5, 0, 0), s.slerp(Quaternion(), 0.55) @ qe(1.0, 0, 0)]
        P['pelvis_off'] = P['pelvis_off'] + pel(t)
        u, lf, pt, pv = step_l(t)
        P['foot_l'] = rig.foot_matrix('l', (STANCE_X - 0.01 * u, 0.018 - 0.16 * u), foot_yaw('l') - 8 * u, lf, pt, pv)
        P['ball_l'] = rig.ball_world_rot('l', foot_yaw('l') - 8 * u, min(pt, 0.0))
        P['pelvis_rot'] = qe(3 + 6 * u, 0, -10 * u + 6 * smooth((t - 0.3) / 0.1) * (1 - smooth((t - 0.6) / 0.2)))
        P['hand_l_w'] = 0.0
        P['pole_r'] = V(-0.6, 0.2, -0.7); P['pole_l'] = V(0.5, 0.2, -0.8)
        P['head'] = qe(-3, 0, -0.4 * (P['spine'][2].to_euler().z * 57.3))
        return P
    return pose


# =============================================================================================== stomp
def make_stomp(B):
    rig = B.rig
    # right foot raises knee high, drives down in front-right
    tgt = (-0.09, -0.32)
    keys_r = [(0.0, (-STANCE_X, 0.018, foot_yaw('r'), 0.0, 0.0)),
              (0.10, (-STANCE_X + 0.01, 0.0, foot_yaw('r'), 0.06, 12.0, (0, -0.146, 0))),
              (0.28, (-0.10, -0.24, foot_yaw('r') - 4, 0.40, -6.0)),
              (0.36, (-0.095, -0.30, foot_yaw('r') - 6, 0.34, -12.0)),
              (0.43, (tgt[0], tgt[1], foot_yaw('r') - 6, 0.0, 0.0)),
              (0.60, (tgt[0], tgt[1], foot_yaw('r') - 6, 0.0, 0.0)),
              (0.75, (-0.115, -0.12, foot_yaw('r') - 3, 0.07, 6.0)),
              (0.90, (-STANCE_X, 0.018, foot_yaw('r'), 0.0, 0.0))]
    keys_l = [(0.0, (STANCE_X, 0.018, foot_yaw('l'), 0.0, 0.0)), (0.9, (STANCE_X, 0.018, foot_yaw('l'), 0.0, 0.0))]
    fl, fr = keyed_feet(rig, keys_l, keys_r)
    pel = Track([(0.0, V(0, 0.004, -0.028)), (0.12, V(0.045, 0.01, -0.03)), (0.30, V(0.04, 0.02, -0.015)),
                 (0.43, V(0.0, -0.06, -0.10)), (0.56, V(-0.005, -0.06, -0.09)), (0.75, V(0.02, -0.01, -0.04)),
                 (0.90, V(0, 0.004, -0.028))])
    lean = Track([(0.0, 0.0), (0.15, -4.0), (0.30, -6.0), (0.43, 16.0), (0.56, 14.0), (0.9, 0.0)])

    def pose(t):
        P = B.idle_pose(0.0, breathe=0.3)
        P['foot_l'] = fl(t); P['foot_r'] = fr(t)
        P['pelvis_off'] = pel(t)
        ln = lean(t)
        P['pelvis_rot'] = qe(3 + ln * 0.4, -3 * smooth(t / 0.15) * (1 - smooth((t - 0.6) / 0.3)), 0)
        P['spine'] = [qe(2 + ln * 0.3, 0, 0), qe(1.5 + ln * 0.3, 0, 0), qe(1 + ln * 0.3, 0, 0)]
        P['head'] = qe(-4 + ln * 0.5, 0, 0)
        P['knee_r'] = V(-0.15, -1, 0.2)
        # gun pulled up to chest during stomp
        k = smooth(t / 0.2) * (1 - smooth((t - 0.6) / 0.3))
        P['gun_chest'] = B.gun_low_chest @ Matrix.Translation((0.0, -0.02 * k, 0.05 * k))
        return P
    return pose


# =============================================================================================== hits
def make_hit(B, front=True):
    rig = B.rig
    s = 1.0 if front else -1.0
    imp = Track([(0.0, 0.0), (0.06, 1.0), (0.16, 0.8), (0.36, 0.25), (0.60, 0.0)])
    def stepk(t):
        """right foot catch-step (lifted) then a lifted recovery step home"""
        if t < 0.33:
            return step_shape((t - 0.08) / 0.18, 0.05, push=6.0, reach=2.0)
        pr, lf, pt, pv = step_shape((t - 0.38) / 0.20, 0.035, push=0.0, reach=0.0)
        return 1.0 - pr, lf, pt, pv

    def pose(t):
        P = B.idle_pose(0.0, breathe=0.0)
        k = imp(t)
        P['spine'] = [qe(2 - 6 * k * s, 2 * k, 0), qe(1.5 - 9 * k * s, 2 * k, -3 * k), qe(1 - 10 * k * s, 0, -4 * k)]
        P['neck'] = qe(4 - 8 * k * s, 0, 0)
        P['head'] = qe(-4 - 10 * k * s, -4 * k, 5 * k)
        P['pelvis_off'] = P['pelvis_off'] + Vector((0, 0.04 * k * s, -0.02 * k))
        P['pelvis_rot'] = qe(3 - 4 * k * s, 0, 0)
        u, lf, pt, pv = stepk(t)
        # one foot steps to catch (back for front hit, forward for back hit)
        P['foot_r'] = rig.foot_matrix('r', (-STANCE_X - 0.01 * u, 0.018 + 0.14 * s * u), foot_yaw('r') - 6 * u, lf, pt, pv)
        P['ball_r'] = rig.ball_world_rot('r', foot_yaw('r') - 6 * u, min(pt, 0.0))
        P['gun_chest'] = B.gun_low_chest @ Matrix.Translation((0, 0.03 * k * s, 0.03 * k))
        return P
    return pose


# =============================================================================================== death
def make_death(B):
    rig = B.rig
    D = 2.2
    # phases: 0-0.25 hit/stagger, 0.25-0.8 knees buckle -> kneel, 0.8-1.5 fall forward, 1.5-2.2 settle prone
    pel = Track([(0.0, V(0, 0.004, -0.028)), (0.25, V(0, 0.03, -0.06)), (0.75, V(0, -0.10, -0.50)),
                 (1.05, V(0, -0.30, -0.62)), (1.35, V(0, -0.52, -0.80)), (1.60, V(0, -0.58, -0.83)),
                 (2.2, V(0, -0.58, -0.84))])
    prot = Track([(0.0, qe(3, 0, 0)), (0.25, qe(-6, 2, 4)), (0.75, qe(10, 4, 6)), (1.05, qe(35, 4, 8)),
                  (1.35, qe(78, 6, 10)), (1.60, qe(84, 6, 10)), (2.2, qe(85, 6, 10))])
    sp = Track([(0.0, qe(2, 0, 0)), (0.25, qe(-10, 3, -4)), (0.75, qe(12, -2, 0)), (1.05, qe(14, 0, 0)), (1.35, qe(4, 0, 0)),
                (1.60, qe(-2, 0, 0)), (2.2, qe(-3, 0, 0))])
    hd = Track([(0.0, qe(-4, 0, 0)), (0.25, qe(-18, 0, 6)), (0.75, qe(15, 0, 10)), (1.35, qe(-20, 0, 40)), (1.6, qe(-26, 4, 62)),
                (2.2, qe(-26, 4, 64))])
    # knees down: feet stay, knees drive forward; after fall legs extend back
    fl = Track([(0.0, 0.0), (0.75, 1.0), (1.35, 1.0), (1.7, 2.0), (2.2, 2.0)])
    gun_k = Track([(0.0, 0.0), (0.25, 0.2), (0.75, 0.6), (1.35, 1.0), (2.2, 1.0)])

    def pose(t):
        P = B.idle_pose(0.0, breathe=0.0)
        P['pelvis_off'] = pel(t)
        P['pelvis_rot'] = prot(t)
        s = sp(t)
        P['spine'] = [s, s, s]
        P['head'] = hd(t)
        P['neck'] = qe(0, 0, 0)
        ph = fl(t)
        for side in 'lr':
            sx = 1 if side == 'l' else -1
            x = sx * STANCE_X * (1 + 0.1 * min(ph, 1))
            if ph <= 1.0:
                P[f'foot_{side}'] = rig.foot_matrix(side, (x, 0.018 + 0.02 * ph), foot_yaw(side), 0.0, 38 * smooth(ph), BALL_J)
                P[f'ball_{side}'] = rig.ball_world_rot(side, foot_yaw(side), 0.0)
            else:
                u = smooth(ph - 1.0)
                # legs extend back as body slides forward: feet tops down on floor
                y = 0.018 + 0.02 + (-0.06) * u
                # toes tucked under, flat on the floor; heel rolls over the toe joint as the legs extend back
                P[f'foot_{side}'] = rig.foot_matrix(side, (x * (1 + 0.15 * u), y - 0.10 * u), foot_yaw(side) + sx * 12 * u,
                                                    0.0, 38 + 50 * u, BALL_J)
                P[f'ball_{side}'] = rig.ball_world_rot(side, foot_yaw(side) + sx * 12 * u, 0.0)
            P[f'knee_{side}'] = V(sx * 0.1, -1, -0.3 * min(ph, 1))
        # gun: right hand keeps it, left hand lets go and arm falls
        gk = gun_k(t)
        P['gun_chest'] = B.gun_low_chest @ Matrix.Translation((0.0, 0.05 * gk, 0.0)) @ Matrix.Rotation(math.radians(-30 * gk), 4, 'X')
        P['hand_l_w'] = smooth((t - 0.25) / 0.3)
        P['hand_l'] = mat_from((0.30, -0.25 - 0.4 * smooth((t - 0.9) / 0.6), 0.75 - 0.55 * smooth((t - 0.9) / 0.6)),
                               qe(80, 0, 20) @ rig.rrot['hand_l'])
        P['fingers_l'] = {k: tuple(c * 0.2 for c in v) for k, v in rig.grip['grip_l'].items()}
        P['pole_l'] = V(0.8, 0.2, -0.2)
        return P
    return pose


# =============================================================================================== interact
def make_interact(B):
    rig = B.rig
    # left hand leaves foregrip, reaches to a panel 0.6 m in front at chest height, presses & pulls down, returns
    panel = Vector((0.04, -0.60, 1.30))

    def pose(t):
        P = B.idle_pose(t * 0.5, breathe=0.4)
        reach = smooth((t - 0.15) / 0.35) * (1 - smooth((t - 1.05) / 0.35))
        lean = 9 * reach
        P['spine'] = [qe(2 + lean * 0.4, 0, -4 * reach), qe(1.5 + lean * 0.35, 0, -4 * reach), qe(1 + lean * 0.3, 0, -3 * reach)]
        P['pelvis_off'] = P['pelvis_off'] + Vector((0.015 * reach, -0.03 * reach, -0.01 * reach))
        P['head'] = qe(4 * reach - 4, 0, -4 * reach)
        # press (0.55-0.72) then pull down (0.72-0.95)
        press = smooth((t - 0.50) / 0.12) * (1 - smooth((t - 0.72) / 0.10))
        pull = smooth((t - 0.72) / 0.22)
        p = panel + Vector((0, -0.025 * press + 0.02 * pull * 0, -0.11 * pull))
        q = qe(-10, 0, -15) @ qe(0, 0, 0)
        # hand: palm forward (dorsal back), fingers up
        Hq = Matrix(((0, 0, 1), (0, 1, 0), (-1, 0, 0))).to_quaternion()
        X = Vector((0, 0, 1)); Y = Vector((0.05, -0.35, 1.0)).normalized(); Z = X.cross(Y).normalized(); X = Y.cross(Z)
        Rm = Matrix((X, Y, Z)).transposed()
        # dorsal (Z) should face back (+Y): ensure
        if Rm.col[2].y < 0:
            Rm = Matrix((-X, Y, -Z)).transposed()
        Hm = mat_from(p - Rm.col[1] * 0.085 - Rm.col[2] * -0.02, Rm.to_quaternion())
        P['hand_l'] = Hm; P['hand_l_w'] = reach
        P['pole_l'] = V(0.8, 0.3, -0.4)
        o = reach
        P['fingers_l'] = {k: tuple(c * (1 - o) + (-5 if k != 'thumb' else 10) * o for c in v) for k, v in rig.grip['grip_l'].items()}
        # gun lowered a bit in right hand
        P['gun_chest'] = B.gun_low_chest @ Matrix.Translation((0, 0.0, -0.03 * reach)) @ Matrix.Rotation(math.radians(-15 * reach), 4, 'X')
        return P
    return pose
