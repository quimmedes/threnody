"""Husk procedural animation clips (in-place, 30 fps).

Pose = FK rotations (armature-axis deltas per joint) + pelvis offset + global arm aims + foot IK targets.
Forward = -Y, up = +Z, creature's left = +X.
"""
import math
import numpy as np
from creature_rig import (E, rx, ry, rz, nrm, axis_angle, rot_between, frame_rot, keys, pkeys, pulse, snap, ease,
                          ease_in, ease_out, lerp, smoothstep)

V3 = lambda *a: np.array(a, dtype=np.float64)
S = (('l', 1.0), ('r', -1.0))


def arm_E(sx, flex=0.0, abd=0.0, twist=0.0):
    """Arm joint rotation: flex = forward swing (deg), abd = away from body (deg), twist about world Z-ish."""
    return E(pitch=-flex, roll=-abd * sx, yaw=twist * sx)


def leg_E(sx, flex=0.0, abd=0.0, twist=0.0):
    return E(pitch=-flex, roll=-abd * sx, yaw=twist * sx)


class HuskPoser:
    def __init__(self, rig, J):
        self.rig = rig; self.J = J
        r = rig
        self.Lfoot = {}; self.rest_ball = {}; self.toe_pitch = {}; self.foot_pitch = {}
        for s, sx in S:
            iF = r.i('foot_' + s); iB = r.i('ball_' + s)
            self.Lfoot[s] = r.length[iF]
            self.rest_ball[s] = r.head[iB].copy()
            d = r.R[iF][:, 1]; self.foot_pitch[s] = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
            d = r.R[iB][:, 1]; self.toe_pitch[s] = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
        self.ik_err = 0.0
        # talon curl axes (rest armature space)
        self.spread = {s: J['spread_' + s] for s, _ in S}

    # -------------------------------------------------------------- solve
    def solve(self, P):
        """P: dict with keys Q (dict bone->3x3), pelvis (vec3), arms {s: dir}, feet {s: dict}, look (vec3)."""
        r = self.rig
        M = r.fk(P.get('Q', {}), offsets={'pelvis': P.get('pelvis', V3(0, 0, 0))})
        for s, sx in S:
            a = P.get('arms', {}).get(s)
            if a is not None:
                r.aim(M, r.i('upperarm_' + s), a)
        for s, sx in S:
            f = P.get('feet', {}).get(s)
            if f is not None:
                self.leg_ik(M, s, **f)
        return M

    def leg_ik(self, M, s, ball, pitch=None, yaw=0.0, toe=0.0, pole_out=0.18, lat=0.0):
        r = self.rig
        sx = 1.0 if s == 'l' else -1.0
        if pitch is None: pitch = self.foot_pitch[s]
        yw = math.radians(yaw * sx)
        fwd = V3(math.sin(yw), -math.cos(yw), 0.0)
        side = V3(math.cos(yw), math.sin(yw), 0.0)
        pr = math.radians(pitch)
        df = fwd * math.cos(pr) + V3(0, 0, -1) * math.sin(pr)
        ball = np.asarray(ball, float)
        A = ball - df * self.Lfoot[s]
        pole = nrm(fwd + V3(sx * pole_out, 0, 0) + V3(0, 0, 0.05))
        r.ik_two_bone(M, r.i('thigh_' + s), r.i('calf_' + s), A, pole)
        iF = r.i('foot_' + s)
        self.ik_err = max(self.ik_err, float(np.linalg.norm(M[iF, :3, 3] - A)))
        Rg = frame_rot(r.R[iF][:, 1], V3(1, 0, 0), df, side) @ r.R[iF]
        r._set_rot_keep_desc(M, iF, Rg)
        iB = r.i('ball_' + s)
        tp = math.radians(self.toe_pitch[s] + toe)
        dt = fwd * math.cos(tp) + V3(0, 0, -1) * math.sin(tp)
        Rg = frame_rot(r.R[iB][:, 1], V3(1, 0, 0), dt, side) @ r.R[iB]
        r._set_rot_keep_desc(M, iB, Rg)

    # -------------------------------------------------------------- building blocks
    def talons(self, Q, s, curl=0.0, spread=0.0, k_var=(1.0, 1.0, 1.0)):
        """curl (deg, + toward palm), spread (deg) for the three talons of side s."""
        sp = self.spread[s]
        pn = self.J['palm_n_' + s]
        for k in range(3):
            c = curl * k_var[k]
            Q[f'talon_{k + 1}_01_{s}'] = axis_angle(sp, math.radians(c * 0.6)) @ axis_angle(pn, math.radians(spread * (k - 1)))
            Q[f'talon_{k + 1}_02_{s}'] = axis_angle(sp, math.radians(c * 0.8))
        return Q

    def jaws(self, Q, open_deg, droop=0.0, asym=0.0, maw_push=0.0):
        """Open the seed-pod head halves (deg each side)."""
        a_l = open_deg * (1 + asym); a_r = open_deg * (1 - asym)
        Q['jaw_l'] = E(yaw=a_l, roll=a_l * 0.10 + droop, pitch=-a_l * 0.06)
        Q['jaw_r'] = E(yaw=-a_r, roll=-a_r * 0.10 - droop, pitch=-a_r * 0.06)
        Q['maw'] = E(pitch=-maw_push * 0.2)
        return Q

    def stance(self, t=0.0, hunch=1.0):
        """Base predator stance (hunched)."""
        Q = {}
        Q['pelvis'] = E(pitch=9 * hunch)
        Q['spine_01'] = E(pitch=5 * hunch)
        Q['spine_02'] = E(pitch=8 * hunch)
        Q['spine_03'] = E(pitch=11 * hunch)
        Q['neck_01'] = E(pitch=-7 * hunch)
        Q['neck_02'] = E(pitch=-10 * hunch)
        Q['head'] = E(pitch=-8 * hunch)
        for s, sx in S:
            Q['clavicle_' + s] = E(roll=4 * sx, yaw=-6 * sx)  # shoulders slumped forward
            Q['lowerarm_' + s] = arm_E(sx, flex=14)
            Q['lowerarm_ext_' + s] = arm_E(sx, flex=12, abd=-4)
            Q['hand_' + s] = arm_E(sx, flex=6)
            self.talons(Q, s, curl=18)
        self.jaws(Q, 0.0)
        P = dict(Q=Q, pelvis=V3(0, 0.025, -0.085 * hunch),
                 arms={s: nrm(V3(0.30 * sx, -0.30, -0.90)) for s, sx in S},
                 feet={'l': dict(ball=V3(0.160, -0.155, 0.036)), 'r': dict(ball=V3(-0.160, -0.035, 0.036))})
        return P


def mulQ(Q, name, R):
    Q[name] = R @ Q[name] if name in Q else R
    return Q


# =========================================================================================== clips
def clip_idle(ps, t, T=4.0):
    P = ps.stance()
    Q = P['Q']
    w = 2 * math.pi / T
    br = math.sin(w * 2 * t)  # 2 breaths per loop
    br2 = math.sin(w * 2 * t - 0.6)
    mulQ(Q, 'spine_02', E(pitch=-1.8 * br))
    mulQ(Q, 'spine_03', E(pitch=-2.4 * br2))
    mulQ(Q, 'neck_01', E(pitch=1.5 * br2))
    for s, sx in S:
        mulQ(Q, 'clavicle_' + s, E(roll=-2.0 * br2 * sx))
    # weight shift (slow sway)
    sway = math.sin(w * t)
    P['pelvis'] = P['pelvis'] + V3(0.018 * sway, 0, -0.008 * abs(math.sin(w * t)) + 0.004 * br)
    mulQ(Q, 'pelvis', E(roll=-2.5 * sway, yaw=2.0 * math.sin(w * t + 1.0)))
    mulQ(Q, 'spine_02', E(roll=2.0 * sway))
    # head tics: sharp snaps with slower returns (periodic within loop)
    tic1 = snap(t, 0.85, 0.06, 0.28, 0.35, T)
    tic2 = snap(t, 2.45, 0.05, 0.12, 0.30, T)
    tic3 = snap(t, 3.30, 0.04, 0.06, 0.20, T)
    mulQ(Q, 'head', E(yaw=16 * tic1 - 9 * tic3, roll=-11 * tic1 + 14 * tic2, pitch=6 * tic2))
    mulQ(Q, 'neck_02', E(yaw=6 * tic1, roll=-5 * tic2))
    # jaw crack + shudder
    crack = snap(t, 1.75, 0.10, 0.35, 0.45, T)
    ps.jaws(Q, 7 * crack + 1.0 * math.sin(w * 7 * t) * crack, asym=0.3)
    # talon twitches
    for s, sx in S:
        tw = snap(t, 1.2 if s == 'l' else 3.0, 0.05, 0.1, 0.25, T)
        ps.talons(Q, s, curl=18 - 22 * tw + 3 * math.sin(w * 3 * t + sx), spread=6 * tw)
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=-6 * tw))
    # arm sway (pendular, slight)
    for s, sx in S:
        sw = math.sin(w * t + (0 if s == 'l' else 2.0))
        P['arms'][s] = nrm(V3(0.30 * sx + 0.03 * sway, -0.30 - 0.03 * sw, -0.90))
    return P


def gait_foot(t, T, t_down, duty, v, center_y, lift, contact_pitch, push_pitch, swing_pitch, x0, drag=0.0,
              circum=0.0, yaw=0.0, lift_shape=1.0):
    """Returns foot dict for IK + phase info. Local in-place frame: stance foot moves +Y at speed v."""
    ph = ((t - t_down) % T) / T
    Ls = v * duty * T
    y_front = center_y - Ls / 2; y_back = center_y + Ls / 2
    if ph < duty:
        u = ph / duty
        y = y_front + Ls * u
        z = 0.036
        pitch = keys(u, [(0.0, contact_pitch), (0.25, contact_pitch - 6), (0.65, contact_pitch), (1.0, push_pitch)])
        toe = keys(u, [(0.0, -6.0), (0.3, 0.0), (0.75, 0.0), (1.0, -28.0)])
        x = x0
        stance = True
    else:
        u = (ph - duty) / (1 - duty)
        e = u * u * (3 - 2 * u)
        y = y_back + (y_front - y_back) * e
        lz = lift * (math.sin(math.pi * u) ** lift_shape)
        z = 0.036 + lz * (1 - drag) + drag * 0.006 * math.sin(math.pi * u)
        pitch = keys(u, [(0.0, push_pitch), (0.3, swing_pitch), (0.8, contact_pitch + 4), (1.0, contact_pitch)])
        toe = keys(u, [(0.0, -28.0), (0.35, -8.0), (0.85, 6.0), (1.0, -6.0)])
        if drag > 0:
            pitch = lerp(pitch, push_pitch + 8, drag * math.sin(math.pi * u))
            toe = lerp(toe, -30, drag * math.sin(math.pi * min(1, u * 1.2)))
        x = x0 + circum * math.sin(math.pi * u)
        stance = False
    return dict(ball=V3(x, y, z), pitch=pitch, toe=toe, yaw=yaw), stance, ph


def clip_walk(ps, t, T=1.4, v=1.1):
    """Lurching asymmetric shamble: right leg drags, torso lurches over the left."""
    P = ps.stance()
    Q = P['Q']
    w = 2 * math.pi / T
    tdL, dutyL = 0.0, 0.64
    tdR, dutyR = 0.68, 0.56
    fl, stL, phL = gait_foot(t, T, tdL, dutyL, v, -0.075, 0.105, 38, 62, 52, 0.135, yaw=4)
    fr, stR, phR = gait_foot(t, T, tdR, dutyR, v, -0.045, 0.045, 44, 70, 64, -0.150, drag=0.55, circum=-0.045, yaw=14, lift_shape=1.6)
    P['feet'] = {'l': fl, 'r': fr}
    # pelvis: bob (high at mid-stance), lurch sideways over left, heavier drop on the weak right stance
    midL = tdL + dutyL * T * 0.5; midR = tdR + dutyR * T * 0.5
    bob = 0.030 * pulse(t, midL, 0.42, T) + 0.012 * pulse(t, midR, 0.38, T) - 0.022 * pulse(t, tdR + 0.12, 0.22, T) \
        - 0.012 * pulse(t, tdL + 0.1, 0.2, T)
    side = 0.034 * pkeys(t, T, [(0.0, 0.2), (0.35, 1.0), (0.75, 0.15), (1.05, -0.55)])
    surge = 0.03 * math.sin(w * t - 0.4) + 0.015 * math.sin(2 * w * t)
    P['pelvis'] = P['pelvis'] + V3(side, surge, bob - 0.02)
    mulQ(Q, 'pelvis', E(yaw=7 * math.sin(w * t + 0.3), roll=-5 * pkeys(t, T, [(0.0, 0.0), (0.35, 1.0), (0.75, 0.0), (1.05, -1.2)])))
    # torso: counter-twist, lurching side bend, forward pitch spikes on weak-leg contact
    lurch = pulse(t, tdR + 0.16, 0.3, T)
    mulQ(Q, 'spine_01', E(yaw=-4 * math.sin(w * t + 0.3), roll=3 * math.sin(w * t - 0.5)))
    mulQ(Q, 'spine_02', E(yaw=-5 * math.sin(w * t + 0.1), roll=5 * math.sin(w * t - 0.9), pitch=5 * lurch))
    mulQ(Q, 'spine_03', E(yaw=-4 * math.sin(w * t - 0.1), roll=-6 * lurch + 2, pitch=4 * lurch))
    # head: lags, lolls, occasional jerk
    mulQ(Q, 'neck_01', E(roll=-4 * math.sin(w * t - 1.3), pitch=-3 * lurch))
    mulQ(Q, 'neck_02', E(roll=6 * math.sin(w * t - 1.8), yaw=5 * math.sin(w * t - 1.2)))
    jerk = snap(t, 0.95, 0.05, 0.08, 0.25, T)
    mulQ(Q, 'head', E(roll=8 * math.sin(w * t - 2.2) + 10 * jerk, yaw=-8 * jerk, pitch=4 * math.sin(2 * w * t - 1.0)))
    ps.jaws(Q, 2.5 + 2.0 * math.sin(2 * w * t), asym=0.4)
    # arms: pendulum opposite to legs with lag; right arm hangs dead, left swings
    swL = math.sin(w * (t - 0.18) + math.pi)  # left arm swings forward when right leg forward
    swR = math.sin(w * (t - 0.30))
    P['arms']['l'] = nrm(V3(0.26 - 0.04 * side / 0.034, -0.30 - 0.30 * swL, -0.90))
    P['arms']['r'] = nrm(V3(-0.30, -0.22 - 0.14 * swR, -0.93))
    for s, sx in S:
        sw = swL if s == 'l' else swR
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=8 + 10 * max(0, sw)))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=6 + 8 * max(0, math.sin(w * (t - 0.35) + (math.pi if s == 'l' else 0)))))
        ps.talons(Q, s, curl=16 + 8 * math.sin(w * t * 2 + sx))
    contacts = [[round(tdL, 3), round((tdL + dutyL * T) % T, 3)], [round(tdR, 3), round((tdR + dutyR * T) % T, 3)]]
    return P, contacts


def clip_run(ps, t, T=19 / 30, v=4.6):
    """Fast predatory charge: low, pitched forward, long bounding strides, arms swept back/out."""
    P = ps.stance(hunch=1.0)
    Q = P['Q']
    w = 2 * math.pi / T
    tdL, duty = 0.0, 0.32
    tdR = T * 0.5 + 0.015
    fl, _, _ = gait_foot(t, T, tdL, duty, v, -0.20, 0.30, 46, 78, 70, 0.12, yaw=3, lift_shape=0.8)
    fr, _, _ = gait_foot(t, T, tdR, duty * 0.96, v, -0.18, 0.27, 46, 78, 70, -0.12, yaw=6, lift_shape=0.8)
    P['feet'] = {'l': fl, 'r': fr}
    # strong forward lean, low body; bounce (low at mid-stance, high in flight)
    mid1 = tdL + duty * T * 0.45; mid2 = tdR + duty * T * 0.45
    bounce = -0.055 * (pulse(t, mid1, 0.16, T) + pulse(t, mid2, 0.16, T)) + 0.02
    P['pelvis'] = P['pelvis'] + V3(0.012 * math.sin(w * t), -0.05 + 0.02 * math.sin(2 * w * t), -0.085 + bounce)
    mulQ(Q, 'pelvis', E(pitch=20, yaw=9 * math.sin(w * t + 0.4), roll=-4 * math.sin(w * t)))
    mulQ(Q, 'spine_01', E(pitch=8, yaw=-5 * math.sin(w * t + 0.4)))
    mulQ(Q, 'spine_02', E(pitch=9 + 4 * math.sin(2 * w * t + 1.2), yaw=-6 * math.sin(w * t + 0.2)))
    mulQ(Q, 'spine_03', E(pitch=8 + 3 * math.sin(2 * w * t + 0.8), yaw=-5 * math.sin(w * t)))
    mulQ(Q, 'neck_01', E(pitch=-18 - 4 * math.sin(2 * w * t + 0.5)))
    mulQ(Q, 'neck_02', E(pitch=-16))
    mulQ(Q, 'head', E(pitch=-14 + 5 * math.sin(2 * w * t), roll=4 * math.sin(w * t - 1.2)))
    ps.jaws(Q, 9 + 4 * math.sin(2 * w * t + 0.3), asym=0.2)
    # arms: swept back and out, pumping (opposite to legs), forearms trailing
    for s, sx in S:
        ph = w * t + (math.pi if s == 'l' else 0.0)
        sw = math.sin(ph)
        P['arms'][s] = nrm(V3(0.55 * sx, 0.55 + 0.55 * sw, -0.62 + 0.15 * sw))
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=-10 + 25 * max(0, -sw)))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=-8 + 18 * max(0, math.sin(ph - 0.8))))
        mulQ(Q, 'clavicle_' + s, E(roll=-6 * sx * sw, yaw=4 * sx * sw))
        ps.talons(Q, s, curl=10 + 10 * math.sin(ph - 1.2), spread=5)
    contacts = [[round(tdL, 3), round((tdL + duty * T) % T, 3)], [round(tdR, 3), round((tdR + duty * 0.96 * T) % T, 3)]]
    return P, contacts


def blend_P(Pa, Pb, u):
    """Linear-ish blend of two pose specs (rotation slerp via matrix average + re-orthonormalise)."""
    out = {'Q': {}, 'arms': {}, 'feet': {}}
    keysQ = set(Pa['Q']) | set(Pb['Q'])
    for k in keysQ:
        A = Pa['Q'].get(k, np.eye(3)); B = Pb['Q'].get(k, np.eye(3))
        Mx = A * (1 - u) + B * u
        U, _, Vt = np.linalg.svd(Mx)
        out['Q'][k] = U @ Vt
    out['pelvis'] = Pa['pelvis'] * (1 - u) + Pb['pelvis'] * u
    for s, _ in S:
        out['arms'][s] = nrm(Pa['arms'][s] * (1 - u) + Pb['arms'][s] * u)
        fa = Pa['feet'][s]; fb = Pb['feet'][s]
        f = {}
        for k in set(fa) | set(fb):
            va = fa.get(k, fb.get(k)); vb = fb.get(k, fa.get(k))
            f[k] = va * (1 - u) + vb * u if not isinstance(va, (int, float)) else va * (1 - u) + vb * u
        out['feet'][s] = f
    return out


def clip_attack_swipe(ps, t, D=1.1):
    """Two-arm talon swipe: coil (rear up, arms high/back), explosive cross-swipe, follow-through, recover."""
    P = ps.stance()
    Q = P['Q']
    a = ease_out(t / 0.30) if t < 0.30 else 1.0          # anticipation in
    sw = ease_in((t - 0.36) / 0.14, 2.2) if t > 0.36 else 0.0  # swipe (fast)
    sw = min(sw, 1.0)
    rec = ease((t - 0.62) / 0.48) if t > 0.62 else 0.0     # recover
    coil = a * (1 - sw)
    follow = sw * (1 - rec)
    # body: rear back + twist, then lunge forward/down through the swipe
    P['pelvis'] = P['pelvis'] + V3(0, 0.05 * coil - 0.10 * follow, 0.03 * coil - 0.05 * follow)
    mulQ(Q, 'pelvis', E(pitch=-6 * coil + 10 * follow))
    mulQ(Q, 'spine_02', E(pitch=-10 * coil + 12 * follow, yaw=8 * coil - 6 * follow))
    mulQ(Q, 'spine_03', E(pitch=-12 * coil + 14 * follow, yaw=6 * coil - 4 * follow))
    mulQ(Q, 'neck_01', E(pitch=8 * coil - 6 * follow))
    mulQ(Q, 'head', E(pitch=6 * coil - 10 * follow, roll=6 * follow))
    ps.jaws(Q, 12 * coil + 22 * follow, asym=0.3)
    for s, sx in S:
        # arms: high & wide back -> sweep across front and down
        up = nrm(V3(0.62 * sx, 0.35, 0.55))
        across = nrm(V3(-0.30 * sx, -0.85, -0.40))
        base = P['arms'][s]
        d = nrm(base * (1 - coil - follow) + up * coil + across * follow) if (coil + follow) > 0 else base
        if 0.36 < t < 0.56:  # sweep arc goes through the side (outward) for a wide swipe
            u = (t - 0.36) / 0.20
            arc = nrm(V3(0.95 * sx, -0.30, 0.05))
            d = nrm(d + arc * math.sin(math.pi * u) * 0.8)
        P['arms'][s] = d
        mulQ(Q, 'clavicle_' + s, E(roll=-12 * sx * coil, yaw=8 * sx * coil - 10 * sx * follow))
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=25 * coil - 10 * follow))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=20 * coil - 8 * follow))
        mulQ(Q, 'hand_' + s, arm_E(sx, flex=-15 * coil + 10 * follow))
        ps.talons(Q, s, curl=18 - 30 * coil + 25 * follow, spread=14 * coil)
    # small step forward with left foot during swipe
    st = ease((t - 0.30) / 0.2) * (1 - ease((t - 0.75) / 0.3))
    fl = P['feet']['l']
    lift = 0.06 * math.sin(math.pi * min(1, max(0, (t - 0.30) / 0.2))) + 0.05 * math.sin(math.pi * min(1, max(0, (t - 0.75) / 0.3)))
    fl['ball'] = fl['ball'] + V3(0, -0.16 * st, lift)
    return P


def clip_attack_lunge(ps, t, D=1.4):
    """Crouch, lunge forward with left step, head shoots out with pod opening wide, bite, recover."""
    P = ps.stance()
    Q = P['Q']
    c = ease(t / 0.38) if t < 0.38 else 1.0                       # crouch
    l = ease_out((t - 0.38) / 0.24, 2.5) if t > 0.38 else 0.0      # lunge
    b = ease_in((t - 0.66) / 0.08) if t > 0.66 else 0.0             # bite snap
    r = ease((t - 0.85) / 0.55) if t > 0.85 else 0.0                # recover
    crouch = c * (1 - l)
    lunge = l * (1 - r)
    P['pelvis'] = P['pelvis'] + V3(0, 0.06 * crouch - 0.42 * lunge, -0.10 * crouch - 0.06 * lunge)
    mulQ(Q, 'pelvis', E(pitch=6 * crouch + 14 * lunge))
    mulQ(Q, 'spine_01', E(pitch=4 * crouch + 6 * lunge))
    mulQ(Q, 'spine_02', E(pitch=6 * crouch + 8 * lunge, yaw=4 * lunge))
    mulQ(Q, 'spine_03', E(pitch=-6 * crouch + 6 * lunge))
    mulQ(Q, 'neck_01', E(pitch=-14 * crouch - 20 * lunge))
    mulQ(Q, 'neck_02', E(pitch=-10 * crouch - 14 * lunge))
    mulQ(Q, 'head', E(pitch=12 * crouch - 18 * lunge, roll=5 * lunge))
    open_ = 10 * crouch + 62 * l * (1 - b) + 4 * b
    open_ *= (1 - r) if r > 0 else 1
    shake = 4 * math.sin(t * 70) * l * (1 - b)
    ps.jaws(Q, open_ + shake, asym=0.15, maw_push=30 * l * (1 - b))
    for s, sx in S:
        base = P['arms'][s]
        reach = nrm(V3(0.38 * sx, -0.85, -0.30))
        back = nrm(V3(0.45 * sx, 0.40, -0.75))
        d = nrm(base * (1 - crouch - lunge) + back * crouch + reach * lunge)
        P['arms'][s] = d
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=15 * crouch - 5 * lunge))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=10 * crouch))
        ps.talons(Q, s, curl=18 - 25 * lunge + 30 * b * (1 - r), spread=12 * lunge)
    # left foot steps forward during lunge, returns during recovery
    stp = ease_out((t - 0.40) / 0.18) * (1 - ease((t - 0.95) / 0.35))
    lift = 0.10 * math.sin(math.pi * min(1, max(0, (t - 0.40) / 0.18))) + 0.07 * math.sin(math.pi * min(1, max(0, (t - 0.95) / 0.35)))
    P['feet']['l']['ball'] = P['feet']['l']['ball'] + V3(0.02, -0.38 * stp, lift)
    P['feet']['l']['pitch'] = 38 + 14 * lift / 0.1
    P['feet']['r']['pitch'] = 38 + 22 * lunge
    P['feet']['r']['toe'] = -18 * lunge
    return P


def clip_hit_react(ps, t, D=0.5):
    P = ps.stance()
    Q = P['Q']
    h = snap(t, 0.0, 0.07, 0.04, 0.38)
    h2 = snap(t, 0.04, 0.09, 0.02, 0.32)
    P['pelvis'] = P['pelvis'] + V3(0.01 * h, 0.06 * h, -0.02 * h)
    mulQ(Q, 'pelvis', E(pitch=-5 * h))
    mulQ(Q, 'spine_02', E(pitch=-10 * h, roll=4 * h))
    mulQ(Q, 'spine_03', E(pitch=-14 * h2, yaw=-8 * h2))
    mulQ(Q, 'neck_01', E(pitch=-10 * h2))
    mulQ(Q, 'head', E(pitch=-14 * h2, roll=12 * h2, yaw=10 * h))
    ps.jaws(Q, 14 * h2, asym=0.5)
    for s, sx in S:
        a = P['arms'][s]
        P['arms'][s] = nrm(a + V3(0.35 * sx, 0.25, 0.25) * h2)
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=-12 * h2))
        ps.talons(Q, s, curl=18 - 25 * h2, spread=10 * h2)
    P['feet']['r']['pitch'] = 38 + 10 * h
    return P


def clip_death(ps, t, D=2.0):
    """Stagger back, knees buckle, twist and collapse face-down; settles limp."""
    P = ps.stance()
    Q = P['Q']
    st = snap(t, 0.0, 0.10, 0.10, 0.4)                      # initial jolt
    buck = ease_in((t - 0.30) / 0.55, 1.6) if t > 0.30 else 0.0   # knees give
    fall = ease_in((t - 0.62) / 0.55, 2.0) if t > 0.62 else 0.0   # topple forward
    imp = snap(t, 1.17, 0.04, 0.02, 0.25)                    # ground impact bounce
    settle = ease((t - 1.25) / 0.75) if t > 1.25 else 0.0
    buck = min(buck, 1.0); fall = min(fall, 1.0)
    # pelvis path: drops to kneel then forward/down to lying
    knee_h = -0.38 * buck
    P['pelvis'] = P['pelvis'] + V3(0.03 * buck, 0.05 * st - 0.10 * buck - 0.48 * fall, knee_h - 0.33 * fall + 0.02 * imp)
    mulQ(Q, 'pelvis', E(pitch=-6 * st + 18 * buck + 52 * fall, roll=8 * buck - 4 * fall, yaw=10 * fall))
    mulQ(Q, 'spine_01', E(pitch=6 * buck + 6 * fall, roll=-4 * fall))
    mulQ(Q, 'spine_02', E(pitch=-10 * st + 8 * buck + 6 * fall, yaw=-8 * fall))
    mulQ(Q, 'spine_03', E(pitch=-12 * st + 10 * buck - 6 * fall))
    mulQ(Q, 'neck_01', E(pitch=-8 * st + 10 * buck - 18 * fall, roll=10 * fall))
    mulQ(Q, 'neck_02', E(pitch=-6 * fall, yaw=25 * fall))
    mulQ(Q, 'head', E(pitch=-12 * st + 6 * buck - 10 * fall, yaw=20 * fall, roll=-15 * fall))
    ps.jaws(Q, 18 * st + 10 * buck + 24 * fall * (1 - 0.4 * settle), asym=0.5)
    for s, sx in S:
        a0 = P['arms'][s]
        out = nrm(V3(0.55 * sx, -0.35, -0.75))
        flop = nrm(V3(0.45 * sx, -0.30, 0.10)) if s == 'l' else nrm(V3(-0.20, 0.55, -0.10))
        d = nrm(a0 * (1 - buck) + out * buck)
        d = nrm(d * (1 - fall) + flop * fall)
        P['arms'][s] = d
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=-8 * fall + 10 * settle))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=12 * settle))
        ps.talons(Q, s, curl=18 + 20 * fall * (1 - settle) + 35 * settle, spread=8 * fall)
    # legs: IK while kneeling, then FK collapse (knees on floor, feet trailing)
    if fall < 0.02:
        P['feet']['l']['pitch'] = 38 + 30 * buck; P['feet']['r']['pitch'] = 38 + 32 * buck
        P['feet']['l']['toe'] = -20 * buck; P['feet']['r']['toe'] = -20 * buck
    else:
        P['feet'] = {}
        u = fall
        for s, sx in S:
            Q['thigh_' + s] = leg_E(sx, flex=lerp(70, -4 + 6 * (s == 'l'), u), abd=lerp(6, 9, u))
            Q['calf_' + s] = leg_E(sx, flex=-lerp(115, 28 + 14 * (s == 'l'), u))
            Q['foot_' + s] = leg_E(sx, flex=lerp(-35, 35, u))
            Q['ball_' + s] = leg_E(sx, flex=10)
    return P


def clip_emerge(ps, t, D=2.5):
    """Crawl out of a wall vent (opening centred ~1.0 m high, wall plane at local +Y = 1.2 m behind root).
    Head and arms first, torso slides out horizontally, drops, lands on talons, legs follow, rises to stance."""
    P = ps.stance()
    Q = P['Q']
    # phases
    a = ease((t - 0.00) / 0.70)   # reach out (head/arms out, torso horizontal at vent height)
    s1 = ease((t - 0.35) / 0.85)  # slide forward out of vent
    drop = ease_in((t - 1.05) / 0.35, 2) if t > 1.05 else 0.0  # fall to floor
    drop = min(drop, 1.0)
    rise = ease((t - 1.55) / 0.95) if t > 1.55 else 0.0  # get up
    land = snap(t, 1.40, 0.05, 0.05, 0.25)
    horiz = 1.0 - rise
    # pelvis path (local frame): starts deep in the wall (+Y) at vent height, ends at stance
    y = lerp(lerp(2.15, 1.55, a), 0.55, s1)
    y = lerp(y, 0.10, drop * 0.5)
    y = lerp(y, 0.0, rise)
    zh = lerp(0.0, -0.62, drop) + 0.03 * land
    zh = lerp(zh, 0.0, rise) - 0.02 * land
    # body pitched horizontal (face down, head forward) while in vent: pitch ~ +80 deg about X
    pitch_body = lerp(78, 62, drop) * horiz
    P['pelvis'] = P['pelvis'] * rise + V3(0, y, 0.10 * (1 - rise) + zh)
    mulQ(Q, 'pelvis', E(pitch=pitch_body))
    mulQ(Q, 'spine_02', E(pitch=-6 * (1 - drop) * horiz + 6 * drop * horiz, roll=4 * math.sin(t * 9) * (1 - drop)))
    mulQ(Q, 'spine_03', E(pitch=8 * drop * horiz, yaw=5 * math.sin(t * 7) * (1 - drop)))
    mulQ(Q, 'neck_01', E(pitch=-35 * horiz))
    mulQ(Q, 'neck_02', E(pitch=-25 * horiz, roll=8 * math.sin(t * 5)))
    mulQ(Q, 'head', E(pitch=-10 * horiz, yaw=12 * math.sin(t * 3.2) * horiz))
    ps.jaws(Q, 6 + 18 * pulse(t, 0.45, 0.3) + 10 * land, asym=0.4)
    # arms: reach forward/down to floor while torso out, then plant (pull) and push up
    for s, sx in S:
        reach = nrm(V3(0.35 * sx, -0.75, -0.55 * a))
        plant = nrm(V3(0.30 * sx, -0.25, -0.95))
        P['arms'][s] = nrm(lerp(reach, plant, ease((t - 0.85 - 0.08 * (s == 'r')) / 0.45)) * horiz + P['arms'][s] * rise)
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=-10 * horiz + 25 * land))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=-8 * horiz))
        ps.talons(Q, s, curl=lerp(-5, 40, ease((t - 0.8) / 0.3)) * horiz + 18 * rise, spread=10 * horiz)
    # legs trail in the vent (FK) until drop, then swing down and plant
    if rise < 0.35:
        P['feet'] = {}
        for s, sx in S:
            trail = 1 - drop
            Q['thigh_' + s] = leg_E(sx, flex=lerp(-5, 75, drop) + 6 * math.sin(t * 6 + sx), abd=4)
            Q['calf_' + s] = leg_E(sx, flex=-lerp(15, 110, drop))
            Q['foot_' + s] = leg_E(sx, flex=lerp(-40, -10, drop))
            if rise > 0:
                pass
    else:
        u = (rise - 0.35) / 0.65
        for s, sx in S:
            f = P['feet'][s]
            f['pitch'] = lerp(70, 38, u)
            f['toe'] = lerp(-25, 0, u)
    return P


def clip_scream(ps, t, D=1.8):
    """Rear up, arms flung wide, head pod splits wide open with the maw pushed out, shaking, then closes."""
    P = ps.stance()
    Q = P['Q']
    up = ease_out(t / 0.35) if t < 0.35 else 1.0
    down = ease((t - 1.35) / 0.45) if t > 1.35 else 0.0
    k = up * (1 - down)
    shake = math.sin(t * 58) * 0.6 + math.sin(t * 37 + 1) * 0.4
    vib = k * (1 - 0.5 * down) * (t > 0.3)
    P['pelvis'] = P['pelvis'] + V3(0, 0.05 * k, 0.05 * k)
    mulQ(Q, 'pelvis', E(pitch=-6 * k))
    mulQ(Q, 'spine_01', E(pitch=-4 * k))
    mulQ(Q, 'spine_02', E(pitch=-8 * k + 1.2 * shake * vib))
    mulQ(Q, 'spine_03', E(pitch=-12 * k, roll=1.5 * shake * vib))
    mulQ(Q, 'neck_01', E(pitch=6 * k))
    mulQ(Q, 'neck_02', E(pitch=4 * k + 2 * shake * vib))
    mulQ(Q, 'head', E(pitch=3 * k + 3 * shake * vib, roll=2.5 * shake * vib, yaw=2 * math.sin(t * 23) * vib))
    open_ = 62 * ease_out(min(1.0, t / 0.45), 2.5) * (1 - down) + 4 * shake * vib
    ps.jaws(Q, open_, asym=0.08, maw_push=35 * k)
    for s, sx in S:
        wide = nrm(V3(0.92 * sx, -0.10, -0.25))
        P['arms'][s] = nrm(P['arms'][s] * (1 - k) + wide * k)
        mulQ(Q, 'clavicle_' + s, E(roll=-10 * sx * k, yaw=10 * sx * k))
        mulQ(Q, 'lowerarm_' + s, arm_E(sx, flex=-8 * k + 2 * shake * vib))
        mulQ(Q, 'lowerarm_ext_' + s, arm_E(sx, flex=-6 * k))
        mulQ(Q, 'hand_' + s, arm_E(sx, flex=-15 * k))
        ps.talons(Q, s, curl=18 - 35 * k + 4 * shake * vib, spread=20 * k)
    return P
