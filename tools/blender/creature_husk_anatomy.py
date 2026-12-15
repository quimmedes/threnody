"""Husk anatomy: skeleton joints + SDF sculpt (numpy). Used by build_husk.py.

Blender axes: Z up, creature faces -Y, creature's left = +X. Bind pose: mild hunch, A-pose arms.
Every SDF leaf carries tags {'bone': <deform bone>, 'grp': skin|flesh|gore|bone|teeth}.
"""
import math
import numpy as np
from creature_sdf import (Noise, Group, RoundCone, Ellipsoid, Box, Plane, Torus, Func, Displace, chain, bezier,
                          nrm, frame_from, rot_axis, smin, smax, BIG)

V3 = lambda *a: np.array(a, dtype=np.float64)
SIDES = (('l', 1.0), ('r', -1.0))


# =========================================================================================== skeleton
def husk_joints():
    J = {}
    J['root'] = V3(0, 0, 0)
    J['pelvis'] = V3(0, 0.030, 1.000)
    J['spine_01'] = V3(0, 0.035, 1.110)
    J['spine_02'] = V3(0, 0.048, 1.265)
    J['spine_03'] = V3(0, 0.062, 1.425)
    J['neck_01'] = V3(0, 0.046, 1.578)
    J['neck_02'] = V3(0, 0.012, 1.668)
    J['head'] = V3(0, -0.020, 1.748)
    J['head_end'] = V3(0, -0.034, 1.965)
    for s, sx in SIDES:
        J['clav_' + s] = V3(0.020 * sx, -0.075, 1.550)
        J['shoulder_' + s] = V3(0.192 * sx, 0.028, 1.522)
        d1 = nrm(V3(0.70 * sx, -0.05, -0.712))
        J['elbow_' + s] = J['shoulder_' + s] + d1 * 0.36
        d2 = nrm(V3(0.64 * sx, -0.19, -0.745))
        J['wrist1_' + s] = J['elbow_' + s] + d2 * 0.30
        d3 = nrm(V3(0.57 * sx, -0.29, -0.77))
        J['wrist2_' + s] = J['wrist1_' + s] + d3 * 0.26
        J['knuckle_' + s] = J['wrist2_' + s] + d3 * 0.095
        J['d1_' + s], J['d2_' + s], J['d3_' + s] = d1, d2, d3
        J['hip_' + s] = V3(0.104 * sx, 0.015, 1.018)
        J['knee_' + s] = V3(0.124 * sx, -0.048, 0.560)
        J['ankle_' + s] = V3(0.134 * sx, 0.082, 0.158)
        J['ball_' + s] = V3(0.146 * sx, -0.118, 0.036)
        J['toe_' + s] = V3(0.150 * sx, -0.205, 0.014)
        # hand frame: palm normal points medially/back, spread axis across knuckles
        pn = V3(-1.0 * sx, 0.35, 0.05)
        pn = nrm(pn - d3 * np.dot(pn, d3))
        sp = nrm(np.cross(d3, pn))
        J['palm_n_' + s] = pn; J['spread_' + s] = sp
        # talons: (base, mid, tip) for 3 talons
        for k, off in enumerate((-1, 0, 1)):
            base = J['knuckle_' + s] + sp * (0.021 * off) - d3 * 0.006 * abs(off)
            L = 0.245 if off == 0 else 0.205
            fan = rot_axis(pn, math.radians(9 * off * sx)) @ d3
            pts = talon_curve(base, fan, pn, L)
            J[f'talon_{k + 1}_{s}'] = pts
    return J


def talon_curve(base, d, pn, L, n=13, hook=1.25):
    """Hooked talon centreline: starts along d, curls toward palm normal pn (radians of total curl = hook)."""
    pts = [base]
    p = base.copy(); cur = nrm(d)
    axis = nrm(np.cross(cur, pn))  # rotate cur toward pn about this axis
    for i in range(1, n):
        t = i / (n - 1)
        ang = hook * (t ** 1.6) - hook * (((i - 1) / (n - 1)) ** 1.6)
        cur = rot_axis(axis, ang) @ cur
        p = p + cur * (L / (n - 1))
        pts.append(p.copy())
    return np.array(pts)


def husk_bones(J):
    """Bone list for creature_rig.build_armature."""
    B = []

    def b(name, h, t, parent=None, connect=False, roll=0.0):
        B.append(dict(name=name, head=tuple(map(float, h)), tail=tuple(map(float, t)), parent=parent, connect=connect, roll=roll))

    b('root', J['root'], J['root'] + V3(0, 0, 0.12))
    b('pelvis', J['pelvis'], J['spine_01'], 'root')
    b('spine_01', J['spine_01'], J['spine_02'], 'pelvis', True)
    b('spine_02', J['spine_02'], J['spine_03'], 'spine_01', True)
    b('spine_03', J['spine_03'], J['neck_01'], 'spine_02', True)
    b('neck_01', J['neck_01'], J['neck_02'], 'spine_03', True)
    b('neck_02', J['neck_02'], J['head'], 'neck_01', True)
    b('head', J['head'], J['head_end'], 'neck_02', True)
    # head halves (seed pod) hinge at back-bottom of skull; maw = inner core with tooth rings
    for s, sx in SIDES:
        b('jaw_' + s, V3(0.012 * sx, 0.086, 1.805), V3(0.040 * sx, -0.090, 1.835), 'head')
    b('maw', V3(0, 0.022, 1.790), V3(0, -0.080, 1.834), 'head')
    for s, sx in SIDES:
        b('clavicle_' + s, J['clav_' + s], J['shoulder_' + s], 'spine_03')
        b('upperarm_' + s, J['shoulder_' + s], J['elbow_' + s], 'clavicle_' + s)
        b('lowerarm_' + s, J['elbow_' + s], J['wrist1_' + s], 'upperarm_' + s, True)
        b('lowerarm_ext_' + s, J['wrist1_' + s], J['wrist2_' + s], 'lowerarm_' + s, True)
        b('hand_' + s, J['wrist2_' + s], J['knuckle_' + s], 'lowerarm_ext_' + s, True)
        for k in range(3):
            pts = J[f'talon_{k + 1}_{s}']
            m = len(pts) // 2
            b(f'talon_{k + 1}_01_{s}', pts[0], pts[m], 'hand_' + s)
            b(f'talon_{k + 1}_02_{s}', pts[m], pts[-1], f'talon_{k + 1}_01_{s}', True)
        b('thigh_' + s, J['hip_' + s], J['knee_' + s], 'pelvis')
        b('calf_' + s, J['knee_' + s], J['ankle_' + s], 'thigh_' + s, True)
        b('foot_' + s, J['ankle_' + s], J['ball_' + s], 'calf_' + s, True)
        b('ball_' + s, J['ball_' + s], J['toe_' + s], 'foot_' + s, True)
    return B


# =========================================================================================== helpers
class LimbFrame:
    def __init__(self, a, b, front, sx):
        self.a = np.asarray(a, float); self.b = np.asarray(b, float)
        y = nrm(self.b - self.a)
        z = nrm(np.asarray(front, float) - y * np.dot(front, y))
        x = np.cross(y, z)
        if np.dot(x, [sx, 0, 0]) < 0: x = -x
        self.x, self.y, self.z = x, y, z
        self.L = np.linalg.norm(self.b - self.a)
        self.R = np.stack([x, y, z], 1)

    def p(self, t, lat=0.0, ant=0.0):
        return self.a + (self.b - self.a) * t + self.x * lat + self.z * ant


def T(bone, grp='skin', **kw):
    d = {'bone': bone, 'grp': grp}
    d.update(kw)
    return d


# =========================================================================================== sculpt
REFS = {}
CLS = []  # (node, grp, bias): group-level classifier SDFs (surface of each material region)


def husk_sdf(J, seed=7, detail=1.0):
    CLS.clear()
    REFS.pop('dark_carves', None)
    nz = Noise(seed)
    nz2 = Noise(seed + 11)
    nz3 = Noise(seed + 23)
    root = Group()

    # ------------------------------------------------------------------ TORSO (skin group)
    torso = Group()
    # ribcage: two ellipsoids blended, displaced by rib ridges
    rc = Group()
    rc.add(Ellipsoid(V3(0, 0.000, 1.478), (0.116, 0.090, 0.118), tags=T('spine_03')))
    rc.add(Ellipsoid(V3(0, -0.004, 1.360), (0.136, 0.100, 0.150), tags=T('spine_02')), 0.07)
    ribc = V3(0, -0.004, 1.40)

    def rib_disp(P):
        q = P - ribc
        th = np.arctan2(q[:, 0], -q[:, 1])  # 0 = front, +-pi = back
        fa = 1.0 - np.abs(th) / math.pi  # 1 front .. 0 back
        zr = P[:, 2] + 0.115 * fa  # ribs slope down toward the front
        s = (zr - 1.235) / 0.0335
        prof = (0.5 + 0.5 * np.cos(2 * math.pi * s)) ** 1.6
        # masks: fade at sternum (front centre), below costal margin, top (clavicle area) and spine
        m_front = np.clip((np.abs(th) - 0.16) / 0.22, 0, 1)
        cm = 1.235 + 0.085 * np.clip(fa - 0.25, 0, 1) / 0.75 + 0.0 * fa  # costal margin height
        m_low = np.clip((P[:, 2] - cm) / 0.03, 0, 1)
        m_top = np.clip((1.585 - P[:, 2]) / 0.06, 0, 1)
        m_back = np.clip((math.pi - np.abs(th)) / 0.55, 0, 1)
        jitter = 0.65 + 0.35 * nz.noise(P * 9.0)
        return -0.0075 * prof * m_front * m_low * m_top * m_back * jitter

    torso.add(Displace(rc, rib_disp, 0.01))
    torso.add(RoundCone(V3(0, -0.097, 1.535), V3(0, -0.103, 1.330), 0.013, 0.010, tags=T('spine_03')), 0.02)  # sternum
    torso.add(Ellipsoid(V3(0, -0.098, 1.300), (0.018, 0.010, 0.025), tags=T('spine_02')), 0.02)  # xiphoid
    # abdomen (sunken) + rectus
    torso.add(Ellipsoid(V3(0, 0.006, 1.180), (0.098, 0.070, 0.105), tags=T('spine_01')), 0.06)
    for sx in (1, -1):
        torso.add(Ellipsoid(V3(0.033 * sx, -0.052, 1.150), (0.030, 0.016, 0.085), tags=T('spine_01')), 0.025)
        torso.add(Ellipsoid(V3(0.038 * sx, 0.062, 1.190), (0.030, 0.030, 0.13), tags=T('spine_01')), 0.03)  # erector
        torso.add(Ellipsoid(V3(0.085 * sx, -0.020, 1.205), (0.030, 0.055, 0.075), R=rot_axis((0, 1, 0), -0.25 * sx), tags=T('spine_01')), 0.03)  # oblique
    # pelvis
    torso.add(Ellipsoid(V3(0, 0.014, 1.030), (0.128, 0.086, 0.085), tags=T('pelvis')), 0.05)
    for sx in (1, -1):
        # iliac crest: a low ridge under the skin (front spine prominent, back buried under the wasted gluteals)
        crest = bezier(V3(0.098 * sx, -0.060, 1.050), V3(0.128 * sx, -0.034, 1.098), V3(0.118 * sx, 0.040, 1.100), V3(0.050 * sx, 0.066, 1.072), 9)
        torso.add(chain(crest, np.linspace(0.0105, 0.0075, 9), tags=T('pelvis')), 0.035)
        torso.add(Ellipsoid(V3(0.068 * sx, 0.052, 0.968), (0.056, 0.034, 0.072), tags=T('pelvis')), 0.035)  # gluteal (wasted, flat)
    torso.add(Ellipsoid(V3(0, -0.045, 0.945), (0.068, 0.045, 0.052), tags=T('pelvis')), 0.04)  # pubic
    torso.add(Ellipsoid(V3(0, 0.075, 1.035), (0.035, 0.025, 0.06), tags=T('pelvis')), 0.03)  # sacrum
    # shoulders / neck
    for s, sx in SIDES:
        cl = bezier(V3(0.018 * sx, -0.092, 1.548), V3(0.075 * sx, -0.105, 1.555), V3(0.135 * sx, -0.065, 1.575), V3(0.178 * sx, 0.000, 1.572), 8)
        torso.add(chain(cl, np.linspace(0.0105, 0.009, 8), tags=T('clavicle_' + s)), 0.026)
        torso.add(Ellipsoid(V3(0.183 * sx, 0.022, 1.565), (0.026, 0.032, 0.016), tags=T('clavicle_' + s)), 0.02)  # acromion
        torso.add(Ellipsoid(V3(0.090 * sx, 0.046, 1.574), (0.078, 0.036, 0.028), R=rot_axis((0, 1, 0), 0.32 * sx), tags=T('spine_03')), 0.03)  # trapezius
        torso.add(Ellipsoid(V3(0.093 * sx, 0.092, 1.468), (0.060, 0.020, 0.088), R=rot_axis((0, 0, 1), -0.25 * sx) @ rot_axis((0, 1, 0), 0.18 * sx), tags=T('spine_03')), 0.03)  # scapula
        torso.add(Ellipsoid(V3(0.098 * sx, -0.070, 1.488), (0.062, 0.016, 0.036), R=rot_axis((0, 1, 0), 0.42 * sx) @ rot_axis((0, 0, 1), 0.30 * sx), tags=T('spine_03')), 0.03)  # pectoral (wasted sheet)
        # lats
        torso.add(Ellipsoid(V3(0.112 * sx, 0.045, 1.38), (0.035, 0.045, 0.12), R=rot_axis((0, 1, 0), -0.2 * sx), tags=T('spine_02')), 0.04)
    # neck
    torso.add(RoundCone(V3(0, 0.030, 1.555), V3(0, 0.020, 1.668), 0.050, 0.046, tags=T('neck_01')), 0.04)
    torso.add(RoundCone(V3(0, 0.020, 1.668), V3(0, 0.000, 1.770), 0.046, 0.042, tags=T('neck_02')), 0.03)
    for s, sx in SIDES:
        scm = bezier(V3(0.050 * sx, 0.018, 1.785), V3(0.048 * sx, -0.010, 1.72), V3(0.032 * sx, -0.060, 1.62), V3(0.017 * sx, -0.088, 1.556), 7)
        torso.add(chain(scm, np.linspace(0.0095, 0.008, 7), tags=T('neck_02')), 0.022)
    torso.add(RoundCone(V3(0, -0.040, 1.590), V3(0, -0.050, 1.705), 0.0165, 0.016, tags=T('neck_01')), 0.02)  # trachea
    torso.add(Ellipsoid(V3(0, -0.054, 1.668), (0.013, 0.010, 0.016), tags=T('neck_01')), 0.016)  # larynx

    # ------------------------------------------------------------------ ARMS
    arms = Group()
    for s, sx in SIDES:
        sh, el, w1, w2, kn = J['shoulder_' + s], J['elbow_' + s], J['wrist1_' + s], J['wrist2_' + s], J['knuckle_' + s]
        fr = V3(0, -1, 0)
        U = LimbFrame(sh, el, fr, sx)
        Fa = LimbFrame(el, w1, fr, sx)
        Fb = LimbFrame(w1, w2, fr, sx)
        ua, la, le, hd = 'upperarm_' + s, 'lowerarm_' + s, 'lowerarm_ext_' + s, 'hand_' + s
        g = Group()
        g.add(Ellipsoid(U.p(0.08, 0.008, 0.0), (0.044, 0.07, 0.046), R=U.R, tags=T(ua)))  # deltoid
        g.add(RoundCone(U.p(0.0), U.p(1.0), 0.022, 0.018, tags=T(ua)), 0.03)  # humerus
        g.add(Ellipsoid(U.p(0.52, 0.0, 0.014), (0.024, 0.115, 0.025), R=U.R, tags=T(ua)), 0.025)  # biceps
        g.add(Ellipsoid(U.p(0.42, 0.004, -0.017), (0.028, 0.13, 0.027), R=U.R, tags=T(ua)), 0.025)  # triceps
        g.add(Ellipsoid(U.p(0.98, 0.0, -0.024), (0.017, 0.020, 0.016), R=U.R, tags=T(la)), 0.015)  # olecranon
        for side in (1, -1):
            g.add(Ellipsoid(U.p(0.97, 0.024 * side, -0.004), (0.014, 0.016, 0.013), R=U.R, tags=T(ua)), 0.012)  # epicondyles
        # forearm
        g.add(RoundCone(Fa.p(0.0, 0.0, -0.012), Fa.p(1.0, 0.0, -0.006), 0.0135, 0.011, tags=T(la)), 0.02)  # ulna
        g.add(RoundCone(Fa.p(0.04, 0.012, 0.004), Fa.p(1.0, 0.006, 0.006), 0.011, 0.012, tags=T(la)), 0.012)  # radius
        g.add(Ellipsoid(Fa.p(0.27, 0.012, 0.004), (0.028, 0.10, 0.024), R=Fa.R, tags=T(la)), 0.02)  # forearm muscle
        g.add(Ellipsoid(Fa.p(0.30, -0.010, 0.006), (0.020, 0.09, 0.02), R=Fa.R, tags=T(la)), 0.02)
        # tendon ridges down the distal forearm (flexors front, extensors back) + wrist bones (ulnar head, radial styloid)
        for (lat, ant, r0) in ((0.015, 0.011, 0.0046), (0.004, 0.016, 0.0042), (-0.009, 0.013, 0.0040),
                               (0.012, -0.013, 0.0044), (-0.004, -0.015, 0.0038)):
            g.add(RoundCone(Fa.p(0.36, lat * 1.3, ant * 1.35), Fa.p(0.97, lat, ant), r0, r0 * 0.8, tags=T(la)), 0.0055)
        g.add(Ellipsoid(Fa.p(0.93, -0.014, -0.011), (0.0095, 0.0105, 0.009), R=Fa.R, tags=T(la)), 0.007)  # ulnar head
        g.add(Ellipsoid(Fa.p(0.96, 0.016, 0.004), (0.008, 0.010, 0.0085), R=Fa.R, tags=T(la)), 0.007)  # radial styloid
        # extra joint: bony condyles
        g.add(Ellipsoid(Fa.p(1.0), (0.024, 0.026, 0.019), R=Fa.R, tags=T(le)), 0.016)
        # ext segment: two bones + tendons, skeletal
        g.add(RoundCone(Fb.p(0.0, 0.008, 0.0), Fb.p(1.0, 0.006, 0.0), 0.011, 0.0085, tags=T(le)), 0.012)
        g.add(RoundCone(Fb.p(0.0, -0.008, -0.004), Fb.p(1.0, -0.006, -0.002), 0.010, 0.008, tags=T(le)), 0.012)
        g.add(Ellipsoid(Fb.p(0.28, 0.0, 0.006), (0.021, 0.085, 0.017), R=Fb.R, tags=T(le)), 0.015)
        for (lat, ant) in ((0.011, 0.011), (-0.004, 0.013), (0.0, -0.013)):
            g.add(RoundCone(Fb.p(0.15, lat, ant), Fb.p(0.98, lat * 0.7, ant * 0.8), 0.0048, 0.0042, tags=T(le)), 0.006)
        g.add(Ellipsoid(Fb.p(1.0), (0.020, 0.017, 0.015), R=Fb.R, tags=T(hd)), 0.012)  # wrist knob
        for (lat, ant, t_, r_) in ((0.013, 0.008, 0.97, 0.0072), (-0.012, 0.009, 1.0, 0.0068), (0.004, -0.012, 0.99, 0.0075),
                                   (-0.014, -0.006, 0.95, 0.0065), (0.016, -0.004, 1.03, 0.006)):
            g.add(Ellipsoid(Fb.p(t_, lat, ant), (r_, r_ * 1.15, r_ * 0.9), R=Fb.R, tags=T(hd)), 0.004)  # carpal knuckles
        # hand: fused narrow palm
        d3 = J['d3_' + s]; pn = J['palm_n_' + s]; sp = J['spread_' + s]
        Rh = np.stack([sp, d3, pn], 1)
        g.add(Ellipsoid(w2 + d3 * 0.048, (0.034, 0.056, 0.016), R=Rh, tags=T(hd)), 0.018)
        for k in range(3):
            pts = J[f'talon_{k + 1}_{s}']
            n = len(pts); m = n // 2
            # fleshy sheath over the base (skin), then bone talon
            g.add(RoundCone(pts[0] - d3 * 0.012, pts[3], 0.0145, 0.0115, tags=T(f'talon_{k + 1}_01_{s}')), 0.012)
        arms.add(g, 0.0)
    # ------------------------------------------------------------------ LEGS
    legs = Group()
    for s, sx in SIDES:
        hp, kn_, an, bl, to = J['hip_' + s], J['knee_' + s], J['ankle_' + s], J['ball_' + s], J['toe_' + s]
        fr = V3(0, -1, 0)
        Th = LimbFrame(hp, kn_, fr, sx)
        Ca = LimbFrame(kn_, an, fr, sx)
        Ft = LimbFrame(an, bl, V3(0, 0, 1), sx)
        th, ca, ft, ba = 'thigh_' + s, 'calf_' + s, 'foot_' + s, 'ball_' + s
        g = Group()
        g.add(RoundCone(Th.p(0.02), Th.p(0.98), 0.024, 0.021, tags=T(th)))  # femur
        g.add(Ellipsoid(Th.p(0.10, 0.030, 0.0), (0.048, 0.08, 0.052), R=Th.R, tags=T(th)), 0.04)  # greater trochanter/hip
        g.add(Ellipsoid(Th.p(0.52, 0.026, 0.008), (0.033, 0.18, 0.036), R=Th.R, tags=T(th)), 0.03)  # vastus lateralis
        g.add(Ellipsoid(Th.p(0.78, -0.026, 0.018), (0.030, 0.085, 0.030), R=Th.R, tags=T(th)), 0.025)  # vastus medialis
        g.add(Ellipsoid(Th.p(0.42, 0.0, 0.030), (0.030, 0.19, 0.026), R=Th.R, tags=T(th)), 0.025)  # rectus femoris
        g.add(Ellipsoid(Th.p(0.48, 0.004, -0.033), (0.038, 0.19, 0.031), R=Th.R, tags=T(th)), 0.03)  # hamstrings
        g.add(Ellipsoid(Th.p(0.25, -0.036, -0.004), (0.033, 0.14, 0.038), R=Th.R, tags=T(th)), 0.03)  # adductors
        # knee
        g.add(Ellipsoid(Th.p(1.0, 0.0, 0.036), (0.021, 0.027, 0.012), R=Th.R, tags=T(ca)), 0.014)  # patella
        for side in (1, -1):
            g.add(Ellipsoid(Th.p(0.97, 0.027 * side, 0.002), (0.022, 0.03, 0.026), R=Th.R, tags=T(th)), 0.018)
        g.add(Ellipsoid(Ca.p(0.08, 0.0, 0.024), (0.016, 0.03, 0.012), R=Ca.R, tags=T(ca)), 0.012)  # tibial tuberosity
        # shin
        g.add(RoundCone(Ca.p(0.04, 0.0, 0.020), Ca.p(0.96, 0.0, 0.010), 0.017, 0.012, tags=T(ca)), 0.015)  # tibia
        g.add(RoundCone(Ca.p(0.06, 0.028, -0.010), Ca.p(0.96, 0.022, -0.002), 0.009, 0.008, tags=T(ca)), 0.012)  # fibula
        for side in (1, -1):
            g.add(Ellipsoid(Ca.p(0.27, 0.014 * side, -0.026), (0.023, 0.10, 0.025), R=Ca.R, tags=T(ca)), 0.022)  # gastrocnemius
        g.add(Ellipsoid(Ca.p(0.5, 0.0, -0.012), (0.024, 0.14, 0.020), R=Ca.R, tags=T(ca)), 0.02)  # soleus
        heel = an + V3(0, 0.026, -0.022)
        g.add(RoundCone(Ca.p(0.55, 0.0, -0.030), heel + V3(0, 0.002, 0.012), 0.0105, 0.0085, tags=T(ca)), 0.012)  # achilles
        for side in (1, -1):
            g.add(Ellipsoid(Ca.p(1.0, 0.021 * side, 0.0), (0.013, 0.014, 0.013), R=Ca.R, tags=T(ft)), 0.01)  # malleoli
        g.add(Ellipsoid(heel, (0.021, 0.030, 0.024), tags=T(ft)), 0.016)  # calcaneus
        # long foot (metatarsals), tendons on top
        g.add(Ellipsoid(Ft.p(0.50, 0.0, 0.002), (0.034, 0.125, 0.021), R=Ft.R, tags=T(ft)), 0.02)
        for lat in (-0.016, 0.0, 0.016):
            g.add(RoundCone(Ft.p(0.10, lat * 0.5, 0.018), Ft.p(0.92, lat, 0.012), 0.0045, 0.004, tags=T(ft)), 0.006)
        # toes: 3 long fused toes gripping down
        tdir = nrm(to - bl)
        for k, lat in enumerate((-0.022, 0.0, 0.022)):
            base = bl + Ft.x * lat
            tip = to + Ft.x * lat * 1.25 + V3(0, 0, -0.002) - tdir * (0.012 if k != 1 else 0.0)
            mid = (base + tip) / 2 + V3(0, 0, 0.012)
            pts = bezier(base, mid, tip + V3(0, 0, 0.006), tip, 6)
            g.add(chain(pts, np.linspace(0.0125, 0.0085, 6), tags=T(ba)), 0.012)
        legs.add(g, 0.0)

    # ------------------------------------------------------------------ assemble skin + global skin detail
    skin = Group()
    skin.add(torso)
    # arms/legs attach with moderate blend
    skin.add(arms, 0.035)
    skin.add(legs, 0.045)

    def skin_detail(P):
        # veins (raised ridged network), loose sagging skin, fine wrinkles. negative = outward
        # veins: only the crests of a ridged field (sparse branching lines, not a closed cell network)
        veins = np.clip((nz2.ridged(P * V3(9.0, 9.0, 5.0), octaves=2, sharp=10.0) - 0.72) / 0.28, 0, 1)
        vmask = np.clip(nz3.noise(P * 2.6) * 1.6 + 0.1, 0, 1)
        sag = nz.fbm(P * 7.0, 3)
        # loose skin: horizontal folds on the belly / flanks and over the knees and elbows
        belly = np.clip((P[:, 2] - 1.06) / 0.04, 0, 1) * np.clip((1.27 - P[:, 2]) / 0.05, 0, 1) * np.clip(-P[:, 1] / 0.03 + 0.6, 0, 1)
        folds = np.sin(P[:, 2] * 2 * math.pi / 0.026 + 5.0 * nz.noise(P * 9.0)) * belly * np.clip(nz2.noise(P * 6.0) + 0.6, 0, 1)
        wr = nz3.noise(P * V3(30, 30, 95))
        return -0.0026 * veins * vmask - 0.0016 * sag + 0.0010 * folds + 0.00045 * wr

    skin_d = Displace(skin, skin_detail, 0.005)
    root.add(skin_d)
    CLS.append((skin_d, 'skin', 0.0))

    # ------------------------------------------------------------------ SPINE SPLIT (trench along the back)
    def yback(z):
        return np.interp(z, [1.08, 1.20, 1.32, 1.44, 1.52, 1.60, 1.68, 1.74],
                         [0.080, 0.090, 0.098, 0.104, 0.100, 0.082, 0.058, 0.040])

    def wid(z):
        u = np.clip((z - 1.12) / (1.71 - 1.12), 0, 1)
        return 0.006 + 0.046 * np.sin(math.pi * u) ** 0.75

    REFS['yback'] = yback; REFS['wid'] = wid
    zs = np.linspace(1.12, 1.71, 16)
    cut = Group()
    for z in zs:
        cut.add(Ellipsoid(V3(0, yback(z) + 0.012, z), (float(wid(z)), 0.050, 0.030), tags=T('spine_02', 'gore')), 0.03)

    def cut_noise(P):
        return 0.0055 * nz.fbm(P * V3(30, 18, 14), 3)

    cutd = Displace(cut, cut_noise, 0.007)
    root.sub(cutd, 0.006)
    CLS.append((cutd, 'gore', -0.001))
    # rolled wound lips (skin) along both edges
    for sx in (1, -1):
        pts = np.array([V3(sx * float(wid(z)) * 0.98, float(yback(z)) - 0.001, z) for z in np.linspace(1.13, 1.70, 20)])
        rad = 0.004 + 0.0045 * np.sin(np.linspace(0, math.pi, 20)) ** 0.5
        lip = chain(pts, rad, tags=T('spine_02', 'skin'))
        lipd = Displace(lip, lambda P: 0.003 * nz3.fbm(P * 40, 2), 0.004)
        root.add(lipd, 0.009)
        CLS.append((lipd, 'skin', 0.0))
    # flesh mass in the trench (glistening red-black), lumpy & striated
    fl = Group()
    for z in np.linspace(1.13, 1.70, 18):
        w = float(wid(z))
        bone = 'spine_01' if z < 1.26 else ('spine_02' if z < 1.42 else ('spine_03' if z < 1.58 else 'neck_01'))
        fl.add(Ellipsoid(V3(0, float(yback(z)) - 0.030, z), (w * 0.95 + 0.004, 0.026, 0.030), tags=T(bone, 'flesh')), 0.02)

    def flesh_detail(P):
        stri = nz2.noise(P * V3(120, 120, 14))
        lump = nz.fbm(P * 45, 2)
        return 0.0012 * stri + 0.0035 * lump

    fld = Displace(fl, flesh_detail, 0.005)
    root.add(fld, 0.01)
    CLS.append((fld, 'flesh', 0.0005))
    # vertebral column knobs (bone) and paired spikes
    bones_cls = Group()
    rng = np.random.RandomState(seed)
    vz = np.arange(1.16, 1.70, 0.034)
    for i, z in enumerate(vz):
        bone = 'spine_01' if z < 1.26 else ('spine_02' if z < 1.42 else ('spine_03' if z < 1.58 else 'neck_01'))
        yb = float(yback(z)); w = float(wid(z))
        kn = root.add(Ellipsoid(V3(0, yb - 0.018, z), (0.010, 0.014, 0.011), tags=T(bone, 'bone')), 0.008)
        bones_cls.add(kn)
        for sx in (1, -1):
            if rng.rand() < 0.12: continue
            L = (0.03 + 0.11 * math.sin(math.pi * (z - 1.12) / 0.6) ** 1.2) * (0.55 + 0.6 * rng.rand())
            base = V3(sx * (0.35 * w + 0.004), yb - 0.022, z)
            d0 = nrm(V3(sx * (0.30 + 0.25 * rng.rand()), 0.85, 0.30 + 0.3 * rng.rand()))
            curl = nrm(V3(0, -0.2, 1.0))
            pts = [base]; p = base.copy(); cur = d0
            n = 7
            for j in range(1, n):
                cur = nrm(cur + curl * 0.16)
                p = p + cur * (L / (n - 1)); pts.append(p.copy())
            r0 = 0.0085 + 0.006 * min(L / 0.12, 1)
            broken = rng.rand() < 0.2
            rad = np.linspace(r0, 0.0035 if broken else 0.0009, n) * np.linspace(1.0, 0.85, n)
            spk = root.add(chain(np.array(pts), rad, tags=T(bone, 'bone')), 0.010)
            bones_cls.add(spk)

    # ------------------------------------------------------------------ EXPOSED BONE at the extra arm joint + talons
    for s, sx in SIDES:
        Fa = LimbFrame(J['elbow_' + s], J['wrist1_' + s], V3(0, -1, 0), sx)
        w1 = J['wrist1_' + s]
        # spur breaking out of the back of the extra joint
        sp_base = Fa.p(0.96, 0.004, -0.016)
        sp_tip = w1 + Fa.z * -0.048 + Fa.y * 0.012 + Fa.x * 0.006
        bones_cls.add(root.add(RoundCone(sp_base, sp_tip, 0.0105, 0.0022, tags=T('lowerarm_' + s, 'bone')), 0.008))
        # torn skin collar around the spur (gore)
        gc = root.add(Ellipsoid(Fa.p(0.95, 0.002, -0.020), (0.016, 0.016, 0.008), R=Fa.R, tags=T('lowerarm_' + s, 'gore')), 0.006)
        CLS.append((gc, 'gore', 0.0))
        for k in range(3):
            pts = J[f'talon_{k + 1}_{s}']
            n = len(pts); m = n // 2
            rad = np.concatenate([np.linspace(0.0118, 0.0088, m + 1), np.linspace(0.0088, 0.0007, n - m)[1:]])
            for j in range(n - 1):
                bone = f'talon_{k + 1}_01_{s}' if j < m else f'talon_{k + 1}_02_{s}'
                if j < 2: continue
                bones_cls.add(root.add(RoundCone(pts[j], pts[j + 1], rad[j], rad[j + 1], tags=T(bone, 'bone')), 0.004 if j > 2 else 0.01))
        # toe claws
        bl, to = J['ball_' + s], J['toe_' + s]
        Ft = LimbFrame(J['ankle_' + s], bl, V3(0, 0, 1), sx)
        tdir = nrm(to - bl)
        for k, lat in enumerate((-0.022, 0.0, 0.022)):
            tip = to + Ft.x * lat * 1.25 - tdir * (0.012 if k != 1 else 0.0)
            c0 = tip + V3(0, 0, 0.004)
            c1 = tip + tdir * 0.024 + V3(0, 0, -0.004)
            c2 = tip + tdir * 0.035 + V3(0, 0, -0.012)
            bones_cls.add(root.add(chain(np.array([c0, c1, c2]), [0.0075, 0.0045, 0.0012], tags=T('ball_' + s, 'bone')), 0.004))
    CLS.append((bones_cls, 'bone', 0.0008))

    # ------------------------------------------------------------------ HEAD (seed pod)
    root.add(husk_head_sdf(J, nz, nz2, nz3), 0.02)
    return root


def _smooth01(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _ray_surface(node, o, d, t_in=0.0, t_out=0.22, it=28):
    """Outer surface point of `node` along rays o + t d (inside at t_in, outside at t_out), by bisection."""
    o = np.atleast_2d(np.asarray(o, float)); d = np.atleast_2d(np.asarray(d, float))
    lo = np.full(len(o), t_in); hi = np.full(len(o), t_out)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        inside = node.eval(o + d * mid[:, None]) < 0
        lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
    return o + d * (0.5 * (lo + hi))[:, None]


def surf_y(node, x, z, y_out=-0.17, y_in=-0.03):
    """y of the front (-Y) surface of `node` at (x, z)."""
    x = np.atleast_1d(np.asarray(x, float)); z = np.atleast_1d(np.asarray(z, float))
    o = np.stack([x, np.full(len(x), y_in), z], 1)
    return _ray_surface(node, o, np.tile(V3(0, -1, 0), (len(x), 1)), 0.0, y_in - y_out)[:, 1]


MID_C = V3(0, 0.0, 1.850)  # seam angle centre: theta = 0 front (face), 90 crown, 180 back of the skull, -50 chin


def seam_theta(P):
    return np.degrees(np.arctan2(P[:, 2] - MID_C[2], -(P[:, 1] - MID_C[1])))


def mid_point(node, theta, x=0.0):
    """Point on the outer surface of `node` in the plane x = const at seam angle theta (deg)."""
    th = np.radians(np.atleast_1d(theta))
    d = np.stack([np.zeros(len(th)), -np.cos(th), np.sin(th)], 1)
    o = np.tile(MID_C + V3(x, 0, 0), (len(th), 1))
    return _ray_surface(node, o, d)


# seam tears (theta deg, width deg, extra half-gap m, depth of the V m): wide wedge-shaped notches in the outline
SEAM_TEARS = ((40.0, 7.0, 0.0040, 0.011), (88.0, 21.0, 0.0115, 0.018), (124.0, 6.0, 0.0050, 0.012),
              (157.0, 8.0, 0.0055, 0.013), (-47.0, 9.0, 0.0050, 0.012))
# swollen torn lips along the seam (theta deg, side, radius m): lumps in the outline, alternating valves
SEAM_LUMPS = ((26.0, 1, 0.0085), (62.0, -1, 0.0100), (78.0, 1, 0.0095), (103.0, -1, 0.0100), (113.0, 1, 0.0080),
              (137.0, -1, 0.0100), (146.0, 1, 0.0085), (176.0, -1, 0.0090))
SPLIT_EXTRA = 0.0030  # extra half-gap along the split lower face (nose to chin): gums + teeth show in it
# shrunken dead eye sunk at the back of the left socket under a drooping upper lid (the right socket is empty)
EYE_L = (V3(0.0325, -0.0735, 1.8450), (0.0052, 0.0041, 0.0050))
# gore only below this depth under the skin surface (m): the socket / nose / mouth rims stay skin, so the openings
# read as dark holes instead of red rings
GORE_DEPTH = {'socket': 0.0075, 'nose': 0.0055, 'mouth': 0.0050}


def husk_head_sdf(J, nz, nz2, nz3):
    """Split seed-pod head: two hollow skull-shell valves (jaw_l / jaw_r) around a fleshy maw core (maw).
    Closed: a ruined human head split down the middle - a low, rounded skull vault (no pod point) with a swollen growth
    bulging out of the right parietal, a ragged seam from crown to chin (torn wedge notches, swollen lips), heavy brow
    ridges over deep sockets (one shrunken milky eye, one empty), a rotted-out nasal aperture, lips shrunk back from
    blunt teeth, a split chin lined with gums and teeth, and a hard jaw line (gonial angles, ramus, chin).
    Open: valves swing apart on a hinge behind the skull exposing wet concave interiors with hooked teeth and the
    core's concentric tooth rings around the throat."""
    head = Group()
    halves = Group()
    REFS['halves'] = halves
    gap = 0.0045
    REFS['gap'] = gap
    REFS['split_gap'] = gap + SPLIT_EXTRA
    REFS['eye'] = EYE_L

    def base_shape(bone, sd):
        T = lambda b, grp='skin': {'bone': b, 'grp': grp, 'side': sd}
        g = Group()
        # skull vault: round and low (crown ~10 cm above the brow at rest), widest at the parietal eminences
        g.add(Ellipsoid(V3(0, 0.012, 1.872), (0.072, 0.086, 0.093), tags=T(bone)))  # cranium
        g.add(Ellipsoid(V3(0, -0.032, 1.897), (0.062, 0.056, 0.057), tags=T(bone)), 0.03)  # frontal bone (upright forehead)
        g.add(Ellipsoid(V3(0, 0.050, 1.872), (0.058, 0.046, 0.058), tags=T(bone)), 0.03)  # occiput
        for sx in (1, -1):
            g.add(Ellipsoid(V3(0.048 * sx, 0.024, 1.917), (0.026, 0.040, 0.030), tags=T(bone)), 0.03)  # parietal eminence
        # face: gaunt, bony
        g.add(Ellipsoid(V3(0, -0.050, 1.810), (0.054, 0.056, 0.074), tags=T(bone)), 0.04)  # face mass
        g.add(Ellipsoid(V3(0, -0.058, 1.765), (0.043, 0.046, 0.028), tags=T(bone)), 0.03)  # mandible body
        g.add(Ellipsoid(V3(0, -0.091, 1.749), (0.020, 0.016, 0.016), tags=T(bone)), 0.02)  # chin
        g.add(Ellipsoid(V3(0, -0.096, 1.872), (0.012, 0.008, 0.010), tags=T(bone)), 0.010)  # glabella
        g.add(RoundCone(V3(0, -0.098, 1.866), V3(0, -0.105, 1.849), 0.0075, 0.0065, tags=T(bone)), 0.010)  # nasal bones (stub)
        for sx in (1, -1):
            g.add(Ellipsoid(V3(0.012 * sx, -0.098, 1.745), (0.008, 0.007, 0.007), tags=T(bone)), 0.008)  # mental tubercle
            g.add(Ellipsoid(V3(0.049 * sx, -0.075, 1.834), (0.016, 0.017, 0.011), R=rot_axis((0, 0, 1), 0.5 * sx), tags=T(bone)), 0.014)  # cheekbone
            g.add(RoundCone(V3(0.057 * sx, -0.060, 1.834), V3(0.066 * sx, -0.014, 1.832), 0.0064, 0.0054, tags=T(bone)), 0.010)  # zygomatic arch
            g.add(Ellipsoid(V3(0.031 * sx, -0.089, 1.873), (0.023, 0.012, 0.0095), R=rot_axis((0, 1, 0), -0.16 * sx), tags=T(bone)), 0.010)  # heavy brow ridge
            g.add(Ellipsoid(V3(0.049 * sx, -0.081, 1.858), (0.008, 0.009, 0.014), R=rot_axis((0, 1, 0), 0.25 * sx), tags=T(bone)), 0.008)  # lateral orbital rim
            # jaw line: gonial angle, lower border of the mandible, ramus (reads from the front and 3/4)
            g.add(Ellipsoid(V3(0.047 * sx, -0.026, 1.761), (0.011, 0.015, 0.013), tags=T(bone)), 0.012)  # gonial angle
            g.add(RoundCone(V3(0.047 * sx, -0.024, 1.759), V3(0.020 * sx, -0.088, 1.741), 0.0085, 0.0072, tags=T(bone)), 0.012)  # jaw line
            g.add(RoundCone(V3(0.049 * sx, -0.022, 1.763), V3(0.058 * sx, -0.006, 1.808), 0.0075, 0.0068, tags=T(bone)), 0.012)  # ramus
            g.add(Ellipsoid(V3(0.062 * sx, -0.004, 1.834), (0.010, 0.022, 0.026), tags=T(bone)), 0.02)  # temporal ridge / ear root
        # swollen growth bulging out of the right parietal / temple (pod tissue pushing through the skull)
        sw = Group()
        sw.add(Ellipsoid(V3(-0.060, 0.016, 1.926), (0.036, 0.046, 0.038), tags=T(bone)))
        sw.add(Ellipsoid(V3(-0.081, -0.016, 1.893), (0.019, 0.023, 0.021), tags=T(bone)), 0.012)
        sw.add(Ellipsoid(V3(-0.046, 0.054, 1.951), (0.018, 0.020, 0.015), tags=T(bone)), 0.010)
        g.add(sw, 0.026)
        REFS['swell'] = sw
        # torn ear (left): ragged C of helix cartilage around a shallow concha, the lobe ripped away
        ec = V3(0.071, 0.008, 1.838); eb = nrm(V3(0.3, 1.0, 0.0))
        arc = np.array([ec + eb * (0.013 * math.cos(a)) + V3(0, 0, 0.019 * math.sin(a)) + V3(0.009 + 0.004 * math.cos(a), 0, 0)
                        for a in np.radians(np.linspace(-55, 205, 12))])
        g.add(chain(arc, np.linspace(0.0030, 0.0042, 12), tags=T(bone)), 0.004)
        g.add(Ellipsoid(ec + V3(0.004, 0.003, 0.002), (0.0055, 0.011, 0.016), R=rot_axis((0, 0, 1), 0.3), tags=T(bone)), 0.006)
        g.add(RoundCone(arc[0], arc[0] + V3(0.002, 0.004, -0.007), 0.003, 0.0012, tags=T(bone)), 0.002)  # torn edge
        # right: only a ragged stub around the canal
        g.add(Ellipsoid(V3(-0.071, 0.010, 1.840), (0.0055, 0.009, 0.012), tags=T(bone)), 0.006)
        return g

    def shape(bone, sd):
        """base shape + swollen torn lips along this valve's seam edge."""
        T = lambda b, grp='skin': {'bone': b, 'grp': grp, 'side': sd}
        g = base_shape(bone, sd)
        lumps = [(th, r) for th, side, r in SEAM_LUMPS if side == sd]
        if lumps:
            pts = mid_point(g, [th for th, _ in lumps], x=sd * 0.009)
            for (th, r), p in zip(lumps, pts):
                tr = np.radians(th)
                n_out = V3(0, -math.cos(tr), math.sin(tr))
                tang = V3(0, math.sin(tr), math.cos(tr))
                R = np.stack([V3(1, 0, 0), tang, n_out], 1)
                g.add(Ellipsoid(p - n_out * 0.0035 + V3(sd * 0.002, 0, 0), (r * 0.85, r * 1.25, r), R=R, tags=T(bone)), 0.006)
        return g

    def carve(g, bone, sd, skin_cls):
        """Carves (classified gore / flesh) + lips and gums. skin_cls receives only the skin-surface ops, so gore
        carves (sockets, nose, mouth) are not claimed by the skin classifier."""
        T = lambda b, grp='skin': {'bone': b, 'grp': grp, 'side': sd}
        def deep_gore(node, key):
            # classifier: the carve's surface counts as gore only deeper than GORE_DEPTH[key] under the skin surface
            # (skin_cls is complete by the time faces are classified)
            dmin = GORE_DEPTH[key]

            def f(P):
                d = np.abs(node.eval(P))
                return np.where(-skin_cls.eval(P) > dmin, d, 1.0)
            lo, hi = node.aabb
            return Func(f, (lo - 0.004, hi + 0.004))

        dark = REFS.setdefault('dark_carves', [])
        for sx in (1, -1):
            sock = Group()
            sock.add(Ellipsoid(V3(0.031 * sx, -0.086, 1.851), (0.017, 0.0065, 0.0145), R=rot_axis((0, 1, 0), 0.16 * sx),
                               tags=dict(T(bone, 'gore'), cutpen=1)))  # the orbit's opening (shallow: the rim)
            # behind the rim the orbit narrows to a funnel running back toward the optic canal: its walls face away from
            # a camera-mounted light (no wet glints, little diffuse), so the socket reads as a dark hole, not a red disc
            sock.add(RoundCone(V3(0.0315 * sx, -0.0850, 1.8505), V3(0.0330 * sx, -0.0710, 1.8490), 0.0125, 0.0028,
                               tags=dict(T(bone, 'gore'), cutpen=1)), 0.006)
            g.sub(sock, 0.004)  # deep socket under the brow
            CLS.append((deep_gore(sock, 'socket'), 'gore', -0.0010))
            if sd > 0:
                dark.append(('socket', sock))
            if sx > 0:
                # drooping upper lid: a fold of skin hanging from the funnel's roof 7-10 mm under the face, its edge lying
                # across the sunken eye just below the eye's centre (only a dull strip of the lower eye shows). Little
                # wider than the eye, so the dark socket shows around it.
                top, edge = V3(0.0325, -0.0805, 1.8585), V3(0.0325, -0.0791, 1.8442)
                ax = nrm(V3(1, 0.36, 0))  # yawed with the face, so the lateral end is recessed as deep as the medial
                ev = nrm(edge - top); ev = nrm(ev - ax * (ev @ ax)); ew = nrm(np.cross(ax, ev))
                lid = Ellipsoid((top + edge) / 2, (0.0068, np.linalg.norm(edge - top) / 2 + 0.0004, 0.0022),
                                R=np.stack([ax, ev, ew], 1), tags=T(bone, 'skin'))
                g.add(lid, 0.003); skin_cls.add(lid, 0.003)
                REFS['lid'] = lid
            hol = Ellipsoid(V3(0.058 * sx, -0.058, 1.799), (0.009, 0.022, 0.016), tags=T(bone, 'skin'))  # hollow cheek
            g.sub(hol, 0.016); skin_cls.sub(hol, 0.016)
            hol2 = Ellipsoid(V3(0.043 * sx, -0.089, 1.806), (0.011, 0.010, 0.015), R=rot_axis((0, 0, 1), -0.5 * sx), tags=T(bone, 'skin'))  # sunken cheek
            g.sub(hol2, 0.012); skin_cls.sub(hol2, 0.012)
            if sx > 0:  # (right temple is filled by the swelling)
                # temple hollow: a broad, shallow (~5 mm) temporal fossa right behind the orbit (a deeper, eye-sized
                # pit above the ear read as a second socket in profile)
                tem = Ellipsoid(V3(0.0740, -0.036, 1.874), (0.012, 0.026, 0.021), tags=T(bone, 'skin'))
                g.sub(tem, 0.014); skin_cls.sub(tem, 0.014)
        # rotted-out nose: pear-shaped nasal aperture under the nasal-bone stub
        nose = Group()
        nose.add(Ellipsoid(V3(0, -0.102, 1.8275), (0.0165, 0.0150, 0.0105), tags=dict(T(bone, 'gore'), cutpen=1)))
        nose.add(Ellipsoid(V3(0, -0.102, 1.8415), (0.0085, 0.0135, 0.0100), tags=dict(T(bone, 'gore'), cutpen=1)), 0.006)
        g.sub(nose, 0.002)
        CLS.append((deep_gore(nose, 'nose'), 'gore', -0.0010))
        if sd > 0:
            dark.append(('nose', nose))
        # lips shrunk back from the teeth: a grimacing opening, gum ridges, thin retracted lip rolls
        mouth = Ellipsoid(V3(0, -0.1020, 1.794), (0.0315, 0.0100, 0.0125), tags=dict(T(bone, 'gore'), cutpen=1))
        g.sub(mouth, 0.003)
        CLS.append((deep_gore(mouth, 'mouth'), 'gore', -0.0008))
        if sd > 0:
            dark.append(('mouth', mouth))
        canal = Ellipsoid(V3(-0.068, 0.011, 1.837), (0.0045, 0.0050, 0.0055), tags=dict(T(bone, 'gore'), cutpen=1))  # right ear canal
        g.sub(canal, 0.002)
        CLS.append((canal, 'gore', -0.001))
        # fissures splitting the skin over the swelling (raw flesh)
        if sd < 0:
            c0 = V3(-0.060, 0.016, 1.926); r0 = V3(0.036, 0.046, 0.038)
            cracks = Group()
            for (a0, a1, rw) in (((-0.75, -0.50, 0.55), (-0.85, 0.30, 0.45), 0.0034), ((-0.35, -0.20, 0.95), (-0.70, 0.25, 0.70), 0.0026),
                                 ((-0.95, 0.10, -0.15), (-0.75, 0.55, 0.20), 0.0024)):
                us = [nrm(V3(*a0) * (1 - t) + V3(*a1) * t) for t in np.linspace(0, 1, 5)]
                pts = [c0 + u / np.linalg.norm(u / r0) * 1.0 for u in us]
                pts = [p - nrm((p - c0) / r0 ** 2) * 0.0008 for p in pts]
                rad = rw * np.array([0.55, 0.9, 1.0, 0.8, 0.45])
                cracks.add(chain(np.array(pts), rad, tags=dict(T(bone, 'flesh'), cutpen=1)), 0.0)
            g.sub(cracks, 0.0015)
            CLS.append((cracks, 'flesh', -0.0006))
        skin_cls_extra = []

        xs = np.linspace(-0.031, 0.031, 11)
        gums = Group()
        for zg, key in ((1.8036, 'upper'), (1.7844, 'lower')):
            xg = xs * 0.92
            pts = np.stack([xg, surf_y(skin_cls, xg, np.full_like(xg, zg)) + 0.0085, np.full_like(xs, zg) + 0.0010 * np.cos(xs * 60)], 1)
            gums.add(chain(pts, np.full(11, 0.0040), tags=T(bone, 'flesh')), 0.003)
            REFS.setdefault('mouth_gum', {})[key] = pts
        g.add(gums, 0.003)
        CLS.append((gums, 'flesh', 0.0008))
        for zl, dz in ((1.8083, 0.0010), (1.7797, -0.0010)):
            xl = xs * 1.08
            pts = np.stack([xl, surf_y(skin_cls, xl, np.full_like(xl, zl)) + 0.0015, np.full_like(xs, zl) + dz * np.cos(xs * 50)], 1)
            lip = chain(pts, np.full(11, 0.0030), tags=T(bone))
            g.add(lip, 0.003)  # retracted lip roll
            skin_cls_extra.append(lip)
        for lp in skin_cls_extra:
            skin_cls.add(lp, 0.003)
        cav0 = Group(tags=T(bone, 'flesh'))
        cav0.add(Ellipsoid(V3(0, -0.002, 1.858), (0.047, 0.074, 0.080), tags=T(bone, 'flesh')))
        cav0.add(Ellipsoid(V3(0, -0.034, 1.792), (0.033, 0.050, 0.046), tags=T(bone, 'flesh')), 0.03)
        for sx in (1, -1):  # orbital roofs bulge into the cavity behind the deep sockets (keeps the shell thick there)
            cav0.sub(Ellipsoid(V3(0.026 * sx, -0.064, 1.852), (0.017, 0.012, 0.014), tags=T(bone, 'flesh')), 0.008)

        def cav_relief(P):
            # wet inner wall: transverse rugae folds + lumps + a few deep pits (positive = wall bulges inward)
            ru = nz2.ridged(P * V3(70.0, 22.0, 70.0) + 3.0, 2, sharp=6.0)
            lump = nz.fbm(P * 32.0 + 7.0, 2)
            pit = np.clip(nz3.noise(P * 48.0) - 0.45, 0, None)
            return 0.0042 * ru + 0.0022 * lump - 0.006 * pit - 0.0012

        cav = Displace(cav0, cav_relief, 0.007)
        REFS['cavity'] = cav
        g.sub(cav, 0.010)
        CLS.append((cav, 'flesh', 0.0))
        return g

    def skin_d(P):
        return -0.0016 * nz2.ridged(P * 15.0, 2, sharp=8.0) - 0.0011 * nz.fbm(P * 13, 3)

    def skin_disp(P):
        # tight, smoother skin over the swelling with raised veins; normal wrinkled skin elsewhere
        d = skin_d(P)
        m = np.clip(1.0 - REFS['swell'].eval(P) / 0.012, 0, 1)
        if not m.any():
            return d
        vein = np.clip((nz3.ridged(P * 30.0 + 5.0, 2, sharp=10.0) - 0.45) / 0.55, 0, 1)
        return d * (1 - 0.7 * m) - 0.0017 * m * vein

    for s, sx in SIDES:
        bone = 'jaw_' + s
        outer = shape(bone, sx)  # outer solid: depth reference for the seam and the skin classifier
        REFS['outer_' + s] = outer
        skin_cls = Group(list(outer.ops))
        g = carve(shape(bone, sx), bone, sx, skin_cls)
        CLS.append((skin_cls, 'skin', 0.0))
        REFS['skin_cls_' + s] = skin_cls
        REFS['shell_' + s] = g
        half = Group()
        half.add(Displace(g, skin_disp, 0.004))

        def seam(P, sx=sx, outer=outer):
            # organic cut face: undulating, pitted, with a swollen gum ridge along the cavity rim (teeth sit in it);
            # wedge-shaped tears at crown / forehead / occiput / chin, wider split over the lower face, jagged edge
            depth = np.maximum(-outer.eval(P), 0.0)
            th = seam_theta(P)
            hg = np.full(len(P), gap)
            for tc, sg, amp, D in SEAM_TEARS:
                hg += amp * np.exp(-((th - tc) / sg) ** 2) * np.clip(1.0 - depth / D, 0, 1)
            low = _smooth01(1.750, 1.758, P[:, 2]) * (1 - _smooth01(1.785, 1.794, P[:, 2])) * _smooth01(-0.045, -0.060, P[:, 1])
            hg += SPLIT_EXTRA * low
            edge = np.clip(1.0 - depth / 0.006, 0, 1)
            n = (0.0042 * nz3.fbm(P * V3(5, 38, 38), 2) + 0.0022 * np.clip(nz.noise(P * 70.0 + 1.0) - 0.35, 0, None)) * (1 - 0.8 * low)
            n = n + 0.0018 * nz2.noise(P * V3(30, 140, 140) + 9.0) * edge * (1 - low)
            dc = REFS['cavity'].eval(P)
            gum = 0.0036 * np.clip(1.0 - np.abs(dc) / 0.009, 0, 1) ** 1.5 * (0.6 + 0.4 * nz2.noise(P * 95.0))
            return -(sx * P[:, 0] - hg - np.maximum(n - gum, 0.0018 - gap))

        sf = Func(seam, (V3(-0.2, -0.3, 1.6), V3(0.2, 0.3, 2.2)), tags=T(bone, 'flesh', side=sx, cutpen=1))
        half.inter(sf, 0.002)
        CLS.append((sf, 'flesh', -0.0015))
        # gum ridges standing proud of the cut along the split lower face (chin and philtrum); teeth sit in them
        xg = sx * (gap + SPLIT_EXTRA + 0.0006)
        sgum = Group()
        REFS.setdefault('split_gum', {})[s] = []
        for z0, z1, n in ((1.754, 1.7860, 7),):
            zz = np.linspace(z0, z1, n)
            yy = surf_y(outer, np.full(n, xg), zz) + 0.0042
            pts = np.stack([np.full(n, xg) + sx * 0.0006 * np.sin(zz * 900.0), yy, zz], 1)
            sgum.add(chain(pts, np.full(n, 0.0032) * (0.85 + 0.15 * np.cos(zz * 700.0)), tags=T(bone, 'flesh', side=sx)), 0.002)
            REFS['split_gum'][s].append(pts)
        half.add(sgum, 0.002)
        CLS.append((sgum, 'flesh', 0.0008))
        REFS['half_' + s] = half
        halves.add(half, 0.0)
    # ---- maw core: fleshy mass rising from the throat filling the pod, oral disc with tooth rings at the front
    core = Group()
    core.add(RoundCone(V3(0, 0.020, 1.768), V3(0, -0.030, 1.836), 0.038, 0.038, tags=T('maw', 'flesh')))
    core.add(Ellipsoid(V3(0, 0.004, 1.872), (0.033, 0.046, 0.044), tags=T('maw', 'flesh')), 0.03)
    core.add(Torus(V3(0, -0.058, 1.834), 0.030, 0.0082, frame=np.stack([V3(1, 0, 0), V3(0, 0, 1), V3(0, -1, 0)], 1), tags=T('maw', 'flesh')), 0.012)
    for k in range(7):  # lumpy lip papillae around the oral disc
        a_ = 2 * math.pi * k / 7 + 0.3
        core.add(Ellipsoid(V3(0.033 * math.cos(a_), -0.062, 1.834 + 0.033 * math.sin(a_)), (0.0075, 0.0055, 0.0075), tags=T('maw', 'flesh')), 0.006)
    REFS['funnel'] = (V3(0, -0.076, 1.834), V3(0, 0.000, 1.830), 0.030, 0.007)
    core.sub(RoundCone(*REFS['funnel'], tags=T('maw', 'gore')), 0.008)  # funnel / throat
    fa, fb, fr1, fr2 = REFS['funnel']
    fax = nrm(fb - fa); fL = np.linalg.norm(fb - fa)
    for t, mr in ((0.25, 0.0034), (0.42, 0.0030), (0.58, 0.0026), (0.74, 0.0022)):
        cpos = fa + fax * (fL * t)
        rr = fr1 + (fr2 - fr1) * t
        core.add(Torus(cpos, rr + 0.0008, mr, frame=np.stack([V3(1, 0, 0), V3(0, 0, 1), V3(0, -1, 0)], 1), tags=T('maw', 'flesh')), 0.003)  # gum roll

    def core_d(P):
        return 0.0026 * nz.fbm(P * 60, 2) + 0.0014 * nz2.noise(P * V3(150, 30, 150)) + 0.0016 * nz3.noise(P * 120.0)

    REFS['core'] = core
    cored = Displace(core, core_d, 0.004)
    head.add(cored, 0.0)
    CLS.append((cored, 'flesh', 0.0))
    CLS.append((Group([('add', RoundCone(*REFS['funnel']), 0.0)]), 'gore', -0.0005))
    return head
