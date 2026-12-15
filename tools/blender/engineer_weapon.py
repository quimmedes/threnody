"""THRENODY — "Rivet Driver" industrial pneumatic rivet gun (original design), v2.

Gun space (Blender): origin = pistol-grip hold point, barrel along -Y (forward), +Z up, -X = gun's right side.
Parts: raked pistol grip + trigger guard, extruded painted receiver with raised bolted side panels and a hazard
warning plate, top-rear tilted amber ammo readout facing the shooter, rear rubber brace pad, driver tube with clamp
rings + finned heat sink + slotted top heat shield, driver nose with a ring of angled compressed-air vents,
under-barrel lug + red laser emitter, raked foregrip, under-receiver air bottle with a ribbed hose to the driver tube,
right-side hot-gas eject vent, top-mounted coil canister magazine (rivet coil visible through one arc window per
side, wing-nut hub, feed throat, latch).
"""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix

import engineer_geo as G

# key points in gun space
MUZZLE = (0.0, -0.488, 0.095)
LASER = (0.0, -0.421, 0.046)
EJECT = (-0.042, -0.150, 0.118)
FOREGRIP = (0.0, -0.215, -0.006)      # foregrip hold point (centre of the grip at middle-finger height)
FOREGRIP_RAKE = 10.0                   # deg (top leans back)
GRIP_RAKE = 16.0                       # pistol grip rake (bottom further back)
MAG_C = (0.0, -0.085, 0.204)           # coil canister centre
MAG_R = 0.0625
BARREL_Z = 0.095


def _rx(deg):
    return Matrix.Rotation(math.radians(deg), 4, 'X')


def _along_minus_y(y0):
    """Matrix taking lathe local +Z to gun -Y, starting at y0 on the barrel axis."""
    return Matrix.Translation((0, y0, BARREL_Z)) @ _rx(90)


def build_rivet_driver(prefix='RivetDriver'):
    """Returns (body_objs, mag_objs). All in gun space."""
    P = []
    M_ = []
    # ---------------- pistol grip (raked), with finger grooves
    nu, nv = 16, 14
    verts, faces = [], []
    for j in range(nv + 1):
        t = j / nv
        z = -0.072 + 0.122 * t
        groove = 0.0035 * max(0, math.sin((t - 0.08) * math.pi * 3.0 / 0.72)) if t < 0.8 else 0
        w = 0.0155 + 0.0015 * math.sin(t * math.pi)
        d_front = 0.025 - groove
        d_back = 0.022 + 0.004 * t
        for i in range(nu):
            a = 2 * math.pi * i / nu
            ca, sa = math.cos(a), math.sin(a)
            r_y = d_front if sa < 0 else d_back
            e = 2.6
            x = math.copysign(abs(ca) ** (2 / e), ca) * w
            y = math.copysign(abs(sa) ** (2 / e), sa) * r_y
            verts.append((x, y, z))
    for j in range(nv):
        for i in range(nu):
            a, b = j * nu + i, j * nu + (i + 1) % nu
            faces.append((a, b, b + nu, a + nu))
    verts.append((0, 0.0, -0.074)); c0 = len(verts) - 1
    for i in range(nu): faces.append((c0, (i + 1) % nu, i))
    grip = G.mesh(prefix + '_Grip', verts, faces, 'M_GunGrip')
    grip.data.transform(_rx(GRIP_RAKE))
    G.bevel_obj(grip, 0.002, 1, angle=50)
    P.append(grip)
    P.append(G.lathe(prefix + '_gripcap', [(0.017, -0.004), (0.020, 0.0), (0.020, 0.006), (0.012, 0.006)], seg=16,
                     mat='M_GunMetal', M=_rx(GRIP_RAKE) @ Matrix.Translation((0, 0.0, -0.080))))
    # ---------------- receiver: extruded side profile (y, z), chamfered
    R = [(0.104, 0.054), (0.104, 0.124), (0.094, 0.137), (0.040, 0.141), (-0.128, 0.141), (-0.166, 0.131),
         (-0.176, 0.118), (-0.176, 0.070), (-0.156, 0.056), (-0.090, 0.048), (-0.030, 0.043), (0.050, 0.043),
         (0.085, 0.046)]
    P.append(G.prism(prefix + '_Receiver', R, -0.032, 0.032, mat='M_GunPaint', bevel=0.0045, segs=2))
    # raised bolted side panels + bolts; hazard warning plate on the left, eject vent on the right
    panel = [(0.062, 0.064), (0.062, 0.122), (-0.040, 0.126), (-0.118, 0.122), (-0.150, 0.106), (-0.150, 0.074),
             (-0.128, 0.062)]
    for s in (-1, 1):
        x0, x1 = (0.0315, 0.0345) if s > 0 else (-0.0345, -0.0315)
        P.append(G.prism(prefix + f'_panel{s}', panel, x0, x1, mat='M_GunMetal', bevel=0.0012, segs=1))
        pts = [(s * 0.0350, y, z) for (y, z) in ((0.052, 0.073), (0.052, 0.113), (-0.138, 0.079), (-0.138, 0.101),
                                                  (-0.040, 0.119))]
        P.append(G.rivets_on(prefix + f'_bolts{s}', pts, [(s, 0, 0)] * len(pts), r=0.0031, h=0.0021, mat='M_GunMetal',
                             head='hex'))
    lab = [(-0.012, 0.084), (-0.012, 0.108), (-0.070, 0.108), (-0.070, 0.084)]
    P.append(G.prism(prefix + '_label', lab, 0.0345, 0.0356, mat='M_GunPaint', bevel=0.0005, segs=1))
    for k in range(5):     # raised hazard bars on the warning plate
        yc = -0.018 - k * 0.0115
        bar = [(yc + 0.003, 0.086), (yc + 0.0075, 0.086), (yc - 0.0045, 0.106), (yc - 0.009, 0.106)]
        P.append(G.prism(prefix + f'_hz{k}', bar, 0.0356, 0.0362, mat='M_GunMetal'))
    # top rail behind the magwell
    P.append(G.box(prefix + '_rail', (0.022, 0.090, 0.009), M=Matrix.Translation((0, 0.010, 0.1455)), bevel=0.0025,
                   segs=1, mat='M_GunMetal'))
    for k in range(5):
        P.append(G.box(prefix + f'_railslot{k}', (0.024, 0.006, 0.004), M=Matrix.Translation((0, -0.024 + k * 0.017, 0.1505)),
                       bevel=0.001, segs=1, mat='M_GunMetal'))
    # tilted readout housing on top-rear (faces the shooter: back and up), amber display
    Mr = Matrix.Translation((0, 0.082, 0.150)) @ _rx(-38)
    P.append(G.box(prefix + '_readout_housing', (0.046, 0.032, 0.030), M=Mr, bevel=0.003, segs=1, mat='M_GunMetal'))
    q = [Mr @ Vector(v) for v in ((-0.016, 0.0162, -0.009), (0.016, 0.0162, -0.009), (0.016, 0.0162, 0.009),
                                   (-0.016, 0.0162, 0.009))]
    disp = G.mesh(prefix + '_Readout', [tuple(v) for v in q], [(0, 1, 2, 3)], 'M_GunGlow', smooth=False)
    nrm = (Mr.to_3x3() @ Vector((0, 1, 0)))
    if disp.data.polygons[0].normal.dot(nrm) < 0: disp.data.flip_normals()
    P.append(disp)
    P.append(G.box(prefix + '_readout_hood', (0.050, 0.020, 0.004), M=Mr @ Matrix.Translation((0, 0.006, 0.017)),
                   bevel=0.0012, segs=1, mat='M_GunMetal'))
    # rear rubber brace pad
    P.append(G.box(prefix + '_pad', (0.060, 0.022, 0.066), M=Matrix.Translation((0, 0.114, 0.086)), bevel=0.007, segs=2,
                   mat='M_Rubber'))
    # ---------------- trigger guard + trigger
    tg = G.tube(prefix + '_guard', G.bezier_pts((0, -0.020, 0.044), (0, -0.075, 0.040), (0, -0.072, -0.018),
                                               (0, -0.022, -0.020), n=16), 0.0042, sides=8, mat='M_GunMetal')
    tg.data.transform(Matrix.Diagonal((1.6, 1.0, 1.0, 1.0)))
    P.append(tg)
    trig = G.tube(prefix + '_trigger', G.bezier_pts((0, -0.030, 0.044), (0, -0.040, 0.030), (0, -0.040, 0.012),
                                                    (0, -0.032, 0.004), n=10), 0.0035, sides=6, mat='M_GunMetal')
    trig.data.transform(Matrix.Diagonal((1.8, 1.0, 1.0, 1.0)))
    P.append(trig)
    # ---------------- driver tube: collar, clamp rings, finned heat sink
    y0 = -0.170
    prof = [(0.041, 0.000), (0.044, 0.004), (0.044, 0.020), (0.040, 0.024), (0.031, 0.026), (0.031, 0.040),
            (0.035, 0.042), (0.035, 0.056), (0.031, 0.058), (0.031, 0.120), (0.035, 0.122), (0.035, 0.136),
            (0.031, 0.138)]
    for k in range(5):
        t0 = 0.146 + k * 0.012
        prof += [(0.031, t0), (0.040, t0 + 0.0012), (0.040, t0 + 0.0042), (0.031, t0 + 0.0054)]
    prof += [(0.031, 0.214), (0.031, 0.232)]
    P.append(G.lathe(prefix + '_Tube', prof, seg=22, mat='M_GunMetal', M=_along_minus_y(y0), cap0=False, cap1=False))
    for t in (0.049, 0.129):     # clamp-ring bolts (top-left and right)
        for a in (math.radians(55), math.radians(125)):
            d = Vector((math.cos(a), 0, math.sin(a)))
            p = Vector((0, y0 - t, BARREL_Z)) + d * 0.035
            P.append(G.rivets_on(prefix + f'_cb{int(t * 1000)}_{int(math.degrees(a))}', [tuple(p)], [tuple(d)],
                                 r=0.0035, h=0.0028, mat='M_GunMetal', head='hex'))
    # slotted heat shield over the top (painted)
    hs = G.sector(prefix + '_shield', [(0.040, 0.062), (0.041, 0.066), (0.041, 0.114), (0.040, 0.118)],
                  math.radians(25), math.radians(155), 10, mat='M_GunPaint', M=_along_minus_y(y0))
    G.solidify(hs, 0.003, offset=-1.0)
    P.append(hs)
    for k in range(4):
        P.append(G.box(prefix + f'_shieldslot{k}', (0.050, 0.006, 0.0018),
                       M=Matrix.Translation((0, y0 - 0.071 - k * 0.0115, BARREL_Z + 0.0418)), bevel=0.0007, segs=1,
                       mat='M_GunMetal'))
    # ---------------- nose / driver head with ring of angled compressed-air vents
    yn = -0.400
    noseprof = [(0.033, 0.0), (0.036, 0.003), (0.036, 0.024), (0.033, 0.027), (0.029, 0.030), (0.029, 0.044),
                (0.035, 0.047), (0.035, 0.068), (0.031, 0.074), (0.024, 0.082), (0.016, 0.086), (0.010, 0.088),
                (0.010, 0.078), (0.006, 0.072)]
    P.append(G.lathe(prefix + '_Nose', noseprof, seg=24, mat='M_GunMetal', M=_along_minus_y(yn), cap0=False, cap1=True))
    for k in range(12):
        a = 2 * math.pi * (k + 0.5) / 12
        d = Vector((math.cos(a), 0, math.sin(a)))
        c = Vector((0, yn - 0.037, BARREL_Z)) + d * 0.0335
        tan = d.cross(Vector((0, 1, 0)))
        R_ = Matrix.Rotation(math.radians(28), 4, d)        # angled vanes
        Mv = Matrix.Translation(c) @ R_ @ G.frame_matrix((0, 0, 0), x=tan, y=(0, 1, 0))
        P.append(G.box(prefix + f'_vent{k}', (0.0026, 0.013, 0.008), M=Mv, bevel=0.0007, segs=1, mat='M_GunMetal'))
    # ---------------- under-barrel lug + laser emitter
    P.append(G.box(prefix + '_lug', (0.026, 0.110, 0.022), M=Matrix.Translation((0, -0.335, 0.060)), bevel=0.004,
                   mat='M_GunPaint'))
    P.append(G.box(prefix + '_laser_body', (0.024, 0.044, 0.020), M=Matrix.Translation((0, -0.398, 0.046)), bevel=0.003,
                   mat='M_GunMetal'))
    P.append(G.lathe(prefix + '_laser_ring', [(0.0075, 0.0), (0.0085, 0.001), (0.0085, 0.004), (0.006, 0.004)], seg=12,
                     mat='M_GunMetal', M=Matrix.Translation((0, -0.420, 0.046)) @ _rx(90), cap0=False, cap1=False))
    P.append(G.lathe(prefix + '_laser_lens', [(0.0058, 0.0), (0.0045, 0.0018), (0.0, 0.0024)], seg=12,
                     mat='M_EmissiveRed', M=Matrix.Translation((0, -0.4195, 0.046)) @ _rx(90), cap0=True, cap1=False))
    # ---------------- foregrip (raked) with ridges, metal mount
    zs = [0.044, 0.030, 0.016, 0.006, -0.004, -0.014, -0.024, -0.034, -0.044, -0.052, -0.060]
    rs = [0.0165, 0.0175, 0.0182, 0.0172, 0.0182, 0.0172, 0.0182, 0.0172, 0.0180, 0.0172, 0.012]
    fg = G.tube(prefix + '_Foregrip', [(0, 0, z) for z in zs], rs, sides=14, mat='M_GunGrip', scale_xy=(1.0, 1.15))
    fg.data.transform(Matrix.Translation(FOREGRIP) @ _rx(-FOREGRIP_RAKE))
    P.append(fg)
    P.append(G.lathe(prefix + '_fgcap', [(0.016, -0.004), (0.019, 0.0), (0.019, 0.005), (0.010, 0.005)], seg=14,
                     mat='M_GunMetal', M=Matrix.Translation(FOREGRIP) @ _rx(-FOREGRIP_RAKE) @ Matrix.Translation((0, 0, -0.066))))
    P.append(G.box(prefix + '_fgmount', (0.030, 0.050, 0.020), M=Matrix.Translation((FOREGRIP[0], FOREGRIP[1], 0.054)),
                   bevel=0.004, mat='M_GunMetal'))
    # ---------------- air bottle under the rear + ribbed hose to the driver tube (left side)
    P.append(G.lathe(prefix + '_bottle', [(0.012, 0.001), (0.019, 0.008), (0.020, 0.016), (0.020, 0.080),
                                          (0.018, 0.088), (0.010, 0.094), (0.006, 0.100)], seg=16,
                     mat='M_GunMetal', M=Matrix.Translation((0, 0.012, 0.018)) @ _rx(-90), cap0=True, cap1=True))
    P.append(G.lathe(prefix + '_bottle_band', [(0.0205, 0.040), (0.0215, 0.042), (0.0215, 0.056), (0.0205, 0.058)], seg=16,
                     mat='M_Rubber', M=Matrix.Translation((0, 0.012, 0.018)) @ _rx(-90), cap0=False, cap1=False))
    hose = G.tube(prefix + '_hose', G.bezier_pts((0.008, 0.006, 0.020), (0.060, -0.040, 0.010), (0.058, -0.190, 0.060),
                                                 (0.030, -0.222, 0.088), n=24), 0.0062, sides=8, mat='M_Rubber',
                  ribs=(0.0065, 0.0012))
    P.append(hose)
    # ---------------- hot-gas eject vent (right side, louvred box)
    P.append(G.box(prefix + '_ejectbox', (0.012, 0.050, 0.030), M=Matrix.Translation((-0.038, -0.150, 0.112)), bevel=0.003,
                   mat='M_GunMetal'))
    for k in range(4):
        P.append(G.box(prefix + f'_ejfin{k}', (0.004, 0.044, 0.0032),
                       M=Matrix.Translation((-0.0445, -0.150, 0.101 + k * 0.0075)) @ _rx(0) @
                       Matrix.Rotation(math.radians(-25), 4, 'Y'), bevel=0.0007, segs=1, mat='M_GunMetal'))
    # ---------------- magazine well (on receiver top)
    P.append(G.box(prefix + '_magwell', (0.048, 0.074, 0.014), M=Matrix.Translation((0, -0.085, 0.147)), bevel=0.003,
                   segs=1, mat='M_GunMetal'))
    # ================= coil canister magazine (separate object, animated by weapon_mag)
    c = Vector(MAG_C)
    Md = Matrix.Translation(c) @ Matrix.Rotation(math.radians(90), 4, 'Y')     # lathe axis -> gun X
    drum_prof = [(0.022, -0.029), (0.050, -0.029), (0.056, -0.027), (0.060, -0.022), (0.060, -0.015), (0.0625, -0.013),
                 (0.0625, -0.006), (0.060, -0.004), (0.060, 0.004), (0.0625, 0.006), (0.0625, 0.013), (0.060, 0.015),
                 (0.060, 0.022), (0.056, 0.027), (0.050, 0.029), (0.022, 0.029)]
    drum = G.lathe(prefix + '_Mag', drum_prof, seg=32, mat='M_GunPaint', M=Md, cap0=True, cap1=True)
    # one arc window per side (rear-upper quadrant), cut with an annular-sector prism
    a0, a1 = math.radians(95), math.radians(215)
    arc = [(math.cos(a0 + (a1 - a0) * k / 10), math.sin(a0 + (a1 - a0) * k / 10)) for k in range(11)]
    poly = [(c.y + 0.050 * u, c.z + 0.050 * v) for (u, v) in arc] + [(c.y + 0.027 * u, c.z + 0.027 * v) for (u, v) in arc[::-1]]
    for s in (-1, 1):
        cut = G.prism('magcut', poly, s * 0.021, s * 0.040)
        G.boolean(drum, cut)
    G.bevel_obj(drum, 0.0012, 1, angle=40)
    M_.append(drum)
    # rivet coil visible through the windows: heads face outward on both sides
    rv_pts, rv_n = [], []
    r = 0.0318; ang = a0 + 0.06
    while r < 0.045:
        if a0 + 0.08 < ang < a1 - 0.08:
            for s in (-1, 1):
                rv_pts.append(c + Vector((s * 0.0212, math.cos(ang) * r, math.sin(ang) * r)))
                rv_n.append((s, 0, 0))
        step = 0.0108 / r
        ang += step
        if ang > a1 - 0.05:
            ang = a0 + 0.06 + (r * 37 % 0.05); r += 0.0098
    M_.append(G.rivets_on(prefix + '_Mag_rivets', rv_pts, rv_n, r=0.0040, h=0.0030, seg=6, mat='M_GunMetal'))
    # wing-nut hubs
    for s in (-1, 1):
        Mh = Matrix.Translation(c) @ Matrix.Rotation(math.radians(90 * s), 4, 'Y')
        M_.append(G.lathe(prefix + f'_Mag_hub{s}', [(0.016, 0.029), (0.018, 0.031), (0.016, 0.036), (0.010, 0.038)],
                          seg=16, mat='M_GunMetal', M=Mh, cap0=False, cap1=True))
        M_.append(G.box(prefix + f'_Mag_wing{s}', (0.008, 0.034, 0.008), M=Matrix.Translation(c + Vector((s * 0.040, 0, 0))),
                        bevel=0.002, segs=1, mat='M_GunMetal'))
    # feed throat (into the magwell) + latch lever + canister clamp band
    M_.append(G.box(prefix + '_Mag_throat', (0.036, 0.044, 0.030), M=Matrix.Translation((0, -0.085, 0.152)), bevel=0.003,
                    segs=1, mat='M_GunMetal'))
    M_.append(G.box(prefix + '_Mag_latch', (0.010, 0.034, 0.010), M=Matrix.Translation((0.031, -0.122, 0.162)), bevel=0.002,
                    segs=1, mat='M_GunMetal'))
    M_.append(G.lathe(prefix + '_Mag_band', [(0.0628, -0.0045), (0.0640, -0.0035), (0.0640, 0.0035), (0.0628, 0.0045)],
                      seg=36, mat='M_GunMetal', M=Md, cap0=False, cap1=False))
    return P, M_


def gun_points():
    return dict(muzzle=MUZZLE, laser_emitter=LASER, eject=EJECT)
