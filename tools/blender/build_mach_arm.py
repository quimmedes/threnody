"""build_mach_arm.py — colossal articulated manipulator arm for the Smelting Bay -> public/assets/models/mech_arm.glb

Node hierarchy (every node origin = its joint pivot; rest = all joint angles 0; see docs/assets/machinery.md):
  arm_rail (separate root, static 12 m rail section)
  arm_base -> arm_turret (yaw) -> arm_shoulder (pitch) -> arm_upper -> arm_elbow (pitch) -> arm_fore
           -> arm_wrist (pitch + roll) -> arm_claw -> arm_finger_{a,b,c}_mount (static) -> arm_finger_{a,b,c} (pitch)
  piston_<n>_cyl / piston_<n>_rod pairs parented to the two bodies they connect (engine aims them at each other).

Blender space: Z up, -Y forward (three.js +Z). Run: python3 tools/blender/build_mach_arm.py [--no-bake]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mach_parts import *
import mach_lib as L

NO_BAKE = '--no-bake' in sys.argv
OUT = L.out_path('mech_arm.glb', NO_BAKE)   # unbaked test builds go to previews/machinery/_iter/

# ------------------------------------------------------------------------------------------ key dimensions
BASE_H = 2.4                      # slew bearing top (turret origin) above rail top
SH = V((0, -0.9, 3.9))            # shoulder pivot in turret frame
UA_L = 7.6                        # shoulder -> elbow
FA_L = 6.6                        # elbow -> wrist
WR_L = 1.2                        # wrist pivot -> claw mounting face
HINGE = V((0, -0.85, 1.1))        # finger hinge in finger-mount frame
TAIL = V((0, 2.0 * math.cos(rad(-5)), 2.0 * math.sin(rad(-5))))   # elbow lever (forearm frame)
RANGES = {  # degrees, three.js local Euler
    'arm_turret': ('y', -180, 180), 'arm_shoulder': ('x', -30, 55), 'arm_elbow': ('x', -30, 75),
    'arm_wrist': ('x', -100, 100), 'arm_finger_a': ('x', -30, 19), 'arm_finger_b': ('x', -30, 19), 'arm_finger_c': ('x', -30, 19),
}
PAINT, HAZ, DARK, BARE, CHROME, RUB = 'M_PaintedSteel', 'M_PaintedSteelHazard', 'M_DarkSteel', 'M_BareSteel', 'M_Chrome', 'M_Rubber'


def jx(name, axis, lo, hi, extra=None):
    d = {'joint': 'yaw' if axis == 'y' else 'pitch', 'axis': axis, 'min_deg': lo, 'max_deg': hi}
    if extra: d.update(extra)
    return d


# ------------------------------------------------------------------------------------------ upper arm profile
def ua_c(u): return 0.5 * 4 * u * (1 - u)                                # centreline bulges back (+Y)
def ua_hd(u): return lerp(0.95, 0.75, u) + 0.15 * 4 * u * (1 - u)        # half depth
def ua_front(u): return (ua_c(u) - ua_hd(u), u * UA_L)
def ua_back(u): return (ua_c(u) + ua_hd(u), u * UA_L)


def ua_outline():
    pts = []
    for k in range(13): a = PI + PI * k / 12; pts.append((0.95 * math.cos(a), 0.95 * math.sin(a)))
    N = 24
    for k in range(1, N): pts.append(ua_back(k / N))
    for k in range(13): a = PI * k / 12; pts.append((0.75 * math.cos(a), UA_L + 0.75 * math.sin(a)))
    for k in range(N - 1, 0, -1): pts.append(ua_front(k / N))
    return pts


# ------------------------------------------------------------------------------------------ forearm profile
def fa_half(y):   # top / bottom half-depth along the forearm (y negative toward wrist)
    s = min(1.0, max(0.0, (-0.75 - y) / 5.25))
    return lerp(0.66, 0.42, s) + 0.05 * math.sin(PI * s), lerp(0.66, 0.42, s) + 0.1 * math.sin(PI * s)


def fa_outline():
    pts = []
    for k in range(13): a = PI / 2 + PI * k / 12; pts.append((-FA_L + 0.58 * math.cos(a), 0.58 * math.sin(a)))
    N = 22
    for k in range(1, N):
        y = lerp(-FA_L + 0.25, -0.6, k / N)
        pts.append((y, -fa_half(y)[1]))
    for k in range(17): a = -PI / 2 + PI * k / 16; pts.append((0.72 * math.cos(a), 0.72 * math.sin(a)))
    for k in range(N - 1, 0, -1):
        y = lerp(-FA_L + 0.25, -0.6, k / N)
        pts.append((y, fa_half(y)[0]))
    return pts


def strip_along(n, pts3, width, t, outward, mat, bev=0.015, x_axis=V((1, 0, 0))):
    """Flange strip: rectangle (width along x_axis, thickness t on the `outward` side) swept along pts3."""
    prof = rect_profile(width, t, 0.0, t / 2 if outward > 0 else -t / 2, sl=bev * 1.8 + 0.006)
    n.sweep(pts3, prof, mat=mat, bev=bev, up=x_axis, smooth=50)


# ================================================================================================= BASE
def build_rail():
    r = Node('arm_rail', extras={'static': 1, 'note': 'tileable 12 m rail section along three X; rails at three z=+-2.15, rail top at y=0'})
    Lr = 12.0
    for sy in (-1, 1):
        y = sy * 2.15
        # crane rail (head, web, foot)
        r.add(md_sweep([(-Lr / 2, y, 0), (Lr / 2, y, 0)], [(-0.05, -0.0), (0.05, 0.0), (0.05, -0.06), (0.02, -0.075), (0.02, -0.13),
              (0.08, -0.15), (0.08, -0.17), (-0.08, -0.17), (-0.08, -0.15), (-0.02, -0.13), (-0.02, -0.075), (-0.05, -0.06)][::-1],
              up=(0, 1, 0)), BARE, bev=0.004)
        # girder bed
        r.box((Lr, 0.5, 0.06), loc=(0, y, -0.2), mat=DARK, bev=0.01, dens=1.5)
        r.box((Lr, 0.06, 0.42), loc=(0, y, -0.44), mat=DARK, bev=0.008, dens=1.5)
        r.box((Lr, 0.5, 0.06), loc=(0, y, -0.68), mat=DARK, bev=0.01, dens=1.5)
        for k in range(16):
            x = -Lr / 2 + 0.375 + k * 0.75
            for sx in (-1, 1):
                r.box((0.16, 0.1, 0.03), loc=(x, y + sx * 0.12, -0.155), mat=DARK, bev=0.0, sl=None)
                r.bolts([T(x, y + sx * 0.12, -0.14)], size=0.018, washer=False)
            r.box((0.03, 0.22, 0.42), loc=(x, y + 0.13, -0.44), mat=DARK, bev=0.0, sl=None)
            r.box((0.03, 0.22, 0.42), loc=(x, y - 0.13, -0.44), mat=DARK, bev=0.0, sl=None)
    return r


def build_base():
    b = Node('arm_base', extras={'note': 'rail carriage; origin = rail top centre; travels along X(three)'})
    # ---- wheel bogies
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * 2.85, sy * 2.15
            for side in (-1, 1):
                y0 = cy + side * 0.2
                b.plate(rounded_rect(1.75, 0.72, 0.2, 4), 0.05, M=PM((cx, y0 + (0.05 if side > 0 else 0.0), 0.6), (1, 0, 0), (0, 0, 1)),
                        mat=DARK, bev=0.012, dens=0.4)
                for wx in (-0.45, 0.45):   # axle boxes
                    b.box((0.3, 0.1, 0.3), loc=(cx + wx, y0 + side * 0.075, 0.4), mat=DARK, bev=0.012, seg=1)
                    b.bolts([frame((cx + wx + dx, y0 + side * 0.125, 0.4 + dz), (0, side, 0)) for dx, dz in ((-0.1, -0.1), (0.1, 0.1))], size=0.02, washer=False)
            b.box((1.8, 0.48, 0.07), loc=(cx, cy, 0.95), mat=DARK, bev=0.012)
            for wx in (-0.45, 0.45):     # flanged wheels (flange inboard)
                fl = -sy
                prof = [(0, -0.11), (0.37, -0.11), (0.4, -0.08), (0.4, 0.05), (0.45, 0.07), (0.45, 0.1), (0.2, 0.1), (0.2, 0.13), (0.15, 0.17), (0, 0.17)]
                b.lathe(prof, M=T(cx + wx, cy, 0.4) @ axis_matrix((0, fl, 0)), mat=DARK, segs=24, sl=None)
                b.hardware(md_cyl(0.07, 0.5, segs=10), BARE, T(cx + wx, cy, 0.4) @ R(90, 'X'))
            # travel drive (motor + gearbox) on outer bogies
            if sy > 0:
                b.cyl(0.2, 0.6, M=T(cx, cy + 0.55, 0.62) @ R(90, 'Y'), mat=DARK, bev=0.012, segs=24)
                b.box((0.45, 0.35, 0.45), loc=(cx + sx * 0.0, cy + 0.42, 0.62), mat=PAINT, bev=0.02)
                for k in range(5):
                    b.hardware(md_tube(0.215, 0.19, 0.025, segs=20), DARK, T(cx - 0.22 + k * 0.11, cy + 0.55, 0.62) @ R(90, 'Y'))
    # ---- girders
    for sy in (-1, 1):
        y = sy * 2.15
        b.box((7.2, 0.72, 0.78), loc=(0, y, 1.28), mat=PAINT, bev=0.025, dens=0.6)
        b.box((7.3, 0.86, 0.05), loc=(0, y, 1.695), mat=PAINT, bev=0.012, dens=0.8)
        b.box((7.3, 0.86, 0.05), loc=(0, y, 0.865), mat=PAINT, bev=0.012, dens=0.8)
        for k in range(9):
            x = -3.2 + k * 0.8
            for s2 in (-1, 1):
                b.box((0.04, 0.12, 0.76), loc=(x, y + s2 * 0.42, 1.28), mat=PAINT, bev=0.0, sl=None)
        b.rivets([frame((x, y + s2 * 0.38, 1.72), (0, 0, 1)) for x in [-3.5 + 0.35 * k for k in range(21)] for s2 in (-1, 1)], r=0.014)
        for sx in (-1, 1):   # hazard end plates + buffers
            b.box((0.05, 0.8, 0.9), loc=(sx * 3.625, y, 1.28), mat=HAZ, bev=0.01)
            b.cyl(0.17, 0.32, M=T(sx * 3.81, y, 1.28) @ R(90, 'Y'), mat=DARK, bev=0.01, segs=24)
            b.cyl(0.1, 0.2, M=T(sx * 4.02, y, 1.28) @ R(90, 'Y'), mat=CHROME, segs=20)
            b.cyl(0.2, 0.1, M=T(sx * 4.15, y, 1.28) @ R(90, 'Y'), mat=RUB, segs=24, chamfer=0.02)
            b.bolts([frame((sx * 3.66, y + dy, 1.28 + dz), (sx, 0, 0)) for dy in (-0.22, 0.22) for dz in (-0.22, 0.22)], size=0.025)
    for sx in (-1, 1):
        b.box((0.7, 3.58, 0.72), loc=(sx * 2.0, 0, 1.3), mat=PAINT, bev=0.02, dens=0.6)
    b.box((1.2, 3.58, 0.5), loc=(0, 0, 1.4), mat=DARK, bev=0.02, dens=0.6)
    # ---- deck + pedestal + slew ring (outer ring static, external teeth)
    b.box((5.6, 5.0, 0.06), loc=(0, 0, 1.75), mat='M_DiamondPlate', bev=0.008, dens=0.5)
    b.lathe([(0, 1.78), (2.55, 1.78), (2.55, 1.86), (2.3, 1.87), (2.3, 2.1), (2.42, 2.12), (2.42, 2.38), (2.38, 2.4), (2.0, 2.4), (2.0, 1.9), (0, 1.9)], mat=PAINT, segs=72)
    for k in range(24):
        a = TAU * k / 24 + TAU / 48
        F = T(0, 0, 0) @ Matrix.Rotation(a, 4, 'Z')
        b.plate([(0, 0), (0.25, 0), (0.0, 0.22)], 0.04, M=F @ PM((2.3, 0.02, 1.86), (1, 0, 0), (0, 0, 1)), mat=PAINT, bev=0.0, sl=None)
    for k in range(120):   # gear teeth
        a = TAU * k / 120
        b.hardware(md_box((0.1, 0.07, 0.24), sl=None, deform=lambda p: V((p.x, p.y * (1 - 0.35 * (p.x + 0.05) / 0.1), p.z))),
                   BARE, Matrix.Rotation(a, 4, 'Z') @ T(2.47, 0, 2.25))
    b.bolts([frame((2.2 * math.cos(a), 2.2 * math.sin(a), 2.4), (0, 0, 1)) for a in [TAU * k / 56 for k in range(56)]], size=0.026, washer=False)
    b.bolts([frame((2.45 * math.cos(a), 2.45 * math.sin(a), 1.86), (0, 0, 1)) for a in [TAU * k / 40 + 0.03 for k in range(40)]], size=0.028, washer=False)
    # ---- maintenance details on the deck (must stay below 2.65 m: turret sweep)
    b.box((1.1, 0.55, 0.75), loc=(2.15, 1.95, 2.16), mat=PAINT, bev=0.02)        # junction box
    b.box((1.0, 0.03, 0.62), loc=(2.15, 2.235, 2.16), mat=DARK, bev=0.004, sl=None)
    label(b, 'A7', frame((2.15, 2.25, 2.3), (0, 1, 0), (-1, 0, 0)), h=0.16, plate_mat='M_PaintedSteelRed')
    hose_bundle(b, [(2.6, 1.95, 1.9), (3.1, 2.1, 1.85), (3.3, 2.55, 1.2), (3.2, 2.6, 0.75)], count=2, r=0.035)
    ladder(b, (0.9, 2.62, 0.0), 1.78, facing=(0, 1, 0), width=0.5, mat=HAZ)
    for sx in (-1, 1):
        b.box((0.05, 0.05, 0.55), loc=(0.9 + sx * 0.25, 2.62, 2.0), mat=HAZ, bev=0.0, sl=None)
    # cable reel (travel power) on the -X end
    b.lathe([(0.25, -0.35), (0.82, -0.35), (0.82, -0.31), (0.55, -0.29), (0.55, 0.29), (0.82, 0.31), (0.82, 0.35), (0.25, 0.35)], M=T(-4.25, 0, 1.25) @ R(90, 'X'), mat=PAINT, segs=40, closed=True)
    b.cyl(0.565, 0.56, M=T(-4.25, 0, 1.25) @ R(90, 'X'), mat=RUB, segs=40)
    for sy in (-1, 1):
        b.plate(rounded_rect(0.5, 1.3, 0.12, 3), 0.05, M=PM((-4.25, sy * 0.42 + (0.05 if sy > 0 else 0), 0.95), (1, 0, 0), (0, 0, 1)), mat=DARK, bev=0.008)
    b.box((0.4, 1.0, 0.12), loc=(-3.85, 0, 0.55), mat=DARK, bev=0.01)
    hose(b, [(-4.25, 0, 0.69), (-4.3, 0, 0.3), (-4.6, 0, 0.05), (-5.4, 0, 0.03)], r=0.04, fittings=False)
    return b


# ================================================================================================= TURRET
def cheek_outline():
    pts = [(-2.35, 0.3), (1.55, 0.3), (1.5, 1.6), (1.1, 2.55)]
    for k in range(17):
        a = rad(-38 + (215 + 38) * k / 16)
        pts.append((SH.y + 1.32 * math.cos(a), SH.z + 1.32 * math.sin(a)))
    pts += [(-2.2, 2.6), (-2.45, 1.4)]
    return pts


def build_turret(base):
    t = Node('arm_turret', base, (0, 0, BASE_H), extras=jx('arm_turret', 'y', -180, 180))
    # ---- inner bearing ring + turntable
    t.lathe([(1.55, -0.26), (1.98, -0.26), (1.98, 0.05), (1.55, 0.05)], mat=DARK, segs=64, closed=True)
    t.cyl(2.3, 0.25, loc=(0, 0, 0.175), mat=PAINT, bev=0.02, segs=72, cap_ring=0.6)
    t.add(md_tube(2.31, 2.2, 0.12, segs=72, chamfer=0.01), HAZ, M=T(0, 0, 0.17))
    t.bolts([frame((1.76 * math.cos(a), 1.76 * math.sin(a), 0.3), (0, 0, 1)) for a in [TAU * k / 40 for k in range(40)]], size=0.026, washer=False)
    # ---- shoulder cheeks (thick fabricated plates) + outer pivot bosses
    holes = [rounded_poly([(-1.75, 0.7), (0.2, 0.7), (-0.75, 2.2)], 0.22, 4), rounded_poly([(0.55, 0.75), (1.3, 0.75), (1.1, 1.85)], 0.14, 3)]
    for sx in (-1, 1):
        x0 = 0.84 if sx > 0 else -1.08
        t.plate(cheek_outline(), 0.24, M=PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), holes=holes, mat=PAINT, bev=0.02, dens=0.45)
        # stiffener flange around the cheek front edge
        t.box((0.12, 0.5, 2.3), loc=(sx * 1.14, -2.25, 1.5), rot=(-8, 0, 0), mat=PAINT, bev=0.015)
        boss(t, (sx * 1.19, SH.y, SH.z), (sx, 0, 0), 0.75, 0.22, mat=PAINT, cap_r=0.42, both=False)
        t.add(md_tube(0.78, 0.7, 0.06, segs=48, chamfer=0.01), DARK, M=frame((sx * 1.11, SH.y, SH.z), (1, 0, 0)))
        t.bolts([frame((sx * 1.3, SH.y + 0.62 * math.cos(a), SH.z + 0.62 * math.sin(a)), (sx, 0, 0)) for a in [TAU * k / 16 for k in range(16)]], size=0.03)
        label(t, 'A-07', frame((sx * 1.085, 0.95, 2.45), (sx, 0, 0), (0, sx, 0)), h=0.2, plate_mat='M_PaintedSteelRed')
    # cradle between cheeks
    t.box((1.68, 2.9, 2.3), loc=(0, -0.35, 1.45), mat=PAINT, bev=0.03, dens=0.5)
    t.box((1.3, 0.06, 1.4), loc=(0, -1.83, 1.4), mat=DARK, bev=0.01)          # access hatch
    t.bolts([frame((x, -1.87, z), (0, -1, 0)) for x in (-0.6, -0.2, 0.2, 0.6) for z in (0.75, 2.05)], size=0.025)
    # ---- prow with shoulder-cylinder clevis lugs
    t.box((4.1, 1.8, 0.32), loc=(0, -2.75, 0.46), mat=PAINT, bev=0.025, dens=0.5)
    t.box((4.1, 0.06, 0.32), loc=(0, -3.68, 0.46), mat=HAZ, bev=0.01)
    for sx in (-1, 1):
        cx = sx * 1.65
        for off in (-0.225, 0.225):
            x0 = cx + off - 0.045
            eye_plate(t, (-3.2, 0.8), 0.34, [(-3.6, 0.5), (-2.5, 0.5), (-2.3, 0.62)], x0, 0.09, mat=PAINT)
        t.cyl(0.13, 0.62, M=T(cx, -3.2, 0.8) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.01)
        for off in (-0.31, 0.31):
            t.cyl(0.16, 0.04, M=T(cx + off, -3.2, 0.8) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.006)
    # ---- machinery house
    t.box((4.3, 2.2, 2.6), loc=(0, 2.7, 1.6), mat=PAINT, bev=0.05, dens=0.5)
    t.box((4.42, 2.32, 0.12), loc=(0, 2.7, 2.96), mat=DARK, bev=0.02, dens=0.6)
    for sx in (-1, 1):
        louvre_panel(t, frame((sx * 2.15, 2.25, 1.75), (sx, 0, 0), (0, sx, 0)), 0.95, 1.2, slats=9, mat=DARK)
        louvre_panel(t, frame((sx * 2.15, 3.3, 1.75), (sx, 0, 0), (0, sx, 0)), 0.7, 1.2, slats=9, mat=DARK)
    # door (front face of house, right side)
    t.box((0.9, 0.06, 2.0), loc=(1.25, 1.58, 1.33), mat=DARK, bev=0.012)
    t.box((0.08, 0.06, 0.25), loc=(0.9, 1.54, 1.35), mat=BARE, bev=0.01)
    # exhaust stacks + roof hatch
    for x in (-1.3, -0.8):
        t.cyl(0.16, 1.0, loc=(x, 3.3, 3.45), mat=DARK, segs=20, chamfer=0.01)
        t.cyl(0.2, 0.08, loc=(x, 3.3, 3.95), mat=DARK, segs=20, chamfer=0.01)
    t.box((1.0, 0.8, 0.14), loc=(0.9, 3.0, 3.07), mat=PAINT, bev=0.02)
    # roof grating + railing + beacon
    grating_deck(t, [(-2.15, 1.6), (2.15, 1.6), (2.15, 3.8), (-2.15, 3.8)], 3.06, t=0.05)
    railing(t, [(-2.1, 1.65, 3.06), (-2.1, 3.75, 3.06), (2.1, 3.75, 3.06), (2.1, 1.65, 3.06)], h=1.05)
    beacon(t, (1.8, 1.9, 3.06))
    beacon(t, (-1.8, 1.9, 3.06), lens_mat='M_EmissiveRed')
    ladder(t, (-1.2, 1.32, 0.3), 2.85, facing=(0, -1, 0), width=0.5, mat=HAZ)
    # ---- counterweight (stacked slabs, tie rods, lifting eyes, hazard back)
    for k in range(5):
        z = 0.35 + k * 0.58
        t.box((4.6, 1.2, 0.54), loc=(0, 4.4, z + 0.27), mat=DARK, bev=0.03, dens=0.6)
    t.box((4.64, 0.06, 2.85), loc=(0, 5.02, 1.8), mat=HAZ, bev=0.012, dens=0.6)
    for sx in (-1, 1):
        for y in (3.95, 4.85):
            t.cyl(0.05, 3.1, loc=(sx * 2.05, y, 1.75), mat=BARE, segs=10)
            t.hardware(md_nut_cap(0.06, 0.07), BARE, T(sx * 2.05, y, 3.25))
        t.lathe([(0.12, -0.05), (0.22, -0.05), (0.22, 0.05), (0.12, 0.05)], M=T(sx * 1.2, 4.4, 3.42) @ R(90, 'Y'), mat=DARK, segs=20, closed=True)
        t.box((0.1, 0.3, 0.2), loc=(sx * 1.2, 4.4, 3.28), mat=DARK, bev=0.01)
    # ---- accumulators (red pressure bottles) & slew drives
    for sx in (-1, 1):
        for y in (-0.55, 0.25):
            c = V((sx * 1.72, y, 0.3))
            t.lathe([(0, 0), (0.24, 0), (0.29, 0.06), (0.29, 1.85), (0.22, 2.05), (0.1, 2.13), (0.1, 2.25), (0, 2.25)], M=T(c), mat='M_PaintedSteelRed', segs=28)
            for z in (0.5, 1.5):
                t.add(md_tube(0.31, 0.285, 0.06, segs=28), DARK, M=T(c + V((0, 0, z))))
        t.box((0.12, 1.4, 0.12), loc=(sx * 1.72, -0.15, 1.8), mat=DARK, bev=0.01)
        hose_bundle(t, [(sx * 1.72, -0.55, 2.55), (sx * 1.5, -0.2, 2.9), (sx * 1.3, 1.0, 2.8), (sx * 1.3, 1.6, 2.2)], count=2, r=0.03)
        # slew drive: pinion below turntable + gearbox + motor
        c = V((sx * 2.48, 0.9, 0.0))
        t.cyl(0.14, 0.26, loc=c + V((0, 0, -0.14)), mat=BARE, segs=14)
        t.box((0.7, 0.7, 0.12), loc=c + V((-sx * 0.15, 0, 0.36)), mat=PAINT, bev=0.015)
        t.cyl(0.33, 0.55, loc=c + V((0, 0, 0.7)), mat=DARK, bev=0.012, segs=28)
        t.cyl(0.27, 0.85, loc=c + V((0, 0, 1.38)), mat=PAINT, bev=0.012, segs=28)
        for k in range(6): t.hardware(md_tube(0.3, 0.26, 0.03, segs=20), DARK, T(c + V((0, 0, 1.05 + k * 0.12))))
        t.box((0.3, 0.2, 0.25), loc=c + V((0, -0.3, 1.5)), mat=DARK, bev=0.01)
    # hoses from house to prow cylinder bases
    for sx in (-1, 1):
        hose_bundle(t, [(sx * 1.25, 1.6, 1.0), (sx * 1.25, 0.5, 0.5), (sx * 1.25, -1.5, 0.55), (sx * 1.5, -2.6, 0.72), (sx * 1.65, -2.95, 0.95)], count=2, r=0.035)
    return t


# ================================================================================================= SHOULDER + UPPER ARM
def build_upper(turret):
    sh = Node('arm_shoulder', turret, SH, extras=jx('arm_shoulder', 'x', -30, 55, {'note': '+ = tilt forward/down'}))
    sh.cyl(0.92, 1.64, M=R(90, 'Y'), mat=DARK, bev=0.015, segs=56)
    for sx in (-1, 1):
        sh.add(md_tube(0.95, 0.7, 0.06, segs=56, chamfer=0.008), PAINT, M=frame((sx * 0.75, 0, 0), (1, 0, 0)))
        sh.bolts([frame((sx * 0.78, 0.82 * math.cos(a), 0.82 * math.sin(a)), (sx, 0, 0)) for a in [TAU * k / 20 for k in range(20)]], size=0.025)
    ua = Node('arm_upper', sh, (0, 0, 0), extras={'note': 'upper arm beam, rigid child of arm_shoulder'})
    outline = ua_outline()
    holes = []
    for u0 in (0.25, 0.53, 0.76):
        hd = ua_hd(u0)
        holes.append(rounded_rect(2 * hd - 0.72, 1.0, 0.3, 5, ua_c(u0), u0 * UA_L))
    for sx in (-1, 1):
        x0 = 0.64 if sx > 0 else -0.72
        ua.plate(outline, 0.08, M=PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), holes=holes, mat=PAINT, bev=0.018, dens=0.5)
    # flanges
    N = 40
    for which, fn, sgn in (('front', ua_front, -1), ('back', ua_back, 1)):
        pts = [V((0, *fn(0.02 + 0.84 * k / N))) for k in range(N + 1)]
        # thickness goes outward (front: -Y, back: +Y); b-axis of sweep = t x n with n=+X -> for upward path b = +Y
        strip_along(ua, pts, 1.54, 0.08, sgn, PAINT, bev=0.018)
    # internal diaphragms (seen through the holes) + external ribs
    for u0 in (0.13, 0.39, 0.645, 0.86):
        yf, z = ua_front(u0); yb, _ = ua_back(u0)
        ua.box((1.28, yb - yf, 0.05), loc=(0, (yf + yb) / 2, z), mat=DARK, bev=0.006, sl=None)
        if u0 in (0.13, 0.86):
            for sx in (-1, 1):
                ua.box((0.16, yb - yf - 0.05, 0.05), loc=(sx * 0.8, (yf + yb) / 2, z), mat=PAINT, bev=0.008)
    # splice plates with bolt grids at mid-length (both webs)
    for sx in (-1, 1):
        zc = 4.85
        u0 = zc / UA_L; yc = ua_c(u0)
        ua.box((0.04, 1.3, 0.42), loc=(sx * 0.74, yc, zc), mat=PAINT, bev=0.008)
        ua.bolts([frame((sx * 0.76, yc + dy, zc + dz), (sx, 0, 0)) for dy in [-0.5 + 0.2 * k for k in range(6)] for dz in (-0.12, 0.12)], size=0.022)
    # internal hose bundle (visible through holes)
    hose_bundle(ua, [(0.25, 0.1, 0.85), (0.3, 0.45, 2.5), (0.3, 0.55, 4.4), (0.3, 0.35, 6.4), (0.3, 0.0, 7.0)], count=3, r=0.04, up=(1, 0, 0), clamps=False)
    # shoulder-cylinder rod outriggers (x = +-1.65, pin at y=-1.0 z=3.0)
    for sx in (-1, 1):
        ua.box((1.26, 0.5, 0.7), loc=(sx * 1.33, -0.3, 3.0), mat=PAINT, bev=0.025)
        ua.box((1.26, 0.05, 0.6), loc=(sx * 1.33, -0.575, 3.0), mat=HAZ, bev=0.008)
        ua.plate([(0, 0), (0.9, 0), (0, -0.9)], 0.06, M=PM((sx * 0.72 + (0.0 if sx > 0 else 0.0), -0.2 - 0.03, 2.65), (sx, 0, 0), (0, 0, 1)) @ T(0, 0, 0), mat=PAINT, bev=0.008, sl=None)
        for off in (-0.225, 0.225):
            x0 = sx * 1.65 + off - 0.045
            eye_plate(ua, (-1.0, 3.0), 0.33, [(-0.3, 2.66), (-0.3, 3.34), (-0.55, 3.34)], x0, 0.09, mat=PAINT)
        ua.cyl(0.12, 0.6, M=T(sx * 1.65, -1.0, 3.0) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.01)
        for off in (-0.3, 0.3):
            ua.cyl(0.155, 0.04, M=T(sx * 1.65 + off, -1.0, 3.0) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.006)
    # elbow-cylinder base lugs on the back (x = +-0.42, pin y=2.53 z=2.4)
    for sx in (-1, 1):
        cx = sx * 0.42
        for off in (-0.2, 0.2):
            x0 = cx + off - 0.04
            eye_plate(ua, (2.53, 2.4), 0.31, [(1.45, 1.75), (1.45, 3.05), (1.75, 3.0)], x0, 0.08, mat=PAINT)
        ua.cyl(0.11, 0.52, M=T(cx, 2.53, 2.4) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.01)
    ua.box((1.4, 0.5, 0.18), loc=(0, 1.72, 1.85), mat=PAINT, bev=0.015)
    # elbow pivot outer bosses (forearm hub sits between the webs)
    for sx in (-1, 1):
        boss(ua, (sx * 0.82, 0, UA_L), (sx, 0, 0), 0.52, 0.2, mat=PAINT, cap_r=0.3, both=False)
        ua.bolts([frame((sx * 0.92, 0.42 * math.cos(a), UA_L + 0.42 * math.sin(a)), (sx, 0, 0)) for a in [TAU * k / 12 for k in range(12)]], size=0.022)
    # work lamp on the upper arm front (emissive lens)
    ua.box((0.5, 0.3, 0.3), loc=(0, -0.81, 6.2), mat=DARK, bev=0.02)
    ua.box((0.42, 0.02, 0.2), loc=(0, -0.965, 6.2), mat='M_EmissiveWhite', bev=0.0, sl=None)
    return sh, ua


# ================================================================================================= ELBOW + FOREARM
def build_fore(ua):
    el = Node('arm_elbow', ua, (0, 0, UA_L), extras=jx('arm_elbow', 'x', -30, 75, {'note': '+ = forearm down'}))
    el.cyl(0.68, 1.2, M=R(90, 'Y'), mat=DARK, bev=0.012, segs=48)
    for sx in (-1, 1):
        el.add(md_tube(0.7, 0.5, 0.05, segs=48, chamfer=0.006), PAINT, M=frame((sx * 0.57, 0, 0), (1, 0, 0)))
    fa = Node('arm_fore', el, (0, 0, 0), extras={'note': 'forearm beam, rigid child of arm_elbow'})
    outline = fa_outline()
    holes = []
    ys = [-1.35 - 0.5 * k for k in range(9)]
    for k, y in enumerate(ys):
        ht, hb = fa_half(y)
        top, bot = ht - 0.19, -hb + 0.19
        if k % 2 == 0: tri = [(y - 0.3, bot), (y + 0.3, bot), (y, top)]
        else: tri = [(y + 0.3, top), (y - 0.3, top), (y, bot)]
        holes.append(rounded_poly(tri, 0.08, 3))
    for sx in (-1, 1):
        x0 = 0.46 if sx > 0 else -0.54
        fa.plate(outline, 0.08, M=PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), holes=holes, mat=PAINT, bev=0.016, dens=0.5)
    N = 30
    top = [V((0, lerp(-0.55, -FA_L + 0.5, k / N), fa_half(lerp(-0.55, -FA_L + 0.5, k / N))[0])) for k in range(N + 1)]
    bot = [V((0, lerp(-0.55, -FA_L + 0.5, k / N), -fa_half(lerp(-0.55, -FA_L + 0.5, k / N))[1])) for k in range(N + 1)]
    # path runs toward -Y: b = t x n = (-Y) x X = +Z  -> top flange thickness on +side
    strip_along(fa, top, 1.16, 0.07, 1, PAINT, bev=0.015)
    strip_along(fa, bot, 1.16, 0.07, -1, PAINT, bev=0.015)
    for y in (-0.9, -5.9):
        ht, hb = fa_half(y)
        fa.box((0.92, 0.04, ht + hb), loc=(0, y, (ht - hb) / 2), mat=DARK, bev=0.0, sl=None)
    hose_bundle(fa, [(0.0, -0.75, 0.15), (0.0, -2.5, 0.05), (0.0, -4.5, 0.0), (0.0, -6.0, 0.1)], count=3, r=0.04, up=(0, 0, 1), clamps=False)
    # tail tongue + cross pin for elbow rods
    tail = convex_hull_2d(circle_pts(0.62, 24) + circle_pts(0.3, 20, TAIL.y, TAIL.z))
    slot = rounded_poly([(0.85, -0.32), (1.55, -0.3), (1.55, 0.05), (0.85, 0.18)], 0.1, 4)
    fa.plate(tail, 0.36, M=PM((-0.18, 0, 0), (0, 1, 0), (0, 0, 1)), holes=[slot], mat=PAINT, bev=0.02, dens=0.5)
    fa.box((0.38, 0.05, 0.3), loc=(0, TAIL.y + 0.32, TAIL.z), rot=(0, 0, 0), mat=HAZ, bev=0.008)
    fa.cyl(0.12, 1.24, M=T(TAIL) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.01)
    for sx in (-1, 1):
        fa.cyl(0.2, 0.04, M=T(TAIL + V((sx * 0.6, 0, 0))) @ R(90, 'Y'), mat=BARE, segs=20, chamfer=0.006)
        # pin doubler rings + bolts on both faces of the tongue
        fa.add(md_tube(0.29, 0.13, 0.04, segs=28, chamfer=0.006), DARK, M=frame(TAIL + V((sx * 0.18, 0, 0)), (sx, 0, 0)))
        fa.bolts([frame(TAIL + V((sx * 0.22, 0.215 * math.cos(a), 0.215 * math.sin(a))), (sx, 0, 0)) for a in [TAU * k / 8 + 0.2 for k in range(8)]], size=0.016, washer=False)
        # edge stiffeners along the tongue rims (welded flat bars)
        fa.box((0.03, 1.4, 0.08), loc=(sx * 0.195, 1.0, -0.497), rot=(4.19, 0, 0), mat=PAINT, bev=0.0, sl=None)
        fa.box((0.03, 1.3, 0.08), loc=(sx * 0.195, 1.1, 0.311), rot=(-14.2, 0, 0), mat=PAINT, bev=0.0, sl=None)
    # wrist fork bosses + drum (stator of the wrist pitch actuator)
    for sx in (-1, 1):
        boss(fa, (sx * 0.61, -FA_L, 0), (sx, 0, 0), 0.42, 0.14, mat=PAINT, cap_r=0.26, both=False)
    fa.cyl(0.55, 0.9, M=T(0, -FA_L, 0) @ R(90, 'Y'), mat=DARK, bev=0.01, segs=48)
    for x in (-0.3, 0.0, 0.3):
        fa.add(md_tube(0.565, 0.5, 0.05, segs=48, chamfer=0.006), DARK, M=frame((x, -FA_L, 0), (1, 0, 0)))
    # hoses along the top flange to the wrist + clamps
    hose_bundle(fa, [(0, -0.9, 0.85), (0, -2.5, 0.82), (0, -4.5, 0.72), (0, -5.9, 0.6), (0, -6.35, 0.62)], count=3, r=0.035, up=(0, 0, 1))
    # valve manifold under the forearm root
    fa.box((0.7, 1.3, 0.36), loc=(0, -2.0, -0.92), mat=DARK, bev=0.02)
    for k in range(4):
        y = -2.45 + k * 0.3
        fa.cyl(0.07, 0.5, M=T(0.0, y, -1.15) @ R(90, 'Y'), mat=PAINT, segs=12, chamfer=0.01)
        fa.box((0.12, 0.12, 0.1), loc=(0.3, y, -1.15), mat=DARK, bev=0.01)
    hose(fa, [(0.25, -1.4, -0.95), (0.4, -1.0, -0.9), (0.45, -0.6, -0.6)], r=0.03)
    hose(fa, [(-0.25, -1.4, -0.95), (-0.4, -1.0, -0.9), (-0.45, -0.6, -0.6)], r=0.03)
    # floodlight at the wrist end
    fa.box((0.32, 0.3, 0.24), loc=(0.38, -5.7, 0.64), mat=DARK, bev=0.02)
    fa.box((0.26, 0.02, 0.16), loc=(0.38, -5.86, 0.64), mat='M_EmissiveWhite', bev=0.0, sl=None)
    return el, fa


# ================================================================================================= WRIST + CLAW + FINGERS
def finger_shape():
    cl = [V((0, 0, 0)), V((0, -0.7, 0.06)), V((0, -1.4, 0.05)), V((0, -1.9, -0.05)), V((0, -2.2, -0.15)), V((0, -2.38, -0.26))]
    path = spline(cl, 6)
    outer, inner = [], []
    n = len(path)
    for i, p in enumerate(path):
        t = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        nrm = V((0, -t.z, t.y))   # rotate tangent in YZ plane: outward (+Z side)
        if nrm.z < 0: nrm = -nrm
        s = i / (n - 1)
        h = lerp(0.24, 0.06, s ** 0.9)
        outer.append(p + nrm * h); inner.append(p - nrm * h)
    return path, outer, inner


def build_wrist_claw(fa):
    wr = Node('arm_wrist', fa, (0, -FA_L, 0), extras=jx('arm_wrist', 'x', -100, 100,
              {'joint': 'pitch+roll', 'roll_axis': 'z', 'roll_min_deg': -180, 'roll_max_deg': 180, 'note': 'rotation.x = pitch (+ = claw down), rotation.z = roll about claw axis'}))
    AXc = axis_matrix('-Y')
    wr.lathe([(0, 0.3), (0.34, 0.3), (0.34, 0.8), (0.46, 0.84), (0.46, 0.92), (0.6, 0.95), (0.6, 1.17), (0.56, 1.2), (0, 1.2)], M=AXc, mat=PAINT, segs=48)
    wr.add(md_tube(0.62, 0.55, 0.08, segs=48, chamfer=0.01), DARK, M=AXc @ T(0, 0, 1.05))
    for sx in (-1, 1):   # roll drive motors
        c = V((sx * 0.62, -0.78, 0.0))
        wr.cyl(0.13, 0.34, M=T(c) @ axis_matrix('-Y'), mat=DARK, segs=20, chamfer=0.015)
        wr.box((0.16, 0.18, 0.12), loc=c + V((0, 0.0, 0.17)), mat=PAINT, bev=0.012)
        hose(wr, [c + V((0, 0.12, 0.2)), c + V((-sx * 0.12, 0.2, 0.3)), V((sx * 0.3, -0.62, 0.3))], r=0.022)
    cl = Node('arm_claw', wr, (0, -WR_L, 0), extras={'note': 'claw palm; finger hinges at r=1.1 m, 120 deg apart'})
    cl.lathe([(0, 0), (0.66, 0), (0.66, 0.1), (0.5, 0.12), (0.5, 0.3), (0.92, 0.55), (0.92, 1.0), (0.55, 1.2), (0, 1.2)], M=AXc, mat=PAINT, segs=48)
    cl.add(md_tube(0.935, 0.9, 0.14, segs=48, chamfer=0.01), HAZ, M=AXc @ T(0, 0, 0.72))
    cl.bolts([AXc @ T(0.6 * math.cos(a), 0.6 * math.sin(a), 0.1) for a in [TAU * k / 20 for k in range(20)]], size=0.022)
    # palm face: guard ring, radial ribs, bolt circle around the sensor eye
    cl.add(md_tube(0.52, 0.44, 0.06, segs=40, chamfer=0.008), DARK, M=AXc @ T(0, 0, 1.2))
    for k in range(6):
        a = TAU * k / 6 + TAU / 12
        cl.box((0.2, 0.04, 0.05), M=AXc @ Matrix.Rotation(a, 4, 'Z') @ T(0.33, 0, 1.225), mat=PAINT, bev=0.0, sl=None)
    cl.bolts([AXc @ T(0.48 * math.cos(a), 0.48 * math.sin(a), 1.26) for a in [TAU * k / 12 for k in range(12)]], size=0.018, washer=False)
    # red sensor eye under the palm
    cl.lathe([(0, 1.18), (0.2, 1.18), (0.2, 1.24), (0.14, 1.26), (0, 1.26)], M=AXc, mat=DARK, segs=24)
    cl.lathe([(0, 1.22), (0.1, 1.22), (0.08, 1.29), (0, 1.3)], M=AXc, mat='M_EmissiveRed', segs=20)
    mounts, fingers = [], []
    for k, tag in enumerate('abc'):
        phi = 120.0 * k
        Mm = Matrix.Rotation(rad(phi), 4, 'Y')
        # crown arm carrying the finger-cylinder base (B) + hinge clevis
        cl.box((0.26, 0.22, 1.02), M=Mm @ T(0, -0.25, 0.91), mat=PAINT, bev=0.02)
        for x0 in (-0.11, 0.07):
            cl.plate(convex_hull_2d(circle_pts(0.14, 16, -0.25, 1.6) + [(-0.38, 1.35), (-0.12, 1.35)]), 0.04,
                     M=Mm @ PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), mat=PAINT, bev=0.008, sl=None)
        cl.cyl(0.05, 0.26, M=Mm @ T(0, -0.25, 1.6) @ R(90, 'Y'), mat=BARE, segs=12)
        for x0 in (-0.29, 0.21):
            cl.plate(convex_hull_2d(circle_pts(0.26, 20, HINGE.y, HINGE.z) + [(-0.55, 0.8), (-1.1, 0.8)]), 0.08,
                     M=Mm @ PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), mat=PAINT, bev=0.012)
        cl.cyl(0.1, 0.66, M=Mm @ T(HINGE) @ R(90, 'Y'), mat=BARE, segs=16, chamfer=0.01)
        cl.hardware(md_nut_cap(0.07, 0.06), BARE, Mm @ T(HINGE + V((0.33, 0, 0))) @ R(90, 'Y'))
        cl.hardware(md_nut_cap(0.07, 0.06), BARE, Mm @ T(HINGE + V((-0.33, 0, 0))) @ R(-90, 'Y'))
        hose(cl, [Mm @ V((0.0, -0.05, 0.55)), Mm @ V((0.12, -0.1, 1.0)), Mm @ V((0.05, -0.22, 1.42))], r=0.022)
        mt = Node(f'arm_finger_{tag}_mount', cl, (0, 0, 0), Euler((0, rad(phi), 0), 'XYZ'), extras={'static': 1})
        fg = Node(f'arm_finger_{tag}', mt, HINGE, extras=jx(f'arm_finger_{tag}', 'x', -30, 19, {'note': '+ = close (tip toward claw axis)'}))
        build_finger(fg)
        mounts.append(mt); fingers.append(fg)
    return wr, cl, mounts, fingers


def build_finger(f):
    path, outer, inner = finger_shape()
    outline = [(p.y, p.z) for p in outer] + [(p.y, p.z) for p in reversed(inner)]
    # top cap around hinge
    cap = [(0.26 * math.cos(a), 0.26 * math.sin(a)) for a in [rad(90 - 180 * k / 10) for k in range(11)]]
    outline = ccw(outline + cap[::-1])
    for x0 in (-0.2, 0.15):
        f.plate(outline, 0.05, M=PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), mat=PAINT, bev=0.01, dens=0.6)
    f.sweep(outer[1:], rect_profile(0.42, 0.05, 0, 0.025, sl=0.024), mat=HAZ, bev=0.01, up=(1, 0, 0))
    f.sweep(inner[1:], rect_profile(0.34, 0.05, 0, -0.025, sl=0.02), mat=BARE, bev=0.008, up=(1, 0, 0))
    # teeth on the inner face
    for s in (0.55, 0.7, 0.84):
        i = int(s * (len(inner) - 1))
        p = inner[i]; t = (inner[i + 1] - inner[i - 1]).normalized()
        nrm = V((0, -t.z, t.y)); nrm = nrm if nrm.z < 0 else -nrm
        F = frame(p + nrm * 0.03, nrm, (1, 0, 0))
        f.add(md_box((0.3, 0.12, 0.12), sl=None, deform=lambda q: V((q.x, q.y * (1 - (q.z + 0.06) / 0.12 * 0.8), q.z))), BARE, bev=0.006, M=F @ T(0, 0, 0.06))
    # hardened tip
    tp = path[-1]
    f.add(md_box((0.3, 0.3, 0.2), sl=None, deform=lambda q: V((q.x * (1 - 0.3 * (0.15 - q.y) / 0.3), q.y, q.z * (1 - 0.7 * (0.15 - q.y) / 0.3)))), BARE, bev=0.01,
          M=T(tp + V((0, 0.05, 0.02))) @ R(-12, 'X'))
    # hinge boss + rod lug on the back
    f.cyl(0.22, 0.4, M=R(90, 'Y'), mat=DARK, bev=0.01, segs=28)
    P = V((0, -0.9, 0.38))
    for x0 in (-0.11, 0.07):
        f.plate(convex_hull_2d(circle_pts(0.12, 16, P.y, P.z) + [(-0.65, 0.2), (-1.15, 0.12)]), 0.04, M=PM((x0, 0, 0), (0, 1, 0), (0, 0, 1)), mat=PAINT, bev=0.006, sl=None)
    f.cyl(0.045, 0.26, M=T(P) @ R(90, 'Y'), mat=BARE, segs=12)
    f.bolts([frame((x, -0.35, 0.2), (0, 0, 1)) for x in (-0.12, 0.12)], size=0.018)


# ================================================================================================= PISTONS
def build_pistons(turret, ua, fa, mounts, fingers, sh, el):
    info = []
    k = 1
    for sx in (-1, 1):
        info.append(make_piston(k, turret, (sx * 1.65, -3.2, 0.8), ua, (sx * 1.65, -1.0, 3.0), sh, -30, 55, rb=0.3)[2]); k += 1
    for sx in (-1, 1):
        info.append(make_piston(k, ua, (sx * 0.42, 2.53, 2.4), fa, (sx * 0.42, TAIL.y, TAIL.z), el, -30, 75, rb=0.26)[2]); k += 1
    for mt, fg in zip(mounts, fingers):
        info.append(make_piston(k, mt, (0, -0.25, 1.6), fg, (0, -0.9, 0.38), fg, -30, 19, rb=0.11, ports=False)[2]); k += 1
    return info


def seg_col(owner, extra=()):
    """<owner>__col: box around the owner's own geometry plus rigidly attached pivot nodes (in owner space)."""
    pts = []
    Wi = owner.world_matrix().inverted()
    for nd in (owner,) + tuple(extra):
        b = L.node_bounds(nd)
        if not b: continue
        M = Wi @ nd.world_matrix()
        pts += [M @ V((x, y, z)) for x in (b[0].x, b[1].x) for y in (b[0].y, b[1].y) for z in (b[0].z, b[1].z)]
    lo = V((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = V((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    L.add_col(owner, [L.col_box(lo, hi)])


def main():
    L.begin()
    rail = build_rail()
    base = build_base()
    tur = build_turret(base)
    sh, ua = build_upper(tur)
    el, fa = build_fore(ua)
    wr, cl, mounts, fingers = build_wrist_claw(fa)
    info = build_pistons(tur, ua, fa, mounts, fingers, sh, el)
    # collision: one box per rigid segment, parented to the moving node (kinematic in the engine) + static base/rail
    for owner, extra in ((rail, ()), (base, ()), (tur, ()), (ua, (sh,)), (fa, (el,)), (cl, ())):
        seg_col(owner, extra)
    objs = L.finalize()
    total = L.report(objs, 'mech_arm')
    if not NO_BAKE:
        byname = {o.name: o for o in objs}
        rigid = [['arm_shoulder', 'arm_upper'], ['arm_elbow', 'arm_fore']]   # parts that always move together
        groups = [[byname[n] for n in g] for g in rigid]
        L.uv_and_mask(objs, ao_distance=1.0, ao_samples=16, isolate=True, groups=groups, skip=[o for o in objs if L.is_col(o)])
    else:
        for o in L.mesh_objs(objs): C.uv_meters(o)
    L.export(OUT, objs)
    return objs, info


if __name__ == '__main__':
    main()
