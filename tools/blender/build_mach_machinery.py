"""machinery.glb generator (machinery agent).

    python3 tools/blender/build_mach_machinery.py [--no-bake] [--only power_relay,vent_fan]

Every machine is a TOP-LEVEL node at the origin (0,0,0). Origin = floor-contact centre unless documented
otherwise (hanging items: the ceiling attachment point). Moving parts are child nodes whose origin is the
pivot. Front = three.js +Z (Blender -Y).  See docs/assets/machinery.md.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mach_parts import *
import mach_lib as L

NO_BAKE = '--no-bake' in sys.argv
ONLY = None
if '--only' in sys.argv:
    ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(','))
OUT = L.out_path('machinery.glb', ONLY or NO_BAKE)   # --only / --no-bake builds never overwrite the published GLB

PAINT, HAZ, RED = 'M_PaintedSteel', 'M_PaintedSteelHazard', 'M_PaintedSteelRed'
DARK, BARE, CHROME, RUST = 'M_DarkSteel', 'M_BareSteel', 'M_Chrome', 'M_RustySteel'
RUB, PLAS, GLASS, GRATE, DIAMOND = 'M_Rubber', 'M_Plastic', 'M_Glass', 'M_Grate', 'M_DiamondPlate'
CYAN, AMBER, REDL, WHITE = 'M_EmissiveCyan', 'M_EmissiveAmber', 'M_EmissiveRed', 'M_EmissiveWhite'
SCREEN = 'M_ScreenDisplay'

REG = []


def machine(kind='floor', ao=1.0, extras=None):
    def deco(fn):
        REG.append(dict(name=fn.__name__, fn=fn, kind=kind, ao=ao, extras=extras or {}))
        return fn
    return deco


def jx(axis, lo, hi, extra=None):
    d = {'joint': 'rotation.' + axis, 'min_deg': lo, 'max_deg': hi}
    if extra: d.update(extra)
    return d


def face_frame(c, normal, up=(0, 0, 1)):
    nrm = V(normal).normalized()
    xr = V(up).cross(nrm)
    if xr.length < 1e-6: xr = V((1, 0, 0))
    return frame(c, nrm, xr)


def screw_heads(n, frames, size=0.007, mat=BARE):
    for F in frames:
        n.hardware(md_lathe([(size, -0.001), (size, size * 0.3), (size * 0.75, size * 0.6), (0, size * 0.7)], 8), mat, F)


def door_panel(n, c, w, h, mat=PAINT, hinge_side=-1, handle=True, vents=0, window=None, t=0.04):
    """Cabinet door on the -Y face centred at c (c.y = front surface of the carcass)."""
    c = V(c)
    n.box((w, t, h), loc=c + V((0, -t / 2, 0)), mat=mat, bev=0.012)
    # pressed perimeter stiffener
    for (sx, sz, x, z) in ((w - 0.12, 0.025, 0, h / 2 - 0.06), (w - 0.12, 0.025, 0, -h / 2 + 0.06),
                           (0.025, h - 0.145, w / 2 - 0.06, 0), (0.025, h - 0.145, -w / 2 + 0.06, 0)):
        n.box((sx, 0.012, sz), loc=c + V((x, -t - 0.006, z)), mat=mat, bev=0.0, sl=None)
    for zz in (-h * 0.36, h * 0.36):   # hinges
        n.cyl(0.022, 0.16, loc=c + V((hinge_side * (w / 2 + 0.005), -t - 0.01, zz)), mat=DARK, segs=12, chamfer=0.004)
    if handle:
        x = -hinge_side * (w / 2 - 0.09)
        n.box((0.06, 0.02, 0.22), loc=c + V((x, -t - 0.01, 0.0)), mat=DARK, bev=0.006)
        n.box((0.03, 0.05, 0.16), loc=c + V((x, -t - 0.035, 0.0)), mat=BARE, bev=0.006)
        n.cyl(0.014, 0.012, M=face_frame(c + V((x, -t - 0.02, -0.16)), (0, -1, 0)), mat=BARE, segs=12)   # key lock
    for k in range(vents):
        louvre_panel(n, face_frame(c + V((0, -t, -h / 2 + 0.2 + k * 0.26)), (0, -1, 0)), w * 0.6, 0.18, slats=5, mat=mat, depth=0.02)
    return c + V((0, -t, 0))


# ======================================================================================= POWER RELAY
@machine('wall', ao=0.8)
def power_relay(n):
    """Objective: wall-sized relay cabinet 3.3 x 0.95 x 2.9 m. Origin = floor level, centre of the BACK face
    (put it against a wall); front = three +Z.  Child nodes: power_relay_lever (main switch, rotation.x),
    power_relay_lamp_0..5 (emissive lenses: red/amber)."""
    W, D, H = 3.3, 0.9, 2.75
    yb = 0.0                     # back face
    yf = -D                      # front face of carcass
    # plinth with hazard kick strip + floor anchors
    n.box((W + 0.08, D + 0.06, 0.14), loc=(0, -D / 2, 0.07), mat=DARK, bev=0.015)
    n.box((W + 0.09, 0.02, 0.1), loc=(0, yf - 0.04, 0.07), mat=HAZ, bev=0.004)
    for sx in (-1, 1):
        for y in (-0.15, -D + 0.15):
            n.bolts([T(sx * (W / 2 + 0.02), y, 0.14)], size=0.022)
    # carcass: three bays + frame posts
    bays = [(-1.1, 1.0), (0.0, 1.06), (1.1, 1.0)]
    n.box((W, D - 0.05, H - 0.14), loc=(0, -D / 2 + 0.025, 0.14 + (H - 0.14) / 2), mat=PAINT, bev=0.02, dens=0.8)
    for x in (-W / 2 + 0.035, -0.565, 0.565, W / 2 - 0.035):
        n.box((0.07, 0.06, H - 0.14), loc=(x, yf + 0.02, 0.14 + (H - 0.14) / 2), mat=DARK, bev=0.008)
    n.box((W + 0.06, D + 0.04, 0.1), loc=(0, -D / 2, H + 0.05), mat=DARK, bev=0.015)           # roof cap
    n.box((W + 0.02, 0.05, 0.12), loc=(0, yf - 0.005, H - 0.04), mat=HAZ, bev=0.008)          # hazard header
    # --- left bay: breaker panel with vents
    cL = door_panel(n, (-1.1, yf, 1.3), 0.98, 2.1, hinge_side=-1, vents=3)
    label(n, '440', face_frame(cL + V((0, 0, 0.78)), (0, -1, 0)), h=0.09, plate_mat=RED, mat=BARE)
    # --- right bay: relay bank behind a window
    cR = V((1.1, yf, 1.3))
    n.box((0.98, 0.04, 2.1), loc=cR + V((0, -0.02, 0)), mat=PAINT, bev=0.012)
    win_c = cR + V((0, -0.04, 0.35))
    for (sx, sz, x, z) in ((0.74, 0.05, 0, 0.42), (0.74, 0.05, 0, -0.42), (0.05, 0.89, 0.345, 0), (0.05, 0.89, -0.345, 0)):
        n.box((sx, 0.05, sz), loc=win_c + V((x, -0.025, z)), mat=DARK, bev=0.008)
    n.box((0.64, 0.006, 0.79), loc=win_c + V((0, -0.03, 0)), mat=GLASS, bev=0.0, sl=None)
    n.box((0.66, 0.01, 0.81), loc=win_c + V((0, 0.03, 0)), mat=DARK, bev=0.0, sl=None)          # back plate of the bank
    for row in range(3):          # relay coils behind the glass
        for col in range(4):
            p = win_c + V((-0.225 + col * 0.15, 0.0, -0.26 + row * 0.26))
            n.cyl(0.045, 0.1, M=T(p + V((0, -0.02, 0.0))) @ axis_matrix('-Y'), mat=RED, segs=14, chamfer=0.006)
            n.box((0.11, 0.03, 0.12), loc=p + V((0, 0.012, 0)), mat=PLAS, bev=0.006)
            n.cyl(0.012, 0.03, M=T(p + V((0, -0.08, 0.0))) @ axis_matrix('-Y'), mat=BARE, segs=8)
    screw_heads(n, [face_frame(win_c + V((sx * 0.345, -0.05, sz * 0.42)), (0, -1, 0)) for sx in (-1, 1) for sz in (-1, 1)])
    louvre_panel(n, face_frame(cR + V((0, -0.04, -0.6)), (0, -1, 0)), 0.6, 0.5, slats=8, mat=PAINT, depth=0.025)
    # --- centre bay: main switch plate, gauges, lamp row
    cC = V((0.0, yf, 1.3))
    n.box((1.04, 0.05, 2.1), loc=cC + V((0, -0.025, 0)), mat=PAINT, bev=0.012)
    n.box((0.62, 0.06, 0.9), loc=cC + V((0, -0.08, -0.15)), mat=DARK, bev=0.015)               # switch mounting plate
    n.box((0.64, 0.02, 0.06), loc=cC + V((0, -0.11, 0.29)), mat=HAZ, bev=0.004)
    n.box((0.64, 0.02, 0.06), loc=cC + V((0, -0.11, -0.59)), mat=HAZ, bev=0.004)
    n.bolts([face_frame(cC + V((sx * 0.27, -0.11, -0.15 + sz * 0.38)), (0, -1, 0)) for sx in (-1, 1) for sz in (-1, 1)], size=0.016)
    # lever pivot boss on the plate (the lever node rotates about its local X)
    piv = cC + V((0.0, -0.32, -0.15))
    n.cyl(0.13, 0.2, M=T(cC + V((0.0, -0.18, -0.15))) @ axis_matrix('-Y'), mat=DARK, bev=0.01, segs=24)
    for sx in (-1, 1):
        n.box((0.05, 0.26, 0.26), loc=piv + V((sx * 0.15, 0.08, 0)), mat=DARK, bev=0.01)       # clevis cheeks
        n.cyl(0.05, 0.03, M=T(piv + V((sx * 0.19, 0, 0))) @ R(90, 'Y'), mat=BARE, segs=14, chamfer=0.006)
    # quadrant plate with ON / OFF marks
    quad = [(0.0, 0.0)] + [(0.31 * math.cos(math.radians(a)), 0.31 * math.sin(math.radians(a))) for a in range(-40, 101, 10)]
    n.plate(quad, 0.012, M=PM(piv + V((-0.2, 0.02, 0)), (0, -1, 0), (0, 0, 1)), mat=DARK, bev=0.003, sl=None)
    label(n, '0', face_frame(piv + V((-0.215, -0.0, 0.25)), (-1, 0, 0)), h=0.05, mat=BARE)
    label(n, '1', face_frame(piv + V((-0.215, -0.215, -0.13)), (-1, 0, 0)), h=0.05, mat=REDL)
    lever = Node('power_relay_lever', n, tuple(piv), extras=jx('x', 0, 120, {'note': '0 = OFF (handle up), 120 = ON (pulled down toward the player)'}))
    lever.cyl(0.075, 0.26, M=R(90, 'Y'), mat=BARE, segs=20, chamfer=0.008)                   # hub
    lever.box((0.09, 0.06, 0.62), loc=(0, 0, 0.34), mat=RED, bev=0.012)                         # arm (points up at rest)
    lever.box((0.11, 0.08, 0.06), loc=(0, 0, 0.08), mat=RED, bev=0.01)
    lever.cyl(0.03, 0.34, M=T(0, 0, 0.7) @ R(90, 'Y'), mat=DARK, segs=12)                       # cross grip pin
    lever.cyl(0.045, 0.26, M=T(0, 0, 0.7) @ R(90, 'Y'), mat=RUB, segs=16, chamfer=0.01)        # rubber grip
    lever.box((0.12, 0.012, 0.18), loc=(0, -0.036, 0.34), mat=HAZ, bev=0.003, sl=None)
    # analog gauges above the switch
    for k, x in enumerate((-0.25, 0.25)):
        g = cC + V((x, -0.05, 0.62))
        n.cyl(0.13, 0.05, M=T(g) @ axis_matrix('-Y'), mat=DARK, bev=0.008, segs=28)
        n.cyl(0.11, 0.004, M=T(g + V((0, -0.03, 0))) @ axis_matrix('-Y'), mat=PLAS, segs=28)
        n.box((0.008, 0.004, 0.09), M=T(g + V((0, -0.036, 0))) @ R(-35 + 70 * k, 'Y') @ T(0, 0, 0.035), mat=REDL, bev=0.0, sl=None)
        n.cyl(0.114, 0.006, M=T(g + V((0, -0.05, 0))) @ axis_matrix('-Y'), mat=GLASS, segs=28)
        for a in range(-60, 61, 20):     # tick marks
            n.box((0.006, 0.003, 0.02), M=T(g + V((0, -0.033, 0))) @ R(a, 'Y') @ T(0, 0, 0.088), mat=BARE, bev=0.0, sl=None)
    label(n, 'R3', face_frame(cC + V((0, -0.05, 0.9)), (0, -1, 0)), h=0.1, plate_mat=PAINT, mat=BARE)
    # status lamps (separate nodes: power_relay_lamp_k) on a dark strip under the header
    n.box((W - 0.4, 0.05, 0.14), loc=(0, yf - 0.03, H - 0.22), mat=DARK, bev=0.01)
    lamp_cols = [REDL, REDL, AMBER, AMBER, REDL, REDL]
    for k, m in enumerate(lamp_cols):
        x = -1.25 + k * 0.5
        c = V((x, yf - 0.055, H - 0.22))
        n.cyl(0.06, 0.03, M=T(c) @ axis_matrix('-Y'), mat=BARE, segs=20, chamfer=0.006)        # bezel
        n.box((0.09, 0.01, 0.12), loc=c + V((0, 0.0, 0)), mat=DARK, bev=0.0, sl=None)
        lamp = Node(f'power_relay_lamp_{k}', n, tuple(c + V((0, -0.03, 0))), extras={'lamp': 1, 'color': 'red' if m == REDL else 'amber'})
        lamp.add(md_lathe([(0, 0), (0.045, 0), (0.045, 0.012), (0.035, 0.03), (0, 0.036)], 18).xf(axis_matrix('-Y')), m, bev=0.0)
        n.box((0.1, 0.03, 0.03), loc=c + V((0, -0.02, 0.075)), mat=DARK, bev=0.0, sl=None)    # visor
    # top: cable trays + conduits into the wall + insulators with busbars
    n.box((W - 0.2, 0.5, 0.06), loc=(0, -0.3, H + 0.16), mat=DARK, bev=0.008)
    for x in (-1.3, -0.65, 0.0, 0.65, 1.3):
        n.box((0.04, 0.5, 0.14), loc=(x, -0.3, H + 0.2), mat=DARK, bev=0.0, sl=None)
    for k, x in enumerate((-1.2, -0.4, 0.4, 1.2)):
        pipe_run(n, [(x, -0.25, H + 0.1), (x, -0.25, H + 0.55), (x, 0.0, H + 0.55)], r=0.05 + 0.01 * (k % 2), mat=DARK, flanges=False, sides=14)
        n.box((0.16, 0.06, 0.16), loc=(x, -0.03, H + 0.55), mat=DARK, bev=0.008)                # wall gland
    for k in range(3):
        x = -0.35 + k * 0.35
        for z in (H + 0.12,):
            n.lathe([(0.0, 0.0), (0.07, 0.0), (0.07, 0.03), (0.05, 0.05), (0.075, 0.07), (0.05, 0.1), (0.075, 0.12), (0.05, 0.15),
                     (0.075, 0.17), (0.045, 0.2), (0.0, 0.2)], M=T(x, -0.62, z), mat=PLAS, segs=16, sl=None)
        n.box((0.06, 0.012, 0.06), loc=(x, -0.62, H + 0.33), mat=BARE, bev=0.0, sl=None)
    n.box((0.82, 0.04, 0.012), loc=(0, -0.62, H + 0.33), mat=BARE, bev=0.0, sl=None)               # busbar
    # side heat-sink fins on +X, cable entries on -X
    for k in range(9):
        n.box((0.06, 0.6, 0.012), loc=(W / 2 + 0.03, -0.45, 0.6 + k * 0.16), mat=DARK, bev=0.0, sl=None)
    for k in range(3):
        hose(n, [(-W / 2 - 0.0, -0.3 - k * 0.15, 0.35), (-W / 2 - 0.12, -0.3 - k * 0.15, 0.3), (-W / 2 - 0.2, -0.3 - k * 0.15, 0.05),
                 (-W / 2 - 0.6, -0.4 - k * 0.2, 0.04)], r=0.035, fittings=True)
    # warning beacon on the roof corner
    beacon(n, V((W / 2 - 0.25, -D + 0.2, H + 0.1)), (0, 0, 1), lens_mat=AMBER)


# ======================================================================================= shared machinery parts
def flange_pair(n, c, d, r, mat=DARK, bolts=8, gap=0.006):
    """Bolted pipe flange joint at c on a pipe of radius r with direction d."""
    d = V(d).normalized()
    for s in (-1, 1):
        F = frame(V(c) + d * (s * (0.03 + gap / 2)), d)
        n.cyl(r * 1.6 + 0.03, 0.06, M=F, mat=mat, segs=24 if r > 0.1 else 16, chamfer=0.008)
    F = frame(V(c) + d * (0.06 + gap / 2), d)
    rb = r * 1.6 + 0.03 - max(0.025, r * 0.18)
    n.bolts([F @ T(rb * math.cos(a), rb * math.sin(a), 0.0) for a in [TAU * k / bolts + PI / bolts for k in range(bolts)]],
            size=max(0.012, r * 0.1), washer=False, length=max(0.012, r * 0.1))
    F2 = frame(V(c) - d * (0.06 + gap / 2), -d)
    n.bolts([F2 @ T(rb * math.cos(a), -rb * math.sin(a), 0.0) for a in [TAU * k / bolts + PI / bolts for k in range(bolts)]],
            size=max(0.012, r * 0.1), washer=False)


def gate_valve(n, c, d, r, up=(0, 0, 1), wheel_r=None, mat=PAINT, wheel_mat=RED):
    """Gate valve on a pipe through c along d: flanged body, bonnet, stem and handwheel (pointing `up`)."""
    c, d, u = V(c), V(d).normalized(), V(up).normalized()
    wr = wheel_r or max(0.12, r * 1.6)
    F = frame(c, d, u)
    n.cyl(r * 1.35, r * 2.2, M=F, mat=mat, segs=20, chamfer=0.01)            # body
    for s in (-1, 1):
        Ff = frame(c + d * (s * r * 1.15), d * s, u)
        n.cyl(r * 1.75, 0.07, M=Ff, mat=mat, segs=20, chamfer=0.01)
        n.bolts([Ff @ T(r * 1.45 * math.cos(a), r * 1.45 * math.sin(a), 0.035) for a in [TAU * k / 8 + PI / 8 for k in range(8)]],
                size=max(0.012, r * 0.1), washer=False)
    Fu = frame(c, u, d)
    n.cyl(r * 0.95, r * 1.6, M=Fu @ T(0, 0, r * 1.3), mat=mat, segs=16, chamfer=0.008)  # bonnet
    n.cyl(r * 1.2, 0.05, M=Fu @ T(0, 0, r * 2.1), mat=mat, segs=16, chamfer=0.008)
    n.cyl(r * 0.25, r * 1.2 + 0.15, M=Fu @ T(0, 0, r * 2.1 + (r * 1.2 + 0.15) / 2), mat=BARE, segs=8)   # stem
    zt = r * 2.1 + r * 1.2 + 0.12
    n.add(md_torus(wr, max(0.012, wr * 0.09), None, 28, 8), wheel_mat, M=Fu @ T(0, 0, zt))
    for k in range(4):
        n.box((wr * 2, max(0.02, wr * 0.12), max(0.012, wr * 0.06)), M=Fu @ T(0, 0, zt) @ R(45 * k, 'Z'), mat=wheel_mat, bev=0.0, sl=None)
    n.cyl(max(0.03, wr * 0.22), 0.06, M=Fu @ T(0, 0, zt), mat=wheel_mat, segs=12)


def gauge(n, c, normal, r=0.08, up=(0, 0, 1), stem=None):
    F = face_frame(V(c), normal, up)
    n.cyl(r, r * 0.5, M=F @ T(0, 0, r * 0.25), mat=DARK, segs=20, chamfer=r * 0.08)
    n.cyl(r * 0.86, 0.004, M=F @ T(0, 0, r * 0.5 + 0.001), mat=PLAS, segs=20)
    n.box((r * 0.06, r * 0.75, 0.004), M=F @ T(0, 0, r * 0.5 + 0.004) @ R(-40, 'Z') @ T(0, r * 0.3, 0), mat=REDL, bev=0.0, sl=None)
    n.cyl(r * 0.88, 0.006, M=F @ T(0, 0, r * 0.5 + 0.01), mat=GLASS, segs=20)
    if stem:
        n.cyl(0.012, stem, M=F @ T(0, 0, -stem / 2), mat=BARE, segs=8)


def crane_hook(n, top, s=1.0, mat=BARE, latch=True):
    """Forged single crane hook hanging below `top` (shank top), opening toward +X. s = scale (1 = ~0.75 m)."""
    top = V(top)
    C = top + V((0.06, 0, -0.62)) * s
    R_ = 0.2 * s
    path = [top + V((0, 0, -0.02)) * s, top + V((0, 0, -0.22)) * s, top + V((-0.03, 0, -0.33)) * s]
    for k in range(15):
        th = math.radians(168 + (392 - 168) * k / 14)
        path.append(C + V((R_ * math.cos(th), 0, R_ * math.sin(th))))
    path = spline(path, 4)
    nP = len(path)
    prof = [(0.085 * math.cos(a), 0.06 * math.sin(a)) for a in [TAU * k / 12 for k in range(12)]]
    scl = []
    for i in range(nP):
        t = i / (nP - 1)
        scl.append(s * (0.62 if t < 0.12 else (0.62 + (1.0 - 0.62) * min(1, (t - 0.12) / 0.15)) if t < 0.55 else lerp(1.0, 0.35, (t - 0.55) / 0.45)))
    n.sweep(path, prof, mat=mat, scale=scl, up=(0, 1, 0), caps=True)
    # shank: threaded neck + nut + swivel bearing housing
    n.cyl(0.055 * s, 0.25 * s, M=T(top + V((0, 0, 0.1)) * 1.0), mat=mat, segs=12)
    n.add(md_lathe([(0, 0), (0.1 * s, 0), (0.1 * s, 0.07 * s), (0.085 * s, 0.09 * s), (0, 0.09 * s)], 6, phase=PI / 6), DARK,
          M=T(top + V((0, 0, 0.0))))
    if latch:
        tip = C + V((R_ * math.cos(math.radians(392)), 0, R_ * math.sin(math.radians(392))))
        a = top + V((0.035, 0, -0.26)) * s
        d = tip - a
        F = frame((a + tip) / 2, V((0, 1, 0)), d)
        n.box((d.length * 0.98, 0.012 * s, 0.035 * s), M=F @ T(0, 0, 0), mat=DARK, bev=0.0, sl=None)


def wire_rope(n, p0, p1, r=0.016, mat=DARK, sides=6):
    n.sweep([V(p0), V(p1)], circle_profile(r, sides), mat=mat, caps=True)


# ======================================================================================= CRUCIBLE
def PYZ(x0):
    """Plate frame: outline (y, z) in the YZ plane, thickness along +X starting at x0."""
    return PM((x0, 0, 0), (0, 1, 0), (0, 0, 1))


def PXZ(y0):
    """Plate frame: outline (x, z) in the XZ plane, thickness along -Y starting at y0."""
    return PM((0, y0, 0), (1, 0, 0), (0, 0, 1))


def gear_teeth(n, centre_x, r, a0, a1, count, size=(0.12, 0.1, 0.08), mat=DARK, yz=(0.0, 0.0)):
    """Spur teeth on a disc/sector in the YZ plane (axis X) at x = centre_x, centre (y,z) = yz,
    angles a0..a1 (deg, from +Y toward +Z)."""
    tooth = md_box(size, sl=None, deform=lambda p: V((p.x, p.y * (1 - 0.45 * (p.z + size[2] / 2) / size[2]), p.z)))
    for k in range(count):
        a = a0 + (a1 - a0) * (k + 0.5) / count
        n.hardware(tooth, mat, T(centre_x, yz[0], yz[1]) @ R(a - 90, 'X') @ T(0, 0, r + size[2] / 2 - 0.005))


@machine('hang', ao=1.2)
def crucible(n):
    """Giant pouring ladle (6 m dia) in a lifting yoke. Origin = hook pin at the top of the yoke (hang it from
    the gantry hook or a ceiling point); everything hangs below (-Y).  Nodes: crucible_yoke (origin = hook pin,
    may swing), crucible_ladle (origin = trunnion axis, rotation.x = tilt, + pours over the lip toward +Z),
    crucible_melt (molten surface, hide it for an empty ladle)."""
    yk = Node('crucible_yoke', n, (0, 0, 0), extras={'joint': 'rotation.x/z', 'min_deg': -8, 'max_deg': 8, 'note': 'swing about the hook pin'})
    ZT = -5.6
    # ---- hook eye block (two plates) + pin
    eye = convex_hull_2d(circle_pts(0.55, 28) + [(-0.8, -1.0), (0.8, -1.0)])
    for y0 in (0.33, -0.21):
        yk.plate(eye, 0.12, M=PXZ(y0), mat=HAZ, bev=0.015, holes=[circle_pts(0.24, 24)])
    yk.cyl(0.22, 0.86, M=R(90, 'X'), mat=BARE, segs=24, chamfer=0.02)
    for s in (-1, 1):
        pin_cap(yk, V((0, s * 0.43, 0)), (0, s, 0), 0.26)
    # ---- cross beam (box girder with stiffeners)
    yk.box((7.9, 0.9, 1.0), loc=(0, 0, -1.45), mat=PAINT, bev=0.03, dens=0.8)
    yk.box((7.9, 1.0, 0.08), loc=(0, 0, -0.91), mat=PAINT, bev=0.012)
    yk.box((7.9, 1.0, 0.08), loc=(0, 0, -1.99), mat=PAINT, bev=0.012)
    for x in [-3.0 + 0.75 * k for k in range(9)]:
        if abs(x) < 0.9: continue
        for s in (-1, 1):
            yk.box((0.05, 0.06, 0.92), loc=(x, s * 0.47, -1.45), mat=PAINT, bev=0.0, sl=None)
    for s in (-1, 1):
        yk.box((0.06, 1.0, 1.16), loc=(s * 3.98, 0, -1.45), mat=HAZ, bev=0.01)
    label(yk, 'L2', face_frame(V((-1.9, -0.5, -1.45)), (0, -1, 0)), h=0.4, mat=DARK)
    label(yk, 'L2', face_frame(V((1.9, 0.5, -1.45)), (0, 1, 0)), h=0.4, mat=DARK)
    # ---- side arms: two plates each with a lightening slot, webs, trunnion bearing housings
    arm = convex_hull_2d([(-0.55, -1.0), (0.55, -1.0)] + circle_pts(0.85, 28, 0, ZT))
    slot = rounded_poly([(-0.25, -2.1), (0.25, -2.1), (0.2, -3.9), (-0.2, -3.9)], 0.12, 4)
    for s in (-1, 1):
        for xo in (-0.2, 0.2):
            yk.plate(arm, 0.12, M=PYZ(s * 3.62 + xo - 0.06), mat=PAINT, bev=0.015, holes=[slot])
        for y in (-0.52, 0.52):
            yk.box((0.4, 0.05, 2.6), loc=(s * 3.62, y, -3.3), mat=PAINT, bev=0.0, sl=None)
        yk.cyl(0.85, 0.62, M=T(s * 3.62, 0, ZT) @ R(90, 'Y'), mat=DARK, bev=0.02, segs=36)
        yk.box((0.62, 1.9, 0.16), loc=(s * 3.62, 0, ZT + 0.02), mat=DARK, bev=0.012)
        yk.bolts([frame((s * 3.62 + dx, dy, ZT + 0.1), (0, 0, 1)) for dx in (-0.18, 0.18) for dy in (-0.8, 0.8)], size=0.04, length=0.05)
        pin_cap(yk, V((s * 3.93, 0, ZT)), (s, 0, 0), 0.5)
    # tilt drive: gearbox + pinion on the inside of the +X arm (meshes with the ladle's gear sector)
    zp = ZT - 1.15
    yk.box((0.44, 0.62, 1.0), loc=(3.62, 0, ZT - 1.0), mat=PAINT, bev=0.015)                        # bracket
    yk.cyl(0.13, 0.12, M=T(3.19, 0, zp) @ R(90, 'Y'), mat=DARK, segs=16)                              # pinion
    gear_teeth(yk, 3.19, 0.13, 0, 360, 12, size=(0.12, 0.06, 0.06), yz=(0.0, zp))
    yk.cyl(0.06, 0.5, M=T(3.45, 0, zp) @ R(90, 'Y'), mat=BARE, segs=12)
    yk.box((0.42, 0.55, 0.5), loc=(4.05, 0, zp), mat=DARK, bev=0.02)                                   # gearbox
    yk.cyl(0.2, 0.55, M=T(4.05, 0.52, zp) @ R(90, 'X'), mat=PAINT, bev=0.01, segs=20)                # motor
    for k in range(4):
        yk.hardware(md_tube(0.215, 0.19, 0.02, segs=20), DARK, T(4.05, 0.36 + k * 0.1, zp) @ R(90, 'X'))
    hose(yk, [(4.05, 0.82, zp + 0.1), (4.15, 0.6, zp + 1.2), (4.1, 0.55, ZT + 1.5), (4.0, 0.5, -2.1)], r=0.035)
    # ---- ladle body
    ld = Node('crucible_ladle', yk, (0, 0, ZT), extras={'joint': 'rotation.x', 'min_deg': -10, 'max_deg': 95,
              'note': 'tilt about the trunnion axis; + pours over the lip toward +Z'})
    zb, zt = -3.4, 1.6
    rb_, rt_ = 2.4, 2.88

    def rz(z): return lerp(rb_, rt_, (z - zb) / (zt - zb))
    ld.lathe([(0, zb), (rb_ - 0.15, zb), (rb_, zb + 0.15), (rt_, zt), (rt_ + 0.14, zt + 0.06), (rt_ + 0.14, zt + 0.2),
              (rt_ - 0.08, zt + 0.22), (rt_ - 0.2, zt + 0.12)], mat=DARK, segs=64)
    ld.lathe([(rt_ - 0.2, zt + 0.12), (rt_ - 0.42, zt - 0.2), (rb_ - 0.25, zb + 0.55), (0, zb + 0.55)], mat=RUST, segs=64)
    for z in (-2.7, -0.75, 1.05):
        r0 = rz(z)
        ld.lathe([(r0 - 0.02, z - 0.16), (r0 + 0.1, z - 0.16), (r0 + 0.12, z - 0.14), (r0 + 0.12, z + 0.14), (r0 + 0.1, z + 0.16), (r0 - 0.02, z + 0.16)],
                 mat=PAINT, segs=64, closed=True)
    beta = math.degrees(math.atan2(rt_ - rb_, zt - zb))
    for k in range(20):
        a = TAU * k / 20 + TAU / 40
        if any(abs(((a - b + PI) % TAU) - PI) < 0.3 for b in (0.0, PI, PI * 1.5)):
            continue
        for (z0, z1) in ((-2.54, -0.91), (-0.59, 0.89)):
            zm = (z0 + z1) / 2
            M = Matrix.Rotation(a, 4, 'Z') @ T(rz(zm) + 0.07, 0, zm) @ R(beta, 'Y')
            ld.box((0.14, 0.07, z1 - z0), M=M, mat=RUST, bev=0.008)
    # trunnion pads, collars and pins
    for s in (-1, 1):
        ld.box((0.3, 1.7, 2.2), loc=(s * 2.83, 0, 0), mat=PAINT, bev=0.02)
        for dz in (-0.9, 0.9):
            for dy in (-0.7, 0.0, 0.7):
                ld.hardware(md_bolt(0.035, True), BARE, frame((s * 2.98, dy, dz), (s, 0, 0)))
        ld.cyl(0.62, 0.3, M=T(s * 3.13, 0, 0) @ R(90, 'Y'), mat=PAINT, bev=0.015, segs=36)
        ld.cyl(0.42, 0.85, M=T(s * 3.525, 0, 0) @ R(90, 'Y'), mat=BARE, segs=32, chamfer=0.02)
    # tilt gear sector (angles: pinion sits at -90 deg = below the axis)
    sec = [(0.95 * math.cos(math.radians(a)), 0.95 * math.sin(math.radians(a))) for a in range(-190, -74, 5)]
    sec += [(0.66 * math.cos(math.radians(a)), 0.66 * math.sin(math.radians(a))) for a in range(-75, -191, -5)]
    ld.plate(sec, 0.12, M=PYZ(3.13), mat=DARK, bev=0.01)
    gear_teeth(ld, 3.19, 0.95, -188, -77, 22, size=(0.12, 0.09, 0.07))
    # pour lip / spout toward -Y (three +Z)
    yl = -(rt_ + 0.05)
    Ms = T(0, yl + 0.1, zt + 0.02) @ R(-12, 'X')
    ld.plate([(-0.75, 0.0), (0.75, 0.0), (0.42, -0.95), (-0.42, -0.95)], 0.16, M=Ms, mat=DARK, bev=0.02)
    nrm = (Ms.to_3x3() @ V((0, 0, 1))).normalized()
    for s in (-1, 1):
        p0 = Ms @ V((s * 0.75, 0.0, 0.0)); p1 = Ms @ V((s * 0.42, -0.95, 0.0))
        d = p1 - p0
        ld.box((d.length, 0.1, 0.36), M=frame((p0 + p1) / 2 + nrm * 0.33, nrm, d), mat=DARK, bev=0.015)
    ld.box((1.5, 0.6, 0.14), loc=(0, yl + 0.3, zt + 0.12), mat=RUST, bev=0.02)
    # bottom: slide-gate nozzle; back: tipping lug
    ld.cyl(0.4, 0.3, M=T(0.9, 0.6, zb - 0.15), mat=DARK, bev=0.015, segs=24)
    ld.box((0.9, 0.7, 0.22), loc=(0.9, 0.6, zb - 0.38), mat=DARK, bev=0.02)
    ld.cyl(0.12, 0.25, M=T(0.9, 0.6, zb - 0.6), mat=BARE, segs=16, r2=0.09)
    zl = zb + 0.6; yc = rz(zl) + 0.35
    lug = convex_hull_2d(circle_pts(0.28, 20, yc, zl) + [(rz(zl) - 0.1, zl + 0.45), (rz(zl) - 0.1, zl - 0.5)])
    for xo in (-0.18, 0.1):
        ld.plate(lug, 0.08, M=PYZ(xo), mat=PAINT, bev=0.01, holes=[circle_pts(0.12, 16, yc, zl)])
    ld.cyl(0.11, 0.5, M=T(0, yc, zl) @ R(90, 'Y'), mat=BARE, segs=14, chamfer=0.01)
    # ---- molten surface + floating crust
    ml = Node('crucible_melt', ld, (0, 0, 1.2), extras={'note': 'molten metal surface; hide for an empty ladle'})
    ml.cyl(rz(1.2) - 0.39, 0.06, M=T(0, 0, -0.03), mat=AMBER, segs=48)
    rnd = random.Random(7)
    for k in range(14):
        a = rnd.uniform(0, TAU); rr = rnd.uniform(0.3, 2.0)
        sx, sy = rnd.uniform(0.25, 0.6), rnd.uniform(0.2, 0.45)
        d = md_lathe([(0, -0.02), (1.0, -0.02), (0.8, 0.03), (0.3, 0.05), (0, 0.055)], 9)
        d.deform(lambda p, sx=sx, sy=sy, k=k: V((p.x * sx * (1 + 0.25 * math.sin(p.y * 7 + k)), p.y * sy, p.z * (1 + 0.6 * math.cos(p.x * 5)))))
        ml.add(d.xf(T(rr * math.cos(a), rr * math.sin(a), 0.0) @ R(rnd.uniform(0, 360), 'Z')), DARK, bev=0.0)


# ======================================================================================= VENT FAN
@machine('wallonly', ao=0.9)
def vent_fan(n):
    """4 m axial ventilation fan in a square housing. Origin = fan axis on the WALL plane (back face),
    housing protrudes 1.25 m along +Z (three). vent_fan_blades: origin on the axis, spins about local Z
    (rotation.z)."""
    S, Rh = 4.7, 2.1
    sq = [(-S / 2, -S / 2), (S / 2, -S / 2), (S / 2, S / 2), (-S / 2, S / 2)]
    n.plate(sq, 0.08, M=PXZ(0.0), mat=DARK, bev=0.012, holes=[circle_pts(Rh + 0.02, 64)])
    n.bolts([face_frame(V((x, -0.08, z)), (0, -1, 0)) for x, z in
             [(t, sz * (S / 2 - 0.09)) for t in [-2.1 + 0.6 * k for k in range(8)] for sz in (-1, 1)] +
             [(sx * (S / 2 - 0.09), t) for t in [-1.5 + 0.6 * k for k in range(6)] for sx in (-1, 1)]], size=0.022)
    # square casing walls + front plate with the round opening
    for sx in (-1, 1):
        n.box((0.06, 1.1, S - 0.2), loc=(sx * (S / 2 - 0.13), -0.63, 0), mat=PAINT, bev=0.012)
        n.box((S - 0.2, 1.1, 0.06), loc=(0, -0.63, sx * (S / 2 - 0.13)), mat=PAINT, bev=0.012)
    front = [(-S / 2 + 0.1, -S / 2 + 0.1), (S / 2 - 0.1, -S / 2 + 0.1), (S / 2 - 0.1, S / 2 - 0.1), (-S / 2 + 0.1, S / 2 - 0.1)]
    n.plate(front, 0.06, M=PXZ(-1.12), mat=PAINT, bev=0.015, holes=[circle_pts(Rh + 0.25, 64)])
    for sx in (-1, 1):            # hazard corner chevrons on the front plate
        for sz in (-1, 1):
            Mc = Matrix(((-sx, 0, 0, sx * (S / 2 - 0.12)), (0, 0, -1, -1.18), (0, -sz, 0, sz * (S / 2 - 0.12)), (0, 0, 0, 1)))
            n.plate([(0, 0), (0.7, 0), (0, 0.7)], 0.012, M=Mc, mat=HAZ, bev=0.0, sl=None)
    # round shroud with stiffening rings and front flange
    n.tube(Rh + 0.08, Rh, 1.05, M=T(0, -0.6, 0) @ axis_matrix('-Y'), mat=DARK, segs=72)
    for y in (-0.38, -0.78):
        n.lathe([(Rh + 0.07, -0.04), (Rh + 0.18, -0.04), (Rh + 0.18, 0.04), (Rh + 0.07, 0.04)], M=T(0, y, 0) @ axis_matrix('-Y'), mat=DARK, segs=72, closed=True)
    n.tube(Rh + 0.3, Rh - 0.02, 0.06, M=T(0, -1.15, 0) @ axis_matrix('-Y'), mat=DARK, segs=72, chamfer=0.01)
    n.bolts([frame(V((0, -1.18, 0)) + V(((Rh + 0.18) * math.cos(a), 0, (Rh + 0.18) * math.sin(a))), (0, -1, 0)) for a in [TAU * k / 36 for k in range(36)]],
            size=0.02, washer=False)
    # motor nacelle on 4 struts
    n.cyl(0.55, 0.72, M=T(0, -0.5, 0) @ axis_matrix('-Y'), mat=PAINT, bev=0.02, segs=36)
    for k in range(6):
        n.hardware(md_tube(0.6, 0.54, 0.03, segs=36), DARK, T(0, -0.25 - k * 0.1, 0) @ axis_matrix('-Y'))
    n.cyl(0.45, 0.1, M=T(0, -0.1, 0) @ axis_matrix('-Y'), mat=DARK, segs=32, chamfer=0.01)
    n.box((0.3, 0.3, 0.22), loc=(0, -0.5, 0.64), mat=DARK, bev=0.015)                          # terminal box
    for k in range(4):
        a = PI / 4 + k * PI / 2
        d = V((math.cos(a), 0, math.sin(a)))
        c = d * ((0.55 + Rh) / 2) + V((0, -0.32, 0))
        n.box((Rh - 0.5, 0.26, 0.1), M=frame(c, V((0, -1, 0)), d) @ T(0, 0, 0), mat=DARK, bev=0.012)
        n.box((0.3, 0.3, 0.02), M=frame(d * (Rh - 0.02) + V((0, -0.32, 0)), -d, V((0, -1, 0))), mat=DARK, bev=0.0, sl=None)
    pipe_run(n, [(0, -0.5, 0.75), (0, -0.5, 1.2), (0.55, -0.32, 1.65), (0.9, -0.32, Rh - 0.1)], r=0.035, mat=DARK, flanges=False, sides=10)
    # front grille: rings + radial bars + centre plate
    yg = -1.25
    for r in (0.62, 0.98, 1.34, 1.7, 2.06, 2.36):
        n.add(md_torus(r, 0.013, None, 72 if r > 1 else 40, 6), BARE, M=T(0, yg, 0) @ R(90, 'X'))
    for k in range(16):
        a = TAU * k / 16
        d = V((math.cos(a), 0, math.sin(a)))
        n.box((1.85, 0.03, 0.02), M=frame(d * 1.45 + V((0, yg - 0.015, 0)), V((0, -1, 0)), d), mat=BARE, bev=0.0, sl=None)
    n.cyl(0.55, 0.03, M=T(0, yg - 0.01, 0) @ axis_matrix('-Y'), mat=DARK, segs=32, chamfer=0.006)
    label(n, 'U4', face_frame(V((0, yg - 0.026, 0.05)), (0, -1, 0)), h=0.22, mat=HAZ)
    # junction box + cable on the casing side
    n.box((0.4, 0.5, 0.6), loc=(S / 2 + 0.12, -0.6, -1.4), mat=PAINT, bev=0.02)
    hose(n, [(S / 2 + 0.12, -0.6, -1.1), (S / 2 + 0.15, -0.5, -0.4), (S / 2 + 0.12, -0.1, 0.4)], r=0.04)
    # blades
    bl = Node('vent_fan_blades', n, (0, -0.95, 0), extras={'joint': 'rotation.z', 'spin': 1, 'note': 'rotor; spin about local Z'})
    bl.lathe([(0, 0.25), (0.5, 0.25), (0.5, 0.05), (0.42, -0.12), (0.22, -0.3), (0, -0.36)], M=axis_matrix('-Y'), mat=DARK, segs=32)
    bl.bolts([frame(V((0.38 * math.cos(a), 0.05 * 0 - 0.0, 0.38 * math.sin(a))) + V((0, -0.05, 0)), (0, -1, 0)) for a in [TAU * k / 14 for k in range(14)]], size=0.02, washer=False)
    blade_in = [(0.42, -0.26), (1.75, -0.4), (1.75, 0.4), (0.42, 0.26)]
    blade_tip = [(1.75, -0.4), (1.98, -0.4), (2.02, -0.2), (2.02, 0.2), (1.98, 0.4), (1.75, 0.4)]

    def twist(p):
        r = max(0.42, p.x)
        ang = math.radians(lerp(40, 18, (r - 0.42) / 1.6))
        y, z = p.y, p.z
        return V((p.x, y * math.cos(ang) - z * math.sin(ang), y * math.sin(ang) + z * math.cos(ang)))
    for k in range(7):
        a = TAU * k / 7
        Mb = Matrix(((math.cos(a), -math.sin(a), 0, 0), (0, 0, -1, 0), (math.sin(a), math.cos(a), 0, 0), (0, 0, 0, 1)))
        for outline, m in ((blade_in, PAINT), (blade_tip, HAZ)):
            d = md_plate(outline, 0.035, None, dens=0.25, center=True)
            d.deform(twist)
            bl.add(d.xf(Mb), m, bev=0.006, seg=1)
        bl.box((0.22, 0.5, 0.14), M=Mb @ T(0.48, 0, 0) @ R(30, 'X'), mat=DARK, bev=0.012)


# ======================================================================================= CHAIN / HOOK
def ceiling_anchor(n, mat=DARK):
    n.box((0.34, 0.34, 0.04), loc=(0, 0, -0.02), mat=mat, bev=0.008)
    n.bolts([frame((sx * 0.12, sy * 0.12, -0.04), (0, 0, -1)) for sx in (-1, 1) for sy in (-1, 1)], size=0.018)
    eye = convex_hull_2d(circle_pts(0.06, 16, 0, -0.13) + [(-0.09, -0.04), (0.09, -0.04)])
    n.plate(eye, 0.04, M=PXZ(0.02), mat=mat, bev=0.006, holes=[circle_pts(0.025, 12, 0, -0.13)])
    # shackle: bow + pin (pin along Y through the eye)
    pts = [V((0.0, -0.055, -0.13)), V((0.0, -0.06, -0.2)), V((0.0, -0.035, -0.27)), V((0.0, 0.0, -0.285)), V((0.0, 0.035, -0.27)),
           V((0.0, 0.06, -0.2)), V((0.0, 0.055, -0.13))]
    n.sweep(spline(pts, 4), circle_profile(0.016, 8), mat=BARE, caps=True)
    n.cyl(0.018, 0.15, M=T(0, 0, -0.13) @ R(90, 'X'), mat=BARE, segs=10)
    for s in (-1, 1):
        n.cyl(0.028, 0.03, M=T(0, s * 0.075, -0.13) @ R(90, 'X'), mat=BARE, segs=6)


@machine('hang', ao=0.3)
def chain_hanging_6m(n):
    """6 m hanging chain with real interlocked links. Origin = ceiling attachment point; hangs along -Y."""
    ceiling_anchor(n)
    rnd = random.Random(11)
    il, iw, dd = 0.11, 0.045, 0.026
    link = md_link(il, iw, dd, 12, 6)
    z = -0.285 + 0.016 - il / 2 + 0.0
    k = 0
    while z - il / 2 - dd > -6.0:
        rot = (90 if k % 2 else 0) + rnd.uniform(-6, 6)
        tilt = rnd.uniform(-2.5, 2.5)
        n.hardware(link, RUST, T(0, 0, z) @ R(rot, 'Z') @ R(tilt, 'X'))
        z -= il
        k += 1
    n.extras['links'] = k


@machine('hang', ao=0.4)
def hook_hanging(n):
    """Hanging crane hook: anchor + shackle, 1.9 m wire rope, socket, hazard overhaul ball, swivel, forged hook.
    Origin = ceiling attachment point; hangs along -Y (~3.4 m total)."""
    ceiling_anchor(n)
    n.add(md_torus(0.05, 0.014, None, 16, 6), BARE, M=T(0, 0, -0.3))
    wire_rope(n, (0, 0, -0.32), (0, 0, -2.15), r=0.018)
    for zz in (-0.42, -0.5):
        n.box((0.06, 0.05, 0.04), loc=(0, 0, zz), mat=BARE, bev=0.0, sl=None)                     # rope clips
    n.lathe([(0, -2.1), (0.035, -2.1), (0.06, -2.2), (0.06, -2.34), (0, -2.34)], mat=BARE, segs=12)      # socket
    ball = [(0.0, -2.34)] + [(0.23 * math.sin(math.radians(a)), -2.56 + 0.23 * math.cos(math.radians(a))) for a in range(15, 166, 15)] + [(0.0, -2.79)]
    n.lathe(ball, mat=HAZ, segs=28, sl=None)                                                       # overhaul ball
    n.add(md_tube(0.235, 0.22, 0.04, segs=28), DARK, M=T(0, 0, -2.56))
    n.cyl(0.07, 0.08, M=T(0, 0, -2.82), mat=DARK, segs=12, chamfer=0.01)                         # swivel
    crane_hook(n, (0, 0, -2.86), s=1.0)


# ======================================================================================= STEAM MANIFOLD
def emitter(n, name, pos, direction, kind='steam'):
    d = V(direction).normalized()
    rot = V((0, -1, 0)).rotation_difference(d).to_euler('XYZ')
    return Node(name, n, tuple(pos), rot, extras={'emitter': kind, 'dir_axis': '+Z'})


def pipe_band(n, c, d, r, w=0.08, mat=HAZ):
    n.cyl(r + 0.006, w, M=frame(V(c), V(d)), mat=mat, segs=24 if r > 0.1 else 16)


def dished_cap(n, c, d, r, mat=DARK):
    F = frame(V(c), V(d))
    prof = [(r, -0.02), (r, 0.04)] + [(r * math.cos(math.radians(a)), 0.04 + r * 0.45 * math.sin(math.radians(a))) for a in range(15, 91, 15)]
    n.lathe(prof[:-1] + [(0.0, prof[-1][1])], M=F, mat=mat, segs=28, sl=None)


@machine('wall', ao=0.7)
def steam_pipe_manifold(n):
    """Steam distribution manifold against a wall: lagged header on stands, inlet with a big gate valve,
    three valved risers into the wall, two safety valves with vent stacks, drain, gauges.
    Origin = floor level on the wall plane; front = three +Z.  Empties steam_emitter_0..3: origin at the
    nozzle mouth, emission direction = local +Z (three) - 0,1 vent stacks (up), 2 drain (down),
    3 leaking flange (forward)."""
    yh, zh, rh = -0.75, 1.0, 0.2
    # header pipe + lagging jacket + end caps
    n.cyl(rh, 4.0, M=T(0, yh, zh) @ R(90, 'Y'), mat=DARK, segs=28)
    for s in (-1, 1):
        flange_pair(n, (s * 2.0, yh, zh), (s, 0, 0), rh, mat=DARK, bolts=10)
        dished_cap(n, (s * 2.09, yh, zh), (s, 0, 0), rh * 1.25)
    n.cyl(rh + 0.09, 2.6, M=T(0.05, yh, zh) @ R(90, 'Y'), mat=BARE, segs=32, chamfer=0.02)      # cladding
    for k in range(6):
        n.cyl(rh + 0.1, 0.05, M=T(-1.2 + k * 0.5, yh, zh) @ R(90, 'Y'), mat=DARK, segs=32)
    pipe_band(n, (1.55, yh, zh), (1, 0, 0), rh, w=0.12)
    # stands (two H-columns with saddles and U-bolts)
    for x in (-1.45, 1.6):
        n.box((0.5, 0.6, 0.03), loc=(x, yh, 0.015), mat=DARK, bev=0.006)
        n.bolts([frame((x + dx, yh + dy, 0.03), (0, 0, 1)) for dx in (-0.19, 0.19) for dy in (-0.24, 0.24)], size=0.016, length=0.02)
        for dx in (-0.09, 0.09):
            n.box((0.02, 0.22, 0.62), loc=(x + dx, yh, 0.34), mat=HAZ, bev=0.0, sl=None)
        n.box((0.16, 0.02, 0.62), loc=(x, yh, 0.34), mat=HAZ, bev=0.0, sl=None)
        sad = [(-0.28, 0.0), (0.28, 0.0), (0.28, 0.12)] + [(0.3 * math.cos(math.radians(a)), 0.36 - 0.3 * math.sin(math.radians(a))) for a in range(-20, -161, -20)] + [(-0.28, 0.12)]
        n.plate(sad, 0.16, M=PM((x - 0.08, yh, 0.65), (0, 1, 0), (0, 0, 1)), mat=DARK, bev=0.008)
        n.sweep([V((x, yh - 0.31, 0.75)), V((x, yh - 0.3, zh)), V((x, yh, zh + 0.31)), V((x, yh + 0.3, zh)), V((x, yh + 0.31, 0.75))],
                circle_profile(0.014, 6), mat=BARE, caps=True)
    # inlet: wall -> forward -> down into the header (big gate valve, leaking flange)
    xi = -1.7
    pipe_run(n, [(xi, 0.0, 2.75), (xi, yh, 2.75), (xi, yh, zh + rh)], r=0.17, mat=DARK, flanges=False, sides=24)
    n.box((0.6, 0.04, 0.6), loc=(xi, -0.02, 2.75), mat=DARK, bev=0.008)                       # wall plate
    n.bolts([face_frame(V((xi + dx, -0.04, 2.75 + dz)), (0, -1, 0)) for dx in (-0.23, 0.23) for dz in (-0.23, 0.23)], size=0.018)
    gate_valve(n, (xi, yh, 1.95), (0, 0, 1), 0.17, up=(0, -1, 0), wheel_r=0.3)
    flange_pair(n, (xi, yh, 2.35), (0, 0, 1), 0.17, bolts=8)
    flange_pair(n, (xi, -0.35, 2.75), (0, 1, 0), 0.17, bolts=8)
    pipe_band(n, (xi, yh, 1.5), (0, 0, 1), 0.17)
    gauge(n, V((xi + 0.28, yh - 0.05, 2.5)), (0, -1, 0), r=0.09)
    n.cyl(0.015, 0.22, M=T(xi + 0.17, yh - 0.02, 2.5) @ R(90, 'Y'), mat=BARE, segs=8)
    # risers into the wall
    for k, (x, ztop) in enumerate(((-0.65, 2.1), (0.3, 2.45), (1.15, 2.8))):
        pipe_run(n, [(x, yh, zh + rh), (x, yh, ztop), (x, 0.0, ztop)], r=0.1, mat=DARK, flanges=False, sides=16)
        gate_valve(n, (x, yh, 1.62 + 0.05 * k), (0, 0, 1), 0.1, up=(0, -1, 0), wheel_r=0.17)
        flange_pair(n, (x, -0.3, ztop), (0, 1, 0), 0.1, bolts=6)
        n.box((0.34, 0.04, 0.34), loc=(x, -0.02, ztop), mat=DARK, bev=0.006)
        pipe_band(n, (x, yh, ztop - 0.35), (0, 0, 1), 0.1, w=0.07)
        n.cyl(0.13, 0.05, M=T(x, yh, zh + rh + 0.02), mat=DARK, segs=16, chamfer=0.006)   # weldolet
        # wall bracket for the riser
        n.box((0.06, 0.6, 0.06), loc=(x, yh / 2 - 0.05, ztop - 0.45), mat=DARK, bev=0.0, sl=None)
        n.sweep([V((x - 0.11, yh, ztop - 0.42)), V((x - 0.11, yh - 0.11, ztop - 0.42)), V((x + 0.11, yh - 0.11, ztop - 0.42)), V((x + 0.11, yh, ztop - 0.42))],
                circle_profile(0.01, 6), mat=BARE, caps=True)
    gauge(n, V((0.85, yh - rh - 0.12, zh + 0.08)), (0, -1, 0), r=0.1, stem=0.1)
    # safety valves + vent stacks (emitters 0, 1)
    for k, x in enumerate((-1.15, 0.75)):
        z0 = zh + rh
        n.cyl(0.1, 0.05, M=T(x, yh, z0 + 0.025), mat=DARK, segs=16, chamfer=0.006)
        n.cyl(0.08, 0.32, M=T(x, yh, z0 + 0.21), mat=RED, segs=16, chamfer=0.01)
        n.cyl(0.05, 0.22, M=T(x, yh, z0 + 0.48), mat=RED, segs=12)
        n.box((0.3, 0.03, 0.025), loc=(x + 0.12, yh, z0 + 0.56), rot=(0, -12, 0), mat=BARE, bev=0.0, sl=None)   # test lever
        top = 3.1 + 0.2 * k
        pipe_run(n, [(x, yh + 0.1, z0 + 0.22), (x, yh + 0.38, z0 + 0.22), (x, yh + 0.38, top)], r=0.065, mat=DARK, flanges=False, sides=12)
        n.lathe([(0.065, -0.02), (0.065, 0.0), (0.1, 0.16), (0.09, 0.17), (0.055, 0.02)], M=T(x, yh + 0.38, top), mat=BARE, segs=16, sl=None)
        emitter(n, f'steam_emitter_{k}', (x, yh + 0.38, top + 0.17), (0, 0, 1))
        for zc in (2.0, 2.7):
            if zc < top - 0.1:
                n.box((0.06, abs(yh + 0.38) + 0.05, 0.05), loc=(x, (yh + 0.38) / 2 - 0.02, zc), mat=DARK, bev=0.0, sl=None)
    # drain: small pipe down from the header bottom with a valve and an open spout (emitter 2)
    xd = 0.0
    pipe_run(n, [(xd, yh, zh - rh), (xd, yh, 0.45), (xd, yh - 0.2, 0.3)], r=0.035, mat=DARK, flanges=False, sides=10)
    gate_valve(n, (xd, yh, 0.62), (0, 0, 1), 0.035, up=(0, -1, 0), wheel_r=0.08)
    emitter(n, 'steam_emitter_2', (xd, yh - 0.23, 0.28), (0, -0.6, -0.8))
    # leaking flange on the inlet (emitter 3, forward)
    emitter(n, 'steam_emitter_3', (xi, -0.35, 2.75 - 0.3), (0, -1, 0.15))
    # tag plate
    label(n, 'S4', face_frame(V((1.6, yh - 0.12, 0.45)), (0, -1, 0)), h=0.1, plate_mat=PAINT)


# ======================================================================================= TRAM CAR
def tram_cab_end(n, sx):
    """Driving end (sx = +1 / -1). Nose prism extruded across the width with windscreen, lights, coupler."""
    X0 = 5.55
    prof = [(X0, 1.0), (X0 + 0.42, 1.0), (X0 + 0.48, 1.12), (X0 + 0.48, 1.95), (X0 + 0.33, 3.2), (X0 + 0.15, 3.55), (X0, 3.62)]
    pts = [(x * 1.0, z) for (x, z) in prof]
    if sx < 0: pts = [(-x, z) for (x, z) in pts][::-1]
    n.plate(pts, 2.96, M=PXZ(1.48), mat=PAINT, bev=0.03, dens=0.6)
    # windscreen on the sloped face
    a = V((sx * (X0 + 0.48), 0, 1.95)); b = V((sx * (X0 + 0.33), 0, 3.2))
    d = b - a
    nrm = V((d.z * sx, 0, -d.x * sx)).normalized()          # outward, slightly up
    mid = (a + b) / 2
    for y in (-0.68, 0.68):
        n.box((1.2, d.length * 0.82, 0.02), M=frame(mid + V((0, y, 0)) + nrm * 0.01, nrm, V((0, 1, 0))), mat=GLASS, bev=0.0, sl=None)
        n.box((1.26, d.length * 0.86, 0.012), M=frame(mid + V((0, y, 0)) + nrm * 0.004, nrm, V((0, 1, 0))), mat=RUB, bev=0.0, sl=None)
    n.box((0.1, d.length * 0.9, 0.04), M=frame(mid + nrm * 0.02, nrm, V((0, 1, 0))), mat=PAINT, bev=0.0, sl=None)   # centre post
    # wiper arms
    for y in (-0.68, 0.68):
        n.box((0.03, 0.7, 0.012), M=frame(mid + V((0, y + 0.1, 0)) + nrm * 0.03, nrm, V((0, 1, 0))) @ R(70, 'Z'), mat=DARK, bev=0.0, sl=None)
    # destination display (amber 7-seg) above the windscreen
    Fd = face_frame(V((sx * (X0 + 0.33), 0, 3.33)), V((sx * 0.9, 0, 0.45)))
    n.box((1.1, 0.22, 0.03), M=Fd, mat=DARK, bev=0.0, sl=None)
    label(n, '07', Fd @ T(0, 0, 0.015), h=0.14, mat=AMBER)
    # lower front: headlights, tail lights, hazard anticlimber, coupler, steps, handrails
    xf = sx * (X0 + 0.48)
    for y in (-1.05, 1.05):
        n.cyl(0.14, 0.06, M=T(xf + sx * 0.03, y, 1.62) @ axis_matrix((sx, 0, 0)), mat=DARK, segs=20, chamfer=0.01)
        n.cyl(0.11, 0.02, M=T(xf + sx * 0.06, y, 1.62) @ axis_matrix((sx, 0, 0)), mat=WHITE, segs=20)
        n.cyl(0.06, 0.04, M=T(xf + sx * 0.03, y * 0.78, 1.62) @ axis_matrix((sx, 0, 0)), mat=REDL, segs=14)
    n.box((0.08, 2.96, 0.32), loc=(xf + sx * 0.04, 0, 1.2), mat=HAZ, bev=0.012)
    for k in range(4):
        n.box((0.04, 2.6, 0.03), loc=(xf + sx * 0.1, 0, 1.08 + k * 0.08), mat=DARK, bev=0.0, sl=None)
    n.box((0.5, 0.36, 0.3), loc=(xf + sx * 0.3, 0, 0.88), mat=DARK, bev=0.02)
    n.cyl(0.11, 0.3, M=T(xf + sx * 0.62, 0, 0.88) @ axis_matrix((sx, 0, 0)), mat=BARE, segs=14)
    n.box((0.16, 0.3, 0.26), loc=(xf + sx * 0.8, 0, 0.88), mat=DARK, bev=0.02)
    for y in (-1.25, 1.25):
        n.box((0.3, 0.4, 0.03), loc=(xf - sx * 0.1, y, 0.62), mat=DIAMOND, bev=0.0, sl=None)
        handle_v = [V((xf + sx * 0.02, y, 1.35)), V((xf + sx * 0.08, y, 1.4)), V((xf + sx * 0.08, y, 2.1)), V((xf + sx * 0.02, y, 2.15))]
        n.sweep(handle_v, circle_profile(0.016, 8), mat=BARE, caps=True)


@machine('floor', ao=0.9)
def tram_car(n):
    """12 m industrial transit car. Origin = rail-top centre (floor inside the car at 1.3 m); length along X;
    platform side = three +Z.  tram_door_l / tram_door_r: double sliding door on the +Z side, origin = leaf
    centre when closed; open = position.x -0.9 (l) / +0.9 (r)."""
    W, Lb = 3.0, 11.1
    # ---- bogies
    for bx in (-3.9, 3.9):
        for ax in (-0.9, 0.9):
            x = bx + ax
            for sy in (-1, 1):
                prof = [(0, -0.06), (0.37, -0.06), (0.42, -0.04), (0.42, 0.03), (0.46, 0.05), (0.46, 0.07), (0.3, 0.07), (0.3, 0.1), (0, 0.1)]
                n.lathe(prof, M=T(x, sy * 0.72, 0.42) @ axis_matrix((0, -sy, 0)), mat=DARK, segs=24, sl=None)
                n.box((0.3, 0.24, 0.26), loc=(x, sy * 1.0, 0.42), mat=DARK, bev=0.015)
                coil = [V((x + 0.11 * math.cos(t * TAU * 5), sy * 1.0 + 0.11 * math.sin(t * TAU * 5), 0.57 + 0.3 * t)) for t in [k / 100 for k in range(101)]]
                n.sweep(coil, circle_profile(0.022, 6), mat=BARE, caps=True)
            n.cyl(0.08, 2.1, M=T(x, 0, 0.42) @ R(90, 'X'), mat=BARE, segs=12)
        for sy in (-1, 1):
            side = [(-1.45, 0.62), (1.45, 0.62), (1.45, 0.92), (0.6, 0.92), (0.45, 0.78), (-0.45, 0.78), (-0.6, 0.92), (-1.45, 0.92)]
            n.plate([(bx + x, z) for (x, z) in side], 0.14, M=PXZ(sy * 1.0 + 0.07), mat=PAINT, bev=0.015)
        n.box((0.5, 2.1, 0.22), loc=(bx, 0, 0.82), mat=PAINT, bev=0.02)
        n.box((1.7, 0.3, 0.18), loc=(bx, 0, 0.98), mat=DARK, bev=0.015)
        for sy in (-1, 1):
            n.cyl(0.11, 0.3, M=T(bx, sy * 0.6, 0.62) @ R(90, 'Y'), mat=DARK, segs=14, chamfer=0.01)   # brake cylinders
    # ---- underframe + equipment
    for sy in (-1, 1):
        n.box((Lb, 0.18, 0.28), loc=(0, sy * 1.38, 1.14), mat=DARK, bev=0.015)
    n.box((Lb, 2.6, 0.1), loc=(0, 0, 1.2), mat=DARK, bev=0.01)
    for (x, y, w) in ((-1.6, 0.75, 1.3), (0.2, -0.7, 1.6), (1.9, 0.7, 1.1)):
        n.box((w, 0.9, 0.5), loc=(x, y, 0.86), mat=PAINT, bev=0.02)
        louvre_panel(n, face_frame(V((x, y + (0.45 if y > 0 else -0.45) + 0.0, 0.86)), (0, 1 if y > 0 else -1, 0)), w * 0.6, 0.3, slats=4, mat=DARK, depth=0.02)
    for y in (-0.15, 0.25):
        n.cyl(0.18, 2.2, M=T(-0.6 if y > 0 else 1.6, y, 0.84) @ R(90, 'Y'), mat=PAINT, segs=20, chamfer=0.03)   # air tanks
    hose_bundle(n, [(-3.3, 0.3, 1.05), (-1.0, 0.1, 1.06), (1.0, -0.1, 1.06), (3.3, -0.3, 1.05)], count=3, r=0.025, up=(0, 0, 1), clamps=True)
    # ---- body sides (window band + door opening on -Y), skirts, livery
    zb, zt = 1.05, 3.55
    win = []
    xs = [-4.75, -3.55, -2.35, 2.35, 3.55, 4.75]
    for x in xs:
        win.append(rounded_rect(1.05, 0.82, 0.1, 3, x, 2.45))
    for sy in (-1, 1):
        holes = list(win)
        if sy < 0:
            holes.append(rounded_rect(1.86, 2.1, 0.06, 2, 0.0, 2.33))
        else:
            holes += [rounded_rect(1.05, 0.82, 0.1, 3, x, 2.45) for x in (-0.55, 0.55)]
        outline = [(-Lb / 2, zb), (Lb / 2, zb), (Lb / 2, zt), (-Lb / 2, zt)]
        y0 = sy * W / 2 + (0.0 if sy > 0 else 0.06)
        n.plate(outline, 0.06, M=PXZ(y0), mat=PAINT, bev=0.012, holes=holes, dens=0.6)
        ys = sy * (W / 2 + 0.004)
        for x in xs + ([-0.55, 0.55] if sy > 0 else []):
            n.box((1.03, 0.012, 0.8), loc=(x, ys - sy * 0.03, 2.45), mat=GLASS, bev=0.0, sl=None)
            n.add(md_plate(rounded_rect(1.13, 0.92, 0.12, 3), 0.025, None, holes=[rounded_rect(1.03, 0.8, 0.08, 3)]).xf(
                frame(V((x, ys, 2.45)), V((0, sy, 0)), V((1, 0, 0)))), RUB, bev=0.0)
        # livery: red band under the windows, hazard ends, corrugated skirt
        for (x0, x1) in ((-Lb / 2, -0.98), (0.98, Lb / 2)) if sy < 0 else ((-Lb / 2, Lb / 2),):
            n.box((x1 - x0, 0.015, 0.14), loc=((x0 + x1) / 2, sy * (W / 2 + 0.008), 1.88), mat=RED, bev=0.0, sl=None)
            for k in range(4):
                n.box((x1 - x0 - 0.1, 0.02, 0.035), loc=((x0 + x1) / 2, sy * (W / 2 + 0.01), 1.18 + k * 0.13), mat=PAINT, bev=0.0, sl=None)
        for x in (-Lb / 2 + 0.25, Lb / 2 - 0.25):
            n.box((0.5, 0.016, 2.5), loc=(x, sy * (W / 2 + 0.008), 2.3), mat=HAZ, bev=0.0, sl=None)
        label(n, 'T12', face_frame(V((-3.6 if sy < 0 else 3.6, sy * (W / 2 + 0.01), 3.2)), (0, sy, 0)), h=0.2, mat=DARK)
        # roof gutter
        n.box((Lb, 0.06, 0.05), loc=(0, sy * (W / 2 + 0.02), zt - 0.02), mat=DARK, bev=0.0, sl=None)
    # door portal on the platform side: track, hangers, threshold
    n.box((2.1, 0.08, 0.12), loc=(0, -(W / 2 + 0.06), 3.45), mat=DARK, bev=0.01)
    n.box((2.0, 0.3, 0.04), loc=(0, -(W / 2 - 0.1), 1.3), mat=BARE, bev=0.0, sl=None)
    n.box((1.9, 0.02, 0.06), loc=(0, -(W / 2 + 0.01), 3.33), mat=HAZ, bev=0.0, sl=None)
    n.cyl(0.05, 0.06, M=frame(V((0.0, -(W / 2 + 0.1), 3.62)), (0, -1, 0)), mat=AMBER, segs=12)          # door warning lamp
    # ---- roof (cambered prism) + equipment + pantograph
    roof = [(-W / 2 - 0.02, zt - 0.08), (W / 2 + 0.02, zt - 0.08), (W / 2 + 0.02, zt), (W / 2 - 0.3, zt + 0.2), (0.0, zt + 0.3), (-W / 2 + 0.3, zt + 0.2), (-W / 2 - 0.02, zt)]
    n.plate([(y, z) for (y, z) in roof], Lb, M=PYZ(-Lb / 2), mat=PAINT, bev=0.02, dens=0.8)
    for (x, w) in ((-3.0, 2.2), (0.0, 1.6)):
        n.box((w, 1.6, 0.4), loc=(x, 0, zt + 0.45), mat=PAINT, bev=0.03)
        for k in range(2):
            c = V((x - w / 4 + k * w / 2, 0, zt + 0.66))
            n.cyl(0.32, 0.04, M=T(c), mat=DARK, segs=24)
            for j in range(6):
                n.box((0.6, 0.03, 0.02), M=T(c + V((0, 0, 0.03))) @ R(30 * j, 'Z'), mat=DARK, bev=0.0, sl=None)
    px = 3.0
    n.box((1.6, 1.2, 0.12), loc=(px, 0, zt + 0.36), mat=DARK, bev=0.015)
    for dx in (-0.6, 0.6):
        for dy in (-0.45, 0.45):
            n.lathe([(0.06, 0.0), (0.06, 0.02)] + [(0.09 if j % 2 == 0 else 0.06, 0.03 + j * 0.03) for j in range(6)] + [(0.0, 0.2)],
                    M=T(px + dx, dy, zt + 0.22), mat=PLAS, segs=12, sl=None)
    pz = zt + 0.45
    for dy in (-0.4, 0.4):
        n.sweep([V((px - 0.5, dy, pz)), V((px + 0.6, dy * 0.6, pz + 0.55))], circle_profile(0.03, 8), mat=BARE, caps=True)
        n.sweep([V((px + 0.6, dy * 0.6, pz + 0.55)), V((px - 0.1, dy * 0.25, pz + 1.05))], circle_profile(0.025, 8), mat=BARE, caps=True)
    n.cyl(0.05, 0.9, M=T(px - 0.5, 0, pz) @ R(90, 'X'), mat=DARK, segs=12)
    n.cyl(0.035, 0.5, M=T(px + 0.6, 0, pz + 0.55) @ R(90, 'X'), mat=DARK, segs=10)
    head = [V((px - 0.1, -1.0, pz + 0.98)), V((px - 0.1, -0.85, pz + 1.08)), V((px - 0.1, 0.85, pz + 1.08)), V((px - 0.1, 1.0, pz + 0.98))]
    n.sweep(pipe_corners(head, 0.12), circle_profile(0.025, 8), mat=BARE, caps=True)
    n.box((0.08, 1.5, 0.05), loc=(px - 0.1, 0, pz + 1.11), mat=DARK, bev=0.0, sl=None)
    n.cyl(0.06, 0.25, M=T(px - 0.5, -0.5, pz + 0.15) @ R(90, 'Y'), mat=DARK, segs=12)        # lift cylinder
    # ---- ends
    for sx in (-1, 1):
        tram_cab_end(n, sx)
    # ---- interior: floor, benches, poles, grab rails, lights, partitions
    n.box((Lb - 0.1, W - 0.14, 0.05), loc=(0, 0, 1.275), mat=DIAMOND, bev=0.0, sl=None)
    for sy in (-1, 1):
        for (x0, x1) in ((-4.9, -1.25), (1.25, 4.9)):
            xc, L_ = (x0 + x1) / 2, x1 - x0
            n.box((L_, 0.5, 0.07), loc=(xc, sy * 1.15, 1.76), mat=PLAS, bev=0.012)
            n.box((L_, 0.07, 0.55), loc=(xc, sy * 1.4, 2.1), mat=PLAS, bev=0.012)
            n.box((L_, 0.04, 0.42), loc=(xc, sy * 1.36, 1.5), mat=DARK, bev=0.0, sl=None)
        for x in (-3.0, -1.1, 1.1, 3.0):
            n.cyl(0.02, zt - 1.3, M=T(x, sy * 0.55, (zt + 1.3) / 2 - 0.05), mat=CHROME, segs=10)
        n.cyl(0.018, Lb - 1.0, M=T(0, sy * 0.72, zt - 0.32) @ R(90, 'Y'), mat=CHROME, segs=10)
        n.box((Lb - 1.4, 0.16, 0.03), loc=(0, sy * 0.45, zt - 0.1), mat=WHITE, bev=0.0, sl=None)
    for sx in (-1, 1):
        n.box((0.05, W - 0.14, 2.2), loc=(sx * 5.3, 0, 2.4), mat=PAINT, bev=0.0, sl=None)
        n.box((0.02, 0.7, 0.6), loc=(sx * 5.27, 0.6, 2.6), mat=GLASS, bev=0.0, sl=None)
    # ---- doors (platform side, -Y)
    for tag, xs_, sgn in (('l', -0.465, -1), ('r', 0.465, 1)):
        d = Node(f'tram_door_{tag}', n, (xs_, -(W / 2 + 0.035), 2.33),
                 extras={'slide_axis': 'x', 'open_offset_m': round(sgn * 0.9, 3), 'note': 'sliding leaf; open = position.x += open_offset_m'})
        leaf = rounded_rect(0.92, 2.06, 0.04, 2)
        d.plate(leaf, 0.05, M=PXZ(0.025), mat=PAINT, bev=0.01, holes=[rounded_rect(0.62, 0.75, 0.06, 3, 0.0, 0.42)])
        d.box((0.62, 0.012, 0.75), loc=(0, 0, 0.42), mat=GLASS, bev=0.0, sl=None)
        d.box((0.04, 0.07, 2.0), loc=(-sgn * 0.47, 0, 0), mat=RUB, bev=0.01)
        d.box((0.92, 0.055, 0.12), loc=(0, 0, -0.97), mat=HAZ, bev=0.008)
        d.box((0.03, 0.05, 0.3), loc=(-sgn * 0.36, -0.045, 0.0), mat=BARE, bev=0.006)
        d.box((0.08, 0.06, 0.06), loc=(0, 0.02, 1.05), mat=DARK, bev=0.0, sl=None)
# ======================================================================================= HYDRAULIC PRESS
def hex_nut(n, c, r, h, mat=DARK, up=(0, 0, 1)):
    """Big hex nut (across corners 2r) standing on c along `up`."""
    n.add(md_lathe([(r * 0.55, 0.0), (r * 0.9, 0.0), (r, h * 0.14), (r, h * 0.86), (r * 0.9, h), (r * 0.55, h)], 6, phase=PI / 6,
                   closed=True), mat, M=frame(V(c), up))


def fab_block(n, c, size, mat=PAINT, ribs_x=0, ribs_y=0, rib=(0.07, 0.16), flange=0.08, bev=0.03, dens=None):
    """Fabricated box beam: core box + thick top/bottom flange plates + vertical stiffener ribs on the +-Y faces
    (ribs_x of them, spread along X) and on the +-X faces (ribs_y along Y) -> deep recessed bays."""
    c = V(c); sx, sy, sz = size
    rt, rd = rib
    n.box((sx, sy, sz - 2 * flange), loc=c, mat=mat, bev=bev * 0.5, dens=dens)
    for s in (-1, 1):
        n.box((sx + 2 * rd, sy + 2 * rd, flange), loc=c + V((0, 0, s * (sz / 2 - flange / 2))), mat=mat, bev=bev, dens=dens)
    for k in range(ribs_x):
        x = -sx / 2 + sx * (k + 0.5) / ribs_x
        for s in (-1, 1):
            n.box((rt, rd, sz - 2 * flange), loc=c + V((x, s * (sy / 2 + rd / 2), 0)), mat=mat, bev=0.012, seg=1)
    for k in range(ribs_y):
        y = -sy / 2 + sy * (k + 0.5) / ribs_y
        for s in (-1, 1):
            n.box((rd, rt, sz - 2 * flange), loc=c + V((s * (sx / 2 + rd / 2), y, 0)), mat=mat, bev=0.012, seg=1)


@machine('floor', ao=1.6)
def hydraulic_press(n):
    """Four-column open-die forging press: frame 7.6 x 4.0 m, 13.1 m to the column caps, valve block at 14.3 m;
    power pack on +X (overall ~12 x 5 m).  Origin = floor centre, operator side (front) = -Y.
    hydraulic_press_ram (child): origin = upper die face centre, REST = OPEN at three (0, 5.6, 0); the engine moves
    position.y down 2.4 m to CLOSE (die faces meet at y = 3.2).  The main plunger and the two pull-back rods belong
    to the ram and stay engaged in their (static) cylinders over the whole 0..-2.4 m stroke."""
    CX, CY, RC = 2.6, 1.45, 0.42
    Z_BASE, Z_BOL, Z_DIE = 2.3, 2.7, 3.2           # base top, bolster top, lower die face
    Z_CR0, Z_CR1 = 9.8, 12.2                       # crown bottom / top
    REST = 5.6                                     # upper die face at rest (open); closes at Z_DIE
    PX, PB0, PB1 = 4.2, 8.3, 11.4                  # pull-back cylinders: x, barrel bottom / top
    # ---------------- foundation + base (sill)
    n.box((8.0, 5.2, 0.3), loc=(0, 0, 0.15), mat=DARK, bev=0.03, dens=1.0)
    n.bolts([frame(V((sx * 3.8, sy * k, 0.3)), (0, 0, 1)) for sx in (-1, 1) for sy in (-1, 1) for k in (0.6, 1.6)] +
            [frame(V((x, sy * 2.45, 0.3)), (0, 0, 1)) for sy in (-1, 1) for x in (-3.0, -1.5, 0, 1.5, 3.0)], size=0.05, length=0.08)
    fab_block(n, (0, 0, 0.3 + 1.0), (7.2, 3.6, 2.0), mat=PAINT, ribs_x=8, ribs_y=4, rib=(0.08, 0.2), flange=0.12, dens=0.8)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.cyl(0.78, 2.2, M=T(sx * CX, sy * CY, 0.3 + 1.1), mat=PAINT, bev=0.03, segs=40)
            n.cyl(0.85, 0.08, M=T(sx * CX, sy * CY, 2.54), mat=DARK, segs=40, chamfer=0.02)
    for s in (-1, 1):
        n.box((7.5, 0.04, 0.16), loc=(0, s * 2.03, Z_BASE - 0.1), mat=HAZ, bev=0.0, sl=None)
    # bolster with T-slots + lower die
    n.box((3.7, 3.0, 0.4), loc=(0, 0, Z_BASE + 0.2), mat=DARK, bev=0.02)
    for k in range(5):
        n.box((0.12, 3.02, 0.12), loc=(-1.4 + 0.7 * k, 0, Z_BOL - 0.05), mat=RUST, bev=0.0, sl=None)
    n.box((2.5, 1.9, 0.08), loc=(0, 0, Z_BOL + 0.04), mat=DARK, bev=0.01)
    n.box((2.4, 1.8, Z_DIE - Z_BOL - 0.08), loc=(0, 0, Z_BOL + 0.08 + (Z_DIE - Z_BOL - 0.08) / 2), mat=BARE, bev=0.03)
    for sx in (-1, 1):
        n.box((0.45, 1.9, 0.18), loc=(sx * 1.48, 0, Z_BOL + 0.09), mat=DARK, bev=0.015)          # die clamps
        n.bolts([frame(V((sx * 1.48, y, Z_BOL + 0.18)), (0, 0, 1)) for y in (-0.6, 0.0, 0.6)], size=0.04, length=0.06)
    # ---------------- columns (tie rods) + nuts + hazard bands (outside the sleeve travel 3.5..8.1 m)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = V((sx * CX, sy * CY, 0))
            n.cyl(RC, Z_CR1 + 0.9 - 0.3, M=T(c + V((0, 0, 0.3 + (Z_CR1 + 0.9 - 0.3) / 2))), mat=BARE, segs=32)
            hex_nut(n, c + V((0, 0, Z_CR1)), 0.78, 0.55)
            n.cyl(0.24, 0.08, M=T(c + V((0, 0, Z_CR1 + 0.92))), mat=DARK, segs=16, chamfer=0.02)
            hex_nut(n, c + V((0, 0, 2.58)), 0.72, 0.4)
            for (z0, z1) in ((3.0, 3.4), (8.4, 9.6)):
                n.add(md_tube(RC + 0.05, RC, z1 - z0, segs=32), HAZ, M=T(c + V((0, 0, (z0 + z1) / 2))))
                for z in (z0, z1):
                    n.add(md_tube(RC + 0.07, RC, 0.05, segs=32), DARK, M=T(c + V((0, 0, z))))
    # ---------------- crown (upper beam)
    fab_block(n, (0, 0, (Z_CR0 + Z_CR1) / 2), (7.2, 3.6, Z_CR1 - Z_CR0), mat=PAINT, ribs_x=8, ribs_y=4, rib=(0.08, 0.2), flange=0.12, dens=0.8)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.cyl(0.8, Z_CR1 - Z_CR0, M=T(sx * CX, sy * CY, (Z_CR0 + Z_CR1) / 2), mat=PAINT, bev=0.03, segs=40)
    for s in (-1, 1):
        n.box((7.5, 0.04, 0.16), loc=(0, s * 2.03, Z_CR0 + 0.1), mat=HAZ, bev=0.0, sl=None)
    label(n, '2400', face_frame(V((0, -2.03, (Z_CR0 + Z_CR1) / 2 + 0.15)), (0, -1, 0)), h=0.7, mat=HAZ, plate_mat=DARK, pad=0.12)
    for x in (-1.6, 1.6):           # work lights under the crown, aimed at the dies
        n.box((0.9, 0.5, 0.12), loc=(x, -0.9, Z_CR0 - 0.06), mat=DARK, bev=0.01)
        n.box((0.8, 0.4, 0.02), loc=(x, -0.9, Z_CR0 - 0.13), mat=WHITE, bev=0.0, sl=None)
    # ---------------- main cylinder: gland under the crown, barrel + bolted head + valve manifold on top
    n.cyl(1.0, 0.4, M=T(0, 0, Z_CR0 - 0.2), mat=DARK, segs=48, chamfer=0.03)
    n.add(md_tube(0.98, 0.76, 0.1, segs=48), BARE, M=T(0, 0, Z_CR0 - 0.45))
    n.bolts([frame(V((0.9 * math.cos(a), 0.9 * math.sin(a), Z_CR0 - 0.4)), (0, 0, -1)) for a in [TAU * k / 16 for k in range(16)]], size=0.035)
    n.cyl(1.1, 0.9, M=T(0, 0, Z_CR1 + 0.45), mat=DARK, segs=48)
    for z in (Z_CR1 + 0.2, Z_CR1 + 0.6):
        n.add(md_tube(1.16, 1.08, 0.08, segs=48), PAINT, M=T(0, 0, z))
    n.cyl(1.38, 0.3, M=T(0, 0, Z_CR1 + 1.05), mat=DARK, segs=48, chamfer=0.03)
    n.bolts([frame(V((1.25 * math.cos(a), 1.25 * math.sin(a), Z_CR1 + 1.2)), (0, 0, 1)) for a in [TAU * (k + 0.5) / 24 for k in range(24)]],
            size=0.05, length=0.1)
    n.cyl(0.7, 0.35, M=T(0, 0, Z_CR1 + 1.375), mat=PAINT, segs=32, chamfer=0.02)
    n.box((1.0, 0.8, 0.45), loc=(0.55, 0.35, Z_CR1 + 1.6), mat=DARK, bev=0.03)                          # valve manifold
    for k, x in enumerate((0.25, 0.55, 0.85)):
        n.cyl(0.08, 0.25, M=T(x, 0.1, Z_CR1 + 1.9), mat=BARE, segs=12)
        n.box((0.16, 0.2, 0.14), loc=(x, 0.1, Z_CR1 + 2.08), mat=[RED, DARK, RED][k], bev=0.01)
    gauge(n, V((0.55, -0.05, Z_CR1 + 1.62)), (0, -1, 0), r=0.1)
    # ---------------- pull-back cylinders (static barrels clamped to the crown sides)
    for sx in (-1, 1):
        x = sx * PX
        n.cyl(0.3, PB1 - PB0, M=T(x, 0, (PB0 + PB1) / 2), mat=DARK, segs=24)
        n.cyl(0.36, 0.2, M=T(x, 0, PB1 + 0.1), mat=PAINT, segs=24, chamfer=0.02)
        n.cyl(0.34, 0.18, M=T(x, 0, PB0 + 0.05), mat=PAINT, segs=24, chamfer=0.02)
        n.add(md_tube(0.2, 0.13, 0.06, segs=20), BARE, M=T(x, 0, PB0 - 0.07))
        for z in (Z_CR0 + 0.3, PB1 - 0.3):
            n.add(md_tube(0.42, 0.3, 0.3, segs=24), PAINT, M=T(x, 0, z))
            n.box((0.45, 0.5, 0.3), loc=(sx * 3.83, 0, z), mat=PAINT, bev=0.02)
        hose(n, [(sx * 3.7, -0.7, Z_CR1 - 0.15), (sx * 4.0, -0.6, Z_CR1 + 0.1), (x, -0.3, PB1 + 0.35), (x, 0, PB1 + 0.2)], r=0.05)
        hose(n, [(sx * 3.7, 0.7, Z_CR0 + 0.7), (sx * 4.05, 0.5, Z_CR0 + 0.2), (x + sx * 0.25, 0.25, PB0 + 0.6), (x + sx * 0.3, 0, PB0 + 0.35)], r=0.045)
    # ---------------- crown-top railing, caged ladder at the back-left, beacons
    railing(n, [(-3.55, -2.0, Z_CR1), (3.55, -2.0, Z_CR1), (3.55, 2.0, Z_CR1), (-3.55, 2.0, Z_CR1)], closed=True, post_dx=1.8)
    ladder(n, V((-3.0, 2.35, 0.3)), Z_CR1 + 1.0 - 0.3, facing=(0, 1, 0), width=0.55, cage=True, mat=PAINT)
    for z in (1.2, 11.0):
        n.box((0.08, 0.4, 0.08), loc=(-2.75, 2.15, z), mat=DARK, bev=0.0, sl=None)
    for z in (3.0, 9.1):            # struts to the column, clear of the ram sleeve travel
        n.box((0.08, 0.5, 0.08), loc=(-2.75, 2.1, z), mat=DARK, bev=0.0, sl=None)
    beacon(n, V((3.3, -1.75, Z_CR1)))
    beacon(n, V((-3.3, -1.75, Z_CR1)), lens_mat=REDL)
    # ---------------- power pack (+X) and pressure lines up the +X side
    px = 6.3
    n.box((3.4, 3.4, 0.25), loc=(px, 0.2, 0.125), mat=DARK, bev=0.02)
    fab_block(n, (px - 0.3, 0.2, 0.25 + 0.7), (2.4, 3.0, 1.4), mat=PAINT, ribs_x=3, ribs_y=3, rib=(0.05, 0.08), flange=0.06)
    for y in (-0.7, 0.7):        # motor-pump sets
        n.box((0.5, 0.5, 0.3), loc=(px - 0.6, y + 0.2, 1.75), mat=DARK, bev=0.02)
        n.cyl(0.36, 1.1, M=T(px - 0.6, y + 0.2, 2.05) @ R(90, 'Y'), mat=PAINT, segs=28, bev=0.02)
        for k in range(7):
            n.hardware(md_tube(0.4, 0.35, 0.02, segs=28), DARK, T(px - 1.0 + k * 0.13, y + 0.2, 2.05) @ R(90, 'Y'))
        n.cyl(0.26, 0.5, M=T(px + 0.25, y + 0.2, 2.05) @ R(90, 'Y'), mat=DARK, segs=20)
        n.box((0.25, 0.25, 0.2), loc=(px + 0.25, y + 0.2, 2.4), mat=DARK, bev=0.015)
    for k in range(4):           # accumulator bottles + rack
        c = V((px + 1.35, -1.0 + 0.72 * k, 0.25))
        n.lathe([(0, 0), (0.24, 0.0), (0.27, 0.15), (0.27, 1.9), (0.2, 2.1), (0.09, 2.2), (0.09, 2.3), (0, 2.3)], M=T(c), mat=RED, segs=20)
        n.cyl(0.1, 0.15, M=T(c + V((0, 0, 2.36))), mat=BARE, segs=10)
    for z in (0.9, 1.8):
        n.box((0.12, 3.1, 0.1), loc=(px + 1.66, 0.08, z), mat=DARK, bev=0.0, sl=None)
    n.box((1.0, 0.55, 2.1), loc=(px + 0.5, -1.9, 0.25 + 1.05), mat=PAINT, bev=0.02)                      # control cabinet
    door_panel(n, (px + 0.5, -2.175, 1.25), 0.85, 1.8, vents=1)
    for k in range(2):
        y0 = 1.0 + 0.3 * k
        pipe_run(n, [(px + 0.25, 0.2 + 0.7 * (1 - 2 * k), 2.5), (px + 0.25, 0.2 + 0.7 * (1 - 2 * k), 3.0 + 0.3 * k), (4.0, y0, 3.0 + 0.3 * k),
                     (4.0, y0, Z_CR1 + 1.6 + 0.0 * k), (1.05, 0.15 + 0.3 * k, Z_CR1 + 1.6)], r=0.1, mat=DARK, flanges=True, sides=12)
        for z in (1.2, Z_CR0 + 0.9, Z_CR1 - 0.4):
            n.box((0.22, 0.25, 0.18), loc=(3.9, y0, z), mat=DARK, bev=0.0, sl=None)
    hose_bundle(n, [(px - 1.5, 1.6, 0.5), (4.6, 2.6, 0.5), (3.6, 2.6, 0.6), (3.4, 2.3, Z_BASE + 0.3)], count=3, r=0.04)
    label(n, 'P1', face_frame(V((px - 0.7, -1.39, 0.95)), (0, -1, 0)), h=0.35, mat=HAZ)

    # ---------------- moving ram (crosshead) ----------------
    ram = Node('hydraulic_press_ram', n, (0, 0, REST), extras={'joint': 'position.y', 'min_m': -2.4, 'max_m': 0.0,
               'note': 'rest = open; position.y -2.4 = closed (upper die meets lower die)'})
    ram.box((2.4, 1.8, 0.42), loc=(0, 0, 0.21), mat=BARE, bev=0.03)                         # upper die
    ram.box((2.5, 1.9, 0.08), loc=(0, 0, 0.46), mat=DARK, bev=0.01)
    for sx in (-1, 1):
        ram.box((0.4, 1.9, 0.2), loc=(sx * 1.45, 0, 0.42), mat=DARK, bev=0.015)
    fab_block(ram, (0, 0, 0.5 + 0.9), (4.6, 2.6, 1.8), mat=PAINT, ribs_x=6, ribs_y=3, rib=(0.07, 0.15), flange=0.1, dens=0.8)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = V((sx * CX, sy * CY, 0))
            ram.add(md_tube(0.7, RC + 0.03, 2.2, segs=40, chamfer=0.03), PAINT, M=T(c + V((0, 0, 1.4))))
            for z in (0.3, 2.5):
                ram.add(md_tube(0.74, RC + 0.015, 0.1, segs=40), BARE, M=T(c + V((0, 0, z))))
            ram.cyl(0.03, 0.08, M=frame(c + V((sx * 0.73, 0, 1.4)), (sx, 0, 0)), mat=BARE, segs=6)     # grease nipples
    for s in (-1, 1):            # hazard fascia front/back
        ram.box((4.6, 0.05, 0.35), loc=(0, s * 1.48, 2.1), mat=HAZ, bev=0.0, sl=None)
    label(ram, 'P1', face_frame(V((0, -1.53, 1.2)), (0, -1, 0)), h=0.45, mat=HAZ, plate_mat=DARK, pad=0.08)
    ram.cyl(1.0, 0.2, M=T(0, 0, 2.4), mat=DARK, segs=48, chamfer=0.02)                       # plunger flange
    ram.bolts([frame(V((0.88 * math.cos(a), 0.88 * math.sin(a), 2.5)), (0, 0, 1)) for a in [TAU * k / 16 for k in range(16)]], size=0.035)
    LP = 4.85                                                                                # plunger: 2.3..7.15 local
    ram.cyl(0.75, LP, M=T(0, 0, 2.3 + LP / 2), mat=CHROME, segs=48)
    for sx in (-1, 1):           # pull-back rod brackets + rods (rods 2.2..5.55 local)
        x = sx * PX
        for y in (-0.22, 0.22):
            ram.plate(convex_hull_2d(circle_pts(0.22, 16, x, 2.1) + [(sx * 2.3, 1.4), (sx * 2.3, 2.3), (x - sx * 0.3, 1.55)]), 0.08,
                      M=PXZ(y + 0.04), mat=PAINT, bev=0.01)
        ram.cyl(0.11, 0.56, M=T(x, 0, 2.1) @ R(90, 'X'), mat=BARE, segs=16, chamfer=0.01)
        ram.cyl(0.2, 0.2, M=T(x, 0, 2.2), mat=DARK, segs=16)
        ram.cyl(0.13, 3.35, M=T(x, 0, 2.2 + 3.35 / 2), mat=CHROME, segs=20)


# ======================================================================================= GANTRY CRANE
@machine('hang', ao=1.4)
def gantry_crane(n):
    """40 m double-girder overhead travelling crane. Origin = TOP OF THE RUNWAY RAILS at mid-span; the bridge spans
    local X (three X) between runway rails at x = +-19 m (runway stubs, 12 m long along three Z, and wall knee
    brackets reach x = +-20 m); the trolley top is 4.6 m above the origin, the operator cab hangs 2.1 m below.
    gantry_trolley (position.x, +-17 m travel; origin = rope exit, 2.6 m above the rails),
    gantry_cables (child of the trolley, origin = trolley origin, 4 falls exactly 1 m long down -Y: engine sets
    scale.y = -gantry_hook_block.position.y), gantry_hook_block (child of the trolley, origin = rope entry at the top
    of the block, rest position.y = -5)."""
    SPAN, GY, GW, ZG0, ZG1 = 19.0, 1.5, 0.8, 0.5, 2.7
    # ---------------- runway stubs + wall knee brackets
    for sx in (-1, 1):
        x = sx * SPAN
        n.box((0.1, 12.0, 0.1), loc=(x, 0, -0.05), mat=BARE, bev=0.0, sl=None, dens=1.0)                  # crane rail
        n.box((0.6, 12.0, 0.05), loc=(x, 0, -0.125), mat=DARK, bev=0.01, dens=1.0)
        n.box((0.035, 12.0, 1.0), loc=(x, 0, -0.65), mat=DARK, bev=0.0, sl=None, dens=1.0)
        n.box((0.6, 12.0, 0.05), loc=(x, 0, -1.175), mat=DARK, bev=0.01, dens=1.0)
        for y in (-5.5, -3.0, -0.5, 2.0, 4.5):
            n.box((0.28, 0.03, 0.95), loc=(x, y, -0.65), mat=DARK, bev=0.0, sl=None)                      # web stiffeners
            Mk = Matrix(((sx, 0, 0, x), (0, 0, 1, y - 0.02), (0, 1, 0, -1.2), (0, 0, 0, 1)))
            n.plate([(0, 0), (1.0, 0), (1.0, -2.0)], 0.04, M=Mk, mat=DARK, bev=0.0, sl=None)                # knee brackets
        n.box((0.05, 12.0, 2.8), loc=(sx * 19.975, 0, -1.9), mat=DARK, bev=0.01, dens=1.0)                   # wall plate
        for y in (-5.9, 5.9):
            n.box((0.4, 0.3, 0.4), loc=(x, y, 0.2), mat=HAZ, bev=0.02)                                     # end stops
            n.cyl(0.14, 0.25, M=T(x, y - math.copysign(0.27, y), 0.25) @ R(90, 'X'), mat=RUB, segs=12, chamfer=0.02)
    # ---------------- end trucks (HAZ) with wheels, axle boxes, drives, buffers
    for sx in (-1, 1):
        x = sx * SPAN
        n.box((0.8, 7.2, 0.8), loc=(x, 0, 0.85), mat=HAZ, bev=0.03, dens=1.0)
        n.box((0.9, 7.4, 0.06), loc=(x, 0, 1.28), mat=DARK, bev=0.01)
        for y in (-2.8, 2.8):
            n.lathe([(0.0, -0.09), (0.36, -0.09), (0.36, -0.06), (0.42, -0.07), (0.42, -0.05), (0.38, -0.04), (0.38, 0.09), (0.0, 0.09)],
                    M=T(x, y, 0.38) @ R(90, 'Y'), mat=DARK, segs=28)
            for s in (-1, 1):
                n.box((0.12, 0.6, 0.5), loc=(x + s * 0.46, y, 0.45), mat=DARK, bev=0.02)
                n.bolts([frame(V((x + s * 0.52, y + dy, 0.45 + dz)), (s, 0, 0)) for dy in (-0.22, 0.22) for dz in (-0.18, 0.18)], size=0.025, washer=False)
        n.box((0.5, 0.7, 0.6), loc=(x - sx * 0.7, -2.8, 0.7), mat=DARK, bev=0.03)                          # drive
        n.cyl(0.24, 0.8, M=T(x - sx * 0.7, -2.05, 0.75) @ R(90, 'X'), mat=PAINT, segs=20, bev=0.015)
        for k in range(5):
            n.hardware(md_tube(0.27, 0.23, 0.02, segs=20), DARK, T(x - sx * 0.7, -2.3 + k * 0.12, 0.75) @ R(90, 'X'))
        for y in (-3.6, 3.6):
            n.cyl(0.16, 0.3, M=T(x, y + math.copysign(0.15, y), 0.85) @ R(90, 'X'), mat=RUB, segs=14, chamfer=0.02)
    # ---------------- box girders (tapered ends), flanges, stiffeners, splices, rails, signs, floodlights
    side = [(-SPAN + 0.4, 1.25), (-15.0, ZG0), (15.0, ZG0), (SPAN - 0.4, 1.25), (SPAN - 0.4, ZG1), (-SPAN + 0.4, ZG1)]
    for sy in (-1, 1):
        y = sy * GY
        n.plate(side, GW, M=PXZ(y + GW / 2), mat=PAINT, bev=0.02, dens=0.7)
        n.box((2 * SPAN - 0.6, GW + 0.2, 0.06), loc=(0, y, ZG1 + 0.03), mat=PAINT, bev=0.012, dens=0.7)        # top flange
        for (a, b) in ((side[0], side[1]), (side[1], side[2]), (side[2], side[3])):                             # bottom flange
            pa, pb = V((a[0], y, a[1] - 0.03)), V((b[0], y, b[1] - 0.03))
            d = pb - pa
            n.box((d.length, GW + 0.2, 0.06), M=frame((pa + pb) / 2, V((0, 1, 0)).cross(d).normalized(), d), mat=PAINT, bev=0.012, dens=0.7)
        for k in range(21):     # vertical stiffeners on both web faces (none behind the SWL sign)
            x = -18.0 + 1.8 * k
            if abs(x) < 1.0: continue
            zb = ZG0 if abs(x) <= 15.0 else ZG0 + (abs(x) - 15.0) / (SPAN - 0.4 - 15.0) * (1.25 - ZG0)
            for s in (-1, 1):
                n.box((0.05, 0.1, ZG1 - zb - 0.06), loc=(x, y + s * (GW / 2 + 0.05), (zb + ZG1) / 2), mat=PAINT, bev=0.0, sl=None)
        for x in (-9.5, 9.5):   # bolted field splices
            for s in (-1, 1):
                n.box((0.8, 0.03, ZG1 - ZG0 - 0.2), loc=(x, y + s * (GW / 2 + 0.015), (ZG0 + ZG1) / 2), mat=DARK, bev=0.0, sl=None)
                n.bolts([frame(V((x + dx, y + s * (GW / 2 + 0.03), z)), (0, s, 0)) for dx in (-0.3, -0.1, 0.1, 0.3)
                         for z in [ZG0 + 0.25 + 0.3 * k for k in range(6)]], size=0.022, washer=False)
        n.box((2 * SPAN - 1.6, 0.09, 0.1), loc=(0, y, ZG1 + 0.11), mat=BARE, bev=0.0, sl=None, dens=1.0)         # trolley rail
        for x in (-SPAN + 1.2, SPAN - 1.2):
            n.box((0.3, 0.3, 0.35), loc=(x, y, ZG1 + 0.235), mat=HAZ, bev=0.02)
        label(n, '120', face_frame(V((0, y + sy * (GW / 2 + 0.002), 1.7)), (0, sy, 0)), h=0.9, mat=HAZ, plate_mat=DARK, pad=0.15)
        for x in (-6.8, 1.2, 9.2):
            n.box((0.7, 0.5, 0.18), loc=(x, y, ZG0 - 0.12), mat=DARK, bev=0.02)
            n.box((0.6, 0.4, 0.02), loc=(x, y, ZG0 - 0.22), mat=WHITE, bev=0.0, sl=None)
    for x in (-SPAN + 0.6, SPAN - 0.6):          # end ties between the girders
        n.box((0.6, 2 * GY, 0.9), loc=(x, 0, 1.6), mat=PAINT, bev=0.03)
    # ---------------- walkway along the front girder + railing; festoon rail on the back
    wy0, wy1 = -GY - GW / 2 - 0.1, -GY - GW / 2 - 1.1
    grating_deck(n, [(-SPAN + 1.0, wy1), (SPAN - 1.0, wy1), (SPAN - 1.0, wy0), (-SPAN + 1.0, wy0)], ZG1 + 0.06)
    for k in range(13):
        x = -17.0 + 2.833 * k
        n.box((0.06, 1.0, 0.12), loc=(x, (wy0 + wy1) / 2, ZG1 - 0.06), mat=DARK, bev=0.0, sl=None)
        n.plate([(0, 0), (1.0, 0), (0, -0.8)], 0.04, M=PM(V((x - 0.02, wy0, ZG1 - 0.12)), (0, -1, 0), (0, 0, 1)), mat=DARK, bev=0.0, sl=None)
    railing(n, [(-SPAN + 1.0, wy1 + 0.03, ZG1 + 0.06), (SPAN - 1.0, wy1 + 0.03, ZG1 + 0.06)], post_dx=2.0)
    fy = GY + GW / 2 + 0.35
    n.box((2 * SPAN - 2.0, 0.08, 0.12), loc=(0, fy, ZG1 - 0.35), mat=DARK, bev=0.0, sl=None, dens=1.0)
    for k in range(10):
        n.box((0.05, 0.35, 0.05), loc=(-17.0 + 3.8 * k, fy - 0.18, ZG1 - 0.3), mat=DARK, bev=0.0, sl=None)
    for k in range(7):         # parked festoon loops near +X
        x0 = 12.0 + k * 0.75
        n.sweep(catenary(V((x0, fy, ZG1 - 0.42)), V((x0 + 0.7, fy, ZG1 - 0.42)), 0.9, 10), circle_profile(0.03, 6), mat=RUB, caps=True)
        n.box((0.12, 0.12, 0.1), loc=(x0, fy, ZG1 - 0.38), mat=PLAS, bev=0.0, sl=None)
    n.box((0.55, 0.9, 1.7), loc=(-SPAN + 1.3, (wy0 + wy1) / 2, ZG1 + 0.06 + 0.85), mat=PAINT, bev=0.02)        # walkway end panel
    louvre_panel(n, face_frame(V((-SPAN + 1.575, (wy0 + wy1) / 2, ZG1 + 1.2)), (1, 0, 0)), 0.6, 0.5, slats=5, mat=PAINT, depth=0.02)
    # ---------------- operator cab hanging under the front girder / walkway at -X
    cx, cy = -13.4, -2.2
    zt = ZG0 - 0.12
    n.box((2.4, 2.3, 0.12), loc=(cx, cy, zt), mat=DARK, bev=0.02)
    cz0, cz1 = zt - 2.45, zt - 0.06
    n.box((2.3, 0.08, cz1 - cz0), loc=(cx, cy + 1.03, (cz0 + cz1) / 2), mat=PAINT, bev=0.02)
    n.box((0.08, 2.1, cz1 - cz0), loc=(cx - 1.11, cy, (cz0 + cz1) / 2), mat=PAINT, bev=0.02)
    n.box((2.3, 2.14, 0.12), loc=(cx, cy, cz0 + 0.06), mat=PAINT, bev=0.02)
    n.box((2.3, 2.14, 0.1), loc=(cx, cy, cz1 - 0.05), mat=PAINT, bev=0.02)
    for (p, nrm) in (((cx, cy - 1.05), (0, -1, 0)), ((cx + 1.11, cy), (1, 0, 0))):      # glazed front + side, mullions
        Fp = face_frame(V((p[0], p[1], (cz0 + cz1) / 2 + 0.1)), nrm)
        n.box((2.1, 1.5, 0.03), M=Fp, mat=GLASS, bev=0.0, sl=None)
        for x in (-1.08, -0.35, 0.35, 1.08):
            n.box((0.08, 2.3, 0.08), M=Fp @ T(x, -0.1, 0.02), mat=PAINT, bev=0.01)
        n.box((2.2, 0.08, 0.08), M=Fp @ T(0, 0.78, 0.02), mat=PAINT, bev=0.01)
        n.box((2.2, 0.5, 0.09), M=Fp @ T(0, -0.98, 0.02), mat=PAINT, bev=0.01)
    n.box((0.9, 0.6, 0.8), loc=(cx - 0.4, cy + 0.4, cz0 + 0.52), mat=DARK, bev=0.03)                       # seat / console
    n.box((1.2, 0.4, 0.7), loc=(cx + 0.3, cy - 0.6, cz0 + 0.47), mat=DARK, bev=0.03)
    n.box((0.3, 0.3, 0.06), loc=(cx + 0.3, cy - 0.6, cz0 + 0.85), mat=SCREEN, bev=0.0, sl=None)
    ladder(n, V((cx - 1.45, cy - 0.3, cz1 - 0.8)), ZG1 + 0.06 - cz1 + 0.8, facing=(-1, 0, 0), width=0.45, mat=PAINT)
    door_frame = face_frame(V((cx - 1.155, cy - 0.3, cz0 + 1.1)), (-1, 0, 0))
    n.box((0.75, 1.9, 0.03), M=door_frame, mat=DARK, bev=0.0, sl=None)
    beacon(n, V((cx + 1.0, cy - 0.9, cz0)), up=(0, 0, -1), lens_mat=AMBER)

    # ---------------- trolley ----------------
    ZT = 2.6
    tr = Node('gantry_trolley', n, (0, 0, ZT), extras={'joint': 'position.x', 'min_m': -17.0, 'max_m': 17.0,
              'note': 'travels along the bridge; origin = rope exit (cables hang from here)'})
    zr = ZG1 + 0.16 - ZT                                       # trolley rail top in trolley space
    for sy in (-1, 1):
        y = sy * GY
        tr.box((3.4, 0.5, 0.55), loc=(0, y, zr + 0.55), mat=HAZ, bev=0.03)                                 # end carriages
        for x in (-1.2, 1.2):
            tr.lathe([(0.0, -0.07), (0.24, -0.07), (0.24, -0.05), (0.29, -0.055), (0.29, -0.035), (0.26, -0.03), (0.26, 0.07), (0.0, 0.07)],
                     M=T(x, y, zr + 0.26) @ R(90, 'X'), mat=DARK, segs=24)
            for s in (-1, 1):
                tr.box((0.45, 0.1, 0.35), loc=(x, y + s * 0.3, zr + 0.3), mat=DARK, bev=0.015)
        tr.box((0.5, 0.6, 0.45), loc=(-1.75, y, zr + 0.6), mat=DARK, bev=0.02)                              # travel drives
        tr.cyl(0.16, 0.5, M=T(-1.75, y - sy * 0.55, zr + 0.6) @ R(90, 'X'), mat=PAINT, segs=16, bev=0.01)
        for x in (1.85, -2.15):
            tr.cyl(0.13, 0.25, M=T(x, y, zr + 0.5) @ R(90, 'Y'), mat=RUB, segs=12, chamfer=0.02)             # buffers
    for x in (-1.6, 1.6):
        tr.box((0.4, 2 * GY + 0.5, 0.5), loc=(x, 0, zr + 0.6), mat=PAINT, bev=0.03)                         # cross beams
    deck = [(-1.75, -GY - 0.25), (1.75, -GY - 0.25), (1.75, GY + 0.25), (-1.75, GY + 0.25)]
    tr.plate(deck, 0.04, M=T(0, 0, zr + 0.85), holes=[rounded_rect(1.2, 1.4, 0.1, 3)], mat=DIAMOND, bev=0.0, sl=None)
    zd = zr + 1.45                                             # hoist drum (axis X) on pedestals, gearbox, brake, motor
    tr.cyl(0.5, 1.7, M=T(0, 0, zd) @ R(90, 'Y'), mat=DARK, segs=36)
    for k in range(15):
        tr.hardware(md_tube(0.515, 0.49, 0.03, segs=36), BARE, T(-0.75 + k * 0.107, 0, zd) @ R(90, 'Y'))
    for x in (-0.9, 0.9):
        tr.cyl(0.62, 0.08, M=T(x, 0, zd) @ R(90, 'Y'), mat=PAINT, segs=36, chamfer=0.01)
        tr.plate(convex_hull_2d(circle_pts(0.3, 16, 0, zd) + [(-0.5, zr + 0.87), (0.5, zr + 0.87)]), 0.12,
                 M=PYZ(x + (0.05 if x > 0 else -0.17)), mat=PAINT, bev=0.01)
    tr.box((0.8, 1.0, 1.1), loc=(1.45, 0.0, zr + 1.45), mat=DARK, bev=0.04)                                 # gearbox
    for k in range(4):
        tr.box((0.04, 1.04, 0.9), loc=(1.15 + k * 0.2, 0.0, zr + 1.4), mat=DARK, bev=0.0, sl=None)
    tr.cyl(0.35, 0.06, M=T(1.45, -0.62, zd) @ R(90, 'X'), mat=BARE, segs=28)                               # brake disc
    tr.box((0.2, 0.15, 0.3), loc=(1.45, -0.62, zd + 0.3), mat=RED, bev=0.01)
    tr.cyl(0.32, 0.9, M=T(1.45, -1.15, zd) @ R(90, 'X'), mat=PAINT, segs=24, bev=0.02)                     # hoist motor
    for k in range(6):
        tr.hardware(md_tube(0.355, 0.31, 0.025, segs=24), DARK, T(1.45, -0.85 - k * 0.11, zd) @ R(90, 'X'))
    tr.box((0.6, 0.5, 1.0), loc=(-1.3, 1.1, zr + 1.37), mat=PAINT, bev=0.02)                                # control panel
    for sy in (-1, 1):
        railing(tr, [(-1.75, sy * (GY + 0.22), zr + 0.89), (1.75, sy * (GY + 0.22), zr + 0.89)], h=1.0, post_dx=1.2)
    beacon(tr, V((-1.5, -1.0, zr + 0.89)))
    tr.box((0.9, 1.0, 0.2), loc=(0, 0, 0.1), mat=DARK, bev=0.02)                                            # rope guide
    for x in (-0.4, 0.4):
        for y in (-0.45, 0.45):
            tr.box((0.06, 0.06, zr + 0.85 - 0.2), loc=(x, y, 0.2 + (zr + 0.85 - 0.2) / 2), mat=DARK, bev=0.0, sl=None)
    for x in (-0.3, 0.3):
        for y in (-0.35, 0.35):
            tr.cyl(0.022, zd - 0.45, M=T(x, y, (zd - 0.45) / 2), mat=DARK, segs=6)
    cab = Node('gantry_cables', tr, (0, 0, 0), extras={'note': '4 hoist ropes, 1 m long down -Y; scale.y = -hook_block.position.y'})
    for x in (-0.3, 0.3):
        for y in (-0.35, 0.35):
            cab.cyl(0.022, 1.0, M=T(x, y, -0.5), mat=DARK, segs=6)

    # ---------------- hook block ----------------
    hb = Node('gantry_hook_block', tr, (0, 0, -5.0), extras={'joint': 'position.y', 'min_m': -12.0, 'max_m': -1.0,
              'note': 'origin = rope entry at the top of the block'})
    for y in (-0.35, 0.35):
        hb.lathe([(0.0, -0.06), (0.26, -0.06), (0.3, -0.03), (0.27, 0.0), (0.3, 0.03), (0.26, 0.06), (0.0, 0.06)],
                 M=T(0, y, -0.3) @ R(90, 'X'), mat=DARK, segs=28)
        for x in (-0.3, 0.3):
            hb.cyl(0.022, 0.3, M=T(x, y, -0.15), mat=DARK, segs=6)
    side_pl = rounded_poly([(-0.55, -1.05), (0.55, -1.05), (0.55, -0.35), (0.0, 0.05), (-0.55, -0.35)], 0.12, 3)
    for y in (-0.6, 0.0, 0.6):
        hb.plate(side_pl, 0.06, M=PXZ(y + 0.03), mat=HAZ, bev=0.012, holes=[circle_pts(0.08, 12, 0, -0.3)])
    hb.cyl(0.07, 1.36, M=T(0, 0, -0.3) @ R(90, 'X'), mat=BARE, segs=14)
    for s in (-1, 1):
        pin_cap(hb, V((0, s * 0.68, -0.3)), (0, s, 0), 0.1)
    hb.box((1.2, 1.4, 0.3), loc=(0, 0, -1.2), mat=DARK, bev=0.03)                                           # crosshead
    hex_nut(hb, V((0, 0, -1.05)), 0.2, 0.14, mat=BARE)
    hb.cyl(0.3, 0.2, M=T(0, 0, -1.45), mat=PAINT, segs=24, chamfer=0.02)                                    # thrust bearing
    crane_hook(hb, (0, 0, -1.55), s=2.0, mat=BARE)
    for y in (-0.632, 0.632):
        label(hb, '40', face_frame(V((0, y, -0.62)), (0, 1 if y > 0 else -1, 0)), h=0.22, mat=DARK)


# ======================================================================================= REACTOR PILLAR
def arc_pts(r, a0, a1, segs):
    return [(r * math.cos(a0 + (a1 - a0) * k / segs), r * math.sin(a0 + (a1 - a0) * k / segs)) for k in range(segs + 1)]


def radial_frame(a):
    """Plate frame for an outline (r, z) in the vertical radial plane at angle a; thickness tangential."""
    return Matrix(((math.cos(a), 0, -math.sin(a), 0), (math.sin(a), 0, math.cos(a), 0), (0, 1, 0, 0), (0, 0, 0, 1)))


@machine('floor', ao=1.5)
def reactor_pillar(n):
    """Power-conduit column: 4.3 m armoured core, 40 m tall (pit floor to the hall ceiling: place at the pit floor),
    8 armour sections with glowing slits (cyan; sections 3 and 7 amber), 4 riser conduits, maintenance ring
    platforms at 12.0 m and 24.6 m, spider brackets into the ceiling.  Origin = floor centre.  Every emissive part
    is on the root node (engine dims/pulses them with power)."""
    RCORE, RARM = 1.95, 2.15
    Z0, SEC, NSEC, ZC = 3.6, 4.2, 8, 40.0
    AL = -PI / 8                                          # access ladder angle (free panel centre, front right)
    ztop = Z0 + NSEC * SEC
    # ---------------- plinth + base drum + buttress fins + hatch
    n.add(md_lathe([(0, 0), (3.5, 0.0), (3.5, 0.8), (3.3, 1.0), (0, 1.0)], 8, phase=PI / 8), DARK, bev=0.03)
    for k in range(8):           # hazard bands on the plinth faces
        a = k * PI / 4
        d = V((math.cos(a), math.sin(a), 0))
        n.box((1.8, 0.03, 0.36), M=frame(d * (3.5 * math.cos(PI / 8) + 0.015) + V((0, 0, 0.45)), d, V((0, 0, 1))) @ R(90, 'Z') @ R(90, 'X'),
              mat=HAZ, bev=0.0, sl=None)
    n.lathe([(0, 1.0), (2.6, 1.0), (2.6, 3.2), (2.4, 3.6), (0, 3.6)], mat=PAINT, segs=48)
    for k in range(8):
        a = k * PI / 4 + PI / 8
        n.plate([(2.55, 1.0), (3.25, 1.0), (3.25, 1.5), (2.55, 3.3)], 0.12, M=radial_frame(a) @ T(0, 0, -0.06), mat=PAINT, bev=0.015)
    hc = V((0, -2.6, 2.1))
    n.box((1.3, 0.12, 1.9), loc=hc + V((0, -0.02, 0)), mat=DARK, bev=0.03)
    n.box((1.1, 0.06, 1.7), loc=hc + V((0, -0.1, 0)), mat=PAINT, bev=0.02)
    n.add(md_torus(0.3, 0.025, None, 24, 6), RED, M=T(hc + V((0, -0.2, 0.1))) @ R(90, 'X'))
    for k in range(4):
        n.box((0.58, 0.03, 0.03), M=T(hc + V((0, -0.2, 0.1))) @ R(45 * k, 'Y'), mat=RED, bev=0.0, sl=None)
    n.cyl(0.05, 0.12, M=T(hc + V((0, -0.17, 0.1))) @ R(90, 'X'), mat=DARK, segs=10)
    label(n, 'R4', face_frame(hc + V((0, -0.135, 0.68)), (0, -1, 0)), h=0.2, mat=HAZ)
    # ---------------- core + armoured sections with slits
    n.add(md_cyl(RCORE, ZC - Z0, segs=48, caps=False).xf(T(0, 0, (Z0 + ZC) / 2)), DARK)
    for s in range(NSEC):
        z0 = Z0 + s * SEC
        amber = s in (2, 6)
        n.add(md_tube(2.32, RCORE, 0.36, segs=48, chamfer=0.03), HAZ if amber else PAINT, M=T(0, 0, z0 + 0.18))
        n.rivets([frame(V((2.22 * math.cos(a), 2.22 * math.sin(a), z0 + 0.36)), (0, 0, 1)) for a in [TAU * (k + 0.5) / 32 for k in range(32)]], r=0.03)
        for k in range(8):
            a0 = TAU * k / 8 + 0.06; a1 = TAU * (k + 1) / 8 - 0.06
            n.plate(arc_pts(RARM, a0, a1, 6) + arc_pts(RCORE + 0.04, a1, a0, 6), SEC - 0.5, M=T(0, 0, z0 + 0.38), mat=PAINT, bev=0.02, dens=0.6)
            bnd = arc_pts(RARM + 0.04, a0 + 0.02, a1 - 0.02, 6) + arc_pts(RARM - 0.01, a1 - 0.02, a0 + 0.02, 6)
            for zz in (z0 + 1.4, z0 + 2.9):
                n.plate(bnd, 0.16, M=T(0, 0, zz), mat=DARK, bev=0.0, sl=None)
            ak = TAU * k / 8                    # slit between panels k-1 and k
            sd = V((math.cos(ak), math.sin(ak), 0)); tg = V((-math.sin(ak), math.cos(ak), 0))
            n.box((0.12, 0.1, SEC - 0.9), M=frame(sd * (RCORE + 0.07) + V((0, 0, z0 + 0.38 + (SEC - 0.5) / 2)), V((0, 0, 1)), tg),
                  mat=AMBER if amber else CYAN, bev=0.0, sl=None)
    # ---------------- 4 riser conduits at panel centres (they never cover a slit)
    for k in range(4):
        a = PI / 8 + k * PI / 2
        d = V((math.cos(a), math.sin(a), 0))
        p_base, p_up = d * 3.15 + V((0, 0, 1.0)), d * 2.62
        pipe_run(n, [p_base + V((0, 0, 0.3)), p_base + V((0, 0, 1.7)), p_up + V((0, 0, 3.9)), p_up + V((0, 0, ZC - 0.15))], r=0.26, mat=DARK,
                 flanges=True, sides=16)
        for zz in (Z0 + SEC + 2.2, Z0 + SEC * 4 + 2.2, Z0 + SEC * 7 + 2.2):
            n.add(md_tube(0.33, 0.26, 0.14, segs=16), BARE, M=T(p_up + V((0, 0, zz))))
            n.box((0.3, 0.12, 0.14), M=frame(d * 2.3 + V((0, 0, zz)), V((0, 0, 1)), d), mat=DARK, bev=0.0, sl=None)
    # ---------------- bolted inspection hatches on the free panel centres (between risers, clear of the ring signs)
    for sct in range(NSEC):
        z0 = Z0 + sct * SEC
        for ac in ((-5 * PI / 8, 3 * PI / 8) if sct not in (2, 5) else (3 * PI / 8,)) + ((-PI / 8, 7 * PI / 8) if sct % 3 == 0 else ()):
            h0, h1 = ac - 0.17, ac + 0.17
            n.plate(arc_pts(RARM + 0.035, h0, h1, 5) + arc_pts(RARM - 0.01, h1, h0, 5), 1.05, M=T(0, 0, z0 + 1.63), mat=PAINT, bev=0.012)
            d = V((math.cos(ac), math.sin(ac), 0)); tg = V((-math.sin(ac), math.cos(ac), 0))
            n.bolts([frame(V((RARM * math.cos(ac + sa * 0.14), RARM * math.sin(ac + sa * 0.14), z0 + 1.63 + zz)) + V((math.cos(ac + sa * 0.14), math.sin(ac + sa * 0.14), 0)) * 0.035,
                           V((math.cos(ac + sa * 0.14), math.sin(ac + sa * 0.14), 0))) for sa in (-1, 1) for zz in (0.1, 0.95)], size=0.022)
            n.box((0.05, 0.3, 0.05), M=frame(d * (RARM + 0.07) + V((0, 0, z0 + 2.15)), d, V((0, 0, 1))), mat=DARK, bev=0.008)
    # ---------------- caged access ladder (floor -> ring 1 -> ring 2), outside the rings at a free panel centre
    d = V((math.cos(AL), math.sin(AL), 0)); tg = V((-math.sin(AL), math.cos(AL), 0))
    RL = 3.88
    ladder(n, d * RL, 12.0, facing=d, width=0.6, cage=True, mat=PAINT)
    ladder(n, d * RL + V((0, 0, 12.0)), 12.6, facing=d, width=0.6, cage=True, mat=PAINT)
    for sg in (-1, 1):                                   # walk-through grab rails over the top ring + stand-offs to the collars
        b = d * RL + tg * (sg * 0.3)
        n.sweep(pipe_corners([b + V((0, 0, 24.6)), b + V((0, 0, 25.7)), d * 3.5 + tg * (sg * 0.3) + V((0, 0, 25.7))], 0.15),
                circle_profile(0.026, 8), mat=HAZ, caps=True)
        for zz in (3.78, 7.98, 16.38, 20.58):
            n.box((RL - 2.3, 0.07, 0.07), M=frame((d * (RL + 2.3) / 2) + tg * (sg * 0.3) + V((0, 0, zz)), V((0, 0, 1)), d), mat=DARK, bev=0.006)
    # ---------------- maintenance ring platforms
    for zp in (12.0, 24.6):
        n.add(md_tube(3.6, 2.35, 0.06, segs=48), GRATE, M=T(0, 0, zp - 0.03))
        n.add(md_tube(3.65, 3.55, 0.16, segs=48), DARK, M=T(0, 0, zp - 0.08))
        n.add(md_tube(2.42, 2.32, 0.16, segs=48), DARK, M=T(0, 0, zp - 0.08))
        for k in range(8):
            n.plate([(2.3, zp - 0.06), (3.6, zp - 0.06), (3.6, zp - 0.2), (2.3, zp - 1.4)], 0.06, M=radial_frame(TAU * k / 8 + TAU / 16) @ T(0, 0, -0.03),
                    mat=DARK, bev=0.0, sl=None)
        gap = 0.11                                         # opening in the rail where the caged ladder arrives (at AL)
        railing(n, [V((3.55 * math.cos(a), 3.55 * math.sin(a), zp)) for a in [AL + gap + (TAU - 2 * gap) * k / 32 for k in range(33)]],
                closed=False, post_dx=1.4)
        a = -5 * PI / 8                                    # sign on a free panel centre (risers sit at pi/8 + k*pi/2)
        d = V((math.cos(a), math.sin(a), 0))
        label(n, 'R4', face_frame(d * (RARM + 0.06) + V((0, 0, zp + 1.7)), d), h=0.6, mat=HAZ, plate_mat=DARK, pad=0.1)
    # ---------------- top collar + spider brackets + ceiling ring
    n.add(md_tube(2.5, RCORE, 1.2, segs=48, chamfer=0.04), PAINT, M=T(0, 0, ztop + 0.6))
    n.bolts([frame(V((2.38 * math.cos(a), 2.38 * math.sin(a), ztop + 1.2)), (0, 0, 1)) for a in [TAU * (k + 0.5) / 32 for k in range(32)]], size=0.035)
    for k in range(8):
        n.plate([(2.0, ztop + 1.2), (2.0, ZC - 0.15), (4.6, ZC - 0.15), (4.6, ZC - 0.5)], 0.1, M=radial_frame(TAU * k / 8) @ T(0, 0, -0.05),
                mat=DARK, bev=0.01)
    n.add(md_tube(4.8, 1.9, 0.15, segs=48), DARK, M=T(0, 0, ZC - 0.075))


# ======================================================================================= CONVEYOR
@machine('floor', ao=0.8)
def conveyor_4m(n):
    """Troughed belt conveyor section, 4.0 m long along three X (tiles end-to-end: frame and belt end exactly at
    x = +-2, legs at +-1 m -> 2 m leg pitch when tiled), 1.0 m belt, carrying surface 1.23 m above the floor, ore on
    the belt, pull-cord e-stop on the -Y (three +Z) side.  Origin = floor centre."""
    Lx, HY_, ZB = 4.0, 0.62, 0.92
    ZI = ZB + 0.125                                   # top of the side channels
    for sy in (-1, 1):                                # side channels (C-section)
        y = sy * HY_
        n.box((Lx, 0.012, 0.25), loc=(0, y, ZB), mat=PAINT, bev=0.0, sl=None, dens=1.0)
        for s in (-1, 1):
            n.box((Lx, 0.08, 0.012), loc=(0, y - sy * 0.04, ZB + s * 0.119), mat=PAINT, bev=0.0, sl=None, dens=1.0)
        for x in (-1.0, 1.0):
            n.box((0.1, 0.1, ZB - 0.125), loc=(x, y, (ZB - 0.125) / 2), mat=PAINT, bev=0.008)
            n.box((0.22, 0.22, 0.015), loc=(x, y, 0.0075), mat=DARK, bev=0.0, sl=None)
            n.bolts([frame(V((x + dx, y + dy, 0.015)), (0, 0, 1)) for dx in (-0.07, 0.07) for dy in (-0.07, 0.07)], size=0.01, washer=False)
        for x in (-Lx / 2 + 0.03, Lx / 2 - 0.03):       # splice plates at the section ends
            n.box((0.06, 0.02, 0.22), loc=(x, y + sy * 0.016, ZB), mat=DARK, bev=0.0, sl=None)
    for x in (-1.0, 1.0):
        n.box((0.08, 2 * HY_, 0.08), loc=(x, 0, 0.25), mat=PAINT, bev=0.006)
        n.sweep([V((x, -HY_, 0.25)), V((x, HY_, ZB - 0.12))], rect_profile(0.05, 0.008), mat=PAINT, caps=True)
    # troughed idlers every 1 m: base angle on the channels, centre roll + two 30 deg wing rolls
    for x in (-1.5, -0.5, 0.5, 1.5):
        n.box((0.06, 2 * HY_ + 0.08, 0.05), loc=(x, 0, ZI + 0.025), mat=DARK, bev=0.0, sl=None)
        n.cyl(0.055, 0.36, M=T(x, 0, ZI + 0.15) @ R(90, 'X'), mat=BARE, segs=14)
        for sy in (-1, 1):
            n.cyl(0.055, 0.36, M=T(x, sy * 0.356, ZI + 0.24) @ R(sy * 30, 'X') @ R(90, 'X'), mat=BARE, segs=14)
            n.box((0.04, 0.03, 0.12), loc=(x, sy * 0.19, ZI + 0.1), mat=DARK, bev=0.0, sl=None)
            n.box((0.04, 0.03, 0.34), loc=(x, sy * 0.53, ZI + 0.2), mat=DARK, bev=0.0, sl=None)
    for x in (-1.5, 0.5):        # return idlers hanging under the channels
        n.cyl(0.05, 1.12, M=T(x, 0, ZB - 0.32) @ R(90, 'X'), mat=BARE, segs=12)
        for sy in (-1, 1):
            n.box((0.05, 0.04, 0.22), loc=(x, sy * (HY_ - 0.03), ZB - 0.23), mat=DARK, bev=0.0, sl=None)
    # belt: troughed carrying run (closed section swept along X) + flat return run
    zc = ZI + 0.15 + 0.055 + 0.006
    top = [(-0.457, zc + 0.16), (-0.18, zc), (0.18, zc), (0.457, zc + 0.16)]
    sec = top + [(y, z - 0.012) for (y, z) in reversed(top)]
    bd = MD()
    rings = [[bd.vert((-Lx / 2 + Lx * i / 8, y, z)) for (y, z) in sec] for i in range(9)]
    for i in range(8):
        A, B = rings[i], rings[i + 1]
        for k in range(len(sec)):
            k1 = (k + 1) % len(sec)
            bd.face([A[k], B[k], B[k1], A[k1]])
    n.add(bd, RUB, bev=0.0)
    n.box((Lx, 0.92, 0.012), loc=(0, 0, ZB - 0.264), mat=RUB, bev=0.0, sl=None, dens=1.0)
    rnd = random.Random(4)       # ore bed on the belt: periodic along X (period divides 4 m) so tiles join seamlessly

    def bed_h(x, y):
        belt = zc + max(0.0, abs(y) - 0.18) / 0.277 * 0.16
        h = 0.1 * (1 - (y / 0.34) ** 2) * (1 + 0.3 * math.sin(PI * x + 0.6) + 0.15 * math.sin(TAU * x + 2.1))
        h += 0.012 * math.sin(TAU * 3 * x) * math.cos(y * 17) + 0.007 * math.sin(TAU * 5 * x + y * 23)
        return belt + max(0.0, h) - 0.004
    n.add(md_heightfield(-Lx / 2, Lx / 2, -0.36, 0.36, 64, 12, bed_h), RUST, bev=0.0, smooth=60)
    for k in range(46):
        x = rnd.uniform(-1.92, 1.92); y = rnd.gauss(0, 0.11)
        s = rnd.uniform(0.05, 0.13)
        rk = md_rock(rnd, s * 0.7, s * 0.5, s * 0.4)
        n.add(rk.xf(T(x, y, bed_h(x, max(-0.3, min(0.3, y))) + 0.03 * s) @ R(rnd.uniform(0, 360), 'Z') @ R(rnd.uniform(-25, 25), 'X')),
              RUST if k % 3 else RUB, bev=0.0)
    # skirt boards, pull-cord e-stop line with switch box
    for sy in (-1, 1):
        n.box((Lx, 0.015, 0.16), loc=(0, sy * 0.49, zc + 0.26), mat=PAINT, bev=0.0, sl=None, dens=1.0)
        for x in (-1.5, -0.5, 0.5, 1.5):
            n.box((0.03, 0.02, 0.36), loc=(x, sy * 0.56, ZI + 0.23), mat=DARK, bev=0.0, sl=None)
            n.box((0.03, 0.08, 0.03), loc=(x, sy * 0.52, zc + 0.26), mat=DARK, bev=0.0, sl=None)
    for x in (-1.0, 1.0):
        n.box((0.04, 0.04, 0.6), loc=(x, -HY_ - 0.1, ZB + 0.18), mat=HAZ, bev=0.0, sl=None)
        n.box((0.04, 0.12, 0.04), loc=(x, -HY_ - 0.05, ZB - 0.1), mat=HAZ, bev=0.0, sl=None)
    n.sweep(catenary(V((-Lx / 2, -HY_ - 0.1, ZB + 0.45)), V((Lx / 2, -HY_ - 0.1, ZB + 0.45)), 0.03, 8), circle_profile(0.006, 5), mat=RED, caps=True)
    n.box((0.18, 0.12, 0.24), loc=(1.0, -HY_ - 0.16, ZB + 0.3), mat=HAZ, bev=0.012)
    n.cyl(0.035, 0.03, M=frame(V((1.0, -HY_ - 0.22, ZB + 0.32)), (0, -1, 0)), mat=REDL, segs=12)
    label(n, 'C4', face_frame(V((-1.5, -HY_ - 0.007, ZB)), (0, -1, 0)), h=0.12, mat=HAZ)


# ======================================================================================= ORE CART
@machine('floor', ao=0.8)
def ore_cart(n):
    """Side-tipping ore skip on a 4-wheel chassis, 3.3 m over couplers, 2.1 m tub along three X, 900 mm track gauge
    (wheel treads at three z = +-0.45), loaded with ore.  Origin = rail-top height at the cart centre."""
    G, RW = 0.45, 0.3
    for sy in (-1, 1):            # chassis side beams + axle boxes
        n.box((2.3, 0.12, 0.22), loc=(0, sy * 0.58, RW + 0.12), mat=DARK, bev=0.012)
        for x in (-0.75, 0.75):
            n.box((0.4, 0.1, 0.32), loc=(x, sy * 0.58, RW + 0.04), mat=DARK, bev=0.015)
            n.bolts([frame(V((x + dx, sy * 0.635, RW + 0.04 + dz)), (0, sy, 0)) for dx in (-0.12, 0.12) for dz in (-0.1, 0.1)], size=0.016, washer=False)
    for x in (-1.1, 0.0, 1.1):
        n.box((0.14, 1.28, 0.16), loc=(x, 0, RW + 0.14), mat=DARK, bev=0.012)
    for x in (-0.75, 0.75):       # axles + flanged wheels (flanges inside the rails)
        n.cyl(0.05, 1.12, M=T(x, 0, RW) @ R(90, 'X'), mat=BARE, segs=12)
        for sy in (-1, 1):
            n.lathe([(0.0, -0.06), (RW - 0.02, -0.06), (RW, -0.04), (RW, 0.03), (RW + 0.05, 0.045), (RW + 0.05, 0.06), (0.0, 0.06)],
                    M=T(x, sy * G, RW) @ R(90 * sy, 'X'), mat=DARK, segs=24)
            n.cyl(0.09, 0.14, M=T(x, sy * (G - 0.02), RW) @ R(90, 'X'), mat=BARE, segs=12)
    for sx in (-1, 1):            # couplers + buffers
        n.box((0.25, 0.3, 0.2), loc=(sx * 1.25, 0, RW + 0.14), mat=DARK, bev=0.015)
        n.cyl(0.04, 0.3, M=T(sx * 1.45, 0, RW + 0.14) @ R(90, 'Y'), mat=BARE, segs=10)
        n.add(md_torus(0.07, 0.016, None, 12, 6), BARE, M=T(sx * 1.62, 0, RW + 0.14))
        for sy in (-1, 1):
            n.cyl(0.07, 0.12, M=T(sx * 1.2, sy * 0.42, RW + 0.14) @ R(90, 'Y'), mat=RUB, segs=12)
    zt = RW + 0.32                # tipping skip: V-bottom tub on two rocker cradles
    for x in (-0.85, 0.85):
        n.plate(convex_hull_2d(circle_pts(0.75, 20, 0, zt + 0.75)[11:] + [(-0.62, zt), (0.62, zt)]), 0.08, M=PYZ(x - 0.04), mat=PAINT, bev=0.01)
    tub = [(-0.72, zt + 1.3), (-0.72, zt + 0.55), (-0.3, zt + 0.1), (0.3, zt + 0.1), (0.72, zt + 0.55), (0.72, zt + 1.3)]
    inner = [(y * 0.95, z + (0.0 if i in (0, 5) else 0.045)) for i, (y, z) in enumerate(tub)]
    n.plate(tub + inner[::-1], 2.1, M=PYZ(-1.05), mat=RUST, bev=0.015, dens=0.25)
    for x in (-1.1, 1.05):
        n.plate(tub, 0.05, M=PYZ(x), mat=PAINT, bev=0.012)
    for k in range(5):
        for sy in (-1, 1):
            n.box((0.06, 0.06, 0.75), loc=(-0.9 + 0.45 * k, sy * 0.745, zt + 0.92), mat=PAINT, bev=0.0, sl=None)
    for sy in (-1, 1):
        n.box((2.2, 0.08, 0.08), loc=(0, sy * 0.74, zt + 1.3), mat=PAINT, bev=0.01)
        n.box((2.0, 0.05, 0.12), loc=(0, sy * 0.77, zt + 0.7), mat=HAZ, bev=0.0, sl=None)
    n.cyl(0.07, 2.3, M=T(0, 0, zt + 0.75) @ R(90, 'Y'), mat=BARE, segs=14)
    for sx in (-1, 1):
        n.cyl(0.14, 0.14, M=T(sx * 1.12, 0, zt + 0.75) @ R(90, 'Y'), mat=DARK, segs=16, chamfer=0.02)
        n.box((0.06, 0.1, 0.5), loc=(sx * 1.16, -0.55, zt + 0.95), mat=DARK, bev=0.0, sl=None)               # tip latch
        n.cyl(0.03, 0.3, M=T(sx * 1.22, -0.55, zt + 1.15) @ R(90, 'Y'), mat=RED, segs=8)
    label(n, '17', face_frame(V((0.0, -0.78, zt + 1.0)), (0, -1, 0)), h=0.26, mat=HAZ, plate_mat=DARK, pad=0.05)
    rnd = random.Random(9)        # ore load: three overlapping chute cones + noise, edges tucked under the rim, lumps half buried
    cones = [(-0.45, 0.05, 0.24), (0.3, -0.12, 0.27), (0.82, 0.14, 0.17)]
    zb = zt + 1.2

    def heap_h(x, y):
        h = max(0.0, max(c - 0.55 * math.hypot(x - cx, y - cy) for cx, cy, c in cones))
        h += 0.025 * math.sin(x * 13 + 1) * math.cos(y * 11) + 0.012 * math.sin(x * 29 + 3) * math.sin(y * 23 + 1) + 0.006 * math.sin(x * 61 - y * 37)
        edge = max(0.0, min(1.0, (1.02 - abs(x)) / 0.12, (0.68 - abs(y)) / 0.1))
        return zb + (max(0.0, h) + 0.04) * edge
    n.add(md_heightfield(-1.02, 1.02, -0.68, 0.68, 34, 22, heap_h), RUST, bev=0.0, smooth=60)
    for k in range(72):
        s = rnd.uniform(0.07, 0.2)
        x = rnd.uniform(-0.95, 0.95); y = rnd.uniform(-0.6, 0.6)
        rk = md_rock(rnd, s * 0.65, s * 0.5, s * 0.42)
        n.add(rk.xf(T(x, y, heap_h(x, y) + 0.04 * s) @ R(rnd.uniform(0, 360), 'Z') @ R(rnd.uniform(-30, 30), 'X')), RUB if k % 3 == 0 else RUST, bev=0.0)


# ======================================================================================= COLLISION
# <node>__col / <node>__col_<k> children: closed convex boxes / prisms in M_Plastic (hidden by the engine, turned into
# physics; colliders under moving nodes move with them -> kinematic).  Chains and hooks have none.
def find(n, name):
    if n.name == name: return n
    for c in n.children:
        r = find(c, name)
        if r: return r
    return None


def _col_power_relay(n):          # cabinet body only: lever and the space in front of the breaker face stay clear
    L.add_col(n, [L.col_box((-1.69, -0.94, 0.0), (1.69, 0.0, 2.85))])


def _col_crucible(n):
    yk, ld = find(n, 'crucible_yoke'), find(n, 'crucible_ladle')
    arm_r = L.node_bounds(yk, lambda p: p.x > 3.0 and p.z < -0.85)
    arm_l = L.node_bounds(yk, lambda p: p.x < -3.0 and p.z < -0.85)
    L.add_col(yk, [L.col_box((-0.8, -0.35, -1.0), (0.8, 0.35, 0.6)),          # hook eye block
                   L.col_box((-3.95, -0.5, -1.95), (3.95, 0.5, -0.87)),        # cross beam
                   L.col_box(*arm_l), L.col_box(*arm_r)])                     # side arms (+ tilt drive)
    L.add_col(ld, [L.col_prism(2.4, -3.4, 1.82, r_top=3.02)])                 # ladle bowl


def _col_vent_fan(n):             # square housing ring around the 4.2 m opening
    S, Rh, y0 = 2.35, 2.1, -1.25
    c = Rh * math.cos(PI / 4)
    shapes = [L.col_box((-S, y0, Rh), (S, 0, S)), L.col_box((-S, y0, -S), (S, 0, -Rh)),
              L.col_box((-S, y0, -Rh), (-Rh, 0, Rh)), L.col_box((Rh, y0, -Rh), (S, 0, Rh))]
    for sx in (-1, 1):
        for sz in (-1, 1):
            shapes.append(L.col_box((min(sx * c, sx * S), y0, min(sz * c, sz * S)), (max(sx * c, sx * S), 0, max(sz * c, sz * S))))
    L.add_col(n, shapes)


def _col_steam(n):                # header bundle + risers / vent stacks
    L.add_col(n, [L.col_box(*L.node_bounds(n, lambda p: p.z < 1.45)), L.col_box(*L.node_bounds(n, lambda p: p.z >= 1.45))])


def _col_tram(n):                 # shell walls, floor, roof, ends, benches; the doorway (x +-0.95) stays open
    W2, X0, zt = 1.52, 5.55, 3.55
    L.add_col(n, [
        L.col_box((-X0, -W2, 0.35), (X0, W2, 1.3)),                 # underframe + floor (walkable top at 1.3)
        L.col_box((-X0, -W2, 1.3), (-0.95, -1.42, zt)),             # platform side, left of the doorway
        L.col_box((0.95, -W2, 1.3), (X0, -1.42, zt)),               # platform side, right of the doorway
        L.col_box((-0.95, -W2, 3.38), (0.95, -1.42, zt)),           # door lintel
        L.col_box((-X0, 1.42, 1.3), (X0, W2, zt)),                  # far side
        L.col_box((-X0, -W2, zt - 0.08), (X0, W2, zt + 0.3)),       # roof
        L.col_box((-6.03, -1.48, 1.0), (-5.25, 1.48, 3.62)),        # cab ends + bulkheads
        L.col_box((5.25, -1.48, 1.0), (6.03, 1.48, 3.62)),
        L.col_box((-4.9, 0.88, 1.3), (-1.25, 1.42, 1.8)), L.col_box((1.25, 0.88, 1.3), (4.9, 1.42, 1.8)),          # benches
        L.col_box((-4.9, -1.42, 1.3), (-1.25, -0.88, 1.8)), L.col_box((1.25, -1.42, 1.3), (4.9, -0.88, 1.8))])


def _col_press(n):                # frame only; the die opening between 3.2 m and the ram stays clear
    shapes = [L.col_box((-4.0, -2.6, 0.0), (4.0, 2.6, 0.3)),          # foundation
              L.col_box((-3.8, -2.0, 0.3), (3.8, 2.0, 2.3)),          # base
              L.col_box((-1.85, -1.5, 2.3), (1.85, 1.5, 2.7)),        # bolster
              L.col_box((-1.25, -0.95, 2.7), (1.25, 0.95, 3.2)),      # lower die
              L.col_box((-3.8, -2.0, 9.8), (3.8, 2.0, 12.2)),         # crown
              L.col_prism(1.38, 12.2, 14.3),                          # cylinder head + valve block
              L.col_box((4.6, -2.2, 0.0), (8.0, 1.9, 2.75))]          # power pack
    for sx in (-1, 1):
        for sy in (-1, 1):
            shapes.append(L.col_prism(0.45, 2.3, 13.1, sx * 2.6, sy * 1.45))     # columns
        shapes.append(L.col_prism(0.36, 8.1, 11.6, sx * 4.2, 0.0))              # pull-back barrels
    L.add_col(n, shapes)
    L.add_col(find(n, 'hydraulic_press_ram'), [L.col_box((-3.3, -2.15, 0.0), (3.3, 2.15, 2.5))])   # moving crosshead


def _col_gantry(n):
    shapes = []
    for s in (-1, 1):
        shapes.append(L.col_box((-18.6, min(s * 1.0, s * 2.0), 0.47), (18.6, max(s * 1.0, s * 2.0), 2.86)))     # girders
        shapes.append(L.col_box((min(s * 18.55, s * 19.45), -3.75, 0.0), (max(s * 18.55, s * 19.45), 3.75, 1.31)))  # end trucks
        shapes.append(L.col_box((min(s * 18.7, s * 19.3), -6.0, -1.2), (max(s * 18.7, s * 19.3), 6.0, 0.0)))     # runway stubs
    shapes.append(L.col_box((-18.0, -3.0, 2.72), (18.0, -2.0, 2.8)))                                         # walkway deck
    shapes.append(L.col_box((-14.6, -3.35, -2.07), (-12.2, -1.05, 0.44)))                                    # operator cab
    L.add_col(n, shapes)
    L.add_col(find(n, 'gantry_trolley'), [L.col_box((-2.3, -1.8, 0.0), (2.0, 1.8, 2.3))])
    L.add_col(find(n, 'gantry_hook_block'), [L.col_box((-0.6, -0.7, -1.6), (0.6, 0.7, 0.05)),
                                             L.col_box((-0.35, -0.15, -3.3), (0.75, 0.15, -1.55))])


def _col_reactor(n):
    shapes = [L.col_prism(3.5, 0.0, 1.0, phase=PI / 8, inscribed=False),      # plinth
              L.col_prism(2.6, 1.0, 3.6),                                     # base drum
              L.col_prism(2.32, 3.6, 39.85)]                                  # armoured column
    for k in range(4):
        a = PI / 8 + k * PI / 2
        shapes.append(L.col_prism(0.27, 3.6, 39.85, 2.62 * math.cos(a), 2.62 * math.sin(a)))        # risers
        shapes.append(L.col_prism(0.27, 1.0, 3.0, 3.15 * math.cos(a), 3.15 * math.sin(a)))
    for zp in (12.0, 24.6):                                                   # ring platforms: 8 deck sectors + guard rails
        for k in range(8):
            shapes.append(L.col_box((2.32, -1.52, zp - 0.16), (3.66, 1.52, zp), M=R(45 * k + 22.5, 'Z')))
            spans = ((-1.45, -0.42), (0.42, 1.45)) if k == 7 else ((-1.45, 1.45),)   # k = 7 sector holds the ladder opening
            for y0, y1 in spans:
                shapes.append(L.col_box((3.46, y0, zp), (3.62, y1, zp + 1.1), M=R(45 * k + 22.5, 'Z')))
    shapes.append(L.col_box((3.82, -0.42, 0.0), (4.66, 0.42, 25.7), M=R(-22.5, 'Z')))   # caged ladder
    L.add_col(n, shapes)


def _col_conveyor(n):
    L.add_col(n, [L.col_box((-2.0, -0.8, 0.0), (2.0, 0.66, 1.58))])


def _col_ore_cart(n):
    L.add_col(n, [L.col_box((-1.7, -0.8, 0.0), (1.7, 0.8, 2.0))])


COLLIDERS = {'power_relay': _col_power_relay, 'crucible': _col_crucible, 'vent_fan': _col_vent_fan,
             'steam_pipe_manifold': _col_steam, 'tram_car': _col_tram, 'hydraulic_press': _col_press,
             'gantry_crane': _col_gantry, 'reactor_pillar': _col_reactor, 'conveyor_4m': _col_conveyor,
             'ore_cart': _col_ore_cart}


# ======================================================================================= BUILD
def build_all():
    L.begin()
    roots = []
    for spec in REG:
        if ONLY and spec['name'] not in ONLY: continue
        n = Node(spec['name'], extras=dict({'machine': 1, 'origin': spec['kind']}, **spec['extras']))
        spec['fn'](n)
        if spec['name'] in COLLIDERS: COLLIDERS[spec['name']](n)
        roots.append((spec, n))
    objs = L.finalize()
    L.report(objs, 'machinery')
    byname = {o.name: o for o in objs}
    if not NO_BAKE:
        def subtree(nd):
            out = [nd]
            for c in nd.children: out += subtree(c)
            return out
        for spec, n in roots:
            sub = [byname[x.name] for x in subtree(n) if not L.is_col(x)]
            cols = [byname[x.name] for x in subtree(n) if L.is_col(x)]
            root = byname[n.name]
            planes = []
            if spec['kind'] in ('floor', 'wall'): planes.append(L.temp_plane(80, (0, 0, 0)))
            if spec['kind'] in ('wall', 'wallonly'): planes.append(L.temp_plane(80, (0, 0.002, 0), normal='Y'))
            groups = [[root]] if root.type == 'MESH' else []
            occ = {root: planes} if (planes and root.type == 'MESH') else {}
            if planes and not occ:
                for p_ in planes: bpy.data.objects.remove(p_, do_unlink=True)
            # moving children bake on their own (pose independent), the static body with floor/wall
            L.uv_and_mask(sub + cols, ao_distance=spec['ao'], ao_samples=20, groups=groups, occluders=occ, skip=cols)
    else:
        for o in L.mesh_objs(objs): C.uv_meters(o)
    L.export(OUT, objs)
    return objs


if __name__ == '__main__':
    build_all()
