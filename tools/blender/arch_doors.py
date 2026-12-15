"""THRENODY -- door family (kit_doors.glb). G-space, door plane z=0, origin on the floor at the opening centre.

door_frame : clear opening x in [-1.30, 1.30], y in [0.022, 2.80]; leaf slot |z| < 0.14; jamb housings (leaf pockets)
             to |x| = 2.80; header to y 3.42 with a centre hump to 3.64 that fills the corridor haunch. Faces at |z| = 0.30.
door_leaf_r: x in [0, 1.42], door_leaf_l mirrored; origin = frame origin. Sliding +-1.32 m along x puts the inner edge at
             |x| = 1.32 > 1.30, i.e. fully clear of the opening (leaves stay 2 cm inside the pockets at |x| <= 2.74).
"""
from arch_parts import *

OW, OH = 1.30, 2.80          # opening half width / height
HW, HT, HUMP = 2.80, 3.42, 3.64
ZS, ZF = 0.14, 0.30          # slot half width, face plate front
LW, LY0, LY1 = 1.42, 0.04, 2.88   # leaf width, bottom, top


def plate_hole_xy(kit, x0, y0, x1, y1, hx0, hy0, hx1, hy1, z0, z1, mat, r=0.006):
    kit.box((x0, y0, z0), (x1, hy0, z1), mat, r=r)
    kit.box((x0, hy1, z0), (x1, y1, z1), mat, r=r)
    kit.box((x0, hy0, z0), (hx0, hy1, z1), mat, r=r)
    kit.box((hx1, hy0, z0), (x1, hy1, z1), mat, r=r)


# ============================================================================================ frame
def _jamb_face(kit):
    """Right jamb, front (+z) face."""
    kit.box((OW, 0.022, ZS), (HW, OH, ZF), PS, r=0.012, cell=0.6)
    kit.box((OW, 0.022, ZF), (OW + 0.28, OH, ZF + 0.025), HZ, r=0.008, cell=0.6)              # hazard band
    kit.bolt_row((OW + 0.14, 0.2, ZF + 0.025), (OW + 0.14, OH - 0.14, ZF + 0.025), 9, (0, 0, 1), 'hex', DS)
    kit.add(slab_xy([(OW, OH), (OW - 0.30, OH), (OW, OH - 0.30)], ZS + 0.004, ZF + 0.025), HZ)    # corner gusset
    kit.hw('hex', (OW - 0.07, OH - 0.07, ZF + 0.025), (0, 0, 1), DS)
    # layered face plates + bolts
    plate_xy(kit, OW + 0.32, 0.08, HW - 0.04, 1.52, ZF, ZF + 0.014, PS, bolts=('hex_s', 0.2, 0.035))
    plate_xy(kit, OW + 0.32, 1.56, HW - 0.04, OH - 0.02, ZF, ZF + 0.014, PS, bolts=('hex_s', 0.2, 0.035))
    raised_xy = (OW + 0.42, 0.22, HW - 0.14, 1.38)
    kit.box((raised_xy[0], raised_xy[1], ZF + 0.014), (raised_xy[2], raised_xy[3], ZF + 0.026), PS, r=0.006)
    # vertical locking ram with clevis blocks + hoses
    xr = 2.2
    for yy in (0.16, 2.62):
        kit.box((xr - 0.075, yy, ZF + 0.014), (xr + 0.075, yy + 0.14, ZF + 0.11), DS, r=0.008)
        kit.tube([(xr - 0.085, yy + 0.07, ZF + 0.075), (xr + 0.085, yy + 0.07, ZF + 0.075)], 0.018, BS, n=8, cap0=True, cap1=True, max_len=0)
    piston(kit, (xr, 0.23, ZF + 0.075), (xr, 2.69, ZF + 0.075), r_body=0.055, body_frac=0.6)
    hose(kit, [(xr + 0.05, 0.55, ZF + 0.10), (xr + 0.22, 0.5, ZF + 0.07), (xr + 0.3, 0.25, ZF + 0.03), (xr + 0.3, 0.03, ZF + 0.03)], 0.013)
    hose(kit, [(xr + 0.05, 1.62, ZF + 0.10), (xr + 0.26, 1.5, ZF + 0.07), (xr + 0.42, 0.9, ZF + 0.03), (xr + 0.42, 0.03, ZF + 0.03)], 0.011)
    # floor anchor foot
    kit.box((OW + 0.30, 0.022, ZF), (HW, 0.10, ZF + 0.07), DS, r=0.008)
    for xx in np.linspace(OW + 0.45, HW - 0.12, 4):
        kit.hw('hex_l', (xx, 0.10, ZF + 0.035), (0, 1, 0), DS)
    # status lamp socket (Door.js lamp at (1.9, 2.9, 0.3)) + rivets on the outer edge
    lamp_socket(kit, (1.9, 2.92, ZF), (0, 0, 1), r=0.07, depth=0.06)
    kit.bolt_row((HW - 0.02, 0.12, ZF), (HW - 0.02, OH - 0.1, ZF), 14, (0, 0, 1), 'rivet', DS)
    # conduit + junction box (wiring for the lock panel)
    kit.box((OW + 0.36, 1.86, ZF + 0.014), (OW + 0.66, 2.18, ZF + 0.10), PS, r=0.01)
    kit.box((OW + 0.38, 1.88, ZF + 0.10), (OW + 0.64, 2.16, ZF + 0.108), PS, r=0.004)
    for (xx, yy) in ((OW + 0.40, 1.90), (OW + 0.62, 1.90), (OW + 0.40, 2.14), (OW + 0.62, 2.14)):
        kit.hw('screw', (xx, yy, ZF + 0.108), (0, 0, 1), BS)
    conduit_run(kit, [(OW + 0.51, 1.86, ZF + 0.05), (OW + 0.51, 1.62, ZF + 0.05), (OW + 0.40, 1.50, ZF + 0.04), (OW + 0.40, 0.10, ZF + 0.04)], 0.014)


def _frame_face(kit):
    for Mx in (np.eye(4), MIRROR_XM):
        with kit.at(Mx): _jamb_face(kit)
    kit.box((-HW, OH, ZS), (HW, HT, ZF), PS, r=0.012, cell=0.6)                              # header plate
    kit.box((-(OW + 0.28), OH, ZF), (OW + 0.28, OH + 0.26, ZF + 0.025), HZ, r=0.008, cell=0.6)
    kit.bolt_row((-OW - 0.1, OH + 0.13, ZF + 0.025), (OW + 0.1, OH + 0.13, ZF + 0.025), 11, (0, 0, 1), 'hex', DS)
    for (a, b) in ((-HW + 0.04, -1.02), (-0.98, 0.98), (1.02, HW - 0.04)):
        plate_xy(kit, a, OH + 0.30, b, HT - 0.03, ZF, ZF + 0.014, PS, bolts=('hex_s', 0.18, 0.03))
    # horizontal leaf drive rams on the header (rods visible inside the corridor haunch)
    for s in (-1, 1):
        kit.box((s * 2.70, 3.10, ZF + 0.014), (s * 2.50, 3.34, ZF + 0.12), DS, r=0.008)
        kit.box((s * 0.36, 3.12, ZF + 0.014), (s * 0.20, 3.32, ZF + 0.12), DS, r=0.008)
        piston(kit, (s * 2.56, 3.22, ZF + 0.08), (s * 0.27, 3.22, ZF + 0.08), r_body=0.05, body_frac=0.5)
    # hump face: sign plate + bolts
    kit.box((-0.5, HT + 0.03, ZF), (0.5, HT + 0.17, ZF + 0.008), BS, r=0.003)
    for xx in (-0.47, 0.47):
        kit.hw('rivet_s', (xx, HT + 0.10, ZF + 0.008), (0, 0, 1), BS)
    kit.bolt_row((-1.05, HT - 0.0, ZF), (1.05, HT - 0.0, ZF), 8, (0, 0, 1), 'hex_s', DS)


def door_frame(name='door_frame', seed=101):
    kit = Kit(name, seed)
    for Mz in (np.eye(4), MIRROR_Z):
        with kit.at(Mz): _frame_face(kit)
    # pocket end caps, slot top cap / guide channel, centre hump (fills the corridor haunch)
    for s in (-1, 1):
        kit.box((s * (HW - 0.1), 0.022, -ZS), (s * HW, HT, ZS), DS, r=0.004)
    kit.box((-HW, 3.30, -ZS), (HW, HT, ZS), DS, r=0.004)
    kit.box((-HW, 3.24, -0.03), (HW, 3.30, 0.03), BS, r=0.003)                                   # top guide rail
    kit.add(slab_xy([(-1.22, HT), (1.22, HT), (0.88, HUMP), (-0.88, HUMP)], -ZF, ZF), DS)
    # sill: diamond plate, hazard nosings, floor guide rail
    kit.box((-HW, 0.0, -0.30), (HW, 0.022, 0.30), DP, r=0.003, cell=0.6)
    for s in (-1, 1):
        kit.box((-HW, 0.0, s * 0.30), (HW, 0.026, s * 0.36), HZ, r=0.004, cell=0.6)
        kit.bolt_row((-HW + 0.1, 0.026, s * 0.33), (HW - 0.1, 0.026, s * 0.33), 15, (0, 1, 0), 'screw', BS)
    kit.box((-HW, 0.022, -0.016), (HW, 0.034, 0.016), BS, r=0.003)
    # welds where the header meets the jamb faces
    for s in (-1, 1):
        for zs in (-1, 1):
            weld(kit, (s * OW, OH + 0.01, zs * ZS), (s * OW, OH + 0.01, zs * ZF))
    for s in (-1, 1):
        kit.col_box((s * OW, 0.0, -ZF), (s * HW, HT, ZF))
    kit.col_box((-OW, OH, -ZF), (OW, HUMP, ZF))
    return kit


# ============================================================================================ leaves
def _leaf_face(kit):
    """Front (+z) layers of the right leaf."""
    z0, z1 = 0.10, 0.122
    kit.box((0.0, LY0, z0), (0.13, LY1, 0.125), HZ, r=0.008, cell=0.6)                         # meeting-edge hazard stile
    kit.bolt_row((0.065, LY0 + 0.12, 0.125), (0.065, LY1 - 0.12, 0.125), 12, (0, 0, 1), 'rivet', DS)
    kit.box((LW - 0.12, LY0, z0), (LW - 0.004, LY1, 0.116), PS, r=0.006, cell=0.6)
    # armour panels (raised, bevelled, bolted); middle one carries the viewport
    x0, x1 = 0.15, LW - 0.14
    for (y0, y1) in ((0.24, 0.94), (2.08, 2.68)):
        kit.box((x0, y0, z0), (x1, y1, z1), PS, r=0.012, cell=0.4)
        bolt_frame(kit, x0 + 0.03, y0 + 0.03, x1 - 0.03, y1 - 0.03, z1, 0.16, 'hex_s')
    hx0, hy0, hx1, hy1 = 0.50, 1.26, 0.76, 1.80
    plate_hole_xy(kit, x0, 1.08, x1, 1.94, hx0 - 0.04, hy0 - 0.04, hx1 + 0.04, hy1 + 0.04, z0, z1, PS, r=0.01)
    bolt_frame(kit, x0 + 0.03, 1.11, x1 - 0.03, 1.91, z1, 0.16, 'hex_s')
    # viewport bezel
    plate_hole_xy(kit, hx0 - 0.07, hy0 - 0.07, hx1 + 0.07, hy1 + 0.07, hx0 - 0.04, hy0 - 0.04, hx1 + 0.04, hy1 + 0.04, z1, z1 + 0.012, BS, r=0.004)
    for (xx, yy) in ((hx0 - 0.055, hy0 - 0.055), (hx1 + 0.055, hy0 - 0.055), (hx0 - 0.055, hy1 + 0.055), (hx1 + 0.055, hy1 + 0.055)):
        kit.hw('screw', (xx, yy, z1 + 0.012), (0, 0, 1), BS)
    # diagonal stiffeners on the lower panel, kick plate, mid ribs
    for sgn in (-1, 1):
        a = math.atan2(0.5, (x1 - x0 - 0.2) / 2) * sgn
        xc = (x0 + x1) / 2 - sgn * 0.0
        kit.obox((x1 - x0 - 0.22, 0.05, 0.016), PS, T(xc, 0.59, z1 + 0.008) @ Rz(a), r=0.004)
    kit.box((x0, 0.05, z0), (x1, 0.215, 0.118), BS, r=0.004)
    for yy in (0.96, 1.96):
        kit.box((0.13, yy + 0.01, z0), (LW - 0.12, yy + 0.09, 0.124), DS, r=0.006)
        kit.bolt_row((0.2, yy + 0.05, 0.124), (LW - 0.2, yy + 0.05, 0.124), 6, (0, 0, 1), 'hex', DS)
    kit.box((0.32, 2.42, z1), (0.92, 2.58, z1 + 0.006), BS, r=0.003)                         # stencil plate
    for xx in (0.34, 0.90):
        kit.hw('rivet_s', (xx, 2.50, z1 + 0.006), (0, 0, 1), BS)


def door_leaf(name, side, seed):
    kit = Kit(name, seed)
    with kit.at(np.eye(4) if side > 0 else MIRROR_XM):
        hx0, hy0, hx1, hy1 = 0.50, 1.26, 0.76, 1.80
        plate_hole_xy(kit, 0.004, LY0, LW, LY1, hx0, hy0, hx1, hy1, -0.07, 0.07, DS, r=0.004)    # core
        for (a, b) in (((0.0, LY0), (0.13, LY1)), ((LW - 0.12, LY0), (LW, LY1))):
            kit.box((a[0], a[1], -0.10), (b[0], b[1], 0.10), PS, r=0.01, cell=0.6)          # stiles
        for (y0, y1) in ((LY0, 0.22), (0.96, 1.06), (1.96, 2.06), (2.70, LY1)):
            kit.box((0.13, y0, -0.10), (LW - 0.12, y1, 0.10), PS, r=0.008)                  # rails
        for Mz in (np.eye(4), MIRROR_Z):
            with kit.at(Mz): _leaf_face(kit)
        kit.box((hx0, hy0, -0.006), (hx1, hy1, 0.006), GL, r=0.0, support=0, cell=0)
        kit.box((-0.0, LY0 + 0.02, -0.03), (0.006, LY1 - 0.02, 0.03), RB, r=0.002)          # meeting seal
        for xx in (0.3, LW - 0.3):                                                           # top rollers / bottom shoes
            kit.box((xx - 0.06, LY1, -0.03), (xx + 0.06, LY1 + 0.05, 0.03), DS, r=0.005)
            kit.lathe([(0.0, -0.025), (0.035, -0.025), (0.035, 0.025), (0.0, 0.025)], BS, 12, M=T(xx, LY1 + 0.06, 0) @ Rx(math.pi / 2))
            kit.box((xx - 0.1, LY0 - 0.004, -0.04), (xx + 0.1, LY0, 0.04), RB, r=0.002)
        kit.col_box((0.0, 0.0, -0.125), (LW, LY1, 0.125))
    return kit


# ============================================================================================ lock panel
def door_lock_panel(name='door_lock_panel', seed=111):
    """Wall/frame mounted access panel. Origin on the floor below the panel, back plane z=0, faces +z."""
    kit = Kit(name, seed)
    kit.box((-0.17, 1.0, 0.0), (0.17, 1.66, 0.02), DS, r=0.006)
    for (xx, yy) in ((-0.15, 1.02), (0.15, 1.02), (-0.15, 1.64), (0.15, 1.64)):
        kit.hw('hex_s', (xx, yy, 0.02), (0, 0, 1), BS)
    kit.box((-0.135, 1.05, 0.02), (0.135, 1.60, 0.085), PS, r=0.014, cell=0.2)
    # screen + bezel + hood
    kit.box((-0.115, 1.34, 0.085), (0.115, 1.53, 0.092), PL, r=0.004)
    screen_quad(kit, (0.0, 1.435, 0.0925), 0.19, 0.15)
    kit.obox((0.25, 0.012, 0.09), PS, T(0.0, 1.565, 0.12) @ Rx(math.radians(-18)), r=0.003)
    for s in (-1, 1):
        kit.add(slab_xy([(0.0, 0.0), (0.0, 0.05), (0.08, 0.025)], -0.006, 0.006).xf(T(s * 0.124, 1.54, 0.085) @ Ry(-math.pi / 2)), PS)
    # keypad 3x4 + LEDs + card slot
    for i in range(3):
        for j in range(4):
            xx = -0.06 + i * 0.06; yy = 1.15 + j * 0.045
            kit.box((xx - 0.022, yy - 0.016, 0.085), (xx + 0.022, yy + 0.016, 0.094), RB if j else PL, r=0.003, support=0)
    for k, m in enumerate((ER, EA)):
        kit.lathe([(0.0, 0.0), (0.009, 0.0), (0.008, 0.005), (0.0, 0.007)], m, 8, M=T(0.075 + k * 0.03, 1.305, 0.085) @ Rx(math.pi / 2))
    kit.box((-0.11, 1.296, 0.085), (0.02, 1.314, 0.093), DS, r=0.002)
    # armoured conduit to the floor
    conduit_run(kit, [(0.0, 1.05, 0.045), (0.0, 0.9, 0.045), (-0.06, 0.8, 0.04), (-0.06, 0.0, 0.04)], 0.016, BS, fillet=0.06)
    for yy in (0.25, 0.6):
        kit.box((-0.09, yy - 0.015, 0.0), (-0.03, yy + 0.015, 0.064), DS, r=0.003)
    kit.lathe([(0.0, 0.0), (0.04, 0.0), (0.04, 0.02), (0.022, 0.03), (0.0, 0.03)], DS, 10, M=T(-0.06, 0.0, 0.04))
    kit.col_box((-0.17, 1.0, 0.0), (0.17, 1.66, 0.095))
    return kit


# ============================================================================================ airlock hatch
AY = 1.55             # hatch centre height
AR_I, AR_O = 1.28, 1.55   # opening inradius, frame outer inradius


def airlock_door(name='airlock_door', seed=121):
    """Sealed octagonal pressure hatch in a bulkhead plate. Fills a 3x3 doorway centred on x=0, z=0 (room side +z)."""
    kit = Kit(name, seed)
    kit.box((-1.78, 0.0, -0.02), (1.78, 3.28, 0.06), DS, r=0.01, cell=0.6)                     # back bulkhead
    kit.bolt_row((-1.72, 3.22, 0.06), (1.72, 3.22, 0.06), 16, (0, 0, 1), 'hex', DS)
    for s in (-1, 1):
        kit.bolt_row((s * 1.72, 0.1, 0.06), (s * 1.72, 3.12, 0.06), 12, (0, 0, 1), 'hex', DS)
    # frame ring around the opening + corner fills -> square 3.1 x 3.1
    ring = [(-0.27, 0.06), (0.0, 0.06), (0.0, 0.24), (-0.03, 0.30), (-0.25, 0.30), (-0.27, 0.28)]
    ring_sweep(kit, oct_pts(AR_I, 0, AY), 0.0, ring, PS, fillet=0.04)
    ring_sweep(kit, oct_pts(AR_I, 0, AY), 0.0, [(-0.21, 0.30), (-0.07, 0.30), (-0.07, 0.312), (-0.21, 0.312)], HZ, fillet=0.04)
    Vo = oct_pts(AR_O, 0, AY)
    for (k, corner) in ((3, (AR_O, AY + AR_O)), (5, (-AR_O, AY + AR_O)), (7, (-AR_O, AY - AR_O)), (1, (AR_O, AY - AR_O))):
        kit.add(slab_xy([Vo[k], Vo[(k + 1) % 8], corner], 0.06, 0.24), PS)
    Vb = oct_pts(1.42, 0, AY)
    for k in range(8):
        a, b = Vb[k], Vb[(k + 1) % 8]
        for t in (0.18, 0.5, 0.82):
            p = a + (b - a) * t
            kit.hw('hex', (p[0], p[1], 0.312), (0, 0, 1), DS)
    # hatch leaf
    hatch = poly_profile(oct_pts(1.26, 0, AY), 0.04, arc=2)
    kit.add(slab_xy(hatch, 0.04, 0.20), PS)
    kit.add(slab_xy(poly_profile(oct_pts(1.05, 0, AY), 0.03, arc=2), 0.20, 0.23), PS)
    Vh = oct_pts(1.0, 0, AY)
    for k in range(8):
        a, b = Vh[k], Vh[(k + 1) % 8]
        for t in (0.25, 0.75):
            p = a + (b - a) * t
            kit.hw('hex_s', (p[0], p[1], 0.23), (0, 0, 1), DS)
    for k in range(8):           # radial ribs toward the vertices
        ang = -math.pi / 2 - math.pi / 8 + TAU * k / 8
        c = np.array([0, AY]) + 0.66 * np.array([math.cos(ang), math.sin(ang)])
        kit.obox((0.66, 0.05, 0.07), PS, T(c[0], c[1], 0.265) @ Rz(ang), r=0.006)
    for k in range(8):           # locking dogs into the frame at the edge midpoints
        ang = -math.pi / 2 + TAU * k / 8
        dvec = np.array([math.cos(ang), math.sin(ang)])
        c = np.array([0, AY]) + 1.12 * dvec
        kit.obox((0.36, 0.075, 0.075), CR if k % 2 else BS, T(c[0], c[1], 0.255) @ Rz(ang), r=0.01)
        g = np.array([0, AY]) + 0.98 * dvec
        kit.obox((0.13, 0.15, 0.06), DS, T(g[0], g[1], 0.26) @ Rz(ang), r=0.008)
        for o in (-0.055, 0.055):
            pp = g + o * np.array([-dvec[1], dvec[0]])
            kit.hw('hex_s', (pp[0], pp[1], 0.29), (0, 0, 1), BS)
    # hub, wheel, viewport
    kit.lathe([(0.0, 0.0), (0.31, 0.0), (0.31, 0.05), (0.24, 0.09), (0.24, 0.15), (0.1, 0.17), (0.0, 0.17)], DS, 24,
              M=T(0, AY, 0.23) @ Rx(math.pi / 2))
    kit.tube([(0, AY, 0.38), (0, AY, 0.47)], 0.03, BS, n=10, cap1=True, max_len=0)
    wheel(kit, (0.0, AY, 0.46), (0, 0, 1), 0.42, RED)
    vy = AY + 0.72
    kit.lathe([(0.11, 0.0), (0.17, 0.0), (0.17, 0.035), (0.125, 0.05), (0.11, 0.045), (0.11, 0.0)], BS, 20,
              M=T(0, vy, 0.23) @ Rx(math.pi / 2))
    kit.lathe([(0.0, 0.0), (0.112, 0.0), (0.112, 0.003), (0.0, 0.003)], DS, 20, M=T(0, vy, 0.23) @ Rx(math.pi / 2))
    kit.lathe([(0.0, 0.0), (0.112, 0.0), (0.112, 0.008), (0.0, 0.008)], GL, 20, M=T(0, vy, 0.236) @ Rx(math.pi / 2))
    for k in range(6):
        a = TAU * k / 6
        kit.hw('screw', (0.145 * math.cos(a), vy + 0.145 * math.sin(a), 0.265), (0, 0, 1), BS)
    # hinge (+x side): knuckles, pin, arms
    for (y0, y1) in ((0.72, 1.06), (2.04, 2.38)):
        kit.tube([(1.44, y0, 0.38), (1.44, y1, 0.38)], 0.085, DS, n=16, cap0=True, cap1=True, max_len=0)
        kit.box((0.86, y0 + 0.05, 0.20), (1.40, y1 - 0.05, 0.31), PS, r=0.012)
        kit.box((1.30, y0 + 0.02, 0.24), (1.62, y1 - 0.02, 0.33), DS, r=0.012)
        kit.bolt_row((0.92, (y0 + y1) / 2, 0.31), (1.32, (y0 + y1) / 2, 0.31), 4, (0, 0, 1), 'hex', DS)
    kit.tube([(1.44, 0.66, 0.38), (1.44, 2.44, 0.38)], 0.032, CR, n=10, cap0=True, cap1=True, max_len=0)
    hose(kit, [(1.52, 1.1, 0.42), (1.66, 0.9, 0.40), (1.66, 0.3, 0.30), (1.66, 0.0, 0.30)], 0.016)
    # amber warning lamps, gauge, data plate, step
    for s in (-1, 1):
        lamp_socket(kit, (s * 1.24, 2.83, 0.24), (0, 0, 1), r=0.08, depth=0.07, lens=EA)
    kit.lathe([(0.0, 0.0), (0.075, 0.0), (0.075, 0.04), (0.065, 0.05), (0.0, 0.05)], BS, 16, M=T(-1.25, 0.32, 0.24) @ Rx(math.pi / 2))
    kit.lathe([(0.0, 0.0), (0.06, 0.0), (0.06, 0.004), (0.0, 0.004)], GL, 16, M=T(-1.25, 0.32, 0.29) @ Rx(math.pi / 2))
    kit.box((1.02, 0.22, 0.24), (1.46, 0.42, 0.248), BS, r=0.003)
    for xx in (1.05, 1.43):
        kit.hw('rivet_s', (xx, 0.32, 0.248), (0, 0, 1), BS)
    kit.box((-0.72, 0.0, 0.30), (0.72, 0.11, 0.62), DP, r=0.008)
    kit.box((-0.72, 0.0, 0.58), (0.72, 0.115, 0.64), HZ, r=0.006)
    for s in (-1, 1):
        kit.box((s * 0.72 - 0.03, 0.0, 0.30), (s * 0.72 + 0.03, 0.12, 0.64), DS, r=0.006)
    kit.col_box((-1.78, 0.0, -0.02), (1.78, 3.28, 0.32))
    kit.col_box((-0.72, 0.0, 0.32), (0.72, 0.115, 0.64))
    return kit
