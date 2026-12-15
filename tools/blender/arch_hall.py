"""THRENODY -- Smelting Bay hall pieces (kit_hall.glb). G-space (three.js axes), Y up.

hall_wall_10m / _door / _window : 10 m wide (x -5..5), 40 m tall (y 0..40), origin at the bottom centre, interior face
    toward local +Z. Everything behind the plating stays within z >= -0.1 (the junction room's -X wall sits right
    behind the window variant). Half ribs at |x| 4..5 form a 2 m rib at every joint; the corbels at y 35.2..37.2 on
    each rib take the hall_truss_40m ends. Opening of _door: |x| <= 1.52, y 24..27.02 (catwalk deck at y 24) with a
    heavy surround (z 0..0.42) that envelops the corr_rib at the joint; opening of _window: |x| < 4, y 25..28 (the
    ribs are its jambs), glass at z 0.08, mullions at x = +-1.3 (aligned with junction_room's).
hall_pillar         : 3 x 3 x 40 m column, origin bottom centre; between y 23.5 and 26.5 nothing exceeds 1.8 m from the
    axis (catwalks pass 2 m from the faces).
hall_pit_floor_10m  : 10 x 10 m abyss floor tile, top at y = 0, origin at the tile centre; tiles seamlessly.
hall_truss_40m      : roof truss spanning local z -20..20, chords at y +-1.1, origin at its centre.
hall_ledge_12m      : cantilever ledge, 12 m along x (centred), 5 m deep along +z from the wall face at z = 0, deck top
    y = 0; rail trenches at z 0.08..0.72 / 4.28..4.92 (0.78 deep) take the arm_rail beams flush with the deck.
"""
from arch_parts import *
from arch_catwalk import handrail, ibeam, RAIL_H

HW, HH = 5.0, 40.0
RIB = 4.0                    # rib inner edge |x|
BELT1 = (14.4, 15.0)         # lower belt girder (below the ledge wall plates; the arm carriage uses y 20..22)
BELT2 = (36.0, 37.2)         # capital belt
DOOR = (1.52, 24.0, 27.02)   # half width, sill, soffit
WIN = (4.0, 25.0, 28.0)
WIN_MULL = (-1.3, 1.3)


def rect_holes(r, holes):
    """Split rectangle r = (x0, x1, y0, y1) minus holes (column decomposition)."""
    x0, x1, y0, y1 = r
    hs = [h for h in holes if h[0] < x1 and h[1] > x0 and h[2] < y1 and h[3] > y0]
    if not hs: return [r]
    xs = sorted(set([x0, x1] + [min(max(h[0], x0), x1) for h in hs] + [min(max(h[1], x0), x1) for h in hs]))
    out = []
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a < 1e-4: continue
        cuts = [(max(h[2], y0), min(h[3], y1)) for h in hs if h[0] <= a + 1e-9 and h[1] >= b - 1e-9]
        ys = sorted(set([y0, y1] + [c for cc in cuts for c in cc]))
        for c, d in zip(ys[:-1], ys[1:]):
            m = (c + d) / 2
            if d - c > 1e-4 and not any(cc[0] <= m <= cc[1] for cc in cuts): out.append((a, b, c, d))
    return out


def seg_holes(x, y0, y1, holes, w=0.0):
    """Vertical segments of a line at x minus holes."""
    segs = [(y0, y1)]
    for h in holes:
        if h[0] - w < x < h[1] + w:
            nxt = []
            for (a, b) in segs:
                if h[3] <= a or h[2] >= b: nxt.append((a, b)); continue
                if h[2] > a: nxt.append((a, h[2]))
                if h[3] < b: nxt.append((h[3], b))
            segs = nxt
    return [s for s in segs if s[1] - s[0] > 0.05]


def plate(kit, x0, x1, y0, y1, z0, z1, mat=PS, r=0.008, cell=1.2):
    kit.box((x0, y0, z0), (x1, y1, z1), mat, r=r, support=0, cell=cell, drop=('-z',))


# ============================================================================================ wall
def hall_wall(name='hall_wall_10m', variant='plain', seed=601):
    kit = Kit(name, seed)
    rng = kit.rng
    holes, guards = [], []        # holes: openings through everything; guards: areas kept clear of plating/detail
    if variant == 'door':
        hw_, y0, y1 = DOOR
        holes.append((-hw_, hw_, y0, y1))
        guards.append((-2.32, 2.32, y0, y1 + 1.4))
    elif variant == 'window':
        hw_, y0, y1 = WIN
        holes.append((-hw_, hw_, y0, y1))
        guards.append((-hw_, hw_, y0 - 0.45, y1 + 0.5))
    # back skin + main plating ----------------------------------------------------------------------------------------
    for r in rect_holes((-HW, HW, 0.0, HH), holes):
        kit.box((r[0], r[2], -0.1), (r[1], r[3], -0.06), DS, r=0.0, support=0, cell=4.0)
    rows = [(2.5, 6.5), (6.5, 10.5), (10.5, BELT1[0]), (BELT1[1], 18.5), (18.5, 22.0), (22.0, 25.5), (25.5, 29.0), (29.0, 32.5), (32.5, BELT2[0]),
            (BELT2[1], HH)]
    cols = [(-RIB, -2.0), (-2.0, 0.0), (0.0, 2.0), (2.0, RIB)]
    for j, (ya, yb) in enumerate(rows):
        for i, (xa, xb) in enumerate(cols):
            for r in rect_holes((xa + 0.006, xb - 0.006, ya + 0.006, yb - 0.006), guards + holes):
                mat = DS if rng.random() < 0.16 else PS
                plate(kit, r[0], r[1], r[2], r[3], -0.06, 0.0, mat)
                if rng.random() < 0.42 and r[1] - r[0] > 1.2 and r[3] - r[2] > 1.5:     # raised doubler plate + corner bolts
                    a, b, c, d = r[0] + 0.25, r[1] - 0.25, r[2] + 0.35, r[3] - 0.35
                    plate(kit, a, b, c, d, 0.0, 0.03, PS, r=0.006)
                    for (xx, yy) in ((a + 0.07, c + 0.07), (b - 0.07, c + 0.07), (a + 0.07, d - 0.07), (b - 0.07, d - 0.07)):
                        kit.hw('hex_s', (xx, yy, 0.03), (0, 0, 1), DS)
    # vertical T-stiffeners on the panel seams
    for x in (-2.0, 0.0, 2.0):
        for (ya, yb) in ((2.5, BELT1[0]), (BELT1[1], BELT2[0]), (BELT2[1], HH)):
            for (a, b) in seg_holes(x, ya, yb, guards + holes, w=0.1):
                kit.box((x - 0.012, a, 0.0), (x + 0.012, b, 0.14), DS, r=0.0, support=0, cell=4.0)
                kit.box((x - 0.09, a, 0.14), (x + 0.09, b, 0.165), DS, r=0.006, support=0, cell=4.0)
                n = max(2, int((b - a) / 1.2))
                kit.bolt_row((x, a + 0.2, 0.165), (x, b - 0.2, 0.165), n, (0, 0, 1), 'rivet_s', DS)
    # base plinth -------------------------------------------------------------------------------------------------------
    kit.box((-HW, 0.0, 0.0), (HW, 2.2, 0.42), DS, r=0.01, support=0, cell=2.0, drop=('-z', '-y'))
    kit.add(Part(*_wedge(-HW, HW, 2.2, 2.5, 0.42)), DS)
    kit.box((-HW, 1.62, 0.42), (HW, 1.92, 0.44), HZ, r=0.0, support=0, cell=2.0)
    for x in np.arange(-4.5, 4.6, 1.0):
        kit.hw('hex_l', (x, 0.9, 0.42), (0, 0, 1), DS)
        kit.box((x - 0.04, 0.0, 0.42), (x + 0.04, 1.5, 0.48), DS, r=0.004)
    # drainage slots in the plinth
    for x in (-3.0, 0.5, 3.4):
        kit.box((x - 0.35, 0.0, 0.43), (x + 0.35, 0.18, 0.46), BS, r=0.004)
        for k in range(5):
            kit.box((x - 0.3 + k * 0.15, 0.02, 0.46), (x - 0.27 + k * 0.15, 0.16, 0.47), DS, r=0.0, support=0)
    # belts --------------------------------------------------------------------------------------------------------------
    ibeam_x(kit, -RIB, RIB, BELT1[1], 0.6, 0.5)
    ibeam_x(kit, -RIB, RIB, BELT2[1], 1.2, 0.62)
    for x in np.linspace(-3.6, 3.6, 9):
        kit.box((x - 0.01, BELT2[0] + 0.03, 0.02), (x + 0.01, BELT2[1] - 0.03, 0.6), DS, r=0.0, support=0)   # web stiffeners
    # ribs (half ribs at both edges; the joint shows one 2 m rib) ------------------------------------------------------
    for s in (-1, 1):
        rib_half(kit, s, holes)
    # services --------------------------------------------------------------------------------------------------------
    pipe_v(kit, -3.35, 0.5, BELT1[0] - 0.5, 0.2, RS, holes + guards)
    pipe_v(kit, -2.75, 0.5, BELT1[0] - 0.5, 0.12, PS, holes + guards)
    if variant != 'window':
        pipe_v(kit, 3.05, 22.4, 35.6, 0.2, RS, holes + guards)          # starts above the arm carriage band (y 20..22)
        pipe_v(kit, 2.55, 22.4, 35.6, 0.1, RED, holes + guards)
    else:
        pipe_v(kit, 3.05, 28.8, 35.6, 0.2, RS, holes + guards)
    cable_ladder(kit, 3.45, 2.6, BELT1[0] - 0.4)
    cable_ladder(kit, -3.45, 22.4, 35.8) if variant != 'window' else cable_ladder(kit, -3.45, 28.8, 35.8)
    big_louvre(kit, -3.75, -2.15, 31.0, 32.8)
    service_ledge(kit, -3.96, 3.96, 12.0)
    if variant in ('plain', 'door'):
        booth(kit, -1.45, 1.45, 30.4, 32.4)
    if variant == 'door':
        door_surround(kit)
    if variant == 'window':
        hall_window(kit)
    # top: ceiling junction cornice + roof deck edge
    kit.box((-HW, HH - 0.5, 0.0), (HW, HH, 0.7), DS, r=0.01, support=0, cell=2.0)
    kit.box((-HW, HH - 0.56, 0.6), (HW, HH - 0.5, 0.74), DS, r=0.006, support=0, cell=2.0)
    # collision: plating minus openings + ribs + plinth
    for r in rect_holes((-HW, HW, 0.0, HH), holes):
        kit.col_box((r[0], r[2], -0.1), (r[1], r[3], 0.06))
    kit.col_box((-HW, 0.0, 0.0), (HW, 2.2, 0.42))
    for s in (-1, 1):
        for (a, b) in seg_holes(s * 4.5, 0.0, HH, holes, w=0.6):
            kit.col_box((s * RIB, a, 0.0), (s * HW, b, 0.34))
    if variant == 'window':
        kit.col_box((-WIN[0], WIN[1], 0.0), (WIN[0], WIN[2], 0.1))
    return kit


def _wedge(x0, x1, y0, y1, d):
    """Chamfer prism on top of the plinth: from (y0, z=d) up to (y1, z=0) across x0..x1."""
    V = np.array([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y0, d), (x0, y0, d), (x0, y1, 0.0), (x1, y1, 0.0)], float)
    loops = [3, 2, 5, 4, 0, 4, 5, 1, 0, 3, 4, 1, 5, 2, 0, 1, 2, 3]
    sizes = [4, 4, 3, 3, 4]
    p = Part(V, loops, sizes)
    n = face_normals(p)
    if n[0][2] < 0: p.flip()
    return p.V, p.loops, p.sizes


def ibeam_x(kit, x0, x1, y_top, depth, dep):
    """I-girder along x on the wall face: top at y_top, projecting dep in z."""
    t = 0.04
    kit.box((x0, y_top - t, 0.0), (x1, y_top, dep), DS, r=0.006, support=0, cell=2.0)
    kit.box((x0, y_top - depth, 0.0), (x1, y_top - depth + t, dep), DS, r=0.006, support=0, cell=2.0)
    kit.box((x0, y_top - depth + t, 0.0), (x1, y_top - t, 0.03), DS, r=0.0, support=0, cell=2.0)
    kit.box((x0, y_top - depth + t, dep * 0.5 - 0.012), (x1, y_top - t, dep * 0.5 + 0.012), DS, r=0.0, support=0, cell=2.0)
    for x in np.arange(x0 + 0.4, x1 - 0.2, 0.8):
        kit.box((x - 0.008, y_top - depth + t, 0.03), (x + 0.008, y_top - t, dep - 0.02), DS, r=0.0, support=0)
    kit.bolt_row((x0 + 0.2, y_top, dep - 0.08), (x1 - 0.2, y_top, dep - 0.08), int((x1 - x0) / 0.5), (0, 1, 0), 'hex_s', DS)


def rib_half(kit, s, holes):
    """Half of the joint rib on the edge s (+1: x 4..5). Base plate, box core, edge flange, battens, rivets, corbel."""
    xa, xb = s * RIB, s * HW
    lo, hi = min(xa, xb), max(xa, xb)
    core_lo, core_hi = (4.3, 5.0) if s > 0 else (-5.0, -4.3)
    for (a, b) in seg_holes((lo + hi) / 2, 0.0, HH, holes, w=0.6):
        kit.box((lo, a, 0.0), (hi, b, 0.12), PS, r=0.008, support=0, cell=4.0, drop=('+x',) if s > 0 else ('-x',))
        kit.box((core_lo, a, 0.12), (core_hi, b, 0.32), DS, r=0.01, support=0, cell=4.0, drop=('+x',) if s > 0 else ('-x',))
        fx = (RIB, RIB + 0.04) if s > 0 else (-RIB - 0.04, -RIB)
        kit.box((fx[0], a, 0.0), (fx[1], b, 0.22), DS, r=0.006, support=0, cell=4.0)
        for yy in np.arange(a + 1.2, b - 0.3, 2.5):
            kit.box((core_lo, yy - 0.12, 0.32), (core_hi, yy + 0.12, 0.345), PS, r=0.004, drop=('+x',) if s > 0 else ('-x',))
            for k in (-1, 1):
                kit.hw('hex_s', ((core_lo + core_hi) / 2 + k * 0.2, yy, 0.345), (0, 0, 1), DS)
        n = int((b - a) / 0.55)
        kit.bolt_row((s * (RIB + 0.12), a + 0.3, 0.12), (s * (RIB + 0.12), b - 0.3, 0.12), n, (0, 0, 1), 'rivet_s', DS)
    # hazard band at the catwalk level (y 22.8..23.4) and at the plinth
    hz_lo, hz_hi = (4.29, 5.0) if s > 0 else (-5.0, -4.29)
    kit.box((hz_lo, 22.8, 0.12), (hz_hi, 23.4, 0.335), HZ, r=0.004, drop=('+x', '-z') if s > 0 else ('-x', '-z'))
    # corbel (truss bearing) on the capital belt
    poly = [(0.32, 35.2), (1.3, 36.7), (1.3, 37.2), (0.32, 37.2)]          # (z, y)
    kit.add(slab_xy(poly, -core_hi, -core_lo).xf(Ry(-math.pi / 2)), DS)
    kit.box((core_lo, 37.2, 0.3), (core_hi, 37.26, 1.32), PS, r=0.004, drop=('+x',) if s > 0 else ('-x',))
    for zz in (0.6, 1.1):
        kit.hw('hex_l', ((core_lo + core_hi) / 2, 37.26, zz), (0, 1, 0), DS)


def pipe_v(kit, x, y0, y1, r, mat, guards):
    z = 0.2 + r
    for (a, b) in seg_holes(x, y0, y1, guards, w=r + 0.1):
        # elbows back into the wall at both ends
        P = [(x, a, -0.05), (x, a, z), (x, b, z), (x, b, -0.05)]
        kit.tube(P, r, mat, n=12, fillet=min(0.25, z * 0.6), fseg=4, max_len=1.5)
        for yy in np.arange(a + 1.6, b - 0.6, 4.0):
            flange(kit, (x, yy, z), (0, 1, 0), r, PS if mat != PS else DS, 6)
        for yy in np.arange(a + 2.2, b - 0.8, 3.6):
            kit.box((x - r - 0.06, yy - 0.04, 0.0), (x + r + 0.06, yy + 0.04, 0.06), DS, r=0.004)
            kit.tube([(x - r - 0.02, yy, 0.03), (x - r - 0.02, yy, z), (x, yy, z + r + 0.02), (x + r + 0.02, yy, z), (x + r + 0.02, yy, 0.03)],
                     0.012, BS, n=6, max_len=0)


def cable_ladder(kit, x, y0, y1, w=0.4):
    for s in (-1, 1):
        kit.box((x + s * w / 2 - 0.006, y0, 0.06), (x + s * w / 2 + 0.006, y1, 0.16), BS, r=0.0, support=0, cell=4.0)
    for yy in np.arange(y0 + 0.15, y1, 0.3):
        kit.box((x - w / 2, yy - 0.01, 0.06), (x + w / 2, yy + 0.01, 0.08), BS, r=0.0, support=0)
    rng = random.Random(int(x * 100 + y0))
    for k in range(5):
        xx = x - w / 2 + 0.05 + k * (w - 0.1) / 4
        rr = 0.014 + 0.008 * (k % 2)
        P = [(xx, y0, 0.08 + rr)] + [(xx + rng.uniform(-0.012, 0.012), yy, 0.08 + rr) for yy in np.linspace(y0 + 1.5, y1 - 1.5, 4)] + [(xx, y1, 0.08 + rr)]
        kit.tube(catmull(P, 3), rr, (RB, RED, RB, BS, RB)[k], n=6, max_len=0)


def big_louvre(kit, x0, x1, y0, y1):
    kit.box((x0 - 0.1, y0 - 0.1, 0.0), (x1 + 0.1, y1 + 0.1, 0.12), DS, r=0.01)
    n = int((y1 - y0) / 0.12)
    for k in range(n):
        yc = y0 + (k + 0.5) * (y1 - y0) / n
        kit.obox((x1 - x0, 0.006, 0.16), BS, T((x0 + x1) / 2, yc, 0.2) @ Rx(0.75), r=0.0, support=0, cell=0)
    for (a, b) in (((x0 - 0.12, y0 - 0.12), (x1 + 0.12, y0)), ((x0 - 0.12, y1), (x1 + 0.12, y1 + 0.12)), ((x0 - 0.12, y0), (x0, y1)), ((x1, y0), (x1 + 0.12, y1))):
        kit.box((a[0], a[1], 0.12), (b[0], b[1], 0.28), PS, r=0.008)
    for xx in np.linspace(x0, x1, 3)[1:-1]:
        kit.box((xx - 0.02, y0, 0.12), (xx + 0.02, y1, 0.26), PS, r=0.004)


def service_ledge(kit, x0, x1, y, dep=0.8):
    """Narrow maintenance ledge: grating, edge channel, brackets, single guard rail."""
    with kit.at(T(0, y, 0)):
        kit.add(quad((x0, -0.004, 0.0), (x0, -0.004, dep), (x1, -0.004, dep), (x1, -0.004, 0.0)), GR)
        kit.box((x0, -0.16, dep - 0.012), (x1, 0.0, dep), DS, r=0.003, support=0, cell=4.0)
        kit.box((x0, -0.16, 0.0), (x1, -0.004, 0.012), DS, r=0.0, support=0, cell=4.0)
        for xx in np.arange(x0 + 0.1, x1, 0.25):
            kit.box((xx - 0.004, -0.04, 0.012), (xx + 0.004, -0.006, dep - 0.012), BS, r=0.0, support=0)
        for xx in np.linspace(x0 + 0.3, x1 - 0.3, 5):
            kit.add(slab_xy([(0.0, -0.16), (0.0, -0.9), (dep - 0.05, -0.16)], -(xx + 0.012), -(xx - 0.012)).xf(Ry(-math.pi / 2)), DS)
            kit.tube([(xx, 0.0, dep - 0.03), (xx, 1.0, dep - 0.03)], 0.02, PS, n=8, cap1=True, max_len=0)
        kit.tube([(x0, 1.0, dep - 0.03), (x1, 1.0, dep - 0.03)], 0.022, HZ, n=8, cap0=True, cap1=True, max_len=1.0)
        kit.tube([(x0, 0.5, dep - 0.03), (x1, 0.5, dep - 0.03)], 0.016, PS, n=8, cap0=True, cap1=True, max_len=1.0)


WB = 'M_WindowBacklight'      # booth room backlight (engine recipe: dim warm grey, per-window variation incl. dark)


def booth(kit, x0, x1, y0, y1, dep=1.4):
    """Control booth hung on the wall: box shell, roof lip, brackets, one window band (wy0..wy1) split by a single slim
    centre post, glass at z dep-0.07, and a 0.9 m deep lit room behind it (its ceiling rises behind the window head so
    steep views from the catwalks still see lit rear wall): dark rear wall carrying a backlit panel
    (M_WindowBacklight) and a small screen, with silhouettes between backlight and glass (desk with two monitor backs,
    tall cabinet, chair back, hanging lamp and a sagging cable) so at distance it reads as a lit control-room slot."""
    wy0, wy1 = y0 + 0.75, y1 - 0.35
    xm = (x0 + x1) / 2
    ix0, ix1, zb, zg = x0 + 0.06, x1 - 0.06, 0.42, dep - 0.12          # room interior x, rear wall face, frame back
    yr = y1 - 0.1                                                      # room ceiling: rises behind the window head
    kit.box((x0, y0, 0.0), (x1, wy0, dep), PS, r=0.02, cell=1.0)                                         # sill box
    kit.box((x0, wy1, zg), (x1, y1, dep), PS, r=0.02, cell=1.0)                                          # window head
    kit.box((x0, y1 - 0.06, 0.0), (x1, y1, zg + 0.01), PS, r=0.01, cell=1.0)                             # roof slab
    kit.box((x0 - 0.06, y1, -0.0), (x1 + 0.06, y1 + 0.08, dep + 0.12), DS, r=0.01)
    for (yy, n) in ((wy0 - 0.08, 12), (y1 - 0.06, 12)):
        kit.bolt_row((x0 + 0.12, yy, dep), (x1 - 0.12, yy, dep), n, (0, 0, 1), 'hex_s', DS)
    # window frame: shell edge posts + one 40 mm centre post; side walls of the room
    for (a, b, r) in ((x0, ix0, 0.008), (ix1, x1, 0.008), (xm - 0.02, xm + 0.02, 0.004)):
        kit.box((a, wy0, zg), (b, wy1, dep), PS, r=r)
    for (sx, xx) in ((-1, x0), (1, x1)):
        kit.box((xx - 0.06 if sx > 0 else xx, wy0, 0.0), (xx if sx > 0 else xx + 0.06, y1 - 0.06, zg), PS, r=0.006)
    for (a, b) in ((ix0, xm - 0.02), (xm + 0.02, ix1)):
        kit.box((a, wy0, dep - 0.07), (b, wy1, dep - 0.058), GL, r=0.0, support=0, cell=0)
    # room shell: dark rear wall with an inset backlit panel, sill floor, soffit
    kit.box((ix0, wy0, zb - 0.04), (ix1, y1 - 0.06, zb), DS, r=0.0, support=0, cell=0)
    kit.box((ix0 + 0.07, wy0 + 0.06, zb), (ix1 - 0.07, yr - 0.06, zb + 0.005), WB, r=0.0, support=0, cell=0)
    kit.box((ix0, wy0, zb), (ix1, wy0 + 0.04, zg), DS, r=0.0, support=0)
    kit.box((ix0, yr, zb), (ix1, y1 - 0.06, zg), DS, r=0.0, support=0)
    # small wall screen on the rear wall (left)
    sx0, sx1, sy0, sy1 = ix0 + 0.22, ix0 + 0.66, wy0 + 0.4, wy0 + 0.68
    kit.box((sx0 - 0.03, sy0 - 0.03, zb + 0.005), (sx1 + 0.03, sy1 + 0.03, zb + 0.035), DS, r=0.004)
    screen_quad(kit, ((sx0 + sx1) / 2, (sy0 + sy1) / 2, zb + 0.036), sx1 - sx0, sy1 - sy0)
    # silhouettes: tall cabinet (right), chair back, desk under the window with two monitor backs
    kit.box((ix1 - 0.5, wy0, zb + 0.02), (ix1 - 0.08, yr - 0.03, zb + 0.36), DS, r=0.008)
    kit.box((ix1 - 0.47, wy0 + 0.1, zb + 0.36), (ix1 - 0.11, yr - 0.12, zb + 0.37), DS, r=0.003)
    kit.box((xm + 0.12, wy0, zb + 0.16), (xm + 0.52, wy0 + 0.36, zb + 0.2), DS, r=0.01)                 # chair back
    dz0, dz1, dx0, dx1 = zb + 0.38, zg - 0.04, ix0 + 0.12, xm + 0.62
    kit.add(slab_xy([(dz0, wy0), (dz1, wy0), (dz1, wy0 + 0.2), (dz0, wy0 + 0.1)], -dx1, -dx0).xf(Ry(-math.pi / 2)), DS)
    for mx in (dx0 + 0.35, dx0 + 0.85):
        kit.box((mx - 0.2, wy0 + 0.16, dz0 + 0.12), (mx + 0.2, wy0 + 0.42, dz0 + 0.16), DS, r=0.006)
        kit.box((mx - 0.03, wy0 + 0.1, dz0 + 0.13), (mx + 0.03, wy0 + 0.17, dz0 + 0.15), DS, r=0.003)
    # hanging lamp (dark shade) and a cable sagging from the soffit
    lx, ly, lz = xm - 0.35, wy1 - 0.1, dz0 + 0.1                                                          # shade top
    kit.tube([(lx, yr, lz), (lx, ly - 0.005, lz)], 0.006, BS, n=6, max_len=0)
    kit.lathe([(0.0, -0.01), (0.035, -0.01), (0.105, -0.105), (0.11, -0.1), (0.04, 0.0), (0.0, 0.0)], DS, 14, M=T(lx, ly, lz))
    kit.tube(catmull([(ix0 + 0.15, yr, zb + 0.25), (ix0 + 0.4, wy1 - 0.22, zb + 0.32), (ix0 + 0.75, wy1 - 0.3, zb + 0.36),
                      (ix0 + 1.05, wy1 - 0.08, zb + 0.4), (ix0 + 1.2, yr, zb + 0.42)], 5), 0.013, RB, n=6, max_len=0)
    # hangers under the booth + feed conduit down the wall
    for xx in (x0 + 0.3, x1 - 0.3):
        kit.add(slab_xy([(0.0, 0.0), (0.0, -1.6), (dep - 0.1, 0.0)], -(xx + 0.03), -(xx - 0.03)).xf(T(0, y0, 0) @ Ry(-math.pi / 2)), DS)
    kit.tube([(x0 - 0.2, y0 + 0.4, dep * 0.5), (x0 - 0.2, y0 - 3.0, dep * 0.5), (x0 - 0.2, y0 - 3.4, 0.0)], 0.03, BS, n=8, fillet=0.2, max_len=0)


def door_surround(kit):
    hw_, y0, y1 = DOOR
    e, dep = 0.012, 0.42
    a0, a1, yt = -hw_ - e, hw_ + e, y1 + 1.38
    for (p, q) in ((-2.32, a0), (a1, 2.32)):
        kit.box((p, y0, 0.0), (q, yt, dep), PS, r=0.014, cell=1.0)
        kit.box((p + 0.05, y0, dep), (q - 0.05, y0 + 1.3, dep + 0.012), HZ, r=0.004)
        kit.bolt_row(((p + q) / 2, y0 + 1.5, dep), ((p + q) / 2, yt - 0.2, dep), 8, (0, 0, 1), 'hex', DS)
    kit.box((a0, y1 + e, 0.0), (a1, yt, dep), PS, r=0.014, cell=1.0)
    kit.box((a0 + 0.1, y1 + 0.18, dep), (a1 - 0.1, y1 + 0.4, dep + 0.014), HZ, r=0.004)
    kit.box((-hw_, y0, -0.1), (hw_, y0 + 0.012, 0.0), DP, r=0.002, support=0, drop=('-y',))                # threshold
    lamp_socket(kit, (0.0, yt - 0.45, dep), (0, 0, 1), r=0.09, depth=0.07, lens=ER)
    for s in (-1, 1):
        kit.box((s * 2.32, y0 - 0.6, 0.0), (s * 1.9, y0, 0.5), DS, r=0.01)                                  # landing brackets
    kit.col_box((-2.32, y0, 0.0), (a0, yt, dep)); kit.col_box((a1, y0, 0.0), (2.32, yt, dep)); kit.col_box((a0, y1 + e, 0.0), (a1, yt, dep))


def hall_window(kit):
    hw_, y0, y1 = WIN
    kit.box((-hw_, y0 - 0.45, 0.0), (hw_, y0, 0.56), PS, r=0.014, cell=1.0)                              # sill beam
    kit.box((-hw_, y0 - 0.03, 0.5), (hw_, y0 + 0.004, 0.58), HZ, r=0.006)
    kit.box((-hw_, y1, 0.0), (hw_, y1 + 0.5, 0.5), PS, r=0.014, cell=1.0)                                # header
    kit.bolt_row((-hw_ + 0.2, y1 + 0.25, 0.5), (hw_ - 0.2, y1 + 0.25, 0.5), 18, (0, 0, 1), 'hex', DS)
    kit.bolt_row((-hw_ + 0.2, y0 - 0.25, 0.56), (hw_ - 0.2, y0 - 0.25, 0.56), 18, (0, 0, 1), 'hex', DS)
    kit.box((-hw_, y0, 0.08), (hw_, y1, 0.092), GL, r=0.0, support=0, cell=0)
    for (a, b) in (((-hw_, y0), (hw_, y0 + 0.04)), ((-hw_, y1 - 0.04), (hw_, y1)), ((-hw_, y0), (-hw_ + 0.04, y1)), ((hw_ - 0.04, y0), (hw_, y1))):
        kit.box((a[0], a[1], 0.05), (b[0], b[1], 0.08), RB, r=0.004)
        kit.box((a[0], a[1], 0.092), (b[0], b[1], 0.12), RB, r=0.004)
    for x in WIN_MULL:
        kit.box((x - 0.08, y0, 0.0), (x + 0.08, y1, 0.32), PS, r=0.012)
        kit.bolt_row((x, y0 + 0.2, 0.32), (x, y1 - 0.2, 0.32), 5, (0, 0, 1), 'hex', DS)
    for s in (-1, 1):                                                                                   # storm shutter guides
        kit.box((s * (hw_ - 0.18), y0, 0.32), (s * (hw_ - 0.04), y1 + 0.5, 0.42), DS, r=0.006)
    kit.box((-hw_, y1 + 0.5, 0.0), (hw_, y1 + 0.95, 0.62), DS, r=0.02, cell=1.0)                         # shutter housing
    for x in np.linspace(-hw_ + 0.5, hw_ - 0.5, 7):
        kit.box((x - 0.15, y1 + 0.6, 0.62), (x + 0.15, y1 + 0.85, 0.64), HZ if x == 0 else PS, r=0.004)


# ============================================================================================ pillar
def hall_pillar(name='hall_pillar', seed=611):
    """3 x 3 x 40 m built-up column (origin bottom centre). Plinth 4.2 m (y < 1.4), capital flares above y 35.
    Between y 23.5 and 26.5 every part stays within 1.75 m of the axis."""
    kit = Kit(name, seed)
    C = 1.5
    kit.box((-1.32, 1.4, -1.32), (1.32, 35.0, 1.32), DS, r=0.02, support=0, cell=4.0)                   # core box
    for sx in (-1, 1):                                                                                  # corner angles
        for sz in (-1, 1):
            x0, x1 = sorted((sx * C, sx * (C - 0.42))); z0, z1 = sorted((sz * C, sz * (C - 0.05)))
            kit.box((x0, 1.4, z0), (x1, 35.0, z1), PS, r=0.008, support=0, cell=4.0)
            x0, x1 = sorted((sx * C, sx * (C - 0.05))); z0, z1 = sorted((sz * C, sz * (C - 0.42)))
            kit.box((x0, 1.4, z0), (x1, 35.0, z1), PS, r=0.008, support=0, cell=4.0)
    for k in range(4):                                                                                 # faces: lattice + battens
        M = Ry(k * math.pi / 2)
        with kit.at(M):
            for yy in np.arange(3.0, 34.5, 4.0):
                kit.box((-C + 0.05, yy - 0.2, C - 0.05), (C - 0.05, yy + 0.2, C + 0.02), PS, r=0.006)
                for xx in (-1.1, -0.37, 0.37, 1.1):
                    kit.hw('hex_s', (xx, yy, C + 0.02), (0, 0, 1), DS)
            for yy in np.arange(3.2, 31.0, 4.0):
                for (a, b) in (((-1.0, yy), (1.0, yy + 3.6)), ((1.0, yy), (-1.0, yy + 3.6))):
                    d = np.array([b[0] - a[0], b[1] - a[1]]); L = float(np.hypot(*d)); ang = math.atan2(d[1], d[0])
                    kit.obox((L, 0.12, 0.025), DS, T((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, C - 0.02) @ Rz(ang), r=0.004, support=0, cell=0)
            kit.box((-0.06, 1.4, C - 0.05), (0.06, 35.0, C + 0.12), DS, r=0.006, support=0, cell=4.0)  # centre stiffener (1.62)
            kit.box((-0.6, 22.9, C), (0.6, 23.5, C + 0.13), HZ, r=0.006)                                # catwalk-level band
            for yy in (24.5, 25.3):
                kit.bolt_row((-1.2, yy, C), (1.2, yy, C), 7, (0, 0, 1), 'rivet', DS)
    # plinth
    kit.box((-2.1, 0.0, -2.1), (2.1, 1.0, 2.1), DS, r=0.02, cell=1.0)
    kit.add(slab_xy([(-2.1, 1.0), (2.1, 1.0), (1.6, 1.4), (-1.6, 1.4)], -2.1, 2.1), DS)
    kit.add(slab_xy([(-2.1, 1.0), (2.1, 1.0), (1.6, 1.4), (-1.6, 1.4)], -2.1, 2.1).xf(Ry(math.pi / 2)), DS)
    kit.box((-2.12, 0.55, -2.12), (2.12, 0.85, 2.12), HZ, r=0.006)
    for k in range(4):
        with kit.at(Ry(k * math.pi / 2)):
            for xx in (-1.6, -0.8, 0.0, 0.8, 1.6):
                kit.hw('hex_l', (xx, 1.0, 1.85), (0, 1, 0), DS)
            for xx in (-1.0, 1.0):
                kit.add(slab_xy([(0.0, 1.2), (0.0, 3.0), (0.55, 1.2)], -0.02, 0.02).xf(T(xx, 0, C) @ Ry(-math.pi / 2)), DS)
    # capital: flared knee brackets to the roof (above y 35, free to exceed the catwalk clearance)
    kit.box((-1.8, 35.0, -1.8), (1.8, 35.6, 1.8), DS, r=0.02, cell=1.0)
    kit.box((-1.6, 35.6, -1.6), (1.6, 40.0, 1.6), PS, r=0.02, cell=2.0)
    for k in range(4):
        with kit.at(Ry(k * math.pi / 2)):
            for xx in (-1.1, 1.1):
                kit.add(slab_xy([(0.0, 35.6), (0.0, 39.6), (2.6, 39.6)], -0.03, 0.03).xf(T(xx, 0, 1.6) @ Ry(-math.pi / 2)), DS)
            kit.box((-1.7, 39.6, 1.6), (1.7, 40.0, 4.2), DS, r=0.01)
    # services up one face: pipe + conduit (within 1.75 m)
    kit.tube([(0.9, 1.4, 1.6), (0.9, 35.0, 1.6)], 0.1, RS, n=14, max_len=2.0)
    kit.tube([(-0.9, 1.4, 1.6), (-0.9, 35.0, 1.6)], 0.035, BS, n=8, max_len=2.0)
    for yy in np.arange(4.0, 34.0, 3.0):
        flange(kit, (0.9, yy, 1.6), (0, 1, 0), 0.1, PS, 8)
    for yy in (24.0, 25.6):
        lamp_socket(kit, (C, yy, 0.0), (1, 0, 0), r=0.07, depth=0.06, lens=ER if yy == 24.0 else EA)
    kit.col_box((-1.55, 0.0, -1.55), (1.55, 40.0, 1.55))
    kit.col_box((-2.1, 0.0, -2.1), (2.1, 1.4, 2.1))
    return kit


# ============================================================================================ pit floor
def hall_pit_floor_10m(name='hall_pit_floor_10m', seed=621):
    """10 x 10 m abyss-floor tile (top y = 0, origin centre). Heavy deck plates on a 2.5 m grid (some sunk/tilted),
    drainage channel with grating along the -Z edge, narrow-gauge rails along x, slag crust, glowing slag cracks,
    oily puddles, scattered debris."""
    kit = Kit(name, seed)
    rng = kit.rng
    kit.box((-5.0, -0.5, -5.0), (5.0, -0.12, 5.0), DS, r=0.0, support=0, cell=5.0, drop=('-y',))
    G = 2.5
    for i in range(4):
        for j in range(4):
            x0, z0 = -5.0 + i * G, -5.0 + j * G
            if j == 0: z0 += 0.6
            x1, z1 = x0 + G, -5.0 + (j + 1) * G
            dy = rng.choice((0.0, 0.0, -0.015, -0.03, 0.0))
            tilt = rng.uniform(-0.012, 0.012) if rng.random() < 0.35 else 0.0
            M = T((x0 + x1) / 2, dy, (z0 + z1) / 2) @ Rx(tilt) @ Rz(tilt * 0.6)
            kit.add(rbox(((x1 - x0) - 0.02, 0.12, (z1 - z0) - 0.02), None, r=0.012, support=0, cell=2.5, drop=('-y',)).xf(T(0, -0.06, 0)), RS if (i + 2 * j) % 3 else DS, M)
            for (xx, zz) in ((x0 + 0.12, z0 + 0.12), (x1 - 0.12, z1 - 0.12), (x0 + 0.12, z1 - 0.12), (x1 - 0.12, z0 + 0.12)):
                if rng.random() < 0.7: kit.hw('hex_l', (xx, dy, zz), (0, 1, 0), DS)
    # drainage channel + grating along -Z edge (continuous across tiles)
    kit.box((-5.0, -0.7, -5.0), (5.0, -0.62, -4.4), DS, r=0.0, support=0, cell=5.0)
    for zz in (-5.0, -4.42):
        kit.box((-5.0, -0.62, zz), (5.0, 0.0, zz + 0.02), DS, r=0.0, support=0, cell=5.0)
    kit.add(quad((-5.0, -0.02, -4.98), (-5.0, -0.02, -4.42), (5.0, -0.02, -4.42), (5.0, -0.02, -4.98)), GR)
    for xx in np.arange(-4.75, 5.0, 0.5):
        kit.box((xx - 0.01, -0.1, -4.98), (xx + 0.01, -0.02, -4.42), BS, r=0.0, support=0)
    kit.box((-5.0, -0.6, -4.95), (5.0, -0.58, -4.47), RB, r=0.0, support=0, cell=5.0)                   # sludge in the channel
    # rails along x (continuous), sleepers
    for zr in (1.55, 2.45):
        kit.box((-5.0, 0.0, zr - 0.035), (5.0, 0.11, zr + 0.035), BS, r=0.006, support=0, cell=5.0)
        kit.box((-5.0, 0.0, zr - 0.06), (5.0, 0.02, zr + 0.06), DS, r=0.0, support=0, cell=5.0)
    for xx in np.arange(-4.6, 5.0, 0.8):
        kit.box((xx - 0.1, -0.01, 1.2), (xx + 0.1, 0.05, 2.8), DS, r=0.006)
    # slag crust: flattened lumps (low poly) in clusters
    for (cx, cz, n, rad) in ((-3.2, -2.6, 9, 1.0), (2.6, -1.2, 7, 0.8), (-0.8, 3.8, 6, 0.7), (3.9, 3.9, 5, 0.6)):
        for _ in range(n):
            a = rng.uniform(0, TAU); d = rng.uniform(0, rad)
            x, z = cx + math.cos(a) * d, cz + math.sin(a) * d
            sx, sz, sy = rng.uniform(0.18, 0.5), rng.uniform(0.18, 0.5), rng.uniform(0.04, 0.12)
            prof = [(0.0, 0.0), (1.0, 0.0), (0.92, 0.35), (0.6, 0.8), (0.0, 1.0)]
            M = T(x, -0.02, z) @ Ry(rng.uniform(0, TAU)) @ Sc(sx, sy, sz)
            kit.lathe(prof, RS, 7, M=M)
    # glowing slag cracks (thin molten strips through the biggest crust)
    for (x0, z0, ang, L) in ((-3.9, -3.0, 0.4, 1.6), (-3.0, -2.2, -0.9, 1.1), (2.1, -1.5, 0.2, 1.3)):
        pts = []
        x, z = x0, z0
        for k in range(6):
            pts.append((x, 0.006, z))
            a = ang + rng.uniform(-0.6, 0.6)
            x += math.cos(a) * L / 5; z += math.sin(a) * L / 5
        P = np.array(pts)
        for k in range(len(P) - 1):
            a, b = P[k], P[k + 1]
            d = b - a; Lk = float(np.linalg.norm(d)); t = d / Lk; nrm_ = np.array([-t[2], 0, t[0]])
            w = 0.03 + 0.03 * rng.random()
            kit.add(quad(a - nrm_ * w, a + nrm_ * w, b + nrm_ * w, b - nrm_ * w), 'M_Molten')
    # oily puddles (dark glossy, slightly above the plates)
    for (cx, cz, r) in ((0.9, 0.2, 0.9), (-2.2, 1.0, 0.55), (3.4, -3.3, 0.6)):
        n = 14
        ring = [(cx + r * (0.75 + 0.25 * math.sin(3 * a + cx)) * math.cos(a), 0.004, cz + r * (0.7 + 0.3 * math.cos(2 * a + cz)) * math.sin(a))
                for a in np.linspace(0, TAU, n, endpoint=False)]
        V = np.array([(cx, 0.004, cz)] + ring)
        loops, sizes = [], []
        for k in range(n):
            loops += [0, 1 + (k + 1) % n, 1 + k]; sizes.append(3)
        p = Part(V, loops, sizes)
        if face_normals(p)[0][1] < 0: p.flip()
        kit.add(p, 'M_Plastic')
    # debris: bent bars, a dropped grating panel, plate offcuts
    for _ in range(7):
        x, z = rng.uniform(-4.5, 4.5), rng.uniform(-3.8, 4.5)
        if 1.0 < z < 3.0: z += 1.8
        L = rng.uniform(0.6, 1.8); a = rng.uniform(0, TAU)
        kit.tube([(x, 0.03, z), (x + math.cos(a) * L * 0.5, 0.06, z + math.sin(a) * L * 0.5), (x + math.cos(a + 0.4) * L, 0.03, z + math.sin(a + 0.4) * L)],
                 0.025, RS, n=6, max_len=0, cap0=True, cap1=True)
    with kit.at(T(1.6, 0.05, -2.8) @ Ry(0.5) @ Rz(0.12)):
        kit.box((-0.6, -0.03, -0.45), (0.6, 0.0, 0.45), BS, r=0.0, support=0)
        kit.add(quad((-0.58, 0.002, -0.43), (-0.58, 0.002, 0.43), (0.58, 0.002, 0.43), (0.58, 0.002, -0.43)), GR)
    for _ in range(4):
        x, z = rng.uniform(-4.5, 4.5), rng.uniform(-3.5, 4.5)
        kit.obox((rng.uniform(0.3, 0.8), 0.02, rng.uniform(0.2, 0.6)), RS, T(x, 0.03, z) @ Ry(rng.uniform(0, TAU)) @ Rx(rng.uniform(-0.15, 0.15)), r=0.0, support=0, cell=0)
    kit.col_box((-5.0, -0.5, -5.0), (5.0, 0.0, 5.0))
    return kit


# ============================================================================================ truss
def hall_truss_40m(name='hall_truss_40m', seed=631):
    """Riveted roof truss: spans local z -20..20 (ends rest on the wall corbels), chords at y +-1.1 (double angles),
    verticals every 2 m, Warren diagonals, gusset plates. Width 0.6 m."""
    kit = Kit(name, seed)
    Lh = 20.0
    for yc, s in ((1.1, 1), (-1.1, -1)):
        for sx in (-1, 1):
            prof = ccw([(sx * 0.02, -0.15 * s), (sx * 0.035, -0.15 * s), (sx * 0.035, 0.13 * s), (sx * 0.3, 0.13 * s), (sx * 0.3, 0.15 * s), (sx * 0.02, 0.15 * s)])
            P = np.array([(0, yc, -Lh), (0, yc, Lh)], float)
            kit.sweep(poly_profile(prof, 0.004), subdivide_path(P, 4.0), DS, ref=(0, 1, 0), uv_mode='box', cap0=True, cap1=True)
        kit.box((-0.02, yc - 0.15, -Lh), (0.02, yc + 0.15, Lh), DS, r=0.0, support=0, cell=5.0)
    zs = np.arange(-Lh, Lh + 0.01, 2.0)
    for i, z in enumerate(zs):
        kit.box((-0.18, -0.95, z - 0.04), (0.18, 0.95, z + 0.04), DS, r=0.004, support=0)
        for yc in (1.1, -1.1):
            g0, g1 = (yc - 0.32, yc) if yc > 0 else (yc, yc + 0.32)
            kit.box((-0.04, g0, z - 0.24), (0.04, g1, z + 0.24), PS, r=0.004, support=0)
            for k in range(3):
                kit.hw('rivet', (0.04, yc - 0.1 * (1 if yc > 0 else -1), z - 0.15 + k * 0.15), (1, 0, 0), DS)
                kit.hw('rivet', (-0.04, yc - 0.1 * (1 if yc > 0 else -1), z - 0.15 + k * 0.15), (-1, 0, 0), DS)
        if i < len(zs) - 1:
            a = np.array([0, -0.95 if i % 2 == 0 else 0.95, z]); b = np.array([0, 0.95 if i % 2 == 0 else -0.95, z + 2.0])
            for sx in (-1, 1):
                d = b - a; L = float(np.linalg.norm(d)); ang = math.atan2(d[1], d[2])
                kit.obox((0.012, 0.16, L), DS, T(sx * 0.06, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2) @ Rx(-ang), r=0.0, support=0, cell=0)
    # bearing shoes + hanging service gear
    for s in (-1, 1):
        kit.box((-0.4, -1.45, min(s * Lh, s * (Lh - 0.9))), (0.4, -1.25, max(s * Lh, s * (Lh - 0.9))), DS, r=0.01)
    for z in (-12.0, -4.0, 4.0, 12.0):
        kit.tube([(0.0, -1.25, z), (0.0, -2.4, z)], 0.012, BS, n=6, max_len=0)
        kit.box((-0.15, -2.48, z - 0.6), (0.15, -2.4, z + 0.6), BS, r=0.004)
    kit.tube([(0.22, -1.3, -Lh + 0.3), (0.22, -1.3, Lh - 0.3)], 0.05, RED, n=10, max_len=4.0)
    kit.col_box((-0.32, -1.25, -Lh), (0.32, 1.25, Lh))
    return kit


# ============================================================================================ ledge
def hall_ledge_12m(name='hall_ledge_12m', seed=641):
    """Cantilevered girder ledge bolted to a hall wall: 12 m along x, 5 m deep along +z, deck top y = 0. Two rail
    trenches (z 0.08..0.72 and 4.28..4.92, 0.78 deep) take the arm_rail beams with their heads flush with the deck.
    Knee braces from the wall plate at y -4.2 to the front girder; railings only at the ends (front left open for
    the manipulator). Warning beacon on a wall bracket at (0, 2.55, 0.2), above the arm carriage band (deck + 0..2 m)."""
    kit = Kit(name, seed)
    X = 6.0
    TR = ((0.08, 0.72), (4.28, 4.92))
    # deck plates between / beside the trenches
    for (z0, z1) in ((0.0, TR[0][0]), (TR[0][1], TR[1][0]), (TR[1][1], 5.0)):
        if z1 - z0 < 0.2:
            kit.box((-X, -0.06, z0), (X, 0.0, z1), DS, r=0.004, support=0, cell=3.0)
            continue
        for xx in np.arange(-X, X - 0.01, 2.0):
            kit.box((xx + 0.006, -0.03, z0 + 0.006), (xx + 2.0 - 0.006, 0.0, z1 - 0.006), DP, r=0.006, support=0, cell=2.0, drop=('-y',))
    # trenches: channel walls + floor
    for (z0, z1) in TR:
        kit.box((-X, -0.8, z0), (X, -0.78, z1), DS, r=0.0, support=0, cell=3.0)
        for zz in (z0, z1 - 0.02):
            kit.box((-X, -0.78, zz), (X, 0.0, zz + 0.02), DS, r=0.0, support=0, cell=3.0)
    # girders: rail girders under the trenches, cross beams, wall plate + posts, knee braces
    for (z0, z1) in TR:
        zc = (z0 + z1) / 2
        ibeam(kit, (-X, zc), (X, zc), -0.8, 0.5, 0.72)
    for xx in np.arange(-5.4, 5.5, 1.8):
        ibeam(kit, (xx, TR[0][1]), (xx, TR[1][0]), -0.03, 0.45, 0.18)
    kit.box((-X, -4.7, 0.0), (X, -0.0, 0.06), DS, r=0.008, support=0, cell=3.0)
    for xx in np.arange(-5.7, 5.8, 0.6):
        for yy in (-4.5, -2.6, -0.9):
            kit.hw('hex_l', (xx, yy, 0.06), (0, 0, 1), DS)
    for xb in (-5.6, -1.9, 1.9, 5.6):
        kit.box((xb - 0.25, -4.6, 0.06), (xb + 0.25, -1.3, 0.12), DS, r=0.006)                      # post flange
        kit.box((xb - 0.02, -4.6, 0.12), (xb + 0.02, -1.3, 0.5), DS, r=0.0, support=0)
        kit.box((xb - 0.25, -4.6, 0.5), (xb + 0.25, -1.3, 0.54), DS, r=0.006)
        a = np.array([xb, -4.1, 0.5]); b = np.array([xb, -1.32, 4.6])
        d = b - a; L = float(np.linalg.norm(d)); ang = math.atan2(d[1], d[2])
        with kit.at(T(*(a + b) / 2) @ Rx(-ang)):
            kit.box((-0.22, -0.2, -L / 2), (0.22, -0.17, L / 2), DS, r=0.006, support=0, cell=3.0)
            kit.box((-0.22, 0.17, -L / 2), (0.22, 0.2, L / 2), DS, r=0.006, support=0, cell=3.0)
            kit.box((-0.02, -0.17, -L / 2), (0.02, 0.17, L / 2), RS, r=0.0, support=0, cell=3.0)
            for t in np.linspace(-L / 2 + 0.4, L / 2 - 0.4, 5):
                kit.box((-0.2, -0.17, t - 0.012), (0.2, 0.17, t + 0.012), DS, r=0.0, support=0)
        for (p, (y0, y1), (z0, z1)) in ((a, (-4.4, -3.2), (0.54, 1.3)), (b, (-1.32, -0.8), (3.8, 4.92))):
            kit.add(slab_xy([(z0, y0), (z1, y1), (z0, y1)], -(xb + 0.015), -(xb - 0.015)).xf(Ry(-math.pi / 2)), PS)
    kit.box((-X, -1.3, 4.92), (X, 0.0, 5.0), DS, r=0.006, support=0, cell=3.0)                       # front fascia
    kit.box((-X, -0.12, 4.98), (X, 0.0, 5.02), HZ, r=0.004, support=0, cell=3.0)
    # end railings (posts on the deck between the trenches) + toe boards
    for s in (-1, 1):
        x = s * (X - 0.04)
        handrail(kit, [(x, 0.0), (x, 5.0)], posts=[(x, 0.9), (x, 2.5), (x, 4.1)])
        kit.box((min(s * X, s * (X - 0.06)), -0.06, 0.0), (max(s * X, s * (X - 0.06)), 0.0, 5.0), DS, r=0.004)
    # beacon on a wall bracket (engine beacon light sits ~0.5 m off along the wall)
    BY = 2.55
    kit.box((-0.12, BY - 0.25, 0.0), (0.12, BY + 0.35, 0.06), DS, r=0.006)
    kit.box((-0.05, BY - 0.1, 0.06), (0.05, BY, 0.2), DS, r=0.004)
    kit.lathe([(0.0, 0.0), (0.1, 0.0), (0.1, 0.06), (0.0, 0.06)], DS, 16, M=T(0, BY, 0.2))
    kit.lathe([(0.08, 0.06), (0.08, 0.16), (0.06, 0.21), (0.0, 0.23)], ER, 16, M=T(0, BY, 0.2))
    for k in range(4):
        a = TAU * k / 4 + 0.3
        kit.tube([(0.09 * math.cos(a), BY + 0.06, 0.2 + 0.09 * math.sin(a)), (0.0, BY + 0.26, 0.2)], 0.005, DS, n=5, max_len=0)
    # collision: deck strips (walkable), trench floors, fascia, end rails, wall plate
    for (z0, z1) in ((0.0, TR[0][0]), (TR[0][1], TR[1][0]), (TR[1][1], 5.0)):
        kit.col_box((-X, -0.3 if z1 - z0 > 0.2 else -0.06, z0), (X, 0.0, z1))
    for (z0, z1) in TR:
        kit.col_box((-X, -0.85, z0), (X, -0.78, z1))
    for s in (-1, 1):
        kit.col_box((s * (X - 0.06), 0.0, 0.0), (s * X, 1.1, 5.0))
    kit.col_box((-X, -4.7, 0.0), (X, 0.0, 0.06))
    return kit
