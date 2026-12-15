"""THRENODY -- catwalks (kit_catwalk.glb). G-space; deck top y = 0; width 1.6 m (x in [-0.8, 0.8]).

catwalk_4m          : origin at the start edge centre, runs z 0..4.
catwalk_platform_4x4: origin at the -Z edge centre, deck x in [-2,2], z in [0,4]; railing gaps (1.7 m) centred on all
                      four edges so catwalks can attach at (0,0,0)/(0,0,4) and (+-2,0,2).
catwalk_corner      : enters z=0, exits +X at (1,0,1) (next piece: position (1,0,1), rotation.y = +PI/2).
catwalk_t           : through z 0..2 (exit (0,0,2)) + branch exit (1,0,1) facing +X.
catwalk_stairs      : rises 2 m over 4 m along +z (top landing edge at (0, 2, 4)).
ladder_4m           : origin at the bottom centre, climbing face toward -z, wall brackets reach z = +0.2.
catwalk_rail_lamp   : origin = lamp centre (place at deck + 0.35, 0.9 m off the centreline); clamp toward -z.
Support hangers rise 2 m above the deck outside the handrails (x = +-0.95).
"""
from arch_parts import *

CWW = 0.8           # half width
RAIL_H, MID_H = 1.07, 0.55


def stringer(kit, a, b, side, y0=-0.24, y1=0.0, mat=DS):
    """Channel stringer along plan segment a->b on the given side (+1 = left of travel)."""
    P = P3([a, b])
    prof = ccw([(0.0, y0), (0.075, y0), (0.075, y0 + 0.012), (0.01, y0 + 0.012), (0.01, y1 - 0.012), (0.075, y1 - 0.012),
                (0.075, y1), (0.0, y1)])
    if side < 0: prof = ccw([(-x, y) for (x, y) in prof])
    kit.sweep(poly_profile(prof, 0.003), subdivide_path(P, 0.6), mat, ref=(0, 1, 0), uv_mode='box', cap0=True, cap1=True)


def grate_deck(kit, x0, x1, z0, z1, nx=None, nz=None):
    grating_region(kit, x0, x1, z0, z1, nx=nx, nz=nz)


def bearer(kit, x0, x1, z, y=-0.04, h=0.12):
    kit.box((x0, y - h, z - 0.03), (x1, y, z + 0.03), DS, r=0.004)


def handrail(kit, pts, posts=(), y_top=RAIL_H, y_mid=MID_H, kick=True, hz_top=True, closed=False):
    """Railing along a plan polyline pts (deck edge): top + mid rail tubes, kick plate, posts at plan points."""
    P = np.array([(p[0], 0.0, p[1]) for p in pts], float)
    for (yy, r, m) in ((y_top, 0.024, HZ if hz_top else PS), (y_mid, 0.017, PS)):
        kit.tube(P + np.array([0, yy, 0]), r, m, n=10, fillet=0.08, fseg=4, max_len=0.5, cap0=not closed, cap1=not closed)
    if kick:
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            d = b - a; L = np.linalg.norm(d)
            if L < 1e-6: continue
            M = np.eye(4); t = d / L; n = np.cross((0, 1, 0), t)
            M[:3, 0] = n; M[:3, 1] = (0, 1, 0); M[:3, 2] = t; M[:3, 3] = a
            kit.add(rbox((-0.004, 0.0, 0.0), (0.004, 0.14, L), r=0.002, support=0, cell=1.0), PS, M)
    for (x, z) in posts:
        kit.tube([(x, 0.0, z), (x, y_top, z)], 0.022, PS, n=10, cap0=True, cap1=True, max_len=0)
        kit.box((x - 0.05, -0.012, z - 0.05), (x + 0.05, 0.0, z + 0.05), DS, r=0.003)
        for (dx, dz) in ((-0.035, -0.035), (0.035, 0.035)):
            kit.hw('hex_s', (x + dx, 0.0, z + dz), (0, 1, 0), BS)


def hanger(kit, x, z, y0=-0.26, y1=2.0):
    """Threaded hanger rod with turnbuckle from a bearer end up to y1 (implies suspension from above)."""
    kit.tube([(x, y0, z), (x, y1, z)], 0.014, BS, n=8, max_len=1.0)
    ym = (y0 + y1) * 0.55
    kit.box((x - 0.025, ym - 0.08, z - 0.012), (x + 0.025, ym + 0.08, z + 0.012), DS, r=0.004)
    kit.box((x - 0.04, y1 - 0.06, z - 0.03), (x + 0.04, y1, z + 0.03), DS, r=0.004)
    kit.tube([(x - 0.045, y1 - 0.03, z), (x + 0.045, y1 - 0.03, z)], 0.01, BS, n=6, cap0=True, cap1=True, max_len=0)
    kit.lathe([(0.0, 0.0), (0.022, 0.0), (0.022, 0.02), (0.0, 0.02)], DS, 6, M=T(x, y0 - 0.02, z))


def cable_run(kit, z0, z1, x=0.45, y_floor=-0.225, n=5, rng=None):
    """Cables lying in an under-deck tray (slight lateral wander)."""
    rng = rng or random.Random(3)
    for k in range(n):
        r = 0.011 + 0.006 * (k % 3 == 1)
        xx = x + (k - (n - 1) / 2) * 0.062
        pts = [(xx, y_floor + r, z0)] + [(xx + rng.uniform(-0.01, 0.01), y_floor + r, t) for t in np.linspace(z0 + 0.7, z1 - 0.7, 3)] + \
              [(xx, y_floor + r, z1)]
        kit.tube(catmull(pts, 4), r, (RB, RED, RB, BS, RB)[k % 5], n=6, max_len=0)


def under_tray(kit, z0, z1, x0=0.22, x1=0.68, yf=-0.235):
    kit.box((x0, yf, z0), (x1, yf + 0.008, z1), BS, r=0.0, support=0, cell=1.0)
    for x in (x0, x1):
        kit.box((x - 0.003, yf + 0.008, z0), (x + 0.003, yf + 0.07, z1), BS, r=0.0, support=0, cell=1.0)


def catwalk_4m(name='catwalk_4m', seed=501):
    """1.6 m grating walkway, deck top y=0, runs z 0..4 (centred on x). Channel stringers, bearers every metre,
    handrails (posts at z 0.25 / 2.25 -> 2 m rhythm across joints), kick plates, under-deck cable tray + pipe,
    hanger frames at z 1 / 3 with rods rising 2 m above the deck outside the rails."""
    kit = Kit(name, seed)
    L = 4.0
    grate_deck(kit, -CWW + 0.01, CWW - 0.01, 0.0, L, nx=1, nz=4)
    for s in (-1, 1):
        stringer(kit, (s * CWW, 0.0), (s * CWW, L), s)
    for z in (0.03, 1.0, 2.0, 3.0, L - 0.03):
        bearer(kit, -CWW, CWW, z)
    under_tray(kit, 0.0, L)
    cable_run(kit, 0.0, L, x=0.45, rng=kit.rng)
    kit.tube([(-0.48, -0.205, 0.0), (-0.48, -0.205, L)], 0.035, RS, n=12, max_len=1.0)
    for z in (1.0, 3.0):
        kit.tube([(-0.53, -0.24, z), (-0.53, -0.2, z), (-0.48, -0.162, z), (-0.43, -0.2, z), (-0.43, -0.24, z)], 0.006, BS, n=5, max_len=0)
        kit.box((-1.0, -0.28, z - 0.04), (1.0, -0.24, z + 0.04), DS, r=0.004)
        for s in (-1, 1):
            kit.box((s * CWW, -0.28, z - 0.04), (s * 1.0, -0.16, z - 0.03), DS, r=0.003)
            kit.box((s * CWW, -0.28, z + 0.03), (s * 1.0, -0.16, z + 0.04), DS, r=0.003)
            hanger(kit, s * 0.95, z, -0.28, 2.0)
    for s in (-1, 1):
        handrail(kit, [(s * (CWW - 0.01), 0.0), (s * (CWW - 0.01), L)], posts=[(s * (CWW - 0.01), z) for z in (0.25, 2.25)])
        for z in (0.6, 1.6, 2.6, 3.6):
            kit.hw('hex_s', (s * (CWW + 0.075), -0.006, z), (0, 1, 0), BS)
    kit.col_box((-0.86, -0.25, 0.0), (0.86, 0.0, L))
    for s in (-1, 1): kit.col_box((s * 0.76, 0.0, 0.0), (s * 0.83, 1.1, L))
    return kit


def ibeam(kit, a, b, y_top, depth=0.3, w=0.16, mat=DS):
    """I-beam along plan segment a->b hanging below y_top."""
    prof = ccw([(-w / 2, -depth), (w / 2, -depth), (w / 2, -depth + 0.02), (0.008, -depth + 0.02), (0.008, -0.02), (w / 2, -0.02),
                (w / 2, 0.0), (-w / 2, 0.0), (-w / 2, -0.02), (-0.008, -0.02), (-0.008, -depth + 0.02), (-w / 2, -depth + 0.02)])
    P = P3([a, b]) + np.array([0, y_top, 0])
    kit.sweep(poly_profile(prof, 0.004), subdivide_path(P, 0.8), mat, ref=(0, 1, 0), uv_mode='box', cap0=True, cap1=True)


def rail_lamp(kit, x, z, side):
    """Small amber emergency lamp clamped to a railing post (faces the walkway)."""
    kit.box((x - 0.04, 0.27, z - 0.05), (x + 0.04, 0.43, z + 0.05), DS, r=0.008)
    M = basis_y_to((-side, 0, 0), (x - side * 0.04, 0.35, z))
    kit.lathe([(0.0, 0.0), (0.035, 0.0), (0.035, 0.02), (0.0, 0.02)], DS, 12, M=M)
    kit.lathe([(0.03, 0.02), (0.03, 0.035), (0.018, 0.05), (0.0, 0.052)], EA, 12, M=M)


def catwalk_rail_lamp(name='catwalk_rail_lamp', seed=517):
    """Emergency path lamp clamped to a catwalk kick plate from the outside. Origin = lamp (globe) centre; the
    amber globe in its wire guard is visible all round. The bracket reaches 0.11 m toward local -z and hooks over the
    kick plate (catwalk railing line 0.11 m away, kick-plate top 0.21 m below the origin): place it at deck + 0.35 m,
    +-0.9 m from the catwalk centreline, with local -z pointing at the centreline."""
    kit = Kit(name, seed)
    zk = -0.11                                                    # kick plate centre plane (8 mm thick)
    # globe + caps + guard
    kit.lathe([(0.0, -0.05), (0.03, -0.046), (0.041, -0.022), (0.041, 0.022), (0.03, 0.046), (0.0, 0.05)], EA, 14)
    kit.lathe([(0.0, -0.085), (0.05, -0.08), (0.05, -0.044), (0.04, -0.044)], DS, 14)
    kit.lathe([(0.04, 0.044), (0.05, 0.044), (0.05, 0.08), (0.0, 0.085)], DS, 14)
    for k in range(4):
        a = TAU * (k + 0.5) / 4
        c, s_ = math.cos(a) * 0.056, math.sin(a) * 0.056
        kit.tube([(c, -0.044, s_), (c * 1.06, 0.0, s_ * 1.06), (c, 0.044, s_)], 0.0035, BS, n=5, max_len=0)
    ring = [(math.cos(a) * 0.059, 0.0, math.sin(a) * 0.059) for a in np.linspace(0, TAU, 13)]
    kit.tube(ring, 0.0035, BS, n=5, max_len=0)
    # bracket: arm from the top cap to the kick plate, strap down its outer face, hook over the top edge + inner lip
    kit.box((-0.016, 0.07, zk + 0.004), (0.016, 0.082, -0.03), DS, r=0.003)
    kit.box((-0.016, -0.2, zk + 0.004), (0.016, 0.082, zk + 0.012), DS, r=0.003)
    kit.box((-0.016, -0.212, zk - 0.012), (0.016, -0.2, zk + 0.012), DS, r=0.002)
    kit.box((-0.016, -0.25, zk - 0.012), (0.016, -0.212, zk - 0.004), DS, r=0.002)
    kit.hw('screw', (0.0, -0.12, zk + 0.012), (0, 0, 1), BS)
    kit.hw('screw', (0.0, -0.23, zk - 0.012), (0, 0, -1), BS)
    # feed cable from the bottom cap down along the kick plate to the deck
    kit.tube([(0.0, -0.085, 0.0), (0.0, -0.13, -0.02), (0.0, -0.2, zk + 0.03), (0.0, -0.35, zk + 0.03)], 0.006, RB, n=6, fillet=0.03,
             fseg=3, max_len=0, cap1=True)
    kit.col_box((-0.06, -0.09, -0.06), (0.06, 0.09, 0.06))
    return kit


def catwalk_platform_4x4(name='catwalk_platform_4x4', seed=511):
    """4 x 4 m grating platform, deck top y = 0, origin at the -Z edge centre (deck x -2..2, z 0..4). Corner railings
    leave 1.7 m gaps centred on all four edges, so catwalk_4m joins at (0,0,0) (heading -Z), (0,0,4) (heading +Z) and
    (+-2,0,2) (heading +-X); unused gaps are closed with catwalk_rail_gate placed at the gap centre. Hung from four
    corner hangers (rods 2 m up, outside the rails) on two deep girders with X-bracing underneath."""
    kit = Kit(name, seed)
    grate_deck(kit, -1.99, 1.99, 0.0, 4.0, nx=3, nz=4)
    for s in (-1, 1):
        stringer(kit, (s * 2.0, 0.0), (s * 2.0, 4.0), s, y0=-0.32)
        stringer(kit, (-2.0, 2.0 + s * 2.0), (2.0, 2.0 + s * 2.0), -s, y0=-0.32)
    for x in (-1.0, 1.0):
        ibeam(kit, (x, 0.04), (x, 3.96), -0.035, 0.42, 0.16)
    for z in (1.0, 2.0, 3.0):
        bearer(kit, -1.99, 1.99, z, h=0.2)
    for (a, b) in (((-0.92, 0.15), (0.92, 1.95)), ((0.92, 0.15), (-0.92, 1.95)), ((-0.92, 2.05), (0.92, 3.85)), ((0.92, 2.05), (-0.92, 3.85))):
        kit.tube([(a[0], -0.4, a[1]), (b[0], -0.4, b[1])], 0.016, DS, n=8, max_len=0, cap0=True, cap1=True)
    for x in (-1.0, 1.0):
        for z in (0.15, 1.95, 2.05, 3.85):
            kit.box((x - 0.09, -0.44, z - 0.05), (x + 0.09, -0.43, z + 0.05), DS, r=0.002)
    # under-deck cable trays / pipe crossing (continue the catwalk services across the platform)
    for (x0, x1) in ((0.22, 0.68),):
        kit.box((x0, -0.47, 0.0), (x1, -0.462, 4.0), BS, r=0.0, support=0, cell=1.0)
    cable_run(kit, 0.0, 4.0, x=0.45, y_floor=-0.462, n=5, rng=kit.rng)
    kit.tube([(-0.48, -0.497, 0.0), (-0.48, -0.497, 4.0)], 0.035, RS, n=12, max_len=1.0)
    kit.box((-2.0, -0.54, 0.96), (2.0, -0.5, 1.04), DS, r=0.004); kit.box((-2.0, -0.54, 2.96), (2.0, -0.5, 3.04), DS, r=0.004)
    # railings: four corner L's leaving 1.7 m gaps centred on every edge
    g = 0.85
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * 1.97, 2.0 + sz * 1.97
            handrail(kit, [(sx * g, cz), (cx, cz), (cx, 2.0 + sz * g)], posts=[(sx * (g + 0.02), cz), (cx, cz), (cx, 2.0 + sz * (g + 0.02))])
            x, z = sx * 2.1, 2.0 + sz * 1.75
            kit.box((sx * 1.95, -0.36, z - 0.05), (sx * 2.18, -0.3, z + 0.05), DS, r=0.004)
            hanger(kit, x, z, -0.36, 2.0)
    for (x, z, sd) in ((-1.97, 1.1, -1), (1.97, 2.9, 1)):
        rail_lamp(kit, x, z, sd)
    # junction box on the +X/-Z corner railing + lamp mast at the -X/+Z corner
    kit.box((1.6, 0.45, -0.02), (1.9, 0.8, 0.1), PS, r=0.01)
    kit.box((1.62, 0.47, 0.1), (1.88, 0.78, 0.11), PS, r=0.004)
    kit.tube([(1.75, 0.45, 0.04), (1.75, -0.3, 0.04), (1.75, -0.45, 0.4)], 0.016, BS, n=8, fillet=0.08, max_len=0)
    kit.tube([(-1.97, 0.0, 3.97), (-1.97, 2.3, 3.97), (-1.7, 2.45, 3.7)], 0.03, DS, n=10, fillet=0.12, cap1=True, max_len=0)
    M = T(-1.7, 2.45, 3.7) @ Rx(math.pi)
    kit.lathe([(0.0, -0.02), (0.11, -0.02), (0.12, 0.08), (0.1, 0.1), (0.0, 0.1)], DS, 16, M=M)
    kit.lathe([(0.095, 0.103), (0.0, 0.103)], EA, 14, M=M)
    kit.col_box((-2.0, -0.33, 0.0), (2.0, 0.0, 4.0))
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * 1.97, 2.0 + sz * 1.97
            kit.col_box((sx * g, 0.0, cz - 0.03), (cx + sx * 0.03, 1.1, cz + 0.03))
            kit.col_box((cx - 0.03, 0.0, 2.0 + sz * g), (cx + 0.03, 1.1, cz + sz * 0.03))
    return kit


def catwalk_rail_gate(name='catwalk_rail_gate', seed=515):
    """Fixed railing panel closing a 1.7 m platform gap: origin at the gap centre on the deck edge, spans x -0.85..0.85
    along local X at z = 0 (place it with the platform edge's frame). Collision 1.1 m tall."""
    kit = Kit(name, seed)
    handrail(kit, [(-0.85, 0.0), (0.85, 0.0)], posts=[(-0.83, 0.0), (0.83, 0.0)])
    kit.box((-0.55, 0.62, -0.006), (0.55, 0.95, 0.006), HZ, r=0.004)
    for x in (-0.5, 0.5):
        for y in (0.66, 0.91):
            kit.hw('hex_s', (x, y, -0.006), (0, 0, -1), BS)
    for x in (-0.83, 0.83):
        for y in (0.3, 0.9):
            kit.box((x - 0.035, y - 0.03, -0.035), (x + 0.035, y + 0.03, 0.035), DS, r=0.004)
    kit.col_box((-0.85, 0.0, -0.03), (0.85, 1.1, 0.03))
    return kit


def corner_rails(kit, pts_list):
    for pts in pts_list:
        handrail(kit, pts, posts=[pts[0], pts[-1]] if len(pts) == 2 else [pts[0], pts[len(pts) // 2], pts[-1]])


def catwalk_corner(name='catwalk_corner', seed=521):
    """2 x 2 m turn cell: enters at z = 0 (deck x -0.8..0.8), exits toward +X through the x = 1 edge centred on z = 1
    (next piece at (1, 0, 1) with rotation.y = +PI/2)."""
    kit = Kit(name, seed)
    grate_deck(kit, -CWW + 0.01, CWW, 0.0, 1.8, nx=1, nz=2)
    grate_deck(kit, CWW, 1.0, 0.2, 1.8, nx=1, nz=1)
    stringer(kit, (-CWW, 0.0), (-CWW, 1.8), -1)
    stringer(kit, (-CWW, 1.8), (1.0, 1.8), -1)
    stringer(kit, (CWW, 0.0), (CWW, 0.2), 1)
    stringer(kit, (CWW, 0.2), (1.0, 0.2), 1)
    for z in (0.03, 0.9):
        bearer(kit, -CWW, CWW, z)
    bearer(kit, -CWW, 1.0, 1.77)
    kit.box((0.97, -0.16, 0.2), (1.0, -0.04, 1.8), DS, r=0.004)
    handrail(kit, [(-CWW + 0.01, 0.0), (-CWW + 0.01, 1.79), (1.0, 1.79)], posts=[(-CWW + 0.01, 0.25), (-CWW + 0.01, 1.79), (0.75, 1.79)])
    handrail(kit, [(CWW - 0.01, 0.0), (CWW - 0.01, 0.21), (1.0, 0.21)], posts=[(CWW - 0.01, 0.21)])
    kit.box((-1.0, -0.28, 1.76), (-0.8, -0.16, 1.84), DS, r=0.004)
    hanger(kit, -0.95, 1.8, -0.28, 2.0)
    kit.col_box((-0.86, -0.25, 0.0), (0.86, 0.0, 1.86)); kit.col_box((0.86, -0.25, 0.14), (1.0, 0.0, 1.86))
    kit.col_box((-0.83, 0.0, 0.0), (-0.76, 1.1, 1.83)); kit.col_box((-0.83, 0.0, 1.76), (1.0, 1.1, 1.83))
    kit.col_box((0.76, 0.0, 0.0), (0.83, 1.1, 0.24)); kit.col_box((0.76, 0.0, 0.17), (1.0, 1.1, 0.24))
    return kit


def catwalk_t(name='catwalk_t', seed=531):
    """2 m through piece (z 0..2, exit (0,0,2)) with a branch toward +X through the x = 1 edge centred on z = 1."""
    kit = Kit(name, seed)
    grate_deck(kit, -CWW + 0.01, CWW, 0.0, 2.0, nx=1, nz=2)
    grate_deck(kit, CWW, 1.0, 0.2, 1.8, nx=1, nz=1)
    stringer(kit, (-CWW, 0.0), (-CWW, 2.0), -1)
    for (a, b) in (((CWW, 0.0), (CWW, 0.2)), ((CWW, 1.8), (CWW, 2.0))):
        stringer(kit, a, b, 1)
    stringer(kit, (CWW, 0.2), (1.0, 0.2), 1); stringer(kit, (1.0, 1.8), (CWW, 1.8), 1)
    for z in (0.03, 1.0, 1.97):
        bearer(kit, -CWW, 1.0 if z == 1.0 else CWW, z)
    handrail(kit, [(-CWW + 0.01, 0.0), (-CWW + 0.01, 2.0)], posts=[(-CWW + 0.01, 0.25), (-CWW + 0.01, 1.75)])
    handrail(kit, [(CWW - 0.01, 0.0), (CWW - 0.01, 0.21), (1.0, 0.21)], posts=[(CWW - 0.01, 0.21)])
    handrail(kit, [(1.0, 1.79), (CWW - 0.01, 1.79), (CWW - 0.01, 2.0)], posts=[(CWW - 0.01, 1.79)])
    kit.box((-1.0, -0.28, 0.96), (-0.8, -0.16, 1.04), DS, r=0.004)
    hanger(kit, -0.95, 1.0, -0.28, 2.0)
    kit.col_box((-0.86, -0.25, 0.0), (0.86, 0.0, 2.0)); kit.col_box((0.86, -0.25, 0.14), (1.0, 0.0, 1.86))
    kit.col_box((-0.83, 0.0, 0.0), (-0.76, 1.1, 2.0))
    kit.col_box((0.76, 0.0, 0.0), (0.83, 1.1, 0.24)); kit.col_box((0.76, 0.0, 0.17), (1.0, 1.1, 0.24))
    kit.col_box((0.76, 0.0, 1.76), (0.83, 1.1, 2.0)); kit.col_box((0.76, 0.0, 1.76), (1.0, 1.1, 1.83))
    return kit


def stair_flight(kit, x0, x1, z0, z1, y0, y1, n=None, rails=(True, True), post_ts=(0.06, 0.5, 0.94)):
    """Straight stair rising along +z between x0 and x1. Tread i (0..n-1) has its top at y0 + h (i+1) over
    z0 + d i .. z0 + d (i+1), so the last tread is level with y1 and ends at z1. Plate stringers with flanges,
    grating treads with hazard nosings, sloped handrails (top rail RAIL_H above the nosing line)."""
    rise, run = y1 - y0, z1 - z0
    n = n or max(2, int(round(rise / 0.19)))
    d, h = run / n, rise / n
    k = rise / run
    nose = lambda z: y0 + h + (z - z0) * k
    zb = z0 + (0.30 - h) / k
    t = 0.014
    body = [(z0, y0), (zb, y0), (z1, nose(z1) - 0.30), (z1, y1 + 0.06), (z1 - d, y1 + 0.06), (z0, y0 + h + 0.06)]
    top = [(z0, y0 + h + 0.048), (z1 - d, y1 + 0.048), (z1, y1 + 0.048), (z1, y1 + 0.06), (z1 - d, y1 + 0.06), (z0, y0 + h + 0.06)]
    bot = [(zb, y0), (z1, nose(z1) - 0.30), (z1, nose(z1) - 0.288), (zb + 0.012 / k, y0)]
    RY = Ry(-math.pi / 2)
    for (xa, xb, s) in ((x0 - t, x0, -1), (x1, x1 + t, 1)):
        kit.add(slab_xy(body, -xb, -xa).xf(RY), DS)
        fa, fb = (xb, xb + 0.06) if s > 0 else (xa - 0.06, xa)
        for poly in (top, bot):
            kit.add(slab_xy(poly, -fb, -fa).xf(RY), DS)
        for (zz, yy) in ((z0 + 0.12, y0 + 0.06), (z1 - 0.08, y1 - 0.1)):
            kit.hw('hex', ((x1 + t) if s > 0 else (x0 - t), yy, zz), (s, 0, 0), BS)
    for i in range(n):
        yy = y0 + h * (i + 1); za = z0 + d * i; zc = za + d
        kit.box((x0, yy - 0.04, za), (x1, yy, za + 0.045), HZ, r=0.004, support=0)
        kit.box((x0, yy - 0.03, zc - 0.012), (x1, yy - 0.002, zc), BS, r=0.0, support=0, cell=0)
        kit.add(quad((x0, yy - 0.004, za + 0.045), (x0, yy - 0.004, zc - 0.012), (x1, yy - 0.004, zc - 0.012), (x1, yy - 0.004, za + 0.045)), GR)
        for xx in np.linspace(x0, x1, 4)[1:-1]:
            kit.box((xx - 0.004, yy - 0.03, za + 0.045), (xx + 0.004, yy - 0.005, zc - 0.012), BS, r=0.0, support=0, cell=0)
    for (x, on, s) in ((x0 - t - 0.03, rails[0], -1), (x1 + t + 0.03, rails[1], 1)):
        if not on: continue
        za, zc = z0 + 0.05, z1 - d * 0.5
        for (dy, r, m) in ((RAIL_H, 0.024, HZ), (MID_H, 0.017, PS)):
            kit.tube([(x, nose(za) + dy, za), (x, nose(zc) + dy, zc)], r, m, n=10, max_len=0.8, cap0=True, cap1=True)
        for tt in post_ts:
            zz = za + (zc - za) * tt
            kit.tube([(x, nose(zz) - 0.12, zz), (x, nose(zz) + RAIL_H, zz)], 0.022, PS, n=10, cap0=True, cap1=True, max_len=0)
            kit.box((x - s * 0.03, nose(zz) - 0.1, zz - 0.04), (x + s * 0.0, nose(zz) - 0.02, zz + 0.04), DS, r=0.003)
    return nose


def stair_collision(kit, x0, x1, z0, z1, y0, y1, n, thick=0.3, side_h=1.1, sides=(True, True)):
    """Sloped walking prism (first nosing to the top tread) + side guards that follow the handrail line and close the
    space under the flight."""
    rise, run = y1 - y0, z1 - z0
    d, h = run / n, rise / n
    poly = [(z0, y0), (z1 - d, y1), (z1, y1), (z1, y1 - thick), (z0 + thick * run / rise, y0)]
    RY = Ry(-math.pi / 2)
    kit.col.append(slab_xy(poly, -x1, -x0).xf(RY).xf(kit.M))
    side = [(z0, y0), (z1, y0), (z1, y1 + side_h), (z0, y0 + h + side_h)]
    for (x, on) in ((x0, sides[0]), (x1, sides[1])):
        if on: kit.col.append(slab_xy(side, -(x + 0.03), -(x - 0.03)).xf(RY).xf(kit.M))


def catwalk_stairs(name='catwalk_stairs', seed=541):
    """Rises 2 m over 4 m along +z (10 treads), top tread level with the deck at (0, 2, 4)."""
    kit = Kit(name, seed)
    stair_flight(kit, -CWW + 0.02, CWW - 0.02, 0.0, 4.0, 0.0, 2.0, n=10)
    kit.box((-CWW - 0.1, -0.02, -0.06), (CWW + 0.1, 0.0, 0.1), DS, r=0.004)
    for x in (-CWW + 0.1, CWW - 0.1):
        for zz in (-0.02, 0.06): kit.hw('hex', (x, 0.0, zz), (0, 1, 0), BS)
    kit.box((-CWW - 0.02, 1.74, 3.9), (CWW + 0.02, 1.96, 4.0), DS, r=0.004)
    stair_collision(kit, -CWW + 0.02, CWW - 0.02, 0.0, 4.0, 0.0, 2.0, 10, thick=0.25)
    return kit


def ladder_4m(name='ladder_4m', seed=551):
    kit = Kit(name, seed)
    for s in (-1, 1):
        kit.box((s * 0.24 - 0.012, 0.0, -0.035), (s * 0.24 + 0.012, 4.0, 0.035), PS, r=0.004, cell=1.0)
        kit.box((s * 0.24 - 0.05, 0.0, -0.06), (s * 0.24 + 0.05, 0.012, 0.06), DS, r=0.003)
    for k in range(13):
        y = 0.3 + k * 0.3
        kit.tube([(-0.235, y, 0.0), (0.235, y, 0.0)], 0.014, BS, n=8, max_len=0)
    for y in (0.6, 2.0, 3.4):
        for s in (-1, 1):
            kit.box((s * 0.24 - 0.008, y - 0.03, 0.035), (s * 0.24 + 0.008, y + 0.03, 0.19), DS, r=0.003)
            kit.box((s * 0.24 - 0.05, y - 0.06, 0.19), (s * 0.24 + 0.05, y + 0.06, 0.2), DS, r=0.002)
            kit.hw('hex_s', (s * 0.24, y + 0.035, 0.19), (0, 0, -1), BS)
    # safety cage from 2.2 m up
    for y in (2.2, 2.9, 3.6):
        hoop = [(0.36 * math.cos(a), y, -0.36 * math.sin(a) - 0.05) for a in np.linspace(0.0, math.pi, 13)]
        hoop = [(0.27, y, 0.0)] + hoop + [(-0.27, y, 0.0)]
        kit.tube(hoop, 0.012, PS, n=6, max_len=0, cap0=True, cap1=True)
    for a in np.linspace(0.25, math.pi - 0.25, 5):
        x, z = 0.36 * math.cos(a), -0.36 * math.sin(a) - 0.05
        kit.box((x - 0.012, 2.2, z - 0.004), (x + 0.012, 4.0, z + 0.004), PS, r=0.0, support=0)
    kit.col_box((-0.3, 0.0, -0.05), (0.3, 4.0, 0.2))
    return kit
