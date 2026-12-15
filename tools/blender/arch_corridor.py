"""THRENODY -- corridor family builders (G-space = three.js: x right, y up, z = corridor forward).

Cross-section (all geometry outside the 3x3 m clear box x in [-1.5,1.5], y in [0,3]):
  * walls: canonical wall coords (X = d outward from wall plane, Y = y, Z = u along the wall), wall plane at |x|=1.5
  * floor: grating (y=0 top) over a 0.42 m trench (x in [-1.15,1.15]) with pipes/cables, diamond-plate walkway strips
  * ceiling: portal frames with haunches, deck at y=3.62, light rail (x=0, bottom y=3.15), cable tray (+x), pipes (-x)
Wall paths are polylines in plan (x,z) traced with the wall on the LEFT of travel: continuous elements are swept along
them (mitred automatically at corners). Services (trench + ceiling) are swept along corridor centre-line paths.
"""
from arch_lib import *
import zlib

CW, CH, ML = 1.5, 3.0, 4.0
TRW, TRD = 1.15, 0.42
PS, DS, BS, RS, HZ, RED = 'M_PaintedSteel', 'M_DarkSteel', 'M_BareSteel', 'M_RustySteel', 'M_PaintedSteelHazard', 'M_PaintedSteelRed'
GR, DP, RB, PL, GL, CR = 'M_Grate', 'M_DiamondPlate', 'M_Rubber', 'M_Plastic', 'M_Glass', 'M_Chrome'
EW, ER, EA, SCR = 'M_EmissiveWhite', 'M_EmissiveRed', 'M_EmissiveAmber', 'M_ScreenDisplay'

RAIL_Y = 3.15          # light rail bottom (light_strip mount height)
DECK_Y = 3.62          # ceiling deck underside
DUCT = (0.05, 0.40, 2.58, 2.98)   # shoulder duct d0,d1,y0,y1

# ============================================================================================ helpers
def P3(pts, y=0.0):
    return np.array([(p[0], y, p[1]) for p in pts], float)


def seg_frame(a, b):
    """Matrix canonical wall coords (X=d outward, Y=y, Z=u) -> plan segment a->b (wall on left of travel)."""
    a3 = np.array([a[0], 0.0, a[1]]); b3 = np.array([b[0], 0.0, b[1]])
    t = nrm(b3 - a3); up = np.array([0, 1.0, 0]); o = np.cross(up, t)
    M = np.eye(4); M[:3, 0] = o; M[:3, 1] = up; M[:3, 2] = t; M[:3, 3] = a3
    return M, float(np.linalg.norm(b3 - a3))


def path_len(P):
    P = np.asarray(P, float); return float(np.sum(np.linalg.norm(P[1:] - P[:-1], axis=1)))


def path_at(P, u):
    """Point, tangent at arc length u along polyline P (3D)."""
    P = np.asarray(P, float); acc = 0.0
    for i in range(1, len(P)):
        L = np.linalg.norm(P[i] - P[i - 1])
        if acc + L >= u - 1e-9 or i == len(P) - 1:
            t = (P[i] - P[i - 1]) / max(L, 1e-9); s = min(max(u - acc, 0), L)
            return P[i - 1] + t * s, t
        acc += L


def path_frame(P, u, y=0.0):
    """Matrix at arc length u of a plan path: local X = left (B), Y = up, Z = tangent."""
    p, t = path_at(P, u)
    up = np.array([0, 1.0, 0]); o = np.cross(up, t)
    M = np.eye(4); M[:3, 0] = o; M[:3, 1] = up; M[:3, 2] = t; M[:3, 3] = (p[0], y, p[2])
    return M


def U_profile(x0, x1, y0, h, t=0.004, lip=0.012):
    """Open U (cable tray) cross-section as a closed thin polygon (CCW) in (px, py)."""
    return np.array([(x0, y0), (x1, y0), (x1, y0 + h), (x1 + lip, y0 + h), (x1 + lip, y0 + h + t), (x1 - t, y0 + h + t),
                     (x1 - t, y0 + t), (x0 + t, y0 + t), (x0 + t, y0 + h + t), (x0 - lip, y0 + h + t), (x0 - lip, y0 + h),
                     (x0, y0 + h)], float)


def C_profile(x0, x1, y0, y1, t=0.004, lip=0.008):
    """Strut channel opening downward: closed polygon CCW."""
    return np.array([(x0, y0), (x0 + lip, y0), (x0 + lip, y0 + t), (x0 + t, y0 + t), (x0 + t, y1 - t), (x1 - t, y1 - t),
                     (x1 - t, y0 + t), (x1 - lip, y0 + t), (x1 - lip, y0), (x1, y0), (x1, y1), (x0, y1)], float)[::-1]


def I_profile(d0, d1, w_in, w_out, tf=0.025, tw=0.016, r=0.006):
    """I-beam section in (px=d, py=along) : inner flange at d0 (width w_in), outer flange at d1 (width w_out)."""
    a, b = w_in / 2, w_out / 2
    pts = [(d0, -a), (d0 + tf, -a), (d0 + tf, -tw / 2), (d1 - tf, -tw / 2), (d1 - tf, -b), (d1, -b), (d1, b), (d1 - tf, b),
           (d1 - tf, tw / 2), (d0 + tf, tw / 2), (d0 + tf, a), (d0, a)]
    return poly_profile(pts[::-1] if _area(pts) < 0 else pts, r, arc=2)


def _area(pts):
    P = np.asarray(pts, float)
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def ccw(pts):
    return np.asarray(pts, float) if _area(pts) > 0 else np.asarray(pts, float)[::-1]


def rect_prof(x0, x1, y0, y1, r=0.006, support=0.018, cell=0.0):
    return rrect(x1 - x0, y1 - y0, r, (x0 + x1) / 2, (y0 + y1) / 2, support=support, cell=cell)


# ============================================================================================ portal frames
def portal_path(inset=0.0):
    """Portal inner outline traced -X leg bottom -> up -> across (haunched) -> down +X leg. px of the sweep = outward."""
    w = CW + inset; h = CH + inset
    hx, hy = 1.15 + inset * 0.6, 3.5 + inset
    return np.array([(-w, 0.0, 0.0), (-w, h, 0.0), (-hx, h, 0.0), (-0.85 - inset * 0.4, hy, 0.0), (0.85 + inset * 0.4, hy, 0.0),
                     (hx, h, 0.0), (w, h, 0.0), (w, 0.0, 0.0)])


def portal(kit, kind='mid', z=0.0, leg_pos_y0=None):
    """Portal frame at z. kind: 'mid' (full I-section, inner face on clear boundary), 'j0' / 'j1' (half frame at a
    module start/end joint, recessed 3 cm), 'rib' handled separately."""
    if kind == 'mid':
        prof = I_profile(0.0, 0.44, 0.22, 0.16, tf=0.028, tw=0.018)
        path = portal_path(0.0)
    else:
        # joint half: only the part inside the module, inner face recessed 3 cm
        s = 1 if kind == 'j0' else -1
        pts = [(0.03, 0.0), (0.03, 0.09 * s), (0.058, 0.09 * s), (0.058, 0.012 * s), (0.44, 0.012 * s), (0.44, 0.0)]
        prof = poly_profile(ccw(pts), 0.005)
        path = portal_path(0.0)
    with kit.at(T(0, 0, z)):
        if kind == 'mid':
            # web + outer flange along the whole portal; inner flange from 0.45 m up; hazard-painted flange feet
            web = poly_profile(ccw([(0.028, -0.009), (0.42, -0.009), (0.42, -0.08), (0.44, -0.08), (0.44, 0.08), (0.42, 0.08),
                                    (0.42, 0.009), (0.028, 0.009)]), 0.004)
            cut = leg_pos_y0 is not None
            if cut: path = path.copy(); path[-1, 1] = leg_pos_y0
            kit.sweep(web, subdivide_path(path, 0.5), DS, ref=(0, 0, 1), uv_mode='box', cap1=cut)
            fl = rect_prof(0.0, 0.028, -0.11, 0.11, r=0.006, support=0.018)
            up = path.copy(); up[0, 1] = 0.45; up[-1, 1] = max(0.45, up[-1, 1])
            kit.sweep(fl, subdivide_path(up, 0.5), DS, ref=(0, 0, 1), uv_mode='box', cap1=cut)
            if cut:   # end plate where the leg stops on the window header
                kit.box((CW, leg_pos_y0 - 0.02, -0.12), (CW + 0.45, leg_pos_y0, 0.12), DS, r=0.006)
            for sx in ((-1,) if cut else (-1, 1)):
                kit.box((sx * 1.5, 0.0, -0.11), (sx * 1.528, 0.448, 0.11), HZ, r=0.006)
                for yy in (0.06, 0.39):
                    for zz in (-0.08, 0.08):
                        kit.hw('hex', (sx * 1.5, yy, zz), (-sx, 0, 0), DS)
            for off in (-0.085, 0.085):
                rivets_along(kit, up, 0.0, off, 0.17, normal_out=False)
        else:
            kit.sweep(prof, subdivide_path(path, 0.5), DS, ref=(0, 0, 1), uv_mode='box')


def slab_xy(pts, z0, z1, r=0.0):
    """Extrude a polygon given in (x,y) along z between z0 and z1."""
    P = ccw(pts)
    n = len(P)
    V = np.concatenate([np.stack([P[:, 0], P[:, 1], np.full(n, z0)], 1), np.stack([P[:, 0], P[:, 1], np.full(n, z1)], 1)])
    loops, sizes = [], []
    for i in range(n):
        j = (i + 1) % n
        loops += [i, j, n + j, n + i]; sizes.append(4)
    loops += list(range(n - 1, -1, -1)); sizes.append(n)
    loops += [n + i for i in range(n)]; sizes.append(n)
    p = Part(V, loops, sizes)
    return p


def rivets_along(kit, path, px, py, spacing, normal_out=False, kind='rivet', mat=DS):
    """Rivets on a portal-path sweep surface at profile offset (px=d, py=z offset)."""
    P = np.asarray(path, float)
    for i in range(1, len(P)):
        a, b = P[i - 1], P[i]
        L = np.linalg.norm(b - a); t = (b - a) / L
        N = np.array([0, 0, 1.0]); B = np.cross(N, t)  # outward
        n = max(1, int(L / spacing))
        for k in range(n):
            s = (k + 0.5) * L / n
            pos = a + t * s + B * px + N * py
            kit.hw(kind, pos, B if normal_out else -B, mat)


# ============================================================================================ wall continuous elements
def common_sweeps(kit, path2d, skip_deep=False):
    """Elements shared by both wall variants (they wrap around corners/end walls)."""
    P = subdivide_path(P3(path2d), 0.5)
    sw = lambda prof, mat: kit.sweep(prof, P, mat, ref=(0, 1, 0), uv_mode='box')
    sw(rect_prof(-0.35, 0.08, -0.014, 0.0, r=0.004, support=0.015), DP)                     # walkway strip
    sw(rect_prof(-0.35, -0.312, -TRD, -0.014, r=0.004, support=0.0), DS)                    # trench side wall
    sw(rect_prof(-0.40, -0.35, -0.048, -0.038, r=0.002, support=0.0), DS)                   # grating ledge
    sw(poly_profile(ccw([(0.04, 0.0), (0.22, 0.0), (0.22, 0.31), (0.10, 0.31), (0.04, 0.25)]), 0.007), DS)  # kick plate
    d0, d1, y0, y1 = DUCT
    sw(rect_prof(d0, d1, y0, y1, r=0.014, support=0.022, cell=0.25), PS)                     # shoulder duct
    A = np.array([0.42, 2.99]); B = np.array([-0.15, 3.56]); n = nrm(np.array([0.707, 0.707]))
    sw(poly_profile(ccw([tuple(A), tuple(A + n * 0.03), tuple(B + n * 0.03), tuple(B)]), 0.006), PS)  # chamfer panel
    sw(rect_prof(-0.17, -0.10, 3.56, 3.62, r=0.004, support=0.0), DS)                       # deck ledge
    if not skip_deep:
        sw(rect_prof(0.46, 0.50, -TRD, 3.0, r=0.0, support=0.0, cell=0.6), DS)               # back skin


def variant_sweeps(kit, path2d, variant='A'):
    P = subdivide_path(P3(path2d), 0.5)
    Pt = subdivide_path(P3(path2d), 1.0)             # round conduits/pipes: straight runs, 1 m rings
    sw = lambda prof, mat: kit.sweep(prof, P, mat, ref=(0, 1, 0), uv_mode='box')
    if variant == 'A':
        sw(rect_prof(0.30, 0.33, 1.0, 1.48, r=0.004, support=0.02), DS)              # channel back plate
        sw(rect_prof(0.09, 0.32, 1.015, 1.045, r=0.006, support=0.015), PS)          # lower lip shelf
        sw(rect_prof(0.09, 0.32, 1.44, 1.47, r=0.006, support=0.015), PS)            # upper lip
        for (d, y, r, m) in WALL_A_CONDUITS:
            kit.sweep(circle(r, 12) + (d, y), Pt, m, ref=(0, 1, 0))
    else:
        sw(rect_prof(0.40, 0.43, 1.96, 2.56, r=0.004, support=0.02), DS)             # pipe recess back plate
        sw(rect_prof(0.09, 0.41, 1.955, 1.985, r=0.006, support=0.015), PS)          # lower lip
        for (d, y, r, m) in WALL_B_PIPES:
            kit.sweep(circle(r, 16) + (d, y), Pt, m, ref=(0, 1, 0))
        sw(rect_prof(0.30, 0.33, 0.62, 0.86, r=0.004, support=0.0), DS)              # low conduit recess back
        sw(rect_prof(0.10, 0.31, 0.605, 0.625, r=0.005, support=0.0), PS)
        sw(rect_prof(0.10, 0.31, 0.855, 0.875, r=0.005, support=0.0), PS)
        for (d, y, r, m) in WALL_B_CONDUITS:
            kit.sweep(circle(r, 10) + (d, y), Pt, m, ref=(0, 1, 0))


def wall_sweeps(kit, path2d, variant='A', skip_deep=False):
    common_sweeps(kit, path2d, skip_deep)
    variant_sweeps(kit, path2d, variant)


WALL_A_CONDUITS = [(0.205, 1.125, 0.034, PS), (0.215, 1.212, 0.022, BS), (0.215, 1.272, 0.022, BS), (0.205, 1.36, 0.03, RED)]
WALL_B_PIPES = [(0.25, 2.135, 0.075, RS), (0.26, 2.385, 0.06, PS)]
WALL_B_CONDUITS = [(0.2, 0.69, 0.028, BS), (0.2, 0.785, 0.028, PS)]


# ============================================================================================ wall bays (canonical coords X=d, Y=y, Z=u)
def _pm(kit, p=0.2):
    """Wall-plate paint variation (density pass, as on the hall walls): a share of the bay plates are dark steel. Own
    rng per piece (seeded from its name) so the bolt spins drawn from kit.rng stay as they were."""
    r = getattr(kit, '_vrng', None)
    if r is None:
        r = kit._vrng = random.Random(zlib.crc32(kit.name.encode()))
    return DS if r.random() < p else PS


def panel(kit, d, y0, y1, u0, u1, mat=PS, t=0.026, r=0.007, bolts=None, cell=0.32):
    kit.box((d, y0, u0), (d + t, y1, u1), mat, r=r, cell=cell, drop=('+x',))
    if bolts:
        kind, sp, inset = bolts
        for (yy, ua, ub) in ((y0 + inset, u0 + inset, u1 - inset), (y1 - inset, u0 + inset, u1 - inset)):
            n = max(2, int(round((ub - ua) / sp)) + 1)
            kit.bolt_row((d, yy, ua), (d, yy, ub), n, (-1, 0, 0), kind, DS)


def raised(kit, d, y0, y1, u0, u1, mat=PS, t=0.016, bolts='hex_s'):
    kit.box((d - t, y0, u0), (d, y1, u1), mat, r=0.005)
    if bolts:
        for yy in (y0 + 0.03, y1 - 0.03):
            for uu in (u0 + 0.03, u1 - 0.03):
                kit.hw(bolts, (d - t, yy, uu), (-1, 0, 0), DS)


def frame_hole(kit, d, t, y0, y1, u0, u1, hy0, hy1, hu0, hu1, mat=PS, r=0.006):
    """Plate with a rectangular opening (4 boxes)."""
    kit.box((d, y0, u0), (d + t, hy0, u1), mat, r=r)
    kit.box((d, hy1, u0), (d + t, y1, u1), mat, r=r)
    kit.box((d, hy0, u0), (d + t, hy1, hu0), mat, r=r)
    kit.box((d, hy0, hu1), (d + t, hy1, u1), mat, r=r)


def louvre(kit, d, y0, y1, u0, u1, n=None, mat=DS):
    """Recessed louvre vent: frame + angled slats + dark back."""
    kit.box((d + 0.07, y0, u0), (d + 0.08, y1, u1), DS, r=0.0, support=0)          # dark back plate
    h = y1 - y0
    n = n or max(3, int(h / 0.055))
    for i in range(n):
        yc = y0 + (i + 0.5) * h / n
        kit.obox((0.006, h / n * 1.25, u1 - u0 - 0.01), mat, T(d + 0.03, yc, (u0 + u1) / 2) @ Rz(math.radians(-38)), r=0.0, support=0, cell=0)
    # frame around
    fr = 0.025
    kit.box((d - 0.012, y0 - fr, u0 - fr), (d + 0.06, y0, u1 + fr), PS, r=0.005)
    kit.box((d - 0.012, y1, u0 - fr), (d + 0.06, y1 + fr, u1 + fr), PS, r=0.005)
    kit.box((d - 0.012, y0, u0 - fr), (d + 0.06, y1, u0), PS, r=0.005)
    kit.box((d - 0.012, y0, u1), (d + 0.06, y1, u1 + fr), PS, r=0.005)
    for yy in (y0 - fr / 2, y1 + fr / 2):
        for uu in (u0 - fr / 2, u1 + fr / 2):
            kit.hw('screw', (d - 0.012, yy, uu), (-1, 0, 0), DS)


def junction_box(kit, d, yc, uc, w=0.26, h=0.32, dep=0.12, mat=PS):
    """Wall junction box (protruding toward the corridor from wall face at d)."""
    kit.box((d - dep, yc - h / 2, uc - w / 2), (d, yc + h / 2, uc + w / 2), mat, r=0.01)
    kit.box((d - dep - 0.008, yc - h / 2 + 0.02, uc - w / 2 + 0.02), (d - dep, yc + h / 2 - 0.02, uc + w / 2 - 0.02), mat, r=0.004)
    for yy in (yc - h / 2 + 0.04, yc + h / 2 - 0.04):
        for uu in (uc - w / 2 + 0.04, uc + w / 2 - 0.04):
            kit.hw('screw', (d - dep - 0.008, yy, uu), (-1, 0, 0), BS)
    # hinge + latch
    kit.tube([(d - dep - 0.01, yc - h / 2 + 0.05, uc - w / 2 - 0.004), (d - dep - 0.01, yc + h / 2 - 0.05, uc - w / 2 - 0.004)], 0.008, BS, n=8, cap0=True, cap1=True)
    kit.box((d - dep - 0.03, yc - 0.03, uc + w / 2 - 0.035), (d - dep - 0.008, yc + 0.03, uc + w / 2 - 0.015), BS, r=0.003)
    # gland + conduit going down/up into the channel
    return (d - dep / 2, yc - h / 2, uc)


def clamp_strap(kit, u, y0, y1, d_back, d_front):
    """Vertical strap + saddle clamps for conduits in a channel at position u."""
    kit.box((d_back - 0.006, y0, u - 0.022), (d_back, y1, u + 0.022), DS, r=0.002, support=0)
    kit.hw('hex_s', (d_back - 0.006, y0 + 0.03, u), (-1, 0, 0), BS)
    kit.hw('hex_s', (d_back - 0.006, y1 - 0.03, u), (-1, 0, 0), BS)


def bay_A(kit, u0, u1, style, rng):
    """+X wall bay between frames (variant A: conduit channel at y 1.0-1.48)."""
    g = 0.005
    w = u1 - u0
    um = (u0 + u1) / 2
    # --- lower zone: two plates with gap, raised inner plates, bolts
    halves = [(u0 + g, um - 0.004), (um + 0.004, u1 - g)]
    for i, (a, b) in enumerate(halves):
        panel(kit, 0.12, 0.315, 1.0, a, b, _pm(kit), bolts=('hex_s', 0.24, 0.03))
        if style in (0, 2) or i == 1:
            raised(kit, 0.12, 0.42, 0.9, a + 0.07, b - 0.07, PS)
        else:
            # horizontal stiffener bars
            for yy in (0.52, 0.78):
                kit.box((0.088, yy - 0.012, a + 0.05), (0.12, yy + 0.012, b - 0.05), PS, r=0.004)
    # --- conduit clamps in channel
    for uu in (u0 + 0.3, u1 - 0.3):
        clamp_strap(kit, uu, 1.05, 1.44, 0.30, 0.17)
        for (d, y, r, m) in WALL_A_CONDUITS:
            kit.tube([(d, y, uu - 0.018), (d, y, uu + 0.018)], r + 0.006, DS, n=12, cap0=True, cap1=True, max_len=0)
    # --- upper zone
    hy0, hy1 = 1.62, 2.38
    hu0, hu1 = u0 + 0.16, u1 - 0.16
    if style == 1:
        hu1 = um - 0.06
    frame_hole(kit, 0.12, 0.026, 1.475, 2.575, u0 + g, u1 - g, hy0, hy1, hu0, hu1, _pm(kit, 0.15))
    # raised frame ring around opening
    fr = 0.045
    kit.box((0.104, hy0 - fr, hu0 - fr), (0.12, hy0, hu1 + fr), PS, r=0.005)
    kit.box((0.104, hy1, hu0 - fr), (0.12, hy1 + fr, hu1 + fr), PS, r=0.005)
    kit.box((0.104, hy0, hu0 - fr), (0.12, hy1, hu0), PS, r=0.005)
    kit.box((0.104, hy0, hu1), (0.12, hy1, hu1 + fr), PS, r=0.005)
    for yy in (hy0 - fr / 2, hy1 + fr / 2):
        n = max(3, int((hu1 - hu0) / 0.2))
        kit.bolt_row((0.104, yy, hu0 - fr / 2), (0.104, yy, hu1 + fr / 2), n, (-1, 0, 0), 'hex_s', DS)
    # recess content
    kit.box((0.20, hy0, hu0), (0.215, hy1, hu1), DS, r=0.0, support=0)   # recess back
    for yy, sgn in ((hy0, 1), (hy1, -1)):
        kit.box((0.12, yy - 0.002 if sgn > 0 else yy, hu0), (0.215, yy if sgn > 0 else yy + 0.002, hu1), DS, r=0.0, support=0)
    if style == 0:
        louvre(kit, 0.15, hy0 + 0.04, hy1 - 0.04, hu0 + 0.04, hu1 - 0.04)
    elif style == 1:
        # vertical stiffeners + gauge box
        for k in range(3):
            uu = hu0 + (k + 0.5) * (hu1 - hu0) / 3
            kit.box((0.15, hy0, uu - 0.01), (0.2, hy1, uu + 0.01), DS, r=0.003)
        junction_box(kit, 0.12, 1.95, (um + u1) / 2 + 0.02, w=0.30, h=0.42, dep=0.13)
        # conduit from box down into channel
        uc = (um + u1) / 2 + 0.02
        kit.tube([(0.06, 1.74, uc), (0.06, 1.56, uc), (0.16, 1.46, uc), (0.2, 1.40, uc)], 0.016, BS, n=8, fillet=0.06, cap1=True)
    else:
        # pipe stub with valve wheel and bracket
        kit.box((0.2, hy0, hu0), (0.21, hy1, hu1), DS, support=0)
        yc = (hy0 + hy1) / 2
        kit.tube([(0.2, yc, hu0 + 0.02), (0.06, yc, hu0 + 0.02), (0.06, yc, hu1 - 0.2)], 0.035, RS, n=12, fillet=0.1, cap1=True)
        valve(kit, (0.06, yc, hu1 - 0.2), (0, 0, 1), 0.035)
    # stencil sign plate on the lower zone
    if style == 2:
        kit.box((0.112, 0.86, u0 + 0.25), (0.12, 0.96, u0 + 0.7), BS, r=0.003)
        for uu in (u0 + 0.27, u0 + 0.68):
            kit.hw('rivet_s', (0.112, 0.91, uu), (-1, 0, 0), BS)


def bay_B(kit, u0, u1, style, rng, vent=None):
    """-X wall bay (variant B: tall lower panels, low conduit recess 0.6-0.88, pipe recess 1.96-2.56)."""
    g = 0.005
    um = (u0 + u1) / 2
    # lower kick zone panel (0.315 - 0.6)
    panel(kit, 0.12, 0.315, 0.6, u0 + g, u1 - g, _pm(kit), bolts=('hex_s', 0.24, 0.03))
    # clamps for low conduits
    for uu in (u0 + 0.25, u1 - 0.25):
        clamp_strap(kit, uu, 0.63, 0.85, 0.30, 0.17)
        for (d, y, r, m) in WALL_B_CONDUITS:
            kit.tube([(d, y, uu - 0.016), (d, y, uu + 0.016)], r + 0.006, DS, n=10, cap0=True, cap1=True, max_len=0)
    # main tall panel zone 0.88 - 1.955
    if vent is not None:
        vu0, vu1, vy0, vy1 = vent
        frame_hole(kit, 0.12, 0.026, 0.88, 1.955, u0 + g, u1 - g, vy0, vy1, vu0, vu1, PS)
    elif style == 0:
        # access hatch with handles and hinges
        panel(kit, 0.12, 0.88, 1.955, u0 + g, u1 - g, _pm(kit), bolts=('hex_s', 0.24, 0.03))
        ha, hb = u0 + 0.35, u1 - 0.35
        kit.box((0.095, 1.0, ha), (0.12, 1.83, hb), PS, r=0.008)
        kit.box((0.088, 1.03, ha + 0.03), (0.095, 1.80, hb - 0.03), PS, r=0.004)
        for yy in (1.1, 1.73):
            kit.tube([(0.095, yy, ha - 0.02), (0.095, yy + 0.05, ha - 0.02)], 0.012, BS, n=8, cap0=True, cap1=True, max_len=0)
        for yy in (1.3, 1.53):
            handle(kit, 0.088, yy, hb - 0.08)
        kit.box((0.083, 1.38, ha + 0.12), (0.088, 1.47, ha + 0.4), BS, r=0.002)   # label plate
    else:
        # two vertical plates + diagonal stiffener + small vent
        for (a, b) in ((u0 + g, um - 0.004), (um + 0.004, u1 - g)):
            panel(kit, 0.12, 0.88, 1.955, a, b, _pm(kit), bolts=('hex_s', 0.24, 0.03))
        raised(kit, 0.12, 0.96, 1.87, u0 + 0.08, um - 0.08, PS)
        louvre(kit, 0.12, 1.25, 1.6, um + 0.18, u1 - 0.18, n=6)
    # pipe brackets in upper recess
    for uu in (u0 + 0.35, u1 - 0.35):
        kit.box((0.395, 1.99, uu - 0.03), (0.40, 2.55, uu + 0.03), DS, r=0.002, support=0)
        for (d, y, r, m) in WALL_B_PIPES:
            kit.box((d, y - r - 0.06, uu - 0.02), (0.395, y - r, uu + 0.02), DS, r=0.003)   # bracket arm
            kit.lathe([(r + 0.008, -0.022), (r + 0.008, 0.022)], DS, 16, M=T(d, y, uu) @ Rx(math.pi / 2))
            kit.hw('hex_s', (d - r - 0.01, y, uu), (-1, 0, 0), BS)
    # pipe flange in the middle of the bay
    for (d, y, r, m) in WALL_B_PIPES:
        flange(kit, (d, y, um), (0, 0, 1), r, m)
    # upper panel strip 2.56-2.575 trim
    kit.box((0.09, 2.555, u0 + g), (0.40, 2.585, u1 - g), PS, r=0.005)


def handle(kit, d, y, u, w=0.16):
    kit.tube([(d, y, u - w / 2), (d - 0.05, y, u - w / 2 + 0.03), (d - 0.05, y, u + w / 2 - 0.03), (d, y, u + w / 2)], 0.01, BS,
             n=8, fillet=0.025, max_len=0)
    for uu in (u - w / 2, u + w / 2):
        kit.lathe([(0.0, 0.0), (0.02, 0.0), (0.02, 0.008), (0.0, 0.008)], BS, 10, M=basis_y_to((-1, 0, 0), (d, y, uu)))


def flange(kit, pos, axis, r, mat=PS, nb=8):
    R = r + 0.035
    M = basis_y_to(axis, pos)
    kit.lathe([(r + 0.002, -0.022), (R, -0.022), (R, 0.022), (r + 0.002, 0.022)], mat, 24, M=M)
    for k in range(nb):
        a = TAU * (k + 0.5) / nb
        sgn = 1 if k % 2 == 0 else -1
        lp = np.array([math.cos(a) * (r + 0.02), sgn * 0.022, math.sin(a) * (r + 0.02)])
        wp = M[:3, :3] @ lp + M[:3, 3]
        kit.hw('hex_s', wp, M[:3, :3] @ np.array([0, sgn, 0.0]), DS)


def valve(kit, pos, axis, r):
    """Gate valve body + hand wheel on a pipe end/stub."""
    M = basis_y_to(axis, pos)
    kit.lathe([(r * 1.6, -0.05), (r * 1.6, 0.05), (r * 1.0, 0.07), (r * 1.0, 0.07)], RS, 16, M=M)
    kit.lathe([(r + 0.03, 0.05), (r + 0.03, 0.075), (0.0, 0.075)], RS, 16, M=M)
    # stem + wheel (perpendicular, toward corridor -x)
    top = np.asarray(pos) + np.array([-0.17, 0, 0])
    kit.tube([np.asarray(pos) + np.array([-r * 1.4, 0, 0]), top], 0.012, BS, n=8, max_len=0)
    wheel(kit, top, (-1, 0, 0), 0.11)


def wheel(kit, pos, axis, R, mat=RED):
    M = basis_y_to(axis, pos)
    # rim torus
    ring = [np.array([R * math.cos(a), 0.0, R * math.sin(a)]) for a in np.linspace(0, TAU, 25)]
    ring = [M[:3, :3] @ p + M[:3, 3] for p in ring]
    kit.add(sweep(circle(0.011, 8), np.array(ring), ref=tuple(M[:3, 1])), mat)
    for k in range(4):
        a = TAU * k / 4 + 0.3
        p1 = M[:3, :3] @ np.array([R * math.cos(a), 0.0, R * math.sin(a)]) + M[:3, 3]
        kit.tube([M[:3, 3], p1], 0.007, mat, n=6, max_len=0)
    kit.lathe([(0.0, -0.02), (0.022, -0.02), (0.022, 0.02), (0.0, 0.02)], mat, 10, M=M)


# ============================================================================================ floor
def grating_region(kit, x0, x1, z0, z1, nx=None, nz=None, gap=0.006):
    """Grating panels (frame + alpha plane) tiling a rectangle. Top surface y=0."""
    nx = nx or max(1, int(round((x1 - x0) / 1.15)))
    nz = nz or max(1, int(round((z1 - z0) / 1.0)))
    xs = np.linspace(x0, x1, nx + 1); zs = np.linspace(z0, z1, nz + 1)
    for i in range(nx):
        for j in range(nz):
            a0, a1 = xs[i] + gap / 2, xs[i + 1] - gap / 2
            b0, b1 = zs[j] + gap / 2, zs[j + 1] - gap / 2
            fw, fd = 0.012, 0.034
            # perimeter flat bars
            for bb in (((a0, -fd, b0), (a0 + fw, 0.0, b1)), ((a1 - fw, -fd, b0), (a1, 0.0, b1)),
                       ((a0 + fw, -fd, b0), (a1 - fw, 0.0, b0 + fw)), ((a0 + fw, -fd, b1 - fw), (a1 - fw, 0.0, b1))):
                kit.box(bb[0], bb[1], BS, r=0.0, support=0, cell=0, drop=('-y',))
            # alpha grating plane (top) + bottom plane for bar depth
            kit.add(quad((a0 + fw, -0.001, b0 + fw), (a0 + fw, -0.001, b1 - fw), (a1 - fw, -0.001, b1 - fw), (a1 - fw, -0.001, b0 + fw)), GR)
            # real heavy load bars every ~0.2 m (along z) give true depth under the alpha texture
            nb = max(2, int((a1 - a0) / 0.2))
            for k in range(1, nb):
                xx = a0 + (a1 - a0) * k / nb
                kit.box((xx - 0.004, -fd, b0 + fw), (xx + 0.004, -0.003, b1 - fw), BS, r=0.0, support=0, cell=0)
            # lifting slots / corner screws
            for (xx, zz) in ((a0 + 0.03, b0 + 0.03), (a1 - 0.03, b1 - 0.03), (a0 + 0.03, b1 - 0.03), (a1 - 0.03, b0 + 0.03)):
                kit.hw('screw', (xx, 0.0, zz), (0, 1, 0), BS)
    return xs, zs


def trench_floor(kit, x0, x1, z0, z1):
    kit.box((x0, -TRD - 0.05, z0), (x1, -TRD, z1), DS, r=0.0, support=0, cell=0.5)
    # drain gutter line + cross ribs
    for zz in np.arange(z0 + 0.5, z1 - 0.1, 1.0):
        kit.box((x0, -TRD, zz - 0.015), (x1, -TRD + 0.02, zz + 0.015), DS, r=0.003, support=0)


def bearers(kit, x0, x1, zlist, half=None):
    for zz in zlist:
        kit.box((x0, -0.13, zz - 0.025), (x1, -0.048, zz + 0.025), DS, r=0.004, support=0)
    if half:
        for (zz, s) in half:
            a, b = (zz, zz + 0.025) if s > 0 else (zz - 0.025, zz)
            kit.box((x0, -0.13, a), (x1, -0.048, b), DS, r=0.004, support=0)


TRENCH_PIPES = [(-0.62, -0.27, 0.12, RS), (-0.25, -0.315, 0.08, PS), (0.88, -0.30, 0.06, RED)]
TRENCH_TRAY = (0.08, 0.62, -0.405, 0.07)
TRENCH_CABLES = [(0.13, -0.37, 0.026), (0.19, -0.372, 0.022), (0.245, -0.368, 0.028), (0.305, -0.372, 0.02), (0.36, -0.37, 0.026),
                 (0.42, -0.372, 0.022), (0.48, -0.369, 0.026), (0.55, -0.372, 0.02), (0.205, -0.33, 0.02), (0.33, -0.332, 0.022),
                 (0.46, -0.333, 0.02)]


def trench_services(kit, path, supports_u=(), flanges_u=(), cap_end=False):
    """Pipes + cable tray swept along a centre-line path (y=0 plane path, profiles in absolute (x_offset, y))."""
    P = subdivide_path(path, 0.5)
    for (x, y, r, m) in TRENCH_PIPES:
        kit.sweep(circle(r, 20 if r > 0.09 else 16) + (x, y), P, m, ref=(0, 1, 0), cap1=cap_end)
    x0, x1, y0, h = TRENCH_TRAY
    kit.sweep(U_profile(x0, x1, y0, h), P, BS, ref=(0, 1, 0), uv_mode='box')
    Pc = subdivide_path(path, 1.0)                   # cables: straight runs, 1 m rings are plenty
    for (x, y, r) in TRENCH_CABLES:
        kit.sweep(circle(r, 8) + (x, y), Pc, RB, ref=(0, 1, 0))
    for u in supports_u:
        M = path_frame(path, u)
        with kit.at(M):
            for (x, y, r, m) in TRENCH_PIPES:
                # saddle block + U-bolt  (local: X = left (=-x for +z paths!), use B axis = left)
                xl = x
                kit.box((xl - r * 0.8, -TRD, -0.04), (xl + r * 0.8, y - r * 0.55, 0.04), DS, r=0.006)
                arc = [np.array([xl + (r + 0.008) * math.cos(a), y + (r + 0.008) * math.sin(a), 0.0]) for a in np.linspace(0, math.pi, 13)]
                arc = [arc[0] + np.array([0, -r * 0.5, 0])] + arc + [arc[-1] + np.array([0, -r * 0.5, 0])]
                kit.add(sweep(circle(0.007, 6), np.array(arc), ref=(0, 0, 1)), BS)
                for sx in (-1, 1):
                    kit.hw('hex_s', (xl + sx * (r + 0.008), y - r * 0.55, 0.0), (0, 1, 0), BS)
            kit.box((x0 - 0.02, -TRD, -0.03), (x1 + 0.02, y0, 0.03), DS, r=0.004)  # tray support
    for u in flanges_u:
        M = path_frame(path, u)
        with kit.at(M):
            for (x, y, r, m) in TRENCH_PIPES:
                flange(kit, (x, y, 0.0), (0, 0, 1), r, m, nb=8 if r > 0.07 else 6)


# ============================================================================================ ceiling
CEIL_PIPES = [(-0.50, 3.31, 0.065, PS), (-0.68, 3.30, 0.05, RED), (-0.84, 3.29, 0.045, BS)]
TRAY = (0.30, 0.86, 3.24, 0.09)
TRAY_CABLES = [(0.34, 3.272, 0.026), (0.395, 3.27, 0.022), (0.445, 3.274, 0.03), (0.505, 3.27, 0.022), (0.555, 3.272, 0.026),
               (0.61, 3.27, 0.02), (0.66, 3.274, 0.03), (0.72, 3.27, 0.022), (0.775, 3.272, 0.026), (0.825, 3.27, 0.018),
               (0.42, 3.31, 0.02), (0.53, 3.312, 0.024), (0.64, 3.31, 0.02), (0.75, 3.312, 0.022)]


def ceiling_services(kit, path, hangers_u=(), rail=True, tray=True, pipes=True, cap_end=False):
    P = subdivide_path(path, 0.5)
    if rail:
        kit.sweep(C_profile(-0.03, 0.03, RAIL_Y, RAIL_Y + 0.045), P, DS, ref=(0, 1, 0), uv_mode='box')
    if tray:
        x0, x1, y0, h = TRAY
        kit.sweep(U_profile(x0, x1, y0, h, t=0.004, lip=0.014), P, BS, ref=(0, 1, 0), uv_mode='box')
        Pc = subdivide_path(path, 1.0)
        for (x, y, r) in TRAY_CABLES:
            kit.sweep(circle(r, 8) + (x, y), Pc, RB, ref=(0, 1, 0))
    if pipes:
        for (x, y, r, m) in CEIL_PIPES:
            kit.sweep(circle(r, 16) + (x, y), P, m, ref=(0, 1, 0), cap1=cap_end)
    for u in hangers_u:
        M = path_frame(path, u)
        with kit.at(M):
            if pipes:
                # trapeze: strut under pipes + 2 rods to deck + U-bolts
                ys = 3.22
                kit.box((-0.96, ys - 0.042, -0.022), (-0.38, ys, 0.022), DS, r=0.004)
                for xx in (-0.93, -0.41):
                    kit.tube([(xx, ys, 0.0), (xx, DECK_Y, 0.0)], 0.009, BS, n=8, max_len=0)
                    kit.hw('hex_s', (xx, ys - 0.042, 0.0), (0, -1, 0), BS)
                for (x, y, r, m) in CEIL_PIPES:
                    arc = [np.array([x + (r + 0.007) * math.cos(a), y + (r + 0.007) * math.sin(a), 0.0]) for a in np.linspace(0, math.pi, 13)]
                    arc = [np.array([arc[0][0], ys, 0.0])] + arc + [np.array([arc[-1][0], ys, 0.0])]
                    kit.add(sweep(circle(0.0065, 6), np.array(arc), ref=(0, 0, 1)), BS)
            if tray:
                x0, x1, y0, h = TRAY
                kit.box((x0 - 0.05, y0 - 0.04, -0.022), (x1 + 0.05, y0, 0.022), DS, r=0.004)
                for xx in (x0 - 0.03, x1 + 0.03):
                    kit.tube([(xx, y0, 0.0), (xx, DECK_Y, 0.0)], 0.009, BS, n=8, max_len=0)
            if rail:
                kit.tube([(0.0, RAIL_Y + 0.045, 0.0), (0.0, DECK_Y, 0.0)], 0.009, BS, n=8, max_len=0)
                kit.box((-0.04, RAIL_Y + 0.045, -0.03), (0.04, RAIL_Y + 0.055, 0.03), DS, r=0.002)


def deck(kit, x0, x1, z0, z1, stiff_x=(-0.95, -0.3, 0.3, 0.95), stiff_z=None):
    nu = max(1, int(round((x1 - x0) / 0.5))); nv = max(1, int(round((z1 - z0) / 0.5)))
    kit.plane((x0, DECK_Y, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), nu, nv, DS)   # normal = x cross z = -y (faces down)
    for xx in stiff_x:
        if x0 < xx < x1:
            kit.box((xx - 0.006, DECK_Y - 0.09, z0), (xx + 0.006, DECK_Y, z1), DS, r=0.0, support=0, cell=0, drop=('+y',))
            kit.box((xx - 0.035, DECK_Y - 0.1, z0), (xx + 0.035, DECK_Y - 0.09, z1), DS, r=0.002, support=0, cell=0)
    for zz in (stiff_z or []):
        if z0 < zz < z1:
            kit.box((x0, DECK_Y - 0.09, zz - 0.006), (x1, DECK_Y, zz + 0.006), DS, r=0.0, support=0, cell=0, drop=('+y',))


# ============================================================================================ pieces
def straight_walls(kit, variant_pos='A', variant_neg='B', styles_pos=(0, 1), styles_neg=(0, 1), vent=None, skip_bays=(),
                   sweeps_pos=None):
    # +X wall: travel +z ; -X wall: travel -z
    if sweeps_pos: sweeps_pos(kit)
    else: wall_sweeps(kit, [(CW, 0.0), (CW, ML)], variant_pos)
    wall_sweeps(kit, [(-CW, ML), (-CW, 0.0)], variant_neg)
    rng = kit.rng
    M, _ = seg_frame((CW, 0.0), (CW, ML))
    with kit.at(M):
        for (a, b), st in zip(((0.09, 1.89), (2.11, 3.91)), styles_pos):
            if ('+', a) in skip_bays: continue
            (bay_A if variant_pos == 'A' else bay_B)(kit, a, b, st, rng)
        duct_flanges(kit, (1.0, 3.0))
        chamfer_ribs(kit, (0.6, 1.4, 2.6, 3.4))
    M, _ = seg_frame((-CW, ML), (-CW, 0.0))
    with kit.at(M):
        for (a, b), st in zip(((0.09, 1.89), (2.11, 3.91)), styles_neg):
            if ('-', a) in skip_bays: continue
            v = vent if (vent is not None and a < vent[0] < b) else None
            (bay_A if variant_neg == 'A' else bay_B)(kit, a, b, st, rng, **({'vent': v} if variant_neg == 'B' else {}))
        duct_flanges(kit, (1.0, 3.0))
        chamfer_ribs(kit, (0.6, 1.4, 2.6, 3.4))


def duct_flanges(kit, us):
    d0, d1, y0, y1 = DUCT
    for u in us:
        kit.sweep(rect_prof(d0 - 0.018, d1, y0 - 0.018, y1 + 0.018, r=0.006, support=0.0), np.array([(0, 0, u - 0.02), (0, 0, u + 0.02)]), PS,
                  ref=(0, 1, 0), uv_mode='box', cap0=True, cap1=True)
        for yy in np.linspace(y0 + 0.03, y1 - 0.03, 5):
            kit.hw('hex_s', (d0 - 0.018, yy, u - 0.02), (0, 0, -1), DS)
            kit.hw('hex_s', (d0 - 0.018, yy, u + 0.02), (0, 0, 1), DS)
        for dd in np.linspace(d0 + 0.04, d1 - 0.04, 4):
            kit.hw('hex_s', (dd, y0 - 0.018, u - 0.02), (0, 0, -1), DS)
            kit.hw('hex_s', (dd, y0 - 0.018, u + 0.02), (0, 0, 1), DS)


def chamfer_ribs(kit, us):
    """Small stiffener gussets on the chamfer panel underside (visible looking up)."""
    for u in us:
        pts = [(0.40, 2.99), (-0.15, 3.56), (-0.12, 3.56), (0.40, 3.03)]
        n = nrm(np.array([-0.707, -0.707]))
        g = [(0.36, 3.03), (-0.1, 3.5), (-0.1 + n[0] * 0.05, 3.5 + n[1] * 0.05), (0.36 + n[0] * 0.05, 3.03 + n[1] * 0.05)]
        kit.add(slab_xy(g, u - 0.006, u + 0.006), PS)


def corr_straight(name='corr_straight_a', seed=11, variant_pos='A', variant_neg='B', styles_pos=(0, 1), styles_neg=(0, 1),
                  vent=None, extra=None, skip_bays=(), sweeps_pos=None, ceiling_extra=None, mid_leg_pos_y0=None):
    kit = Kit(name, seed)
    straight_walls(kit, variant_pos, variant_neg, styles_pos, styles_neg, vent=vent, skip_bays=skip_bays, sweeps_pos=sweeps_pos)
    portal(kit, 'j0', 0.0); portal(kit, 'mid', 2.0, leg_pos_y0=mid_leg_pos_y0); portal(kit, 'j1', ML)
    # floor
    trench_floor(kit, -TRW, TRW, 0.0, ML)
    grating_region(kit, -TRW + 0.008, TRW - 0.008, 0.0, ML, nx=2, nz=4)
    bearers(kit, -TRW, TRW, (1.0, 2.0, 3.0), half=((0.0, 1), (ML, -1)))
    # central longitudinal T stringer
    kit.box((-0.03, -0.048, 0.0), (0.03, -0.036, ML), DS, r=0.002, support=0)
    kit.box((-0.005, -0.15, 0.0), (0.005, -0.048, ML), DS, r=0.0, support=0)
    trench_services(kit, P3([(0, 0), (0, ML)]), supports_u=(1.0, 3.0), flanges_u=(2.0,))
    # ceiling
    deck(kit, -1.42, 1.42, 0.0, ML, stiff_z=(1.0, 3.0))
    ceiling_services(kit, P3([(0, 0), (0, ML)]), hangers_u=(1.0, 3.0))
    if extra: extra(kit)
    # collision
    kit.col_box((-1.8, -0.3, 0.0), (1.8, 0.0, ML))
    kit.col_box((CW, 0.0, 0.0), (1.8, CH, ML)); kit.col_box((-1.8, 0.0, 0.0), (-CW, CH, ML))
    kit.col_box((-1.8, CH, 0.0), (1.8, CH + 0.3, ML))
    return kit


# ============================================================================================ shared piece parts
def corner_guard(kit, x, z, sx, sz, w=0.26):
    """Hazard-painted guard on a convex wall corner at plan point (x,z); solid quadrant toward (sx,sz)."""
    x1, z1 = x + sx * w, z + sz * w
    kit.box((x, 0.0, z), (x1, CH, z1), HZ, r=0.045, cell=0.4)
    # rubber bumper strips at hip height + bolts
    for yy in (0.25, 1.2, 2.2):
        kit.hw('hex', (x, yy, z + sz * w * 0.5), (-sx, 0, 0), DS)
        kit.hw('hex', (x + sx * w * 0.5, yy, z), (0, 0, -sz), DS)


def corner_flange(kit, u0, u1):
    """Vertical flange strip at a concave corner, in canonical wall coords (d=0 face)."""
    kit.box((0.0, 0.0, u0), (0.03, CH, u1), DS, r=0.006, cell=0.4, drop=('+x',))
    kit.box((0.03, 0.0, (u0 + u1) / 2 - 0.009), (0.45, CH, (u0 + u1) / 2 + 0.009), DS, r=0.0, support=0, cell=0)
    n = 8
    for yy in np.linspace(0.2, CH - 0.15, n):
        kit.hw('rivet', (0.0, yy, u0 + 0.035), (-1, 0, 0), DS)
        kit.hw('rivet', (0.0, yy, u1 - 0.035), (-1, 0, 0), DS)


def wall_post(kit, u):
    """Vertical I-section wall post (no ceiling portal) at u, canonical wall coords."""
    kit.box((0.0, 0.448, u - 0.11), (0.028, CH, u + 0.11), DS, r=0.006, cell=0.4)
    kit.box((0.0, 0.0, u - 0.11), (0.028, 0.448, u + 0.11), HZ, r=0.006)
    kit.box((0.028, 0.0, u - 0.009), (0.44, CH + 0.3, u + 0.009), DS, r=0.0, support=0, cell=0)
    for yy in np.linspace(0.6, CH - 0.1, 14):
        for o in (-0.085, 0.085): kit.hw('rivet', (0.0, yy, u + o), (-1, 0, 0), DS)
    for yy in (0.06, 0.39):
        for o in (-0.08, 0.08): kit.hw('hex', (0.0, yy, u + o), (-1, 0, 0), DS)


def bays_on_segment(kit, a, b, variant, bays, styles, vent=None, posts=()):
    M, L = seg_frame(a, b)
    with kit.at(M):
        for (u0, u1), st in zip(bays, styles):
            if variant == 'A': bay_A(kit, u0, u1, st, kit.rng)
            else: bay_B(kit, u0, u1, st, kit.rng, vent=(vent if (vent and u0 < vent[0] < u1) else None))
        for u in posts: wall_post(kit, u)
        n_fl = [u for u in np.arange(1.0, L - 0.3, 2.0)]
        duct_flanges(kit, n_fl)
        chamfer_ribs(kit, [u for u in np.arange(0.6, L - 0.2, 0.8)])
    return M


def joint_frame_at(kit, M, kind):
    with kit.at(M): portal(kit, kind, 0.0)


M_EXIT = T(2.0, 0.0, 2.0) @ Ry(math.pi / 2)   # branch/exit frame: local +z -> world +x, local +x -> world -z


# ============================================================================================ corr_rib
def corr_rib(name='corr_rib', seed=21):
    kit = Kit(name, seed)
    D = 0.175
    path = portal_path(0.0)
    up = path.copy(); up[0, 1] = 0.6; up[-1, 1] = 0.6
    Pu = subdivide_path(up, 0.4)
    # face: two edge flanges on the clear boundary + recessed centre channel
    for (a, b) in ((-D, -0.105), (0.105, D)):
        kit.sweep(rect_prof(0.0, 0.05, a, b, r=0.008, support=0.018), Pu, DS, ref=(0, 0, 1), uv_mode='box')
    kit.sweep(rect_prof(0.032, 0.06, -0.105, 0.105, r=0.004, support=0.0), Pu, DS, ref=(0, 0, 1), uv_mode='box')
    # side webs + outer plate
    P = subdivide_path(path, 0.4)
    for s_ in (-1, 1):
        a, b = sorted((s_ * D, s_ * (D - 0.02)))
        kit.sweep(rect_prof(0.05, 0.52, a, b, r=0.004, support=0.0), P, DS, ref=(0, 0, 1), uv_mode='box')
    kit.sweep(rect_prof(0.50, 0.52, -D, D, r=0.0, support=0.0), P, DS, ref=(0, 0, 1), uv_mode='box')
    # hazard feet
    for sx in (-1, 1):
        kit.box((sx * 1.5, 0.0, -D), (sx * 1.56, 0.598, D), HZ, r=0.01, cell=0.3)
        for yy in (0.08, 0.5):
            for zz in (-0.13, 0.13): kit.hw('hex_l', (sx * 1.5, yy, zz), (-sx, 0, 0), DS)
    # bolt rows along both edge flanges, stiffener blocks in channel
    for off in (-0.14, 0.14):
        rivets_along(kit, up, 0.0, off, 0.24, kind='hex')
    L = path_len(up)
    for u in np.arange(0.35, L, 0.7):
        p, t = path_at(up, u)
        B = np.cross(np.array([0, 0, 1.0]), t)
        M = np.eye(4); M[:3, 0] = B; M[:3, 1] = t; M[:3, 2] = (0, 0, 1); M[:3, 3] = p
        kit.obox((0.03, 0.05, 0.2), DS, M @ T(0.017 + 0.0, 0, 0), r=0.004)
    # vertical conduit in the channel of the +X leg (rib-mounted cable riser)
    kit.tube([(1.5 + 0.03, 0.62, 0.05), (1.5 + 0.03, 2.95, 0.05), (1.32, 3.12, 0.05), (1.0, 3.12, 0.05)], 0.018, BS, n=8, fillet=0.12)
    for yy in np.arange(0.9, 2.9, 0.5):
        kit.box((1.5 + 0.012, yy - 0.012, 0.02), (1.5 + 0.05, yy + 0.012, 0.08), BS, r=0.003)
    # fish plates on the side faces at mid height + penetration sleeves for continuous wall elements
    for sz in (-1, 1):
        zf = sz * D
        for sx in (-1, 1):
            # fish plate (protrudes 2 cm in z)
            kit.box((sx * 1.5, 1.35, zf), (sx * 1.62, 1.85, zf + sz * 0.02), DS, r=0.004)
            for yy in (1.42, 1.6, 1.78):
                kit.hw('hex_s', (sx * 1.55, yy, zf + sz * 0.02), (0, 0, sz), DS)
            # duct sleeve
            d0, d1, y0, y1 = DUCT
            ring = [((d0 - 0.03, y0 - 0.03), (d1 + 0.02, y0)), ((d0 - 0.03, y1), (d1 + 0.02, y1 + 0.03)),
                    ((d0 - 0.03, y0), (d0, y1))]
            for (pa, pb) in ring:
                kit.box((sx * (CW + pa[0]), pa[1], zf), (sx * (CW + pb[0]), pb[1], zf + sz * 0.025), PS, r=0.004)
        # conduit sleeves: +X leg = variant A, -X leg = variant B
        for (d, y, r, m) in WALL_A_CONDUITS:
            kit.lathe([(r + 0.002, 0.0), (r + 0.016, 0.0), (r + 0.016, 0.03), (r + 0.002, 0.03)], DS, 12, M=basis_y_to((0, 0, sz), (CW + d, y, zf)))
        for (d, y, r, m) in WALL_B_PIPES + WALL_B_CONDUITS:
            kit.lathe([(r + 0.002, 0.0), (r + 0.02, 0.0), (r + 0.02, 0.035), (r + 0.002, 0.035)], DS, 16, M=basis_y_to((0, 0, sz), (-CW - d, y, zf)))
    # hazard threshold plate across the floor (12 mm)
    kit.box((-CW, 0.0, -D), (CW, 0.012, D), HZ, r=0.004, cell=0.5)
    for xx in np.linspace(-1.4, 1.4, 8):
        for zz in (-D + 0.03, D - 0.03): kit.hw('screw', (xx, 0.012, zz), (0, 1, 0), BS)
    kit.col_box((CW, 0.0, -D), (CW + 0.5, CH, D)); kit.col_box((-CW - 0.5, 0.0, -D), (-CW, CH, D))
    kit.col_box((-CW - 0.5, CH, -D), (CW + 0.5, CH + 0.6, D))
    return kit


# ============================================================================================ corr_corner
def corr_corner(name='corr_corner', seed=31):
    kit = Kit(name, seed)
    outer = [(2.0, 3.5), (-CW, 3.5), (-CW, 0.0)]
    inner = [(CW, 0.0), (CW, 0.5), (2.0, 0.5)]
    wall_sweeps(kit, outer, 'B')
    wall_sweeps(kit, inner, 'A', skip_deep=True)
    # bays on the outer wall
    M1 = bays_on_segment(kit, outer[0], outer[1], 'B', [(0.09, 1.6), (1.82, 3.25)], (0, 1), posts=(1.71,))
    with kit.at(M1): corner_flange(kit, 3.25, 3.5)
    M2 = bays_on_segment(kit, outer[1], outer[2], 'B', [(0.25, 1.69), (1.91, 3.41)], (1, 0), posts=(1.8,))
    with kit.at(M2): corner_flange(kit, 0.0, 0.25)
    # inner convex corner guard
    corner_guard(kit, CW, 0.5, 1, -1)
    with kit.at(seg_frame(inner[0], inner[1])[0]):
        panel(kit, 0.12, 0.315, 2.575, 0.095, 0.24, PS)
    with kit.at(seg_frame(inner[1], inner[2])[0]):
        panel(kit, 0.12, 0.315, 2.575, 0.26, 0.405, PS)
    # joint frames
    portal(kit, 'j0', 0.0)
    joint_frame_at(kit, M_EXIT, 'j1')
    # floor
    trench_floor(kit, -TRW, TRW, 0.0, 0.85); trench_floor(kit, -TRW, 2.0, 0.85, 3.5 - 0.35)
    grating_region(kit, -TRW + 0.008, TRW - 0.008, 0.0, 0.85, nx=2, nz=1)
    grating_region(kit, -TRW + 0.008, 2.0, 0.85, 3.15 - 0.008, nx=3, nz=2)
    bearers(kit, -TRW, TRW, (0.85,), half=((0.0, 1),))
    kit.box((-TRW, -0.13, 2.0 - 0.025), (2.0, -0.048, 2.0 + 0.025), DS, r=0.004, support=0)
    for xx in (0.0,):
        kit.box((xx - 0.025, -0.13, 0.0), (xx + 0.025, -0.048, 0.85), DS, r=0.004, support=0)
    for xx in (-TRW + 3.15 / 3, -TRW + 2 * 3.15 / 3):
        kit.box((xx - 0.025, -0.13, 0.85), (xx + 0.025, -0.048, 3.15), DS, r=0.004, support=0)
    kit.box((2.0 - 0.025, -0.13, 0.85), (2.0, -0.048, 3.15), DS, r=0.004, support=0)
    cpath = fillet_path(P3([(0, 0), (0, 2.0), (2.0, 2.0)]), 1.0, 10)
    trench_services(kit, cpath, supports_u=(0.5,), flanges_u=(path_len(cpath) - 0.45,))
    # ceiling
    deck(kit, -1.42, 2.0, 0.0, 3.42, stiff_x=(-0.95, -0.3), stiff_z=(2.65,))
    ceiling_services(kit, cpath, hangers_u=(0.6, path_len(cpath) - 0.5))
    # diagonal corner beam above services (bottom at 3.5)
    a = np.array([-1.42, 3.5, 3.42]); b = np.array([CW, 3.5, 0.5])
    kit.sweep(rect_prof(-0.09, 0.09, 0.0, 0.12, r=0.006),
              subdivide_path(np.array([a, b]), 0.5), DS, ref=(0, 1, 0), uv_mode='box')
    for t in np.linspace(0.08, 0.92, 9):
        p = a + (b - a) * t
        kit.hw('hex', p, (0, -1, 0), DS)
    # collision
    kit.col_box((-1.8, -0.3, 0.0), (2.0, 0.0, 3.8))
    kit.col_box((-1.8, 0.0, 0.0), (-CW, CH, 3.8)); kit.col_box((-CW, 0.0, 3.5), (2.0, CH, 3.8))
    kit.col_box((CW, 0.0, 0.0), (2.0, CH, 0.5))
    kit.col_box((-1.8, CH, 0.0), (2.0, CH + 0.3, 3.8))
    return kit


# ============================================================================================ corr_t
def corr_t(name='corr_t', seed=41):
    kit = Kit(name, seed)
    left = [(-CW, ML), (-CW, 0.0)]
    p1 = [(CW, 0.0), (CW, 0.5), (2.0, 0.5)]
    p2 = [(2.0, 3.5), (CW, 3.5), (CW, ML)]
    wall_sweeps(kit, left, 'B')
    wall_sweeps(kit, p1, 'A', skip_deep=True)
    common_sweeps(kit, p2, skip_deep=True)
    variant_sweeps(kit, [p2[0], (CW + 0.02, 3.5)], 'B')
    variant_sweeps(kit, [(CW, 3.48), p2[2]], 'A')
    bays_on_segment(kit, left[0], left[1], 'B', [(0.09, 1.89), (2.11, 3.91)], (1, 0), posts=(2.0,))
    corner_guard(kit, CW, 0.5, 1, -1)
    corner_guard(kit, CW, 3.5, 1, 1)
    with kit.at(seg_frame(p1[0], p1[1])[0]): panel(kit, 0.12, 0.315, 2.575, 0.095, 0.24, PS)
    with kit.at(seg_frame(p1[1], p1[2])[0]): panel(kit, 0.12, 0.315, 2.575, 0.26, 0.405, PS)
    with kit.at(seg_frame(p2[0], p2[1])[0]): panel(kit, 0.12, 0.315, 2.575, 0.095, 0.24, PS)
    with kit.at(seg_frame(p2[1], p2[2])[0]): panel(kit, 0.12, 0.315, 2.575, 0.26, 0.405, PS)
    # frames: joints + portal framing the branch mouth (inside the branch stub)
    portal(kit, 'j0', 0.0); portal(kit, 'j1', ML)
    joint_frame_at(kit, M_EXIT, 'j1')
    with kit.at(M_EXIT): portal(kit, 'mid', -0.39)
    # -X wall mid post
    # floor
    trench_floor(kit, -TRW, TRW, 0.0, ML); trench_floor(kit, TRW, 2.0, 0.85, 3.15)
    grating_region(kit, -TRW + 0.008, TRW - 0.008, 0.0, ML, nx=2, nz=4)
    grating_region(kit, TRW + 0.004, 2.0, 0.85 + 0.004, 3.15 - 0.004, nx=1, nz=2)
    bearers(kit, -TRW, TRW, (1.0, 2.0, 3.0), half=((0.0, 1), (ML, -1)))
    kit.box((-0.03, -0.048, 0.0), (0.03, -0.036, ML), DS, r=0.002, support=0)
    kit.box((-0.005, -0.15, 0.0), (0.005, -0.048, ML), DS, r=0.0, support=0)
    kit.box((2.0 - 0.025, -0.13, 0.85), (2.0, -0.048, 3.15), DS, r=0.004, support=0)
    trench_services(kit, P3([(0, 0), (0, ML)]), supports_u=(1.0, 3.0), flanges_u=(2.0,))
    with kit.at(M_EXIT):
        for (x, y, r, m) in TRENCH_PIPES:
            kit.tube([(x, y, 0.0), (x, y, -0.68), (x, -0.8, -0.68)], r, m, n=20 if r > 0.09 else 16, fillet=max(0.18, r * 2.2), v_offset=0)
            kit.lathe([(r + 0.004, 0.0), (r + 0.05, 0.0), (r + 0.05, 0.03), (r + 0.004, 0.03)], DS, 16, M=T(x, -TRD, -0.68))
        x0, x1, y0, h = TRENCH_TRAY
        kit.sweep(U_profile(x0, x1, y0, h), np.array([(0, 0, -0.45), (0, 0, 0.0)]), BS, ref=(0, 1, 0), uv_mode='box')
        kit.box((x0, y0, -0.47), (x1, y0 + h, -0.45), BS, r=0.003)
        for (x, y, r) in TRENCH_CABLES[:8]:
            kit.tube([(x, y, 0.0), (x, y, -0.4), (x, -0.8, -0.42)], r, RB, n=8, fillet=0.1)
    # ceiling
    deck(kit, -1.42, 2.0, 0.0, ML, stiff_x=(-0.95, -0.3, 0.3, 0.95), stiff_z=(1.0, 3.0))
    ceiling_services(kit, P3([(0, 0), (0, ML)]), hangers_u=(0.6, 3.4))
    with kit.at(M_EXIT):
        bp = np.array([(0, 0, -2.0 + 0.03), (0, 0, 0.0)])
        kit.sweep(C_profile(-0.03, 0.03, RAIL_Y, RAIL_Y + 0.045), bp, DS, ref=(0, 1, 0), uv_mode='box')
        x0, x1, y0, h = TRAY
        tp = np.array([(0, 0, -(2.0 - 0.86)), (0, 0, 0.0)])
        kit.sweep(U_profile(x0, x1, y0, h, t=0.004, lip=0.014), tp, BS, ref=(0, 1, 0), uv_mode='box')
        for (x, y, r) in TRAY_CABLES:
            kit.sweep(circle(r, 8) + (x, y), tp, RB, ref=(0, 1, 0))
        for (x, y, r, m) in CEIL_PIPES:
            kit.tube([(x, y, 0.0), (x, y, -0.62), (x, DECK_Y + 0.25, -0.62)], r, m, n=16, fillet=0.16, v_offset=0)
            kit.lathe([(r + 0.004, 0.0), (r + 0.04, 0.0), (r + 0.04, -0.025), (r + 0.004, -0.025)][::-1], DS, 16, M=T(x, DECK_Y, -0.62))
    # collision
    kit.col_box((-1.8, -0.3, 0.0), (2.0, 0.0, ML))
    kit.col_box((-1.8, 0.0, 0.0), (-CW, CH, ML))
    kit.col_box((CW, 0.0, 0.0), (2.0, CH, 0.5)); kit.col_box((CW, 0.0, 3.5), (2.0, CH, ML))
    kit.col_box((-1.8, CH, 0.0), (2.0, CH + 0.3, ML))
    return kit


# ============================================================================================ corr_end
END_Z = 3.6


def end_wall_bay(kit, u0, u1):
    """Dead-end bulkhead in canonical wall coords (d = +z beyond END_Z)."""
    um = (u0 + u1) / 2
    panel(kit, 0.12, 0.315, 2.575, u0 + 0.005, u1 - 0.005, PS, t=0.03, bolts=('hex', 0.3, 0.035))
    # hazard chevron band
    kit.box((0.1, 0.33, u0 + 0.06), (0.12, 0.56, u1 - 0.06), HZ, r=0.005)
    # sealed circular hatch: frame ring, door disc, welded bars
    hc = np.array([0.0, 1.5, um])
    Mh = basis_y_to((-1, 0, 0), (0.12, 1.5, um))
    kit.lathe([(0.62, 0.0), (0.82, 0.0), (0.82, 0.035), (0.79, 0.06), (0.64, 0.06), (0.62, 0.045)], PS, 40, M=Mh)
    kit.lathe([(0.0, 0.0), (0.62, 0.0), (0.62, 0.03), (0.58, 0.045), (0.0, 0.045)], PS, 40, M=Mh)
    kit.lathe([(0.0, 0.045), (0.32, 0.045), (0.32, 0.06), (0.28, 0.075), (0.0, 0.075)], PS, 28, M=Mh)
    for k in range(16):
        a = TAU * k / 16
        p = Mh[:3, :3] @ np.array([0.72 * math.cos(a), 0.06, 0.72 * math.sin(a)]) + Mh[:3, 3]
        kit.hw('hex', p, (-1, 0, 0), DS)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        c = Mh[:3, :3] @ np.array([0.52 * math.cos(a), 0.06, 0.52 * math.sin(a)]) + Mh[:3, 3]
        Mb = basis_y_to((-1, 0, 0), c) @ Ry(-a)
        kit.obox((0.62, 0.04, 0.06), DS, Mb @ T(0, 0.02, 0), r=0.006)
    # weld bead around the bars ends
    # side gauge box + conduit
    junction_box(kit, 0.12, 2.05, u0 + 0.32, w=0.3, h=0.36, dep=0.14)
    kit.tube([(0.05, 1.87, u0 + 0.32), (0.05, 0.75, u0 + 0.32), (0.05, 0.6, u0 + 0.2), (0.05, 0.6, u0 + 0.06)], 0.018, BS, n=8, fillet=0.1)
    # sign plate
    kit.box((0.108, 2.32, um - 0.4), (0.12, 2.48, um + 0.4), BS, r=0.004)
    for uu in (um - 0.37, um + 0.37):
        kit.hw('rivet_s', (0.108, 2.4, uu), (-1, 0, 0), BS)
    # wheel valve on the right
    kit.tube([(0.12, 1.0, u1 - 0.3), (0.0, 1.0, u1 - 0.3)], 0.03, RS, n=12, max_len=0)
    wheel(kit, (-0.0, 1.0, u1 - 0.3), (-1, 0, 0), 0.14)


def corr_end(name='corr_end', seed=51):
    kit = Kit(name, seed)
    U = [(CW, 0.0), (CW, END_Z), (-CW, END_Z), (-CW, 0.0)]
    common_sweeps(kit, U)
    variant_sweeps(kit, [(CW, 0.0), (CW, END_Z + 0.42)], 'A')
    variant_sweeps(kit, [(-CW, END_Z + 0.42), (-CW, 0.0)], 'B')
    bays_on_segment(kit, U[0], U[1], 'A', [(0.09, 1.89), (2.11, END_Z - 0.25)], (0, 2))
    bays_on_segment(kit, U[2], U[3], 'B', [(0.25, END_Z - 2.11), (END_Z - 1.89, END_Z - 0.09)], (1, 0))
    Me, _ = seg_frame(U[1], U[2])
    with kit.at(Me):
        end_wall_bay(kit, 0.25, 2 * CW - 0.25)
        corner_flange(kit, 0.0, 0.25); corner_flange(kit, 2 * CW - 0.25, 2 * CW)
    with kit.at(seg_frame(U[0], U[1])[0]): corner_flange(kit, END_Z - 0.25, END_Z)
    with kit.at(seg_frame(U[2], U[3])[0]): corner_flange(kit, 0.0, 0.25)
    portal(kit, 'j0', 0.0); portal(kit, 'mid', 2.0)
    # floor
    tz = END_Z - 0.35
    trench_floor(kit, -TRW, TRW, 0.0, tz)
    grating_region(kit, -TRW + 0.008, TRW - 0.008, 0.0, tz - 0.004, nx=2, nz=3)
    bearers(kit, -TRW, TRW, (tz / 3, 2 * tz / 3), half=((0.0, 1),))
    kit.box((-0.03, -0.048, 0.0), (0.03, -0.036, tz), DS, r=0.002, support=0)
    for (x, y, r, m) in TRENCH_PIPES:
        kit.tube([(x, y, 0.0), (x, y, 2.85), (x, -0.85, 2.85)], r, m, n=20 if r > 0.09 else 16, fillet=max(0.2, r * 2.2), v_offset=0,
                 max_len=1.0)
        kit.lathe([(r + 0.004, 0.0), (r + 0.05, 0.0), (r + 0.05, 0.03), (r + 0.004, 0.03)], DS, 16, M=T(x, -TRD, 2.85))
    x0, x1, y0, h = TRENCH_TRAY
    kit.sweep(U_profile(x0, x1, y0, h), np.array([(0, 0, 0.0), (0, 0, 2.6)]), BS, ref=(0, 1, 0), uv_mode='box')
    kit.box((x0, y0, 2.6), (x1, y0 + h, 2.62), BS, r=0.003)
    for (x, y, r) in TRENCH_CABLES:
        kit.tube([(x, y, 0.0), (x, y, 2.5), (x, -0.85, 2.58)], r, RB, n=8, fillet=0.12, max_len=1.0)
    # ceiling
    deck(kit, -1.42, 1.42, 0.0, END_Z - 0.18, stiff_z=(1.0, 3.0))
    P = P3([(0, 0), (0, END_Z - 0.14)])
    kit.sweep(C_profile(-0.03, 0.03, RAIL_Y, RAIL_Y + 0.045), P, DS, ref=(0, 1, 0), uv_mode='box', cap1=True)
    x0, x1, y0, h = TRAY
    kit.sweep(U_profile(x0, x1, y0, h, t=0.004, lip=0.014), P3([(0, 0), (0, 3.0)]), BS, ref=(0, 1, 0), uv_mode='box')
    kit.box((x0, y0, 3.0), (x1, y0 + h, 3.02), BS, r=0.003)
    for (x, y, r) in TRAY_CABLES:
        kit.tube([(x, y, 0.0), (x, y, 2.9), (x, DECK_Y + 0.2, 3.0)], r, RB, n=8, fillet=0.12, max_len=1.0)
    for (x, y, r, m) in CEIL_PIPES:
        kit.tube([(x, y, 0.0), (x, y, 2.75), (x, DECK_Y + 0.25, 2.75)], r, m, n=16, fillet=0.18, v_offset=0, max_len=1.0)
        kit.lathe([(r + 0.004, 0.0), (r + 0.04, 0.0), (r + 0.04, -0.025), (r + 0.004, -0.025)][::-1], DS, 16, M=T(x, DECK_Y, 2.75))
    # explicit hangers at z=1
    ceiling_hangers_only(kit, 1.0)
    # collision
    kit.col_box((-1.8, -0.3, 0.0), (1.8, 0.0, END_Z + 0.3))
    kit.col_box((CW, 0.0, 0.0), (1.8, CH, END_Z + 0.3)); kit.col_box((-1.8, 0.0, 0.0), (-CW, CH, END_Z + 0.3))
    kit.col_box((-CW, 0.0, END_Z), (CW, CH, END_Z + 0.3))
    kit.col_box((-1.8, CH, 0.0), (1.8, CH + 0.3, END_Z + 0.3))
    return kit


def ceiling_hangers_only(kit, z):
    M = T(0, 0, z)
    with kit.at(M):
        ys = 3.22
        kit.box((-0.96, ys - 0.042, -0.022), (-0.38, ys, 0.022), DS, r=0.004)
        for xx in (-0.93, -0.41):
            kit.tube([(xx, ys, 0.0), (xx, DECK_Y, 0.0)], 0.009, BS, n=8, max_len=0)
        x0, x1, y0, h = TRAY
        kit.box((x0 - 0.05, y0 - 0.04, -0.022), (x1 + 0.05, y0, 0.022), DS, r=0.004)
        for xx in (x0 - 0.03, x1 + 0.03):
            kit.tube([(xx, y0, 0.0), (xx, DECK_Y, 0.0)], 0.009, BS, n=8, max_len=0)
        kit.tube([(0.0, RAIL_Y + 0.045, 0.0), (0.0, DECK_Y, 0.0)], 0.009, BS, n=8, max_len=0)


# ============================================================================================ corr_vent
VENT = dict(z0=0.6, z1=1.4, y0=1.0, y1=1.6)   # opening on the -X wall (x=-1.5), G-space


def vent_grille_kit(name='corr_vent_grille', seed=61):
    """Grille built around its own origin (opening centre), facing +x (into the corridor)."""
    k = Kit(name, seed)
    w, h = VENT['z1'] - VENT['z0'] + 0.06, VENT['y1'] - VENT['y0'] + 0.06
    t = 0.03
    # frame (local: x = facing, y up, z along wall)
    for (a, b) in (((-t, -h / 2, -w / 2), (0.0, -h / 2 + 0.045, w / 2)), ((-t, h / 2 - 0.045, -w / 2), (0.0, h / 2, w / 2)),
                   ((-t, -h / 2 + 0.045, -w / 2), (0.0, h / 2 - 0.045, -w / 2 + 0.045)), ((-t, -h / 2 + 0.045, w / 2 - 0.045), (0.0, h / 2 - 0.045, w / 2))):
        k.box(a, b, PS, r=0.006)
    n = 9
    for i in range(n):
        yc = -h / 2 + 0.045 + (i + 0.5) * (h - 0.09) / n
        k.obox((0.008, (h - 0.09) / n * 1.3, w - 0.09), DS, T(-0.015, yc, 0) @ Rz(math.radians(35)), r=0.0, support=0, cell=0)
    k.box((-0.025, -0.012, -w / 2 + 0.04), (-0.005, 0.012, w / 2 - 0.04), DS, r=0.004)
    for yy in (-h / 2 + 0.022, h / 2 - 0.022):
        for zz in (-w / 2 + 0.022, w / 2 - 0.022):
            k.hw('hex', (0.0, yy, zz), (1, 0, 0), DS)
    return k


def corr_vent(name='corr_vent', seed=71):
    kit = Kit(name, seed)
    v = VENT
    # canonical -X wall coords: u = 4 - z
    vu0, vu1 = ML - v['z1'], ML - v['z0']
    wall_sweeps(kit, [(CW, 0.0), (CW, ML)], 'A')
    common_sweeps(kit, [(-CW, ML), (-CW, 0.0)], skip_deep=True)
    variant_sweeps(kit, [(-CW, ML), (-CW, 0.0)], 'B')
    bays_on_segment(kit, (CW, 0.0), (CW, ML), 'A', [(0.09, 1.89), (2.11, 3.91)], (2, 0))
    Mw = bays_on_segment(kit, (-CW, ML), (-CW, 0.0), 'B', [(0.09, 1.89), (2.11, 3.91)], (0, 1),
                         vent=(vu0, vu1, v['y0'], v['y1']))
    with kit.at(Mw):
        # back skin with hole
        bs = (0.46, 0.50)
        hu0, hu1, hy0, hy1 = vu0 - 0.03, vu1 + 0.03, 0.1, v['y1'] + 0.03
        for (a, b) in (((bs[0], -TRD, 0.0), (bs[1], 3.0, hu0)), ((bs[0], -TRD, hu1), (bs[1], 3.0, ML)),
                       ((bs[0], -TRD, hu0), (bs[1], hy0, hu1)), ((bs[0], hy1, hu0), (bs[1], 3.0, hu1))):
            kit.box(a, b, DS, r=0.0, support=0, cell=0.6)
        # heavy bolted flange around the opening
        fr = 0.07
        for (a, b) in (((0.07, v['y0'] - fr, vu0 - fr), (0.12, v['y0'], vu1 + fr)), ((0.07, v['y1'], vu0 - fr), (0.12, v['y1'] + fr, vu1 + fr)),
                       ((0.07, v['y0'], vu0 - fr), (0.12, v['y1'], vu0)), ((0.07, v['y0'], vu1), (0.12, v['y1'], vu1 + fr))):
            kit.box(a, b, DS, r=0.008)
        for yy in (v['y0'] - fr / 2, v['y1'] + fr / 2):
            kit.bolt_row((0.07, yy, vu0 - fr / 2), (0.07, yy, vu1 + fr / 2), 6, (-1, 0, 0), 'hex', DS)
        for uu in (vu0 - fr / 2, vu1 + fr / 2):
            kit.bolt_row((0.07, v['y0'] + 0.08, uu), (0.07, v['y1'] - 0.08, uu), 3, (-1, 0, 0), 'hex', DS)
        # duct tunnel (inner faces visible) d 0.12 -> 0.78, then drops into a shaft
        tt = 0.02
        kit.box((0.12, v['y1'], vu0), (0.78, v['y1'] + tt, vu1), DS, r=0.0, support=0, cell=0.25)
        kit.box((0.12, v['y0'] - tt, vu0), (0.5, v['y0'], vu1), DS, r=0.0, support=0, cell=0.25)
        kit.box((0.12, 0.1, vu0 - tt), (0.78, v['y1'], vu0), DS, r=0.0, support=0, cell=0.25)
        kit.box((0.12, 0.1, vu1), (0.78, v['y1'], vu1 + tt), DS, r=0.0, support=0, cell=0.25)
        kit.box((0.78, 0.1, vu0 - tt), (0.80, v['y1'] + tt, vu1 + tt), DS, r=0.0, support=0, cell=0.25)
        kit.box((0.5, 0.1, vu0), (0.5 + tt, v['y0'], vu1), DS, r=0.0, support=0)
        kit.box((0.5, 0.08, vu0 - tt), (0.80, 0.1, vu1 + tt), DS, r=0.0, support=0)
        for dd in (0.25, 0.4, 0.6):
            for (a, b) in (((dd, v['y1'] - 0.02, vu0), (dd + 0.02, v['y1'], vu1)), ((dd, 0.1 if dd > 0.5 else v['y0'], vu0), (dd + 0.02, (0.12 if dd > 0.5 else v['y0'] + 0.02), vu1)),
                           ((dd, v['y0'], vu0), (dd + 0.02, v['y1'], vu0 + 0.02)), ((dd, v['y0'], vu1 - 0.02), (dd + 0.02, v['y1'], vu1))):
                kit.box(a, b, DS, r=0.0, support=0)
        # scratch marks / claw-bent lower lip
        kit.box((0.12, v['y0'] - 0.002, vu0 + 0.2), (0.2, v['y0'] + 0.01, vu0 + 0.35), RS, r=0.003)
    portal(kit, 'j0', 0.0); portal(kit, 'mid', 2.0); portal(kit, 'j1', ML)
    trench_floor(kit, -TRW, TRW, 0.0, ML)
    grating_region(kit, -TRW + 0.008, TRW - 0.008, 0.0, ML, nx=2, nz=4)
    bearers(kit, -TRW, TRW, (1.0, 2.0, 3.0), half=((0.0, 1), (ML, -1)))
    kit.box((-0.03, -0.048, 0.0), (0.03, -0.036, ML), DS, r=0.002, support=0)
    kit.box((-0.005, -0.15, 0.0), (0.005, -0.048, ML), DS, r=0.0, support=0)
    trench_services(kit, P3([(0, 0), (0, ML)]), supports_u=(1.0, 3.0), flanges_u=(2.0,))
    deck(kit, -1.42, 1.42, 0.0, ML, stiff_z=(1.0, 3.0))
    ceiling_services(kit, P3([(0, 0), (0, ML)]), hangers_u=(1.0, 3.0))
    # grille sub node
    gk = vent_grille_kit()
    kit.sub('corr_vent_grille', gk, T(-CW - 0.04, (v['y0'] + v['y1']) / 2, (v['z0'] + v['z1']) / 2))
    # collision (opening + closed duct pocket)
    kit.col_box((-1.8, -0.3, 0.0), (1.8, 0.0, ML)); kit.col_box((CW, 0.0, 0.0), (1.8, CH, ML))
    kit.col_box((-1.8, 0.0, 0.0), (-CW, CH, v['z0'])); kit.col_box((-1.8, 0.0, v['z1']), (-CW, CH, ML))
    kit.col_box((-1.8, 0.0, v['z0']), (-CW, v['y0'], v['z1'])); kit.col_box((-1.8, v['y1'], v['z0']), (-CW, CH, v['z1']))
    kit.col_box((-2.32, v['y0'], v['z0'] - 0.05), (-1.8, v['y1'], v['z0']));  kit.col_box((-2.32, v['y0'], v['z1']), (-1.8, v['y1'], v['z1'] + 0.05))
    kit.col_box((-2.32, v['y0'] - 0.05, v['z0'] - 0.05), (-1.8, v['y0'], v['z1'] + 0.05)); kit.col_box((-2.32, v['y1'], v['z0'] - 0.05), (-1.8, v['y1'] + 0.05, v['z1'] + 0.05))
    kit.col_box((-2.37, v['y0'] - 0.05, v['z0'] - 0.05), (-2.32, v['y1'] + 0.05, v['z1'] + 0.05))
    kit.col_box((-1.8, CH, 0.0), (1.8, CH + 0.3, ML))
    return kit


# ============================================================================================ straight variants
def grid_slab(kit, F, off, mat):
    """Closed slab from a front-surface grid F (ni, nj, 3) and its copy shifted by `off` (back side)."""
    F = np.asarray(F, float); ni, nj = F.shape[:2]
    B = F + np.asarray(off, float)
    V = np.concatenate([F.reshape(-1, 3), B.reshape(-1, 3)]); nb = ni * nj
    idx = lambda i, j: i * nj + j
    loops = []
    for i in range(ni - 1):
        for j in range(nj - 1):
            loops.append([idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)])
    q0 = loops[0]
    n = np.cross(V[q0[1]] - V[q0[0]], V[q0[3]] - V[q0[0]])
    front_ok = np.dot(n, -np.asarray(off, float)) > 0
    quads = []
    for q in loops:
        f = q if front_ok else q[::-1]
        quads.append(f); quads.append([k + nb for k in f[::-1]])
    ring = [idx(0, j) for j in range(nj)] + [idx(i, nj - 1) for i in range(1, ni)] + \
           [idx(ni - 1, j) for j in range(nj - 2, -1, -1)] + [idx(i, 0) for i in range(ni - 2, 0, -1)]
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]
        side = [a, b, b + nb, a + nb]
        quads.append(side[::-1] if front_ok else side)
    # side orientation: check against outward direction from the slab centre
    p = Part(V, np.array(quads).ravel(), [4] * len(quads))
    return kit.add(p, mat)


def dented_panel(kit, d, y0, y1, u0, u1, dents=(), peel=None, t=0.022, mat=PS, ny=16, nu=22):
    """Wall panel (canonical coords, front face at d facing -d) with smooth dents [(yc, uc, radius, depth)] and an optional
    peeled corner peel=(corner 'tr'|'tl'|'br'|'bl', size, lift) bent toward the corridor."""
    Y, U = np.meshgrid(np.linspace(y0, y1, ny), np.linspace(u0, u1, nu), indexing='ij')
    D = np.full_like(Y, d)
    for (yc, uc, rad, dep) in dents:
        r2 = ((Y - yc) ** 2 + (U - uc) ** 2) / rad ** 2
        D += dep * np.exp(-2.5 * r2) * (1 + 0.15 * np.sin(9 * (U - uc) + 5 * (Y - yc)))
    if peel:
        corner, size, lift = peel
        cy = y1 if 't' in corner else y0; cu = u1 if corner[1] == 'r' else u0
        dist = (np.abs(Y - cy) + np.abs(U - cu)) / size          # 0 at the corner, 1 at the fold line
        w = np.clip(1.0 - dist, 0, 1)
        D -= lift * w ** 1.6
    F = np.stack([D, Y, U], -1)
    grid_slab(kit, F, (t, 0, 0), mat)


def alcove_wall_sweeps(kit, u0, u1, y_top=2.36):
    """+X wall (variant A) sweeps with a maintenance alcove opening u in [u0,u1], y in [0, y_top], 0.55 m deep."""
    full = P3([(CW, 0.0), (CW, ML)])
    segs = [P3([(CW, 0.0), (CW, u0)]), P3([(CW, u1), (CW, ML)])]
    Pf = subdivide_path(full, 0.5)
    sw = lambda prof, mat, P=Pf, **kw: kit.sweep(prof, P, mat, ref=(0, 1, 0), uv_mode='box', **kw)
    sw(rect_prof(-0.35, 0.08, -0.014, 0.0, r=0.004, support=0.015), DP)
    sw(rect_prof(-0.35, -0.312, -TRD, -0.014, r=0.004, support=0.0), DS)
    sw(rect_prof(-0.40, -0.35, -0.048, -0.038, r=0.002, support=0.0), DS)
    d0, d1, y0, y1 = DUCT
    sw(rect_prof(d0, d1, y0, y1, r=0.014, support=0.022, cell=0.25), PS)
    A = np.array([0.42, 2.99]); B = np.array([-0.15, 3.56]); n = nrm(np.array([0.707, 0.707]))
    sw(poly_profile(ccw([tuple(A), tuple(A + n * 0.03), tuple(B + n * 0.03), tuple(B)]), 0.006), PS)
    sw(rect_prof(-0.17, -0.10, 3.56, 3.62, r=0.004, support=0.0), DS)
    sw(rect_prof(0.46, 0.50, y_top + 0.04, 3.0, r=0.0, support=0.0, cell=0.6), DS)             # back skin above alcove
    sw(rect_prof(0.46, 0.50, -TRD, 0.0, r=0.0, support=0.0, cell=0.6), DS)                     # and below the floor
    for P in segs:
        Ps = subdivide_path(P, 0.5)
        sw(poly_profile(ccw([(0.04, 0.0), (0.22, 0.0), (0.22, 0.31), (0.10, 0.31), (0.04, 0.25)]), 0.007), DS, Ps, cap0=True, cap1=True)
        sw(rect_prof(0.46, 0.50, 0.0, y_top + 0.04, r=0.0, support=0.0, cell=0.6), DS, Ps)
        sw(rect_prof(0.30, 0.33, 1.0, 1.48, r=0.004, support=0.02), DS, Ps, cap0=True, cap1=True)
        sw(rect_prof(0.09, 0.32, 1.015, 1.045, r=0.006, support=0.015), PS, Ps, cap0=True, cap1=True)
        sw(rect_prof(0.09, 0.32, 1.44, 1.47, r=0.006, support=0.015), PS, Ps, cap0=True, cap1=True)
    # conduits jog up and over the alcove (just under the shoulder duct)
    for k, (dd, yy, r, m) in enumerate(WALL_A_CONDUITS):
        ya = y_top + 0.14
        dj = 0.15 + k * 0.07
        pts = [(CW + dd, yy, 0.0), (CW + dd, yy, 1.42 + 0.03 * k), (CW + dj, ya, 1.78 + 0.03 * k),
               (CW + dj, ya, u1 + 0.02 + 0.025 * k), (CW + dd, yy, 3.93), (CW + dd, yy, ML)]
        kit.tube(pts, r, m, n=12, fillet=0.1, fseg=5, max_len=0.5)


def alcove(kit, u0, u1, y_top=2.36, depth=0.55):
    """Maintenance alcove interior + heavy frame (canonical +X wall coords: X=d, Y=y, Z=u)."""
    D = depth
    kit.box((D, 0.0, u0 - 0.04), (D + 0.04, y_top + 0.04, u1 + 0.04), DS, r=0.004, cell=0.5)              # back
    for (a, b) in ((u0 - 0.04, u0), (u1, u1 + 0.04)):
        kit.box((0.12, 0.0, a), (D, y_top + 0.04, b), PS, r=0.004, cell=0.5)                                  # sides
    kit.box((0.12, y_top, u0), (D, y_top + 0.04, u1), PS, r=0.004, cell=0.5)                                  # soffit
    kit.box((0.08, -0.014, u0), (D, 0.0, u1), DP, r=0.003)                                                     # floor
    # heavy frame around the opening (hazard jambs, painted lintel)
    for (a, b) in ((u0 - 0.12, u0), (u1, u1 + 0.12)):
        kit.box((0.07, 0.0, a), (0.12, y_top + 0.12, b), HZ, r=0.008, cell=0.5)
        kit.bolt_row((0.07, 0.15, (a + b) / 2), (0.07, y_top - 0.05, (a + b) / 2), 7, (-1, 0, 0), 'hex', DS)
    kit.box((0.07, y_top, u0 - 0.12), (0.12, y_top + 0.12, u1 + 0.12), PS, r=0.008, cell=0.5)
    kit.bolt_row((0.07, y_top + 0.06, u0), (0.07, y_top + 0.06, u1), 6, (-1, 0, 0), 'hex', DS)
    kit.box((0.06, y_top + 0.015, (u0 + u1) / 2 - 0.3), (0.07, y_top + 0.105, (u0 + u1) / 2 + 0.3), BS, r=0.003)  # sign
    # back wall: vertical riser pipes + valve, breaker cabinet, cage lamp, hose reel bracket
    for (dd, uu, r, m) in ((D - 0.09, u0 + 0.16, 0.06, RS), (D - 0.08, u0 + 0.34, 0.04, PS)):
        kit.tube([(dd, -0.3, uu), (dd, y_top + 0.3, uu)], r, m, n=14, max_len=1.0)
        for yy in (0.4, 1.9):
            kit.box((dd, yy - 0.02, uu - r - 0.01), (D, yy + 0.02, uu + r + 0.01), DS, r=0.003)
        flange(kit, (dd, 1.2, uu), (0, 1, 0), r, m)
    valve(kit, (D - 0.09, 1.45, u0 + 0.16), (0, 1, 0), 0.06)
    cx = (u0 + u1) / 2 + 0.25
    kit.box((D - 0.2, 0.9, cx - 0.32), (D, 1.75, cx + 0.32), PS, r=0.01, cell=0.3)
    kit.box((D - 0.215, 0.93, cx - 0.30), (D - 0.2, 1.72, cx + 0.30), PS, r=0.005)
    kit.box((D - 0.23, 1.2, cx + 0.22), (D - 0.215, 1.42, cx + 0.26), BS, r=0.004)
    kit.box((D - 0.218, 1.5, cx - 0.2), (D - 0.214, 1.64, cx + 0.05), HZ, r=0.002)
    for yy in (1.0, 1.65):
        kit.tube([(D - 0.205, yy - 0.04, cx - 0.325), (D - 0.205, yy + 0.04, cx - 0.325)], 0.01, BS, n=8, cap0=True, cap1=True, max_len=0)
    for k in range(3):
        uu = cx - 0.2 + k * 0.2
        kit.tube([(D - 0.1, 1.75, uu), (D - 0.1, y_top, uu)], 0.014, BS, n=8, max_len=0)
    with kit.at(T(D - 0.1, 0.55, cx) @ Ry(-math.pi / 2)):
        kit.box((-0.25, -0.2, 0.0), (0.25, 0.2, 0.02), DS, r=0.004)
        kit.lathe([(0.0, 0.0), (0.16, 0.0), (0.16, 0.012), (0.04, 0.012), (0.04, 0.13), (0.16, 0.13), (0.16, 0.142), (0.0, 0.142)],
                  RED, 20, M=T(0, 0, 0.02) @ Rx(math.pi / 2))
        kit.lathe([(0.04, 0.0), (0.12, 0.0), (0.12, 0.11), (0.04, 0.11)][::-1], RB, 20, M=T(0, 0, 0.032) @ Rx(math.pi / 2))
    # cage lamp under the soffit (emissive)
    with kit.at(T(0.3, y_top, (u0 + u1) / 2) @ Rx(math.pi)):
        kit.box((-0.06, 0.0, -0.12), (0.06, 0.03, 0.12), PS, r=0.006)
        kit.tube([(0.0, 0.05, -0.1), (0.0, 0.05, 0.1)], 0.018, EW, n=10, cap0=True, cap1=True, max_len=0)
        for zz in (-0.1, -0.03, 0.03, 0.1):
            arc = [(0.035 * math.cos(a), 0.05 + 0.035 * math.sin(a), zz) for a in np.linspace(0, math.pi, 9)]
            kit.tube(arc, 0.003, DS, n=5, max_len=0)
    # floor drain + hazard edge
    kit.box((0.08, 0.0, u0), (0.14, 0.004, u1), HZ, r=0.001, support=0)


def damaged_bay_A(kit, u0, u1, rng):
    """bay_A variant: right lower panel dented with a peeled corner; left panel lightly dented; louvre above."""
    g = 0.005; um = (u0 + u1) / 2
    panel(kit, 0.12, 0.315, 1.0, u0 + g, um - 0.004, _pm(kit), bolts=('hex_s', 0.24, 0.03))
    raised(kit, 0.12, 0.42, 0.9, u0 + g + 0.07, um - 0.074, PS)
    dented_panel(kit, 0.12, 0.315, 1.0, um + 0.004, u1 - g, dents=[(0.62, um + 0.42, 0.22, 0.045), (0.82, um + 0.2, 0.1, 0.02)],
                 peel=('tr', 0.42, 0.11))
    for uu in (um + 0.03, um + 0.3, um + 0.55):
        kit.hw('hex_s', (0.12, 0.345, uu), (-1, 0, 0), DS)
    kit.hw('hex_s', (0.12, 0.345, u1 - 0.035), (-1, 0, 0), DS)
    # cavity behind the peeled panel: rib + cable bundle
    kit.box((0.2, 0.32, u1 - 0.3), (0.46, 0.34, u1 - 0.27), DS, r=0.0, support=0)
    for k, yy in enumerate((0.5, 0.56, 0.6, 0.7)):
        kit.tube([(0.36 + 0.02 * k, yy, u0 + 0.2), (0.38 + 0.02 * k, yy, u1)], 0.014 + 0.004 * (k % 2), RB, n=8, max_len=0.6)
    for uu in (u0 + 0.3,):
        clamp_strap(kit, uu, 1.05, 1.44, 0.30, 0.17)
        for (d, y, r, m) in WALL_A_CONDUITS:
            kit.tube([(d, y, uu - 0.018), (d, y, uu + 0.018)], r + 0.006, DS, n=12, cap0=True, cap1=True, max_len=0)
    hy0, hy1 = 1.62, 2.38; hu0, hu1 = u0 + 0.16, u1 - 0.16
    frame_hole(kit, 0.12, 0.026, 1.475, 2.575, u0 + g, u1 - g, hy0, hy1, hu0, hu1, PS)
    fr = 0.045
    kit.box((0.104, hy0 - fr, hu0 - fr), (0.12, hy0, hu1 + fr), PS, r=0.005)
    kit.box((0.104, hy1, hu0 - fr), (0.12, hy1 + fr, hu1 + fr), PS, r=0.005)
    kit.box((0.104, hy0, hu0 - fr), (0.12, hy1, hu0), PS, r=0.005)
    kit.box((0.104, hy0, hu1), (0.12, hy1, hu1 + fr), PS, r=0.005)
    kit.box((0.20, hy0, hu0), (0.215, hy1, hu1), DS, r=0.0, support=0)
    louvre(kit, 0.15, hy0 + 0.04, hy1 - 0.04, hu0 + 0.04, hu1 - 0.04)


def cable_loop(kit):
    """Cable escaping the ceiling tray and hanging in a loop into the corridor."""
    pts = [(0.62, 3.27, 0.7), (0.66, 3.2, 0.9), (0.5, 2.85, 1.15), (0.36, 2.62, 1.5), (0.33, 2.58, 1.75), (0.4, 2.66, 2.05),
           (0.55, 2.92, 2.35), (0.66, 3.22, 2.6), (0.6, 3.28, 2.8)]
    kit.tube(catmull(pts, 5), 0.017, RB, n=8, max_len=0)
    pts2 = [(0.45, 3.28, 1.0), (0.42, 3.05, 1.2), (0.4, 2.8, 1.45), (0.41, 2.74, 1.62), (0.44, 2.83, 1.8), (0.46, 3.1, 2.0),
            (0.44, 3.28, 2.15)]
    kit.tube(catmull(pts2, 4), 0.011, RB, n=6, max_len=0)
    kit.box((0.25, 3.18, 1.9), (0.35, 3.24, 1.98), DS, r=0.004)     # broken tie-down bracket


def corr_straight_b(name='corr_straight_b', seed=13):
    u0, u1 = 2.25, 3.75

    def sweeps(kit): alcove_wall_sweeps(kit, u0, u1)

    def extra(kit):
        M, _ = seg_frame((CW, 0.0), (CW, ML))
        with kit.at(M):
            alcove(kit, u0, u1)
            damaged_bay_A(kit, 0.09, 1.89, kit.rng)
        cable_loop(kit)
    kit = corr_straight(name, seed, 'A', 'B', (0, 0), (1, 1), extra=extra, skip_bays=(('+', 0.09), ('+', 2.11)), sweeps_pos=sweeps)
    # collision: replace the +X wall box with segments around the alcove
    kit.col = [c for c in kit.col if not (c.V[:, 0].min() >= CW - 1e-6)]
    kit.col_box((CW, 0.0, 0.0), (2.1, CH, u0 - 0.04)); kit.col_box((CW, 0.0, u1 + 0.04), (2.1, CH, ML))
    kit.col_box((CW, 2.36, u0 - 0.04), (2.1, CH, u1 + 0.04)); kit.col_box((CW + 0.55, 0.0, u0 - 0.04), (2.1, 2.36, u1 + 0.04))
    return kit


def window_wall_sweeps(kit, u0, u1, y0, y1):
    """+X wall sweeps around an observation window opening (u0..u1, y0..y1): lower elements continuous below,
    variant-A channel/conduits run below the sill; back skin split around the opening."""
    full = P3([(CW, 0.0), (CW, ML)])
    Pf = subdivide_path(full, 0.5)
    sw = lambda prof, mat, P=Pf, **kw: kit.sweep(prof, P, mat, ref=(0, 1, 0), uv_mode='box', **kw)
    sw(rect_prof(-0.35, 0.08, -0.014, 0.0, r=0.004, support=0.015), DP)
    sw(rect_prof(-0.35, -0.312, -TRD, -0.014, r=0.004, support=0.0), DS)
    sw(rect_prof(-0.40, -0.35, -0.048, -0.038, r=0.002, support=0.0), DS)
    sw(poly_profile(ccw([(0.04, 0.0), (0.22, 0.0), (0.22, 0.31), (0.10, 0.31), (0.04, 0.25)]), 0.007), DS)
    d0, d1, yy0, yy1 = DUCT
    sw(rect_prof(d0, d1, yy0, yy1, r=0.014, support=0.022, cell=0.25), PS)
    A = np.array([0.42, 2.99]); B = np.array([-0.15, 3.56]); n = nrm(np.array([0.707, 0.707]))
    sw(poly_profile(ccw([tuple(A), tuple(A + n * 0.03), tuple(B + n * 0.03), tuple(B)]), 0.006), PS)
    sw(rect_prof(-0.17, -0.10, 3.56, 3.62, r=0.004, support=0.0), DS)
    sw(rect_prof(0.46, 0.50, -TRD, y0 - 0.12, r=0.0, support=0.0, cell=0.6), DS)
    sw(rect_prof(0.46, 0.50, y1 + 0.12, 3.0, r=0.0, support=0.0, cell=0.6), DS)
    for P in (P3([(CW, 0.0), (CW, u0 - 0.12)]), P3([(CW, u1 + 0.12), (CW, ML)])):
        sw(rect_prof(0.46, 0.50, y0 - 0.12, y1 + 0.12, r=0.0, support=0.0, cell=0.6), DS, subdivide_path(P, 0.5))
    # low conduit run below the sill (instead of the y 1.0-1.48 channel)
    sw(rect_prof(0.30, 0.33, 0.42, 0.86, r=0.004, support=0.02), DS)
    sw(rect_prof(0.09, 0.32, 0.405, 0.435, r=0.006, support=0.015), PS)
    sw(rect_prof(0.09, 0.32, 0.86, 0.89, r=0.006, support=0.015), PS)
    for (d, y, r, m) in WALL_A_CONDUITS:
        kit.sweep(circle(r, 12) + (d, y - 0.53), Pf, m, ref=(0, 1, 0))


def observation_window(kit, u0, u1, y0, y1):
    """Heavy window frame + M_Glass pane (canonical +X wall coords). Opening u0..u1 x y0..y1; void behind."""
    W = 0.16
    # frame: chamfered heavy surround in front of the wall plane, reveal liner, glass at d=0.3
    for (a, b) in (((u0 - W, y0 - W), (u1 + W, y0)), ((u0 - W, y1), (u1 + W, y1 + W)), ((u0 - W, y0), (u0, y1)), ((u1, y0), (u1 + W, y1))):
        kit.box((0.05, a[1], a[0]), (0.15, b[1], b[0]), PS, r=0.012, cell=0.5)
    for (a, b) in (((u0, y0 - 0.02), (u1, y0)), ((u0, y1), (u1, y1 + 0.02)), ((u0 - 0.0, y0), (u0 + 0.02, y1)), ((u1 - 0.02, y0), (u1, y1))):
        kit.box((0.15, a[1], a[0]), (0.5, b[1], b[0]), DS, r=0.004)
    kit.box((0.3, y0, u0), (0.312, y1, u1), GL, r=0.0, support=0, cell=0)
    for (a, b) in (((u0, y0), (u1, y0 + 0.035)), ((u0, y1 - 0.035), (u1, y1)), ((u0, y0), (u0 + 0.035, y1)), ((u1 - 0.035, y0), (u1, y1))):
        kit.box((0.27, a[1], a[0]), (0.3, b[1], b[0]), RB, r=0.004)
        kit.box((0.312, a[1], a[0]), (0.34, b[1], b[0]), RB, r=0.004)
    # mullion + bolts + sill shelf + hazard nosing
    um = (u0 + u1) / 2
    for (yy, ua, ub) in ((y0 - W / 2, u0 - W / 2, u1 + W / 2), (y1 + W / 2, u0 - W / 2, u1 + W / 2)):
        kit.bolt_row((0.05, yy, ua), (0.05, yy, ub), 14, (-1, 0, 0), 'hex', DS)
    for uu in (u0 - W / 2, u1 + W / 2):
        kit.bolt_row((0.05, y0, uu), (0.05, y1, uu), 6, (-1, 0, 0), 'hex', DS)
    kit.box((-0.06, y0 - 0.07, u0 - 0.05), (0.05, y0 - 0.02, u1 + 0.05), PS, r=0.01)
    kit.box((-0.065, y0 - 0.075, u0 - 0.05), (-0.04, y0 - 0.015, u1 + 0.05), HZ, r=0.006)
    for uu in (u0 + 0.2, um, u1 - 0.2):
        kit.add(slab_xy([(0.0, 0.0), (0.0, -0.16), (0.1, 0.0)], -0.008, 0.008).xf(T(0.05, y0 - 0.07, uu) @ Ry(math.pi)), DS)
    # header light bar (emissive), shutter housing, junction box below the sill
    kit.box((-0.02, y1 + W, u0 - 0.1), (0.15, y1 + W + 0.15, u1 + 0.1), DS, r=0.012, cell=0.5)
    kit.bolt_row((-0.02, y1 + W + 0.075, u0), (-0.02, y1 + W + 0.075, u1), 10, (-1, 0, 0), 'hex_s', BS)
    kit.tube([(0.02, y1 + W - 0.02, u0 + 0.1), (0.02, y1 + W - 0.02, u1 - 0.1)], 0.012, EW, n=8, cap0=True, cap1=True, max_len=0)
    junction_box(kit, 0.12, 0.64, u0 + 0.35, w=0.24, h=0.3, dep=0.1)


def corr_straight_c(name='corr_straight_c', seed=17):
    u0, u1, y0, y1 = 0.9, 3.1, 1.05, 2.25

    def sweeps(kit): window_wall_sweeps(kit, u0, u1, y0, y1)

    def extra(kit):
        M, _ = seg_frame((CW, 0.0), (CW, ML))
        with kit.at(M):
            observation_window(kit, u0, u1, y0, y1)
            for (a, b) in ((0.09, u0 - 0.17), (u1 + 0.17, 3.91)):
                panel(kit, 0.12, 0.895, 2.575, a, b, PS, bolts=('hex_s', 0.2, 0.03))
                raised(kit, 0.12, 1.1, 2.3, a + 0.06, b - 0.06, PS)
            panel(kit, 0.12, y1 + 0.16, 2.575, u0 - 0.16, u1 + 0.16, PS, t=0.02)
            for (a, b) in ((0.09, 1.995), (2.005, 3.91)):
                panel(kit, 0.12, 0.315, 0.40, a, b, PS, t=0.02)
            for uu in (0.4, 1.6, 2.4, 3.6):
                clamp_strap(kit, uu, 0.45, 0.85, 0.30, 0.17)
    kit = corr_straight(name, seed, 'A', 'B', (0, 0), (0, 2), extra=extra, skip_bays=(('+', 0.09), ('+', 2.11)), sweeps_pos=sweeps,
                        mid_leg_pos_y0=y1 + 0.2)
    kit.col = [c for c in kit.col if not (c.V[:, 0].min() >= CW - 1e-6)]
    kit.col_box((CW, 0.0, 0.0), (1.8, CH, ML))
    return kit
