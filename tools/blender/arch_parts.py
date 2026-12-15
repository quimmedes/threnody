"""Shared detail parts for the non-corridor families (doors, fixtures, catwalks, rooms, hall). G-space (three.js)."""
from arch_corridor import *

MIRROR_Z = np.diag([1.0, 1.0, -1.0, 1.0])
MIRROR_XM = np.diag([-1.0, 1.0, 1.0, 1.0])


def oct_pts(Ri, cx=0.0, cy=0.0, n=8):
    """Regular polygon (flat bottom edge) with inradius Ri in the XY plane, CCW seen from +Z, first vertex bottom-left."""
    Rc = Ri / math.cos(math.pi / n)
    a0 = -math.pi / 2 - math.pi / n
    return np.array([(cx + Rc * math.cos(a0 + TAU * k / n), cy + Rc * math.sin(a0 + TAU * k / n)) for k in range(n)])


def loop_path_xy(pts2, z, fillet=0.0, fseg=2):
    """Closed loop path (XY at depth z) starting/ending at the middle of the first edge (seamless sweep)."""
    P = np.asarray(pts2, float)
    m = (P[0] + P[1]) / 2
    loop = [m] + [P[(i + 1) % len(P)] for i in range(len(P))] + [m]
    L3 = np.array([(p[0], p[1], z) for p in loop])
    if fillet > 0: L3 = fillet_path(L3, fillet, fseg)
    return L3


def ring_sweep(kit, pts2, z, prof, mat, fillet=0.03, max_len=0.6):
    """Sweep a frame profile around a closed CCW XY outline. prof (px = inward, py = +z) must be CCW."""
    path = subdivide_path(loop_path_xy(pts2, z, fillet), max_len)
    return kit.sweep(ccw(prof), path, mat, ref=(0, 0, 1), uv_mode='box')


def screen_quad(kit, c, w, h, mat=SCR, normal='+z'):
    """Screen rectangle with 0..1 UVs (the engine's screen shader is UV-procedural). c = centre (G-space)."""
    cx, cy, cz = c
    if normal == '+z':
        V = [(cx - w / 2, cy - h / 2, cz), (cx + w / 2, cy - h / 2, cz), (cx + w / 2, cy + h / 2, cz), (cx - w / 2, cy + h / 2, cz)]
    else:  # facing -x
        V = [(cx, cy - h / 2, cz + w / 2), (cx, cy - h / 2, cz - w / 2), (cx, cy + h / 2, cz - w / 2), (cx, cy + h / 2, cz + w / 2)]
    return kit.add(Part(np.array(V, float), [0, 1, 2, 3], [4], [(0, 0), (1, 0), (1, 1), (0, 1)]), mat)


def bolt_frame(kit, x0, y0, x1, y1, z, sp=0.16, kind='hex_s', normal=(0, 0, 1), mat=DS):
    """Bolts around a rectangle (XY plane at depth z)."""
    for (a, b) in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1))):
        n = max(2, int(round(abs(b[0] - a[0]) / sp)) + 1)
        kit.bolt_row((a[0], a[1], z), (b[0], b[1], z), n, normal, kind, mat)
    for xx in (x0, x1):
        n = max(2, int(round(abs(y1 - y0) / sp)) + 1)
        if n > 2: kit.bolt_row((xx, y0 + (y1 - y0) / (n - 1), z), (xx, y1 - (y1 - y0) / (n - 1), z), n - 2, normal, kind, mat)


def plate_xy(kit, x0, y0, x1, y1, z0, z1, mat=PS, r=0.006, bolts=None, cell=0.5):
    """Plate facing +z (front face at z1)."""
    kit.box((x0, y0, z0), (x1, y1, z1), mat, r=r, cell=cell, drop=('-z',))
    if bolts:
        kind, sp, inset = bolts
        bolt_frame(kit, x0 + inset, y0 + inset, x1 - inset, y1 - inset, z1, sp, kind)


def piston(kit, p0, p1, r_body=0.05, body_frac=0.58, mat_body=PS, lug=True):
    """Hydraulic ram from p0 (cylinder end) to p1 (rod end): body, gland, chrome rod, clevis lugs + pins."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0; L = np.linalg.norm(d); t = d / L
    pb = p0 + t * L * body_frac
    kit.tube([p0 + t * 0.06, pb], r_body, mat_body, n=14, cap0=True, cap1=True, max_len=0)
    kit.tube([pb - t * 0.03, pb + t * 0.025], r_body * 1.12, DS, n=14, cap0=True, cap1=True, max_len=0)   # gland nut
    kit.tube([p0 + t * 0.06, p0 + t * 0.10], r_body * 1.12, DS, n=14, cap0=True, cap1=True, max_len=0)   # end cap
    kit.tube([pb + t * 0.025, p1 - t * 0.05], r_body * 0.5, CR, n=10, cap1=True, max_len=0)
    if lug:
        for p, s in ((p0, 1), (p1, -1)):
            kit.tube([p, p + t * s * 0.08], r_body * 0.7, DS, n=10, cap0=True, cap1=True, max_len=0)
    # hose from the body to the mount
    return pb


def lamp_socket(kit, pos, normal=(0, 0, 1), r=0.07, depth=0.06, lens=None):
    """Cup socket for a status lamp (engine adds the emissive sphere) or a lens dome if `lens` is a material."""
    M = basis_y_to(normal, pos)
    kit.lathe([(0.0, 0.0), (r * 1.25, 0.0), (r * 1.25, 0.012), (r, 0.012), (r, depth), (r * 0.78, depth), (r * 0.78, depth * 0.3),
               (0.0, depth * 0.3)], DS, 16, M=M)
    if lens:
        kit.lathe([(r * 0.76, depth * 0.3), (r * 0.7, depth * 0.9), (r * 0.45, depth * 1.35), (0.0, depth * 1.5)], lens, 16, M=M)


def hose(kit, pts, r=0.014, mat=RB, fillet=0.06):
    kit.tube(pts, r, mat, n=8, fillet=fillet, fseg=4, max_len=0.25, cap0=True, cap1=True)


def weld(kit, a, b, r=0.005, mat=DS):
    kit.tube([a, b], r, mat, n=6, max_len=0.4)


def conduit_run(kit, pts, r=0.016, mat=BS, clamps=(), fillet=0.08):
    kit.tube(pts, r, mat, n=8, fillet=fillet, fseg=4, max_len=0.5, cap0=True, cap1=True)
