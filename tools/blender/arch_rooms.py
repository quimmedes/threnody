"""THRENODY -- rooms for kit_arch.glb. G-space, origin on the floor at the room centre.

Room shell convention: nominal footprint W x D; interior wall faces (panel plane) inset WT = 0.15 m (so a 12 m room
has its panel faces at |x| = 5.85); wall structure is 0.13 m deep behind that plane, pilasters/cornices protrude
into the room. Doorways are 3.04 x 3.02 m (2 cm wider/taller than the corridor clear section so a corr_rib placed at
the joint shows its own inner faces, no coplanar faces). Wall coordinates for detailing are the corridor
canonical ones: X = d (outward from the panel plane), Y = y, Z = u (along the wall, wall on the left of travel).
"""
from arch_parts import *
from arch_doors import plate_hole_xy
from arch_catwalk import handrail, stair_flight, stair_collision, RAIL_H, MID_H

WT = 0.15
SKIN0, SKIN1 = 0.10, 0.13
DOOR_W, DOOR_H = 3.04, 3.02


class Room:
    def __init__(self, kit, W, D, H):
        self.kit = kit; self.W = W; self.D = D; self.H = H
        hx, hz = W / 2 - WT, D / 2 - WT
        self.hx, self.hz = hx, hz
        self.walls = [('-z', (-hx, -hz), (hx, -hz)), ('+x', (hx, -hz), (hx, hz)), ('+z', (hx, hz), (-hx, hz)), ('-x', (-hx, hz), (-hx, -hz))]
        self.open = {n: [] for n, _, _ in self.walls}
        self.skin = {n: (SKIN0, SKIN1) for n, _, _ in self.walls}   # back-skin depth range per wall

    def wall(self, n):
        for (m, A, B) in self.walls:
            if m == n: return A, B
        raise KeyError(n)

    def L(self, n):
        A, B = self.wall(n); return float(np.hypot(B[0] - A[0], B[1] - A[1]))

    def M(self, n):
        A, B = self.wall(n); return seg_frame(A, B)[0]

    def u_of(self, n, c):
        """Wall coordinate u of the world position c along the wall axis (x for +-z walls, z for +-x walls)."""
        return {'-z': c + self.hx, '+x': c + self.hz, '+z': self.hx - c, '-x': self.hz - c}[n]

    def add_opening(self, n, c, w, y0, y1):
        u = self.u_of(n, c); self.open[n].append((u - w / 2, u + w / 2, y0, y1))

    def free(self, n, y0, y1, margin=0.0):
        L = self.L(n); iv = [(0.0, L)]
        for (a, b, oy0, oy1) in self.open[n]:
            if oy1 <= y0 or oy0 >= y1: continue
            a -= margin; b += margin; out = []
            for (p, q) in iv:
                if b <= p or a >= q: out.append((p, q)); continue
                if a > p: out.append((p, a))
                if b < q: out.append((b, q))
            iv = out
        return [(p, q) for (p, q) in iv if q - p > 1e-4]

    def loop_paths(self, y0, y1, margin=0.0):
        """Plan polylines (wall on the left) around the room for a sweep occupying heights [y0, y1]."""
        segs, cur = [], None
        first_fresh = None
        for i, (n, A, B) in enumerate(self.walls):
            L = self.L(n); A = np.array(A); B = np.array(B)
            for (a, b) in self.free(n, y0, y1, margin):
                pa = A + (B - A) * a / L; pb = A + (B - A) * b / L
                if a < 1e-6 and cur is not None:
                    cur.append(pb)
                else:
                    if cur is not None: segs.append(cur)
                    cur = [pa, pb]
                    if i == 0 and a < 1e-6: first_fresh = True
                if b < L - 1e-6:
                    segs.append(cur); cur = None
        if cur is not None:
            if segs and first_fresh and np.allclose(segs[0][0], cur[-1]):
                segs[0] = cur + segs[0][1:]
            elif first_fresh and np.allclose(cur[0], cur[-1]):
                segs.append(cur)
            else:
                segs.append(cur)
        out = []
        for s in segs:
            s = [np.array(p, float) for p in s]
            if len(s) > 2 and np.allclose(s[0], s[-1]):           # closed: re-seam mid-edge
                m = (s[0] + s[1]) / 2; s = [m] + s[1:] + [m]
            out.append(np.array(s))
        return out


def room_sweep(kit, R, prof, mat, y0, y1, margin=0.0, cap=True):
    for s in R.loop_paths(y0, y1, margin):
        closed = np.allclose(s[0], s[-1])
        kit.sweep(prof, subdivide_path(P3([tuple(p) for p in s]), 0.6), mat, ref=(0, 1, 0), uv_mode='box',
                  cap0=cap and not closed, cap1=cap and not closed)


def rect_minus(L, H, holes):
    """Rectangles covering [0,L]x[0,H] minus holes [(u0,u1,y0,y1)] (holes assumed disjoint, column decomposition)."""
    us = sorted(set([0.0, L] + [h[0] for h in holes] + [h[1] for h in holes]))
    out = []
    for a, b in zip(us[:-1], us[1:]):
        ys = [0.0, H]
        for (u0, u1, y0, y1) in holes:
            if u0 <= a + 1e-9 and u1 >= b - 1e-9: ys += [y0, y1]
        ys = sorted(set(min(max(y, 0.0), H) for y in ys))
        for c, d in zip(ys[:-1], ys[1:]):
            mid = (c + d) / 2
            inside = any(u0 <= a + 1e-9 and u1 >= b - 1e-9 and y0 <= mid <= y1 for (u0, u1, y0, y1) in holes)
            if not inside and d - c > 1e-4 and b - a > 1e-4: out.append((a, b, c, d))
    return out


# ============================================================================================ shell
def room_shell(kit, R, floor='tiles', ceiling=True, cornice=True, kick=True, band=True, band_y=(2.38, 2.66), slab=True):
    hx, hz, H = R.hx, R.hz, R.H
    # floor slab + tiles
    sk = R.skin
    if slab: kit.box((-hx - sk['-x'][1], -0.32, -hz - sk['-z'][1]), (hx + sk['+x'][1], -0.02, hz + sk['+z'][1]), DS, r=0.0, support=0, cell=1.0, drop=('-y',))
    if floor == 'tiles':
        nx, nz = int(round(2 * hx)), int(round(2 * hz))
        xs = np.linspace(-hx, hx, nx + 1); zs = np.linspace(-hz, hz, nz + 1)
        for i in range(nx):
            for j in range(nz):
                kit.box((xs[i] + 0.004, -0.02, zs[j] + 0.004), (xs[i + 1] - 0.004, 0.0, zs[j + 1] - 0.004), DP, r=0.004, support=0.0,
                        cell=1.0, drop=('-y',))
                kit.hw('screw', (xs[i] + 0.04, 0.0, zs[j] + 0.04), (0, 1, 0), BS)
                kit.hw('screw', (xs[i + 1] - 0.04, 0.0, zs[j + 1] - 0.04), (0, 1, 0), BS)
    # back skins (with openings) for every wall + doorway reveals
    for (n, A, B) in R.walls:
        L = R.L(n)
        with kit.at(R.M(n)):
            s0, s1 = R.skin[n]
            for (a, b, c, d) in rect_minus(L, H, [(o[0], o[1], o[2], o[3]) for o in R.open[n]]):
                kit.box((s0, c, a), (s1, d, b), DS, r=0.0, support=0, cell=1.0)
            for (u0, u1, y0, y1) in R.open[n]:
                for (p, q) in ((u0 - 0.01, u0), (u1, u1 + 0.01)):
                    kit.box((-0.02, y0, p), (s1, y1, q), PS, r=0.0, support=0, cell=1.0)
                if y1 < H: kit.box((-0.02, y1, u0 - 0.01), (s1, y1 + 0.01, u1 + 0.01), PS, r=0.0, support=0, cell=1.0)
                if y0 > 0: kit.box((-0.02, y0 - 0.01, u0 - 0.01), (s1, y0, u1 + 0.01), PS, r=0.0, support=0, cell=1.0)
    if ceiling:
        kit.plane((-hx - 0.02, H + 0.02, -hz - 0.02), (2 * hx + 0.04, 0, 0), (0, 0, 2 * hz + 0.04), max(1, int(hx)), max(1, int(hz)), DS)
    if cornice:   # chamfered cornice + cable tray along the top of the walls
        prof = poly_profile(ccw([(0.0, H - 0.34), (0.03, H - 0.34), (0.03, H), (-0.30, H), (-0.30, H - 0.04), (-0.05, H - 0.30)]), 0.008)
        room_sweep(kit, R, prof, PS, H - 0.34, H, cap=True)
        room_sweep(kit, R, rect_prof(-0.36, -0.30, H - 0.02, H + 0.02, r=0.004, support=0.0), DS, H - 0.02, H)
    if kick:
        room_sweep(kit, R, poly_profile(ccw([(0.0, 0.0), (0.03, 0.0), (0.03, 0.32), (-0.04, 0.32), (-0.06, 0.29), (-0.06, 0.0)]), 0.006), DS, 0.0, 0.32)
    if band:
        b0, b1 = band_y
        room_sweep(kit, R, rect_prof(0.06, 0.10, b0, b1, r=0.0, support=0.0), DS, b0, b1, cap=False)
        room_sweep(kit, R, rect_prof(-0.05, 0.06, b0 - 0.015, b0 + 0.012, r=0.005, support=0.0), PS, b0, b1)
        room_sweep(kit, R, rect_prof(-0.05, 0.06, b1 - 0.012, b1 + 0.015, r=0.005, support=0.0), PS, b0, b1)
        for (d, yy, r, m) in ((0.035, b0 + 0.06, 0.028, PS), (0.04, b0 + 0.13, 0.022, BS), (0.035, b0 + 0.2, 0.03, RED)):
            room_sweep(kit, R, circle(r, 10) + (d, yy), m, b0, b1, cap=True)


def pilaster(kit, u, y0, y1, w=0.24, dep=0.16, hz_h=0.45, sp=0.24):
    """Vertical I-beam pilaster on a wall (canonical coords), protruding into the room."""
    kit.box((-dep, y0 + hz_h, u - w / 2), (-dep + 0.026, y1, u + w / 2), DS, r=0.006, cell=0.6)
    kit.box((-dep, y0, u - w / 2), (-dep + 0.026, y0 + hz_h, u + w / 2), HZ, r=0.006)
    kit.box((-dep + 0.026, y0, u - 0.01), (0.0, y1, u + 0.01), DS, r=0.0, support=0, cell=0.6)
    kit.box((-0.01, y0, u - w / 2 - 0.02), (0.0, y1, u + w / 2 + 0.02), DS, r=0.0, support=0, cell=0.6)
    for yy in np.arange(y0 + hz_h + 0.2, y1 - 0.1, sp):
        for o in (-w / 2 + 0.03, w / 2 - 0.03): kit.hw('rivet', (-dep, yy, u + o), (-1, 0, 0), DS)
    for yy in (y0 + 0.08, y0 + hz_h - 0.08):
        for o in (-w / 2 + 0.04, w / 2 - 0.04): kit.hw('hex', (-dep, yy, u + o), (-1, 0, 0), DS)


def wall_bay(kit, u0, u1, H, style=0, band_y=(2.38, 2.66), rng=None):
    """Layered panels between pilasters (canonical wall coords), front face plane d=0. With `rng` the upper panels vary
    (density pass, as on the hall walls): ~20 % dark steel, ~40 % carry a bolted doubler plate."""
    g = 0.005
    b0, b1 = band_y
    if style == 2:      # louvre vent: the lower plate is cut around it so the slats and dark back are visible
        lu0, lu1 = u0 + 0.15, u1 - 0.15
        frame_hole(kit, 0.0, 0.026, 0.33, b0 - 0.016, u0 + g, u1 - g, 0.6, 1.4, lu0, lu1, PS)
        for (yy, ua, ub) in ((0.36, u0 + 0.035, u1 - 0.035), (b0 - 0.046, u0 + 0.035, u1 - 0.035)):
            kit.bolt_row((0.0, yy, ua), (0.0, yy, ub), max(2, int(round((ub - ua) / 0.2)) + 1), (-1, 0, 0), 'hex_s', DS)
    else:
        panel(kit, 0.0, 0.33, b0 - 0.016, u0 + g, u1 - g, PS, bolts=('hex_s', 0.2, 0.03), cell=0.4)
    if style == 0:
        raised(kit, 0.0, 0.5, b0 - 0.2, u0 + 0.1, u1 - 0.1, PS)
        kit.box((-0.026, 1.25, u0 + 0.12), (-0.016, 1.45, u0 + 0.5), BS, r=0.003)
    elif style == 1:
        for (a, b) in ((u0 + 0.08, (u0 + u1) / 2 - 0.04), ((u0 + u1) / 2 + 0.04, u1 - 0.08)):
            raised(kit, 0.0, 0.45, b0 - 0.15, a, b, PS)
    elif style == 2:
        louvre(kit, 0.0, 0.6, 1.4, u0 + 0.15, u1 - 0.15)
    # upper zone panels up to the cornice
    top = H - 0.34
    ys = [b1 + 0.016]
    while top - ys[-1] > 1.6: ys.append(ys[-1] + 1.2)
    ys.append(top)
    for (a, b) in zip(ys[:-1], ys[1:]):
        mat = DS if rng is not None and rng.random() < 0.2 else PS
        panel(kit, 0.0, a + 0.004, b - 0.004, u0 + g, u1 - g, mat, bolts=('hex_s', 0.25, 0.03), cell=0.5)
        if rng is not None and b - a > 0.9 and u1 - u0 > 0.9 and rng.random() < 0.4:
            raised(kit, 0.0, a + 0.22, b - 0.22, u0 + 0.2, u1 - 0.2, DS if mat == PS and rng.random() < 0.35 else PS)


def room_walls(kit, R, spacing=1.9, styles=None, skip=(), band_y=(2.38, 2.66), y_from=None):
    """Pilasters + bays on every free stretch of every wall. skip: wall names to leave bare (covered by big items)."""
    k = 0
    for (n, A, B) in R.walls:
        if n in skip: continue
        with kit.at(R.M(n)):
            for (a, b) in R.free(n, 0.0, R.H - 0.4, margin=0.0):
                L = b - a
                nb = max(1, int(round(L / spacing)))
                us = np.linspace(a, b, nb + 1)
                for i in range(nb):
                    st = (styles[k % len(styles)] if styles else k % 2)
                    wall_bay(kit, us[i] + (0.13 if i == 0 else 0.12), us[i + 1] - (0.13 if i == nb - 1 else 0.12), R.H, st, band_y)
                    k += 1
                for u in us[1:-1]: pilaster(kit, u, 0.0, R.H - 0.34)


def corner_columns(kit, R, w=0.26):
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = sx * R.hx, sz * R.hz
            kit.box((x - sx * w, 0.0, z - sz * w), (x, 0.5, z), HZ, r=0.02)
            kit.box((x - sx * w, 0.5, z - sz * w), (x, R.H - 0.3, z), PS, r=0.02, cell=0.6)
            for yy in np.arange(0.7, R.H - 0.4, 0.3):
                kit.hw('rivet', (x - sx * w, yy, z - sz * w * 0.5), (-sx, 0, 0), DS)


def room_collision(kit, R, extra_floor=0.0):
    hx, hz, H = R.hx, R.hz, R.H
    sk = R.skin
    lo = (-hx - sk['-x'][1], -hz - sk['-z'][1]); hi = (hx + sk['+x'][1], hz + sk['+z'][1])
    kit.col_box((lo[0], -0.32, lo[1]), (hi[0], 0.0, hi[1]))
    kit.col_box((lo[0], H, lo[1]), (hi[0], H + 0.3, hi[1]))
    for (n, A, B) in R.walls:
        L = R.L(n)
        with kit.at(R.M(n)):
            for (a, b, c, d) in rect_minus(L, H, R.open[n]):
                kit.col_box((0.0, c, a), (R.skin[n][1], d, b))


# ============================================================================================ furniture
def pressure_vessel(kit, x, z, r=0.42, y0=0.22, h=2.75):
    """Vertical tank with domed ends, base ring, bands, manifold and gauge."""
    with kit.at(T(x, 0, z)):
        prof = [(0.0, y0)] + [(r * math.sin(a), y0 + 0.28 - 0.28 * math.cos(a)) for a in np.linspace(0.2, math.pi / 2, 5)] + \
               [(r, y0 + h - 0.3)] + [(r * math.cos(a), y0 + h - 0.3 + 0.3 * math.sin(a)) for a in np.linspace(0.25, math.pi / 2 - 0.15, 4)] + [(0.0, y0 + h)]
        kit.lathe(prof, PS, 28)
        kit.lathe([(r * 0.9, 0.0), (r * 0.95, 0.0), (r * 0.95, y0 + 0.12), (r * 0.9, y0 + 0.12), (r * 0.9, 0.0)], DS, 24)
        kit.lathe([(0.0, 0.0), (r * 1.05, 0.0), (r * 1.05, 0.03), (0.0, 0.03)], DS, 24)
        for yy in (y0 + 0.55, y0 + h * 0.5, y0 + h - 0.55):
            kit.lathe([(r, yy - 0.04), (r + 0.012, yy - 0.04), (r + 0.012, yy + 0.04), (r, yy + 0.04)], HZ if yy == y0 + h * 0.5 else DS, 28)
        for k in range(6):
            a = TAU * k / 6 + 0.2
            kit.hw('hex', (math.cos(a) * r * 1.0, 0.03, math.sin(a) * r * 1.0), (0, 1, 0), DS)
        # top nozzle, valve, pipe to ceiling
        kit.lathe([(0.0, y0 + h - 0.02), (0.09, y0 + h - 0.02), (0.09, y0 + h + 0.1), (0.0, y0 + h + 0.1)], DS, 16)
        flange(kit, (0.0, y0 + h + 0.12, 0.0), (0, 1, 0), 0.05, RS, 6)
        kit.tube([(0.0, y0 + h + 0.1, 0.0), (0.0, y0 + h + 0.45, 0.0), (0.0, y0 + h + 0.6, 0.3), (0.0, 4.4, 0.3)], 0.05, RS, n=12, fillet=0.12)
        # side gauge + data plate (facing room centre: -x if x > 0)
        s = -1 if x > 0 else 1
        kit.tube([(s * r, y0 + 1.5, 0.0), (s * (r + 0.12), y0 + 1.5, 0.0)], 0.015, BS, n=8, max_len=0)
        kit.lathe([(0.0, 0.0), (0.075, 0.0), (0.075, 0.035), (0.0, 0.035)], BS, 16, M=basis_y_to((s, 0, 0), (s * (r + 0.12), y0 + 1.5, 0.0)))
        kit.lathe([(0.0, 0.035), (0.065, 0.035), (0.065, 0.04), (0.0, 0.04)], GL, 16, M=basis_y_to((s, 0, 0), (s * (r + 0.12), y0 + 1.5, 0.0)))
        kit.obox((0.004, 0.2, 0.32), BS, T(s * (r + 0.004), y0 + 1.05, 0.0), r=0.002)


def locker_bank(kit, n, w=0.5, h=2.0, dep=0.5, damaged=()):
    """Lockers along u (canonical coords), backs on the wall plane (d=0), fronts at d=-dep."""
    kit.box((-dep, 0.0, -0.02), (0.0, 0.1, n * w + 0.02), DS, r=0.006)                       # plinth
    kit.box((-dep - 0.02, h, -0.02), (0.0, h + 0.06, n * w + 0.02), PS, r=0.008)             # top
    for i in range(n + 1):
        kit.box((-dep, 0.1, i * w - 0.01), (0.0, h, i * w + 0.01), PS, r=0.003)
    for i in range(n):
        a, b = i * w + 0.012, (i + 1) * w - 0.012
        if i in damaged:   # door hanging open
            with kit.at(T(-dep, 0.0, a) @ Ry(-1.1)):
                kit.box((-0.02, 0.12, 0.0), (0.0, h - 0.03, b - a), PS, r=0.004)
            kit.box((-dep + 0.02, 0.1, a), (-0.02, 0.12, b), DS, r=0.0, support=0)
            kit.box((-0.4, 1.55, a), (-0.02, 1.57, b), DS, r=0.002)                          # shelf
            continue
        kit.box((-dep - 0.018, 0.12, a), (-dep, h - 0.03, b), PS, r=0.004)
        for yy in (h - 0.35, h - 0.3, h - 0.25, h - 0.2, 0.3, 0.35, 0.4):
            kit.box((-dep - 0.022, yy - 0.008, a + 0.1), (-dep - 0.018, yy + 0.008, b - 0.1), DS, r=0.0, support=0)
        kit.box((-dep - 0.05, 1.0, b - 0.07), (-dep - 0.018, 1.2, b - 0.04), BS, r=0.006)
        kit.box((-dep - 0.021, 1.55, a + 0.08), (-dep - 0.018, 1.65, a + 0.3), BS, r=0.002)
        for yy in (0.3, h - 0.3):
            kit.tube([(-dep - 0.012, yy - 0.05, a - 0.004), (-dep - 0.012, yy + 0.05, a - 0.004)], 0.008, BS, n=6, cap0=True, cap1=True, max_len=0)
    # back panel inside open lockers
    kit.box((-0.03, 0.1, 0.0), (0.0, h, n * w), DS, r=0.0, support=0)


def bench(kit, u0, u1, seat_y=0.46, dep=0.42, harness=True):
    """Wall bench with fold-down seat slats and (optional) harness anchors (canonical coords)."""
    kit.box((-dep, seat_y - 0.05, u0), (-0.02, seat_y, u1), PS, r=0.012, cell=0.5)
    for k in range(int((u1 - u0) / 0.12)):
        uu = u0 + 0.06 + k * 0.12
        kit.box((-dep + 0.02, seat_y, uu - 0.045), (-0.04, seat_y + 0.012, uu + 0.045), RB, r=0.004, support=0)
    for uu in np.linspace(u0 + 0.1, u1 - 0.1, max(2, int((u1 - u0) / 0.8) + 1)):
        kit.add(slab_xy([(0.0, 0.0), (0.0, seat_y - 0.05), (-dep + 0.05, seat_y - 0.05)], uu - 0.01, uu + 0.01), DS)
        kit.box((-0.02, 0.05, uu - 0.05), (0.0, seat_y - 0.03, uu + 0.05), DS, r=0.003)
    kit.box((-0.06, seat_y + 0.1, u0), (-0.02, seat_y + 0.55, u1), RB, r=0.02, cell=0.4)          # back pad
    for uu in ([] if not harness else np.linspace(u0 + 0.35, u1 - 0.35, max(2, int((u1 - u0) / 0.6)))):
        kit.lathe([(0.0, 0.0), (0.03, 0.0), (0.03, 0.02), (0.0, 0.02)], BS, 10, M=basis_y_to((-1, 0, 0), (-0.02, 1.3, uu)))
        kit.tube([(-0.04, 1.3, uu), (-0.08, 1.0, uu + 0.02), (-0.1, 0.75, uu - 0.03), (-0.2, seat_y + 0.02, uu)], 0.012, RED, n=6, fillet=0.1, max_len=0)


def console_desk(kit, u0, u1, h=0.95, dep=0.7, screens=3):
    """Sloped control desk against a wall (canonical coords): front at d=-dep, screens on the slope + upright."""
    kit.box((-dep + 0.08, 0.0, u0), (0.0, 0.08, u1), DS, r=0.006)
    kit.box((-dep + 0.1, 0.08, u0), (0.0, h - 0.12, u1), PS, r=0.01, cell=0.5)
    slope = [(-dep, h - 0.14), (-dep, h - 0.08), (-0.25, h + 0.08), (0.0, h + 0.08), (0.0, h - 0.14)]
    kit.add(slab_xy(slope, u0, u1).xf(np.eye(4)), PS)
    kit.box((-dep - 0.01, h - 0.16, u0), (-dep + 0.02, h - 0.06, u1), RB, r=0.01)
    ang = math.atan2(0.16, dep - 0.25)
    w = (u1 - u0) / screens
    for i in range(screens):
        uc = u0 + (i + 0.5) * w
        M = T(-(dep + 0.25) / 2, h, uc) @ Rz(-(math.pi / 2 - ang)) @ Ry(-math.pi / 2)
        with kit.at(M):
            screen_quad(kit, (0.0, 0.0, 0.004), w * 0.62, 0.22)
            for k in range(5):
                kit.box((-w * 0.3 + k * w * 0.15, -0.18, 0.0), (-w * 0.3 + k * w * 0.15 + 0.04, -0.15, 0.012), PL if k % 2 else RB, r=0.003, support=0)
    # upright display housing at the back
    kit.box((-0.25, h + 0.08, u0 + 0.05), (-0.02, h + 0.62, u1 - 0.05), DS, r=0.012, cell=0.5)
    for i in range(screens):
        uc = u0 + (i + 0.5) * w
        with kit.at(T(-0.251, h + 0.35, uc) @ Ry(-math.pi / 2)):
            screen_quad(kit, (0.0, 0.0, 0.0), w * 0.8, 0.4)


def round_vent(kit, pos, normal, R=0.45, mat=DS):
    """Round ceiling/wall exhaust vent: flange ring, radial vanes, hub."""
    M = basis_y_to(normal, pos)
    kit.lathe([(R - 0.06, 0.0), (R + 0.05, 0.0), (R + 0.05, 0.02), (R - 0.02, 0.045), (R - 0.06, 0.045), (R - 0.06, 0.0)], PS, 32, M=M)
    for k in range(12):
        a = TAU * k / 12
        c = np.array([math.cos(a), 0, math.sin(a)]) * (R * 0.55)
        kit.add(rbox((R * 0.9, 0.006, 0.07), None, r=0.0, support=0, cell=0).xf(M @ T(c[0], 0.03, c[2]) @ Ry(-a) @ Rx(0.6)), mat)
    kit.lathe([(0.0, -0.06), (0.09, -0.06), (0.09, 0.08), (0.0, 0.08)], DS, 16, M=M)
    for k in range(8):
        a = TAU * k / 8
        kit.hw('hex_s', np.asarray(pos, float) + (M[:3, :3] @ np.array([math.cos(a) * (R + 0.02), 0.02, math.sin(a) * (R + 0.02)])), M[:3, :3] @ np.array([0, 1.0, 0]), BS)


def pendant_lamp(kit, pos, drop=0.7):
    x, y, z = pos
    kit.tube([(x, y + drop, z), (x, y + 0.12, z)], 0.01, BS, n=8, max_len=0)
    kit.lathe([(0.0, 0.12), (0.1, 0.12), (0.18, 0.0), (0.19, -0.01), (0.17, -0.01), (0.09, 0.1), (0.0, 0.1)][::-1], PS, 20, M=T(x, y, z))
    kit.lathe([(0.0, -0.005), (0.16, -0.005), (0.08, 0.09), (0.0, 0.09)], EW, 16, M=T(x, y, z))
    for k in range(4):
        a = TAU * k / 4
        kit.tube([(x + 0.19 * math.cos(a), y - 0.01, z + 0.19 * math.sin(a)), (x + 0.12 * math.cos(a), y - 0.12, z + 0.12 * math.sin(a)),
                  (x, y - 0.16, z)], 0.004, DS, n=5, max_len=0)


def ceiling_beam(kit, a, b, y_top, depth=0.24, w=0.16, mat=DS):
    """I-beam under the ceiling from plan point a to b (x,z)."""
    P = P3([a, b], 0.0)
    prof = ccw([(-w / 2, -depth), (w / 2, -depth), (w / 2, -depth + 0.022), (0.009, -depth + 0.022), (0.009, -0.022), (w / 2, -0.022),
                (w / 2, 0.0), (-w / 2, 0.0), (-w / 2, -0.022), (-0.009, -0.022), (-0.009, -depth + 0.022), (-w / 2, -depth + 0.022)])
    P = P + np.array([0, y_top, 0])
    kit.sweep(poly_profile(prof, 0.004), subdivide_path(P, 0.8), mat, ref=(0, 1, 0), uv_mode='box', cap0=True, cap1=True)


def floor_drain(kit, c, R=0.45):
    """Drain cover sitting on the floor tiles: hazard ring, dark plate, bars."""
    x, z = c
    kit.lathe([(R - 0.03, 0.0), (R + 0.08, 0.0), (R + 0.08, 0.008), (R - 0.03, 0.008), (R - 0.03, 0.0)], HZ, 32, M=T(x, 0.0, z))
    kit.lathe([(R - 0.02, 0.003), (0.0, 0.003)], DS, 28, M=T(x, 0.0, z))
    for k in range(-4, 5):
        hw_ = math.sqrt(max((R - 0.03) ** 2 - (k * 0.09) ** 2, 0.0))
        if hw_ < 0.03: continue
        kit.box((x - hw_, 0.003, z + k * 0.09 - 0.008), (x + hw_, 0.013, z + k * 0.09 + 0.008), BS, r=0.0, support=0)
    kit.box((x - 0.012, 0.003, z - R + 0.04), (x + 0.012, 0.015, z + R - 0.04), BS, r=0.002, support=0)


def tie_ring(kit, pos):
    x, y, z = pos
    kit.box((x - 0.06, y, z - 0.04), (x + 0.06, y + 0.012, z + 0.04), DS, r=0.003)
    ring = [(x + 0.05 * math.cos(a), y + 0.014 + 0.003 * math.sin(a), z + 0.05 * math.sin(a)) for a in np.linspace(0, TAU, 13)]
    kit.tube(ring, 0.007, BS, n=6, max_len=0)


# ============================================================================================ airlock
def wall_run(kit, R, n, bays, pilasters=(), styles=(0, 1, 2), band_y=(2.38, 2.66)):
    with kit.at(R.M(n)):
        for i, (a, b) in enumerate(bays):
            wall_bay(kit, a, b, R.H, styles[i % len(styles)], band_y)
        for u in pilasters: pilaster(kit, u, 0.0, R.H - 0.34)


def surface_vent(kit, y0, y1, u0, u1):
    """Louvre vent box mounted on the panel face (canonical coords)."""
    kit.box((-0.045, y0 - 0.04, u0 - 0.04), (0.0, y1 + 0.04, u1 + 0.04), DS, r=0.006)
    louvre(kit, -0.1, y0, y1, u0, u1, n=max(4, int((y1 - y0) / 0.06)))


def airlock_room(name='airlock_room', seed=401):
    """6 x 6 x 4 m pressure chamber. Doorways (3.04 x 3.02) centred on the +-Z walls (z = +-3): standard door at +Z,
    airlock_door hatch at -Z. Interior panel faces at |x|, |z| = 2.85, deck at y = 4.0."""
    kit = Kit(name, seed)
    R = Room(kit, 6.0, 6.0, 4.0)
    R.add_opening('+z', 0.0, DOOR_W, 0.0, DOOR_H)
    R.add_opening('-z', 0.0, DOOR_W, 0.0, DOOR_H)
    room_shell(kit, R)
    room_walls(kit, R, spacing=1.9, styles=(1, 0), skip=('+z', '+x', '-x'))
    corner_columns(kit, R)
    hx, hz, H = R.hx, R.hz, R.H
    # +Z wall: only above / beside the door frame (the frame covers |x| < 2.8, y < 3.45)
    with kit.at(R.M('+z')):
        L = R.L('+z')
        for (a, b) in ((0.0, L / 2 - 0.005), (L / 2 + 0.005, L)):
            panel(kit, 0.0, 3.68, H - 0.34, a + 0.13, b - 0.13, PS, bolts=('hex_s', 0.25, 0.03))
        for u in (0.23, L - 0.23):
            kit.box((-0.03, 1.4, u - 0.08), (-0.02, 1.9, u + 0.08), HZ, r=0.002)
    # +X wall: tank corner, locker bank (one hanging open), pilaster, harness bench
    wall_run(kit, R, '+x', [(0.13, 1.18), (1.22, 3.33), (3.57, 5.57)], pilasters=(3.45,), styles=(1, 0, 1))
    with kit.at(R.M('+x')):
        with kit.at(T(0.0, 0.0, 1.27)):
            locker_bank(kit, 4, damaged=(2,))
        bench(kit, 3.66, 5.42)
    kit.col_box((hx - 0.52, 0.0, -hz + 1.27), (hx, 2.06, -hz + 3.27))
    kit.col_box((hx - 0.44, 0.0, -hz + 3.66), (hx, 0.48, -hz + 5.42))
    # -X wall: purge lever, console, purge vents, tank corner
    wall_run(kit, R, '-x', [(0.13, 1.68), (1.72, 3.98), (4.22, 5.57)], pilasters=(4.1,), styles=(0, 1, 1))
    with kit.at(R.M('-x')):
        console_desk(kit, 1.75, 3.95, screens=3)
        for (a, b) in ((1.85, 2.8), (2.9, 3.85)):
            surface_vent(kit, 2.85, 3.5, a, b)
        kit.box((-0.12, 1.1, 1.2), (0.0, 1.7, 1.6), PS, r=0.012)
        kit.box((-0.125, 1.15, 1.25), (-0.12, 1.65, 1.55), HZ, r=0.004)
        kit.tube([(-0.12, 1.4, 1.4), (-0.3, 1.55, 1.4), (-0.36, 1.68, 1.4)], 0.02, RED, n=10, fillet=0.06, cap1=True, max_len=0)
        kit.lathe([(0.0, 0.0), (0.035, 0.0), (0.035, 0.12), (0.0, 0.12)], RB, 12, M=basis_y_to((-0.42, 1, 0), (-0.36, 1.68, 1.4)))
    kit.col_box((-hx, 0.0, hz - 3.95), (-hx + 0.72, 1.0, hz - 1.75))
    # -Z wall: pressure vessels flank the hatch
    for s in (-1, 1):
        pressure_vessel(kit, s * 2.22, -2.2)
        kit.col_box((s * 2.22 - 0.45, 0.0, -2.65), (s * 2.22 + 0.45, 3.0, -1.75))
    # ceiling: crossing beams, beacon (engine light at (0,3.6,0)), purge nozzle ring, exhausts, pendant lamp
    ceiling_beam(kit, (-hx, 0.0), (hx, 0.0), H, 0.26, 0.18)
    ceiling_beam(kit, (0.0, -hz), (0.0, hz), H, 0.22, 0.16)
    for x in (-1.45, 1.45):
        ceiling_beam(kit, (x, -hz), (x, hz), H, 0.18, 0.14)
    kit.lathe([(0.0, 0.0), (0.16, 0.0), (0.16, 0.06), (0.12, 0.1), (0.0, 0.1)], DS, 20, M=T(0, H - 0.26, 0) @ Rx(math.pi))
    kit.lathe([(0.12, 0.1), (0.12, 0.2), (0.1, 0.26), (0.06, 0.29), (0.0, 0.3)], ER, 20, M=T(0, H - 0.26, 0) @ Rx(math.pi))
    for k in range(4):
        a = TAU * k / 4 + math.pi / 4
        kit.tube([(0.13 * math.cos(a), H - 0.36, 0.13 * math.sin(a)), (0.0, H - 0.57, 0.0)], 0.005, DS, n=5, max_len=0)
    ring = [(1.65 * math.cos(a), H - 0.32, 1.65 * math.sin(a)) for a in np.linspace(0, TAU, 33)]
    kit.tube(ring, 0.035, BS, n=10, max_len=0)
    for k in range(8):
        a = TAU * (k + 0.5) / 8
        p = np.array([1.65 * math.cos(a), H - 0.32, 1.65 * math.sin(a)])
        kit.tube([p, p + np.array([0, -0.08, 0])], 0.02, BS, n=8, max_len=0)
        kit.lathe([(0.0, 0.0), (0.035, 0.0), (0.03, 0.03), (0.0, 0.035)], DS, 10, M=T(*(p + np.array([0, -0.08, 0]))) @ Rx(math.pi))
    for k in range(4):
        a = TAU * k / 4
        kit.tube([(1.65 * math.cos(a), H - 0.3, 1.65 * math.sin(a)), (1.65 * math.cos(a), H, 1.65 * math.sin(a))], 0.01, BS, n=6, max_len=0)
    for z in (-1.5, 1.5):
        round_vent(kit, (0.72, H - 0.002, z), (0, -1, 0), 0.36)
    pendant_lamp(kit, (1.8, 3.3, -1.5), drop=0.7)
    # floor: drain, hazard bands at both doors, tie-down rings
    floor_drain(kit, (0.0, 0.0))
    for s in (-1, 1):
        z0, z1 = sorted((s * hz, s * (hz - 0.35)))
        kit.box((-1.52, 0.0, z0), (1.52, 0.004, z1), HZ, r=0.0, support=0)
    for (x, z) in ((-1.2, -1.2), (1.2, -1.2), (-1.2, 1.2), (1.2, 1.2)):
        tie_ring(kit, (x, 0.0, z))
    room_collision(kit, R)
    return kit


# ============================================================================================ junction
J_MEZ_Y = 3.5                       # mezzanine deck top
J_MEZ_X = 3.4                       # mezzanine front edge (deck spans x 3.4 .. 5.85 along the +X wall)
J_NOTCH_X, J_NOTCH_Z = 5.42, 2.95   # deck cut back over the +X door frame (frame reaches x = 5.563, y = 3.64)
J_STAIR = (2.1, 3.3, 0.6, 4.5, 18)  # x0, x1, z0 (foot), z1 (top), treads: rises toward +Z onto the landing
J_LAND = (2.1, 3.4, 4.5, 5.42)      # landing x0, x1, z0, z1 (clear of the +Z door frame at z >= 5.563)
J_WIN = (-3.9, 3.9, 1.1, 3.9)       # -X window z0, z1, y0, y1 (inside hall_wall_10m_window's 8 x 3 m opening)
J_WIN_MULL = (-1.3, 1.3)


def upper_bay(kit, u0, u1, y0=4.72, y1=6.66, ribs=True):
    """Tall upper-zone plating above the second service band: two panel rows + bolted vertical stiffeners."""
    g = 0.005; ym = (y0 + y1) / 2
    for (a, b) in ((y0, ym - 0.004), (ym + 0.004, y1)):
        panel(kit, 0.0, a, b, u0 + g, u1 - g, PS, bolts=('rivet_s', 0.42, 0.03), cell=0.6)
    if ribs and u1 - u0 > 1.0:
        n = max(2, int(round((u1 - u0) / 0.8)))
        for uc in np.linspace(u0, u1, n + 1)[1:-1]:
            kit.box((-0.05, y0 + 0.06, uc - 0.03), (0.0, y1 - 0.06, uc + 0.03), DS, r=0.004, cell=0.8)
            for yy in (y0 + 0.12, y1 - 0.12): kit.hw('hex_s', (-0.05, yy, uc), (-1, 0, 0), DS)


def tall_bay(kit, u0, u1, style, upper=True):
    wall_bay(kit, u0, u1, 4.74, style)          # lower panels, band at 2.38..2.66, panels up to 4.4
    if upper: upper_bay(kit, u0, u1)


def frame_zone(kit, u0, u1, y0=3.68, edge_strips=True):
    """Plating above a door frame / surround (up to the upper band) + upper bay; plain strips tucked behind the frame
    edges down to the kick so no slot to the back skin shows beside the frame."""
    panel(kit, 0.0, y0, 4.396, u0, u1, PS, bolts=('hex_s', 0.4, 0.03), cell=0.5)
    upper_bay(kit, u0, u1)
    if edge_strips:
        for (a, b) in ((u0 - 0.14, u0 + 0.3), (u1 - 0.3, u1 + 0.14)):
            panel(kit, 0.0, 0.33, y0 - 0.004, a, b, PS, cell=0.6)


def upper_band(kit, R, b0=4.4, b1=4.7):
    """Second service band (closed loop around the room above all openings)."""
    room_sweep(kit, R, rect_prof(0.045, 0.065, b0, b1, r=0.0, support=0.0), DS, b0, b1, cap=False)
    room_sweep(kit, R, rect_prof(-0.05, 0.045, b0 - 0.015, b0 + 0.012, r=0.005, support=0.0), PS, b0, b1)
    room_sweep(kit, R, rect_prof(-0.05, 0.045, b1 - 0.012, b1 + 0.015, r=0.005, support=0.0), PS, b0, b1)
    for (d, yy, r, m) in ((0.0, b0 + 0.1, 0.045, RS), (0.012, b0 + 0.205, 0.024, PS), (0.016, b0 + 0.258, 0.018, BS)):
        room_sweep(kit, R, circle(r, 12) + (d, yy), m, b0, b1, cap=True)


def portal_surround(kit, u0, u1, y1, W=0.78, top=1.08, dep=0.14):
    """Heavy doorway surround on the room side of an open doorway (canonical coords). Its inner faces sit 12 mm
    outside the opening so the reveal liner and a corr_rib at the joint stay visible without coplanar faces."""
    e = 0.012
    a0, a1, yt = u0 - e, u1 + e, y1 + top
    kit.box((-dep, 0.0, u0 - W), (0.0, yt, a0), PS, r=0.012, cell=0.6)
    kit.box((-dep, 0.0, a1), (0.0, yt, u1 + W), PS, r=0.012, cell=0.6)
    kit.box((-dep, y1 + e, a0), (0.0, yt, a1), PS, r=0.012, cell=0.6)
    for (p, q) in ((u0 - W + 0.06, a0 - 0.06), (a1 + 0.06, u1 + W - 0.06)):
        kit.box((-dep - 0.012, 0.0, p), (-dep, 1.25, q), HZ, r=0.004)                     # hazard kick plates
        kit.box((-dep - 0.01, 1.4, p + 0.05), (-dep, yt - 0.25, p + 0.11), DS, r=0.003)  # stiffener strips
        kit.box((-dep - 0.01, 1.4, q - 0.11), (-dep, yt - 0.25, q - 0.05), DS, r=0.003)
        for uu in (p + 0.08, q - 0.08):
            kit.bolt_row((-dep - 0.01, 1.55, uu), (-dep - 0.01, yt - 0.35, uu), 7, (-1, 0, 0), 'hex', DS)
    kit.box((-dep - 0.014, y1 + 0.12, a0 + 0.1), (-dep, y1 + 0.3, a1 - 0.1), HZ, r=0.004)          # header hazard band
    kit.bolt_row((-dep, yt - 0.12, u0 - W + 0.1), (-dep, yt - 0.12, u1 + W - 0.1), 16, (-1, 0, 0), 'hex', DS)
    uc = (u0 + u1) / 2
    lamp_socket(kit, (-dep, yt - 0.42, uc), (-1, 0, 0), r=0.08, depth=0.07, lens=EA)
    kit.box((-dep - 0.02, yt - 0.6, uc - 0.5), (-dep, yt - 0.56, uc - 0.2), BS, r=0.003)
    kit.box((-dep - 0.02, yt - 0.6, uc + 0.2), (-dep, yt - 0.56, uc + 0.5), BS, r=0.003)


def room_window(kit, u0, u1, y0, y1, mullions=(), W=0.22, dep=0.2):
    """Heavy observation-window frame on a room wall (canonical coords, d outward). Glass in the frame plane."""
    for (a, b) in (((u0 - W, y0 - W), (u1 + W, y0)), ((u0 - W, y1), (u1 + W, y1 + W)), ((u0 - W, y0), (u0, y1)), ((u1, y0), (u1 + W, y1))):
        kit.box((-dep, a[1], a[0]), (0.0, b[1], b[0]), PS, r=0.014, cell=0.6)
    t = 0.035
    for (a, b) in (((u0, y0), (u1, y0 + t)), ((u0, y1 - t), (u1, y1)), ((u0, y0), (u0 + t, y1)), ((u1 - t, y0), (u1, y1))):
        kit.box((-0.135, a[1], a[0]), (-0.1, b[1], b[0]), RB, r=0.004)
        kit.box((-0.088, a[1], a[0]), (-0.055, b[1], b[0]), RB, r=0.004)
    kit.box((-0.1, y0, u0), (-0.088, y1, u1), GL, r=0.0, support=0, cell=0)
    for uc in mullions:
        kit.box((-dep + 0.02, y0, uc - 0.06), (0.0, y1, uc + 0.06), PS, r=0.01, cell=0.6)
        kit.box((-dep + 0.012, y0 + 0.25, uc - 0.03), (-dep + 0.02, y1 - 0.25, uc + 0.03), DS, r=0.0, support=0)
        kit.bolt_row((-dep + 0.02, y0 + 0.14, uc), (-dep + 0.02, y1 - 0.14, uc), 2, (-1, 0, 0), 'hex', DS)
    for (yy, ua, ub) in ((y0 - W / 2, u0 - W / 2, u1 + W / 2), (y1 + W / 2, u0 - W / 2, u1 + W / 2)):
        kit.bolt_row((-dep, yy, ua), (-dep, yy, ub), int((ub - ua) / 0.32) + 1, (-1, 0, 0), 'hex', DS)
    for uu in (u0 - W / 2, u1 + W / 2):
        kit.bolt_row((-dep, y0 + 0.1, uu), (-dep, y1 - 0.1, uu), 8, (-1, 0, 0), 'hex', DS)
    # sill shelf with hazard nosing + gussets, header hood with light bar
    kit.box((-0.48, y0 - 0.085, u0 - 0.1), (-dep, y0 - 0.035, u1 + 0.1), PS, r=0.01, cell=0.6)
    kit.box((-0.5, y0 - 0.09, u0 - 0.1), (-0.47, y0 - 0.03, u1 + 0.1), HZ, r=0.006)
    for uu in np.linspace(u0 + 0.15, u1 - 0.15, 6):
        kit.add(slab_xy([(0.0, 0.0), (0.0, -0.2), (0.26, 0.0)], -0.007, 0.007).xf(T(-dep, y0 - 0.085, uu) @ Ry(math.pi)), DS)
    yh = y1 + W
    kit.box((-0.32, yh, u0 - W - 0.05), (0.0, 4.385, u1 + W + 0.05), DS, r=0.014, cell=0.6)
    kit.bolt_row((-0.32, yh + 0.13, u0 - W), (-0.32, yh + 0.13, u1 + W), 18, (-1, 0, 0), 'hex_s', BS)
    kit.tube([(-0.26, yh - 0.02, u0 + 0.1), (-0.26, yh - 0.02, u1 - 0.1)], 0.013, EW, n=8, cap0=True, cap1=True, max_len=0)
    for uu in np.linspace(u0 + 0.1, u1 - 0.1, 7):
        kit.box((-0.29, yh - 0.04, uu - 0.012), (-0.2, yh, uu + 0.012), DS, r=0.003)


def under_window(kit, u0, u1, y_top, mullions=(), cable_us=(), vents=()):
    """Lower wall below a window: panels split at the mullions, surface louvres, cable entry boxes for consoles."""
    cuts = [u0] + list(mullions) + [u1]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        panel(kit, 0.0, 0.33, y_top, a + 0.006, b - 0.006, PS, bolts=('hex_s', 0.25, 0.03), cell=0.5)
    for (a, b) in vents:
        surface_vent(kit, 0.45, y_top - 0.12, a, b)
    for uc in cable_us:
        kit.box((-0.14, 0.36, uc - 0.16), (0.0, 0.62, uc + 0.16), DS, r=0.01)
        kit.box((-0.145, 0.42, uc - 0.12), (-0.14, 0.56, uc + 0.12), HZ, r=0.002)
        for k in range(3):
            kit.tube([(-0.14, 0.4, uc - 0.08 + k * 0.08), (-0.2, 0.36, uc - 0.08 + k * 0.08), (-0.25, 0.03, uc - 0.08 + k * 0.08),
                      (-0.45, 0.02, uc - 0.1 + k * 0.1)], 0.016, RB, n=6, fillet=0.06, max_len=0)


def ceiling_lamp(kit, x, z, y_lens, ceil=7.0):
    M = T(x, y_lens, z)
    kit.lathe([(0.17, 0.26), (0.56, 0.03), (0.6, 0.04), (0.6, 0.06), (0.2, 0.3), (0.17, 0.26)], PS, 28, M=M)
    kit.lathe([(0.0, 0.03), (0.56, 0.03)], EW, 24, M=M)
    kit.lathe([(0.0, 0.26), (0.23, 0.26), (0.23, 0.36), (0.0, 0.36)], DS, 16, M=M)
    for k in range(10):
        a = TAU * k / 10
        kit.obox((0.008, 0.08, 0.1), DS, M @ T(0.25 * math.cos(a), 0.3, 0.25 * math.sin(a)) @ Ry(-a), r=0.0, support=0, cell=0)
    for k in range(4):
        a = TAU * k / 4 + 0.4
        kit.tube([(x + 0.5 * math.cos(a), y_lens + 0.06, z + 0.5 * math.sin(a)), (x + 0.12 * math.cos(a), y_lens + 0.4, z + 0.12 * math.sin(a)),
                  (x, ceil, z)], 0.006, BS, n=5, max_len=0)
    kit.lathe([(0.0, 0.0), (0.14, 0.0), (0.14, 0.03), (0.0, 0.03)], DS, 12, M=T(x, ceil - 0.03, z))


def rect_duct(kit, x, z0, z1, y0, y1, w, grille_z=()):
    kit.box((x - w / 2, y0, z0), (x + w / 2, y1, z1), PS, r=0.012, cell=0.8)
    for z in np.arange(z0 + 0.7, z1 - 0.3, 1.5):
        kit.box((x - w / 2 - 0.03, y0 - 0.03, z - 0.025), (x + w / 2 + 0.03, y1 + 0.03, z + 0.025), DS, r=0.006)
        for (xx, yy, nn) in ((x - w / 2 - 0.03, (y0 + y1) / 2, (-1, 0, 0)), (x + w / 2 + 0.03, (y0 + y1) / 2, (1, 0, 0))):
            kit.hw('hex_s', (xx, yy, z), nn, BS)
    for z in np.arange(z0 + 1.45, z1 - 0.3, 3.0):
        kit.box((x - w / 2 - 0.08, y0 - 0.07, z - 0.03), (x + w / 2 + 0.08, y0 - 0.03, z + 0.03), DS, r=0.004)
        for s in (-1, 1):
            kit.tube([(x + s * (w / 2 + 0.06), y0 - 0.07, z), (x + s * (w / 2 + 0.06), 7.0, z)], 0.008, BS, n=6, max_len=0)
    for zc in grille_z:
        kit.box((x - w / 2 + 0.06, y0 - 0.025, zc - 0.4), (x + w / 2 - 0.06, y0, zc + 0.4), DS, r=0.006)
        for k in range(9):
            zz = zc - 0.32 + k * 0.08
            kit.obox((w - 0.16, 0.05, 0.006), BS, T(x, y0 - 0.03, zz) @ Rx(0.7), r=0.0, support=0, cell=0)


def cable_tray_x(kit, x0, x1, z, y, w=0.45, rng=None, ceil=7.0):
    kit.box((x0, y, z - w / 2), (x1, y + 0.008, z + w / 2), BS, r=0.0, support=0, cell=1.0)
    for s in (-1, 1):
        kit.box((x0, y + 0.008, z + s * w / 2 - 0.003), (x1, y + 0.08, z + s * w / 2 + 0.003), BS, r=0.0, support=0, cell=1.0)
    rng = rng or random.Random(5)
    for k in range(7):
        r = 0.012 + 0.008 * (k % 3 == 0)
        zz = z - w / 2 + 0.05 + k * (w - 0.1) / 6
        pts = [(x0, y + 0.008 + r, zz)] + [(xx, y + 0.008 + r, zz + rng.uniform(-0.012, 0.012)) for xx in np.linspace(x0 + 1.5, x1 - 1.5, 5)] + [(x1, y + 0.008 + r, zz)]
        kit.tube(catmull(pts, 4), r, (RB, RED, RB, BS)[k % 4], n=6, max_len=0)
    for xx in np.arange(x0 + 0.9, x1 - 0.3, 2.2):
        kit.box((xx - 0.03, y - 0.04, z - w / 2 - 0.06), (xx + 0.03, y, z + w / 2 + 0.06), DS, r=0.004)
        for s in (-1, 1):
            kit.tube([(xx, y - 0.04, z + s * (w / 2 + 0.04)), (xx, ceil, z + s * (w / 2 + 0.04))], 0.008, BS, n=6, max_len=0)


def pipe_run_x(kit, x0, x1, z, y, r, mat, supports=(), ceil=7.0):
    kit.tube([(x0, y, z), (x1, y, z)], r, mat, n=16, max_len=1.0)
    for xx in np.arange(x0 + 1.1, x1 - 0.5, 2.4):
        flange(kit, (xx, y, z), (1, 0, 0), r, PS, 8)
    for xx in supports:
        kit.tube([(xx, y - r - 0.012, z - r - 0.03), (xx, y - r - 0.012, z + r + 0.03)], 0.01, DS, n=6, cap0=True, cap1=True, max_len=0)
        for s in (-1, 1):
            kit.tube([(xx, y - r - 0.012, z + s * (r + 0.025)), (xx, ceil, z + s * (r + 0.025))], 0.008, BS, n=6, max_len=0)


def red_beacon_hanging(kit, x, y_top, z):
    kit.box((x - 0.07, y_top - 0.03, z - 0.07), (x + 0.07, y_top, z + 0.07), DS, r=0.004)
    kit.tube([(x, y_top - 0.03, z), (x, y_top - 0.12, z)], 0.02, DS, n=8, max_len=0)
    M = T(x, y_top - 0.12, z) @ Rx(math.pi)
    kit.lathe([(0.0, 0.0), (0.11, 0.0), (0.11, 0.05), (0.09, 0.08), (0.0, 0.08)], DS, 18, M=M)
    kit.lathe([(0.085, 0.08), (0.085, 0.16), (0.07, 0.21), (0.04, 0.235), (0.0, 0.24)], ER, 18, M=M)
    for k in range(4):
        a = TAU * k / 4 + math.pi / 4
        kit.tube([(x + 0.1 * math.cos(a), y_top - 0.2, z + 0.1 * math.sin(a)), (x, y_top - 0.385, z)], 0.005, DS, n=5, max_len=0)


def column(kit, x, z, y1, w=0.2, hz=0.5):
    kit.box((x - w / 2, 0.0, z - w / 2), (x + w / 2, y1, z + w / 2), DS, r=0.012, cell=0.8)
    kit.box((x - w / 2 - 0.004, 0.06, z - w / 2 - 0.004), (x + w / 2 + 0.004, hz, z + w / 2 + 0.004), HZ, r=0.012)
    kit.box((x - w / 2 - 0.08, 0.0, z - w / 2 - 0.08), (x + w / 2 + 0.08, 0.03, z + w / 2 + 0.08), DS, r=0.004)
    for sx in (-1, 1):
        for sz in (-1, 1):
            kit.hw('hex', (x + sx * (w / 2 + 0.045), 0.03, z + sz * (w / 2 + 0.045)), (0, 1, 0), BS)
    kit.box((x - w / 2 - 0.03, y1 - 0.025, z - w / 2 - 0.03), (x + w / 2 + 0.03, y1, z + w / 2 + 0.03), DS, r=0.004)


def junction_mezzanine(kit, R):
    Y, X0, XW, XN, ZN = J_MEZ_Y, J_MEZ_X, R.hx, J_NOTCH_X, J_NOTCH_Z
    lx0, lx1, lz0, lz1 = J_LAND
    sx0, sx1, sz0, sz1, sn = J_STAIR
    hz = R.hz
    regions = [(X0, XW, -hz, -ZN), (X0, XN, -ZN, ZN), (X0, XW, ZN, hz), (lx0, lx1, lz0, lz1)]
    GT = Y - 0.035                      # girder / joist tops
    with kit.at(T(0, Y, 0)):
        for (a, b, c, d) in regions:
            grating_region(kit, a + 0.004, b - 0.004, c + 0.004, d - 0.004)
        # edge channels: front fascia, notch edges, landing frame
        for (a, b, side) in (((X0, -hz), (X0, lz0), -1), ((X0, lz1), (X0, hz), -1), ((XN, -ZN), (XN, ZN), 1),
                             ((XN, -ZN), (XW, -ZN), -1), ((XN, ZN), (XW, ZN), 1),
                             ((lx0, lz0), (lx0, lz1), -1), ((lx0, lz1), (lx1, lz1), -1), ((lx0, lz0), (lx1, lz0), 1)):
            stringer_c(kit, a, b, side)
    # front girder + joists + wall ledger (world y)
    ceiling_beam(kit, (X0 + 0.08, -hz), (X0 + 0.08, hz), GT, 0.45, 0.2)
    for z in (-5.5, -4.3, -3.0, -1.8, -0.6, 0.6, 1.8, 3.0, 4.3, 5.5):
        xe = XN - 0.01 if abs(z) < ZN else XW
        ceiling_beam(kit, (X0 + 0.18, z), (xe, z), GT, 0.22, 0.1)
    for z in (4.75, 5.15):
        ceiling_beam(kit, (lx0 + 0.01, z), (X0 + 0.08, z), GT, 0.18, 0.08)
    for (za, zb) in ((-hz, -ZN), (ZN, hz)):
        kit.box((XW - 0.012, GT - 0.26, za), (XW, GT, zb), DS, r=0.003, support=0)
        kit.box((XW - 0.09, GT - 0.272, za), (XW, GT - 0.26, zb), DS, r=0.003, support=0)
        kit.bolt_row((XW - 0.012, GT - 0.13, za + 0.2), (XW - 0.012, GT - 0.13, zb - 0.2), int((zb - za) / 0.4), (-1, 0, 0), 'hex', BS)
    # columns + knee braces
    cy = GT - 0.45
    for z in (-5.45, -3.05, 3.05, 5.45):
        column(kit, X0 + 0.08, z, cy)
        for s in (-1, 1):
            if abs(z + s * 0.8) > hz - 0.1: continue
            kit.tube([(X0 + 0.08, cy - 0.75, z), (X0 + 0.08, cy - 0.02, z + s * 0.75)], 0.035, DS, n=8, max_len=0, cap0=True, cap1=True)
    column(kit, lx0 + 0.1, lz1 - 0.1, Y - 0.3)
    kit.tube([(lx0 + 0.1, Y - 1.2, lz1 - 0.1), (lx0 + 0.1, Y - 0.32, lz0 + 0.2)], 0.03, DS, n=8, max_len=0, cap0=True, cap1=True)
    # railings
    with kit.at(T(0, Y, 0)):
        handrail(kit, [(X0 + 0.03, -hz), (X0 + 0.03, lz0)], posts=[(X0 + 0.03, z) for z in (-5.6, -4.0, -2.4, -0.8, 0.8, 2.4, 4.0)])
        handrail(kit, [(lx0 + 0.03, lz0), (lx0 + 0.03, lz1 - 0.03), (X0 + 0.03, lz1 - 0.03), (X0 + 0.03, hz)],
                 posts=[(lx0 + 0.03, lz0 + 0.05), (lx0 + 0.03, lz1 - 0.05), (X0 + 0.01, lz1 - 0.05)])
        handrail(kit, [(XW, -ZN + 0.03), (XN - 0.02, -ZN + 0.03), (XN - 0.02, ZN - 0.03), (XW, ZN - 0.03)],
                 posts=[(XN - 0.02, -ZN + 0.05), (XN - 0.02, -0.98), (XN - 0.02, 0.98), (XN - 0.02, ZN - 0.05)])
    stair_flight(kit, sx0, sx1, sz0, sz1, 0.0, Y, n=sn)
    kit.box((sx0 - 0.1, 0.0, sz0 - 0.4), (sx1 + 0.1, 0.004, sz0 - 0.05), HZ, r=0.0, support=0, drop=('-y',))
    # under-deck: red beacon (engine light at (4.5, 3.2, -3)), conduits
    red_beacon_hanging(kit, 4.5, GT - 0.22, -3.0)
    for k, (xx, rr, mm) in enumerate(((4.9, 0.03, PS), (5.0, 0.022, BS), (5.08, 0.022, RED))):
        for (za, zb) in ((-hz, -ZN - 0.1), (ZN + 0.1, hz)):
            kit.tube([(xx, GT - 0.26, za), (xx, GT - 0.26, zb)], rr, mm, n=8, max_len=1.0)
    # edge density: girder web stiffeners + joist clip angles, hazard band in the edge channel, rating plates,
    # under-deck cable tray and bulkhead lamps (two lit amber, two dead)
    xg = X0 + 0.08
    for z in np.arange(-5.7, 5.75, 0.6):
        if min(abs(z - c) for c in (-5.45, -3.05, 3.05, 5.45)) < 0.2: continue
        kit.box((xg - 0.088, GT - 0.428, z - 0.006), (xg + 0.088, GT - 0.022, z + 0.006), DS, r=0.0, support=0)
    for z in (-5.5, -4.3, -3.0, -1.8, -0.6, 0.6, 1.8, 3.0, 4.3, 5.5):
        kit.box((xg + 0.009, GT - 0.2, z - 0.07), (xg + 0.07, GT - 0.03, z + 0.07), DS, r=0.003)
        for yy in (GT - 0.16, GT - 0.07):
            kit.hw('hex_s', (xg + 0.07, yy, z), (1, 0, 0), BS)
    for (za, zb) in ((-hz + 0.05, lz0 - 0.05), (lz1 + 0.05, hz - 0.05)):
        kit.box((X0 - 0.012, Y - 0.27, za), (X0 - 0.004, Y - 0.03, zb), HZ, r=0.002, support=0)
    for z in (-1.2, 1.2):
        kit.box((xg - 0.1, GT - 0.36, z - 0.26), (xg - 0.009, GT - 0.1, z + 0.26), DS, r=0.004)
        kit.box((xg - 0.104, GT - 0.33, z - 0.22), (xg - 0.1, GT - 0.13, z + 0.22), HZ, r=0.002)
        for (yy, zz) in ((GT - 0.33, z - 0.22), (GT - 0.33, z + 0.22), (GT - 0.13, z - 0.22), (GT - 0.13, z + 0.22)):
            kit.hw('screw', (xg - 0.104, yy, zz), (-1, 0, 0), BS)
    with kit.at(T(3.78, 0, 0) @ Ry(math.pi / 2)):
        cable_tray_x(kit, -5.6, 5.6, 0.0, 3.0, w=0.3, rng=random.Random(452), ceil=GT - 0.22)
    for (z, lens, ja, jb) in ((-4.9, EA, -5.45, -4.35), (-2.4, PL, -2.95, -1.85), (2.4, PL, 1.85, 2.95), (4.9, EA, 4.35, 5.45)):
        kit.box((4.62, GT - 0.03, ja), (4.78, GT, jb), DS, r=0.003)                                 # cross bar between joists
        caged_lamp(kit, (4.7, GT - 0.03, z), (0, -1, 0), lens)
    # on the deck: switchgear cabinet (+Z end) and a coolant manifold (-Z end)
    cab0, cab1 = 3.3, 5.5
    kit.box((XW - 0.62, Y, cab0), (XW - 0.08, Y + 2.1, cab1), DS, r=0.012, cell=0.6)
    for k in range(3):
        a = cab0 + 0.03 + k * (cab1 - cab0) / 3; b = a + (cab1 - cab0) / 3 - 0.04
        kit.box((XW - 0.645, Y + 0.12, a), (XW - 0.62, Y + 2.0, b), PS, r=0.006, cell=0.6)
        kit.box((XW - 0.66, Y + 1.0, b - 0.09), (XW - 0.645, Y + 1.3, b - 0.05), BS, r=0.004)
        kit.box((XW - 0.648, Y + 1.55, a + 0.12), (XW - 0.645, Y + 1.85, b - 0.12), HZ, r=0.002)
        for g in range(6):
            kit.box((XW - 0.655, Y + 0.25 + g * 0.06, a + 0.12), (XW - 0.645, Y + 0.28 + g * 0.06, b - 0.12), DS, r=0.002, support=0)
    for zz in (3.5, 3.85, 4.2, 5.25):
        kit.tube([(XW - 0.3, Y + 2.1, zz), (XW - 0.3, 7.0, zz)], 0.03, BS, n=8, max_len=1.0)
        kit.box((XW - 0.3 - 0.045, 6.0, zz - 0.02), (XW - 0.3 + 0.045, 6.04, zz + 0.02), DS, r=0.003)
    for (zz, m) in ((-5.3, RS), (-4.85, PS)):
        kit.tube([(XW - 0.25, Y, zz), (XW - 0.25, 7.0, zz)], 0.07 if m == RS else 0.05, m, n=14, max_len=1.0)
        flange(kit, (XW - 0.25, Y + 0.05, zz), (0, 1, 0), 0.07 if m == RS else 0.05, DS, 8)
        valve(kit, (XW - 0.25, Y + 1.2, zz), (0, 1, 0), 0.07 if m == RS else 0.05)
        wheel(kit, (XW - 0.42, Y + 1.2, zz), (-1, 0, 0), 0.16)
        flange(kit, (XW - 0.25, Y + 2.6, zz), (0, 1, 0), 0.07 if m == RS else 0.05, PS, 8)
    # collision
    for (a, b, c, d) in regions:
        kit.col_box((a, Y - 0.3, c), (b, Y, d))
    kit.col_box((X0 - 0.02, GT - 0.45, -hz), (X0 + 0.18, Y - 0.3, hz))
    for z in (-5.45, -3.05, 3.05, 5.45):
        kit.col_box((X0 - 0.02, 0.0, z - 0.1), (X0 + 0.18, cy, z + 0.1))
    kit.col_box((lx0, 0.0, lz1 - 0.2), (lx0 + 0.2, Y - 0.3, lz1))
    for (a, b) in (((X0, -hz), (X0 + 0.06, lz0)), ((lx0, lz0), (lx0 + 0.06, lz1)), ((lx0, lz1 - 0.06), (X0 + 0.06, lz1)),
                   ((X0, lz1), (X0 + 0.06, hz)), ((XN - 0.05, -ZN), (XN + 0.01, ZN)), ((XN - 0.05, -ZN), (XW, -ZN + 0.06)), ((XN - 0.05, ZN - 0.06), (XW, ZN))):
        kit.col_box((a[0], Y, a[1]), (b[0], Y + 1.1, b[1]))
    kit.col_box((XW - 0.66, Y, cab0), (XW, Y + 2.1, cab1))
    stair_collision(kit, sx0, sx1, sz0, sz1, 0.0, Y, sn)


def stringer_c(kit, a, b, side, y0=-0.3, y1=0.0):
    """Edge channel (web on the plan line, flanges toward `side`: +1 = left of travel)."""
    P = P3([a, b])
    prof = [(0.0, y0), (0.075, y0), (0.075, y0 + 0.012), (0.01, y0 + 0.012), (0.01, y1 - 0.012), (0.075, y1 - 0.012), (0.075, y1), (0.0, y1)]
    if side < 0: prof = [(-x, y) for (x, y) in prof]
    kit.sweep(poly_profile(ccw(prof), 0.003), subdivide_path(P, 0.6), DS, ref=(0, 1, 0), uv_mode='box', cap0=True, cap1=True)


def junction_room(name='junction_room', seed=451):
    """12 x 12 x 7 m hub. Doorways (3.04 x 3.02) centred in the -Z / +Z walls and the +X wall (door frames at +Z, +X;
    open portal with a heavy surround at -Z). 7.8 x 2.8 m observation window in the -X wall (sill 1.1 m) looking into
    the hall through hall_wall_10m_window. Mezzanine at 3.5 m along the +X wall (x 3.4..5.85), stair rising toward +Z
    at x 2.1..3.3. The -X wall structure stays within x in [-5.92, -5.85] (the hall wall's back face is at x = -5.9)."""
    kit = Kit(name, seed)
    R = Room(kit, 12.0, 12.0, 7.0)
    R.skin['-x'] = (0.04, 0.07)
    for n in ('-z', '+z'): R.add_opening(n, 0.0, DOOR_W, 0.0, DOOR_H)
    R.add_opening('+x', 0.0, DOOR_W, 0.0, DOOR_H)
    wz0, wz1, wy0, wy1 = J_WIN
    R.add_opening('-x', (wz0 + wz1) / 2, wz1 - wz0, wy0, wy1)
    room_shell(kit, R)
    upper_band(kit, R)
    hx, hz, H = R.hx, R.hz, R.H
    for sx in (-1, 1):                                   # slim corner columns (gas-cylinder rack sits at the -X/+Z corner)
        for sz in (-1, 1):
            x, z = sx * hx, sz * hz
            kit.box((x - sx * 0.16, 0.0, z - sz * 0.16), (x, 0.45, z), HZ, r=0.012)
            kit.box((x - sx * 0.16, 0.45, z - sz * 0.16), (x, H - 0.3, z), PS, r=0.012, cell=0.8)
    # -Z wall: open portal (corr_rib at the joint) with a heavy surround
    with kit.at(R.M('-z')):
        L = R.L('-z'); uc = L / 2
        u0, u1 = uc - DOOR_W / 2, uc + DOOR_W / 2
        portal_surround(kit, u0, u1, DOOR_H)
        for (a, b, st) in ((0.13, 1.76, 0), (2.04, u0 - 0.8, 1), (u1 + 0.8, 8.91, 0), (9.19, 11.57, 1)):
            tall_bay(kit, a, b, st)
        frame_zone(kit, u0 - 0.78, u1 + 0.78, DOOR_H + 1.1, edge_strips=False)
        for u in (1.9, 9.05): pilaster(kit, u, 0.0, H - 0.34, sp=0.4)
        junction_box(kit, 0.0, 1.55, 2.8, w=0.5, h=0.7, dep=0.16)
    # +Z wall: door frame zone (frame covers |x| < 2.8, y < 3.64)
    with kit.at(R.M('+z')):
        L = R.L('+z'); uc = L / 2
        for (a, b, st) in ((0.13, 2.66, 1), (8.8, 9.66, 0), (9.94, 11.57, 1)):
            tall_bay(kit, a, b, st)
        frame_zone(kit, uc - 2.8, uc + 2.8)
        for u in (2.8, 9.8): pilaster(kit, u, 0.0, H - 0.34, sp=0.4)
        for u in (uc - 3.0, uc + 3.0):
            kit.box((-0.03, 1.4, u - 0.08), (-0.02, 1.9, u + 0.08), HZ, r=0.002)
        kit.box((-0.09, 1.25, 9.0), (0.0, 1.65, 9.3), PS, r=0.01)                      # intercom
        kit.box((-0.095, 1.45, 9.05), (-0.09, 1.6, 9.25), DS, r=0.004)
    # +X wall: door frame zone, bays behind the mezzanine (lockers / medkit props stand here)
    with kit.at(R.M('+x')):
        L = R.L('+x'); uc = L / 2
        for (a, b, st) in ((0.13, 1.55, 0), (1.59, 2.9, 1), (8.8, 10.15, 1), (10.19, 11.57, 0)):
            tall_bay(kit, a, b, st)
        for u in (1.57, 10.17):
            kit.box((-0.04, 0.33, u - 0.03), (0.0, H - 0.34, u + 0.03), DS, r=0.004, cell=0.8)
        frame_zone(kit, uc - 2.8, uc + 2.8)
        for u in (uc - 3.0, uc + 3.0):
            kit.box((-0.03, 1.4, u - 0.08), (-0.02, 1.9, u + 0.08), HZ, r=0.002)
    # -X wall: observation window, lower wall with console cable entries, pilasters flanking the frame
    with kit.at(R.M('-x')):
        L = R.L('-x')
        wu0, wu1 = R.u_of('-x', wz1), R.u_of('-x', wz0)
        mull = sorted(R.u_of('-x', z) for z in J_WIN_MULL)
        room_window(kit, wu0, wu1, wy0, wy1, mullions=mull)
        cu = (R.u_of('-x', 2.8), R.u_of('-x', -2.8))
        under_window(kit, wu0 - 0.22, wu1 + 0.22, wy0 - 0.226, mullions=mull, cable_us=cu,
                     vents=((cu[0] + 0.3, mull[0] - 0.3), (mull[0] + 0.45, mull[1] - 0.45), (mull[1] + 0.3, cu[1] - 0.3)))
        for (a, b, st) in ((0.13, 1.41, 0), (10.29, 11.57, 1)):
            tall_bay(kit, a, b, st)
        for (a, b) in ((1.69, mull[0]), (mull[0], mull[1]), (mull[1], 10.01)):
            upper_bay(kit, a + 0.004, b - 0.004)
        for u in mull:
            kit.box((-0.1, 4.72, u - 0.08), (0.0, H - 0.34, u + 0.08), DS, r=0.008, cell=0.8)
        for u in (1.55, 10.15): pilaster(kit, u, 0.0, H - 0.34, sp=0.4)
        for u in (R.u_of('-x', 3.0), R.u_of('-x', -3.0)):
            kit.box((-0.3, 6.12, u - 0.18), (0.0, 6.5, u + 0.18), DS, r=0.01)
    with kit.at(R.M('+x')):
        for u in (R.u_of('+x', -3.0), R.u_of('+x', 3.0)):
            kit.box((-0.3, 6.12, u - 0.18), (0.0, 6.5, u + 0.18), DS, r=0.01)
    junction_mezzanine(kit, R)
    # ceiling: primary girders on the column lines, secondaries, centre lamp (engine spot at (0,6.6,0)), services
    for z in (-3.0, 3.0):
        ceiling_beam(kit, (-hx, z), (hx, z), H, 0.5, 0.3)
    for x in (-4.4, -2.0, 2.0, 4.4):
        ceiling_beam(kit, (x, -hz), (x, hz), H, 0.28, 0.16)
    ceiling_lamp(kit, 0.0, 0.0, 6.61)
    rect_duct(kit, -3.2, -hz, hz, 5.98, 6.44, 0.7, grille_z=(-1.5, 1.5))
    cable_tray_x(kit, -hx, hx, -1.5, 6.55, rng=kit.rng)
    pipe_run_x(kit, -hx, hx, 4.62, 6.58, 0.075, RS, supports=(-4.9, -1.0, 1.2, 3.9))
    pipe_run_x(kit, -hx, hx, 4.9, 6.6, 0.05, RED, supports=(-4.9, -1.0, 1.2, 3.9))
    for (x, z) in ((-1.2, 4.0), (1.2, -4.0)):
        round_vent(kit, (x, H - 0.002, z), (0, -1, 0), 0.36)
    # floor: doorway hazard bands, stair foot, centre service hatch, drain, tie rings
    for (a, b) in (((-1.45, -hz + 0.12), (1.45, -hz + 0.45)), ((-1.45, hz - 0.68), (1.45, hz - 0.35)), ((hx - 0.68, -1.45), (hx - 0.35, 1.45))):
        kit.box((a[0], 0.0, a[1]), (b[0], 0.004, b[1]), HZ, r=0.0, support=0, drop=('-y',))
    kit.box((-1.0, 0.0, -1.0), (1.0, 0.012, 1.0), DP, r=0.004, support=0, cell=0.5, drop=('-y',))
    for (a, b) in (((-1.06, -1.06), (1.06, -1.0)), ((-1.06, 1.0), (1.06, 1.06)), ((-1.06, -1.0), (-1.0, 1.0)), ((1.0, -1.0), (1.06, 1.0))):
        kit.box((a[0], 0.0, a[1]), (b[0], 0.014, b[1]), HZ, r=0.002, support=0, drop=('-y',))
    for (x, z) in ((-0.85, -0.85), (0.85, 0.85), (-0.85, 0.85), (0.85, -0.85)):
        kit.hw('hex', (x, 0.012, z), (0, 1, 0), BS)
    for (x, z) in ((-0.6, 0.0), (0.6, 0.0)):
        tie_ring(kit, (x, 0.012, z))
    floor_drain(kit, (-1.9, 3.0), R=0.35)
    for (x, z) in ((-3.0, -4.5), (-3.0, 4.5), (1.0, -4.5)):
        tie_ring(kit, (x, 0.0, z))
    # collision: shell, window glass, sill shelf
    room_collision(kit, R)
    kit.col_box((-hx, wy0, wz0), (-hx + 0.1, wy1, wz1))
    kit.col_box((-hx, wy0 - 0.09, wz0), (-hx + 0.5, wy0 - 0.03, wz1))
    return kit


# ============================================================================================ tram platform
# Origin at the floor centre, Y up. 16 m along local Z, 8 m deck along local X (x -4..4). Corridor E joins the
# doorway (3.04 x 3.02, centred) in the -Z end wall (panel plane z = -8). Track trench on local -X, open toward the
# tram car; back wall on +X (panel plane x = 4), +Z end wall closed. Level: (30, 0, 41), yaw +90.
TP_H = 6.0                          # ceiling (graybox slab 6.0 .. 6.3)
TP_EDGE = -4.0                      # platform edge
TP_FAR = -8.0                       # far trench wall (panel plane)
TP_TF = -1.62                       # trench floor top
TP_RAIL = -1.3                      # rail top = tram_car origin height (car floor +1.3 -> flush with the deck)
TP_TRACK = -5.7                     # track centreline (car body 0.07 m off the platform edge)
TP_GAUGE = 0.72                     # rail centre offset (car wheels at +-0.7 .. 0.78)
TP_PX0, TP_PX1, TP_PY1 = -7.7, -4.0, 4.3    # tunnel portal opening in both end walls (x0, x1, soffit)
TP_STUB = 4.0                       # dark tunnel stub beyond each end wall (capped)
TP_ROOM = T(-2.0, 0, 0)             # Room frame: panel planes x = -8 / +4, z = -8 / +8


def _zr(s, a, b):
    """Sorted z interval at the s (+-1) end: depths a..b measured from z = s*8 into the room (toward -s)."""
    return tuple(sorted((s * (8.0 - a), s * (8.0 - b))))


def tp_track(kit, z0, z1):
    """Slab track: sleepers with base plates and clips, two running rails, conductor rail on insulators (far side)."""
    ys = TP_TF
    n = int((z1 - z0) / 0.65)
    rails = (TP_TRACK - TP_GAUGE, TP_TRACK + TP_GAUGE)
    for k in range(n + 1):
        z = z0 + 0.3 + k * (z1 - z0 - 0.6) / n
        kit.box((TP_TRACK - 1.2, ys, z - 0.12), (TP_TRACK + 1.2, ys + 0.12, z + 0.12), DS, r=0.012, cell=1.0, drop=('-y',))
        for xr in rails:
            kit.box((xr - 0.12, ys + 0.12, z - 0.09), (xr + 0.12, ys + 0.135, z + 0.09), DS, r=0.003)
            for sx in (-1, 1):
                kit.hw('hex_s', (xr + sx * 0.095, ys + 0.135, z), (0, 1, 0), BS)
    yb = ys + 0.135
    for xr in rails:
        kit.box((xr - 0.07, yb, z0), (xr + 0.07, yb + 0.025, z1), DS, r=0.004, support=0, cell=2.0)
        kit.box((xr - 0.011, yb + 0.025, z0), (xr + 0.011, TP_RAIL - 0.05, z1), DS, r=0.0, support=0, cell=2.0)
        kit.box((xr - 0.036, TP_RAIL - 0.05, z0), (xr + 0.036, TP_RAIL, z1), BS, r=0.008, support=0, cell=2.0)
    xc = -7.3                                                                 # conductor rail + cover board
    for z in np.arange(z0 + 0.8, z1 - 0.3, 2.4):
        kit.lathe([(0.0, 0.0), (0.07, 0.0), (0.07, 0.02), (0.045, 0.04), (0.05, 0.08), (0.04, 0.12), (0.05, 0.16), (0.04, 0.2), (0.05, 0.24),
                   (0.035, 0.27), (0.0, 0.27)], PL, 10, M=T(xc, ys, z))
        kit.box((xc - 0.125, ys, z - 0.03), (xc - 0.1, -1.13, z + 0.03), DS, r=0.003)
    kit.box((xc - 0.04, -1.35, z0), (xc + 0.04, -1.27, z1), BS, r=0.006, support=0, cell=2.0)
    kit.box((xc - 0.13, -1.13, z0), (xc + 0.13, -1.11, z1), PS, r=0.004, support=0, cell=2.0)


def tp_tunnel_stub(kit, s):
    """Dark tunnel section beyond the s end wall: lining, ribs, a dim marker lamp, end cap (view block)."""
    za, zb = sorted((s * 8.13, s * (8.13 + TP_STUB)))
    x0, x1, yt = TP_PX0, TP_PX1, TP_PY1
    kit.box((x1, TP_TF, za), (x1 + 0.13, yt + 0.13, zb), DS, r=0.0, support=0, cell=2.0)
    kit.box((x0 - 0.13, TP_TF, za), (x0, yt + 0.13, zb), DS, r=0.0, support=0, cell=2.0)
    kit.box((x0 - 0.13, yt, za), (x1 + 0.13, yt + 0.13, zb), DS, r=0.0, support=0, cell=2.0)
    for k in range(3):
        z = s * (8.13 + 0.8 + 1.2 * k)
        kit.box((x0, TP_TF, z - 0.1), (x0 + 0.12, yt, z + 0.1), DS, r=0.01)
        kit.box((x1 - 0.12, TP_TF, z - 0.1), (x1, yt, z + 0.1), DS, r=0.01)
        kit.box((x0, yt - 0.12, z - 0.1), (x1, yt, z + 0.1), DS, r=0.01)
    lamp_socket(kit, (x1, 2.2, s * (8.13 + 1.4)), (-1, 0, 0), r=0.06, depth=0.05, lens=ER)
    kit.box((x0 - 0.13, TP_TF - 0.3, za), (-7.62, TP_TF, zb), DS, r=0.0, support=0, cell=2.0)             # floor strip under the far lining
    for k, (yy, r) in enumerate(((0.55, 0.022), (0.62, 0.018), (0.69, 0.026))):
        kit.tube([(x0 + 0.05 + r, yy, za), (x0 + 0.05 + r, yy - 0.04, (za + zb) / 2), (x0 + 0.05 + r, yy, zb)], r, (RB, RED, RB)[k], n=6, max_len=0)
    zc0, zc1 = sorted((s * (8.13 + TP_STUB - 0.13), s * (8.13 + TP_STUB)))
    kit.box((x0 - 0.13, TP_TF, zc0), (x1 + 0.13, yt + 0.13, zc1), DS, r=0.0, support=0, cell=2.0)


def tp_portal(kit, s):
    """Tunnel portal frame on the platform side of the s end wall: far jamb (to the trench floor), near jamb on the
    deck, deep header to the cornice, hazard chevrons, two-aspect signal (stop lit) over the track."""
    za, zb = _zr(s, 0.0, 0.3)
    zf = s * (8.0 - 0.3)                                      # front face plane
    fz = lambda d: tuple(sorted((zf, zf - s * d)))            # thin layer in front of the frame face
    x0, x1, yt = TP_PX0, TP_PX1, TP_PY1
    kit.box((TP_FAR, TP_TF - 0.16, za), (x0, yt, zb), PS, r=0.012, cell=0.8)
    kit.box((x1, 0.0, za), (x1 + 0.55, yt, zb), PS, r=0.012, cell=0.8)
    kit.box((TP_FAR, yt, za), (x1 + 0.55, TP_H - 0.34, zb), PS, r=0.012, cell=0.8)
    a, b = fz(0.012)
    kit.box((x1 + 0.04, 0.0, a), (x1 + 0.51, 1.4, b), HZ, r=0.004)
    kit.box((TP_FAR + 0.04, TP_TF + 0.1, a), (x0 - 0.04, 1.4, b), HZ, r=0.004)
    kit.box((TP_FAR + 0.1, yt + 0.12, a), (x1 + 0.45, yt + 0.32, b), HZ, r=0.004)
    kit.box((x1 - 0.012, 0.0, za + 0.03), (x1, 1.4, zb - 0.03), HZ, r=0.003)                      # tunnel-side face of the near jamb
    for (xa, xb_) in ((x1 + 0.08, x1 + 0.47), (TP_FAR + 0.06, x0 - 0.06)):
        for xx in (xa, xb_):
            kit.bolt_row((xx, 1.6, zf), (xx, yt - 0.2, zf), 7, (0, 0, -s), 'hex_s', DS)
    kit.bolt_row((TP_FAR + 0.15, TP_H - 0.5, zf), (x1 + 0.4, TP_H - 0.5, zf), 12, (0, 0, -s), 'hex', DS)
    # closure of the platform recess below the deck at the end wall
    kit.box((x1, TP_TF, min(s * 8.0, s * 8.13)), (-3.55, 0.0, max(s * 8.0, s * 8.13)), DS, r=0.0, support=0, cell=1.0)
    # signal head hanging from the header over the track (above the car roof, y 3.84)
    xs = TP_TRACK - 0.55
    sa, sb = _zr(s, 0.32, 0.6)
    kit.box((xs - 0.17, 3.92, sa), (xs + 0.17, yt - 0.02, sb), DS, r=0.02)
    kit.box((xs - 0.03, yt - 0.02, (sa + sb) / 2 - 0.03), (xs + 0.03, yt, (sa + sb) / 2 + 0.03), DS, r=0.0, support=0)
    for k, (yy, lens) in enumerate(((4.16, ER), (4.0, PL))):
        p = (xs, yy, s * (8.0 - 0.6))
        lamp_socket(kit, p, (0, 0, -s), r=0.055, depth=0.03, lens=lens)
        kit.obox((0.16, 0.012, 0.07), DS, T(xs, yy + 0.075, s * (8.0 - 0.635)), r=0.0, support=0, cell=0)
    kit.col_box((x1, 0.0, za), (x1 + 0.55, yt, zb))


def tp_edge(kit):
    """Platform edge: steel edge beam with painted nosing + rubber gap strip, ribbed tactile band, yellow line, flush
    amber edge lights; refuge recess below (back face x = -3.6) with stiffeners, cable run and a drain pipe."""
    z0, z1 = -8.0, 8.0
    kit.box((TP_EDGE, -0.35, z0), (-3.6, -0.012, z1), DS, r=0.008, support=0, cell=2.0)
    kit.box((TP_EDGE, -0.012, z0), (-3.86, 0.0, z1), HZ, r=0.0, support=0, cell=2.0)
    kit.box((TP_EDGE - 0.03, -0.3, z0), (TP_EDGE, -0.07, z1), RB, r=0.008, support=0, cell=2.0)
    kit.box((-3.86, -0.02, z0), (-3.3, -0.006, z1), DS, r=0.0, support=0, cell=2.0)
    for x in np.linspace(-3.8, -3.36, 6):
        kit.box((x - 0.018, -0.006, z0), (x + 0.018, 0.0, z1), DS, r=0.003, support=0, cell=2.0)
    kit.box((-3.3, -0.02, z0), (-3.2, 0.0, z1), HZ, r=0.0, support=0, cell=2.0)
    for z in np.arange(-7.2, 7.3, 1.6):
        kit.box((-3.95, 0.0, z - 0.09), (-3.9, 0.004, z + 0.09), EA, r=0.0, support=0, cell=0)
    for z in np.arange(-7.2, 7.3, 0.8):
        kit.hw('screw', (-3.92, 0.0, z + 0.4), (0, 1, 0), BS)
    kit.bolt_row((TP_EDGE, -0.33, z0 + 0.3), (TP_EDGE, -0.33, z1 - 0.3), 21, (-1, 0, 0), 'hex_s', DS)
    # recess
    kit.box((-3.6, TP_TF, z0), (-3.55, -0.35, z1), DS, r=0.0, support=0, cell=2.0)
    for z in np.arange(-7.5, 7.6, 1.0):
        kit.box((-3.66, TP_TF, z - 0.04), (-3.6, -0.35, z + 0.04), DS, r=0.004)
    for k, (yy, r, m) in enumerate(((-0.62, 0.02, RB), (-0.67, 0.016, RED), (-0.72, 0.024, RB))):
        kit.tube([(-3.7, yy, z0), (-3.7, yy - 0.03, -4.0), (-3.7, yy, 0.0), (-3.7, yy - 0.03, 4.0), (-3.7, yy, z1)], r, m, n=6, max_len=0)
    for z in np.arange(-7.0, 7.1, 2.0):
        kit.box((-3.78, -0.76, z - 0.015), (-3.6, -0.74, z + 0.015), DS, r=0.0, support=0)
    kit.tube([(-3.72, -1.25, z0), (-3.72, -1.25, z1)], 0.06, RS, n=12, max_len=2.0)


def tp_far_wall(kit, R):
    """Far trench wall (Room wall '-x', canonical coords): lining from the trench floor, I-section ribs every 2 m, cable
    brackets in the trench, services along the top (clear of the ceiling girders), dead bulkhead lamps, name board."""
    L = R.L('-x'); H = R.H
    kit.box((SKIN0, TP_TF, 0.0), (SKIN1, 0.0, L), DS, r=0.0, support=0, cell=2.0)
    ribs = [1.0 + 2.0 * k for k in range(8)]
    cuts = [0.0] + ribs + [L]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        ua, ub = a + (0.15 if a > 0 else 0.0) + 0.004, b - (0.15 if b < L else 0.0) - 0.004
        for (y0, y1, m) in ((TP_TF, 0.4, DS), (0.4, 2.364, PS), (2.676, 4.15, PS), (4.15, H - 0.34, PS)):
            panel(kit, 0.0, y0 + 0.004, y1 - 0.004, ua, ub, m, bolts=('rivet_s', 0.5, 0.03), cell=0.6)
    for u in ribs:
        kit.box((-0.26, TP_TF, u - 0.15), (-0.23, H - 0.34, u + 0.15), DS, r=0.006, cell=2.0)
        kit.box((-0.23, TP_TF, u - 0.012), (0.0, H - 0.34, u + 0.012), DS, r=0.0, support=0, cell=2.0)
        kit.box((-0.272, TP_TF, u - 0.155), (-0.26, TP_TF + 0.6, u + 0.155), HZ, r=0.004)
        for o in (-0.1, 0.1):
            kit.bolt_row((-0.26, TP_TF + 0.8, u + o), (-0.26, H - 0.5, u + o), 14, (-1, 0, 0), 'rivet_s', DS)
        kit.box((-0.6, -0.72, u - 0.025), (-0.26, -0.68, u + 0.025), DS, r=0.004)                     # cable bracket
        kit.box((-0.5, 4.88, u - 0.03), (-0.26, 4.91, u + 0.03), DS, r=0.004)                          # pipe bracket
    for k, (dd, r, m) in enumerate(((-0.34, 0.022, RB), (-0.41, 0.018, RED), (-0.48, 0.026, RB), (-0.55, 0.016, BS))):
        y = -0.68 + r
        P = [(dd, y, 0.0)]
        for i, u in enumerate(ribs):
            P.append((dd, y, u))
            if i < len(ribs) - 1: P.append((dd, y - 0.07, u + 1.0))
        P.append((dd, y, L))
        kit.tube(catmull(P, 3), r, m, n=6, max_len=0)
    kit.tube([(-0.38, 5.05, 0.0), (-0.38, 5.05, L)], 0.14, RS, n=16, max_len=2.0)
    kit.tube([(-0.36, 5.3, 0.0), (-0.36, 5.3, L)], 0.07, PS, n=10, max_len=2.0)
    for u in np.arange(2.0, L - 1.0, 4.0):
        flange(kit, (-0.38, 5.05, u), (0, 0, 1), 0.14, PS, 8)
    for u in (2.0, 6.0, 10.0, 14.0):                                                                   # dead bulkhead lamps
        kit.box((-0.12, 3.82, u - 0.22), (0.0, 4.1, u + 0.22), DS, r=0.02)
        kit.box((-0.15, 3.86, u - 0.18), (-0.12, 4.06, u + 0.18), PL, r=0.01)
        for k in range(3):
            kit.box((-0.17, 3.85, u - 0.15 + k * 0.15 - 0.006), (-0.12, 4.07, u - 0.15 + k * 0.15 + 0.006), BS, r=0.0, support=0)
    uc = L / 2                                                                                         # station name board
    kit.box((-0.36, 4.0, uc - 1.35), (-0.27, 4.72, uc + 1.35), DS, r=0.012)
    kit.box((-0.38, 4.06, uc - 1.29), (-0.36, 4.66, uc + 1.29), PS, r=0.006)
    for k in range(5):
        kit.box((-0.384, 4.2, uc - 1.0 + k * 0.5 - 0.15), (-0.38, 4.52, uc - 1.0 + k * 0.5 + 0.15), HZ if k == 2 else DS, r=0.003)
    kit.box((-0.39, 4.08, uc - 1.27), (-0.38, 4.13, uc + 1.27), HZ, r=0.002)


def tram_sign(kit, x, z, y0=3.65, y1=4.3, L=2.2):
    """Double-sided hanging destination board (screens face +-x), rods to the ceiling."""
    kit.box((x - 0.15, y0, z - L / 2), (x + 0.15, y1, z + L / 2), DS, r=0.02, cell=0.6)
    for s in (-1, 1):
        kit.box((x + s * 0.15 - (0.012 if s > 0 else 0.0), y0 + 0.05, z - L / 2 + 0.05), (x + s * 0.15 + (0.0 if s > 0 else 0.012), y1 - 0.05, z + L / 2 - 0.05),
                PS, r=0.004)
        with kit.at(T(x + s * 0.163, (y0 + y1) / 2, z) @ Ry(s * math.pi / 2)):
            screen_quad(kit, (0.0, 0.0, 0.0), L - 0.24, y1 - y0 - 0.22)
    for zz in (z - L / 2 + 0.2, z + L / 2 - 0.2):
        kit.tube([(x, y1, zz), (x, TP_H, zz)], 0.012, BS, n=6, max_len=0)
        kit.box((x - 0.06, TP_H - 0.02, zz - 0.06), (x + 0.06, TP_H, zz + 0.06), DS, r=0.003)
        kit.box((x - 0.05, y1, zz - 0.04), (x + 0.05, y1 + 0.05, zz + 0.04), DS, r=0.004)


def caged_lamp(kit, p, normal, lens=EA):
    """Wall bulkhead lamp: base plate, socket with lens dome, wire guard."""
    M = basis_y_to(normal, p)
    kit.lathe([(0.0, 0.0), (0.14, 0.0), (0.14, 0.03), (0.0, 0.03)], DS, 16, M=M)
    lamp_socket(kit, M[:3, 3] + M[:3, :3] @ np.array([0, 0.03, 0.0]), normal, r=0.09, depth=0.07, lens=lens)
    for k in range(4):
        a = TAU * k / 4 + math.pi / 4
        pts = [(0.11 * math.cos(a), 0.03, 0.11 * math.sin(a)), (0.11 * math.cos(a), 0.15, 0.11 * math.sin(a)), (0.0, 0.2, 0.0)]
        kit.tube([M[:3, :3] @ np.array(q) + M[:3, 3] for q in pts], 0.005, DS, n=5, max_len=0)


def tram_platform(name='tram_platform', seed=471):
    """Tram platform (see constants above). Clear 2 m band along the centreline from the doorway to mid-platform."""
    kit = Kit(name, seed)
    H = TP_H
    wr = random.Random(seed + 3)                                  # upper-panel variation (wall_bay density pass)
    R = Room(kit, 12.3, 16.3, H)
    pc, pw = (TP_PX0 + TP_PX1) / 2 + 2.0, TP_PX1 - TP_PX0          # room-frame coords (platform x + 2)
    R.add_opening('-z', 2.0, DOOR_W, 0.0, DOOR_H)
    for n in ('-z', '+z'):
        R.add_opening(n, pc, pw, 0.0, TP_PY1)
    with kit.at(TP_ROOM):
        room_shell(kit, R, floor=None, kick=False, slab=False)
        # back wall (+X, u = z + 8): bays + pilasters, benches, route map, amber lamp (engine light at (3, 3, 6))
        with kit.at(R.M('+x')):
            pil = (2.0, 4.0, 6.0, 10.0, 12.0, 14.0)
            cuts = [0.0] + list(pil) + [16.0]
            for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                wall_bay(kit, a + (0.13 if a == 0 else 0.12), b - (0.13 if b == 16.0 else 0.12), H, (1, 0)[i % 2], rng=wr)
            for u in pil: pilaster(kit, u, 0.0, H - 0.34, sp=0.4)
            kit.box((-0.06, 0.0, 0.0), (0.03, 0.32, 16.0), DS, r=0.006, cell=1.0)
            bench(kit, 2.17, 3.83, harness=False); bench(kit, 10.17, 11.83, harness=False)
            kit.box((-0.06, 0.92, 6.45), (0.0, 2.28, 9.55), DS, r=0.014)
            kit.box((-0.075, 2.16, 6.5), (-0.06, 2.24, 9.5), HZ, r=0.003)
            with kit.at(T(-0.061, 1.55, 8.0) @ Ry(-math.pi / 2)):
                screen_quad(kit, (0.0, 0.0, 0.0), 2.9, 1.08)
            for u in (7.0, 9.0):                                   # feed conduits from the service zone into the screen
                kit.box((-0.11, 2.28, u - 0.07), (-0.06, 2.35, u + 0.07), DS, r=0.008)
                kit.tube([(0.01, 4.62, u), (-0.08, 4.62, u), (-0.08, 2.35, u)], 0.018, BS, n=8, fillet=0.06, max_len=1.0)
                for yy in (3.0, 3.75, 4.35):
                    kit.box((-0.104, yy - 0.015, u - 0.026), (0.0, yy + 0.015, u + 0.026), DS, r=0.003)
            caged_lamp(kit, (-0.16, 3.0, 14.0), (-1, 0, 0), EA)
            for (yy, r, dd, m) in ((4.9, 0.11, -0.32, RS), (5.2, 0.06, -0.24, PS)):
                kit.tube([(dd, yy, 0.0), (dd, yy, 16.0)], r, m, n=14 if r > 0.08 else 10, max_len=2.0)
            for u in pil:
                kit.box((-0.46, 4.9 - 0.11 - 0.035, u - 0.03), (-0.16, 4.9 - 0.11 - 0.005, u + 0.03), DS, r=0.003)
                kit.tube([(-0.32, 4.9 - 0.115, u - 0.13), (-0.32, 4.9 + 0.13, u), (-0.32, 4.9 - 0.115, u + 0.13)], 0.008, BS, n=5, max_len=0)
            for u in (3.0, 7.0, 11.0, 15.0):
                flange(kit, (-0.32, 4.9, u), (0, 0, 1), 0.11, PS, 8)
        # -Z end wall (u = x + 8): tunnel portal (u < 4.55), bay, doorway surround (envelops the corr_rib), cabinet bay
        with kit.at(R.M('-z')):
            wall_bay(kit, 4.56, 5.69, H, 1, rng=wr)
            u0, u1 = 8.0 - DOOR_W / 2, 8.0 + DOOR_W / 2
            portal_surround(kit, u0, u1, DOOR_H, dep=0.24)
            panel(kit, 0.0, DOOR_H + 1.09, H - 0.34, u0 - 0.78, u1 + 0.78, PS, bolts=('hex_s', 0.4, 0.03), cell=0.5)
            wall_bay(kit, 10.31, 11.87, H, 0, rng=wr)
            kit.box((-0.06, 0.0, 4.55), (0.03, 0.32, 5.7), DS, r=0.006); kit.box((-0.06, 0.0, 10.3), (0.03, 0.32, 12.0), DS, r=0.006)
            kit.box((-0.24, 0.85, 10.55), (0.0, 2.05, 11.65), RED, r=0.016)                         # emergency cabinet
            kit.box((-0.25, 1.15, 10.65), (-0.24, 1.85, 11.55), GL, r=0.0, support=0)
            kit.box((-0.254, 0.95, 10.65), (-0.24, 1.08, 11.55), HZ, r=0.003)
            kit.box((-0.27, 1.4, 11.45), (-0.24, 1.6, 11.5), BS, r=0.004)
        # +Z end wall (u = 4 - x): bays, switchgear cabinet, help point
        with kit.at(R.M('+z')):
            cuts = [0.0, 2.0, 4.0, 6.0, 7.45]
            for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                wall_bay(kit, a + (0.13 if a == 0 else 0.12), b - 0.01 if b == 7.45 else b - 0.12, H, (0, 1)[i % 2], rng=wr)
            for u in (2.0, 4.0, 6.0): pilaster(kit, u, 0.0, H - 0.34, sp=0.4)
            kit.box((-0.06, 0.0, 0.0), (0.03, 0.32, 7.45), DS, r=0.006, cell=1.0)
            kit.box((-0.58, 0.0, 2.2), (0.0, 2.25, 3.8), DS, r=0.016, cell=0.6)                       # switchgear cabinet
            for (a, b) in ((2.24, 2.99), (3.01, 3.76)):
                kit.box((-0.6, 0.1, a), (-0.58, 2.15, b), PS, r=0.006)
                kit.box((-0.605, 1.6, a + 0.12), (-0.6, 1.9, b - 0.12), HZ, r=0.002)
                for g in range(7):
                    kit.box((-0.608, 0.3 + g * 0.06, a + 0.12), (-0.6, 0.33 + g * 0.06, b - 0.12), DS, r=0.002, support=0)
                kit.box((-0.63, 1.0, b - 0.1), (-0.6, 1.3, b - 0.06), BS, r=0.004)
            for k in range(4):
                kit.tube([(-0.3, 2.25, 2.4 + k * 0.33), (-0.3, H, 2.4 + k * 0.33)], 0.028, BS, n=8, max_len=1.0)
            kit.box((-0.22, 1.2, 5.9), (-0.16, 1.7, 6.1), DS, r=0.01)                                   # help point
            kit.box((-0.26, 1.3, 5.92), (-0.22, 1.62, 6.08), PS, r=0.008)
            lamp_socket(kit, (-0.26, 1.52, 6.0), (-1, 0, 0), r=0.025, depth=0.02, lens=EA)
            kit.box((-0.264, 1.34, 5.95), (-0.26, 1.42, 6.05), RB, r=0.002)
        # far wall ('-x'): lining down into the trench, ribs, services
        with kit.at(R.M('-x')):
            tp_far_wall(kit, R)
        # back corners: columns
        for sz in (-1, 1):
            x, z = R.hx, sz * R.hz
            kit.box((x - 0.26, 0.0, z - sz * 0.26), (x, 0.5, z), HZ, r=0.02)
            kit.box((x - 0.26, 0.5, z - sz * 0.26), (x, H - 0.3, z), PS, r=0.02, cell=0.6)
    # deck: diamond plate on a 1.8 x 2 m grid behind the edge zone; platform body; doorway hazard band
    kit.box((-3.6, TP_TF, -8.0), (4.13, -0.02, 8.0), DS, r=0.0, support=0, cell=2.0, drop=('-y',))
    xs = (-3.2, -1.4, 0.4, 2.2, 4.0)
    for i in range(4):
        for j in range(8):
            x0, x1, z0, z1 = xs[i], xs[i + 1], -8.0 + 2 * j, -6.0 + 2 * j
            kit.box((x0 + 0.004, -0.02, z0 + 0.004), (x1 - 0.004, 0.0, z1 - 0.004), DP, r=0.004, support=0, cell=1.0, drop=('-y',))
            kit.hw('screw', (x0 + 0.05, 0.0, z0 + 0.05), (0, 1, 0), BS); kit.hw('screw', (x1 - 0.05, 0.0, z1 - 0.05), (0, 1, 0), BS)
    kit.box((-1.52, 0.0, -8.0), (1.52, 0.004, -7.65), HZ, r=0.0, support=0)
    tp_edge(kit)
    # end barriers between the car ends (z +-6.91) and the portal jambs
    for s in (-1, 1):
        pts = [(-3.92, s * 6.88), (-3.92, s * 7.7)]
        handrail(kit, pts, posts=[(-3.92, s * 6.92), (-3.92, s * 7.66)])
        za, zb = sorted((s * 7.0, s * 7.6))
        kit.box((-3.9, 0.62, za), (-3.884, 0.92, zb), HZ, r=0.004)
    # trench: slab, drainage channel along the far wall, track, tunnel portals + stubs
    zt0, zt1 = -8.13 - TP_STUB, 8.13 + TP_STUB
    kit.box((-7.62, TP_TF - 0.3, zt0), (-3.55, TP_TF, zt1), DS, r=0.0, support=0, cell=2.0, drop=('-y',))
    kit.box((TP_FAR, TP_TF - 0.3, -8.0), (-7.62, TP_TF - 0.16, 8.0), DS, r=0.0, support=0, cell=2.0, drop=('-y',))
    kit.box((-7.64, TP_TF - 0.16, -8.0), (-7.62, TP_TF, 8.0), DS, r=0.0, support=0, cell=2.0)
    kit.add(quad((TP_FAR + 0.02, TP_TF - 0.005, -8.0), (TP_FAR + 0.02, TP_TF - 0.005, 8.0), (-7.645, TP_TF - 0.005, 8.0), (-7.645, TP_TF - 0.005, -8.0)), GR)
    for z in np.arange(-7.75, 8.0, 0.5):
        kit.box((TP_FAR + 0.02, TP_TF - 0.04, z - 0.01), (-7.645, TP_TF - 0.005, z + 0.01), BS, r=0.0, support=0)
    tp_track(kit, zt0 + 0.13, zt1 - 0.13)
    for s in (-1, 1):
        tp_portal(kit, s)
        tp_tunnel_stub(kit, s)
    # ceiling: girders (wall to wall), main lamp (engine spot at (0, 5.6, 0)), cable tray, destination board
    for z in (-6.0, -2.0, 2.0, 6.0):
        ceiling_beam(kit, (TP_FAR, z), (4.0, z), H, depth=0.55, w=0.26)
        for (xa, xb_) in ((TP_FAR + 0.02, TP_FAR + 0.26), (3.68, 3.98)):
            kit.box((xa, H - 0.7, z - 0.2), (xb_, H - 0.55, z + 0.2), DS, r=0.008)
    ceiling_lamp(kit, 0.0, 0.0, 5.62, ceil=H)
    with kit.at(Ry(math.pi / 2)):
        cable_tray_x(kit, -7.9, 7.9, 2.6, 5.2, w=0.45, rng=random.Random(47), ceil=H)
    tram_sign(kit, -2.6, -2.0)
    for (x, z) in ((-1.2, 4.0), (1.4, -4.0)):
        round_vent(kit, (x, H - 0.002, z), (0, -1, 0), 0.36)
    # collision: platform body + deck, trench floor, walls (portals blocked), ceiling, barriers, furniture
    kit.col_box((TP_EDGE, TP_TF, -8.0), (4.0, 0.0, 8.0))
    kit.col_box((TP_FAR, TP_TF - 0.3, -8.0), (TP_EDGE, TP_TF, 8.0))
    kit.col_box((TP_FAR - 0.13, TP_TF, -8.13), (TP_FAR, H, 8.13))
    kit.col_box((4.0, 0.0, -8.13), (4.13, H, 8.13))
    kit.col_box((TP_FAR - 0.13, TP_TF, 8.0), (4.13, H, 8.13))
    kit.col_box((TP_FAR - 0.13, TP_TF, -8.13), (-1.52, H, -8.0))
    kit.col_box((1.52, 0.0, -8.13), (4.13, H, -8.0))
    kit.col_box((-1.52, DOOR_H, -8.13), (1.52, H, -8.0))
    kit.col_box((TP_FAR - 0.13, H, -8.13), (4.13, H + 0.3, 8.13))
    for s in (-1, 1):
        za, zb = sorted((s * 6.88, s * 7.7))
        kit.col_box((-4.0, 0.0, za), (-3.84, 1.1, zb))
    for (a, b) in ((-2.3, -1.532), (1.532, 2.3)):
        kit.col_box((a, 0.0, -8.0), (b, DOOR_H + 1.08, -7.76))
    for (z0, z1) in ((-5.83, -4.17), (2.17, 3.83)):
        kit.col_box((3.58, 0.0, z0), (4.0, 0.5, z1))
    kit.col_box((2.55, 0.85, -8.0), (3.65, 2.05, -7.76))
    kit.col_box((0.2, 0.0, 7.4), (1.8, 2.25, 8.0))
    return kit
