"""pit_dressing.glb generator (machinery agent): modular dressing for the Smelting Bay pit floor.

    python3 tools/blender/build_mach_pit.py [--no-bake] [--only slag_heap_a,pump_skid]

Every piece is a TOP-LEVEL node at the origin. Origin = floor contact (three y = 0), front = three +Z (Blender -Y).
pit_ladder_24m bolts to a wall face at three z = 0 (Blender y = 0) and stands in front of it.
Colliders: <piece>__col / <piece>__col_<k> children (closed convex boxes / hulls, M_Plastic, hidden by the engine).
Conventions as machinery.glb (Mask COLOR_0, UV0 1 m, DESIGN.md material names). See docs/assets/machinery.md.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mach_parts import *
import mach_lib as L
import build_mach_machinery as MM          # shared machinery helpers: gate_valve, gauge, PXZ / PYZ plate frames
import build_mach_props as MP              # sheet-metal wreck helpers: bend_arc, crumple, wreck_pipe

NO_BAKE = '--no-bake' in sys.argv
ONLY = None
if '--only' in sys.argv:
    ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(','))
OUT = L.out_path('pit_dressing.glb', ONLY or NO_BAKE)   # --only / --no-bake builds never overwrite the published GLB
if '--out' in sys.argv and (ONLY or NO_BAKE):           # QA scratch path for partial builds (never the public GLB)
    OUT = os.path.abspath(sys.argv[sys.argv.index('--out') + 1])

PAINT, HAZ, RED = 'M_PaintedSteel', 'M_PaintedSteelHazard', 'M_PaintedSteelRed'
DARK, BARE, CHROME, RUST = 'M_DarkSteel', 'M_BareSteel', 'M_Chrome', 'M_RustySteel'
RUB, PLAS, GLASS, GRATE, DIAMOND = 'M_Rubber', 'M_Plastic', 'M_Glass', 'M_Grate', 'M_DiamondPlate'
AMBER, REDL, WHITE = 'M_EmissiveAmber', 'M_EmissiveRed', 'M_EmissiveWhite'
PXZ, PYZ, face_frame = MM.PXZ, MM.PYZ, MM.face_frame

REG = []


def piece(ao=1.0, wall=False, extras=None):
    def deco(fn):
        REG.append(dict(name=fn.__name__, fn=fn, ao=ao, wall=wall, extras=extras or {}))
        return fn
    return deco


# ======================================================================================= helpers
def compact(d):
    """Drop vertices no face uses."""
    used = sorted({i for f in d.f for i in f})
    remap = {o: k for k, o in enumerate(used)}
    out = MD()
    out.v = [d.v[i] for i in used]
    out.f = [tuple(remap[i] for i in f) for f in d.f]
    out.fm = list(d.fm)
    return out


def md_field(x0, x1, y0, y1, nx, ny, fn, mat_fn=None, keep=None):
    """Grid surface z = fn(x, y) facing +Z; mat_fn(x, y, z, nz) -> per-face material; keep(x, y, zs) -> keep the face."""
    d = MD()
    P = [[(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1)] for i in range(nx + 1)]
    Z = [[fn(*P[i][j]) for j in range(ny + 1)] for i in range(nx + 1)]
    I = [[d.vert((P[i][j][0], P[i][j][1], Z[i][j])) for j in range(ny + 1)] for i in range(nx + 1)]
    for i in range(nx):
        for j in range(ny):
            zs = (Z[i][j], Z[i + 1][j], Z[i + 1][j + 1], Z[i][j + 1])
            xc, yc = (P[i][j][0] + P[i + 1][j + 1][0]) / 2, (P[i][j][1] + P[i + 1][j + 1][1]) / 2
            if keep and not keep(xc, yc, zs): continue
            a = V((P[i + 1][j + 1][0] - P[i][j][0], P[i + 1][j + 1][1] - P[i][j][1], zs[2] - zs[0]))
            b = V((P[i][j + 1][0] - P[i + 1][j][0], P[i][j + 1][1] - P[i + 1][j][1], zs[3] - zs[1]))
            nz = a.cross(b).normalized().z
            d.face([I[i][j], I[i + 1][j], I[i + 1][j + 1], I[i][j + 1]], mat_fn(xc, yc, sum(zs) / 4, nz) if mat_fn else None)
    return compact(d)


def md_field_split(x0, x1, y0, y1, nx, ny, fn, cls, keep=None):
    """Grid surface z = fn(x, y) split into two materials along the smooth iso-line cls(x, y, z) = 0 (triangles
    straddling it are cut at the linearly interpolated crossing, shared edge points are reused so the surface
    stays watertight). Faces get material 1 (cls > 0) or 0; returns (MD, face material flags)."""
    d = MD()
    P = [[(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1)] for i in range(nx + 1)]
    Z = [[fn(*P[i][j]) for j in range(ny + 1)] for i in range(nx + 1)]
    Cv = {(i, j): cls(P[i][j][0], P[i][j][1], Z[i][j]) for i in range(nx + 1) for j in range(ny + 1)}
    I = {(i, j): d.vert((P[i][j][0], P[i][j][1], Z[i][j])) for i in range(nx + 1) for j in range(ny + 1)}
    E = {}
    flags = []

    def ev(a, b):
        key = (min(a, b), max(a, b))
        if key not in E:
            ca, cb = Cv[a], Cv[b]
            t = ca / (ca - cb)
            x = lerp(P[a[0]][a[1]][0], P[b[0]][b[1]][0], t); y = lerp(P[a[0]][a[1]][1], P[b[0]][b[1]][1], t)
            E[key] = d.vert((x, y, fn(x, y)))
        return E[key]
    for i in range(nx):
        for j in range(ny):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if keep and not keep(None, None, [Z[a][b] for (a, b) in q]): continue
            tris = ((q[0], q[1], q[2]), (q[0], q[2], q[3])) if (i + j) % 2 == 0 else ((q[0], q[1], q[3]), (q[1], q[2], q[3]))
            for t in tris:
                sg = [Cv[v] > 0 for v in t]
                if sg[0] == sg[1] == sg[2]:
                    d.face([I[v] for v in t]); flags.append(sg[0]); continue
                k = [m for m in range(3) if sg[m] != sg[(m + 1) % 3] and sg[m] != sg[(m + 2) % 3]][0]
                p_, q_, r_ = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
                e1, e2 = ev(p_, q_), ev(p_, r_)
                d.face([I[p_], e1, e2]); flags.append(sg[k])
                d.face([e1, I[q_], I[r_], e2]); flags.append(not sg[k])
    return d, flags


def grid_height(fn, x0, x1, y0, y1, nx, ny):
    """Piecewise-linear height of the md_field / md_field_split triangulation of fn (same alternating diagonals),
    so ribbons draped on it sit a constant lift above the actual triangles instead of the analytic surface."""
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    cache = {}

    def z(i, j):
        if (i, j) not in cache: cache[(i, j)] = fn(x0 + dx * i, y0 + dy * j)
        return cache[(i, j)]

    def h(x, y):
        fu, fv = (x - x0) / dx, (y - y0) / dy
        i, j = min(nx - 1, max(0, int(math.floor(fu)))), min(ny - 1, max(0, int(math.floor(fv))))
        u, v = fu - i, fv - j
        z0, z1, z2, z3 = z(i, j), z(i + 1, j), z(i + 1, j + 1), z(i, j + 1)
        if (i + j) % 2 == 0:
            return z0 + u * (z1 - z0) + v * (z2 - z1) if u >= v else z0 + v * (z3 - z0) + u * (z2 - z3)
        return z0 + u * (z1 - z0) + v * (z3 - z0) if u + v <= 1 else z2 + (1 - u) * (z3 - z2) + (1 - v) * (z1 - z2)
    return h


def surface_ribbon(n, pts, fn, w, mat=AMBER, lift=0.012):
    """Flat glowing crack / seam ribbon draped on the surface fn(x, y); tapered ends."""
    d = MD()
    N = len(pts)
    rows = []
    for i, p in enumerate(pts):
        a = pts[max(0, i - 1)]; b = pts[min(N - 1, i + 1)]
        t = V((b[0] - a[0], b[1] - a[1], 0.0)).normalized()
        s = V((-t.y, t.x, 0.0))
        ww = w * max(0.15, math.sin(PI * (i + 0.5) / N) ** 0.6)
        row = []
        for k in (-1, 1):
            q = V((p[0], p[1], 0.0)) + s * (k * ww / 2)
            row.append(d.vert((q.x, q.y, fn(q.x, q.y) + lift)))
        rows.append(row)
    for i in range(N - 1):
        d.face([rows[i][0], rows[i + 1][0], rows[i + 1][1], rows[i][1]])
    n.add(d, mat, bev=0.0)


def walk(rnd, p, ang, steps, step, wander=0.45, stop=None, kink=0.0):
    out = [p]
    for i in range(steps):
        ang += rnd.uniform(-wander, wander)
        if kink and i % 2: ang += rnd.choice((-1, 1)) * kink
        q = (out[-1][0] + step * math.cos(ang), out[-1][1] + step * math.sin(ang))
        if stop and stop(q): break
        out.append(q)
    return out


def col_hull(pts):
    """Closed convex hull (MD) of points (node-local)."""
    bm = bmesh.new()
    for p in pts: bm.verts.new(tuple(p))
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    kill = list({g for g in res['geom_interior'] + res['geom_unused'] if isinstance(g, bmesh.types.BMVert)})
    if kill: bmesh.ops.delete(bm, geom=kill, context='VERTS')
    d = MD.from_bm(bm); bm.free()
    return d


def ellipse(cx, cy, rx, ry, rot, k, z):
    c, s = math.cos(rot), math.sin(rot)
    return [V((cx + rx * math.cos(a) * c - ry * math.sin(a) * s, cy + rx * math.cos(a) * s + ry * math.sin(a) * c, z))
            for a in [TAU * i / k for i in range(k)]]


def link_frame(p, t, w):
    """Chain link placement: long axis (local Z) along t, link width axis (local X) along w."""
    t = V(t).normalized(); w = (V(w) - t * V(w).dot(t)).normalized()
    y = t.cross(w)
    return Matrix(((w.x, y.x, t.x, p[0]), (w.y, y.y, t.y, p[1]), (w.z, y.z, t.z, p[2]), (0, 0, 0, 1)))


def lying_chain(n, pts, il=0.13, iw=0.055, dd=0.032, mat=RUST, rnd=None):
    """Heavy chain lying on the floor along polyline pts (Blender xy), links alternately flat / on edge."""
    link = md_link(il, iw, dd, 10, 5)
    P = spline([V((p[0], p[1], 0.0)) for p in pts], 6)
    seg = [(P[i + 1] - P[i]).length for i in range(len(P) - 1)]
    total = sum(seg)
    s, k = il / 2, 0
    while s < total - il / 2:
        acc, i = 0.0, 0
        while i < len(seg) - 1 and acc + seg[i] < s:
            acc += seg[i]; i += 1
        f = (s - acc) / seg[i] if seg[i] > 1e-9 else 0.0
        p = P[i].lerp(P[i + 1], f); t = (P[i + 1] - P[i]).normalized()
        flat = k % 2 == 0
        side = V((-t.y, t.x, 0.0))
        jit = rnd.uniform(-12, 12) if rnd else 0.0
        if flat:
            z = dd / 2 + 0.002
            M = link_frame((p.x, p.y, z), t, side) @ R(jit * 0.3, 'Z')
        else:
            z = iw / 2 + dd + 0.002
            M = link_frame((p.x, p.y, z), t, (0, 0, 1)) @ R(jit, 'Z')
        n.hardware(link, mat, M)
        s += il; k += 1


def bent_sheet(n, w, h, t, M, mat, seed, fold=0.0, crush=0.02, ribs=0, rib_mat=None, rnd=None, outline=None):
    """Crumpled sheet (optionally folded up along a skewed crease) placed with M (local z = thickness)."""
    rnd = rnd or random.Random(seed)
    d = md_plate(outline or rounded_rect(w, h, 0.03, 1), t, None, dens=0.07, center=True)
    ax0 = V((rnd.uniform(-0.2, 0.2) * w, -h / 2, 0)); ax_u = V((rnd.uniform(-0.3, 0.3), 1.0, 0)).normalized()
    sd = rnd.uniform(0, 9)
    fn = lambda p: MP.bend_arc(V((p.x, p.y, p.z + MP.crumple(p, sd, crush, 5.0))), fold, 0.18, ax0, ax_u)
    n.add(d.deform(fn).xf(M), mat, bev=0.0)
    for k in range(ribs):
        y = -h / 2 + h * (k + 1) / (ribs + 1)
        r_ = md_box((w * 0.92, 0.05, 0.04), sl=None, dens=0.08).xf(T(0, y, t / 2 + 0.02))
        n.add(r_.deform(fn).xf(M), rib_mat or mat, bev=0.0)


# ======================================================================================= SLAG HEAPS
def slag_field(lobes, seed):
    """Height of a dump of overlapping pour lobes: blunt flow fronts, partly terraced flow layers, ridged lumps."""
    rnd = random.Random(seed)
    ph = [rnd.uniform(0, TAU) for _ in range(10)]
    from mathutils import noise
    o1, o2, o3 = (V((rnd.uniform(-50, 50), rnd.uniform(-50, 50), rnd.uniform(-50, 50))) for _ in range(3))

    def H(x, y):
        h = 0.0
        for (cx, cy, rx, ry, rot, hh) in lobes:
            dx, dy = x - cx, y - cy
            c, s = math.cos(rot), math.sin(rot)
            u, v = (dx * c + dy * s) / rx, (-dx * s + dy * c) / ry
            a = math.atan2(v, u)
            dd = math.hypot(u, v) * (1 + 0.12 * math.sin(a * 3 + ph[0] + cx) + 0.035 * math.sin(a * 5 + ph[1] + cy))
            f = (1 - smooth01((dd - 0.38) / 0.62)) * (1 - 0.3 * dd * dd)         # rounded flow front, crest
            h = max(h, hh * f)
        if h <= 0.004: return -0.03
        g = min(1.0, h / 0.15)
        q = (h + 0.05 * math.sin(x * 1.7 + y * 2.3 + ph[8])) / 0.21               # flow layers: soft terraces
        ht = (math.floor(q) + smooth01((q - math.floor(q) - 0.5) / 0.5)) * 0.21
        h = lerp(h, ht, 0.3 * g)
        # crust relief: broad swells, ropy ridged folds, lumps (Perlin, deterministic offsets) - breaks the
        # glassy reflections into small highlights instead of a polished blob
        q1 = noise.noise(V((x * 1.5, y * 1.5, 0.0)) + o1)
        q2 = 1.0 - abs(noise.noise(V((x * 3.2 + 0.4 * q1, y * 3.2, 0.0)) + o2))
        q3 = noise.noise(V((x * 5.0, y * 5.0, 0.0)) + o3)
        h += g * (0.07 * q1 + 0.055 * q2 * q2 + 0.022 * q3
                  + 0.02 * math.sin(x * 3.1 + ph[5]) * math.cos(y * 2.7 + ph[6]))
        return max(-0.03, h)
    return H


def slag_heap(n, lobes, seed, ext, step, ncracks, nchunks):
    rnd = random.Random(seed)
    H = slag_field(lobes, seed)
    hmax = max(l[5] for l in lobes)
    crest = hmax * 0.6

    from mathutils import noise
    os_ = V((seed * 1.7, -seed * 0.9, seed * 0.3))

    def stain(x, y):                                # oxidation pattern on the flanks: broad + ragged tongues
        return (math.sin(x * 1.3 + seed) * math.cos(y * 1.1 - seed * 0.7) + 0.6 * math.sin(x * 2.9 - y * 2.2 + seed * 1.9)
                + 0.55 * noise.noise(V((x * 2.6, y * 2.6, 0.0)) + os_) + 0.25 * noise.noise(V((x * 6.0, y * 6.0, 1.0)) + os_))

    def cls(x, y, z):                               # > 0: dark glassy slag, < 0: oxidised (rust) flank / toe
        c = max(4.0 * (z - crest * (0.92 + 0.12 * math.sin(x * 2.3 + y * 1.7 + seed))), 0.25 - stain(x, y))
        if z > hmax * 0.7: c = max(c, 0.05)
        return min(c, 6.0 * (z - 0.07))
    (x0, x1), (y0, y1) = ext
    nx, ny = int((x1 - x0) / step), int((y1 - y0) / step)
    fd, fl = md_field_split(x0, x1, y0, y1, nx, ny, H, cls, keep=lambda x, y, zs: max(zs) > -0.02)
    fd.fm = [DARK if f else RUST for f in fl]
    n.add(compact(fd), DARK, bev=0.0, smooth=40)
    Hm = grid_height(H, x0, x1, y0, y1, nx, ny)     # the triangulated surface the cracks are draped on
    # glowing cracks in the crust (still hot inside): thin, jagged, branching, crest only
    hot = lambda q: H(*q) < crest * 0.95
    made = 0
    for _ in range(300):
        if made >= ncracks: break
        lb = lobes[rnd.randrange(len(lobes))]
        p = (lb[0] + rnd.uniform(-0.3, 0.3) * lb[2], lb[1] + rnd.uniform(-0.3, 0.3) * lb[3])
        if H(*p) < crest * 1.05: continue
        a0 = rnd.uniform(0, TAU)
        pts = walk(rnd, p, a0, 16, 0.075, 0.25, hot, kink=0.55)
        if len(pts) < 6: continue
        surface_ribbon(n, pts, Hm, rnd.uniform(0.013, 0.02), lift=0.006)
        for b in range(2):                          # side branches
            if len(pts) < 8: break
            br = walk(rnd, pts[rnd.randrange(2, len(pts) - 2)], a0 + rnd.choice((-1, 1)) * rnd.uniform(0.9, 1.6), 6, 0.06, 0.3, hot, kink=0.6)
            if len(br) > 3: surface_ribbon(n, br, Hm, 0.009, lift=0.006)
        made += 1
    # broken crust plates heaved up on the crest
    for _ in range(14):
        lb = lobes[rnd.randrange(len(lobes))]
        x, y = lb[0] + rnd.uniform(-0.45, 0.45) * lb[2], lb[1] + rnd.uniform(-0.45, 0.45) * lb[3]
        z = H(x, y)
        if z < crest * 0.85: continue
        e = 0.06
        nrm = V((H(x - e, y) - H(x + e, y), H(x, y - e) - H(x, y + e), 2 * e)).normalized()
        r_ = rnd.uniform(0.14, 0.34)
        outline = [(r_ * rnd.uniform(0.45, 1.0) * math.cos(a), r_ * rnd.uniform(0.45, 1.0) * math.sin(a))
                   for a in sorted(rnd.uniform(0, TAU) for _ in range(9))]
        tilt = rnd.uniform(10, 32)
        F = frame(V((x, y, z)), nrm, (math.cos(r_ * 9), math.sin(r_ * 9), 0)) @ R(tilt, 'X') @ T(0, 0, -r_ * math.sin(math.radians(tilt)) * 0.55)
        n.plate(convex_hull_2d(outline), rnd.uniform(0.03, 0.05), M=F, mat=DARK, bev=0.006, sl=None)
    # slag lumps rolled off around the toe
    for _ in range(nchunks):
        lb = lobes[rnd.randrange(len(lobes))]
        a = rnd.uniform(0, TAU); dd = rnd.uniform(0.9, 1.3)
        c, s = math.cos(lb[4]), math.sin(lb[4])
        u, v = lb[2] * dd * math.cos(a), lb[3] * dd * math.sin(a)
        x, y = lb[0] + u * c - v * s, lb[1] + u * s + v * c
        sz = rnd.uniform(0.08, 0.34)
        rk = md_rock(rnd, sz, sz * rnd.uniform(0.6, 0.9), sz * rnd.uniform(0.45, 0.7))
        n.add(rk.xf(T(x, y, max(0.0, H(x, y)) + sz * 0.22) @ R(rnd.uniform(0, 360), 'Z') @ R(rnd.uniform(-20, 20), 'X')),
              RUST if rnd.random() < 0.3 else DARK, bev=0.0)
    # colliders: one convex hull per lobe (toe ring + crest ring)
    L.add_col(n, [col_hull(ellipse(cx, cy, rx * 0.92, ry * 0.92, rot, 12, 0.0) + ellipse(cx, cy, rx * 0.45, ry * 0.45, rot, 8, hh * 0.95))
                  for (cx, cy, rx, ry, rot, hh) in lobes])


@piece(ao=1.6)
def slag_heap_a(n):
    """Cooled slag dump ~5.3 x 4.0 x 1.5 m: three overlapping flow lobes with layered flanks (M_RustySteel), glassy
    crust tops (M_DarkSteel) with glowing M_EmissiveAmber cracks, crust shards and rolled-off chunks."""
    slag_heap(n, [(-0.6, 0.2, 2.0, 1.6, 0.3, 1.45), (1.3, -0.6, 1.4, 1.1, -0.5, 0.9), (-1.5, -1.25, 1.0, 0.8, 0.9, 0.6)],
              seed=21, ext=((-2.9, 2.9), (-2.4, 2.2)), step=0.07, ncracks=5, nchunks=26)


@piece(ao=1.3)
def slag_heap_b(n):
    """Smaller cooled slag dump ~3.6 x 3.1 x 1.05 m (same construction as slag_heap_a, different shape)."""
    slag_heap(n, [(0.0, 0.0, 1.5, 1.25, 0.6, 1.05), (1.0, 0.75, 0.9, 0.7, -0.2, 0.7), (-0.95, 0.8, 0.7, 0.55, 0.4, 0.45)],
              seed=34, ext=((-2.0, 2.1), (-1.7, 1.8)), step=0.065, ncracks=4, nchunks=16)


# ======================================================================================= INGOT MOULDS
@piece(ao=0.9)
def ingot_mold_row(n):
    """Six big-end-down cast-iron ingot moulds on two rail bearers, 6.3 x 1.5 x 0.75 m along three X; moulds 1, 2
    and 4 hold dark ingots (shrinkage pipe in the top), the empty ones show rusty cavities; spills on the floor."""
    rnd = random.Random(5)
    for sy in (-1, 1):                              # I-section bearers
        y = sy * 0.45
        n.box((6.3, 0.16, 0.025), loc=(0, y, 0.0125), mat=DARK, bev=0.004)
        n.box((6.3, 0.025, 0.15), loc=(0, y, 0.1), mat=DARK, bev=0.0, sl=None)
        n.box((6.3, 0.16, 0.025), loc=(0, y, 0.1875), mat=DARK, bev=0.004)
        for x in (-3.0, -1.5, 0.0, 1.5, 3.0):
            for s in (-1, 1):
                n.box((0.02, 0.065, 0.15), loc=(x, y + s * 0.045, 0.1), mat=DARK, bev=0.0, sl=None)
    for x in (-3.05, 3.05):                         # end ties
        n.box((0.12, 1.06, 0.12), loc=(x, 0, 0.14), mat=DARK, bev=0.008)
    z0, Hm = 0.2, 0.62
    for k in range(6):
        xc = -2.5 + k
        ring = md_plate(rounded_rect(0.88, 1.34, 0.06, 2), Hm, None, holes=[rounded_rect(0.56, 1.0, 0.04, 2)], dens=0.12)
        ring.deform(lambda p: V((p.x * (1 - 0.07 * p.z / Hm), p.y * (1 - 0.05 * p.z / Hm), p.z)))
        n.add(ring.xf(T(xc, 0, z0)), DARK, bev=0.015)
        n.box((0.96, 1.42, 0.07), loc=(xc, 0, z0 + 0.035), mat=DARK, bev=0.012)              # foot flange
        for sy in (-1, 1):
            n.cyl(0.075, 0.16, M=T(xc, sy * 0.69, z0 + 0.42) @ R(90, 'X'), mat=DARK, segs=14, chamfer=0.012)   # lifting trunnions
            for sx in (-1, 1):
                n.box((0.05, 0.06, Hm - 0.12), loc=(xc + sx * 0.24, sy * 0.66, z0 + (Hm - 0.12) / 2 + 0.06), mat=DARK, bev=0.006)   # cast ribs
        if k in (1, 2, 4):                          # dark ingot, top 4 cm under the rim, shrinkage pipe
            ing = md_box((0.52, 0.94, 0.5), dens=0.05, sl=None)
            sd = rnd.uniform(0, 6)
            top = lambda x, y, sd=sd: (0.012 * (1 - (x / 0.26) ** 2) - 0.07 * math.exp(-(x ** 2 / 0.008 + y ** 2 / 0.03))
                                       + 0.004 * math.sin(x * 31 + sd) * math.cos(y * 23))     # crowned top, shrinkage pipe
            ing.deform(lambda p, top=top: V((p.x * (1 - 0.06 * (p.z + 0.25) / 0.5), p.y * (1 - 0.04 * (p.z + 0.25) / 0.5),
                                             p.z + (0.0 if p.z < 0.2 else top(p.x, p.y)))))
            n.add(ing.xf(T(xc, 0, z0 + 0.08 + 0.25)), DARK, bev=0.0, smooth=50)
            if k == 4:                              # most recent cast: the pipe still glows through a cracked crust
                zt_ = z0 + 0.08 + 0.5
                hp = lambda x, y, top=top: zt_ + top((x - xc) / 0.94, y / 0.96)            # the deformed top surface
                for a_ in (0.3, 1.9, 3.4, 4.9):
                    pts = [(xc + 0.015 * math.cos(a_) + 0.03 * i * math.cos(a_ + 0.2 * math.sin(i * 1.7)),
                            0.03 * math.sin(a_) + 0.05 * i * math.sin(a_ + 0.2 * math.sin(i * 1.3))) for i in range(6)]
                    surface_ribbon(n, pts, hp, 0.018, lift=0.009)
                n.add(md_cyl(0.035, 0.01, segs=10).xf(T(xc, 0, zt_ - 0.058)), AMBER, bev=0.0)
        else:                                       # empty: rusty cavity liner + floor
            lin = md_plate(rounded_rect(0.57, 1.01, 0.04, 2), Hm - 0.1, None, holes=[rounded_rect(0.53, 0.97, 0.03, 2)])
            lin.deform(lambda p: V((p.x * (1 - 0.07 * (p.z + 0.08) / Hm), p.y * (1 - 0.05 * (p.z + 0.08) / Hm), p.z)))
            n.add(lin.xf(T(xc, 0, z0 + 0.08)), RUST, bev=0.0)
            n.box((0.56, 1.0, 0.02), loc=(xc, 0, z0 + 0.09), mat=RUST, bev=0.0, sl=None)
    for k in range(6):                              # cast mould numbers on the front faces
        label(n, str(k + 1), face_frame(V((-2.5 + k - 0.3, -0.71, z0 + 0.42)), (0, -1, 0)), h=0.09, mat=HAZ, plate_mat=None)
    for _ in range(6):                              # solidified spills / splashes on the floor
        x, y = rnd.uniform(-3.0, 3.0), rnd.choice((-1, 1)) * rnd.uniform(0.85, 1.25)
        r_ = rnd.uniform(0.12, 0.35)
        outline = [((r_ * (0.6 + 0.4 * rnd.random())) * math.cos(a), (r_ * (0.6 + 0.4 * rnd.random())) * math.sin(a) * 0.7) for a in [TAU * i / 11 for i in range(11)]]
        n.plate(outline, 0.014, M=T(x, y, 0.0) @ R(rnd.uniform(0, 180), 'Z'), mat=DARK, bev=0.006, sl=None)
    L.add_col(n, [L.col_box((-3.12, -0.72, 0.0), (3.12, 0.72, z0 + Hm))])


# ======================================================================================= COOLING LADLE
@piece(ao=1.2)
def cooling_ladle(n):
    """Spare 2.4 m ladle cooling on a trunnion stand, ~3.7 x 2.7 x 2.95 m: shell with bands and ribs, refractory
    lining, a slag skull inside still glowing in its cracks, pour spout toward +Z; two pedestals with saddles."""
    rnd = random.Random(8)
    ZA = 1.95                                      # trunnion axis height
    zb, zt = -1.55, 0.78
    rb, rt = 1.0, 1.22

    def rz(z): return lerp(rb, rt, (z - zb) / (zt - zb))
    A = T(0, 0, ZA)
    n.lathe([(0, zb), (rb - 0.12, zb), (rb, zb + 0.12), (rt, zt), (rt + 0.1, zt + 0.05), (rt + 0.1, zt + 0.16), (rt - 0.06, zt + 0.18),
             (rt - 0.16, zt + 0.1)], M=A, mat=DARK, segs=56)
    n.lathe([(rt - 0.16, zt + 0.1), (rt - 0.32, zt - 0.15), (rb - 0.2, zb + 0.4), (0, zb + 0.4)], M=A, mat=RUST, segs=56)
    for z in (zb + 0.35, -0.4, zt - 0.32):          # reinforcing bands
        r0 = rz(z)
        n.lathe([(r0 - 0.02, z - 0.12), (r0 + 0.08, z - 0.12), (r0 + 0.1, z - 0.1), (r0 + 0.1, z + 0.1), (r0 + 0.08, z + 0.12), (r0 - 0.02, z + 0.12)],
                M=A, mat=PAINT, segs=56, closed=True)
    beta = math.degrees(math.atan2(rt - rb, zt - zb))
    for k in range(16):                             # vertical ribs between the bands (clear of trunnions and spout)
        a = TAU * k / 16 + TAU / 32
        if any(abs(((a - b + PI) % TAU) - PI) < 0.3 for b in (0.0, PI, PI * 1.5)): continue
        for (za, zc) in ((zb + 0.47, -0.52), (-0.28, zt - 0.44)):
            zm = (za + zc) / 2
            n.box((0.1, 0.06, zc - za), M=A @ Matrix.Rotation(a, 4, 'Z') @ T(rz(zm) + 0.05, 0, zm) @ R(beta, 'Y'), mat=RUST, bev=0.006)
    for s in (-1, 1):                               # trunnion pads + pins
        n.box((0.24, 1.2, 1.5), loc=(s * (rz(0.0) + 0.06), 0, ZA), mat=PAINT, bev=0.02)
        n.cyl(0.36, 0.2, M=T(s * (rz(0.0) + 0.26), 0, ZA) @ R(90, 'Y'), mat=PAINT, bev=0.012, segs=28)
        n.cyl(0.21, 0.5, M=T(s * (rz(0.0) + 0.55), 0, ZA) @ R(90, 'Y'), mat=BARE, segs=24, chamfer=0.015)
        for dz in (-0.55, 0.55):
            for dy in (-0.42, 0.0, 0.42):
                n.hardware(md_bolt(0.03, True), BARE, frame((s * (rz(0.0) + 0.18), dy, ZA + dz), (s, 0, 0)))
    # pour spout toward -Y (three +Z): swept U-channel (tapering), refractory lining, gussets under it
    up_ = [(0.0, -0.5), (0.0, 0.5), (0.36, 0.5), (0.36, 0.42), (0.1, 0.42), (0.1, -0.42), (0.36, -0.42), (0.36, -0.5)][::-1]
    sp = [V((0, -(rt - 0.22) - 0.75 * k / 6, ZA + zt + 0.02 + 0.09 * (k / 6) ** 1.5)) for k in range(7)]
    n.sweep(sp, up_, mat=DARK, caps=True, up=(0, 0, 1), scale=lambda t: 1.0 - 0.32 * t, bev=0.0)
    n.sweep(sp[:-1], rect_profile(0.025, 0.8), mat=RUST, caps=True, up=(0, 0, 1), scale=lambda t: 1.0 - 0.27 * t)
    for gx in (-0.28, 0.28):
        n.plate([(-(rt - 0.02), ZA + zt - 0.62), (-(rt - 0.02), ZA + zt + 0.03), (sp[-1].y + 0.12, sp[-1].z)], 0.05, M=PYZ(gx - 0.025), mat=DARK, bev=0.006)
    for (dx, ln) in ((-0.18, 0.32), (0.05, 0.5), (0.22, 0.24)):          # frozen drips off the lip
        tip = sp[-1] + V((dx * 0.7, 0.02, -0.02))
        path = [tip + V((0, 0.03 * k / 5, -ln * k / 5 - 0.02 * math.sin(k))) for k in range(6)]
        n.sweep(path, circle_profile(0.035, 8), mat=RUST, caps=True, scale=lambda t: 1.0 - 0.8 * t)
    # slag skull frozen 0.3 m under the rim, cracked and still glowing
    zl = zt - 0.3
    tl = ((zt - 0.15) - zl) / ((zt - 0.15) - (zb + 0.4))
    r_in = lerp(rt - 0.32, rb - 0.2, tl) + 0.03
    zs = ZA + zl
    sk = lambda x, y: zs + 0.05 * math.sin(x * 5.1 + 1) * math.cos(y * 4.3) + 0.02 * math.sin(x * 13 + y * 11) - 0.05 * (x * x + y * y)
    n.add(md_field(-r_in, r_in, -r_in, r_in, 30, 30, sk, keep=lambda x, y, zz: math.hypot(x, y) < r_in), DARK, bev=0.0, smooth=50)
    for k in range(6):
        a = TAU * k / 6 + rnd.uniform(-0.3, 0.3)
        p = (0.12 * math.cos(a), 0.12 * math.sin(a))
        pts = walk(rnd, p, a, 12, 0.07, 0.6, lambda q: math.hypot(*q) > r_in - 0.1)
        if len(pts) > 2: surface_ribbon(n, pts, sk, 0.03, lift=0.008)
    for _ in range(5):                              # crust plates on the skull
        a = rnd.uniform(0, TAU); rr = rnd.uniform(0.2, r_in - 0.25)
        x, y = rr * math.cos(a), rr * math.sin(a)
        r_ = rnd.uniform(0.1, 0.2)
        outline = [(r_ * rnd.uniform(0.5, 1.0) * math.cos(b), r_ * rnd.uniform(0.5, 1.0) * math.sin(b)) for b in [TAU * i / 7 for i in range(7)]]
        n.plate(convex_hull_2d(outline), 0.03, M=T(x, y, sk(x, y) - 0.008) @ R(rnd.uniform(0, 360), 'Z') @ R(rnd.uniform(-9, 9), 'X'), mat=DARK, bev=0.005, sl=None)
    # cold spill on the floor under the lip
    sp_out = [(0.62 * math.cos(b) * (0.75 + 0.25 * math.sin(3 * b + 1)), 0.42 * math.sin(b) * (0.8 + 0.2 * math.cos(5 * b))) for b in [TAU * i / 18 for i in range(18)]]
    n.plate(sp_out, 0.02, M=T(0.05, sp[-1].y + 0.05, 0.0), mat=DARK, bev=0.008)
    # stand: two pedestals with trunnion saddles on a base frame
    for s in (-1, 1):
        x = s * (rz(0.0) + 0.55)
        h = ZA - 0.21 - 0.12
        n.box((0.42, 0.62, h), loc=(x, 0, h / 2), mat=PAINT, bev=0.02)
        for sy in (-1, 1):
            n.plate([(0.0, 0.0), (0.42, 0.0), (0.0, 0.9)], 0.04, M=PM((x - 0.02 + 0.0, sy * 0.31, 0.0), (0, sy, 0), (0, 0, 1)) @ T(0, 0, -0.02), mat=PAINT, bev=0.0, sl=None)
        sad = [(-0.3, ZA - 0.42), (0.3, ZA - 0.42), (0.3, ZA - 0.1)] + [(0.23 * math.cos(math.radians(a)), ZA + 0.23 * math.sin(math.radians(a))) for a in range(-20, -161, -20)] + [(-0.3, ZA - 0.1)]
        n.plate(sad, 0.36, M=PM((x - 0.18, 0, 0), (0, 1, 0), (0, 0, 1)), mat=DARK, bev=0.012)          # saddle block
        n.box((0.6, 0.85, 0.04), loc=(x, 0, 0.02), mat=DARK, bev=0.006)
        n.bolts([frame(V((x + dx, dy, 0.04)), (0, 0, 1)) for dx in (-0.24, 0.24) for dy in (-0.36, 0.36)], size=0.022)
        label(n, 'L4', face_frame(V((x, -0.315, 1.0)), (0, -1, 0)), h=0.16, mat=HAZ, plate_mat=DARK, pad=0.04)
    for sy in (-1, 1):
        n.box((2 * (rz(0.0) + 0.55), 0.14, 0.16), loc=(0, sy * 0.3, 0.08), mat=DARK, bev=0.008)
    xp = rz(0.0) + 0.55
    L.add_col(n, [L.col_prism(rt + 0.1, ZA + zb, ZA + zt + 0.2, segs=10),
                  L.col_box((-xp - 0.3, -0.43, 0.0), (-xp + 0.3, 0.43, ZA - 0.1)),
                  L.col_box((xp - 0.3, -0.43, 0.0), (xp + 0.3, 0.43, ZA - 0.1))])


# ======================================================================================= FLOOR PIPE RUN
@piece(ao=1.0)
def pipe_run_floor_10m(n):
    """Three process pipes (D 0.9 / 0.64 / 0.36 m) on two sleeper saddles, 10 m along three X. Every pipe ends in a
    flange exactly at x = +-5, so runs join end to end (two flanges meet = a bolted joint).  Gate valve on the middle
    pipe, vent branch on the small one."""
    pipes = [(-0.75, 0.45, PAINT), (0.42, 0.32, RUST), (1.14, 0.18, DARK)]
    ZS = 0.28                                      # saddle seat height under the pipes
    for x in (-2.5, 2.5):                           # sleepers
        n.box((0.36, 2.9, 0.08), loc=(x, 0.1, 0.04), mat=DARK, bev=0.008)
        n.box((0.3, 2.86, 0.14), loc=(x, 0.1, 0.15), mat=DARK, bev=0.012)
        for y in (-1.25, 1.45):
            n.bolts([frame(V((x + dx, y, 0.08)), (0, 0, 1)) for dx in (-0.12, 0.12)], size=0.02)
    for (y, r, m) in pipes:
        zc = ZS + r
        n.cyl(r, 9.84, M=T(0, y, zc) @ R(90, 'Y'), mat=m, segs=36 if r > 0.3 else 24)
        for s in (-1, 1):                           # end flanges flush with x = +-5
            rf = r * 1.22 + 0.06
            n.cyl(rf, 0.08, M=T(s * 4.96, y, zc) @ R(90, 'Y'), mat=DARK, segs=36 if r > 0.3 else 24, chamfer=0.01)
            n.cyl(r + 0.03, 0.1, M=T(s * 4.87, y, zc) @ R(90, 'Y'), mat=DARK, segs=36 if r > 0.3 else 24)       # weld neck
            nb = 16 if r > 0.3 else 8
            rbolt = (r + rf) / 2 + 0.02
            n.bolts([T(s * 4.92, y + rbolt * math.cos(a), zc + rbolt * math.sin(a)) @ R(-90 * s, 'Y') for a in [TAU * k / nb + PI / nb for k in range(nb)]],
                    size=max(0.016, r * 0.06), washer=False, length=0.03)
        for x in (-2.5, 2.5):                       # saddle + strap
            w = r * 0.78
            sad = [(y - w, 0.22), (y + w, 0.22), (y + w, zc - math.sqrt(r * r - w * w))] + \
                  [(y + w * math.cos(PI * k / 8), zc - math.sqrt(max(0.0, r * r - (w * math.cos(PI * k / 8)) ** 2))) for k in range(1, 8)] + [(y - w, zc - math.sqrt(r * r - w * w))]
            n.plate(sad, 0.22, M=PYZ(x - 0.11), mat=PAINT, bev=0.01)
            strap = [V((x, y + (r + 0.012) * math.cos(a), zc + (r + 0.012) * math.sin(a))) for a in [PI * k / 12 for k in range(13)]]
            n.sweep(strap, rect_profile(0.012, 0.07), mat=BARE, caps=True)
            for sy in (-1, 1):
                n.box((0.1, 0.06, 0.05), loc=(x, y + sy * (r + 0.04), zc), mat=BARE, bev=0.0, sl=None)
        for s in (-1, 1):                           # paint bands / flow marks near the flanges
            n.add(md_tube(r + 0.006, r - 0.01, 0.16, segs=36 if r > 0.3 else 24), HAZ if m != RUST else RED, M=T(s * 4.2, y, zc) @ R(90, 'Y'))
    # girth welds on the big pipe
    y0, r0 = pipes[0][0], pipes[0][1]
    for x in (-1.1, 3.6):
        n.add(md_torus(r0 + 0.004, 0.012, None, 36, 5), DARK, M=T(x, y0, ZS + r0) @ R(90, 'Y'))
    label(n, 'S6', face_frame(V((-3.6, y0 - r0 * 0.7, ZS + r0 + r0 * 0.72)), (0, -0.7, 0.72)), h=0.26, mat=HAZ, plate_mat=DARK, pad=0.05)
    # gate valve on the middle pipe (handwheel up)
    y1, r1 = pipes[1][0], pipes[1][1]
    MM.gate_valve(n, V((1.1, y1, ZS + r1)), (1, 0, 0), r1, up=(0, 0, 1), wheel_r=0.42, mat=PAINT, wheel_mat=RED)
    # vent branch + small valve on the small pipe
    y2, r2 = pipes[2][0], pipes[2][1]
    pipe_run(n, [(-3.4, y2, ZS + r2), (-3.4, y2, ZS + 2 * r2 + 0.55), (-3.4, y2 - 0.35, ZS + 2 * r2 + 0.55)], r=0.05, mat=DARK, flanges=False, sides=12)
    MM.gate_valve(n, V((-3.4, y2, ZS + 2 * r2 + 0.22)), (0, 0, 1), 0.05, up=(0, -1, 0), wheel_r=0.12, mat=DARK, wheel_mat=RED)
    hb = max(ZS + 2 * r for (_, r, _) in pipes)
    L.add_col(n, [L.col_box((-5.0, y - r - 0.05, 0.0), (5.0, y + r + 0.05, ZS + 2 * r + 0.02)) for (y, r, _) in pipes] +
              [L.col_box((0.7, y1 - 0.5, ZS + 2 * r1), (1.5, y1 + 0.5, ZS + r1 + 1.25)),
               L.col_box((-2.68, -1.25, 0.0), (-2.32, 1.55, 0.22)), L.col_box((2.32, -1.25, 0.0), (2.68, 1.55, 0.22))])


# ======================================================================================= PIT LADDER
def caged_flight(n, xk, z0, h, YR, W=0.46, RC=0.36, DC=0.34, top_ext=0.0, open_side=0, mat=PAINT):
    """One caged ladder flight in front of the wall plane y = 0 (climber side -Y). Rails 65 x 12 flat bar at
    xk +- W/2 on the rung line y = YR, 32 mm rungs every 0.3 m, cage hoops (50 x 8 flat bar) from 2.2 m up every
    0.9 m: legs flare from the rails to a semicircle of radius RC centred at (xk, YR - DC); five vertical straps.
    top_ext: rails and cage continue above the flight top (grab rails / cage around the step-off); open_side = +-1:
    above the flight top the cage half on that x side is left out (side-step exit onto a landing)."""
    zt = z0 + h
    for sg in (-1, 1):                              # rails (run on as grab rails)
        n.box((0.012, 0.065, h + top_ext), loc=(xk + sg * W / 2, YR, z0 + (h + top_ext) / 2), mat=mat, bev=0.003)
    for i in range(1, int(round(h / 0.3)) + 1):     # rungs (top rung level with the landing deck)
        n.cyl(0.016, W, M=T(xk, YR, z0 + i * 0.3) @ R(90, 'Y'), mat=BARE, segs=8)
    yc = YR - DC

    def arc_pts(a0, a1, k):
        return [V((xk + RC * math.cos(a), yc - RC * math.sin(a), 0.0)) for a in [a0 + (a1 - a0) * i / k for i in range(k + 1)]]
    legL = [V((xk - W / 2 + 0.004, YR - 0.03, 0.0)), V((xk - RC, yc, 0.0))]
    legR = [V((xk + RC, yc, 0.0)), V((xk + W / 2 - 0.004, YR - 0.03, 0.0))]
    full = legL + arc_pts(PI, 0.0, 12)[1:-1] + legR
    half = {1: arc_pts(PI / 2, 0.0, 6)[:-1] + legR, -1: legL + arc_pts(PI, PI / 2, 6)[1:]}
    zs = [z0 + 2.2 + 0.9 * i for i in range(int((h + top_ext - 2.2) / 0.9) + 1)]
    if top_ext > 0.0 and zs and zs[-1] < zt + top_ext - 0.2: zs.append(zt + top_ext - 0.03)
    for z in zs:
        path = full if (z <= zt + 0.05 or not open_side) else half[-open_side]
        n.sweep([p + V((0, 0, z)) for p in path], rect_profile(0.05, 0.008), mat=mat, caps=True, up=(0, 0, 1))
    if zs:                                          # vertical straps outside the hoops
        for a in (0.1, 0.3, 0.5, 0.7, 0.9):
            ang = PI * a
            side = 1 if math.cos(ang) > 0.05 else (-1 if math.cos(ang) < -0.05 else 0)
            ztop = zs[-1] if (not open_side or side != open_side) else max(z for z in zs if z <= zt + 0.05)
            if ztop - zs[0] < 0.1: continue
            pos = V((xk + (RC + 0.008) * math.cos(ang), yc - (RC + 0.008) * math.sin(ang), (zs[0] + ztop) / 2))
            n.box((0.05, 0.008, ztop - zs[0] + 0.05), M=T(pos) @ Matrix.Rotation(-ang + PI / 2, 4, 'Z'), mat=mat, bev=0.0, sl=None)
    return zs


def ladder_bracket(n, x, z, YR):
    """Stand-off bracket from the wall plane to a rail; clamp plate where it meets a joint rib face (0.33 m)."""
    L_ = -YR - 0.033
    n.box((0.05, L_, 0.05), loc=(x, -L_ / 2, z), mat=DARK, bev=0.004)
    n.box((0.14, 0.012, 0.16), loc=(x, -0.336, z), mat=DARK, bev=0.003)
    n.bolts([face_frame(V((x + dx, -0.342, z + dz)), (0, -1, 0)) for dx in (-0.045, 0.045) for dz in (-0.055, 0.055)], size=0.012, washer=False)
    n.box((0.1, 0.012, 0.1), loc=(x, YR + 0.039, z), mat=DARK, bev=0.002)


@piece(ao=1.0, wall=True)
def pit_ladder_24m(n):
    """Caged maintenance ladder for the 24 m pit wall: four 6 m flights offset left / right, side-step rest
    landings at 6, 12 and 18 m and a head landing at 24 m (catwalk deck level) whose outer end (local +X) is open
    for a catwalk / rail gate. Bolts to a wall face at three z = 0 and stands in front of it to z = 1.5; 2.0 m wide,
    so it fits a hall wall joint rib (rungs 0.72 m out clear the 0.48 m plinth, the rib core and the belt girder).
    Origin = wall face at floor level, centred."""
    YR, XS = -0.72, 0.42
    W, RC, DC = 0.46, 0.36, 0.34
    XO = 1.0                                        # landing outer edge |x|
    Y0, Y1 = -0.36, -1.5                            # landing deck back / front edge
    fx = [XS if j % 2 == 0 else -XS for j in range(4)]
    cols = []
    for j in range(4):
        z0 = 6.0 * j
        # the flight arriving at a landing carries its grab rails + half cage 1.1 m above it, open toward the deck
        caged_flight(n, fx[j], z0, 6.0, YR, W, RC, DC, top_ext=1.1, open_side=(-1 if fx[j] > 0 else 1))
        for z in (z0 + 0.9, z0 + 2.9, z0 + 4.6):
            for sg in (-1, 1):
                ladder_bracket(n, fx[j] + sg * W / 2, z, YR)
        cols.append(L.col_box((fx[j] - RC - 0.04, YR - DC - RC - 0.04, z0), (fx[j] + RC + 0.04, YR + 0.04, z0 + 7.1)))
    for sg in (-1, 1):                              # foot plates
        n.box((0.16, 0.16, 0.012), loc=(fx[0] + sg * W / 2, YR, 0.006), mat=DARK, bev=0.0, sl=None)
        n.bolts([frame(V((fx[0] + sg * W / 2 + dx, YR + dy, 0.012)), (0, 0, 1)) for dx in (-0.05, 0.05) for dy in (-0.05, 0.05)], size=0.012, washer=False)
    for k in range(1, 5):                           # landings: 6 / 12 / 18 rest, 24 head
        z = 6.0 * k
        arr = fx[k - 1]                             # arriving flight x
        sgn = -1 if arr > 0 else 1                  # deck side
        xi = arr + sgn * (RC + 0.02)                # inner edge beside the arriving cage
        xo = sgn * XO
        x0, x1 = min(xi, xo), max(xi, xo)
        head = k == 4
        n.plate([(x0, Y1), (x1, Y1), (x1, Y0), (x0, Y0)], 0.03, M=T(0, 0, z - 0.03), mat=GRATE, bev=0.0, sl=None)
        fr = [V((x0, Y0, z - 0.045)), V((x0, Y1, z - 0.045)), V((x1, Y1, z - 0.045)), V((x1, Y0, z - 0.045))]
        n.sweep(fr + [fr[0]], rect_profile(0.09, 0.06), mat=DARK, caps=False, up=(0, 0, 1))
        n.box((x1 - x0, 0.1, 0.12), loc=((x0 + x1) / 2, Y0 - 0.05, z - 0.15), mat=DARK, bev=0.006)      # back beam
        for xx in (x0 + 0.08, x1 - 0.08):           # beam stand-offs + knee braces to the wall
            n.box((0.06, -Y0, 0.08), loc=(xx, Y0 / 2, z - 0.15), mat=DARK, bev=0.0, sl=None)
            n.sweep([V((xx, -0.3, z - 1.15)), V((xx, Y1 + 0.1, z - 0.07))], rect_profile(0.06, 0.06), mat=DARK, caps=True)
            n.box((0.16, 0.012, 0.22), loc=(xx, -0.336, z - 1.15), mat=DARK, bev=0.003)
            n.box((0.05, 0.336, 0.05), loc=(xx, -0.168, z - 1.15), mat=DARK, bev=0.0, sl=None)
        # kick plates + railing: front always, outer end except on the head landing (catwalk joins there)
        pf = [V((xi, Y1 + 0.03, z)), V((xo - sgn * 0.03, Y1 + 0.03, z))]
        rail = pf + ([V((xo - sgn * 0.03, Y0 - 0.02, z))] if not head else [])
        railing(n, rail, h=1.1, post_dx=0.9, mat=HAZ, r=0.022, kick=True, posts_mat=PAINT)
        if head:                                    # safety chain across the open end until a catwalk is fitted
            a_ = V((xo - sgn * 0.03, Y1 + 0.03, z + 0.95)); b_ = V((xo - sgn * 0.03, Y0 - 0.02, z + 0.95))
            n.cyl(0.022, 1.1, M=T(b_.x, b_.y, z + 0.55), mat=PAINT, segs=8)
            ch = catenary(a_, b_, 0.12, 16)
            lk = md_link((b_ - a_).length / 16, 0.028, 0.009, 8, 4)
            for i in range(len(ch) - 1):
                p, q = ch[i], ch[i + 1]
                n.hardware(lk, HAZ, link_frame((p + q) / 2, q - p, (0, 0, 1) if i % 2 else (1, 0, 0)))
        # landing number facing the hall, lamp on the outer post
        xm = (x0 + x1) / 2
        label(n, str(k) if k < 4 else '24', face_frame(V((xm, Y1 + 0.005, z + 0.99)), (0, -1, 0)), h=0.13, mat=HAZ, plate_mat=DARK, pad=0.03)
        lx = xo - sgn * 0.03
        n.box((0.1, 0.1, 0.13), loc=(lx, Y1 + 0.03, z + 1.165), mat=DARK, bev=0.01)
        n.box((0.075, 0.012, 0.08), loc=(lx, Y1 - 0.026, z + 1.165), mat=WHITE, bev=0.0, sl=None)
        n.box((0.09, 0.03, 0.014), loc=(lx, Y1 - 0.03, z + 1.237), mat=DARK, bev=0.0, sl=None)
        cols.append(L.col_box((x0, Y1, z - 0.2), (x1, Y0, z)))
        cols.append(L.col_box((x0, Y1, z), (x1, Y1 + 0.08, z + 1.12)))
        if not head: cols.append(L.col_box((min(xo, xo - sgn * 0.08), Y1, z), (max(xo, xo - sgn * 0.08), Y0, z + 1.12)))
    L.add_col(n, cols)


# ======================================================================================= PUMP SKID
@piece(ao=0.9)
def pump_skid(n):
    """Pump skid 3.0 x 2.0 m: channel base with chequer deck and lifting lugs, finned electric motor, coupling guard,
    end-suction centrifugal pump; suction drops through the deck, discharge rises through check + gate valve and
    turns down into the floor behind the skid; local control station with lamps. ~2.4 m tall."""
    for sy in (-1, 1):                              # base frame
        n.box((3.0, 0.12, 0.22), loc=(0, sy * 0.92, 0.11), mat=DARK, bev=0.01)
    for x in (-1.44, -0.1, 1.2):
        n.box((0.12, 1.72, 0.2), loc=(x, 0, 0.1), mat=DARK, bev=0.008)
    n.box((2.96, 1.96, 0.012), loc=(0, 0, 0.226), mat=DIAMOND, bev=0.0, sl=None, dens=0.6)
    for sx in (-1, 1):                              # lifting lugs
        for sy in (-1, 1):
            xl = sx * 1.32
            n.plate(convex_hull_2d([(xl - 0.1, 0.1), (xl + 0.1, 0.1)] + circle_pts(0.08, 12, xl, 0.26)), 0.03, M=PXZ(sy * 0.98 + (0.03 if sy > 0 else 0.0)),
                    mat=HAZ, bev=0.004, holes=[circle_pts(0.035, 10, xl, 0.26)])
    ZC = 0.78                                       # shaft height
    # motor (-X)
    n.cyl(0.36, 0.92, M=T(-0.72, 0, ZC) @ R(90, 'Y'), mat=PAINT, segs=36)
    for k in range(14):
        n.hardware(md_tube(0.39, 0.35, 0.022, segs=36), PAINT, T(-1.1 + k * 0.058, 0, ZC) @ R(90, 'Y'))
    for x in (-1.2, -0.24):
        n.cyl(0.34, 0.08, M=T(x, 0, ZC) @ R(90, 'Y'), mat=DARK, segs=32, chamfer=0.02)
    n.lathe([(0.0, 0.0), (0.33, 0.0), (0.34, 0.06), (0.3, 0.22), (0.16, 0.3), (0.0, 0.31)], M=T(-1.24, 0, ZC) @ R(-90, 'Y'), mat=PAINT, segs=32)   # fan cowl
    for k in range(4):
        n.hardware(md_tube(0.08 + k * 0.06, 0.065 + k * 0.06, 0.012, segs=24), DARK, T(-1.56, 0, ZC) @ R(90, 'Y'))
    for sy in (-1, 1):
        n.box((0.8, 0.1, ZC - 0.25), loc=(-0.72, sy * 0.24, 0.232 + (ZC - 0.25) / 2 - 0.02), mat=DARK, bev=0.01)
    n.box((0.32, 0.28, 0.22), loc=(-0.6, 0.0, ZC + 0.47), mat=PAINT, bev=0.015)                    # terminal box
    hose(n, [(-0.6, 0.15, ZC + 0.47), (-0.6, 0.45, ZC + 0.4), (-0.75, 0.8, 0.4), (-0.9, 1.15, 0.05), (-1.1, 1.6, 0.03)], r=0.035)
    label(n, 'P4', face_frame(V((-0.72, -0.37, ZC + 0.05)), (0, -1, 0)), h=0.13, mat=HAZ, plate_mat=DARK, pad=0.03)
    # coupling guard + bearing frame
    n.box((0.4, 0.44, 0.46), loc=(-0.02, 0, ZC + 0.02), mat=HAZ, bev=0.04)
    n.cyl(0.16, 0.42, M=T(0.39, 0, ZC) @ R(90, 'Y'), mat=DARK, segs=20, chamfer=0.01)
    n.box((0.36, 0.4, ZC - 0.25), loc=(0.39, 0, 0.232 + (ZC - 0.25) / 2), mat=DARK, bev=0.01)
    # volute casing (spiral radius growth) + feet
    vol = md_cyl(1.0, 0.3, segs=40, chamfer=0.03)
    vol.deform(lambda p: V((p.x * (0.34 + 0.09 * ((math.atan2(p.y, p.x) + PI) / TAU)), p.y * (0.34 + 0.09 * ((math.atan2(p.y, p.x) + PI) / TAU)), p.z)))
    n.add(vol.xf(T(0.92, 0, ZC) @ R(90, 'Y') @ R(90, 'Z')), PAINT, bev=0.0)
    n.box((0.3, 0.5, ZC - 0.45), loc=(0.92, 0, 0.232 + (ZC - 0.45) / 2), mat=DARK, bev=0.01)
    # suction: axial inlet -> flange -> elbow down through the deck
    pipe_run(n, [(1.07, 0, ZC), (1.36, 0, ZC), (1.36, 0, -0.05)], r=0.13, mat=PAINT, flanges=True, sides=20)
    MM.gate_valve(n, V((1.36, 0, 0.5)), (0, 0, 1), 0.13, up=(1, 0, 0), wheel_r=0.2, mat=PAINT, wheel_mat=RED)
    # discharge: up from the volute top, check valve, gate valve, elbow back and down into the floor
    xd, yd = 0.92, -0.2
    pipe_run(n, [(xd, yd, ZC + 0.3), (xd, yd, 2.15), (xd, 0.85, 2.15), (xd, 0.85, -0.05)], r=0.11, mat=PAINT, flanges=True, sides=18)
    n.cyl(0.19, 0.32, M=T(xd, yd, 1.3), mat=DARK, segs=20, chamfer=0.02)                           # check valve body
    n.box((0.2, 0.14, 0.2), loc=(xd, yd - 0.17, 1.3), mat=DARK, bev=0.015)
    MM.gate_valve(n, V((xd, yd, 1.75)), (0, 0, 1), 0.11, up=(0, -1, 0), wheel_r=0.22, mat=PAINT, wheel_mat=RED)
    MM.gauge(n, V((xd - 0.17, yd - 0.05, 1.02)), (0, -1, 0), r=0.07, stem=0.05)
    n.cyl(0.015, 0.1, M=T(xd - 0.1, yd, 1.02) @ R(90, 'Y'), mat=BARE, segs=8)
    # local control station
    n.box((0.08, 0.08, 1.3), loc=(-1.3, -0.84, 0.88), mat=PAINT, bev=0.006)
    n.box((0.38, 0.2, 0.46), loc=(-1.3, -0.82, 1.4), mat=PAINT, bev=0.015)
    for k, m in enumerate((REDL, AMBER, WHITE)):
        n.cyl(0.028, 0.03, M=face_frame(V((-1.42 + k * 0.12, -0.93, 1.52)), (0, -1, 0)), mat=m, segs=12)
    n.cyl(0.05, 0.04, M=face_frame(V((-1.3, -0.93, 1.32)), (0, -1, 0)), mat=RED, segs=16, chamfer=0.01)                    # e-stop
    n.box((0.06, 0.01, 0.06), loc=(-1.18, -0.925, 1.32), mat=HAZ, bev=0.0, sl=None)
    hose(n, [(-1.3, -0.82, 1.17), (-1.3, -0.82, 0.3), (-1.25, -0.5, 0.25), (-0.8, 0.2, 0.25)], r=0.02)
    L.add_col(n, [L.col_box((-1.5, -1.0, 0.0), (1.5, 1.0, 0.24)),
                  L.col_box((-1.6, -0.42, 0.24), (1.12, 0.42, ZC + 0.6)),
                  L.col_box((xd - 0.3, yd - 0.3, ZC + 0.3), (xd + 0.3, 1.0, 2.3)),
                  L.col_box((1.2, -0.22, 0.24), (1.6, 0.22, ZC + 0.18)),
                  L.col_box((-1.5, -0.95, 0.24), (-1.1, -0.7, 1.65))])


# ======================================================================================= DEBRIS SCATTER
@piece(ao=0.6)
def debris_scatter_4m(n):
    """Fall-out scattered over ~4 x 4 m: bent and crumpled plates, a broken grating panel propped on a torn I-beam,
    two heavy chains lying loose, a crushed pipe stub, loose bolts."""
    rnd = random.Random(12)
    bent_sheet(n, 1.3, 0.85, 0.012, T(-1.0, 0.9, 0.012) @ R(25, 'Z'), PAINT, 3, fold=math.radians(32), ribs=2, rib_mat=PAINT, rnd=rnd)
    bent_sheet(n, 0.95, 0.6, 0.012, T(1.2, 1.1, 0.012) @ R(-40, 'Z'), RUST, 5, fold=math.radians(48), rnd=rnd)
    bent_sheet(n, 1.5, 0.5, 0.012, T(0.9, -1.3, 0.012) @ R(70, 'Z'), HAZ, 7, fold=math.radians(20), rnd=rnd)
    bent_sheet(n, 0.7, 0.55, 0.01, T(-1.5, -1.0, 0.01) @ R(-15, 'Z'), DARK, 9, fold=0.0, crush=0.03, rnd=rnd)
    # torn I-beam lying across, grating panel propped on it
    Mb = T(-0.1, 0.05, 0.0) @ R(-20, 'Z')
    for (sx, sy, sz, z) in ((1.8, 0.22, 0.02, 0.01), (1.8, 0.22, 0.02, 0.29), (1.8, 0.016, 0.28, 0.15)):
        bx = md_box((sx, sy, sz), sl=None, dens=0.1).xf(T(0, 0, z))
        bx.deform(lambda p: V((p.x, p.y + 0.08 * smooth01((p.x - 0.5) / 0.4) * (p.z / 0.3), p.z - 0.04 * smooth01((p.x - 0.5) / 0.4) * (p.z / 0.3))))
        n.add(bx.xf(Mb), RUST, bev=0.0)
    gp = [(-0.8, -0.5), (0.55, -0.5), (0.62, -0.32), (0.74, -0.38), (0.8, -0.12), (0.8, 0.5), (-0.8, 0.5)]
    tg = math.degrees(math.asin(0.29 / 1.0))        # propped: -y edge on the floor, +y edge on the beam's top flange
    Mg = Mb @ T(-0.25, -0.5, 0.163) @ R(tg, 'X')
    g = md_plate(gp, 0.03, None, dens=0.1, center=True)
    gfn = lambda p: MP.bend_arc(V((p.x, p.y, p.z + 0.008 * math.sin(p.x * 7) * math.cos(p.y * 5))), math.radians(12), 0.25, V((0.3, -0.5, 0)), V((0.25, 1.0, 0)).normalized())
    n.add(g.deform(gfn).xf(Mg), GRATE, bev=0.0)
    edge = [V((-0.8, -0.5, 0)), V((-0.8, 0.5, 0)), V((0.8, 0.5, 0)), V((0.8, -0.12, 0))]
    n.sweep([Mg @ gfn(p) for p in edge], rect_profile(0.035, 0.045), mat=DARK, caps=True)
    n.sweep([Mg @ gfn(p) for p in (V((-0.8, -0.5, 0)), V((0.55, -0.5, 0)))], rect_profile(0.035, 0.045), mat=DARK, caps=True)
    for k in range(4):                              # torn bearing bars sticking out of the rip
        p = V((0.58 + 0.05 * k, -0.42 + 0.09 * k, 0.0))
        q = p + V((0.12 + 0.05 * rnd.random(), -0.03 + 0.06 * rnd.random(), 0.02 * k))
        n.sweep([Mg @ gfn(p), Mg @ gfn(q)], rect_profile(0.006, 0.03), mat=DARK, caps=True)
    # chains lying loose: one snaking along the back, one coiled with a tail
    lying_chain(n, [(-1.85, 1.55), (-1.3, 1.25), (-0.7, 1.45), (-0.15, 1.15), (0.35, 1.35), (0.7, 1.0)], rnd=rnd)
    coil = [(1.45 + (0.42 - 0.27 * k / 21) * math.cos(-k * 0.6), 0.25 + (0.42 - 0.27 * k / 21) * math.sin(-k * 0.6)) for k in range(22)]
    lying_chain(n, [(1.95, 0.95)] + coil, rnd=rnd, mat=DARK)
    # fallen handrail section (from the catwalks above): two posts + top / mid rail, kinked, lying on its side
    Mr = T(-1.15, -1.55, 0.03) @ R(12, 'Z')
    for (y_, r_) in ((0.0, 0.024), (0.55, 0.02), (1.1, 0.026)):
        pts = [V((-0.85, y_, 0.0)), V((0.1, y_ + 0.06 * (y_ / 1.1), 0.0)), V((0.9, y_ - 0.25 + 0.35 * (y_ / 1.1), 0.0))]
        if y_ == 0.0: pts = pts[:2]
        n.sweep([Mr @ q for q in pipe_corners(pts, 0.12)], circle_profile(r_, 8), mat=HAZ, caps=True)
    for x_, top in ((-0.85, 1.1), (0.1, 1.16)):
        n.sweep([Mr @ V((x_, 0.0, 0.0)), Mr @ V((x_ + (0.0 if x_ < 0 else 0.0), top, 0.0))], circle_profile(0.022, 8), mat=PAINT, caps=True)
    n.box((0.15, 0.012, 0.15), M=Mr @ T(-0.85, -0.04, 0.0) @ R(90, 'X'), mat=DARK, bev=0.0, sl=None)
    for _ in range(9):                              # slag lumps knocked off the heaps
        x, y = rnd.uniform(-1.8, 1.8), rnd.uniform(-1.6, 1.6)
        sz = rnd.uniform(0.06, 0.18)
        n.add(md_rock(rnd, sz, sz * 0.8, sz * 0.6).xf(T(x, y, sz * 0.2) @ R(rnd.uniform(0, 360), 'Z')), DARK if rnd.random() < 0.6 else RUST, bev=0.0)
    MP.wreck_pipe(n, [(1.9, -0.9, 0.1), (1.3, -0.55, 0.12), (0.8, -0.65, 0.1)], 0.1, DARK, sides=14, crush=0.6)
    for _ in range(16):
        n.hardware(md_bolt(rnd.uniform(0.016, 0.03), rnd.random() < 0.5, length=rnd.uniform(0.02, 0.07)), BARE,
                   T(rnd.uniform(-1.9, 1.9), rnd.uniform(-1.8, 1.8), 0.014) @ R(rnd.uniform(70, 110), 'X') @ R(rnd.uniform(0, 360), 'Y'))
    L.add_col(n, [L.col_box((-0.9, -0.15, 0.0), (0.9, 0.15, 0.32), M=Mb),
                  L.col_box((-0.8, -0.5, -0.03), (0.8, 0.5, 0.05), M=Mg)])


# ======================================================================================= CABLE DRAPE
@piece(ao=0.8)
def cable_drape_pit_8m(n):
    """Heavy power cables slung over two cable trestles 8 m apart (x = +-4, saddle tops 2.6 m): four cables sag to
    ~0.6-0.9 m mid-span, run over the saddles and down to the floor, tails lying 1.7 m beyond each trestle; straps,
    hazard tape, tags, a junction box. Origin = floor centre, span along three X."""
    rnd = random.Random(15)
    HT, RS = 2.6, 0.45                              # saddle top height, saddle radius
    for s in (-1, 1):
        x = s * 4.0
        n.box((0.16, 0.16, HT - 0.35), loc=(x, 0, (HT - 0.35) / 2), mat=PAINT, bev=0.012)
        n.add(md_tube(0.125, 0.105, 0.45, segs=4).xf(T(x, 0, 1.6) @ R(45, 'Z')), HAZ, bev=0.0)
        n.box((0.5, 0.5, 0.025), loc=(x, 0, 0.0125), mat=DARK, bev=0.006)
        for (dx, dy) in ((0.08, 0), (-0.08, 0), (0, 0.08), (0, -0.08)):
            n.plate([(0.0, 0.0), (0.16, 0.0), (0.0, 0.32)], 0.014, M=frame(V((x + dx, dy, 0.025)), V((dy, -dx, 0)).normalized(), V((dx, dy, 0)).normalized()) @ T(0, 0, -0.007),
                    mat=PAINT, bev=0.0, sl=None)
        n.bolts([frame(V((x + dx, dy, 0.025)), (0, 0, 1)) for dx in (-0.19, 0.19) for dy in (-0.19, 0.19)], size=0.018)
        # saddle: U-channel arc over the post, arms down to the post
        arc = [V((x + RS * math.cos(a), 0.0, HT - RS + RS * math.sin(a))) for a in [math.radians(20 + 140 * k / 14) for k in range(15)]]
        for sy in (-1, 1):
            n.sweep([p + V((0, sy * 0.33, 0.03)) for p in arc], rect_profile(0.012, 0.1), mat=DARK, caps=True, up=(0, 1, 0))
        n.sweep(arc, rect_profile(0.66, 0.014), mat=DARK, caps=True, up=(0, 1, 0))
        for a in (40, 140):
            p = V((x + RS * math.cos(math.radians(a)), 0, HT - RS + RS * math.sin(math.radians(a))))
            n.sweep([p - V((0, 0, 0.01)), V((x, 0, HT - 0.4))], rect_profile(0.06, 0.06), mat=DARK, caps=True)
        n.box((0.24, 0.24, 0.1), loc=(x, 0, HT - 0.38), mat=DARK, bev=0.01)
    n.box((0.34, 0.2, 0.44), loc=(-4.0, -0.18, 1.15), mat=PAINT, bev=0.015)                    # junction box on the left post
    n.box((0.3, 0.01, 0.38), loc=(-4.0, -0.285, 1.15), mat=DARK, bev=0.0, sl=None)
    label(n, 'C9', face_frame(V((-4.0, -0.291, 1.22)), (0, -1, 0)), h=0.1, mat=HAZ)
    cables = [(-0.21, 0.05, 0.62), (-0.07, 0.04, 0.85), (0.07, 0.055, 0.72), (0.21, 0.035, 0.95)]
    paths = []
    for i, (y, r, zmid) in enumerate(cables):
        over = lambda sgn: [V((sgn * 4.0 + RS * math.cos(math.radians(a)), y, HT - RS + (RS + r) * math.sin(math.radians(a)) + 0.03))
                            for a in ((150, 120, 90, 60, 35) if sgn < 0 else (145, 120, 90, 60, 30))]
        lt = [V((-5.8, y + 0.05 * i, r)), V((-5.3, y + 0.03 * i, r + 0.005)), V((-4.85, y, 0.5)), V((-4.62, y, 1.6))]
        left = over(-1); right = over(1)
        sag = catenary(left[-1], right[0], max(0.2, (left[-1].z - zmid)), 18)[1:-1]
        rt_ = [V((4.62, y, 1.6)), V((4.85, y, 0.5)), V((5.3, y - 0.03 * i, r + 0.005)), V((5.8, y - 0.05 * i, r))]
        path = spline(lt, 4)[:-1] + spline([lt[-1]] + left, 3)[:-1] + left[-1:] + sag + right + spline([right[-1]] + rt_, 4)[1:]
        n.sweep(path, circle_profile(r, 10), mat=RUB, caps=True)
        paths.append(path)
        if i in (0, 2):                             # hazard tape bands
            for t in (0.3, 0.5, 0.7):
                q = path[int(len(path) * t)]
                q2 = path[int(len(path) * t) + 1]
                n.add(md_tube(r + 0.006, r - 0.004, 0.08, segs=12).xf(frame(q, q2 - q)), HAZ, bev=0.0)
    for s in (-1, 1):                               # straps over the bundle on each saddle
        x = s * 4.0
        strap = [V((x, -0.3, HT + 0.03)), V((x, -0.28, HT + 0.12)), V((x, 0.0, HT + 0.15)), V((x, 0.28, HT + 0.12)), V((x, 0.3, HT + 0.03))]
        n.sweep(spline(strap, 3), rect_profile(0.05, 0.006), mat=BARE, caps=True, up=(1, 0, 0))
    for k in range(3):                              # cable tags hanging off the cables
        x = -1.5 + 1.5 * k
        y, r, zmid = cables[k]
        q = min(paths[k], key=lambda p: abs(p.x - x))
        n.box((0.004, 0.004, 0.06), loc=(q.x, q.y, q.z - r - 0.03), mat=BARE, bev=0.0, sl=None)
        n.box((0.07, 0.004, 0.1), loc=(q.x, q.y, q.z - r - 0.11), rot=(0, 0, 15), mat=HAZ, bev=0.0, sl=None)
    L.add_col(n, [L.col_box((-4.33, -0.36, 0.0), (-3.67, 0.36, HT + 0.18)), L.col_box((3.67, -0.36, 0.0), (4.33, 0.36, HT + 0.18))])


# ======================================================================================= SLAG CHANNELS
MOLTEN = 'M_Molten'        # engine material made for these runners (drifting crust over glow); not in the DESIGN.md table
CH_PROFILE = [(-0.925, 0.0), (0.925, 0.0), (0.885, 0.6), (0.675, 0.6), (0.6, 0.16), (-0.6, 0.16), (-0.675, 0.6), (-0.885, 0.6)]
CH_MELT = 0.45             # melt surface (as Graybox pit_slag_channel_10m)


def crust_box(n, size, loc, rnd, mat=RUST, amp=0.03, dens=0.11):
    """Subdivided box whose top is roughened into frozen spatter / crust (closed, so it never shows a gap)."""
    ph = [rnd.uniform(0, TAU) for _ in range(4)]
    hz = size[2] / 2

    def fn(p):
        if p.z < hz - 1e-4: return p
        w = (math.sin(p.x * 23 + ph[0]) * math.cos(p.y * 7.3 + ph[1]) + 0.6 * math.sin(p.y * 17.0 + p.x * 9 + ph[2])
             + 0.4 * math.sin(p.y * 41 + ph[3]))
        return V((p.x, p.y, p.z + amp * (0.5 + 0.35 * w)))
    n.box(size, loc=loc, mat=mat, bev=0.0, dens=dens, deform=fn, sl=None)


def overflow_tongue(n, pts, sx, w=0.11):
    """Frozen slag overflow running down an outside face (pts from the lip down to the floor) + puddle at its foot."""
    n.sweep([V(p) for p in pts], [(0.0, -w), (0.025, -w * 0.64), (0.035, 0.0), (0.025, w * 0.64), (0.0, w)], mat=DARK, caps=True,
            up=(sx, 0, 0), scale=lambda t: 0.8 + 0.6 * t)
    e = V(pts[-1])
    n.plate([(0.3 * math.cos(a) * (0.8 + 0.2 * math.sin(3 * a)), 0.2 * math.sin(a)) for a in [TAU * i / 12 for i in range(12)]], 0.02,
            M=T(e.x + sx * 0.18, e.y - 0.01, 0.0), mat=DARK, bev=0.008, sl=None)


def channel_section(n, y0, ln, rnd, end_flanges=(True, True)):
    """One cast trough run from Blender y0 toward -Y, ln long: 2.5 m bolted sections, ribs, crusted rims, melt."""
    nsec = max(1, int(round(ln / 2.5)))
    sl_ = ln / nsec
    bv = 0.012                                       # the bevel grows the plate by bv: keep the run ends exact (no
    for k in range(nsec):                            # coplanar overlap / z-fight between chained segments) and y >= 0
        ya = y0 - k * sl_
        a_ = bv if k == 0 else 0.0
        b_ = bv if k == nsec - 1 else 0.0
        n.plate(CH_PROFILE, sl_ - a_ - b_, M=T(0, 0, bv) @ PXZ(ya - a_), mat=DARK, bev=bv, dens=0.65)
        for sx in (-1, 1):
            crust_box(n, (0.34, sl_ - 0.01, 0.06), (sx * 0.8, ya - sl_ / 2, 0.63), rnd)            # crusted rim caps
            for j in range(1, 4):                                                                     # cast ribs
                yr = ya - sl_ * j / 4
                rib = [(0.9, 0.0), (1.02, 0.0), (1.02, 0.1), (0.905, 0.5)]
                n.plate([(sx * x, z) for (x, z) in rib], 0.04, M=PXZ(yr + 0.02), mat=DARK, bev=0.006)
            n.box((0.17, sl_ - 0.03, 0.035), loc=(sx * 1.01, ya - sl_ / 2, 0.0255), mat=DARK, bev=0.008)  # footing flange
            n.bolts([frame((sx * 1.04, ya - sl_ * 0.5, 0.043), (0, 0, 1))], size=0.024, mat=DARK)  # anchor bolt
    # bolted joint flanges (half flanges at the run ends so neighbouring segments complete them)
    for k in range(nsec + 1):
        yj = y0 - k * sl_
        first, last = k == 0, k == nsec
        if (first and not end_flanges[0]) or (last and not end_flanges[1]): continue
        t = 0.02 if (first or last) else 0.05
        yc = yj - 0.015 if first else (yj + 0.015 if last else yj)       # end halves inset by their 5 mm bevel
        for sx in (-1, 1):
            fl = [(0.905, 0.005), (1.05, 0.005), (1.0, 0.62), (0.88, 0.62)]
            n.plate([(sx * x, z) for (x, z) in fl], t, M=PXZ(yc + t / 2), mat=DARK, bev=0.005)
            for z in (0.18, 0.46):
                for side in ((1,) if first else (-1,) if last else (-1, 1)):
                    n.bolts([frame((sx * (0.97 - 0.06 * z), yc - side * t / 2, z), (0, -side, 0))], size=0.026, mat=DARK)
    # melt (engine M_Molten: world-space drifting crust, so tiles never show a seam) + frozen skull beads on the walls
    n.box((1.31, ln, 0.06), loc=(0, y0 - ln / 2, CH_MELT - 0.03), mat=MOLTEN, bev=0.0, sl=None)
    for sx in (-1, 1):
        ph = rnd.uniform(0, TAU)
        path = [V((sx * 0.632, y0 - ln * i / 40, CH_MELT + 0.004)) for i in range(41)]
        n.sweep(path, [(0.0, -0.035), (0.03, -0.022), (0.042, 0.0), (0.03, 0.022), (0.0, 0.035)], mat=DARK, caps=True,
                up=(0, 0, 1), scale=lambda t, ph=ph: 0.75 + 0.35 * math.sin(t * 37 + ph) * math.sin(t * 11 + ph * 2))
    # (no one-off spills on the tiled segment: 14 identical tiles would repeat them every 10 m)


@piece(ao=0.8, extras={'tile': 'channel', 'melt_y': CH_MELT})
def pit_slag_channel_10m(n):
    """Replaces Graybox pit_slag_channel_10m one-for-one: origin at one END on the channel axis at floor level, 10 m
    along +Z, open ends, so runs chain end to end. Four bolted 2.5 m cast-steel trough sections (outer 1.85 m,
    inner 1.35 m, walls 0.6 m, crusted rims to ~0.7 m), cast ribs, footing flanges, melt surface at 0.45 m (M_Molten),
    frozen skull beads along the walls."""
    rnd = random.Random(61)
    channel_section(n, 0.0, 10.0, rnd)
    L.add_col(n, [L.col_box((-0.98, -10.0, 0.0), (-0.62, 0.0, 0.7)), L.col_box((0.62, -10.0, 0.0), (0.98, 0.0, 0.7)),
                  L.col_box((-0.62, -10.0, 0.0), (0.62, 0.0, CH_MELT))])


@piece(ao=1.0, extras={'tile': 'channel'})
def pit_slag_channel_junction(n):
    """Cast distribution box for a channel T: origin at the junction centre (floor), 3.0 x 3.0 m, melt at 0.74 m so
    the overlapping straight-segment walls are submerged. Open (weir + glowing cascade into the channel) on local
    -Z, +Z and +X, closed on -X. Place it over the crossing point of two pit_slag_channel_10m runs."""
    rnd = random.Random(62)
    hw, wt, top, melt = 1.5, 0.26, 0.98, 0.74
    sides = {'pY': (0, 1), 'nY': (0, -1), 'pX': (1, 0), 'nX': (-1, 0)}       # outward directions (Blender; -Y = three +Z)
    open_ = {'pY', 'nY', 'pX'}                                                 # three -Z, +Z, +X open; three -X closed
    for key, (ux, uy) in sides.items():
        # wall slab along the side (Blender coords), with a weir notch on open sides
        if ux == 0:
            yc = uy * (hw - wt / 2)
            if key in open_:
                for sx in (-1, 1):
                    n.box((hw - 0.675, wt, top), loc=(sx * (0.675 + (hw - 0.675) / 2), yc, top / 2), mat=DARK, bev=0.02)
                n.box((1.35, wt, melt), loc=(0, yc, melt / 2), mat=DARK, bev=0.0, sl=None)          # weir body
            else:
                n.box((2 * hw, wt, top), loc=(0, yc, top / 2), mat=DARK, bev=0.02)
        else:
            xc = ux * (hw - wt / 2)
            if key in open_:
                for sy in (-1, 1):
                    n.box((wt, hw - 0.675, top), loc=(xc, sy * (0.675 + (hw - 0.675) / 2), top / 2), mat=DARK, bev=0.02)
                n.box((wt, 1.35, melt), loc=(xc, 0, melt / 2), mat=DARK, bev=0.0, sl=None)
            else:
                n.box((wt, 2 * hw - 2 * wt, top), loc=(xc, 0, top / 2), mat=DARK, bev=0.02)
        if key in open_:            # glowing cascade over the weir down to the channel melt, frozen lips at its sides
            d = V((ux, uy, 0)); s_ = V((-uy, ux, 0))
            pts = [(hw - wt - 0.02, melt + 0.002), (hw + 0.02, melt - 0.01), (hw + 0.22, melt - 0.12), (hw + 0.55, CH_MELT + 0.006)]
            md = MD()
            rows = [[md.vert(tuple(d * r + s_ * (k * 0.66) + V((0, 0, z)))) for k in (-1, 1)] for (r, z) in pts]
            for i in range(len(rows) - 1):
                a, b = rows[i], rows[i + 1]
                md.face([a[0], b[0], b[1], a[1]])                                   # d x s_ = +Z: faces up
            n.add(md, MOLTEN, bev=0.0)
            for k in (-1, 1):
                path = [d * r + s_ * (k * 0.655) + V((0, 0, z + 0.01)) for (r, z) in pts]
                n.sweep(path, circle_profile(0.03, 6), mat=DARK, caps=True)
    # interior melt pool, corner posts, crusted rim, ribs, lifting lugs
    n.box((2 * (hw - wt) + 0.02, 2 * (hw - wt) + 0.02, 0.24), loc=(0, 0, melt - 0.12), mat=MOLTEN, bev=0.0, sl=None)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.box((0.34, 0.34, top + 0.08), loc=(sx * (hw - 0.12), sy * (hw - 0.12), (top + 0.08) / 2), mat=DARK, bev=0.025)
            n.cyl(0.05, 0.12, M=T(sx * (hw - 0.12), sy * (hw - 0.12), top + 0.12) @ R(90, 'X'), mat=DARK, segs=12, chamfer=0.01)
    for key, (ux, uy) in sides.items():
        c = V((ux, uy, 0)) * (hw - wt / 2)
        sp = V((-uy, ux, 0))
        for k in ((-1, 1) if key in open_ else (-1, 0, 1)):
            off = 1.06 if key in open_ else 0.75 * k
            p = c + sp * (off * (k if key in open_ else 1)) + V((ux, uy, 0)) * (wt / 2 + 0.06)
            n.box((0.05 if ux == 0 else 0.12, 0.12 if ux == 0 else 0.05, top - 0.1), loc=(p.x, p.y, (top - 0.1) / 2), mat=DARK, bev=0.008)
        if key in open_:
            for sk in (-1, 1):
                q = c + sp * (sk * 1.1)
                crust_box(n, (0.78 if ux == 0 else wt + 0.06, wt + 0.06 if ux == 0 else 0.78, 0.05), (q.x, q.y, top + 0.02), rnd)
        else:
            crust_box(n, (2 * hw - 0.5 if ux == 0 else wt + 0.06, wt + 0.06 if ux == 0 else 2 * hw - 0.5, 0.05), (c.x, c.y, top + 0.02), rnd)
    n.box((2 * hw + 0.3, 2 * hw + 0.3, 0.04), loc=(0, 0, 0.02), mat=DARK, bev=0.01)                       # base plate
    for (yy, w) in ((0.55, 0.12), (-0.7, 0.09)):     # frozen overflows down the closed side (the box has run over)
        overflow_tongue(n, [(-hw + 0.1, yy, top + 0.04), (-hw - 0.03, yy - 0.02, top - 0.1), (-hw - 0.06, yy - 0.05, 0.55),
                            (-hw - 0.1, yy - 0.06, 0.18), (-hw - 0.2, yy - 0.07, 0.05)], -1, w)
    L.add_col(n, [L.col_box((-hw, -hw, 0.0), (hw, hw, top))])


@piece(ao=0.9, extras={'tile': 'channel'})
def pit_slag_channel_end(n):
    """Sluice-gate end for an open channel run: origin on the channel axis at the run end (floor), occupying local
    three z -0.26..0 at floor level (outside the run). Place it at a run's start with the run's yaw, or at a run's far end with
    yaw + 180. Gate plate in guide channels, screw spindle and handwheel on a crossbar, frozen drool."""
    rnd = random.Random(63)
    yb = 0.16                                                      # Blender +Y = three -Z (outside the run)
    n.plate(CH_PROFILE[:2] + [(0.885, 0.6), (-0.885, 0.6)], 0.2, M=PXZ(0.22), mat=DARK, bev=0.015)         # end block
    n.box((1.36, 0.06, 0.9), loc=(0, 0.02, 0.45), mat=RUST, bev=0.006, dens=0.15)                     # gate plate
    for sx in (-1, 1):
        n.box((0.12, 0.16, 1.85), loc=(sx * 0.74, 0.03, 0.925), mat=DARK, bev=0.01)                       # guide columns
        n.box((0.05, 0.12, 1.85), loc=(sx * 0.665, 0.03, 0.925), mat=DARK, bev=0.0, sl=None)
        crust_box(n, (0.34, 0.24, 0.05), (sx * 0.8, yb - 0.04, 0.625), rnd)
    n.box((1.72, 0.2, 0.16), loc=(0, 0.03, 1.93), mat=DARK, bev=0.012)                                    # crossbar
    n.cyl(0.035, 1.2, M=T(0, 0.03, 1.4), mat=BARE, segs=12)                                                # spindle
    n.cyl(0.07, 0.06, M=T(0, 0.03, 0.88), mat=DARK, segs=12, chamfer=0.01)                                 # gate nut
    hw_ = T(0, 0.03, 2.08)
    n.lathe([(0.2, -0.015), (0.23, 0.0), (0.2, 0.015)], M=hw_, mat=HAZ, segs=24, closed=True)             # handwheel rim
    for k in range(2):
        n.box((0.42, 0.022, 0.018), M=hw_ @ R(90 * k, 'Z'), mat=HAZ, bev=0.0, sl=None)                    # spokes
    n.cyl(0.04, 0.08, M=hw_, mat=DARK, segs=12)
    for k in range(3):                                             # frozen drool down the channel-side face of the gate
        x = rnd.uniform(-0.5, 0.5); ln = rnd.uniform(0.18, 0.4)
        path = [V((x, -0.012, CH_MELT + 0.02 - ln * i / 5)) for i in range(6)]
        n.sweep(path, circle_profile(0.025, 6), mat=DARK, caps=True, scale=lambda t: 1.0 - 0.7 * t)
    L.add_col(n, [L.col_box((-0.98, -0.02, 0.0), (0.98, 0.33, 1.0)), L.col_box((-0.86, -0.05, 1.0), (0.86, 0.13, 2.1))])


# ======================================================================================= BUILD
def build_all():
    L.begin()
    roots = []
    for spec in REG:
        if ONLY and spec['name'] not in ONLY: continue
        n = Node(spec['name'], extras=dict({'dressing': 1, 'origin': 'wall' if spec['wall'] else 'floor'}, **spec['extras']))
        spec['fn'](n)
        roots.append((spec, n))
    objs = L.finalize()
    L.report(objs, 'pit_dressing')
    byname = {o.name: o for o in objs}
    if not NO_BAKE:
        for spec, n in roots:
            root = byname[n.name]
            cols = [byname[c.name] for c in n.children if L.is_col(c)]
            planes = [L.temp_plane(80, (0, 0, 0))]
            if spec['wall']: planes.append(L.temp_plane(80, (0, 0.002, 0), normal='Y'))
            L.uv_and_mask([root] + cols, ao_distance=spec['ao'], ao_samples=20, groups=[[root]], occluders={root: planes}, skip=cols)
    else:
        for o in L.mesh_objs(objs): C.uv_meters(o)
    L.export(OUT, objs)
    return objs


if __name__ == '__main__':
    build_all()
