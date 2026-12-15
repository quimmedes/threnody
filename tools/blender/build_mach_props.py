"""props.glb generator (machinery agent).

    python3 tools/blender/build_mach_props.py [--no-bake] [--only crate_small,barrel]

Every prop is a TOP-LEVEL node placed at the origin (0,0,0); its origin is the floor-contact centre
(floor props) or the wall surface at floor level (wall props: the unit is pre-mounted at its usual
height, front facing three.js +Z = Blender -Y).  Each prop has a `<name>__col` child: one simple convex
hull (box / prism) in M_Plastic for physics - hide it when rendering.
Front of every prop = three.js +Z (Blender -Y), like characters.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mach_parts import *
import mach_lib as L

NO_BAKE = '--no-bake' in sys.argv
ONLY = None
if '--only' in sys.argv:
    ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(','))
OUT = L.out_path('props.glb', ONLY or NO_BAKE)   # --only / --no-bake builds never overwrite the published GLB
LINEUP = '--lineup' in sys.argv                   # QA only: props laid out in rows -> previews/machinery/_iter/props_lineup.glb
if LINEUP: OUT = L.out_path('props_lineup.glb', True)
LINEUP_ROWS = [(5.2, ['crate_large', 'gas_cylinder_rack', 'locker', 'locker_open', 'workbench', 'console_terminal', 'console_wall', 'medkit_wall']),
               (2.6, ['crate_small', 'pallet', 'barrel', 'barrel_dented', 'oxygen_tank', 'gas_cylinder', 'hazard_barrier', 'stretcher']),
               (0.0, ['toolbox', 'ammo_case', 'medkit', 'fire_extinguisher', 'cable_coil', 'body_bag', 'debris_panel', 'debris_pile'])]


def lay_out(objs):
    """Move the prop roots into rows (Blender y = row depth, front row nearest the -Y camera), 0.45 m gaps."""
    byname = {o.name: o for o in objs}
    for y, names in LINEUP_ROWS:
        boxes = []
        for nm in names:
            r = byname.get(nm)
            if r is None: continue
            xs = [(o.matrix_world @ V(c)).x for o in [r] + list(r.children_recursive) if o.type == 'MESH' and '__col' not in o.name for c in o.bound_box]
            boxes.append((r, min(xs), max(xs)))
        width = sum(b - a for _, a, b in boxes) + 0.45 * (len(boxes) - 1)
        x = -width / 2
        for r, a, b in boxes:
            r.location = (x - a, y, 0.0); x += (b - a) + 0.45

PAINT, HAZ, RED = 'M_PaintedSteel', 'M_PaintedSteelHazard', 'M_PaintedSteelRed'
DARK, BARE, CHROME, RUST = 'M_DarkSteel', 'M_BareSteel', 'M_Chrome', 'M_RustySteel'
RUB, PLAS, GLASS = 'M_Rubber', 'M_Plastic', 'M_Glass'
CYAN, AMBER, REDL, WHITE = 'M_EmissiveCyan', 'M_EmissiveAmber', 'M_EmissiveRed', 'M_EmissiveWhite'
SCREEN, GLOW = 'M_ScreenDisplay', 'M_GunGlow'
ACC = 'M_ArmorAccent'               # signal-orange moulded shell (medkit only; DESIGN.md name)

REG = []


def prop(kind='floor', col='box', extras=None):
    """Register a prop builder.  kind: floor|wall.  col: 'box' | 'prism' | callable(n, bounds) -> MD."""
    def deco(fn):
        REG.append(dict(name=fn.__name__, fn=fn, kind=kind, col=col, extras=extras or {}))
        return fn
    return deco


# --------------------------------------------------------------------------------------- helpers
def bounds_of(n):
    lo = V((1e9, 1e9, 1e9)); hi = V((-1e9, -1e9, -1e9))
    pts = []
    for ob in n.parts:
        pts += [v.co for v in ob.data.vertices]
    for d in n.hw.values():
        pts += [V(p) for p in d.v]
    for c in n.children:
        if c.name.endswith('__col'): continue
        Mc = c.local_matrix()
        for ob in c.parts: pts += [Mc @ v.co for v in ob.data.vertices]
    for p in pts:
        lo = V((min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z)))
        hi = V((max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z)))
    return lo, hi


def add_collision(n, col):
    lo, hi = bounds_of(n)
    c = Node(n.name + '__col', n, (0, 0, 0), extras={'collision': 1})
    if callable(col):
        d = col(n, (lo, hi))
    elif col == 'prism':
        r = max(hi.x - lo.x, hi.y - lo.y) / 2 / math.cos(PI / 8)
        ctr = (lo + hi) / 2
        d = md_lathe([(0, 0), (r, 0), (r, hi.z - lo.z), (0, hi.z - lo.z)], 8, phase=PI / 8).xf(T(ctr.x, ctr.y, lo.z))
    else:
        d = md_box(tuple(hi - lo), sl=None).xf(T((lo + hi) / 2))
    c.add(d, PLAS, bev=0.0)
    return c


def face_frame(c, normal, up=(0, 0, 1)):
    """Frame on a surface: local +Z = normal (out of surface), local X = viewer's right, local Y = up."""
    nrm = V(normal).normalized()
    xr = V(up).cross(nrm)          # viewer looking at the face (along -normal): right = up x normal
    if xr.length < 1e-6: xr = V((1, 0, 0))
    return frame(c, nrm, xr)


def corrugated(n, c, normal, width, height, depth=0.022, pitch=0.11, back=0.012, mat=PAINT, horizontal=False):
    """Trapezoid-corrugated sheet panel. c = centre of the panel's valley plane, `normal` = outward.
    Ribs run vertically (or horizontally).  Built as an extruded corrugation profile."""
    w = width
    nrib = max(2, int(round(w / pitch)))
    p = w / nrib
    prof = [(-w / 2, -back)]
    for k in range(nrib):
        x0 = -w / 2 + k * p
        prof += [(x0, 0.0), (x0 + 0.18 * p, 0.0), (x0 + 0.3 * p, depth), (x0 + 0.7 * p, depth), (x0 + 0.82 * p, 0.0)]
    prof += [(w / 2, 0.0), (w / 2, -back)]
    # local frame: x = along panel width, y = outward, extrusion (z) = rib direction
    nrm = V(normal).normalized()
    if not horizontal:
        ext = V((0, 0, 1)); u = nrm.cross(ext)
    else:
        u = V((0, 0, 1)); ext = u.cross(nrm)
    M = Matrix.Identity(4)
    for i in range(3):
        M[i][0], M[i][1], M[i][2] = u[i], nrm[i], ext[i]
    M = T(c) @ M @ T(0, 0, -height / 2)
    if (u.cross(nrm)).dot(ext) < 0:
        prof = [(x, y) for (x, y) in prof]
    n.add(md_plate(prof, height, None), mat, bev=0.003, seg=1, M=M)


def handle_bar(n, p0, p1, out, r=0.012, stand=0.05, mat=DARK, sides=8):
    """U-shaped grab handle from p0 to p1 standing `stand` off the surface along `out`."""
    p0, p1, o = V(p0), V(p1), V(out).normalized()
    d = (p1 - p0)
    pts = [p0, p0 + o * stand * 0.6, p0 + o * stand + d * 0.08, p1 + o * stand - d * 0.08, p1 + o * stand * 0.6, p1]
    n.sweep(pipe_corners(pts, stand * 0.35), circle_profile(r, sides), mat=mat, smooth=50)
    for q in (p0, p1):
        n.cyl(r * 2.2, 0.012, M=frame(q + o * 0.006, o), mat=mat, segs=12)


def latch(n, c, normal, up=(0, 0, 1), s=1.0, mat=DARK):
    """Over-centre toggle latch: base plate, lever, hook - on a surface at c."""
    F = face_frame(c, normal, up)
    n.box((0.05 * s, 0.07 * s, 0.008 * s), M=F @ T(0, -0.02 * s, 0.004 * s), mat=mat, bev=0.0, sl=None)
    n.box((0.036 * s, 0.075 * s, 0.014 * s), M=F @ T(0, -0.01 * s, 0.015 * s) @ R(-8, 'X'), mat=BARE, bev=0.003, sl=None)
    n.box((0.04 * s, 0.025 * s, 0.012 * s), M=F @ T(0, 0.04 * s, 0.006 * s), mat=mat, bev=0.0, sl=None)
    n.cyl(0.006 * s, 0.044 * s, M=F @ T(0, -0.045 * s, 0.012 * s) @ R(90, 'Y'), mat=BARE, segs=8)


def screw_heads(n, pts_frames, size=0.006, mat=BARE):
    for F in pts_frames:
        n.hardware(md_lathe([(size, -0.001), (size, size * 0.3), (size * 0.75, size * 0.6), (0, size * 0.7)], 8), mat, F)


# ======================================================================================= CRATES
def shipping_crate(n, Lx, Wy, H, panel_mat, frame_mat=DARK, tag='C12', end_doors=False, pockets=False):
    f = 0.07 if H > 1.0 else 0.055
    # bottom frame / skid
    z0 = 0.0
    if pockets:      # forklift pockets: base box with two channels
        hb = 0.14
        n.box((Lx, Wy, hb * 0.35), loc=(0, 0, hb * 0.175), mat=frame_mat, bev=0.01)
        n.box((Lx, Wy, hb * 0.3), loc=(0, 0, hb - hb * 0.15), mat=frame_mat, bev=0.01)
        for sx in (-1, 0, 1):
            n.box((0.12 if sx == 0 else 0.1, Wy - 0.02, hb), loc=(sx * (Lx / 2 - 0.05) if sx else 0, 0, hb / 2), mat=frame_mat, bev=0.01)
        for sx in (-1, 1):   # pocket liners
            n.box((0.3, Wy + 0.004, 0.006), loc=(sx * Lx * 0.27, 0, hb * 0.35 + 0.003), mat=BARE, bev=0.0, sl=None)
        z0 = hb
    Hc = H - z0
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (Lx / 2 - f / 2), sy * (Wy / 2 - f / 2)
            n.box((f, f, Hc - 2 * f), loc=(cx, cy, z0 + Hc / 2), mat=frame_mat, bev=0.008)
            for z in (z0 + f * 0.55, H - f * 0.55):   # corner castings
                cc = V((sx * (Lx / 2 - f * 0.55), sy * (Wy / 2 - f * 0.55), z))
                n.box((f * 1.1, f * 1.1, f * 1.1), loc=cc, mat=HAZ, bev=0.008)
                # oval lifting holes (dark insets) on the two outer faces
                n.box((f * 0.55, 0.004, f * 0.3), loc=cc + V((0, sy * f * 0.55, 0)), mat=DARK, bev=0.0, sl=None)
                n.box((0.004, f * 0.55, f * 0.3), loc=cc + V((sx * f * 0.55, 0, 0)), mat=DARK, bev=0.0, sl=None)
    for z in (z0 + f / 2, H - f / 2):
        for sy in (-1, 1):
            n.box((Lx - 2.2 * f, f, f * 0.9), loc=(0, sy * (Wy / 2 - f / 2), z), mat=frame_mat, bev=0.008)
        for sx in (-1, 1):
            n.box((f, Wy - 2.2 * f, f * 0.9), loc=(sx * (Lx / 2 - f / 2), 0, z), mat=frame_mat, bev=0.008)
    ph = Hc - 2 * f
    zc = z0 + Hc / 2
    for sy in (-1, 1):   # long side walls
        corrugated(n, (0, sy * (Wy / 2 - 0.035), zc), (0, sy, 0), Lx - 2 * f, ph + 0.01, mat=panel_mat, pitch=0.12 if H > 1 else 0.1)
    for sx in (-1, 1):
        if end_doors and sx > 0: continue
        corrugated(n, (sx * (Lx / 2 - 0.035), 0, zc), (sx, 0, 0), Wy - 2 * f, ph + 0.01, mat=panel_mat, pitch=0.12 if H > 1 else 0.1)
    # roof: horizontal corrugation running across the width + floor plate
    n.box((Lx - 2 * f, Wy - 2 * f, 0.02), loc=(0, 0, H - 0.03), mat=panel_mat, bev=0.004, dens=0.4)
    for k in range(int((Lx - 2 * f) / 0.3)):
        x = -(Lx - 2 * f) / 2 + 0.15 + k * 0.3
        n.box((0.06, Wy - 2 * f, 0.012), loc=(x, 0, H - 0.014), mat=panel_mat, bev=0.004, sl=None)
    n.box((Lx - 2 * f, Wy - 2 * f, 0.02), loc=(0, 0, z0 + 0.03), mat=DARK, bev=0.0, sl=None)
    # end doors (+X): two leaves, locking bars, hinges, handles
    if end_doors:
        dw = (Wy - 2 * f) / 2
        for sy in (-1, 1):
            c = V((Lx / 2 - 0.03, sy * dw / 2, zc))
            n.box((0.03, dw - 0.01, ph), loc=c, mat=panel_mat, bev=0.006)
            for zz in (-ph * 0.3, 0.0, ph * 0.3):  # door stiffening ribs
                n.box((0.012, dw - 0.06, 0.05), loc=c + V((0.02, 0, zz)), mat=panel_mat, bev=0.004, sl=None)
            for zz in (-ph * 0.38, ph * 0.38):      # hinges on the outer edges
                n.cyl(0.018, 0.09, M=T(Lx / 2 - 0.01, sy * (Wy / 2 - f - 0.005), zc + zz), mat=frame_mat, segs=10)
            yb = sy * dw * 0.55
            n.cyl(0.012, ph + 0.06, M=T(Lx / 2 + 0.03, yb, zc), mat=BARE, segs=8)       # locking bar
            for zz in (-ph / 2 - 0.02, ph / 2 + 0.02):
                n.box((0.04, 0.05, 0.03), loc=(Lx / 2 + 0.01, yb, zc + zz), mat=frame_mat, bev=0.0, sl=None)  # cam keepers
            for zz in (-ph * 0.25, ph * 0.25):
                n.box((0.025, 0.035, 0.04), loc=(Lx / 2 + 0.015, yb, zc + zz), mat=frame_mat, bev=0.0, sl=None)  # bar guides
            # handle lever
            n.box((0.02, 0.025, 0.22), loc=(Lx / 2 + 0.05, yb - sy * 0.05, zc - 0.12), rot=(0, 0, 0), mat=BARE, bev=0.0, sl=None)
            n.box((0.04, 0.07, 0.02), loc=(Lx / 2 + 0.035, yb - sy * 0.025, zc - 0.02), mat=frame_mat, bev=0.0, sl=None)
        n.box((0.04, 0.012, ph), loc=(Lx / 2 - 0.01, 0, zc), mat=DARK, bev=0.0, sl=None)   # door seam
    # ID plate + stencil code on the front (-Y) face
    lab_z = zc + ph * 0.18
    label(n, tag, face_frame(V((-Lx * 0.22, -(Wy / 2 - 0.01), lab_z)), (0, -1, 0)), h=0.07 if H < 1 else 0.11, plate_mat=PAINT, mat=BARE)
    # vent grilles on the ends (small)
    if not end_doors:
        for sx in (-1, 1):
            louvre_panel(n, face_frame(V((sx * (Lx / 2 - 0.005), 0, zc + ph * 0.25)), (sx, 0, 0)), 0.2, 0.12, slats=4, mat=frame_mat, depth=0.025)


@prop('floor')
def crate_small(n):
    """Ribbed steel transport crate 1.2 x 0.8 x 0.8 m with a hinged lid, latches and end handles."""
    Lx, Wy, H = 1.2, 0.8, 0.8
    shipping_crate(n, Lx, Wy, H, PAINT, tag='C12')
    # lid seam + hinges (back) + latches (front) + end handles
    n.box((Lx - 0.1, 0.01, 0.012), loc=(0, -(Wy / 2 - 0.004), H - 0.1), mat=DARK, bev=0.0, sl=None)
    for sx in (-1, 1):
        latch(n, V((sx * 0.32, -(Wy / 2 + 0.002), H - 0.13)), (0, -1, 0))
        n.cyl(0.016, 0.12, M=T(sx * 0.35, Wy / 2 + 0.01, H - 0.09) @ R(90, 'Y'), mat=DARK, segs=10)
        handle_bar(n, (sx * (Lx / 2 + 0.002), -0.16, H - 0.22), (sx * (Lx / 2 + 0.002), 0.16, H - 0.22), (sx, 0, 0), r=0.013, stand=0.06)


@prop('floor')
def crate_large(n):
    """Ribbed steel shipping crate 2.4 x 1.2 x 1.3 m: red-oxide panels, hazard corner castings,
    forklift pockets and lockable end doors on +X."""
    shipping_crate(n, 2.4, 1.2, 1.3, RED, tag='A07', end_doors=True, pockets=True)
    # lashing rings on the long sides
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.add(md_torus(0.035, 0.007, None, 12, 6), BARE, M=frame((sx * 0.95, sy * 0.605, 0.25), (0, sy, 0)) @ R(90, 'X'))
            n.box((0.05, 0.02, 0.03), loc=(sx * 0.95, sy * 0.6, 0.27), mat=DARK, bev=0.0, sl=None)


# ======================================================================================= BARRELS
DRUM_R = 0.2925
DRUM_H = 0.88


def drum_profile(R=DRUM_R, H=DRUM_H):
    r = R
    p = [(0, 0.022), (r - 0.03, 0.022), (r - 0.022, 0.012), (r - 0.008, 0.0), (r + 0.004, 0.004), (r + 0.007, 0.016),
         (r + 0.003, 0.028), (r, 0.036)]
    for zc in (0.165, 0.44 - 0.0, 0.715):
        if abs(zc - 0.44) < 1e-6:   # small corrugations near the middle
            for dz in (-0.05, 0.05):
                z = zc + dz
                p += [(r, z - 0.012), (r + 0.004, z - 0.004), (r + 0.004, z + 0.004), (r, z + 0.012)]
        else:                       # rolling hoops
            p += [(r, zc - 0.028), (r + 0.006, zc - 0.018), (r + 0.011, zc - 0.006), (r + 0.011, zc + 0.006), (r + 0.006, zc + 0.018), (r, zc + 0.028)]
    p += [(r, H - 0.036), (r + 0.003, H - 0.028), (r + 0.007, H - 0.016), (r + 0.004, H - 0.004), (r - 0.008, H), (r - 0.016, H - 0.006),
          (r - 0.02, H - 0.022), (r - 0.03, H - 0.03), (0.12, H - 0.03), (0.115, H - 0.024), (0.105, H - 0.024), (0.1, H - 0.03), (0, H - 0.03)]
    return p


def drum_top_details(n, H=DRUM_H, deform=None):
    # bungs: 2" (hex cap) and 3/4"
    for (x, r, h) in ((-0.17, 0.034, 0.018), (0.19, 0.022, 0.014)):
        c = V((x, 0.05, H - 0.03))
        n.add(md_lathe([(r * 1.35, -0.002), (r * 1.35, 0.006), (r * 1.15, 0.009), (0, 0.009)], 16).xf(T(c)), DARK, bev=0.0)
        n.add(md_lathe([(r, 0.006), (r, h), (r * 0.8, h + 0.004), (0, h + 0.004)], 6, phase=PI / 6).xf(T(c)), RED if deform is None else RUST, bev=0.0)


@prop('floor', col='prism')
def barrel(n):
    """200 l steel drum (585 mm x 880 mm) in red-oxide paint: rolled chimes, rolling hoops, two bungs."""
    n.lathe(drum_profile(), mat=RED, segs=48, sl=None)
    drum_top_details(n)
    # hazard band label (thin raised ring between the hoops)
    n.add(md_tube(DRUM_R + 0.0015, DRUM_R - 0.01, 0.09, segs=48), HAZ, M=T(0, 0, 0.58))


@prop('floor', col='prism')
def barrel_dented(n):
    """Same drum, battered: dents, crushed chime, a tilted lid edge and rust."""
    d = md_lathe(support_profile(drum_profile(), 0.012), 56)
    dents = [(V((0.25, -0.15, 0.62)), 0.14, 0.045), (V((-0.2, -0.2, 0.3)), 0.1, 0.03), (V((0.05, 0.29, 0.5)), 0.16, 0.05),
             (V((-0.28, 0.08, 0.82)), 0.09, 0.035)]

    def fn(p):
        q = V(p)
        for (c, rad_, depth) in dents:
            dd = (q - c).length
            if dd < rad_ * 1.8:
                w = math.exp(-(dd / rad_) ** 2 * 1.6)
                rv = V((q.x, q.y, 0))
                if rv.length > 1e-6: q -= rv.normalized() * depth * w
        # crushed top rim on one side + slight barrel lean of the top
        if q.z > 0.7:
            t = (q.z - 0.7) / 0.18
            q.z -= 0.025 * t * max(0.0, q.x / DRUM_R)
        return q
    d.deform(fn)
    n.add(d, RUST, bev=0.0)
    drum_top_details(n, deform=fn)
    # paint remnants: bands of red paint left on the hoops
    band = md_tube(DRUM_R + 0.0125, DRUM_R + 0.005, 0.03, segs=56).xf(T(0, 0, 0.165))
    band.deform(fn)
    n.add(band, RED)


# ======================================================================================= CONSOLE
@prop('floor')
def console_terminal(n):
    """Standing control console (0.8 x 0.66 x 1.62 m): plinth, pedestal, slanted keyboard desk,
    hooded screen (M_ScreenDisplay), lamps, cables running to the floor."""
    # plinth + levelling feet
    n.box((0.8, 0.62, 0.09), loc=(0, 0.02, 0.065), mat=DARK, bev=0.012)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.cyl(0.035, 0.02, M=T(sx * 0.34, 0.02 + sy * 0.25, 0.01), mat=RUB, segs=12, chamfer=0.004)
    # pedestal
    n.box((0.5, 0.4, 0.76), loc=(0, 0.06, 0.49), mat=PLAS, bev=0.02)
    louvre_panel(n, face_frame(V((0, -0.141, 0.36)), (0, -1, 0)), 0.32, 0.2, slats=6, mat=DARK, depth=0.02)
    for sx in (-1, 1):   # side access panels with screws
        F = face_frame(V((sx * 0.251, 0.06, 0.5)), (sx, 0, 0))
        n.box((0.3, 0.55, 0.008), M=F @ T(0, 0, 0.004), mat=PLAS, bev=0.003, sl=None)
        screw_heads(n, [F @ T(dx, dy, 0.008) for dx in (-0.13, 0.13) for dy in (-0.25, 0.25)])
    # desk (slanted, extruded side profile)
    desk = [(-0.4, 0.84), (0.27, 0.84), (0.27, 1.0), (-0.36, 0.905), (-0.4, 0.89)]
    n.plate([(y, z) for (y, z) in desk], 0.8, M=PM((-0.4, 0, 0), (0, 1, 0), (0, 0, 1)), mat=PLAS, bev=0.012)
    n.box((0.82, 0.05, 0.05), loc=(0, -0.385, 0.875), mat=RUB, bev=0.012)      # padded front edge
    # keyboard on the slope
    slope = math.atan2(1.0 - 0.905, 0.27 + 0.36)
    Fk = T(0, -0.1, 0.905 + (0.26) * math.tan(slope)) @ R(math.degrees(slope), 'X')
    n.box((0.56, 0.24, 0.012), M=Fk @ T(0, 0, 0.006), mat=DARK, bev=0.004)
    key = md_box((0.03, 0.03, 0.014), sl=None)
    for row in range(4):
        for col in range(13):
            if row == 3 and 3 < col < 9:
                continue
            x = -0.24 + col * 0.04; y = -0.09 + row * 0.042
            n.hardware(key, PLAS, Fk @ T(x, y, 0.019))
    n.hardware(md_box((0.17, 0.03, 0.014), sl=None), PLAS, Fk @ T(-0.02, 0.036, 0.019))   # space bar
    # lit function buttons + trackball + throttle lever on the right
    for k, m in enumerate((AMBER, AMBER, REDL, CYAN)):
        n.cyl(0.012, 0.008, M=Fk @ T(0.3 + (k % 2) * 0.04, -0.06 + (k // 2) * 0.05, 0.016), mat=m, segs=10)
    n.cyl(0.035, 0.012, M=Fk @ T(-0.33, -0.02, 0.006), mat=DARK, segs=16)
    n.add(md_lathe([(0, -0.02), (0.025, -0.005), (0.026, 0.008), (0.018, 0.022), (0, 0.027)], 14), PLAS, M=Fk @ T(-0.33, -0.02, 0.02))
    n.box((0.04, 0.09, 0.012), M=Fk @ T(0.35, 0.06, 0.006), mat=DARK, bev=0.0, sl=None)
    n.cyl(0.006, 0.08, M=Fk @ T(0.35, 0.07, 0.04) @ R(20, 'X'), mat=BARE, segs=8)
    n.cyl(0.014, 0.03, M=Fk @ T(0.35, 0.084, 0.08) @ R(20, 'X'), mat=REDL, segs=10)
    # screen housing (leans back 12 deg)
    Fs = T(0, 0.15, 1.0) @ R(-12, 'X')
    n.box((0.74, 0.18, 0.56), M=Fs @ T(0, 0, 0.29), mat=PLAS, bev=0.02)
    n.box((0.64, 0.01, 0.42), M=Fs @ T(0, -0.093, 0.3), mat=DARK, bev=0.0, sl=None)            # bezel recess
    n.box((0.58, 0.004, 0.36), M=Fs @ T(0, -0.1, 0.3), mat=SCREEN, bev=0.0, sl=None)            # screen
    n.box((0.78, 0.16, 0.025), M=Fs @ T(0, -0.13, 0.585) @ R(8, 'X'), mat=PLAS, bev=0.006)      # hood
    for sx in (-1, 1):
        n.box((0.025, 0.14, 0.42), M=Fs @ T(sx * 0.38, -0.13, 0.36), mat=PLAS, bev=0.006)       # side blinkers
        handle_bar(n, Fs @ V((sx * 0.38, 0.02, 0.12)), Fs @ V((sx * 0.38, 0.02, 0.46)), Fs.to_3x3() @ V((sx, 0, 0)), r=0.011, stand=0.045)
    # status lamps on the hood
    for k, m in enumerate((AMBER, CYAN, REDL)):
        p = Fs @ V((-0.2 + k * 0.08, -0.04, 0.6))
        n.cyl(0.018, 0.02, M=T(p), mat=DARK, segs=12)
        n.cyl(0.012, 0.012, M=T(p + V((0, 0, 0.014))), mat=m, segs=10)
    # back: vents + cable gland + cables to the floor
    louvre_panel(n, face_frame(Fs @ V((0, 0.092, 0.3)), Fs.to_3x3() @ V((0, 1, 0))), 0.4, 0.3, slats=7, mat=DARK, depth=0.02)
    n.box((0.24, 0.06, 0.1), loc=(0, 0.29, 0.32), mat=DARK, bev=0.01)
    for k, (dx, r) in enumerate(((-0.07, 0.022), (0.0, 0.016), (0.065, 0.02))):
        hose(n, [(dx, 0.31, 0.3), (dx, 0.36, 0.22), (dx * 1.3, 0.42, 0.03 + r), (dx * 2.0 + 0.04 * k, 0.75, r), (dx * 3 + 0.1 * k - 0.1, 1.2, r)],
             r=r, fittings=False)
    label(n, 'C3', face_frame(V((0.252, -0.05, 0.75)), (1, 0, 0)), h=0.05, plate_mat=PAINT)


# ======================================================================================= PICKUPS
@prop('wall', extras={'pickup': 'health'})
def medkit_wall(n):
    """Wall-mounted medical station; origin = wall surface at floor level, unit centred at 1.35 m.
    M_EmissiveCyan cross + glowing cyan vials behind glass (pickup)."""
    zc = 1.35
    n.box((0.62, 0.03, 0.9), loc=(0, -0.015, zc), mat=DARK, bev=0.008)
    n.bolts([face_frame(V((sx * 0.27, -0.03, zc + sz * 0.4)), (0, -1, 0)) for sx in (-1, 1) for sz in (-1, 1)], size=0.014)
    n.box((0.52, 0.2, 0.76), loc=(0, -0.13, zc), mat=PAINT, bev=0.03)
    n.box((0.53, 0.205, 0.05), loc=(0, -0.13, zc - 0.36), mat=HAZ, bev=0.012)                   # hazard kick strip
    # cross panel
    Fc = face_frame(V((0, -0.23, zc + 0.17)), (0, -1, 0))
    n.box((0.3, 0.3, 0.02), M=Fc @ T(0, 0, 0.01), mat=DARK, bev=0.008)
    n.box((0.2, 0.06, 0.012), M=Fc @ T(0, 0, 0.026), mat=CYAN, bev=0.0, sl=None)
    n.box((0.06, 0.2, 0.012), M=Fc @ T(0, 0, 0.026), mat=CYAN, bev=0.0, sl=None)
    screw_heads(n, [Fc @ T(sx * 0.125, sy * 0.125, 0.02) for sx in (-1, 1) for sy in (-1, 1)])
    # vial window
    Fw = face_frame(V((0, -0.23, zc - 0.13)), (0, -1, 0))
    for (sx, sy, x, y) in ((0.42, 0.03, 0, 0.145), (0.42, 0.03, 0, -0.145), (0.03, 0.26, 0.195, 0), (0.03, 0.26, -0.195, 0)):
        n.box((sx, sy, 0.07), M=Fw @ T(x, y, 0.035), mat=DARK, bev=0.006)
    n.box((0.36, 0.26, 0.004), M=Fw @ T(0, 0, 0.002), mat=DARK, bev=0.0, sl=None)
    for k in range(3):
        x = -0.11 + k * 0.11
        n.cyl(0.026, 0.15, M=Fw @ T(x, -0.02, 0.032) @ R(-90, 'X'), mat=CYAN, segs=14)
        n.cyl(0.03, 0.03, M=Fw @ T(x, 0.07, 0.032) @ R(-90, 'X'), mat=CHROME, segs=14, chamfer=0.004)
        n.cyl(0.03, 0.02, M=Fw @ T(x, -0.105, 0.032) @ R(-90, 'X'), mat=DARK, segs=14)
        n.box((0.07, 0.02, 0.05), M=Fw @ T(x, -0.11, 0.02), mat=DARK, bev=0.0, sl=None)       # clip
    n.box((0.37, 0.25, 0.006), M=Fw @ T(0, 0, 0.065), mat=GLASS, bev=0.0, sl=None)
    # indicator bar + dispense tray
    n.box((0.22, 0.012, 0.02), loc=(0, -0.236, zc - 0.3), mat=CYAN, bev=0.0, sl=None)
    n.cyl(0.012, 0.012, M=face_frame(V((0.19, -0.236, zc - 0.3)), (0, -1, 0)), mat=AMBER, segs=10)
    n.box((0.3, 0.07, 0.035), loc=(0, -0.26, zc - 0.335), mat=DARK, bev=0.008)
    # side grab handles
    for sx in (-1, 1):
        handle_bar(n, (sx * 0.262, -0.13, zc - 0.22), (sx * 0.262, -0.13, zc + 0.22), (sx, 0, 0), r=0.012, stand=0.05)
    # conduit into the wall
    pipe_run(n, [(0.17, -0.12, zc + 0.37), (0.17, -0.12, zc + 0.52), (0.17, -0.0, zc + 0.52)], r=0.025, mat=DARK, flanges=False, sides=12)
    n.box((0.08, 0.06, 0.04), loc=(0.17, -0.12, zc + 0.39), mat=DARK, bev=0.006)
    label(n, 'H1', face_frame(V((-0.16, -0.23, zc + 0.335)), (0, -1, 0)), h=0.035, plate_mat=None, mat=BARE)


@prop('floor', extras={'pickup': 'health'})
def medkit(n):
    """Hand-carry trauma case (pickup), 0.36 x 0.24 x 0.13 m, origin = floor centre (rests on its rubber corner
    blocks). Signal-orange moulded shell (M_ArmorAccent, object-space wear so it does not swim under random yaw),
    black rubber corner blocks and parting gasket, fold-down carry handle lying in its lid well, two over-centre
    latches, an inset window over two glowing amber med-gel cartridges (M_EmissiveAmber behind M_Glass) and a
    faint green status LED (M_ScreenDisplay dot). Low, wide and rounded with rubber corners, read against the
    tall olive ammo_case with its orange charge stripe."""
    Lx, Wy, H = 0.36, 0.24, 0.13
    zp = 0.082                                      # parting line
    rc = 0.028                                      # shell plan corner radius
    shell = rounded_rect(Lx - 0.008, Wy - 0.008, rc, 4)
    n.plate(shell, zp - 0.01, M=T(0, 0, 0.01), mat=ACC, bev=0.008, dens=0.06)                         # base tray (its bevel stays 2 mm above the floor)
    n.plate(shell, H - 0.006 - zp - 0.004, M=T(0, 0, zp + 0.004), mat=ACC, bev=0.012, dens=0.06)       # lid
    n.plate(rounded_rect(Lx - 0.016, Wy - 0.016, rc - 0.004, 4), 0.008, M=T(0, 0, zp - 0.002), mat=RUB, bev=0.0, sl=None)   # gasket
    for z in (0.03, 0.052):                         # moulded stiffening ribs round the tray
        n.plate(rounded_rect(Lx - 0.002, Wy - 0.002, rc + 0.003, 4), 0.006, M=T(0, 0, z), mat=ACC, bev=0.002, sl=None)
    # rubber corner blocks (the case stands on them)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.box((0.07, 0.07, H + 0.006), loc=(sx * (Lx / 2 - 0.026), sy * (Wy / 2 - 0.026), (H + 0.006) / 2), mat=RUB, bev=0.014)
            n.box((0.074, 0.074, 0.006), loc=(sx * (Lx / 2 - 0.026), sy * (Wy / 2 - 0.026), zp + 0.001), mat=RUB, bev=0.002, sl=None)
    # lid top: raised handle well rim + inset med-gel window
    Ht = H - 0.002
    n.plate(rounded_rect(0.22, 0.07, 0.02, 3, cy=0.055), 0.004, M=T(0, 0, Ht - 0.002), mat=ACC, bev=0.002, sl=None)
    n.plate(rounded_rect(0.2, 0.05, 0.016, 3, cy=0.055), 0.003, M=T(0, 0, Ht + 0.001), mat=PLAS, bev=0.0, sl=None)
    wx0, wy0, ww, wh = 0.0, -0.052, 0.2, 0.074      # window centre / size
    n.plate(rounded_rect(ww + 0.03, wh + 0.03, 0.014, 3, cx=wx0, cy=wy0), 0.006, M=T(0, 0, Ht - 0.003), mat=PLAS, bev=0.002,
            holes=[rounded_rect(ww, wh, 0.008, 3, cx=wx0, cy=wy0)])
    n.box((ww, wh, 0.003), loc=(wx0, wy0, Ht - 0.026), mat=PLAS, bev=0.0, sl=None)                     # well floor
    for sy in (-1, 1):                              # well walls
        n.box((ww, 0.003, 0.024), loc=(wx0, wy0 + sy * (wh / 2 - 0.0015), Ht - 0.013), mat=PLAS, bev=0.0, sl=None)
    for sx in (-1, 1):
        n.box((0.003, wh, 0.024), loc=(wx0 + sx * (ww / 2 - 0.0015), wy0, Ht - 0.013), mat=PLAS, bev=0.0, sl=None)
    for k, dy in enumerate((-0.017, 0.017)):        # two med-gel cartridges in a cradle
        y = wy0 + dy
        n.cyl(0.0125, 0.13, M=T(wx0 - 0.005 + 0.01 * k, y, Ht - 0.012) @ R(90, 'Y'), mat=AMBER, segs=14)
        for sx in (-1, 1):
            n.cyl(0.0135, 0.018, M=T(wx0 - 0.005 + 0.01 * k + sx * 0.072, y, Ht - 0.012) @ R(90, 'Y'), mat=BARE, segs=14, chamfer=0.003)
        n.cyl(0.005, 0.008, M=T(wx0 - 0.005 + 0.01 * k + 0.085, y, Ht - 0.012) @ R(90, 'Y'), mat=BARE, segs=8)
    for x in (-0.06, 0.06):                         # cradle saddles
        n.box((0.012, wh - 0.008, 0.012), loc=(wx0 + x, wy0, Ht - 0.02), mat=PLAS, bev=0.0, sl=None)
    n.box((ww + 0.004, wh + 0.004, 0.003), loc=(wx0, wy0, Ht - 0.0025), mat=GLASS, bev=0.0, sl=None)
    # status LED (faint green) beside the window
    n.cyl(0.008, 0.004, M=T(0.132, -0.052, Ht + 0.001), mat=PLAS, segs=12)
    n.cyl(0.0045, 0.003, M=T(0.132, -0.052, Ht + 0.004), mat=SCREEN, segs=10)
    # fold-down carry handle lying in its well: pivot lugs at the well ends, rubber-sleeved grip
    for sx in (-1, 1):
        n.box((0.022, 0.03, 0.018), loc=(sx * 0.118, 0.07, Ht + 0.007), mat=ACC, bev=0.005)
        n.cyl(0.005, 0.03, M=T(sx * 0.118, 0.07, Ht + 0.01) @ R(90, 'Y'), mat=BARE, segs=8)
    hp = [V((-0.106, 0.07, Ht + 0.01)), V((-0.1, 0.035, Ht + 0.01)), V((0.1, 0.035, Ht + 0.01)), V((0.106, 0.07, Ht + 0.01))]
    n.sweep(pipe_corners(hp, 0.015), circle_profile(0.0065, 8), mat=BARE, smooth=50)
    n.cyl(0.011, 0.15, M=T(0, 0.035, Ht + 0.01) @ R(90, 'Y'), mat=RUB, segs=12, chamfer=0.004)
    for k in range(7):                              # grip ridges
        n.cyl(0.0122, 0.006, M=T(-0.06 + 0.02 * k, 0.035, Ht + 0.01) @ R(90, 'Y'), mat=RUB, segs=12)
    # two over-centre latch clasps across the parting line (front), hinge knuckles (back)
    for sx in (-1, 1):
        latch(n, V((sx * 0.1, -(Wy / 2 - 0.004), zp - 0.002)), (0, -1, 0), s=0.62, mat=PLAS)
        for k in range(3):
            n.cyl(0.0075, 0.034, M=T(sx * 0.1 - 0.035 + 0.035 * k, Wy / 2 - 0.004, zp + 0.002) @ R(90, 'Y'),
                  mat=PLAS if k != 1 else ACC, segs=10)
    n.cyl(0.003, 0.11, M=T(sx * 0.0, Wy / 2 - 0.004, zp + 0.002) @ R(90, 'Y'), mat=BARE, segs=6)
    # front ID strip: moulded recess with a dark badge (no lettering)
    n.box((0.1, 0.004, 0.022), loc=(0, -(Wy / 2 - 0.003), 0.045), mat=PLAS, bev=0.0, sl=None)
    n.box((0.03, 0.004, 0.012), loc=(-0.03, -(Wy / 2 - 0.0045), 0.045), mat=ACC, bev=0.0, sl=None)


@prop('floor', extras={'pickup': 'ammo'})
def ammo_case(n):
    """Rivet-driver ammo box (0.36 x 0.2 x 0.19 m): pressed steel, latches, folding handle,
    M_GunGlow charge stripe around the body."""
    Lx, Wy, Hb = 0.36, 0.2, 0.14
    n.box((Lx, Wy, Hb), loc=(0, 0, Hb / 2), mat=PAINT, bev=0.01)
    for sy in (-1, 1):       # pressed ribs
        for z in (0.035, 0.105):
            n.box((Lx - 0.06, 0.006, 0.012), loc=(0, sy * (Wy / 2 + 0.002), z), mat=PAINT, bev=0.0, sl=None)
    # glow stripe (front + ends)
    n.box((Lx - 0.04, 0.004, 0.014), loc=(0, -(Wy / 2 + 0.003), 0.07), mat=GLOW, bev=0.0, sl=None)
    for sx in (-1, 1):
        n.box((0.004, Wy - 0.04, 0.014), loc=(sx * (Lx / 2 + 0.003), 0, 0.07), mat=GLOW, bev=0.0, sl=None)
    # lid
    n.box((Lx + 0.008, Wy + 0.008, 0.045), loc=(0, 0, Hb + 0.0225), mat=PAINT, bev=0.012)
    n.box((Lx - 0.08, Wy - 0.07, 0.008), loc=(0, 0, Hb + 0.049), mat=PAINT, bev=0.0, sl=None)
    n.cyl(0.008, Lx - 0.04, M=T(0, Wy / 2 + 0.006, Hb + 0.005) @ R(90, 'Y'), mat=DARK, segs=8)   # hinge
    for sx in (-1, 1):
        latch(n, V((sx * 0.11, -(Wy / 2 + 0.003), Hb - 0.01)), (0, -1, 0), s=0.6)
        n.box((0.03, 0.012, 0.03), loc=(sx * 0.11, 0, Hb + 0.057), mat=DARK, bev=0.0, sl=None)       # handle lugs
    # folding wire handle lying on the lid
    pts = [(-0.11, 0, Hb + 0.06), (-0.1, -0.05, Hb + 0.062), (0.1, -0.05, Hb + 0.062), (0.11, 0, Hb + 0.06)]
    n.sweep(pipe_corners([V(p) for p in pts], 0.02), circle_profile(0.006, 8), mat=BARE, smooth=50)
    label(n, '50', face_frame(V((0.12, 0.03, Hb + 0.0455)), (0, 0, 1), up=(0, 1, 0)), h=0.03, mat=DARK, plate_mat=None)
    n.box((0.08, 0.005, 0.04), loc=(-0.1, -(Wy / 2 + 0.003), 0.105), mat=BARE, bev=0.0, sl=None)    # data plate


# ======================================================================================= LOCKERS
def locker_carcass(n, W=0.5, D=0.5, H=1.9, interior=False):
    t = 0.02
    n.box((W, D, 0.1), loc=(0, 0, 0.05), mat=DARK, bev=0.006)                                  # plinth
    for sx in (-1, 1):
        n.box((t, D, H - 0.1), loc=(sx * (W / 2 - t / 2), 0, 0.1 + (H - 0.1) / 2), mat=PAINT, bev=0.004)
    n.box((W - 2 * t, t, H - 0.1), loc=(0, D / 2 - t / 2, 0.1 + (H - 0.1) / 2), mat=PAINT, bev=0.0, sl=None)
    n.box((W, D, t), loc=(0, 0, H - t / 2), mat=PAINT, bev=0.004)
    n.box((W - 2 * t, D - t, t), loc=(0, -t / 2, 0.1 + t / 2), mat=PAINT, bev=0.0, sl=None)
    # sloped dust top
    n.plate([(-D / 2, 0.0), (D / 2, 0.0), (D / 2, 0.12)], W, M=PM((-W / 2, 0, H), (0, 1, 0), (0, 0, 1)), mat=PAINT, bev=0.004, sl=None)
    # side ventilation slots (pressed)
    for sx in (-1, 1):
        for k in range(5):
            n.box((0.006, 0.18, 0.018), loc=(sx * (W / 2 + 0.002), -0.05, H - 0.25 - k * 0.04), mat=DARK, bev=0.0, sl=None)
    if interior:
        n.box((W - 2 * t, D - t - 0.02, 0.015), loc=(0, 0.0, H - 0.33), mat=PAINT, bev=0.0, sl=None)     # hat shelf
        n.cyl(0.01, W - 2 * t, M=T(0, 0.05, H - 0.4) @ R(90, 'Y'), mat=CHROME, segs=8)               # hanging rail
        for x in (-0.12, 0.12):
            n.sweep([V((x, D / 2 - t, H - 0.6)), V((x, D / 2 - 0.08, H - 0.6)), V((x, D / 2 - 0.1, H - 0.56))], circle_profile(0.005, 6), mat=BARE, caps=True)
        # helmet on the shelf, boots on the floor, a folded towel / bag
        n.lathe([(0.0, 0.0), (0.12, 0.0), (0.125, 0.03)] + [(0.13 * math.cos(math.radians(a)), 0.03 + 0.12 * math.sin(math.radians(a))) for a in range(15, 91, 15)],
                M=T(0.04, 0.02, H - 0.3225), mat=PLAS, segs=20, sl=None)
        n.box((0.2, 0.08, 0.02), loc=(0.04, -0.1, H - 0.29), mat=GLASS, rot=(20, 0, 0), bev=0.0, sl=None)
        for x in (-0.09, 0.09):
            n.box((0.1, 0.28, 0.08), loc=(x, -0.02, 0.17), mat=RUB, bev=0.02)
            n.box((0.1, 0.11, 0.22), loc=(x, 0.06, 0.29), mat=RUB, bev=0.02)
        n.box((0.3, 0.2, 0.12), loc=(-0.02, 0.08, H - 0.26), mat=PLAS, bev=0.02)


def locker_door(n, W=0.5, H=1.9, M=None, number='12'):
    """Door leaf in its own frame: hinge line at local origin (x=0), leaf extends along +X, outside = -Y."""
    M = M or Matrix.Identity(4)
    w, h, t = W - 0.012, H - 0.16, 0.022
    n.box((w, t, h), M=M @ T(w / 2, -t / 2, 0.11 + h / 2), mat=PAINT, bev=0.006)
    for zc in (0.11 + h - 0.18, 0.11 + 0.16):                     # louvre slots top and bottom
        for k in range(4):
            n.box((w * 0.6, 0.008, 0.014), M=M @ T(w / 2, -t - 0.002, zc - 0.045 + k * 0.03) @ R(-35, 'X'), mat=DARK, bev=0.0, sl=None)
    n.box((0.12, 0.004, 0.06), M=M @ T(w / 2, -t - 0.002, 0.11 + h - 0.35), mat=BARE, bev=0.0, sl=None)      # name card
    label(n, number, M @ face_frame(V((w / 2, -t, 0.11 + h - 0.45)), (0, -1, 0)), h=0.05, mat=BARE)
    n.box((0.03, 0.03, 0.16), M=M @ T(w - 0.06, -t - 0.015, 0.11 + h * 0.52), mat=DARK, bev=0.006)           # handle
    n.box((0.04, 0.012, 0.05), M=M @ T(w - 0.06, -t - 0.035, 0.11 + h * 0.52 - 0.1), mat=BARE, bev=0.0, sl=None)  # hasp
    n.add(md_torus(0.018, 0.004, None, 12, 6), BARE, M=M @ T(w - 0.06, -t - 0.04, 0.11 + h * 0.52 - 0.135))
    for zz in (0.3, h - 0.1):
        n.cyl(0.008, 0.08, M=M @ T(0.0, -t / 2, 0.11 + zz), mat=DARK, segs=8)                                  # hinges


@prop('floor')
def locker(n):
    """Steel personnel locker 0.5 x 0.5 x 2.0 m (closed), number 12."""
    locker_carcass(n)
    locker_door(n, M=T(-0.244, -0.25, 0))


@prop('floor')
def locker_open(n):
    """Same locker with the door swung open 105 deg toward the viewer; helmet, boots and a bag inside."""
    locker_carcass(n, interior=True)
    locker_door(n, M=T(-0.244, -0.25, 0) @ R(-105, 'Z'), number='07')


# ======================================================================================= TOOLS / BENCH
@prop('floor')
def toolbox(n):
    """Red cantilever toolbox 0.56 x 0.26 x 0.32 m with carry handle and latches."""
    L_, W_, H_ = 0.56, 0.26, 0.22
    n.box((L_, W_, H_), loc=(0, 0, H_ / 2), mat=RED, bev=0.008)
    n.box((L_ + 0.006, W_ + 0.006, 0.02), loc=(0, 0, 0.012), mat=DARK, bev=0.004)
    for sy in (-1, 1):   # two lid halves (cantilever trays)
        n.box((L_ + 0.004, W_ / 2, 0.06), loc=(0, sy * W_ / 4, H_ + 0.03), mat=RED, bev=0.008)
        n.cyl(0.006, L_ - 0.04, M=T(0, sy * (W_ / 2 + 0.002), H_ - 0.004) @ R(90, 'Y'), mat=DARK, segs=6)
    for sx in (-1, 1):
        n.box((0.014, 0.18, 0.012), loc=(sx * 0.2, 0, H_ + 0.066), mat=DARK, bev=0.0, sl=None)
        n.box((0.014, 0.012, 0.09), loc=(sx * 0.2, 0, H_ + 0.11), mat=DARK, bev=0.0, sl=None)
        latch(n, V((sx * (L_ / 2 + 0.002), 0.0, H_ - 0.02)), (sx, 0, 0), s=0.45)
    n.cyl(0.014, 0.42, M=T(0, 0, H_ + 0.16) @ R(90, 'Y'), mat=RUB, segs=10, chamfer=0.004)
    label(n, '3', face_frame(V((0.18, -(W_ / 2 + 0.001), 0.1)), (0, -1, 0)), h=0.06, mat=BARE)
    n.box((0.16, 0.003, 0.05), loc=(-0.12, -(W_ / 2 + 0.002), 0.13), mat=BARE, bev=0.0, sl=None)


def wrench(n, M, L_=0.3, mat=BARE):
    n.box((L_, 0.012, 0.03), M=M, mat=mat, bev=0.0, sl=None)
    for s in (-1, 1):
        ring = md_plate(circle_pts(0.03, 12), 0.012, None, holes=[circle_pts(0.016, 6)], center=True)
        n.add(ring.xf(M @ T(s * L_ / 2, 0, 0) @ R(90, 'X')), mat, bev=0.0)


@prop('floor')
def workbench(n):
    """Steel workbench 2.0 x 0.8 x 0.92 m: steel top, drawer unit, lower shelf, pegboard with tools, vise."""
    Lx, Wy, Ht = 2.0, 0.8, 0.92
    n.box((Lx, Wy, 0.05), loc=(0, 0, Ht - 0.025), mat=DARK, bev=0.008, dens=0.5)
    n.box((Lx + 0.01, 0.06, 0.07), loc=(0, -Wy / 2 + 0.03, Ht - 0.06), mat=BARE, bev=0.006)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.box((0.06, 0.06, Ht - 0.05), loc=(sx * (Lx / 2 - 0.05), sy * (Wy / 2 - 0.05), (Ht - 0.05) / 2), mat=PAINT, bev=0.008)
            n.cyl(0.04, 0.012, M=T(sx * (Lx / 2 - 0.05), sy * (Wy / 2 - 0.05), 0.006), mat=DARK, segs=10)
        n.box((0.05, Wy - 0.1, 0.05), loc=(sx * (Lx / 2 - 0.05), 0, 0.2), mat=PAINT, bev=0.006)
    n.box((Lx - 0.1, Wy - 0.1, 0.02), loc=(0, 0, 0.23), mat=PAINT, bev=0.004)
    n.box((Lx - 0.1, 0.05, 0.08), loc=(0, Wy / 2 - 0.05, Ht - 0.12), mat=PAINT, bev=0.006)
    # drawer unit (right)
    dx = Lx / 2 - 0.35
    n.box((0.55, Wy - 0.12, 0.6), loc=(dx, 0.0, Ht - 0.35), mat=PAINT, bev=0.008)
    for k in range(3):
        z = Ht - 0.15 - k * 0.19
        n.box((0.5, 0.02, 0.16), loc=(dx, -Wy / 2 + 0.05, z), mat=PAINT, bev=0.004)
        n.box((0.22, 0.03, 0.025), loc=(dx, -Wy / 2 + 0.03, z + 0.03), mat=BARE, bev=0.004)
    # stuff on the shelf: a crate of parts
    n.box((0.5, 0.4, 0.2), loc=(-0.5, 0.05, 0.34), mat=PLAS, bev=0.012)
    # pegboard back panel with tools
    pb_y = Wy / 2 - 0.01
    n.box((Lx - 0.1, 0.02, 0.8), loc=(0, pb_y, Ht + 0.45), mat=PAINT, bev=0.004)
    for sx in (-1, 1):
        n.box((0.05, 0.05, 0.85), loc=(sx * (Lx / 2 - 0.05), pb_y, Ht + 0.42), mat=PAINT, bev=0.006)
    for i in range(16):
        for j in range(7):
            if (i * 7 + j) % 3 == 0: continue
            n.box((0.012, 0.006, 0.012), loc=(-0.8 + i * 0.107, pb_y - 0.011, Ht + 0.12 + j * 0.1), mat=DARK, bev=0.0, sl=None)
    for k, (x, z, L_) in enumerate(((-0.75, 1.5, 0.28), (-0.6, 1.47, 0.24), (-0.45, 1.45, 0.2))):
        wrench(n, T(x, pb_y - 0.03, z) @ R(90, 'Y'), L_)
    n.cyl(0.014, 0.32, M=T(-0.2, pb_y - 0.03, 1.38), mat=RUB, segs=8)                                   # hammer
    n.box((0.13, 0.04, 0.04), loc=(-0.2, pb_y - 0.03, 1.55), mat=DARK, bev=0.006)
    n.cyl(0.012, 0.18, M=T(0.0, pb_y - 0.03, 1.45), mat=PLAS, segs=8)                                   # screwdrivers
    n.cyl(0.004, 0.12, M=T(0.0, pb_y - 0.03, 1.3), mat=BARE, segs=6)
    n.cyl(0.012, 0.18, M=T(0.08, pb_y - 0.03, 1.45), mat=RED, segs=8)
    n.cyl(0.004, 0.12, M=T(0.08, pb_y - 0.03, 1.3), mat=BARE, segs=6)
    # bench vise on the left front corner
    vx = -Lx / 2 + 0.3
    n.box((0.2, 0.22, 0.05), loc=(vx, -Wy / 2 + 0.14, Ht + 0.025), mat=PAINT, bev=0.008)
    n.box((0.16, 0.12, 0.12), loc=(vx, -Wy / 2 + 0.16, Ht + 0.11), mat=PAINT, bev=0.01)
    n.box((0.18, 0.03, 0.08), loc=(vx, -Wy / 2 + 0.085, Ht + 0.15), mat=BARE, bev=0.004)
    n.box((0.18, 0.03, 0.08), loc=(vx, -Wy / 2 + 0.035, Ht + 0.15), mat=BARE, bev=0.004)
    n.box((0.14, 0.05, 0.1), loc=(vx, -Wy / 2 + 0.0, Ht + 0.13), mat=PAINT, bev=0.008)
    n.cyl(0.012, 0.22, M=T(vx, -Wy / 2 - 0.05, Ht + 0.12) @ R(90, 'X'), mat=BARE, segs=8)
    n.cyl(0.008, 0.2, M=T(vx, -Wy / 2 - 0.15, Ht + 0.12) @ R(90, 'Y'), mat=BARE, segs=6)
    # work lamp on an arm
    n.cyl(0.05, 0.03, M=T(0.55, pb_y - 0.05, Ht + 0.015), mat=DARK, segs=12)
    n.sweep([V((0.55, pb_y - 0.05, Ht + 0.03)), V((0.55, pb_y - 0.1, Ht + 0.5)), V((0.45, pb_y - 0.3, Ht + 0.62))], circle_profile(0.01, 6), mat=DARK, caps=True)
    n.cyl(0.07, 0.12, M=T(0.42, pb_y - 0.34, Ht + 0.58) @ R(-30, 'X'), r2=0.04, mat=DARK, segs=14)
    n.cyl(0.055, 0.01, M=T(0.415, pb_y - 0.37, Ht + 0.53) @ R(-30, 'X'), mat=WHITE, segs=14)


# ======================================================================================= MEDICAL
@prop('floor')
def stretcher(n):
    """Wheeled stretcher (gurney) 2.0 x 0.62 m, mattress at 0.86 m, side rails, push handles, strap."""
    Lx, Wy, zt = 1.95, 0.6, 0.78
    for sy in (-1, 1):
        n.cyl(0.018, Lx, M=T(0, sy * (Wy / 2 - 0.02), zt) @ R(90, 'Y'), mat=CHROME, segs=10)
    for x in (-Lx / 2 + 0.02, Lx / 2 - 0.02, -0.3, 0.3):
        n.cyl(0.015, Wy - 0.04, M=T(x, 0, zt) @ R(90, 'X'), mat=CHROME, segs=8)
    # mattress
    n.box((Lx - 0.05, Wy - 0.06, 0.08), loc=(0, 0, zt + 0.06), mat=PLAS, bev=0.03, dens=0.3)
    n.box((0.35, Wy - 0.12, 0.06), loc=(-Lx / 2 + 0.25, 0, zt + 0.13), mat=PLAS, bev=0.025)          # pillow
    # scissor legs + base frame + casters
    for sy in (-1, 1):
        y = sy * (Wy / 2 - 0.08)
        for s in (-1, 1):
            p0 = V((s * 0.55, y, 0.18)); p1 = V((-s * 0.55, y, zt - 0.03))
            n.sweep([p0, p1], circle_profile(0.016, 8), mat=DARK, caps=True)
        n.cyl(0.02, 1.3, M=T(0, y, 0.16) @ R(90, 'Y'), mat=DARK, segs=10)
    n.cyl(0.025, Wy - 0.16, M=T(0, 0, (0.18 + zt) / 2) @ R(90, 'X'), mat=DARK, segs=10)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = V((sx * 0.62, sy * (Wy / 2 - 0.08), 0.0))
            n.box((0.05, 0.05, 0.04), loc=c + V((0, 0, 0.13)), mat=DARK, bev=0.0, sl=None)
            n.cyl(0.055, 0.035, M=T(c + V((0, 0, 0.055))) @ R(90, 'X'), mat=RUB, segs=14, chamfer=0.008)
            n.box((0.015, 0.05, 0.07), loc=c + V((0, 0, 0.09)), mat=DARK, bev=0.0, sl=None)
    for sx in (-1, 1):
        n.cyl(0.02, Wy - 0.12, M=T(sx * 0.62, 0, 0.15) @ R(90, 'X'), mat=DARK, segs=10)
    # push handles at the head end, side rails (folded down), strap
    for sy in (-1, 1):
        n.sweep([V((-Lx / 2, sy * (Wy / 2 - 0.02), zt)), V((-Lx / 2 - 0.12, sy * (Wy / 2 - 0.02), zt + 0.05)), V((-Lx / 2 - 0.15, sy * (Wy / 2 - 0.02), zt + 0.2))],
                circle_profile(0.016, 8), mat=CHROME, caps=True)
        n.cyl(0.02, 0.12, M=T(-Lx / 2 - 0.15, sy * (Wy / 2 - 0.02), zt + 0.2), mat=RUB, segs=10)
        n.cyl(0.012, 1.1, M=T(0.1, sy * (Wy / 2 + 0.01), zt + 0.04) @ R(90, 'Y'), mat=CHROME, segs=8)
        for x in (-0.4, 0.6):
            n.box((0.02, 0.02, 0.05), loc=(x, sy * (Wy / 2 + 0.01), zt + 0.015), mat=DARK, bev=0.0, sl=None)
    for x in (0.15,):
        n.box((0.06, Wy + 0.02, 0.012), loc=(x, 0, zt + 0.106), mat=RUB, bev=0.0, sl=None)
        n.box((0.07, 0.03, 0.03), loc=(x, Wy / 2 + 0.01, zt + 0.1), mat=BARE, bev=0.0, sl=None)


@prop('floor')
def body_bag(n):
    """Sealed black body bag on the floor: a body's volume (head, shoulders, chest, hips, legs, feet) under heavy
    vinyl, flat welded rim, J-zipper, six webbing carry handles, toe tag.  Head toward -X."""
    Lx, Wy = 1.98, 0.68
    d = md_box((Lx, Wy, 0.02), dens=0.03, sl=None).xf(T(0, 0, 0.01))
    # (cx, cy, ax, ay, height)  - body parts as half-ellipsoids
    parts = [(-0.80, 0.0, 0.13, 0.10, 0.20), (-0.62, 0.0, 0.07, 0.07, 0.13),
             (-0.47, 0.0, 0.14, 0.25, 0.21), (-0.24, 0.0, 0.22, 0.22, 0.25), (0.02, 0.0, 0.18, 0.19, 0.21),
             (0.20, 0.0, 0.14, 0.20, 0.20),
             (0.40, 0.095, 0.26, 0.085, 0.16), (0.40, -0.095, 0.26, 0.085, 0.16),
             (0.70, 0.09, 0.2, 0.065, 0.12), (0.70, -0.09, 0.2, 0.065, 0.12),
             (0.86, 0.10, 0.075, 0.065, 0.15), (0.86, -0.10, 0.075, 0.065, 0.15),
             (-0.30, 0.25, 0.25, 0.06, 0.11), (-0.30, -0.25, 0.25, 0.06, 0.11),      # arms along the body
             (0.0, 0.26, 0.1, 0.06, 0.09), (0.0, -0.26, 0.1, 0.06, 0.09)]

    def body_h(x, y):
        acc = 0.0
        for (cx, cy, ax, ay, hz) in parts:
            e = 1.0 - ((x - cx) / ax) ** 2 - ((y - cy) / ay) ** 2
            if e > -0.6:
                h = hz * math.sqrt(max(e, 0.0)) if e > 0 else 0.0
                acc += math.exp(28.0 * h)
        return math.log(acc) / 28.0 if acc > 0 else 0.0

    OFFS = [(0.0, 0.0)] + [(0.045 * math.cos(k * TAU / 6), 0.045 * math.sin(k * TAU / 6)) for k in range(6)]

    def soft_h(x, y):   # the vinyl bridges small features: blurred body height field (7 taps, r = 4.5 cm)
        return sum(body_h(x + dx, y + dy) for dx, dy in OFFS) / len(OFFS)

    def half_w(x):      # bag outline: rounded head end, tapering toward the feet
        u = (x + Lx / 2) / Lx
        w = Wy / 2 * (0.92 + 0.08 * math.sin(PI * min(1.0, u * 1.6))) * (1.0 - 0.18 * smooth01((u - 0.55) / 0.45))
        return w

    def shape(p):
        x, y = p.x, p.y
        yy = y / (Wy / 2) * half_w(x)
        ex = abs(x) / (Lx / 2)
        rim = 1.0 - smooth01((max(abs(yy) / half_w(x), ex ** 3) - 0.86) / 0.14)      # flat welded rim
        if p.z > 0.015:
            hb = soft_h(x, yy)
            # vinyl drapes: the sheet bridges between body parts (blur toward a tent), wrinkles across the body
            sheet = 0.03 + 0.55 * hb
            z = max(hb, sheet) * rim + 0.006
            z += 0.007 * math.sin(x * 21 + 3.0 * math.sin(y * 9)) * rim * smooth01(hb / 0.05)
        else:
            z = 0.0
        return V((x * (1 - 0.01 * (1 - rim)), yy, z))
    d.deform(shape)
    n.add(d, RUB, bev=0.0)
    # welded rim seam (flat strip just inside the outline)
    for sy in (-1, 1):
        pts = [shape(V((x, sy * (Wy / 2 - 0.035), 0.02))) + V((0, 0, 0.003)) for x in [(-Lx / 2 + 0.06) + k * (Lx - 0.12) / 30 for k in range(31)]]
        n.sweep(pts, rect_profile(0.012, 0.004), mat=RUB, caps=True)
    # J-zipper: down the centre line from the chest to the feet, hooked around the head
    zp = []
    for k in range(34):
        x = 0.78 - k * (1.42 / 33)
        zp.append(V((x, 0.03 * math.sin(x * 3.0), 0.02)))
    for k in range(1, 11):
        a = PI * k / 10
        zp.append(V((-0.64 - 0.17 * math.sin(a), 0.17 * (1 - math.cos(a)) * 0.9, 0.02)))
    zp = [shape(p) + V((0, 0, 0.005)) for p in zp]
    n.sweep(zp, rect_profile(0.02, 0.006), mat=DARK, caps=True)
    pull = zp[-4]
    n.box((0.045, 0.018, 0.006), loc=pull + V((0.01, 0.03, 0.004)), rot=(0, 0, 70), mat=BARE, bev=0.0, sl=None)
    n.box((0.018, 0.012, 0.008), loc=pull + V((0, 0, 0.004)), mat=BARE, bev=0.0, sl=None)
    for sy in (-1, 1):              # webbing carry handles
        for x in (-0.55, 0.05, 0.62):
            y0 = sy * (half_w(x) - 0.03)
            pts = [V((x - 0.07, y0, 0.012)), V((x - 0.06, y0 + sy * 0.06, 0.018)), V((x, y0 + sy * 0.075, 0.02)),
                   V((x + 0.06, y0 + sy * 0.06, 0.018)), V((x + 0.07, y0, 0.012))]
            n.sweep(spline(pts, 3), rect_profile(0.035, 0.006), mat=PLAS, caps=True)
    t = shape(V((0.95, 0.12, 0.02)))
    n.sweep([t + V((-0.02, 0.0, 0.004)), t + V((0.03, 0.03, 0.006)), t + V((0.07, 0.06, 0.004))], circle_profile(0.0015, 4), mat=BARE, caps=True)
    n.box((0.08, 0.05, 0.003), loc=t + V((0.1, 0.085, 0.003)), rot=(0, 0, 35), mat=PLAS, bev=0.0, sl=None)
    n.box((0.06, 0.03, 0.002), loc=t + V((0.1, 0.085, 0.005)), rot=(0, 0, 35), mat=BARE, bev=0.0, sl=None)


# ======================================================================================= DEBRIS
def bend_arc(p, a, w, axis_p0, axis_u):
    """Bend a flat (local z = thickness) sheet upward about an in-plane fold line (point axis_p0, unit dir axis_u):
    zero bend for s<0, an arc of angle a over 0<s<w, rigid beyond."""
    u = axis_u; nrm = V((-u.y, u.x, 0.0))
    q = V((p.x, p.y, 0.0)) - axis_p0
    s = q.dot(nrm); along = q.dot(u); z = p.z
    if s <= 0 or a == 0: return p
    R_ = w / a
    if s <= w:
        th = s / R_
        s2 = (R_ - z) * math.sin(th); z2 = R_ - (R_ - z) * math.cos(th)
    else:
        s2 = (R_ - z) * math.sin(a) + (s - w) * math.cos(a)
        z2 = R_ - (R_ - z) * math.cos(a) + (s - w) * math.sin(a)
    xy = axis_p0 + u * along + nrm * s2
    return V((xy.x, xy.y, z2))


def crumple(p, seed, amp=0.02, f=6.0):
    return amp * (math.sin(p.x * f + seed) * math.cos(p.y * f * 0.8 + seed * 1.7) + 0.5 * math.sin(p.x * f * 2.3 - p.y * f * 1.9 + seed * 3.1))


@prop('floor')
def debris_panel(n):
    """Torn-off wall panel (2.2 x 1.3 m) lying on the floor: stiffener ribs up, one end folded up ~40 deg along a
    skewed crease, ripped corner with bent tongue, a few sheared bolts in the edge holes."""
    outline = [(-1.1, -0.65), (0.55, -0.65), (0.64, -0.55), (0.71, -0.62), (0.83, -0.47), (0.9, -0.56), (1.02, -0.38),
               (1.1, -0.42), (1.1, 0.65), (-1.1, 0.65)]
    holes = [circle_pts(0.012, 6, x, y) for x in (-1.04, -0.6, -0.15, 0.3) for y in (-0.6, 0.6)]
    d = md_plate(outline, 0.012, None, holes=holes, dens=0.06, center=True)
    p0, u = V((0.18, -0.65, 0.0)), V((-0.15, 1.3, 0.0)).normalized()
    parts = [(d, PAINT)]
    for y in (-0.38, 0.0, 0.38):          # hat-section stiffeners on the visible (inner) face
        r_ = md_box((2.12, 0.06, 0.045), sl=None, dens=0.06).xf(T(-0.02, y, 0.006 + 0.0225))
        parts.append((r_, PAINT))
        lip = md_box((2.12, 0.12, 0.004), sl=None, dens=0.06).xf(T(-0.02, y, 0.008))
        parts.append((lip, DARK))
    for x in (-0.75, -0.1):
        parts.append((md_box((0.05, 1.2, 0.035), sl=None, dens=0.06).xf(T(x, 0.0, 0.006 + 0.0175)), PAINT))

    def deform(p):
        q = V((p.x, p.y, p.z))
        q.z += crumple(q, 1.3, 0.012, 5.0) * smooth01((q.x + 0.3) / 1.2)
        q.z += 0.08 * math.exp(-((q.x - 0.85) ** 2 + (q.y + 0.5) ** 2) / 0.03)      # ripped corner curls up
        q = bend_arc(q, math.radians(38), 0.22, p0, u)
        return q
    Mpose = T(0, 0, 0.0085)
    for md_, m in parts:
        md_.deform(deform)
        n.add(md_.xf(Mpose), m, bev=0.0)
    for (x, y) in ((-1.04, 0.6), (-0.6, -0.6), (0.3, 0.6), (-0.15, -0.6)):
        q = Mpose @ deform(V((x, y, 0.006)))
        n.hardware(md_bolt(0.016, True, length=0.03), BARE, T(q) @ R(12, 'X'))
    n.extras['note'] = 'bent wall panel lying on the floor (ribs up)'


def wreck_pipe(n, pts, r, mat, sides=12, crush=0.0):
    """Pipe with hard kinks; flattened (crush 0..1) around the inner kink points; open, sheared ends with rims."""
    P = [V(p) for p in pts]
    path = pipe_corners(P, r * 1.6)
    kinks = P[1:-1]
    prof = circle_profile(r, sides)
    d = md_sweep(path, prof, None, caps=False)
    if crush > 0:
        for i, v in enumerate(d.v):
            p = V(v)
            for kp in kinks:
                dd = (p - kp).length
                if dd < r * 4:
                    f = crush * (1 - dd / (r * 4))
                    p.z = kp.z + (p.z - kp.z) * (1 - 0.6 * f)
            d.v[i] = tuple(p)
    n.add(d, mat, bev=0.0)
    for a, b in ((path[0], path[1]), (path[-1], path[-2])):
        dirn = (a - b).normalized()
        n.add(md_tube(r, r * 0.86, 0.006, segs=sides).xf(frame(a, dirn)), DARK, bev=0.0)
        n.add(md_tube(r * 0.86, r * 0.8, r * 3, segs=sides).xf(frame(a - dirn * r * 1.5, dirn)), RUST, bev=0.0)   # inside


@prop('floor')
def debris_pile(n):
    """Collapsed junk pile ~2.6 x 2.0 x 0.9 m: crumpled panels, kinked pipes, a torn I-beam, cable, loose bolts."""
    rnd = random.Random(7)
    # crumpled plates, stacked
    for k in range(7):
        w, h = rnd.uniform(0.7, 1.3), rnd.uniform(0.45, 0.85)
        d = md_plate(rounded_rect(w, h, 0.03, 1), 0.012, None, dens=0.07, center=True)
        a = math.radians(rnd.uniform(15, 55)) * (-0.6 if k in (4, 6) else 1.0)     # only upper sheets droop; nothing folds into the floor
        ax0 = V((rnd.uniform(-0.2, 0.2), -h / 2, 0)); ax_u = V((rnd.uniform(-0.3, 0.3), 1.0, 0)).normalized()
        seed = rnd.uniform(0, 9)
        d.deform(lambda p, a=a, ax0=ax0, ax_u=ax_u, seed=seed: bend_arc(V((p.x, p.y, p.z + crumple(p, seed, 0.025, 5.0))), a, 0.15, ax0, ax_u))
        M = T(rnd.uniform(-0.7, 0.7), rnd.uniform(-0.5, 0.5), 0.02 + k * 0.07) @ R(rnd.uniform(0, 360), 'Z') @ R(rnd.uniform(-1, 1) * (3 + 1.8 * k), 'X')
        n.add(d.xf(M), [PAINT, RUST, DARK, RED, RUST, PAINT, HAZ][k], bev=0.0)
        if k in (0, 3, 5):   # a stiffener still riveted on
            rib = md_box((w * 0.9, 0.05, 0.04), sl=None, dens=0.08).xf(T(0, 0, 0.026))
            rib.deform(lambda p, a=a, ax0=ax0, ax_u=ax_u, seed=seed: bend_arc(V((p.x, p.y, p.z + crumple(p, seed, 0.025, 5.0))), a, 0.15, ax0, ax_u))
            n.add(rib.xf(M), DARK, bev=0.0)
    # kinked / crushed pipes poking out of the pile
    pipes = [([(-1.3, -0.4, 0.07), (-0.4, -0.2, 0.25), (0.3, 0.1, 0.45), (0.65, 0.5, 0.75)], 0.07, DARK, 0.8),
             ([(1.25, -0.5, 0.06), (0.5, -0.35, 0.2), (-0.1, 0.25, 0.3)], 0.055, RUST, 0.6),
             ([(-0.9, 0.75, 0.05), (-0.3, 0.45, 0.2), (0.2, 0.55, 0.35), (0.9, 0.85, 0.12)], 0.045, BARE, 0.4),
             ([(0.2, -0.9, 0.09), (0.35, -0.3, 0.35), (0.25, 0.2, 0.62)], 0.09, PAINT, 0.5)]
    for pts, r, m, cr in pipes:
        wreck_pipe(n, pts, r, m, sides=12, crush=cr)
    # torn I-beam stub leaning on the pile
    Mb = T(0.75, -0.25, 0.17) @ R(28, 'Z') @ R(-16, 'Y')                # low end resting on the floor
    for (sx, sy, sz, z) in ((1.1, 0.2, 0.018, 0.0), (1.1, 0.2, 0.018, 0.25), (1.1, 0.014, 0.25, 0.125)):
        bx = md_box((sx, sy, sz), sl=None, dens=0.1).xf(T(0, 0, z))
        bx.deform(lambda p: V((p.x, p.y + 0.06 * smooth01((p.x - 0.3) / 0.25) * (p.z / 0.25), p.z - 0.05 * smooth01((p.x - 0.3) / 0.25))))
        n.add(bx.xf(Mb), RUST, bev=0.0)
    # a dead cable snaking through
    cab = [V((-1.4, 0.2, 0.02)), V((-0.9, 0.0, 0.1)), V((-0.5, -0.4, 0.3)), V((0.0, -0.55, 0.35)), V((0.6, -0.8, 0.1)), V((1.2, -0.9, 0.02))]
    n.sweep(spline(cab, 6), circle_profile(0.022, 8), mat=RUB, caps=True)
    for k in range(14):
        n.hardware(md_bolt(rnd.uniform(0.014, 0.026), rnd.random() < 0.5, length=rnd.uniform(0.02, 0.06)), BARE,
                   T(rnd.uniform(-1.2, 1.2), rnd.uniform(-1.0, 0.9), 0.012) @ R(rnd.uniform(70, 110), 'X') @ R(rnd.uniform(0, 360), 'Y'))


# ======================================================================================= CABLES / BOTTLES
@prop('floor', col='prism')
def cable_coil(n):
    """Coil of heavy power cable (~6 turns) on the floor with a trailing end and plug."""
    pts = []
    turns = 5.5
    for k in range(int(turns * 28) + 1):
        t = k / 28
        a = TAU * t
        layer = int(t)
        r = 0.36 + 0.06 * (layer % 2) + 0.01 * math.sin(a * 3)
        z = 0.035 + 0.06 * min(layer, 2) + 0.012 * math.sin(a + layer)
        pts.append(V((r * math.cos(a), r * math.sin(a), z)))
    end = pts[-1]
    pts += [end + V((0.15, -0.05, -0.02)), V((0.75, -0.25, 0.035)), V((1.1, -0.2, 0.035))]
    n.sweep(spline(pts, 2), circle_profile(0.032, 10), mat=RUB, caps=True)
    # plug
    n.cyl(0.05, 0.16, M=T(1.18, -0.2, 0.05) @ R(90, 'Y'), mat=PLAS, segs=14, chamfer=0.01)
    n.cyl(0.055, 0.04, M=T(1.27, -0.2, 0.05) @ R(90, 'Y'), mat=HAZ, segs=14)
    for k in range(3):
        a = TAU * k / 3
        n.cyl(0.006, 0.03, M=T(1.3, -0.2 + 0.025 * math.cos(a), 0.05 + 0.025 * math.sin(a)) @ R(90, 'Y'), mat=BARE, segs=6)
    # tie wraps on the coil
    for a in (0.3, 2.4, 4.5):
        n.add(md_torus(0.09, 0.008, None, 16, 4), PLAS, M=T(0.39 * math.cos(a), 0.39 * math.sin(a), 0.1) @ R(math.degrees(a), 'Z') @ R(90, 'X'))


@prop('floor', col='prism')
def fire_extinguisher(n):
    """6 kg fire extinguisher (0.62 m), red body, valve head, lever, gauge, hose and horn."""
    r = 0.085
    n.lathe([(0, 0.0), (r - 0.01, 0.0), (r, 0.015), (r, 0.46)] + [(r * math.cos(math.radians(a)), 0.46 + r * 0.7 * math.sin(math.radians(a))) for a in range(15, 76, 15)] +
            [(0.022, 0.53), (0.022, 0.55), (0, 0.55)], mat=RED, segs=28)
    n.lathe([(0, 0.0), (r + 0.006, 0.0), (r + 0.006, 0.03), (r - 0.002, 0.035)], mat=DARK, segs=28, sl=None)
    n.cyl(0.03, 0.07, M=T(0, 0, 0.58), mat=CHROME, segs=12)
    n.box((0.05, 0.04, 0.05), loc=(0.02, 0, 0.62), mat=CHROME, bev=0.006)
    n.box((0.16, 0.025, 0.012), loc=(0.06, 0, 0.66), rot=(0, 8, 0), mat=BARE, bev=0.0, sl=None)      # lever
    n.box((0.13, 0.025, 0.012), loc=(0.05, 0, 0.635), rot=(0, 2, 0), mat=BARE, bev=0.0, sl=None)    # handle
    n.add(md_torus(0.012, 0.0025, None, 10, 4), HAZ, M=T(-0.01, 0.022, 0.64) @ R(90, 'X'))         # pin ring
    n.cyl(0.018, 0.012, M=frame(V((-0.03, -0.0, 0.615)), (-1, 0, 0)), mat=DARK, segs=12)          # gauge
    n.cyl(0.015, 0.002, M=frame(V((-0.037, -0.0, 0.615)), (-1, 0, 0)), mat=PLAS, segs=12)
    hose_pts = [V((0.04, 0.0, 0.6)), V((0.1, 0.0, 0.57)), V((0.11, 0.0, 0.4)), V((0.1, 0.0, 0.25)), V((0.095, -0.04, 0.15))]
    n.sweep(spline(hose_pts, 5), circle_profile(0.011, 8), mat=RUB, caps=True)
    n.cyl(0.014, 0.12, M=T(0.095, -0.06, 0.1) @ R(25, 'X'), r2=0.022, mat=PLAS, segs=12)
    n.box((0.008, 0.03, 0.03), loc=(r + 0.004, 0.0, 0.38), mat=PLAS, bev=0.0, sl=None)            # hose clip
    n.box((0.09, 0.004, 0.12), loc=(0, -(r + 0.001), 0.28), mat=PAINT, bev=0.0, sl=None)          # instruction label


def gas_bottle(n, c, r=0.115, H=1.45, body=PAINT, band=HAZ, cap=True):
    c = V(c)
    prof = [(0, 0.0), (r - 0.015, 0.0), (r, 0.02), (r, H - 0.22)] + \
           [(r * math.cos(math.radians(a)), H - 0.22 + r * 0.9 * math.sin(math.radians(a))) for a in range(15, 76, 15)] + [(0.035, H - 0.1), (0.035, H - 0.08), (0, H - 0.08)]
    n.lathe(prof, M=T(c), mat=body, segs=24)
    n.add(md_tube(r + 0.003, r - 0.01, 0.12, segs=24), band, M=T(c + V((0, 0, H - 0.3))))
    n.add(md_tube(r + 0.006, r - 0.01, 0.05, segs=24), DARK, M=T(c + V((0, 0, 0.025))))      # foot ring
    n.cyl(0.04, 0.03, M=T(c + V((0, 0, H - 0.065))), mat=DARK, segs=12)                        # neck ring
    if cap:   # tulip valve guard
        n.lathe([(0.04, 0.0), (0.06, 0.03), (0.065, 0.16), (0.055, 0.17), (0.05, 0.03), (0.0, 0.03)],
                M=T(c + V((0, 0, H - 0.05))), mat=DARK, segs=14, sl=None)
        n.cyl(0.012, 0.08, M=T(c + V((0, 0, H + 0.03))), mat=BARE, segs=8)
    else:
        n.cyl(0.02, 0.1, M=T(c + V((0, 0, H))), mat=BARE, segs=10)
        n.box((0.04, 0.05, 0.03), loc=c + V((0.03, 0, H + 0.03)), mat=BARE, bev=0.004)
        n.add(md_torus(0.04, 0.008, None, 12, 6), RED, M=T(c + V((0, 0, H + 0.08))))


@prop('floor', col='prism')
def gas_cylinder(n):
    """Industrial gas cylinder 230 mm x 1.55 m with hazard shoulder band and valve guard."""
    gas_bottle(n, (0, 0, 0))


@prop('floor')
def gas_cylinder_rack(n):
    """Steel rack (1.3 x 0.45 x 2.0 m) holding four cylinders with chains, sloped rain roof."""
    Lx, Wy, H = 1.3, 0.45, 1.92
    for sx in (-1, 1):
        for sy in (-1, 1):
            n.box((0.05, 0.05, H), loc=(sx * (Lx / 2 - 0.025), sy * (Wy / 2 - 0.025), H / 2), mat=HAZ, bev=0.006)
            n.box((0.12, 0.12, 0.012), loc=(sx * (Lx / 2 - 0.025), sy * (Wy / 2 - 0.025), 0.006), mat=DARK, bev=0.0, sl=None)
        for z in (0.1, 1.05):
            n.box((0.04, Wy - 0.05, 0.04), loc=(sx * (Lx / 2 - 0.025), 0, z), mat=HAZ, bev=0.004)
    for z in (0.1, 1.05):
        n.box((Lx - 0.05, 0.04, 0.04), loc=(0, Wy / 2 - 0.025, z), mat=HAZ, bev=0.004)
    n.box((Lx - 0.05, Wy - 0.05, 0.02), loc=(0, 0, 0.11), mat=DARK, bev=0.0, sl=None)
    n.plate([(-Wy / 2 - 0.05, 0.0), (Wy / 2 + 0.05, 0.0), (Wy / 2 + 0.05, 0.12)], Lx + 0.06, M=PM((-Lx / 2 - 0.03, 0, H), (0, 1, 0), (0, 0, 1)),
            mat=PAINT, bev=0.004, sl=None)
    for k, x in enumerate((-0.45, -0.15, 0.15, 0.45)):
        gas_bottle(n, (x, 0.0, 0.12), body=[RED, PAINT, RED, PAINT][k], cap=(k % 2 == 0))
    # chains across the front at two heights
    for z in (0.75, 1.25):
        link = md_link(0.04, 0.016, 0.008, 10, 5)
        for k in range(int((Lx - 0.1) / 0.04)):
            x = -Lx / 2 + 0.07 + k * 0.04
            n.hardware(link, BARE, T(x, -0.135 - 0.01 * math.sin(k * 0.3), z - 0.02 * math.sin(PI * k / 30)) @ R(90, 'Y') @ R(90 * (k % 2), 'Z'))
    label(n, '02', face_frame(V((0.0, Wy / 2 + 0.002, 1.4)), (0, 1, 0)), h=0.08, plate_mat=PAINT)


# ======================================================================================= PALLET / BARRIER / O2
@prop('floor')
def pallet(n):
    """Pressed-steel pallet 1.2 x 1.0 x 0.15 m."""
    Lx, Wy = 1.2, 1.0
    for k in range(7):
        y = -Wy / 2 + 0.07 + k * (Wy - 0.14) / 6
        n.box((Lx, 0.12, 0.02), loc=(0, y, 0.14), mat=DARK, bev=0.004)
        for s in (-1, 1):
            n.box((Lx, 0.008, 0.035), loc=(0, y + s * 0.056, 0.12), mat=DARK, bev=0.0, sl=None)
    for x in (-Lx / 2 + 0.05, 0.0, Lx / 2 - 0.05):
        n.box((0.1, Wy, 0.02), loc=(x, 0, 0.1), mat=DARK, bev=0.004)
        for y in (-Wy / 2 + 0.06, 0.0, Wy / 2 - 0.06):
            n.box((0.1, 0.12, 0.08), loc=(x, y, 0.05), mat=DARK, bev=0.008)
        n.box((0.1, Wy, 0.015), loc=(x, 0, 0.0075), mat=DARK, bev=0.0, sl=None)
    n.box((0.18, 0.005, 0.06), loc=(0, -Wy / 2 - 0.0, 0.05), mat=HAZ, bev=0.0, sl=None)


@prop('floor')
def hazard_barrier(n):
    """Portable hazard barrier 1.6 x 0.5 x 1.05 m: A-frame feet, two striped boards, amber lamp."""
    Lx = 1.6
    for sx in (-1, 1):
        x = sx * (Lx / 2 - 0.05)
        n.sweep([V((x, -0.24, 0.03)), V((x, 0.0, 1.0)), V((x, 0.24, 0.03))], rect_profile(0.04, 0.03), mat=DARK, caps=True)
        for sy in (-1, 1):
            n.box((0.08, 0.1, 0.03), loc=(x, sy * 0.25, 0.015), mat=RUB, bev=0.006)
        n.box((0.03, 0.3, 0.025), loc=(x, 0, 0.35), mat=DARK, bev=0.0, sl=None)
    for z in (0.55, 0.86):
        n.box((Lx, 0.03, 0.2), loc=(0, -0.06 + (0.86 - z) * 0.0, z), mat=HAZ, bev=0.008)
        for sx in (-1, 1):
            n.bolts([face_frame(V((sx * (Lx / 2 - 0.05), -0.075, z)), (0, -1, 0))], size=0.012, washer=False)
    n.cyl(0.05, 0.03, M=T(Lx / 2 - 0.05, 0.0, 1.02), mat=DARK, segs=12)
    n.cyl(0.04, 0.08, M=T(Lx / 2 - 0.05, 0.0, 1.075), mat=AMBER, segs=12)
    n.cyl(0.045, 0.012, M=T(Lx / 2 - 0.05, 0.0, 1.12), mat=DARK, segs=12)


def gauge(n, c, normal, r=0.05, up=(0, 0, 1)):
    F = face_frame(V(c), normal, up)
    n.cyl(r, r * 0.5, M=F @ T(0, 0, r * 0.25), mat=DARK, segs=16, chamfer=r * 0.08)
    n.cyl(r * 0.86, 0.003, M=F @ T(0, 0, r * 0.5 + 0.001), mat=PLAS, segs=16)
    n.box((r * 0.08, r * 0.75, 0.003), M=F @ T(0, 0, r * 0.5 + 0.003) @ R(-40, 'Z') @ T(0, r * 0.3, 0), mat=REDL, bev=0.0, sl=None)


@prop('floor')
def oxygen_tank(n):
    """Mobile emergency oxygen tank: 0.45 m vessel on a two-wheel hand truck, regulator, gauges,
    coiled hose and a cyan status lamp."""
    r, H = 0.21, 1.25
    z0 = 0.16
    prof = [(0, z0 + 0.0)] + [(r * math.sin(math.radians(a)), z0 + r * 0.6 * (1 - math.cos(math.radians(a)))) for a in range(15, 91, 15)] + \
           [(r, z0 + H - 0.2)] + [(r * math.cos(math.radians(a)), z0 + H - 0.2 + r * 0.6 * math.sin(math.radians(a))) for a in range(15, 76, 15)] + \
           [(0.05, z0 + H - 0.04), (0, z0 + H - 0.04)]
    n.lathe(prof, M=T(0, 0.05, 0), mat=PAINT, segs=28)
    for z in (z0 + 0.35, z0 + 0.85):
        n.add(md_tube(r + 0.012, r - 0.005, 0.05, segs=28), DARK, M=T(0, 0.05, z))
    n.add(md_tube(r + 0.004, r - 0.005, 0.1, segs=28), HAZ, M=T(0, 0.05, z0 + H - 0.32))
    # hand truck frame
    for sx in (-1, 1):
        n.sweep([V((sx * 0.2, 0.22, 0.12)), V((sx * 0.2, 0.3, 0.3)), V((sx * 0.2, 0.32, 1.35)), V((sx * 0.14, 0.32, 1.55))], rect_profile(0.03, 0.03), mat=DARK, caps=True)
        n.cyl(0.13, 0.06, M=T(sx * 0.28, 0.22, 0.13) @ R(90, 'Y'), mat=RUB, segs=20, chamfer=0.015)
        n.cyl(0.06, 0.065, M=T(sx * 0.28, 0.22, 0.13) @ R(90, 'Y'), mat=BARE, segs=12)
    n.cyl(0.015, 0.62, M=T(0, 0.22, 0.13) @ R(90, 'Y'), mat=BARE, segs=8)
    n.box((0.45, 0.32, 0.02), loc=(0, 0.05, 0.13), mat=DARK, bev=0.004)
    n.cyl(0.015, 0.3, M=T(0, 0.32, 1.55) @ R(90, 'Y'), mat=RUB, segs=8)
    for z in (0.55, 1.1):    # retaining straps: band around the vessel + tabs to the frame uprights
        n.add(md_torus(r + 0.012, 0.008, None, 28, 5), DARK, M=T(0, 0.05, z))
        for sx in (-1, 1):
            n.box((0.03, 0.12, 0.02), loc=(sx * 0.17, 0.25, z), rot=(0, 0, sx * 35), mat=DARK, bev=0.0, sl=None)
    # regulator + gauges + hose + lamp
    zt = z0 + H - 0.04
    n.cyl(0.03, 0.08, M=T(0, 0.05, zt + 0.04), mat=CHROME, segs=12)
    n.box((0.1, 0.06, 0.06), loc=(0, 0.05, zt + 0.1), mat=CHROME, bev=0.008)
    for sx in (-1, 1):
        gauge(n, V((sx * 0.08, 0.05, zt + 0.1)), (sx, 0, 0), r=0.04)
    hose_pts = [V((0, 0.02, zt + 0.12)), V((0.05, -0.12, zt + 0.05)), V((0.18, -0.2, z0 + 0.9)), V((0.22, -0.1, z0 + 0.6)), V((0.15, -0.18, z0 + 0.45))]
    n.sweep(spline(hose_pts, 6), circle_profile(0.012, 8), mat=RUB, caps=True)
    n.box((0.08, 0.05, 0.07), loc=(0.15, -0.2, z0 + 0.42), mat=PLAS, bev=0.01)                  # mask / valve
    n.cyl(0.025, 0.04, M=T(-0.06, -0.0, zt + 0.15), mat=DARK, segs=10)
    n.cyl(0.02, 0.03, M=T(-0.06, -0.0, zt + 0.185), mat=CYAN, segs=10)
    label(n, '02', face_frame(V((0, 0.05 - r - 0.002, z0 + 0.6)), (0, -1, 0)), h=0.07, mat=DARK)


# ======================================================================================= WALL CONSOLE
@prop('wall')
def console_wall(n):
    """Wall control panel 1.1 x 0.8 m (centre 1.45 m), screen, button array, lamps, key switch, conduits."""
    zc = 1.45
    n.box((1.16, 0.04, 0.86), loc=(0, -0.02, zc), mat=DARK, bev=0.01)
    n.box((1.06, 0.14, 0.76), loc=(0, -0.11, zc), mat=PLAS, bev=0.02)
    # screen with hood
    Fs = face_frame(V((-0.18, -0.18, zc + 0.08)), (0, -1, 0))
    n.box((0.56, 0.4, 0.02), M=Fs @ T(0, 0, 0.01), mat=DARK, bev=0.006)
    n.box((0.5, 0.33, 0.004), M=Fs @ T(0, 0, 0.022), mat=SCREEN, bev=0.0, sl=None)
    n.box((0.6, 0.012, 0.08), M=Fs @ T(0, 0.205, 0.04) @ R(20, 'X'), mat=PLAS, bev=0.004)
    # buttons + lamps on the right
    for i in range(3):
        for j in range(4):
            c = V((0.25 + i * 0.075, -0.181, zc + 0.2 - j * 0.075))
            n.box((0.05, 0.012, 0.05), loc=c, mat=DARK, bev=0.0, sl=None)
            n.box((0.036, 0.012, 0.036), loc=c + V((0, -0.008, 0)), mat=[PLAS, AMBER, PLAS, REDL][j] if i == 1 else PLAS, bev=0.0, sl=None)
    for k, m in enumerate((AMBER, CYAN, REDL)):
        n.cyl(0.018, 0.02, M=face_frame(V((-0.4 + k * 0.08, -0.181, zc - 0.25)), (0, -1, 0)), mat=m, segs=12)
    n.cyl(0.03, 0.02, M=face_frame(V((0.33, -0.181, zc - 0.24)), (0, -1, 0)), mat=BARE, segs=14)
    n.box((0.008, 0.004, 0.03), loc=(0.33, -0.193, zc - 0.24), mat=DARK, bev=0.0, sl=None)
    n.box((0.08, 0.03, 0.06), loc=(0.45, -0.195, zc - 0.24), mat=REDL, bev=0.008)                    # e-stop
    louvre_panel(n, face_frame(V((0.0, -0.181, zc - 0.33)), (0, -1, 0)), 0.5, 0.08, slats=3, mat=DARK, depth=0.012)
    for sx in (-1, 1):
        handle_bar(n, (sx * 0.535, -0.11, zc - 0.25), (sx * 0.535, -0.11, zc + 0.25), (sx, 0, 0), r=0.01, stand=0.04)
    # conduits up into a wall junction box, main feed continuing up the wall (cut at 2.9 m)
    for x in (-0.35, 0.0, 0.35):
        n.cyl(0.018, 0.33, M=T(x, -0.1, zc + 0.38 + 0.165), mat=DARK, segs=8)
        n.cyl(0.026, 0.03, M=T(x, -0.1, zc + 0.395), mat=BARE, segs=8)
    jb_z = zc + 0.78
    n.box((0.9, 0.16, 0.16), loc=(0, -0.08, jb_z), mat=PAINT, bev=0.012)
    n.box((0.86, 0.01, 0.12), loc=(0, -0.165, jb_z), mat=PAINT, bev=0.0, sl=None)
    screw_heads(n, [face_frame(V((x, -0.17, jb_z + y)), (0, -1, 0)) for x in (-0.4, 0.4) for y in (-0.05, 0.05)])
    label(n, 'C7', face_frame(V((0.0, -0.171, jb_z)), (0, -1, 0)), h=0.06, mat=BARE)
    n.cyl(0.035, 2.9 - jb_z - 0.08, M=T(0.3, -0.06, (jb_z + 0.08 + 2.9) / 2), mat=DARK, segs=10)
    for z in (jb_z + 0.3, 2.75):
        n.box((0.1, 0.06, 0.03), loc=(0.3, -0.03, z), mat=BARE, bev=0.0, sl=None)


# ======================================================================================= BUILD
def build_all():
    L.begin()
    roots = []
    for spec in REG:
        if ONLY and spec['name'] not in ONLY: continue
        n = Node(spec['name'], extras=dict({'prop': 1, 'origin': spec['kind']}, **spec['extras']))
        spec['fn'](n)
        add_collision(n, spec['col'])
        roots.append((spec, n))
    objs = L.finalize()
    L.report(objs, 'props')
    byname = {o.name: o for o in objs}
    if not NO_BAKE:
        floor = L.temp_plane(40, (0, 0, 0))
        wall = L.temp_plane(40, (0, 0.0005, 0), normal='Y')
        groups, occ = [], {}
        cols = [o for o in objs if o.name.endswith('__col')]
        for spec, n in roots:
            g = [byname[c.name] for c in [n] + n.children if not c.name.endswith('__col') and byname[c.name].type == 'MESH']
            groups.append(g)
            for o in g: occ[o] = [floor] if spec['kind'] == 'floor' else [wall]
        L.uv_and_mask(objs, ao_distance=0.4, ao_samples=24, skip=cols, groups=groups, occluders=occ)
    else:
        for o in L.mesh_objs(objs): C.uv_meters(o)
    if LINEUP: lay_out(objs)
    L.export(OUT, objs)
    return objs


if __name__ == '__main__':
    build_all()
