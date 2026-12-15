"""THRENODY -- fixtures (kit_fixtures.glb). G-space. Origins (documented in docs/assets/architecture.md):
  light_strip      : mount point on the bottom of the corridor light rail (place at (0, 3.15, z)); 1.6 m along z, hangs
                     0.19 m; emissive tube at y = -0.16.
  light_cage       : wall mount centre, back plane z=0, faces +z.
  light_highbay    : top suspension point, hangs down; lens at y = -0.52; suspension rod goes 2.5 m up.
  light_warning    : base on a horizontal surface (dome +y); child `light_warning_rotor` (spin about local y).
  pipe_*           : bundle axis; straight/elbow run along +z (elbow exits +x at (1,0,1)), vertical runs +y.
  wall items       : back plane z=0 (wall face), centred, facing +z.
"""
from arch_parts import *

GLF = 'M_GlassFrosted'   # lit frosted lamp glass (engine recipe: light diffuse tint, rough, faint emissive tied to the lamp)

# bundle used by all pipe pieces: (x offset, radius, material)
BUNDLE = [(-0.21, 0.085, RS), (0.0, 0.065, PS), (0.17, 0.05, RED)]


# ============================================================================================ lights
def cage_wires(kit, L, y_c, r_c, hoops):
    """Wire guard around a tube along z at height y_c: U-shaped hoops + 4 longitudinal wires."""
    for z in hoops:
        arc = [(r_c * math.cos(a), y_c + r_c * math.sin(a), z) for a in np.linspace(0.15, -math.pi - 0.15, 13)]
        kit.tube(arc, 0.0035, DS, n=6, max_len=0)
    for a in (-0.35, -1.2, -1.95, -2.8):
        x, y = r_c * math.cos(a), y_c + r_c * math.sin(a)
        kit.tube([(x, y, hoops[0]), (x, y, hoops[-1])], 0.003, DS, n=6, max_len=0)


def light_strip(name='light_strip', seed=201):
    kit = Kit(name, seed)
    L = 0.8
    # rail clamps + drop brackets
    for z in (-0.6, 0.6):
        kit.box((-0.045, -0.012, z - 0.03), (0.045, 0.0, z + 0.03), DS, r=0.003)
        kit.hw('hex_s', (0.0, -0.012, z), (0, -1, 0), BS)
        kit.tube([(0.0, -0.012, z), (0.0, -0.07, z)], 0.008, BS, n=8, max_len=0)
        kit.box((-0.05, -0.078, z - 0.025), (0.05, -0.07, z + 0.025), DS, r=0.002)
    # housing: trapezoid body with end caps
    body = ccw([(-0.075, -0.13), (0.075, -0.13), (0.09, -0.105), (0.08, -0.078), (-0.08, -0.078), (-0.09, -0.105)])
    kit.sweep(poly_profile(body, 0.006), subdivide_path(np.array([(0, 0, -L + 0.02), (0, 0, L - 0.02)]), 0.4), PS, ref=(0, 1, 0),
              uv_mode='box', cap0=True, cap1=True)
    for s in (-1, 1):
        kit.box((-0.095, -0.135, s * (L - 0.02) - 0.02), (0.095, -0.075, s * (L - 0.02) + 0.02), DS, r=0.006)
        for xx in (-0.07, 0.07):
            kit.hw('screw', (xx, -0.105, s * L), (0, 0, s), BS)
    kit.bolt_row((0.0, -0.078, -0.5), (0.0, -0.078, 0.5), 5, (0, 1, 0), 'rivet_s', DS)
    # lamp holders + emissive tube + diffuser lips
    for s in (-1, 1):
        kit.box((-0.03, -0.185, s * 0.7 - 0.025), (0.03, -0.13, s * 0.7 + 0.025), PL, r=0.006)
    kit.tube([(0.0, -0.16, -0.68), (0.0, -0.16, 0.68)], 0.021, EW, n=12, max_len=0, cap0=True, cap1=True)
    for s in (-1, 1):
        kit.box((s * 0.07, -0.15, -L + 0.04), (s * 0.08, -0.13, L - 0.04), DS, r=0.002, support=0)
    cage_wires(kit, L, -0.16, 0.048, list(np.linspace(-0.66, 0.66, 7)))
    # feed cable from the end cap up to the rail
    kit.tube(catenary((0.0, -0.105, L + 0.02), (0.03, -0.01, L + 0.35), 0.05, 8), 0.007, RB, n=6, max_len=0)
    kit.col_box((-0.095, -0.19, -L), (0.095, 0.0, L))
    return kit


def light_cage(name='light_cage', seed=211):
    """Wall bulkhead lamp: small bright lamp core inside a frosted glass globe (M_GlassFrosted), light bare-steel guard of
    2 hoops + 4 ribs. At distance it reads as a soft point of light (the bright core is small and centred, the thin
    guard wires cross the dim glass rather than the core)."""
    kit = Kit(name, seed)
    M = Rx(math.pi / 2)      # lathe axis +y -> +z (out of the wall)
    kit.box((-0.11, -0.15, 0.0), (0.11, 0.15, 0.018), DS, r=0.008)
    for (xx, yy) in ((-0.085, -0.125), (0.085, -0.125), (-0.085, 0.125), (0.085, 0.125)):
        kit.hw('hex_s', (xx, yy, 0.018), (0, 0, 1), BS)
    kit.lathe([(0.0, 0.018), (0.095, 0.018), (0.095, 0.06), (0.085, 0.075), (0.0, 0.075)], PS, 20, M=M)       # base housing
    kit.lathe([(0.0, 0.075), (0.03, 0.075), (0.034, 0.09), (0.034, 0.124), (0.026, 0.141), (0.0, 0.147)], EW, 16, M=M)  # core
    kit.lathe([(0.078, 0.075), (0.078, 0.105), (0.07, 0.14), (0.05, 0.168), (0.025, 0.18), (0.0, 0.183)], GLF, 20, M=M)  # globe
    # guard: 2 hoops + 4 ribs (diagonal), 3 mm bare steel wire
    for (r, z) in ((0.092, 0.1), (0.067, 0.165)):
        ring = [(r * math.cos(a), r * math.sin(a), z) for a in np.linspace(0, TAU, 21)]
        kit.tube(ring, 0.003, BS, n=6, max_len=0)
    for k in range(4):
        a = TAU * k / 4 + math.pi / 4
        pts = [(rr * math.cos(a), rr * math.sin(a), z) for (rr, z) in ((0.093, 0.075), (0.092, 0.11), (0.078, 0.155), (0.04, 0.188),
                                                                      (0.0, 0.192))]
        kit.tube(pts, 0.003, BS, n=6, max_len=0)
    conduit_run(kit, [(0.0, 0.15, 0.03), (0.0, 0.22, 0.03), (0.0, 0.4, 0.03)], 0.012, BS)
    kit.col_box((-0.11, -0.15, 0.0), (0.11, 0.15, 0.19))
    return kit


def light_highbay(name='light_highbay', seed=221):
    """Hall high-bay lamp (layout hangs it at y = ceiling - 2.5; spot light 0.5 m below the origin). Frosted diffuser
    (M_GlassFrosted) across the reflector mouth at y -0.512..-0.53, light guard below it."""
    kit = Kit(name, seed)
    kit.tube([(0.0, 2.5, 0.0), (0.0, 0.05, 0.0)], 0.012, BS, n=8, max_len=1.0)              # suspension rod
    kit.box((-0.08, 2.5, -0.08), (0.08, 2.53, 0.08), DS, r=0.005)
    kit.lathe([(0.0, -0.02), (0.035, -0.02), (0.035, 0.06), (0.0, 0.06)], DS, 10)          # eye nut
    kit.tube([(0.0, -0.02, 0.0), (0.0, -0.12, 0.0)], 0.02, DS, n=10, max_len=0)
    # driver housing with cooling fins
    kit.lathe([(0.0, -0.32), (0.19, -0.32), (0.2, -0.3), (0.2, -0.14), (0.17, -0.12), (0.0, -0.12)], DS, 28)
    for k in range(24):
        a = TAU * k / 24
        kit.obox((0.05, 0.17, 0.008), DS, T(0.215 * math.cos(a), -0.225, 0.215 * math.sin(a)) @ Ry(-a), r=0.002, support=0)
    kit.lathe([(0.0, -0.12), (0.12, -0.12), (0.12, -0.1), (0.0, -0.1)], PS, 20)
    # reflector (shell) + emissive lens + guard
    refl = [(0.19, -0.32), (0.24, -0.36), (0.34, -0.45), (0.42, -0.52), (0.435, -0.53), (0.435, -0.545), (0.41, -0.545),
            (0.40, -0.52), (0.32, -0.45), (0.22, -0.37), (0.18, -0.34)]
    refl = refl[::-1]
    kit.lathe(refl + [refl[0]], PS, 36)
    # lamp: bright core up in the reflector (only shows if the diffuser recipe is translucent) + frosted diffuser closing
    # the mouth (M_GlassFrosted: soft glow that falls off at grazing angles -> no hard bright shape at distance)
    kit.lathe([(0.0, -0.36), (0.12, -0.36), (0.12, -0.4), (0.08, -0.43), (0.0, -0.44)][::-1], EW, 20)
    kit.lathe([(0.0, -0.53), (0.15, -0.528), (0.3, -0.521), (0.404, -0.512)], GLF, 32)
    kit.lathe([(0.0, -0.512), (0.404, -0.512)][::-1], DS, 32)                 # back of the diffuser (inside, dark)
    # guard: light ring + two thin crossed bare-steel bars under the diffuser
    for k in range(2):
        a = math.pi / 4 + k * math.pi / 2
        kit.tube([(0.43 * math.cos(a), -0.552, 0.43 * math.sin(a)), (-0.43 * math.cos(a), -0.552, -0.43 * math.sin(a))], 0.004, BS, n=6,
                 max_len=0)
    ring = [(0.43 * math.cos(a), -0.552, 0.43 * math.sin(a)) for a in np.linspace(0, TAU, 33)]
    kit.tube(ring, 0.006, BS, n=6, max_len=0)
    kit.tube([(0.2, -0.2, 0.0), (0.3, -0.05, 0.0), (0.25, 0.4, 0.05), (0.06, 1.2, 0.02)], 0.01, RB, n=6, fillet=0.15, max_len=0.2)
    kit.col_box((-0.44, -0.56, -0.44), (0.44, 0.0, 0.44))
    return kit


def warning_rotor(name='light_warning_rotor', seed=232):
    kit = Kit(name, seed)
    kit.tube([(0.0, 0.0, 0.0), (0.0, 0.1, 0.0)], 0.008, BS, n=8, max_len=0)
    kit.obox((0.09, 0.09, 0.006), CR, T(0.0, 0.07, -0.018) @ Rx(0.25), r=0.0, support=0, cell=0)
    kit.lathe([(0.0, 0.0), (0.016, 0.0), (0.018, 0.03), (0.0, 0.045)], ER, 10, M=T(0, 0.045, 0.012))
    return kit


def light_warning(name='light_warning', seed=231):
    kit = Kit(name, seed)
    kit.lathe([(0.0, 0.0), (0.11, 0.0), (0.11, 0.012), (0.09, 0.02), (0.085, 0.06), (0.09, 0.07), (0.0, 0.07)], DS, 24)
    for k in range(4):
        a = TAU * (k + 0.5) / 4
        kit.hw('hex_s', (0.1 * math.cos(a), 0.012, 0.1 * math.sin(a)), (0, 1, 0), BS)
    kit.lathe([(0.075, 0.07), (0.075, 0.16), (0.068, 0.2), (0.045, 0.225), (0.0, 0.232)], ER, 24)
    for k in range(4):
        a = TAU * k / 4
        pts = [(r * math.cos(a), y, r * math.sin(a)) for (r, y) in ((0.088, 0.07), (0.083, 0.16), (0.072, 0.205), (0.0, 0.245))]
        kit.tube(pts, 0.005, DS, n=6, max_len=0)
    ring = [(0.085 * math.cos(a), 0.14, 0.085 * math.sin(a)) for a in np.linspace(0, TAU, 21)]
    kit.tube(ring, 0.005, DS, n=6, max_len=0)
    kit.sub('light_warning_rotor', warning_rotor(), T(0.0, 0.075, 0.0))
    kit.col_box((-0.11, 0.0, -0.11), (0.11, 0.25, 0.11))
    return kit


# ============================================================================================ pipes
def pipe_support(kit, z):
    """Strut saddle under the bundle + U-bolts + hanger rods going up 0.6 m."""
    kit.box((-0.36, -0.13, z - 0.022), (0.30, -0.09, z + 0.022), DS, r=0.004)
    for xx in (-0.33, 0.27):
        kit.tube([(xx, -0.09, z), (xx, 0.6, z)], 0.01, BS, n=8, max_len=0)
        kit.hw('hex_s', (xx, -0.13, z), (0, -1, 0), BS)
        kit.box((xx - 0.04, 0.6, z - 0.04), (xx + 0.04, 0.615, z + 0.04), DS, r=0.003)
    for (x, r, m) in BUNDLE:
        arc = [np.array([x + (r + 0.008) * math.cos(a), (r + 0.008) * math.sin(a), z]) for a in np.linspace(0, math.pi, 13)]
        arc = [np.array([arc[0][0], -0.09, z])] + arc + [np.array([arc[-1][0], -0.09, z])]
        kit.add(sweep(circle(0.007, 6), np.array(arc), ref=(0, 0, 1)), BS)
        kit.box((x - r * 0.7, -0.09 - 0.0, z - 0.03), (x + r * 0.7, -r + 0.004, z + 0.03), RB, r=0.003)


def pipe_flange(kit, x, r, m, z, nb=8):
    flange(kit, (x, 0.0, z), (0, 0, 1), r, m, nb)


def pipe_straight_4m(name='pipe_straight_4m', seed=241):
    kit = Kit(name, seed)
    for (x, r, m) in BUNDLE:
        kit.tube([(x, 0.0, 0.0), (x, 0.0, 4.0)], r, m, n=16, max_len=1.0)
        for z in (0.022, 3.978): pipe_flange(kit, x, r, m, z)
    for (x, r, m), z in zip(BUNDLE, (1.6, 2.2, 2.6)):
        pipe_flange(kit, x, r, m, z)
    for (x, r, m), z in zip(BUNDLE, (2.9, 1.2, 3.3)):
        kit.lathe([(r + 0.012, -0.03), (r + 0.012, 0.03)], BS, 16, M=T(x, 0, z) @ Rx(math.pi / 2))   # band clamps
    for z in (1.0, 3.0): pipe_support(kit, z)
    kit.box((0.235, -0.035, 2.4), (0.29, 0.035, 2.52), BS, r=0.003)                     # tag plate on the red line
    kit.col_box((-0.3, -0.09, 0.0), (0.23, 0.09, 4.0))
    return kit


def pipe_elbow(name='pipe_elbow', seed=251):
    """90 deg bundle bend: enters z=0 going +z, exits at (1, 0, 1) going +x (rotation.y = +PI/2)."""
    kit = Kit(name, seed)
    R = 1.0
    for (x, r, m) in BUNDLE:
        rr = R - x
        arc = [(R - rr * math.cos(a), 0.0, rr * math.sin(a)) for a in np.linspace(0, math.pi / 2, 13)]
        path = [(x, 0.0, 0.0)] + arc[1:-1] + [(R, 0.0, R - x)]
        kit.tube(path, r, m, n=16, max_len=0)
        pipe_flange(kit, x, r, m, 0.022)
        flange(kit, (R - 0.022, 0.0, R - x), (1, 0, 0), r, m)
    # diagonal support strut
    with kit.at(T(R - R * math.cos(math.pi / 4), 0.0, R * math.sin(math.pi / 4)) @ Ry(math.pi / 4)):
        pipe_support(kit, 0.0)
    kit.col_box((-0.3, -0.09, 0.0), (R, 0.09, 0.4)); kit.col_box((0.6, -0.09, 0.4), (R, 0.09, R + 0.3))
    return kit


def pipe_vertical_4m(name='pipe_vertical_4m', seed=261):
    """Vertical bundle (y 0..4) on stand-off wall brackets; wall plane at z = -0.25 (bundle axis at z = 0)."""
    kit = Kit(name, seed)
    for (x, r, m) in BUNDLE:
        kit.tube([(x, 0.0, 0.0), (x, 4.0, 0.0)], r, m, n=16, max_len=1.0)
        for y in (0.022, 3.978): flange(kit, (x, y, 0.0), (0, 1, 0), r, m)
    for (x, r, m), y in zip(BUNDLE, (1.7, 2.3, 2.75)):
        flange(kit, (x, y, 0.0), (0, 1, 0), r, m)
    for y in (1.0, 3.0):
        kit.box((-0.36, y - 0.022, -0.13), (0.30, y + 0.022, -0.09), DS, r=0.004)
        for xx in (-0.33, 0.27):
            kit.box((xx - 0.03, y - 0.022, -0.25), (xx + 0.03, y + 0.022, -0.09), DS, r=0.004)
            kit.box((xx - 0.06, y - 0.07, -0.25), (xx + 0.06, y + 0.07, -0.235), DS, r=0.003)
            for yy in (y - 0.045, y + 0.045):
                kit.hw('hex_s', (xx, yy, -0.235), (0, 0, 1), BS)
        for (x, r, m) in BUNDLE:
            arc = [np.array([x + (r + 0.008) * math.cos(a), y, (r + 0.008) * math.sin(a)]) for a in np.linspace(0, math.pi, 13)]
            arc = [np.array([arc[0][0], y, -0.09])] + arc + [np.array([arc[-1][0], y, -0.09])]
            kit.add(sweep(circle(0.007, 6), np.array(arc), ref=(0, 1, 0)), BS)
    kit.col_box((-0.3, 0.0, -0.25), (0.23, 4.0, 0.09))
    return kit


def valve_wheel(name='valve_wheel', seed=271):
    """Wall-mounted gate valve: base flange on the wall (z=0), bonnet, stem and red hand wheel (R 0.2) facing +z."""
    kit = Kit(name, seed)
    M = Rx(math.pi / 2)
    kit.lathe([(0.0, 0.0), (0.16, 0.0), (0.16, 0.03), (0.0, 0.03)], RS, 24, M=M)
    for k in range(8):
        a = TAU * (k + 0.5) / 8
        kit.hw('hex', (0.13 * math.cos(a), 0.13 * math.sin(a), 0.03), (0, 0, 1), DS)
    kit.lathe([(0.0, 0.03), (0.1, 0.03), (0.1, 0.12), (0.075, 0.15), (0.05, 0.22), (0.035, 0.24), (0.0, 0.24)], RS, 20, M=M)
    kit.lathe([(0.0, 0.11), (0.115, 0.11), (0.115, 0.135), (0.0, 0.135)], RS, 20, M=M)
    for k in range(6):
        a = TAU * k / 6
        kit.hw('hex_s', (0.105 * math.cos(a), 0.105 * math.sin(a), 0.135), (0, 0, 1), DS)
    kit.tube([(0.0, 0.0, 0.24), (0.0, 0.0, 0.34)], 0.014, BS, n=8, max_len=0)
    wheel(kit, (0.0, 0.0, 0.33), (0, 0, 1), 0.2, RED)
    kit.box((0.06, 0.17, 0.0), (0.2, 0.22, 0.006), BS, r=0.002)
    kit.col_box((-0.2, -0.2, 0.0), (0.2, 0.2, 0.35))
    return kit


# ============================================================================================ trays, wall boxes
def cable_tray_4m(name='cable_tray_4m', seed=281):
    """Ladder-sided cable tray (0.5 wide) along z 0..4, origin at the tray bottom centre; hanger rods 0.6 m up."""
    kit = Kit(name, seed)
    P = subdivide_path(np.array([(0, 0, 0), (0, 0, 4.0)]), 0.5)
    kit.sweep(U_profile(-0.25, 0.25, 0.0, 0.1, t=0.004, lip=0.014), P, BS, ref=(0, 1, 0), uv_mode='box')
    rng = kit.rng
    cab = []
    for i in range(11):
        x = -0.21 + i * 0.042; rr = rng.choice((0.014, 0.018, 0.022, 0.012))
        cab.append((x, 0.004 + rr, rr))
    for i in range(6):
        x = -0.18 + i * 0.07; rr = rng.choice((0.012, 0.016, 0.02))
        cab.append((x, 0.04 + rr, rr))
    for (x, y, r) in cab:
        kit.sweep(circle(r, 8) + (x, y), P, RB, ref=(0, 1, 0))
    # one cable escapes and sags below the tray
    sag = ([(0.1, 0.03, 1.4), (0.2, 0.09, 1.5), (0.28, 0.1, 1.58), (0.3, 0.0, 1.66)] +
           [tuple(p) for p in catenary((0.3, -0.05, 1.75), (0.3, -0.05, 2.45), 0.3, 8)[1:-1]] +
           [(0.3, 0.0, 2.55), (0.28, 0.1, 2.63), (0.2, 0.09, 2.7), (0.12, 0.03, 2.8)])
    kit.tube(catmull(sag, 4), 0.016, RB, n=8, max_len=0)
    for z in (0.5, 1.5, 2.5, 3.5):
        kit.box((-0.25, 0.0, z - 0.015), (0.25, 0.006, z + 0.015), BS, r=0.002, support=0)   # rungs (visible below)
    for z in (1.0, 3.0):
        kit.box((-0.31, -0.045, z - 0.022), (0.31, 0.0, z + 0.022), DS, r=0.004)
        for xx in (-0.29, 0.29):
            kit.tube([(xx, -0.045, z), (xx, 0.6, z)], 0.009, BS, n=8, max_len=0)
            kit.hw('hex_s', (xx, -0.045, z), (0, -1, 0), BS)
    for z in (0.0, 4.0):
        for s in (-1, 1):
            kit.box((s * 0.25 - 0.004, 0.02, z - 0.04 if z else z), (s * 0.25 + 0.004, 0.08, z if z else z + 0.04), DS, r=0.002)
    kit.col_box((-0.27, -0.05, 0.0), (0.27, 0.11, 4.0))
    return kit


def vent_grille_wall(name='vent_grille_wall', seed=291):
    """0.8 x 0.5 louvred wall vent; back plane z=0, centred, faces +z."""
    kit = Kit(name, seed)
    w, h = 0.4, 0.25
    kit.box((-w + 0.02, -h + 0.02, 0.0), (w - 0.02, h - 0.02, 0.008), DS, r=0.0, support=0)       # dark plenum back
    plate_hole_frame = [((-w - 0.04, -h - 0.04), (w + 0.04, -h)), ((-w - 0.04, h), (w + 0.04, h + 0.04)),
                        ((-w - 0.04, -h), (-w, h)), ((w, -h), (w + 0.04, h))]
    for (a, b) in plate_hole_frame:
        kit.box((a[0], a[1], 0.0), (b[0], b[1], 0.05), PS, r=0.008)
    for (a, b) in plate_hole_frame:
        kit.box((a[0] + 0.008, a[1] + 0.008, 0.05), (b[0] - 0.008, b[1] - 0.008, 0.056), PS, r=0.003)
    n = 9
    for i in range(n):
        y = -h + (i + 0.5) * 2 * h / n
        kit.obox((2 * w - 0.004, 0.008, 0.06), DS, T(0.0, y, 0.025) @ Rx(math.radians(40)), r=0.0, support=0, cell=0)
    kit.box((-0.006, -h, 0.0), (0.006, h, 0.05), DS, r=0.002)
    for (x, y) in ((-w - 0.02, -h - 0.02), (w + 0.02, -h - 0.02), (-w - 0.02, h + 0.02), (w + 0.02, h + 0.02), (0.0, h + 0.02), (0.0, -h - 0.02)):
        kit.hw('screw', (x, y, 0.056), (0, 0, 1), BS)
    kit.col_box((-w - 0.04, -h - 0.04, 0.0), (w + 0.04, h + 0.04, 0.06))
    return kit


def junction_box_piece(name='junction_box', seed=301):
    """0.4 x 0.5 x 0.18 electrical junction box, back plane z=0, centred, faces +z; conduits up/down 0.4 m."""
    kit = Kit(name, seed)
    kit.box((-0.2, -0.25, 0.0), (0.2, 0.25, 0.16), PS, r=0.012, cell=0.3)
    kit.box((-0.18, -0.23, 0.16), (0.18, 0.23, 0.18), PS, r=0.006)
    for (x, y) in ((-0.16, -0.21), (0.16, -0.21), (-0.16, 0.21), (0.16, 0.21)):
        kit.hw('screw', (x, y, 0.18), (0, 0, 1), BS)
    for y in (-0.15, 0.15):
        kit.tube([(-0.205, y - 0.05, 0.17), (-0.205, y + 0.05, 0.17)], 0.01, BS, n=8, cap0=True, cap1=True, max_len=0)
    kit.box((0.12, -0.04, 0.18), (0.16, 0.04, 0.2), BS, r=0.004)
    kit.box((-0.12, 0.08, 0.18), (0.08, 0.16, 0.183), BS, r=0.002)                        # label plate
    for x in (-0.1, 0.0, 0.1):
        kit.lathe([(0.0, 0.0), (0.026, 0.0), (0.026, 0.02), (0.02, 0.03), (0.0, 0.03)], DS, 10, M=T(x, 0.25, 0.08))
        conduit_run(kit, [(x, 0.28, 0.08), (x, 0.65, 0.08)], 0.016, BS)
    for x in (-0.06, 0.06):
        kit.lathe([(0.0, 0.0), (0.026, 0.0), (0.026, 0.02), (0.02, 0.03), (0.0, 0.03)], DS, 10, M=T(x, -0.25, 0.08) @ Rx(math.pi))
        conduit_run(kit, [(x, -0.28, 0.08), (x, -0.65, 0.08)], 0.016, BS)
    kit.col_box((-0.2, -0.25, 0.0), (0.2, 0.25, 0.2))
    return kit


def fuse_panel(name='fuse_panel', seed=311):
    """0.7 x 1.0 breaker cabinet (closed door with inspection window), back plane z=0, centre at origin, faces +z."""
    kit = Kit(name, seed)
    w, h, d = 0.35, 0.5, 0.2
    kit.box((-w, -h, 0.0), (w, h, 0.02), PS, r=0.006, cell=0.3)                                 # back
    for (a, b) in (((-w, -h), (w, -h + 0.02)), ((-w, h - 0.02), (w, h)), ((-w, -h + 0.02), (-w + 0.02, h - 0.02)), ((w - 0.02, -h + 0.02), (w, h - 0.02))):
        kit.box((a[0], a[1], 0.0), (b[0], b[1], d), PS, r=0.008)
    kit.box((-w + 0.03, -h + 0.03, 0.02), (w - 0.03, h - 0.03, 0.03), DS, r=0.0, support=0)    # DIN plate
    hx0, hx1, hy0, hy1 = -0.22, 0.22, 0.04, 0.36
    for (a, b) in (((-w + 0.01, -h + 0.01), (w - 0.01, hy0)), ((-w + 0.01, hy1), (w - 0.01, h - 0.01)),
                   ((-w + 0.01, hy0), (hx0, hy1)), ((hx1, hy0), (w - 0.01, hy1))):
        kit.box((a[0], a[1], d), (b[0], b[1], d + 0.022), PS, r=0.006)                          # door around the window
    kit.box((-w + 0.08, -h + 0.08, d + 0.022), (w - 0.08, -0.05, d + 0.027), PS, r=0.004)
    kit.box((hx0, hy0, d + 0.008), (hx1, hy1, d + 0.012), GL, r=0.0, support=0, cell=0)
    for (a, b) in (((hx0 - 0.02, hy0 - 0.02), (hx1 + 0.02, hy0)), ((hx0 - 0.02, hy1), (hx1 + 0.02, hy1 + 0.02)),
                   ((hx0 - 0.02, hy0), (hx0, hy1)), ((hx1, hy0), (hx1 + 0.02, hy1))):
        kit.box((a[0], a[1], d + 0.022), (b[0], b[1], d + 0.028), BS, r=0.002)
    for row, yy in enumerate((0.11, 0.25)):
        kit.box((hx0, yy - 0.05, 0.03), (hx1, yy - 0.042, 0.06), BS, r=0.0, support=0)        # DIN rail
        for i in range(8):
            xx = hx0 + 0.03 + i * 0.054
            off = 0.02 if (i + row) % 3 else -0.02
            kit.box((xx - 0.022, yy - 0.045, 0.03), (xx + 0.022, yy + 0.045, 0.085), PL, r=0.003, support=0)
            kit.box((xx - 0.006, yy - 0.012 + off, 0.085), (xx + 0.006, yy + 0.012 + off, 0.1), RED if i == 5 else DS, r=0.002, support=0)
    # handle, hinges, lock, hazard label, conduits
    kit.box((w - 0.08, -0.12, d + 0.022), (w - 0.05, 0.08, d + 0.06), BS, r=0.006)
    for y in (-0.38, 0.38):
        kit.tube([(-w - 0.006, y - 0.05, d + 0.012), (-w - 0.006, y + 0.05, d + 0.012)], 0.011, BS, n=8, cap0=True, cap1=True, max_len=0)
    kit.box((-0.18, -0.4, d + 0.03), (0.18, -0.2, d + 0.034), HZ, r=0.002)
    for x in (-0.25, -0.12, 0.0, 0.12, 0.25):
        kit.lathe([(0.0, 0.0), (0.028, 0.0), (0.028, 0.02), (0.021, 0.03), (0.0, 0.03)], DS, 10, M=T(x, h, 0.1))
        conduit_run(kit, [(x, h + 0.03, 0.1), (x, h + 0.7, 0.1)], 0.018, BS)
    kit.col_box((-w, -h, 0.0), (w, h, d + 0.06))
    return kit


def sign_plate(name='sign_plate', seed=321):
    """Blank 0.6 x 0.3 stencil plate on stand-offs; back plane z=0, centred, faces +z."""
    kit = Kit(name, seed)
    kit.box((-0.3, -0.15, 0.012), (0.3, 0.15, 0.018), BS, r=0.003, cell=0.3)
    kit.box((-0.29, -0.14, 0.018), (0.29, -0.13, 0.0195), BS, r=0.0, support=0)
    for (x, y) in ((-0.27, -0.12), (0.27, -0.12), (-0.27, 0.12), (0.27, 0.12)):
        kit.lathe([(0.0, 0.0), (0.012, 0.0), (0.012, 0.012), (0.0, 0.012)], DS, 8, M=T(x, y, 0.0) @ Rx(math.pi / 2))
        kit.hw('rivet', (x, y, 0.018), (0, 0, 1), DS)
    kit.col_box((-0.3, -0.15, 0.0), (0.3, 0.15, 0.02))
    return kit
