"""Smelting Bay pit-floor dressing: suggested placements + layout check + catwalk-height preview (machinery agent).

    python3 tools/blender/mach_pit_layout.py --check                      # print placements + keep-out violations
    python3 tools/blender/mach_pit_layout.py [--glb <pit_dressing.glb>] [--shots @file.json] [--samples 24]

PLACEMENTS use LevelLayout conventions: [piece, x, z, yaw_deg] in three.js world space, floor y = HY0 (-24),
yaw rotates local +Z (the piece's front) toward world (sin yaw, 0, cos yaw). The preview imports the real hall kit
(kit_hall.glb walls / pillars / floor tiles / arm ledges, kit_catwalk.glb route), the press + reactor from
machinery.glb, the slag channels (LevelLayout's runs, as pit_slag_channel_10m from the pit GLB, or graybox boxes
if the GLB has none) and renders from the catwalks (Cycles, Mask-aware preview materials from mach_preview.py).
"""
import sys, os, math, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HY0 = -24.0
HX0, HX1, HZ0, HZ1 = -46.0, -6.0, 16.0, 96.0

PLACEMENTS = [
    ['slag_heap_a', -38.6, 84.0, 20],          # west strip, north of the arm-B ledge zone, beside channel A
    ['slag_heap_b', -12.2, 57.0, -30],         # east bay, under the entry catwalk's south side (seen on entry)
    ['slag_heap_b', -25.0, 86.5, 95],          # between channels A and B, north end
    ['ingot_mold_row', -39.6, 42.6, 90],       # west strip under the crucible station, row along z
    ['cooling_ladle', -14.0, 92.0, 180],       # north-east corner, spout toward the hall
    ['pipe_run_floor_10m', -8.8, 70.5, 90],    # along the east wall, two tiles flange to flange (z 65.5..85.5)
    ['pipe_run_floor_10m', -8.8, 80.5, 90],
    ['pump_skid', -9.5, 89.0, 180],            # feeds the east pipe run
    ['pit_ladder_24m', HX1, 56.0, -90],        # east wall joint rib z = 56 (head landing opens north, toward the door catwalk)
    ['debris_scatter_4m', -13.5, 64.0, 30],    # under the entry catwalk: fall-out from above
    ['debris_scatter_4m', -38.5, 92.0, 160],   # north-west corner
    ['cable_drape_pit_8m', -25.0, 36.0, 90],   # between channel A and the column row, south of the hub spur
]

# LevelLayout's slag channel runs (unchanged: origin at a run END, 10 m along local +Z) + the suggested junction
# boxes over the two T crossings and sluice-gate ends on the two open run ends
CHANNELS = ([['pit_slag_channel_10m', -30.0, 26.0 + 10 * i, 0] for i in range(7)]
            + [['pit_slag_channel_10m', -20.0, 46.0 + 10 * i, 0] for i in range(5)]
            + [['pit_slag_channel_10m', -30.0 + 10 * i, 46.0, 90] for i in range(2)]
            + [['pit_slag_channel_junction', -30.0, 46.0, 0],      # A runs through (N-S), cross-feed leaves east
               ['pit_slag_channel_junction', -20.0, 46.0, -90],    # cross-feed runs through (W-E), B leaves north
               ['pit_slag_channel_end', -30.0, 26.0, 0],           # head of channel A
               ['pit_slag_channel_end', -10.0, 46.0, -90]])        # east end of the cross-feed

# piece footprints (three local x / z bounds, metres) from the exported GLB
FOOT = {
    'slag_heap_a': (-3.0, 3.1, -2.3, 2.55), 'slag_heap_b': (-1.8, 2.1, -1.7, 1.75),          # incl. rolled-off lumps
    'ingot_mold_row': (-3.15, 3.15, -1.41, 1.39), 'cooling_ladle': (-2.0, 2.0, -1.32, 2.10),
    'pipe_run_floor_10m': (-5.0, 5.0, -1.55, 1.36), 'pit_ladder_24m': (-1.03, 1.02, 0.0, 1.54),
    'pump_skid': (-1.57, 1.94, -1.62, 1.01), 'debris_scatter_4m': (-2.23, 2.0, -1.79, 2.06),
    'cable_drape_pit_8m': (-5.81, 5.81, -0.39, 0.34),
}
# keep-out rectangles (x0, x1, z0, z1) in three world space (already include the asked clearances)
CH = 0.925 + 2.0                                 # slag channel half width + 2 m
KEEP = {
    'press': (-44.1, -36.4, 19.0, 33.6),
    'channel_A (x=-30)': (-30 - CH, -30 + CH, 21.0 - 2.0, 96.0 + 2.0),
    'channel_B (x=-20)': (-20 - CH, -20 + CH, 41.0 - 2.0, 96.0 + 2.0),
    'cross-feed (z=46)': (-35.0 - 2.925, -10.0 + 2.925, 46 - CH, 46 + CH),
    'arm A zone (east, z16-40)': (-17.0, -6.0, 16.0, 40.0),
    'arm B zone (west, z50-74)': (-46.0, -35.0, 50.0, 74.0),
}
for (cx, cz) in ((-16, 36), (-36, 36), (-16, 76), (-36, 72.5)):
    KEEP['column (%g,%g)' % (cx, cz)] = (cx - 2.72, cx + 2.72, cz - 2.72, cz + 2.72)
REACTOR = (-27.0, 20.6, 4.8 + 1.0)


def corners(piece, x, z, yaw):
    x0, x1, z0, z1 = FOOT[piece]
    a = math.radians(yaw); c, s = math.cos(a), math.sin(a)
    return [(x + lx * c + lz * s, z - lx * s + lz * c) for lx in (x0, x1) for lz in (z0, z1)]


def check(placements=PLACEMENTS, verbose=True):
    bad = []
    boxes = []
    for (piece, x, z, yaw) in placements:
        P = corners(piece, x, z, yaw)
        xs, zs = [p[0] for p in P], [p[1] for p in P]
        bx = (min(xs), max(xs), min(zs), max(zs))
        boxes.append((piece, bx))
        wall = piece == 'pit_ladder_24m'
        if not wall and (bx[0] < HX0 + 0.9 or bx[1] > HX1 - 0.9 or bx[2] < HZ0 + 0.9 or bx[3] > HZ1 - 0.9):
            bad.append((piece, x, z, 'wall plinth/services (keep 0.9 m off the wall plane)'))
        for name, k in KEEP.items():
            if bx[0] < k[1] and bx[1] > k[0] and bx[2] < k[3] and bx[3] > k[2]:
                bad.append((piece, x, z, name))
        cx, cz, rr = REACTOR
        dx = max(bx[0] - cx, 0, cx - bx[1]); dz = max(bx[2] - cz, 0, cz - bx[3])
        if math.hypot(dx, dz) < rr: bad.append((piece, x, z, 'reactor'))
        if verbose:
            print(f"  {piece:20s} x {x:7.2f} z {z:6.2f} yaw {yaw:5.0f}   world box x[{bx[0]:7.2f},{bx[1]:7.2f}] z[{bx[2]:6.2f},{bx[3]:6.2f}]")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a[0] < b[1] - 0.3 and a[1] > b[0] + 0.3 and a[2] < b[3] - 0.3 and a[3] > b[2] + 0.3:
                bad.append((boxes[i][0], boxes[j][0], 'pieces overlap', ''))
    for b in bad: print('  VIOLATION', b)
    if not bad: print('  no keep-out violations')
    return bad


# ===================================================================================================== preview
def main():
    import bpy
    from mathutils import Vector as V, Matrix
    import common as C
    import mach_preview as MPV

    ap = argparse.ArgumentParser()
    ap.add_argument('--glb', default='public/assets/models/pit_dressing.glb')
    ap.add_argument('--shots', default=None)
    ap.add_argument('--samples', type=int, default=24)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    check()
    if a.check: return
    R_ = C.ROOT
    C.reset_scene()
    sc = bpy.context.scene

    def imp(path):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.join(R_, path))
        new = [o for o in bpy.data.objects if o not in before]
        for o in new: o.hide_render = True
        return {o.name: o for o in new if o.parent is None}

    def inst(root, x, y, z, yaw):
        """Linked duplicate of a hierarchy at three.js (x, y, z, yaw)."""
        M = Matrix.Translation((x, -z, y)) @ Matrix.Rotation(math.radians(yaw), 4, 'Z') @ root.matrix_world
        def dup(o, parent):
            c = o.copy()
            sc.collection.objects.link(c)
            c.hide_render = '__col' in o.name.lower() or o.type != 'MESH' and False
            if parent is not None:
                c.parent = parent
                c.matrix_parent_inverse = o.matrix_parent_inverse.copy()
            for ch in o.children: dup(ch, c)
            return c
        r = dup(root, None)
        r.matrix_world = M
        return r

    hall = imp('public/assets/models/kit_hall.glb')
    cat = imp('public/assets/models/kit_catwalk.glb')
    mach = imp('public/assets/models/machinery.glb')
    pit = imp(a.glb)
    HD = {'N': 0, 'E': 90, 'S': 180, 'W': -90}
    # hall shell (LevelLayout): walls, pillars, floor tiles, arm ledges
    for z in range(int(HZ0 + 5), int(HZ1), 10):
        inst(hall['hall_wall_10m_window' if z == 41 else 'hall_wall_10m_door' if z == 61 else 'hall_wall_10m'], HX1, HY0, z, HD['W'])
        inst(hall['hall_wall_10m'], HX0, HY0, z, HD['E'])
    for x in range(int(HX0 + 5), int(HX1), 10):
        inst(hall['hall_wall_10m'], x, HY0, HZ0, HD['N']); inst(hall['hall_wall_10m'], x, HY0, HZ1, HD['S'])
        for z in range(int(HZ0 + 5), int(HZ1), 10): inst(hall['hall_pit_floor_10m'], x, HY0, z, 0)
    for (x, z) in ((-16, 36), (-36, 36), (-16, 76), (-36, 72.5)): inst(hall['hall_pillar'], x, HY0, z, 0)
    for (wx, z, h) in ((HX1, 22, 'W'), (HX1, 34, 'W'), (HX0, 56, 'E'), (HX0, 68, 'E')): inst(hall['hall_ledge_12m'], wx, -4, z, HD[h])
    # catwalk route at y = 0
    cw = lambda x, z, yaw: inst(cat['catwalk_4m'], x, 0, z, yaw)
    for x in (-6, -10, -14, -18): cw(x, 61, HD['W'])
    inst(cat['catwalk_platform_4x4'], -24, 0, 59, 0)
    for z in (63, 67, 71): cw(-24, z, HD['N'])
    inst(cat['catwalk_platform_4x4'], -24, 0, 75, 0)
    for x in (-26, -30, -34): cw(x, 77, HD['W'])
    inst(cat['catwalk_platform_4x4'], -40, 0, 75, 0)
    for z in (59, 55, 51): cw(-24, z, HD['S'])
    inst(cat['catwalk_platform_4x4'], -24, 0, 43, 0)
    # machines on the pit floor
    inst(mach['hydraulic_press'], -40, HY0, 28, 90)
    inst(mach['reactor_pillar'], -27, HY0, 20.6, 0)
    # graybox slag channels (Graybox.js pit_slag_channel_10m: origin at one end, 10 m along local +Z)
    import bmesh
    def chan_mesh():
        bm = bmesh.new()
        mats = {}
        def box(w, h, d, x, y, z, m):
            r = bmesh.ops.create_cube(bm, size=1.0)
            for v in r['verts']:
                v.co = V((x + v.co.x * w, -(z + v.co.z * d), y + v.co.y * h))
            for f in {f for v in r['verts'] for f in v.link_faces}: f.material_index = mats.setdefault(m, len(mats))
        for sx in (-1, 1):
            box(0.25, 0.6, 10, sx * 0.8, 0.3, 5, 'M_DarkSteel'); box(0.35, 0.08, 10, sx * 0.8, 0.64, 5, 'M_RustySteel')
        box(1.85, 0.12, 10, 0, 0.06, 5, 'M_DarkSteel'); box(1.35, 0.06, 10, 0, 0.42, 5, 'M_Molten')
        me = bpy.data.meshes.new('_chan'); bm.to_mesh(me); bm.free()
        for m in sorted(mats, key=mats.get): me.materials.append(bpy.data.materials.get(m) or bpy.data.materials.new(m))
        o = bpy.data.objects.new('_chan', me); sc.collection.objects.link(o); o.hide_render = True
        return o
    if 'pit_slag_channel_10m' in pit:
        for (piece, x, z, yaw) in CHANNELS: inst(pit[piece], x, HY0, z, yaw)
    else:
        ch = chan_mesh()
        for (piece, x, z, yaw) in CHANNELS:
            if piece == 'pit_slag_channel_10m': inst(ch, x, HY0, z, yaw)
    # the dressing
    for (piece, x, z, yaw) in PLACEMENTS: inst(pit[piece], x, HY0, z, yaw)
    for m in bpy.data.materials: MPV.preview_material(m, 'Color')
    # lights: cold high-bay key, warm slag under-glow (LevelLayout run-off lights), dim world
    sc.world = sc.world or bpy.data.worlds.new('W'); sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.006, 0.007, 0.007, 1)
    def light(kind, loc, energy, color, size=1.0, rot=None):
        L = bpy.data.lights.new('_l', kind); L.energy = energy; L.color = color
        if kind == 'AREA': L.size = size
        if kind == 'SPOT': L.spot_size = math.radians(70); L.spot_blend = 0.6
        o = bpy.data.objects.new('_l', L); sc.collection.objects.link(o); o.location = loc
        if rot: o.rotation_euler = rot
    sun = bpy.data.lights.new('_sun', 'SUN'); sun.energy = 0.9; sun.color = (0.85, 0.92, 1.0); sun.angle = math.radians(6)
    so = bpy.data.objects.new('_sun', sun); sc.collection.objects.link(so); so.rotation_euler = (math.radians(25), math.radians(-12), 0)
    for (x, z) in ((-16, 47), (-26, 61), (-26, 77), (-36, 87), (-16, 87), (-36, 47), (-16, 67)):
        light('SPOT', (x, -z, 13.0), 1.3e5, (0.95, 0.97, 1.0))
    for (x, z) in ((-30, 34), (-30, 70), (-21, 52), (-30, 88), (-20, 80)):
        light('POINT', (x, -z, HY0 + 4), 4.5e3, (1.0, 0.42, 0.15))
    shots = [
        # eye height on the catwalks (deck y = 0), leaning ~0.7 m out over the rail so the deck stays out of frame
        {'out': 'previews/machinery/pit_layout_v2_east.png', 'cam': (-16.0, 1.75, 62.7), 'target': (-10.5, HY0, 78.0), 'lens': 18},
        {'out': 'previews/machinery/pit_layout_v2_west.png', 'cam': (-29.0, 1.75, 78.7), 'target': (-33.5, HY0, 89.0), 'lens': 18},
        {'out': 'previews/machinery/pit_layout_v2_south.png', 'cam': (-26.9, 1.75, 44.5), 'target': (-33.0, HY0, 38.5), 'lens': 18},
    ]
    if a.shots:
        s_ = a.shots
        shots = json.loads(open(s_[1:]).read() if s_.startswith('@') else s_)
    for s in shots:
        cx, cy, cz = s['cam']; tx, ty, tz = s['target']
        MPV.camera((cx, -cz, cy), (tx, -tz, ty), s.get('lens', 20))
        MPV.render(s['out'], tuple(s.get('res', (1600, 900))), s.get('samples', a.samples))


if __name__ == '__main__':
    if '--check' in sys.argv:
        check()
    else:
        main()
