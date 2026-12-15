# Architecture kit — THRENODY (owner: architecture agent)

Generators: `tools/blender/build_arch_kit.py` (corridors + rooms → kit_arch.glb), `build_arch_doors.py` (kit_doors.glb),
`build_arch_fixtures.py` (kit_fixtures.glb), `build_arch_catwalk.py` (kit_catwalk.glb), `build_arch_hall.py` (kit_hall.glb);
helpers `arch_lib.py` (numpy geometry kernel), `arch_parts.py`, `arch_corridor.py`, `arch_rooms.py`, `arch_doors.py`,
`arch_fixtures.py`, `arch_catwalk.py`, `arch_hall.py`, `arch_build.py` (cache/AO/export driver), `arch_meta.py` (connections +
notes → glTF `extras.kit_conn` and the tables below). Previews: `build_arch_preview.py` (Cycles, 1.7 m eye height) →
`previews/architecture/`.
Everything is deterministic (fixed seeds) and re-runnable: `python3 tools/blender/build_arch_kit.py` rebuilds all corridor
pieces and exports `public/assets/models/kit_arch.glb` (pieces are cached as .blend in `$ARCH_CACHE`, default
`/tmp/threnody_arch_cache`; `build_arch_kit.py corr_t` rebuilds one piece, `--export` only re-exports). Build order:
kit_arch corridors → doors → fixtures → rooms (use doors/corridors as AO occluders) → catwalk → hall. Tables below are
regenerated from the actual geometry by `python3 tools/blender/build_arch_doc.py`.

## Coordinate conventions (three.js space, metres)
- +Y up. Corridor pieces run along **+Z**; a 4 m piece spans z ∈ [0, 4], centred on x = 0, walkable floor top y = 0.
- **Origin of every piece = its entry connection point** (floor centre of the opening at z = 0). Pieces tile end-to-end
  on a 4 m grid with no transform other than translation along the corridor axis.
- **Clear space** (guaranteed empty, nothing but bolt heads ≤ 9 mm and the 12 mm rib threshold plate inside):
  x ∈ [-1.5, 1.5], y ∈ [0, 3.0]. Walls/ceiling/sub-floor live outside it: wall panels are recessed to |x| ≈ 1.62,
  structure goes to |x| = 2.0 (shell depth 0.5 m), ceiling deck at y = 3.62 (top ~3.66), trench floor at y = -0.42
  (bottom -0.47). Corridors placed 6 m apart centre-to-centre never intersect.
- Each piece node also carries glTF `extras.kit_conn` = `{name: [x, y, z, dx, dy, dz]}` (position + outward facing
  direction of each opening), identical to the "connections" column below.
- Placing the next piece at an exit facing +X: `obj.position.set(ex, 0, ez); obj.rotation.y = Math.PI / 2`
  (local +Z → world +X, local +X → world -Z). In general a connection facing direction d gets rotation.y = atan2(d.x, d.z).
- Corner turn direction: `corr_corner` exits toward **+X**. In three.js's right-handed frame, +X is on the LEFT of a
  walker heading +Z (on a top-down map with +X right and +Z up it looks like a right turn). Every L-turn layout can be made by
  rotating the corner (traverse it from the other side for the opposite turn) — never mirror (negative scale) the pieces.

## Corridor cross-section (all corridor pieces share it; continuous elements line up at every joint)
- Floor: two 1.13 m wide alpha grating panels (M_Grate, plane at y = -0.001, 1 m long, 6 mm gaps) over a 0.42 m trench
  (x ∈ [-1.15, 1.15]); real flat-bar frames + load bars; diamond-plate walkway strips x ∈ ±[1.15, 1.58] at y = 0.
  Trench services: rusty main Ø0.24 (x -0.62), painted pipe Ø0.16 (x -0.25), red fire main Ø0.12 (x 0.88), cable tray
  x 0.08–0.62 with 11 cables; saddle supports at z = 1, 3, flanges at z = 2.
- Walls: kick plate (y 0–0.31), layered bays between frames, shoulder duct (d 0.05–0.40, y 2.58–2.98; d = distance
  behind the wall plane |x| = 1.5), 45° chamfer panel to the ceiling.
  **+X wall = variant A** (conduit channel y 1.0–1.48 with 4 conduits), **-X wall = variant B** (pipe recess y 1.96–2.56
  with Ø0.15 rusty + Ø0.12 painted pipes, low conduit recess y 0.6–0.88). Every piece keeps this convention in its local
  frame, so walls continue across corners/T exits. About a fifth of the bay plates are dark steel instead of painted
  (seeded per piece, so each module type has its own pattern).
- Frames: haunched portal frames (inner outline: walls at |x| = 1.5 up to y = 3.0, haunch to y = 3.5 between |x| ≤ 0.85)
  at module joints (light half-frames, recessed 3 cm) and at z = 2 (full I-section, hazard-painted feet). The separate
  `corr_rib` is the heavy version for joints.
- Ceiling: deck y = 3.62 with stiffeners; **light rail** (strut channel) at **x = 0, bottom y = 3.15**, continuous in every
  corridor piece (follows the corner bend, branch rail joins at the T); cable tray x 0.30–0.86 (y 3.24–3.33, 14 cables);
  pipe bundle x -0.43..-0.89 (y ≈ 3.3; painted Ø0.13, red Ø0.10, bare Ø0.09) on trapeze hangers at z = 1 and 3.
- Lights: hang `light_strip` (kit_fixtures, origin at its top mount) from the rail at (0, 3.15, z); recommended z = 2
  in each module (between hangers). The fixture bottom ends ~0.14 m below the rail (y ≈ 3.01).

## Ribs
`corr_rib` spans z ∈ [-0.175, 0.175] around its origin: place it with the same transform as the piece that starts at a joint
(e.g. rib at (0,0,4) between two straights; rib at the corner exit with position (2,0,2), rotation.y = PI/2). It is designed
to sit over the light joint half-frames (no z-fighting); every joint may have one, or alternate for rhythm.

## Collision (corridors)
Every piece has a child mesh `<piece>__col` (closed axis-aligned boxes: floor top at y = 0, walls at the clear boundary,
ceiling underside at y = 3.0; M_Plastic; vertex Mask constant). Hide it in-engine and build static colliders from it. The
vent piece's collision keeps the 0.8 × 0.6 opening with a closed pocket behind it.

## Materials / masks / UVs
Materials used: M_PaintedSteel, M_PaintedSteelHazard, M_PaintedSteelRed, M_DarkSteel, M_BareSteel, M_RustySteel,
M_DiamondPlate, M_Grate, M_Rubber, M_Glass (windows, booth glass), M_GlassFrosted (light_cage globe, high-bay diffuser),
the emissives, M_WindowBacklight (hall booth backlight), M_Molten (pit floor), M_ScreenDisplay (room and booth screens),
M_Plastic (collision only). One mesh per piece, one primitive
per material: corridor modules ≤ 11 draw calls per instance, catwalk/fixture pieces ≤ 9, hall walls 9–13, rooms 13–15
(placed once each).
Vertex colour `Mask` (COLOR_0, normalized u16): R = AO (Cycles bake, 0.7 m, baked with the neighbouring modules in place so
joints match), G = convex edge wear (scale-aware: dihedral angle / face width, so 4–8 mm bevels → 1, pipes ≈ 0),
B = cavity (0.12 m AO + concave edges), A = per-part random. UV0 = 1 m per unit box projection (world aligned in piece
space, so 2 m / 1 m texture sets tile seamlessly across joints); pipes/cables use unwrapped cylindrical UVs (u = arc length).

## Rooms (kit_arch.glb)
Origin on the floor at the room centre. Interior wall faces (panel planes) are inset 0.15 m from the nominal footprint;
wall structure lies 0.10–0.13 m behind them. Doorways are 3.04 × 3.02 m (2 cm larger than the corridor clear section so a
`corr_rib` at the joint keeps its own inner faces). Corridors and door frames join at the **nominal** boundary.
- `airlock_room` 6 × 6 × 4: door_frame + leaves at (0, 0, 3), airlock_door at (0, 0, -3).
- `junction_room` 12 × 12 × 7: open doorway -Z (heavy portal surround, 0.14 deep, envelops the rib), door frames at +Z and
  +X (nominal 6). -X wall carries the observation window (z ±3.9, y 1.1–3.9) and stays within x ≥ -5.92 so
  `hall_wall_10m_window` (back face x = -5.9 when the hall wall is at x = -6) sits right behind it; window mullions align.
  Mezzanine on +X at y 3.5 (stair rising +Z from z 0.6), notch over the +X door, red beacon at (4.5, 3.25, -3).
  Mezzanine edge: web-stiffened front girder with joist clip angles, hazard band in the edge channel, rating plates at
  z ±1.2; under the deck a cable tray (x 3.78) and four caged bulkhead lamps facing down — lit amber lenses at
  (4.7, 3.33, ±4.9) (put engine lights there if wanted), dead ones at (4.7, 3.33, ±2.4).
- `tram_platform` (16 × 8 m deck + track trench): origin floor centre, length along local Z, doorway in the -Z end wall
  (panel z = -8; the corridor's last module ends at z = -8 with a `corr_rib`), back wall +X (x = 4), +Z end closed,
  trench on -X. **tram_car fit:** rail top y = -1.3, rails at x = -5.7 ± 0.72 → place the car at local (-5.7, -1.3, 0),
  yaw 90 (level: world (30, -1.3, 46.7), yaw 180 with the platform at (30, 0, 41), yaw 90); its floor (+1.3) is flush
  with the deck and its side is 0.07 m off the edge. End barriers cover the edge beyond the car ends (|z| 6.88–7.7);
  tunnel portals (x -7.7..-4, up to y 4.3) lead to 4 m dark capped stubs and are closed by collision. Engine lights:
  spot under the ceiling lamp (lens y 5.65 at (0, 0)), amber caged lamp at (3.84, 3, 6). The centreline band x ±1 from
  the doorway to z = 0 is kept clear (benches against the back wall at z -5.85..-4.15 and 2.15..3.85). Upper wall
  plates vary (dark steel, bolted doublers); two conduits drop from the service zone into the route-map screen.

## Doors (kit_doors.glb)
Door plane z = 0, origin on the floor at the opening centre (same transform as a `corr_rib` at that joint).
`door_frame` clear opening x ±1.30, y 0.022–2.80, faces at z = ±0.30 (identical both sides, status-lamp sockets at
(1.9, 2.92, ±0.30)); `door_leaf_l/_r` share the frame origin and slide ∓/±1.32 m along x to open. In a corridor the frame
beyond |x| 1.62 is buried in the walls, so mount the lock panel / status lamp on the room side (local -z for the current
doors: lock panel at (1.95, 0, -0.33) with rotation.y = π, lamp at (1.9, 2.9, -0.30)).
`airlock_door` fills a 3 × 3 doorway (room side +z).

## Fixtures (kit_fixtures.glb)
`light_strip` hangs from the corridor light rail at (0, 3.15, z). Wall items (`light_cage`, `valve_wheel`,
`vent_grille_wall`, `junction_box`, `fuse_panel`, `sign_plate`) have their back plane at z = 0, centred, facing +z.
`light_cage` is a small bright core inside a frosted glass globe (`M_GlassFrosted`: engine recipe = light diffuse tint,
high roughness, faint emissive linked to the lamp) with a thin bare-steel guard, so it reads as a soft point of light at
distance. `light_highbay` origin = top suspension point (hang at ceiling − 2.5); its reflector mouth is closed by the same
frosted diffuser (y −0.512..−0.53) with a light two-bar guard below. Pipe bundle pieces run along +z (elbow exits +x at
(1, 0, 1)); `pipe_vertical_4m` runs +y with the wall plane at z = -0.25.

## Catwalks (kit_catwalk.glb)
Deck top y = 0, width 1.6 m, railing line x ±0.79 (top rail 1.07, mid rail 0.55, kick plate 0.14). Nothing crosses the
walkway between the rails below 2.2 m (hanger rods are outboard at x ±0.95 and rise to y 2). Decks are continuous to the
piece ends (no gaps at joins). `catwalk_platform_4x4` (origin at the -Z edge centre, deck x ±2, z 0..4) leaves 1.7 m
railing gaps centred on all four edges; close unused gaps with `catwalk_rail_gate` at the gap centre. `catwalk_corner`
exits at (1, 0, 1) toward +X, `catwalk_t` continues to (0, 0, 2) and branches at (1, 0, 1), `catwalk_stairs` rises 2 m over
4 m. `catwalk_rail_lamp`: origin = lamp centre, place at deck + 0.35, 0.9 m from the centreline with local +z pointing
away from it (clamp toward -z), and not at catwalk_4m local z = 1 or 3 (hanger rods).

## Hall shell (kit_hall.glb)
`hall_wall_10m` (and `_door`, `_window`): 10 × 40 m, origin bottom centre, interior face +z, everything behind the plating
within z ≥ -0.1. Modules tile along x every 10 m; the half ribs at |x| 4–5 make one 2 m rib per joint, with truss corbels
(top y 37.26) on each rib. Lower belt girder y 14.4–15.0 (below the ledges), service ledge y 12, capital belt 36–37.2.
Control booth (plain and `_door`): |x| < 1.45, y 30.4–32.4, out to z 1.4; one 0.9 m window band (y 31.15–32.05, glass
z 1.33, single 40 mm centre post) looks into a 0.9 m deep lit room whose ceiling (y 32.3) rises behind the window head,
so steep views from the catwalks still see lit rear wall: a backlight panel in its own material
`M_WindowBacklight` (z 0.425; engine recipe dims/varies it per window, some dark) behind dark silhouettes (desk with
two monitor backs, cabinet, chair back, hanging lamp shade, sagging cable) and a small M_ScreenDisplay, so at distance
the booth reads as an occupied control-room slot rather than a glowing card. Over the ledge level (wall-local y 20–22) nothing projects beyond z 0.17 between ribs so the
manipulator carriage can travel. `_door`: opening |x| ≤ 1.52, y 24–27.02 (catwalk deck at y 24), surround z 0..0.42,
door_frame fits at (0, 24, 0). `_window`: opening |x| < 4, y 25–28, glass at z 0.08, mullions x ±1.3.
`hall_pillar`: 3 × 3 m column, ≤ 1.74 m from its axis between y 23.5 and 26.5 (catwalk level). `hall_pit_floor_10m`:
10 × 10 m tile, top y 0. `hall_truss_40m`: spans local z ±20, place at wall base + 38.71 over a joint so the shoes sit on
the corbels. `hall_ledge_12m`: 12 m along x, 5 m deep along +z, deck top y 0 (= wall-local 20 at LEDGE_Y -4); rail
trenches z 0.08–0.72 / 4.28–4.92 take `arm_rail` at z 2.5; front edge open.

## Collision (all kits)
Every piece has its own `<piece>__col` child (closed boxes, M_Plastic) following the walkable shape: floors to the
walkable top, walls around openings (never a box across a doorway or walkway), catwalk deck + railings, stair ramps with
side walls, the tram trench floor and end barriers. Tunnel portals and the hall roof are deliberately closed.

## Piece table — kit_arch.glb (generated)
<!-- BEGIN:TABLE:arch -->
| node | tris | bounds min (x,y,z) | bounds max (x,y,z) | connections [x,y,z -> facing] | children | notes |
|---|---:|---|---|---|---|---|
| `airlock_room` | 71396 | (-2.98, -0.32, -2.98) | (2.98, 4.40, 2.98) | door: (0,0,3) -> (0,0,1)<br>hatch: (0,0,-3) -> (0,0,-1) | `airlock_room__col` (180) | 6 x 6 x 4 m pressure chamber, origin floor centre. Doorways 3.04 x 3.02 centred in the +-Z walls (panel planes |x|,|z| = 2.85; nominal boundary 3.0 where the corridors/door frames join). door_frame + leaves at (0,0,3); airlock_door at (0,0,-3). Lockers, harness bench, console, pressure vessels, purge ring, beacon (engine light at (0,3.6,0)). |
| `corr_corner` | 57814 | (-2.00, -0.47, 0.00) | (2.00, 3.94, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (2,0,2) -> (1,0,0) | `corr_corner__col` (60) | 90 deg turn toward +X. Next piece at exit: position (2,0,2), rotation.y = +PI/2. For a walker heading +Z, +X is on the LEFT (three.js right-handed); traverse it backwards for the opposite turn (rotate, never mirror). Clear space: x in [-1.5,2], z in [0,3.5] minus the inner corner x>1.5,z<0.5. |
| `corr_end` | 59838 | (-2.00, -0.85, 0.00) | (2.00, 3.94, 4.10) | in: (0,0,0) -> (0,0,-1) | `corr_end__col` (60) | Dead end: end wall face (panel plane) at z=3.72, clear space ends at z=3.6. Sealed circular hatch, valve, junction box. Services turn into floor/ceiling. |
| `corr_rib` | 15920 | (-2.02, 0.00, -0.21) | (2.02, 4.02, 0.21) | at: (0,0,0) -> (0,0,1) | `corr_rib__col` (36) | Heavy ring frame, z in [-0.175, 0.175]. Place at any module joint with the SAME transform as the piece that starts at that joint. Inner faces exactly on the clear boundary; 12 mm hazard threshold plate on the floor. |
| `corr_straight_a` | 53208 | (-2.00, -0.47, 0.00) | (2.00, 3.94, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1) | `corr_straight_a__col` (48) | Base module. +X wall = variant A (conduit channel y 1.0-1.48), -X wall = variant B (pipe recess y 1.96-2.56, low conduits y 0.6-0.88). Mid portal frame at z=2 (inner face on clear boundary). Light rail x=0, bottom y=3.15. |
| `corr_straight_b` | 59478 | (-2.00, -0.47, 0.00) | (2.09, 3.94, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1) | `corr_straight_b__col` (84) | Variant: maintenance alcove in +X wall (z 2.2-3.8, 0.55 m deep), wall louvre vents on -X wall, one dented/bent panel (+X wall, z 0.1-1.9) with a peeled corner, hanging cable loop. |
| `corr_straight_c` | 52624 | (-2.00, -0.47, 0.00) | (2.00, 3.94, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1) | `corr_straight_c__col` (48) | Variant: observation window in the +X wall, glass pane 2.2 x 1.2 m (z 0.9-3.1, y 1.05-2.25) in a heavy frame (M_Glass child-free, same mesh). Nothing is modelled behind the glass (void) - place a room/hall behind it. |
| `corr_t` | 49334 | (-2.00, -0.80, 0.00) | (2.00, 3.94, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1)<br>branch: (2,0,2) -> (1,0,0) | `corr_t__col` (60) | T junction: through along +Z, branch toward +X (exit at (2,0,2), rotation.y = +PI/2). Branch mouth framed by a portal at x in [1.5,1.72]. Branch services dive into floor/ceiling at x~1.3. |
| `corr_vent` | 55984 | (-2.30, -0.47, 0.00) | (2.00, 3.94, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1)<br>vent: (-1.5,1.3,1) -> (1,0,0) | `corr_vent__col` (144), `corr_vent_grille` (1224 tris) | Like straight_a; vent opening on the -X wall: x=-1.5, z in [0.6,1.4], y in [1.0,1.6] (0.8 x 0.6, sill at 1.0 m). Duct goes 0.8 m into the wall then drops into a shaft. Child node corr_vent_grille: origin = opening centre (-1.54, 1.3, 1.0), faces +X; detach and push along +X to blow it off. |
| `junction_room` | 247426 | (-5.95, -0.32, -5.98) | (5.98, 7.06, 5.98) | south: (0,0,-6) -> (0,0,-1)<br>north: (0,0,6) -> (0,0,1)<br>east: (6,0,0) -> (1,0,0) | `junction_room__col` (460) | 12 x 12 x 7 m hub, origin floor centre; panel planes at 5.85 (corridors/doors join at the nominal boundary 6). Open doorways (3.04 x 3.02) centred in -Z (portal surround envelops the corr_rib), +Z and +X (door frames). -X wall: observation window z +-3.9, y 1.1-3.9, mullions z +-1.3, wall kept within x >= -5.92 (hall_wall_10m_window back face sits behind it). Mezzanine along +X: deck top y 3.5, x 3.4-5.85 (cut back to x 5.42 over the +X door for |z| < 2.95); stair x 2.1-3.3 rising +Z from z 0.6 to 4.5, landing to z 5.42. Red beacon hangs at (4.5, 3.25, -3); ceiling lamp lens y 6.64; switchgear on the deck at the +Z end. Under-deck caged bulkhead lamps face down from the joists: lit amber lenses at (4.7, 3.33, +-4.9), dead ones at (4.7, 3.33, +-2.4); cable tray under the deck at x 3.78. |
| `tram_platform` | 232130 | (-8.13, -1.92, -12.13) | (4.13, 6.06, 12.13) | door: (0,0,-8) -> (0,0,-1) | `tram_platform__col` (228) | Origin floor centre; 16 m along Z, deck x -4..4 (top y 0). Corridor doorway 3.04 x 3.02 centred in the -Z end wall (panel plane z -8; corridor ends at z -8 with a corr_rib there). Back wall +X (panel x 4), +Z end closed. Track trench on -X: edge x -4 (rubber gap strip), trench floor y -1.62, rails x -5.7 +- 0.72 with the rail top at y -1.3 = tram_car origin (car floor +1.3 flush with the deck): car at local (-5.7, -1.3, 0) yaw 90. Tunnel portals x -7.7..-4, y up to 4.3 in both end walls, 4 m dark capped stubs; collision blocks the portals. End barriers on the edge at |z| 6.88-7.7. Ceiling y 6, lamp lens y 5.65 at (0,0); amber caged lamp at (3.84, 3, 6). Centre band x +-1 from the doorway to z 0 kept clear. |
<!-- END:TABLE:arch -->

## Piece table — kit_doors.glb (generated)
<!-- BEGIN:TABLE:doors -->
| node | tris | bounds min (x,y,z) | bounds max (x,y,z) | connections [x,y,z -> facing] | children | notes |
|---|---:|---|---|---|---|---|
| `airlock_door` | 14844 | (-1.78, 0.00, -0.02) | (1.78, 3.28, 0.64) | at: (0,0,0) -> (0,0,1) | `airlock_door__col` (24) | Sealed octagonal pressure hatch in a bulkhead plate filling a 3 x 3 doorway centred at x 0, z 0; room side +z. |
| `door_frame` | 43280 | (-2.80, 0.00, -0.44) | (2.80, 3.64, 0.44) | at: (0,0,0) -> (0,0,1) | `door_frame__col` (36) | Door plane z = 0, origin on the floor at the opening centre; place at a corridor/room joint like a corr_rib. Clear opening x +-1.30, y 0.022-2.80; leaf slot |z| < 0.14; pockets to |x| 2.80; faces at |z| 0.30 (both faces identical: lamp sockets at (1.9, 2.92, +-0.30)). In corridors the frame beyond |x| 1.62 is hidden in the walls. |
| `door_leaf_l` | 17760 | (-1.42, 0.04, -0.14) | (0.00, 2.97, 0.14) |  | `door_leaf_l__col` (12) | Left leaf, x in [-1.42, 0]; origin = frame origin. Open: position.x -= 1.32. |
| `door_leaf_r` | 17760 | (0.00, 0.04, -0.14) | (1.42, 2.97, 0.14) |  | `door_leaf_r__col` (12) | Right leaf, x in [0, 1.42]; origin = frame origin. Open: position.x += 1.32. |
| `door_lock_panel` | 2838 | (-0.17, 0.00, 0.00) | (0.17, 1.66, 0.17) |  | `door_lock_panel__col` (12) | Access panel, origin on the floor below it, back plane z = 0, faces +z (panel y 1.0-1.66). |
<!-- END:TABLE:doors -->

## Piece table — kit_fixtures.glb (generated)
<!-- BEGIN:TABLE:fixtures -->
| node | tris | bounds min (x,y,z) | bounds max (x,y,z) | connections [x,y,z -> facing] | children | notes |
|---|---:|---|---|---|---|---|
| `cable_tray_4m` | 4672 | (-0.31, -0.37, 0.00) | (0.32, 0.60, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1) | `cable_tray_4m__col` (12) | 0.5 m ladder tray along z 0..4, origin at the tray bottom centre; hanger rods 0.6 m up. |
| `fuse_panel` | 7076 | (-0.37, -0.50, 0.00) | (0.35, 1.20, 0.26) |  | `fuse_panel__col` (12) | 0.7 x 1.0 breaker cabinet, back plane z = 0, centre at origin, faces +z. |
| `junction_box` | 1316 | (-0.22, -0.65, 0.00) | (0.20, 0.65, 0.20) |  | `junction_box__col` (12) | 0.4 x 0.5 x 0.18 junction box, back plane z = 0, centred, faces +z; conduits 0.4 m up/down. |
| `light_cage` | 1420 | (-0.11, -0.15, 0.00) | (0.11, 0.40, 0.19) |  | `light_cage__col` (12) | Wall bulkhead lamp; origin wall-mount centre, back plane z = 0, faces +z (reaches z 0.195). Small emissive core (r 0.034, z 0.075-0.147) inside a frosted M_GlassFrosted globe (r 0.078), 3 mm bare-steel guard; put its point light >= 0.3 m in front of the globe. |
| `light_highbay` | 4864 | (-0.44, -0.56, -0.44) | (0.44, 2.53, 0.44) |  | `light_highbay__col` (12) | Hall high-bay; origin = top suspension point (rod goes 2.5 m up). Frosted M_GlassFrosted diffuser across the reflector mouth (y -0.512..-0.53, r 0.40), light guard at y -0.55. |
| `light_strip` | 2874 | (-0.09, -0.21, -0.80) | (0.09, 0.00, 1.15) |  | `light_strip__col` (12) | Origin = mount on the bottom of the corridor light rail: place at (0, 3.15, z); 1.6 m along z; emissive tube at y -0.16. |
| `light_warning` | 980 | (-0.11, 0.00, -0.11) | (0.11, 0.25, 0.11) |  | `light_warning__col` (12), `light_warning_rotor` (68 tris) | Rotating beacon on a horizontal surface (dome +y); child light_warning_rotor spins about local y. |
| `pipe_elbow` | 4772 | (-0.33, -0.14, -0.01) | (1.01, 0.62, 1.33) | in: (0,0,0) -> (0,0,-1)<br>out: (1,0,1) -> (1,0,0) | `pipe_elbow__col` (24) | 90 deg bend; exit (1,0,1), rotation.y = +PI/2. |
| `pipe_straight_4m` | 6676 | (-0.37, -0.14, -0.01) | (0.31, 0.62, 4.01) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1) | `pipe_straight_4m__col` (12) | 3-pipe bundle along +z, axis at origin. |
| `pipe_vertical_4m` | 6312 | (-0.39, -0.01, -0.25) | (0.33, 4.01, 0.12) | in: (0,0,0) -> (0,-1,0)<br>out: (0,4,0) -> (0,1,0) | `pipe_vertical_4m__col` (12) | Vertical bundle y 0..4 on stand-off brackets; wall plane at z = -0.25. |
| `sign_plate` | 540 | (-0.30, -0.15, 0.00) | (0.30, 0.15, 0.03) |  | `sign_plate__col` (12) | Blank 0.6 x 0.3 stencil plate on stand-offs; back plane z = 0, centred, faces +z. |
| `valve_wheel` | 1680 | (-0.21, -0.21, 0.00) | (0.21, 0.22, 0.35) |  | `valve_wheel__col` (12) | Wall gate valve: base on the wall (z = 0), hand wheel R 0.2 facing +z. |
| `vent_grille_wall` | 1772 | (-0.44, -0.29, 0.00) | (0.44, 0.29, 0.06) |  | `vent_grille_wall__col` (12) | 0.8 x 0.5 louvred wall vent; back plane z = 0, centred, faces +z. |
<!-- END:TABLE:fixtures -->

## Piece table — kit_catwalk.glb (generated)
<!-- BEGIN:TABLE:catwalk -->
| node | tris | bounds min (x,y,z) | bounds max (x,y,z) | connections [x,y,z -> facing] | children | notes |
|---|---:|---|---|---|---|---|
| `catwalk_4m` | 8656 | (-1.00, -0.30, 0.00) | (1.00, 2.00, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,4) -> (0,0,1) | `catwalk_4m__col` (36) | 1.6 m grating walkway, deck top y 0, z 0..4; railing line x +-0.79 (top rail 1.07, mid 0.55, kick 0.14), posts at z 0.25 / 2.25. Hanger rods at x +-0.95, z 1 / 3, rising to y 2 (outside the rails; nothing crosses the walkway). Deck continuous to both ends. |
| `catwalk_corner` | 4538 | (-1.00, -0.30, 0.00) | (1.00, 2.00, 1.88) | in: (0,0,0) -> (0,0,-1)<br>out: (1,0,1) -> (1,0,0) | `catwalk_corner__col` (72) | 2 x 2 m corner cell; next piece at (1,0,1) with rotation.y = +PI/2. |
| `catwalk_platform_4x4` | 16614 | (-2.18, -0.54, -0.08) | (2.18, 2.48, 4.07) | s: (0,0,0) -> (0,0,-1)<br>n: (0,0,4) -> (0,0,1)<br>e: (2,0,2) -> (1,0,0)<br>w: (-2,0,2) -> (-1,0,0) | `catwalk_platform_4x4__col` (108) | Deck x -2..2, z 0..4, origin at the -Z edge centre. Railing gaps 1.7 m centred on every edge: close unused ones with catwalk_rail_gate at the gap centre (yaw 0 for edges along X, 90 for edges along Z). |
| `catwalk_rail_gate` | 1568 | (-0.88, -0.01, -0.05) | (0.88, 1.09, 0.05) |  | `catwalk_rail_gate__col` (12) | Fixed railing filler for a 1.7 m platform gap; origin at the gap centre, spans local x +-0.85. |
| `catwalk_rail_lamp` | 1092 | (-0.06, -0.35, -0.12) | (0.06, 0.09, 0.06) |  | `catwalk_rail_lamp__col` (12) | Emergency path lamp: origin = globe centre (place at deck + 0.35, 0.9 m off the catwalk centreline); clamp reaches 0.11 m toward local -z onto the kick plate, so local +z points away from the centreline. Keep clear of the catwalk_4m hanger rods (local z 1 / 3). |
| `catwalk_stairs` | 4676 | (-0.90, -0.02, -0.06) | (0.90, 3.19, 4.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,2,4) -> (0,0,1) | `catwalk_stairs__col` (40) | Rises 2 m over 4 m along +z (10 treads). |
| `catwalk_t` | 4390 | (-1.00, -0.30, 0.00) | (1.00, 2.00, 2.00) | in: (0,0,0) -> (0,0,-1)<br>out: (0,0,2) -> (0,0,1)<br>branch: (1,0,1) -> (1,0,0) | `catwalk_t__col` (84) | Through z 0..2 plus a +X branch at (1,0,1) (rotation.y = +PI/2). |
| `ladder_4m` | 3064 | (-0.37, 0.00, -0.42) | (0.37, 4.00, 0.20) |  | `ladder_4m__col` (12) | Origin at the bottom centre, climbing face toward -z, wall brackets reach z +0.2; 4 m tall with cage. |
<!-- END:TABLE:catwalk -->

## Piece table — kit_hall.glb (generated)
<!-- BEGIN:TABLE:hall -->
| node | tris | bounds min (x,y,z) | bounds max (x,y,z) | connections [x,y,z -> facing] | children | notes |
|---|---:|---|---|---|---|---|
| `hall_ledge_12m` | 22620 | (-6.01, -4.70, 0.00) | (6.01, 2.90, 5.02) |  | `hall_ledge_12m__col` (96) | Cantilever ledge: 12 m along x (centred), 5 m deep along +z from the wall face z 0, deck top y 0 (wall-local y 20). Rail trenches z 0.08-0.72 / 4.28-4.92 (0.78 deep) take arm_rail (placed at z 2.5) flush with the deck; knee braces reach y -4.1; beacon at (0, 2.55, 0.2). |
| `hall_pillar` | 43104 | (-4.20, 0.00, -4.20) | (4.20, 40.00, 4.20) |  | `hall_pillar__col` (24) | 3 x 3 x 40 m built-up column, origin bottom centre; plinth 4.2 m (y < 1.4); capital above y 35. Between y 23.5 and 26.5 everything stays within 1.74 m of the axis (per axis). |
| `hall_pit_floor_10m` | 12030 | (-5.00, -0.70, -5.00) | (5.00, 0.12, 5.00) |  | `hall_pit_floor_10m__col` (12) | 10 x 10 m abyss floor tile, top y 0, origin tile centre; tiles seamlessly (drain channel along its -Z edge, rails along x at z 1.55 / 2.45). Glowing cracks use M_Molten. |
| `hall_truss_40m` | 21280 | (-0.40, -2.48, -20.24) | (0.40, 1.25, 20.24) |  | `hall_truss_40m__col` (12) | Riveted roof truss spanning local z -20..20, chords at y +-1.1, origin at its centre. Bearing shoes sit 1.45 m below the origin: place at y = wall base + 38.71 over a wall joint. |
| `hall_wall_10m` | 56688 | (-5.00, 0.00, -0.10) | (5.00, 40.00, 1.52) | left: (-5,0,0) -> (-1,0,0)<br>right: (5,0,0) -> (1,0,0) | `hall_wall_10m__col` (48) | 10 x 40 m wall module, origin bottom centre, interior face +z (plating at z 0, back skin to z -0.1). Tiles along x every 10 m; half ribs at |x| 4-5 form a 2 m rib (z to 0.35) at each joint with truss corbels (top y 37.26). Lower belt y 14.4-15.0, capital belt 36-37.2; service ledge at y 12. Band y 20-22 (arm carriage over the ledges) stays within z 0.17 between ribs. Control booth |x| < 1.45, y 30.4-32.4, out to z 1.4 (roof lip 1.52): window band y 31.15-32.05, glass z 1.33-1.34 split by one 40 mm centre post; behind it a 0.9 m deep lit room (ceiling y 32.3, rising behind the window head): rear wall face z 0.42 carrying an M_WindowBacklight panel (|x| < 1.32, y 31.21-32.24, z 0.425) and a small M_ScreenDisplay (x -1.17..-0.73, y 31.55-31.83); silhouettes between backlight and glass (desk with two monitor backs, cabinet at the right, chair back, hanging lamp shade, sagging cable). Same booth on _door. |
| `hall_wall_10m_door` | 61930 | (-5.00, 0.00, -0.10) | (5.00, 40.00, 1.52) | left: (-5,0,0) -> (-1,0,0)<br>right: (5,0,0) -> (1,0,0)<br>door: (0,24,0) -> (0,0,-1) | `hall_wall_10m_door__col` (120) | As hall_wall_10m with a 3.04 x 3.02 opening (|x| 1.52, y 24-27.02) for a catwalk deck at y 24; heavy surround z 0..0.42 envelops the corr_rib; door_frame fits at (0, 24, 0); corridor continues toward -z. |
| `hall_wall_10m_window` | 57454 | (-5.00, 0.00, -0.10) | (5.00, 40.00, 1.32) | left: (-5,0,0) -> (-1,0,0)<br>right: (5,0,0) -> (1,0,0) | `hall_wall_10m_window__col` (120) | As hall_wall_10m with an 8 x 3 m window (|x| < 4, sill y 25, head y 28), glass at z 0.08, mullions x +-1.3 (aligned with junction_room placed at (0,24,-6) yaw 90). |
<!-- END:TABLE:hall -->

## Known limitations / TODO (updated as the kit evolves)
- Nothing is modelled behind wall back skins (|x| > 2.0) — the corridor is meant to be seen from inside.
- Rooms and hall pieces bake AO with neighbouring pieces as occluders, but not with other agents' machinery (tram car, arms).
- M_Molten (pit-floor cracks) has no preview colour in common.py; build_arch_preview.py adds an orange emission for it
  (likewise M_GlassFrosted and M_WindowBacklight; their engine recipes live engine-side in src/render/Materials.js, not
  in this kit).
- The tram tunnel stubs are 4 m dark capped boxes (no tunnel beyond); the portals' collision is closed.
- Corridor modules repeat their dark/painted plate pattern every 4 m within a module type (seeded per piece).
