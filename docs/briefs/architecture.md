# Brief: Architecture kit — corridors, rooms, airlock, foundry hall shell, doors, catwalks, stairs, lights, pipes

Read docs/briefs/COMMON.md and docs/DESIGN.md (§1 setting, §3 conventions, §5 level plan, §7 budgets) first.

## Your files
- tools/blender/build_arch_*.py (+ helpers tools/blender/arch_*.py)
- public/assets/models/kit_arch.glb (corridor & room modules), kit_doors.glb, kit_catwalk.glb, kit_hall.glb,
  kit_fixtures.glb (lights, pipes, cable trays, vents)
- previews/architecture/**, docs/assets/architecture.md (MUST include a table of every piece: node name,
  footprint/bounds in three.js coordinates, connection points, notes)

## Coordinate & modularity rules (critical — the lead assembles the level from your pieces in code)
- Each kit piece is a separate top-level node in the GLB, named exactly as below, origin at its connection point.
- Three.js axes after export: +Y up, the corridor "length" runs along **+Z** (Blender −Y). A straight piece of length
  4 m spans z ∈ [0, 4] (Blender y ∈ [−4, 0]), centered at x = 0, walkable floor top at y = 0.
- Corridor interior clear space: width 3.0 m (x ∈ [−1.5, 1.5]), height 3.0 m. Walls/ceiling/sub-floor geometry
  outside that (shell up to ~0.8 m thick so neighbouring corridors don't intersect when placed 6 m apart).
- Grid: 4 m modules. Pieces must tile seamlessly end-to-end and with the corner/T pieces.
- Collision: for every piece also include a simplified collision mesh child named `<piece>__col` (closed, few
  hundred tris, walls/floor/ceiling only, M_Plastic material, it will be hidden in engine).
- Instancing: the engine instances repeated pieces; keep each piece a single mesh per material where possible.

## Pieces (names exactly)
Corridor family (claustrophobic, ribbed, industrial; floor = grating panels over a 0.4 m trench with pipes/cables
visible below, side walls = layered panels with recesses, conduits, wall-mounted pipe runs, a cable tray and pipe
bundle along the ceiling, structural rib frames):
`corr_straight_a`, `corr_straight_b` (variant: wall vents, maintenance alcove, damaged/bent panel),
`corr_straight_c` (variant: one side has a long observation window frame (M_Glass pane) — 2.2×1.2 m),
`corr_rib` (heavy structural ring frame placed at module joints, 0.35 m deep, centered at z=0),
`corr_corner` (90° turn to the right: enters at z=0 going +Z, exits toward +X; footprint 4×4 m, exit connection at
(2, 0, 2) facing +X — document precisely), `corr_t` (T junction: through +Z and branch +X), `corr_end` (dead-end wall
with panel detail), `corr_vent` (wall vent opening module: like straight_a but with a 0.8×0.6 m vent opening at 1.0 m
height on the left wall (x=−1.5) with a separate grille node `corr_vent_grille` that can be blown off).
Doors (kit_doors.glb): `door_frame` (heavy bulkhead frame fitting the corridor cross-section at z=0, with hazard
paint, hydraulic pistons, status light sockets) + `door_leaf_l`, `door_leaf_r` (separate sliding leaves, closed
position, slide ±x by 1.3 m to open; heavy, 0.25 m thick, layered), `door_lock_panel` (small wall panel with screen,
M_ScreenDisplay). `airlock_door` (big circular/octagonal hatch with radial locking bolts, leaves or iris, ~2.6 m).
Rooms: `airlock_room` (6×6×4 m small chamber: pressure vessels, purge vents, warning lights, benches, lockers, two
door openings on ±Z centered), `junction_room` (12×12 m, two levels: ground floor + mezzanine catwalk at 3.5 m with
stairs, a large observation window wall 8×3 m on the −X side looking into the foundry, consoles area, openings:
corridor-sized doorways at the middle of +Z and −Z walls and a door on +X; ceiling 7 m), `tram_platform` (16×8 m
platform with a track trench on +X side, canopy structure, benches, signage boards).
Catwalks (kit_catwalk.glb): `catwalk_4m` (1.6 m wide grated deck (M_Grate alpha texture + real frame), handrails both
sides with posts, kickplates, cable runs under, support hangers going up 2 m), `catwalk_corner`, `catwalk_t`,
`catwalk_stairs` (rise 2 m over 4 m run), `catwalk_platform_4x4`, `ladder_4m`.
Foundry hall shell (kit_hall.glb, monumental scale; the Smelting Bay is ~40 m wide × 80 m long × 40 m tall):
`hall_wall_10m` (10 m wide, 40 m tall wall section: giant ribs, layered plating, horizontal service ledges, pipes,
vents, windows of control booths high up), `hall_pillar` (massive column 3×3 m, 40 m tall with ribs/bracing),
`hall_truss_40m` (ceiling truss spanning 40 m), `hall_floor_10m` (abyss-side floor section with railing edge),
`hall_end_wall` (40 m wide end wall with huge sealed blast door shape).
Fixtures (kit_fixtures.glb): `light_strip` (ceiling linear fixture 1.6 m with cage & M_EmissiveWhite tube),
`light_cage` (wall bulkhead cage lamp), `light_highbay` (big industrial hanging spotlight for the hall, M_EmissiveWhite
lens), `light_warning` (rotating beacon housing with M_EmissiveRed lens + separate node `light_warning_rotor`),
`pipe_straight_4m` (bundle of 3 pipes with brackets & flanges), `pipe_elbow`, `pipe_vertical_4m`, `valve_wheel`,
`cable_tray_4m` (with cables), `vent_grille_wall`, `junction_box`, `fuse_panel`, `sign_plate` (blank metal plate for
stencils).

## Detail bar
Everything beveled; real panel gaps (5–10 mm), bolts/rivet rows (instanced in Blender via geometry), weld seams,
dents, bent edges on damaged variants. Corridors must feel dense and layered at 1–3 m viewing distance.
Triangle guidance: corridor modules 25–60k each (they're instanced), rooms ≤ 300k, hall pieces ≤ 150k each.
Mask vertex colors (AO/edge/cavity) are essential for the engine's wear/grime — bake them per piece.
UV0 at 1 m = 1 UV unit (uv_meters).

## Verify
Assemble a test corridor (e.g. 3× straight + rib + corner) in a scratch Blender scene and render Cycles previews from
eye height (1.7 m) inside; check seamless tiling. Then in-engine viewer shots of single pieces
(`light=corridor`, `floor=0`). Iterate until it looks like a dense AAA sci-fi industrial environment.
