# Brief: Monumental machinery & props

Read docs/briefs/COMMON.md and docs/DESIGN.md (§1 setting, §3 conventions, §5 level plan) first.

## Your files
- tools/blender/build_mach_*.py (+ helpers tools/blender/mach_*.py)
- public/assets/models/mech_arm.glb, machinery.glb, props.glb
- previews/machinery/**, docs/assets/machinery.md (node hierarchy, pivots, rotation axes & ranges, sizes)

## Articulated mechanical arm (`mech_arm.glb`) — hero machinery of the Smelting Bay
A colossal industrial manipulator arm (~18 m reach) mounted on a rotating base on a wall or ceiling rail. Built as a
NODE HIERARCHY (not skinned) so the engine animates it procedurally: `arm_base` → `arm_turret` (yaw) → `arm_shoulder`
(pitch) → `arm_upper` → `arm_elbow` (pitch) → `arm_fore` → `arm_wrist` (pitch+roll) → `arm_claw` → `arm_finger_a/b/c`
(three-finger grab, each pitch). Every node's origin = its joint pivot, local rotation axis documented (prefer pitch
about local X, yaw about local Y in three.js terms). Hydraulic cylinders as separate pairs `piston_<n>_cyl` /
`piston_<n>_rod` parented to the two segments they connect with documented anchor points so the engine can aim them
at each other (lookAt) to stay attached while the arm moves. Massive structural detail: box-section beams with
lightening holes, ribs, bolted flanges, slew bearing ring with bolts, cable chains / hose bundles (static), warning
paint (M_PaintedSteelHazard), worn yellow-grey industrial paint (M_PaintedSteel), chrome piston rods (M_Chrome),
dark steel (M_DarkSteel), grease/oil grime. ~120–200k tris total.

## Machinery (`machinery.glb`), each a top-level node
`hydraulic_press` (huge forging press ~12 m tall with a separate moving node `hydraulic_press_ram`),
`crucible` (giant ladle/crucible ~6 m diameter with trunnions and pour lip, hanging from `crucible_yoke`),
`gantry_crane` (40 m bridge beam + `gantry_trolley` + `gantry_hook_block` with hook; cables as geometry),
`vent_fan` (4 m ventilation fan in housing, separate `vent_fan_blades` node rotating about its axis),
`reactor_pillar` (cylindrical power conduit column ~4 m dia with glowing M_EmissiveCyan/Amber slits),
`power_relay` (the objective: wall-sized relay cabinet with a big lever `power_relay_lever` (pitch) and status lights
M_EmissiveRed/M_EmissiveAmber nodes `power_relay_lamp_*`), `chain_hanging_6m` (real links), `hook_hanging`,
`steam_pipe_manifold` (valves cluster, vent nozzles with empties `steam_emitter_*`), `conveyor_4m`,
`ore_cart`, `tram_car` (a 12 m industrial transit car for the end platform, doors as `tram_door_l/r`).

## Props (`props.glb`), each a top-level node, scale-correct, detailed
`crate_small`, `crate_large` (ribbed steel shipping crates), `barrel`, `barrel_dented`, `gas_cylinder`,
`gas_cylinder_rack`, `console_terminal` (standing console with M_ScreenDisplay screen, keyboard, cables),
`console_wall`, `locker`, `locker_open`, `toolbox`, `workbench`, `stretcher`, `body_bag` (sealed, with a vague shape),
`debris_panel` (fallen bent wall panel), `debris_pile` (twisted pipes/plates), `cable_coil`, `fire_extinguisher`,
`medkit_wall` (wall-mounted health station with M_EmissiveCyan cross/indicator — pickup in game), `ammo_case`
(small rivet ammo box with M_GunGlow stripe — pickup in game), `pallet`, `hazard_barrier`, `oxygen_tank`.
Each prop also gets a `<name>__col` simple collision child (box-ish convex hull, M_Plastic).

## Detail bar
AAA industrial density: bevels, bolts, welds, labels geometry, dents. Mask vertex colors baked. UV0 1 m = 1 unit.
Large machinery should look monumental under strong top lights and volumetric haze: deep recesses, layered silhouettes.

## Verify
Cycles previews and in-engine viewer shots (`light=studio`, `floor=0`, larger camera distances for big machines, fov=40).
For the arm, render a few poses by rotating joints in Blender to check pivots and piston attachment.
