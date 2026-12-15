# Machinery & props — asset notes (machinery agent)

All assets here are generated and deterministic (Blender 5.3 Python, no downloaded content). Re-run a generator
to rebuild its GLB in place:

| GLB | Generator | Full baked build |
|---|---|---|
| `public/assets/models/mech_arm.glb` | `python3 tools/blender/build_mach_arm.py` | ~30 s |
| `public/assets/models/machinery.glb` | `python3 tools/blender/build_mach_machinery.py` | ~90 s |
| `public/assets/models/props.glb` | `python3 tools/blender/build_mach_props.py` | ~12 s |
| `public/assets/models/pit_dressing.glb` | `python3 tools/blender/build_mach_pit.py` | ~30 s |

**Publishing rules**
* A full build with the default bake is the only thing that writes `public/assets/models/`.
* Exports are atomic: the build writes `_tmp_<name>.glb`, then `os.replace` swaps it in.
* Partial or quick builds (`--only a,b`, `--no-bake`) go to `previews/machinery/_iter/<name>.glb`. The public
  GLB therefore always contains every finished piece.

**Helper modules**
* `tools/blender/mach_lib.py`: mesh toolkit, Node registry, Mask bake and collision helpers.
* `tools/blender/mach_parts.py`: hydraulic cylinders, hoses, pipes, ladders, railings, labels and rocks.
* `tools/blender/mach_preview.py`: QA renders of the *exported* GLB. It poses joints with three.js Euler
  semantics, applies `move`/`scale` offsets and aims the pistons the same way the engine does.
* `tools/blender/mach_pit_layout.py`: suggested pit-dressing placements, a keep-out check (`--check`) and the
  catwalk-height renders of the dressed pit.

## Conventions (all four files)

* **Axes and units:** metres; three.js axes, **+Y up, front = +Z** (Blender −Y). Every top-level node sits at
  the origin. Each piece's origin rule (floor / wall / hang) is given below and stored in `userData.origin`.
* **Vertex data:** every mesh has UV0 (1 UV = 1 m, box projection) and `COLOR_0` = Mask:
  * R = AO, baked **per moving node in isolation**, so moving parts carry no pose-dependent dark patches. Floor
    and wall pieces also get a floor or wall occluder plane.
  * G = edge wear, from curvature. On painted faces it is scaled down where the part is thin (a ray along −normal
    hits the far side within 3.5–11 cm), so handrails, cage hoops, stencil glyphs and paint bands keep their
    paint with patchy wear instead of reading as bare metal end to end.
  * B = cavity.
  * A = a random value per part.
* **Materials:** only the exact DESIGN.md names. Emissive parts are separate primitives, so the engine can dim
  or pulse them.
* **Extras:** glTF `extras` become `userData`.
  * Joints: `joint` (e.g. `rotation.x`, `position.y`), `min_deg/max_deg` or `min_m/max_m`, `note`.
  * Pistons: `piston/role/aim_at/aim_axis/pin_axis`.
  * Props: `prop/origin/pickup`.
* **Colliders:** `<piece>__col` or `<piece>__col_<k>` mesh children.
  * They are closed convex boxes or 8-sided prisms of 12–32 triangles, in `M_Plastic`, with
    `userData.collision = 1`. Kit.js hides every `/__col/` mesh and turns it into physics.
  * A collider parented to a moving node moves with it, so treat it as kinematic: `arm_*__col`,
    `hydraulic_press_ram__col`, `crucible_yoke__col_*`, `crucible_ladle__col`, `gantry_trolley__col`,
    `gantry_hook_block__col_*`.
  * They are excluded from the Mask bake and from every triangle count in this file.

---------------------------------------------------------------------------------------------------------

## mech_arm.glb — Smelting Bay hydraulic manipulator (hero)

The file has two root nodes:
* **`arm_base`**: the machine (game piece `mech_arm`).
* **`arm_rail`**: a static 12 m rail section along X, with rails at z = ±2.15 and the rail top at y = 0. Tile it
  every 12 m along X. When both roots share a transform, the carriage's wheels sit on the rail; the carriage
  travels along **three X**.

**Mounting:** a floor or ledge rail carriage, **base up = local +Y**. Do not ceiling-mount it. The deck house,
railing, ladder and beacons are built upright. In the level the arms ride `arm_rail` on wall ledges.

### Hierarchy (local positions in parent space, metres, three.js axes)

```
arm_base                     (0,0,0)      carriage: 4 bogies x 2 wheels, girders, slew ring (static teeth)
└ arm_turret                 (0,2.4,0)    YAW   rotation.y  [-180,180]  (slew bearing centre, top of ring)
  ├ piston_1_cyl / piston_2_cyl  (∓1.65, 0.8, 3.2)    shoulder cylinders (base end, on the prow)
  └ arm_shoulder             (0,3.9,0.9)  PITCH rotation.x  [-30, 55]   + = upper arm tilts forward/down
    └ arm_upper              (0,0,0)      rigid upper-arm beam (7.6 m)
      ├ piston_1_rod / piston_2_rod  (∓1.65, 3.0, 1.0)    shoulder rods (outriggers on the arm)
      ├ piston_3_cyl / piston_4_cyl  (∓0.42, 2.4, -2.53)  elbow cylinders (behind the arm)
      └ arm_elbow            (0,7.6,0)    PITCH rotation.x  [-30, 75]   + = forearm swings down
        └ arm_fore           (0,0,0)      rigid forearm truss (6.6 m)
          ├ piston_3_rod / piston_4_rod  (∓0.42, -0.174, -1.992)  on the forearm tail tongue
          └ arm_wrist        (0,0,6.6)    PITCH rotation.x [-100,100] (+ = claw down)
                                          ROLL  rotation.z [-180,180] about the claw axis (+Z)
            └ arm_claw       (0,0,1.2)    rigid claw palm (finger hinges on r = 1.1 m, 120° apart)
              ├ arm_finger_a_mount (0,0,0) rot.z =    0°   static helper (orients finger a)
              │ ├ piston_5_cyl     (0,1.6,0.25)
              │ └ arm_finger_a     (0,1.1,0.85)  PITCH rotation.x [-30, 19]  + = close (tip toward axis)
              │   └ piston_5_rod   (0,0.38,0.9)
              ├ arm_finger_b_mount (0,0,0) rot.z = -120°  (same children: piston_6_cyl, arm_finger_b ▸ piston_6_rod)
              └ arm_finger_c_mount (0,0,0) rot.z = +120°  (same children: piston_7_cyl, arm_finger_c ▸ piston_7_rod)
```

**Joints**
* Every joint node's origin is its pivot, and it rotates about **one local axis**: pitch = `rotation.x`,
  yaw = `rotation.y`, wrist roll = `rotation.z`.
* Keep the default `rotation.order = 'XYZ'` (matrix Rx·Ry·Rz). On `arm_wrist` the roll then turns the claw
  about its own, already pitched, axis.
* Ranges are in `userData.min_deg/max_deg` (roll: `roll_min_deg/roll_max_deg`).

**Zero pose** (all rotations 0): the upper arm is vertical, the forearm points horizontally forward (+Z), the
claw lies straight along the forearm and the fingers are half open.

| measure at zero pose | value |
|---|---|
| slew ring top | 2.4 m high |
| shoulder pivot | 6.3 m high |
| elbow pivot | 13.9 m high |
| forearm tip (wrist pivot) | 7.5 m in front of the slew axis |
| claw palm face | ~8.9 m out |
| max reach from the shoulder pivot (claw tip) | ≈ 18 m |

### Hydraulic pistons — pairing, axes, driving

| pair | cylinder node (parent) | rod node (parent) | driven by | pin distance m | barrel / rod length m |
|---|---|---|---|---|---|
| 1, 2 | `piston_1_cyl`,`piston_2_cyl` (arm_turret) | `piston_1_rod`,`piston_2_rod` (arm_upper) | arm_shoulder | 4.07 – 6.86 | 3.72 / 3.62 |
| 3, 4 | `piston_3_cyl`,`piston_4_cyl` (arm_upper) | `piston_3_rod`,`piston_4_rod` (arm_fore) | arm_elbow | 4.15 – 7.32 | 3.84 / 3.76 |
| 5, 6, 7 | `piston_5..7_cyl` (arm_finger_x_mount) | `piston_5..7_rod` (arm_finger_x) | arm_finger_x | 1.22 – 1.63 | 1.06 / 1.03 |

* `piston_N_cyl` pairs with `piston_N_rod` (same N).
* In **both** nodes the origin is the pin centre and the **pin axis is local +X**. The body (cylinder barrel or
  chrome rod) extends along **local +Z** toward the partner pin.
* The pins of a pair share the same x in their parent spaces, so every piston moves in its parent's YZ plane.
* Barrel and rod lengths overlap at the maximum pin distance, so the rod never leaves the barrel within the
  joint ranges. This was verified in previews at the range extremes.

Drive the pistons once per frame, after the joint rotations are set. One pass is exact, because the pin origins
do not move when the piston nodes rotate. Machines.js implements this:

```js
const Z = new THREE.Vector3(0, 0, 1), tmp = new THREE.Vector3();
const pistons = [];   // once, after load
root.traverse((o) => { if (o.userData.aim_at) pistons.push([o, root.getObjectByName(o.userData.aim_at)]); });

function aimPistons() {
  root.updateMatrixWorld(true);                       // joints already posed
  for (const [node, partner] of pistons) {
    partner.getWorldPosition(tmp);
    node.parent.worldToLocal(tmp);                    // target in the node's PARENT space
    tmp.sub(node.position).normalize();
    node.quaternion.setFromUnitVectors(Z, tmp);       // minimal rotation = about parent X: pin stays aligned
  }
}
```

Do not use `Object3D.lookAt` with the world up vector. It rolls the node about its own axis and turns the pin
sideways: always for the finger pistons (their parents are rolled by ±120° and by the wrist roll), and for the
near-vertical shoulder cylinders.

### Colliders (kinematic, parented to the segments)

Each collider is one box: `arm_rail__col`, `arm_base__col`, `arm_turret__col`, `arm_upper__col` (includes the
shoulder housing), `arm_fore__col` (includes the elbow) and `arm_claw__col` (palm plus fingers).

### Budget / draw calls

| node | tris | prims (materials) |
|---|---|---|
| arm_base | 41.5k | 8 |
| arm_turret | 48.0k | 9 |
| arm_shoulder + arm_upper | 4.9k + 21.2k | 3 + 6 |
| arm_elbow + arm_fore | 2.5k + 24.6k | 2 + 6 |
| arm_wrist / arm_claw | 4.4k / 11.4k | 4 / 6 |
| arm_finger_a/b/c | 6.1k each | 4 each |
| piston 1–4 cyl / rod | 4.7k / 1.2k each | 3 / 3 each |
| piston 5–7 cyl / rod | 0.8k / 0.2k each | 3 / 3 each |
| **arm_base subtree** | **203.7k** | **98** |
| arm_rail (per 12 m tile) | 5.8k | 2 |

**Emissive parts.** Add point or spot lights in the engine if wanted.
* `M_EmissiveWhite`: work lamps facing +Z, with lenses at arm_upper (0, 6.2, 0.97) and arm_fore (0.38, 0.64, 5.86).
* `M_EmissiveRed`: the claw eye and a deck beacon.
* `M_EmissiveAmber`: a deck beacon.

---------------------------------------------------------------------------------------------------------

## machinery.glb

**Common rules**
* Top-level nodes sit at the origin.
* Each node's `userData.origin` says where its origin is:
  * `floor`: floor contact.
  * `wall`: floor level on the wall plane.
  * `wallonly`: on the wall plane at the fan axis.
  * `hang`: the ceiling or hook attachment point.
* Moving parts are children whose origin is their pivot.
* Triangle counts exclude colliders.

| node | size x·y·z m (three) | tris | prims | colliders |
|---|---|---|---|---|
| power_relay | 3.3 · 2.9 · 0.95 cabinet (4.0 · 3.4 · 1.6 incl. conduits, lever) | 19.1k | 21 | 1 |
| crucible | 8.3 · 10.3 · 6.9 | 35.4k | 11 | 5 |
| vent_fan | 5.1 · 4.8 · 1.3 | 26.3k | 9 | 8 |
| chain_hanging_6m | 0.34 · 5.9 · 0.34 (51 links) | 8.5k | 3 | — |
| hook_hanging | 0.53 · 3.7 · 0.47 | 4.3k | 3 | — |
| steam_pipe_manifold | 4.5 · 3.5 · 1.5 | 31.4k | 8 | 2 |
| tram_car | 13.8 · 5.1 · 3.2 | 44.7k | 25 | 12 |
| hydraulic_press | 12.6 · 14.4 · 5.7 | 80.0k | 17 | 14 |
| gantry_crane | 40.0 · 10.6 · 12.1 | 72.8k | 24 | 11 |
| reactor_pillar | 9.6 · 40.0 · 9.6 | 99.2k | 8 | 46 |
| conveyor_4m | 4.0 · 1.6 · 1.6 | 6.5k | 8 | 1 |
| ore_cart | 3.4 · 2.2 · 1.6 | 12.0k | 7 | 1 |

The 12 roots total 440k tris in 144 primitives, with 101 colliders.

### power_relay (objective) — origin `wall`
A wall-sized relay cabinet, 3.3 (w) × 2.9 (h) × 0.95 (d) m, on a hazard plinth.
* **Origin:** floor level at the centre of the BACK face. Push it against a wall; the front is +Z.
* **Three bays:**
  * breaker panel: vents and a "440" plate;
  * main switch bay: gauges, an "R3" plate and the switch with an ON/OFF quadrant;
  * relay bank behind glass, plus a louvre.
* **Roof:** conduits and insulators run back into the wall; an amber beacon sits on the roof corner.

Driven nodes:
* `power_relay_lever` at (0, 1.15, 1.22): `rotation.x` **0 = OFF (handle up) → 120 = ON (pulled down toward
  the player)**. The rubber grip is 0.7 m from the pivot, a good interaction point.
* `power_relay_lamp_0..5` at x = −1.25 … 1.25 (step 0.5), y = 2.53, z = 0.985: emissive lenses. Lamps 0, 1, 4 and 5
  are `M_EmissiveRed`; lamps 2 and 3 are `M_EmissiveAmber` (see `userData.color`).

**Collider:** the cabinet body only (z 0 … 0.94). The lever and the standing space in front are clear.

### crucible — origin `hang`
A giant 6 m pouring ladle in a lifting yoke.
* **Origin:** the hook pin at the top of the yoke. Hang it from the gantry hook or from a ceiling point;
  everything hangs below, along −Y.
* `crucible_yoke` (origin = hook pin, `rotation.x/z` sway ±8°)
  * `crucible_ladle` (origin = trunnion axis 5.6 m below the pin; `rotation.x` −10 … 95, where + pours over
    the lip toward +Z)
    * `crucible_melt`: the glowing molten surface. Hide it for an empty ladle. It is a flat disc that tilts
      with the ladle, so hide it or shrink it once the tilt passes ~30° (molten metal stays level).
* **Colliders:** `crucible_yoke__col_0..3` (eye block, beam, two arms) and `crucible_ladle__col` (an 8-sided
  frustum around the bowl).

### vent_fan — origin `wallonly`
A 4 m axial ventilation fan in a square housing.
* **Origin:** the fan axis on the wall plane (the back face). The housing protrudes 1.25 m along +Z.
* `vent_fan_blades` at (0, 0, 0.95) spins about local Z (`rotation.z`, `userData.spin`).
* **Colliders:** `vent_fan__col_0..7`, the housing ring only (four sides plus four corner blocks). The r 2.1 m
  opening is left open.

### chain_hanging_6m / hook_hanging — origin `hang`
Hang both from the ceiling; they hang along −Y. Neither has a collider.
* `chain_hanging_6m`: 51 real interlocked links.
* `hook_hanging` (3.7 m in total): anchor, shackle, 1.9 m wire rope, socket, hazard-striped overhaul ball,
  swivel and forged hook.

Machines.js sways both.

### steam_pipe_manifold — origin `wall`
A steam distribution manifold against a wall:
* a lagged header on stands;
* an inlet with a big gate valve;
* three valved risers into the wall;
* two safety valves with vent stacks;
* a drain and gauges.

**Emitters.** The empties `steam_emitter_0..3` have their origin at the nozzle mouth and emit along local
+Z:
* 0 and 1: vent stacks (up);
* 2: drain (down);
* 3: a leaking flange (forward).

**Colliders:** two boxes around the pipe bundle (below and above y = 1.45).

### tram_car — origin `floor`
A 12 m industrial transit car.
* **Origin:** rail-top centre. The floor inside the car is at 1.3 m, the length runs along X, and the
  platform side is +Z.
* `tram_door_l` / `tram_door_r` at (∓0.465, 2.33, 1.535) form a double sliding door. Their origin is the leaf
  centre when closed. Open them by `position.x += userData.open_offset_m` (−0.9 / +0.9).
* **Colliders** (`tram_car__col_0..11`):
  * the underframe and floor;
  * the platform-side wall split around the doorway (x ±0.95), plus a lintel;
  * the far wall, the roof, both cab ends and four benches.
  * The doorway is open, and the doors have no colliders.

### hydraulic_press — origin `floor`
A four-column open-die forging press.
* **Size:** frame 7.6 × 4.0 m, 13.1 m to the column caps, with the valve block at 14.3 m. A power pack (tank,
  two motor-pumps, accumulators, cabinet) sits on +X. Overall about 12.6 × 5.7 m.
* **Front:** the operator side is +Z.
* `hydraulic_press_ram` at (0, 5.6, 0): origin = upper die face centre; **rest = OPEN**.
  * The engine moves `position.y` 0 → −2.4 to close the press; the die faces meet at y = 3.2.
  * The main plunger, the two pull-back rods and the four column sleeves belong to the ram. They stay engaged
    in their static cylinders over the whole stroke.
* **Colliders:**
  * `hydraulic_press__col_0..12`: foundation, base, bolster, lower die, crown, cylinder head, power pack,
    4 column prisms and 2 pull-back cylinder prisms.
  * `hydraulic_press_ram__col`: the ram (kinematic).

### gantry_crane — origin `hang`
A 40 m double-girder overhead travelling crane.
* **Origin:** the top of the runway rails at mid-span.
* **Bridge:** spans **three X** between runway rails at x = ±19 m. Runway stubs run 12 m along three Z, and the
  wall knee brackets reach x = ±20 m. Place it so the bridge spans the hall across X.
* **Heights:** the trolley top is 4.6 m above the origin, and the operator cab hangs 2.1 m below it.

Driven nodes:
* `gantry_trolley` at (0, 2.6, 0): `position.x` ±17 m (`userData.min_m/max_m`). Its origin is the rope exit.
  * `gantry_cables`: 4 rope falls, exactly 1 m long down −Y. Set `scale.y = −gantry_hook_block.position.y`.
  * `gantry_hook_block` at (0, −5, 0): its origin is the rope entry at the top of the block. Usable
    `position.y` is −12 … −1.

**Colliders:**
* `gantry_crane__col_0..7`: girders, end trucks, runway stubs, walkway and cab.
* `gantry_trolley__col`.
* `gantry_hook_block__col_0/1`: block and hook.

### reactor_pillar — origin `floor`
A power-conduit column with a 4.3 m armoured core, **40 m tall**. Place it on the pit floor so it reaches the
hall ceiling.
* **Base:** an octagonal plinth with hazard bands, a base drum with 8 buttress fins and an "R4" front hatch.
* **Armour:** 8 sections of 8 armour panels with dark bands and bolted inspection hatches.
* **Slits:** 64 glowing slits, `M_EmissiveCyan`, except in sections 3 and 7, which are `M_EmissiveAmber`. All
  emissives are on the root, so the engine can dim and pulse them with power.
* **Risers:** 4 riser conduits with clamps.
* **Platforms:** maintenance ring platforms at **12.0 m and 24.6 m**, with grating, brackets, railings and
  "R4" signs.
* **Access:** a caged access ladder from the floor to both rings, outside the rings at the front right
  (−22.5°), with walk-through grab rails at the top ring.
* **Top:** a top collar, 8 spider brackets and a ceiling ring at y = 40.
* **Colliders** (`reactor_pillar__col_*`):
  * plinth, drum and column prisms;
  * riser prisms;
  * 8 deck sectors and guard-rail segments per ring, with a gap left at the ladder;
  * the ladder cage.

### conveyor_4m — origin `floor`
A troughed belt conveyor section.
* **Tiling:** 4.0 m long along X, and it tiles end-to-end. The frame and belt end exactly at x = ±2, and the
  legs are at ±1 m, so the leg pitch is 2 m when tiled.
* **Belt:** a 1.0 m troughed belt (carrying surface 1.23 m high) with ore on it, and a return belt.
* **Pull-cord:** an e-stop pull-cord with a switch box on the +Z side, and a "C4" plate.
* **Collider:** one box.

### ore_cart — origin `floor`
A side-tipping ore skip on a 4-wheel chassis.
* **Origin:** rail-top height at the cart centre.
* **Size:** 3.4 m over the couplers, with the tub running along X.
* **Track:** 900 mm gauge; the wheel treads are at z = ±0.45 and the flanges sit inside the rails.
* **Load:** a heap of faceted ore lumps.
* **Collider:** one box.

---------------------------------------------------------------------------------------------------------

## props.glb

**Common rules**
* Each prop is a top-level node at the origin, and its front is +Z.
* **Floor props:** the origin is the floor-contact centre.
* **Wall props:** the origin is the wall surface at floor level, and the unit is pre-mounted at its usual height.
* **Colliders:** each prop has a child `<name>__col` (a box, or an 8-sided prism for drums and cylinders),
  hidden by the engine.
* **Pickups** carry `userData.pickup`.

| prop | size x·y·z m (three) | tris | notes |
|---|---|---|---|
| crate_small | 1.35 · 0.80 · 0.85 | 6.2k | ribbed steel crate, hinged lid, latches, end handles, "C12" |
| crate_large | 2.46 · 1.30 · 1.29 | 10.8k | red-oxide shipping crate, forklift pockets, lockable doors on +X, "A07" |
| barrel | 0.61 · 0.88 · 0.61 | 4.3k | 200 l drum, red, hoops, bungs, hazard band |
| barrel_dented | 0.61 · 0.88 · 0.61 | 6.2k | rusty, dented, crushed rim |
| gas_cylinder | 0.24 · 1.57 · 0.24 | 1.2k | 230 mm industrial cylinder, hazard shoulder band, valve guard |
| gas_cylinder_rack | 1.37 · 2.04 · 0.57 | 12.6k | steel rack, four chained cylinders, sloped rain roof |
| console_terminal | 0.87 · 1.62 · 1.62 | 6.8k | standing console, hooded `M_ScreenDisplay` screen, keyboard desk, lamps, cables trailing back 1.2 m (−Z) |
| console_wall | 1.17 · 1.88 · 0.26 | 3.1k | wall panel (centre 1.45 m): screen, buttons, lamps, key switch, conduits up into a "C7" junction box |
| locker | 0.51 · 2.02 · 0.59 | 1.4k | closed steel personnel locker, number 12 |
| locker_open | 0.69 · 2.02 · 0.97 | 2.6k | door swung 105° open toward +Z; helmet, boots and a bag inside |
| toolbox | 0.59 · 0.39 · 0.27 | 0.9k | red cantilever toolbox, carry handle, latches |
| workbench | 2.01 · 1.77 · 0.97 | 4.7k | steel bench, drawer unit, lower shelf, pegboard with tools, vise |
| stretcher | 2.12 · 1.04 · 0.65 | 2.0k | wheeled gurney, mattress, side rails, push handles, strap |
| body_bag | 2.08 · 0.28 · 0.77 | 7.9k | sealed bag with a body's vague shape (head toward −X), J-zipper, six handles, toe tag |
| debris_panel | 2.00 · 0.74 · 1.32 | 7.1k | fallen wall panel, folded and torn, ribs up, bolts |
| debris_pile | 2.69 · 1.03 · 2.03 | 8.3k | crumpled plates, kinked open pipes, torn I-beam, cable, bolts |
| cable_coil | 1.78 · 0.21 · 0.92 | 7.0k | ~6 turns of heavy power cable, trailing end and plug |
| fire_extinguisher | 0.23 · 0.68 · 0.20 | 1.4k | 6 kg, red, valve head, lever, gauge, hose and horn |
| pallet | 1.20 · 0.15 · 1.00 | 3.1k | pressed-steel pallet |
| hazard_barrier | 1.60 · 1.13 · 0.60 | 0.6k | A-frame feet, two striped boards, amber lamp |
| oxygen_tank | 0.62 · 1.57 · 0.58 | 3.9k | 0.45 m vessel on a two-wheel hand truck, regulator, gauges, coiled hose, cyan status lamp |
| medkit_wall | 0.65 · 0.99 · 0.30 | 3.3k | **pickup: health**; unit centre at y = 1.35, `M_EmissiveCyan` cross, 3 glowing vials behind glass |
| ammo_case | 0.37 · 0.21 · 0.23 | 1.0k | **pickup: ammo**; pressed-steel box, latches, folding handle, `M_GunGlow` charge stripe |
| medkit | 0.38 · 0.15 · 0.26 | 5.3k | **pickup: health**; hand-carry trauma case (`kit.instantiate('medkit')`, random yaw): signal-orange `M_ArmorAccent` shell, `M_Rubber` corner bumpers and gasket, fold-down handle, two latches, inset window over two `M_EmissiveAmber` med-gel cartridges, faint `M_ScreenDisplay` status LED. Bounds x ±0.191, y 0–0.150, z −0.131…0.133 |

The 24 props total 112k tris in 128 primitives.

---------------------------------------------------------------------------------------------------------

## pit_dressing.glb — Smelting Bay pit-floor dressing

Generator: `python3 tools/blender/build_mach_pit.py` (full baked build ~2 min). Suggested placements, a keep-out check
and the catwalk-height layout renders are in `tools/blender/mach_pit_layout.py`; `--check` runs the check alone.
`--only a,b --out <scratch.glb>` writes a partial build to a scratch path.

**Rules**
* Every piece is a top-level node at the origin, with `userData.dressing = 1` and `userData.origin` set to
  `floor` or `wall`.
* **Floor pieces:** the origin is the floor-contact centre (three y = 0) and the front is +Z.
* **pit_ladder_24m** has `origin = wall`. Its origin is the wall face at floor level, it bolts to the wall at
  local z = 0, and it stands in front of the wall toward +Z.
* **Colliders:** static trimesh-friendly convex children, named `<piece>__col` or `<piece>__col_<k>`. Nothing moves.
* Conventions are those of machinery.glb: Mask COLOR_0, UV0 at 1 m, and DESIGN.md material names, with one
  deliberate exception: the slag-channel melt uses the engine's `M_Molten` (Materials.js: world-space crust drifting
  over the glow, made for these runners), exactly as Graybox `pit_slag_channel_10m` did. Other emissives:
  M_EmissiveAmber (cracks and hot cores) and the ladder lamps in M_EmissiveWhite.

| piece | size x·y·z m (three) | tris | prims | colliders | notes |
|---|---|---|---|---|---|
| cable_drape_pit_8m | 11.61 · 2.78 · 0.73 | 9.0k | 5 | 2 | trestles at x = ±4 |
| cooling_ladle | 3.99 · 3.12 · 3.42 | 20.9k | 6 | 3 | ladle on trunnion stand, spout +Z |
| debris_scatter_4m | 4.23 · 0.61 · 3.85 | 11.9k | 6 | 2 | catwalk fall-out |
| ingot_mold_row | 6.30 · 0.84 · 2.80 | 24.9k | 4 | 1 | six moulds along X, 3 with ingots (one hot) |
| pipe_run_floor_10m | 10.00 · 1.81 · 2.91 | 20.9k | 6 | 6 | tiles along X, flanges at x = ±5 |
| pit_ladder_24m | 2.05 · 25.24 · 1.54 | 20.0k | 6 | 15 | **origin wall**, stands toward +Z |
| pit_slag_channel_10m | 2.19 · 0.70 · 10.00 | 13.8k | 3 | 3 | origin at a run end, 10 m along +Z (Graybox convention) |
| pit_slag_channel_end | 1.94 · 2.13 · 0.46 | 2.3k | 4 | 2 | occupies local z −0.26…0 at floor level |
| pit_slag_channel_junction | 4.21 · 1.16 · 4.13 | 7.4k | 3 | 1 | origin at the T crossing |
| pump_skid | 3.50 · 2.32 · 2.63 | 22.4k | 12 | 5 | 3 × 2 m skid |
| slag_heap_a | 6.01 · 1.67 · 4.75 | 9.5k | 3 | 3 | three pour lobes, glassy crust, rust flanks, hot cracks |
| slag_heap_b | 3.77 · 1.34 · 3.31 | 6.5k | 3 | 3 | smaller, same build |

### Slag channels (replace Graybox `pit_slag_channel_10m`)
* **pit_slag_channel_10m:** the same name, origin and extent as the graybox piece: origin at one **end** of the run
  on the channel axis at floor level, 10 m along local +Z, open at both ends so runs chain end to end. LevelLayout's
  14 placements work unchanged.
  * Four bolted 2.5 m cast-steel trough sections: outer width 1.85 m, inner 1.35 m, walls 0.6 m with crusted
    `M_RustySteel` rim caps to ~0.7 m, cast ribs, footing flanges with anchor bolts. The run ends carry half
    flanges, so two segments complete a bolted joint.
  * Melt surface at y = 0.45 (`M_Molten`, `userData.melt_y`) and frozen `M_DarkSteel` skull beads along both walls.
    The tile carries no one-off spills, so a 70 m run of identical tiles shows no repeating feature.
  * Colliders: two wall boxes (to y 0.7) and a fill box up to the melt surface.
* **pit_slag_channel_junction:** a cast distribution box for the two T crossings, 3.0 × 3.0 m, origin at the
  crossing point. Its melt pool sits at y 0.74, so the overlapping straight-segment walls are submerged. Glowing
  cascades spill over weirs into the channels on local −Z, +Z and +X; local −X is closed, with two frozen overflows
  down its outside. One collider box.
* **pit_slag_channel_end:** a sluice gate for an open run end (end block, gate plate in guide columns, screw
  spindle, hazard handwheel on a crossbar at 2 m, frozen drool). Origin on the channel axis at the run end; at floor
  level it occupies local z −0.26…0, outside the run (the handwheel overhangs the run by 0.2 m at 2.1 m). Place it at
  a run start with the run's yaw, or at a run's far end with yaw + 180. Two colliders.

### Piece notes
* **slag_heap_a / slag_heap_b:** each heap is built from overlapping pour lobes with rounded flow fronts and
  soft flow-layer terraces.
  * **Materials:** a glassy `M_DarkSteel` crust and dark flow tongues, with oxidised `M_RustySteel` flanks and
    toe. The material boundary follows a smooth iso-line, not the grid.
  * **Hot cracks:** thin, angular `M_EmissiveAmber` cracks run on the crest only, where the material is still
    hot inside.
  * **Loose material:** heaved crust plates lie on the crest, and slag lumps have rolled off around the toe.
  * **Colliders:** one convex hull per lobe.
* **ingot_mold_row:** six big-end-down cast-iron moulds sit on two I-section bearers, numbered 1–6 on the front.
  * Moulds 2, 3 and 5 hold dark ingots with a shrinkage pipe. Mould 5 is the latest cast: its pipe still glows
    through a cracked crust.
  * The empty moulds show rusty cavities, and solidified splashes lie on the floor.
* **cooling_ladle:** a 2.4 m ladle sits on trunnion pedestals with an "L4" stencil.
  * **Body:** banded shell with ribs.
  * **Spout:** a swept U-channel pour spout with gussets points +Z, with frozen drips under the lip and a cold
    spill on the floor.
  * **Slag skull:** sits 0.3 m under the rim, cracked and glowing.
* **pipe_run_floor_10m:** three process pipes (D 0.9 / 0.64 / 0.36 m) run along X on two sleeper saddles.
  * Every pipe ends in a flange flush with x = ±5, so tiles chain end to end and two flanges make a bolted joint.
  * Fittings: a gate valve on the middle pipe, a vent branch with a valve on the small pipe, an "S6" stencil.
* **pit_ladder_24m:** four 6 m caged flights, offset left and right.
  * **Landings:** side-step rest landings at 6, 12 and 18 m, numbered 1–3, each with a railing, kick plates and
    a lamp. A head landing at 24 m (catwalk deck level) is open at its local +X end, where a safety chain
    hangs. LevelLayout uses it as dressing only (the game has no climbing) with no bridge to the catwalk, so it
    reads as a disused access.
  * **Fit:** 2.0 m wide, standing 0.72 m to the rungs and 1.5 m overall from the wall. It is sized for a
    hall-wall **joint rib** (z = 16 + 10k): its brackets clamp to the rib core at z 0.33, and the rungs clear
    the 0.48 m plinth.
  * **Avoid bays:** inside a bay the 12 m service ledge and the belt girder would clash with the flights.
* **pump_skid:** a 3 × 2 m channel skid with a chequer deck and hazard lifting lugs.
  * **Drive:** finned motor, coupling guard, end-suction volute pump.
  * **Piping:** suction elbow down through the deck with a gate valve. The discharge rises through a check
    valve, gate valve and gauge, then turns back down into the floor.
  * **Controls:** a local control station with lamps and an e-stop.
* **debris_scatter_4m:** fall-out from the catwalks above.
  * Bent and crumpled plates (painted, rusty, hazard, dark).
  * A torn I-beam with a broken grating panel propped on it.
  * A fallen handrail section, a snaking chain and a coiled chain.
  * A crushed pipe stub, slag lumps and loose bolts.
* **cable_drape_pit_8m:** two cable trestles 8 m apart (saddle tops 2.6 m) carry four heavy cables.
  * The cables sag 0.6–0.95 m and run down to tails lying on the floor, 1.7 m beyond each trestle.
  * Details: hazard tape, straps, tags, and a "C9" junction box.

### Suggested placements (three world, floor y = −24)
| piece | x | z | yaw° | note |
|---|---|---|---|---|
| slag_heap_a | -38.6 | 84.0 | 20 | west strip, north of the arm-B ledge zone, beside channel A |
| slag_heap_b | -12.2 | 57.0 | -30 | east bay, under the entry catwalk's south side (seen on entry) |
| slag_heap_b | -25.0 | 86.5 | 95 | between channels A and B, north end |
| ingot_mold_row | -39.6 | 42.6 | 90 | west strip under the crucible station, row along z |
| cooling_ladle | -14.0 | 92.0 | 180 | north-east corner, spout toward the hall |
| pipe_run_floor_10m | -8.8 | 70.5 | 90 | along the east wall, two tiles flange to flange (z 65.5..85.5) |
| pipe_run_floor_10m | -8.8 | 80.5 | 90 |  |
| pump_skid | -9.5 | 89.0 | 180 | feeds the east pipe run |
| pit_ladder_24m | -6.0 | 56.0 | -90 | east wall joint rib z = 56 (head landing opens north, toward the door catwalk) |
| debris_scatter_4m | -13.5 | 64.0 | 30 | under the entry catwalk: fall-out from above |
| debris_scatter_4m | -38.5 | 92.0 | 160 | north-west corner |
| cable_drape_pit_8m | -25.0 | 36.0 | 90 | between channel A and the column row, south of the hub spur |

Slag channels (all in LevelLayout): the 14 `pit_slag_channel_10m` tiles at the Graybox positions (x = −30 from
z 26, 7 tiles; x = −20 from z 46, 5 tiles; cross-feed from (−30, 46) heading E, 2 tiles), plus:

| piece | x | z | yaw° | note |
|---|---|---|---|---|
| pit_slag_channel_junction | -30.0 | 46.0 | 0 | A runs through N–S, cross-feed leaves E, closed W |
| pit_slag_channel_junction | -20.0 | 46.0 | -90 | cross-feed runs through W–E, B leaves N, closed S |
| pit_slag_channel_end | -30.0 | 26.0 | 0 | head of channel A |
| pit_slag_channel_end | -10.0 | 46.0 | -90 | east end of the cross-feed |

---------------------------------------------------------------------------------------------------------

## QA previews (`previews/machinery/`)

All are Cycles renders of the exported GLBs.
* **Arm** (pistons aimed with the recipe above):
  * `arm_rest.png`;
  * `arm_pose_reach.png` (shoulder 55 / elbow 75 / wrist 100 / fingers closed);
  * `arm_pose_back.png` (all joints at their negative limits);
  * `arm_pose_work.png` (turret −35, wrist roll 90).
* **Props:** `props_v2_a1/a2/a3/b/debris/bodybag.png`; `medkit_v1.png` (beside ammo_case), `medkit_v1_far.png`
  (~4 m, dim).
* **Machines:**
  * `power_relay_v1(_on).png`, `power_relay_v2_lever.png`;
  * `steam_manifold_v1.png`, `vent_fan_v1.png`, `chain_hook_v1.png`;
  * `tram_v1.png`, `tram_v2_open.png`;
  * `press_v1.png`, `press_v1_closed.png`;
  * `gantry_v1.png`, `gantry_v1_trolley.png`, `gantry_v2_hook.png`;
  * `reactor_v1/v2*.png`;
  * `conveyor_cart_v1/v2/v3.png`, `crucible_v2_front.png`.
* **Pit dressing:**
  * `pit_slag_v4.png`, `pit_slag_v4_top.png` (v1–v3 are earlier iterations);
  * `pit_ingot_v3_top.png`, `pit_ladle_v2_spout.png`, `pit_piperun_v1.png`, `pit_pump_v1.png`;
  * `pit_ladder_v3_landing.png`, `pit_ladder_v2_head.png`, `pit_debris_v2.png`, `pit_cables_v1.png`;
  * `pit_channel_v1.png` (segment, end gate, junction), `pit_channel_v1_junction.png`;
  * `pit_layout_v2_east/west/south.png`: the dressed pit from catwalk eye height
    (`python3 tools/blender/mach_pit_layout.py`).
* **In-engine** shots are named `*_engine_*.png`.

To re-render: `python3 tools/blender/mach_preview.py --glb <glb> --spec '<json shot list>'` (see the file header).
For the 18 m arm in the in-engine viewer (whose studio lights cover ~5 m), add `scale=0.25&fog=0`.
