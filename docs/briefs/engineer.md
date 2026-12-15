# Brief: Protagonist (salvage engineer in Mk.IV Foundry Hardsuit) + Rivet Driver weapon

Read docs/briefs/COMMON.md and docs/DESIGN.md (§1 art direction, §3 conventions, §6 animations) first.

## Your files
- tools/blender/build_engineer.py (+ any tools/blender/engineer_*.py helper modules you create)
- public/assets/models/engineer.glb, public/assets/models/engineer.anim.json, public/assets/models/rivet_driver.glb
- previews/engineer/**, docs/assets/engineer.md

## Character
Anatomically proportioned adult (1.86 m without helmet), heavy industrial engineering hardsuit (see DESIGN.md §1 for
the ORIGINAL design: welder-style enclosed helmet with ONE narrow horizontal visor band bisected by a vertical rib,
temple lamps, jaw filter canisters; broad layered pauldrons; segmented torso/abdomen plates; forearm bracers;
thigh/shin plates, knee/elbow cops; heavy mag-boots; compact life-support backpack with twin O2 cylinders flanking the
armored "Vitae spine" of 10 vertebra-like housings, each housing a cyan light cell).
- Build an anatomically correct base body first (pelvis, ribcage volume, shoulder girdle, limb muscle masses, correct
  joint positions/proportions). Suggested approach: SDF sculpting in numpy (smooth-min unions of anatomical ellipsoids/
  capsules per muscle group) -> marching cubes -> Blender cleanup/remesh/decimate; or skin modifier + subdivision +
  displacement. Use what gives the most convincing anatomy. The base body becomes the UNDERSUIT (M_SuitFabric, ribbed
  rubberized fabric: model actual rib/pleat geometry at elbows, knees, waist, neck seal) with clean joint topology.
- Armor: separate rigid shells built by offsetting/projecting body regions (shrinkwrap/solidify), then cut into
  segments; real plate thickness (6–15 mm), beveled edges, panel lines, recessed bolts/rivets, overlap at joints so no
  gaps open when posed, straps/buckles, hoses (backpack→helmet), cable runs. Materials: M_ArmorPlate (most plates),
  M_ArmorAccent (pauldron & helmet crest accents, small), M_ArmorMetal (rings, bolts, hinges, cylinders), M_Rubber
  (seals, hoses, boot soles), M_SuitFabric (undersuit), M_Visor (visor band), M_SpineLight (the 10 cells), M_EmissiveWhite
  (temple lamps, small).
- Vitae spine cells: M_SpineLight meshes MUST encode the cell index in Mask.A: cell k (k=0 bottom … 9 top) has
  A = (k+0.5)/10 on all its vertices (NOT random). The engine lights cells with A < health.
- Budget ≈ 90–130k triangles total. Mask vertex colors on everything (bake_mask; then overwrite A for spine cells).
- Rig: skeleton per DESIGN.md §3 (UE-style names incl. fingers, twist bones recommended, `weapon_r` socket under
  `hand_r`). Rigid armor pieces weighted 100% to a single bone. Undersuit smooth weights (automatic weights / heat or
  your own geodesic weighting) — fix collapsing at elbows/knees/shoulders/hips; check extreme poses visually.
  Max 4 influences, normalized.

## Weapon: Rivet Driver (original design; DESIGN.md §1)
Chunky industrial pneumatic rivet gun used two-handed: pistol grip + top handle/foregrip, top-mounted coil magazine of
rivets (rivets visible), compressed-air vent ring around the muzzle, red laser emitter under barrel, small amber ammo
readout (M_ScreenDisplay or M_GunGlow quad) on the back, hoses, warning labels geometry, 6–14k tris.
Materials M_GunMetal, M_GunPaint, M_GunGrip, M_GunGlow, M_Rubber.
- In engineer.glb the gun is included as object(s) named `RivetDriver*` bone-parented to `weapon_r`, with empties
  `muzzle` (at barrel tip, -Y Blender = forward), `laser_emitter`, `foregrip_ik` (where the left hand holds it),
  `eject` (hot gas vent). Also export standalone rivet_driver.glb (same model, origin at grip) for pickups.

## Animations (in-place, 30 fps, baked from your IK/FK control rig to the deform skeleton; names exactly)
`idle`, `idle_aim`, `walk` (1.45 m/s), `walk_b`, `walk_l`, `walk_r` (≈1.2 m/s), `run` (4.2 m/s), `turn_l`, `turn_r`
(90° in place), `fire` (short recoil, upper body), `reload` (~1.8 s: eject coil mag, insert new), `melee` (~0.8 s gun-butt
bash), `stomp` (~0.9 s heavy stomp with right boot), `hit_front`, `hit_back`, `death` (collapse forward), `interact`
(~1.5 s reach & press/pull at chest height ~0.6 m in front).
- The weapon is held two-handed in every clip (left hand on `foregrip_ik`), low-ready in locomotion, shouldered in
  `idle_aim`/`fire`. Heavy suit = deliberate, weighty motion: proper foot roll (heel strike → flat → toe-off), no foot
  sliding vs. the declared speed (stride length × cadence = speed), pelvis bob/sway/rotation, spine counter-rotation,
  secondary motion of pouches/hoses optional, breathing in idles, anticipation & follow-through in actions.
  Loops must be seamless. Feet flat on y=0 at contact.
- engineer.anim.json: { "<clip>": { "duration": s, "loop": bool, "speed": m/s (locomotion), "footContacts":
  [[t_down,t_up] for L], [...for R] (optional but valuable for footstep sounds/IK) } }.

## Verify
Cycles previews of front/side/back/3-4 views and close-ups of helmet/back spine; then in-engine viewer shots
(e.g. `anim=walk&t=0.3`, `anim=idle_aim`) to check materials, mask quality, deformation, scale (1.86 m), and that the
gun sits in both hands. Iterate until it reads as a believable, intricate AAA hero character, not a toy.
