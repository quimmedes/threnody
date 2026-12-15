# Engineer (Mk.IV Foundry Hardsuit) + Rivet Driver — THRENODY (owner: engineer agent)

Generator: `python3 tools/blender/build_engineer.py [--quick] [--no-anim] [--no-gun] [--out DIR]` (Blender 5.3
module, deterministic, ~2 min full quality on the shared 4 cores). Helper modules: `engineer_skeleton.py` (joint
layout), `engineer_body.py` (SDF undersuit body + gloves), `engineer_geo.py` (mesh kernel: conforming plates, lathes,
tubes, rivets, prisms, decals/stencils), `engineer_armor.py` (hardsuit plates, ribbed undersuit sleeves),
`engineer_gear.py` (helmet, life-support backpack + Vitae spine), `engineer_weapon.py` (Rivet Driver),
`engineer_anim.py` (FK/IK pose solver + baking), `engineer_clips.py` (all clips), `engineer_mask.py` (vertex Mask),
`engineer_preview.py` (Cycles previews: `python3 tools/blender/engineer_preview.py previews/engineer/x idle_aim:0.5
walk:0.3 --views 34,side`).

- Exports into `public/assets/models` are **atomic** (written as `_tmp_<name>.glb` in the same folder, then renamed;
  the json via `<name>.tmp` + rename) and the build **asserts that all 17 clips exist** before writing engineer.glb.
- `--no-anim` (mesh-only iteration) writes to a scratch folder, never to `public/`. `--out DIR` redirects outputs.
- `--anim-dev FILE.npz` builds only the armature + clips (≈0.5 s) and dumps armature-space bone matrices per frame for
  fast animation checks (no GLB written).

Outputs: `public/assets/models/engineer.glb`, `public/assets/models/engineer.anim.json`,
`public/assets/models/rivet_driver.glb`.

Triangles (current build): **engineer.glb 146.0k total** (detail-pass budget ≤ 155k) = Engineer_Suit 27.9k
(undersuit body 11k, gloves 2×2.8k, ribbed sleeves/bellows) + Engineer_Armor 105.5k (helmet 19.4k, backpack incl.
Vitae housings, hoses and straps 21.9k, everything else 64.2k: torso, arms, gauntlets, legs, boots, belt) +
Engineer_SpineCells 1.2k + Rivet Driver 11.5k (body 7.3k + magazine 4.2k). rivet_driver.glb 11.5k. 134.8k vertices,
9.9 MB. Before the detail pass: 129.9k total, Armor 89.4k, 116.1k vertices, 8.7 MB.

## Conventions
- Metres, three.js +Y up, character faces **+Z**, origin on the floor between the feet. Height 1.86 m (top of
  undersuit head), ~1.92 m with helmet.
- All animations are **in place** (root never translates; pelvis carries the bob/sway). Move the actor at `speed`
  from `engineer.anim.json`; planted soles are verified to move at exactly that speed (vertex-level check of the boot
  soles on the exported GLB: < 3 mm/s slip, < 1 mm floor penetration in every clip; turn/melee/hit steps lift the feet).

## Nodes (engineer.glb)
| node | type | notes |
|---|---|---|
| `Engineer` | armature root (skin) | 74 bones, see below |
| `Engineer_Suit` | SkinnedMesh | undersuit body, gloves, ribbed sleeves + fabric/rubber bellows (smooth-skinned) |
| `Engineer_Armor` | SkinnedMesh | all plates, helmet, backpack, belt, boots (multi-material, rigid 1-bone weights) |
| `Engineer_SpineCells` | SkinnedMesh | the 10 Vitae spine light cells, single material `M_SpineLight` |
| `RivetDriver` | Mesh, child of bone `weapon_r` | gun body |
| `RivetDriver_Mag` | Mesh, child of bone `weapon_mag` | coil magazine (animated separately in `reload`) |
| `muzzle`, `laser_emitter`, `eject` | Object3D, children of bone `weapon_r` | sockets, see below |
| `foregrip_ik` | Object3D, child of bone `weapon_r` | left-hand IK target |

### Skeleton (UE-style + helpers)
`root, pelvis, spine_01..03, fauld_0..2, neck_01, head, clavicle_l/r, upperarm_l/r, upperarm_twist_01_l/r,
pauldron_l/r, pauldron_lames_l/r, lowerarm_l/r, lowerarm_twist_01_l/r, elbow_l/r, hand_l/r,
thumb/index/middle/ring/pinky_01..03_l/r, thigh_l/r, thigh_twist_01_l/r, tasset_l/r, calf_l/r, knee_l/r, foot_l/r,
ball_l/r, weapon_r (child of hand_r), weapon_mag (child of weapon_r)` — 74 bones, all deforming, ≤ 4 influences per
vertex, normalized. Bone local axes: +Y along the bone; spine/limbs +Z anterior,
hands/fingers +Z dorsal, feet +Z up; X is the hinge axis.
- Twist bones are driven by the clips (50 % forearm swing-twist); if you add runtime IK, keep `lowerarm_twist_01` at
  half the hand's twist.
- **Corrective helper bones** (all keyed in every clip; each carries rigid armor, no extra runtime cost). Helper
  orientation = slerp(child bone as carried rigidly by the parent at its rest angle → actual child bone, k):
  | helper | parent | between | k | carries |
  |---|---|---|---|---|
  | `knee_l/r` | calf | thigh → calf | 0.5 | knee cop + boss (also the anterior knee corner of the undersuit) |
  | `elbow_l/r` | lowerarm | upperarm → lowerarm | 0.5 | elbow cop + boss (posterior elbow corner of the undersuit) |
  | `pauldron_l/r` | upperarm | clavicle → upperarm | 0.55 | pauldron cap, rivets, hazard stripes / stencil |
  | `pauldron_lames_l/r` | upperarm | clavicle → upperarm | 0.8 | the two pauldron lames + rivets |
  | `tasset_l/r` | thigh | pelvis → thigh | 0.55 | outer-thigh tasset + rivets |
  | `fauld_0/1/2` | spine_01 | pelvis → spine_03 | bend 0.75/0.5/0.25, twist 0.15/0.10/0.05 | abdomen lames (top → bottom) and the two lower-back lames |
  The faulds split the pelvis→chest rotation into swing and twist (twist about the helper's +Y) and pivot on the torso
  axis at each lame's centre, carried by spine_01. If you pose limbs/spine at runtime (IK, aim offsets), recompute
  the helpers the same way — or leave them: as children of calf/lowerarm/upperarm/thigh/spine_01 they then simply
  follow that bone (plates may then touch at large angles).

### Weapon sockets (three.js axes)
- `weapon_r`: bone at the palm grip point, **+Y along the barrel** (firing direction), +Z up on the gun.
- `muzzle`: barrel tip. Local **+Z = firing direction**, +Y = gun up. Spawn rivets / muzzle flash here.
- `laser_emitter`: under-barrel laser lens. Local +Z = beam direction (parallel to the barrel).
- `eject`: steam/vent port on the gun's right side. Local +Z = vent direction (right, slightly up).
- `foregrip_ik`: its **world matrix equals the desired `hand_l` bone world matrix** (position + rotation) when the
  left hand grips the foregrip. All clips already place the left hand there (except reload, melee, death,
  interact where the left hand leaves the gun on purpose); use it only for runtime IK corrections.
- rivet_driver.glb (standalone): origin = pistol-grip hold point, barrel along **+Z** (three.js), up +Y; same child
  empties `muzzle` (0.488 m ahead of the grip, 0.095 m up), `laser_emitter`, `eject`, `foregrip_ik` (position only)
  and the `RivetDriver_Mag` child mesh.

## Materials
Character: `M_ArmorPlate` (plates), `M_ArmorAccent` (hazard-orange pauldron stripes + back tag, helmet crest paint,
chest tag, stencils "07" / "04" / "4-07" / "O2", hazard diamonds and warning labels, lame hazard bars, gauge red
zones + needles), `M_ArmorMetal` (rings, bolts, hinges, O2 cylinders, valves, hand-wheels, gauges, manifold, guard
bars, grilles, latches, mag coils), `M_Rubber` (seals, hoses, soles, straps, belt, helmet seams, slot/grille backings,
cable leads), `M_SuitFabric` (undersuit, ribbed sleeves, bellows), `M_Visor` (visor glass and the small rear status
lamp lens: a dim warm glow), `M_SpineLight` (10 cells), `M_EmissiveWhite` (temple lamps), `M_Plastic` (pouch, gauge
dials). Gun: `M_GunMetal`, `M_GunPaint`, `M_GunGrip`, `M_GunGlow` (amber readout), `M_Rubber`, `M_EmissiveRed` (laser
lens), `M_Plastic`. No new materials were added in the detail pass.

Vertex colour `Mask` on every mesh (COLOR_0 RGBA):
- R = Cycles AO (0.1 m), remapped `0.18 + 0.82·AO^0.75` so open surfaces ≈ 1.
- G = edge wear (Engineer_Armor), per vertex and only where every face around the vertex is narrow (bevel loops,
  chamfers, rolled plate rims), so large faces are never smeared by vertex-colour interpolation: convexity of the
  sharpest convex edge × 0.85, conforming-plate rims up to 0.78, broken along the edges by low-frequency noise (×0.5–1)
  and lowered in occluded spots (×0.7–1 from AO), plus hand-placed scuffs (pauldron back corner, lower-back lame
  edges). Plate faces ≈ 0. With the engine's chip noise this gives worn stretches and nearly intact ones instead of an
  even steel outline (M_ArmorPlate, expected bare steel: rims/bevels ~18 %, faces wider than 6 mm ~0.2 %).
- B = cavity / dirt: concave creases + occlusion, plus (suit + armor only) a baked dirt term — mud and grime climbing
  the boots and shins (strong below 0.6 m), dust on up-facing surfaces, broken into patches by low-frequency noise.
- A = per-part random. **Spine cells: A = (k + 0.5)/10 for cell k = 0 (bottom) … 9 (top)** — light cell k when
  A < health (Materials.js `M_SpineLight` logic).
- UV0: 1 UV unit = 1 m box projection.

## Animations (30 fps, `engineer.anim.json` mirrors this table)
| clip | dur (s) | loop | speed (m/s) | notes |
|---|---|---|---|---|
| idle | 4.0 | yes | 0 | low-ready, breathing, weight shift |
| idle_aim | 3.0 | yes | 0 | shouldered, laser on target line |
| walk | 1.133 | yes | 1.45 | low-ready, heel-strike → flat → toe-off roll, footContacts |
| walk_b | 1.133 | yes | 1.2 | backward |
| walk_l / walk_r | 1.133 | yes | 1.2 | strafes, body yaw 32° toward motion |
| run | 0.70 | yes | 4.2 | |
| turn_l / turn_r | 1.2 | no | 0 | 90° in place, three lifted steps; `turnDeg` ±90: at clip end add it to the actor yaw |
| fire | 0.4 | no | 0 | `upperBodyOnly`: recoil on spine/arms only — play masked over idle_aim or walk |
| reload | 1.8 | no | 0 | `magDetach` 0.40 s (mag follows left hand, lowered to the left hip clear of the belt), `magAttach` 1.18 s |
| melee | 0.8 | no | 0 | two-handed drum shove: gun pulled across the chest, driven forward at chest height with a lean and a lifted lunge step (both hands stay on the gun), `hitTime` 0.37 |
| stomp | 0.9 | no | 0 | right boot, `hitTime` 0.43 |
| hit_front / hit_back | 0.6 | no | 0 | lifted catch-step + recovery step |
| death | 2.2 | no | 0 | knees buckle, collapse forward, ends prone (toes tucked) |
| interact | 1.5 | no | 0 | reach & press at chest height ~0.6 m in front, `actionTime` 0.72 |

`engineer.anim.json`: `{ clip: { duration, loop, speed, footContacts: [[[t_down, t_up], ...] /*L*/, [...] /*R*/],
direction?, turnDeg?, upperBodyOnly?, hitTime?, magDetach?, magAttach?, actionTime? } }` — every clip has `speed`
(0 when stationary); contact intervals in seconds within the loop (an interval may be split across the loop seam).

## Notes / known limitations
- The vite dev server (started before these files existed) answered `/assets/models/engineer.glb` with index.html
  during development; `/@fs/home/user/game/public/assets/models/engineer.glb` always works in viewer URLs.
- In the viewer's studio/corridor presets `M_ArmorPlate` renders as a light grey (tint 0.13 × paint albedo × 2.2); in
  the game corridors it reads as the intended dark gunmetal. Calibration lives in Materials.js (lead).
- Gloves are a single SDF mesh with rigid finger plates; extreme finger curls (fist) slightly intersect plates.
- Layering rules used for the sliding plates (so animation never shows one plate through another): stacked lames are
  stepped ≥ 12–15 mm radially (the torso hull SDF is only reliable to ~35 mm outside the body, so larger stand-offs
  use `cyl_mapper(..., extra=)`), the tucked lame's crown fades out under the lame above, and the top abdomen lame
  stops short of the chest plates (a strip of ribbed undersuit shows there and absorbs the chest's rotation).
- Remaining contact (BVH triangle-overlap test on the exported GLB, all clips): the forearm bracers graze the gun body
  at low-ready (a few mm, under the gun); the knee cop's flared top touches the thigh lame edge with bent knees; the
  death end pose (knees folded ~140°) pushes the calf plates into the tassets and the right cuisse into the belt
  case; a few mm of edge contact between the side ends of the top two abdomen lames. Nothing passes through the
  helmet, chest or belt in any gameplay clip.
- O2 hoses: smooth-skinned along the run (pack → neck → head by distance from the pack); they rise steeply off the
  valve ferrules and stay ≥ 3 cm clear of the shoulder straps at rest, so no hose contact shows in the tested run,
  hit or death frames. The helmet's lower rim / hose ports still graze the clavicle yoke at strong head turns
  (idle_aim, fire, reload, stomp, hit_back; same places and similar depth as before the detail pass).

## Changelog
### Detail pass for the over-the-shoulder view (Dec 2026)
Skeleton, bone names, node names, clips and `engineer.anim.json` are unchanged (verified bit-identical: nodes, skin
joints, inverse bind matrices, every animation sample, Vitae cell positions + Mask A). Armor stays rigid, 1 bone per
vertex. Triangles 129.9k → 146.0k.
- **O2 cylinders**: welded neck and collar ring, girth weld beads and a faint longitudinal seam, two guard bars per
  cylinder, stencilled "O2" and an oxidizer hazard diamond, a round pressure gauge on each outer flank (bezel, recessed
  dial, scale with red zone, needle) with a feed line to the valve.
- **Valves**: valve body, hand-wheel with a scalloped rim and three spokes, burst-disc nub, outlet elbow and crimp
  ferrule feeding the helmet hose, crossover port on the inner face.
- **Regulator manifold** between the cylinder tops: crossover pipes from both valves, flanged T into the top module,
  knurled regulator knob, relief valve, corner bolts; two cable glands with rubber leads.
- **Side housings**: three panels with real seams, louvred vent grille, counterbored hex fasteners, toggle latch (lever,
  wire bail, keeper), orange warning label; hex bolts on the inner faces, where the Vitae wash lights them. Top module:
  vent slots. Bottom tray: split in halves, vent slots, capped glands, D-ring anchors. Strap anchor blocks with bolts.
- **Vitae cells**: all 10 are now visible from behind; cells 2 and 9 were hidden by the old bottom tray and top module.
  Their positions and shape are unchanged.
- **Helmet rear**, kept deliberately asymmetric so that it never reads as a face:
  - the crest continues as a low rib down across a stepped occipital plate;
  - unit ID "4-07" on the right half;
  - one small, dim status lamp (an M_Visor lens) low on the right by the hose port;
  - a vertical-slot exhaust grille under the short left pane, and one vent-slot pad on the right;
  - a brow seam plus one vertical seam on the right;
  - knurled bayonet collars with lugs at both hose ports.

  An intermediate version had a symmetric lamp pair above a centred vent. It read as a face and was removed.
- **Pauldron backs and lower-back lames**: rivet rows, a back hazard tag (left) and an "04" stencil (right), hazard
  bars and hex rivets on the lames, and scuffed edges.
- **O2 hoses**: re-routed higher off the ferrules and weighted along the run. This removed the hose contacts in run
  and hit_front (against the shoulder straps, during the head bob) and at the end of death (against the collar).
- **Mask G**: the new edge-wear rule described above. Rims and bevels wear more than before; plate faces are now clean
  (expected bare steel on faces wider than 6 mm went from 8.2 % to 0.2 %).
