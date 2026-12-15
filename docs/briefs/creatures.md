# Brief: Creatures — Husk (bipedal stalker) and Crawler (rib-legged torso)

Read docs/briefs/COMMON.md and docs/DESIGN.md (§1 creature designs, §3 conventions, §6 animations) first.
These are ORIGINAL designs — do not imitate any existing game's monsters.

## Your files
- tools/blender/build_husk.py, tools/blender/build_crawler.py (+ tools/blender/creature_*.py helpers you create)
- public/assets/models/husk.glb, husk.anim.json, crawler.glb, crawler.anim.json
- previews/creatures/**, docs/assets/creatures.md

## Husk (~2.1 m tall upright, hunched stance ~1.8 m) — the main enemy
A dead crew member remade by the Graft infection. Emaciated, elongated grey-blue necrotic body (M_SkinDead: tight skin
over visible anatomy — clavicles, ribs, tendons, wasted muscle), the spine split open along the back into a ridge of
bony protrusions (M_Bone) with glistening red-black tissue in the gap (M_Flesh, M_Gore). The head is split vertically
like an opening seed pod: two halves of the skull/face peel apart revealing concentric rows of needle teeth (M_Teeth)
and wet tissue (jaw halves can open — bones `jaw_l`, `jaw_r`). Elongated arms with an extra joint (forearm splits:
`lowerarm` + `lowerarm_ext`) ending in three fused hooked talons (M_Bone). Legs slightly digitigrade (lengthened
foot). Torn crew-suit fabric fused into the flesh (M_ClothTorn), a few embedded metal fragments/rivets (M_BareSteel),
exposed sinew at joints. Must read as horrifying, wet, anatomically grounded flesh — NOT a smooth blob/toy.
- Modeling approach suggestion: numpy SDF sculpting with anatomical primitives (bones as capsules, muscles as
  ellipsoids, smooth-min with small k), carve tears/splits with smooth subtraction, add high-frequency displacement
  (wrinkles, veins, striations, pores) → marching cubes at fine resolution → decimate to budget (≈40–60k tris) and
  bake a normal map? (Normal maps are NOT used by the engine for creatures yet — prefer real geometric detail and the
  Mask vertex colors.) Separate meshes for different materials are fine (skin shell, exposed flesh, bone spikes, teeth,
  talons, cloth).
- Dismemberment-ready: split the body into named skinned meshes: `husk_body`, `husk_head`, `husk_arm_l`, `husk_arm_r`
  (cut at mid upper-arm), `husk_leg_l`, `husk_leg_r` (cut at mid thigh), plus hidden-by-default gore caps
  `husk_stump_arm_l/_r`, `husk_stump_leg_l/_r`, `husk_stump_neck` (M_Gore/M_Flesh/M_Bone cross-section: bone ring,
  muscle, skin) that cover the cut from the body side. Engine hides a limb mesh + shows its stump when severed.
- Rig: core UE-style names from DESIGN.md where meaningful + extras (`lowerarm_ext_l/r`, `talon_*`, `jaw_l/r`,
  `spine_spike_*` optional, `tail`/`tendril_*` optional). Smooth weights, no collapsing; bone parts rigid.
- Animations (in-place, 30 fps; names exactly): `idle` (twitchy breathing, head tics), `walk` (~1.1 m/s lurching
  asymmetric shamble), `run` (~4.6 m/s fast predatory charge, low and forward), `attack_swipe` (~1.1 s, two-arm
  talon swipe), `attack_lunge` (~1.4 s, lunge+bite with head opening), `hit_react` (~0.5 s), `death` (~2 s
  collapse), `emerge` (~2.5 s crawl out of a wall vent at ~1 m height: start inside a 0.8×0.6 m opening, pull itself
  out, drop to floor, rise), `scream` (~1.8 s, head splits wide open). Unnatural but physically weighted: heavy
  plants, jerky accelerations, overlapping action on arms/head. Loops seamless.
- husk.anim.json like the engineer's: duration, loop, speed, optional footContacts, plus `hitFrames` for attacks
  ([t] when talons/jaws should deal damage).

## Crawler (~1.4 m long, ~0.7 m tall) — fast swarm enemy
A human torso inverted: ribcage split along the sternum and spread outward into six long spindly rib-legs (M_Bone with
M_Flesh tendons, each with 2–3 segments and a hooked tip), the head embedded in the abdomen facing forward with an
unhinged jaw (bone `jaw`), shredded skin (M_SkinDead) and exposed organs/viscera (M_Flesh/M_Gore), dangling sinew.
≈20–35k tris. Rig: `root`, `pelvis`/`spine_*` body chain, `head`, `jaw`, legs `leg_{fl,ml,bl,fr,mr,br}_{1,2,3}`
(+ `_tip`). Animations: `idle` (breathing, leg twitches), `crawl` (~3.2 m/s skittering gait, alternating tripod),
`attack_leap` (~1.0 s: crouch, leap 3 m — keep in-place but provide root-relative height arc in the body bones),
`hit_react`, `death` (legs curl up). The engine will also apply procedural IK on the leg tips (so name leg tips
consistently and keep the rest pose with tips on the floor plane).

## Verify
Cycles previews (front/side/3-4/close-up of head and back split) and in-engine viewer shots with
`light=flashlight` and `light=studio` (wet flesh highlights matter), animation poses at several t values.
Iterate until it is genuinely disturbing and anatomically convincing.
