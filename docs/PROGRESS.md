# Lead progress log (for continuity)

## Status
- Toolchain: three r187 (three/webgpu + TSL), Rapier 0.21 compat, Vite 8 (:5173 via tools/devserver.sh), bpy 5.3.
- Headless capture: tools/shots/shoot.mjs (WebGPU via SwiftShader; `--use-angle=vulkan` essential). Shader compile
  ~2.5–3 min per page load, then 1–2 s per frame. Use `--views file.json` to capture many views from one page load:
  each view `{name, spawn:[x,y,z], yaw, camyaw, pitch, act:'aim,fire@4', js:'g => ...', skip:N, frames:N}`
  (`skip` simulates N frames without rendering — use it to fast-forward timed events).
- Render core: Renderer.js, PostFX.js (MRT, GTAO, SSR, volumetric layer pass, TRAA, bloom+dirt, ACES, grade, CA,
  vignette, grain, fade; exposure 0.8), Volumetrics.js (per-light `userData.volScale`/`volNear`, global `fogGlobal`),
  Materials.js (recipes by material name), Lights.js (fixed light pool: spotShadow/spotVol 5/spot 3/point...),
  FX.js (lit CPU particles, flipbook smoke/steam (texture library 8x8 sims, frame-blended), streak sparks/tracers,
  decals (library atlas 8x8, `kind:'puddle'` = mono water), puddles + `isWet(p)`, hot rivets, muzzle flash,
  ambient emitters: drips, steam jets, wisps, embers), Cookies.js.
- Graphics settings: src/core/Settings.js (options, presets minimum/low/medium/high/ultra, localStorage, first-run
  preset from the GPU, one step down after a crashed session or a lost device). `resolveQuality()` gives the
  quality object the renderer, PostFX, LightManager (pool sizes), MaterialLibrary (texture size cap) and FX read.
  Menu: loading screen (preset picker), title and pause (Graphics). Resolution, dynamic resolution and the frame
  limit apply live; the rest on reload. `?quality=<preset>` pins a preset; `?shot` runs use High, never adaptive.
- Shader warm-up (Game.warmup): the scene pass is compiled asynchronously against its MRT target with every zone,
  effect and creature template visible, then one frame of everything is drawn under the loading screen. Keep the
  light set fixed after that: a light added to the scene later recompiles every lit material synchronously.
- Reflection probes (render/Probes.js): one 128² cube per zone at the zone's `probe` position (LevelLayout),
  captured through the scene pass during warm-up and again 1.6 s after the power comes on; `scene.environmentNode`
  cross-fades between zones. They give the bounce light and the reflections SSR cannot (off-screen, rough metal).
  `?envint=` scales them (default 1). `LightManager.assign(pos, zones, steady)` lights a capture without flicker;
  `Level.show(zones)` limits what it sees.
- Transparent materials (sprites, streaks, decals, glass, laser) must set `mrtNode = transparentMRT` (PostFX.js):
  the aux targets (normal, velocity, metalrough) blend, and a transparent draw that writes them stamps its quad
  into AO, SSR and TRAA. Sprite atlases sample a snapped frame with the mip level taken from the sprite's own uv.
- Audio: src/audio/** (audio agent) + src/game/Sound.js (lead's single gameplay→audio bridge: alias table,
  zone reverb/ambience switching, occlusion resolver via physics rays, positional loops). Gunfire, husk and
  crawler voices, the distant scream and two beds (`amb_dread_loop`, `amb_belly_loop`) are recordings:
  tools/audio/recordings/ (sources and licences in SOURCES.md, credited on the ending screen), read by
  tools/audio/lib/recorded.py. On Windows build with `-j 1`; `--only a,b` rebuilds a subset.
- Published at https://quimmedes.github.io/threnody/ from github.com/quimmedes/threnody (public): every push to
  `main` runs .github/workflows/deploy.yml (`npm run build` with `PAGES_BASE=/<repo>/`, then GitHub Pages).
- Game: src/game/Game.js (loop + automation `?shot=1&frames=N&spawn=x,y,z&yaw=&camyaw=&pitch=&act=aim,fire@4&power=1
  &spawnenemy=type,x,y,z,yaw;...&mute=1&quality=&exposure=&fogk=&keeprunning`), GameScript.js (intro, triggers→spawns,
  relay/power (player auto-aligns to the breaker), tram ending, checkpoints/respawn, pickups), UI (src/ui/UI.js).
- World: LevelLayout.js (data), Level.js (instancing, colliders, zones, fog, doors, triggers, nav, grating boxes →
  `surfaceAt(p)` for footsteps), Kit.js (GLB kits + graybox fallback), Machines.js (mech arms on ledge rails with
  joint-limited programs + moving work lamps, fans, gantry crane, relay, press, crucible, chains, tram doors),
  Door.js, NavGraph.js.
- Actors: Player.js (Rapier KCC, `startAction({align})`), PlayerAvatar.js (layered anim + spine aim + left-hand IK +
  foot IK + heel-strike footsteps from anim.json footContacts), Weapon.js (Rivet Driver hitscan, red laser, reload
  foley, melee, stomp), CameraRig.js, Enemies.js (Husk/Crawler AI, vent ambush with rattling grille, crawler leap
  using the clip's airborne window, hit capsules, dismemberment via baked limb meshes, creature foley), IK.js.
- Hall layout follows kit_hall convention: wall origin bottom-centre, interior +Z; east wall has window (z=41) and
  door (z=61) variants; corridor D enters the hall at z=61. Mech arms ride rails on ledges 4 m below the catwalks.

## Rounds 6–7 (lighting, physics, ragdolls)
- Grade: power toe under a 0.25 knee (`gradeParams.toePow` 1.4, was a 2x parabola that crushed everything below
  ~0.1 display to black). Corridor median luma 4 -> 9, near-black pixels 38% -> 13%; highlights unchanged.
- Eye adaptation: `L.zoneExposure = { hall: [emergency, powered] }` multiplies the base exposure for the camera's
  zone (Game.updateFeedback; slow dark adaptation, fast light; 8x in shot mode; `cinematic.exposure` overrides).
- Physics: `physics.preStep` set of per-substep hooks; `addKinematicMesh` + `syncKinematic()` for machine parts.
- Ragdoll (src/actors/Ragdoll.js): capsules per bone, welded lumbar/thoracic, per-substep velocity-level anatomical
  limits from the bind skeleton (`bindPose(skinned)`): knee/elbow hinges (axis = limb x fold direction), cone+twist
  for hips/shoulders/neck. `limitState()` for tests. Blood pool spawns under the settled torso and grows (decal
  `grow` seconds).
- Player: `teleport()` takes Vector3 or array and resets fall speed (a Vector3 used to write NaN into the body);
  terminal fall speed -30; `push(x,z)` = collision-aware shove (crowd separation used to squeeze the player through
  corridor walls and out of the world).
- Level: `NO_COLLIDER` pieces (catwalk_rail_lamp) get no colliders (they snagged the player at walkway edges).
- Tests: tools/shots/bot_playthrough.js completes the whole route (relay, ambush, corridor E, tram, ending); out of
  rivets it closes in and stomps/melees. Triangle budget: scene 5.5M (hall 3.1M; hall walls 1.2M); rendered counts
  of 8–9M in the hall are shadow passes.

## Rounds 8–9 (decals, readout, pickups, pit dressing)
- Decals are projected boxes now (FX.js DecalSystem): the fragment rebuilds the opaque surface behind each pixel from
  `viewportDepthTexture()`, maps it into the decal box (per-instance inverse rows `iA[0..2]`), samples the atlas with
  gradients from the box face (no mip seams at depth steps), normals from depth derivatives blended to the box axis
  where they agree, and fades on grazing surfaces / box ends. Blood and grime wrap ribs, louvres and grating bars
  (grating holes fall outside the box). `add(..., { depth })` overrides the projection depth.
- Weapon: WeaponDisplay.js = seven-segment magazine readout in a housing on the Rivet Driver's top-rear rail (cyan,
  amber blink at <=2, segment chase while reloading); diegetic, visible in captures.
- Pickups: props.glb `medkit` (floor, heals 55) and `medkit_wall` stations (props `pickup:'medkit'`, one full refill).
- Player: corner assist in the KCC step (probes sideways for an opening when a head-on contact eats the move; a flat
  wall has none, so walls behave as before). Fixes the bot's catwalk rail-end snag.
- Shot automation: `act` frames (fire@N, reload@N...) are relative to the first rendered frame of each view (they were
  absolute, so actions in later views never fired). `window.__THREE` + logic.mjs passes `THREE` to per-frame scripts.
- Pit: pit_dressing.glb (real slag channels + junctions/end gates, heaps, ingot moulds, ladle, pump skid, pipe runs,
  debris, cable drapes, maintenance ladder). No graybox pieces remain.
- Lights: tram (car interior spill, track signals, display/panel spill, door lamp), junction (door lamp, stair work
  light, cool bounce fill). Creature skin darker (SkinDead tex 0.27) with bruise/necrotic hue variation; bone and
  teeth yellowed.
- Hall wall 'TTT' glyphs = hall_wall_10m window boxes (amber backlight behind barred glass); architecture agent asked
  for M_WindowBacklight + a shallow room behind the glass (recipe already added).

## Rounds 10–11 (stuck enemies, decal contrast, lighting)
- Enemies: a hit while emerging (vent_wait / vent / climb) no longer staggers. A stagger there used to abort the
  emergence, leaving a crawler invisible inside the wall duct, or dropping an ambush husk under the catwalk into the
  pit. A shot into a rattling vent now makes the creature burst out early.
- Enemies: `watchStuck()` / `relocate()`.
  - Trigger: the creature has made no progress for 3.5 s, or has had no nav route to the player for 4 s while on a
    different level.
  - Response: snap back onto the nav graph, or re-enter from a node on the player's level 7–16 m away and out of
    the player's view.
- Player corner assist: lateral probes reach 1.35 m. Probes ignore contacts the ball starts in
  (`sphereCast(..., stopAtPenetration=false)`), so the rail pocket north of the hall catwalk junction is escapable.
- Decals: the projected boxes render correctly (`decals.debugMask(1)` shows box, fade and alpha). The library blood
  albedo is physically dark (linear red 0.06–0.1) and was invisible on charcoal steel. Fixes:
  - set-dressing blood gets mtint ×1.9 and a tacky sheen;
  - fresh blood gets a ×1.8 lift in `rel()`;
  - layout decals snap to the rendered relief, not the simplified `__col` hull (THREE.Raycaster on the level root),
    with a deeper box.
- Muzzle: smaller star and halo. The vapour fades in after the flash light dies; lit at point-blank range it had read
  as white balls.
- Junction: four caged wall lamps (real light_cage fixtures). Eye-adaptation bias: junction 1.3, tram 1.2.
- Bot: full route with 9 kills, 0 deaths and the ending reached (bot_r11b); the c7 vent crawler is killed again.
- Decals: level set dressing is placed first and then `lockStatic()` reserves its slots, so combat decals recycle
  only the remaining slots. `debugMask(2)` shows each decal's alpha shape.
- Grade: red retention. A hue key (r over max(g,b)) keeps blood, beacons and raw flesh saturated and untinted
  through the charcoal-green grade; orange slag and rust are only lightly affected.
- WebGL2 fallback (`?backend=webgl`) is verified. The corridor, OTS fire and hall render the same as on WebGPU.
- Production build: `npm run build` now runs `tools/build/compress-models.mjs` on dist/ (sources in public/ are
  untouched).
  - Method: lossless EXT_meshopt_compression (no quantization or filters) after vertex reordering; models go from
    124.7 MB to 69.1 MB.
  - Check: the bot passes against `vite preview` of the compressed build (boots in 7.6 s, 9 kills, ending).
  - `GAME_URL=http://127.0.0.1:4173/ node tools/shots/logic.mjs ...` targets another server.
  - Quantization would shrink the models further, but Kit.register resets piece node transforms, which would
    discard the dequantization transform. Do not quantize without changing that first.

## Rounds 12–17 (stairs, corner assist, muzzle, set dressing)
- Enemy navigation over stairs: the junction stair (x 2.3–3.3, 0 → 3.2 m) is too narrow and steep for the 1 m nav
  grid (no node passes `floorMargin` on it). `L.navLinks` adds explicit traversal links: nodes every 0.5 m on the
  treads, chained, and each end joined to the walkable grid nodes around it (`NavGraph.addLink`). Grid edges may
  also rise up to ~0.95 m per cell with a dense (0.12 m) floor-continuity test at 0.2 m tolerance.
  Enemies treat low hits (stair risers, walkable slopes) as climbable when the body-height ray is clear and a tread
  lies within 0.62 m ahead. Test: husk and crawler climb to a player on the mezzanine and attack.
- Player corner assist reworked after a bot regression (stuck oscillating in the relay-platform pocket):
  - probes follow the steering input, not the momentum (a sprinting turn had steered into the dead-end pocket);
  - only runs when the KCC actually truncated the step;
  - the remembered side is kept only while it keeps gaining, otherwise dropped and searched again (it was refreshed
    every frame and pinned the player against the rail).
  Tests: pocket cases, earlier snag cases and wall drift all pass; bot_r16 full route (9 kills, ending).
- Muzzle flash is facing-aware: the star scales down side-on and a stretched glow plume is rotated onto the barrel's
  screen-space axis. Particle lighting has a 0.55 m near-field floor: the suit light lit the muzzle haze at
  point-blank range into an opaque white ball.
- SkinDead is drier (roughBias +0.1, wet 0.3): the husk read as glossy latex.
- Set dressing: ~45 decals and ~25 props tell what happened (a bleed-out at the junction console dragged north
  through corridor D; the crawlers' vent in corridor E; a failed evacuation on the tram platform; cargo, oil,
  scorch, leaks, painted warnings). Decal orientation: on floors `rot = atan2(-dz, dx)` points the image's right
  along (dx, dz); smears trail toward image-right. `grime_*` is matte, `oil_*`/`stain_*` glossy.

## Rounds 18–36 (specular AA, crawler ragdoll, floors, decals, husk head v10)
- Specular anti-aliasing for environment materials: the texel footprint (`dFdx/dFdy` of the texture UV) fades the
  normal map down to 30 % and raises roughness toward 0.55 once the relief is finer than ~2 texels per pixel, so
  distant diamond plate reads as sheened steel instead of salt-and-pepper sparkle (Toksvig-style).
- Crawler ragdoll (`RAGDOLL_DEFS.crawler`): pelvis/thorax capsule, fixed head, three ball-jointed segments per leg
  (cone 0.6/1.0 rad). Test: 20 bodies settle flat with the legs splayed on the deck, no NaN, sleeps by ~5 s.
- Blood trails are continuous overlapping smears (`trail()` in LevelLayout: deterministic jitter, fading opacity).
  Floor blood that is not a pool gets a wet sheen (rough 0.22, tint 1.15/0.82/0.78): a dark red film is invisible
  on a dark deck, a brighter one read as neon.
- Tram platform east wall: caged service lamp (warm, subtle flicker) so the body bag, stretcher and drag trail are
  readable instead of a black corner.
- Bot r19 (props, ragdolls, trails, lamp): 9 kills, 0 deaths, relay walk and ending reached — same as r16.
- Floors read as camouflage: the diamond_plate ORM metal channel is bimodal (rust 0 / steel 1 in 5–10 cm patches).
  `DiamondPlate.metal: 0.6` (a dirt film over the steel) turned it into an evenly worn deck.
- Drag trails: new library decals `blood_drag_1/2` (2.0 × 0.5 m; torso band with fibre striations, intermittent limb
  streaks, snag smudges, flicked drops; both ends fade raggedly 1–11 % in from the border, every striation ending at
  its own x) laid end to end by `trail()` (~25 % overlap). The old trail mixed in `smear_3`, an arc-shaped wipe, and
  read as a thin squiggle. Smear generator: a stroke's start no longer leaves a half-alpha band to the image border.
- Pools are darker (`mtint` 1.15/0.85/0.8) — the brighter tint read as red paint under the lamps.
- Decal "lattice of holes" (pools/trails broken into a grid at a distance): fixed-LOD sampling was clean, any
  gradient-driven LOD was not. The atlas frame index arrives as an interpolated float and was truncated with `int()`,
  so a lane could land on the neighbouring tile and the gradient across the quad spiked to a tiny mip. Now the index
  is rounded and the gradients are taken on the decal-local uv (ray ∩ decal mid-plane, smooth across box faces and
  depth steps) and scaled to the atlas analytically. The atlas mip chain is also built on the CPU (canvas halvings).
  Debug: `g.fx.decals.debugMask(3)` = edge fade / facing / texture alpha, unsaturated.
- Husk head v10 (creatures agent): the pod is a low split skull (crown 9.5 cm over the brow at rest, was 13.9) with a
  swelling, torn seam lumps and tears; face with brow ridge, gore sockets, one milky eye, nasal cavity, lipless grin
  and a split chin with teeth. Same bones/clips/nodes/materials/Mask/UV contract; 58.4k tris. In game it reads as a
  skull face at 3–6 m. Tests: head/arm/leg hit zones register, arms and leg sever, death.
- `tools/blender/common._part_random` seeds from `zlib.crc32` (Python's `hash()` is salted per process, so Mask A
  changed on every build).

## Rounds 37–40 (husk skin, rags, boot prints, paper litter, QA sweep)
- Husk/crawler skin (`SkinDead`) samples albedo/ORM triplanar in bind-pose object space for skinned meshes
  (`Materials.triplanarNodes`): the hard-edged mauve patches at UV-island borders (throat oval) are gone. The set's
  lividity is low contrast, so it is stretched about its mean (`texContrast` 2.2); `bloodRuns` adds dried blood
  runs (object-space noise stretched along y, in patches); cavity grime 0.8; slightly more sallow tint.
- `ClothTorn`: the fabric set is the suit's 1 cm ribbing — on the husk's rags it read as fishnet. `uvMul: 4` turns
  it into a plain weave; `soak` darkens patches with old blood (tacky roughness 0.4).
- New library decals: `blood_boot_1..4` (L soaked, R, L, R fading; lugged work-boot outsole from a smooth union of
  heel/forefoot/shank ellipses, chevron lugs, rim from the exact inner distance, pressure-weighted mottled transfer,
  heel slip, squeeze-out, shaken-off drops) and `paper_litter_1..2` (aged sheets with print rows aligned to each
  sheet, ruled tables, header/logo blocks, folds, dog-ears, torn edges, water rings, boot scuff, blood drops,
  contact shadows). `boots()` in LevelLayout lays a walk (stride 0.72 m, gauge ±8.5 cm, ~6° toe-out, fading):
  junction pool → corridor E, and beside the tram drag trail. Atlas packing gives decals ≤ 0.4 m 2× texels.
- QA sweep r38 (airlock, c7, junction, corrD, hall entry/overview/west, corrE, tram, trail): no regressions.
- Husk close-ups need the AI parked: `idle` switches to chase inside 5 m regardless of sight (`e.state='scream';
  e.stateDur=1e9` holds it facing the player). QA renders can run against a frozen production build served by
  `vite preview --outDir <dist> --port 5174` so source edits don't race the capture.

## Round 41 (bootprints that read, paper as a rigid sheet)
- Bootprints were rendering but did not read: the drying prints (`blood_boot_3/4`) kept only a quantile of the
  pressure map, i.e. a few heel/ball dots. `blood_boot()` now gives every contact texel (rim + lug tops) a
  dry-brush floor of transfer (noise + pressure, scaled by `1.3 - load`), so a light print is a broken but complete
  sole; soaked prints are denser and redder (thin-film colour). Junction walk fades to `op1 0.5` instead of 0.3.
- Paper: floor-plate seams cut a dashed line through the sheets because the decal faded where the reconstructed
  normal dipped into the groove. New decal kind `paper` → `D.w = 3` ("sheet"): keeps the projection axis as the
  normal and skips the facing fade, so a sheet bridges seams like stiff paper; never dries, not mono. Paper is
  tinted to aged grey-white (`mtint 0.82/0.8/0.76`).
- Note for layouts: the tram walk runs past the stretcher; from the corridor-E side the prints read, from the east
  the stretcher's mattress hides them (that view isn't a play path).

## Round 42 (contact shadows, husk v10.1)
- Screen-space contact shadows (`src/render/ContactShadows.js`) for the pool lights that have no shadow map (top 2
  volumetric spots, top plain spot, top 2 points, top volumetric point; never the flashlight, whose source sits at
  the camera). The forward pass can't read its own depth, so after each frame the scene depth is linearised into a
  half-res r16f target with that frame's view-projection; a fragment marches 0.45 m toward the light in world space
  (8 steps, quadratic spacing, IGN + frame jitter for TRAA), reprojects each sample into last frame's depth and
  counts a hit inside a 2–24 cm thickness window (bias grows with distance). Hooked in as each light's custom
  `shadow.shadowNode` (`castShadow = true`, no map is rendered); volume materials get 1, decals march from their
  reconstructed surface (`material.receivedShadowPositionNode`, which also fixes flashlight shadow lookups on decals).
  Early-outs: outside range/cone, facing away, >22 m. `?cs=0` / `?fx=-cs` to disable; off on the low preset;
  `__cs.debug = 1` shows only the occluded light (x40), `2` the live mask. Effect is deliberately subtle: under
  stretchers and gurneys, stair treads, grating holes, plate seams, crate bases. WebGPU and WebGL2 verified.
- A/B gotcha: two page runs are not comparable (fog noise, grain and TSL `time` run on wall-clock time, physics
  props settle differently); compare inside one session with `fx=-vol`, grain 0 and a strength toggle — and render
  QA against the frozen build, because a source edit makes Vite reload the dev page mid-capture.
- Husk v10.1 (creatures agent): dead flattened eye (`M_EyeDead`) under a drooping lid in funnel sockets, gore only
  in the depths, mask-baked darkness in the openings; trousers torn (left leg ripped to the hip, right hem ragged,
  four holes, V gap at the back, rolled waist, three bone-weighted strips). +137 visible tris.
- Materials from its notes: `M_EyeDead` rough 0.5–0.66, wet 0.3 (wet 1.0 gave it a coaxial glint); new
  `cavityOcc` (SkinDead, Flesh, Gore, Teeth, EyeDead): where the baked mask AO is deep (R < ~0.35) albedo → ×0.12
  and roughness → 1, after wetness — the flashlight's shadow map can't resolve a 2 cm socket and `aoNode` only
  touches indirect light. `texContrast` 2.2 → 1.7 (the skin set's sores read as crisp spots at 2.2). The dev
  stand-in capsule gets `ensureMaskAttribute` (a missing Mask attribute reads as 0 = fully occluded).

## Round 43 (hall lighting balance, lamp halos, booth windows)
- r57 showed the Smelting Bay as one red wash: the three slag under-glow points (HY0+5, 36 m, 700) lit the walls
  up to the trusses and the ladle glow (32 m, 260) painted the west wall's south half flat red, while the left
  (north) half was a black void and the hero a dark cut-out. Same-session A/B (r58/r59, one page, grain 0):
  - slag under-glow → HY0+3, 26 m, 520, 0xff7a30: the heat stays in the pit (channels, floor, lower walls) and only
    grazes the catwalk undersides; the pit view still reads hot.
  - ladle glow → 22 m, 160, 0xff7028: a hot key on the crucible rim and truss, a warm gradient on the west wall.
  - high-bay `volScale` 0.45 → 0.85: the cool shafts carry the hall's white light against the warm pit.
  - player fill 0.6 / 3.2 m → 1.6 / 4.5 m: the suit reads in the hall; no visible change in lit corridors (c7 A/B).
  - fog ambient ×1.6 tried and dropped (murky; the deep blacks are the point).
- Lamp halos drew a square outline around every high-bay (worst with mains power): the particle atlas glow tile
  (frame 11) kept a 0.25·exp(−2r²) tail = 0.034 alpha at the tile edge. The tail is now windowed to 0 at r 0.97.
- Booth windows high on the hall walls (architecture's lit control rooms with silhouettes) tonemapped to white
  rectangles: `M_WindowBacklight` 2.6 → 0.42 and warmer (1.0, 0.72, 0.42).
- The Rivet Driver readout housing was a plain `BoxGeometry` without the Mask attribute (`M_GunMetal` read AO 0 →
  black, and a console warning): now a `RoundedBoxGeometry` (4 mm radius) with `ensureMaskAttribute`.
- Backlit exhaust fan (north wall, `vent_fan`): `Machines.backlightFan` adds a cool spot 8 m behind and 5 m above
  the rotor (the beam falls ~32° into the hall, under the crane girders, across the north catwalk) and a glowing
  plenum disc behind the rotor. `render/FanCookie.js` gives the last `spotVol` pool slot a procedural `colorNode`
  cookie: the light→point ray is intersected with the blade plane in world space and masked by the seven twisted
  blades (turning with `rotation.z`), the four nacelle struts, the hub and the r 2.1 m opening. Our volumetric
  model sets `context.positionWorld` per ray sample, so the haze shafts are chopped too — no shadow map spent.
  Cookie defs only use that slot (it stays clear of the contact-shadow slots, whose shadow matrix never updates and
  would break `lightCoord`); otherwise the slot serves as a fifth plain volumetric spot. New light-def `maxDist`
  (assignment radius, fade edge): the fan's light only claims its slot within 62 m.
- Lamp-halo glow tile: tail now 0.25·exp(−3r²) windowed from r 0.35 (a flat disc at mains power otherwise).
- Crawler rib-legs v2 (creatures agent): flat twisted cracked ribs (≈2.7:1 section) with splintered snap points,
  gristle knots, dark gore pits (Mask R ≈ 0 → `cavityOcc`), dried-blood rings as M_Gore faces; rig, clips and
  anim.json bit-identical; 39,382 → 43,866 tris. In game (r66) they read as stained bone, not ivory tubes.
- Bone recipe from its notes: tint 0.62 → 0.56, rough [0.42, 0.66], `cavityOcc`, new recipe fields `grimeCol`
  (old-blood brown 0.05/0.022/0.014) and `grimeRough` (0.7: stains kill the camera-light highlight).

## Round 44 (Vitae spine reads cyan, fan audio)
- r67 hero close-ups: from behind (the gameplay view) the suit and pack read; the Vitae cells were grey-white dots.
  At intensity 22 the cells' (0.21, 0.91, 1.0) hit ACES's input matrix with r' ≈ 0.6r + 0.35g → every channel
  saturates to white, then the 0.62 grade desaturates the bloom halo too. Same-session A/Bs r68–r72:
  - `M_SpineLight` 22 → 1.3 and (0.06, 0.82, 1.0): the cells stay near display range and read saturated cyan.
  - Grade: cyan retention like the red one (key on (min(g,b) − r)/max(g,b), 0.2→0.5, `cyanKeep` 0.85; cold-white
    lamps, the blue-ish fill and fog stay below 0.12 on that key, so nothing else shifts).
  - `FX.initSpineGlow`: ten additive glow cards (atlas frame 11, 10 cm) ride the cells' apex vertices through the
    skin (`applyBoneTransform`, after refreshing the player's world matrices so they don't trail a frame), lifted
    3.5 cm toward the eye, lit per cell from `spineHealth`, flicker/pulse as the cells. They give back the halo the
    bloom used to draw without ever getting bright enough to bleach.
  - Hero materials (`materials.apply(model, { hero: true })`, skinned only) carry `spineWash`: an analytic area
    light from the cell column in bind-pose space (wrapped lambert, cells shine to −z, lit cells only, red under
    31 %). Mostly lands on the cylinders' inner flanks and the vertebra housings; cheaper than a real light, which
    would cost every lit pixel on screen.
  - Low health: `SPINE_LOW` (1.0, 0.06, 0.03) — the old (1.0, 0.18, 0.08) came out pale orange through ACES.
- Fan audio: `amb_fan_slow_loop` (audio agent; one revolution at 0.35 rad/s = 17.9519 s, blade whums at
  1.2823 + k·2.5646 s) starts with `offset` from the rotor angle (`Machines.fanSlowOffset`: whums land as a blade
  sweeps the 45° strut), volume 0.7, ref 6, max 100; fans now start at the windmill speed so the phase holds.
  Power-on (`Machines.setPower`): each fan waits for its next blade-on-strut phase ((a + π/7) mod 2π/7 = 0, ≤ 2.56 s),
  then `engageFan` fades the slow loop (0.8 s), fires `sfx_fan_spinup` and starts `amb_fan_fast_loop` (delay 12 s,
  fade-in 2, offset 0.7947 so its first blade pass lines up with the spin-up's tail); the rotor ramps 0.35 → 7.5 rad/s
  (damp 0.25). The old powered `amb_vent_loop` is gone. Probe r75: engageT 2.29 s, engaged, 7.4 rad/s after 10 s.
- Low-health red: the cells take SPINE_LOW × 1.6, the glow cards × 2.2 (r74_low reads red, not orange).
- Bot r73 on the frozen build: kills 9, deaths 0, errors [], ending reached.
- Engineer build 24 (agent): helmet rear no longer reads as a face (one recessed lamp low right on `M_Visor`, vertical
  slot vent off-axis left, crest rib splits an L-shaped occipital plate); O2 cylinder / manifold / pack / pauldron
  detail; Mask G wear only on rims and narrow bevels. 146,004 tris (budget 155k), skeleton/clips/cells bit-identical.
- Tram tones (audio agent): `tram_arrive`/`tram_depart` drive and squeal partials were missing a 2π (sat at 111–462 Hz);
  regenerated at 700/1050/1400 Hz with the 2.9 kHz flange and 1.72 kHz brake squeals; arrive volume 0.74.

## Round 45 (corridor D/E set dressing: services, steam, arcing faults)
- Corridors D and E were bare repeating bays (r74). Now: breaker cabinets (`fuse_panel`), junction boxes and louvred
  vents from the unused kit_fixtures pieces on the walls (bay centres, module-local z 1/3; variant-B walls have a
  flat painted band y 0.9–1.9 at |x| 1.59–1.62, variant-A walls are recessed 1.68–1.70 above the conduit channel),
  stores in the maintenance alcoves (open/closed lockers, gas bottles, extinguisher), a dropped toolbox and a
  knocked-over extinguisher (dynamic), way-marking stencils (SMELTING BAY →, DANGER at the bend), grime, soot, rust
  run-off, and a ceiling leak with its puddle in each corridor.
- Placements and props take optional `pitch`/`roll` (degrees, Euler YXZ after the yaw) and `noCol` (overhead
  dressing without colliders).
- Steam: `L.steam` leaks (`speed`, `size`, `sound`) — a split main in corridor D's pipe recess jets across at head
  height under the last good tube; corridor E's trench main boils up through the grating under the failing tube.
  Each hisses (`amb_steam_loop`, ref 1.5, max 25) with its volume riding the gusts.
- Arcing faults: lights with `sparks: { at }` (the four broken corridor tubes) arc when the tube re-strikes inside a
  burst (about half the bursts, 1–3 strikes, ≥ 0.14 s apart, `LightManager.onArc`); `L.sparks` wall emitters (the
  corridor-D breaker) arc in stutters of 1–3 every 3.5–10 s. `FX.arcSparks`: blue-white strike + bloom card, 7–15
  white-hot streaks cooling to orange that bounce on the deck, two slow molten globules, a 70 ms cool flash light;
  the first strike crackles (`amb_spark`).

## Gotchas learned
- glTF clips share keyframe accessors and GLTFLoader reuses the typed arrays: clone tracks before
  `AnimationUtils.makeClipAdditive` (in-place) or other clips get corrupted (collapsed skeleton).
- Vite 8 production build: dynamic imports must be literal (no `/* @vite-ignore */` variable paths).
- Rapier: sensors need non-zero collision filters to be ray-hit; `world.step()` before queries on new colliders.

## Agents (background)
engineer a72016ddb6dba9d42, creatures a0f5fc56b49b0cd6a, architecture aef21a44bb433b1b4, machinery a80efa5526296f87d,
textures aafb65babf8e82800, audio af92dd9c442a13d3c. Delivered: kit_arch.glb, kit_fixtures.glb, kit_doors.glb,
engineer.glb (17 clips), rivet_driver.glb, husk.glb (head v10), crawler.glb, mech_arm.glb, machinery.glb, props.glb,
texture library (13 sets, 42 decals, 10 sprite sheets, cookies), audio (232+ sounds, crawler set).
No graybox left: the level log reports "missing kit pieces: none".

## Next (lead)
1. Skinned skin normal map is still UV-sampled while albedo/ORM are triplanar (no visible seams so far).
2. Perf on a real GPU: shadow-pass triangle load (junction ~10–12 M tris incl. shadows; hall_wall_10m ~1.1 M each),
   draw calls (junction ~1100). Shadow proxies / LODs for the heavy kit pieces once it can be measured.
3. Contact shadows cost 6 lights × 8 depth taps where in range: measure on a real GPU; drop to 4 lights / 6 steps
   on medium if needed.
