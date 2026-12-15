# THRENODY — Production Design & Technical Contract

Original third-person sci-fi survival horror. Everything (meshes, rigs, animations,
textures, shaders, particles, audio) is generated from scratch by code in `tools/`
and `src/`. No downloaded/stock assets, fonts, HDRIs, or models. Libraries (three.js,
Rapier) are code, not assets, and are allowed.
One exception, by the owner's decision: gunfire, creature voices and two ambience beds are downloaded
recordings (CC0 and CC-BY, listed in `tools/audio/recordings/SOURCES.md`).

IMPORTANT ORIGINALITY RULE: the game targets the *fidelity* of modern AAA horror,
but must not recreate any existing game's characters, creatures, names, logos, UI or
look. Do NOT copy Dead Space designs (no Isaac-style helmet with three horizontal
eye-slits, no "RIG" name, no necromorph "slasher" blade-arms, no USG Ishimura, no
plasma cutter with rotating tri-beam). Our designs below are our own.

## 1. Fiction & Art Direction

- Setting: **ORV *Meridian Vigil*** — a colossal, derelict orbital ore‑refinery
  (foundry) vessel. Brutalist industrial engineering: heavy riveted steel, structural
  ribs, exposed conduit, hydraulic machinery the size of buildings, grated catwalks
  over abysses, hanging cable bundles and chains, leaking coolant/condensation,
  standing water, rust run-off, grime, scorch marks, old blood.
- Protagonist: **Salvage engineer** in a heavy industrial hardsuit ("Mk.IV Foundry
  Hardsuit"). Silhouette: broad armored shoulders, layered segmented plates over a
  dark ribbed rubberized undersuit, heavy mag-boots, gauntlets. Helmet: fully
  enclosed welder-style faceplate with ONE narrow horizontal visor band (dim
  warm-white glow) bisected by a vertical armored rib, twin small lamps on the
  temples, breathing filter canisters at the jaw. Backpack: compact life-support
  module with twin oxygen cylinders flanking an armored **spinal column ("Vitae
  spine")**: 10 stacked vertebra-like housings each holding a cyan light cell
  (#35e8ff). Lit cells = health. Paint: worn gunmetal/olive-grey plates, faded
  hazard-orange accents on pauldrons & helmet crest, stenciled unit numbers,
  scratches/chips to bare steel, grime, wet sheen.
- Weapon: **"Rivet Driver"** — industrial pneumatic rivet gun repurposed as a
  weapon. Chunky body, top-mounted coil magazine of rivets, compressed-air vents
  ring around muzzle, red laser dot emitter under the barrel, small diegetic amber
  ammo readout on the back. Fires superheated rivets (glowing orange, cool over ~8 s
  where embedded).
- Creatures ("the Graft" infection — tissue and metal fused, crew remade):
  - **Husk** (bipedal stalker, ~2.1 m, hunched): emaciated grey-blue dead skin,
    spine split open into a ridge of bony protrusions and glistening red-black
    tissue; head split vertically like a seed pod opening into needle-tooth rows;
    elongated arms with an extra joint ending in three fused hooked talons;
    digitigrade-ish legs; torn crew-suit fabric remnants fused into flesh, small
    metal fragments embedded.
  - **Crawler** (low, fast, ~1.4 m long): a human torso turned upside down — the
    ribcage spread open into six spindly rib-legs, the head embedded in the
    abdomen, jaw unhinged; skitters on floors/walls, leaps.
- Grade: desaturated charcoal-green, crushed deep blacks, piercing cold-white
  industrial lights, occasional red emergency and sodium-amber accents. Film grain,
  subtle chromatic aberration, lens dirt on bright lights, volumetric haze.

## 2. Technical Stack

- Three.js r187 `three/webgpu` (WebGPURenderer: WebGPU, auto WebGL2 fallback) +
  TSL node materials / post (`THREE.RenderPipeline`). Rapier 0.21 (compat) physics.
- Vite dev server: `http://localhost:5173/` (game), `/viewer.html` (asset viewer).
  Start/restart idempotently with `bash tools/devserver.sh`. Assets in
  `public/assets/**` are served at `/assets/**` immediately.
- Screenshots: `node tools/shots/shoot.mjs --url "<url>" --out previews/x.png
  [--w 1280 --h 720 --wait 3000]` (headless Chromium, WebGPU via SwiftShader;
  CPU-rendered: expect ~1–10 s per frame).
- Blender 5.3 as python module: `python3 tools/blender/<script>.py` (`import bpy`).
  Cycles CPU is available for bakes/preview renders; EEVEE/Workbench are not
  (no GPU). Shared helpers live in `tools/blender/common.py`.
- Python: numpy, scipy, scikit-image, Pillow available. ffmpeg with libvorbis/opus.

## 3. Asset Conventions (MUST follow)

### Units / axes
- Meters. Blender Z-up; glTF export with default +Y up. Characters face **-Y in
  Blender** (= +Z in three.js). Origin of characters at floor between the feet.
- Character heights: engineer 1.86 m (with helmet ~1.92 m), Husk 2.1 m standing
  (hunched ~1.8 m), Crawler body ~0.7 m tall.

### Export
- GLB, `export_format='GLB'`, `export_apply=True` (modifiers applied),
  `export_yup=True`, `export_vertex_color='ACTIVE'` (or 'NAME' with name `Mask`),
  `export_all_vertex_colors=False`, tangents not needed, `export_animations=True`
  for rigs, `export_force_sampling=True`, `export_optimize_animation_size=True`.
  No embedded images unless explicitly noted (materials are rebuilt in-engine).
- Output: `public/assets/models/<name>.glb`. Keep a generator script per asset
  family in `tools/blender/` that rebuilds deterministically (fixed seeds).

### Vertex color `Mask` (COLOR_0, RGBA, linear) on EVERY mesh
- R = ambient occlusion baked (1 = open, 0 = fully occluded).
- G = edge wear mask (convex edges / curvature; 1 = sharp exposed edge).
- B = cavity / dirt mask (concave crevices; 1 = deep crevice).
- A = per-part random variation 0..1 (constant per connected part/object).
  Bake AO with Cycles to color attribute (`bpy.ops.object.bake(type='AO',
  target='VERTEX_COLORS')`) or compute by raycasting; curvature from geometry
  (e.g. "Dirty Vertex Colors" or dihedral angles). Meshes must be dense enough
  (beveled) for vertex masks to read well.

### UVs
- UV0: tiling texture coordinates at **1 UV unit = 1 meter** world scale (cube/box
  projection or smart-project then rescaled to that texel density). Seams on
  hidden edges where possible. Characters: same density rule.

### Material names → engine shader (the engine REPLACES glTF materials by name)
Use exactly these names (prefix match after `M_`; suffixes like `.001` are stripped):
| Name | Look |
|---|---|
| `M_PaintedSteel` | worn painted steel (olive/grey industrial paint), chips to bare steel on edges (G), grime in cavities (B) |
| `M_PaintedSteelHazard` | as above + yellow/black hazard stripes (world-space diagonal) |
| `M_PaintedSteelRed` | worn red-oxide/red paint |
| `M_BareSteel` | brushed/worn raw steel, scratches |
| `M_DarkSteel` | blackened oxidized steel (structural frames) |
| `M_RustySteel` | heavily rusted steel |
| `M_Chrome` | polished hydraulic piston rods / bright metal |
| `M_Grate` | metal grating (alpha-tested texture) for catwalks/floors |
| `M_DiamondPlate` | tread plate floors |
| `M_Rubber` | black rubber (cables, hoses, seals, boots soles) |
| `M_Plastic` | dark composite housings, consoles |
| `M_Glass` | windows / screens glass |
| `M_EmissiveWhite` / `M_EmissiveCyan` / `M_EmissiveRed` / `M_EmissiveAmber` | light sources; emission strength set in engine |
| `M_ScreenDisplay` | console screens (animated in engine) |
| `M_ArmorPlate` | suit armor plates (gunmetal/olive paint, wear) |
| `M_ArmorAccent` | faded hazard-orange paint plates |
| `M_ArmorMetal` | bare metal suit hardware, rings, bolts |
| `M_SuitFabric` | ribbed rubberized dark undersuit |
| `M_Visor` | helmet visor: dark glass + faint inner glow |
| `M_SpineLight` | Vitae spine cells (cyan emissive, driven by health) |
| `M_GunMetal` / `M_GunPaint` / `M_GunGrip` / `M_GunGlow` | weapon |
| `M_SkinDead` | pallid grey-blue necrotic skin, mottling, veins |
| `M_Flesh` | wet exposed muscle/tissue (red-black, glossy) |
| `M_Bone` | yellowed bone / chitin |
| `M_Teeth` | teeth/needles |
| `M_Gore` | blood-soaked tissue |
| `M_ClothTorn` | torn crew-suit fabric remnants |

### Characters / rigs
- Skeleton (UE-style names, all lower-case): `root` (floor, no anim except
  optional), `pelvis`, `spine_01`, `spine_02`, `spine_03`, `neck_01`, `head`,
  `clavicle_l/r`, `upperarm_l/r`, `lowerarm_l/r`, `hand_l/r`, fingers
  `thumb_01..03_l/r`, `index_01..03_l/r`, `middle_01..03_l/r`, `ring_01..03_l/r`,
  `pinky_01..03_l/r`, `thigh_l/r`, `calf_l/r`, `foot_l/r`, `ball_l/r`.
  Optional twist bones `upperarm_twist_01_l/r`, `lowerarm_twist_01_l/r`,
  `thigh_twist_01_l/r`. Weapon socket bone `weapon_r` (child of `hand_r`, located
  at the palm grip point, +Y bone axis along the barrel direction).
  Creatures may add bones (e.g. `jaw`, `talon_*`, `leg_*`, `tendril_*`) but keep the
  core names where anatomically meaningful. Max 4 influences per vertex.
- Rigid armor parts: weight 100% to one bone (no rubbery armor). Undersuit/flesh:
  smooth weights.
- Animations: in-place (no root translation); include `speed` (m/s) in the
  action's custom property / doc table. 30 fps sampling. Names in §6.

## 4. Engine-side material system (owned by lead)
`src/render/materials/` builds TSL NodeMaterials from tiling texture sets in
`public/assets/textures/<set>/` (`albedo`, `normal`, `orm` = R:AO G:rough B:metal,
optional `height`) + vertex Mask + world-space procedural layers (wetness streaks,
drips, puddles, dust, grime). Textures: tileable, 2048² (1024² for minor sets),
WebP (albedo sRGB; normal/orm linear; normal maps OpenGL +Y).

## 5. Level Plan (vertical slice, ~10–15 min)
1. **Airlock / Maintenance Spine** (spawn) — tight airlock, heavy door with steam.
2. **Corridor C‑7** — 40 m claustrophobic ribbed corridor, ceiling pipes & cable
   trays, leaking ceiling + puddles, flickering tubes, vents (Crawler ambush).
3. **Security Junction** — two-level hub with consoles, observation window into
   the foundry, locked bulkhead (needs power).
4. **Smelting Bay** (monumental) — 40 m tall hall, catwalks over an abyss, giant
   articulated mechanical arms, crucible, chains, steam vents, light shafts. Power
   relay at the far end → lights surge, arms reactivate, Husk ambush.
5. **Tram Platform** — escape. End.

## 6. Animation list
Engineer (`engineer.glb`): `idle`, `idle_aim`, `walk` (1.45 m/s), `walk_b`,
`walk_l`, `walk_r` (1.2 m/s), `run` (4.2 m/s), `turn_l`, `turn_r`, `fire`
(upper-body recoil, short), `reload` (~1.8 s), `melee` (~0.8 s), `stomp` (~0.9 s),
`hit_front`, `hit_back`, `death`, `interact` (~1.5 s).
Husk (`husk.glb`): `idle`, `walk` (~1.1 m/s), `run` (~4.6 m/s), `attack_swipe`,
`attack_lunge`, `hit_react`, `death`, `emerge`, `scream`.
Crawler (`crawler.glb`): `idle`, `crawl` (~3.2 m/s), `attack_leap`, `hit_react`,
`death`.

## 7. Performance budgets (target 60 fps @1080p on mid/high GPU)
- Visible triangles ≤ 4–6 M, draw calls ≤ 600 (instancing for repeated kit
  pieces), skinned characters ≤ 120k tris each (hero) / 60k (creatures), shadowed
  lights ≤ 4 simultaneously, post at reduced resolution where possible.
