# Creatures — Husk & Crawler (asset notes)

Owner: creature artist / technical animator. Generators are deterministic (fixed seeds) and overwrite in place.

| Asset | File | Generator | Status |
|---|---|---|---|
| Husk | `public/assets/models/husk.glb` + `husk.anim.json` | `python3 tools/blender/build_husk.py` (`--h 0.0035 --tris 42000`; `--reuse` reuses cached sculpt mesh) | rigged, 9 clips, dismemberment pieces + stumps |
| Crawler | `public/assets/models/crawler.glb` + `crawler.anim.json` | `python3 tools/blender/build_crawler.py` (`--h 0.0025 --tris 35800 --leg-tris 14300`; `--reuse` reuses the cached sculpt mesh) | rigged, 5 clips; rib-legs v2 (see section below) |

Helpers: `tools/blender/creature_sdf.py` (numpy SDF sculpting + narrow-band marching cubes), `creature_mesh.py`
(decimation, material classification, gore caps, tubes/needles), `creature_rig.py` (armature, FK/IK math, skin-weight
diffusion, plane cuts, action writer), `creature_husk_*.py` (Husk anatomy / parts / animation).

Conventions (DESIGN.md): meters, faces three.js **+Z** (Blender -Y), origin on the floor between the feet, all clips
in place at 30 fps, `speed` (m/s at clip rate) is stored both in `*.anim.json` and in each glTF animation's `extras`.
Every mesh has the `Mask` vertex color (R = AO, G = edge, B = cavity/dirt, A = per-part constant). UV0 is
world-scale (1 UV unit = 1 m). Max 4 bone influences per vertex.

---------------------------------------------------------------------------------------------------------------------

## Husk

~2.1 m tall if fully upright; authored in a hunched predator stance (in `idle`: head top ≈ 1.79-1.83 m, eyes ≈
1.65-1.67 m).
Grey-blue necrotic skin over wasted anatomy, back split open along the spine (bone spikes in a red-black trench),
seed-pod head that splits vertically into two valves (bones `jaw_l` / `jaw_r`) around a fleshy maw with concentric
needle teeth (bone `maw`), long arms with an extra forearm joint ending in three fused hooked bone talons, slightly
digitigrade legs, torn crew-suit remnants and embedded hull shrapnel. Closed, the pod reads as a ruined human skull
split down the middle (head v10 / v10.1, see below): a low, round vault with a lumpy, asymmetric outline, a heavy brow
ridge over deep, dark, funnel-shaped eye sockets (a shrunken dead eye sunk at the back of the left one under a
drooping lid of skin, the right one empty), a rotted-out nasal aperture, hollow cheeks, cheekbones and zygomatic arches,
a lipless grin (blunt human teeth `teeth_face_*` on exposed gums, one half per valve), a split chin with blunt teeth
along the cut, a clear jaw line, a torn left ear (ragged helix, lobe gone) and a bare right ear canal. Forearms carry
tendon ridges, ulnar head / radial styloid and carpal knuckles. The crew trousers are torn to rags (v10.1, see
"Clothing" below): the left leg is ripped away high on the hip, the right one hangs in a ragged hem to mid-thigh, with
holes and gashes showing skin, a broken, rolled waistband and three hanging strips.

### Nodes (glTF)

| Node | Kind | Notes |
|---|---|---|
| `husk_rig` | armature root (skeleton) | 41 joints, see below |
| `husk_body` | skinned mesh | torso, pelvis, upper arms (to mid), upper thighs (to mid), neck base |
| `husk_head` | skinned mesh | head + upper neck (cut in `neck_02`): the two pod valves are separate closed shells, rigid to `jaw_l` / `jaw_r` (nothing stretches when the head opens), each carrying its own face teeth, chin-split teeth and (left valve) the dead eye (`M_EyeDead`); fleshy maw core with lamprey tooth rings on `maw`, hooked teeth on the valve interiors, mucus webs; closed cap at the cut |
| `husk_arm_l`, `husk_arm_r` | skinned mesh | from mid upper-arm down to the talons, end cap at the cut |
| `husk_leg_l`, `husk_leg_r` | skinned mesh | from mid thigh down to the toes, end cap at the cut |
| `husk_stump_arm_l/_r`, `husk_stump_leg_l/_r`, `husk_stump_neck` | skinned mesh | **hidden by default** gore caps on the body side (skin lip, muscle, gore, jagged bone + marrow). glTF node `extras.hiddenByDefault = true`. three.js GLTFLoader does not hide them — the game must set `visible = false` on load for every node whose name matches `husk_stump_` (viewer: `&hide=stump`). |

Severing: hide the limb piece (or reparent a clone to a physics body — it is closed at the cut) and show the matching
stump. Pieces share one skeleton, so a severed piece left on the skeleton keeps animating.

Materials (exact names): `M_SkinDead`, `M_Flesh`, `M_Gore`, `M_Bone` (talons, spikes, exposed bone), `M_Teeth`,
`M_EyeDead` (the dead eye; new in v10.1, was `M_Teeth`), `M_ClothTorn`, `M_BareSteel` (embedded hull fragments /
rivets).

### Head (v10, eye and cavities v10.1)

The closed pod is sculpted as a human skull, then cut in two along a ragged mid-sagittal seam (each valve is the
skull shape intersected with its half-space, so the closed outline is one skull and the valves still open rigidly).

- **Proportions:** low, round vault: crown ≈ 9.5 cm above the brow line at rest, 11.4-13.2 cm in `idle`, 11.9-15.0 cm
  in `walk` (head pitched forward); was 13.9 / 15.8-16.8 / 16.5-17.7 cm (tall pointed pod). Vault ≈ 14.6 cm wide
  (≈ 17 cm across the swelling), jaw ≈ 12 cm.
- **Outline:** a swollen growth bulges out of the right parietal / temple (fissured, raised veins); torn, swollen
  lips along the seam (8 lumps); wedge-shaped tears where the seam gapes: a deep cleft at the crown and smaller
  notches at the forehead, back of the vault, occiput and chin. A bent steel plate sits in the left parietal.
- **Face:** heavy brow ridge with glabella and lateral orbital rims; deep, dark eye sockets (v10.1, below); a
  shrunken dead eye in the left socket, the right socket empty; nasal-bone stub over a pear-shaped nasal aperture;
  hollow and sunken cheeks, a shallow left temple; lips shrunk back to thin rolls over `M_Flesh` gum ridges and blunt
  teeth; the chin split shows gum ridges and blunt teeth along the cut, pointing across it; mandible with gonial
  angles, jaw-line ridges and mental tubercles.
- **Sockets (v10.1):** each orbit is a shallow opening (the rim) behind which the cavity narrows to a funnel running
  back toward the optic canal (16-23 mm under the face at its centre). The funnel walls face away from a
  camera-mounted light, so they pick up little diffuse and no wet glints, and the socket reads as a hole rather than a
  red disc. The orbital roofs bulge into the head cavity behind the sockets, which keeps the wall between a socket and
  the head cavity ≥ 4.8 mm thick (nasal aperture ≥ 3.4 mm, mouth ≥ 4.9 mm).
- **Eye (v10.1):** `M_EyeDead` (288 tris, rigid to `jaw_l`): a flattened, wrinkled ball sagging at the bottom, radii
  5.2 / 4.1 / 5.0 mm (was 8.2 / 6.4 / 7.6 mm), set 8 mm deeper than in v10. A drooping upper lid of skin hangs from
  the funnel roof 7-13 mm under the face; its edge lies across the eye just below the centre, so only a dull strip of
  the lower eye shows, 12-19 mm under the face. The lid is little wider than the eye, so the dark socket shows around
  it. No longer a protruding sphere.
- **Gore only in the depths (v10.1):** the socket, nasal-aperture and mouth carves are classified `M_Gore` only deeper
  than 7.5 / 5.5 / 5.0 mm under the skin surface. The socket rims and the lid stay `M_SkinDead` (the mouth keeps its
  `M_Flesh` gums), so there is no red ring at the opening.
- **Baked darkness (v10.1):** in the three openings, Mask R (AO) drops and Mask B (cavity) rises with depth under the
  uncarved face (ramp s over 2.5-13 mm in the sockets, 2-12 mm in the nose, 3-12 mm in the mouth; R × (1 − 0.92 s),
  B → 1 at s ≥ 0.63). Skin A ramps from 0.20 down to 0.06 inside the openings (full bruise tint). The lid is baked at
  s = 0.85, livid and dark. The eye has Mask R 0.05-0.11, B 0.94-1.0 and A 0, so the engine grime is near its maximum
  on it.
- **Seam:** lined with `M_Flesh` / `M_Gore` against `M_SkinDead`, so it reads red-black at distance.
- **Opening:** valves, eye and teeth are rigid to `jaw_l` / `jaw_r`, so `scream` / `attack_lunge` open the pod without
  stretching. As before, the valve backs meet behind the hinge at full opening.
- Previews: `previews/creatures/husk_v10_{before,after}_{front,q34,profile}_{studio,flash}.png` (idle t = 1.6;
  `studio` light, or the viewer's camera-mounted `flashlight` from about 2 m below-front), plus
  `husk_v10_compare_{studio,flash}.png` and `husk_v10_compare_far.png` (4 m / 6 m, game FOV 55°).
  v10.1: `husk_v10_1_{front,q34}_flash.png`, `husk_v10_1_compare_far.png` (rows v10 / v10.1; columns 4 m flash,
  4 m head crop, 4 m corridor light, 6 m flash in `walk`, 6 m head crop) and `husk_v10_1_rags.png` (trousers,
  v10 vs v10.1, studio light).

### Clothing (v10.1)

The crew-suit remnants are a thin draped `M_ClothTorn` shell on the body pieces plus separate hanging parts; v10.1
tears the trousers (the sleeve on the right arm is unchanged, only its two strips were re-rolled).

- **Hems:** the left trouser leg is ripped away high on the hip (hem z ≈ 0.87-1.00 m, rising toward the outside of
  the hip); the right leg hangs to mid-thigh with a ragged, uneven hem (z ≈ 0.72-0.78 m). The torn edges are noisy
  (jagged tongues) and pinned while the shell is draped, so they are not smoothed away.
- **Holes:** four holes / gashes show skin: a gash on the front of the right thigh, a hole on the right buttock, a
  hole at the front just under the waistband, and a gash across the left buttock.
- **Waistband:** broken by a V-shaped gap at the back; on the right side it is rolled and bunched (part
  `cloth_roll`, a lumpy tube along the top edge, skinned from the nearest body vertices) and sits ~3 cm lower.
- **Strips:** three hanging strips, rigid to the nearest bone so they follow the legs: 17 cm on `thigh_r` (from the
  right hem), 12 cm on `thigh_l` (from the hip tear) and 10 cm on `pelvis` (at the back, by the waistband gap). They
  do not sway.
- **Pieces:** the trousers now live on `husk_body` and `husk_leg_r` only. `husk_leg_l` carries no cloth, so a
  severed left leg is bare skin.

### Skeleton (41 bones)

`root` → `pelvis` → `spine_01` → `spine_02` → `spine_03` → `neck_01` → `neck_02` → `head` → (`jaw_l`, `jaw_r`, `maw`).
Per side (`_l` = character's left, three.js +X... Blender +X): `clavicle` → `upperarm` → `lowerarm` → `lowerarm_ext` →
`hand` → `talon_{1,2,3}_01` → `talon_{1,2,3}_02`; `pelvis` → `thigh` → `calf` → `foot` → `ball`.
`pelvis` (and `maw`) carry translation keys; everything else is rotation only. `root` stays at the origin (in place).

Useful sockets / hit zones: `head` (head shot; the valves `jaw_l/_r` open in `scream` / `attack_lunge`), `spine_03`
(chest), `pelvis`, `hand_l/_r` + `talon_2_02_*` (talon tips, swipe damage), `upperarm_*` / `thigh_*` (dismember
targets; cut planes at 50 % of `upperarm`, 42 % of `thigh`, 45 % of `neck_02`).

### Animations (`husk.anim.json`)

| Clip | Duration (s) | Loop | Speed (m/s) | Notes |
|---|---|---|---|---|
| `idle` | 4.0 | yes | 0 | twitchy breathing, head tics, talon flexing |
| `walk` | 1.4 | yes | 1.1 | lurching asymmetric shamble (left leg drags); `footContacts` L [0.0, 0.896], R [0.68, 0.064] |
| `run` | 0.6333 (19 frames) | yes | 4.6 | low forward charge, arms trailing; `footContacts` |
| `attack_swipe` | 1.1 | no | 0 | two-arm overhead rake, `hitFrames` [0.47] |
| `attack_lunge` | 1.4 | no | 0 | lunge + head splits open for the bite, `hitFrames` [0.72] |
| `hit_react` | 0.5 | no | 0 | torso snaps back, head whips |
| `death` | 2.0 | no | 0 | knees buckle, collapses face-down to the left |
| `emerge` | 2.5 | no | 0 | crawls head-first out of a wall vent, drops, rises |
| `scream` | 1.8 | no | 0 | head valves peel wide open (≈62°), maw pushes forward |

`footContacts` = `[[downL, upL], [downR, upR]]` in seconds (may wrap around the loop end).

**Emerge placement:** the clip is authored against a wall plane 1.2 m *behind* the root (three.js: z = -1.2 in the
Husk's local space; the creature faces +Z). Put the root on the floor 1.2 m in front of the vent wall, facing away
from it, with the vent (0.8 x 0.6 m opening, centre ~1.0 m high) directly behind. At t = 0 the body is inside the
wall (pelvis ~0.95 m behind the wall plane); head and talons come through first, the torso slides out horizontally
at vent height (~0.7-1.3 s), drops to the floor (~1.4 s, talons plant) and rises into the stance by 2.5 s.

### Triangle budget

58.6k visible triangles (v10.1; v10 58.4k): `husk_body` 19.5k, `husk_head` 19.7k (incl. 7.6k teeth and the 0.3k eye),
`husk_arm_l` 4.2k, `husk_arm_r` 5.2k, `husk_leg_l` 4.8k, `husk_leg_r` 5.2k. Stumps 1.6k total (hidden); 60.2k with
the stumps. Cloth (`M_ClothTorn` in the GLB) 3.8k, metal 0.6k, sinew/mucus strands ≈1.9k of the totals.
v10.1 against v10: +137 triangles (+0.2 %), +781 vertices (+1.4 %). The head's skin mesh count is unchanged (fixed
decimation target); its +427 triangles are teeth, because the cut-face and valve-wall teeth are Poisson-scattered over
the head cavity, which changed shape behind the sockets. Cloth: −290 triangles, +68 vertices.

### Mask channels (Husk & Crawler)

R = Cycles AO (head interior baked with the pod open, teeth clamped ≥0.4), G = edge/convexity, B = cavity from the
sculpt SDF (creases, intercostals, wound edges) **plus painted dirt**: necrotic blotches, lividity toward the feet /
underside, filth on hands, claws and feet, filthy cloth (B ≥ 0.45). A = per-part random constant, biased dark
(Husk 0.06-0.30, Husk cloth 0.01-0.07) so the engine's variation tint darkens the necrotic skin. All Husk skin is one
value, A = 0.20, on every piece including both valves and the stump skin lips (v10.1; was 0.13-0.23 per part), so the
engine's steep bruise tint makes no step at the dismemberment cuts. Inside the face openings skin A ramps down to
0.06. Husk A is reproducible: `build_husk.stable_part_random` orders parts by centroid and seeds with a crc32 of the
object name, because `common._part_random` seeds with Python's salted `hash()` and can change between runs. Husk face
teeth keep AO ≥ 0.55 and little dirt. The socket, nose and mouth cavities, the lid and the dead eye are baked dark
(see Head, v10.1). The throat between the neck tendons carries less painted dirt (B). Crawler: skin B adds
blotches + bruise mottling + lividity on the underside, A is a dark mottle (≈0.0-0.3). Crawler bone (legs v2) is
two-state, combined with max() so the clean parts stay clean: clean ivory B ≈0.05-0.3, A 0.70-0.97; stained B → 1,
A 0.04, R × 0.55, from stain rings along each rib piece, 0.8-3.2 cm from the flesh, the fracture ends and the lowest
6 cm (claws). Cracks: B ≥ 0.95 × crack, R × 0.25. Break pits and marrow: R × 0.05, so the engine's `cavityOcc`
turns that gore near black. Dried-blood rings on the shafts are `M_Gore` faces with R 0.22 and B ≥ 0.5: a darker,
rougher crust, not a wet gloss.

---------------------------------------------------------------------------------------------------------------------

## Crawler

A mutilated human torso carried prone, lengthwise, torn waist forward, walking on its own ribs. On top: the back —
spine furrow with vertebrae under taut skin, shoulder blades (scapular spine, acromion), trapezius; at the rear the
torn neck stump (cervical vertebra), the right arm torn off at the shoulder, the left upper arm hanging as a stump with
the humerus splintered through its end. Underneath: the chest split along the sternum, the sternum halves peeled
outward, broken short ribs hanging, viscera sagging out with sinew strands across the gap, clavicle stumps. The head is
sunk into the belly at the front, facing forward: brow ridge, nose bridge and nostrils, an empty left socket with a
shrivelled eye, a sunken right lid, blunt human teeth, jaw dislocated and hanging (left side lower). Gut tubes hang
under the face (`M_Gore`). The skin is folded, creased, scarred and stretch-marked everywhere, with ~24 sores, ulcers,
stretch tears and flayed patches (raised rim, `M_Flesh` / `M_Gore` pit).

Six legs, each a rib pulled out of the split chest: thick and muscle-wrapped at the root (`M_Flesh`, frayed bloody cuff,
tendon strips), then bare rib bone snapped twice into three pieces, ending in a hooked claw. Every leg differs
(length 0.88-1.12, bow, hook); `leg_mr` is also broken mid-shaft and held together by sinew.

**Rib-legs v2** (built so they read at 2-4 m under a camera light; in v1 they read as smooth round tubes):
- Each bone piece is a `SweptBone` (`creature_crawler.py`): a true rib cross-section swept along a centreline. The
  section is flat, about 2.7 : 1 (4.3-4.9 cm wide x 1.4-1.8 cm thick on the first two pieces), with a sharp lower
  border, a rounded crest on the outer face and a costal groove. The width varies ±9 % along the shaft, and each piece
  twists 0.45-1.5 rad.
- Every leg bows differently: in-plane and out-of-plane bows, S-curves, and a kink on 50-60 % of the pieces.
- The third piece tapers from 3.9 cm to 2.1 cm wide into a swept claw (2.2 cm → 2 mm) that twists into the hook plane.
- At each snap point the ends are jagged, slanted and toothed, and flare up to 28 % wider. Each end has a marrow
  cavity and 3-4 splinters (3.6-6.2 cm long) sticking out.
- The ends are hinged by a lumpy gristle knot (radius 2.8-4.1 cm): a sleeve 1.15-1.35x that radius, 4-5 lumps, torn
  ligament cords and dark clotted patches. A dark pit gapes on the knot's outer side; it is `M_Gore` with a near-zero
  Mask R.
- Cracks run along and across the shafts, 1.6-2.5 mm half-width and 3-6 mm deep, so the Mask cavity catches them.
- Tendons lie on the bone faces, and sinew cords cross each gap.
- Blood (`M_Gore`) runs 6-28 mm out from the flesh along the shaft in fingers. Dried-blood rings, 2-4 cm wide, are
  `M_Gore` faces with a matte Mask. The rest is ivory `M_Bone` with the two-state stain Mask (see Mask channels).

Footprint ≈1.18 m wide x 1.02 m long x 0.55 m tall (Blender bbox incl. claws). One skinned mesh `crawler_body`
(43.9k tris; materials `M_SkinDead`, `M_Flesh`, `M_Gore`, `M_Bone`, `M_Teeth`) under armature `crawler_rig`.

Triangle budget: 43,866, against 39,382 for v1 (+4,484, +11.4 %; the cap is +15 % = 45,289).
- Legs (triangles whose dominant joint is a `leg_*` bone): 17,404, was 12,406.
- Body: 26,462, was 26,976.
- By material: `M_Bone` 6,462, `M_Gore` 7,365, `M_Flesh` 11,302, `M_SkinDead` 17,267, `M_Teeth` 1,470.

Decimation runs in two passes (`build_crawler.sculpt`, `creature_mesh.decimate(protect=…)`), so the legs keep their
own budget:
1. The body goes down to `tris − leg_tris` with the leg region protected.
2. The legs go down to `--leg-tris` with the body protected.

The leg region is within 3 mm of `REFS['leg_all']`. Blender's Decimate vertex-group protection is all-or-nothing:
any factor above 0 freezes the group.

### Skeleton (36 bones)

`root` → `pelvis` (body centre, z 0.39 m, carries translation keys) → `spine_01` (abdomen / front) → `head` → `jaw`;
`pelvis` → `spine_02` (chest) → `spine_03` (shoulders) → `neck_01` (neck stump);
`spine_01` → `tendril_{1,2}_01` → `tendril_{1,2}_02` (dangling gut tubes, secondary motion);
legs `leg_{fl,fr,ml,mr,bl,br}_1` (the rib) → `_2` → `_3` → `_tip` (claw). `leg_f*_1` parent `pelvis`, `leg_m*_1`
parent `spine_02`, `leg_b*_1` parent `spine_03`. `l` = character's left (Blender +X).

**Leg tips for engine IK:** in the rest pose every `leg_*_tip` bone runs from the claw base (4.5 cm up) to the
contact point; its **tail lies on the floor plane** (y = 0). Rest contacts (three.js x, z): fl (+0.43, +0.41),
fr (-0.40, +0.38), ml (+0.54, -0.01), mr (-0.46, -0.03), bl (+0.40, -0.53), br (-0.43, -0.57) — asymmetric on
purpose. `leg_*_1` (rib) is the root of each chain, `_2` and `_3` form a two-bone IK pair to the claw base.

### Animations (`crawler.anim.json`)

| Clip | Duration (s) | Loop | Speed (m/s) | Notes |
|---|---|---|---|---|
| `idle` | 3.0 | yes | 0 | breathing chest, jaw working, head tic, single-leg twitches (fr, bl, ml), gut sway |
| `crawl` | 0.3333 (10 frames) | yes | 3.2 | alternating tripod skitter, **duty 0.3** (short airborne moment between tripods, body lowest at mid-stance): tripod A = fl, mr, bl (phase 0), B = fr, ml, br (phase 0.5) — stored as `gait`, `duty`, `legPhase`. Planted claws move backward at exactly 3.2 m/s in root space (checked at build: 0.000 m/s error, 0 mm IK error); front-pair stance is centred 5 cm behind the rest contact, back pair 5 cm ahead (reach). |
| `attack_leap` | 1.0 | no | 0 | crouch 0-0.31 s (front legs rear up), launch, airborne 0.36-0.80 s, land; `hitFrames` [0.62] (jaw snaps), `leapDistance` 3.0, `airborne` [0.36, 0.80]. In place: the root stays, the height arc (+0.30 m peak at 0.55 s) is in the `pelvis` translation; the game moves the root 3 m forward during `airborne`. |
| `hit_react` | 0.4667 | no | 0 | body jolts back and rolls, head whips, two legs flinch |
| `death` | 1.6 | no | 0 | shudder, legs buckle and splay, body drops, then the legs curl up over the body |

Build-time checks (`build_crawler.py` log): max IK error per clip, crawl stance-foot velocity vs 3.2 m/s, lowest
skinned vertex per clip (floor penetration). Export is atomic: the GLB is written to a hidden temp file, validated
(all clips present, skin, triangle count) and moved into place with `os.replace`, then the anim.json the same way
(`tools/blender/creature_publish.py`, also used by `build_husk.py`).

## Previewing

- Cycles stills: generated by the build scripts / scratch render scripts into `previews/creatures/`.
- In-engine: `node tools/shots/shoot.mjs --url "http://localhost:5173/viewer.html?model=/assets/models/husk.glb&anim=walk&t=0.4&light=flashlight&hide=stump&shot=1" --out previews/creatures/x.png`
- Crawler rib-legs v2 before/after: `previews/creatures/crawler_legs_v2_compare_{2m,4m,close}.png` (after-only full
  frames `crawler_legs_v2_after_*.png`). Viewer `light=flashlight`, `fov=55`, `anim=idle&t=1.0`, `wet=0.35`, target
  (0, 0.22, 0); 2 m `cam=0.87,1.55,1.245&exposure=0.22`, 4 m `cam=2.17,1.55,3.10&exposure=0.8`, close
  `fov=40&cam=0.95,0.95,0.95&target=0.25,0.2,0.15&exposure=0.22`.

**Dev-server note:** with `public/assets/**` ignored by the Vite watcher, files created after the server started were briefly answered with `index.html` (fixed by the lead ~08:00). If a newly generated GLB/texture renders black or fails to load, check `curl -s localhost:5173/assets/models/x.glb | head -c 4` prints `glTF`.

### Known limitations (current)

- Skin base brightness comes from the engine `M_SkinDead` recipe; the Mask (B dirt, dark A) darkens/mottles it but under
  a close flashlight the skin can still read pale.
- Husk cloth is a thin draped shell + hanging strips (no simulation, no cloth bones). The three trouser strips are
  rigid to `thigh_r` / `thigh_l` / `pelvis`, so they follow the legs but do not sway. The two sleeve strips still lag
  toward the parent bone. The rolled waistband (`cloth_roll`) is a lumpy tube: from the side, close up, it reads as a
  separate dark band on the right hip.
- Mucus webs inside the Husk head and the Crawler's sinew strands are linear-blend skinned: they stretch straight
  rather than sag when the pod opens / legs move.
- Husk death ends lying on the floor; Crawler death ends dropped on its belly with the legs curled up over the body. No ragdoll hand-off pose.
- Crawler `crawl` is authored at 3.2 m/s with ±0.16 m stance stroke per leg (duty 0.3); at very different speeds scale
  the playback rate or let the engine leg IK re-plant the tips.
- Under the viewer's `flashlight` preset the creature skin and bone still read pale (the Mask darkens via grime, but
  the base albedo comes from the `M_SkinDead` / `M_Bone` recipes).
- With the engine's triplanar `M_SkinDead` (v10.1) the UV-island patches (throat oval, shoulder chips) are gone. The
  crisp mauve / purple spots that remain on the head and body are the skin texture's own sores and lividity, which
  `texContrast` 2.2 makes sharper. They do not come from the Mask: skin A is a constant 0.20 and only grades smoothly
  inside the face openings. They do not come from the geometry either.
- Crawler bone under a camera-mounted light: Mask grime on `M_Bone` moves the bone by only ~1.4x in the flashlight
  (measured in the viewer, fully stained against fully clean), against ~2x under the studio light. The coaxial
  specular does not depend on albedo, and `cavityOcc` is not on the Bone recipe. That is why the leg stain rings are
  `M_Gore` faces, not Mask grime alone.
- The viewer's `flashlight` preset (140 at exposure 0.8) is ~3-4x brighter on the subject than the game's flashlight
  in r56. Exposure 0.22 matches the r56 body brightness at 2 m; the leg v2 previews use it.
- Under a camera-mounted light the face openings cannot go fully black from the Mask alone: the engine's grime floor is
  ~40 % of the albedo and wet specular is not occluded. The sockets read dark mainly through their funnel shape. In
  the overexposed close `flashlight` preview (~2.3 m) the lid reads pale and the dead eye shows a thin light crescent;
  at 4-6 m both are dark.
