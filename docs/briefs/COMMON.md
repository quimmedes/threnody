# Common rules for all asset agents (read fully)

Project: /home/user/game — THRENODY, an original third-person sci-fi survival-horror game (three.js r187 WebGPU + TSL).
Read docs/DESIGN.md first: it is the binding contract (art direction, originality rule, units, axes, export
settings, vertex-color Mask semantics, UV density, material names, rig/bone names, animation names, budgets).

Quality bar: modern AAA (think the material/geometry density of a 2023 current-gen horror game). "Primitive-looking"
geometry is a failure: every hard edge beveled, real thickness on plates, panel seams, bolts/rivets, cables, wear.
Organic forms must read as anatomy, not blobs. Iterate: render -> look at the image (Read tool on the PNG) ->
fix -> repeat, until it genuinely looks production quality. Take the time you need.

Tools
- Blender 5.3 python module: `python3 your_script.py` with `import bpy` (no GUI, no EEVEE/Workbench: no GPU).
  Cycles CPU works (bakes, preview renders). Shared helpers: tools/blender/common.py (import it; do NOT edit it —
  copy/extend helpers inside your own scripts instead). It provides reset_scene, mat/assign/add_material_slot,
  bevel/apply_all/join/shade_smooth/weighted_normals, uv_meters (1 UV unit = 1 m box projection),
  bake_mask (vertex color 'Mask': R=AO Cycles bake, G=edge, B=cavity, A=per-part random), export_glb, preview_render.
- numpy, scipy, scikit-image (marching cubes etc.), Pillow are installed. ffmpeg available.
- In-engine check (the REAL look with game materials/lighting/post): dev server http://localhost:5173 (if down:
  `bash tools/devserver.sh`). Screenshot:
  `node tools/shots/shoot.mjs --url "http://localhost:5173/viewer.html?model=/assets/models/X.glb&shot=1&frames=6&cam=2,1.6,3&target=0,1,0" --out previews/<you>/x.png --w 960 --h 540 --quiet`
  Viewer params: anim=<clip name>, t=<seconds> (pose at time), rot=<deg>, light=studio|flashlight|corridor|bright,
  floor=0|1, fog=0|1, quality=low|medium|high, hide=<regex of node names>, fov=35. CPU rendering: 15–80 s per shot;
  use --w 640 --h 360 and quality=medium for quick checks. Cycles previews (common.preview_render) are faster for
  pure modeling iterations; use the viewer to validate final look, scale and animation.
- 4 CPU cores are shared with ~6 other agents: keep Cycles samples modest (AO bake 16–32 samples is plenty), avoid
  leaving background processes running, never kill processes you did not start, never restart the dev server if it
  responds.

Ownership: only create/modify files listed as yours in your brief. Put previews in previews/<your-area>/.
Write a short doc of what you produced in docs/assets/<your-area>.md (node names, sockets, animation table with
durations/speeds/loop flags, known limitations). Deterministic generators (fixed seeds), re-runnable end-to-end.
Originality: do not reproduce designs from existing games/films (see DESIGN.md). No downloaded assets/fonts/images.
When done, reply with: files produced, triangle counts, what you verified visually, remaining weaknesses.
