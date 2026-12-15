"""Render Cycles previews of the exported engineer.glb (imports the GLB, so it checks the real deliverable).
Usage: python3 tools/blender/engineer_preview.py <out_prefix> [clip:time ...] [--views front,side,back,34] [--res 640x800]
       [--cam x,y,z --target x,y,z --lens 50]
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from mathutils import Vector
import common as CM

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
out = args[0]
poses = [a for a in args[1:] if ':' in a and not a.startswith('--')]
opt = {}
i = 1
while i < len(args):
    if args[i].startswith('--'):
        opt[args[i][2:]] = args[i + 1] if i + 1 < len(args) else ''
        i += 2
    else:
        i += 1
views = opt.get('views', 'front,side,back,34').split(',')
res = tuple(int(x) for x in opt.get('res', '600x760').split('x'))
samples = int(opt.get('samples', '20'))
model = opt.get('model', os.path.join(CM.MODELS, 'engineer.glb'))

CM.reset_scene()
bpy.ops.import_scene.gltf(filepath=model)
arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
# preview colours: brighten a bit for readability
COL = {'M_ArmorPlate': (0.30, 0.31, 0.27), 'M_ArmorAccent': (0.55, 0.20, 0.05), 'M_ArmorMetal': (0.45, 0.45, 0.44),
       'M_SuitFabric': (0.06, 0.065, 0.06), 'M_Rubber': (0.03, 0.03, 0.03), 'M_GunPaint': (0.25, 0.22, 0.16),
       'M_GunMetal': (0.35, 0.35, 0.34), 'M_GunGrip': (0.04, 0.04, 0.04), 'M_Plastic': (0.06, 0.065, 0.06)}
for m in bpy.data.materials:
    base = m.name.split('.')[0]
    if m.node_tree is None: continue
    bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None: continue
    for inp in bsdf.inputs:
        for l in list(inp.links): m.node_tree.links.remove(l)
    if base in COL:
        bsdf.inputs['Base Color'].default_value = (*COL[base], 1)
        bsdf.inputs['Roughness'].default_value = 0.5
        bsdf.inputs['Metallic'].default_value = 0.85 if base in ('M_ArmorMetal', 'M_GunMetal') else 0.0
    if base in ('M_SpineLight', 'M_EmissiveWhite', 'M_Visor', 'M_GunGlow', 'M_EmissiveRed', 'M_ScreenDisplay'):
        c = {'M_SpineLight': (0.2, 0.9, 1), 'M_EmissiveWhite': (1, 0.97, 0.9), 'M_Visor': (1, 0.85, 0.6),
             'M_GunGlow': (1, 0.5, 0.1), 'M_EmissiveRed': (1, 0.05, 0.03), 'M_ScreenDisplay': (0.3, 0.9, 0.7)}[base]
        bsdf.inputs['Emission Color'].default_value = (*c, 1)
        bsdf.inputs['Emission Strength'].default_value = 6.0 if base != 'M_Visor' else 2.0
        bsdf.inputs['Base Color'].default_value = (0.02, 0.02, 0.02, 1)
# floor
bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, 0))
fl = bpy.context.active_object; fl.name = '_floor'
fm = bpy.data.materials.new('_floor')
fm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.18, 0.18, 0.18, 1)
fl.data.materials.append(fm)

sc = bpy.context.scene
VIEWS = {
    'front': ((0.0, -4.6, 1.05), (0, 0, 0.95)), 'back': ((0.0, 4.6, 1.15), (0, 0, 0.98)),
    'side': ((4.6, -0.05, 1.05), (0, 0, 0.95)), 'side_r': ((-4.6, -0.05, 1.05), (0, 0, 0.95)),
    '34': ((-2.9, -3.4, 1.55), (0, 0, 0.95)), '34l': ((2.9, -3.4, 1.55), (0, 0, 0.95)),
    '34back': ((2.6, 3.5, 1.7), (0, 0, 1.0)),
    'head': ((-0.45, -0.85, 1.85), (0, -0.02, 1.74)), 'headside': ((0.95, -0.25, 1.80), (0, 0.0, 1.74)),
    'spine': ((0.55, 1.05, 1.45), (0, 0.15, 1.30)), 'hands': ((-0.55, -1.1, 1.35), (-0.05, -0.30, 1.20)),
    'gun': ((-0.9, -0.6, 1.45), (-0.1, -0.35, 1.25)), 'feet': ((-0.6, -1.1, 0.35), (0, -0.05, 0.12)),
}


def set_pose(clip, t):
    if arm is None: return
    act = bpy.data.actions.get(clip)
    if act is None:
        cands = [a for a in bpy.data.actions if a.name.startswith(clip)]
        act = cands[0] if cands else None
    if act is None:
        print('no action', clip, [a.name for a in bpy.data.actions]); return
    arm.animation_data_create()
    arm.animation_data.action = act
    try:
        if act.slots: arm.animation_data.action_slot = act.slots[0]
    except Exception: pass
    sc.frame_set(int(round(t * 30)))


def clear_pose():
    if arm is None: return
    if arm.animation_data: arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0); pb.rotation_euler = (0, 0, 0); pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


lens = float(opt.get('lens', '50'))
jobs = poses if poses else ['rest:0']
for pj in jobs:
    clip, t = pj.split(':')
    if clip != 'rest':
        set_pose(clip, float(t))
    else:
        clear_pose()
    for v in views:
        if v == 'custom':
            cam = tuple(float(x) for x in opt['cam'].split(',')); tg = tuple(float(x) for x in opt['target'].split(','))
        else:
            cam, tg = VIEWS[v]
        fn = f'{out}_{clip}{t if clip != "rest" else ""}_{v}.png'
        CM.preview_render(fn, cam, tg, res=res, samples=samples, lens=lens if v in VIEWS and v not in ('head', 'headside', 'spine', 'hands', 'gun', 'feet') else (float(opt.get('lens', '50')) if v == 'custom' else 50))
