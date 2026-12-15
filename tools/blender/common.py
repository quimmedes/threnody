"""Shared Blender (bpy 5.3) helpers for THRENODY asset generation.

Conventions: see docs/DESIGN.md §3. Import from your generator script:

    import sys, os; sys.path.insert(0, os.path.dirname(__file__))
    from common import *

Main helpers
- reset_scene()                         empty factory scene, metric units
- mat(name)                             get/create a material named exactly `name` (e.g. 'M_PaintedSteel')
- assign(obj, name)                     assign material to whole object
- bevel(obj, width, segments, ...)      add bevel modifier (angle-limited) — use generously
- apply_all(obj)                        apply all modifiers
- uv_meters(obj)                        cube-project UV0 at 1 UV unit = 1 m (world-scale)
- bake_mask(objs, ao_samples=16, ...)   bake vertex color 'Mask' (R=AO via Cycles, G=edge, B=cavity, A=per-part random)
- export_glb(path, objs=None, anim=False)
- preview_render(path, cam_loc, target, res=(960,540), samples=24, lights='studio')  Cycles CPU preview
"""
import bpy, bmesh, math, os, random, zlib
from mathutils import Vector, Matrix, Euler
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODELS = os.path.join(ROOT, 'public', 'assets', 'models')
PREVIEWS = os.path.join(ROOT, 'previews')


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 1.0
    sc.render.fps = 30
    return sc


# ------------------------------------------------------------------------------------------ materials
_PREVIEW_COLORS = {
    'M_PaintedSteel': (0.20, 0.215, 0.19, 1), 'M_PaintedSteelHazard': (0.55, 0.4, 0.05, 1), 'M_PaintedSteelRed': (0.3, 0.05, 0.04, 1),
    'M_BareSteel': (0.55, 0.55, 0.53, 1), 'M_DarkSteel': (0.12, 0.12, 0.115, 1), 'M_RustySteel': (0.3, 0.13, 0.06, 1),
    'M_Chrome': (0.8, 0.8, 0.8, 1), 'M_Grate': (0.3, 0.3, 0.28, 1), 'M_DiamondPlate': (0.4, 0.4, 0.38, 1), 'M_Rubber': (0.02, 0.02, 0.02, 1),
    'M_Plastic': (0.04, 0.045, 0.04, 1), 'M_Glass': (0.05, 0.06, 0.06, 1), 'M_ArmorPlate': (0.13, 0.14, 0.125, 1),
    'M_ArmorAccent': (0.42, 0.13, 0.03, 1), 'M_ArmorMetal': (0.3, 0.3, 0.29, 1), 'M_SuitFabric': (0.03, 0.032, 0.03, 1),
    'M_SkinDead': (0.36, 0.38, 0.4, 1), 'M_Flesh': (0.32, 0.05, 0.04, 1), 'M_Bone': (0.62, 0.56, 0.44, 1), 'M_Teeth': (0.7, 0.66, 0.55, 1),
    'M_Gore': (0.18, 0.015, 0.012, 1), 'M_ClothTorn': (0.09, 0.1, 0.095, 1), 'M_GunMetal': (0.22, 0.22, 0.21, 1),
    'M_GunPaint': (0.12, 0.11, 0.09, 1), 'M_GunGrip': (0.03, 0.03, 0.03, 1),
}
_EMISSIVE = {'M_EmissiveWhite': (1, 0.97, 0.92), 'M_EmissiveCyan': (0.21, 0.91, 1.0), 'M_EmissiveRed': (1, 0.07, 0.04),
             'M_EmissiveAmber': (1, 0.55, 0.15), 'M_SpineLight': (0.21, 0.91, 1.0), 'M_GunGlow': (1, 0.45, 0.08),
             'M_Visor': (1, 0.86, 0.62), 'M_ScreenDisplay': (0.35, 0.85, 0.75)}
_METAL = {'M_BareSteel', 'M_DarkSteel', 'M_Chrome', 'M_Grate', 'M_DiamondPlate', 'M_ArmorMetal', 'M_GunMetal', 'M_RustySteel'}


def mat(name):
    """Get or create material `name`. Preview shading only (engine replaces it by name)."""
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if name in _EMISSIVE:
        c = _EMISSIVE[name]
        bsdf.inputs['Base Color'].default_value = (0.02, 0.02, 0.02, 1)
        bsdf.inputs['Emission Color'].default_value = (*c, 1)
        bsdf.inputs['Emission Strength'].default_value = 8.0
    else:
        bsdf.inputs['Base Color'].default_value = _PREVIEW_COLORS.get(name, (0.3, 0.3, 0.3, 1))
        bsdf.inputs['Metallic'].default_value = 1.0 if name in _METAL else 0.0
        bsdf.inputs['Roughness'].default_value = 0.45 if name in _METAL else 0.6
    return m


def assign(obj, name):
    obj.data.materials.clear()
    obj.data.materials.append(mat(name))
    return obj


def add_material_slot(obj, name):
    m = mat(name)
    for i, s in enumerate(obj.data.materials):
        if s and s.name == name: return i
    obj.data.materials.append(m)
    return len(obj.data.materials) - 1


# ------------------------------------------------------------------------------------------ modeling
def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_from_bmesh(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    obj = bpy.data.objects.new(name, me)
    return link(obj)


def activate(obj):
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


def bevel(obj, width=0.004, segments=2, angle=30, limit='ANGLE', profile=0.7, harden=True):
    m = obj.modifiers.new('Bevel', 'BEVEL')
    m.width = width; m.segments = segments; m.limit_method = limit
    m.angle_limit = math.radians(angle); m.profile = profile
    m.harden_normals = harden; m.use_clamp_overlap = True
    return m


def weighted_normals(obj):
    m = obj.modifiers.new('WN', 'WEIGHTED_NORMAL'); m.keep_sharp = True
    return m


def apply_all(obj):
    activate(obj)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = obj.data
    obj.modifiers.clear()
    obj.data = me
    if old.users == 0: bpy.data.meshes.remove(old)
    return obj


def join(objs, name=None):
    objs = [o for o in objs if o]
    activate(objs[0])
    for o in objs[1:]: o.select_set(True)
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    if name: o.name = name; o.data.name = name
    return o


def shade_smooth(obj, auto_angle=35):
    for p in obj.data.polygons: p.use_smooth = True
    try:
        activate(obj)
        bpy.ops.object.shade_auto_smooth(angle=math.radians(auto_angle))
    except Exception:
        pass
    return obj


def uv_meters(obj, scale=1.0):
    """Box-project UV0 so 1 UV unit == 1 meter (object scale applied). Keeps existing seams irrelevant."""
    me = obj.data
    if not me.uv_layers: me.uv_layers.new(name='UVMap')
    uv = me.uv_layers.active.data
    mw = obj.matrix_world
    for p in me.polygons:
        n = (mw.to_3x3() @ p.normal).normalized()
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            v = mw @ me.vertices[me.loops[li].vertex_index].co
            if ax == 0: u, w = v.y * (1 if n.x > 0 else -1), v.z
            elif ax == 1: u, w = v.x * (-1 if n.y > 0 else 1), v.z
            else: u, w = v.x, v.y * (1 if n.z > 0 else -1)
            uv[li].uv = (u * scale, w * scale)
    return obj


# ------------------------------------------------------------------------------------------ masks
def _ensure_mask(obj):
    me = obj.data
    ca = me.color_attributes.get('Mask')
    if ca is None:
        ca = me.color_attributes.new('Mask', 'FLOAT_COLOR', 'POINT')
    me.color_attributes.active_color = ca
    try: me.color_attributes.render_color_index = me.color_attributes.find('Mask')
    except Exception: pass
    return ca


def compute_curvature(obj, edge_scale=1.0, cavity_scale=1.0, blur_iters=2):
    """Per-vertex convexity/concavity from neighbor normals (like Dirty Vertex Colors). Returns (edge, cavity) arrays."""
    me = obj.data
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bm.normal_update()
    n = len(bm.verts)
    curv = np.zeros(n)
    for v in bm.verts:
        if not v.link_edges: continue
        acc = 0.0
        for e in v.link_edges:
            o = e.other_vert(v)
            d = (o.co - v.co)
            L = d.length
            if L < 1e-9: continue
            acc += -(v.normal.dot(d) / L)  # >0 convex, <0 concave
        curv[v.index] = acc / len(v.link_edges)
    adj = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
    bm.free()
    for _ in range(blur_iters):
        c2 = curv.copy()
        for i, a in enumerate(adj):
            if a: c2[i] = 0.5 * curv[i] + 0.5 * np.mean(curv[a])
        curv = c2
    edge = np.clip(curv * 4.0 * edge_scale, 0, 1)
    cav = np.clip(-curv * 4.0 * cavity_scale, 0, 1)
    return edge, cav


def _part_random(obj, seed=0):
    """Random value per connected component (loose part)."""
    me = obj.data
    n = len(me.vertices)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for e in me.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        if a != b: parent[a] = b
    # zlib.crc32, not hash(): str hashing is salted per process, so Mask A changed on every build
    rng = random.Random(zlib.crc32(f'{obj.name}|{seed}'.encode()))
    vals = {}
    out = np.zeros(n)
    for i in range(n):
        r = find(i)
        if r not in vals: vals[r] = rng.random()
        out[i] = vals[r]
    return out


def bake_mask(objs, ao_samples=16, ao_distance=0.6, edge_scale=1.0, cavity_scale=1.0, use_cycles_ao=True, part_random=True):
    """Write vertex color 'Mask' (RGBA). R = AO (Cycles bake to color attribute), G = edge, B = cavity, A = per-part random.
    Objects should have modifiers applied. All objs are considered as occluders for each other."""
    objs = [o for o in objs if o.type == 'MESH']
    sc = bpy.context.scene
    ao = {}
    if use_cycles_ao:
        sc.render.engine = 'CYCLES'
        sc.cycles.device = 'CPU'
        sc.cycles.samples = ao_samples
        sc.render.bake.target = 'VERTEX_COLORS'
        sc.render.bake.use_selected_to_active = False
        if sc.world is None: sc.world = bpy.data.worlds.new('World')
        sc.world.light_settings.distance = ao_distance
        for o in objs:
            ca = _ensure_mask(o)
            activate(o)
            if not o.data.materials: assign(o, 'M_PaintedSteel')
            try:
                bpy.ops.object.bake(type='AO', target='VERTEX_COLORS')
                vals = np.zeros(len(o.data.vertices) * 4, dtype=np.float32)
                ca.data.foreach_get('color', vals)
                ao[o.name] = vals.reshape(-1, 4)[:, 0].copy()
            except Exception as ex:
                print('AO bake failed for', o.name, ex)
                ao[o.name] = np.ones(len(o.data.vertices))
    for o in objs:
        ca = _ensure_mask(o)
        n = len(o.data.vertices)
        edge, cav = compute_curvature(o, edge_scale, cavity_scale)
        r = ao.get(o.name, np.ones(n))
        a = _part_random(o) if part_random else np.full(n, 0.5)
        if ca.domain != 'POINT':
            # convert per-vertex data to corners
            pass
        col = np.stack([r, edge, cav, a], axis=1).astype(np.float32)
        if ca.domain == 'POINT':
            ca.data.foreach_set('color', col.ravel())
        else:
            loops = np.zeros(len(o.data.loops), dtype=np.int64)
            o.data.loops.foreach_get('vertex_index', loops)
            ca.data.foreach_set('color', col[loops].ravel())
    return objs


# ------------------------------------------------------------------------------------------ export
def export_glb(path, objs=None, anim=False, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for o in bpy.context.selected_objects: o.select_set(False)
    if objs:
        for o in objs: o.select_set(True)
    kw = dict(filepath=path, export_format='GLB', use_selection=bool(objs), export_apply=True, export_yup=True,
              export_vertex_color='NAME', export_vertex_color_name='Mask', export_all_vertex_colors=False,
              export_active_vertex_color_when_no_material=True,
              export_normals=True, export_tangents=False, export_materials='EXPORT', export_image_format='NONE',
              export_animations=anim, export_skins=True, export_morph=False, export_cameras=False, export_lights=False,
              export_extras=True)
    if anim:
        kw.update(export_force_sampling=True, export_optimize_animation_size=True, export_animation_mode='ACTIONS',
                  export_frame_step=1, export_def_bones=True)
    if extra: kw.update(extra)
    bpy.ops.export_scene.gltf(**kw)
    print('exported', path, os.path.getsize(path) // 1024, 'KB')


# ------------------------------------------------------------------------------------------ preview
def preview_render(path, cam_loc, target=(0, 0, 1), res=(960, 540), samples=24, lens=50, lights='studio', world=0.03):
    """Quick Cycles CPU preview (materials use preview colors). Engine look differs — also check viewer.html."""
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.film_transparent = False
    sc.view_settings.view_transform = 'AgX'
    if sc.world is None: sc.world = bpy.data.worlds.new('World')
    sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs['Color'].default_value = (world, world, world * 1.05, 1)
    cam = bpy.data.objects.get('_PreviewCam')
    if cam is None:
        cam = bpy.data.objects.new('_PreviewCam', bpy.data.cameras.new('_PreviewCam')); link(cam)
    cam.data.lens = lens
    cam.location = Vector(cam_loc)
    d = Vector(target) - Vector(cam_loc)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    made = []
    if lights == 'studio':
        for nm, loc, e, size in [('_Key', (-3, -4, 5), 900, 2), ('_Rim', (3, 4, 3.5), 600, 1.5), ('_Fill', (4, -3, 1.5), 120, 3)]:
            if bpy.data.objects.get(nm): continue
            L = bpy.data.lights.new(nm, 'AREA'); L.energy = e; L.size = size
            lo = bpy.data.objects.new(nm, L); link(lo); lo.location = loc
            lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); made.append(lo)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    for lo in made: bpy.data.objects.remove(lo)
    print('preview', path)
