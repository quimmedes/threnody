"""QA preview renders for machinery GLBs (owned by the machinery agent).

Imports an EXPORTED glb (validates what ships: names, hierarchy, pivots), poses joints by node name using
three.js Euler semantics, aims hydraulic pistons exactly like the engine should (see docs/assets/machinery.md),
applies Mask-aware preview materials (AO/edge-wear/cavity/hazard stripes, approximating the engine shader) and
renders with Cycles CPU.

    python3 tools/blender/mach_preview.py --glb public/assets/models/mech_arm.glb --spec '<json list of shots>'
    shot = {"out": "previews/machinery/x.png", "cam": [x,y,z], "target": [x,y,z], "lens": 35,
            "pose": {"arm_shoulder": [20,0,0], ...}  (degrees, three.js rotation.x/y/z of that node),
            "only": "<regex of top-level nodes to show>", "res": [960,540], "samples": 24,
            "ground": true, "human": [x,y], "light": "hall"|"studio"|"top", "offset": {"node":[x,y,z]},
            "move": {"child_node": [dx,dy,dz]}  (three.js local position delta, e.g. door slides / press ram)
            "wall": y  (vertical backdrop plane at Blender y, for wall-mounted pieces)
            "scale": {"child_node": [sx,sy,sz]} (three.js local scale, e.g. gantry_cables stretched to the hook) }
    cam/target/human/offset use BLENDER coordinates (Z up, -Y = three.js +Z forward).
"""
import sys, os, math, json, re, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from mathutils import Vector, Matrix, Euler, Quaternion
import common as C

V = Vector
ROOT = C.ROOT


# ------------------------------------------------------------------------------------ node-math helper
class NB:
    def __init__(self, m):
        m.use_nodes = True
        self.nt = m.node_tree; self.N = self.nt.nodes; self.L = self.nt.links
        self.N.clear()

    def new(self, t, **kw):
        n = self.N.new(t)
        for k, v in kw.items(): setattr(n, k, v)
        return n

    def _in(self, sock, val):
        if hasattr(val, 'is_output'): self.L.new(val, sock)
        else: sock.default_value = val

    def math(self, op, a, b=0.0, clamp=False):
        n = self.new('ShaderNodeMath', operation=op, use_clamp=clamp)
        self._in(n.inputs[0], a); self._in(n.inputs[1], b)
        return n.outputs[0]

    def vmath(self, op, a, b=(0, 0, 0)):
        n = self.new('ShaderNodeVectorMath', operation=op)
        self._in(n.inputs[0], a)
        if op == 'SCALE': self._in(n.inputs['Scale'], b)
        else: self._in(n.inputs[1], b)
        return n.outputs[0]

    def mix(self, a, b, t):  # a + (b-a)*t   (vectors)
        return self.vmath('ADD', a, self.vmath('SCALE', self.vmath('SUBTRACT', b, a), t))

    def fmix(self, a, b, t):
        return self.math('ADD', a, self.math('MULTIPLY', self.math('SUBTRACT', b, a), t))

    def smooth(self, x, lo, hi):
        n = self.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', clamp=True)
        self._in(n.inputs['Value'], x); n.inputs['From Min'].default_value = lo; n.inputs['From Max'].default_value = hi
        return n.outputs['Result']


TINTS = {
    'PaintedSteel': ((0.20, 0.215, 0.19), 'painted'), 'PaintedSteelHazard': ((0.52, 0.38, 0.05), 'hazard'),
    'PaintedSteelRed': ((0.26, 0.05, 0.035), 'painted'), 'BareSteel': ((0.56, 0.56, 0.54), 'metal'),
    'DarkSteel': ((0.16, 0.16, 0.155), 'metal'), 'RustySteel': ((0.30, 0.13, 0.06), 'rust'),
    'Chrome': ((0.8, 0.8, 0.78), 'chrome'), 'Grate': ((0.32, 0.32, 0.30), 'metal'),
    'DiamondPlate': ((0.42, 0.42, 0.40), 'metal'), 'Rubber': ((0.028, 0.028, 0.027), 'rubber'),
    'Plastic': ((0.045, 0.048, 0.045), 'plastic'), 'Glass': ((0.04, 0.05, 0.05), 'glass'),
    'EmissiveWhite': ((1.0, 0.97, 0.92), 'emit'), 'EmissiveCyan': ((0.21, 0.91, 1.0), 'emit'),
    'EmissiveRed': ((1.0, 0.07, 0.04), 'emit'), 'EmissiveAmber': ((1.0, 0.55, 0.15), 'emit'),
    'ScreenDisplay': ((0.35, 0.85, 0.75), 'screen'), 'GunGlow': ((1.0, 0.45, 0.08), 'emit'),
    'ArmorAccent': ((0.42, 0.13, 0.03), 'painted'), 'Molten': ((1.0, 0.33, 0.06), 'emit'),
}


DEBUG = None   # 'ao' | 'edge' | 'cav' : show one Mask channel as grey (QA of the bake)


def preview_material(m, mask_name):
    base = re.sub(r'\.\d+$', '', m.name).replace('M_', '')
    tint, kind = TINTS.get(base, ((0.3, 0.3, 0.3), 'painted'))
    nb = NB(m)
    out = nb.new('ShaderNodeOutputMaterial')
    bsdf = nb.new('ShaderNodeBsdfPrincipled')
    nb.L.new(bsdf.outputs[0], out.inputs[0])
    if DEBUG:
        attr = nb.new('ShaderNodeAttribute', attribute_name=mask_name)
        sep = nb.new('ShaderNodeSeparateColor'); nb.L.new(attr.outputs['Color'], sep.inputs[0])
        ch = sep.outputs[{'ao': 0, 'edge': 1, 'cav': 2}[DEBUG]]
        comb = nb.new('ShaderNodeCombineColor')
        for i in range(3): nb.L.new(ch, comb.inputs[i])
        nb.L.new(comb.outputs[0], bsdf.inputs['Base Color'])
        bsdf.inputs['Roughness'].default_value = 0.9
        return
    if kind in ('emit', 'screen'):
        bsdf.inputs['Base Color'].default_value = (0.02, 0.02, 0.02, 1)
        bsdf.inputs['Emission Color'].default_value = (*tint, 1)
        bsdf.inputs['Emission Strength'].default_value = 6.0 if kind == 'emit' else 1.5
        bsdf.inputs['Roughness'].default_value = 0.3
        return
    if kind == 'glass':
        bsdf.inputs['Base Color'].default_value = (0.04, 0.05, 0.05, 1)
        bsdf.inputs['Roughness'].default_value = 0.05
        bsdf.inputs['Transmission Weight'].default_value = 0.85
        return
    attr = nb.new('ShaderNodeAttribute', attribute_name=mask_name)
    sep = nb.new('ShaderNodeSeparateColor'); nb.L.new(attr.outputs['Color'], sep.inputs[0])
    ao, edge, cav = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    var = attr.outputs['Alpha']
    geo = nb.new('ShaderNodeNewGeometry')
    noise = nb.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value = 9.0; noise.inputs['Detail'].default_value = 6
    nb.L.new(geo.outputs['Position'], noise.inputs['Vector'])
    noise2 = nb.new('ShaderNodeTexNoise'); noise2.inputs['Scale'].default_value = 1.3; noise2.inputs['Detail'].default_value = 4
    nb.L.new(geo.outputs['Position'], noise2.inputs['Vector'])
    n1 = noise.outputs['Fac']; n2 = noise2.outputs['Fac']
    col = nb.vmath('SCALE', tint, nb.fmix(0.82, 1.12, var))
    col = nb.vmath('SCALE', col, nb.fmix(0.8, 1.15, n2))
    rough = 0.55; metal = 0.0
    if kind in ('painted', 'hazard'):
        if kind == 'hazard':
            # world-space diagonal stripes (engine: fract((x+y+z)_three*2.2)), three = (xb, zb, -yb)
            sx = nb.new('ShaderNodeSeparateXYZ'); nb.L.new(geo.outputs['Position'], sx.inputs[0])
            s = nb.math('MULTIPLY', nb.math('ADD', nb.math('SUBTRACT', sx.outputs[0], sx.outputs[1]), sx.outputs[2]), 2.2)
            fr = nb.math('FRACT', s)
            st = nb.math('MAXIMUM', nb.math('MULTIPLY', nb.smooth(fr, 0.47, 0.5), nb.math('SUBTRACT', 1.0, nb.smooth(fr, 0.97, 1.0))),
                         nb.math('SUBTRACT', 1.0, nb.smooth(fr, 0.0, 0.03)))
            col = nb.mix(col, (0.012, 0.012, 0.011), st)
        wear = nb.smooth(nb.math('SUBTRACT', nb.math('ADD', nb.math('MULTIPLY', edge, 1.05 * 1.4), nb.math('MULTIPLY', n1, 0.55)), 0.32), 0.35, 0.75)
        col = nb.mix(col, (0.32, 0.32, 0.30), wear)
        metal = wear
        rough = nb.fmix(0.58, 0.35, wear)
    elif kind == 'metal':
        metal = 1.0; rough = nb.fmix(0.3, 0.6, n1)
    elif kind == 'chrome':
        metal = 1.0; rough = 0.12
    elif kind == 'rust':
        metal = 0.25; rough = 0.85
    elif kind == 'rubber':
        rough = 0.7
    elif kind == 'plastic':
        rough = 0.45
    grime = nb.math('MULTIPLY', nb.math('ADD', nb.math('MULTIPLY', cav, 1.3), nb.math('MULTIPLY', nb.math('SUBTRACT', 1.0, ao), 0.6)), 0.8, clamp=True)
    col = nb.mix(col, nb.vmath('SCALE', col, 0.3), grime)
    col = nb.vmath('SCALE', col, nb.fmix(1.0, ao, 0.6))
    nb.L.new(col, bsdf.inputs['Base Color'])
    nb._in(bsdf.inputs['Metallic'], metal)
    nb._in(bsdf.inputs['Roughness'], rough)


# ------------------------------------------------------------------------------------ scene setup
def load(glb):
    C.reset_scene()
    bpy.ops.import_scene.gltf(filepath=glb)
    mask = 'Color'
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.data.color_attributes:
            mask = o.data.color_attributes[0].name
            break
    for m in bpy.data.materials:
        preview_material(m, mask)
    for o in bpy.data.objects:
        o.rotation_mode = 'QUATERNION'
    return {o.name: o for o in bpy.data.objects}


def three_euler_to_quat(x, y, z):
    """three.js Euler XYZ (radians) -> Blender-space quaternion (axes X3=Xb, Y3=Zb, Z3=-Yb; M = Rx*Ry*Rz)."""
    M = Matrix.Rotation(x, 3, 'X') @ Matrix.Rotation(y, 3, 'Z') @ Matrix.Rotation(z, 3, V((0, -1, 0)))
    return M.to_quaternion()


REST = {}
REST_LOC = {}
REST_SCL = {}


def pose(objs, p, move=None, scale=None):
    """p: {node: three.js Euler degrees}; move: {node: three.js local position delta [x,y,z] in metres}."""
    global REST
    if not REST:
        REST = {n: o.rotation_quaternion.copy() for n, o in objs.items()}
        REST_LOC.update({n: o.location.copy() for n, o in objs.items() if o.parent is not None})
        REST_SCL.update({n: o.scale.copy() for n, o in objs.items()})
    for n, o in objs.items():
        o.rotation_quaternion = REST[n]
        if n in REST_LOC: o.location = REST_LOC[n]
        o.scale = REST_SCL[n]
    for n, (x, y, z) in (scale or {}).items():
        o = objs.get(n)
        if o is None: print('scale: missing node', n); continue
        o.scale = V((x, z, y))                                          # three (x,y,z) -> blender (x,z,y) magnitudes
    for n, (x, y, z) in (move or {}).items():
        o = objs.get(n)
        if o is None: print('move: missing node', n); continue
        o.location = REST_LOC.get(n, o.location) + V((x, -z, y))      # three (x,y,z) -> blender (x,-z,y)
    for n, (x, y, z) in (p or {}).items():
        o = objs.get(n)
        if o is None: print('pose: missing node', n); continue
        o.rotation_quaternion = REST[n] @ three_euler_to_quat(math.radians(x), math.radians(y), math.radians(z))
    bpy.context.view_layer.update()
    aim_pistons(objs)


def aim_pistons(objs):
    """Engine algorithm: for each pair, rotate the node so local +Z(three) == -Y(blender) points at the partner's
    origin, using the minimal rotation in the PARENT's space (keeps the pin axis = parent X)."""
    names = sorted(n for n in objs if re.match(r'^piston_\d+_cyl$', n))
    for _ in range(2):
        for cn in names:
            rn = cn.replace('_cyl', '_rod')
            if rn not in objs: continue
            for a, b in ((objs[cn], objs[rn]), (objs[rn], objs[cn])):
                tw = b.matrix_world.translation
                pm = a.parent.matrix_world if a.parent else Matrix.Identity(4)
                tl = pm.inverted() @ tw
                d = (tl - a.location)
                if d.length < 1e-6: continue
                a.rotation_quaternion = V((0, -1, 0)).rotation_difference(d.normalized())
            bpy.context.view_layer.update()


def show_only(objs, regex):
    if not regex: return
    rx = re.compile(regex)
    roots = [o for o in objs.values() if o.parent is None]
    for r in roots:
        vis = bool(rx.search(r.name))
        stack = [r]
        while stack:
            o = stack.pop()
            o.hide_render = not vis or '__col' in o.name.lower()
            stack.extend(o.children)


def add_ground(z=0.0, size=200):
    me = bpy.data.meshes.new('_ground')
    s = size / 2
    me.from_pydata([(-s, -s, z), (s, -s, z), (s, s, z), (-s, s, z)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new('_ground', me); bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new('_groundmat'); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (0.035, 0.037, 0.035, 1); b.inputs['Roughness'].default_value = 0.8
    me.materials.append(m)
    return o


def add_wall(y=0.0, width=200, height=60):
    """Vertical backdrop wall in the Blender XZ plane at y (preview only: wall-mounted pieces)."""
    me = bpy.data.meshes.new('_wall')
    s = width / 2
    me.from_pydata([(-s, y, -1), (s, y, -1), (s, y, height), (-s, y, height)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new('_wall', me); bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new('_wallmat'); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (0.06, 0.062, 0.06, 1); b.inputs['Roughness'].default_value = 0.85
    me.materials.append(m)
    return o


def add_human(x, y, z=0.0):
    """1.86 m scale figure (preview only)."""
    import bmesh
    bm = bmesh.new()
    def caps(p, r, h):
        mm = Matrix.Translation(V(p))
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=r, matrix=mm @ Matrix.Translation((0, 0, h / 2)))
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=r, matrix=mm @ Matrix.Translation((0, 0, -h / 2)))
        bmesh.ops.create_cone(bm, cap_ends=False, segments=12, radius1=r, radius2=r, depth=h, matrix=mm)
    caps((x - 0.12, y, z + 0.47), 0.085, 0.75); caps((x + 0.12, y, z + 0.47), 0.085, 0.75)
    caps((x, y, z + 1.25), 0.2, 0.45)
    caps((x - 0.3, y, z + 1.15), 0.07, 0.6); caps((x + 0.3, y, z + 1.15), 0.07, 0.6)
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.13, matrix=Matrix.Translation((x, y, z + 1.73)))
    me = bpy.data.meshes.new('_human'); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('_human', me); bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new('_humanmat'); m.use_nodes = True
    m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = (0.5, 0.12, 0.03, 1)
    me.materials.append(m)
    return o


_LIGHTS = []


def lights(kind, target, scale):
    for o in _LIGHTS:
        bpy.data.objects.remove(o, do_unlink=True)
    _LIGHTS.clear()
    t = V(target)
    sc = bpy.context.scene
    if sc.world is None: sc.world = bpy.data.worlds.new('World')
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes['Background']
    def area(name, loc, energy, size, color=(1, 1, 1)):
        L = bpy.data.lights.new(name, 'AREA'); L.energy = energy; L.size = size; L.color = color
        o = bpy.data.objects.new(name, L); sc.collection.objects.link(o)
        o.location = loc; o.rotation_euler = (t - V(loc)).to_track_quat('-Z', 'Y').to_euler()
        _LIGHTS.append(o)
    def sun(name, direction, energy, color=(1, 1, 1), angle=2.0):
        L = bpy.data.lights.new(name, 'SUN'); L.energy = energy; L.color = color; L.angle = math.radians(angle)
        o = bpy.data.objects.new(name, L); sc.collection.objects.link(o)
        o.rotation_euler = V(direction).to_track_quat('-Z', 'Y').to_euler()
        _LIGHTS.append(o)
    s = scale
    if kind == 'studio':
        bg.inputs['Color'].default_value = (0.025, 0.027, 0.03, 1)
        area('_key', t + V((-0.8, -1.0, 1.1)) * s, 900 * s * s / 9, 0.6 * s)
        area('_rim', t + V((0.9, 1.0, 0.7)) * s, 600 * s * s / 9, 0.5 * s, (0.75, 0.88, 1.0))
        area('_fill', t + V((1.1, -0.8, 0.2)) * s, 140 * s * s / 9, 1.0 * s, (0.6, 0.75, 0.7))
    elif kind == 'top':
        bg.inputs['Color'].default_value = (0.01, 0.012, 0.012, 1)
        sun('_sun', (0.25, 0.35, -1), 3.2, (0.9, 0.95, 1.0), 4)
        area('_fill', t + V((1.0, -1.2, 0.3)) * s, 220 * s * s / 9, 1.2 * s, (0.5, 0.65, 0.6))
    else:  # hall: cold top light + sodium rim + dim fill
        bg.inputs['Color'].default_value = (0.012, 0.014, 0.014, 1)
        sun('_sun', (-0.35, 0.45, -1), 2.6, (0.88, 0.94, 1.0), 3)
        area('_rim', t + V((1.0, 1.2, 0.5)) * s, 900 * s * s / 9, 0.6 * s, (1.0, 0.62, 0.3))
        area('_fill', t + V((-1.1, -1.2, 0.1)) * s, 260 * s * s / 9, 1.2 * s, (0.55, 0.7, 0.66))


def camera(cam, target, lens):
    sc = bpy.context.scene
    c = bpy.data.objects.get('_cam')
    if c is None:
        c = bpy.data.objects.new('_cam', bpy.data.cameras.new('_cam')); sc.collection.objects.link(c)
    c.data.lens = lens; c.data.clip_end = 500
    c.location = V(cam)
    c.rotation_euler = (V(target) - V(cam)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = c


def render(out, res=(960, 540), samples=24):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 3
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast' if 'AgX - Medium High Contrast' in [i.identifier for i in sc.view_settings.bl_rna.properties['look'].enum_items] else 'None'
    sc.render.filepath = os.path.join(ROOT, out) if not os.path.isabs(out) else out
    os.makedirs(os.path.dirname(sc.render.filepath), exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print('rendered', sc.render.filepath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glb', required=True)
    ap.add_argument('--spec', required=True, help='JSON list of shots, or @file.json')
    ap.add_argument('--debug', default=None, help='ao|edge|cav: render one Mask channel')
    a = ap.parse_args()
    global DEBUG
    DEBUG = a.debug
    spec = a.spec
    if spec.startswith('@'): spec = open(spec[1:]).read()
    shots = json.loads(spec)
    glb = a.glb if os.path.isabs(a.glb) else os.path.join(ROOT, a.glb)
    objs = load(glb)
    ground = None; human = None; wall = None
    for s in shots:
        for o in objs.values():
            o.hide_render = '__col' in o.name.lower()
        show_only(objs, s.get('only'))
        # per-shot root offsets (lay out several top-level nodes)
        roots = {o.name: o for o in objs.values() if o.parent is None}
        for n, o in roots.items():
            o.location = V(s.get('offset', {}).get(n, (0, 0, 0))) if n in s.get('offset', {}) else o.location
        pose(objs, s.get('pose'), s.get('move'), s.get('scale'))
        if s.get('ground', True):
            if ground is None: ground = add_ground(s.get('ground_z', 0.0))
            ground.hide_render = False
        elif ground: ground.hide_render = True
        if human: bpy.data.objects.remove(human, do_unlink=True); human = None
        if s.get('human'): human = add_human(*s['human'])
        if wall: bpy.data.objects.remove(wall, do_unlink=True); wall = None
        if s.get('wall') is not None: wall = add_wall(float(s['wall']))
        tgt = s.get('target', (0, 0, 1))
        camera(s['cam'], tgt, s.get('lens', 35))
        dist = (V(s['cam']) - V(tgt)).length
        lights(s.get('light', 'hall'), tgt, s.get('light_scale', max(3.0, dist * 0.6)))
        render(s['out'], tuple(s.get('res', (960, 540))), s.get('samples', 24))


if __name__ == '__main__':
    main()
