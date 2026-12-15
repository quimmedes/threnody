"""Assemble cached architecture pieces into test layouts and render Cycles previews (G-space cameras).

    python3 tools/blender/build_arch_preview.py <layout> <out.png> [--cam x,y,z] [--target x,y,z] [--lens 20]
          [--res 960x540] [--samples 32] [--mode beauty|mask|ao] [--glb out.glb]

Preview shading: preview colour x Mask AO (R), edge lightening (G), cavity darkening (B); procedural grate alpha.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_lib import *

GROUPS = ('arch', 'doors', 'fixtures', 'catwalk', 'hall')


def find_piece(name):
    for g in GROUPS:
        if os.path.exists(cache_path(g, name)): return g
    return None


def layout_def(name):
    L = []
    if name == 'straight3':
        for i in range(4): L.append(('corr_straight_a', T(0, 0, 4.0 * i)))
    elif name == 'test_corridor':
        L += [('corr_straight_a', T(0, 0, 0)), ('corr_rib', T(0, 0, 4)), ('corr_vent', T(0, 0, 4)), ('corr_rib', T(0, 0, 8)),
              ('corr_straight_a', T(0, 0, 8)), ('corr_rib', T(0, 0, 12)), ('corr_corner', T(0, 0, 12)),
              ('corr_rib', T(2, 0, 14) @ Ry(math.pi / 2)), ('corr_straight_b', T(2, 0, 14) @ Ry(math.pi / 2)),
              ('corr_end', T(6, 0, 14) @ Ry(math.pi / 2))]
    elif name == 'short_end':
        L += [('corr_straight_a', T(0, 0, 0)), ('corr_rib', T(0, 0, 4)), ('corr_vent', T(0, 0, 4)), ('corr_rib', T(0, 0, 8)),
              ('corr_end', T(0, 0, 8))]
    elif name in ('door', 'door_open'):
        e = 1.32 if name == 'door_open' else 0.0
        L += [('door_frame', T(0, 0, 0)), ('door_leaf_l', T(-e, 0, 0)), ('door_leaf_r', T(e, 0, 0)),
              ('door_lock_panel', T(1.42, 0, 0.30)), ('corr_straight_a', T(0, 0, 0)), ('corr_rib', T(0, 0, 0)),
              ('corr_straight_a', T(0, 0, -4))]
    elif name.startswith('pieces:'):
        # pieces:a@x,y,z,yawdeg;b@...
        for item in name.split(':', 1)[1].split(';'):
            nm, _, pos = item.partition('@')
            v = [float(t) for t in pos.split(',')] if pos else [0, 0, 0]
            v += [0.0] * (4 - len(v))
            L.append((nm, T(v[0], v[1], v[2]) @ Ry(math.radians(v[3]))))
    elif name == 'tjunction':
        L += [('corr_straight_a', T(0, 0, -4)), ('corr_rib', T(0, 0, 0)), ('corr_t', T(0, 0, 0)), ('corr_rib', T(0, 0, 4)),
              ('corr_straight_c', T(0, 0, 4)), ('corr_rib', T(2, 0, 2) @ Ry(math.pi / 2)),
              ('corr_straight_a', T(2, 0, 2) @ Ry(math.pi / 2))]
    elif name.startswith('single:'):
        L.append((name.split(':', 1)[1], np.eye(4)))
    elif name.startswith('row:'):
        nm = name.split(':', 1)[1]
        for i in range(3): L.append((nm, T(0, 0, 4.0 * i)))
    return L


def lights_for(name, layout):
    """Area lights where light_strip fixtures would hang (G-space)."""
    out = []
    zs = set()
    for nm, M in layout:
        if nm.startswith('corr_') and nm not in ('corr_rib',):
            p = M @ np.array([0, 0, 2.0, 1]); d = M[:3, :3] @ np.array([0, 0, 1.0])
            out.append((p[:3] + np.array([0, RAIL_Y - 0.08, 0]), d))
    return out


RAIL_Y = 3.15


def preview_material(mname_full, mode):
    import re
    m = bpy.data.materials.get(mname_full) or C.mat(mname_full)
    mname = re.sub(r'\.\d+$', '', mname_full)
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    base = C._PREVIEW_COLORS.get(mname, (0.3, 0.3, 0.3, 1))
    if mname in C._EMISSIVE:
        em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (*C._EMISSIVE[mname], 1)
        em.inputs['Strength'].default_value = {'M_EmissiveWhite': 25.0, 'M_ScreenDisplay': 2.5}.get(mname, 12.0)   # screens: engine animates them; keep them readable here
        nt.links.new(em.outputs[0], out.inputs[0]); return m
    if mname == 'M_Molten':                       # engine: emissive slag with drifting crust (preview: orange glow)
        em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (1.0, 0.32, 0.05, 1)
        em.inputs['Strength'].default_value = 18.0
        nt.links.new(em.outputs[0], out.inputs[0]); return m
    if mname == 'M_GlassFrosted':                 # engine recipe: pale opaque diffuser, warm glow ~1/6 of the white core
        gl = nt.nodes.new('ShaderNodeBsdfPrincipled'); gl.inputs['Base Color'].default_value = (0.46, 0.45, 0.42, 1)
        gl.inputs['Roughness'].default_value = 0.62
        gl.inputs['Emission Color'].default_value = (1.0, 0.9, 0.75, 1); gl.inputs['Emission Strength'].default_value = 4.0
        nt.links.new(gl.outputs[0], out.inputs[0]); return m
    if mname == 'M_WindowBacklight':              # engine recipe: dim warm-grey emissive (2.6), varied per window
        em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (0.95, 0.78, 0.55, 1)
        em.inputs['Strength'].default_value = 2.0
        nt.links.new(em.outputs[0], out.inputs[0]); return m
    if mname == 'M_Glass':
        gl = nt.nodes.new('ShaderNodeBsdfPrincipled'); gl.inputs['Base Color'].default_value = (0.05, 0.06, 0.06, 1)
        gl.inputs['Roughness'].default_value = 0.05; gl.inputs['Alpha'].default_value = 0.25
        nt.links.new(gl.outputs[0], out.inputs[0]); return m
    attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'Mask'; attr.attribute_type = 'GEOMETRY'
    sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(attr.outputs['Color'], sep.inputs[0])
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    metal = mname in C._METAL
    bsdf.inputs['Metallic'].default_value = 0.9 if metal else 0.0
    bsdf.inputs['Roughness'].default_value = 0.5 if metal else 0.62
    # noise variation
    tex = nt.nodes.new('ShaderNodeTexNoise'); tex.inputs['Scale'].default_value = 3.0; tex.inputs['Detail'].default_value = 6
    geo = nt.nodes.new('ShaderNodeNewGeometry'); nt.links.new(geo.outputs['Position'], tex.inputs['Vector'])
    if mode in ('r', 'g', 'b', 'a'):
        em = nt.nodes.new('ShaderNodeEmission')
        src = attr.outputs['Alpha'] if mode == 'a' else sep.outputs['RGB'.index(mode.upper())]
        nt.links.new(src, em.inputs['Color'])
        nt.links.new(em.outputs[0], out.inputs[0]); return m
    if mode == 'mask':
        comb = nt.nodes.new('ShaderNodeCombineColor')
        nt.links.new(sep.outputs[0], comb.inputs[0]); nt.links.new(sep.outputs[1], comb.inputs[1]); nt.links.new(sep.outputs[2], comb.inputs[2])
        em = nt.nodes.new('ShaderNodeEmission'); nt.links.new(comb.outputs[0], em.inputs['Color'])
        nt.links.new(em.outputs[0], out.inputs[0]); return m
    # color = base * (0.25 + 0.75*AO) * (1 - 0.55*cavity) ; edges lighten toward bare steel
    mathn = lambda op, a=None, b=None: _math(nt, op, a, b)
    ao = mathn('MULTIPLY_ADD', sep.outputs[0], 0.75)  # ao*0.75 + 0.25 via multiply_add (a*b+c)
    ao.inputs[2].default_value = 0.25
    cav = mathn('MULTIPLY_ADD', sep.outputs[2], -0.6); cav.inputs[2].default_value = 1.0
    shade = mathn('MULTIPLY', ao.outputs[0], cav.outputs[0])
    var = mathn('MULTIPLY_ADD', tex.outputs['Fac'], 0.5); var.inputs[2].default_value = 0.75
    shade2 = mathn('MULTIPLY', shade.outputs[0], var.outputs[0])
    if mode == 'ao':
        em = nt.nodes.new('ShaderNodeEmission'); nt.links.new(shade.outputs[0], em.inputs['Color'])
        nt.links.new(em.outputs[0], out.inputs[0]); return m
    rgb = nt.nodes.new('ShaderNodeRGB'); rgb.outputs[0].default_value = base
    mul = nt.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs['Factor'].default_value = 1.0
    nt.links.new(rgb.outputs[0], mul.inputs['A']); nt.links.new(shade2.outputs[0], mul.inputs['B'])
    # edge wear for painted
    col_out = mul.outputs['Result']
    if mname.startswith('M_Painted'):
        ew = mathn('MULTIPLY', sep.outputs[1], 1.6)
        n2 = nt.nodes.new('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value = 40.0; nt.links.new(geo.outputs['Position'], n2.inputs['Vector'])
        ew2 = mathn('ADD', ew.outputs[0], n2.outputs['Fac']); ew3 = mathn('SUBTRACT', ew2.outputs[0], 1.05)
        ew4 = nt.nodes.new('ShaderNodeClamp'); nt.links.new(ew3.outputs[0], ew4.inputs[0])
        ew5 = mathn('MULTIPLY', ew4.outputs[0], 4.0); ew6 = nt.nodes.new('ShaderNodeClamp'); nt.links.new(ew5.outputs[0], ew6.inputs[0])
        mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'
        nt.links.new(ew6.outputs[0], mx.inputs['Factor']); nt.links.new(col_out, mx.inputs['A'])
        mx.inputs['B'].default_value = (0.38, 0.37, 0.35, 1)
        col_out = mx.outputs['Result']
        nt.links.new(ew6.outputs[0], bsdf.inputs['Metallic'])
    if mname == 'M_PaintedSteelHazard':
        # world diagonal stripes
        sx = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(geo.outputs['Position'], sx.inputs[0])
        a1 = mathn('ADD', sx.outputs[0], sx.outputs[1]); a2 = mathn('ADD', a1.outputs[0], sx.outputs[2])
        a3 = mathn('MULTIPLY', a2.outputs[0], 2.2); fr = mathn('FRACT', a3.outputs[0]); st = mathn('GREATER_THAN', fr.outputs[0], 0.5)
        mx2 = nt.nodes.new('ShaderNodeMix'); mx2.data_type = 'RGBA'
        nt.links.new(st.outputs[0], mx2.inputs['Factor']); nt.links.new(col_out, mx2.inputs['A']); mx2.inputs['B'].default_value = (0.01, 0.01, 0.01, 1)
        col_out = mx2.outputs['Result']
    nt.links.new(col_out, bsdf.inputs['Base Color'])
    if mname == 'M_Grate':
        # procedural bar grating alpha: bars along local v (z) every 3 cm, cross rods every 10 cm
        uvn = nt.nodes.new('ShaderNodeUVMap'); sepu = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(uvn.outputs[0], sepu.inputs[0])
        u1 = mathn('MULTIPLY', sepu.outputs[0], 1 / 0.03); f1 = mathn('FRACT', u1.outputs[0]); b1 = mathn('LESS_THAN', f1.outputs[0], 0.17)
        v1 = mathn('MULTIPLY', sepu.outputs[1], 1 / 0.1); f2 = mathn('FRACT', v1.outputs[0]); b2 = mathn('LESS_THAN', f2.outputs[0], 0.07)
        al = mathn('MAXIMUM', b1.outputs[0], b2.outputs[0])
        nt.links.new(al.outputs[0], bsdf.inputs['Alpha'])
        try: m.blend_method = 'CLIP'
        except Exception: pass
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return m


def _math(nt, op, a=None, b=None):
    n = nt.nodes.new('ShaderNodeMath'); n.operation = op
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: nt.links.new(v, n.inputs[i])
    return n


def assemble(layout):
    C.reset_scene()
    protos = {}
    placed = []
    for nm, M in layout:
        if nm not in protos and find_piece(nm) is None and nm.startswith('corr_straight'):
            print('[preview] substituting corr_straight_a for', nm); nm = 'corr_straight_a'
        if nm not in protos:
            g = find_piece(nm)
            if g is None: print('[preview] missing piece', nm); continue
            roots = load_pieces(g, [nm])
            protos[nm] = roots[0]
            for o in [roots[0]] + list(roots[0].children_recursive):
                if o.name.endswith('__col'): o.hide_render = True; o.hide_viewport = True
            roots[0].matrix_world = g2b_matrix(M)
            placed.append(roots[0])
        else:
            src = protos[nm]
            o = src.copy(); C.link(o); o.matrix_world = g2b_matrix(M); placed.append(o)
            for ch in src.children:
                if ch.name.endswith('__col'): continue
                c2 = ch.copy(); C.link(c2); c2.parent = o; c2.matrix_parent_inverse = Matrix.Identity(4)
    return placed


def import_extra(spec):
    """Import named top-level nodes from external GLBs for context (collision meshes hidden). Read-only."""
    out = []
    by_path = {}
    for item in spec.split(';'):
        if not item.strip(): continue
        path, node, tf = item.split('|')
        v = [float(t) for t in tf.split(',')] + [0.0] * 4
        by_path.setdefault(path, []).append((node, T(v[0], v[1], v[2]) @ Ry(math.radians(v[3]))))
    for path, items in by_path.items():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
        new = [o for o in bpy.data.objects if o not in before]
        tops = {o.name.split('.')[0]: o for o in new if o.parent is None}
        keep = set()
        for (node, M) in items:
            src = tops.get(node)
            if src is None: print('[preview] extra node missing', node); continue
            o = src if src not in keep else src.copy()
            if o is not src: C.link(o)
            o.matrix_world = g2b_matrix(M) @ src.matrix_world
            keep.add(o)
            for ch in o.children_recursive:
                keep.add(ch)
                if '__col' in ch.name: ch.hide_render = True; ch.hide_viewport = True
            out.append(o)
        for o in new:
            if o not in keep: bpy.data.objects.remove(o, do_unlink=True)
    return out


def main():
    args = sys.argv[1:]
    layout_name, out = args[0], args[1]
    opt = lambda k, d: args[args.index('--' + k) + 1] if '--' + k in args else d
    cam = [float(v) for v in opt('cam', '0.35,1.7,0.6').split(',')]
    tgt = [float(v) for v in opt('target', '0,1.55,12').split(',')]
    lens = float(opt('lens', '20'))
    res = [int(v) for v in opt('res', '960x540').split('x')]
    samples = int(opt('samples', '32'))
    mode = opt('mode', 'beauty')
    layout = layout_def(layout_name)
    placed = assemble(layout)
    if '--extra' in args:   # other agents' GLBs (read-only), e.g. "public/assets/models/machinery.glb|tram_car|30,0,0,180;..."
        placed += import_extra(opt('extra', ''))
    for mname in [m.name for m in bpy.data.materials]:
        preview_material(mname, mode)
    sc = bpy.context.scene
    # lights
    lights = opt('lights', 'strips')
    if lights == 'strips':
        for i, (p, d) in enumerate(lights_for(layout_name, layout)):
            L = bpy.data.lights.new(f'strip{i}', 'AREA'); L.shape = 'RECTANGLE'; L.size = 0.1; L.size_y = 1.5
            L.energy = float(opt('power', '160')); L.color = (0.93, 0.96, 1.0)
            lo = bpy.data.objects.new(f'strip{i}', L); C.link(lo)
            has_fix = any(nm == 'light_strip' for nm, _ in layout)
            lo.location = Vector((p[0], -p[2], p[1] - (0.13 if has_fix else 0.0)))   # below a real fixture's tube
            # aim down; rectangle long axis along corridor
            yaw = math.atan2(d[0], d[2])
            lo.rotation_euler = (0, 0, -yaw)
            # visible emissive tube (unless real light_strip fixtures are in the layout)
            if any(nm == 'light_strip' for nm, _ in layout): continue
            bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=1.4, location=(p[0], -p[2], p[1] - 0.04),
                                                rotation=(math.pi / 2, 0, -yaw))
            tube = bpy.context.active_object; tube.data.materials.append(C.mat('M_EmissiveWhite'))
        if '--red' in args:
            L = bpy.data.lights.new('red', 'POINT'); L.energy = 60; L.color = (1, 0.1, 0.05); L.shadow_soft_size = 0.05
            lo = bpy.data.objects.new('red', L); C.link(lo); lo.location = Vector((1.3, -10, 2.7))
    elif lights == 'studio':
        pass
    if '--points' in args:   # extra point lights: "x,y,z,watts[,r,g,b];..." (G-space)
        for i, item in enumerate(opt('points', '').split(';')):
            v = [float(t) for t in item.split(',')]
            L = bpy.data.lights.new(f'pt{i}', 'POINT'); L.energy = v[3]; L.shadow_soft_size = 0.08
            if len(v) >= 7: L.color = tuple(v[4:7])
            lo = bpy.data.objects.new(f'pt{i}', L); C.link(lo); lo.location = Vector((v[0], -v[2], v[1]))
    if '--flash' in args:
        L = bpy.data.lights.new('flash', 'SPOT'); L.energy = 120; L.spot_size = math.radians(45); L.spot_blend = 0.6
        L.shadow_soft_size = 0.03
        lo = bpy.data.objects.new('flash', L); C.link(lo)
        lo.location = Vector((cam[0] + 0.25, -cam[2], cam[1] - 0.1))
        d = Vector((tgt[0], -tgt[2], tgt[1])) - lo.location
        lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    camB = (cam[0], -cam[2], cam[1]); tgtB = (tgt[0], -tgt[2], tgt[1])
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2; sc.cycles.transparent_max_bounces = 8
    sc.render.threads_mode = 'FIXED'; sc.render.threads = int(opt('threads', '3'))
    if out != '-':
      C.preview_render(out, camB, tgtB, res=tuple(res), samples=samples, lens=lens, lights=('studio' if lights == 'studio' else 'none'),
                     world=float(opt('world', '0.004')))
    if '--glb' in args:
        # engine test assembly: meshes + glTF point lights (raw candela) where light_strips hang
        for o in list(bpy.data.objects):
            if o.type == 'LIGHT': bpy.data.objects.remove(o)
        cd = float(opt('cd', '60'))
        for i, (p, d) in enumerate(lights_for(layout_name, layout)):
            L = bpy.data.lights.new(f'pl{i}', 'POINT'); L.energy = cd; L.shadow_soft_size = 0.05
            lo = bpy.data.objects.new(f'pl{i}', L); C.link(lo); lo.location = Vector((p[0], -p[2], p[1] - 0.12))
        objs = [o for o in bpy.data.objects if (o.type == 'MESH' and not o.name.endswith('__col')) or o.type == 'LIGHT']
        for o in objs:
            if o.name.startswith('Cylinder'): o.name = 'tube_emissive'
        # restore engine material names (preview node trees are irrelevant: engine rebuilds by name)
        C.export_glb(opt('glb', ''), objs, extra={'export_lights': True, 'export_import_convert_lighting_mode': 'RAW'})


if __name__ == '__main__':
    main()
