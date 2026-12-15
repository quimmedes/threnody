"""Regenerate the piece tables in docs/assets/architecture.md from the cached pieces (exact bounds/tri counts).

    python3 tools/blender/build_arch_doc.py
Text between '<!-- BEGIN:TABLE:<group> -->' and '<!-- END:TABLE:<group> -->' is replaced.
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_lib import *
from arch_meta import META

DOC = os.path.join(C.ROOT, 'docs', 'assets', 'architecture.md')
GROUPS = [('arch', 'kit_arch.glb'), ('doors', 'kit_doors.glb'), ('fixtures', 'kit_fixtures.glb'), ('catwalk', 'kit_catwalk.glb'),
          ('hall', 'kit_hall.glb')]


def gbounds(objs):
    mn = np.array([1e9] * 3); mx = -mn
    for o in objs:
        if o.type != 'MESH' or o.name.endswith('__col'): continue
        M = o.matrix_world
        co = np.array([(M @ v.co)[:] for v in o.data.vertices]) if len(o.data.vertices) < 4 else None
        if co is None:
            n = len(o.data.vertices); arr = np.zeros(n * 3); o.data.vertices.foreach_get('co', arr); arr = arr.reshape(-1, 3)
            Mw = np.array(M); arr = arr @ Mw[:3, :3].T + Mw[:3, 3]; co = arr
        G = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1)
        mn = np.minimum(mn, G.min(0)); mx = np.maximum(mx, G.max(0))
    return mn, mx


def fmt(v):
    return '(' + ', '.join(f'{x:.2f}'.replace('-0.00', '0.00') for x in v) + ')'


def table_for(group, glb):
    d = os.path.join(CACHE, group)
    if not os.path.isdir(d): return None
    names = sorted(f[:-6] for f in os.listdir(d) if f.endswith('.blend'))
    if not names: return None
    rows = ['| node | tris | bounds min (x,y,z) | bounds max (x,y,z) | connections [x,y,z -> facing] | children | notes |',
            '|---|---:|---|---|---|---|---|']
    for nm in names:
        C.reset_scene()
        roots = load_pieces(group, [nm])
        if not roots: continue
        r = roots[0]
        bpy.context.view_layer.update()
        allo = [r] + list(r.children_recursive)
        mn, mx = gbounds(allo)
        tris = sum(obj_tris(o) for o in allo if not o.name.endswith('__col'))
        meta = META.get(nm, {})
        conn = '<br>'.join(f'{k}: ({v[0]:g},{v[1]:g},{v[2]:g}) -> ({v[3]:g},{v[4]:g},{v[5]:g})' for k, v in meta.get('conn', {}).items())
        ch = ', '.join(f'`{c.name}`' + (f' ({obj_tris(c)} tris)' if not c.name.endswith('__col') else f' ({obj_tris(c)})') for c in r.children)
        rows.append(f'| `{nm}` | {tris} | {fmt(mn)} | {fmt(mx)} | {conn} | {ch} | {meta.get("notes", "")} |')
    return '\n'.join(rows)


def main():
    txt = open(DOC).read() if os.path.exists(DOC) else ''
    for group, glb in GROUPS:
        t = table_for(group, glb)
        if t is None: continue
        b, e = f'<!-- BEGIN:TABLE:{group} -->', f'<!-- END:TABLE:{group} -->'
        if b in txt:
            txt = re.sub(re.escape(b) + '.*?' + re.escape(e), b + '\n' + t.replace('\\', '\\\\') + '\n' + e, txt, flags=re.S)
        else:
            txt += f'\n\n### {glb} (generated)\n{b}\n{t}\n{e}\n'
    open(DOC, 'w').write(txt)
    print('doc updated', DOC)


if __name__ == '__main__':
    main()
