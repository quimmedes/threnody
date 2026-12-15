#!/usr/bin/env python3
"""Print a GLB's node tree summary, materials, animations, skins (no deps)."""
import json, struct, sys
def load(p):
    b = open(p, 'rb').read()
    assert b[:4] == b'glTF'
    l = struct.unpack('<I', b[12:16])[0]
    return json.loads(b[20:20+l])
for p in sys.argv[1:]:
    g = load(p)
    print('==', p)
    nodes = g.get('nodes', [])
    meshes = g.get('meshes', [])
    mats = [m.get('name') for m in g.get('materials', [])]
    print('materials:', mats)
    tris = {}
    acc = g.get('accessors', [])
    for i, m in enumerate(meshes):
        t = 0
        for pr in m['primitives']:
            if 'indices' in pr: t += acc[pr['indices']]['count'] // 3
        tris[i] = t
    scene = g['scenes'][g.get('scene', 0)]
    def walk(n, d):
        nd = nodes[n]
        extra = ''
        if 'mesh' in nd: extra += f" mesh({tris[nd['mesh']]} tris, attrs={list(meshes[nd['mesh']]['primitives'][0]['attributes'].keys())})"
        if 'skin' in nd: extra += ' skinned'
        if d <= int(sys.argv[0] and 3): print('  ' * d + nd.get('name', '?') + extra)
        for c in nd.get('children', []):
            if d < 3: walk(c, d + 1)
    for n in scene['nodes']: walk(n, 0)
    for a in g.get('animations', []):
        mx = 0
        for s in a['samplers']: mx = max(mx, acc[s['input']].get('max', [0])[0])
        print('anim', a['name'], f'{mx:.2f}s', len(a['channels']), 'ch')
    for s in g.get('skins', []): print('skin joints:', len(s['joints']), [nodes[j]['name'] for j in s['joints']][:80])
