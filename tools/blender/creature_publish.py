"""THRENODY creature export: atomic publish of <name>.glb + <name>.anim.json.

The GLB is exported to a hidden temp file next to the target, validated (animation clips present by name, skin, mesh,
triangle count) and only then moved into place with os.replace, followed by the anim.json (also written to a temp file
first). A failed or clip-less export never replaces the published files.
"""
import os, json, struct


def glb_json(path):
    with open(path, 'rb') as f:
        head = f.read(20)
        magic, _ver, _length = struct.unpack_from('<4sII', head, 0)
        if magic != b'glTF': raise RuntimeError(f'{path}: not a GLB')
        clen, ctype = struct.unpack_from('<I4s', head, 12)
        if ctype != b'JSON': raise RuntimeError(f'{path}: first chunk is not JSON')
        return json.loads(f.read(clen))


def glb_triangles(J):
    n = 0
    for m in J.get('meshes', []):
        for p in m.get('primitives', []):
            if p.get('mode', 4) == 4 and 'indices' in p: n += J['accessors'][p['indices']]['count'] // 3
    return n


def validate(path, expect_clips, min_tris=1000):
    J = glb_json(path)
    names = [a.get('name') for a in J.get('animations', [])]
    missing = [c for c in expect_clips if c not in names]
    if missing: raise RuntimeError(f'export is missing clips {missing} (has {names})')
    if not J.get('skins'): raise RuntimeError('export has no skin')
    tris = glb_triangles(J)
    if tris < min_tris: raise RuntimeError(f'export has only {tris} triangles')
    return dict(clips=names, tris=tris, bones=len(J['skins'][0]['joints']))


def publish(export_fn, out_glb, meta, expect_clips, min_tris=1000, log=print):
    """export_fn(path) writes a GLB to path. meta: anim.json content (dict clip -> fields)."""
    if sorted(meta) != sorted(expect_clips): raise RuntimeError(f'anim.json clips {sorted(meta)} != {sorted(expect_clips)}')
    d = os.path.dirname(os.path.abspath(out_glb)); os.makedirs(d, exist_ok=True)
    base = os.path.basename(out_glb)
    out_json = os.path.splitext(out_glb)[0] + '.anim.json'
    tmp_glb = os.path.join(d, f'.{base}.{os.getpid()}.tmp.glb')
    tmp_json = os.path.join(d, f'.{base}.{os.getpid()}.tmp.json')
    try:
        export_fn(tmp_glb)
        info = validate(tmp_glb, expect_clips, min_tris)
        with open(tmp_json, 'w') as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp_glb, out_glb)
        os.replace(tmp_json, out_json)
        log(f'published {out_glb} ({os.path.getsize(out_glb) // 1024} KB, {info["tris"]} tris, {info["bones"]} joints, '
            f'clips {info["clips"]}) + {os.path.basename(out_json)}')
        return info
    finally:
        for p in (tmp_glb, tmp_json):
            if os.path.exists(p): os.remove(p)
