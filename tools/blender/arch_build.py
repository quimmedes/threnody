"""Shared build driver for the tools/blender/build_arch_*.py generators.

Each generator registers pieces (builder fn -> Kit) with occluders used only for the Mask AO bake (so AO matches across
joints), then `main()` builds the requested pieces into the per-piece .blend cache (ARCH_CACHE) and exports the GLB
from the cache. CLI (same for every build_arch_*.py):
    python3 tools/blender/build_arch_<x>.py              # build every piece of the group, export
    python3 tools/blender/build_arch_<x>.py a b          # rebuild only a, b (rest from cache), export
    python3 tools/blender/build_arch_<x>.py --export     # export from cache only
Occluder spec: list of (piece, G-matrix); piece None = a copy of the piece itself, 'name' = cached piece of the same
group, 'group:name' = cached piece of another group (build that group first).
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_lib import *


class Group:
    def __init__(self, group, out_glb):
        self.group = group; self.out = out_glb; self.pieces = {}

    def reg(self, name, fn, occ=(), ao=0.7, samples=40):
        self.pieces[name] = dict(fn=fn, occ=list(occ), ao=ao, samples=samples)

    def _occluders(self, spec):
        objs = []
        for nm, MG in spec['occ']:
            if nm is None: continue
            g, n = (nm.split(':', 1) if ':' in nm else (self.group, nm))
            if not os.path.exists(cache_path(g, n)): print('[build] occluder missing (build it first):', nm); continue
            for r in load_pieces(g, [n]):
                for ch in list(r.children_recursive): bpy.data.objects.remove(ch)
                r.matrix_world = g2b_matrix(MG); objs.append(r)
        return objs

    def build(self, names):
        for nm in names:
            spec = self.pieces[nm]
            C.reset_scene()
            t0 = time.time()
            occ = self._occluders(spec)
            kit = spec['fn']()
            root = build_kit_objects(kit, occluders=[MG for n, MG in spec['occ'] if n is None], ao_distance=spec['ao'],
                                     ao_samples=spec['samples'], extra_occluder_objs=occ)
            for o in occ: bpy.data.objects.remove(o)
            save_piece(self.group, root)
            print(f'[build] {nm} done in {time.time() - t0:.1f}s')

    def export(self):
        from arch_meta import META
        names = [n for n in self.pieces if os.path.exists(cache_path(self.group, n))]
        meta = {n: {'kit_conn': META[n]['conn']} for n in names if n in META and META[n].get('conn')}
        path, rep = export_group(self.group, names, self.out, meta=meta)
        tot = 0
        for nm, tris, ch in rep:
            tot += tris
            print(f'  {nm:28s} {tris:7d} tris  children: {ch}')
        print('[export]', path, 'total tris', tot)

    def main(self, argv=None):
        argv = sys.argv[1:] if argv is None else argv
        args = [a for a in argv if not a.startswith('--')]
        unknown = [a for a in args if a not in self.pieces]
        if unknown: raise SystemExit(f'unknown pieces {unknown}; known: {list(self.pieces)}')
        if '--export' not in argv:
            self.build(args or list(self.pieces))
        self.export()
