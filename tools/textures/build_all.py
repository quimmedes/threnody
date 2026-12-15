#!/usr/bin/env python3
"""THRENODY texture library — single deterministic entry point.

    python3 tools/textures/build_all.py               # everything (sets, decals, sprites, cookies) + manifest
    python3 tools/textures/build_all.py --previews    # also contact sheets / preview sheets in previews/textures/
    python3 tools/textures/build_all.py paint rust    # only some parts (set names, or: decals, sprites, cookies)

Writes public/assets/textures/<set>/{albedo,normal,orm,height}.webp, decals/, sprites/, cookies/ and
manifest.json. All randomness is seeded inside the generators, so repeated runs produce identical files.
Runs sequentially in one process (single-threaded numpy + 2 FFT workers) to stay light on shared CPUs.
"""
import os
import sys
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SETS = ['paint', 'steel', 'steel_dark', 'wear_masks', 'grate', 'diamond_plate', 'rubber',
        'skin', 'flesh', 'bone', 'fabric', 'plastic', 'rust']
EXTRA = ['cookies', 'decals', 'sprites']


def run_module(modname, previews):
    mod = importlib.import_module(modname)
    argv = sys.argv
    sys.argv = [modname + '.py'] + ([] if previews else ['--nopreview'])
    try:
        mod.main()
    finally:
        sys.argv = argv


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    previews = '--previews' in sys.argv
    wanted_sets = [s for s in SETS if not args or s in args]
    wanted_extra = [e for e in EXTRA if not args or e in args]
    t_all = time.time()
    for s in wanted_sets:
        t0 = time.time()
        run_module(f'set_{s}', previews)
        print(f'[build] set {s} done in {time.time() - t0:.1f}s', flush=True)
    for e in wanted_extra:
        t0 = time.time()
        run_module(e, previews)
        print(f'[build] {e} done in {time.time() - t0:.1f}s', flush=True)

    # full build: prune manifest entries that no generator produces any more (keeps the manifest exact)
    if not args:
        from texlib.core import _load_manifest, write_manifest
        import decals, sprites
        known = {
            'sets': set(SETS),
            'decals': {n for n, _, _ in decals.build_list()},
            'sprites': {n for n, _, _, _ in sprites.build_list()},
            'cookies': {'flashlight', 'cage', 'fan', 'window'},
        }
        m = _load_manifest()
        for sec in known:
            m[sec] = {k: v for k, v in m[sec].items() if k in known[sec]}
        write_manifest(m)
    print(f'[build] all done in {time.time() - t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
