#!/usr/bin/env python3
"""THRENODY audio library build — deterministic, re-runnable end-to-end.

    python3 tools/audio/build_all.py                 # build everything (synth → wav → ogg + m4a → manifest)
    python3 tools/audio/build_all.py --only 'husk_*' # rebuild a subset (manifest entries of others kept)
    python3 tools/audio/build_all.py --previews      # also write spectrogram contact sheets to previews/audio/
    python3 tools/audio/build_all.py -j 3            # parallel workers (default 2; machine is shared)
    python3 tools/audio/build_all.py --no-encode     # synth + stats/previews only

Outputs: public/assets/audio/<cat>/<name>.ogg + .m4a and public/assets/audio/manifest.json.
Intermediate float WAVs + encode cache live in tools/audio/.cache/ (safe to delete).
"""
import argparse
import fnmatch
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)

from lib import dsp  # noqa: E402
from lib.registry import REG  # noqa: E402
from lib import analysis  # noqa: E402

OUT = os.path.join(ROOT, 'public', 'assets', 'audio')
CACHE = os.path.join(HERE, '.cache')
PREV = os.path.join(ROOT, 'previews', 'audio')
ENC_VERSION = 'v3'


def load_modules():
    sd = os.path.join(HERE, 'sounds')
    for fn in sorted(os.listdir(sd)):
        if fn.endswith('.py') and not fn.startswith('_'):
            importlib.import_module('sounds.' + fn[:-3])


def finalize(d, x, loop):
    """Cleanup + normalization. Returns float array ready to write."""
    x = np.asarray(x, float)
    if d.stereo and x.ndim == 1:
        x = dsp.stereo(x, x)
    if not d.stereo and x.ndim == 2:
        x = x.mean(axis=1)
    if not np.all(np.isfinite(x)):
        raise ValueError(f'{d.name}: non-finite samples')
    if loop:
        x = x - x.mean(axis=0)  # exact DC removal for periodic signals
        # circular high-pass (keeps the loop exactly periodic)
        x = dsp.fft_filter(x, lambda f: dsp.smoothstep(8.0, 22.0, f), circular=True)
    else:
        x = dsp.dc_block(x, 10.0)
        x = dsp.fade(x, d.fade_in, d.fade_out)
    kind = d.norm[0]
    if kind == 'peak':
        x = dsp.normalize_peak(x, d.norm[1])
    elif kind in ('lufs', 'lufsi'):
        lm, li = dsp.loudness(x)
        cur = lm if kind == 'lufs' else li
        x = x * dsp.undb(d.norm[1] - cur)
        if dsp.peak(x) > dsp.undb(d.ceiling):
            x = dsp.limit(x, d.ceiling, 3.0)
            if dsp.peak(x) > dsp.undb(d.ceiling):
                x = dsp.normalize_peak(x, d.ceiling)
    return x


def encode(wav_path, base, channels):
    os.makedirs(os.path.dirname(base), exist_ok=True)
    common = ['ffmpeg', '-v', 'error', '-y', '-i', wav_path, '-map_metadata', '-1', '-fflags', '+bitexact',
              '-flags:a', '+bitexact']
    subprocess.run(common + ['-c:a', 'libvorbis', '-q:a', '5', base + '.ogg'], check=True)
    br = '96k' if channels == 1 else '160k'
    subprocess.run(common + ['-c:a', 'aac', '-b:a', br, '-movflags', '+faststart', base + '.m4a'], check=True)


def build_one(args):
    name, v, do_encode, keep_audio = args
    d = REG[name]
    vname = d.variant_name(v)
    r = dsp.rng(d.name, v)
    t0 = time.time()
    res = d.fn(v, r)
    extra = {}
    if isinstance(res, dict):
        extra = {k: val for k, val in res.items() if k != 'audio'}
        res = res['audio']
    x = finalize(d, res, d.loop)
    body_len = len(x)
    st = analysis.stats(x, loop=d.loop)
    if d.loop:
        p = dsp.N(d.loop_pad)
        p = min(p, body_len)
        xf = np.concatenate([x[-p:], x, x[:p]], axis=0)
        loop_start, loop_end = p / dsp.SR, (p + body_len) / dsp.SR
    else:
        xf = x
        loop_start = loop_end = None
    chans = 2 if xf.ndim == 2 else 1
    os.makedirs(os.path.join(CACHE, 'wav'), exist_ok=True)
    wav_path = os.path.join(CACHE, 'wav', vname + '.wav')
    data = xf.astype(np.float32)
    wavfile.write(wav_path, dsp.SR, data)
    h = hashlib.sha1(data.tobytes() + ENC_VERSION.encode()).hexdigest()
    rel = f'{d.cat}/{vname}'
    base = os.path.join(OUT, rel)
    stamp_dir = os.path.join(CACHE, 'stamps')
    os.makedirs(stamp_dir, exist_ok=True)
    stamp = os.path.join(stamp_dir, vname + '.hash')
    encoded = False
    if do_encode:
        up_to_date = (os.path.exists(stamp) and open(stamp).read() == h and os.path.exists(base + '.ogg')
                      and os.path.exists(base + '.m4a'))
        if not up_to_date:
            encode(wav_path, base, chans)
            with open(stamp, 'w') as f:
                f.write(h)
            encoded = True
    entry = {
        'file': rel,
        'group': d.name,
        'duration': round(len(xf) / dsp.SR, 4),
        'samples': int(len(xf)),
        'channels': chans,
        'bus': d.bus,
        'volume': d.volume,
        'positional': d.positional,
        'refDistance': d.ref,
        'rolloff': d.rolloff,
        'maxDistance': d.maxd,
        'loop': bool(d.loop),
        'preload': d.preload,
        'priority': d.priority,
    }
    if d.max_voices:
        entry['maxVoices'] = d.max_voices
    if d.pitch_var:
        entry['pitchVar'] = d.pitch_var
    if d.vol_var:
        entry['volVar'] = d.vol_var
    if d.loop:
        entry['loopStart'] = round(loop_start, 6)
        entry['loopEnd'] = round(loop_end, 6)
    if d.groups:
        entry['groups'] = list(d.groups)
    entry['peakDb'] = st['peak_db']
    entry['lufs'] = st['lufs_m'] if not d.loop else st['lufs_i']
    entry.update(d.extra)
    entry.update(extra)
    st['time'] = round(time.time() - t0, 2)
    st['encoded'] = encoded
    return vname, entry, st, (x if keep_audio else None)


def def_fields(d):
    """Manifest fields that come from the sound definition (not from the rendered audio)."""
    e = {'group': d.name, 'bus': d.bus, 'volume': d.volume, 'positional': d.positional, 'refDistance': d.ref,
         'rolloff': d.rolloff, 'maxDistance': d.maxd, 'loop': bool(d.loop), 'preload': d.preload,
         'priority': d.priority}
    opt = {'maxVoices': d.max_voices, 'pitchVar': d.pitch_var, 'volVar': d.vol_var,
           'groups': list(d.groups) if d.groups else None}
    return e, opt


def meta_only(names):
    mpath = os.path.join(OUT, 'manifest.json')
    with open(mpath) as f:
        manifest = json.load(f)
    n_upd, missing = 0, []
    for name in names:
        d = REG[name]
        for v in range(d.variants):
            vn = d.variant_name(v)
            ent = manifest['sounds'].get(vn)
            if ent is None:
                missing.append(vn)
                continue
            e, opt = def_fields(d)
            ent.update(e)
            for k, val in opt.items():
                if val:
                    ent[k] = val
                else:
                    ent.pop(k, None)
            ent.update(d.extra)
            n_upd += 1
    with open(mpath, 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'meta-only: updated {n_upd} entries' + (f'; NOT BUILT (run a normal build): {missing}' if missing else ''))
    return 1 if missing else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--previews', action='store_true')
    ap.add_argument('--no-encode', action='store_true')
    ap.add_argument('-j', type=int, default=2)
    ap.add_argument('--clean', action='store_true', help='remove stale files not in registry')
    ap.add_argument('--meta-only', action='store_true',
                    help='only refresh definition-derived manifest fields (volume, distances, bus, priority, ...) '
                         'of already-built sounds; no synthesis or encoding')
    a = ap.parse_args()

    load_modules()
    pats = [p for p in a.only.split(',') if p]
    names = [n for n in REG if not pats or any(fnmatch.fnmatch(n, p) for p in pats)]
    if not names:
        print('no sounds match', a.only)
        return 1
    if a.meta_only:
        return meta_only(names)
    tasks = [(n, v, not a.no_encode, a.previews) for n in names for v in range(REG[n].variants)]
    print(f'building {len(tasks)} files from {len(names)} definitions ...', flush=True)
    t0 = time.time()
    results = []
    if a.j > 1:
        with mp.get_context('fork').Pool(a.j) as pool:
            for res in pool.imap(build_one, tasks):
                results.append(res)
                print(f'  {res[0]:32s} {res[2]["dur"]:7.2f}s  pk {res[2]["peak_db"]:6.1f}  '
                      f'L {res[2]["lufs_m"]:6.1f}  {res[2]["time"]:.1f}s{" enc" if res[2]["encoded"] else ""}',
                      flush=True)
    else:
        for tk in tasks:
            res = build_one(tk)
            results.append(res)
            print(f'  {res[0]:32s} {res[2]["dur"]:7.2f}s  pk {res[2]["peak_db"]:6.1f}  '
                  f'L {res[2]["lufs_m"]:6.1f}  {res[2]["time"]:.1f}s{" enc" if res[2]["encoded"] else ""}',
                  flush=True)

    # manifest (merge when building a subset)
    mpath = os.path.join(OUT, 'manifest.json')
    manifest = {'version': 1, 'sampleRate': dsp.SR, 'formats': ['ogg', 'm4a'], 'sounds': {}, 'groups': {}}
    if pats and os.path.exists(mpath):
        with open(mpath) as f:
            manifest = json.load(f)
    valid = set()
    for n in REG:
        for v in range(REG[n].variants):
            valid.add(REG[n].variant_name(v))
    manifest['sounds'] = {k: v for k, v in manifest.get('sounds', {}).items() if k in valid}
    for vname, entry, st, _ in results:
        manifest['sounds'][vname] = entry
    groups = {}
    for k in sorted(manifest['sounds']):
        e = manifest['sounds'][k]
        groups.setdefault(e['group'], []).append(k)
        for g in e.get('groups', []):
            groups.setdefault(g, []).append(k)
    manifest['groups'] = {g: sorted(v) for g, v in sorted(groups.items())}
    manifest['sounds'] = dict(sorted(manifest['sounds'].items()))
    manifest['count'] = len(manifest['sounds'])
    os.makedirs(OUT, exist_ok=True)
    with open(mpath, 'w') as f:
        json.dump(manifest, f, indent=1)

    # report
    rep_path = os.path.join(CACHE, 'report.json')
    rep = {}
    if os.path.exists(rep_path):
        with open(rep_path) as f:
            rep = json.load(f)
    for vname, entry, st, _ in results:
        rep[vname] = st
    rep = {k: v for k, v in rep.items() if k in valid}
    with open(rep_path, 'w') as f:
        json.dump(rep, f, indent=1, sort_keys=True)

    bad = [(k, s) for k, s in rep.items() if s['clip'] > 0 or abs(s['dc']) > 1e-3 or
           (s.get('seam') is not None and s['seam'] > 3)]
    for k, s in bad:
        print('  WARN', k, s)

    if a.previews:
        os.makedirs(os.path.join(PREV, 'sheets'), exist_ok=True)
        bygrp = {}
        for vname, entry, st, x in results:
            bygrp.setdefault(entry['group'], []).append((vname, x, st))
        # one sheet per definition group (up to 12 tiles)
        for g, items in bygrp.items():
            ent = [(vn, x, f'{st["dur"]}s pk{st["peak_db"]} L{st["lufs_m"]}' +
                    (f' seam{st.get("seam")}' if st.get('seam') is not None else '')) for vn, x, st in items[:12]]
            analysis.sheet(ent, os.path.join(PREV, 'sheets', g + '.png'), cols=2 if len(ent) > 1 else 1,
                           title=g)
    if not pats:  # full build: refresh the sound table in docs/assets/audio.md
        try:
            import doc_table
            doc_table.main()
        except Exception as e:  # documentation must never break the asset build
            print('  doc table not updated:', e)
    if a.clean:
        keep = {manifest['sounds'][k]['file'] for k in manifest['sounds']}
        for root, _, files in os.walk(OUT):
            for fn in files:
                if fn == 'manifest.json':
                    continue
                rel = os.path.relpath(os.path.join(root, fn), OUT)
                stem = os.path.splitext(rel)[0]
                if stem not in keep:
                    os.remove(os.path.join(root, fn))
                    print('  removed stale', rel)
    print(f'done: {len(results)} files in {time.time() - t0:.1f}s; manifest has {manifest["count"]} sounds')
    return 0


if __name__ == '__main__':
    sys.exit(main())
