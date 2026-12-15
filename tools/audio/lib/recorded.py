"""Recorded source clips (tools/audio/recordings/; origin and licences in SOURCES.md there).

Generators return these like synthesized audio, so loudness normalization, fades, loop padding, encoding and the
manifest are the registry's job as for every other sound.
"""
import os
import subprocess

import numpy as np

from .dsp import SR, N, speed

REC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'recordings')


def clip(rel, start=0.0, end=None, rate=1.0, mono=True, silence_db=-48.0):
    """A recording decoded to float at the library rate, cut to [start, end) seconds and stripped of leading and
    trailing silence. `rate` > 1 plays it faster and higher (a smaller throat)."""
    cmd = ['ffmpeg', '-v', 'error', '-i', os.path.join(REC, rel), '-f', 'f32le', '-ac', '1' if mono else '2',
           '-ar', str(SR), '-']
    x = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.float32).astype(float)
    if not mono:
        x = x.reshape(-1, 2)
    x = x[N(start):N(end) if end is not None else None]
    env = np.abs(x) if mono else np.abs(x).max(axis=1)
    live = np.nonzero(env > env.max() * 10 ** (silence_db / 20))[0]
    x = x[max(0, live[0] - N(0.004)):live[-1] + N(0.02)]
    return speed(x, rate)


def seamless(x, overlap):
    """Exactly periodic loop body: the last `overlap` seconds are cross-faded (equal power) into the start."""
    k = N(overlap)
    t = (np.arange(k) + 0.5) / k
    a, b = np.sin(0.5 * np.pi * t), np.cos(0.5 * np.pi * t)
    if x.ndim == 2:
        a, b = a[:, None], b[:, None]
    y = x[:len(x) - k].copy()
    y[:k] = x[:k] * a + x[len(x) - k:] * b
    return y


def shots(x, count, length, pre=0.004, floor_db=-12.0):
    """Split a take holding several gunshots into `count` clips of `length` seconds, each starting at an onset
    (first sample within `floor_db` of the take's peak, then the next one after the clip ends)."""
    env = np.abs(x) if x.ndim == 1 else np.abs(x).max(axis=1)
    thr = env.max() * 10 ** (floor_db / 20)
    out, i = [], 0
    while len(out) < count:
        hit = np.nonzero(env[i:] > thr)[0]
        if not len(hit):
            raise ValueError(f'only {len(out)} of {count} shots found')
        s = max(0, i + hit[0] - N(pre))
        out.append(x[s:s + N(length)])
        i = s + N(length)
    return out
