"""Synthesized stereo convolution impulse responses for the runtime reverb zones + helmet.

All IRs are unit-energy (sum of h^2 per channel averaged == 1), so the engine runs ConvolverNode with
normalize=false and send gains mean the same thing in every zone."""
import numpy as np

from lib.registry import sound
from lib.dsp import rng
from lib.reverb import synth_ir, box_modes

C = 343.0

SPECS = {
    'corridor': dict(
        dur=1.7, predelay=0.003, mix_time=0.025, dims=(3.0, 40.0, 3.0), src=(1.0, 18.0, 1.5), rcv=(2.0, 22.0, 1.7),
        beta=0.88, er_max=0.06, hf_loss=0.85, er_level=0.9,
        t60={63: 1.1, 125: 1.25, 250: 1.3, 500: 1.25, 1000: 1.2, 2000: 1.05, 4000: 0.85, 8000: 0.6, 16000: 0.35},
        flutter=[dict(period=2 * 3.0 / C, t60=0.75, level=0.45, start=2 * 3.0 / C * 0.5)],
        modes=[(180, 1.4, 0.22), (247, 1.3, 0.18), (391, 1.2, 0.14), (622, 1.1, 0.1), (1150, 0.9, 0.07),
               (1730, 0.8, 0.05)]),
    'room': dict(
        dur=2.6, predelay=0.008, mix_time=0.035, dims=(12.0, 12.0, 7.0), src=(4.0, 5.0, 1.5), rcv=(7.5, 7.0, 1.7),
        beta=0.86, er_max=0.08, hf_loss=0.84, er_level=0.8,
        t60={63: 1.9, 125: 1.95, 250: 1.9, 500: 1.8, 1000: 1.75, 2000: 1.55, 4000: 1.25, 8000: 0.85, 16000: 0.45},
        flutter=[dict(period=2 * 12.0 / C, t60=1.0, level=0.18, start=0.04)],
        modes=[(m[0], 2.0, 0.06) for m in box_modes((12.0, 12.0, 7.0), 70.0)] +
              [(212, 1.9, 0.1), (333, 1.8, 0.08), (517, 1.7, 0.06), (890, 1.5, 0.05)]),
    'hall': dict(
        dur=9.5, predelay=0.075, mix_time=0.26, dims=(40.0, 80.0, 40.0), src=(20.0, 30.0, 2.0),
        rcv=(22.0, 45.0, 12.0), beta=0.9, er_max=0.35, hf_loss=0.86, er_level=0.55,
        t60={31.5: 8.5, 63: 8.5, 125: 8.0, 250: 7.6, 500: 7.0, 1000: 6.4, 2000: 5.0, 4000: 3.4, 8000: 2.0,
             16000: 1.0},
        flutter=[dict(period=2 * 40.0 / C, t60=4.0, level=0.12, start=0.12)],
        modes=[(43, 9.0, 0.28), (61, 9.0, 0.22), (87, 8.5, 0.28), (131, 8.0, 0.22), (176, 7.5, 0.18),
               (263, 7.0, 0.13), (412, 6.5, 0.09), (587, 6.0, 0.07), (933, 5.0, 0.05)]),
    'airlock': dict(
        dur=1.5, predelay=0.002, mix_time=0.012, dims=(6.0, 6.0, 4.0), src=(2.0, 2.5, 1.5), rcv=(3.5, 3.2, 1.7),
        beta=0.92, er_max=0.05, hf_loss=0.88, er_level=1.0,
        t60={63: 1.3, 125: 1.2, 250: 1.1, 500: 1.0, 1000: 0.95, 2000: 0.85, 4000: 0.7, 8000: 0.5, 16000: 0.3},
        flutter=[dict(period=2 * 6.0 / C, t60=0.9, level=0.32, start=0.017),
                 dict(period=2 * 4.0 / C, t60=0.7, level=0.2, start=0.012)],
        modes=[(m[0], 1.35, 0.3 / m[1]) for m in box_modes((6.0, 6.0, 4.0), 160.0)] +
              [(310, 1.2, 0.2), (520, 1.1, 0.15), (870, 1.0, 0.12), (1340, 0.8, 0.1), (2210, 0.6, 0.06)]),
    'helmet': dict(
        dur=0.16, predelay=0.0002, mix_time=0.002, dims=(0.32, 0.30, 0.34), src=(0.16, 0.07, 0.12),
        rcv=(0.16, 0.16, 0.18), beta=0.9, er_max=0.006, hf_loss=0.9, er_level=1.2,
        t60={125: 0.05, 500: 0.08, 1000: 0.07, 2000: 0.06, 4000: 0.045, 8000: 0.03, 16000: 0.02},
        modes=[(520, 0.09, 0.6), (1150, 0.07, 0.4), (2400, 0.05, 0.3), (3900, 0.04, 0.18)], lowcut=80.0),
}

_CACHE = {}


def get_ir(zone):
    """Memoized IR array (n, 2) — also used to bake distance reverb into far-away one-shots."""
    if zone not in _CACHE:
        spec = dict(SPECS[zone])
        _CACHE[zone] = synth_ir(rng('ir_' + zone, 0), **spec)
    return _CACHE[zone]


def _reg(zone):
    @sound('ir_' + zone, cat='ir', bus='ir', stereo=True, norm=('none',), fade_in=0.0, fade_out=0.02,
           positional=False, preload=True, priority=10,
           desc=f'synthesized stereo impulse response: {zone}', extra={'ir': zone, 'irEnergy': 1.0})
    def gen(v, r):
        return get_ir(zone)
    return gen


for _z in SPECS:
    _reg(_z)
