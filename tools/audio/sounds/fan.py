"""Smelting Bay exhaust fan, unpowered: the 4 m, 7-blade steel rotor windmilling at 0.35 rad/s in the hall's
draught, on a worn, dry bearing.

One loop period is exactly one revolution, so each blade, the bearing's dry spot and the loose housing panel
sound once per loop, as they would on the real machine (every blade has its own fixed signature; the first one
is bent). The landmarks are spread over the revolution so the loop does not feel lopsided. Timeline from
loopStart (the loop starts and ends in a lull):
  * blade-pass "whum" k = 0..6 peaks at (k + 0.5) * 2.5646 s = 1.28, 3.85, 6.41, 8.98, 11.54, 14.11, 16.67 s;
    blade 0 (the bent one, 1.28 s) is a little longer and fuller, its tip fluttering in the wake
  * dry bearing creak: creaks from ~5.0 s, squeal centred at ~6.0 s, breaks up by ~6.6 s (the rotor's
    out-of-balance load sweeping over the dry spot of the worn bearing)
  * housing ticks: a single tick at ~10.26 s, a fainter double tick at ~15.39 s (both in lulls)
  * very low duct rumble underneath, swelling a little with every blade pass
"""
import numpy as np

from lib.registry import sound
from lib.dsp import (SR, TAU, N, tvec, curve, place, lp, hp, peaks, band_noise, shaped_noise, noise, fade,
                     periodic_lfnoise, lfnoise, smoothstep, rms, resonator_bank, decay_law, plate_modes, beam_modes,
                     tv_filter, additive, undb)
from lib.synth import metal_hit

# 2*pi / 0.35 rad/s = 17.95196 s per revolution; 7 * 123099 samples = 17.9519375 s (within one sample).
BLADES = 7
NBLADE = 123099
NREV = BLADES * NBLADE
TBLADE = NBLADE / SR          # 2.5645625 s between blade passes
PASS_T = [(k + 0.5) * TBLADE for k in range(BLADES)]
BENT = 0                      # index of the bent blade (passes at 1.28 s)
CREAK_T = 6.0                 # centre of the bearing squeal
TICKS = (10.26, 15.39)
BED_GAIN = 0.29
CREAK_GAIN = 0.5


def _halves(x, s_rise, s_fall):
    """Asymmetric gaussian bump: slow rise, slower fall (x = time from the peak)."""
    return np.exp(-0.5 * (x / np.where(x < 0, s_rise, s_fall)) ** 2)


def whum(r, level=1.0, bent=False, dur=3.6, tp=1.1):
    """One blade crossing the housing strut: a slug of air pushed through the duct. A broad low band-pass
    whose centre follows the blade's approach and wake (higher 'wh' on the approach, lower 'um' in the wake),
    a sub-bass pressure swell, a little air on top, and the duct's hollow cross-modes."""
    n = N(dur)
    t = tvec(n)
    x = t - tp
    s_r = 0.27 * r.uniform(0.92, 1.08)
    s_f = 0.46 * r.uniform(0.92, 1.10)
    if bent:  # the bent tip runs closer to the strut: a longer, fuller pulse with the tip fluttering in the wake
        s_r *= 1.12
        s_f *= 1.22
    env = _halves(x, s_r, s_f)
    fc = (65 + 110 * env ** 0.8) * (1 + 0.2 * np.tanh(-x * 2.5))
    src = noise(n, r, 'pink')
    body = tv_filter(src, 'bp', fc, 0.9)
    body = body / (rms(body) + 1e-12)
    body2 = tv_filter(src, 'bp', fc * 2.3, 1.4)
    body2 = body2 / (rms(body2) + 1e-12)
    woof = band_noise(n, r, 26, 80, 0.0) * _halves(x - 0.06, s_r * 1.1, s_f * 1.1)
    air = band_noise(n, r, 320, 1500, -3.0) * env ** 2.2
    y = (body * 0.8 + body2 * 0.2) * env + woof * 0.6 + air * 0.11
    if bent:
        y *= 1 + 0.18 * np.sin(TAU * 8.3 * t + r.uniform(0, TAU)) * smoothstep(0.0, 0.5, x + 0.3) * env
    y = peaks(y, [(50, 2.5, 4.0), (104, 3.0, 3.0), (150, 4.0, 2.0)])
    return y * level


def _slip_train(rc, amp, irregular, alt, r, pulse_ms=0.6):
    """Stick-slip pulse train following the (already jittered) rate rc, with pulse-to-pulse irregularity and
    optional period doubling (alt: every other slip stronger -> a rough subharmonic, as squeals do)."""
    n = len(rc)
    ph = np.cumsum(np.maximum(rc, 0.0)) / SR
    edges = np.nonzero(np.diff(np.floor(ph).astype(int)) > 0)[0]
    out = np.zeros(n)
    pm = max(2, N(pulse_ms / 1000.0))
    shape = np.exp(-np.arange(pm) / (pm / 4.0)) * (1 - np.exp(-np.arange(pm) / 2.0))
    for i, e in enumerate(edges):
        a = amp[e] * max(0.05, 1 + irregular[e] * r.standard_normal()) * (1 + alt[e] * (1 if i % 2 else -1))
        place(out, shape * a, e / SR)
    return out


def bearing_creak(r, dur=2.0, tail=0.6):
    """Dry shaft rubbing in a worn plain bearing at ~2 cm/s surface speed: sparse creaks that speed up and
    lock into a short squeal on a shaft/housing mode (pitch sagging like a moan), then break back into creaks.
    Short decays: a dry, close sound (the hall reverb adds the space at runtime)."""
    n = N(dur + tail)
    m = N(dur)
    T = [0.0, 0.30, 0.55, 0.68, 0.76, 0.95, 1.15, 1.30, 1.40, 1.55, 1.75, 2.0]
    R = [6.0, 11.0, 26.0, 105.0, 281.0, 300.0, 291.0, 262.0, 115.0, 42.0, 17.0, 7.0]
    rate = np.zeros(n)
    rate[:m] = curve(list(zip(T, R)), m, 'exp')
    lock = np.zeros(n)
    lock[:m] = curve([(0, 0), (0.66, 0), (0.78, 1), (1.28, 1), (1.42, 0), (dur, 0)], m)
    amp = np.zeros(n)
    amp[:m] = curve([(0, 0.25), (0.4, 0.45), (0.7, 0.8), (0.9, 1.0), (1.2, 0.9), (1.45, 0.7), (1.75, 0.45),
                     (dur, 0.0)], m)
    # the squeal is not clean: amplitude flutter, two brief losses of lock (chatter) and a moment of period
    # doubling in the middle
    brk = np.zeros(n)
    for tb in (r.uniform(0.86, 0.92), r.uniform(1.06, 1.14)):
        brk[:m] = np.maximum(brk[:m], curve([(0, 0), (tb - 0.02, 0), (tb, 1), (tb + 0.025, 1), (tb + 0.045, 0),
                                             (dur, 0)], m))
    alt = np.zeros(n)
    alt[:m] = curve([(0, 0), (0.97, 0), (1.0, 0.4), (1.1, 0.4), (1.14, 0), (dur, 0)], m)
    amp *= (1 + 0.22 * lock * lfnoise(n, 22.0, r)) * (1 - 0.45 * brk)
    # timing jitter: loose while creaking, nearly locked (fast roughness + slow sag/wobble) while squealing
    jit = 0.35 * (1 - lock) + 0.012 * lock + 0.2 * brk
    rc = rate * (1 + jit * lfnoise(n, 35.0, r) + 0.006 * lock * lfnoise(n, 6.0, r))
    exc = _slip_train(rc, amp, 0.45 * (1 - lock) + 0.05 + 0.4 * brk, alt, r)
    shaft = beam_modes(r.uniform(228, 240), 6, r, jitter=0.01)
    house = plate_modes(r.uniform(140, 160), 28, r, aspect=1.3, fmax=5200)
    fs = np.concatenate([shaft, house])
    gains = np.concatenate([r.uniform(0.6, 1.0, len(shaft)), r.uniform(0.2, 0.7, len(house))])
    y = resonator_bank(exc, fs, decay_law(fs, 0.11, 1000.0, 0.5, tmin=0.02, tmax=0.45), gains)
    y = y / (rms(y[:m]) + 1e-12)
    # friction locked onto the mode: a bowed-like harmonic tone riding the squeal
    tone = additive(np.maximum(rc, 1.0), [(1, 1.0), (2, 0.55), (3, 0.4), (4, 0.22), (5, 0.15), (6, 0.09),
                                          (8, 0.05)], n)
    tone *= lock * (1 - brk) * amp
    grind = band_noise(n, r, 900, 5000, -2.0) * amp * (0.4 + 0.6 * lock)
    y = y + tone * 0.5 + grind * 0.08
    y = lp(hp(y, 130, 2), 7000, 2)
    return fade(y, 0.002, tail * 0.8)


def housing_tick(r, f11, level):
    """Loose sheet-steel housing panel ticking (bolt slip / oil-canning): sharp, short, mid-high modes."""
    y = metal_hit(r, 0.8, f11=f11, count=50, aspect=1.6, t60=0.15, f_ref=1000.0, alpha=0.6, tau=0.0001,
                  fmax=7000.0, crack=0.25, crack_band=(2000, 8000))
    return fade(hp(y, 380, 2), 0.0005, 0.25) * level


@sound('amb_fan_slow_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -24.0), ceiling=-3.0,
       volume=0.7, ref=6.0, rolloff=1.0, maxd=100, priority=2, max_voices=2,
       desc='4 m exhaust fan windmilling unpowered at 0.35 rad/s, one revolution per loop (17.95 s exactly '
            'periodic): seven soft low blade-pass whums (peaks at 1.28 + k x 2.565 s), one dry bearing '
            'creak-squeal at ~6.0 s, faint housing ticks at ~10.3 / 15.4 s, very low duct rumble')
def amb_fan_slow_loop(v, r):
    n = NREV
    out = np.zeros(n)
    swell = np.zeros(n)
    tp = 1.1
    for k, tk in enumerate(PASS_T):
        lv = undb(r.normal(0.0, 0.8)) * (undb(0.5) if k == BENT else 1.0)
        w = whum(r, lv, bent=(k == BENT), tp=tp)
        place(out, w, tk - tp, wrap=True)
        ev = _halves(tvec(N(3.6)) - tp, 0.3, 0.5)
        place(swell, ev, tk - tp, wrap=True)
    swell = swell / (swell.max() + 1e-12)
    bed = shaped_noise(n, r, lambda f: smoothstep(14, 26, f) * (1 - smoothstep(60, 150, f)) *
                       (np.maximum(f, 20.0) / 40.0) ** -0.4 *
                       (1 + 1.0 * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / 50.0) / 0.22) ** 2)))
    bed *= (1 + 0.2 * periodic_lfnoise(n, 11, r)) * (0.7 + 0.6 * swell)
    out += bed * BED_GAIN
    cr = bearing_creak(r)
    place(out, cr * CREAK_GAIN, CREAK_T - 1.03, wrap=True)  # the squeal (lock 0.78-1.28 s) centred on CREAK_T
    # tick levels: just at the edge of audibility over the hall beds at ~30 m, clear from ~12 m
    place(out, housing_tick(r, r.uniform(80, 100), 2.8), TICKS[0], wrap=True)
    place(out, housing_tick(r, r.uniform(110, 135), 1.9), TICKS[1], wrap=True)
    place(out, housing_tick(r, r.uniform(110, 135), 1.4), TICKS[1] + 0.083, wrap=True)
    return out
