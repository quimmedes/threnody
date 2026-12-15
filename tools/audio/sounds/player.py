"""Player body sounds inside the sealed Mk.IV helmet: breathing (calm/exerted/injured, inhale/exhale),
heartbeat (normal/fast single lub-dub, sequenced by the engine), pain grunts, death."""
import numpy as np

from lib.registry import sound
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place,
                     mix, pad_to, fade, sat, stft_apply, formant_gain, glottal, vowel_track, VOWELS, bubbles, rms,
                     peak, smoothstep)
from lib.synth import small_click, voice, pulse_rattle, thump, motor_whine


def helmet_eq(x, amount=1.0):
    """Sealed helmet coloration: cavity resonances, faceplate HF loss, no sub rumble."""
    x = hp(x, 110, 2)
    x = peaks(x, [(680, 2.2, 5.0 * amount), (1900, 3.0, 4.0 * amount), (3400, 4.0, 2.5 * amount)])
    return eq(x, 'highshelf', 7000, 0.7, -7.0 * amount)


def breath(r, kind, dur, intensity=0.5, voiced=0.0, f0=120.0, rasp=0.5, shaky=0.0, wet=0.0, tract=None):
    n = N(dur)
    t = tvec(n)
    if kind == 'in':
        env = curve([(0, 0), (dur * 0.18, 0.5), (dur * 0.55, 1.0), (dur * 0.84, 0.65), (dur, 0)], n)
    else:
        env = curve([(0, 0), (dur * 0.06, 1.0), (dur * 0.3, 0.78), (dur * 0.7, 0.32), (dur, 0)], n)
    if shaky:
        rate = r.uniform(6.5, 9.5)
        trem = 0.5 + 0.5 * np.sin(TAU * np.cumsum(rate * (1 + 0.25 * lfnoise(n, 3, r))) / SR)
        env = env * (1 - shaky * 0.6 * trem)
        for _ in range(r.integers(1, 3)):  # catches: brief interruptions of the airflow
            c = r.uniform(0.2, 0.75) * dur
            env *= 1 - 0.85 * np.exp(-0.5 * ((t - c) / 0.025) ** 2)
    flow = env
    if tract is None:
        base = np.array(VOWELS['h' if kind == 'in' else 'uh'], float) * r.uniform(0.94, 1.06)
    else:
        base = np.array(VOWELS[tract], float)
    F = np.repeat(base[:, None], n, axis=1)
    if kind == 'in':  # mouth slightly closing as the inhale finishes
        F[0] *= curve([(0, 1.0), (dur, 0.8)], n)
    B = np.array([np.full(n, b) for b in [260, 300, 380, 450, 600]]) * (1.4 - 0.4 * intensity)
    x = noise(n, r)
    lift = 0.55 + 0.45 * intensity

    def g(freqs, times):
        idx = np.clip((times * SR).astype(int), 0, n - 1)
        fl = flow[idx]
        tilt = (np.maximum(freqs, 600.0)[:, None] / 1500.0) ** (-1.1 + 0.75 * fl[None, :] * lift)
        lf = np.log2(np.maximum(freqs, 1.0))
        hpw = smoothstep(np.log2(150.0), np.log2(500.0), lf)[:, None]  # turbulence has little energy down low
        return formant_gain(freqs, F[:, idx], B[:, idx]) * tilt * hpw
    turb = stft_apply(x, g) * flow
    turb /= rms(turb) + 1e-12
    layers = [turb]
    if kind == 'in' and rasp:
        fl_rate = r.uniform(28, 45)
        rs = band_noise(n, r, 2500, 9500, -1.0) * flow ** 2 * (1 + 0.3 * np.sin(TAU * fl_rate * t))
        layers.append(rs * rasp * 0.6)
    if kind == 'out':
        ck = small_click(r, 700, 3200, 5, 0.012, 0.04, tau=0.0003, crack=0.2)
        layers.append(pad_to(ck, n) * 0.5)
        flap = 1 + 0.35 * np.sin(TAU * r.uniform(35, 60) * t) * smoothstep(0.0, 0.05, t)
        layers[0] = layers[0] * flap
    if voiced:
        f0c = f0 * (1 + 0.04 * lfnoise(n, 4, r)) * curve([(0, 0.92), (dur * 0.3, 1.0), (dur, 0.85)], n)
        Fv, Bv = vowel_track([(0, 'uh'), (dur, 'er' if kind == 'out' else 'uh')], n)
        vo = voice(f0c, Fv, Bv, r, oq=0.62, jitter=0.02, shimmer=0.08, breath=0.5)
        layers.append(vo * flow ** 1.5 * voiced)
    if wet:
        bw = bubbles(dur, 70, 180, 900, r, amp=1.0, rise=0.12, damp_scale=2.5)
        layers.append(bw / (rms(bw) + 1e-9) * wet * 0.25 * flow)
    y = mix(*layers)[:n]
    y = helmet_eq(y)
    return fade(y, 0.01, 0.03)


BREATH_DUR = {  # (inhale range, exhale range) seconds
    'calm': ((1.05, 1.45), (1.3, 1.9)),
    'exert': ((0.42, 0.62), (0.48, 0.75)),
    'hurt': ((0.65, 1.05), (0.85, 1.35)),
}


def _breath_def(state, kind):
    lo, hi = BREATH_DUR[state][0 if kind == 'in' else 1]
    vol = {'calm': 0.27, 'exert': 0.27, 'hurt': 0.23}[state]
    target = {'calm': -20.0, 'exert': -18.0, 'hurt': -19.0}[state]

    @sound(f'breath_{state}_{kind}', variants=6, cat='player', bus='voice', positional=False, norm=('lufs', target),
           volume=vol, priority=4, max_voices=2,
           desc=f'{state} {"inhale" if kind == "in" else "exhale"} inside sealed helmet '
                '(filter canister rasp / exhale valve)',
           extra={'breathState': state, 'breathPhase': kind})
    def gen(v, r):
        dur = r.uniform(lo, hi)
        if state == 'calm':
            return breath(r, kind, dur, intensity=0.25, rasp=0.35)
        if state == 'exert':
            return breath(r, kind, dur, intensity=0.95, rasp=0.8, voiced=0.12 if kind == 'out' else 0.04,
                          f0=r.uniform(115, 140))
        return breath(r, kind, dur, intensity=0.6, rasp=0.5, shaky=0.7, wet=0.5,
                      voiced=0.25 if kind == 'out' else 0.06, f0=r.uniform(100, 125))
    return gen


for _s in ('calm', 'exert', 'hurt'):
    for _k in ('in', 'out'):
        _breath_def(_s, _k)


def heart(r, s2_delay, force):
    """Single lub-dub as heard from inside a helmet (bone conduction): sub thumps + harmonics for small speakers."""
    dur = s2_delay + 0.35
    n = N(dur)
    s1 = thump(0.3, 70 * force, 38, 0.025, 0.11, attack=0.006)
    s1 += lp(noise(N(0.3), r), 180, 2) * env_ad(N(0.3), 0.004, 0.06) * 0.25
    s2 = thump(0.25, 85 * force, 48, 0.02, 0.08, attack=0.004) * 0.75
    s2 += lp(noise(N(0.25), r), 220, 2) * env_ad(N(0.25), 0.003, 0.04) * 0.2
    y = np.zeros(n)
    place(y, s1, 0.0)
    place(y, s2, s2_delay)
    y = sat(y * 1.8, 2.0) * 0.6  # harmonics so it reads on small speakers
    y = lp(y, 400, 2)
    return fade(y, 0.002, 0.05)


@sound('heart_normal', cat='player', bus='voice', positional=False, norm=('peak', -3.0), volume=0.19, priority=4,
       desc='single lub-dub, relaxed spacing (engine sequences at variable BPM)', extra={'s2': 0.3})
def heart_normal(v, r):
    return heart(r, 0.3, 1.0)


@sound('heart_fast', cat='player', bus='voice', positional=False, norm=('peak', -3.0), volume=0.22, priority=4,
       desc='single forceful lub-dub, tight spacing (stress / low health)', extra={'s2': 0.2})
def heart_fast(v, r):
    return heart(r, 0.2, 1.25)


def grunt(r, dur, f0pts, vowels, oq=0.45, rough=0.0, sub=0.0, breath_amt=0.3, push=1.0):
    n = N(dur)
    f0 = curve([(t * dur, f) for t, f in f0pts], n) * (1 + 0.025 * lfnoise(n, 7, r))
    F, B = vowel_track([(t * dur, vw) for t, vw in vowels], n, scale=r.uniform(0.95, 1.05))
    y = voice(f0, F, B, r, oq=oq, jitter=0.018, shimmer=0.07, breath=breath_amt, rough=rough, sub=sub,
              drive=2.5 * push, asym=0.2)
    env = curve([(0, 0), (0.012, 1.0), (dur * 0.35, 0.85), (dur * 0.75, 0.45), (dur, 0)], n)
    y = y * env
    tn = N(0.3)
    tail = band_noise(tn, r, 300, 4000, -4) * curve([(0, 0), (0.08, 1), (0.3, 0)], tn) * 0.08
    y = mix(y, np.concatenate([np.zeros(n - N(0.1)), tail]))
    return helmet_eq(y, 0.8)


@sound('player_pain', variants=4, cat='player', bus='voice', positional=False, norm=('lufs', -15.0), volume=0.6,
       priority=5, max_voices=1, desc='pain grunts inside helmet (pressed phonation, glottal onset)')
def player_pain(v, r):
    sets = [
        (0.38, [(0, 150), (0.2, 185), (1, 120)], [(0, 'uh'), (0.6, 'uh'), (1, 'ng')]),
        (0.5, [(0, 170), (0.3, 205), (1, 135)], [(0, 'a'), (0.5, 'uh'), (1, 'ng')]),
        (0.3, [(0, 140), (0.4, 160), (1, 110)], [(0, 'uh'), (1, 'er')]),
        (0.62, [(0, 190), (0.25, 230), (0.6, 170), (1, 120)], [(0, 'ae'), (0.4, 'a'), (1, 'uh')]),
    ]
    d, f0, vw = sets[v]
    return grunt(r, d * r.uniform(0.95, 1.08), f0, vw, rough=0.15 if v == 3 else 0.05, sub=0.08 * (v % 2))


@sound('player_death', cat='player', bus='voice', positional=False, norm=('lufs', -14.0), volume=0.62, priority=6,
       desc='strangled cry → gurgle → last rattling exhale → suit electronics power-down whine')
def player_death(v, r):
    dur = 3.2
    n = N(dur)
    out = np.zeros(n)
    cry = grunt(r, 0.95, [(0, 165), (0.25, 215), (0.6, 180), (1, 105)], [(0, 'ae'), (0.4, 'a'), (1, 'uh')],
                oq=0.4, rough=0.3, sub=0.25, push=1.3)
    place(out, cry, 0.0)
    gn = N(0.9)
    f0 = curve([(0, 105), (0.9, 80)], gn)
    F, B = vowel_track([(0, 'uh'), (0.9, 'o')], gn, scale=0.95)
    gur = voice(f0, F, B, r, oq=0.5, jitter=0.05, shimmer=0.2, sub=0.4, breath=0.6) * \
        curve([(0, 0), (0.08, 0.6), (0.6, 0.35), (0.9, 0)], gn)
    bb = bubbles(0.9, 120, 140, 700, r, amp=1.0, rise=0.15, damp_scale=2.0)
    gur = mix(gur * 0.6, bb / (rms(bb) + 1e-9) * 0.25 * curve([(0, 0.4), (0.2, 1), (0.9, 0)], gn))
    place(out, helmet_eq(gur), 0.8)
    rn = N(1.3)
    rat = pulse_rattle(1.3, curve([(0, 24), (1.3, 14)], rn), r, pulse_ms=5)
    F, B = vowel_track([(0, 'h'), (1.3, 'h')], rn, bw_scale=2.5)
    from lib.dsp import formant_filter
    rat = formant_filter(rat, F, B) * curve([(0, 0), (0.1, 1), (0.7, 0.5), (1.3, 0)], rn)
    rat /= rms(rat) + 1e-9
    exh = band_noise(rn, r, 200, 4000, -4) * curve([(0, 0), (0.05, 1), (1.3, 0)], rn) * 0.6
    place(out, helmet_eq(mix(rat * 0.35, exh)) * 0.6, 1.55)
    wn = N(1.6)
    whine = motor_whine(1.6, curve([(0, 1900), (1.6, 140)], wn, 'exp'), r, harmonics=((1, 1), (2, 0.3), (3, 0.1)),
                        rough=0.02) * curve([(0, 0), (0.1, 1), (1.6, 0)], wn) * 0.05
    place(out, whine, 1.5)
    return fade(out, 0.002, 0.3)
