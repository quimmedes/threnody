"""Adaptive score stems (all exactly 36.0 s = 12 bars @ 80 BPM, sample-locked so the engine can layer them),
stingers and the ending sting. Synthesis: bowed-string ensembles (BLEP saws + vibrato + body formants + bow
noise), brass swells (saw stacks with envelope-tracking low-pass + rasp), modal metal percussion, membranes,
inharmonic bowed-metal drones. Tonal centre D, Phrygian/Locrian colours (Eb, Ab tritone) for dread."""
import numpy as np
from scipy import signal as sps

from lib.registry import sound
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place,
                     mix, pad_to, fade, sat, decay_law, plate_modes, tube_modes, rms, peak, limit, additive,
                     tv_filter, stereo, rng, smoothstep, osc_saw_blep, shaped_noise, periodic_lfnoise, fft_filter,
                     modes_ir, contact_pulse, excite, onepole_lp, periodic_process)
from lib.synth import thump, noise_burst, metal_hit, modal_hit, small_click
from sounds.irs import get_ir

BPM = 80.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
LOOP = 12 * BAR  # 36.0 s


def hz(note):
    """note name like 'D2', 'Eb3', 'G#1' → Hz (A4 = 440)."""
    names = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    k = names[note[0]]
    i = 1
    if note[1] in '#b':
        k += 1 if note[1] == '#' else -1
        i = 2
    octv = int(note[i:])
    midi = 12 * (octv + 1) + k
    return 440.0 * 2 ** ((midi - 69) / 12)


def snap(f, L=LOOP):
    return round(f * L) / L


def circ_conv2(x, ir):
    """Circular stereo convolution of a periodic stereo/mono signal with a stereo IR."""
    n = len(x)
    out = []
    for c in range(2):
        xc = x[:, c] if x.ndim == 2 else x
        h = pad_to(ir[:n, c], n)
        out.append(np.real(np.fft.ifft(np.fft.fft(xc) * np.fft.fft(h))))
    return np.stack(out, axis=1)


def reverb2(x, zone='hall', wet=0.35, circular=False, tail=None):
    ir = get_ir(zone)
    if circular:
        return (x if x.ndim == 2 else stereo(x)) + wet * circ_conv2(x, ir)
    xs = x if x.ndim == 2 else stereo(x)
    n = len(xs) + (len(ir) if tail is None else N(tail))
    out = np.zeros((n, 2))
    out[:len(xs)] += xs
    for c in range(2):
        y = sps.fftconvolve(xs[:, c], ir[:, c])[:n]
        out[:len(y), c] += wet * y
    return out


# ---------------------------------------------------------------------------- instruments
def string_note(r, f, dur, attack=0.06, release=0.25, vib=5.2, vib_depth=0.0035, voices=4, detune=0.004,
                bright=0.5, body='cello', bow=0.08, tremolo=0.0):
    n = N(dur + release)
    t = tvec(n)
    env = curve([(0, 0), (attack, 1.0), (dur, 0.85), (dur + release, 0)], n)
    if tremolo:
        env = env * (0.55 + 0.45 * np.abs(np.sin(TAU * tremolo * t + r.uniform(0, 6))))
    y = np.zeros(n)
    for k in range(voices):
        dv = 1 + detune * r.uniform(-1, 1)
        vb = 1 + vib_depth * np.sin(TAU * vib * r.uniform(0.9, 1.1) * t + r.uniform(0, TAU)) * smoothstep(0.1, 0.4, t)
        ft = f * dv * vb * (1 + 0.0015 * lfnoise(n, 3, r))
        y += osc_saw_blep(ft, r.uniform(0, 1))
    y /= voices
    fc = f * (3 + 10 * bright) * (0.4 + 0.6 * env)
    y = tv_filter(y, 'lp', np.minimum(fc, 16000), 0.7, block=64)
    if body == 'cello':
        y = peaks(y, [(230, 1.5, 5), (420, 2.0, 3), (1250, 1.5, 4), (2900, 2.5, 2)])
    elif body == 'violin':
        y = peaks(y, [(480, 1.5, 4), (1100, 2.0, 2), (2700, 1.5, 5), (4500, 2.0, 2)])
    else:  # bass
        y = peaks(y, [(110, 1.5, 4), (260, 2.0, 3), (900, 1.5, 2)])
    if bow:
        bn = band_noise(n, r, 1500, 7000) * (0.5 + 0.5 * np.sin(TAU * np.cumsum(np.full(n, f)) / SR) ** 2)
        y = y + bow * bn * rms(y) / (rms(bn) + 1e-9)
    return y * env


def brass(r, f, dur, attack=0.35, release=0.6, voices=3, rasp=0.25, peak_bright=1.0):
    n = N(dur + release)
    t = tvec(n)
    env = curve([(0, 0), (attack, 1.0), (dur * 0.7, 0.9), (dur, 0.75), (dur + release, 0)], n)
    y = np.zeros(n)
    for k in range(voices):
        ft = f * (1 + 0.003 * r.uniform(-1, 1)) * (1 + 0.002 * lfnoise(n, 4, r))
        y += osc_saw_blep(ft, r.uniform(0, 1))
    y /= voices
    fc = f * (1.5 + 14 * env ** 2 * peak_bright)
    y = tv_filter(y, 'lp', np.minimum(fc, 14000), 1.1, block=64)
    if rasp:
        y = y * (1 + rasp * env * np.sin(TAU * np.cumsum(np.full(n, f * 0.5)) / SR))
    y = sat(y * 1.5, 1.4)
    return peaks(y, [(500, 1.2, 3), (1200, 1.5, 2)]) * env


def membrane(r, f, dur=1.2, tau_n=0.02):
    """Low drum: pitch-dropping fundamental + inharmonic membrane modes + skin noise."""
    n = N(dur)
    y = thump(dur, f * 1.6, f, 0.03, dur * 0.7)
    ratios = [1.59, 2.14, 2.3, 2.65, 2.92]
    y += modes_ir([f * q for q in ratios], [dur * 0.3] * 5, [0.35, 0.25, 0.2, 0.12, 0.1], n)
    y += lp(noise_burst(dur, 60, 3000, r, attack=0.0005, t60=tau_n * 3), 1500, 2) * 0.4
    return y


def metal_perc(r, kind, dur=0.8):
    if kind == 'anvil':
        return modal_hit(r, plate_modes(r.uniform(700, 900), 18, r, aspect=1.3, fmax=12000),
                         decay_law(np.ones(18), 0.6) * r.uniform(0.5, 1.2, 18), r.uniform(0.3, 1, 18), dur,
                         tau=0.00008, crack=0.3)
    if kind == 'pipe':
        fs = tube_modes(r.uniform(300, 420), 10, r, jitter=0.01, stretch=1.08)
        return modal_hit(r, fs, decay_law(fs, 0.9, 400, 0.4), 0.8 ** np.arange(10), dur, tau=0.0001)
    if kind == 'sheet':
        return metal_hit(r, dur, f11=r.uniform(60, 90), count=70, aspect=1.8, t60=0.7, tau=0.0004, crack=0.2)
    # chain / rattle
    y = np.zeros(N(dur))
    for _ in range(8):
        place(y, small_click(r, 1500, 8000, 5, 0.06, 0.1) * r.uniform(0.2, 1), r.uniform(0, 0.08))
    return y


def bowed_metal(r, f, dur, inharm=1.18, count=7, beat_hz=0.25, L=None):
    """Bowed cymbal / waterphone-like sustained inharmonic tone (periodic if L given)."""
    n = N(dur)
    t = tvec(n)
    y = np.zeros(n)
    for k in range(count):
        fk = f * (k + 1) ** inharm * (1 + 0.003 * r.standard_normal())
        if L:
            fk = snap(fk, L)
        a = (1.0 / (k + 1)) * r.uniform(0.5, 1.0)
        am = 1 + 0.5 * (periodic_lfnoise(n, int(r.integers(2, 6)) * 2, r) if L else lfnoise(n, 0.3, r))
        y += a * am * np.sin(TAU * fk * t + r.uniform(0, TAU))
    return y


# ---------------------------------------------------------------------------- stems
def wrap_events(L, events):
    """events: list of (t, signal) mono or stereo → periodic stereo buffer."""
    n = N(L)
    out = np.zeros((n, 2))
    for t0, s in events:
        place(out, s, t0, wrap=True)
    return out


@sound('mus_drone_a', cat='mus', bus='music', loop=True, stereo=True, norm=('lufsi', -24.0), ceiling=-4.0,
       volume=0.65, positional=False, preload=False, priority=3,
       desc='low dissonant pad: D sub + D/A/Eb detuned saw cluster under a slowly breathing filter (36 s loop)')
def mus_drone_a(v, r):
    L = LOOP
    n = N(L)
    t = tvec(n)
    chans = []
    for ch in range(2):
        rr = rng('drone_a', ch)
        y = np.zeros(n)
        for note, a in [('D2', 1.0), ('A2', 0.6), ('Eb3', 0.45), ('D3', 0.5), ('Ab3', 0.18)]:
            for k in range(3):
                f = snap(hz(note) * (1 + 0.0025 * (k - 1) + 0.0007 * ch))
                y += a * osc_saw_blep(np.full(n, f), rr.uniform(0, 1)) / 3
        cut = 220 + 520 * (0.5 + 0.5 * np.sin(TAU * t / L + ch * 0.3)) * (0.7 + 0.3 * periodic_lfnoise(n, 6, rr))
        y = periodic_process(lambda a, c: tv_filter(a, 'lp', c, 1.6, block=128), y, cut)
        sub = np.sin(TAU * snap(hz('D1')) * t) * 0.6
        breathe = 0.75 + 0.25 * np.sin(TAU * 3 * t / L + rr.uniform(0, TAU))
        air = shaped_noise(n, rr, lambda f: smoothstep(400, 900, f) * (1 - smoothstep(2500, 5000, f))) * 0.03
        chans.append(y * breathe * 0.5 + sub + air)
    x = np.stack(chans, axis=1)
    return circ_conv2(x, get_ir('hall')) * 0.3 + x


@sound('mus_drone_b', cat='mus', bus='music', loop=True, stereo=True, norm=('lufsi', -26.0), ceiling=-4.0,
       volume=0.55, positional=False, preload=False, priority=3,
       desc='eerie high layer: bowed-metal inharmonic tones (Ab/A beating), glassy harmonics, granular air '
            '(36 s loop)')
def mus_drone_b(v, r):
    L = LOOP
    n = N(L)
    t = tvec(n)
    chans = []
    for ch in range(2):
        rr = rng('drone_b', ch)
        y = bowed_metal(rr, hz('Ab3'), L, inharm=1.2, L=L) * 0.6 + bowed_metal(rr, hz('A3'), L, inharm=1.16, L=L) * 0.5
        y *= 0.5 + 0.5 * (0.5 + 0.5 * np.sin(TAU * 2 * t / L + ch))
        gl = np.zeros(n)
        for note in ['D5', 'Eb5', 'A5']:
            gl += np.sin(TAU * snap(hz(note)) * t) * (0.5 + 0.5 * periodic_lfnoise(n, 8, rr)) ** 2 * 0.15
        gr = np.zeros(n)
        for _ in range(140):  # granular air shimmer
            gd = rr.uniform(0.05, 0.25)
            gn = N(gd)
            g = band_noise(gn, rr, 2000, 7000) * np.hanning(gn) * rr.uniform(0.05, 0.2)
            place(gr, g, rr.uniform(0, L), wrap=True)
        chans.append(y * 0.4 + gl + gr * 0.4)
    x = np.stack(chans, axis=1)
    return circ_conv2(x, get_ir('hall')) * 0.45 + x * 0.6


@sound('mus_tension', cat='mus', bus='music', loop=True, stereo=True, norm=('lufsi', -21.0), ceiling=-3.0,
       volume=0.6, positional=False, preload=False, priority=3,
       desc='pulsing low string ostinato (D with Eb clashes), heartbeat timpani, ponticello tremolo cluster '
            '(36 s loop @ 80 BPM)')
def mus_tension(v, r):
    L = LOOP
    ev = []
    eighth = BEAT / 2
    acc = [1.0, 0.55, 0.7, 0.55, 0.9, 0.55, 0.7, 0.6]
    for bar in range(12):
        root = 'D2' if bar % 4 != 3 else 'Eb2'
        for e in range(8):
            t0 = bar * BAR + e * eighth
            s = string_note(r, hz(root), eighth * 0.55, attack=0.012, release=0.12, voices=4, bright=0.35,
                            body='cello', bow=0.12) * acc[e]
            if bar >= 4 and e in (0, 3, 6):
                s = mix(s, string_note(r, hz('D1') * 2, eighth * 0.5, attack=0.01, release=0.1, voices=3,
                                       body='bass', bright=0.3) * 0.6)
            ev.append((t0, pan_st(s, -0.25 + 0.1 * r.uniform(-1, 1))))
        # heartbeat-like timpani on beat 1 (and 'and' of 1)
        ev.append((bar * BAR, pan_st(membrane(r, 55.0, 1.0) * 0.5, 0)))
        ev.append((bar * BAR + eighth * 0.9, pan_st(membrane(r, 55.0, 0.8) * 0.3, 0)))
    for seg in range(3):  # sul ponticello tremolo cluster swells (bars 2-4, 6-8, 10-12)
        t0 = seg * 4 * BAR + BAR
        for note, p in [('D5', -0.5), ('Eb5', 0.5), ('A4', 0.0)]:
            s = string_note(r, hz(note), 3 * BAR - 0.5, attack=2.5, release=0.5, voices=3, bright=0.9,
                            body='violin', bow=0.35, tremolo=7.0, vib_depth=0.002) * 0.12
            ev.append((t0, pan_st(s, p)))
    x = wrap_events(L, ev)
    return circ_conv2(x, get_ir('hall')) * 0.25 + x


def pan_st(x, p):
    a = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], axis=1)


@sound('mus_combat', cat='mus', bus='music', loop=True, stereo=True, norm=('lufsi', -18.0), ceiling=-2.0,
       volume=0.7, positional=False, preload=False, priority=3,
       desc='combat: driving metal percussion (anvil/pipe/sheet), low drums, 16th string ostinato, brass '
            'swells D–Eb (36 s loop @ 80 BPM, double-time feel)')
def mus_combat(v, r):
    L = LOOP
    ev = []
    s16 = BEAT / 4
    kick = [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0]
    metal = [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1]
    for bar in range(12):
        t_bar = bar * BAR
        for s in range(16):
            t0 = t_bar + s * s16
            if kick[s]:
                ev.append((t0, pan_st(membrane(r, 48.0, 0.9) * 0.9, 0)))
            if metal[s]:
                kind = ['anvil', 'pipe', 'sheet', 'pipe'][(s + bar) % 4]
                ev.append((t0, pan_st(metal_perc(r, kind, 0.7) * 0.28, r.uniform(-0.6, 0.6))))
            if s % 4 == 2:
                ev.append((t0, pan_st(metal_perc(r, 'chain', 0.2) * 0.15, r.uniform(-0.8, 0.8))))
            # 16th staccato strings
            root = ['D2', 'D2', 'Eb2', 'D2'][bar % 4]
            note = root if s % 8 != 7 else ('F2' if bar % 2 else 'Ab2')
            st = string_note(r, hz(note), s16 * 0.5, attack=0.006, release=0.06, voices=3, bright=0.45, bow=0.1)
            ev.append((t0, pan_st(st * (0.5 if s % 4 else 0.75), 0.3)))
        if bar % 2 == 0:  # brass swell over two bars
            b = brass(r, hz('D2') if bar % 4 == 0 else hz('Eb2'), 2 * BAR - 0.6, attack=1.2, release=0.5)
            b = mix(b, brass(r, hz('A2') if bar % 4 == 0 else hz('Bb2'), 2 * BAR - 0.6, attack=1.4, release=0.5) * 0.6)
            ev.append((t_bar, pan_st(b * 0.3, -0.1)))
    x = wrap_events(L, ev)
    return circ_conv2(x, get_ir('hall')) * 0.18 + x


# ---------------------------------------------------------------------------- stingers / ending
def cluster_stab(r, notes, dur, pan_spread=0.7, bright=1.0):
    out = None
    for i, nt in enumerate(notes):
        s = string_note(r, hz(nt), dur * 0.25, attack=0.005, release=dur * 0.75, voices=4, detune=0.006,
                        bright=bright, body='violin' if hz(nt) > 300 else 'cello', bow=0.25, vib_depth=0.006)
        p = pan_st(s, (i / max(len(notes) - 1, 1) * 2 - 1) * pan_spread)
        out = p if out is None else mix(out, p)
    return out


@sound('mus_stinger', variants=6, cat='mus', bus='music', stereo=True, norm=('lufs', -10.0), ceiling=-1.0,
       volume=0.6, positional=False, priority=9,
       desc='jump-scare stingers: sforzando dissonant string clusters, screeching harmonics, brass blasts, '
            'metal slams, sub booms, reversed swells')
def mus_stinger(v, r):
    dur = r.uniform(3.0, 4.5)
    n = N(dur)
    layers = []
    clusters = [['D4', 'Eb4', 'E4', 'Ab4', 'A4'], ['C#5', 'D5', 'Eb5', 'G#5'], ['D3', 'Eb3', 'Ab3', 'A3', 'D4'],
                ['F4', 'F#4', 'B4', 'C5'], ['Ab4', 'A4', 'D5', 'Eb5', 'E5'], ['D2', 'Eb2', 'A2', 'Bb2', 'Eb3']]
    layers.append(cluster_stab(r, clusters[v], dur, bright=1.0) * 0.6)
    if v in (0, 2, 4):  # screeching high harmonics
        hn = N(dur * 0.8)
        f = curve([(0, hz('D6')), (dur * 0.8, hz('D6') * 1.06)], hn)
        sc = sum(osc_saw_blep(f * (1 + 0.01 * k)) for k in range(3)) / 3
        sc = bp(sc, 1500, 9000, 2) * env_ad(hn, 0.01, dur * 0.7) * 0.15
        layers.append(stereo(sc))
    if v in (1, 3, 5):  # brass blast
        b = brass(r, hz('D2'), 0.8, attack=0.03, release=dur * 0.6, peak_bright=1.3)
        b = mix(b, brass(r, hz('Eb2'), 0.8, attack=0.03, release=dur * 0.6, peak_bright=1.3) * 0.8)
        layers.append(stereo(b * 0.35))
    slam = mix(metal_hit(r, dur, f11=r.uniform(40, 70), count=70, t60=1.2, tau=0.0008, crack=0.3) * 0.5,
               thump(dur, 90, 30, 0.05, 1.2) * 0.9)
    layers.append(stereo(slam))
    if v % 2 == 0:  # reversed swell into the hit (pre-roll baked as part of the hit decay)
        sw_n = N(0.6)
        sw = band_noise(sw_n, r, 500, 9000) * curve([(0, 1), (0.6, 0)], sw_n) ** 2 * 0.15
        layers.append(stereo(sw))
    x = mix(*layers)[:n]
    x = reverb2(x, 'hall', wet=0.35, tail=2.0)
    return fade(limit(x / (peak(x) + 1e-9), -1.0), 0.002, 1.2)


@sound('mus_ending', cat='mus', bus='music', stereo=True, norm=('lufs', -14.0), ceiling=-1.0, volume=0.75,
       positional=False, preload=False, priority=9,
       desc='ending sting: low brass + choir-like pad swell, resolves to D minor(add9) then decays onto an '
            'unresolved tritone drone')
def mus_ending(v, r):
    dur = 14.0
    n = N(dur)
    layers = []
    b1 = mix(brass(r, hz('D2'), 4.5, attack=1.5, release=2.0), brass(r, hz('A2'), 4.5, attack=1.8, release=2.0) * 0.7,
             brass(r, hz('F3'), 4.5, attack=2.0, release=2.0) * 0.5)
    layers.append(pan_st(b1 * 0.5, 0))
    # choir-like 'aah' pad: saw clusters through vowel formants
    from lib.dsp import vowel_track, formant_filter
    for note, p in [('D4', -0.4), ('F4', 0.0), ('A4', 0.4), ('E5', 0.2)]:
        cn = N(9.0)
        s = string_note(r, hz(note), 7.0, attack=3.0, release=2.0, voices=5, detune=0.006, bright=0.6, bow=0.0,
                        body='violin', vib_depth=0.004)
        F, B = vowel_track([(0, 'a'), (9.0, 'o')], len(s), scale=1.1)
        s = formant_filter(s, F, B)
        layers.append(at_st(pan_st(s * 0.25, p), 1.5, n))
    dr = bowed_metal(r, hz('Ab2'), 8.0, inharm=1.15) * curve([(0, 0), (3, 0.6), (8, 0)], N(8.0)) * 0.3
    layers.append(at_st(pan_st(dr, 0.3), 6.0, n))
    dr2 = string_note(r, hz('D2'), 6.0, attack=2.0, release=3.0, voices=4, bright=0.2, body='bass', bow=0.0) * 0.4
    layers.append(at_st(pan_st(dr2, -0.2), 6.5, n))
    layers.append(stereo(thump(4.0, 60, 30, 0.1, 3.0) * 0.6))
    x = mix(*layers)[:n]
    x = reverb2(x, 'hall', wet=0.45, tail=3.0)[:n]
    return fade(x, 0.01, 2.5)


def at_st(sig, t0, n):
    out = np.zeros((n, 2))
    place(out, sig, t0)
    return out
