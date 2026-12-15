"""Husk (bipedal Graft stalker, ~2.1 m): vocals, footsteps, joint cracks, idle breathing loops, vent crawling."""
import numpy as np

from lib.registry import sound
from lib.recorded import clip
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place,
                     mix, pad_to, fade, sat, modes_ir, contact_pulse, excite, decay_law, plate_modes, tube_modes,
                     bubbles, smoothstep, rms, peak, limit, formant_filter, vowel_track, stft_apply, shaped_noise,
                     periodic_lfnoise, resonator_bank, speed)
from lib.synth import (creature_voice, thump, noise_burst, modal_hit, small_click, grit, crackle, stick_slip,
                       wet_squelch, pulse_rattle, hiss, formant_env_fn, voice)

HUSK_SIZE = 0.78  # vocal tract ~1.28x human -> formants scaled down


def at(sig, t0, n):
    out = np.zeros(n)
    place(out, sig, t0)
    return out


def jaw_clicks(r, dur, count, lo=1800, hi=7000):
    """Needle-teeth rows / seed-pod jaw plates clicking."""
    n = N(dur)
    y = np.zeros(n)
    for _ in range(count):
        c = small_click(r, lo, hi, 5, 0.012, 0.04, tau=0.00005, crack=0.5)
        place(y, c * r.uniform(0.3, 1.0), r.uniform(0, dur * 0.9))
    return y


def inhale_rasp(r, dur, level=1.0):
    n = N(dur)
    x = band_noise(n, r, 300, 9000, -2.0) * curve([(0, 0), (dur * 0.7, 1), (dur, 0.3)], n)
    F, B = vowel_track([(0, 'h'), (dur, 'uh')], n, scale=HUSK_SIZE, bw_scale=2.0)
    y = formant_filter(x, F, B)
    y = y / (rms(y) + 1e-9) * (1 + 0.5 * lfnoise(n, 40, r))
    wet = crackle(dur, 260, r, 600, 6000, decay=0.002) * curve([(0, 0), (dur, 1)], n)
    return (y + wet / (rms(wet) + 1e-9) * 0.25) * level


# The husk's voice is recorded (recordings/SOURCES.md): zombie and monster vocal takes, one per variant.
@sound('husk_growl', variants=6, cat='husk', norm=('lufs', -14.0), volume=0.55, ref=2.5, rolloff=1.0, maxd=45,
       priority=6, max_voices=3, pitch_var=0.8, desc='recorded growls and moans')
def husk_growl(v, r):
    takes = ['horror/Zombie_00.wav', 'horror/Zombie_02.wav', 'horror/Zombie_04.wav', 'zombies/zombie-16.wav',
             'zombies/zombie-17.wav', 'zombies/zombie-20.wav']
    return fade(clip(takes[v]), 0.01, 0.08)


@sound('husk_scream', variants=3, cat='husk', norm=('lufs', -11.0), volume=1.0, ref=4.0, rolloff=0.8, maxd=90,
       priority=8, max_voices=2, desc='recorded monster screams (2.5-3 s)')
def husk_scream(v, r):
    return fade(clip(['horror/Monster_00.wav', 'horror/Monster_02.wav', 'horror/Monster_04.wav'][v]), 0.005, 0.12)


@sound('husk_attack', variants=3, cat='husk', norm=('lufs', -11.0), volume=0.5, ref=3.0, rolloff=0.9, maxd=70,
       priority=8, max_voices=2, desc='recorded short attack snarls')
def husk_attack(v, r):
    return fade(clip(['zombies/zombie-18.wav', 'zombies/zombie-21.wav', 'horror/Zombie_01.wav'][v]), 0.003, 0.06)


@sound('husk_pain', variants=4, cat='husk', norm=('lufs', -13.0), volume=0.53, ref=2.5, rolloff=1.0, maxd=50,
       priority=7, max_voices=2, desc='recorded pained grunts')
def husk_pain(v, r):
    takes = ['zombies/zombie-1.wav', 'zombies/zombie-15.wav', 'zombies/zombie-4.wav', 'zombies/zombie-14.wav']
    return fade(clip(takes[v]), 0.003, 0.05)


@sound('husk_death', variants=3, cat='husk', norm=('lufs', -12.0), volume=0.45, ref=3.0, rolloff=0.9, maxd=70,
       priority=8, max_voices=2, desc='recorded dying monster cries (2.5-4 s)')
def husk_death(v, r):
    take, end = [('horror/Monster_03.wav', None), ('horror/Monster_06.wav', None), ('horror/Monster_05.wav', 4.2)][v]
    return fade(clip(take, end=end), 0.005, 0.4)


# ---------------------------------------------------------------------------- body
def deck_soft(r, n, damp=1.0):
    fs = plate_modes(80.0 * r.uniform(0.9, 1.1), 60, r, aspect=2.0, jitter=0.03, fmax=6000)
    T = decay_law(fs, 0.16 * damp, 300.0, 0.4) * r.uniform(0.7, 1.3, len(fs))
    return modes_ir(fs, T, (fs / 80.0) ** -0.3 * r.uniform(0.2, 1.0, len(fs)), n)


@sound('husk_step', variants=6, cat='husk', norm=('peak', -3.0), volume=0.9, ref=2.5, rolloff=1.0, maxd=40,
       priority=4, max_voices=3, pitch_var=1.0, vol_var=2.0,
       desc='bare dead foot on metal deck: fleshy wet slap, muted deck thud, occasional talon/bone tick')
def husk_step(v, r):
    dur = 0.55
    n = N(dur)
    f = np.zeros(n)
    place(f, contact_pulse(r.uniform(0.004, 0.007)), 0.0)
    place(f, contact_pulse(0.005) * r.uniform(0.3, 0.5), r.uniform(0.05, 0.09))
    deck = excite(deck_soft(r, n), f)[:n]
    deck = deck / (peak(deck) + 1e-9)
    slap = lp(noise_burst(0.06, 200, 5000, r, attack=0.0006, t60=0.025), 3000, 2)
    wet = wet_squelch(0.12, r, 2200, 700, 3.0, amp=0.5, pops=6)
    body = thump(0.15, 140, 75, 0.012, 0.05)
    layers = [deck * 0.45, slap * 0.8, wet * 0.35, body * 0.5]
    if v % 2 == 0:  # talon / toe bone tick
        layers.append(at(small_click(r, 2200, 8000, 5, 0.02, 0.05, tau=0.00005) * 0.25, r.uniform(0.03, 0.1), n))
    y = mix(*layers)[:n]
    return fade(y, 0.0005, 0.08)


@sound('husk_joint', variants=6, cat='husk', norm=('peak', -4.0), volume=0.7, ref=2.0, rolloff=1.2, maxd=25,
       priority=3, max_voices=2, pitch_var=1.5,
       desc='joint clicks/cracks: bone pops (cavitation), gristle creak, extra elbow joint snapping into place')
def husk_joint(v, r):
    dur = r.uniform(0.35, 0.8)
    n = N(dur)
    y = np.zeros(n)
    cnt = [1, 2, 3, 4, 2, 3][v]
    t = r.uniform(0, 0.05)
    for k in range(cnt):
        crack = mix(noise_burst(0.008, 900, 12000, r, attack=0.00005, t60=0.0015) * 1.0,
                    modal_hit(r, np.exp(r.uniform(np.log(900), np.log(3800), 6)), r.uniform(0.008, 0.03, 6),
                              r.uniform(0.3, 1, 6), 0.05, tau=0.00008) * 0.6,
                    thump(0.06, 200, 110, 0.005, 0.02) * 0.4)
        place(y, crack * r.uniform(0.5, 1.0), t)
        t += r.uniform(0.04, 0.18)
        if t > dur - 0.06:
            break
    if v >= 3:  # gristle creak
        cd = min(dur * 0.6, 0.35)
        cn = N(cd)
        ex = stick_slip(cd, curve([(0, 60), (cd, 140)], cn), r, jitter=0.35, pulse_ms=1.2)
        cr = resonator_bank(ex, [420, 900, 1600, 2500], [0.03, 0.02, 0.015, 0.01], [1, 0.7, 0.4, 0.2])
        cr = cr / (peak(cr) + 1e-9) * curve([(0, 0), (cd * 0.2, 1), (cd, 0)], cn) * 0.35
        place(y, cr, r.uniform(0.0, dur * 0.3))
    return fade(y, 0.0003, 0.04)


# ---------------------------------------------------------------------------- loops
def husk_breath_cycle(r, inh, exh, croak=0.6):
    """One wet raspy breath cycle (inhale + croaking exhale)."""
    ni = N(inh)
    a = inhale_rasp(r, inh, 1.0) * curve([(0, 0), (inh * 0.6, 1), (inh, 0)], ni)
    ex = creature_voice(r, exh, [(0, 58), (0.5, 64), (1, 50)], [(0, 'uh'), (1, 'o')], size=HUSK_SIZE,
                        env_pts=[(0, 0), (0.1, 1), (0.6, 0.7), (1, 0)], oq=0.4, jitter=0.07, shimmer=0.25, sub=0.4,
                        breath=1.2, rattle=[(0, 24), (1, 16)], rattle_amt=1.2, drive=2.5, metal=0.12, wet=0.6)
    ex = ex / (rms(ex) + 1e-9)
    a = a / (rms(a) + 1e-9)
    out = np.zeros(N(inh + exh))
    place(out, a * 0.5, 0)
    place(out, ex * croak, inh * 0.95)
    return out


def _idle_loop(v, r):
    L = [7.5, 9.0][v]
    n = N(L)
    out = np.zeros(n)
    t = 0.0
    cycles = 2 if v == 0 else 3
    seg = L / cycles
    for c in range(cycles):
        inh = r.uniform(0.9, 1.2) * seg / 3.75
        exh = r.uniform(1.4, 1.8) * seg / 3.75
        cyc = husk_breath_cycle(r, inh, exh, r.uniform(0.5, 0.8))
        place(out, cyc * r.uniform(0.8, 1.0), t + r.uniform(0, 0.2), wrap=True)
        t += seg
    for _ in range(r.integers(3, 7)):
        place(out, jaw_clicks(r, 0.3, r.integers(1, 4)) * 0.15, r.uniform(0, L), wrap=True)
    wet = bubbles(L, 25, 150, 700, r, amp=0.05, rise=0.12, damp_scale=2.2, wrap=True)
    return out + wet


@sound('husk_idle_loop', variants=2, cat='husk', loop=True, norm=('lufsi', -20.0), ceiling=-3.0, volume=0.45,
       ref=1.8, rolloff=1.2, maxd=25, priority=3, max_voices=3,
       desc='idle wet raspy breathing / gurgling croaks (exactly periodic loop)')
def husk_idle_loop(v, r):
    return _idle_loop(v, r)


@sound('husk_vent_loop', cat='husk', loop=True, norm=('lufsi', -20.0), ceiling=-3.0, volume=0.47, ref=2.0,
       rolloff=1.0, maxd=40, priority=4, max_voices=1,
       desc='something crawling inside a sheet-metal duct: scrapes, limb knocks, oil-can pops, duct resonance')
def husk_vent_loop(v, r):
    L = 10.0
    n = N(L)
    out = np.zeros(n)
    # duct acoustic resonances (0.55 x 0.45 m cross-section + length modes) applied to everything
    duct_f = [312, 381, 624, 690, 762, 936, 1143, 1380, 1560]

    def ductify(x):
        y = resonator_bank(x, duct_f, [0.12] * len(duct_f), [1, 0.9, 0.7, 0.6, 0.6, 0.4, 0.35, 0.3, 0.25])
        return 0.6 * y / (rms(y) + 1e-9) * rms(x) + 0.4 * lp(x, 2500, 2)
    # movement phases: bursts of activity with pauses
    t = 0.0
    while t < L:
        burst = r.uniform(0.8, 2.2)
        # limb knocks on thin sheet: boomy 'bonk' modes
        k = t
        while k < t + burst:
            fs = plate_modes(r.uniform(55, 80), 30, r, aspect=3.0, fmax=3000)
            bonk = modal_hit(r, fs, decay_law(fs, 0.25, 200, 0.5), r.uniform(0.2, 1, 30), 0.6, tau=r.uniform(0.002, 0.005))
            place(out, bonk * r.uniform(0.3, 1.0), k, wrap=True)
            k += r.uniform(0.15, 0.4)
        # scrape
        sd = burst * r.uniform(0.5, 0.9)
        sn = N(sd)
        sc = stick_slip(sd, curve([(0, r.uniform(30, 60)), (sd, r.uniform(60, 120))], sn), r, jitter=0.4,
                        pulse_ms=0.8) + band_noise(sn, r, 300, 5000, -3) * 0.08
        sc = sc * curve([(0, 0), (sd * 0.2, 1), (sd * 0.8, 1), (sd, 0)], sn) * (1 + 0.6 * lfnoise(sn, 6, r))
        place(out, sc * 0.5, t + r.uniform(0, 0.3), wrap=True)
        # oil-can pop (sheet buckling)
        if r.uniform() < 0.6:
            fs = plate_modes(r.uniform(140, 220), 24, r, aspect=1.3, fmax=4000)
            pop = modal_hit(r, fs, decay_law(fs, 0.4, 300, 0.4), r.uniform(0.2, 1, 24), 1.0, tau=0.0006, crack=0.2)
            place(out, pop * 0.8, t + r.uniform(0, burst), wrap=True)
        t += burst + r.uniform(0.6, 1.8)
    # wrap processing: tile 3x, process, keep middle (exactly periodic result)
    tiled = np.concatenate([out, out, out])
    y = ductify(tiled)[n:2 * n]
    # faint wet breathing far down the duct
    br = _idle_loop(0, r)
    bb = np.zeros(n)
    place(bb, fade(lp(br, 1200, 2), 1.5, 1.5) * 0.12, r.uniform(0, L), wrap=True)
    return y + bb
