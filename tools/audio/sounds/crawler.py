"""Crawler (inverted torso on six rib-legs, head in the abdomen, jaw unhinged): skitter loop, chitters,
leap screech, death."""
import numpy as np

from lib.registry import sound
from lib.recorded import clip
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, place, mix,
                     fade, sat, modes_ir, contact_pulse, excite, decay_law, plate_modes, bubbles, rms, peak, limit,
                     periodic_lfnoise, shaped_noise, smoothstep)
from lib.synth import (creature_voice, thump, noise_burst, modal_hit, small_click, grit, crackle, stick_slip, whoosh,
                       wet_squelch)


def bone_tap(r, level=1.0, deck=0.25):
    """Rib-leg bone tip striking steel: needle-sharp contact, small high deck modes, bone body.
    deck: level of the light deck-plate 'tock' under the contact (0 = airborne/no deck)."""
    fs_d = np.exp(r.uniform(np.log(1800), np.log(9500), 10))
    tap = modal_hit(r, fs_d, r.uniform(0.02, 0.07, 10), r.uniform(0.2, 1, 10), 0.12, tau=0.00004, crack=0.5,
                    crack_band=(2000, 16000), crack_t60=0.001)
    bone = modal_hit(r, np.exp(r.uniform(np.log(900), np.log(2600), 4)), r.uniform(0.006, 0.015, 4),
                     r.uniform(0.4, 1, 4), 0.04, tau=0.0001)
    y = tap * 0.7 + np.pad(bone, (0, len(tap) - len(bone))) * 0.5
    if deck:
        tk = hp(thump(0.05, r.uniform(240, 330), 170, 0.003, 0.012), 140, 2)
        y = y + np.pad(tk, (0, len(tap) - N(0.05))) * deck
    return hp(y, 180, 2) * level


@sound('crawler_skitter_loop', cat='crawler', loop=True, norm=('lufsi', -18.0), ceiling=-2.0, volume=0.9, ref=1.5,
       rolloff=1.1, maxd=35, priority=5, max_voices=3,
       desc='six bony rib-legs skittering on metal: tripod gait ~4.7 strides/s with metachronal leg spread, '
            'periodic stride wobble, slips/double-taps, drag scrapes, hissing breath; exactly periodic 3.0 s loop')
def crawler_skitter_loop(v, r):
    L = 3.0
    n = N(L)
    y = np.zeros(n)
    strides = 14
    T = L / strides
    # fixed per-leg phase offsets inside each tripod (front -> back), as in a metachronal wave
    leg_off = [np.array([0.0, 0.05, 0.11]) * T + r.uniform(-0.004, 0.004, 3) for _ in range(2)]
    leg_lvl = [r.uniform(0.5, 1.0, 3) for _ in range(2)]
    wob_ph = r.uniform(0, TAU, 2)
    for s_ in range(strides):
        for tri in range(2):
            base = s_ * T + tri * T * 0.5
            # periodic timing wobble (integer cycles per loop keeps the loop seamless)
            base += 0.018 * np.sin(TAU * 2 * base / L + wob_ph[0]) + 0.008 * np.sin(TAU * 5 * base / L + wob_ph[1])
            for leg in range(3):
                if r.random() < 0.07:
                    continue  # leg skips a contact (lifted / clinging)
                t0 = base + leg_off[tri][leg] + r.uniform(-0.006, 0.006)
                lv = leg_lvl[tri][leg] * r.uniform(0.6, 1.0)
                place(y, bone_tap(r, lv, deck=r.uniform(0.05, 0.18)), t0, wrap=True)
                if r.random() < 0.12:  # tip slips and re-strikes
                    place(y, bone_tap(r, lv * r.uniform(0.3, 0.6), deck=0.0), t0 + r.uniform(0.012, 0.03), wrap=True)
    # occasional drag scrape
    for _ in range(3):
        sd = r.uniform(0.08, 0.2)
        sn = N(sd)
        sc = stick_slip(sd, curve([(0, 200), (sd, 400)], sn), r, jitter=0.4, pulse_ms=0.3)
        sc = bp(sc, 1500, 8000, 2) * curve([(0, 0), (sd * 0.3, 1), (sd, 0)], sn)
        place(y, sc / (peak(sc) + 1e-9) * 0.2, r.uniform(0, L), wrap=True)
    br = shaped_noise(n, r, lambda f: smoothstep(500, 1500, f) * (1 - smoothstep(5000, 9000, f)))
    br *= 0.5 + 0.5 * np.maximum(0, np.sin(TAU * (6 / L) * tvec(n)))  # rapid panting (6 per loop)
    return y + br * 0.25 * rms(y)


# The crawler's voice is recorded (recordings/SOURCES.md); the vocal takes play faster than recorded: a smaller,
# shriller throat than the husk's.
@sound('crawler_chitter', variants=6, cat='crawler', norm=('lufs', -14.0), volume=0.8, ref=2.0, rolloff=1.0,
       maxd=40, priority=6, max_voices=3, pitch_var=1.0, desc='recorded insect-like chitters')
def crawler_chitter(v, r):
    takes = ['creatures/bug_02.ogg', 'creatures/bug_03.ogg', 'creatures/bug_04.ogg', 'creatures/bug_01.ogg',
             'creatures/alien_05.ogg', 'creatures/alien_06.ogg']
    return fade(clip(takes[v]), 0.003, 0.05)


@sound('crawler_screech', variants=3, cat='crawler', norm=('lufs', -11.0), volume=0.75, ref=3.0, rolloff=0.9,
       maxd=70, priority=8, max_voices=2, desc='leap: recorded monster shrieks, sped up')
def crawler_screech(v, r):
    takes = ['monsters/Monster-2.wav', 'monsters/Monster-1.wav', 'monsters/Monster-3.wav']
    return fade(clip(takes[v], rate=1.25), 0.001, 0.06)


@sound('crawler_pain', variants=3, cat='crawler', norm=('lufs', -13.0), volume=0.55, ref=3.0, rolloff=0.9,
       maxd=60, priority=6, max_voices=2, desc='hit reaction: recorded yelps, sped up')
def crawler_pain(v, r):
    takes = ['monsters/monster-11.wav', 'monsters/monster-13.wav', 'monsters/monster-14.wav']
    return fade(clip(takes[v], rate=1.2), 0.001, 0.05)


@sound('crawler_death', variants=2, cat='crawler', norm=('lufs', -12.0), volume=0.57, ref=3.0, rolloff=0.9,
       maxd=60, priority=7, max_voices=2, desc='recorded death cries')
def crawler_death(v, r):
    take, rate = [('horror/Monster_01.wav', 1.1), ('horror/Zombie_03.wav', 1.0)][v]
    return fade(clip(take, rate=rate), 0.002, 0.2)
