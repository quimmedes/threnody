"""Player foley: mag-boot footsteps (grating / deck plate / shallow water), suit foley, landings."""
import numpy as np

from lib.registry import sound
from lib.dsp import (SR, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place, mix,
                     pad_to, modes_ir, contact_pulse, excite, decay_law, plate_modes, clustered_modes, fade, sat,
                     tv_filter, bubbles, smoothstep, rms, peak)
from lib.synth import (thump, noise_burst, small_click, grit, splash, motor_whine, hiss, modal_hit, stick_slip,
                       resonator_bank)


# ---------------------------------------------------------------------------- shared step machinery
def force_events(n, events):
    """events: list of (t, amp, tau). Builds a contact-force excitation signal."""
    f = np.zeros(n)
    for t0, a, tau in events:
        place(f, contact_pulse(tau) * a, t0)
    return f


def grating_ir(r, n):
    # bearing bars ~1 m span: simply-supported bar modes f1*k^2 (f1 ~ 57 Hz), many near-identical bars -> clusters
    f1 = 57.0 * r.uniform(0.93, 1.07)
    centers = np.array([f1 * k * k for k in range(2, 11)])
    fs = clustered_modes(centers, 5, 0.022, r)
    # cross-rod / frame modes (stiffer, higher)
    fs = np.concatenate([fs, np.exp(r.uniform(np.log(1800), np.log(9000), 14))])
    # low panel modes are damped by friction in the seat; bar modes ring most around 1-2 kHz
    T = np.where(fs < 1000, 0.26 * (fs / 1000.0) ** 0.35, 0.26 * (1000.0 / fs) ** 0.6)
    T = T * r.uniform(0.75, 1.25, len(fs))
    amps = np.where(fs < 400, 0.35, 1.0) * (fs / 1000.0) ** -0.15 * r.uniform(0.15, 1.0, len(fs))
    return modes_ir(fs, T, amps, n)


def deck_ir(r, n, damp=1.0):
    # 10 mm deck plate between beams (f11 ~ 80 Hz), welded + coated: well damped, hollow void below
    fs = plate_modes(80.0 * r.uniform(0.9, 1.1), 70, r, aspect=2.0, jitter=0.03, fmax=9000)
    T = decay_law(fs, 0.2 * damp, 300.0, 0.4) * r.uniform(0.7, 1.3, len(fs))
    amps = (fs / 80.0) ** -0.3 * r.uniform(0.2, 1.0, len(fs))
    return modes_ir(fs, T, amps, n)


def scuff(dur, r, lo=900, hi=7000, level=0.05):
    n = N(dur)
    e = curve([(0, 0), (dur * 0.2, 1), (dur, 0)], n)
    return band_noise(n, r, lo, hi, -2) * e * (1 + 0.5 * lfnoise(n, 90, r)) * level


def mag_clamp(r, level=0.12):
    """Mag-boot electromagnet engaging: soft low-mid 'chk' + very faint 120 Hz buzz blip."""
    k = modal_hit(r, np.exp(r.uniform(np.log(300), np.log(1400), 6)), r.uniform(0.02, 0.06, 6),
                  r.uniform(0.3, 1, 6), 0.1, tau=0.0008)
    n = N(0.05)
    t = tvec(n)
    buzz = (np.sign(np.sin(2 * np.pi * 120 * t)) * 0.3 + np.sin(2 * np.pi * 240 * t) * 0.4) * env_ad(n, 0.002, 0.04)
    buzz = bp(buzz, 150, 2500, 1)
    return mix(k * level, buzz * level * 0.15)


# ---------------------------------------------------------------------------- footsteps
@sound('footstep_grate', variants=8, cat='foley', norm=('peak', -3.0), volume=0.67, ref=1.2, rolloff=1.3,
       maxd=30, pitch_var=0.5, vol_var=1.5, max_voices=4, priority=2,
       desc='heavy mag-boot on steel bar grating: heel + bar clusters + panel rattle + toe')
def footstep_grate(v, r):
    dur = 0.75
    n = N(dur)
    heel = 0.0
    toe = r.uniform(0.07, 0.115)
    ev = [(heel, 1.0, r.uniform(0.0018, 0.003)), (heel + 0.0004, 0.16, 0.00008)]
    for k in range(r.integers(2, 5)):  # panel rattling in its seat
        ev.append((heel + r.uniform(0.01, 0.06), r.uniform(0.06, 0.22), r.uniform(0.00008, 0.0003)))
    ev += [(toe, r.uniform(0.4, 0.6), r.uniform(0.0015, 0.0025)), (toe + 0.0003, 0.07, 0.0001)]
    for k in range(r.integers(1, 3)):
        ev.append((toe + r.uniform(0.008, 0.04), r.uniform(0.03, 0.1), 0.00015))
    force = force_events(n, ev)
    ring = excite(grating_ir(r, n), force)[:n]
    ring /= peak(ring) + 1e-9
    body = mix(thump(0.2, r.uniform(120, 150), r.uniform(62, 75), 0.018, 0.09) * 0.75,
               np.concatenate([np.zeros(N(toe)), thump(0.15, 110, 68, 0.015, 0.07) * 0.35]))
    clamp = np.concatenate([np.zeros(N(r.uniform(0.012, 0.02))), mag_clamp(r, 0.25)])
    sc = np.concatenate([np.zeros(N(toe + 0.01)), scuff(r.uniform(0.05, 0.09), r, level=0.04)])
    y = mix(ring * 0.85, body, clamp, sc)[:n]
    y = peaks(y, [(3500, 1.0, -2.0)])
    return fade(y, 0, 0.08)


@sound('footstep_plate', variants=8, cat='foley', norm=('peak', -3.0), volume=0.67, ref=1.2, rolloff=1.3,
       maxd=30, pitch_var=0.5, vol_var=1.5, max_voices=4, priority=2,
       desc='heavy mag-boot on solid deck plate: dull hollow thunk + damped plate ring + toe + grit')
def footstep_plate(v, r):
    dur = 0.6
    n = N(dur)
    toe = r.uniform(0.075, 0.12)
    ev = [(0.0, 1.0, r.uniform(0.0025, 0.004)), (0.0003, 0.14, 0.0001),
          (toe, r.uniform(0.35, 0.55), r.uniform(0.002, 0.003)), (toe + 0.0002, 0.05, 0.0001)]
    force = force_events(n, ev)
    ring = excite(deck_ir(r, n), force)[:n]
    ring /= peak(ring) + 1e-9
    body = mix(thump(0.25, r.uniform(110, 135), r.uniform(52, 62), 0.02, 0.12) * 1.0,
               np.concatenate([np.zeros(N(toe)), thump(0.18, 100, 58, 0.015, 0.08) * 0.4]))
    clamp = np.concatenate([np.zeros(N(r.uniform(0.01, 0.018))), mag_clamp(r, 0.2)])
    gn = N(0.08)
    g = np.concatenate([np.zeros(N(toe)), grit(0.08, 400, r, 2500, 11000, amp=0.035) * env_ad(gn, 0.004, 0.07)])
    sc = np.concatenate([np.zeros(N(toe + 0.015)), scuff(r.uniform(0.04, 0.08), r, level=0.03)])
    y = mix(ring * 0.75, body * 0.9, clamp, g, sc)[:n]
    return fade(y, 0, 0.06)


@sound('footstep_water', variants=6, cat='foley', norm=('peak', -3.0), volume=0.67, ref=1.2, rolloff=1.3,
       maxd=30, pitch_var=0.6, vol_var=1.5, max_voices=4, priority=2,
       desc='boot into 2-3 cm standing water on deck: slap + spray + bubbles + muffled deck thud + slosh')
def footstep_water(v, r):
    dur = 0.9
    n = N(dur)
    toe = r.uniform(0.08, 0.12)
    sp = splash(0.6, r, size=r.uniform(0.9, 1.2))
    sp2 = np.concatenate([np.zeros(N(toe)), splash(0.45, r, size=0.6) * 0.5])
    force = force_events(n, [(0.004, 1.0, 0.004), (toe + 0.004, 0.4, 0.004)])
    deck = excite(deck_ir(r, n, damp=0.6), force)[:n]
    deck = lp(deck / (peak(deck) + 1e-9), 900, 2) * 0.35
    body = thump(0.2, 120, 55, 0.02, 0.1) * 0.55
    # slosh: water flowing back around the boot as it lifts
    sl_n = N(0.45)
    slosh = band_noise(sl_n, r, 250, 2200, -3) * curve([(0, 0), (0.12, 1), (0.45, 0)], sl_n) * \
        (1 + 0.7 * lfnoise(sl_n, 14, r)) * 0.12
    slosh = np.concatenate([np.zeros(N(0.28 + r.uniform(0, 0.08))), slosh])
    drops = bubbles(dur, 18, 900, 3000, r, amp=0.18, density_curve=lambda u: np.exp(-u * 2.5) * (u > 0.15))
    y = mix(sp, sp2, deck, body, slosh, drops)[:n]
    return fade(y, 0, 0.1)


@sound('footstep_land', variants=3, cat='foley', norm=('peak', -1.5), volume=0.36, ref=1.5, rolloff=1.2,
       maxd=40, priority=3, desc='landing from a drop: double boot slam, deck ring, armor clatter, knee servos')
def footstep_land(v, r):
    dur = 1.3
    n = N(dur)
    dt = r.uniform(0.012, 0.035)
    ev = [(0.0, 1.0, 0.0035), (0.0003, 0.12, 0.0001), (dt, 0.85, 0.0035), (dt + 0.0003, 0.1, 0.0001)]
    ring = excite(deck_ir(r, n, damp=1.6), force_events(n, ev))[:n]
    ring /= peak(ring) + 1e-9
    body = thump(0.4, 140, 42, 0.03, 0.22)
    clat = np.zeros(n)
    for k in range(r.integers(4, 7)):
        c = modal_hit(r, np.exp(r.uniform(np.log(700), np.log(5500), 9)), r.uniform(0.05, 0.18, 9),
                      r.uniform(0.2, 1, 9), 0.3, tau=0.00025, crack=0.2)
        place(clat, c * r.uniform(0.15, 0.4), r.uniform(0.02, 0.28))
    sv_d = r.uniform(0.35, 0.5)
    sv_n = N(sv_d)
    serv = motor_whine(sv_d, curve([(0, 1100), (sv_d, 380)], sv_n, 'exp'), r, gear_teeth=None) * \
        curve([(0, 0), (0.03, 1), (sv_d, 0)], sv_n) * 0.08
    serv = bp(serv, 250, 6000, 1)
    hs = np.concatenate([np.zeros(N(0.05)), hiss(0.35, 1500, 8000, r, env_ad(N(0.35), 0.01, 0.3)) * 0.06])
    y = mix(ring * 0.8, body * 1.0, clat, np.concatenate([np.zeros(N(0.04)), serv]), hs)[:n]
    return fade(sat(y, 1.3), 0, 0.2)


# ---------------------------------------------------------------------------- suit foley
@sound('suit_servo', variants=4, cat='foley', norm=('peak', -6.0), volume=0.25, ref=1.0, rolloff=1.5, maxd=12,
       groups=['suit_foley'], pitch_var=1.0, vol_var=2.0, max_voices=2,
       desc='small suit actuator whir (geared micro-servo), rising/falling')
def suit_servo(v, r):
    d = r.uniform(0.22, 0.45)
    n = N(d)
    f_a, f_b = r.uniform(500, 800), r.uniform(1000, 1700)
    shape = [(0, f_a), (d * r.uniform(0.3, 0.6), f_b), (d, f_a * r.uniform(0.8, 1.1))] if v % 2 == 0 else \
        [(0, f_b), (d, f_a)]
    f = curve(shape, n)
    w = motor_whine(d, f, r, harmonics=((1, 1.0), (2, 0.45), (3, 0.3), (4, 0.12), (5, 0.1), (8, 0.05)),
                    gear_teeth=None, rough=0.15)
    gear = np.sign(np.sin(2 * np.pi * np.cumsum(f / 7.0) / SR)) * 0.25  # gear-mesh buzz
    y = (w + gear * band_noise(n, r, 2000, 9000) * 0.5) * curve([(0, 0), (0.02, 1), (d - 0.04, 0.9), (d, 0)], n)
    y = bp(y, 300, 9000, 1)
    tk = small_click(r, 2000, 7000, 5, 0.02, 0.05) * 0.4
    return mix(tk, y * 0.5, np.concatenate([np.zeros(n - N(0.01)), small_click(r, 1500, 5000, 4, 0.02, 0.05) * 0.3]))


@sound('suit_clank', variants=3, cat='foley', norm=('peak', -6.0), volume=0.25, ref=1.0, rolloff=1.5, maxd=12,
       groups=['suit_foley'], pitch_var=0.8, vol_var=2.0, max_voices=2,
       desc='armor plates knocking against each other (small, rubber-damped mounts)')
def suit_clank(v, r):
    dur = 0.45
    n = N(dur)
    y = np.zeros(n)
    for k in range(r.integers(2, 4)):
        c = modal_hit(r, plate_modes(r.uniform(500, 900), 24, r, aspect=1.6, fmax=12000),
                      decay_law(np.ones(24), 0.12) * r.uniform(0.5, 1.4, 24), r.uniform(0.2, 1, 24), 0.35,
                      tau=r.uniform(0.0002, 0.0006), crack=0.25)
        place(y, c * r.uniform(0.4, 1.0), r.uniform(0, 0.12) if k else 0.0)
    th = thump(0.08, 300, 180, 0.01, 0.03) * 0.3
    return fade(mix(y, th)[:n], 0, 0.1)


@sound('suit_creak', variants=3, cat='foley', norm=('peak', -6.0), volume=0.2, ref=1.0, rolloff=1.5, maxd=10,
       groups=['suit_foley'], pitch_var=1.5, vol_var=2.0, max_voices=2,
       desc='rubberized undersuit / gasket creak (stick-slip through rubber resonances)')
def suit_creak(v, r):
    d = r.uniform(0.2, 0.42)
    n = N(d)
    rate = curve([(0, r.uniform(120, 220)), (d * 0.5, r.uniform(250, 420)), (d, r.uniform(140, 260))], n)
    ex = stick_slip(d, rate, r, jitter=0.2, pulse_ms=0.6)
    fs = np.array([620, 1150, 1900, 2800, 4100]) * r.uniform(0.85, 1.15)
    y = resonator_bank(ex, fs, [0.02, 0.018, 0.012, 0.01, 0.008], [1.0, 0.8, 0.5, 0.3, 0.15])
    y *= curve([(0, 0), (d * 0.15, 1), (d * 0.8, 0.8), (d, 0)], n)
    y += band_noise(n, r, 1500, 6000) * curve([(0, 0), (d * 0.3, 1), (d, 0)], n) * 0.3 * rms(y)
    return y
