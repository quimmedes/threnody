"""Ship ambience: hull groans, distant impacts, machinery drone, ventilation, electrical hum, fluorescent
buzz, drips, steam, sparks, distant screams/whispers, foundry roomtone, mechanical arm servos, power surge,
alarm. Loops are built exactly periodic (integer-cycle tones, circular noise, wrapped events, circular
filtering/convolution) so they are seamless by construction."""
import numpy as np
from scipy import signal as sps

from lib.registry import sound
from lib.recorded import clip, seamless
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place,
                     mix, pad_to, fade, sat, modes_ir, contact_pulse, excite, decay_law, plate_modes, beam_modes,
                     tube_modes, bubbles, smoothstep, rms, peak, limit, shaped_noise, periodic_lfnoise, fft_filter,
                     resonator_bank, stereo, speed, additive, osc_saw_blep, tv_filter, vowel_track, formant_filter,
                     decorrelate, rng)
from lib.synth import (thump, noise_burst, metal_hit, modal_hit, small_click, grit, crackle, stick_slip, hiss,
                       drip_plink, hydraulic, motor_whine, creature_voice)
from sounds.irs import get_ir


def at(sig, t0, n):
    out = np.zeros(n)
    place(out, sig, t0)
    return out


def snap(f, L):
    """Snap a frequency to an integer number of cycles over L seconds (exactly periodic tone)."""
    return round(f * L) / L


def circ_conv(x, ir):
    n = len(x)
    h = ir if len(ir) <= n else ir[:n]
    return np.real(np.fft.ifft(np.fft.fft(x) * np.fft.fft(pad_to(h, n))))


def circ_band(x, lo=None, hi=None):
    def g(f):
        a = np.ones_like(f)
        if lo:
            a *= smoothstep(lo * 0.7, lo * 1.3, f)
        if hi:
            a *= 1 - smoothstep(hi * 0.75, hi * 1.35, f)
        return a
    return fft_filter(x, g, circular=True)


def distant(x, zone='hall', wet=0.7, dry=0.3, fc=None, ch=0, tail=2.5):
    """Bake distance: optional low-pass + convolution with a zone IR (mono out), tail cropped + faded
    (the runtime zone reverb adds the rest)."""
    if fc:
        x = lp(x, fc, 2)
    ir = get_ir(zone)
    h = ir[:, ch]
    y = sps.fftconvolve(x, h) * wet
    y[:len(x)] += x * dry
    m = min(len(y), len(x) + N(tail))
    return fade(y[:m], 0.0, min(tail * 0.7, (m - len(x)) / SR + 0.05))


def periodic_tone(L, n, f, partials, r, am_cycles=(1, 2, 3), am_depth=0.3):
    """Harmonic stack with exactly-periodic slow partial-amplitude modulation."""
    t = tvec(n)
    y = np.zeros(n)
    for k, (h, a) in enumerate(partials):
        fk = snap(f * h, L)
        mod = 1 + am_depth * periodic_lfnoise(n, r.choice(am_cycles) * 2 + 2, r)
        y += a * mod * np.sin(TAU * fk * t + r.uniform(0, TAU))
    return y


# ============================================================================ hull stress
def groan(r, dur, rate_pts, modes_f, modes_t, tonal=0.5, creaks=2, fc=2200):
    n = N(dur)
    rate = curve([(t * dur, f) for t, f in rate_pts], n)
    ex = stick_slip(dur, rate, r, jitter=0.25, pulse_ms=2.5, amp_jitter=0.5)
    ex += band_noise(n, r, 30, 2000, -4) * 0.05
    y = resonator_bank(ex, modes_f, modes_t, r.uniform(0.3, 1.0, len(modes_f)))
    y = y / (rms(y) + 1e-9)
    # tonal 'moan': a mode pulled into a bowed-like oscillation (friction locks onto it)
    if tonal:
        fm = modes_f[r.integers(1, min(5, len(modes_f)))]
        f = fm * curve([(0, 0.97), (dur * 0.5, 1.02), (dur, 0.96)], n) * (1 + 0.006 * lfnoise(n, 3, r))
        tone = additive(f, [(1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12)], n)
        y += tonal * tone * curve([(0, 0), (dur * 0.3, 1), (dur * 0.7, 0.8), (dur, 0)], n) * 0.6
    env = curve([(0, 0), (dur * r.uniform(0.15, 0.35), 1), (dur * 0.7, 0.7), (dur, 0)], n) * \
        (1 + 0.35 * lfnoise(n, 1.5, r))
    y *= env
    for _ in range(creaks):
        cd = r.uniform(0.3, 0.9)
        cn = N(cd)
        cr = stick_slip(cd, curve([(0, r.uniform(90, 160)), (cd, r.uniform(160, 320))], cn), r, jitter=0.3,
                        pulse_ms=1.0)
        cr = resonator_bank(cr, np.exp(r.uniform(np.log(400), np.log(2500), 6)), r.uniform(0.05, 0.2, 6),
                            r.uniform(0.3, 1, 6))
        cr = cr / (rms(cr) + 1e-9) * curve([(0, 0), (cd * 0.3, 1), (cd, 0)], cn) * 0.35
        place(y, cr, r.uniform(0.1, 0.8) * dur)
    return lp(y, fc, 2)


@sound('amb_groan', preload=False, variants=8, cat='amb', bus='ambience', norm=('lufs', -16.0), volume=0.75, ref=8.0, rolloff=0.6,
       maxd=200, priority=3, max_voices=2, pitch_var=1.5,
       desc='huge hull metal stress: stick-slip friction driving low beam/plate modes + tonal moan + creaks, '
            'baked long metallic reverb')
def amb_groan(v, r):
    dur = r.uniform(3.0, 5.5)
    base = r.uniform(26, 48)
    fs = np.concatenate([beam_modes(base, 6), plate_modes(base * 2.2, 16, r, aspect=2.5, fmax=1200)])
    T = decay_law(fs, 1.6, 100, 0.4)
    rp = [(0, r.uniform(8, 18)), (0.3, r.uniform(25, 60)), (0.7, r.uniform(15, 40)), (1, r.uniform(5, 12))]
    y = groan(r, dur, rp, fs, T, tonal=r.uniform(0.3, 0.8), creaks=r.integers(1, 4), fc=r.uniform(1500, 2800))
    z = 'hall' if v % 2 == 0 else 'room'
    y = distant(y, z, wet=0.55, dry=0.45)
    return fade(y, 0.05, 0.6)


@sound('amb_clang_distant', preload=False, variants=6, cat='amb', bus='ambience', norm=('lufs', -16.0), volume=0.9, ref=10.0,
       rolloff=0.6, maxd=250, priority=3, max_voices=2, pitch_var=1.5,
       desc='distant heavy metal impact somewhere in the structure (+ debris), far, long reverb')
def amb_clang_distant(v, r):
    dur = 2.5
    n = N(dur)
    y = metal_hit(r, dur, f11=r.uniform(28, 55), count=80, aspect=r.uniform(1.2, 2.5), t60=r.uniform(1.4, 2.4),
                  f_ref=200, alpha=0.5, tau=r.uniform(0.002, 0.006), crack=0.0)
    y = mix(y, thump(0.6, 90, 35, 0.03, 0.4) * 0.5)
    for _ in range(r.integers(1, 4)):  # debris / secondary bounces
        d = metal_hit(r, 1.0, f11=r.uniform(120, 300), count=30, t60=0.4, tau=0.0008, crack=0.0)
        place(y, d * r.uniform(0.15, 0.4), r.uniform(0.15, 0.9))
    y = distant(y, 'hall', wet=0.75, dry=0.25, fc=r.uniform(1200, 2500))
    return fade(y, 0.002, 0.8)


# ============================================================================ machinery & electrical loops
@sound('amb_drone_loop', cat='amb', bus='ambience', loop=True, stereo=True, norm=('lufsi', -24.0), ceiling=-3.0,
       volume=0.65, positional=False, preload=False, priority=2,
       desc='deep ship machinery drone (sub-heavy, slowly modulated, 40 s exactly periodic, stereo)')
def amb_drone_loop(v, r):
    L = 40.0
    n = N(L)
    t = tvec(n)
    chans = []
    for ch in range(2):
        rr = rng('drone', ch)
        f0 = snap(31.25 + 0.025 * ch, L)
        m1 = periodic_tone(L, n, f0, [(1, 1.0), (2, 0.7), (3, 0.45), (4, 0.3), (5, 0.18), (6, 0.12), (8, 0.06)], rr,
                           am_depth=0.35)
        m2 = periodic_tone(L, n, snap(46.875, L), [(1, 0.6), (2, 0.35), (3, 0.2)], rr, am_depth=0.4)
        beat = np.sin(TAU * snap(47.0, L) * t) * 0.35
        hum = periodic_tone(L, n, 100.0, [(1, 0.2), (2, 0.08), (3, 0.05), (4, 0.03)], rr, am_depth=0.3)
        whine = np.sin(TAU * snap(400.0 + 0.1 * ch, L) * t) * 0.012 * (1 + 0.5 * periodic_lfnoise(n, 6, rr))
        rum = shaped_noise(n, rr, lambda f: (1 - smoothstep(60, 160, f)) * smoothstep(12, 25, f))
        rum *= 1 + 0.4 * periodic_lfnoise(n, 10, rr)
        air = shaped_noise(n, rr, lambda f: smoothstep(150, 400, f) * (1 - smoothstep(1500, 4000, f)) *
                           (np.maximum(f, 1) / 400) ** -0.5)
        air *= 1 + 0.5 * periodic_lfnoise(n, 8, rr)
        # distant pump: slow periodic low thumps (16 per loop)
        pump = np.zeros(n)
        for k in range(16):
            place(pump, thump(1.2, 70, 38, 0.05, 0.7), k * L / 16 + 0.02 * ch, wrap=True)
        y = m1 * 0.5 + m2 * 0.35 + beat + hum + whine + rum * 0.5 + air * 0.06 + pump * 0.25
        chans.append(y)
    return np.stack(chans, axis=1)


# Recorded atmosphere beds (recordings/SOURCES.md), layered over the machinery drone by the zone presets.
@sound('amb_dread_loop', cat='amb', bus='ambience', loop=True, stereo=True, norm=('lufsi', -27.0), ceiling=-3.0,
       volume=0.6, positional=False, preload=False, priority=2,
       desc='recorded dark ambient drone, slowly evolving (64 s loop, stereo)')
def amb_dread_loop(v, r):
    return seamless(clip('drone/dark_ambient_drone_excerpt.flac', mono=False, silence_db=-90.0), 4.0)


@sound('amb_belly_loop', cat='amb', bus='ambience', loop=True, stereo=True, norm=('lufsi', -29.0), ceiling=-3.0,
       volume=0.6, positional=False, preload=False, priority=2,
       desc='recorded low organic rumble, something large breathing in the structure (56 s loop, stereo)')
def amb_belly_loop(v, r):
    return seamless(clip('horror/Ambience_MonstersBelly_00.flac', mono=False, silence_db=-90.0), 4.0)


@sound('amb_vent_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -24.0), ceiling=-6.0, volume=0.6,
       ref=2.0, rolloff=1.0, maxd=25, priority=2, max_voices=4,
       desc='ventilation: duct air hiss + fan blade-pass tone + grille rattle (12 s periodic)')
def amb_vent_loop(v, r):
    L = 12.0
    n = N(L)
    t = tvec(n)
    air = shaped_noise(n, r, lambda f: smoothstep(60, 200, f) * (np.maximum(f, 1) / 500) ** -0.45 *
                       (1 + 1.5 * np.exp(-0.5 * (np.log2(np.maximum(f, 1) / 650) / 0.35) ** 2)) *
                       (1 - smoothstep(6000, 12000, f)))
    flow = 1 + 0.18 * periodic_lfnoise(n, 7, r)
    bp_f = snap(132.5, L)
    blade = additive(np.full(n, bp_f), [(1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)], n) * 0.08
    rattle = shaped_noise(n, r, lambda f: smoothstep(1500, 3000, f) * (1 - smoothstep(6000, 9000, f)))
    rattle *= np.maximum(0, np.sin(TAU * bp_f / 2 * t)) ** 8 * 0.25
    return air * flow + blade + rattle * 0.3


@sound('amb_hum_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -26.0), ceiling=-6.0, volume=0.5,
       ref=1.5, rolloff=1.2, maxd=20, priority=2, max_voices=4,
       desc='electrical transformer hum: 100 Hz magnetostriction + harmonics + rectifier buzz (10 s periodic)')
def amb_hum_loop(v, r):
    L = 10.0
    n = N(L)
    t = tvec(n)
    y = additive(np.full(n, 100.0), [(1, 1.0), (2, 0.6), (3, 0.3), (4, 0.25), (5, 0.1), (6, 0.12), (8, 0.05),
                                     (10, 0.03)], n)
    y *= 1 + 0.08 * periodic_lfnoise(n, 5, r)
    buzz = np.sign(np.sin(TAU * 100 * t)) * shaped_noise(n, r, lambda f: smoothstep(1000, 2000, f) *
                                                        (1 - smoothstep(5000, 8000, f)))
    return y + buzz * 0.04


@sound('amb_fluoro_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -28.0), ceiling=-6.0, volume=0.5,
       ref=1.2, rolloff=1.3, maxd=15, priority=2, max_voices=6,
       desc='failing fluorescent tube: ballast buzz with flicker dropouts + starter ticks (8 s periodic)')
def amb_fluoro_loop(v, r):
    L = 8.0
    n = N(L)
    t = tvec(n)
    from sounds.events import BALLAST
    buzz = additive(np.full(n, 100.0), BALLAST, n)  # 100 Hz is exactly periodic in the 8 s loop
    sizzle = shaped_noise(n, r, lambda f: smoothstep(1200, 2500, f) * (1 - smoothstep(10000, 15000, f)) *
                          (2500.0 / np.maximum(f, 2500.0)) ** 0.5)
    sizzle *= 0.5 + 0.5 * np.abs(np.sin(TAU * 50 * t))
    gate = np.ones(n)
    ticks = np.zeros(n)
    tt = 0.4
    while tt < L - 0.3:
        if r.uniform() < 0.5:
            d = r.uniform(0.03, 0.18)
            a = N(tt)
            b = N(tt + d)
            w = np.ones(b - a)
            ramp = min(N(0.004), len(w) // 2)
            if ramp > 0:
                w[:ramp] = np.linspace(1, 0, ramp)
                w[-ramp:] = np.linspace(0, 1, ramp)
                w[ramp:-ramp] = 0
            gate[a:b] = np.minimum(gate[a:b], 1 - 0.9 * (1 - w))
            place(ticks, small_click(r, 1500, 7000, 4, 0.01, 0.03), tt, wrap=True)
            place(ticks, small_click(r, 1500, 7000, 4, 0.01, 0.03) * 0.6, tt + d, wrap=True)
        tt += r.uniform(0.3, 1.4)
    return (buzz * 0.5 + sizzle * 0.08) * gate + ticks * 0.15


@sound('amb_steam_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -22.0), ceiling=-6.0, volume=0.6,
       ref=1.5, rolloff=1.2, maxd=25, priority=2, max_voices=3,
       desc='steady high-pressure steam leak hiss with sputter (6 s periodic)')
def amb_steam_loop(v, r):
    L = 6.0
    n = N(L)
    jet = shaped_noise(n, r, lambda f: smoothstep(500, 1500, f) * (np.maximum(f, 1) / 4000) ** 0.3 *
                       (1 - smoothstep(12000, 18000, f)))
    turb = 1 + 0.25 * periodic_lfnoise(n, 180, r) + 0.15 * periodic_lfnoise(n, 30, r)
    sput = np.ones(n)
    for _ in range(4):
        c = r.uniform(0, L)
        w = r.uniform(0.04, 0.12)
        tt = tvec(n)
        dd = np.minimum(np.abs(tt - c), L - np.abs(tt - c))
        sput *= 1 - 0.45 * np.exp(-0.5 * (dd / w) ** 2)
    rumble = shaped_noise(n, r, lambda f: smoothstep(60, 120, f) * (1 - smoothstep(300, 600, f))) * 0.3
    return jet * turb * sput + rumble


@sound('amb_alarm_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -18.0), ceiling=-3.0, volume=0.6,
       ref=4.0, rolloff=0.8, maxd=80, priority=4, max_voices=2,
       desc='emergency klaxon: rising buzzy whoop through horn resonances, 2 whoops per 4 s loop')
def amb_alarm_loop(v, r):
    L = 4.0
    n = N(L)
    y = np.zeros(n)
    for k in range(2):
        wd = 1.55
        wn = N(wd)
        f = curve([(0, 360), (1.3, 820), (wd, 800)], wn, 'exp')
        s = osc_saw_blep(f) * 0.6 + np.sign(np.sin(TAU * np.cumsum(f) / SR)) * 0.4
        s = peaks(bp(s, 250, 5000, 1), [(1150, 2.0, 9.0), (2500, 2.5, 6.0)])
        s = sat(s * 1.5, 1.5) * curve([(0, 0), (0.03, 1), (wd - 0.08, 1), (wd, 0)], wn)
        place(y, s, k * 2.0 + 0.1, wrap=True)
    y = y / (peak(y) + 1e-9)
    ir = get_ir('room')[:, 0]
    return y + circ_conv(y, ir) * 0.35


# ============================================================================ water / steam / sparks
@sound('amb_drip', variants=10, cat='amb', bus='ambience', norm=('peak', -6.0), volume=0.45, ref=1.0, rolloff=1.2,
       maxd=18, priority=1, max_voices=6, pitch_var=2.0, vol_var=3.0,
       desc='water drops: 01-05 into puddles (Minnaert bubble plink), 06-10 onto metal (tick + tiny ring)')
def amb_drip(v, r):
    on_metal = v >= 5
    y = drip_plink(r, np.exp(r.uniform(np.log(800), np.log(2800))), 1.0, on_metal=on_metal)
    if not on_metal and r.uniform() < 0.6:  # secondary droplet falling back
        place_t = r.uniform(0.05, 0.12)
        y2 = drip_plink(r, np.exp(r.uniform(np.log(1800), np.log(4000))), 0.25)
        out = np.zeros(max(len(y), N(place_t) + len(y2)))
        place(out, y, 0)
        place(out, y2, place_t)
        y = out
    return fade(y, 0.0, 0.02)


@sound('amb_dripping_loop', cat='amb', bus='ambience', loop=True, norm=('lufsi', -30.0), ceiling=-8.0, volume=0.5,
       ref=1.5, rolloff=1.1, maxd=20, priority=1, max_voices=4,
       desc='leaking ceiling: three drip sources at different rates into puddles / onto metal (12 s periodic)')
def amb_dripping_loop(v, r):
    L = 12.0
    n = N(L)
    y = np.zeros(n)
    for src, (period, metal, lvl) in enumerate([(1.5, False, 1.0), (2.4, True, 0.6), (4.0, False, 0.8)]):
        k = int(L / period)
        per = L / k
        f0 = np.exp(r.uniform(np.log(900), np.log(2200)))
        for i in range(k):
            t0 = i * per + r.uniform(-0.12, 0.12) * per
            d = drip_plink(r, f0 * r.uniform(0.85, 1.15), lvl * r.uniform(0.7, 1.0), on_metal=metal)
            place(y, d, t0, wrap=True)
    ir = get_ir('corridor')[:, 0]
    return y + circ_conv(y, ir) * 0.25


@sound('amb_steam_burst', variants=3, cat='amb', bus='ambience', norm=('peak', -2.0), volume=0.85, ref=3.0,
       rolloff=0.9, maxd=60, priority=4, max_voices=2,
       desc='relief valve pops: clank + violent high-pressure jet + decay + condensate spit')
def amb_steam_burst(v, r):
    dur = r.uniform(1.6, 2.8)
    n = N(dur)
    hold = r.uniform(0.5, 1.2)
    env = curve([(0, 0), (0.015, 1.0), (hold, 0.8), (dur, 0)], n) * (1 + 0.15 * lfnoise(n, 25, r))
    x = noise(n, r)
    fc = curve([(0, 5000), (hold, 4200), (dur, 2000)], n)
    jet = tv_filter(x, 'bp', fc, 0.6) * 0.7 + hp(x, 6000, 2) * 0.3
    jet *= env
    rum = lp(noise(n, r, 'brown'), 300, 2)
    rum = rum / (rms(rum) + 1e-9) * env * 0.4
    clank = metal_hit(r, 0.6, f11=r.uniform(200, 320), count=30, t60=0.3, tau=0.0004, crack=0.3)
    spit = grit(dur, 200, r, 2000, 9000, amp=0.6) * env
    y = mix(jet / (rms(jet) + 1e-9) * 0.25, rum * 0.15, clank * 0.6, spit * 0.15)[:n]
    return fade(y, 0.0, 0.3)


@sound('amb_spark', variants=5, cat='amb', bus='ambience', norm=('peak', -2.0), volume=0.85, ref=2.0, rolloff=1.0,
       maxd=40, priority=4, max_voices=3, pitch_var=2.0,
       desc='electrical arcing: crackle clusters, 100 Hz buzzing arc, zap, falling sparks ticking on metal')
def amb_spark(v, r):
    dur = r.uniform(0.5, 1.4)
    n = N(dur)
    t = tvec(n)
    cl = np.zeros(n)
    for _ in range(r.integers(2, 6)):
        cd = r.uniform(0.03, 0.2)
        c = crackle(cd, r.uniform(2000, 6000), r, 800, 16000, decay=0.0008, amp_pow=1.5)
        place(cl, c * env_ad(len(c), 0.001, cd), r.uniform(0, dur * 0.6))
    ad = r.uniform(0.1, 0.4)
    an = N(ad)
    arc = band_noise(an, r, 300, 12000, -1) * (0.3 + 0.7 * np.abs(np.sin(TAU * 100 * tvec(an)))) ** 2
    arc *= curve([(0, 0), (0.005, 1), (ad * 0.7, 0.8), (ad, 0)], an)
    zd = 0.12
    zap = np.sin(TAU * np.cumsum(curve([(0, 3500), (zd, 400)], N(zd), 'exp')) / SR) * env_ad(N(zd), 0.001, zd)
    fall = np.zeros(n)
    for _ in range(r.integers(4, 10)):
        place(fall, small_click(r, 3000, 11000, 4, 0.02, 0.05, tau=0.00003) * r.uniform(0.05, 0.25),
              r.uniform(0.15, dur))
    y = mix(cl * 0.8, at(arc * 0.35, r.uniform(0, 0.1), n), zap * 0.2, fall)[:n]
    return fade(y, 0.0, 0.08)


# ============================================================================ unsettling distant voices
@sound('amb_distant_scream', preload=False, variants=2, cat='amb', bus='ambience', norm=('lufs', -18.0), volume=0.55, ref=15.0,
       rolloff=0.5, maxd=300, priority=3, max_voices=1,
       desc='far-off scream through the structure: a recorded scream, band-limited, long hall reverb, sparse')
def amb_distant_scream(v, r):
    y = clip(f'horror/Scream_Male_0{v}.wav')
    y = hp(lp(y, 1800, 2), 250, 2)
    y = distant(y, 'hall', wet=0.9, dry=0.12)
    return fade(y, 0.05, 1.0)


def whisper_phrase(r, dur):
    """Unvoiced gibberish: noise through fast-moving formants, sibilant and plosive bursts."""
    n = N(dur)
    seq = []
    t = 0.0
    vowels = ['a', 'e', 'i', 'o', 'u', 'uh', 'er', 'ae']
    while t < dur:
        seq.append((t, vowels[r.integers(0, len(vowels))]))
        t += r.uniform(0.08, 0.22)
    F, B = vowel_track(seq, n, scale=1.0, bw_scale=1.6)
    x = noise(n, r)
    y = formant_filter(x, F, B)
    y /= rms(y) + 1e-9
    syl = np.zeros(n)
    t = 0.0
    while t < dur:
        d = r.uniform(0.12, 0.3)
        place(syl, np.sin(np.pi * np.linspace(0, 1, N(d))) ** 1.5 * r.uniform(0.4, 1.0), t)
        t += d + r.uniform(0.0, 0.12)
    y *= syl
    for _ in range(int(dur * 3)):  # 's' / 'sh' / 't' consonants
        cd = r.uniform(0.04, 0.14)
        lo = r.choice([2500, 4000, 5500])
        c = band_noise(N(cd), r, lo, lo * 2.2) * np.sin(np.pi * np.linspace(0, 1, N(cd))) * r.uniform(0.3, 0.9)
        place(y, c, r.uniform(0, dur))
    return y


@sound('amb_whisper', preload=False, variants=2, cat='amb', bus='ambience', norm=('lufs', -22.0), volume=0.45, ref=4.0,
       rolloff=0.8, maxd=40, priority=3, max_voices=1,
       desc='unintelligible layered whispering from somewhere in the dark, reverse-swelled, metallic reverb')
def amb_whisper(v, r):
    dur = r.uniform(2.5, 3.5)
    n = N(dur)
    a = whisper_phrase(r, dur)
    b = whisper_phrase(r, dur * 0.9)
    y = mix(a, at(b * 0.6, r.uniform(0.1, 0.4), n))[:n]
    y = y * curve([(0, 0), (dur * 0.4, 1), (dur * 0.8, 0.8), (dur, 0)], n)
    rev = distant(y[::-1].copy(), 'corridor', wet=1.0, dry=0.0)[:n][::-1]  # reverse reverb swell
    y = mix(y * 0.8, rev * 0.5)
    y = hp(y, 300, 2)
    y = distant(y, 'room', wet=0.4, dry=0.7)
    return fade(y, 0.2, 0.8)


# ============================================================================ foundry hall
@sound('amb_foundry_loop', cat='amb', bus='ambience', loop=True, stereo=True, norm=('lufsi', -23.0), ceiling=-3.0,
       volume=0.85, positional=False, preload=False, priority=2,
       desc='Smelting Bay roomtone: huge-space rumble, distant machinery, ringing hall modes, far creaks and '
            'clanks, all circularly convolved with the hall IR (48 s periodic, stereo)')
def amb_foundry_loop(v, r):
    L = 48.0
    n = N(L)
    t = tvec(n)
    ev = np.zeros(n)
    for _ in range(7):  # far creaks
        cd = r.uniform(1.0, 2.5)
        cn = N(cd)
        ex = stick_slip(cd, curve([(0, r.uniform(8, 20)), (cd * 0.5, r.uniform(20, 45)), (cd, 10)], cn), r,
                        jitter=0.3, pulse_ms=3.0)
        fs = plate_modes(r.uniform(40, 70), 14, r, aspect=2.2, fmax=900)
        g = resonator_bank(ex, fs, decay_law(fs, 1.2, 100, 0.4), r.uniform(0.3, 1, len(fs)))
        g = g / (rms(g) + 1e-9) * curve([(0, 0), (cd * 0.3, 1), (cd, 0)], cn)
        place(ev, g * r.uniform(0.2, 0.5), r.uniform(0, L), wrap=True)
    for _ in range(5):  # far clanks
        c = metal_hit(r, 1.5, f11=r.uniform(40, 90), count=50, t60=1.2, tau=0.004, crack=0.0)
        place(ev, lp(c, 1500, 2) * r.uniform(0.2, 0.6), r.uniform(0, L), wrap=True)
    chans = []
    ir = get_ir('hall')
    for ch in range(2):
        rr = rng('foundry', ch)
        rum = shaped_noise(n, rr, lambda f: (1 - smoothstep(50, 120, f)) * smoothstep(10, 20, f))
        rum *= 1 + 0.4 * periodic_lfnoise(n, 12, rr)
        mach = periodic_tone(L, n, 27.5, [(1, 1.0), (2, 0.6), (3, 0.5), (4, 0.3), (6, 0.2)], rr, am_depth=0.5) * 0.2
        mach += periodic_tone(L, n, 41.25, [(1, 0.6), (2, 0.4), (3, 0.2)], rr, am_depth=0.5) * 0.15
        modes = np.zeros(n)
        for f, lv in [(43, 1.0), (61, 0.7), (87, 0.9), (131, 0.6), (176, 0.5), (263, 0.35), (412, 0.2)]:
            modes += lv * np.sin(TAU * snap(f * (1 + 0.001 * ch), L) * t + rr.uniform(0, TAU)) * \
                (0.5 + 0.5 * periodic_lfnoise(n, rr.integers(3, 8) * 2, rr))
        air = shaped_noise(n, rr, lambda f: smoothstep(300, 700, f) * (1 - smoothstep(3000, 7000, f)) *
                           (np.maximum(f, 1) / 700) ** -0.7)
        air *= 1 + 0.5 * periodic_lfnoise(n, 10, rr)
        wet = circ_conv(ev, ir[:, ch])
        y = rum * 0.6 + mach + modes * 0.05 + air * 0.05 + wet * 0.5
        chans.append(y)
    return np.stack(chans, axis=1)


@sound('amb_arm_servo', preload=False, variants=4, cat='amb', bus='ambience', norm=('lufs', -14.0), volume=0.5, ref=8.0,
       rolloff=0.7, maxd=150, priority=5, max_voices=2,
       desc='giant mechanical arm: brake release clunk, heavy hydraulic drive (pump whine ~ speed, flow), '
            'structural groan, end-of-travel slam + pressure release hiss')
def amb_arm_servo(v, r):
    dur = r.uniform(3.2, 5.0)
    n = N(dur)
    mv0, mv1 = 0.35, dur - r.uniform(0.6, 0.9)
    spd = curve([(0, 0), (mv0, 0), (mv0 + 0.4, 1), (mv1 - 0.5, r.uniform(0.7, 1.0)), (mv1, 0), (dur, 0)], n)
    hyd = hydraulic(dur, spd, r, pump_f=r.uniform(160, 240))
    start = metal_hit(r, 1.2, f11=r.uniform(60, 90), count=50, t60=0.6, tau=0.002, crack=0.1) * 0.6
    end = metal_hit(r, 2.0, f11=r.uniform(35, 55), count=70, t60=1.1, tau=0.003, crack=0.1)
    end = mix(end, thump(0.6, 110, 38, 0.03, 0.35) * 0.8)
    gr = groan(r, mv1 - mv0, [(0, 12), (0.5, 30), (1, 15)], beam_modes(r.uniform(30, 45), 6),
               decay_law(beam_modes(40, 6), 1.2, 100, 0.4), tonal=0.4, creaks=1, fc=1800)
    rel = hiss(1.2, 1500, 9000, r, env_ad(N(1.2), 0.01, 1.0)) * 0.25
    y = mix(start, hyd * 0.5, at(gr * 0.25, mv0, n), at(end * 1.0, mv1, n), at(rel, mv1 + 0.05, n))
    y = distant(y, 'hall', wet=0.35, dry=0.8)
    return fade(y, 0.002, 0.8)


@sound('amb_power_surge', cat='amb', bus='ambience', stereo=True, norm=('lufs', -12.0), volume=0.4,
       positional=False, priority=8,
       desc='power relay restored: contactors slamming in sequence, transformer hum swell, rising whine, '
            'tubes ticking on, deep thoom (hall reverb, stereo)')
def amb_power_surge(v, r):
    dur = 7.0
    n = N(dur)
    t = tvec(n)
    dry = np.zeros(n)
    times = [0.0, 0.45, 0.8, 1.05, 1.25, 1.4, 1.52]
    for k, t0 in enumerate(times):
        c = metal_hit(r, 1.0, f11=r.uniform(90, 160), count=40, t60=0.5, tau=0.0008, crack=0.3)
        c = mix(c, thump(0.3, 180, 70, 0.01, 0.12) * 0.5)
        place(dry, c * (0.5 + 0.08 * k), t0)
    sw = curve([(0, 50), (1.6, 120), (3.0, 1400), (4.0, 1500)], n, 'exp')
    whine = additive(sw, [(1, 1.0), (2, 0.3), (3, 0.15)], n) * curve([(0, 0), (1.5, 0.2), (3.0, 0.6), (4.5, 0.3),
                                                                       (dur, 0)], n) * 0.12
    hum = additive(np.full(n, 100.0), [(1, 1.0), (2, 0.6), (3, 0.3), (4, 0.25), (6, 0.1)], n) * \
        curve([(0, 0), (1.6, 0.2), (2.4, 1.0), (dur - 1, 0.6), (dur, 0)], n) * 0.15
    for _ in range(10):
        place(dry, small_click(r, 1500, 7000, 4, 0.02, 0.05) * r.uniform(0.1, 0.3), r.uniform(1.8, 3.2))
    th = thump(2.5, 60, 28, 0.08, 1.6) * 1.0
    place(dry, th, 2.35)
    place(dry, lp(noise_burst(1.5, 20, 400, r, attack=0.02, t60=1.0), 200, 2) * 0.5, 2.3)
    y = dry + whine + hum
    ir = get_ir('hall')
    L_ = sps.fftconvolve(y, ir[:, 0])[:n] * 0.45 + y
    R_ = sps.fftconvolve(y, ir[:, 1])[:n] * 0.45 + y
    return fade(np.stack([L_, R_], axis=1), 0.0, 1.5)
