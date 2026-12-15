"""Rivet Driver (pneumatic rivet gun repurposed as a weapon), impacts, melee, gore."""
import numpy as np

from lib.registry import sound
from lib.recorded import clip, shots
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place,
                     mix, pad_to, fade, sat, modes_ir, contact_pulse, excite, decay_law, plate_modes, beam_modes,
                     tube_modes, clustered_modes, tv_filter, bubbles, smoothstep, rms, peak, limit, additive,
                     osc_sine, periodic_lfnoise, shaped_noise)
from lib.synth import (thump, noise_burst, metal_hit, modal_hit, small_click, grit, crackle, hiss, whoosh,
                       wet_squelch, motor_whine, stick_slip, drip_plink)
from lib.dsp import resonator_bank


def at(sig, t0, total_n):
    out = np.zeros(total_n)
    place(out, sig, t0)
    return out


# Shots are recorded gunfire (recordings/SOURCES.md): each take holds several shots, one per variant. A close
# outdoor recording is a bare crack (peak-normalized it is 10 dB quieter than the creatures), so the shots are
# normalized by loudness into the limiter, as game gunfire is; the zone reverb supplies the room.
@sound('rivet_fire', variants=5, cat='weapon', norm=('lufs', -16.0), volume=0.8, ref=3.0, rolloff=0.8, maxd=120,
       priority=8, max_voices=6, pitch_var=0.4, vol_var=0.8,
       desc='recorded pistol shots, close microphones (9 mm and .45)')
def rivet_fire(v, r):
    take, i = [('firearms/X_39P.flac', 0), ('firearms/X_39P.flac', 1), ('firearms/X_39P.flac', 2),
               ('firearms/A_42P.flac', 0), ('firearms/A_42P.flac', 1)][v]
    return fade(shots(clip(take, silence_db=-75.0), i + 1, 1.2)[i], 0.0, 0.5)


@sound('rivet_fire_charged', variants=2, cat='weapon', norm=('lufs', -15.0), volume=0.85, ref=3.5, rolloff=0.7,
       maxd=150, priority=9, max_voices=2, desc='overcharged shot: recorded 12-gauge shotgun, close microphones')
def rivet_fire_charged(v, r):
    return fade(shots(clip('firearms/N_30P.flac', silence_db=-75.0), v + 1, 1.6)[v], 0.0, 0.6)


@sound('rivet_charge', cat='weapon', norm=('peak', -4.0), volume=0.4, ref=2.0, rolloff=1.0, maxd=40, priority=6,
       desc='charge-up: coil capacitor whine sweeping up + compressor ramp + rising pressure hiss (1.1 s)')
def rivet_charge(v, r):
    d = 1.25
    n = N(d)
    t = tvec(n)
    f = curve([(0, 280), (1.05, 3100), (d, 3200)], n, 'exp')
    whine = additive(f, [(1, 1.0), (2, 0.25), (3, 0.12)], n) * curve([(0, 0), (0.1, 0.4), (1.05, 1.0), (d, 0.9)], n)
    buzz = np.sign(np.sin(TAU * 100 * t)) * 0.2 * band_noise(n, r, 800, 5000)
    comp = motor_whine(d, curve([(0, 70), (1.0, 230)], n), r, harmonics=((1, 1), (2, 0.7), (3, 0.5), (4, 0.3),
                                                                           (6, 0.2), (8, 0.1)), rough=0.1)
    pres = hiss(d, 2000, 9000, r, curve([(0, 0), (1.1, 1.0), (d, 0.6)], n), turb_depth=0.2) * 0.25
    y = whine * 0.25 + buzz * curve([(0, 0.2), (d, 1)], n) * 0.15 + comp * 0.2 * curve([(0, 0), (0.2, 1), (d, 1)], n) \
        + pres
    tk = small_click(r, 2000, 8000, 5, 0.02, 0.06) * 0.5
    y = mix(tk, y)[:n]
    return fade(y, 0.002, 0.08)


@sound('rivet_dry', cat='weapon', norm=('peak', -4.0), volume=0.6, ref=1.5, rolloff=1.2, maxd=20, priority=5,
       desc='empty: trigger click + solenoid clack + weak air puff')
def rivet_dry(v, r):
    n = N(0.4)
    a = small_click(r, 2500, 9000, 6, 0.025, 0.08)
    b = modal_hit(r, np.exp(r.uniform(np.log(500), np.log(2600), 8)), r.uniform(0.02, 0.06, 8), r.uniform(0.3, 1, 8),
                  0.2, tau=0.0004, crack=0.25)
    pf = hiss(0.15, 800, 6000, r, env_ad(N(0.15), 0.002, 0.1)) * 0.12
    return mix(a * 0.6, at(b, 0.022, n) * 0.7, at(pf, 0.03, n))[:n]


def scrape(r, dur, f_lo=900, f_hi=6000, rate=(60, 160), modes=None):
    n = N(dur)
    ex = stick_slip(dur, curve([(0, rate[0]), (dur, rate[1])], n), r, jitter=0.3, pulse_ms=0.4)
    ex += band_noise(n, r, f_lo, f_hi) * 0.15
    if modes is None:
        modes = np.exp(r.uniform(np.log(f_lo), np.log(f_hi), 10))
    y = resonator_bank(ex, modes, r.uniform(0.02, 0.08, len(modes)), r.uniform(0.3, 1, len(modes)))
    return y / (rms(y) + 1e-9) * curve([(0, 0), (dur * 0.2, 1), (dur * 0.8, 0.8), (dur, 0)], n)


def jingle(r, dur, count=14):
    n = N(dur)
    y = np.zeros(n)
    for k in range(count):
        c = small_click(r, 3000, 11000, 4, 0.04, 0.08, tau=0.00004, crack=0.3)
        place(y, c * r.uniform(0.1, 0.5), r.uniform(0, dur * 0.8))
    return y


@sound('rivet_reload_eject', cat='weapon', norm=('peak', -3.0), volume=0.6, ref=1.5, rolloff=1.2, maxd=20,
       priority=5, desc='reload 1/3: coil magazine latch release + slide out + rivet rattle + hiss')
def rivet_reload_eject(v, r):
    n = N(0.7)
    latch = small_click(r, 1500, 7000, 7, 0.04, 0.1)
    sl = scrape(r, 0.22, 900, 5500, (80, 30)) * 0.12
    jn = jingle(r, 0.3, 12)
    hs = hiss(0.2, 2000, 9000, r, env_ad(N(0.2), 0.003, 0.15)) * 0.1
    thk = modal_hit(r, plate_modes(380, 20, r, aspect=1.8, fmax=7000), decay_law(np.ones(20), 0.07),
                    r.uniform(0.2, 1, 20), 0.2, tau=0.0008, crack=0.15) * 0.4
    return mix(latch * 0.8, at(hs, 0.01, n), at(sl, 0.05, n), at(jn, 0.2, n), at(thk, 0.28, n))[:n]


@sound('rivet_reload_insert', cat='weapon', norm=('peak', -3.0), volume=0.6, ref=1.5, rolloff=1.2, maxd=20,
       priority=5, desc='reload 2/3: fresh coil mag slides in and seats with a heavy thunk, rivets settle')
def rivet_reload_insert(v, r):
    n = N(0.65)
    sl = scrape(r, 0.2, 1000, 6000, (40, 110)) * 0.12
    seat = modal_hit(r, plate_modes(300, 26, r, aspect=1.5, fmax=9000), decay_law(np.ones(26), 0.11) *
                     r.uniform(0.6, 1.3, 26), r.uniform(0.2, 1, 26), 0.35, tau=0.0005, crack=0.3)
    th = thump(0.15, 220, 110, 0.01, 0.06) * 0.5
    jn = jingle(r, 0.25, 10)
    return mix(sl, at(seat * 0.9, 0.2, n), at(th, 0.2, n), at(jn * 0.7, 0.23, n))[:n]


@sound('rivet_reload_latch', cat='weapon', norm=('peak', -3.0), volume=0.6, ref=1.5, rolloff=1.2, maxd=20,
       priority=5, desc='reload 3/3: latch snap + pneumatic pump-up + amber ready beep')
def rivet_reload_latch(v, r):
    n = N(0.85)
    s1 = small_click(r, 2000, 9000, 7, 0.03, 0.08)
    s2 = small_click(r, 1200, 6000, 7, 0.04, 0.08)
    pd = 0.4
    pn = N(pd)
    pump = motor_whine(pd, curve([(0, 220), (pd, 880)], pn, 'exp'), r,
                       harmonics=((1, 1), (2, 0.5), (3, 0.3), (5, 0.1)), rough=0.1) * \
        curve([(0, 0), (0.04, 1), (pd - 0.05, 1), (pd, 0)], pn) * 0.12
    ph = hiss(pd, 1500, 8000, r, curve([(0, 0), (pd, 1)], pn)) * 0.05
    bn = N(0.07)
    bt = tvec(bn)
    beep = (np.sin(TAU * 2200 * bt) + 0.2 * np.sin(TAU * 6600 * bt)) * curve([(0, 0), (0.003, 1), (0.06, 1),
                                                                               (0.07, 0)], bn) * 0.12
    return mix(s1 * 0.8, at(s2 * 0.6, 0.009, n), at(pump + ph, 0.06, n), at(beep, 0.55, n))[:n]


# ---------------------------------------------------------------------------- impacts
def rivet_ping(r, dur=0.5):
    fs = np.exp(r.uniform(np.log(3800), np.log(11500), 7))
    return modal_hit(r, fs, r.uniform(0.08, 0.35, 7), r.uniform(0.3, 1.0, 7), dur, tau=0.00004)


def target_ring(r, kind, dur):
    if kind == 'panel':
        return metal_hit(r, dur, f11=r.uniform(95, 140), count=60, aspect=1.5, t60=0.55, f_ref=600, alpha=0.5,
                         tau=0.00006, crack=0.0)
    if kind == 'beam':
        fs = np.concatenate([beam_modes(r.uniform(260, 340), 8), plate_modes(900, 20, r, fmax=12000)])
        T = np.concatenate([decay_law(fs[:8], 1.1, 500, 0.4), decay_law(fs[8:], 0.25, 2000, 0.5)])
        return modal_hit(r, fs, T, np.concatenate([0.85 ** np.arange(8), r.uniform(0.1, 0.4, 20)]), dur, tau=0.00006)
    if kind == 'pipe':
        fs = tube_modes(r.uniform(380, 460), 14, r, jitter=0.01, stretch=1.07)
        return modal_hit(r, fs, decay_law(fs, 0.9, 500, 0.45), 0.85 ** np.arange(14) * r.uniform(0.4, 1, 14), dur,
                         tau=0.00006)
    if kind == 'grate':
        fs = clustered_modes(np.array([57.0 * k * k for k in range(3, 12)]), 4, 0.02, r)
        return modal_hit(r, fs, decay_law(fs, 0.3, 1000, 0.5), r.uniform(0.2, 1, len(fs)), dur, tau=0.00006)
    # heavy wall
    return metal_hit(r, dur, f11=r.uniform(55, 70), count=70, aspect=1.2, t60=0.32, f_ref=500, alpha=0.6,
                     tau=0.00008, crack=0.0)


@sound('rivet_impact_metal', variants=5, cat='weapon', norm=('peak', -1.5), volume=1.0, ref=2.5, rolloff=1.0,
       maxd=70, priority=6, max_voices=6, pitch_var=0.8, vol_var=1.5,
       desc='hot rivet strikes steel: bright contact crack + target modes (panel/beam/pipe/grate/wall) + '
            'rivet ping + embed sizzle + spall')
def rivet_impact_metal(v, r):
    kind = ['panel', 'beam', 'pipe', 'grate', 'wall'][v]
    dur = 1.6
    n = N(dur)
    ring = target_ring(r, kind, dur)
    crack = noise_burst(0.02, 2500, 16000, r, attack=0.0001, t60=0.004)
    ping = rivet_ping(r)
    sz_n = N(0.6)
    sizzle = (hp(noise(sz_n, r), 4000, 2) * 0.4 + crackle(0.6, 300, r, 3000, 15000)) * env_ad(sz_n, 0.01, 0.45)
    spall = grit(0.15, 600, r, 3000, 14000, amp=0.5) * env_ad(N(0.15), 0.001, 0.1)
    th = thump(0.12, 300, 160, 0.008, 0.04)
    y = mix(ring * 0.8, crack * 0.6, ping * 0.25, sizzle * 0.05, spall * 0.3, th * 0.25)[:n]
    return fade(sat(y, 1.3), 0.0, 0.3)


@sound('rivet_impact_flesh', variants=5, cat='weapon', norm=('peak', -2.0), volume=1.0, ref=2.5, rolloff=1.0,
       maxd=60, priority=6, max_voices=6, pitch_var=1.0, vol_var=1.5,
       desc='rivet into dead tissue: dull wet thuck + squelch + (bone crack) + searing sizzle')
def rivet_impact_flesh(v, r):
    dur = 0.9
    n = N(dur)
    th = thump(0.25, r.uniform(170, 220), r.uniform(80, 100), 0.012, 0.07, attack=0.001)
    pk = lp(noise_burst(0.05, 80, 2500, r, attack=0.0004, t60=0.02), 1800, 2)
    sq = wet_squelch(r.uniform(0.22, 0.32), r, f_from=r.uniform(1500, 2200), f_to=r.uniform(350, 550), q=2.5,
                     pops=r.integers(10, 25))
    layers = [th * 1.0, pk * 0.7, sq * 0.5]
    if v in (1, 3):
        bone = mix(noise_burst(0.01, 1200, 12000, r, attack=0.0001, t60=0.002),
                   modal_hit(r, np.exp(r.uniform(np.log(1200), np.log(4500), 6)), r.uniform(0.01, 0.03, 6),
                             r.uniform(0.3, 1, 6), 0.06, tau=0.0001))
        layers.append(at(bone * 0.5, r.uniform(0.005, 0.015), n))
    sz_n = N(0.5)
    sear = crackle(0.5, 500, r, 2000, 12000) * env_ad(sz_n, 0.02, 0.35)
    layers.append(at(sear * 0.25, 0.02, n))
    y = mix(*layers)[:n]
    return fade(sat(y, 1.5), 0.0, 0.2)


@sound('rivet_ricochet', variants=3, cat='weapon', norm=('peak', -2.0), volume=0.55, ref=2.0, rolloff=1.0, maxd=70,
       priority=5, max_voices=3, pitch_var=1.0,
       desc='glancing hit: ping + tumbling rivet whistling away (doppler drop) + distant second bounce')
def rivet_ricochet(v, r):
    dur = 1.3
    n = N(dur)
    hit = mix(noise_burst(0.02, 2500, 16000, r, attack=0.0001, t60=0.003) * 0.6, rivet_ping(r, 0.6) * 0.5,
              metal_hit(r, 0.6, f11=r.uniform(150, 260), count=30, t60=0.25, tau=0.00005, crack=0.0) * 0.4)
    wd = r.uniform(0.45, 0.7)
    wn = N(wd)
    f = curve([(0, r.uniform(3200, 4200)), (wd, r.uniform(1300, 1800))], wn, 'exp')
    tumble = 1 + 0.55 * np.sin(TAU * np.cumsum(np.full(wn, r.uniform(38, 70))) / SR)
    wh = tv_filter(noise(wn, r), 'bp', f, 14.0) * tumble * curve([(0, 0), (0.02, 1), (wd * 0.4, 0.7), (wd, 0)], wn)
    tone = np.sin(TAU * np.cumsum(f) / SR) * tumble * curve([(0, 0), (0.02, 1), (wd, 0)], wn) * 0.15
    wh = wh / (rms(wh) + 1e-9) * 0.12 + tone
    b2 = lp(rivet_ping(r, 0.4), 4000, 2) * 0.12
    y = mix(hit, at(wh, 0.01, n), at(b2, wd + r.uniform(0.05, 0.2), n))[:n]
    return fade(y, 0, 0.2)


@sound('rivet_vent', variants=2, cat='weapon', norm=('peak', -4.0), volume=0.55, ref=1.5, rolloff=1.2, maxd=25,
       priority=4, desc='gun vents excess pressure: valve click + falling hiss + vent flap rattle')
def rivet_vent(v, r):
    d = r.uniform(0.9, 1.25)
    n = N(d)
    t = tvec(n)
    pres = curve([(0, 1.0), (d, 0.0)], n) ** 1.5
    x = noise(n, r)
    hsig = tv_filter(x, 'bp', 1500 + 5000 * pres, 0.9) * env_ad(n, 0.005, d * 0.9) * (1 + 0.3 * lfnoise(n, 35, r))
    flap = grit(d * 0.6, 120, r, 1500, 7000, amp=0.4)
    ck = small_click(r, 1500, 6500, 6, 0.03, 0.08)
    return fade(mix(ck * 0.5, hsig * 0.6, flap * 0.15)[:n], 0, 0.1)


@sound('rivet_laser_loop', cat='weapon', loop=True, norm=('lufsi', -38.0), ceiling=-20.0, volume=0.25, ref=0.8,
       rolloff=2.0, maxd=4, priority=2, desc='very quiet laser-sight emitter hum (periodic 2.0 s loop)')
def rivet_laser_loop(v, r):
    L = 2.0
    n = N(L)
    t = tvec(n)
    hum = np.sin(TAU * 120 * t) * 0.3 + np.sin(TAU * 240 * t) * 0.15 + np.sin(TAU * 360 * t) * 0.05
    whine = np.sin(TAU * 2400 * t) * (1 + 0.2 * np.sin(TAU * 3 * t)) * 0.15 + np.sin(TAU * 7200 * t) * 0.03
    hs = shaped_noise(n, r, lambda f: smoothstep(2000, 4000, f) * (1 - smoothstep(9000, 14000, f))) * 0.05
    return hum + whine + hs


# ---------------------------------------------------------------------------- melee & gore
@sound('melee_whoosh', variants=3, cat='weapon', norm=('peak', -4.0), volume=0.6, ref=1.2, rolloff=1.3, maxd=15,
       priority=4, pitch_var=1.0, desc='armored arm swing: air whoosh + plate jostle + actuator whir')
def melee_whoosh(v, r):
    d = r.uniform(0.38, 0.5)
    n = N(d)
    w = whoosh(d, r, f_lo=220, f_hi=r.uniform(1600, 2400), q=1.1, peak_t=r.uniform(0.45, 0.6), width=0.2)
    jost = np.zeros(n)
    for k in range(2):
        c = modal_hit(r, plate_modes(r.uniform(600, 900), 20, r, fmax=10000), decay_law(np.ones(20), 0.08),
                      r.uniform(0.2, 1, 20), 0.2, tau=0.0003, crack=0.2)
        place(jost, c * r.uniform(0.1, 0.25), r.uniform(0.0, 0.08))
    sv = motor_whine(0.3, curve([(0, 600), (0.3, 1300)], N(0.3)), r) * env_ad(N(0.3), 0.03, 0.25) * 0.04
    return fade(mix(w / (peak(w) + 1e-9), jost, sv)[:n], 0.005, 0.05)


@sound('stomp_impact', variants=3, cat='weapon', norm=('peak', -1.5), volume=0.85, ref=2.0, rolloff=1.0, maxd=40,
       priority=6, desc='mag-boot stomp onto a body on deck: heavy metal slam + bone crunch + wet squelch')
def stomp_impact(v, r):
    dur = 1.0
    n = N(dur)
    deck = metal_hit(r, dur, f11=r.uniform(70, 90), count=60, aspect=2.0, t60=0.3, f_ref=300, alpha=0.4, tau=0.003,
                     crack=0.0)
    th = thump(0.4, 150, 45, 0.02, 0.2)
    cr_n = N(0.14)
    crunch = crackle(0.14, 900, r, 500, 7000, decay=0.0025, amp_pow=1.5) * env_ad(cr_n, 0.002, 0.12)
    sq = wet_squelch(0.35, r, 1400, 380, 2.0, pops=20)
    y = mix(deck * 0.5, th * 1.0, at(crunch * 0.8, 0.004, n), at(sq * 0.6, 0.01, n))[:n]
    return fade(sat(y, 1.6), 0, 0.2)


@sound('gore_sever', variants=3, cat='weapon', norm=('peak', -2.0), volume=0.46, ref=2.0, rolloff=1.0, maxd=40,
       priority=6, desc='limb severed: wet fibrous tear + bone snap + fluid gush')
def gore_sever(v, r):
    dur = 1.1
    n = N(dur)
    td = r.uniform(0.25, 0.4)
    tn = N(td)
    dens = curve([(0, 0.2), (td * 0.7, 1.0), (td, 0.0)], tn)
    tear = crackle(td, 1400, r, 300, 6000, decay=0.003, amp_pow=1.2) * dens
    tear += tv_filter(noise(tn, r), 'bp', curve([(0, 600), (td, 1800)], tn), 2.0) * dens * 0.4
    snap_t = td * r.uniform(0.6, 0.85)
    snap = mix(noise_burst(0.015, 800, 12000, r, attack=0.0001, t60=0.004) * 1.0,
               thump(0.1, 260, 120, 0.006, 0.04) * 0.6,
               modal_hit(r, np.exp(r.uniform(np.log(900), np.log(3500), 6)), r.uniform(0.01, 0.04, 6),
                         r.uniform(0.3, 1, 6), 0.06, tau=0.0001) * 0.5)
    gd = 0.6
    gn = N(gd)
    gush = band_noise(gn, r, 250, 3000, -3) * (1 + 0.8 * lfnoise(gn, 18, r)) * curve([(0, 0), (0.05, 1), (gd, 0)], gn)
    gush = mix(gush * 0.25, bubbles(gd, 120, 250, 1200, r, amp=0.35, rise=0.2, damp_scale=2.0))
    y = mix(tear * 0.7, at(snap, snap_t, n), at(gush, snap_t + 0.02, n))[:n]
    return fade(sat(y, 1.4), 0.001, 0.2)


@sound('gore_splat', variants=4, cat='weapon', norm=('peak', -3.0), volume=0.7, ref=1.5, rolloff=1.1, maxd=30,
       priority=4, max_voices=4, pitch_var=1.5, vol_var=2.0,
       desc='wet tissue/fluid mass hitting metal floor: slap + body + droplet spatter + slosh')
def gore_splat(v, r):
    dur = 0.9
    n = N(dur)
    sz = r.uniform(0.7, 1.3)
    slap = lp(noise_burst(0.08, 100, 4000, r, attack=0.0008, t60=0.03 * sz), 2200, 2)
    body = thump(0.2, 160, 70, 0.01, 0.06 * sz)
    spat = grit(0.35, 800, r, 1500, 9000, amp=0.5) * env_ad(N(0.35), 0.003, 0.25)
    bub = bubbles(0.5, 70, 300, 1800, r, amp=0.4, rise=0.15, density_curve=lambda u: np.exp(-u * 4), damp_scale=1.5)
    sq = wet_squelch(0.3, r, 1600, 450, 2.5, amp=0.4, pops=15)
    y = mix(slap * 1.0, body * 0.6, spat * 0.4, bub, sq)[:n]
    return fade(sat(y, 1.3), 0, 0.15)
