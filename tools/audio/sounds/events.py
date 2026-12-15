"""Scripted / gameplay events from the level plan: player struck through armor, vent grille burst (crawler
ambush), smelting-bay chains, power relay lever, failing fluorescent starts, tram arrival / departure."""
import numpy as np

from lib.registry import sound
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, place, mix,
                     pad_to, fade, sat, modes_ir, excite, contact_pulse, decay_law, plate_modes, rms, peak, limit,
                     additive, tv_filter, stereo, rng, smoothstep, decorrelate, phase_from_freq)
from lib.synth import (thump, noise_burst, metal_hit, modal_hit, small_click, grit, crackle, stick_slip, hiss,
                       whoosh, wet_squelch, motor_whine)


def at(sig, t0, n):
    out = np.zeros(n)
    place(out, sig, t0)
    return out


def unit(x):
    return x / (peak(x) + 1e-12)


# ============================================================================ player struck
@sound('player_hit', variants=4, cat='player', bus='sfx', positional=False, norm=('lufs', -14.0), volume=0.48,
       priority=8, max_voices=2,
       desc='player struck by a talon through the armor: keratin tip screeching across a padded plate '
            '(stick-slip through plate modes), blunt thud through the padding, plate clank, buckle rattle; '
            'variations 2 and 4 add a wet puncture of the undersuit')
def player_hit(v, r):
    dur = 0.9
    n = N(dur)
    # talon scrape: decelerating stick-slip excitation filtered by a damped armor plate
    sd = r.uniform(0.09, 0.17)
    sn = N(sd)
    exc = stick_slip(sd, curve([(0, r.uniform(1100, 1500)), (sd, r.uniform(380, 520))], sn), r, jitter=0.35,
                     pulse_ms=0.15, amp_jitter=0.5)
    exc *= curve([(0, 0.4), (sd * 0.15, 1.0), (sd, 0.15)], sn)
    plate_f = plate_modes(r.uniform(380, 520), 50, r, aspect=1.3, jitter=0.03, fmax=14000)
    plate_ir = modes_ir(plate_f, decay_law(plate_f, 0.14, 1000.0, 0.5), (plate_f / plate_f[0]) ** -0.25 *
                        (0.4 + 0.6 * r.random(len(plate_f))), N(0.4))
    scrape = hp(excite(plate_ir, exc), 700, 2)
    scrape = unit(scrape)
    t_imp = r.uniform(0.012, 0.03)
    # blunt force through padding into the body
    body = thump(0.35, r.uniform(120, 150), r.uniform(55, 70), 0.035, 0.14)
    body = mix(body, lp(noise_burst(0.12, 60, 900, r, attack=0.002, t60=0.05), 700, 2) * 0.5)
    clank = metal_hit(r, 0.45, f11=r.uniform(330, 460), count=40, aspect=1.5, t60=0.16, tau=0.0004, crack=0.35)
    y = at(scrape * 0.55, 0.0, n)
    y += at(unit(body) * 0.95, t_imp, n)
    y += at(clank * 0.42, t_imp + 0.002, n)
    for _ in range(int(r.integers(3, 6))):  # buckles / small plates rattling after the blow
        place(y, small_click(r, 1800, 7000, 4, 0.02, 0.05, tau=0.00008) * r.uniform(0.06, 0.16),
              t_imp + r.uniform(0.02, 0.12))
    if v in (1, 3):  # talon punches through the undersuit: damped tissue squish (no bubbles) + fabric tear
        qn = N(0.22)
        qt = tvec(qn)
        sq = tv_filter(noise(qn, r, 'pink'), 'bp', 380 + 900 * np.exp(-qt / 0.05), 2.2)
        sq = sq * env_ad(qn, 0.003, 0.09) * (1 + 0.5 * lfnoise(qn, 45, r))
        tear = bp(stick_slip(0.12, curve([(0, 260), (0.12, 120)], N(0.12)), r, jitter=0.5, pulse_ms=0.6),
                  900, 5000, 2)
        y += at(unit(lp(sq, 2200, 2)) * 0.3, t_imp + 0.02, n)
        y += at(unit(tear) * 0.16, t_imp + 0.012, n)
    return fade(y, 0.0005, 0.15)


# ============================================================================ vent grille burst
@sound('vent_burst', variants=2, cat='event', norm=('lufs', -12.0), volume=0.6, ref=3.0, rolloff=0.9, maxd=60,
       priority=7, max_voices=2,
       desc='crawler ambush: claws scrabbling inside a sheet-metal duct, grille ripped out (oil-can buckle bang, '
            'sheared screws pinging, duct boom), grille falling and clattering on the deck with decaying bounces, '
            'screws and grit tinkling')
def vent_burst(v, r):
    dur = 2.6
    n = N(dur)
    y = np.zeros(n)
    # duct: rectangular cross-section ~0.42 x 0.30 m -> transverse modes ~410 / 570 Hz (+ higher, + low boom)
    duct_f = np.array([410, 572, 700, 820, 1150, 1240, 1640, 2050]) * r.uniform(0.96, 1.04)
    duct_ir = modes_ir(duct_f, np.full(len(duct_f), 0.09), np.array([1, .8, .5, .6, .4, .35, .25, .2]), N(0.3))
    t = 0.0
    while t < 0.34:  # scrabbling claws on the inside of the duct (muffled, boomy)
        tap = small_click(r, 1200, 5000, 5, 0.02, 0.05, tau=0.00008, crack=0.3)
        tap = lp(excite(duct_ir, tap)[:N(0.12)] * 0.5 + pad_to(tap, N(0.12)) * 0.15, 2600, 2)
        place(y, unit(tap) * r.uniform(0.12, 0.3), t)
        t += r.uniform(0.025, 0.07)
    sc = bp(stick_slip(0.2, curve([(0, 180), (0.2, 320)], N(0.2)), r, jitter=0.4, pulse_ms=0.4), 600, 4000, 2)
    place(y, unit(sc) * 0.12, 0.1)
    # the bang: buckling sheet + grille frame + duct boom
    tb = 0.36 + r.uniform(0.0, 0.04)
    buckle = metal_hit(r, 0.9, f11=r.uniform(95, 130), count=90, aspect=1.25, t60=0.5, tau=0.00025, crack=0.6,
                       crack_band=(1500, 15000))
    oil = crackle(0.05, 900, r, 600, 9000, decay=0.0009, amp_pow=1.6)  # rapid snap-through of the dented sheet
    boom = thump(0.5, r.uniform(170, 200), r.uniform(85, 100), 0.05, 0.22)
    boom = mix(boom, excite(duct_ir, contact_pulse(0.0006))[:N(0.3)] * 0.6)
    y += at(unit(buckle) * 0.8, tb, n)
    y += at(unit(oil) * 0.35, tb - 0.004, n)
    y += at(unit(boom) * 0.75, tb, n)
    for k in range(int(r.integers(2, 5))):  # sheared screws: tiny bright rings
        f = np.exp(r.uniform(np.log(3200), np.log(7200)))
        ping = modal_hit(r, np.array([f, f * 2.71, f * 4.1]), np.array([0.25, 0.12, 0.06]), np.array([1, .4, .2]),
                         0.3, tau=0.00005)
        place(y, unit(ping) * r.uniform(0.08, 0.16), tb + r.uniform(0.002, 0.03))
    # the grille falls ~1.3 m (0.5 s) and bounces: restitution ~0.45, impacts get weaker and closer together
    g_f11 = r.uniform(150, 200)
    t_hit = tb + r.uniform(0.45, 0.55)
    gap = r.uniform(0.2, 0.26)
    amp = 1.0
    for k in range(7):
        if t_hit > dur - 0.35 or amp < 0.04:
            break
        hit = metal_hit(r, 0.7, f11=g_f11 * r.uniform(0.97, 1.03), count=70, aspect=1.3, t60=0.35, tau=0.0003,
                        crack=0.4)
        place(y, unit(hit) * 0.55 * amp, t_hit)
        if k == 0:
            place(y, unit(thump(0.2, 160, 90, 0.02, 0.08)) * 0.35, t_hit)
        t_hit += gap
        gap *= r.uniform(0.4, 0.5)
        amp *= r.uniform(0.45, 0.6)
    # settling chatter: rapid micro-impacts as the grille rocks flat
    tc = t_hit
    for k in range(int(r.integers(6, 11))):
        if tc > dur - 0.25:
            break
        place(y, unit(metal_hit(r, 0.3, f11=g_f11 * 1.4, count=40, t60=0.12, tau=0.0002, crack=0.2)) * 0.08 *
              (1 - k / 11), tc)
        tc += r.uniform(0.012, 0.035)
    for _ in range(int(r.integers(4, 8))):  # screws / grit landing
        place(y, small_click(r, 2500, 9000, 4, 0.05, 0.08, tau=0.00005) * r.uniform(0.04, 0.1),
              tb + r.uniform(0.5, 1.6))
    y += at(grit(1.0, 260, r, 2000, 10000, amp=0.05) * env_ad(N(1.0), 0.05, 0.6), tb + 0.45, n)
    return fade(y, 0.002, 0.25)


# ============================================================================ chains
def ring_modes(f2, r):
    """Bending modes of a steel link (thin ring): f_n ~ n(n^2-1)/sqrt(n^2+1); in-plane + out-of-plane pairs."""
    k = np.array([n * (n * n - 1) / np.sqrt(n * n + 1) for n in (2, 3, 4, 5)])
    base = f2 * k / k[0]
    fs = np.concatenate([base, base * r.uniform(0.9, 0.95, len(base))])
    amps = np.concatenate([np.array([1, .7, .45, .25]), np.array([.6, .4, .25, .15])])
    return fs, amps


@sound('chain_rattle', variants=4, cat='amb', bus='ambience', norm=('lufs', -16.0), volume=0.75, ref=6.0,
       rolloff=0.7, maxd=120, priority=2, max_voices=3, preload=False,
       desc='heavy hoist chains swaying: link-on-link clinks (ring bending modes 1 : 2.8 : 5.4) clustered at the '
            'swing turning points, occasional link slide scrape and a dull clank against a girder')
def chain_rattle(v, r):
    dur = r.uniform(2.0, 3.2)
    n = N(dur)
    y = np.zeros(n)
    links = [ring_modes(r.uniform(1350, 2300), r) for _ in range(6)]
    period = r.uniform(0.9, 1.4)  # swing period
    t = r.uniform(0.0, 0.1)
    while t < dur - 0.4:
        ph = (t % period) / period
        turning = np.exp(-((min(ph, 1 - ph)) / 0.1) ** 2) + 0.08  # dense clusters near the turning points
        lk = links[int(r.integers(0, len(links)))]
        t60 = r.uniform(0.06, 0.22)  # links rest against each other: contact-damped
        clink = modal_hit(r, lk[0] * r.uniform(0.98, 1.02), decay_law(lk[0], t60, 2000.0, 0.4), lk[1], 0.5,
                          tau=r.uniform(0.00006, 0.00012), crack=0.25, crack_band=(3000, 15000))
        place(y, unit(clink) * r.uniform(0.25, 1.0) * min(1.0, turning), t)
        t += r.uniform(0.01, 0.045) / min(1.1, turning + 0.03)
    if r.random() < 0.8:  # a link sliding over another
        sd = r.uniform(0.15, 0.3)
        sl = stick_slip(sd, curve([(0, 90), (sd, 160)], N(sd)), r, jitter=0.4, pulse_ms=0.3)
        lk = links[0]
        sl = excite(modes_ir(lk[0], decay_law(lk[0], 0.15, 2000.0, 0.4), lk[1], N(0.3)), sl)
        place(y, unit(sl) * 0.22, r.uniform(0.2, dur - 0.6))
    if r.random() < 0.7:  # chain swings into a girder: dull heavy clank
        g = metal_hit(r, 0.8, f11=r.uniform(120, 160), count=50, aspect=2.4, t60=0.5, tau=0.0007, crack=0.15)
        place(y, unit(g) * 0.4, r.uniform(0.3, dur - 0.8))
    return fade(hp(y, 150, 2), 0.001, 0.3)


# ============================================================================ power relay lever
@sound('relay_lever', cat='event', norm=('lufs', -14.0), volume=0.32, ref=2.0, rolloff=1.0, maxd=40, priority=7,
       desc='heavy power relay lever pulled by hand: pawl ratchet over the quadrant, coil spring loading, over-'
            'centre snap with a heavy clunk and spring twang, contactor clack with an arc snap, 100 Hz transformer '
            'hum kicking in (follow with amb_power_surge)')
def relay_lever(v, r):
    dur = 2.4
    n = N(dur)
    y = np.zeros(n)
    t = 0.05
    gap = 0.075
    while t < 0.62:  # ratchet pawl clicks, speeding up as the pull commits
        c = modal_hit(r, np.exp(r.uniform(np.log(1400), np.log(6000), 6)), r.uniform(0.02, 0.06, 6),
                      r.uniform(0.3, 1, 6), 0.1, tau=0.0001, crack=0.3)
        place(y, unit(c) * r.uniform(0.15, 0.25), t)
        t += gap * r.uniform(0.9, 1.1)
        gap *= 0.93
    # coil spring loading: slow stick-slip through spring coil modes (creak with a metallic ring)
    sp_f = np.array([212, 431, 655, 884, 1121]) * r.uniform(0.95, 1.05)
    sp_ir = modes_ir(sp_f, np.array([0.7, 0.5, 0.4, 0.3, 0.25]), np.array([1, .6, .45, .3, .2]), N(0.9))
    cr = stick_slip(0.55, curve([(0, 40), (0.55, 110)], N(0.55)), r, jitter=0.3, pulse_ms=0.5)
    place(y, unit(excite(sp_ir, cr)[:N(0.9)]) * 0.12, 0.08)
    ts = 0.66
    clunk = metal_hit(r, 0.9, f11=r.uniform(150, 175), count=60, aspect=1.8, t60=0.4, tau=0.0006, crack=0.3)
    place(y, unit(clunk) * 0.9, ts)
    place(y, unit(thump(0.3, 140, 70, 0.03, 0.12)) * 0.6, ts)
    twang_t = tvec(N(0.9))
    twang = sum(a * np.sin(TAU * f * (1 - 0.015 * twang_t) * twang_t) * np.exp(-twang_t * 6.9 / T)
                for f, a, T in zip(sp_f, [1, .55, .4, .25, .15], [0.8, 0.55, 0.4, 0.3, 0.2]))
    place(y, unit(twang) * 0.22, ts + 0.004)
    tc = ts + r.uniform(0.07, 0.1)  # main contactor pulls in
    clack = mix(small_click(r, 900, 5000, 8, 0.05, 0.12, tau=0.0002, crack=0.5),
                thump(0.12, 260, 160, 0.01, 0.04) * 0.6)
    place(y, unit(clack) * 0.7, tc)
    arc = crackle(0.035, 2500, r, 1500, 14000, decay=0.0006) * env_ad(N(0.035), 0.0005, 0.03)
    place(y, unit(arc) * 0.45, tc + 0.002)
    hn = N(dur - tc)
    ht = tvec(hn)
    hum = additive(np.full(hn, 100.0), [(1, 1.0), (2, 0.45), (3, 0.5), (4, 0.2), (5, 0.25), (7, 0.1)], hn)
    hum *= (1 - np.exp(-ht / 0.02)) * (0.35 + 0.65 * np.exp(-ht / 0.35))
    place(y, hum / (peak(hum) + 1e-9) * 0.16, tc)
    return fade(y, 0.001, 0.3)


# ============================================================================ fluorescent start
# magnetic-ballast buzz: 100 Hz (2x mains) series with a raspy 1/k^0.9 tail up to ~3 kHz (deterministic jitter)
BALLAST = [(k, (1.0 if k == 2 else 0.55 if k == 1 else 0.8 / k ** 0.9) * (0.7 + 0.3 * np.cos(k * 2.3)))
           for k in range(1, 31)]
@sound('fluoro_flicker', variants=3, cat='amb', bus='ambience', norm=('lufs', -20.0), volume=0.63, ref=1.5,
       rolloff=1.2, maxd=20, priority=2, max_voices=3,
       desc='failing fluorescent tube trying to strike: starter ticks, ballast buzz bursts with a plasma pop on '
            'each strike (sync with the light flicker); variations 1-2 die out, 3 catches and keeps buzzing')
def fluoro_flicker(v, r):
    stays = v == 2
    dur = 2.2 if stays else r.uniform(1.2, 1.7)
    n = N(dur)
    y = np.zeros(n)
    t = 0.0
    tries = int(r.integers(3, 6))
    for k in range(tries):
        place(y, small_click(r, 1500, 7000, 4, 0.012, 0.03, tau=0.00005) * 0.35, t)  # starter contact
        on = r.uniform(0.05, 0.22)
        t_on = t + r.uniform(0.04, 0.12)
        if stays and k == tries - 1:
            on = dur - t_on - 0.02
        bn = N(on)
        bt = tvec(bn)
        buzz = additive(np.full(bn, 100.0), BALLAST, bn)
        sizz = band_noise(bn, r, 1500, 12000, -3.0) * (0.5 + 0.5 * np.abs(np.sin(TAU * 50 * bt))) * 0.15
        env = np.minimum(1.0, bt / 0.004) * np.minimum(1.0, (on - bt) / 0.006)
        env *= 1 + 0.25 * lfnoise(bn, 30, r)
        place(y, (buzz / (peak(buzz) + 1e-9) * 0.5 + sizz) * env, t_on)
        place(y, noise_burst(0.01, 300, 9000, r, t60=0.004) * 0.3, t_on)  # strike pop
        t = t_on + on + r.uniform(0.06, 0.25)
        if t > dur - 0.15:
            break
    return fade(y, 0.0, 0.03)


# ============================================================================ tram
def rail_clacks(r, n, pos, v, car_axles, joint=18.0, level=1.0):
    """Wheel-over-rail-joint impacts: an impact whenever an axle passes a joint (pos: travelled distance, m)."""
    y = np.zeros(n)
    fr = np.array([520, 760, 1130, 1650, 2400, 3300])
    for off in car_axles:
        p = pos - off
        k = np.floor(p / joint)
        idx = np.nonzero(np.diff(k) > 0)[0]
        for i in idx:
            sp = v[i]
            if sp < 0.4:
                continue
            a = level * min(1.0, sp / 12.0) ** 1.2
            hit = modal_hit(r, fr * r.uniform(0.95, 1.05), np.array([0.09, 0.07, 0.05, 0.04, 0.03, 0.02]),
                            np.array([1, .8, .6, .45, .3, .2]), 0.2, tau=0.0004, crack=0.2)
            th = thump(0.15, 110, 60, 0.02, 0.07)
            place(y, mix(unit(hit) * 0.5, unit(th) * 0.8) * a * r.uniform(0.8, 1.1), i / SR)
    return y


def traction(r, n, v, accel_sign):
    """Inverter-fed traction motors: tone proportional to speed + stepped PWM switching tones (the 'singing')."""
    t = tvec(n)
    fm = 85.0 * v + 1e-3  # motor electrical frequency ~ speed
    motor = motor_whine(n / SR, fm, r, harmonics=((1, 1.0), (2, 0.35), (3, 0.5), (5, 0.2), (6, 0.15)), rough=0.05)
    # PWM carrier: steps through fixed segments as speed rises (asynchronous -> synchronous modes)
    seg = np.where(v < 3, 700.0, np.where(v < 7, 1050.0, np.where(v < 11, 1400.0, 0.0)))
    car = np.where(seg > 0, seg + 6.0 * fm / 85.0, 9.0 * fm)
    pwm = np.sin(TAU * phase_from_freq(car)) + 0.4 * np.sin(TAU * phase_from_freq(car * 2 + fm))
    effort = np.clip(np.abs(accel_sign), 0, 1)
    lvl = smoothstep(0.05, 1.0, v) * (0.35 + 0.65 * effort)
    return (motor * 0.5 + pwm * 0.25) * lvl


@sound('tram_arrive', cat='event', norm=('lufs', -14.0), volume=0.74, ref=8.0, rolloff=0.5, maxd=250, priority=8,
       max_voices=1, preload=False,
       desc='tram pulling into the platform (exterior; attach to the tram): rumble and rail-joint clacks of two '
            'bogied cars, traction whine falling with speed under regenerative braking, flange squeal on the '
            'curve, friction-brake grind to a stop, coupler clunk, air release, door chime and doors opening')
def tram_arrive(v, r):
    dur = 15.0
    n = N(dur)
    t = tvec(n)
    vel = 14.0 * (1 - smoothstep(5.0, 12.2, t))  # m/s: cruise, then braking to a stop at ~12.2 s
    pos = np.cumsum(vel) / SR
    near = 0.3 + 0.7 * smoothstep(0.0, 7.0, t)  # baked approach (in case the game keeps the emitter still)
    axles = [0, 2.5, 12, 14.5, 18.5, 21, 30.5, 33]
    y = rail_clacks(r, n, pos, vel, axles) * 0.6
    rum = lp(noise(n, r, 'brown'), 260, 2)
    rum = rum / (rms(rum) + 1e-9) * (vel / 14.0) ** 1.3 * 0.5
    body = additive(np.full(n, 47.0), [(1, 1), (2, .5), (3, .3)], n) * 0.06 * (vel / 14.0)
    y += rum + body
    y += traction(r, n, vel, np.where((t > 5) & (t < 12.2), 1.0, 0.25)) * 0.35
    fl = (smoothstep(2.0, 3.0, t) * (1 - smoothstep(6.5, 7.5, t)))  # flange squeal on the station curve
    fsq = 2900 * (1 + 0.01 * lfnoise(n, 3, r))
    sq = (np.sin(TAU * phase_from_freq(fsq)) + 0.3 * np.sin(TAU * phase_from_freq(fsq * 2.02))) * fl
    sq *= np.clip(0.6 + 0.6 * lfnoise(n, 1.5, r), 0, 1)
    y += sq * 0.07
    br = smoothstep(9.8, 10.6, t) * (1 - smoothstep(12.0, 12.25, t))  # friction brakes: squeal + low groan
    fb = 1720 * (1 + 0.004 * lfnoise(n, 6, r))
    squeal = (np.sin(TAU * phase_from_freq(fb)) + 0.25 * np.sin(TAU * phase_from_freq(fb * 2.0))) * \
        np.clip(0.55 + 0.5 * lfnoise(n, 2.5, r), 0, 1) * (0.4 + 0.6 * smoothstep(10.5, 12.0, t))
    groan = tv_filter(stick_slip(dur, 60 + 80 * vel / 14.0, r, jitter=0.3, pulse_ms=1.2), 'bp', 420, 2.0)
    y += (squeal * 0.035 + groan / (rms(groan) + 1e-9) * 0.05) * br
    y *= near
    y += at(unit(metal_hit(r, 1.2, f11=95, count=80, aspect=3.0, t60=0.6, tau=0.0008, crack=0.2)) * 0.5, 12.25, n)
    y += at(unit(thump(0.6, 90, 45, 0.05, 0.3)) * 0.45, 12.25, n)
    air = hiss(1.6, 900, 9000, r, env=curve([(0, 0), (0.03, 1), (0.5, 0.7), (1.6, 0)], N(1.6)), slope=-1.0)
    y += at(air * 0.07, 12.7, n)
    bn = N(1.1)
    bt = tvec(bn)
    chime = (np.sin(TAU * 784 * bt) * env_ad(bn, 0.004, 0.55) +
             at(np.sin(TAU * 622 * tvec(N(0.7))) * env_ad(N(0.7), 0.004, 0.6), 0.32, bn))
    y += at(chime * 0.05, 13.4, n)
    dn = N(1.2)
    door = tv_filter(noise(dn, r, 'pink'), 'bp', curve([(0, 600), (1.2, 1500)], dn), 1.2) * \
        curve([(0, 0), (0.1, 1), (0.9, 0.8), (1.2, 0)], dn)
    y += at(door * 0.1, 13.6, n)
    y += at(unit(metal_hit(r, 0.5, f11=210, count=40, t60=0.25, tau=0.0005, crack=0.2)) * 0.18, 14.75, n)
    return fade(hp(y, 30, 2), 0.5, 0.2)


@sound('tram_depart', cat='event', stereo=True, positional=False, norm=('lufs', -16.0), volume=0.6, priority=8,
       max_voices=1, preload=False,
       desc='ending: tram departure heard from inside the car: door chime, doors slide shut and seal, brake '
            'release, inverter motors singing up through their PWM steps, rail-joint clacks accelerating under '
            'the floor, interior rumble and body creaks (crossfade into mus_ending)')
def tram_depart(v, r):
    dur = 15.0
    n = N(dur)
    t = tvec(n)
    vel = 17.0 * smoothstep(2.6, 14.5, t) ** 1.3
    pos = np.cumsum(vel) / SR
    chans = []
    for ch in range(2):
        rr = rng('tram_depart', ch)
        axles = [0, 2.5, 12, 14.5] if ch == 0 else [0.3, 2.8, 12.3, 14.8]  # front / rear bogie emphasis per ear
        y = rail_clacks(rr, n, pos, vel, axles, level=0.9) * 0.45
        y = lp(y, 2500, 2)  # through the floor
        rum = lp(noise(n, rr, 'brown'), 180, 2)
        y += rum / (rms(rum) + 1e-9) * (0.08 + 0.42 * (vel / 17.0) ** 1.2)
        y += lp(traction(rr, n, vel, np.where(t > 2.6, 1.0, 0.0)), 4500, 2) * 0.22
        creak_t = 4.0
        while creak_t < dur - 1:
            cd = rr.uniform(0.15, 0.35)
            cr = stick_slip(cd, curve([(0, 60), (cd, 140)], N(cd)), rr, jitter=0.4, pulse_ms=0.8)
            place(y, unit(bp(cr, 400, 2500, 2)) * 0.04, creak_t)
            creak_t += rr.uniform(1.5, 3.5)
        chans.append(y)
    y = np.stack(chans, axis=1)
    bn = N(1.1)
    bt = tvec(bn)
    chime = (np.sin(TAU * 622 * bt) * env_ad(bn, 0.004, 0.55) +
             at(np.sin(TAU * 784 * tvec(N(0.7))) * env_ad(N(0.7), 0.004, 0.6), 0.32, bn)) * 0.06
    dn = N(1.0)
    door = tv_filter(noise(dn, r, 'pink'), 'bp', curve([(0, 1400), (1.0, 700)], dn), 1.2) * \
        curve([(0, 0), (0.1, 1), (0.85, 0.8), (1.0, 0)], dn) * 0.12
    seal = unit(mix(metal_hit(r, 0.6, f11=180, count=50, t60=0.3, tau=0.0006, crack=0.2),
                    thump(0.3, 120, 70, 0.02, 0.1) * 0.7)) * 0.3
    air = hiss(1.0, 900, 9000, r, env=curve([(0, 0), (0.02, 1), (0.4, 0.6), (1.0, 0)], N(1.0)), slope=-1.0) * 0.1
    mono = at(chime, 0.1, n) + at(door, 0.75, n) + at(seal, 1.72, n) + at(air, 2.4, n)
    y = y + stereo(mono * 0.9, mono * 0.8)
    return fade(y, 0.05, 1.5)
