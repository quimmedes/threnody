"""Heavy bulkhead doors, lock panel, airlock cycle, pickups and UI."""
import numpy as np

from lib.registry import sound
from lib.dsp import (SR, TAU, N, tvec, curve, env_ad, lfnoise, band_noise, noise, lp, hp, bp, eq, peaks, place,
                     mix, pad_to, fade, sat, decay_law, plate_modes, beam_modes, tube_modes, rms, peak, limit,
                     additive, tv_filter, stereo, rng, smoothstep, osc_saw_blep)
from lib.synth import (thump, noise_burst, metal_hit, modal_hit, small_click, grit, hiss, hydraulic, motor_whine,
                       stick_slip)
from lib.dsp import resonator_bank
from sounds.irs import get_ir
from scipy import signal as sps


def at(sig, t0, n):
    out = np.zeros(n)
    place(out, sig, t0)
    return out


def bolt_clank(r, size=1.0):
    c = metal_hit(r, 0.9, f11=r.uniform(140, 220) / size, count=40, aspect=1.6, t60=0.45, tau=0.0007 * size,
                  crack=0.25)
    return mix(c, thump(0.2, 220 / size, 110 / size, 0.008, 0.06) * 0.5)


def rollers(r, dur, spd):
    """Heavy leaf sliding on rails: rolling rumble + roller ticks ~ speed."""
    n = N(dur)
    rum = lp(noise(n, r, 'brown'), 350, 2)
    rum = rum / (rms(rum) + 1e-9) * spd
    ph = np.cumsum(spd * 22.0) / SR
    idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    ticks = np.zeros(n)
    for i in idx:
        place(ticks, small_click(r, 600, 3000, 4, 0.03, 0.06, tau=0.0004, crack=0.1) * r.uniform(0.2, 0.5), i / SR)
    scr = band_noise(n, r, 800, 4000, -2) * spd * (1 + 0.5 * lfnoise(n, 12, r)) * 0.15
    return rum * 0.6 + ticks * 0.3 + scr


@sound('door_open', cat='door', norm=('lufs', -14.0), volume=0.32, ref=3.0, rolloff=0.9, maxd=60, priority=6,
       desc='heavy bulkhead opening: lock bolts retract, seal breaks with pressure hiss, hydraulic drive, '
            'leaves roll apart, end-stop clunk')
def door_open(v, r):
    dur = 3.4
    n = N(dur)
    y = np.zeros(n)
    for k, t0 in enumerate([0.0, 0.12, 0.2]):
        place(y, bolt_clank(r, 1.0 + 0.1 * k) * (0.8 - 0.15 * k), t0)
    seal = hiss(1.0, 1200, 10000, r, env_ad(N(1.0), 0.01, 0.8)) * 0.35
    place(y, seal, 0.32)
    m0, m1 = 0.45, 2.55
    spd = curve([(0, 0), (m0, 0), (m0 + 0.35, 1), (m1 - 0.4, 0.95), (m1, 0), (dur, 0)], n)
    y += hydraulic(dur, spd, r, pump_f=r.uniform(240, 280)) * 0.35
    y += rollers(r, dur, spd) * 0.5
    end = mix(metal_hit(r, 1.0, f11=80, count=50, t60=0.5, tau=0.002, crack=0.1), thump(0.4, 120, 50, 0.02, 0.2))
    place(y, end * 0.8, m1)
    place(y, hiss(0.5, 2000, 9000, r, env_ad(N(0.5), 0.005, 0.4)) * 0.12, m1 + 0.05)
    ir = get_ir('corridor')[:, 0]
    y = y + sps.fftconvolve(y, ir)[:n] * 0.15
    return fade(y, 0.0, 0.3)


@sound('door_close', cat='door', norm=('lufs', -14.0), volume=0.32, ref=3.0, rolloff=0.9, maxd=60, priority=6,
       desc='heavy bulkhead closing: hydraulic drive, leaves roll together, heavy slam, seal hiss, bolts lock')
def door_close(v, r):
    dur = 3.4
    n = N(dur)
    y = np.zeros(n)
    m0, m1 = 0.1, 2.0
    spd = curve([(0, 0), (m0, 0), (m0 + 0.3, 1), (m1 - 0.25, 1), (m1, 0.2), (m1 + 0.01, 0), (dur, 0)], n)
    y += hydraulic(dur, spd, r, pump_f=r.uniform(230, 270)) * 0.35
    y += rollers(r, dur, spd) * 0.5
    slam = mix(metal_hit(r, 1.4, f11=60, count=60, t60=0.7, tau=0.0025, crack=0.2), thump(0.6, 140, 42, 0.02, 0.3))
    place(y, slam * 1.2, m1)
    place(y, hiss(0.6, 1500, 9000, r, env_ad(N(0.6), 0.004, 0.45)) * 0.18, m1 + 0.04)
    for k, t0 in enumerate([m1 + 0.45, m1 + 0.55, m1 + 0.7]):
        place(y, bolt_clank(r, 1.0 + 0.1 * k) * (0.7 - 0.1 * k), t0)
    ir = get_ir('corridor')[:, 0]
    y = y + sps.fftconvolve(y, ir)[:n] * 0.15
    return fade(y, 0.0, 0.3)


@sound('door_locked', cat='door', norm=('peak', -3.0), volume=0.28, ref=1.5, rolloff=1.1, maxd=20, priority=5,
       desc='lock panel denial: two harsh buzzes through a small panel speaker + relay tick')
def door_locked(v, r):
    dur = 0.75
    n = N(dur)
    y = np.zeros(n)
    for t0 in (0.0, 0.26):
        bd = 0.18
        bn = N(bd)
        t = tvec(bn)
        b = np.sign(np.sin(TAU * 155 * t)) * 0.6 + osc_saw_blep(np.full(bn, 310.0)) * 0.4
        b = bp(b, 350, 3500, 2)
        b = peaks(b, [(900, 2, 6), (2100, 3, 4)])
        b = sat(b * 2, 2) * curve([(0, 0), (0.004, 1), (bd - 0.01, 1), (bd, 0)], bn)
        place(y, b, t0)
    place(y, small_click(r, 1500, 5000, 4, 0.02, 0.05) * 0.4, 0.0)
    return fade(y, 0, 0.05)


@sound('door_unlock', cat='door', norm=('peak', -3.0), volume=0.4, ref=1.5, rolloff=1.1, maxd=20, priority=5,
       desc='lock panel accept: rising two-tone chirp + relay clack + bolt release thunk')
def door_unlock(v, r):
    n = N(0.8)
    y = np.zeros(n)
    for k, (f, t0) in enumerate([(880, 0.0), (1320, 0.09)]):
        bn = N(0.08)
        t = tvec(bn)
        b = (np.sin(TAU * f * t) + 0.25 * np.sin(TAU * 3 * f * t)) * curve([(0, 0), (0.004, 1), (0.07, 1), (0.08, 0)],
                                                                           bn)
        place(y, b * 0.3, t0)
    place(y, bolt_clank(r, 0.8) * 0.6, 0.25)
    return fade(y, 0, 0.1)


@sound('airlock_depress', cat='door', stereo=True, norm=('lufs', -13.0), volume=0.45, positional=False, priority=7,
       desc='airlock evacuation: warning chirps, pumps spin up, roaring outflow that thins and muffles as the '
            'pressure drops, valves seal')
def airlock_depress(v, r):
    dur = 6.0
    n = N(dur)
    t = tvec(n)
    chans = []
    for ch in range(2):
        rr = rng('depress', ch)
        p = curve([(0, 1.0), (0.8, 1.0), (5.0, 0.03), (dur, 0.02)], n)
        flow = curve([(0, 0), (0.8, 0), (1.4, 1.0), (3.5, 0.6), (5.2, 0.05), (dur, 0)], n)
        x = noise(n, rr)
        roar = tv_filter(x, 'lp', 300 + 7000 * p, 0.7) * flow
        roar = roar / (rms(roar) + 1e-9)
        pump = additive(np.full(n, 58.0) * (0.6 + 0.4 * smoothstep(0.6, 1.6, t)), [(1, 1), (2, 0.6), (3, 0.4),
                                                                                    (4, 0.2)], n)
        pump *= curve([(0, 0), (0.6, 0), (1.2, 1), (5.0, 1), (5.6, 0), (dur, 0)], n) * (0.3 + 0.7 * p) * 0.25
        y = roar * 0.6 + pump
        chirp = np.zeros(n)
        for k in range(3):
            bn = N(0.12)
            tt = tvec(bn)
            b = np.sign(np.sin(TAU * 1250 * tt)) * curve([(0, 0), (0.005, 1), (0.11, 1), (0.12, 0)], bn) * 0.2
            place(chirp, bp(b, 500, 6000, 1), k * 0.25)
        y += chirp
        y += at(bolt_clank(rr, 1.2) * 0.4 * 1.0, 5.4, n)
        chans.append(y)
    return fade(np.stack(chans, axis=1), 0.0, 0.3)


@sound('airlock_repress', cat='door', stereo=True, norm=('lufs', -13.0), volume=0.45, positional=False, priority=7,
       desc='airlock repressurization: inlet valves crack (heard through the suit/deck in near-vacuum), inrush '
            'roar that grows and brightens as density returns, then eases to a settling hiss as pressures '
            'equalize; valve seal thunk, green-light chime')
def airlock_repress(v, r):
    dur = 5.5
    n = N(dur)
    t = tvec(n)
    # chamber pressure (fraction of 1 atm): fast at first (choked inflow), then asymptotic
    pr = np.clip(1.0 - np.exp(-np.maximum(t - 0.25, 0.0) / 1.25), 0.0, 1.0) * 0.98 + 0.02
    # inflow velocity: sonic (choked) until the pressure ratio passes ~0.53, then falls as pressures equalize
    vel = np.where(pr < 0.53, 1.0, np.sqrt(np.clip((1.0 - pr) / 0.47, 0.0, 1.0)))
    vel *= smoothstep(0.2, 0.32, t)
    chans = []
    for ch in range(2):
        rr = rng('repress2', ch)
        lag = 0.03 * ch  # second inlet opens a hair later
        x = noise(n, rr)
        gust = 1.0 + 0.22 * lfnoise(n, 5.0, rr)
        fc = 350.0 + 8500.0 * pr ** 1.3
        air = tv_filter(tv_filter(x, 'lp', fc, 0.6), 'lp', fc, 0.6)
        air = tv_filter(air, 'hp', 60.0 + 120.0 * pr, 0.6)
        # airborne level ~ density (pressure) x velocity^2 (sound power of jet noise scales steeply with speed)
        a_env = np.roll(pr ** 1.1 * vel ** 2 * gust, int(lag * SR))
        air = air / (rms(air) + 1e-9) * a_env
        # structure-borne valve rumble through boots/suit: present from the first instant, barely depends on air
        rum = lp(noise(n, rr), 220.0, 4)
        rum = rum / (rms(rum) + 1e-9) * (0.25 + 0.15 * vel) * smoothstep(0.22, 0.3, t) * (1 - smoothstep(4.3, 4.6, t))
        hum = additive(np.full(n, 97.0 + 3.0 * ch), [(1, 1.0), (2, 0.5), (3, 0.35), (5, 0.15)], n)
        hum *= 0.08 * vel
        y = air * 0.9 + rum * 0.35 + hum
        y += at(lp(bolt_clank(rr, 1.0), 900.0, 2) * 0.55, 0.18, n)  # valve crack, muffled (no air yet)
        y += at(bolt_clank(rr, 1.3) * 0.5, 4.45, n)  # seal thunk, fully airborne now
        bn = N(0.55)
        tt = tvec(bn)
        chime = (np.sin(TAU * 660 * tt) * env_ad(bn, 0.005, 0.45) + np.sin(TAU * 990 * tt) *
                 at(env_ad(N(0.4), 0.005, 0.4), 0.12, bn)) * 0.15
        y += at(chime, 4.75, n)
        chans.append(y)
    return fade(np.stack(chans, axis=1), 0.0, 0.2)


# ---------------------------------------------------------------------------- pickups / UI
def fm_bell(f, dur, ratio=1.4, index=2.5, decay=1.0, r=None):
    n = N(dur)
    t = tvec(n)
    ie = index * np.exp(-t / (decay * 0.4))
    y = np.sin(TAU * f * t + ie * np.sin(TAU * f * ratio * t))
    return y * env_ad(n, 0.002, decay)


@sound('pickup_ammo', cat='ui', bus='ui', norm=('peak', -4.0), volume=0.56, positional=False, priority=6,
       desc='rivet coil pickup: metal clack + rivets jingling + soft confirm tick')
def pickup_ammo(v, r):
    n = N(0.6)
    c = metal_hit(r, 0.5, f11=r.uniform(300, 400), count=30, t60=0.2, tau=0.0004, crack=0.2)
    y = c * 0.6
    for _ in range(10):
        place(y, small_click(r, 3000, 10000, 4, 0.04, 0.06) * r.uniform(0.1, 0.35), r.uniform(0.02, 0.25))
    bn = N(0.06)
    place(y, np.sin(TAU * 1760 * tvec(bn)) * env_ad(bn, 0.002, 0.05) * 0.15, 0.08)
    return fade(pad_to(y, n), 0, 0.05)


@sound('pickup_health', cat='ui', bus='ui', norm=('peak', -4.0), volume=0.23, positional=False, priority=6,
       desc='Vitae spine refill: rising shimmering cyan FM arpeggio + soft charge sweep')
def pickup_health(v, r):
    dur = 1.4
    n = N(dur)
    y = np.zeros(n)
    notes = [523.25, 659.25, 783.99, 1046.5, 1318.5]
    for k, f in enumerate(notes):
        place(y, fm_bell(f, 1.0, ratio=2.0, index=1.2, decay=0.8) * (0.5 + 0.1 * k), k * 0.07)
    sw = np.sin(TAU * np.cumsum(curve([(0, 300), (0.6, 2400)], N(0.6), 'exp')) / SR) * \
        curve([(0, 0), (0.1, 0.15), (0.6, 0)], N(0.6))
    y = mix(y * 0.4, sw)[:n]
    return fade(y, 0, 0.2)


@sound('ui_interact', cat='ui', bus='ui', norm=('peak', -6.0), volume=0.25, positional=False, priority=5,
       desc='interact confirm: short amber-panel chirp + mechanical switch tick')
def ui_interact(v, r):
    n = N(0.25)
    bn = N(0.09)
    t = tvec(bn)
    f = curve([(0, 1100), (0.09, 1650)], bn)
    b = np.sin(TAU * np.cumsum(f) / SR) * curve([(0, 0), (0.003, 1), (0.08, 0.7), (0.09, 0)], bn) * 0.4
    y = mix(small_click(r, 1500, 6000, 5, 0.015, 0.05) * 0.5, at(b, 0.01, n))
    return fade(pad_to(y, n), 0, 0.03)


@sound('ui_move', cat='ui', bus='ui', norm=('peak', -9.0), volume=0.7, positional=False, priority=3, max_voices=2,
       desc='menu cursor move: soft dry tick')
def ui_move(v, r):
    bn = N(0.035)
    t = tvec(bn)
    b = np.sin(TAU * 2400 * t) * env_ad(bn, 0.0005, 0.025) * 0.3
    return mix(b, small_click(r, 2000, 6000, 3, 0.008, 0.03) * 0.3)


@sound('ui_select', cat='ui', bus='ui', norm=('peak', -6.0), volume=0.36, positional=False, priority=4,
       desc='menu select: two-tone low confirm with relay click')
def ui_select(v, r):
    n = N(0.4)
    y = np.zeros(n)
    for f, t0 in [(440, 0.0), (660, 0.07)]:
        bn = N(0.22)
        tt = tvec(bn)
        b = (np.sin(TAU * f * tt) + 0.3 * np.sin(TAU * 2 * f * tt)) * env_ad(bn, 0.002, 0.2) * 0.35
        place(y, b, t0)
    place(y, small_click(r, 1200, 4000, 4, 0.02, 0.04) * 0.4, 0.0)
    return fade(y, 0, 0.05)


@sound('ui_back', cat='ui', bus='ui', norm=('peak', -7.0), volume=0.38, positional=False, priority=4,
       desc='menu back: descending two-tone')
def ui_back(v, r):
    n = N(0.35)
    y = np.zeros(n)
    for f, t0 in [(660, 0.0), (440, 0.07)]:
        bn = N(0.2)
        tt = tvec(bn)
        place(y, np.sin(TAU * f * tt) * env_ad(bn, 0.002, 0.18) * 0.35, t0)
    return fade(y, 0, 0.05)


@sound('ui_objective', cat='ui', bus='ui', norm=('peak', -4.0), volume=0.32, positional=False, priority=7,
       desc='objective updated: ominous three-note metallic chime (minor + tritone), long decay')
def ui_objective(v, r):
    dur = 3.0
    n = N(dur)
    y = np.zeros(n)
    for f, t0, a in [(293.66, 0.0, 1.0), (349.23, 0.18, 0.8), (415.3, 0.36, 0.9)]:
        b = fm_bell(f, 2.6, ratio=1.41, index=2.2, decay=2.2)
        b2 = fm_bell(f * 2.01, 1.5, ratio=3.5, index=1.0, decay=1.0) * 0.3
        place(y, (b + pad_to(b2, len(b))) * a, t0)
    ir = get_ir('room')[:, 0]
    y = y + sps.fftconvolve(y, ir)[:n] * 0.3
    return fade(y, 0, 0.5)


@sound('tinnitus_loop', cat='player', bus='voice', loop=True, norm=('lufsi', -26.0), ceiling=-10.0, volume=0.5,
       positional=False, preload=True, priority=5,
       desc='low-health ear ringing: ~6.2 kHz near-pure tone with slow beating + faint noise (4 s periodic)')
def tinnitus_loop(v, r):
    L = 4.0
    n = N(L)
    t = tvec(n)
    y = np.sin(TAU * 6200 * t) + 0.35 * np.sin(TAU * 6201.5 * t) + 0.12 * np.sin(TAU * 3100.25 * t)
    from lib.dsp import shaped_noise
    hs = shaped_noise(n, r, lambda f: np.exp(-0.5 * (np.log2(np.maximum(f, 1) / 6000) / 0.3) ** 2)) * 0.1
    return y + hs
