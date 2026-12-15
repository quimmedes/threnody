"""Smelting Bay exhaust fan under mains power (sounds/fan.py has the same rotor windmilling unpowered).

The 4 m, 7-blade steel rotor is driven through a 20.125 : 1 gearbox by a VFD-fed 4-pole induction motor
(24.0 Hz shaft and ~50 Hz drive at full speed). Every source is tied to the rotor speed omega:
  * blade-pass chop: each blade crossing the housing strut modulates the duct roar and knocks the duct's
    cross-modes (the deep "wub"), 7 omega / 2 pi times per second (8.356 Hz at 7.5 rad/s);
  * duct roar: turbulent flow noise in three bands (low / mid / air) whose balance shifts up with speed;
  * motor: magnetic hum at twice the drive frequency (+ harmonics), 19-tooth gear-mesh whine, the VFD's PWM
    carrier whine (2 kHz with sidebands), cooling-fan and bearing noise, a little shaft-rate unevenness;
  * blade 0 is slightly bent: a stronger, wider pulse once per revolution (the 1.19 Hz wobble at full speed),
    and the worn main bearing rumbles a little more when its imbalance comes round.

Blade phase convention, shared with amb_fan_slow_loop: alpha = rotor angle measured from the bent blade's crossing
of the reference strut; blade k crosses when alpha = 2 pi k / 7 (mod 2 pi). Both sounds start (t = 0 / loop time 0)
at alpha = -pi/7, half a blade spacing before blade 0 crosses.

amb_fan_fast_loop: omega = 7.5 rad/s, 24 revolutions = 965097 samples = 20.1062 s; blade passes at
(k + 0.5) / 8.3556 s.

sfx_fan_spinup: mains power returns at t = 0: omega(t) = 7.5 - 7.15 exp(-0.25 t) (the game's damp; 0.35 rad/s at
t = 0), alpha(t) = 7.5 t - 28.6 (1 - exp(-0.25 t)) - pi/7, so blade passes follow 7 omega(t) / 2 pi exactly.
Contactor clunk at 0.01 s; the drive catches the windmilling rotor (2.3 Hz) and ramps ahead of it to its 50.05 Hz
set frequency by 7 s (ratcheting magnetisation at first, carrier whine from the start, the hum rising from a growl
to 100 Hz, the gear whine rising with the shaft); a last complaint from the dry bearing; whums accelerating into the
chop. Over 12.0-14.0 s it fades out with an equal-power curve that complements amb_fan_fast_loop started at
t = 12.0 s with fadeIn 2.0 s (the engine's linear ramp) and offset XF_OFFSET (0.7947 s), which puts both sounds'
blades in the same place at 13.0 s, the middle of the crossfade; the drive-locked tones (hum, carrier) end on the
loop's exact frequencies, 90 degrees from its phase there, so the crossfade neither beats nor dips.
"""
import numpy as np

from lib.registry import sound
from lib.dsp import (SR, TAU, N, tvec, place, lp, hp, shaped_noise, smoothstep, rms, fade, resonator_bank,
                     periodic_process, periodic_lfnoise, lfnoise, band_noise, decay_law, plate_modes, beam_modes,
                     additive)
from lib.synth import metal_hit, thump, noise_burst, small_click
from sounds.fan import _halves, _slip_train

W_FULL = 7.5
BLADES = 7
GEAR = 20.125              # motor revs per rotor rev (24 * 20.125 = 483 motor revs per loop: exactly periodic)
MESH = 19                  # pinion teeth: gear mesh 456 Hz at full speed
SLIP = 0.04
CARRIER = 2000.0           # VFD PWM carrier
REVS = 24
NLOOP = int(round(REVS * TAU / W_FULL * SR))         # 965097 samples
W_LOOP = REVS * TAU / (NLOOP / SR)                   # 7.500002 rad/s: exactly 24 revolutions per loop
ALPHA0 = -np.pi / BLADES
C_PULSE = 0.13             # blade-crossing pulse width law: sigma ~ C_PULSE / omega (0.37 s at 0.35 rad/s)
BLADE_AMP = (1.22, 0.97, 1.03, 0.95, 1.0, 1.04, 0.98)   # per-blade signature; blade 0 is the bent one
BLADE_WIDTH = (1.12, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
SPIN_DUR = 14.0
XF_START, XF_LEN = 12.0, 2.0
XF_MID = XF_START + XF_LEN / 2
T_LOCK = 7.0               # the drive reaches its set frequency 7 s into the spinup (rotor at 83 %, slip 20 %)
FD_LOOP = 2 * GEAR * W_LOOP / TAU / (1 - SLIP)      # drive frequency at full speed (50.05 Hz; hum 100.1 Hz)
G_OUT = 0.07               # overall output scale shared by both sounds (keeps their levels continuous)
CLUNK = 4.0                # contactor level
WUB_GAIN = 1.0             # duct-mode 'wub' level (fixed, so loop and spinup match)
HUM_HARM = ((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12), (6, 0.05))   # magnetic hum: multiples of 2 x drive


def spin_omega(t):
    return W_FULL - 7.15 * np.exp(-0.25 * t)


def spin_theta(t):
    return W_FULL * t - 28.6 * (1.0 - np.exp(-0.25 * t))


# loop offset (s) that puts the loop's rotor where the spinup's rotor is at the middle of the crossfade
XF_OFFSET = float(((spin_theta(XF_MID) - W_LOOP * XF_LEN / 2) % TAU) / W_LOOP)
XF_TAU = XF_OFFSET + XF_LEN / 2                      # loop body time at XF_MID


def _band_gains():
    def ga(f):
        lf = np.log2(np.maximum(f, 1.0))
        duct = 1 + sum(a * np.exp(-0.5 * ((lf - np.log2(fc)) / 0.12) ** 2)
                       for fc, a in ((48, 1.2), (82, 0.8), (118, 0.6), (147, 0.5)))
        return smoothstep(25, 45, f) * (1 - smoothstep(170, 280, f)) * duct
    def gb(f):
        return smoothstep(120, 220, f) * (1 - smoothstep(650, 1300, f)) * (np.maximum(f, 50.0) / 300.0) ** -0.3
    def gc(f):
        return smoothstep(900, 1500, f) * (1 - smoothstep(5000, 9000, f)) * (np.maximum(f, 50.0) / 1000.0) ** -0.6
    return ga, gb, gc


def _passes(alpha, t):
    """Blade-crossing times (alpha = 2 pi m / 7) from a monotonic rotor-angle track, with the blade index."""
    m0 = int(np.ceil(alpha[0] * BLADES / TAU))
    m1 = int(np.floor(alpha[-1] * BLADES / TAU))
    ms = np.arange(m0, m1 + 1)
    return np.interp(ms * TAU / BLADES, alpha, t), ms % BLADES


def _pulses(n, times, omegas, blades, wrap):
    """Blade-crossing envelope P (peak ~1 per pass, bent blade stronger and wider) and an impulse train K."""
    P = np.zeros(n)
    K = np.zeros(n)
    for tm, om, b in zip(times, omegas, blades):
        s0 = C_PULSE / max(om, 0.05) * BLADE_WIDTH[b]
        sr, sf = 0.8 * s0, 1.35 * s0
        pre = 4.0 * sr
        g = BLADE_AMP[b] * _halves(tvec(N(pre + 5.0 * sf)) - pre, sr, sf)
        place(P, g, tm - pre, wrap=wrap)
        i = int(round(tm * SR))
        if wrap:
            K[i % n] += BLADE_AMP[b]
        elif 0 <= i < n:
            K[i] += BLADE_AMP[b]
    return P, K


def _tone(f, n, loop):
    """Sine at frequency f (Hz, scalar or per-sample); in a loop f is a constant snapped to whole cycles."""
    if loop:
        cyc = round(float(f) * n / SR)
        return np.sin(TAU * cyc * np.arange(n) / n)
    return np.sin(TAU * np.cumsum(np.broadcast_to(np.asarray(f, float), (n,))) / SR)


def _locked(f, ratio, n):
    """Spinup tone whose frequency (f x ratio) ends on the loop's whole-cycle frequency for f, placed 90 degrees from
    the loop's phase at XF_MID: under the equal-power crossfade the two then sum to constant power (no beats, no
    dip)."""
    fl = round(f * NLOOP / SR) * SR / NLOOP
    ph = TAU * np.cumsum(fl * np.broadcast_to(np.asarray(ratio, float), (n,))) / SR
    return np.sin(ph + (TAU * fl * XF_TAU + np.pi / 2 - ph[N(XF_MID)]))


def render(n, r, omega, alpha, loop, load=None, fd=None, parts=False):
    """The running fan for a given speed track (rad/s per sample), rotor angle track (rad per sample) and, for the
    spinup, drive frequency track fd (Hz per sample)."""
    t = tvec(n)
    s = np.clip(omega / W_FULL, 0.0, 1.2)
    if loop:  # alpha = W_LOOP t - pi/7: passes at (k + 0.5) / BPF, all inside the body
        times = (np.arange(REVS * BLADES) + 0.5) * (n / SR) / (REVS * BLADES)
        blades = np.arange(REVS * BLADES) % BLADES
    else:
        times, blades = _passes(alpha, t)
    om_pass = np.interp(times, t, omega)
    P, K = _pulses(n, times, om_pass, blades, loop)
    slow = (lambda k: periodic_lfnoise(n, k, r)) if loop else (lambda k: lfnoise(n, k / (n / SR), r))
    wobble = 1 + 0.05 * np.cos(alpha)                   # bent blade / imbalance, once per revolution
    gust = 1 + 0.07 * slow(31)
    # ---- duct roar: three bands, each = floor (steady flow) + blade-crossing pulses
    ga, gb, gc = _band_gains()
    A, B, C = shaped_noise(n, r, ga), shaped_noise(n, r, gb), shaped_noise(n, r, gc)
    pk_a, pk_b, pk_c = 1.0 + 0.6 * (1 - s) ** 2, 0.45 + 0.75 * s, 0.05 + 0.3 * s ** 1.5
    fl_a, fl_b, fl_c = 0.32 * s ** 1.2 * pk_a, 0.28 * s ** 1.5 * pk_b, 0.4 * s ** 2 * pk_c
    roar = (A * (fl_a + (pk_a - fl_a) * P) * 1.0 + B * (fl_b + (pk_b - fl_b) * P) * 0.63 +
            C * (fl_c + (pk_c - fl_c) * P) * 0.35) * wobble * gust
    # ---- duct cross-modes knocked by every pass: the deep "wub"
    win = np.hanning(N(0.008))
    kick = np.convolve(K, win / win.sum(), 'same') * (0.35 + 0.65 * s)
    fs, T60, gm = [48, 82, 118, 147, 205], [0.4, 0.32, 0.28, 0.22, 0.16], [1.0, 0.7, 0.5, 0.4, 0.25]
    if loop:
        wub = periodic_process(lambda x: resonator_bank(x, fs, T60, gm), kick)
    else:
        wub = resonator_bank(kick, fs, T60, gm)
    wub *= WUB_GAIN
    # ---- very low duct rumble (as in the windmilling loop), filling in with speed
    bed = shaped_noise(n, r, lambda f: smoothstep(14, 26, f) * (1 - smoothstep(60, 150, f)) *
                       (np.maximum(f, 20.0) / 40.0) ** -0.4 *
                       (1 + 1.0 * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / 50.0) / 0.22) ** 2)))
    bed *= (0.18 + 0.04 * s ** 1.5) * (1 + 0.15 * slow(13))
    # ---- motor and gearbox
    load = np.ones(n) if load is None else load
    fm = GEAR * omega / TAU                       # motor shaft rate
    if loop:
        fd = np.full(n, FD_LOOP)
        fm_c = float(fm[0])
        hum = sum(a * _tone(2 * FD_LOOP * h, n, True) for h, a in HUM_HARM)
        shaft = _tone(fm_c, n, True)
        mesh = _tone(MESH * fm_c, n, True) + 0.3 * _tone(2 * MESH * fm_c, n, True)
        mesh += 0.25 * (_tone(MESH * fm_c + fm_c, n, True) + _tone(MESH * fm_c - fm_c, n, True))
        car = _tone(CARRIER, n, True) + 0.45 * (_tone(CARRIER + 2 * FD_LOOP, n, True) +
                                                _tone(CARRIER - 2 * FD_LOOP, n, True))
    else:  # the drive-locked tones end on the loop's frequencies, 90 degrees from its phase mid-crossfade
        fd = FD_LOOP * omega / W_FULL if fd is None else fd
        hum = sum(a * _locked(2 * FD_LOOP * h, fd / FD_LOOP, n) for h, a in HUM_HARM)
        shaft = _tone(fm, n, False)
        mesh = _tone(MESH * fm, n, False) + 0.3 * _tone(2 * MESH * fm, n, False)
        mesh += 0.25 * (_tone(MESH * fm + fm, n, False) + _tone(MESH * fm - fm, n, False))
        cu, cl = CARRIER + 2 * FD_LOOP, CARRIER - 2 * FD_LOOP
        car = _locked(CARRIER, 1.0, n) + 0.45 * (_locked(cu, (CARRIER + 2 * fd) / cu, n) +
                                                 _locked(cl, (CARRIER - 2 * fd) / cl, n))
    audible = smoothstep(18, 45, 2 * fd)          # the magnetic hum only becomes a hum once it is above ~30 Hz
    hum *= audible * load * (1 + 0.04 * shaft) * (1 + 0.06 * slow(17)) * 0.65
    mesh *= (0.4 + 0.6 * s) * load * (1 + 0.2 * shaft) * 0.2
    car *= 0.04 * (1 + 3.0 * (load - 1))
    cool = band_noise(n, r, 500, 4000, -3.0) * s ** 3 * (1 + 0.15 * shaft) * 0.05
    bearing = band_noise(n, r, 60, 400, -3.0) * s ** 1.5 * (1 + 0.3 * np.cos(alpha)) * 0.06
    if parts:
        return dict(roar=roar, wub=wub, bed=bed, hum=hum, mesh=mesh, car=car, cool=cool, bearing=bearing)
    return roar + wub + bed + hum + mesh + car + cool + bearing


@sound('amb_fan_fast_loop', cat='amb', bus='ambience', loop=True, norm=('none',), volume=0.7, ref=6.0,
       rolloff=1.0, maxd=100, priority=2, max_voices=2,
       desc='the 4 m exhaust fan under mains power at 7.5 rad/s, 24 revolutions per loop (20.11 s exactly periodic): '
            'deep 8.36 Hz blade-pass chop of the duct roar with the duct modes knocked on every pass, broadband '
            'roar, steady motor hum (100 Hz) with gear-mesh and VFD whine, a faint once-per-revolution wobble from '
            'the bent blade')
def amb_fan_fast_loop(v, r):
    n = NLOOP
    t = tvec(n)
    omega = np.full(n, W_LOOP)
    alpha = W_LOOP * t + ALPHA0
    return render(n, r, omega, alpha, True) * G_OUT


def contactor(r):
    """Three-phase contactor pulling in (heard from the fan's control box): armature slam, frame ring, arc snap,
    armature bounce."""
    y = thump(0.12, 150, 62, 0.02, 0.09) * 0.9
    m = metal_hit(r, 0.5, f11=r.uniform(240, 300), count=36, aspect=1.4, t60=0.12, f_ref=1000.0, alpha=0.6,
                  tau=0.0006, crack=0.0)
    y = np.concatenate([y, np.zeros(N(0.5) - len(y))]) + m * 0.55
    place(y, noise_burst(0.02, 2000, 9000, r, t60=0.006) * 0.35, 0.0015)
    place(y, small_click(r, 1500, 6000, 6, 0.02, 0.06) * 0.3, r.uniform(0.022, 0.03))
    return fade(y, 0.0005, 0.15)


def vfd_ratchet(n, fd, r):
    """At a few hertz the drive magnetises the motor in steps: a low 'tk-tk-tk' that speeds into a buzz and
    disappears into the hum."""
    ph = np.cumsum(2 * fd) / SR
    edges = np.nonzero(np.diff(np.floor(ph).astype(int)) > 0)[0]
    out = np.zeros(n)
    tick = band_noise(N(0.006), r, 250, 2500, -3.0) * np.exp(-np.arange(N(0.006)) / N(0.0012))
    lvl = 1 - smoothstep(14, 50, 2 * fd)
    for e in edges:
        if lvl[e] > 1e-3:
            place(out, tick * lvl[e] * r.uniform(0.7, 1.0), e / SR)
    return out


def breakaway(r, t, omega):
    """The dry bearing's last complaint: stick-slip squeal rising with the shaft speed, gone once the oil film
    builds (~1.5 s)."""
    n = len(t)
    env = smoothstep(0.12, 0.35, t) * (1 - smoothstep(0.7, 1.5, t))
    rate = 55 + 120 * omega
    lock = smoothstep(0.3, 0.55, t) * (1 - smoothstep(0.95, 1.3, t))
    rc = rate * (1 + (0.3 * (1 - lock) + 0.015 * lock) * lfnoise(n, 35.0, r))
    exc = _slip_train(rc, env, 0.4 * (1 - lock) + 0.05, np.zeros(n), r)
    shaft = beam_modes(r.uniform(228, 240), 6, r, jitter=0.01)
    house = plate_modes(r.uniform(140, 160), 24, r, aspect=1.3, fmax=5200)
    fs = np.concatenate([shaft, house])
    gains = np.concatenate([r.uniform(0.6, 1.0, len(shaft)), r.uniform(0.2, 0.7, len(house))])
    y = resonator_bank(exc, fs, decay_law(fs, 0.11, 1000.0, 0.5, tmin=0.02, tmax=0.45), gains)
    y = y / (rms(y[env > 0.5]) + 1e-12)
    tone = additive(np.maximum(rc, 1.0), [(1, 1.0), (2, 0.5), (3, 0.35), (4, 0.2), (5, 0.12)], n) * lock * env
    return lp(hp(y + tone * 0.5, 130, 2), 7000, 2) * env


@sound('sfx_fan_spinup', cat='event', bus='ambience', norm=('none',), volume=0.7, ref=6.0, rolloff=1.0, maxd=100,
       priority=4, max_voices=1,
       desc='mains power returns to the 4 m exhaust fan: contactor clunk, VFD whine and ratcheting start, a last '
            'squeal from the dry bearing, whums accelerating into the 8 Hz chop as omega = 7.5 - 7.15 exp(-0.25 t) '
            '(blade passes exact), motor hum rising from a growl to 100 Hz as the drive ramps up (locked by 7 s), '
            'gear whine rising with the shaft; ends in an equal-power fade over 12-14 s that complements '
            'amb_fan_fast_loop started 12.0 s after it with fadeIn 2.0 and offset 0.7947')
def sfx_fan_spinup(v, r):
    n = N(SPIN_DUR)
    t = tvec(n)
    omega = spin_omega(t)
    alpha = spin_theta(t) + ALPHA0
    load = 1 + 0.6 * np.exp(-0.35 * t)            # starting current: louder hum and whine at first
    # flying start: the drive catches the windmilling rotor (2.3 Hz) and ramps ahead of it to its set frequency
    fd = FD_LOOP * (1 - (1 - omega / W_FULL) * (1 - smoothstep(0.0, T_LOCK, t)))
    y = render(n, r, omega, alpha, False, load=load, fd=fd)
    y += vfd_ratchet(n, fd, r) * 0.3
    y += breakaway(r, t, omega) * 0.3
    y *= np.where(t < 0.04, smoothstep(0.0, 0.04, t), 1.0)   # the drive's carrier and hum ramp in with the contactor
    place(y, contactor(r) * CLUNK, 0.01)
    x = np.clip((t - XF_START) / XF_LEN, 0.0, 1.0)
    y *= np.sqrt(1.0 - x ** 2)                    # equal-power complement of the loop's linear fadeIn
    return y * G_OUT
