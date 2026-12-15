"""Higher-level physically-motivated building blocks (impacts, frictions, fluids, voices, machines)."""
import numpy as np
from scipy import signal as sps

from .dsp import (SR, TAU, LN1000, N, tvec, curve, env_ad, smoothstep, fade, lfnoise, shaped_noise, band_noise,
                  noise, lp, hp, bp, eq, peaks, tv_filter, stft_apply, formant_gain, glottal, vowel_track,
                  formant_filter, modes_ir, contact_pulse, excite, resonator_bank, decay_law, plate_modes,
                  beam_modes, tube_modes, clustered_modes, bubble, bubbles, place, sat, mix, pad_to, speed,
                  vdelay, osc_sine, osc_saw_blep, additive, rms, peak)


# ============================================================================ impacts & contacts
def thump(dur, f_start, f_end, sweep, t60, attack=0.0015, r=None):
    """Pitch-dropping sine body thump (mass hitting a surface / air pulse)."""
    n = N(dur)
    t = tvec(n)
    f = f_end + (f_start - f_end) * np.exp(-t / max(sweep, 1e-4))
    y = np.sin(TAU * np.cumsum(f) / SR)
    return y * env_ad(n, attack, t60)


def noise_burst(dur, lo, hi, r, attack=0.0003, t60=0.01, color_slope=0.0):
    n = N(dur)
    x = band_noise(n, r, lo, hi, slope_db_oct=color_slope)
    return x * env_ad(n, attack, t60)


def metal_hit(r, dur=1.0, f11=180.0, count=40, aspect=1.43, t60=0.6, f_ref=1000.0, alpha=0.5, tau=0.0002,
              tilt=-3.0, fmax=16000.0, jitter=0.02, extra_modes=None, crack=0.3, crack_band=(2000, 14000),
              amp_rand=0.7):
    """Struck metal (plate-like) with contact pulse hardness tau and an optional contact 'crack' noise."""
    n = N(dur)
    fs = plate_modes(f11, count, r, aspect=aspect, jitter=jitter, fmax=fmax)
    if extra_modes is not None:
        fs = np.concatenate([fs, np.asarray(extra_modes[0])])
    amps = (fs / fs[0]) ** (tilt / 6.02) * (1 - amp_rand + amp_rand * r.random(len(fs)))
    T = decay_law(fs, t60, f_ref, alpha)
    if extra_modes is not None and len(extra_modes) > 1:
        k = len(extra_modes[0])
        T[-k:] = extra_modes[1]
        amps[-k:] = extra_modes[2]
    ir = modes_ir(fs, T, amps, n)
    y = excite(ir, contact_pulse(tau))[:n]
    y /= peak(y) + 1e-12
    if crack:
        y = mix(y, crack * noise_burst(min(dur, 0.03), crack_band[0], crack_band[1], r, t60=0.004))[:n]
    return pad_to(y, n)


def modal_hit(r, freqs, t60s, amps, dur, tau=0.0003, crack=0.0, crack_band=(2000, 12000), crack_t60=0.004):
    n = N(dur)
    ir = modes_ir(freqs, t60s, amps, n)
    y = excite(ir, contact_pulse(tau))[:n]
    y /= peak(y) + 1e-12
    if crack:
        y = mix(y, crack * noise_burst(0.03, crack_band[0], crack_band[1], r, t60=crack_t60))[:n]
    return pad_to(y, n)


def small_click(r, f_lo=2500, f_hi=9000, count=6, t60=0.03, dur=0.08, tau=0.00005, crack=0.6):
    """Tiny mechanical click (latch, small part): few high modes + noise tick."""
    fs = np.exp(r.uniform(np.log(f_lo), np.log(f_hi), count))
    T = t60 * r.uniform(0.5, 1.5, count)
    a = r.uniform(0.3, 1.0, count)
    return modal_hit(r, fs, T, a, dur, tau=tau, crack=crack, crack_band=(1500, 16000), crack_t60=0.0015)


def grit(dur, density, r, lo=2500, hi=12000, amp=1.0, wrap=False):
    """Sparse tiny particle ticks (sand/debris crunch, spray droplets)."""
    n = N(dur)
    out = np.zeros(n)
    cnt = r.poisson(density * dur)
    tick = None
    for _ in range(cnt):
        t0 = r.uniform(0, dur)
        m = r.integers(3, 18)
        tk = r.standard_normal(m) * np.exp(-np.arange(m) / (m / 3.0))
        place(out, tk * r.uniform(0.2, 1.0) * amp, t0, wrap=wrap)
    return bp(out, lo, hi, 2)


def crackle(dur, rate, r, lo=800, hi=12000, decay=0.0015, amp_pow=2.0, wrap=False):
    """Electrical/fire crackle: Poisson clicks with heavy-tailed amplitudes."""
    n = N(dur)
    imp = np.zeros(n)
    cnt = r.poisson(rate * dur)
    idx = r.integers(0, n, cnt)
    imp[idx] += r.random(cnt) ** amp_pow * np.sign(r.standard_normal(cnt))
    k = np.exp(-np.arange(N(decay * 6)) / (decay * SR))
    y = sps.fftconvolve(imp, k)[:n] if not wrap else np.real(np.fft.ifft(np.fft.fft(imp) * np.fft.fft(pad_to(k, n))))
    return bp(y, lo, hi, 2)


# ============================================================================ friction / air / fluids
def stick_slip(dur, rate_curve, r, jitter=0.15, pulse_ms=1.0, amp_jitter=0.4):
    """Stick-slip excitation: an irregular pulse train whose rate follows rate_curve (Hz per sample)."""
    n = N(dur)
    rc = np.broadcast_to(np.asarray(rate_curve, float), (n,)) * (1 + jitter * lfnoise(n, 40.0, r))
    ph = np.cumsum(np.maximum(rc, 0.0)) / SR
    k = np.floor(ph).astype(int)
    edges = np.nonzero(np.diff(k) > 0)[0]
    out = np.zeros(n)
    pm = max(2, N(pulse_ms / 1000.0))
    shape = np.exp(-np.arange(pm) / (pm / 4.0)) * (1 - np.exp(-np.arange(pm) / 2.0))
    for e in edges:
        a = 1 + amp_jitter * r.standard_normal()
        place(out, shape * a, e / SR)
    return out


def hiss(dur, lo, hi, r, env=None, turb_rate=30.0, turb_depth=0.35, slope=0.0):
    n = N(dur)
    x = band_noise(n, r, lo, hi, slope_db_oct=slope)
    if turb_depth:
        x *= 1.0 + turb_depth * lfnoise(n, turb_rate, r)
    if env is not None:
        x *= env
    return x


def whoosh(dur, r, f_lo=300.0, f_hi=2200.0, q=1.2, peak_t=0.5, width=0.25, doppler=0.15):
    """Air whoosh: noise through a resonant band-pass whose centre follows the velocity profile."""
    n = N(dur)
    t = np.linspace(0, 1, n)
    v = np.exp(-0.5 * ((t - peak_t) / width) ** 2)
    fc = f_lo + (f_hi - f_lo) * v * (1 + doppler * np.tanh((peak_t - t) * 6))
    x = noise(n, r, 'pink')
    y = tv_filter(x, 'bp', fc, q) * 0.7 + tv_filter(x, 'bp', fc * 2.1, q * 1.5) * 0.3
    return y * v ** 1.5


def splash(dur, r, size=1.0):
    """Water slap + spray + bubbles (shallow water)."""
    n = N(dur)
    slap = noise_burst(0.06, 150, 3500, r, attack=0.001, t60=0.035 * size) * 1.0
    slap = lp(slap, 2500, 2)
    spray_env = env_ad(n, 0.004, 0.18 * size) * (1 + 0.6 * lfnoise(n, 60, r))
    spray = band_noise(n, r, 1500, 9000, -2.0) * spray_env * 0.25
    spray += grit(dur, 900 * size, r, 1200, 9000, amp=0.9) * env_ad(n, 0.005, 0.25 * size)
    bub = bubbles(dur, 60 * size, 500, 3500, r, amp=0.5, density_curve=lambda u: np.exp(-u * 5))
    return mix(slap, spray, bub)[:n]


def wet_squelch(dur, r, f_from=1800, f_to=500, q=3.0, amp=1.0, pops=25, pop_range=(200, 1400)):
    """Wet tissue squish: resonant swept noise + viscous suction pops (heavily damped bubbles)."""
    n = N(dur)
    t = tvec(n)
    fc = f_to + (f_from - f_to) * np.exp(-t / (dur * 0.3))
    x = tv_filter(noise(n, r, 'pink'), 'bp', fc, q) * env_ad(n, 0.003, dur * 0.8)
    p = bubbles(dur, pops / dur, pop_range[0], pop_range[1], r, amp=0.8, rise=0.4,
                density_curve=lambda u: np.exp(-u * 3), damp_scale=3.0)
    return amp * (x * 0.8 + p)[:n]


def drip_plink(r, f0=None, level=1.0, on_metal=False):
    """Single water drop: tiny impact tick + entrained bubble (rising pitch) [+ metal tick]."""
    if f0 is None:
        f0 = np.exp(r.uniform(np.log(700), np.log(2600)))
    b = bubble(f0, rise=r.uniform(0.08, 0.25), amp=1.0)
    tick = noise_burst(0.004, 2000, 14000, r, t60=0.0012) * 0.35
    y = mix(tick, np.concatenate([np.zeros(N(r.uniform(0.001, 0.004))), b]))
    if on_metal:
        m = modal_hit(r, np.exp(r.uniform(np.log(1800), np.log(9000), 7)), r.uniform(0.04, 0.25, 7),
                      r.uniform(0.2, 1.0, 7), 0.4, tau=0.00006)
        y = mix(y * 0.35, m * 0.6)
    return y * level


# ============================================================================ machines
def motor_whine(dur, f_curve, r, harmonics=((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.15), (6, 0.08)),
                gear_teeth=None, rough=0.1):
    """Electric motor / servo whine: harmonic tone following speed curve, with gear mesh modulation."""
    n = N(dur)
    f = np.broadcast_to(np.asarray(f_curve, float), (n,))
    y = additive(f, list(harmonics), n)
    if gear_teeth:
        mesh = additive(f * gear_teeth, [(1, 1.0), (2, 0.3)], n)
        y = y + 0.35 * mesh
    if rough:
        y *= 1.0 + rough * lfnoise(n, 25, r)
    return y


def hydraulic(dur, speed_curve, r, pump_f=210.0, flow_band=(400, 3500)):
    """Heavy hydraulic actuator: pump whine (pitch ~ speed) + fluid flow noise + rumble."""
    n = N(dur)
    s = np.broadcast_to(np.asarray(speed_curve, float), (n,))
    fpump = pump_f * (0.55 + 0.45 * s)
    whine = motor_whine(dur, fpump, r, harmonics=((1, 1.0), (2, 0.6), (3, 0.35), (4, 0.2), (5, 0.12),
                                                   (7, 0.06), (9, 0.04)), rough=0.08)
    flow = band_noise(n, r, flow_band[0], flow_band[1], -2.0) * (1 + 0.4 * lfnoise(n, 18, r))
    rumble = lp(noise(n, r, 'brown'), 160, 2)
    rumble /= rms(rumble) + 1e-12
    return whine * 0.35 * s + flow * 0.22 * s ** 1.3 + rumble * 0.3 * s


# ============================================================================ voices
def voice(f0, F, B, r, oq=0.55, skew=0.7, jitter=0.02, shimmer=0.06, sub=0.0, breath=0.15, breath_band=(400, 7000),
          rough=0.0, rough_rate=35.0, drive=0.0, asym=0.0, nfft=1024, hop=128):
    """Source-filter voice: glottal pulses (+ aspiration) → moving cascade formants → optional saturation.

    f0: per-sample Hz. F, B: [5, n] formant tracks. Returns mono float (unnormalized)."""
    n = len(f0)
    src, flow = glottal(f0, r, oq=oq, skew=skew, jitter=jitter, shimmer=shimmer, sub=sub, return_flow=True)
    src /= rms(src) + 1e-12
    if breath:
        asp = band_noise(n, r, breath_band[0], breath_band[1]) * (0.35 + 0.65 * flow)
        src = src + breath * asp
    if rough:
        am = 1.0 + rough * np.sin(TAU * np.cumsum(rough_rate * (1 + 0.3 * lfnoise(n, 6, r))) / SR)
        src = src * am
    y = formant_filter(src, F, B, nfft=nfft, hop=hop)
    y /= rms(y) + 1e-12
    if drive:
        y = sat(y * 0.25, drive, asym) / max(drive * 0.25, 1e-3)
    return y


def pulse_rattle(dur, rate_curve, r, pulse_ms=6.0, jitter=0.25, amp_jitter=0.35, bright=0.5):
    """Vocal-fry / growl rattle: discrete broadband pulses at 15-60 Hz (perceived as 'rrrr')."""
    n = N(dur)
    rc = np.broadcast_to(np.asarray(rate_curve, float), (n,))
    ph = np.cumsum(rc * (1 + jitter * lfnoise(n, 30, r))) / SR
    k = np.floor(ph).astype(int)
    edges = np.nonzero(np.diff(k) > 0)[0]
    out = np.zeros(n)
    pm = N(pulse_ms / 1000.0)
    for e in edges:
        p = r.standard_normal(pm) * np.exp(-np.arange(pm) / (pm / 3.5))
        p = p * (1 - bright) + bright * np.sign(p) * np.abs(p) ** 0.5 * 0.5
        place(out, p * (1 + amp_jitter * r.standard_normal()), e / SR)
    return out


def formant_env_fn(F, B, n):
    def g(freqs, times):
        idx = np.clip((times * SR).astype(int), 0, n - 1)
        return formant_gain(freqs, F[:, idx], B[:, idx])
    return g


def teeth_whistle(dur, f_center, r, q=8.0):
    """Air hissing through needle teeth: narrow-band noise around a (moving) centre."""
    n = N(dur)
    x = noise(n, r)
    return tv_filter(x, 'bp', f_center, q)


def creature_voice(r, dur, f0_pts, vowels, size=0.8, env_pts=None, oq=0.45, jitter=0.04, shimmer=0.1, sub=0.25,
                   breath=0.35, rattle=None, rattle_amt=0.0, second=None, second_amt=0.0, drive=3.0, asym=0.25,
                   metal=0.12, metal_ms=2.6, whistle=0.0, whistle_band=(2200, 5500), wet=0.0, bw=1.3,
                   f0_drift=0.03, chaos=0.0, chaos_rate=70.0, am=0.0, breaks=None):
    """Monster vocal: glottal pulses with chaotic f0 + subharmonics, fry rattle, inharmonic 2nd voice
    (biphonation), moving formants scaled by vocal-tract size, asymmetric saturation, metallic comb
    resonance (metal grafted into the throat), teeth whistle and wet gurgle. Times in pts are 0..1."""
    from .dsp import comb_fb
    n = N(dur)
    f0 = curve([(t * dur, f) for t, f in f0_pts], n) * (1 + f0_drift * lfnoise(n, 5, r))
    if chaos:
        f0 = f0 * (1 + chaos * lfnoise(n, chaos_rate, r))
    if breaks:  # register breaks: brief sudden pitch drops (t 0..1, ratio, length s)
        tt = tvec(n)
        for bt, ratio, bl in breaks:
            w = smoothstep(0, 0.012, tt - bt * dur) * (1 - smoothstep(0, 0.02, tt - bt * dur - bl))
            f0 = f0 * (1 + (ratio - 1) * w)
    F, B = vowel_track([(t * dur, vw) for t, vw in vowels], n, scale=size, bw_scale=bw)
    main = voice(f0, F, B, r, oq=oq, jitter=jitter, shimmer=shimmer, sub=sub, breath=breath)
    layers = [main]
    if rattle is not None and rattle_amt:
        rr = curve([(t * dur, f) for t, f in rattle], n)
        ra = pulse_rattle(dur, rr, r, pulse_ms=5)
        ra = stft_apply(ra, formant_env_fn(F, B * 1.4, n))
        layers.append(ra / (rms(ra) + 1e-9) * rattle_amt)
    if second and second_amt:
        v2 = voice(f0 * second, np.clip(F * 1.13, 60, 20000), B, r, oq=oq * 0.9, jitter=jitter * 1.6,
                   shimmer=shimmer, sub=sub, breath=breath * 0.5)
        layers.append(v2 * second_amt)
    y = mix(*layers)[:n]
    env = curve([(t * dur, a) for t, a in env_pts], n) if env_pts else \
        curve([(0, 0), (0.06 * dur, 1), (0.75 * dur, 0.8), (dur, 0)], n)
    if am:
        env = env * (1 + am * lfnoise(n, 7.0, r))
    env = np.maximum(env, 0.0)
    # split the envelope around the saturator so the distortion does not flatten the dynamics
    y = y / (rms(y) + 1e-9) * env ** 0.4
    if drive:
        y = sat(y * 0.35 * drive, 1.0, asym) / (0.35 * drive) ** 0.5
    y = y * env ** 0.8
    if metal:
        md = metal_ms / 1000.0
        cm = comb_fb(y, md, 0.62) - y
        y = y + metal * cm / (rms(cm) + 1e-9) * rms(y)
    if whistle:
        fc = np.clip(f0 * np.round(np.mean(whistle_band) / max(np.mean(f0), 1.0)), whistle_band[0], whistle_band[1])
        tw = teeth_whistle(dur, fc, r, q=9.0) * env
        y = y + whistle * tw / (rms(tw) + 1e-9) * rms(y)
    if wet:
        bb = bubbles(dur, 90, 140, 900, r, amp=1.0, rise=0.12, damp_scale=2.2)
        y = y + wet * bb / (rms(bb) + 1e-9) * rms(y) * np.maximum(env, 0.15)
    return hp(y, 45, 2)
