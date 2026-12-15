"""Core DSP primitives for THRENODY offline sound synthesis.

All signals are float64 numpy arrays at SR = 48 kHz. Mono = shape (n,), stereo = shape (n, 2).
Everything is deterministic given the numpy Generator passed in (see rng()).
"""
import zlib
from fractions import Fraction

import numpy as np
from scipy import signal as sps

SR = 48000
TAU = 2.0 * np.pi
LN1000 = 6.907755278982137  # ln(1000): exp(-LN1000 * t / T60) reaches -60 dB at t = T60


# ----------------------------------------------------------------------------- basics
def N(sec):
    return max(1, int(round(sec * SR)))


def tvec(n):
    return np.arange(n) / SR


def seed_of(*parts):
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0xFFFFFFFF


def rng(*parts):
    return np.random.default_rng(seed_of(*parts))


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def undb(d):
    return 10.0 ** (np.asarray(d) / 20.0)


def is_stereo(x):
    return x.ndim == 2


def mono(x):
    return x.mean(axis=1) if x.ndim == 2 else x


def stereo(l, r=None):
    if r is None:
        r = l
    n = max(len(l), len(r))
    return np.stack([pad_to(l, n), pad_to(r, n)], axis=1)


def pad_to(x, n):
    if len(x) >= n:
        return x[:n]
    pad = [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad)


def mix(*sigs):
    """Sum signals of different lengths (mono or stereo; mono is broadcast to stereo if any stereo)."""
    sigs = [s for s in sigs if s is not None]
    n = max(len(s) for s in sigs)
    st = any(s.ndim == 2 for s in sigs)
    out = np.zeros((n, 2) if st else n)
    for s in sigs:
        if st and s.ndim == 1:
            out[:len(s)] += s[:, None]
        else:
            out[:len(s)] += s
    return out


def place(buf, sig, t0, gain=1.0, wrap=False):
    """Add sig into buf starting at time t0 (s). wrap=True wraps around (for periodic loops)."""
    s = int(round(t0 * SR))
    n = len(buf)
    sig = sig * gain
    if buf.ndim == 2 and sig.ndim == 1:
        sig = sig[:, None] * np.ones((1, 2))
    if wrap:
        s %= n
        m = len(sig)
        pos = 0
        while pos < m:
            start = (s + pos) % n
            k = min(m - pos, n - start)
            buf[start:start + k] += sig[pos:pos + k]
            pos += k
        return buf
    if s >= n:
        return buf
    if s < 0:
        sig = sig[-s:]
        s = 0
    k = min(len(sig), n - s)
    buf[s:s + k] += sig[:k]
    return buf


# ----------------------------------------------------------------------------- curves & envelopes
def curve(points, n, shape='smooth'):
    """Piecewise curve through (time_sec, value) points, n samples. shape: lin|smooth|exp."""
    pts = sorted(points, key=lambda p: p[0])
    ts = np.array([p[0] for p in pts], float) * SR
    vs = np.array([p[1] for p in pts], float)
    i = np.arange(n, dtype=float)
    if len(pts) == 1:
        return np.full(n, vs[0])
    if shape == 'lin':
        return np.interp(i, ts, vs)
    idx = np.clip(np.searchsorted(ts, i, side='right') - 1, 0, len(ts) - 2)
    t0, t1 = ts[idx], ts[idx + 1]
    w = np.clip((i - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    v0, v1 = vs[idx], vs[idx + 1]
    if shape == 'exp':
        ok = (v0 > 0) & (v1 > 0)
        out = np.where(ok, np.maximum(v0, 1e-12) * (np.maximum(v1, 1e-12) / np.maximum(v0, 1e-12)) ** w,
                       v0 + (v1 - v0) * w)
    else:
        w = 0.5 - 0.5 * np.cos(np.pi * w)
        out = v0 + (v1 - v0) * w
    out[i < ts[0]] = vs[0]
    out[i >= ts[-1]] = vs[-1]
    return out


def env_ad(n, attack, t60, hold=0.0, power=1.0):
    """Attack ramp (s) then hold then exponential decay reaching -60 dB after t60 seconds."""
    t = tvec(n)
    a = np.clip(t / max(attack, 1e-6), 0.0, 1.0) ** power
    d = np.exp(-LN1000 * np.maximum(t - attack - hold, 0.0) / max(t60, 1e-6))
    return a * d


def env_asr(n, attack, release, total=None, shape='smooth'):
    """Rise over attack, hold, fall over release so that the envelope ends at n (or total seconds)."""
    dur = n / SR if total is None else total
    pts = [(0, 0), (attack, 1), (max(attack, dur - release), 1), (dur, 0)]
    return curve(pts, n, shape)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def fade(x, fin=0.0, fout=0.0):
    x = np.array(x, dtype=float, copy=True)
    n = len(x)
    if fin > 0:
        k = min(n, N(fin))
        w = np.sin(0.5 * np.pi * (np.arange(k) + 0.5) / k) ** 2
        x[:k] *= w[:, None] if x.ndim == 2 else w
    if fout > 0:
        k = min(n, N(fout))
        w = np.cos(0.5 * np.pi * (np.arange(k) + 0.5) / k) ** 2
        x[n - k:] *= w[:, None] if x.ndim == 2 else w
    return x


def lfnoise(n, rate, r, smooth=True):
    """Smooth random control signal in [-1, 1]-ish (unit-RMS-ish) changing at ~rate Hz."""
    k = max(2, int(np.ceil(n / SR * rate)) + 3)
    pts = r.uniform(-1, 1, k)
    x = np.linspace(0, k - 3, n)
    if not smooth:
        return np.interp(x, np.arange(k), pts)
    # cubic-ish smooth via cosine interpolation
    i = np.floor(x).astype(int)
    w = x - i
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return pts[i] * (1 - w) + pts[i + 1] * w


def periodic_lfnoise(n, cycles_points, r):
    """Smooth periodic random control over n samples with `cycles_points` control points (wraps)."""
    k = max(2, int(cycles_points))
    pts = r.uniform(-1, 1, k)
    x = np.arange(n) / n * k
    i = np.floor(x).astype(int)
    w = x - i
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return pts[i % k] * (1 - w) + pts[(i + 1) % k] * w


# ----------------------------------------------------------------------------- noise
def shaped_noise(n, r, gain_fn=None):
    """Circular (exactly periodic over n) gaussian noise with magnitude response gain_fn(freqs). Unit RMS."""
    m = n // 2 + 1
    X = r.standard_normal(m) + 1j * r.standard_normal(m)
    if gain_fn is not None:
        f = np.fft.rfftfreq(n, 1.0 / SR)
        X = X * gain_fn(f)
    X[0] = 0.0
    x = np.fft.irfft(X, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-20)


def noise(n, r, color='white'):
    if color == 'white':
        return r.standard_normal(n)
    slope = {'pink': -3.0, 'brown': -6.0, 'red': -6.0, 'blue': 3.0, 'violet': 6.0}[color]
    return shaped_noise(n, r, lambda f: (np.maximum(f, 15.0) / 1000.0) ** (slope / 6.0206))


def band_noise(n, r, lo, hi, slope_db_oct=0.0, soft=0.25):
    """Circular band-limited noise with smooth (log-domain raised-cosine) edges. Unit RMS."""
    def g(f):
        lf = np.log2(np.maximum(f, 1.0))
        a = smoothstep(np.log2(lo) - soft, np.log2(lo) + soft, lf)
        b = 1.0 - smoothstep(np.log2(hi) - soft, np.log2(hi) + soft, lf)
        tilt = (np.maximum(f, 15.0) / 1000.0) ** (slope_db_oct / 6.0206)
        return a * b * tilt
    return shaped_noise(n, r, g)


def fft_filter(x, gain_fn, circular=False):
    """Zero-phase filter by an arbitrary magnitude response. circular=True keeps periodic signals periodic."""
    n = len(x)
    if circular:
        m = n
        xx = x
    else:
        m = int(2 ** np.ceil(np.log2(n + N(0.05))))
        xx = pad_to(x, m)
    X = np.fft.rfft(xx, axis=0)
    f = np.fft.rfftfreq(m, 1.0 / SR)
    g = gain_fn(f)
    X = X * (g[:, None] if X.ndim == 2 else g)
    y = np.fft.irfft(X, m, axis=0)
    return y[:n]


# ----------------------------------------------------------------------------- filters
def _clipf(f):
    return float(np.clip(f, 5.0, SR * 0.49))


def _sos(kind, f, order):
    if kind in ('lowpass', 'highpass'):
        f = _clipf(f)
    else:
        f = [_clipf(f[0]), _clipf(max(f[1], f[0] * 1.01))]
    return sps.butter(order, f, btype=kind, fs=SR, output='sos')


def lp(x, f, order=2):
    return sps.sosfilt(_sos('lowpass', f, order), x, axis=0)


def hp(x, f, order=2):
    return sps.sosfilt(_sos('highpass', f, order), x, axis=0)


def bp(x, lo, hi, order=2):
    return sps.sosfilt(_sos('bandpass', (lo, hi), order), x, axis=0)


def rbj(kind, f0, q=0.7071, gain_db=0.0):
    """RBJ cookbook biquad coefficients (b, a), a[0] == 1."""
    f0 = _clipf(f0)
    A = 10.0 ** (gain_db / 40.0)
    w0 = TAU * f0 / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * max(q, 1e-3))
    if kind == 'peak':
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == 'bp':  # constant 0 dB peak gain
        b = [alpha, 0.0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == 'lp':
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == 'hp':
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == 'notch':
        b = [1, -2 * cw, 1]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind in ('lowshelf', 'highshelf'):
        sa = 2 * np.sqrt(A) * alpha
        if kind == 'lowshelf':
            b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)]
            a = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
            a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    else:
        raise ValueError(kind)
    b = np.array(b, float) / a[0]
    a = np.array(a, float) / a[0]
    return b, a


def eq(x, kind, f0, q=0.7071, gain_db=0.0):
    b, a = rbj(kind, f0, q, gain_db)
    return sps.lfilter(b, a, x, axis=0)


def peaks(x, specs):
    """Apply a list of (f0, q, gain_db) peaking filters."""
    for f0, q, g in specs:
        x = eq(x, 'peak', f0, q, g)
    return x


def tv_filter(x, kind, f_curve, q_curve=0.7071, gain_db=0.0, block=32):
    """Time-varying RBJ biquad (block-updated coefficients). f_curve / q_curve: per-sample arrays or scalars."""
    n = len(x)
    fc = np.broadcast_to(np.asarray(f_curve, float), (n,))
    qc = np.broadcast_to(np.asarray(q_curve, float), (n,))
    gc = np.broadcast_to(np.asarray(gain_db, float), (n,))
    y = np.empty_like(x)
    zi = np.zeros((2,) + x.shape[1:])
    for s in range(0, n, block):
        e = min(n, s + block)
        m = (s + e) // 2
        b, a = rbj(kind, fc[m], qc[m], gc[m])
        y[s:e], zi = sps.lfilter(b, a, x[s:e], axis=0, zi=zi)
    return y


def onepole_lp(x, fc):
    a = np.exp(-TAU * fc / SR)
    return sps.lfilter([1 - a], [1, -a], x, axis=0)


def dc_block(x, f=12.0):
    return hp(x, f, order=1)


# ----------------------------------------------------------------------------- STFT-domain shaping
def stft_apply(x, gain_fn, nfft=1024, hop=256):
    """Time-varying spectral shaping. gain_fn(freqs[F], times[T]) -> gains [F, T]. Mono only."""
    n = len(x)
    f, t, Z = sps.stft(x, fs=SR, window='hann', nperseg=nfft, noverlap=nfft - hop, boundary='zeros', padded=True)
    G = gain_fn(f, t)
    _, y = sps.istft(Z * G, fs=SR, window='hann', nperseg=nfft, noverlap=nfft - hop, input_onesided=True,
                     boundary=True)
    return pad_to(y, n)


def formant_gain(freqs, F, B):
    """Cascade (all-pole) vocal tract magnitude. freqs [nf]; F, B: [K, T] → [nf, T] (unity at DC)."""
    f2 = (freqs ** 2)[:, None, None]
    F2 = (F ** 2)[None]
    Bf = B[None] * freqs[:, None, None]
    H = F2 / np.sqrt((F2 - f2) ** 2 + Bf ** 2 + 1e-9)
    return np.prod(H, axis=1)


# ----------------------------------------------------------------------------- delays / modulation
def frac_delay_read(x, idx):
    """Read x at fractional (possibly decreasing) sample positions idx (linear interp, zero outside)."""
    return np.interp(idx, np.arange(len(x)), x, left=0.0, right=0.0)


def vdelay(x, delay_samples):
    n = len(x)
    return frac_delay_read(x, np.arange(n) - delay_samples)


def comb_fb(x, delay_s, fb):
    d = max(1, int(round(delay_s * SR)))
    a = np.zeros(d + 1)
    a[0] = 1.0
    a[d] = -fb
    return sps.lfilter([1.0], a, x, axis=0)


def flanger(x, base_ms, depth_ms, rate, r, mix=0.5):
    n = len(x)
    mod = base_ms + depth_ms * (0.5 + 0.5 * np.sin(TAU * rate * tvec(n) + r.uniform(0, TAU)))
    return (1 - mix) * x + mix * vdelay(x, mod * SR / 1000.0)


def speed(x, ratio):
    """Resample so playback is `ratio` times faster (pitch up, shorter). High quality polyphase."""
    if abs(ratio - 1.0) < 1e-6:
        return x.copy()
    fr = Fraction(ratio).limit_denominator(200)
    up, down = fr.denominator, fr.numerator
    return sps.resample_poly(x, up, down, axis=0)


def varispeed(x, rate_curve):
    """Time-varying playback rate (tape-style): rate_curve per output sample. Linear interp read."""
    pos = np.cumsum(rate_curve)
    pos = pos[pos < len(x) - 1]
    return np.interp(pos, np.arange(len(x)), x)


# ----------------------------------------------------------------------------- nonlinearities
def sat(x, drive=1.0, asym=0.0):
    """tanh saturation with optional asymmetry (even harmonics); roughly unity small-signal gain."""
    y = np.tanh(drive * x + asym) - np.tanh(asym)
    return y / max(drive * (1 - np.tanh(asym) ** 2), 1e-9)


def softclip(x, ceiling=1.0):
    return ceiling * np.tanh(x / ceiling)


def fold(x, amount):
    return np.sin(x * amount * np.pi / 2)


# ----------------------------------------------------------------------------- oscillators
def phase_from_freq(f):
    """f: per-sample frequency (Hz) array → phase in cycles (float)."""
    return np.cumsum(f) / SR


def osc_sine(f, ph0=0.0):
    return np.sin(TAU * phase_from_freq(np.asarray(f, float)) + ph0)


def osc_saw_blep(f, ph0=0.0):
    """Band-limited-ish sawtooth via polyBLEP. f: per-sample freq array."""
    f = np.asarray(f, float)
    dt = f / SR
    p = (np.cumsum(dt) + ph0) % 1.0
    y = 2 * p - 1
    # polyBLEP correction near discontinuity
    m1 = p < dt
    t = p[m1] / dt[m1]
    y[m1] -= t + t - t * t - 1
    m2 = p > 1 - dt
    t = (p[m2] - 1) / dt[m2]
    y[m2] -= t * t + t + t + 1
    return y


def osc_square_blep(f, duty=0.5, ph0=0.0):
    f = np.asarray(f, float)
    return 0.5 * (osc_saw_blep(f, ph0) - osc_saw_blep(f, ph0 + duty))


def additive(f0, partials, n, ph=None):
    """Harmonic/inharmonic additive: partials = list of (ratio, amp). f0 scalar or per-sample array."""
    f0 = np.broadcast_to(np.asarray(f0, float), (n,))
    base = phase_from_freq(f0)
    out = np.zeros(n)
    for k, (ratio, amp) in enumerate(partials):
        if amp == 0:
            continue
        p0 = 0.0 if ph is None else ph[k]
        fk = f0 * ratio
        ok = fk < SR * 0.45
        out += amp * np.sin(TAU * base * ratio + p0) * ok
    return out


# ----------------------------------------------------------------------------- modal synthesis
def modes_ir(freqs, t60s, amps, n, phases=None):
    """Sum of exponentially decaying sinusoids (impulse response of a modal resonator bank)."""
    out = np.zeros(n)
    t = tvec(n)
    for k, (f, T, a) in enumerate(zip(freqs, t60s, amps)):
        if f <= 0 or f >= 0.46 * SR or a == 0 or T <= 0:
            continue
        m = min(n, int(T * 2.0 * SR) + 1)
        ph = 0.0 if phases is None else phases[k]
        out[:m] += a * np.exp(-LN1000 * t[:m] / T) * np.sin(TAU * f * t[:m] + ph)
    return out


def contact_pulse(tau):
    """Half-sine contact force pulse of duration tau seconds, unit area (hardness control)."""
    m = max(1, int(round(tau * SR)))
    p = np.sin(np.pi * (np.arange(m) + 0.5) / m)
    return p / p.sum()


def excite(ir, exc):
    return sps.fftconvolve(exc, ir)[:len(ir) + len(exc) - 1]


def resonator_bank(x, freqs, t60s, gains):
    """Drive a bank of 2-pole resonators with signal x (unit-amplitude impulse response per mode)."""
    y = np.zeros(len(x))
    for f, T, g in zip(freqs, t60s, gains):
        if f <= 0 or f >= 0.46 * SR or g == 0:
            continue
        r = np.exp(-LN1000 / (max(T, 1e-4) * SR))
        w = TAU * f / SR
        y += sps.lfilter([g * np.sin(w)], [1.0, -2 * r * np.cos(w), r * r], x)
    return y


def decay_law(freqs, t60_ref, f_ref=1000.0, alpha=0.6, tmin=0.005, tmax=60.0):
    f = np.asarray(freqs, float)
    return np.clip(t60_ref * (f_ref / np.maximum(f, 1.0)) ** alpha, tmin, tmax)


def plate_modes(f11, count, r, aspect=1.43, jitter=0.015, fmax=18000.0):
    """Simply-supported rectangular plate mode frequencies (dense, inharmonic)."""
    fs = []
    for m in range(1, 40):
        for k in range(1, 40):
            v = (m * m + (k * k) / (aspect * aspect)) / (1 + 1 / (aspect * aspect))
            fs.append(v)
    fs = np.unique(np.round(np.array(fs), 6)) * f11
    fs = fs[fs < fmax][:count]
    return fs * (1 + jitter * r.standard_normal(len(fs)))


BEAM_RATIOS = np.array([1.0, 2.7565, 5.4039, 8.9330, 13.3443, 18.6379, 24.8156, 31.8746, 39.8160, 48.6390])


def beam_modes(f1, count=8, r=None, jitter=0.0):
    fs = f1 * BEAM_RATIOS[:count]
    if r is not None and jitter:
        fs = fs * (1 + jitter * r.standard_normal(len(fs)))
    return fs


def tube_modes(f1, count, r=None, jitter=0.01, stretch=1.0):
    """Cylindrical shell / pipe-like: near-harmonic with stretch (stiffness)."""
    k = np.arange(1, count + 1)
    fs = f1 * k ** stretch
    if r is not None:
        fs = fs * (1 + jitter * r.standard_normal(count))
    return fs


def clustered_modes(centers, per, spread, r):
    """Clusters of slightly detuned modes (e.g. many similar bars in a grating panel)."""
    out = []
    for c in centers:
        for _ in range(per):
            out.append(c * (1 + spread * r.standard_normal()))
    return np.array(out)


# ----------------------------------------------------------------------------- glottal voice source
def glottal(f0, r, oq=0.6, skew=0.7, jitter=0.01, shimmer=0.04, sub=0.0, os=2, return_flow=False):
    """Rosenberg-style glottal flow-derivative pulse train.

    f0: per-sample fundamental (Hz) at SR. jitter: relative f0 perturbation (cycle-rate noise).
    shimmer: relative per-cycle amplitude noise. sub: alternate-cycle amplitude modulation depth
    (period doubling / subharmonic roughness). oq may be scalar or per-sample array (open quotient).
    """
    n = len(f0)
    m = n * os
    x = np.arange(m) / os
    f = np.interp(x, np.arange(n), f0)
    fmean = float(np.mean(f0))
    if jitter:
        # cycle-rate jitter: random values at ~f0 rate, linearly interpolated
        k = int(np.ceil(m / (SR * os) * fmean)) + 4
        pts = r.standard_normal(k)
        jx = np.linspace(0, k - 2, m)
        jn = np.interp(jx, np.arange(k), pts)
        f = f * (1.0 + jitter * jn)
    ph = np.cumsum(f) / (SR * os)
    cyc = np.floor(ph).astype(np.int64)
    p = ph - cyc
    oqa = np.interp(x, np.arange(n), np.broadcast_to(np.asarray(oq, float), (n,)))
    tp = oqa * skew
    tc = np.maximum(oqa - tp, 1e-3)
    d = np.where(p < tp, (np.pi / (2 * tp)) * np.sin(np.pi * p / tp),
                 np.where(p < oqa, -(np.pi / (2 * tc)) * np.sin(0.5 * np.pi * (p - tp) / tc), 0.0))
    flow = np.where(p < tp, 0.5 * (1 - np.cos(np.pi * p / tp)),
                    np.where(p < oqa, np.cos(0.5 * np.pi * (p - tp) / tc), 0.0))
    ncyc = int(cyc[-1]) + 2
    amp = 1.0 + shimmer * r.standard_normal(ncyc)
    if np.ndim(sub) == 0:
        amp = amp * (1.0 + sub * np.where(np.arange(ncyc) % 2 == 0, 1.0, -1.0))
        a = amp[cyc]
    else:
        subc = np.interp(x, np.arange(n), np.asarray(sub, float))
        a = amp[cyc] * (1.0 + subc * np.where(cyc % 2 == 0, 1.0, -1.0))
    d = d * a / 10.0
    flow = flow * a
    if os > 1:
        d = sps.resample_poly(d, 1, os)[:n]
        flow = sps.resample_poly(flow, 1, os)[:n]
    return (d, flow) if return_flow else d


VOWELS = {  # adult male formants F1..F5 (Hz)
    'a': [730, 1090, 2440, 3400, 4300],
    'ae': [660, 1720, 2410, 3400, 4300],
    'e': [530, 1840, 2480, 3450, 4350],
    'i': [270, 2290, 3010, 3600, 4400],
    'o': [570, 840, 2410, 3300, 4200],
    'u': [300, 870, 2240, 3300, 4200],
    'uh': [640, 1190, 2390, 3350, 4300],
    'er': [490, 1350, 1690, 3300, 4200],
    'ng': [280, 1500, 2300, 3300, 4200],
    'h': [600, 1400, 2600, 3500, 4400],
}
VOWEL_BW = [80, 100, 140, 220, 300]


def vowel_track(seq, n, scale=1.0, bw_scale=1.0, shape='smooth'):
    """seq: list of (time_s, vowel_name or [F1..F5]). Returns F [5, T_samples], B [5, T_samples] per-sample."""
    F = np.zeros((5, n))
    for k in range(5):
        pts = []
        for t, v in seq:
            fv = VOWELS[v] if isinstance(v, str) else v
            pts.append((t, fv[k] * scale))
        F[k] = curve(pts, n, shape)
    B = np.array([np.full(n, b * bw_scale) for b in VOWEL_BW])
    return F, B


def formant_filter(x, F, B, nfft=1024, hop=128):
    """Apply time-varying cascade formant filter. F, B: [K, n] per-sample tracks."""
    n = len(x)

    def g(freqs, times):
        idx = np.clip((times * SR).astype(int), 0, n - 1)
        return formant_gain(freqs, F[:, idx], B[:, idx])
    return stft_apply(x, g, nfft=nfft, hop=hop)


# ----------------------------------------------------------------------------- liquids
def bubble(f0, r=None, amp=1.0, rise=0.1, dur=None, damp_scale=1.0):
    """Van den Doel bubble: damped sinusoid with rising pitch. f0 = Minnaert frequency (Hz)."""
    d = (0.043 * f0 + 0.0014 * f0 ** 1.5) * damp_scale
    if dur is None:
        dur = min(1.5, 13.0 / d)
    n = N(dur)
    t = tvec(n)
    f = np.minimum(f0 * (1.0 + rise * d * t), 0.45 * SR)
    ph = TAU * (np.cumsum(f) - f[0]) / SR
    y = amp * np.sin(ph) * np.exp(-d * t)
    k = min(n, 32)
    y[-k:] *= np.linspace(1, 0, k)
    return y


def bubbles(dur, rate, fmin, fmax, r, amp=1.0, rise=0.1, density_curve=None, wrap=False, damp_scale=1.0):
    """Poisson bubble population (log-uniform sizes; bigger bubbles louder)."""
    n = N(dur)
    out = np.zeros(n)
    count = r.poisson(rate * dur)
    for _ in range(count):
        t0 = r.uniform(0, dur)
        if density_curve is not None and r.uniform() > density_curve(t0 / dur):
            continue
        f0 = np.exp(r.uniform(np.log(fmin), np.log(fmax)))
        a = amp * (fmin / f0) ** 0.5 * r.uniform(0.3, 1.0)
        place(out, bubble(f0, amp=a, rise=rise * r.uniform(0.5, 1.5), damp_scale=damp_scale), t0, wrap=wrap)
    return out


# ----------------------------------------------------------------------------- stereo helpers
def decorrelate(x, r, ms=12.0, taps=24):
    """Cheap decorrelation: sparse random FIR (diffuse echo cluster) mixed with direct."""
    m = N(ms / 1000.0)
    h = np.zeros(m)
    h[0] = 1.0
    pos = r.integers(1, m, taps)
    h[pos] += r.standard_normal(taps) * 0.35 * np.exp(-pos / m * 2.0)
    return sps.fftconvolve(x, h)[:len(x)]


def widen(x_mono, r, width=1.0, ms=12.0):
    l = decorrelate(x_mono, r, ms)
    rr = decorrelate(x_mono, r, ms)
    mid = 0.5 * (l + rr)
    side = 0.5 * (l - rr) * width
    return stereo(mid + side, mid - side)


def pan(x, p):
    """Equal-power pan of mono x, p in [-1, 1]."""
    a = (p + 1) * np.pi / 4
    return stereo(x * np.cos(a), x * np.sin(a))


# ----------------------------------------------------------------------------- loudness / normalization
def peak(x):
    return float(np.max(np.abs(x))) if len(x) else 0.0


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2))) if len(x) else 0.0


_KW_B1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
_KW_A1 = [1.0, -1.69065929318241, 0.73248077421585]
_KW_B2 = [1.0, -2.0, 1.0]
_KW_A2 = [1.0, -1.99004745483398, 0.99007225036621]


def _kweight(x):
    y = sps.lfilter(_KW_B1, _KW_A1, x, axis=0)
    return sps.lfilter(_KW_B2, _KW_A2, y, axis=0)


def loudness(x):
    """Return (momentary_max_LUFS, integrated_LUFS) per ITU-R BS.1770 (approximate, 48 kHz)."""
    y = _kweight(x)
    if y.ndim == 1:
        y = y[:, None]
    p = (y ** 2).sum(axis=1)
    w = N(0.4)
    hop = N(0.1)
    if len(p) < w:
        p = np.pad(p, (0, w - len(p)))
    cs = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, len(p) - w + 1, hop)
    ms = (cs[starts + w] - cs[starts]) / w
    lk = -0.691 + 10 * np.log10(np.maximum(ms, 1e-20))
    mmax = float(lk.max())
    g = ms[lk > -70]
    if len(g) == 0:
        return mmax, -100.0
    li = -0.691 + 10 * np.log10(g.mean())
    g2 = ms[lk > li - 10]
    integ = -0.691 + 10 * np.log10(max(g2.mean(), 1e-20)) if len(g2) else li
    return mmax, float(integ)


def normalize_peak(x, target_db=-1.0):
    p = peak(x)
    return x if p <= 0 else x * (undb(target_db) / p)


def limit(x, ceiling_db=-1.0, knee_db=4.0):
    """Gentle soft limiter: samples above (ceiling-knee) are tanh-compressed toward the ceiling."""
    c = undb(ceiling_db)
    k = undb(ceiling_db - knee_db)
    a = np.abs(x)
    over = a > k
    if not np.any(over):
        return x
    y = x.copy()
    span = c - k
    y[over] = np.sign(x[over]) * (k + span * np.tanh((a[over] - k) / span))
    return y


def periodic_process(fn, *arrays, reps=2):
    """Run a causal (IIR / time-varying) process on periodic inputs and return the steady-state period:
    the inputs are tiled `reps` times and the last period is kept, so the output loops seamlessly."""
    n = len(arrays[0])
    tiled = [np.concatenate([a] * reps, axis=0) if np.ndim(a) else a for a in arrays]
    y = fn(*tiled)
    return y[(reps - 1) * n:reps * n]
