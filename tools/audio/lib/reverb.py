"""Synthesized room impulse responses (stereo) + offline convolution helpers.

IR model (per channel):
  * early reflections from a shoebox image-source model (two ears 18 cm apart), per-order HF loss;
  * a stochastic late tail: white noise split into complementary octave bands, each band with its own
    exponential decay (frequency-dependent T60), faded in over the mixing time;
  * optional flutter echo trains (parallel hard walls) with per-band decay;
  * optional metallic resonances (box room modes + structural panel modes) as long decaying sinusoids.
The result is normalized to unit energy (sum h^2 == 1 averaged over channels) so convolver send gains
are meaningful (ConvolverNode.normalize = false at runtime).
"""
import numpy as np
from scipy import signal as sps

from .dsp import SR, N, LN1000, TAU, tvec, smoothstep, lp, hp

BANDS = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])


def band_weights(f):
    """Complementary cos^2 octave weights over BANDS (sum to exactly 1 at every frequency)."""
    lf = np.log2(np.maximum(f, 1.0))
    lc = np.log2(BANDS)
    W = np.zeros((len(BANDS), len(f)))
    for i in range(len(BANDS)):
        u = lf - lc[i]
        w = np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * u) ** 2, 0.0)
        if i == 0:
            w = np.where(u <= 0, 1.0, w)
        if i == len(BANDS) - 1:
            w = np.where(u >= 0, 1.0, w)
        W[i] = w
    return W


def t60_per_band(spec):
    """spec: dict {freq: T60} → array over BANDS (log-interpolated)."""
    fs = np.array(sorted(spec))
    ts = np.array([spec[f] for f in fs])
    return np.exp(np.interp(np.log(BANDS), np.log(fs), np.log(ts)))


def image_sources(dims, src, rcv, beta=0.9, max_delay=0.08, c=343.0):
    """Shoebox image-source reflections: returns list of (delay_s, gain, order) for receiver rcv."""
    L = np.array(dims, float)
    s = np.array(src, float)
    r = np.array(rcv, float)
    nmax = np.ceil(max_delay * c / (2 * L)).astype(int) + 1
    out = []
    for ux in (0, 1):
        for lx in range(-nmax[0], nmax[0] + 1):
            x = (1 - 2 * ux) * s[0] + 2 * lx * L[0]
            ox = abs(2 * lx - ux)
            for uy in (0, 1):
                for ly in range(-nmax[1], nmax[1] + 1):
                    y = (1 - 2 * uy) * s[1] + 2 * ly * L[1]
                    oy = abs(2 * ly - uy)
                    for uz in (0, 1):
                        for lz in range(-nmax[2], nmax[2] + 1):
                            z = (1 - 2 * uz) * s[2] + 2 * lz * L[2]
                            oz = abs(2 * lz - uz)
                            order = ox + oy + oz
                            if order == 0:
                                continue  # direct sound handled by the dry path
                            d = np.sqrt((x - r[0]) ** 2 + (y - r[1]) ** 2 + (z - r[2]) ** 2)
                            t = d / c
                            if t > max_delay:
                                continue
                            out.append((t, (beta ** order) / max(d, 0.5), order))
    return out


def er_signal(n, refl, hf_loss=0.82, jitter_s=0.0, r=None, base_fc=16000.0):
    """Render reflections into an impulse train with order-dependent low-pass (HF absorption)."""
    out = np.zeros(n)
    by_order = {}
    for t, g, o in refl:
        if r is not None and jitter_s:
            t = t + r.uniform(-jitter_s, jitter_s)
        i = t * SR
        i0 = int(np.floor(i))
        fr = i - i0
        if i0 + 1 >= n or i0 < 0:
            continue
        a = by_order.setdefault(o, np.zeros(n))
        a[i0] += g * (1 - fr)
        a[i0 + 1] += g * fr
    for o, a in by_order.items():
        fc = max(base_fc * hf_loss ** o, 1500.0)
        out += lp(a, fc, 1) if fc < SR * 0.45 else a
    return out


def synth_ir(seed_rng, dur, t60, predelay=0.005, mix_time=0.03, dims=None, src=None, rcv=None,
             beta=0.9, er_max=0.08, er_level=1.0, tail_level=1.0, hf_loss=0.82,
             flutter=None, modes=None, lowcut=25.0, density_jitter=True):
    """Build a stereo IR (n, 2), unit energy.

    t60: dict {freq: seconds}. dims/src/rcv: shoebox geometry (m) for early reflections.
    flutter: list of dicts {period, t60 (dict or float), level, start, count}.
    modes: list of (freq, t60, level) metallic resonances (level relative to tail RMS at onset).
    """
    r = seed_rng
    n = N(dur)
    t = tvec(n)
    T = t60_per_band(t60)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    W = band_weights(f)
    chans = []
    # shared early reflection geometry, 2 ears
    ers = []
    if dims is not None:
        for ear in (-0.09, 0.09):
            rr = np.array(rcv, float) + np.array([ear, 0.0, 0.0])
            refl = image_sources(dims, src, rr, beta=beta, max_delay=er_max)
            ers.append(er_signal(n, [(a + predelay * 0.0, b, o) for a, b, o in refl], hf_loss=hf_loss, r=r,
                                 jitter_s=0.00008))
    onset = smoothstep(predelay, predelay + mix_time, t)
    for ch in range(2):
        X = np.fft.rfft(r.standard_normal(n))
        tail = np.zeros(n)
        for b in range(len(BANDS)):
            if W[b].max() == 0:
                continue
            nb = np.fft.irfft(X * W[b], n)
            tail += nb * np.exp(-LN1000 * np.maximum(t - predelay, 0.0) / T[b])
        if density_jitter:
            # slight amplitude graininess (sparser early tail, like real echo density build-up)
            dens = 1.0 + 0.5 * (1.0 - smoothstep(predelay, predelay + mix_time * 3, t)) * (r.random(n) ** 3 - 0.25)
            tail *= dens
        tail *= onset * tail_level
        h = tail
        # normalize the tail so that er/flutter/mode levels are relative to a unit-energy tail
        h = h / (np.sqrt(np.sum(h ** 2)) + 1e-20)
        tail_rms0 = np.sqrt(np.mean(h[N(predelay):N(predelay + mix_time * 2 + 0.01)] ** 2) + 1e-20)
        if ers:
            e = ers[ch]
            e = e / (np.sqrt(np.sum(e ** 2)) + 1e-20)
            h = h + e * er_level
        if flutter:
            for fl in flutter:
                h = h + _flutter(n, fl, r, W, T) * fl.get('level', 0.3)
        if modes:
            md = np.zeros(n)
            tt = np.maximum(t - predelay, 0.0)
            for (mf, mt, ml) in modes:
                ph = r.uniform(0, TAU)
                env = np.exp(-LN1000 * tt / mt) * smoothstep(predelay, predelay + mix_time * 1.5, t)
                md += ml * tail_rms0 * env * np.sin(TAU * mf * (1 + 0.0005 * (ch * 2 - 1)) * t + ph)
            h = h + md
        if lowcut:
            h = hp(h, lowcut, 2)
        chans.append(h)
    H = np.stack(chans, axis=1)
    H /= np.sqrt(np.mean(np.sum(H ** 2, axis=0))) + 1e-20
    return H


def _flutter(n, fl, r, W, Tband):
    period = fl['period']
    start = fl.get('start', period)
    count = fl.get('count', int(n / SR / period))
    t60 = fl.get('t60', 0.8)
    if isinstance(t60, dict):
        Tb = t60_per_band(t60)
    else:
        Tb = Tband * (t60 / max(Tband[5], 1e-3))
    imp = np.zeros(n)
    for k in range(count):
        tk = start + k * period * (1 + r.uniform(-0.004, 0.004))
        i = int(tk * SR)
        if i >= n - 1:
            break
        imp[i] += (1 if k % 2 == 0 else 0.92)
    X = np.fft.rfft(imp)
    t = tvec(n)
    out = np.zeros(n)
    for b in range(len(BANDS)):
        if W[b].max() == 0:
            continue
        nb = np.fft.irfft(X * W[b], n)
        out += nb * np.exp(-LN1000 * np.maximum(t - start, 0.0) / Tb[b])
    out /= np.sqrt(np.sum(out ** 2)) + 1e-20
    return out


def box_modes(dims, fmax=200.0, c=343.0):
    Lx, Ly, Lz = dims
    out = []
    for i in range(0, 12):
        for j in range(0, 12):
            for k in range(0, 12):
                if i == j == k == 0:
                    continue
                f = 0.5 * c * np.sqrt((i / Lx) ** 2 + (j / Ly) ** 2 + (k / Lz) ** 2)
                if f <= fmax:
                    nz = (i > 0) + (j > 0) + (k > 0)
                    out.append((f, nz))
    out.sort()
    return out


def convolve(x, ir, wet=0.3, dry=1.0):
    """Offline convolution: mono x with stereo IR → stereo; or mono IR → mono."""
    if ir.ndim == 2:
        if x.ndim == 1:
            y = np.stack([sps.fftconvolve(x, ir[:, c]) for c in range(2)], axis=1)
            d = np.stack([x, x], axis=1)
        else:
            y = np.stack([sps.fftconvolve(x[:, c], ir[:, c]) for c in range(2)], axis=1)
            d = x
    else:
        y = sps.fftconvolve(x, ir, axes=0) if x.ndim == 1 else np.stack([sps.fftconvolve(x[:, c], ir) for c in range(2)], 1)
        d = x
    out = wet * y
    out[:len(d)] += dry * d
    return out
