"""Analysis + visual inspection helpers: log-frequency spectrograms, waveforms, contact sheets, stats.
Rendered with numpy + Pillow (no matplotlib)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal as sps

from .dsp import SR, mono, loudness, peak, rms, db

_CMAP = np.array([(0, 0, 4), (28, 16, 68), (79, 18, 123), (129, 37, 129), (181, 54, 122), (229, 80, 100),
                  (251, 135, 97), (254, 194, 135), (252, 253, 191)], float)

try:
    _FONT = ImageFont.load_default(size=11)
except TypeError:  # older Pillow
    _FONT = ImageFont.load_default()


def _cmap(v):
    v = np.clip(v, 0, 1) * (len(_CMAP) - 1)
    i = np.clip(np.floor(v).astype(int), 0, len(_CMAP) - 2)
    w = (v - i)[..., None]
    return (_CMAP[i] * (1 - w) + _CMAP[i + 1] * w).astype(np.uint8)


def spec_image(x, w=560, h=170, fmin=20.0, fmax=24000.0, rng_db=90.0, t_range=None):
    x = mono(np.asarray(x, float))
    n = len(x)
    if t_range is not None:
        a, b = int(t_range[0] * SR), int(t_range[1] * SR)
        x = x[max(a, 0):min(b, n)]
        n = len(x)
    dur = n / SR
    nfft = 1024 if dur < 1.5 else (2048 if dur < 6 else 4096)
    hop = max(16, int((n - nfft) / max(w - 1, 1))) if n > nfft else 16
    if n < nfft:
        x = np.pad(x, (0, nfft - n))
    f, t, Z = sps.stft(x, fs=SR, window='hann', nperseg=nfft, noverlap=max(0, nfft - hop), boundary='zeros',
                       padded=True)
    S = 20 * np.log10(np.abs(Z) + 1e-10)
    top = S.max()
    S = np.clip((S - (top - rng_db)) / rng_db, 0, 1)
    # resample columns to w, rows to log-frequency h
    cols = np.linspace(0, S.shape[1] - 1, w)
    S = np.array([np.interp(cols, np.arange(S.shape[1]), row) for row in S])
    rows_f = fmin * (fmax / fmin) ** (1 - np.arange(h) / (h - 1))
    img = np.array([np.interp(rows_f, f, S[:, c]) for c in range(w)]).T
    rgb = _cmap(img)
    im = Image.fromarray(rgb, 'RGB')
    d = ImageDraw.Draw(im)
    for gf, lab in ((100, '100'), (1000, '1k'), (10000, '10k')):
        y = int((1 - np.log(gf / fmin) / np.log(fmax / fmin)) * (h - 1))
        d.line([(0, y), (w, y)], fill=(70, 70, 90))
        d.text((2, y - 12), lab, fill=(160, 160, 190), font=_FONT)
    return im


def wave_image(x, w=560, h=50):
    x = np.asarray(x, float)
    chans = [x] if x.ndim == 1 else [x[:, 0], x[:, 1]]
    im = Image.new('RGB', (w, h * len(chans)), (12, 12, 16))
    d = ImageDraw.Draw(im)
    for ci, c in enumerate(chans):
        n = len(c)
        y0 = ci * h
        mid = y0 + h // 2
        d.line([(0, mid), (w, mid)], fill=(40, 40, 50))
        edges = np.linspace(0, n, w + 1).astype(int)
        for i in range(w):
            seg = c[edges[i]:max(edges[i + 1], edges[i] + 1)]
            if len(seg) == 0:
                continue
            lo, hi = seg.min(), seg.max()
            col = (230, 60, 60) if max(abs(lo), abs(hi)) >= 0.999 else (120, 200, 160)
            d.line([(i, mid - hi * (h / 2 - 1)), (i, mid - lo * (h / 2 - 1))], fill=col)
    return im


def stats(x, loop=False):
    m = mono(x)
    s = {
        'peak_db': round(float(db(peak(x))), 2),
        'rms_db': round(float(db(rms(x))), 2),
        'dc': round(float(np.mean(m)), 6),
        'clip': int(np.sum(np.abs(x) >= 0.999)),
        'dur': round(len(x) / SR, 3),
    }
    lm, li = loudness(x)
    s['lufs_m'] = round(lm, 2)
    s['lufs_i'] = round(li, 2)
    if len(m) > 256:
        X = np.abs(np.fft.rfft(m * np.hanning(len(m))))
        f = np.fft.rfftfreq(len(m), 1 / SR)
        s['centroid'] = int(np.sum(f * X) / (np.sum(X) + 1e-12))
    if loop:
        s['seam'] = round(loop_seam(x), 3)
    return s


def loop_seam(x):
    """Ratio of |2nd difference| at the wrap point vs. the 99.9th percentile elsewhere (<~1 means clean)."""
    m = mono(x)
    k = 64
    joined = np.concatenate([m[-k:], m[:k]])
    d2 = np.abs(np.diff(joined, 2))
    ref = np.percentile(np.abs(np.diff(m, 2)), 99.9) + 1e-12
    return float(d2[k - 3:k + 1].max() / ref)


def sheet(entries, path, cols=2, w=560, hs=150, hw=40, title=None):
    """entries: list of (label, signal, info_str). Writes a PNG contact sheet."""
    tiles = []
    for label, x, info in entries:
        sp = spec_image(x, w, hs)
        wv = wave_image(x, w, hw if np.asarray(x).ndim == 1 else hw // 2 + 4)
        tile = Image.new('RGB', (w, 16 + sp.height + wv.height), (0, 0, 0))
        d = ImageDraw.Draw(tile)
        d.text((3, 2), f'{label}  {info}', fill=(230, 230, 230), font=_FONT)
        tile.paste(sp, (0, 16))
        tile.paste(wv, (0, 16 + sp.height))
        tiles.append(tile)
    if not tiles:
        return
    th = max(t.height for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    top = 18 if title else 0
    out = Image.new('RGB', (cols * (w + 6), top + rows * (th + 6)), (30, 30, 36))
    if title:
        ImageDraw.Draw(out).text((4, 3), title, fill=(255, 220, 120), font=_FONT)
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + 6), top + (i // cols) * (th + 6)))
    out.save(path)
