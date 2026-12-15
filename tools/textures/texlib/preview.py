"""Look-dev helpers: 2x2 tiling contact sheets, seam metrics, and a small numpy PBR renderer
(material ball + raking-light swatch) for fast iteration before checking in-engine."""
import os
import json
import math
import numpy as np
from PIL import Image
from .core import (F32, TEX_OUT, PREVIEW_OUT, MANIFEST, lin_to_srgb, srgb_to_lin, to_u8, downsample, log)


def load_set(name):
    with open(MANIFEST) as f:
        man = json.load(f)
    e = man['sets'][name]
    out = {'size_m': e.get('size_m', 1.0), 'name': name}
    def rd(rel):
        im = Image.open(os.path.join(TEX_OUT, rel))
        return np.asarray(im).astype(F32) / 255.0
    a = rd(e['albedo'])
    if a.shape[2] == 4:
        out['alpha'] = a[..., 3]
    out['albedo_srgb'] = a[..., :3]
    out['albedo'] = srgb_to_lin(a[..., :3]) if name != 'wear_masks' else a[..., :3]
    if 'normal' in e:
        nm = rd(e['normal'])[..., :3] * 2 - 1
        out['normal'] = nm / np.linalg.norm(nm, axis=-1, keepdims=True)
    if 'orm' in e:
        out['orm'] = rd(e['orm'])[..., :3]
    if 'height' in e:
        out['height'] = rd(e['height'])[..., 0]
    return out


def seam_report(img):
    """Ratio of wrap-boundary discontinuity vs interior neighbour differences (≈1 means seamless)."""
    a = img.astype(F32)
    if a.ndim == 2:
        a = a[..., None]
    # reference: interior 16-px block boundaries (lossy WebP quantises blocks independently)
    n0, n1 = a.shape[:2]
    bx = np.arange(16, n1, 16); by = np.arange(16, n0, 16)
    inner_x = np.abs(a[:, bx] - a[:, bx - 1]).mean()
    inner_y = np.abs(a[by, :] - a[by - 1, :]).mean()
    edge_x = np.abs(a[:, 0] - a[:, -1]).mean()
    edge_y = np.abs(a[0, :] - a[-1, :]).mean()
    return edge_x / (inner_x + 1e-9), edge_y / (inner_y + 1e-9)


def tile2(img):
    return np.concatenate([np.concatenate([img, img], 1)] * 2, 0)


def _fit(img, size):
    """resample a float image to size x size (box filter for minification)."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    im = Image.fromarray(_u8(img))
    return np.asarray(im.resize((size, size), Image.BOX)).astype(F32) / 255.0


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------ shading
def _aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def _env(R, rough):
    """Simple studio environment: overhead light strips, soft horizon, dark floor (radiance)."""
    w = 0.03 + rough[..., None] * 0.45 if np.ndim(rough) else 0.03 + rough * 0.45
    ry = R[..., 1:2]
    rx = R[..., 0:1]
    sky = 0.06 + 0.25 * np.clip(ry, 0, 1)
    strip = np.exp(-((rx - 0.35) / (0.12 + w)) ** 2) * np.clip((ry - 0.2) / (0.3 + w), 0, 1)
    strip2 = np.exp(-((rx + 0.45) / (0.1 + w)) ** 2) * np.clip((ry - 0.4) / (0.3 + w), 0, 1)
    floor = 0.02 * np.clip(-ry, 0, 1)
    k = 1.0 / (1.0 + 6.0 * w)  # energy spread for blurrier lookups
    e = sky + (2.5 * strip + 1.8 * strip2) * k + floor
    return e * np.array([0.92, 0.97, 1.0], F32)


def _env_brdf(rough, NoV):
    c0 = np.array([-1, -0.0275, -0.572, 0.022], F32)
    c1 = np.array([1, 0.0425, 1.04, -0.04], F32)
    r = rough[..., None] * c0 + c1
    a004 = np.minimum(r[..., 0] * r[..., 0], np.exp2(-9.28 * NoV)) * r[..., 0] + r[..., 1]
    A = -1.04 * a004 + r[..., 2]
    B = 1.04 * a004 + r[..., 3]
    return A, B


def shade(N, V, P, albedo, rough, metal, ao, lights, env_k=1.0):
    """N,V: (...,3) unit; P: (...,3) positions (m); lights: list of (pos_or_dir, color(3), is_point)."""
    rough = np.clip(rough, 0.03, 1.0)
    a = rough * rough
    a2 = a * a
    NoV = np.clip((N * V).sum(-1), 1e-4, 1)
    F0 = 0.04 * (1 - metal[..., None]) + albedo * metal[..., None]
    diff_col = albedo * (1 - metal[..., None])
    out = np.zeros(N.shape, F32)
    k = a / 2
    for L, col, point in lights:
        if point:
            Ld = L - P
            dist2 = (Ld * Ld).sum(-1, keepdims=True)
            Ld = Ld / np.sqrt(dist2)
            att = 1.0 / dist2
        else:
            Ld = np.broadcast_to(np.asarray(L, F32) / np.linalg.norm(L), N.shape)
            att = 1.0
        H = Ld + V
        H = H / np.linalg.norm(H, axis=-1, keepdims=True)
        NoL = np.clip((N * Ld).sum(-1), 0, 1)
        NoH = np.clip((N * H).sum(-1), 0, 1)
        VoH = np.clip((V * H).sum(-1), 0, 1)
        D = a2 / (math.pi * (NoH * NoH * (a2 - 1) + 1) ** 2)
        G = (NoL / (NoL * (1 - k) + k)) * (NoV / (NoV * (1 - k) + k))
        Fr = F0 + (1 - F0) * ((1 - VoH) ** 5)[..., None]
        spec = Fr * (D * G / (4 * NoL * NoV + 1e-4))[..., None]
        dif = (1 - Fr) * diff_col / math.pi
        out += (dif + spec) * (np.asarray(col, F32) * NoL[..., None]) * att
    # environment (split-sum approx)
    R = 2 * (N * V).sum(-1, keepdims=True) * N - V
    A, B = _env_brdf(rough, NoV)
    spec_env = _env(R, rough) * (F0 * A[..., None] + B[..., None])
    irr = (0.05 + 0.2 * np.clip(N[..., 1:2] * 0.5 + 0.5, 0, 1)) * np.array([0.9, 0.97, 1.0], F32)
    out += (spec_env + diff_col * irr) * ao[..., None] * env_k
    return out


def _sample(tex, u, v):
    """bilinear wrap sampling; u,v in tile units (three.js flipY: v=1 at image top)."""
    n0, n1 = tex.shape[:2]
    x = (u % 1.0) * n1 - 0.5
    y = ((1.0 - v) % 1.0) * n0 - 0.5
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(F32); fy = (y - y0).astype(F32)
    if tex.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]
    x0m = x0 % n1; x1m = (x0 + 1) % n1; y0m = y0 % n0; y1m = (y0 + 1) % n0
    t = (tex[y0m, x0m] * (1 - fx) + tex[y0m, x1m] * fx) * (1 - fy) + (tex[y1m, x0m] * (1 - fx) + tex[y1m, x1m] * fx) * fy
    return t


def _maps_at(S, u, v, tint, rough_map=None):
    alb = _sample(S['albedo'], u, v) * np.asarray(tint, F32)
    if 'normal' in S:
        nm = _sample(S['normal'], u, v)
    else:
        nm = np.zeros(u.shape + (3,), F32); nm[..., 2] = 1
    if 'orm' in S:
        orm = _sample(S['orm'], u, v)
        ao, rough, metal = orm[..., 0], orm[..., 1], orm[..., 2]
    else:
        ao = np.ones(u.shape, F32); rough = np.full(u.shape, 0.5, F32); metal = np.zeros(u.shape, F32)
    if rough_map is not None:
        rough = rough_map[0] + (rough_map[1] - rough_map[0]) * rough
    alpha = _sample(S['alpha'], u, v) if 'alpha' in S else None
    return alb, nm, ao, rough, metal, alpha


def render_ball(S, res=360, tint=(1, 1, 1), radius=0.32, bg=0.015):
    """Material ball with the engine's test-scene UV layout (2 m around, 1 m pole to pole)."""
    ys, xs = np.mgrid[0:res, 0:res].astype(F32)
    px = (xs + 0.5) / res * 2.2 - 1.1
    py = 1.1 - (ys + 0.5) / res * 2.2
    rr = px * px + py * py
    inside = rr < 1.0
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    N = np.stack([px, py, nz], -1)
    theta = np.arccos(np.clip(py, -1, 1))
    phi = np.arctan2(px, nz)
    u = (phi / (2 * math.pi) + 0.5) * 2.0 / S['size_m']
    v = (1 - theta / math.pi) * 1.0 / S['size_m']
    alb, nm, ao, rough, metal, alpha = _maps_at(S, u, v, tint)
    T = np.stack([np.cos(phi), np.zeros_like(phi), -np.sin(phi)], -1)
    B = np.stack([-np.sin(phi) * np.cos(theta), np.sin(theta), -np.cos(phi) * np.cos(theta)], -1)
    Np = T * nm[..., 0:1] + B * nm[..., 1:2] + N * nm[..., 2:3]
    Np /= np.linalg.norm(Np, axis=-1, keepdims=True) + 1e-9
    V = np.broadcast_to(np.array([0, 0, 1], F32), N.shape)
    P = N * radius
    lights = [(np.array([-0.55, 0.75, 0.55], F32), (2.6, 2.7, 2.9), False),
              (np.array([0.8, 0.35, -0.4], F32), (1.6, 1.8, 2.1), False),
              (np.array([0.5, -0.2, 0.9], F32), (0.35, 0.4, 0.38), False)]
    col = shade(Np, V, P, alb, rough, metal, ao, lights)
    col = _aces(col * 1.1)
    out = lin_to_srgb(col)
    if alpha is not None:
        inside = inside & (alpha > 0.5)
    out[~inside] = bg
    return out


def render_swatch(S, tiles=2, res=1024, tint=(1, 1, 1), light='rake'):
    """Top-down flat swatch of tiles x tiles texture tiles, lit by a raking light + overhead point light."""
    ys, xs = np.mgrid[0:res, 0:res].astype(F32)
    u = (xs + 0.5) / res * tiles
    v = tiles - (ys + 0.5) / res * tiles
    alb, nm, ao, rough, metal, alpha = _maps_at(S, u, v, tint)
    sz = S['size_m'] * tiles
    P = np.stack([u * S['size_m'], v * S['size_m'], np.zeros_like(u)], -1)
    V = np.broadcast_to(np.array([0, 0, 1], F32), nm.shape)
    if light == 'rake':
        lights = [(np.array([-1.0, 0.35, 0.42], F32), (2.4, 2.4, 2.5), False),
                  (np.array([sz * 0.62, sz * 0.58, sz * 0.55], F32), (sz * sz * 1.4,) * 3, True)]
    else:
        lights = [(np.array([sz * 0.5, sz * 0.5, sz * 0.7], F32), (sz * sz * 2.0,) * 3, True)]
    col = shade(nm, V, P, alb, rough, metal, ao, lights, env_k=0.7)
    col = lin_to_srgb(_aces(col * 1.2))
    if alpha is not None:
        col = col * alpha[..., None] + 0.02 * (1 - alpha[..., None])
    return col


# -------------------------------------------------------------------------------- contact sheet
def _label(img_u8, text):
    """Tiny procedural 3x5 pixel font label (no font files)."""
    glyphs = {
        'A': '010101111101101', 'B': '110101110101110', 'C': '011100100100011', 'D': '110101101101110',
        'E': '111100110100111', 'F': '111100110100100', 'G': '011100101101011', 'H': '101101111101101',
        'I': '111010010010111', 'K': '101101110101101', 'L': '100100100100111', 'M': '101111111101101',
        'N': '110101101101101', 'O': '010101101101010', 'P': '110101110100100', 'R': '110101110101101',
        'S': '011100010001110', 'T': '111010010010010', 'U': '101101101101111', 'W': '101101111111101',
        'X': '101101010101101', 'Y': '101101010010010', 'Z': '111001010100111', '_': '000000000000111',
        ' ': '000000000000000', '2': '110001010100111', 'J': '001001001101010', 'V': '101101101101010',
        'Q': '010101101111011', '1': '010110010010111', '0': '111101101101111', '-': '000000111000000',
        '3': '111001011001111', '4': '101101111001001', '5': '111100111001111', '6': '111100111101111',
        '7': '111001010010010', '8': '111101111101111', '9': '111101111001111',
    }
    s = 3
    x0, y0 = 6, 6
    for ch in text.upper():
        g = glyphs.get(ch, glyphs[' '])
        for i, b in enumerate(g):
            if b == '1':
                r, c = divmod(i, 3)
                y = y0 + r * s; x = x0 + c * s
                img_u8[y:y + s, x:x + s] = 255
        x0 += 4 * s
    return img_u8


def contact_sheet(name, out_dir=PREVIEW_OUT, cell=768, tint=(1, 1, 1), ball_tint=None):
    """Writes previews/textures/<name>_sheet.png (2x2 tiled albedo / normal / ORM / height / lit swatch / ball)
    and <name>_seam.png (1:1 crop around the tile corner)."""
    S = load_set(name)
    n = S['albedo'].shape[0]
    panels = []
    alb = S['albedo_srgb']
    if 'alpha' in S:
        chk = ((np.indices(alb.shape[:2]).sum(0) // 16) % 2)[..., None] * 0.15 + 0.1
        alb = alb * S['alpha'][..., None] + chk * (1 - S['alpha'][..., None])
    panels.append(('albedo', _fit(tile2(alb), cell)))
    if 'normal' in S:
        panels.append(('normal', _fit(tile2(S['normal'] * 0.5 + 0.5), cell)))
    if 'orm' in S:
        o = S['orm']
        panels.append(('rough', _fit(tile2(np.repeat(o[..., 1:2], 3, -1)), cell)))
        panels.append(('metal', _fit(tile2(np.repeat(o[..., 2:3], 3, -1)), cell)))
        panels.append(('ao', _fit(tile2(np.repeat(o[..., 0:1], 3, -1)), cell)))
    if 'height' in S:
        panels.append(('height', _fit(tile2(np.repeat(S['height'][..., None], 3, -1)), cell)))
    panels.append(('lit', render_swatch(S, tiles=2, res=cell, tint=tint)))
    ball = render_ball(S, res=cell, tint=ball_tint or tint)
    panels.append(('ball', ball))
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, (lab, p) in enumerate(panels):
        r, c = divmod(i, cols)
        im = _u8(p[:cell, :cell])
        if im.shape[0] < cell or im.shape[1] < cell:
            im2 = np.zeros((cell, cell, 3), np.uint8); im2[:im.shape[0], :im.shape[1]] = im; im = im2
        im = _label(im.copy(), lab)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = im
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(sheet).save(os.path.join(out_dir, f'{name}_sheet.png'))
    # 1:1 crop around the corner where four tiles meet
    h = min(256, n // 2)
    t = tile2(S['albedo_srgb'])
    crop = t[n - h:n + h, n - h:n + h]
    tn = tile2(S['normal'] * 0.5 + 0.5)[n - h:n + h, n - h:n + h] if 'normal' in S else crop
    lit = render_swatch(S, tiles=2, res=2 * n, tint=tint)[n - h:n + h, n - h:n + h] if n <= 1024 else None
    parts = [crop, tn] + ([lit] if lit is not None else [])
    Image.fromarray(_u8(np.concatenate(parts, 1))).save(os.path.join(out_dir, f'{name}_seam.png'))
    rep = {}
    for k in ('albedo', 'normal', 'orm', 'height', 'alpha'):
        if k in S:
            rep[k] = tuple(round(x, 2) for x in seam_report(S[k]))
    log(name, 'seam ratios (x,y):', rep)
    return rep


def ball_grid(names, out, res=300, tints=None):
    imgs = []
    for nm in names:
        S = load_set(nm)
        t = (tints or {}).get(nm, (1, 1, 1))
        imgs.append(_label(_u8(render_ball(S, res=res, tint=t)), nm.replace('_', ' ')))
    cols = min(4, len(imgs))
    rows = (len(imgs) + cols - 1) // cols
    sheet = np.zeros((rows * res, cols * res, 3), np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        sheet[r * res:(r + 1) * res, c * res:(c + 1) * res] = im
    Image.fromarray(sheet).save(out)


# ------------------------------------------------------------------------------------ decals / sprites
def _load_rgba(path):
    im = Image.open(path)
    im = im.convert('RGBA')
    return np.asarray(im).astype(np.float32) / 255.0


def _resize(a, w, h):
    chans = []
    for c in range(a.shape[2]):
        im = Image.fromarray(np.clip(a[..., c], 0, 1).astype(np.float32), 'F')
        chans.append(np.asarray(im.resize((w, h), Image.BOX), np.float32))
    return np.stack(chans, -1)


def decal_sheet(names=None, cell=320, cols=6):
    """previews/textures/decals_blood_sheet.png + decals_misc_sheet.png: every decal composited over a
    painted-wall grey, lit from the upper left (normal map), glossy where blood."""
    import json
    with open(MANIFEST) as f:
        m = json.load(f)
    allnames = list(m['decals'].keys())
    names = names or allnames
    groups = {'blood': [n for n in names if n.startswith('blood')], 'misc': [n for n in names if not n.startswith('blood')]}
    L = np.array([-0.45, 0.55, 0.70], np.float32)
    L /= np.linalg.norm(L)
    Hv = L + np.array([0, 0, 1], np.float32)
    Hv /= np.linalg.norm(Hv)
    for g, nl in groups.items():
        if not nl:
            continue
        rows = (len(nl) + cols - 1) // cols
        sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
        for i, nm in enumerate(nl):
            e = m['decals'][nm]
            A = _load_rgba(os.path.join(TEX_OUT, e['albedo']))
            N = _load_rgba(os.path.join(TEX_OUT, e['normal']))[..., :3]
            h, w = A.shape[:2]
            s = (cell - 8) / max(h, w)
            tw, th = max(1, int(round(w * s))), max(1, int(round(h * s)))
            A = _resize(A, tw, th)
            N = _resize(N, tw, th)
            a = A[..., 3:4]
            dec = srgb_to_lin(A[..., :3])
            nn = N * 2 - 1
            nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-6
            bg = np.array([0.075, 0.08, 0.077], np.float32) if g == 'blood' or 'stencil' in nm else np.array([0.20, 0.205, 0.20], np.float32)
            base = bg * (1 - a) + dec * a
            diff = np.clip((nn * L).sum(-1, keepdims=True), 0, 1)
            gloss = 0.85 if nm.startswith('blood') else 0.25
            spec = np.clip((nn * Hv).sum(-1, keepdims=True), 0, 1) ** (8 + 120 * gloss) * (0.08 + 1.2 * gloss)
            col = base * (0.15 + 1.0 * diff) + spec * a * 0.6 * (0.3 + 0.7 * gloss)
            col = lin_to_srgb(_aces(col * 1.3))
            img = np.zeros((cell, cell, 3), np.float32)
            oy, ox = (cell - th) // 2, (cell - tw) // 2
            img[oy:oy + th, ox:ox + tw] = col
            r, c = divmod(i, cols)
            sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = _label(_u8(img), nm.replace('_', ' ').replace('stencil ', 'st '))
        Image.fromarray(sheet).save(os.path.join(PREVIEW_OUT, f'decals_{g}_sheet.png'))


ADDITIVE = ('spark', 'glow', 'muzzle_flash', 'ember')


def sprite_sheet(cell=512):
    """previews/textures/sprites_sheet.png (all sprites, alpha ones over a dark checker, additive ones over
    black) + smoke_flipbook.png / steam_flipbook.png (full sheets at 1024 px)."""
    import json
    with open(MANIFEST) as f:
        m = json.load(f)
    names = list(m['sprites'].keys())
    tiles = []
    for nm in names:
        e = m['sprites'][nm]
        A = _load_rgba(os.path.join(TEX_OUT, e['file']))
        h, w = A.shape[:2]
        rgb = srgb_to_lin(A[..., :3])
        a = A[..., 3:4]
        if nm in ADDITIVE:
            col = rgb * a * 1.6
        else:
            chk = (((np.indices((h, w)).sum(0) // max(8, h // 32)) % 2) * 0.02 + 0.025)[..., None]
            col = rgb * a + chk * (1 - a)
        col = lin_to_srgb(_aces(col * 1.2))
        if nm in ('smoke', 'steam'):
            s = 1024 / max(h, w)
            big = _resize(col, int(w * s), int(h * s))
            Image.fromarray(_label(_u8(big), nm)).save(os.path.join(PREVIEW_OUT, f'{nm}_flipbook.png'))
        s = (cell - 8) / max(h, w)
        tw, th = max(1, int(round(w * s))), max(1, int(round(h * s)))
        small = _resize(col, tw, th)
        img = np.zeros((cell, cell, 3), np.float32)
        oy, ox = (cell - th) // 2, (cell - tw) // 2
        img[oy:oy + th, ox:ox + tw] = small
        tiles.append(_label(_u8(img), nm.replace('_', ' ')))
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, t in enumerate(tiles):
        r_, c_ = divmod(i, cols)
        sheet[r_ * cell:(r_ + 1) * cell, c_ * cell:(c_ + 1) * cell] = t
    Image.fromarray(sheet).save(os.path.join(PREVIEW_OUT, 'sprites_sheet.png'))
