"""THRENODY engineer — helmet (welder-style, single visor band bisected by a vertical rib, temple lamps, jaw filters)
and life-support backpack with twin O2 cylinders and the 10-cell Vitae spine."""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix

import engineer_geo as G
from engineer_body import A
from engineer_armor import nz, PI

HC = np.array([0.0, 0.006, 1.752])     # helmet centre
HR = dict(a=0.120, bf=0.122, bb=0.132, ct=0.172, cb=0.165, n=2.35)


def shell_r(d):
    """Superellipsoid radius along unit directions d (N,3)."""
    a = HR['a']; b = np.where(d[:, 1] < 0, HR['bf'], HR['bb']); c = np.where(d[:, 2] > 0, HR['ct'], HR['cb'])
    n = HR['n']
    s = (np.abs(d[:, 0]) / a) ** n + (np.abs(d[:, 1]) / b) ** n + (np.abs(d[:, 2]) / c) ** n
    return s ** (-1.0 / n)


def shell_dir(az, el):
    return np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], -1)


def shell_mapper(offset=0.0):
    """u = azimuth * 0.12 (m), v = elevation * 0.15 (m) -> point on shell outer surface (+offset)."""
    def pos(UV):
        az = UV[:, 0] / 0.12; el = UV[:, 1] / 0.15
        d = shell_dir(az, el)
        return HC + d * (shell_r(d) + offset)[:, None]
    def mp(UV):
        UV = np.asarray(UV, float); e = 0.002
        p = pos(UV)
        pu = pos(UV + [e, 0]) - pos(UV - [e, 0]); pv = pos(UV + [0, e]) - pos(UV - [0, e])
        n = np.cross(pu, pv); n /= np.linalg.norm(n, axis=1, keepdims=True)
        s = np.sign(np.einsum('ij,ij->i', n, p - HC)); return p, n * s[:, None]
    return mp


# face plate surface: y(x, z)
def face_y(x, z):
    return -0.150 + 0.50 * np.abs(x) ** 1.05 + 2.6 * x * x + 0.55 * (z - 1.745) ** 2 + 0.05 * np.maximum(1.70 - z, 0)


def face_mapper(offset=0.0):
    def pos(UV):
        x = UV[:, 0]; z = UV[:, 1]
        return np.stack([x, face_y(x, z) - offset, z], 1)
    def mp(UV):
        UV = np.asarray(UV, float); e = 0.0015
        p = pos(UV)
        pu = pos(UV + [e, 0]) - pos(UV - [e, 0]); pv = pos(UV + [0, e]) - pos(UV - [0, e])
        n = np.cross(pu, pv); n /= np.linalg.norm(n, axis=1, keepdims=True)
        s = np.sign(-n[:, 1]); s[s == 0] = 1
        return p, n * s[:, None]
    return mp


def _orient(mapper, uv0, want_right, want_up):
    uv0 = np.asarray(uv0, float); e = 0.003
    p_u = mapper(np.array([uv0 + [e, 0], uv0 - [e, 0]]))[0]
    p_v = mapper(np.array([uv0 + [0, e], uv0 - [0, e]]))[0]
    J = np.stack([(p_u[0] - p_u[1]) / (2 * e), (p_v[0] - p_v[1]) / (2 * e)], 1)
    r = np.linalg.lstsq(J, np.asarray(want_right, float), rcond=None)[0]; r /= np.linalg.norm(r)
    up = np.array([-r[1], r[0]])
    if (J @ up) @ np.asarray(want_up, float) < 0: up = -up
    return r, up


def _inside_head(P):
    d = P - HC
    a = HR['a']; b = np.where(d[:, 1] < 0, HR['bf'], HR['bb']) - 0.004; c = np.where(d[:, 2] > 0, HR['ct'], HR['cb']) - 0.004
    n = HR['n']
    sh = (np.abs(d[:, 0]) / (a - 0.004)) ** n + (np.abs(d[:, 1]) / b) ** n + (np.abs(d[:, 2]) / c) ** n < 1.0
    nk = ((P[:, 0] ** 2 + (P[:, 1] - 0.018) ** 2) < 0.086 ** 2) & (P[:, 2] < 1.72)
    return sh | nk


def face_skirt(outline):
    """Cheek/chin return flange: closes the gap between the faceplate edge and the shell / neck ring."""
    O = G.resample_closed(np.asarray(outline, float), 52)
    x, z = O[:, 0] * 0.985, O[:, 1]
    zc = 1.74
    z = zc + (z - zc) * 0.985
    P0 = np.stack([x, face_y(x, z) + 0.003, z], 1)
    ts = np.zeros(len(P0))
    for i, p in enumerate(P0):
        for t in np.arange(0.0, 0.25, 0.002):
            if _inside_head((p + np.array([0, t, 0]))[None])[0]:
                ts[i] = t; break
        else:
            ts[i] = 0.12
    # smooth the depth along the loop so the flange edge is clean
    for _ in range(3):
        ts = 0.5 * ts + 0.25 * (np.roll(ts, 1) + np.roll(ts, -1))
    rows = [P0, P0 + np.stack([np.zeros(len(P0)), ts * 0.55, np.zeros(len(P0))], 1),
            P0 + np.stack([np.zeros(len(P0)), ts + 0.008, np.zeros(len(P0))], 1)]
    # pull the middle row slightly inward (toward the face centre) for a curved cheek
    c = np.array([0.0, -0.06, 1.74])
    rows[1] = rows[1] + (c - rows[1]) * np.array([0.04, 0.0, 0.04])
    V = np.vstack(rows); n = len(P0); faces = []
    for r in range(2):
        for j in range(n):
            a, b = r * n + j, r * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    o = G.mesh('face_skirt', V, faces, 'M_ArmorPlate', True, 'head')
    # outward orientation: normals should point away from the face centre axis
    me = o.data; me.update()
    pc = np.array(me.polygons[0].center); pn = np.array(me.polygons[0].normal)
    if pn @ (pc - np.array([0, pc[1], 1.74])) < 0: me.flip_normals()
    G.solidify(o, 0.005, offset=-1.0)
    return o


def build_helmet():
    objs = []
    bone = 'head'
    # ---------------- shell (back/top/sides), open at bottom
    naz, nel = 48, 14
    verts, faces = [], []
    azs = np.linspace(0, 2 * PI, naz, endpoint=False)
    for j in range(nel + 1):
        t = j / nel
        for az in azs:
            el0 = math.radians(-12 - 46 * (1 - math.cos(az)) / 2)
            el = el0 + (math.radians(89.0) - el0) * t
            d = shell_dir(np.array([az]), np.array([el]))
            verts.append(HC + d[0] * shell_r(d)[0])
    for j in range(nel):
        for i in range(naz):
            a, b = j * naz + i, j * naz + (i + 1) % naz
            faces.append((a, b, b + naz, a + naz))
    top = len(verts); verts.append(HC + np.array([0, 0, HR['ct']]))
    base = nel * naz
    for i in range(naz): faces.append((base + i, base + (i + 1) % naz, top))
    sh = G.mesh('helmet_shell', verts, faces, 'M_ArmorPlate', True, bone)
    pc = np.array(sh.data.polygons[0].center); pn = np.array(sh.data.polygons[0].normal)
    if pn @ (pc - HC) < 0: sh.data.flip_normals()      # outward normals -> solidify grows inward
    G.solidify(sh, 0.009, offset=-1.0)
    G.bevel_obj(sh, 0.002, 2, angle=35)
    objs.append(sh)
    # ---------------- crest (accent) along top centre
    sm = shell_mapper(0.0)
    co = G.outline_poly([(-0.016, 0.15 * math.radians(30)), (0.016, 0.15 * math.radians(30)),
                         (0.020, 0.15 * math.radians(150)), (-0.020, 0.15 * math.radians(150))], radius=0.006)
    # map v as elevation over the top: el in [30,150] deg -> use az=0 for el<90, az=pi for el>90 via reflection
    def crest_pos(UV):
        el = UV[:, 1] / 0.15
        az = np.where(el > PI / 2, PI, 0.0)
        el2 = np.where(el > PI / 2, PI - el, el)
        d = shell_dir(az, el2)
        side = np.cross(d, [0, 0, 1.0]); side[np.linalg.norm(side, axis=1) < 1e-6] = [1, 0, 0]
        p = HC + d * shell_r(d)[:, None]
        return p + np.array([1.0, 0, 0]) * UV[:, 0:1]
    def crest_map(UV):
        UV = np.asarray(UV, float); e = 0.002
        p = crest_pos(UV)
        pu = crest_pos(UV + [e, 0]) - crest_pos(UV - [e, 0]); pv = crest_pos(UV + [0, e]) - crest_pos(UV - [0, e])
        n = np.cross(pu, pv); n /= np.linalg.norm(n, axis=1, keepdims=True)
        s = np.sign(np.einsum('ij,ij->i', n, p - HC)); return p, n * s[:, None]
    crest = G.plate('helmet_crest', co, crest_map, thick=0.008, mat='M_ArmorPlate', bone=bone, n_out=64,
                    rings=(0, 0.5, 0.8, 0.92, 1.0), profile=lambda f, uv: 0.007 * (1 - f ** 2))
    objs.append(crest)
    v0, v1 = 0.15 * math.radians(36), 0.15 * math.radians(146)
    objs.append(G.decal('helmet_crest_paint', crest, crest_map, [[(-0.0085, v0), (0.0085, v0), (0.0085, v1),
                                                                   (-0.0085, v1)]],
                        mat='M_ArmorAccent', bone=bone, step=0.008))
    # rear neck-guard lames (layered over the lower back of the shell)
    for k, (e0, e1, off, a0, a1) in enumerate([(-55, -38, 0.002, 146, 214), (-42, -25, 0.010, 142, 218)]):
        lo = G.outline_poly([(0.12 * math.radians(a0), 0.15 * math.radians(e0)),
                             (0.12 * math.radians(a1), 0.15 * math.radians(e0)),
                             (0.12 * math.radians(a1 - 3), 0.15 * math.radians(e1)),
                             (0.12 * math.radians(a0 + 3), 0.15 * math.radians(e1))], radius=0.008)
        objs.append(G.plate(f'helmet_lame_{k}', lo, shell_mapper(off), thick=0.007, mat='M_ArmorPlate', bone=bone,
                            n_out=48, rings=(0, 0.6, 0.9, 1.0), rim_roll=0.0014))
    # ---- rear breakup: coronal rubber gasket seam, occipital plate + stencil, exhaust louvers, antenna stub
    pts = []
    for t in np.linspace(math.radians(-6), math.radians(186), 48):
        d = nz([math.cos(t), -0.25, math.sin(t)])
        pts.append(HC + d * (shell_r(d[None])[0] + 0.0012))
    seam = G.tube('helmet_seam', np.array(pts), 0.0052, sides=6, mat='M_Rubber', caps=True, scale_xy=(0.32, 1.0),
                  up=nz([1.0, -0.25, -0.1]))
    objs.append(G.set_bone(seam, bone))
    occ_map = shell_mapper(0.0015)
    # stepped (L-shaped) plate: the left half is lower than the right one, the step hides under the crest tail
    oo = G.outline_poly([(0.12 * math.radians(151), 0.15 * math.radians(-9)), (0.12 * math.radians(209), 0.15 * math.radians(-9)),
                         (0.12 * math.radians(205), 0.15 * math.radians(25)), (0.12 * math.radians(182), 0.15 * math.radians(25)),
                         (0.12 * math.radians(182), 0.15 * math.radians(11)), (0.12 * math.radians(153.5), 0.15 * math.radians(11))],
                        radius=0.010)
    occ = G.plate('helmet_occipital', oo, occ_map, thick=0.007, mat='M_ArmorPlate', bone=bone, n_out=60,
                  rings=(0, 0.55, 0.85, 0.95, 1.0), rim_roll=0.0014, groove=(0.78, 0.02, 0.0012),
                  profile=lambda f, uv: 0.003 * (1 - f ** 2))
    objs.append(occ)
    # The rear is deliberately asymmetric (no face read: no lamp pair, no centred vent under them, the plate is split):
    # the crest continues as a low rib down across the stepped occipital plate to the neck lames; unit ID on the right
    # half; one dim status lamp low on the right by the hose port; vertical-slot grille offset to the left, under the
    # short pane; one vent pad on the right; the antenna on the left.
    U = lambda az: 0.12 * math.radians(az)
    V = lambda el: 0.15 * math.radians(el)
    VC = lambda el: 0.15 * math.radians(180.0 - el)          # crest_map v for rear elevation el
    tail = G.outline_poly([(-0.0065, VC(33.0)), (0.0065, VC(33.0)), (0.0065, VC(-21.0)), (-0.0065, VC(-21.0))],
                          radius=0.003)
    objs.append(G.plate('helmet_crest_tail', tail, crest_map, thick=0.0135, mat='M_ArmorPlate', bone=bone, n_out=40,
                        rings=(0, 0.6, 0.9, 1.0), chamfer=0.0022))
    uvc = np.array([U(192.6), V(8.0)])
    r_, u_ = _orient(occ_map, uvc, (-1, 0, 0), (0, 0, 1))
    hgt = 0.0105; txt = '4-07'; wid = ((len(txt) - 1) * 0.86 + 0.62) * hgt
    objs.append(G.decal('helmet_stencil', occ, occ_map, G.stencil_quads(txt, uvc - r_ * wid / 2 - u_ * hgt / 2, hgt,
                                                                         right=r_, up=u_),
                        mat='M_ArmorAccent', bone=bone, step=0.005))
    # single status lamp, low on the right above the hose port: small recessed lens (dim visor glass) in a steel cup
    P_, N_ = shell_mapper(0.0)(np.array([[U(225.0), V(-21.0)]]))
    Ml = G.frame_matrix(P_[0] + N_[0] * 0.0004, x=(0, 0, 1), z=N_[0])
    objs.append(G.lathe('helmet_rlamp_bezel', [(0.0048, -0.0012), (0.0048, 0.0018), (0.0042, 0.0033), (0.0030, 0.0033),
                                               (0.0026, 0.0016)], seg=12, mat='M_ArmorMetal', M=Ml, bone=bone,
                        cap0=False, cap1=False))
    objs.append(G.lathe('helmet_rlamp', [(0.0026, 0.0010), (0.0022, 0.0017), (0.0012, 0.0021), (0.0, 0.0022)], seg=12,
                        mat='M_Visor', M=Ml, bone=bone, cap0=False))
    rp, rn = [], []
    for az, el in ((157, -4.5), (159, 5.5), (203, -4), (201, 20)):
        P_, N_ = occ_map(np.array([[U(az), V(el)]]))
        rp.append(P_[0] + N_[0] * 0.0075); rn.append(N_[0])
    objs.append(G.rivets_on('helmet_occ_rv', rp, rn, r=0.0034, h=0.0024, bone=bone, head='hex'))
    # exhaust grille: steel pad under the short left pane (left of the rib, so it sits well off the view axis of the
    # over-the-shoulder camera), five vertical slots with slanted vertical fins
    GA = 163.5
    vo = G.outline_poly([(U(GA - 12), V(-24)), (U(GA + 12), V(-24)), (U(GA + 11), V(-11)), (U(GA - 11), V(-11))],
                        radius=0.005)
    vmap = shell_mapper(0.002)
    vent = G.plate('helmet_vent', vo, vmap, thick=0.008, mat='M_ArmorMetal', bone=bone, n_out=32, rings=(0, 0.7, 1.0))
    objs.append(vent)
    sl = []
    for k in range(5):
        uc = U(GA) + (k - 2) * 0.0082
        sl.append([(uc - 0.0021, V(-21.5)), (uc + 0.0021, V(-21.5)), (uc + 0.0021, V(-13.5)), (uc - 0.0021, V(-13.5))])
    objs.append(G.decal('helmet_vent_slots', vent, vmap, sl, lift=0.0005, mat='M_Rubber', bone=bone, step=0.005))
    for k in range(5):
        uc = U(GA) + (k - 2) * 0.0082
        pq, nq = vmap(np.array([[uc, V(-17.5)], [uc, V(-17.5) + 0.002], [uc, V(-17.5) - 0.002]]))
        tv = nz(pq[1] - pq[2]); n_ = nq[0]
        tu = nz(np.cross(tv, n_))
        fz = nz(n_ * math.cos(math.radians(34)) + tu * math.sin(math.radians(34)))
        objs.append(G.box(f'helmet_vent_fin{k}', (0.0024, 0.0225, 0.0068),
                          M=G.frame_matrix(pq[0] + n_ * 0.0098, y=tv, z=fz), bevel=0.0006, segs=1, mat='M_ArmorMetal',
                          bone=bone))
    # panel lines (dark recessed-looking seams painted on the shell; parts layered on top hide them): a brow seam
    # either side of the crest, one long vertical seam on the right only
    lw = 0.0036
    lines = []
    for a0, a1 in ((116, 170.5), (189.5, 244)):
        lines.append([(U(a0), V(33) - lw / 2), (U(a1), V(33) - lw / 2), (U(a1), V(33) + lw / 2), (U(a0), V(33) + lw / 2)])
    w_ = lw * 1.12
    lines.append([(U(219.0) - w_ / 2, V(-27)), (U(219.0) + w_ / 2, V(-27)), (U(219.0) + w_ / 2, V(33) + lw / 2),
                  (U(219.0) - w_ / 2, V(33) + lw / 2)])
    objs.append(G.decal('helmet_panel_lines', sh, sm, lines, lift=0.0005, mat='M_Rubber', bone=bone, step=0.007))
    # one vent-slot pad, right of the crest: steel pad with four slanted dark slots
    lo_, hi_ = 196.5, 215.0
    po = G.outline_poly([(U(lo_), V(37.5)), (U(hi_), V(37.5)), (U(hi_ - 1.5), V(51)), (U(lo_ - 1.5), V(51))], radius=0.004)
    pmap = shell_mapper(0.0012)
    pad = G.plate('helmet_ventpad', po, pmap, thick=0.0042, mat='M_ArmorMetal', bone=bone, n_out=32,
                  rings=(0, 0.6, 0.9, 1.0), rim_roll=0.0007)
    objs.append(pad)
    sl = []
    for k in range(4):
        v0_ = V(39.6 + k * 2.9)
        sl.append([(U(lo_) + 0.006, v0_), (U(hi_) - 0.006, v0_), (U(hi_) - 0.006 + 0.002, v0_ + 0.0034),
                   (U(lo_) + 0.006 + 0.002, v0_ + 0.0034)])
    objs.append(G.decal('helmet_ventslots', pad, pmap, sl, lift=0.0005, mat='M_Rubber', bone=bone, step=0.006))
    da = nz(shell_dir(np.array([math.radians(128)]), np.array([math.radians(14)]))[0])
    pa = HC + da * shell_r(da[None])[0]
    objs.append(G.lathe('antenna_base', [(0.0125, -0.004), (0.0125, 0.008), (0.0095, 0.013), (0.004, 0.014), (0.0, 0.014)],
                        seg=12, mat='M_ArmorMetal', M=G.frame_matrix(pa, x=(0, 0, 1), z=da), bone=bone, cap0=False))
    rod_dir = nz(da * 0.45 + np.array([0, 0.35, 1.0]))
    objs.append(G.set_bone(G.tube('antenna_rod', [pa + da * 0.012, pa + da * 0.012 + rod_dir * 0.075], 0.0022, sides=6,
                                  mat='M_ArmorMetal', caps=True), bone))
    # temple ear discs (under the hinge bosses)
    for s_ in (-1, 1):
        Md = G.frame_matrix(np.array([s_ * 0.112, -0.030, 1.752]), x=(0, 1, 0), z=(s_, 0, 0))
        objs.append(G.lathe(f'ear_disc_{s_}', [(0.044, -0.004), (0.046, 0.0), (0.045, 0.006), (0.040, 0.009),
                                              (0.0, 0.009)], seg=28, mat='M_ArmorPlate', M=Md, bone=bone, cap0=False))
    # ---------------- face plate
    fo = G.outline_poly([(-0.060, 1.596), (0.060, 1.596), (0.104, 1.660), (0.116, 1.735), (0.114, 1.815), (0.070, 1.858),
                         (0.0, 1.868), (-0.070, 1.858), (-0.114, 1.815), (-0.116, 1.735), (-0.104, 1.660)], radius=0.016)
    fmap = face_mapper(0.0)
    fp = G.plate('faceplate', fo, fmap, thick=0.011, mat='M_ArmorPlate', bone=bone, n_out=64,
                 rings=(0, 0.5, 0.82, 0.95, 1.0), center=(0, 1.74),
                 groove=(0.9, 0.008, 0.0018), bevel=False)
    # visor slot (boolean cut)
    cut = G.box('visor_cut', (0.186, 0.14, 0.021), M=G.frame_matrix((0, -0.13, 1.746), x=(1, 0, 0), y=(0, 1, 0)), bevel=0)
    G.boolean(fp, cut)
    # chin vent slots
    for k, z in enumerate((1.645, 1.663, 1.681)):
        c2 = G.box(f'vent_cut{k}', (0.05, 0.14, 0.0065), M=G.frame_matrix((0.040, -0.12, z), x=(1, 0, 0), y=(0, 1, 0)), bevel=0)
        G.boolean(fp, c2)
        c3 = G.box(f'vent_cutb{k}', (0.05, 0.14, 0.0065), M=G.frame_matrix((-0.040, -0.12, z), x=(1, 0, 0), y=(0, 1, 0)), bevel=0)
        G.boolean(fp, c3)
    G.bevel_obj(fp, 0.0016, 2, angle=35)
    objs.append(fp)
    objs.append(face_skirt(fo))
    # visor glass (recessed band)
    nx_, nz_ = 40, 3
    verts, faces = [], []
    for j in range(nz_ + 1):
        z = 1.7335 + 0.025 * j / nz_
        for i in range(nx_ + 1):
            x = -0.097 + 0.194 * i / nx_
            verts.append((x, face_y(np.array(x), np.array(z)) + 0.004, z))
    for j in range(nz_):
        for i in range(nx_):
            a = j * (nx_ + 1) + i
            faces.append((a, a + nx_ + 1, a + nx_ + 2, a + 1))
    vg = G.mesh('visor', verts, faces, 'M_Visor', True, bone)
    G.solidify(vg, 0.003, offset=1.0)
    objs.append(vg)
    # vertical armored rib (bisects the visor band)
    rib_map = face_mapper(0.011)
    ro = G.outline_poly([(-0.0075, 1.600), (0.0075, 1.600), (0.0080, 1.866), (-0.0080, 1.866)], radius=0.003)
    objs.append(G.plate('face_rib', ro, rib_map, thick=0.007, mat='M_ArmorPlate', bone=bone, n_out=48,
                        rings=(0, 0.5, 0.85, 1.0), profile=lambda f, uv: 0.002 * (1 - f ** 2)))
    # brow ridge over visor
    bo = G.outline_poly([(-0.104, 1.762), (0.104, 1.762), (0.100, 1.776), (-0.100, 1.776)], radius=0.004)
    objs.append(G.plate('brow', bo, face_mapper(0.011), thick=0.005, mat='M_ArmorPlate', bone=bone, n_out=48,
                        rings=(0, 0.6, 0.9, 1.0)))
    # ---------------- temple hinge bosses + lamps
    for s in (-1, 1):
        pc = np.array([s * 0.121, -0.032, 1.752])
        M = G.frame_matrix(pc, x=(0, 1, 0), z=(s, 0, 0))
        objs.append(G.lathe(f'hinge_{s}', [(0.030, -0.006), (0.031, 0.000), (0.031, 0.010), (0.026, 0.016), (0.014, 0.017),
                                          (0.010, 0.022), (0.0, 0.022)], seg=24, mat='M_ArmorMetal', M=M, bone=bone, cap0=False))
        # lamp housing pointing forward
        lp = np.array([s * 0.112, -0.070, 1.800])
        Ml = G.frame_matrix(lp, x=(1, 0, 0), z=(s * 0.12, -1, 0.05))
        objs.append(G.lathe(f'lamp_housing_{s}', [(0.0, -0.030), (0.012, -0.030), (0.016, -0.022), (0.016, 0.004),
                                                 (0.0135, 0.006), (0.0115, 0.003)], seg=18, mat='M_ArmorMetal', M=Ml,
                            bone=bone, cap1=False))
        objs.append(G.lathe(f'lamp_lens_{s}', [(0.0115, 0.0025), (0.0085, 0.0045), (0.0, 0.0052)], seg=18,
                            mat='M_EmissiveWhite', M=Ml, bone=bone, cap0=False))
        # jaw filter canister
        cp = np.array([s * 0.074, -0.110, 1.622])
        ax = nz([s * 0.52, -0.42, -0.74])
        Mc = G.frame_matrix(cp, x=(0, 0, 1), z=ax)
        prof = [(0.020, -0.012), (0.026, -0.010), (0.027, 0.004)]
        for k in range(4):
            z0 = 0.008 + k * 0.0135
            prof += [(0.029, z0), (0.029, z0 + 0.007), (0.0265, z0 + 0.0085), (0.0265, z0 + 0.0105)]
        prof += [(0.029, 0.062), (0.029, 0.068), (0.025, 0.072), (0.012, 0.073), (0.008, 0.070), (0.0, 0.070)]
        objs.append(G.lathe(f'filter_{s}', prof, seg=14, mat='M_ArmorMetal', M=Mc, bone=bone, cap0=False))
        # filter socket collar
        objs.append(G.lathe(f'filter_socket_{s}', [(0.022, -0.020), (0.033, -0.016), (0.034, -0.004), (0.030, 0.002),
                                                  (0.022, 0.002)], seg=24, mat='M_ArmorPlate', M=Mc, bone=bone, cap0=False,
                            cap1=False))
        # rear hose port
        hp = np.array([s * 0.095, 0.085, 1.640])
        Mh = G.frame_matrix(hp, x=(0, 0, 1), z=nz([s * 0.5, 0.6, -0.6]))
        objs.append(G.lathe(f'hose_port_{s}', [(0.018, -0.02), (0.022, -0.015), (0.022, 0.005), (0.016, 0.012), (0.0, 0.012)],
                            seg=18, mat='M_ArmorMetal', M=Mh, bone=bone, cap1=False))
        # bayonet collar: knurled locking ring over the hose end + three bayonet lugs
        Mb = Mh @ G.frame_matrix((0, 0, 0.0105), x=(1, 0, 0), z=(0, 0, 1))
        objs.append(G.lobed_lathe(f'hose_collar_{s}', [(0.0136, 0.0), (0.0186, 0.0), (0.0197, 0.0012), (0.0197, 0.0118),
                                                       (0.0186, 0.0130), (0.0136, 0.0130), (0.0131, 0.0065)],
                                  seg=36, lobes=18, amp=0.0006, r_from=0.0180, mat='M_ArmorMetal', M=Mb, bone=bone,
                                  closed=True))
        for k in range(3):
            a = math.radians(30 + 120 * k)
            d = np.array([math.cos(a), math.sin(a), 0.0])
            objs.append(G.box(f'hose_lug_{s}_{k}', (0.0050, 0.0048, 0.0042), M=Mb @ G.frame_matrix(d * 0.0212 + [0, 0, 0.0026],
                                                                                                    x=d, z=(0, 0, 1)),
                              bevel=0.0007, segs=1, mat='M_ArmorMetal', bone=bone))
    # ---------------- neck ring
    Mn = G.frame_matrix((0, 0.018, 1.606), x=(1, 0, 0), z=(0, -0.1, 1))
    objs.append(G.lathe('helmet_neckring', [(0.072, -0.012), (0.090, -0.010), (0.098, -0.002), (0.098, 0.010),
                                            (0.090, 0.016), (0.076, 0.016)], seg=40, mat='M_ArmorMetal', M=Mn, bone=bone,
                        cap0=False, cap1=False))
    # rear rivets around shell base
    pts, nrm = [], []
    for k in range(14):
        az = math.radians(70 + k * (220 / 13))
        el0 = math.radians(-12 - 46 * (1 - math.cos(az)) / 2) + math.radians(9)
        d = shell_dir(np.array([az]), np.array([el0]))
        p = HC + d[0] * shell_r(d)[0]
        pts.append(p); nrm.append(d[0])
    objs.append(G.rivets_on('helmet_rivets', pts, nrm, r=0.0042, h=0.003, bone=bone))
    return objs


# =============================================================================================== backpack + spine
SPINE_Z = [1.088 + i * 0.0465 for i in range(10)]


def spine_bone_for(z):
    if z < 1.098: return 'pelvis'
    if z < 1.222: return 'spine_01'
    if z < 1.352: return 'spine_02'
    return 'spine_03'


def _cyl_map(c, R):
    """Vertical cylinder surface around axis point c (x, y): u = arc length (radius R) measured from +Y (back)
    toward +X, v = world z.  Normals point away from the axis."""
    c = np.asarray(c, float)

    def mp(UV):
        UV = np.asarray(UV, float)
        a = UV[:, 0] / R
        d = np.stack([np.sin(a), np.cos(a), np.zeros(len(a))], 1)
        p = np.stack([c[0] + R * d[:, 0], c[1] + R * d[:, 1], UV[:, 1]], 1)
        return p, d
    return mp


def _plane_map(o, ex, ey, n):
    o = np.asarray(o, float); ex = np.asarray(ex, float); ey = np.asarray(ey, float); n = np.asarray(n, float)

    def mp(UV):
        UV = np.asarray(UV, float)
        return o + np.outer(UV[:, 0], ex) + np.outer(UV[:, 1], ey), np.repeat(n[None], len(UV), 0)
    return mp


def _diamond(uc, vc, a):
    return [[(uc, vc - a), (uc + a, vc), (uc, vc + a), (uc - a, vc)]]


def _hand_wheel(nm, M, bone, r0=0.0192, t=0.0062, lobes=10):
    """Scalloped valve hand-wheel (rim + 3 spokes + hub) in frame M, axis local +Z, wheel from z 0..t."""
    out = []
    ri = r0 - 0.0057
    sec = [(ri, 0.0), (r0 - 0.0014, 0.0), (r0, 0.0013), (r0, t - 0.0013), (r0 - 0.0014, t), (ri, t), (ri - 0.0007, t * 0.5)]
    out.append(G.lobed_lathe(nm + '_rim', sec, seg=40, lobes=lobes, amp=0.0017, r_from=ri + 0.002, mat='M_ArmorMetal',
                             M=M, bone=bone, closed=True))
    for k in range(3):
        a = math.radians(90 + 120 * k)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        Ms = M @ G.frame_matrix(d * (0.0045 + (ri - 0.0040) / 2) + np.array([0, 0, t * 0.5]), x=d, z=(0, 0, 1))
        out.append(G.box(f'{nm}_spoke{k}', (ri - 0.0035, 0.0032, t * 0.62), M=Ms, bevel=0.0006, segs=1,
                         mat='M_ArmorMetal', bone=bone))
    out.append(G.lathe(nm + '_hub', [(0.0054, -0.0015), (0.0054, t + 0.0005), (0.0044, t + 0.0022), (0.0018, t + 0.0026),
                                     (0.0, t + 0.0026)], seg=12, mat='M_ArmorMetal', M=M, bone=bone, cap0=False))
    return out


def _gauge(nm, M, bone, r=0.0135, stalk=0.007):
    """Round pressure gauge in frame M (dial faces local +Z): steel cup + rolled bezel around a recessed dark dial with
    a grey scale arc, orange red-zone and needle.  stalk: mounting post length behind the cup."""
    out = []
    out.append(G.lathe(nm + '_post', [(0.0042, -stalk), (0.0042, 0.0005)], seg=8, mat='M_ArmorMetal', M=M, bone=bone,
                       cap0=False, cap1=False))
    out.append(G.lathe(nm + '_cup', [(0.0, 0.0), (r - 0.0018, 0.0), (r, 0.0016), (r, 0.0072)], seg=20, mat='M_ArmorMetal',
                       M=M, bone=bone, cap1=False))
    out.append(G.lathe(nm + '_bezel', [(r, 0.0072), (r + 0.0010, 0.0084), (r + 0.0010, 0.0100), (r - 0.0006, 0.0112),
                                       (r - 0.0026, 0.0110), (r - 0.0030, 0.0090)], seg=24, mat='M_ArmorMetal', M=M,
                       bone=bone, cap0=False, cap1=False))
    rd = r - 0.0030
    out.append(G.lathe(nm + '_dial', [(rd, 0.0090), (0.0, 0.0090)], seg=20, mat='M_Plastic', M=M, bone=bone,
                       cap0=False, cap1=False))
    a0, a1 = math.radians(-45), math.radians(225)          # 270 deg scale, red zone at the low end (left)
    out.append(G.sector(nm + '_scale', [(rd - 0.0009, 0.0092), (rd - 0.0030, 0.0092)], a0 + math.radians(60), a1, 18,
                        mat='M_ArmorPlate', M=M, bone=bone))
    out.append(G.sector(nm + '_red', [(rd - 0.0009, 0.00925), (rd - 0.0034, 0.00925)], a0, a0 + math.radians(58), 6,
                        mat='M_ArmorAccent', M=M, bone=bone))
    na = math.radians(150)
    d = np.array([math.cos(na), math.sin(na), 0.0])
    out.append(G.box(nm + '_needle', (rd * 0.82, 0.0011, 0.0006), M=M @ G.frame_matrix(d * rd * 0.36 + [0, 0, 0.0097],
                                                                                         x=d, z=(0, 0, 1)),
                     bevel=0.0, mat='M_ArmorAccent', bone=bone))
    out.append(G.lathe(nm + '_pin', [(0.0017, 0.0091), (0.0015, 0.0103), (0.0, 0.0106)], seg=8, mat='M_ArmorMetal', M=M,
                       bone=bone, cap0=False))
    return out


def _louvre_grille(nm, c, n, ey, w, h, bone, slats=6):
    """Recessed louvred vent grille on a flat face: steel frame, dark backing, slanted slats (c = face point,
    n = face normal, ey = up)."""
    n = nz(n); ey = nz(np.asarray(ey, float) - n * (np.asarray(ey, float) @ n)); ex = np.cross(ey, n)
    out = []
    Mf = G.frame_matrix(c + n * 0.0016, x=ex, y=ey)
    fr = G.box(nm + '_frame', (w + 0.008, h + 0.008, 0.0036), M=Mf, bevel=0.0009, segs=1, mat='M_ArmorMetal', bone=bone)
    hole = G.box(nm + '_hole', (w, h, 0.02), M=Mf, bevel=0.0)
    G.boolean(fr, hole)
    out.append(fr)
    out.append(G.box(nm + '_back', (w + 0.002, h + 0.002, 0.0012), M=G.frame_matrix(c + n * 0.0002, x=ex, y=ey), bevel=0.0,
                     mat='M_Rubber', bone=bone))
    for k in range(slats):
        v = -h / 2 + h * (k + 0.5) / slats
        sn = nz(n * math.cos(math.radians(40)) - ey * math.sin(math.radians(40)))
        Ms = G.frame_matrix(c + n * 0.0016 + ey * v, x=ex, z=sn)
        out.append(G.box(f'{nm}_slat{k}', (w - 0.001, h / slats * 1.05, 0.0013), M=Ms, bevel=0.0, mat='M_ArmorMetal',
                         bone=bone))
    return out


def _gland(nm, p, d, bone, r=0.0062, capped=True):
    """Cable gland: hex body + domed compression cap along direction d from point p (on a face)."""
    Mg = G.frame_matrix(p, x=np.cross(d, [0.3, 0.1, 0.9]) if abs(nz(d)[2]) < 0.9 else (1, 0, 0), z=d)
    out = [G.hex_nut(nm + '_hex', r, 0.0042, Mg, bone=bone)]
    prof = [(r * 0.84, 0.0042), (r * 0.84, 0.0068), (r * 0.66, 0.0086)]
    prof += [(r * 0.30, 0.0094), (0.0, 0.0095)] if capped else [(r * 0.56, 0.0090)]
    out.append(G.lathe(nm + '_cap', prof, seg=10, mat='M_ArmorMetal', M=Mg, bone=bone, cap0=False, cap1=not capped))
    return out


def build_backpack(hull):
    """Life-support pack.  Layout (Blender, +Y = back): frame plate on the back plate; per side a stacked three-panel
    housing and an O2 cylinder (neck + collar ring, valve with scalloped hand-wheel facing back, burst disc on top,
    outlet elbow + crimp ferrule feeding the helmet hose on the outer side, crossover port on the inner side, flank
    gauge on a post with a feed line to the valve, weld beads + seam, '02' stencil + hazard diamond, two guard bars);
    a regulator manifold block between the valves, T'd into the raised top module; the bottom tray is split around the
    centre so all ten Vitae cells stay visible from behind."""
    objs = []
    bone = 'spine_03'
    # back surface depth along centre line
    def back_y(z, x=0.0, gap=0.040):
        t = hull.ray(np.array([[x, 0.02, z]]), np.array([[0, 1.0, 0]]), gap, tmax=0.4)[0]
        return 0.02 + t
    yb = back_y(1.36, 0.0, 0.040)
    Xa = (1, 0, 0); Ya = (0, 1, 0)
    # frame plate (on back plate) + centre mast carrying the top module
    objs.append(G.box('pack_frame', (0.25, 0.026, 0.33), M=G.frame_matrix((0, yb + 0.010, 1.355), x=Xa, y=Ya), bevel=0.006,
                      mat='M_ArmorMetal', bone=bone))
    objs.append(G.box('pack_mast', (0.10, 0.024, 0.042), M=G.frame_matrix((0, yb + 0.010, 1.536), x=Xa, y=Ya), bevel=0.004,
                      mat='M_ArmorMetal', bone=bone))
    yh0, yh1 = yb + 0.020, yb + 0.090            # housing depth range
    ycy = yb + 0.128                              # cylinder axis y
    for s in (-1, 1):
        # ---- side housing: three stacked panels with real seams, outer louvre grille, recessed fasteners, draw latch,
        # warning label; hex bolts on the inner face (lit by the Vitae cells)
        xo = s * 0.119
        panels = [(1.200, 1.300), (1.3025, 1.4025), (1.405, 1.500)]
        for k, (z0, z1) in enumerate(panels):
            ph = G.box(f'pack_house_{s}_{k}', (0.062, yh1 - yh0, z1 - z0),
                       M=G.frame_matrix((s * 0.088, (yh0 + yh1) / 2, (z0 + z1) / 2), x=Xa, y=Ya), bevel=0.0045, segs=2,
                       mat='M_ArmorPlate', bone=bone)
            cut = []
            for yy in (yh0 + 0.011, yh1 - 0.011):
                for zz in (z0 + 0.012, z1 - 0.012):
                    cut.append(G.lathe('_cb', [(0.0046, -0.02), (0.0046, 0.0032), (0.0, 0.0032)], seg=10,
                                       M=G.frame_matrix((xo - s * 0.0032, yy, zz), x=Ya, z=(s, 0, 0))))
            G.boolean(ph, G.join(cut, '_cbj'))
            objs.append(ph)
            pts = [np.array([xo - s * 0.0024, yy, zz]) for yy in (yh0 + 0.011, yh1 - 0.011) for zz in (z0 + 0.012, z1 - 0.012)]
            objs.append(G.rivets_on(f'pack_house_bolt_{s}_{k}', pts, [np.array([s, 0, 0.0])] * 4, r=0.0029, h=0.0022,
                                    bone=bone, head='hex'))
            ib = [np.array([s * 0.057, yh1 - 0.010, zz]) for zz in ((z0 + z1) / 2 - 0.028, (z0 + z1) / 2 + 0.028)]
            objs.append(G.rivets_on(f'pack_house_ibolt_{s}_{k}', ib, [np.array([-s, 0, 0.0])] * 2, r=0.0030, h=0.0022,
                                    bone=bone, head='hex'))
        yc = (yh0 + yh1) / 2
        objs += _louvre_grille(f'pack_grille_{s}', np.array([xo, yc, 1.3525]), (s, 0, 0), (0, 0, 1), 0.036, 0.058, bone)
        # toggle latch across the upper seam: hinge block + lever plate on the upper panel, wire bail hooked over a
        # keeper on the middle panel
        objs.append(G.box(f'pack_latch_base_{s}', (0.020, 0.010, 0.005), M=G.frame_matrix((xo + s * 0.0025, yc, 1.436), x=Ya,
                                                                                            z=(s, 0, 0)),
                          bevel=0.0009, segs=1, mat='M_ArmorMetal', bone=bone))
        objs.append(G.set_bone(G.tube(f'pack_latch_pin_{s}', [np.array([xo + s * 0.0058, yc - 0.0105, 1.435]),
                                                              np.array([xo + s * 0.0058, yc + 0.0105, 1.435])], 0.0022,
                                      sides=8, mat='M_ArmorMetal', caps=True), bone))
        lv = nz([s * 0.10, 0, -1.0])
        objs.append(G.box(f'pack_latch_lever_{s}', (0.016, 0.026, 0.0032),
                          M=G.frame_matrix(np.array([xo + s * 0.0058, yc, 1.435]) + lv * 0.0135, x=Ya, y=-lv),
                          bevel=0.0008, segs=1, mat='M_ArmorMetal', bone=bone))
        bail = [np.array([xo + s * 0.0075, yc + sy * 0.0055, zb]) for sy, zb in
                ((-1, 1.4135), (-1, 1.3995), (-0.6, 1.3975), (0.6, 1.3975), (1, 1.3995), (1, 1.4135))]
        objs.append(G.set_bone(G.tube(f'pack_latch_bail_{s}', bail, 0.0011, sides=6, mat='M_ArmorMetal', caps=True), bone))
        objs.append(G.box(f'pack_latch_keeper_{s}', (0.018, 0.006, 0.0048), M=G.frame_matrix((xo + s * 0.0024, yc, 1.3955),
                                                                                              x=Ya, z=(s, 0, 0)),
                          bevel=0.0008, segs=1, mat='M_ArmorMetal', bone=bone))
        # warning label: orange triangle with a dark '!' on the lower panel
        lab = _plane_map((xo, yc, 1.252), (0, s, 0), (0, 0, 1), (s, 0, 0))
        tri = [[(-0.016, -0.012), (0.016, -0.012), (0.0005, 0.0155), (-0.0005, 0.0155)]]
        objs.append(G.decal(f'pack_label_{s}', [o for o in objs if o.name == f'pack_house_{s}_0'], lab, tri,
                            mat='M_ArmorAccent', bone=bone, step=0.008))
        objs.append(G.decal(f'pack_label_mark_{s}', [o for o in objs if o.name == f'pack_house_{s}_0'], lab,
                            [[(-0.0016, -0.0035), (0.0016, -0.0035), (0.0016, 0.0075), (-0.0016, 0.0075)],
                             [(-0.0016, -0.0085), (0.0016, -0.0085), (0.0016, -0.0055), (-0.0016, -0.0055)]],
                            lift=0.0011, mat='M_Rubber', bone=bone, step=0.01))

        # ---- O2 cylinder: dome, weld beads, shoulder, neck
        cy = np.array([s * 0.094, ycy, 1.165])
        Mc = G.frame_matrix(cy, x=Xa, z=(0, 0, 1))
        prof = [(0.0, 0.0), (0.020, 0.002), (0.036, 0.012), (0.044, 0.030), (0.046, 0.046),
                (0.0467, 0.0485), (0.0467, 0.0515), (0.046, 0.054), (0.046, 0.276),
                (0.0467, 0.2785), (0.0467, 0.2815), (0.046, 0.284), (0.044, 0.300), (0.036, 0.318), (0.026, 0.3265),
                (0.0175, 0.331), (0.0150, 0.3325), (0.0150, 0.347), (0.0125, 0.349), (0.0, 0.349)]
        cyl = G.lathe(f'o2_cyl_{s}', prof, seg=32, mat='M_ArmorMetal', M=Mc, bone=bone, cap0=False, cap1=False)
        objs.append(cyl)
        # collar ring around the neck
        objs.append(G.lathe(f'o2_collar_{s}', [(0.0150, 0.3292), (0.0196, 0.3300), (0.0206, 0.3318), (0.0206, 0.3372),
                                               (0.0196, 0.3392), (0.0150, 0.3398)], seg=24, mat='M_ArmorMetal', M=Mc,
                            bone=bone, cap0=False, cap1=False))
        # accent band + rubber clamp straps
        objs.append(G.lathe(f'o2_band_{s}', [(0.0468, 0.200), (0.0475, 0.202), (0.0475, 0.238), (0.0468, 0.240)], seg=32,
                            mat='M_ArmorAccent', M=Mc, bone=bone, cap0=False, cap1=False))
        for zz in (0.07, 0.25):
            objs.append(G.lathe(f'o2_clamp_{s}_{int(zz*100)}', [(0.0470, zz - 0.012), (0.0505, zz - 0.010), (0.0505, zz + 0.010),
                                                               (0.0470, zz + 0.012)], seg=32, mat='M_Rubber', M=Mc,
                                bone=bone, cap0=False, cap1=False))
        # longitudinal seam bead on the inner-back flank (between the girth welds)
        sa = -s * math.radians(52)
        sd = np.array([math.sin(sa), math.cos(sa), 0.0])
        objs.append(G.set_bone(G.tube(f'o2_seam_{s}', [cy + sd * 0.0458 + [0, 0, 0.054], cy + sd * 0.0458 + [0, 0, 0.276]],
                                      0.0013, sides=4, mat='M_ArmorMetal', caps=True, up=sd, scale_xy=(1.0, 1.6)), bone))
        # guard bars on the outer flank, feet in the clamp straps
        for k, ga in enumerate((55, 108)):
            a = s * math.radians(ga)
            d = np.array([math.sin(a), math.cos(a), 0.0])
            rz = [(0.0490, 0.058), (0.0530, 0.064), (0.0552, 0.073), (0.0556, 0.086), (0.0556, 0.234), (0.0552, 0.247),
                  (0.0530, 0.256), (0.0490, 0.262)]
            pts = np.array([cy + d * r_ + [0, 0, z_] for r_, z_ in rz])
            objs.append(G.set_bone(G.tube(f'o2_guard_{s}_{k}', pts, 0.0032, sides=8, mat='M_ArmorMetal', caps=True), bone))
        # '02' stencil + oxidizer hazard diamond on the back face (paint on bare steel)
        cmap = _cyl_map(cy, 0.046)
        r_, u_ = _orient(cmap, (0.0, 1.31), (-1, 0, 0), (0, 0, 1))
        hgt = 0.032; wid = (0.86 + 0.62) * hgt
        objs.append(G.decal(f'o2_stencil_{s}', cyl, cmap, G.stencil_quads('02', np.array([0.0, 1.31]) - r_ * wid / 2
                                                                           - u_ * hgt / 2, hgt, right=r_, up=u_),
                            mat='M_ArmorAccent', bone=bone, step=0.005))
        vd = 1.165 + 0.112
        objs.append(G.decal(f'o2_diamond_{s}', cyl, cmap, _diamond(0.0, vd, 0.0135), mat='M_ArmorAccent', bone=bone,
                            step=0.005))
        objs.append(G.decal(f'o2_diamond_in_{s}', cyl, cmap, _diamond(0.0, vd, 0.0092), lift=0.0010, mat='M_Rubber',
                            bone=bone, step=0.005))
        objs.append(G.decal(f'o2_diamond_mk_{s}', cyl, cmap,
                            [[(-0.0028, vd - 0.0052), (0.0028, vd - 0.0052), (0.0028, vd - 0.0010), (-0.0028, vd - 0.0010)],
                             [(-0.0026, vd + 0.0002), (0.0026, vd + 0.0002), (0.0004, vd + 0.0058), (-0.0004, vd + 0.0058)]],
                            lift=0.0014, mat='M_ArmorAccent', bone=bone, step=0.006))

        # ---- valve: body, hand-wheel (faces back), burst disc (top), outlet elbow + ferrule (outer), crossover (inner)
        vb = cy + np.array([0, 0, 0.347])                     # valve body bottom centre (world z 1.512)
        objs.append(G.box(f'o2_valve_{s}', (0.028, 0.028, 0.034), M=G.frame_matrix(vb + [0, 0, 0.017], x=Xa, y=Ya),
                          bevel=0.0028, segs=1, mat='M_ArmorMetal', bone=bone))
        wc = vb + np.array([0, 0.014, 0.018])
        objs.append(G.lathe(f'o2_stem_{s}', [(0.0034, -0.001), (0.0034, 0.005)], seg=8, mat='M_ArmorMetal',
                            M=G.frame_matrix(wc, x=Xa, z=Ya), bone=bone, cap0=False, cap1=False))
        objs += _hand_wheel(f'o2_wheel_{s}', G.frame_matrix(wc + [0, 0.0038, 0], x=Xa, z=Ya), bone)
        bd = vb + np.array([0, 0, 0.034])
        objs.append(G.hex_nut(f'o2_burst_hex_{s}', 0.0062, 0.0042, G.frame_matrix(bd, x=Xa, z=(0, 0, 1)), bone=bone))
        objs.append(G.lathe(f'o2_burst_cap_{s}', [(0.0049, 0.0042), (0.0049, 0.0058), (0.0036, 0.0076), (0.0, 0.0082)],
                            seg=10, mat='M_ArmorMetal', M=G.frame_matrix(bd, x=Xa, z=(0, 0, 1)), bone=bone, cap0=False))
        op = vb + np.array([s * 0.014, 0, 0.024])            # outlet on the outer face
        objs.append(G.hex_nut(f'o2_out_hex_{s}', 0.0072, 0.0055, G.frame_matrix(op, x=Ya, z=(s, 0, 0)), bone=bone))
        C = op + np.array([s * 0.005, 0, 0.009])
        arc = [C + 0.009 * np.array([s * math.sin(t), 0, -math.cos(t)]) for t in np.linspace(0, PI / 2, 7)]
        el_pts = np.vstack([op + [s * 0.004, 0, 0], arc, arc[-1] + [0, 0, 0.006]])
        objs.append(G.set_bone(G.tube(f'o2_elbow_{s}', el_pts, 0.0056, sides=10, mat='M_ArmorMetal', caps=False), bone))
        fe = arc[-1] + np.array([0, 0, 0.003])
        fprof = [(0.0060, -0.0005), (0.0098, 0.0), (0.0140, 0.0016)]
        for z0 in (0.0016, 0.0070, 0.0124):
            fprof += [(0.0140, z0 + 0.0040), (0.0129, z0 + 0.0047), (0.0140, z0 + 0.0054)]
        fprof += [(0.0140, 0.0190), (0.0132, 0.0198)]
        objs.append(G.lathe(f'o2_ferrule_{s}', fprof, seg=14, mat='M_ArmorMetal', M=G.frame_matrix(fe, x=Xa, z=(0, 0, 1)),
                            bone=bone, cap0=False, cap1=False))
        ip = vb + np.array([-s * 0.014, -0.002, 0.026])     # crossover port on the inner face
        objs.append(G.hex_nut(f'o2_x_hex_{s}', 0.0064, 0.0050, G.frame_matrix(ip, x=Ya, z=(-s, 0, 0)), bone=bone))
        xm = np.array([s * 0.025, ip[1], ip[2]])
        objs.append(G.set_bone(G.tube(f'o2_xpipe_{s}', [ip + [-s * 0.004, 0, 0], xm + [s * 0.004, 0, 0]], 0.0042, sides=10,
                                      mat='M_ArmorMetal', caps=False), bone))
        objs.append(G.hex_nut(f'o2_xm_hex_{s}', 0.0062, 0.0050, G.frame_matrix(xm, x=Ya, z=(s, 0, 0)), bone=bone))
        # flank pressure gauge on a post + feed line up to the valve
        ga = s * math.radians(40)
        gd = nz([math.sin(ga), math.cos(ga), 0.22])
        gc = cy + np.array([math.sin(ga), math.cos(ga), 0.0]) * 0.052 + [0, 0, 0.292]
        Mg = G.frame_matrix(gc, x=np.cross([0, 0, 1.0], gd), z=gd)
        objs += _gauge(f'o2_gauge_{s}', Mg, bone, stalk=0.011)
        # feed line hugging the dome (3.5 mm off the shoulder) from the top of the gauge cup into the valve body
        gh = np.array([math.sin(ga), math.cos(ga), 0.0])
        pz = np.array([q[1] for q in prof]); pr = np.array([q[0] for q in prof])
        sel = pz >= 0.284
        zl = np.array([0.309, 0.315, 0.321, 0.327, 0.333, 0.339])
        rl = np.interp(zl, pz[sel], pr[sel]) + 0.0036
        g_top = gc + np.array([0, 0, 0.0128]) + gd * 0.004
        fl = np.vstack([g_top - [0, 0, 0.003], g_top + [0, 0, 0.002]] +
                       [cy + gh * r_ + [0, 0, z_] for r_, z_ in zip(rl, zl)] +
                       [cy + gh * 0.0195 + [0, 0, 0.345], vb + gh * 0.0150 + [0, 0, 0.004]])
        objs.append(G.set_bone(G.tube(f'o2_gauge_line_{s}', fl, 0.0018, sides=6, mat='M_ArmorMetal', caps=True), bone))
        # hose: ferrule -> over the shoulder -> bayonet collar on the helmet's rear port (smooth skinned, by y)
        p0 = fe + np.array([0, 0, 0.0115])
        hd = nz([s * 0.5, 0.6, -0.6])
        p3 = np.array([s * 0.095, 0.085, 1.640]) + hd * 0.016
        # steeper rise off the ferrule and a higher approach to the port: ~3 cm clear of the shoulder strap, so the
        # head-weighted run does not dip into the (chest-weighted) strap when the head bobs
        pts = G.bezier_pts(p0, p0 + np.array([0, 0.0, 0.085]), p3 + hd * 0.05 + np.array([s * 0.008, 0, 0.03]), p3,
                           n=32)
        h = G.tube(f'hose_{s}', pts, 0.0125, sides=12, mat='M_Rubber', caps=False, ribs=(0.008, 0.0022))
        h['skin'] = 'smooth'
        objs.append(h)
        # bottom tray half (split at the centre so cell 2 stays visible) + vent slots, inner capped gland, D-ring anchor
        tb = G.box(f'pack_bottom_{s}', (0.088, 0.072, 0.036), M=G.frame_matrix((s * 0.078, yb + 0.046, 1.188), x=Xa, y=Ya),
                   bevel=0.006, mat='M_ArmorPlate', bone=bone)
        cut = [G.box('_vs', (0.0034, 0.014, 0.020), M=G.frame_matrix((s * xx, yb + 0.082, 1.189), x=Xa, y=Ya), bevel=0.0)
               for xx in (0.041, 0.048)]
        G.boolean(tb, G.join(cut, '_vsj'))
        objs.append(tb)
        objs += _gland(f'pack_bottom_gland_{s}', np.array([s * 0.034, yb + 0.064, 1.194]), np.array([-s, 0, 0.0]), bone,
                       r=0.0050)
        objs.append(G.box(f'pack_dring_tab_{s}', (0.012, 0.018, 0.012), M=G.frame_matrix((s * 0.117, yb + 0.046, 1.168),
                                                                                         x=Xa, y=Ya),
                          bevel=0.0015, segs=1, mat='M_ArmorMetal', bone=bone))
        objs.append(G.torus(f'pack_dring_{s}', (s * 0.117, yb + 0.046, 1.158), (1, 0, 0), (0, 0, 1), 0.0075, 0.0019,
                            n=10, sides=6, bone=bone, a0=math.radians(-200), a1=math.radians(20)))
        # strap anchor block at the strap root (top of the frame)
        objs.append(G.box(f'pack_strap_anchor_{s}', (0.034, 0.016, 0.022),
                          M=G.frame_matrix((s * 0.081, yb + 0.023, 1.523), x=Xa, y=Ya), bevel=0.002, segs=1,
                          mat='M_ArmorMetal', bone=bone))
        objs.append(G.rivets_on(f'pack_strap_anchor_rv_{s}', [np.array([s * xx, yb + 0.031, 1.523]) for xx in (0.071, 0.091)],
                                [np.array([0, 1.0, 0])] * 2, r=0.0026, h=0.0019, bone=bone, head='hex'))
    # ---- raised top module (clears the top cell), vent slots, cable glands with leads into the regulator manifold
    zt0, zt1 = 1.527, 1.567
    top = G.box('pack_top', (0.124, 0.080, zt1 - zt0), M=G.frame_matrix((0, yb + 0.055, (zt0 + zt1) / 2), x=Xa, y=Ya),
                bevel=0.005, mat='M_ArmorPlate', bone=bone)
    cut = [G.box('_ts', (0.022, 0.014, 0.0034), M=G.frame_matrix((s * 0.044, yb + 0.095, zz), x=Xa, y=Ya), bevel=0.0)
           for s in (-1, 1) for zz in (1.537, 1.547, 1.557)]
    G.boolean(top, G.join(cut, '_tsj'))
    objs.append(top)
    # ---- regulator manifold: block T'd into the top module (flange), crossover ports both sides, knurled regulator
    # knob facing back, relief valve on top, corner bolts
    mc = np.array([0.0, ycy - 0.008, 1.546])
    objs.append(G.box('pack_manifold', (0.050, 0.040, 0.032), M=G.frame_matrix(mc, x=Xa, y=Ya), bevel=0.0026, segs=1,
                      mat='M_ArmorMetal', bone=bone))
    fy0 = yb + 0.094
    objs.append(G.lathe('pack_manifold_tee', [(0.0085, -0.003), (0.0085, 0.0005), (0.0120, 0.0010), (0.0120, 0.0045),
                                              (0.0085, 0.0050), (0.0085, mc[1] - 0.020 - fy0 + 0.003)], seg=8,
                        mat='M_ArmorMetal', M=G.frame_matrix((0, fy0, 1.542), x=Xa, z=Ya), bone=bone, cap0=False,
                        cap1=False))
    kb = mc + np.array([0, 0.020, -0.001])
    objs.append(G.lobed_lathe('pack_reg_knob', [(0.0060, -0.001), (0.0085, 0.0005), (0.0088, 0.0090), (0.0074, 0.0108),
                                                (0.0030, 0.0112), (0.0, 0.0112)], seg=24, lobes=12, amp=0.0007,
                              r_from=0.0070, mat='M_ArmorMetal', M=G.frame_matrix(kb, x=Xa, z=Ya), bone=bone, cap0=False))
    rv = mc + np.array([0, 0, 0.016])
    objs.append(G.lathe('pack_relief', [(0.0040, -0.001), (0.0040, 0.0050), (0.0058, 0.0052), (0.0058, 0.0085),
                                        (0.0045, 0.0098), (0.0, 0.0100)], seg=10, mat='M_ArmorMetal',
                        M=G.frame_matrix(rv, x=Xa, z=(0, 0, 1)), bone=bone, cap0=False))
    objs.append(G.rivets_on('pack_manifold_bolts', [mc + np.array([x_, 0.020, z_]) for x_ in (-0.0185, 0.0185)
                                                    for z_ in (-0.0105, 0.0105)],
                            [np.array([0, 1.0, 0])] * 4, r=0.0022, h=0.0016, bone=bone, head='hex'))
    for s in (-1, 1):
        gp = np.array([s * 0.040, yb + 0.070, zt1])
        objs += _gland(f'pack_top_gland_{s}', gp, np.array([0, 0, 1.0]), bone, r=0.0058, capped=False)
        q0 = gp + [0, 0, 0.0085]
        q3 = mc + np.array([s * 0.014, 0.004, 0.016])
        lead = G.bezier_pts(q0, q0 + [0, 0, 0.022], q3 + [s * 0.004, -0.004, 0.024], q3, n=14)
        objs.append(G.set_bone(G.tube(f'pack_top_lead_{s}', lead, 0.0034, sides=8, mat='M_Rubber', caps=False), bone))
        objs.append(G.hex_nut(f'pack_lead_nut_{s}', 0.0048, 0.0035, G.frame_matrix(q3 - [0, 0, 0.0005], x=Xa, z=(0, 0, 1)),
                              bone=bone))
    # ---------------- Vitae spine: conduit + 10 vertebra housings + cells (positions fixed: the runtime light uses them)
    cells = []
    zs = SPINE_Z
    ys = [back_y(z, 0.0, 0.036) + 0.018 for z in zs]
    ys = [max(y, yb + 0.03) if 1.17 < z < 1.53 else y for y, z in zip(ys, zs)]
    pts = np.array([[0, y - 0.004, z] for y, z in zip(ys, zs)])
    cond = G.tube('spine_conduit', G.bezier_pts(pts[0] - [0, 0, 0.03], pts[3], pts[6], pts[-1] + [0, -0.01, 0.04], n=36), 0.011,
                  sides=12, mat='M_Rubber', caps=True, ribs=(0.009, 0.002))
    cond['skin'] = 'smooth'
    objs.append(cond)
    for k, (z, y) in enumerate(zip(zs, ys)):
        b = spine_bone_for(z)
        w = 0.052 - 0.006 * (k / 9)
        c = np.array([0, y + 0.012, z])
        M = G.frame_matrix(c, x=(1, 0, 0), y=(0, 1, 0))
        body = G.box(f'vert_body_{k}', (w, 0.034, 0.032), M=M, bevel=0.006, segs=1, mat='M_ArmorPlate', bone=b)
        objs.append(body)
        # transverse processes (wings angled back)
        for s in (-1, 1):
            Mw = G.frame_matrix(c + np.array([s * (w * 0.5 + 0.008), -0.004, -0.002]), x=(s, 0.35, 0), y=(0, 1, 0))
            objs.append(G.box(f'vert_wing_{k}_{s}', (0.024, 0.016, 0.014), M=Mw, bevel=0.004, segs=1, mat='M_ArmorPlate', bone=b))
        # bezel + cell window on back face
        bz = G.lathe(f'vert_bezel_{k}', [(0.0, 0.0), (0.0155, 0.0), (0.0165, 0.003), (0.0130, 0.0045), (0.0118, 0.0015)],
                     seg=20, mat='M_ArmorMetal', M=G.frame_matrix(c + np.array([0, 0.017, 0]), x=(1, 0, 0), z=(0, 1, 0)),
                     bone=b, cap0=False, cap1=False)
        bz.data.transform(Matrix.Translation(-Vector(c + np.array([0, 0.017, 0]))))
        bz.data.transform(Matrix.Diagonal((1.45, 1.0, 0.75, 1.0)))
        bz.data.transform(Matrix.Translation(Vector(c + np.array([0, 0.017, 0]))))
        objs.append(bz)
        cell = G.lathe(f'cell_{k}', [(0.0118, 0.0005), (0.0105, 0.0030), (0.0060, 0.0042), (0.0, 0.0045)], seg=20,
                       mat='M_SpineLight', M=G.frame_matrix(c + np.array([0, 0.017, 0]), x=(1, 0, 0), z=(0, 1, 0)), bone=b,
                       cap0=False)
        cell.data.transform(Matrix.Translation(-Vector(c + np.array([0, 0.017, 0]))))
        cell.data.transform(Matrix.Diagonal((1.45, 1.0, 0.75, 1.0)))
        cell.data.transform(Matrix.Translation(Vector(c + np.array([0, 0.017, 0]))))
        cell['cell'] = k
        cells.append(cell)
    # shoulder straps (smooth) from pack top over shoulders to chest
    for s in (-1, 1):
        p0 = np.array([s * 0.081, yb + 0.022, 1.530])
        p3 = np.array([s * 0.105, -0.160, 1.455])
        pts = G.bezier_pts(p0, p0 + [s * 0.045, 0.02, 0.085], p3 + [s * 0.02, -0.035, 0.13], p3, n=24)
        st = G.tube(f'strap_{s}', pts, 0.016, sides=8, mat='M_Rubber', caps=True, scale_xy=(1.0, 0.3))
        st['skin'] = 'smooth'
        objs.append(st)
    return objs, cells
