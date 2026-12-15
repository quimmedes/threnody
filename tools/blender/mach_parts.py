"""mach_parts — reusable mechanical sub-assemblies on top of mach_lib (machinery agent).

All builders take a Node and node-local coordinates (Blender space).
"""
from mach_lib import *


# ------------------------------------------------------------------------------------------- pins, bosses, eyes
def pin_cap(n, c, axis, r, mat='M_BareSteel', bolts=4, grease=True):
    """Retainer disc + bolts + grease nipple on a pin end. axis points OUT of the part."""
    F = frame(c, axis)
    n.cyl(r, 0.045, M=F @ T(0, 0, 0.0225), mat=mat, segs=28, chamfer=0.008)
    bm = [F @ T(r * 0.62 * math.cos(a), r * 0.62 * math.sin(a), 0.045) for a in [TAU * k / bolts + PI / 4 for k in range(bolts)]]
    n.bolts(bm, size=max(0.012, r * 0.13), washer=False)
    if grease:
        n.hardware(md_lathe([(r * 0.08, 0.04), (r * 0.08, 0.09), (r * 0.05, 0.1), (r * 0.05, 0.13), (0, 0.135)], 6), 'M_BareSteel', F)


def boss(n, c, axis, r, L, mat='M_DarkSteel', bev=0.015, segs=36, caps=True, cap_r=None, both=True):
    """Cylindrical boss/hub along `axis` centred at c, length L, with pin caps on the ends."""
    ax = V(axis).normalized()
    n.cyl(r, L, M=frame(c, ax), mat=mat, bev=bev, segs=segs)
    if caps:
        cr = cap_r or r * 0.55
        pin_cap(n, V(c) + ax * (L / 2), ax, cr)
        if both: pin_cap(n, V(c) - ax * (L / 2), -ax, cr)


def eye_plate(n, c_eye, r_eye, base_pts, x0, t, mat='M_PaintedSteel', bev=0.012, hole_r=None, dens=None):
    """Lug plate in a YZ plane at X=x0 (thickness t along +X): convex hull of a circle around c_eye (y,z) and
    base points (y,z). Optional pin hole."""
    pts = [(c_eye[0] + r_eye * math.cos(a), c_eye[1] + r_eye * math.sin(a)) for a in [TAU * k / 24 for k in range(24)]]
    pts += list(base_pts)
    hull = convex_hull_2d(pts)
    holes = [circle_pts(hole_r, 20, c_eye[0], c_eye[1])] if hole_r else []
    n.plate(hull, t, M=M_yz(x0), holes=holes, mat=mat, bev=bev, dens=dens)


def M_yz(x0):
    """Plate builder matrix: plate local (x, y, z) -> world (Y, Z, X+x0)."""
    m = Matrix(((0, 0, 1, x0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    return m


def M_xz(y0):
    """Plate local (x, y, z) -> world (X, Z, -(z) + y0)  (plate normal along -Y, thickness toward -Y)."""
    return Matrix(((1, 0, 0, 0), (0, 0, -1, y0), (0, 1, 0, 0), (0, 0, 0, 1)))


def M_xy(z0):
    return T(0, 0, z0)


def convex_hull_2d(pts):
    P = sorted(set((round(p[0], 6), round(p[1], 6)) for p in pts))
    if len(P) <= 2: return P
    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo = []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    up = []
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


# ------------------------------------------------------------------------------------------- hoses & pipes
def hose(n, pts, r=0.035, mat='M_Rubber', fit_mat='M_BareSteel', n_seg=7, sides=8, fittings=True, smooth=True):
    path = spline(pts, n_seg) if smooth and len(pts) > 2 else [V(p) for p in pts]
    n.sweep(path, circle_profile(r, sides), mat=mat, smooth=60)
    if fittings:
        for i, j in ((0, 1), (-1, -2)):
            p = path[i]; d = (path[i] - path[j]).normalized()
            F = frame(p, -d)
            n.hardware(md_lathe([(r * 1.25, -0.002), (r * 1.25, r * 2.2), (r * 1.45, r * 2.3), (r * 1.45, r * 3.6), (r * 1.1, r * 3.8), (r * 1.1, r * 4.4)], 6, closed=False, cap_end=True), fit_mat, F)


def hose_bundle(n, pts, count=3, r=0.03, spread=None, mat='M_Rubber', clamps=True, clamp_every=4, sides=8, up=(0, 0, 1)):
    """Parallel hoses along a smooth path, offset across a local side axis; clamp bands at intervals."""
    path = spline(pts, 7)
    spread = spread or r * 2.4
    tans = [(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized() for i in range(len(path))]
    upv = V(up)
    offs = [(k - (count - 1) / 2) * spread for k in range(count)]
    for k, o in enumerate(offs):
        pp = []
        for p, t in zip(path, tans):
            side = t.cross(upv)
            if side.length < 1e-4: side = t.cross(V((1, 0, 0)))
            pp.append(p + side.normalized() * o)
        n.sweep(pp, circle_profile(r * (1.0 if k % 2 == 0 else 0.85), sides), mat=mat, smooth=60)
    if clamps:
        w = spread * count + r * 1.2
        for i in range(clamp_every, len(path) - 2, clamp_every * 2):
            t = tans[i]
            side = t.cross(upv)
            if side.length < 1e-4: side = t.cross(V((1, 0, 0)))
            F = frame(path[i], t, side)
            n.box((w, r * 2.6, 0.04), M=F, mat='M_DarkSteel', bev=0.006)


def pipe_run(n, pts, r=0.06, mat='M_DarkSteel', bend_r=None, flanges=True, sides=16, flange_every=None):
    """Rigid pipe: polyline with rounded bends + bolted flanges at the ends."""
    P = [V(p) for p in pts]
    br = bend_r or r * 3
    path = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        d1 = (b - a).normalized(); d2 = (c - b).normalized()
        s = min(br, (b - a).length * 0.45, (c - b).length * 0.45)
        p0 = b - d1 * s; p1 = b + d2 * s
        for k in range(7):
            t = k / 6
            path.append((p0 * (1 - t) ** 2) + b * (2 * (1 - t) * t) + p1 * (t * t))
    path.append(P[-1])
    # densify straight runs
    dense = [path[0]]
    for i in range(1, len(path)):
        a, b = path[i - 1], path[i]
        k = max(1, int((b - a).length / 0.5))
        for j in range(1, k + 1): dense.append(a.lerp(b, j / k))
    n.sweep(dense, circle_profile(r, sides), mat=mat, smooth=50)
    if flanges:
        for i, j in ((0, 1), (-1, -2)):
            p = dense[i]; d = (dense[i] - dense[j]).normalized()
            F = frame(p - d * 0.03, d)
            n.cyl(r * 1.9, 0.05, M=F, mat=mat, segs=sides + 4, chamfer=0.006)
            n.bolts([F @ T(r * 1.55 * math.cos(a), r * 1.55 * math.sin(a), 0.025) for a in [TAU * k / 6 for k in range(6)]], size=max(0.008, r * 0.18), washer=False)


# ------------------------------------------------------------------------------------------- walkways
def railing(n, pts, h=1.1, post_dx=1.4, mat='M_PaintedSteelHazard', r=0.024, kick=True, closed=False, posts_mat=None):
    P = [V(p) for p in pts]
    if closed: P = P + [P[0]]
    posts = []
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        L = (b - a).length
        k = max(1, int(math.ceil(L / post_dx)))
        for j in range(k + (1 if i == len(P) - 2 and not closed else 0)):
            posts.append(a.lerp(b, j / k))
    for p in posts:
        n.cyl(r, h, M=T(p.x, p.y, p.z + h / 2), mat=posts_mat or mat, segs=8)
    for z, rr in ((h, r * 1.1), (h * 0.55, r * 0.85)):
        path = [p + V((0, 0, z)) for p in P]
        n.sweep(pipe_corners(path, 0.08), circle_profile(rr, 8), mat=mat, smooth=50)
    if kick:
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            d = (b - a); L = d.length
            if L < 0.05: continue
            F = frame((a + b) / 2 + V((0, 0, 0.075)), V((0, 0, 1)), d)
            n.box((L, 0.012, 0.15), M=F, mat='M_DarkSteel', bev=0.0, sl=None)


def pipe_corners(path, rad_=0.08):
    out = [path[0]]
    for i in range(1, len(path) - 1):
        a, b, c = path[i - 1], path[i], path[i + 1]
        d1 = (b - a); d2 = (c - b)
        if d1.length < 1e-6 or d2.length < 1e-6: continue
        d1.normalize(); d2.normalize()
        s = min(rad_, (b - a).length * 0.45, (c - b).length * 0.45)
        p0 = b - d1 * s; p1 = b + d2 * s
        for k in range(5):
            t = k / 4
            out.append(p0 * (1 - t) ** 2 + b * (2 * (1 - t) * t) + p1 * t * t)
    out.append(path[-1])
    return out


def ladder(n, p0, height, facing=(0, -1, 0), width=0.5, cage=False, mat='M_PaintedSteel', rung_dz=0.3):
    """Vertical ladder: rails + rungs (+ safety cage hoops). p0 = bottom centre, facing = climbing side normal."""
    f = V(facing).normalized(); s = V((0, 0, 1)).cross(f).normalized()
    p0 = V(p0)
    for sg in (-1, 1):
        c = p0 + s * (sg * width / 2) + V((0, 0, height / 2))
        n.box((0.012, 0.07, height), M=T(c) @ _yaw_to(f), mat=mat, bev=0.004)
    k = int(height / rung_dz)
    for i in range(1, k + 1):
        c = p0 + V((0, 0, i * rung_dz))
        n.cyl(0.016, width, M=T(c) @ _yaw_to(f) @ R(90, 'Y'), mat='M_BareSteel', segs=8)
    if cage:
        for z in [2.2 + i * 0.9 for i in range(int((height - 2.2) / 0.9) + 1)]:
            if z > height: break
            c = p0 + V((0, 0, z)) + f * 0.38
            pts = [c + s * (0.38 * math.cos(a)) + f * (0.38 * math.sin(a)) for a in [PI * k / 10 for k in range(11)]]
            n.sweep(pts, rect_profile(0.05, 0.008), mat=mat, caps=True)
        for a in (0.15, 0.5, 0.85):
            ang = PI * a
            off = s * (0.38 * math.cos(ang)) + f * (0.38 + 0.38 * math.sin(ang))
            n.box((0.05, 0.008, max(0.1, height - 2.2)), M=T(p0 + off + V((0, 0, (height + 2.2) / 2))) @ _yaw_to(f), mat=mat, bev=0.0, sl=None)


def _yaw_to(f):
    """Rotation about Z taking -Y to f (horizontal)."""
    ang = math.atan2(f.x, -f.y)
    return Matrix.Rotation(ang, 4, 'Z')


def grating_deck(n, outline, z, t=0.04, frame_mat='M_DarkSteel', frame_w=0.06):
    """Grated floor panel (M_Grate) with a steel edge frame."""
    n.plate(outline, t * 0.6, M=T(0, 0, z - t * 0.6), mat='M_Grate', bev=0.0, sl=None)
    pts = [V((p[0], p[1], z - t / 2)) for p in ccw(outline)]
    pts.append(pts[0])
    n.sweep(pts, rect_profile(frame_w, t), mat=frame_mat, caps=False, closed_path=False)


# ------------------------------------------------------------------------------------------- hydraulic cylinder
def solve_stroke(D_min, D_max, rb, name=''):
    """Choose barrel length Lc (pin->gland face) and rod length Lr (rod pin->rod tip) for anchor distance range."""
    e_rod = rb * 0.95        # rod eye radius + clearance
    cap = rb * 1.35          # base eye + end cap (rod tip must stay beyond this)
    Lc = D_min - e_rod - 0.06
    lr_lo = D_max - Lc + 0.18
    lr_hi = D_min - cap - 0.04
    if lr_lo > lr_hi:
        raise ValueError(f'piston {name}: infeasible stroke D=[{D_min:.3f},{D_max:.3f}] rb={rb}: Lr in [{lr_lo:.3f},{lr_hi:.3f}]')
    Lr = lr_hi
    return Lc, Lr


def hyd_cylinder(cyl, rod, Lc, Lr, rb, rr=None, ew=None, barrel_mat='M_DarkSteel', paint_mat='M_PaintedSteel',
                 ports=True, side_line=True, guard=False):
    """Geometry for a hydraulic cylinder pair. Both nodes: origin = pin centre, pin axis = local X,
    body along local -Y (three.js +Z) toward the partner. Detail scales with bore (rb)."""
    rr = rr or rb * 0.56
    ew = ew or rb * 1.15
    big = rb >= 0.2
    sg = 32 if rb >= 0.25 else (24 if big else 14)
    AX = axis_matrix('-Y')
    # ---------------- cylinder body
    re = rb * 0.82
    cyl.cyl(re, ew, M=R(90, 'Y'), mat=barrel_mat, bev=0.01 if big else 0.0, segs=sg - 4)       # base eye (pin axis X)
    cyl.cyl(re * 0.5, ew + 0.07, M=R(90, 'Y'), mat='M_BareSteel', segs=max(8, sg // 2), chamfer=0.006 if big else 0.0)
    cap0 = re * 0.55; cap1 = rb * 1.35
    cyl.add(md_lathe([(0, cap0), (rb * 0.78, cap0), (rb * 1.02, cap0 + rb * 0.12), (rb * 1.06, cap0 + rb * 0.18),
                      (rb * 1.06, cap1 - 0.02), (rb * 0.98, cap1), (0, cap1)], sg), barrel_mat, bev=0.0, M=AX)
    cyl.add(md_cyl(rb, Lc - cap1 - rb * 0.45, segs=sg + 4, center=False, sl=0.02 if big else None), paint_mat, bev=0.008 if big else 0.0, M=AX @ T(0, 0, cap1))
    gl0 = Lc - rb * 0.45
    cyl.add(md_lathe([(0, gl0), (rb * 1.12, gl0), (rb * 1.14, gl0 + 0.02), (rb * 1.14, Lc - 0.03), (rb * 1.1, Lc), (rr * 1.25, Lc), (rr * 1.15, Lc + 0.04), (0, Lc + 0.04)], sg + 4), barrel_mat, M=AX)
    nb = 10 if big else 6
    cyl.bolts([AX @ T(rb * 0.97 * math.cos(a), rb * 0.97 * math.sin(a), Lc) for a in [TAU * k / nb for k in range(nb)]], size=rb * 0.07, washer=False)
    cyl.add(md_tube(rr * 1.18, rr * 1.01, 0.05, center=False, segs=sg), barrel_mat, M=AX @ T(0, 0, Lc + 0.02))
    if big:
        for t in (0.35, 0.7):
            z = cap1 + (gl0 - cap1) * t
            cyl.add(md_tube(rb * 1.06, rb * 0.99, 0.07, segs=sg + 4, chamfer=0.01), barrel_mat, M=AX @ T(0, 0, z))
    if ports and big:
        for z in (cap1 + 0.12, gl0 - 0.12):
            c = V((0, -z, rb + 0.05))
            cyl.box((rb * 0.55, 0.16, 0.12), loc=c, mat=barrel_mat, bev=0.01)
            cyl.cyl(0.035, 0.08, M=T(c + V((0, 0, 0.09))), mat='M_BareSteel', segs=6)
        if side_line:
            y0, y1 = -(cap1 + 0.12), -(gl0 - 0.12)
            pipe_run(cyl, [(0, y0, rb + 0.14), (0, y0 - 0.15, rb + 0.2), (0, y1 + 0.15, rb + 0.2), (0, y1, rb + 0.14)], r=min(0.03, rb * 0.09), mat='M_BareSteel', flanges=False, sides=8)
            for t in (0.25, 0.5, 0.75):
                y = lerp(y0, y1, t)
                cyl.box((0.07, 0.03, 0.1), loc=(0, y, rb + 0.12), mat='M_DarkSteel', bev=0.0, sl=None)
    # ---------------- rod
    rre = rb * 0.75
    rod.cyl(rre, ew * 0.92, M=R(90, 'Y'), mat=barrel_mat, bev=0.01 if big else 0.0, segs=sg - 4)
    rod.cyl(rre * 0.5, ew * 0.92 + 0.07, M=R(90, 'Y'), mat='M_BareSteel', segs=max(8, sg // 2), chamfer=0.006 if big else 0.0)
    rod.add(md_lathe([(0, rre * 0.5), (rr * 1.35, rre * 0.5), (rr * 1.35, rre * 1.05), (rr * 1.12, rre * 1.2), (rr, rre * 1.3)], sg), barrel_mat, M=AX)
    rod.add(md_cyl(rr, Lr - rre * 1.3, segs=sg, center=False, caps=True), 'M_Chrome', M=AX @ T(0, 0, rre * 1.3))


def piston_range(cyl_parent, a_local, rod_parent, b_local, joint, lo, hi, steps=24, axis=0):
    """Anchor distance range while `joint` (Node) rotates about local X from lo..hi degrees."""
    keep = joint.rot.copy()
    ds = []
    for k in range(steps + 1):
        ang = rad(lerp(lo, hi, k / steps))
        joint.rot = Euler((keep.x + ang if axis == 0 else keep.x, keep.y, keep.z), 'XYZ')
        pa = cyl_parent.world_matrix() @ V(a_local)
        pb = rod_parent.world_matrix() @ V(b_local)
        ds.append((pa - pb).length)
    joint.rot = keep
    return min(ds), max(ds)


def make_piston(idx, cyl_parent, a_local, rod_parent, b_local, joint, lo, hi, rb, **kw):
    """Create piston_<idx>_cyl / _rod nodes aimed at each other at rest; returns (cyl, rod, info)."""
    dmin, dmax = piston_range(cyl_parent, a_local, rod_parent, b_local, joint, lo, hi)
    Lc, Lr = solve_stroke(dmin, dmax, rb, f'piston_{idx}')
    pa = cyl_parent.world_matrix() @ V(a_local)
    pb = rod_parent.world_matrix() @ V(b_local)
    # aim rotations in parent spaces (minimal rotation from -Y to direction => rotation about parent X)
    def aim_q(parent, origin_local, target_world):
        tl = parent.world_matrix().inverted() @ target_world
        d = (tl - V(origin_local)).normalized()
        return V((0, -1, 0)).rotation_difference(d).to_euler('XYZ')
    cyl = Node(f'piston_{idx}_cyl', cyl_parent, a_local, aim_q(cyl_parent, a_local, pb),
               extras={'piston': idx, 'role': 'cylinder', 'aim_at': f'piston_{idx}_rod', 'aim_axis': '+Z', 'pin_axis': 'x',
                       'pin_dist_min_m': round(dmin, 3), 'pin_dist_max_m': round(dmax, 3), 'barrel_len_m': round(Lc, 3)})
    rod = Node(f'piston_{idx}_rod', rod_parent, b_local, aim_q(rod_parent, b_local, pa),
               extras={'piston': idx, 'role': 'rod', 'aim_at': f'piston_{idx}_cyl', 'aim_axis': '+Z', 'pin_axis': 'x',
                       'rod_len_m': round(Lr, 3)})
    hyd_cylinder(cyl, rod, Lc, Lr, rb, **kw)
    info = dict(idx=idx, dmin=dmin, dmax=dmax, Lc=Lc, Lr=Lr, rest=(pa - pb).length, rb=rb)
    print(f'piston_{idx}: D=[{dmin:.2f},{dmax:.2f}] rest={info["rest"]:.2f} Lc={Lc:.2f} Lr={Lr:.2f} rb={rb}')
    return cyl, rod, info


# ------------------------------------------------------------------------------------------- misc details
def drag_chain(n, path_pts, w=0.32, h=0.12, link=0.16, mat='M_Plastic', up=(1, 0, 0)):
    """Energy/drag chain: rectangular links following a smooth path (side plates + cross bars)."""
    path = spline(path_pts, 12)
    # resample at link spacing
    pts = [path[0]]; acc = 0.0
    for i in range(1, len(path)):
        seg = (path[i] - path[i - 1]).length
        acc += seg
        if acc >= link: pts.append(path[i]); acc = 0.0
    upv = V(up)
    side = md_box((0.02, link * 1.08, h), sl=None)
    bar = md_box((w, 0.03, 0.02), sl=None)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = (b - a)
        if d.length < 1e-4: continue
        c = (a + b) / 2
        F = frame(c, d.normalized(), upv)  # local Z along path, X ~ up
        # local: X=upv-ish (chain width axis), Z=path
        for sg in (-1, 1):
            n.hardware(md_box((0.02, h, link * 1.05), sl=None), mat, F @ T(sg * w / 2, 0, 0))
        n.hardware(md_box((w, 0.025, 0.03), sl=None), 'M_DarkSteel', F @ T(0, h / 2, 0))
        n.hardware(md_box((w, 0.025, 0.03), sl=None), 'M_DarkSteel', F @ T(0, -h / 2, 0))
        n.hardware(md_cyl(0.022, w + 0.05, segs=6), 'M_BareSteel', F @ T(0, 0, link / 2) @ R(90, 'Y'))


def beacon(n, c, up=(0, 0, 1), lens_mat='M_EmissiveAmber', r=0.11, h=0.22):
    F = frame(c, up)
    n.cyl(r * 1.25, 0.06, M=F @ T(0, 0, 0.03), mat='M_DarkSteel', segs=16, chamfer=0.01)
    n.cyl(r, h, M=F @ T(0, 0, 0.06 + h / 2), mat=lens_mat, segs=16)
    n.cyl(r * 1.08, 0.03, M=F @ T(0, 0, 0.06 + h + 0.015), mat='M_DarkSteel', segs=16)
    for k in range(4):
        a = TAU * k / 4 + PI / 4
        n.hardware(md_cyl(0.008, h, segs=6), 'M_DarkSteel', F @ T(r * 1.18 * math.cos(a), r * 1.18 * math.sin(a), 0.06 + h / 2))


# 7-segment raised glyphs for stencil-like labels (no fonts)
SEG = {'0': 'abcdef', '1': 'bc', '2': 'abged', '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgedc', '7': 'abc',
       '8': 'abcdefg', '9': 'abcdfg', 'A': 'abcefg', 'B': 'fgcde', 'C': 'afed', 'D': 'bcdeg', 'E': 'afged', 'F': 'afge',
       'H': 'fbgec', 'L': 'fed', 'P': 'abfge', 'U': 'fedcb', 'R': 'eg', '-': 'g', ' ': '', 'O': 'abcdef', 'S': 'afgcd'}


def label(n, text, M, h=0.12, depth=0.006, mat='M_BareSteel', plate_mat=None, pad=0.05, plate_t=0.012):
    """Raised 7-segment text on the local XY plane (local +Z out of the surface), centred."""
    w = h * 0.55; t = h * 0.13; gap = h * 0.25
    total = len(text) * (w + gap) - gap
    if plate_mat:
        n.box((total + pad * 2, h + pad * 2, plate_t), M=M @ T(0, 0, plate_t / 2), mat=plate_mat, bev=0.003, sl=None)
        n.rivets([M @ T(sx * (total / 2 + pad * 0.55), sy * (h / 2 + pad * 0.55), plate_t) for sx in (-1, 1) for sy in (-1, 1)], r=0.008)
    z0 = (plate_t if plate_mat else 0.0)
    for i, ch in enumerate(text.upper()):
        cx = -total / 2 + i * (w + gap) + w / 2
        segs = SEG.get(ch, '')
        for s in segs:
            if s in 'adg':
                y = {'a': h / 2 - t / 2, 'g': 0.0, 'd': -h / 2 + t / 2}[s]
                d = md_box((w, t, depth), sl=None); M2 = T(cx, y, z0 + depth / 2)
            else:
                x = cx + (w / 2 - t / 2 if s in 'bc' else -w / 2 + t / 2)
                y = h / 4 if s in 'bf' else -h / 4
                d = md_box((t, h / 2, depth), sl=None); M2 = T(x, y, z0 + depth / 2)
            n.hardware(d, mat, M @ M2)


def louvre_panel(n, M, w, h, slats=8, mat='M_PaintedSteel', depth=0.05):
    """Ventilation louvre: frame + angled slats in local XY plane (local +Z outward)."""
    fw = 0.05
    for (sx, sy, x, y) in ((w, fw, 0, h / 2 - fw / 2), (w, fw, 0, -h / 2 + fw / 2), (fw, h, w / 2 - fw / 2, 0), (fw, h, -w / 2 + fw / 2, 0)):
        n.box((sx, sy, depth), M=M @ T(x, y, depth / 2), mat=mat, bev=0.006)
    n.box((w - fw, h - fw, 0.01), M=M @ T(0, 0, 0.005), mat='M_DarkSteel', bev=0.0, sl=None)
    for k in range(slats):
        y = -h / 2 + fw + (h - 2 * fw) * (k + 0.5) / slats
        n.box((w - 2 * fw, (h - 2 * fw) / slats * 1.15, 0.008), M=M @ T(0, y, depth * 0.5) @ R(-38, 'X'), mat=mat, bev=0.0, sl=None)


def weld_bead(n, pts, r=0.018, mat='M_DarkSteel'):
    path = [V(p) for p in pts]
    n.sweep(path, circle_profile(r, 5), mat=mat, smooth=70, caps=True)


def md_link(il=0.11, iw=0.045, d=0.026, segs=12, sides=6):
    """Chain link (stadium torus) in the local XZ plane, long axis Z, centred at origin."""
    rr = iw / 2 + d / 2                 # centreline radius of the ends
    hl = il / 2 + d / 2 - rr            # half straight length
    pts = []
    for k in range(segs):
        t = k / segs
        a = TAU * t
        # stadium centreline: two semicircles joined by straights
        if a < PI:
            ang = a
            pts.append(V((rr * math.cos(ang), 0, hl + rr * math.sin(ang))))
        else:
            ang = a
            pts.append(V((rr * math.cos(ang), 0, -hl + rr * math.sin(ang))))
    return md_sweep(pts, circle_profile(d / 2, sides), None, closed_path=True, caps=False)


# ------------------------------------------------------------------------------------------- rocks / ore
def md_rock(rnd, sx, sy=None, sz=None, pts=14, jag=0.3):
    """Faceted rock / ore lump: convex hull of jittered points on an ellipsoid (sx, sy, sz = half sizes)."""
    sy = sx if sy is None else sy
    sz = sx * 0.7 if sz is None else sz
    bm = bmesh.new()
    for _ in range(pts):
        z = rnd.uniform(-1, 1); a = rnd.uniform(0, TAU); r = math.sqrt(max(0.0, 1 - z * z))
        k = 1 - jag * rnd.random()
        bm.verts.new((r * math.cos(a) * sx * k, r * math.sin(a) * sy * k, z * sz * k))
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    kill = list({g for g in res['geom_interior'] + res['geom_unused'] if isinstance(g, bmesh.types.BMVert)})
    if kill: bmesh.ops.delete(bm, geom=kill, context='VERTS')
    d = MD.from_bm(bm); bm.free()
    return d


def md_heightfield(x0, x1, y0, y1, nx, ny, fn):
    """Single-sided grid surface z = fn(x, y) facing +Z (ore beds, heaps)."""
    d = MD()
    idx = [[d.vert((x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny, fn(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny)))
            for j in range(ny + 1)] for i in range(nx + 1)]
    for i in range(nx):
        for j in range(ny):
            d.face([idx[i][j], idx[i + 1][j], idx[i + 1][j + 1], idx[i][j + 1]])
    return d
