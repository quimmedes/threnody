"""Creature rig / skinning / procedural animation toolkit (Blender 5.3 + numpy) for THRENODY creatures.

Axes: Blender Z up, creatures face -Y, creature's LEFT side = +X (bones *_l on +X).
Pose authoring uses rotations expressed in ARMATURE axes at rest ("Q" matrices) applied at each joint relative
to its parent (FK); IK helpers set global orientations. Everything is converted to Blender pose-bone basis
quaternions and written as one Action per clip (30 fps, linear keys), exported by the glTF exporter (ACTIONS mode).

Sign conventions for E(pitch, roll, yaw) (degrees, armature axes):
  pitch (about +X): up-pointing bones tip FORWARD (-Y) for +pitch; down-pointing bones swing BACKWARD (+Y).
  roll  (about +Y): up-pointing bones tilt to the creature's LEFT (+X) for +roll.
  yaw   (about +Z): forward direction turns to the creature's LEFT for +yaw.
"""
import math, json, os
import numpy as np
import bpy, bmesh
from mathutils import Matrix, Vector, Quaternion

FPS = 30


# =========================================================================================== small math
def nrm(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def E(pitch=0.0, roll=0.0, yaw=0.0):
    """Rotation in armature axes from degrees: yaw(Z) * roll(Y) * pitch(X)."""
    return rz(math.radians(yaw)) @ ry(math.radians(roll)) @ rx(math.radians(pitch))


def rot_between(a, b):
    """Minimal rotation taking unit vector a to b."""
    a = nrm(a); b = nrm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -0.999999:
        ax = nrm(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]))
        return axis_angle(ax, math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def axis_angle(axis, ang):
    a = nrm(axis); x, y, z = a; c, s = math.cos(ang), math.sin(ang)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def frame_rot(d0, n0, d1, n1):
    """Rotation mapping orthonormal frame (d0, n0) to (d1, n1)."""
    d0 = nrm(d0); n0 = nrm(n0 - d0 * np.dot(n0, d0)); d1 = nrm(d1); n1 = nrm(n1 - d1 * np.dot(n1, d1))
    A = np.stack([d0, n0, np.cross(d0, n0)], 1)
    B = np.stack([d1, n1, np.cross(d1, n1)], 1)
    return B @ A.T


def slerpR(Ra, Rb, t):
    qa = Matrix(Ra.tolist()).to_quaternion(); qb = Matrix(Rb.tolist()).to_quaternion()
    q = qa.slerp(qb, t)
    return np.array(q.to_matrix())


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x, p=2.0):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** p


def ease_in(x, p=2.0):
    x = min(max(x, 0.0), 1.0)
    return x ** p


def lerp(a, b, t):
    return a + (b - a) * t


def keys(t, pts, mode='smooth'):
    """Piecewise interpolation through (time, value) points; value may be scalar or array.
    mode: 'smooth' (cubic hermite / Catmull-Rom, clamped ends), 'ease' (smoothstep segments), 'linear'."""
    ts = [p[0] for p in pts]
    if t <= ts[0]: return np.asarray(pts[0][1], dtype=np.float64) if not np.isscalar(pts[0][1]) else pts[0][1]
    if t >= ts[-1]: return np.asarray(pts[-1][1], dtype=np.float64) if not np.isscalar(pts[-1][1]) else pts[-1][1]
    i = max(j for j in range(len(ts)) if ts[j] <= t)
    t0, t1 = ts[i], ts[i + 1]
    u = (t - t0) / (t1 - t0)
    v0 = np.asarray(pts[i][1], dtype=np.float64); v1 = np.asarray(pts[i + 1][1], dtype=np.float64)
    if mode == 'linear':
        r = v0 + (v1 - v0) * u
    elif mode == 'ease':
        r = v0 + (v1 - v0) * (u * u * (3 - 2 * u))
    else:
        vp = np.asarray(pts[i - 1][1], dtype=np.float64) if i > 0 else v0
        vn = np.asarray(pts[i + 2][1], dtype=np.float64) if i + 2 < len(pts) else v1
        tp = ts[i - 1] if i > 0 else t0 - (t1 - t0)
        tn = ts[i + 2] if i + 2 < len(pts) else t1 + (t1 - t0)
        m0 = (v1 - vp) / (t1 - tp) * (t1 - t0) if i > 0 else (v1 - v0) * 0.0
        m1 = (vn - v0) / (tn - t0) * (t1 - t0) if i + 2 < len(pts) else (v1 - v0) * 0.0
        u2 = u * u; u3 = u2 * u
        r = (2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * m1
    return float(r) if np.ndim(r) == 0 else r


def pkeys(t, period, pts):
    """Periodic smooth keys (Catmull-Rom); pts = [(time in [0,period), value), ...] wraps seamlessly."""
    t = t % period
    pts = sorted(pts, key=lambda p: p[0])
    ext = [(p[0] - period, p[1]) for p in pts[-2:]] + list(pts) + [(p[0] + period, p[1]) for p in pts[:2]]
    return keys(t, ext)


def pulse(t, t0, width, period=None):
    """Smooth bump (0..1..0) centred at t0 with given half width; optionally periodic."""
    if period:
        d = (t - t0 + period / 2) % period - period / 2
    else:
        d = t - t0
    x = abs(d) / width
    return 0.0 if x >= 1 else (1 - x * x) ** 2


def snap(t, t0, rise, hold, fall, period=None):
    """Twitch envelope: fast rise, hold, slower fall (0..1)."""
    if period:
        d = (t - t0) % period
    else:
        d = t - t0
    if d < 0: return 0.0
    if d < rise: return ease_out(d / rise, 3)
    d -= rise
    if d < hold: return 1.0
    d -= hold
    if d < fall: return 1 - ease(d / fall)
    return 0.0


# =========================================================================================== armature
def build_armature(name, bones, display='STICK'):
    """bones: list of dict(name, head, tail, roll(deg), parent, connect). Returns armature object (rest pose)."""
    arm = bpy.data.armatures.new(name)
    arm.display_type = display
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = {}
    for b in bones:
        e = arm.edit_bones.new(b['name'])
        e.head = Vector(b['head']); e.tail = Vector(b['tail'])
        e.roll = math.radians(b.get('roll', 0.0))
        e.use_deform = True
        if b.get('parent'):
            e.parent = eb[b['parent']]
            e.use_connect = bool(b.get('connect', False))
        eb[b['name']] = e
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ob.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return ob


class RigMath:
    """Rest data + FK/IK pose math for an armature object (armature space == object space, object at origin)."""

    def __init__(self, arm_ob):
        self.ob = arm_ob
        bl = arm_ob.data.bones
        self.names = [b.name for b in bl]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parent = [self.idx[b.parent.name] if b.parent else -1 for b in bl]
        self.rest = np.array([np.array(b.matrix_local) for b in bl])  # (N,4,4)
        self.R = self.rest[:, :3, :3].copy()
        self.head = self.rest[:, :3, 3].copy()
        self.tail = np.array([np.array(b.tail_local) for b in bl])
        self.length = np.array([b.length for b in bl])
        self.L = np.empty_like(self.rest)
        for i, p in enumerate(self.parent):
            self.L[i] = (np.linalg.inv(self.rest[p]) @ self.rest[i]) if p >= 0 else self.rest[i]
        self.children = {i: [] for i in range(len(bl))}
        for i, p in enumerate(self.parent):
            if p >= 0: self.children[p].append(i)

    def i(self, n):
        return self.idx[n]

    def fk(self, Q, offsets=None):
        """Q: dict name->3x3 rotation (armature axes at rest, relative to parent). offsets: dict name->vec3
        (armature-space translation added to bone head). Returns M (N,4,4) armature-space pose matrices."""
        N = len(self.names)
        M = np.empty((N, 4, 4))
        B = np.tile(np.eye(4), (N, 1, 1))
        for n, q in Q.items():
            i = self.idx[n]
            B[i, :3, :3] = self.R[i].T @ q @ self.R[i]
        for i in range(N):
            p = self.parent[i]
            M[i] = (M[p] @ self.L[i] @ B[i]) if p >= 0 else (self.L[i] @ B[i])
            if offsets and self.names[i] in offsets:
                M[i, :3, 3] += np.asarray(offsets[self.names[i]])
                # children computed later use updated parent
        return M

    def set_global(self, M, i, Rg, keep_children_local=True):
        """Set global rotation of bone i to Rg (3x3); children follow rigidly (keep their local transforms)."""
        old = M[i].copy()
        new = old.copy(); new[:3, :3] = Rg
        delta = new @ np.linalg.inv(old)
        M[i] = new
        if keep_children_local:
            for c in self._desc(i):
                M[c] = delta @ M[c]
        return M

    def set_global_pos(self, M, i, pos):
        old = M[i].copy()
        new = old.copy(); new[:3, 3] = pos
        delta = new @ np.linalg.inv(old)
        M[i] = new
        for c in self._desc(i):
            M[c] = delta @ M[c]
        return M

    def _desc(self, i):
        out = []; st = list(self.children[i])
        while st:
            c = st.pop(); out.append(c); st.extend(self.children[c])
        return out

    def head_pos(self, M, i):
        return M[i, :3, 3].copy()

    def tail_pos(self, M, i):
        return M[i, :3, 3] + M[i, :3, 1] * self.length[i]

    def basis(self, M):
        """Blender pose basis (N,4,4) from armature-space pose matrices."""
        N = len(self.names)
        B = np.empty_like(M)
        for i in range(N):
            p = self.parent[i]
            if p >= 0:
                B[i] = np.linalg.inv(self.L[i]) @ np.linalg.inv(M[p]) @ M[i]
            else:
                B[i] = np.linalg.inv(self.L[i]) @ M[i]
        return B

    # ------------------------------------------------------------------ IK
    def ik_two_bone(self, M, i_up, i_lo, target, pole, i_end=None):
        """Rotate bones i_up, i_lo (connected chain) so that tail of i_lo reaches target, bending toward pole
        direction (world vector from the chain root). Uses rest frames (bend plane normal from rest pose)."""
        root = M[i_up, :3, 3].copy()
        L1 = self.length[i_up]; L2 = self.length[i_lo]
        d = target - root
        dist = np.linalg.norm(d)
        dist = min(max(dist, abs(L1 - L2) + 1e-4), L1 + L2 - 1e-4)
        dn = nrm(d)
        pole = nrm(pole - dn * np.dot(pole, dn))
        a = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist)
        a = min(max(a, -1.0), 1.0)
        ang = math.acos(a)
        knee = root + dn * (L1 * math.cos(ang)) + pole * (L1 * math.sin(ang))
        end = root + dn * dist
        # bend plane normal in rest
        r_root = self.head[i_up]; r_knee = self.head[i_lo]; r_end = self.tail[i_lo]
        n0 = np.cross(r_knee - r_root, r_end - r_knee)
        if np.linalg.norm(n0) < 1e-6:
            n0 = np.array([1.0, 0, 0])
        n0 = nrm(n0)
        n1 = nrm(np.cross(knee - root, end - knee))
        # global rotations
        Ru = frame_rot(self.R[i_up][:, 1], n0, nrm(knee - root), n1) @ self.R[i_up]
        Rl = frame_rot(self.R[i_lo][:, 1], n0, nrm(end - knee), n1) @ self.R[i_lo]
        self._set_rot_keep_desc(M, i_up, Ru)
        self._set_rot_keep_desc(M, i_lo, Rl)
        return knee

    def _set_rot_keep_desc(self, M, i, Rg):
        """Set global rotation of i; descendants keep their local transforms relative to i."""
        old = M[i].copy()
        new = old.copy(); new[:3, :3] = Rg
        delta = new @ np.linalg.inv(old)
        M[i] = new
        for c in self._desc(i):
            M[c] = delta @ M[c]

    def aim(self, M, i, direction, up_hint=None, keep_desc=True):
        """Rotate bone i (swing) so its Y axis points along direction; optional roll via up_hint (bone Z axis)."""
        cur = M[i, :3, :3]
        y = nrm(direction)
        Rs = rot_between(cur[:, 1], y) @ cur
        if up_hint is not None:
            z = nrm(np.asarray(up_hint) - y * np.dot(up_hint, y))
            x = np.cross(y, z)
            Rs = np.stack([x, y, z], 1)
        if keep_desc:
            self._set_rot_keep_desc(M, i, Rs)
        else:
            M[i, :3, :3] = Rs
        return M


# =========================================================================================== actions
def write_action(arm_ob, rig, name, Ms, loop, extras=None, loc_bones=('pelvis',)):
    """Ms: list of (N,4,4) pose matrices per frame (frame 0..n). Writes an Action with quaternion (+location for
    loc_bones) keys at 30 fps."""
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    if arm_ob.animation_data is None: arm_ob.animation_data_create()
    arm_ob.animation_data.action = act
    nF = len(Ms)
    Bs = [rig.basis(M) for M in Ms]
    frames = np.arange(nF, dtype=np.float64)
    for bi, bn in enumerate(rig.names):
        quats = np.empty((nF, 4))
        prev = None
        for f in range(nF):
            q = Matrix(Bs[f][bi, :3, :3].tolist()).to_quaternion()
            qa = np.array([q.w, q.x, q.y, q.z])
            if prev is not None and np.dot(prev, qa) < 0: qa = -qa
            quats[f] = qa; prev = qa
        dp = f'pose.bones["{bn}"].rotation_quaternion'
        for c in range(4):
            fc = act.fcurve_ensure_for_datablock(arm_ob, dp, index=c, group_name=bn)
            fc.keyframe_points.add(nF)
            co = np.empty(nF * 2); co[0::2] = frames; co[1::2] = quats[:, c]
            fc.keyframe_points.foreach_set('co', co)
            fc.keyframe_points.foreach_set('interpolation', [1] * nF)  # LINEAR
            fc.update()
        if bn in loc_bones:
            locs = np.array([Bs[f][bi, :3, 3] for f in range(nF)])
            dp = f'pose.bones["{bn}"].location'
            for c in range(3):
                fc = act.fcurve_ensure_for_datablock(arm_ob, dp, index=c, group_name=bn)
                fc.keyframe_points.add(nF)
                co = np.empty(nF * 2); co[0::2] = frames; co[1::2] = locs[:, c]
                fc.keyframe_points.foreach_set('co', co)
                fc.keyframe_points.foreach_set('interpolation', [1] * nF)
                fc.update()
    act.use_frame_range = True
    act.frame_start = 0; act.frame_end = nF - 1
    act.use_cyclic = bool(loop)
    for k, v in (extras or {}).items():
        act[k] = v
    return act


def sample_clip(rig, pose_fn, duration, fps=FPS):
    n = int(round(duration * fps))
    return [pose_fn(f / fps) for f in range(n + 1)]


# =========================================================================================== weights
def soft_ownership(D, leaf_bone_idx, n_bones, sigma=0.012):
    """D: (nV, nLeaves) primitive distances at vertices. Returns (nV, n_bones) weights from soft ownership."""
    Dp = np.maximum(D, 0.0)
    nV = D.shape[0]
    S = np.full((nV, n_bones), 1e3, dtype=np.float64)
    for j, b in enumerate(leaf_bone_idx):
        if b < 0: continue
        S[:, b] = np.minimum(S[:, b], Dp[:, j])
    smin_ = S.min(1, keepdims=True)
    W = np.exp(-(S - smin_) / sigma)
    W[S > 0.5] = 0
    W /= W.sum(1, keepdims=True) + 1e-12
    return W


def mesh_laplacian(F, nV, V=None):
    import scipy.sparse as sp
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    if V is not None:
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        w = 1.0 / np.maximum(L, 1e-4)
        w = w / w.mean()
    else:
        w = np.ones(len(E))
    A = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))), shape=(nV, nV)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    Lap = sp.diags(deg) - A
    return Lap


def diffuse_weights(W, F, V, t=6.0, fixed=None):
    """Heat-diffuse weight columns over the mesh: solve (I + t L) W' = W. fixed: bool mask of verts kept as-is."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    nV = W.shape[0]
    Lap = mesh_laplacian(F, nV, V)
    A = sp.identity(nV, format='csr') + t * Lap
    if fixed is not None and fixed.any():
        # Dirichlet rows for fixed vertices
        A = A.tolil()
        for i in np.nonzero(fixed)[0]:
            A.rows[i] = [i]; A.data[i] = [1.0]
        A = A.tocsr()
    solver = spl.factorized(A.tocsc())
    cols = np.nonzero(W.sum(0) > 0)[0]
    out = np.zeros_like(W)
    for c in cols:
        out[:, c] = solver(W[:, c])
    out = np.maximum(out, 0)
    out /= out.sum(1, keepdims=True) + 1e-12
    return out


def limit_weights(W, k=4, eps=0.01):
    idx = np.argsort(-W, axis=1)[:, :k]
    vals = np.take_along_axis(W, idx, 1)
    vals[vals < eps] = 0
    vals /= vals.sum(1, keepdims=True) + 1e-12
    return idx, vals


# =========================================================================================== mesh cutting
def cut_mesh(V, F, attrs, c, n, face_ok):
    """Split triangles crossing plane (c, n) for faces where face_ok is True. attrs: dict name->(nV,k) arrays
    (linearly interpolated). Returns V, F, attrs, on_cut (bool per vertex), face_src (index of original face)."""
    c = np.asarray(c, float); n = nrm(n)
    s = (V - c) @ n
    eps = 1e-7
    s = np.where(np.abs(s) < eps, eps, s)  # avoid exact zeros
    Vl = list(V); A = {k: list(v) for k, v in attrs.items()}
    on_cut = [False] * len(V)
    newF = []; src = []
    edge_new = {}

    def ev(a, b):
        key = (min(a, b), max(a, b))
        if key in edge_new: return edge_new[key]
        t = s[a] / (s[a] - s[b])
        Vl.append(V[a] + (V[b] - V[a]) * t)
        for k in A: A[k].append(attrs[k][a] + (attrs[k][b] - attrs[k][a]) * t)
        on_cut.append(True)
        edge_new[key] = len(Vl) - 1
        return edge_new[key]

    for fi, f in enumerate(F):
        sa = s[f] > 0
        if not face_ok[fi] or sa.all() or (~sa).all():
            newF.append(f); src.append(fi); continue
        # rotate so that the lone vertex is first
        for r in range(3):
            g = np.roll(f, -r); sg = s[g] > 0
            if sg[0] != sg[1] and sg[0] != sg[2]:
                break
        a, b, cc = g
        p = ev(a, b); q = ev(a, cc)
        newF.append([a, p, q]); src.append(fi)
        newF.append([p, b, cc]); src.append(fi)
        newF.append([p, cc, q]); src.append(fi)
    V2 = np.array(Vl); F2 = np.array(newF, dtype=np.int64)
    A2 = {k: np.array(v) for k, v in A.items()}
    return V2, F2, A2, np.array(on_cut), np.array(src)


def face_components(F, nV, blocked_vert_pairs=None):
    """Connected components of faces via shared edges, not crossing edges whose both verts are 'blocked'."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    nF = len(F)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(nF), 3)
    E = np.sort(E, axis=1)
    if blocked_vert_pairs is not None:
        ok = ~(blocked_vert_pairs[E[:, 0]] & blocked_vert_pairs[E[:, 1]])
        E = E[ok]; fid = fid[ok]
    key = E[:, 0] * (nV + 1) + E[:, 1]
    order = np.argsort(key)
    key = key[order]; fid = fid[order]
    same = key[1:] == key[:-1]
    a = fid[:-1][same]; b = fid[1:][same]
    G = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(nF, nF))
    nc, lab = connected_components(G, directed=False)
    return nc, lab


# =========================================================================================== blender mesh
def make_skinned_object(name, V, F, face_mat, mat_names, bone_names, widx, wval, arm_ob, normals=None, uv_scale=1.0):
    """Create mesh object with materials, vertex groups (bone weights), custom normals; parent to armature."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from common import mat as get_mat
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    for m in mat_names: me.materials.append(get_mat(m))
    me.polygons.foreach_set('material_index', np.asarray(face_mat, dtype=np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(F), dtype=bool))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    # vertex groups
    vgs = {b: ob.vertex_groups.new(name=b) for b in bone_names}
    nV = len(V)
    for k in range(widx.shape[1]):
        for bi in np.unique(widx[:, k]):
            sel = np.nonzero((widx[:, k] == bi) & (wval[:, k] > 0))[0]
            if len(sel) == 0: continue
            vg = vgs[bone_names[bi]]
            # group by weight value (rounded) to reduce calls
            w = wval[sel, k]
            for v_i, w_i in zip(sel.tolist(), w.tolist()):
                vg.add([v_i], w_i, 'REPLACE')
    # remove empty groups? keep (harmless)
    if normals is not None:
        me.normals_split_custom_set_from_vertices([tuple(x) for x in nrm_rows(normals)])
    ob.parent = arm_ob
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = arm_ob
    return ob


def nrm_rows(N):
    N = np.asarray(N, dtype=np.float64)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # area weighted
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return nrm_rows(N)


def write_anim_json(path, clips):
    with open(path, 'w') as f:
        json.dump(clips, f, indent=1)
    print('wrote', path)
