// Physical death: the creature's skeleton hands over to a Rapier ragdoll built from its current pose.
// One dynamic capsule per major bone (body frame = bone world frame at hand-over, so the bone's world
// transform is simply the body's), linked by spherical joints at the child bone origins. Bones that are
// not simulated (spine_02, clavicles, neck, hands, feet, talons) keep their last animated local pose and
// ride along. Segments don't collide with each other (no jitter); they collide with the level, props and
// debris. Shots on the corpse push the nearest segment; severed limbs drop their segments. Once everything
// sleeps (or after a timeout) the bodies are removed and the corpse stays as posed.
import * as THREE from 'three/webgpu';
import { RAPIER, groups, G } from '../physics/Physics.js';

const _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _s = new THREE.Vector3(), _m = new THREE.Matrix4();
const _v = new THREE.Vector3(), _w = new THREE.Vector3(), _iq = new THREE.Quaternion();
const Y = new THREE.Vector3(0, 1, 0);

// [bone, child bone for the capsule axis | null, radius, parent segment | null, limb part, fallback length, joint, limit]
// joint: 'ball' (default) or 'fixed' — the lumbar/thoracic links are welded so the torso can't fold in half.
// limit (needs the bind skeleton): hinge joints flex toward `flex` (bind-space direction the limb folds to)
// between full extension (-ext past straight) and `flexMax` from straight, with `swing` rad of off-axis play;
// ball joints keep the child's long axis inside a `cone` around its bind direction and its roll within ±`twist`.
const KNEE = { flex: [0, 0, -1], flexMax: 2.4, ext: 0.06, swing: 0.15 };
const ELBOW = { flex: [0, 0, 1], flexMax: 2.5, ext: 0.05, swing: 0.25 };
export const RAGDOLL_DEFS = {
  husk: [
    ['pelvis', 'spine_01', 0.16, null, 'torso', 0.2],
    ['spine_01', 'spine_03', 0.17, 'pelvis', 'torso', 0.3, 'fixed'],
    ['spine_03', 'neck_01', 0.19, 'spine_01', 'torso', 0.3, 'fixed'],
    ['head', null, 0.12, 'spine_03', 'head', 0.24, 'ball', { cone: 0.85, twist: 0.9 }],
    ['upperarm_l', 'lowerarm_l', 0.07, 'spine_03', 'arm_l', 0.3, 'ball', { cone: 1.9, twist: 1.2 }],
    ['lowerarm_l', 'hand_l', 0.06, 'upperarm_l', 'arm_l', 0.3, 'ball', ELBOW],
    ['upperarm_r', 'lowerarm_r', 0.07, 'spine_03', 'arm_r', 0.3, 'ball', { cone: 1.9, twist: 1.2 }],
    ['lowerarm_r', 'hand_r', 0.06, 'upperarm_r', 'arm_r', 0.3, 'ball', ELBOW],
    ['thigh_l', 'calf_l', 0.09, 'pelvis', 'leg_l', 0.45, 'ball', { cone: 1.25, twist: 0.6 }],
    ['calf_l', 'foot_l', 0.07, 'thigh_l', 'leg_l', 0.45, 'ball', KNEE],
    ['thigh_r', 'calf_r', 0.09, 'pelvis', 'leg_r', 0.45, 'ball', { cone: 1.25, twist: 0.6 }],
    ['calf_r', 'foot_r', 0.07, 'thigh_r', 'leg_r', 0.45, 'ball', KNEE],
  ],
  // prone torso (pelvis -> neck stump, welded to the abdomen/head block) and six three-segment rib legs; every leg
  // hangs off the torso body (spine_02/spine_03 are not simulated and ride along with the pelvis)
  crawler: [
    ['pelvis', 'neck_01', 0.15, null, 'torso', 0.3],
    ['spine_01', 'head', 0.14, 'pelvis', 'torso', 0.25, 'fixed'],
    ...['fl', 'fr', 'ml', 'mr', 'bl', 'br'].flatMap((k) => [
      [`leg_${k}_1`, `leg_${k}_2`, 0.045, 'pelvis', 'leg_' + k, 0.25, 'ball', { cone: 0.6, twist: 0.3 }],
      [`leg_${k}_2`, `leg_${k}_3`, 0.04, `leg_${k}_1`, 'leg_' + k, 0.3, 'ball', { cone: 1.0, twist: 0.3 }],
      [`leg_${k}_3`, `leg_${k}_tip`, 0.035, `leg_${k}_2`, 'leg_' + k, 0.3, 'ball', { cone: 1.0, twist: 0.3 }],
    ]),
  ],
};

/** Bind-pose world transforms per bone name from a skinned mesh's inverse bind matrices. */
export function bindPose(skinned) {
  const out = {}; if (!skinned || !skinned.skeleton) return out;
  const sk = skinned.skeleton, m = new THREE.Matrix4(), sc = new THREE.Vector3();
  sk.bones.forEach((b, i) => { const p = new THREE.Vector3(), q = new THREE.Quaternion(); m.copy(sk.boneInverses[i]).invert().decompose(p, q, sc); out[b.name] = { p, q }; });
  return out;
}

export class Ragdoll {
  /**
   * @param physics Physics wrapper
   * @param bones   name -> THREE.Bone (posed, world matrices current)
   * @param defs    RAGDOLL_DEFS entry
   * @param vel     initial linear velocity for every segment (THREE.Vector3)
   */
  constructor(physics, bones, defs, vel, bind = {}) {
    this.ph = physics; this.world = physics.world;
    this.segs = []; this.byName = {}; this.joints = []; this.limits = []; this.t = 0; this.frozen = false;
    const R = RAPIER;
    for (const [name, childName, r, parentName, part, flen, jtype, lim] of defs) {
      const bone = bones[name]; if (!bone) continue;
      bone.updateWorldMatrix(true, false);
      bone.matrixWorld.decompose(_p, _q, _s);
      const child = childName ? bones[childName] : null;
      // capsule axis in the bone's (unscaled) local frame
      let axis, len;
      if (child) { child.updateWorldMatrix(true, false); _v.setFromMatrixPosition(child.matrixWorld).sub(_p); len = _v.length(); axis = _v.applyQuaternion(_iq.copy(_q).invert()).normalize().clone(); }
      else { axis = new THREE.Vector3(0, 1, 0); len = flen; }
      len = Math.max(len, r * 2 + 0.02);
      const body = this.world.createRigidBody(R.RigidBodyDesc.dynamic()
        .setTranslation(_p.x, _p.y, _p.z).setRotation({ x: _q.x, y: _q.y, z: _q.z, w: _q.w })
        .setLinvel(vel.x, vel.y, vel.z).setLinearDamping(0.15).setAngularDamping(1.6).setCcdEnabled(false));
      const cq = new THREE.Quaternion().setFromUnitVectors(Y, axis);
      const cdesc = R.ColliderDesc.capsule(Math.max(0.01, len / 2 - r), r)
        .setTranslation(axis.x * len / 2, axis.y * len / 2, axis.z * len / 2).setRotation({ x: cq.x, y: cq.y, z: cq.z, w: cq.w })
        .setDensity(950).setFriction(0.9).setRestitution(0.02)
        .setCollisionGroups(groups(G.RAGDOLL, G.WORLD | G.PROP | G.DEBRIS));
      const col = this.world.createCollider(cdesc, body);
      const seg = { name, bone, body, col, part, scale: _s.clone(), parent: null, len, axis };
      this.segs.push(seg); this.byName[name] = seg;
      const ps = parentName ? this.byName[parentName] : null;
      if (ps) {
        seg.parent = ps;
        // joint at this bone's origin, expressed in both bodies' frames
        const pt = ps.body.translation(), pr = ps.body.rotation();
        const a1 = _w.copy(_p).sub(_v.set(pt.x, pt.y, pt.z)).applyQuaternion(_iq.set(pr.x, pr.y, pr.z, pr.w).invert());
        let jd;
        if (jtype === 'fixed') { // keep the current relative orientation
          const f1 = _iq.clone().multiply(_q); // parentRot^-1 * childRot (iq still holds parentRot^-1)
          jd = R.JointData.fixed({ x: a1.x, y: a1.y, z: a1.z }, { x: f1.x, y: f1.y, z: f1.z, w: f1.w }, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0, w: 1 });
        } else jd = R.JointData.spherical({ x: a1.x, y: a1.y, z: a1.z }, { x: 0, y: 0, z: 0 });
        this.joints.push(this.world.createImpulseJoint(jd, ps.body, body, true));
        if (lim && bind[name] && bind[parentName]) this.addLimit(ps, seg, lim, bind, childName);
      }
    }
    // order: parents before children (defs are authored that way) so world→local conversion sees fresh parents
    if (this.limits.length) { this.limitHook = (h) => this.applyLimits(h); physics.preStep.add(this.limitHook); }
  }

  get ok() { return this.segs.length > 1; }

  /** Anatomical range for the joint between segment `P` and its child `C`, measured from the bind pose. */
  addLimit(P, C, lim, bind, childName) {
    const bP = bind[P.name], bC = bind[C.name];
    const restRel = bP.q.clone().invert().multiply(bC.q); // child bind rotation in the parent's bind frame
    const L = { P, C, restInv: restRel.clone().invert(), swing: lim.swing ?? lim.cone, min: -(lim.twist ?? 0), max: lim.twist ?? 0 };
    if (lim.flex) {
      // hinge axis: positive rotation folds the parent's limb direction toward `flex` (bind space)
      const limbP = bC.p.clone().sub(bP.p).normalize(), flex = new THREE.Vector3(...lim.flex);
      const a = limbP.clone().cross(flex).normalize();
      // how far the bind pose is already flexed (signed angle limbP -> limbC about a)
      const gc = childName && bind[childName];
      let bindFlex = 0;
      if (gc) { const limbC = gc.p.clone().sub(bC.p).normalize(); bindFlex = Math.atan2(_v.copy(limbP).cross(limbC).dot(a), limbP.dot(limbC)); }
      L.min = -bindFlex - lim.ext; L.max = lim.flexMax - bindFlex;
      L.axis = a.applyQuaternion(bP.q.clone().invert()); // parent-local
    } else L.axis = C.axis.clone().applyQuaternion(restRel).normalize(); // child's long axis, parent-local, at rest
    this.limits.push(L);
  }

  /** Soft velocity-level joint limits (Rapier's JS spherical joints take no angular limits). */
  applyLimits(dt) {
    if (!dt) return;
    for (const L of this.limits) {
      if (this.byName[L.P.name] !== L.P || this.byName[L.C.name] !== L.C) continue; // severed
      const rp = L.P.body.rotation(), rc = L.C.body.rotation();
      _qa.set(rp.x, rp.y, rp.z, rp.w);
      _qd.copy(_qa).invert().multiply(_qb.set(rc.x, rc.y, rc.z, rc.w)).multiply(L.restInv); // deviation, parent frame
      if (_qd.w < 0) _qd.set(-_qd.x, -_qd.y, -_qd.z, -_qd.w);
      const a = L.axis, dd = _qd.x * a.x + _qd.y * a.y + _qd.z * a.z;
      const th = 2 * Math.atan2(dd, _qd.w);
      const twistOK = dd * dd + _qd.w * _qd.w > 0.05; // swing near a half turn: twist is ill-defined, fix swing first
      if (twistOK && th < L.min) this.correct(L, _v.copy(a).applyQuaternion(_qa), L.min - th, dt);
      else if (twistOK && th > L.max) this.correct(L, _v.copy(a).applyQuaternion(_qa), L.max - th, dt);
      // swing = deviation with the twist about `a` removed
      _qt.set(a.x * dd, a.y * dd, a.z * dd, _qd.w); const n = _qt.length();
      if (n < 1e-6) continue;
      _qt.x /= n; _qt.y /= n; _qt.z /= n; _qt.w /= n;
      _qd.multiply(_qt.invert());
      if (_qd.w < 0) _qd.set(-_qd.x, -_qd.y, -_qd.z, -_qd.w);
      const phi = 2 * Math.acos(Math.min(1, _qd.w));
      if (phi > L.swing) {
        const sn = Math.sin(phi / 2); if (sn < 1e-5) continue;
        this.correct(L, _v.set(_qd.x / sn, _qd.y / sn, _qd.z / sn).applyQuaternion(_qa), L.swing - phi, dt);
      }
    }
  }

  /** Debug: current bind-relative angle per limited joint vs its range. */
  limitState() {
    return this.limits.filter((L) => this.byName[L.C.name] === L.C && this.byName[L.P.name] === L.P).map((L) => {
      const rp = L.P.body.rotation(), rc = L.C.body.rotation();
      _qa.set(rp.x, rp.y, rp.z, rp.w);
      _qd.copy(_qa).invert().multiply(_qb.set(rc.x, rc.y, rc.z, rc.w)).multiply(L.restInv);
      if (_qd.w < 0) _qd.set(-_qd.x, -_qd.y, -_qd.z, -_qd.w);
      const a = L.axis, dd = _qd.x * a.x + _qd.y * a.y + _qd.z * a.z, th = 2 * Math.atan2(dd, _qd.w);
      _qt.set(a.x * dd, a.y * dd, a.z * dd, _qd.w).normalize(); _qd.multiply(_qt.invert());
      return { j: L.C.name, th: +th.toFixed(2), rng: [+L.min.toFixed(2), +L.max.toFixed(2)], sw: +(2 * Math.acos(Math.min(1, Math.abs(_qd.w)))).toFixed(2), swMax: +L.swing.toFixed(2) };
    });
  }

  /** Steer the child/parent relative spin about world axis `ax` so `err` rad closes over a few steps. */
  correct(L, ax, err, dt) {
    const wp = L.P.body.angvel(), wc = L.C.body.angvel();
    const rel = (wc.x - wp.x) * ax.x + (wc.y - wp.y) * ax.y + (wc.z - wp.z) * ax.z;
    const dv = (err * 0.5) / dt - rel;
    if (err > 0 ? dv <= 0 : dv >= 0) return; // already closing fast enough
    const mp = L.P.body.mass(), mc = L.C.body.mass(), kc = mp / (mp + mc), kp = mc / (mp + mc);
    L.C.body.setAngvel({ x: wc.x + ax.x * dv * kc, y: wc.y + ax.y * dv * kc, z: wc.z + ax.z * dv * kc }, true);
    L.P.body.setAngvel({ x: wp.x - ax.x * dv * kp, y: wp.y - ax.y * dv * kp, z: wp.z - ax.z * dv * kp }, true);
  }

  /** Push the segment nearest to `point` (world) along `dir` (impulse in N·s, scaled by its mass). */
  impulse(point, dir, speed = 3) {
    let best = null, bd = 1e9;
    for (const s of this.segs) { const t = s.body.translation(); const d = _v.set(t.x, t.y, t.z).distanceToSquared(point); if (d < bd) { bd = d; best = s; } }
    if (!best) return;
    const m = best.body.mass();
    best.body.applyImpulseAtPoint({ x: dir.x * speed * m, y: dir.y * speed * m + 0.5 * m, z: dir.z * speed * m }, { x: point.x, y: point.y, z: point.z }, true);
    // wake the chain
    for (const s of this.segs) s.body.wakeUp();
    this.t = Math.min(this.t, 4);
  }

  /** Whole-body shove (stomps, explosions). */
  shove(v) { for (const s of this.segs) { s.body.applyImpulse({ x: v.x * s.body.mass(), y: v.y * s.body.mass(), z: v.z * s.body.mass() }, true); } }

  /** Drop every segment of a severed limb (the limb mesh becomes its own physics prop elsewhere). */
  removePart(part) {
    for (let i = this.segs.length - 1; i >= 0; i--) {
      const s = this.segs[i];
      if (s.part !== part) continue;
      this.world.removeRigidBody(s.body); // also removes its joints
      this.segs.splice(i, 1); delete this.byName[s.name];
    }
  }

  /** Copy body transforms onto the bones; returns false once frozen (bodies removed). */
  sync(dt) {
    if (this.frozen) return false;
    this.t += dt;
    for (const s of this.segs) {
      const t = s.body.translation(), r = s.body.rotation();
      const bone = s.bone, parent = bone.parent;
      parent.updateWorldMatrix(true, false);
      _m.compose(_p.set(t.x, t.y, t.z), _q.set(r.x, r.y, r.z, r.w), s.scale);
      _m.premultiply(_m2.copy(parent.matrixWorld).invert());
      _m.decompose(_v, bone.quaternion, _w);
      if (!s.parent) bone.position.copy(_v); // root segment carries the translation; others keep bone lengths
      bone.updateMatrixWorld(false);
    }
    let sleeping = true;
    for (const s of this.segs) if (!s.body.isSleeping()) { sleeping = false; break; }
    if ((sleeping && this.t > 1.2) || this.t > 9) this.freeze();
    return true;
  }

  freeze() {
    if (this.frozen) return;
    this.frozen = true;
    if (this.limitHook) this.ph.preStep.delete(this.limitHook);
    for (const s of this.segs) this.world.removeRigidBody(s.body);
    this.segs = []; this.joints = []; this.byName = {};
  }

  dispose() { this.freeze(); }
}

const _m2 = new THREE.Matrix4();
const _qa = new THREE.Quaternion(), _qb = new THREE.Quaternion(), _qd = new THREE.Quaternion(), _qt = new THREE.Quaternion();
