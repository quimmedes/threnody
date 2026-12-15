// Analytic two-bone IK (law of cosines) with pole vector, plus helpers to rotate bones in world space.
import * as THREE from 'three/webgpu';

const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3(), _t = new THREE.Vector3();
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _pq = new THREE.Quaternion();
const _v1 = new THREE.Vector3(), _v2 = new THREE.Vector3(), _axis = new THREE.Vector3();

export function worldPos(o, out = new THREE.Vector3()) { return o.getWorldPosition(out); }

/** Rotate `bone` by world-space quaternion q (pre-multiplied in world frame). */
export function rotateBoneWorld(bone, q) {
  bone.parent.getWorldQuaternion(_pq);
  // local' = parentInv * q * parent * local
  const inv = _pq.clone().invert();
  bone.quaternion.premultiply(inv.multiply(q).multiply(_pq));
  bone.updateMatrixWorld(true);
}

/** Rotate bone so that direction from its world position to `childWorld` turns towards `targetWorld`. */
export function aimBone(bone, childWorld, targetWorld, weight = 1) {
  worldPos(bone, _a);
  _v1.copy(childWorld).sub(_a).normalize();
  _v2.copy(targetWorld).sub(_a).normalize();
  _q.setFromUnitVectors(_v1, _v2);
  if (weight < 1) _q.slerp(_q2.identity(), 1 - weight);
  rotateBoneWorld(bone, _q);
}

/**
 * Two-bone IK: A (root, e.g. thigh), B (mid, e.g. calf), C (end, e.g. foot). Places C at target, bends toward pole.
 * weight blends from current pose (0) to solved (1).
 */
export function twoBoneIK(A, B, C, target, pole, weight = 1) {
  if (weight <= 0) return;
  const qA0 = A.quaternion.clone(), qB0 = B.quaternion.clone();
  A.updateMatrixWorld(true);
  worldPos(A, _a); worldPos(B, _b); worldPos(C, _c);
  const lab = _a.distanceTo(_b), lbc = _b.distanceTo(_c);
  _t.copy(target);
  let lat = _a.distanceTo(_t);
  lat = THREE.MathUtils.clamp(lat, Math.abs(lab - lbc) + 1e-4, lab + lbc - 1e-4);
  // current and desired interior angles
  const ac = _v1.copy(_c).sub(_a), lac = ac.length();
  const cosA0 = THREE.MathUtils.clamp((_b.clone().sub(_a)).normalize().dot(ac.clone().normalize()), -1, 1);
  const cosB0 = THREE.MathUtils.clamp((_a.clone().sub(_b)).normalize().dot(_c.clone().sub(_b).normalize()), -1, 1);
  const cosA1 = THREE.MathUtils.clamp((lab * lab + lat * lat - lbc * lbc) / (2 * lab * lat), -1, 1);
  const cosB1 = THREE.MathUtils.clamp((lab * lab + lbc * lbc - lat * lat) / (2 * lab * lbc), -1, 1);
  const a0 = Math.acos(cosA0), b0 = Math.acos(cosB0), a1 = Math.acos(cosA1), b1 = Math.acos(cosB1);
  // bend axis: perpendicular to plane (A,B,C); fallback to pole plane if straight
  _axis.copy(_c).sub(_a).cross(_b.clone().sub(_a));
  if (_axis.lengthSq() < 1e-10) _axis.copy(_c).sub(_a).cross(pole.clone().sub(_a));
  _axis.normalize();
  // rotate B (knee) then A (hip) about the bend axis
  rotateBoneWorld(B, _q.setFromAxisAngle(_axis, b1 - b0));
  rotateBoneWorld(A, _q.setFromAxisAngle(_axis, a0 - a1));
  // swing A so that A->C points at target
  worldPos(C, _c);
  _v1.copy(_c).sub(_a).normalize(); _v2.copy(_t).sub(_a).normalize();
  rotateBoneWorld(A, _q.setFromUnitVectors(_v1, _v2));
  // twist around A->T so B lies in plane of pole
  if (pole) {
    worldPos(B, _b);
    const at = _v2;
    const pb = _b.clone().sub(_a); pb.addScaledVector(at, -pb.dot(at));
    const pp = pole.clone().sub(_a); pp.addScaledVector(at, -pp.dot(at));
    if (pb.lengthSq() > 1e-8 && pp.lengthSq() > 1e-8) {
      pb.normalize(); pp.normalize();
      let ang = Math.acos(THREE.MathUtils.clamp(pb.dot(pp), -1, 1));
      if (pb.clone().cross(pp).dot(at) < 0) ang = -ang;
      rotateBoneWorld(A, _q.setFromAxisAngle(at, ang));
    }
  }
  if (weight < 1) {
    A.quaternion.slerpQuaternions(qA0, A.quaternion.clone(), weight);
    B.quaternion.slerpQuaternions(qB0, B.quaternion.clone(), weight);
    A.updateMatrixWorld(true);
  }
}

/** Simple critically-damped spring for scalar/vector secondary motion. */
export class Spring {
  constructor(k = 120, d = 14) { this.k = k; this.d = d; this.x = 0; this.v = 0; }
  update(target, dt) { const a = (target - this.x) * this.k - this.v * this.d; this.v += a * dt; this.x += this.v * dt; return this.x; }
  impulse(v) { this.v += v; }
}
