// Cinematic over-the-shoulder camera: spring-smoothed pivot, explore/aim/sprint framing, collision (sphere
// cast), trauma-based shake, recoil kick, subtle handheld drift, FOV transitions.
import * as THREE from 'three/webgpu';
import { G } from '../physics/Physics.js';

const tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3();

function noise1(t, s) { // smooth value noise
  const i = Math.floor(t), f = t - i; const u = f * f * (3 - 2 * f);
  const h = (n) => { const x = Math.sin(n * 91.345 + s * 47.12) * 43758.5453; return x - Math.floor(x); };
  return (h(i) * (1 - u) + h(i + 1) * u) * 2 - 1;
}

export class CameraRig {
  constructor(camera, physics) {
    this.camera = camera; this.physics = physics;
    this.yaw = 0; this.pitch = -0.08;
    this.pivot = new THREE.Vector3();
    this.pivotVel = new THREE.Vector3();
    this.dist = 2.4; this.distVel = 0;
    this.aimT = 0; this.sprintT = 0;
    this.trauma = 0; this.time = 0;
    this.kick = new THREE.Vector2(); this.kickVel = new THREE.Vector2();
    this.shoulder = 1; // 1 right, -1 left
    this.fovBase = 55;
    this.forward = new THREE.Vector3();
    this.cinematic = null; // { pos, look, fov, blend }
    this.aimPoint = new THREE.Vector3();
  }

  addTrauma(t) { this.trauma = Math.min(1, this.trauma + t); }
  addRecoil(pitchUp, yawJitter) { this.kickVel.x += pitchUp; this.kickVel.y += yawJitter; }

  update(dt, target, input, state) {
    this.time += dt;
    // look input
    const sens = state.aiming ? 0.62 : 1.0;
    this.yaw -= input.lookX * sens;
    this.pitch -= input.lookY * sens;
    this.pitch = THREE.MathUtils.clamp(this.pitch, -1.15, 0.95);
    // recoil spring (adds to view, recovers)
    this.kickVel.x -= this.kick.x * 90 * dt; this.kickVel.y -= this.kick.y * 90 * dt;
    this.kickVel.multiplyScalar(Math.exp(-14 * dt));
    this.kick.addScaledVector(this.kickVel, dt);

    this.aimT = THREE.MathUtils.damp(this.aimT, state.aiming ? 1 : 0, 9, dt);
    this.sprintT = THREE.MathUtils.damp(this.sprintT, state.sprinting ? 1 : 0, 4, dt);

    // pivot follows target (shoulder height), critically damped spring
    const desiredPivot = tmp.copy(target).add(tmp2.set(0, state.crouch ? 1.25 : 1.58, 0));
    const k = 120, c = 2 * Math.sqrt(k) * 1.0;
    const acc = desiredPivot.clone().sub(this.pivot).multiplyScalar(k).addScaledVector(this.pivotVel, -c);
    this.pivotVel.addScaledVector(acc, dt);
    this.pivot.addScaledVector(this.pivotVel, dt);
    if (this.pivot.distanceTo(desiredPivot) > 3) { this.pivot.copy(desiredPivot); this.pivotVel.set(0, 0, 0); }

    // framing
    const a = this.aimT, s = this.sprintT * (1 - a);
    // aim framing: tight over the right shoulder, hero on the left third, muzzle line clear of the body
    const right = THREE.MathUtils.lerp(0.62, 0.56, a) * this.shoulder;
    const up = THREE.MathUtils.lerp(0.1, 0.02, a) + s * 0.05;
    const back = THREE.MathUtils.lerp(2.45, 1.32, a) + s * 0.35;
    const fov = THREE.MathUtils.lerp(this.fovBase, 42, a) + s * 4;

    const pitch = this.pitch + this.kick.x, yaw = this.yaw + this.kick.y;
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(q);
    const rightV = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
    const upV = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
    // offset from pivot: lateral first (shoulder), then back
    const lateral = this.pivot.clone().addScaledVector(rightV, right).addScaledVector(upV, up);
    // collision for lateral move
    const latDir = lateral.clone().sub(this.pivot); const latLen = latDir.length(); latDir.normalize();
    const latHit = this.physics.sphereCast(this.pivot, latDir, 0.18, latLen, G.WORLD);
    const latPos = this.pivot.clone().addScaledVector(latDir, Math.max(0, latHit - 0.05));
    const backDir = fwd.clone().negate();
    const hit = this.physics.sphereCast(latPos, backDir, 0.2, back, G.WORLD);
    const wantDist = Math.max(0.35, hit - 0.06);
    // pull in fast, ease out slow
    this.dist = wantDist < this.dist ? THREE.MathUtils.damp(this.dist, wantDist, 30, dt) : THREE.MathUtils.damp(this.dist, wantDist, 4, dt);
    const camPos = latPos.addScaledVector(backDir, this.dist);

    // handheld drift + shake
    this.trauma = Math.max(0, this.trauma - dt * 0.9);
    const sh = this.trauma * this.trauma;
    const t = this.time;
    const drift = 0.0035 * (1 - a * 0.6);
    const shakeYaw = sh * 0.06 * noise1(t * 22, 1) + drift * noise1(t * 0.6, 7);
    const shakePitch = sh * 0.06 * noise1(t * 22, 2) + drift * noise1(t * 0.5, 9);
    const shakeRoll = sh * 0.05 * noise1(t * 18, 3) + drift * 0.5 * noise1(t * 0.4, 11);
    camPos.addScaledVector(rightV, sh * 0.05 * noise1(t * 25, 4)).addScaledVector(upV, sh * 0.05 * noise1(t * 25, 5));

    const cam = this.camera;
    if (this.cinematic) {
      const cb = this.cinematic;
      cb.blend = Math.min(1, (cb.blend || 0) + dt / (cb.blendTime || 1.2));
      const e = cb.blend * cb.blend * (3 - 2 * cb.blend);
      cam.position.lerpVectors(camPos, cb.pos, e);
      const look = new THREE.Vector3().copy(camPos).add(fwd).lerp(cb.look, e);
      cam.lookAt(look);
      cam.fov = THREE.MathUtils.lerp(fov, cb.fov || fov, e);
    } else {
      cam.position.copy(camPos);
      cam.quaternion.copy(new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch + shakePitch, yaw + shakeYaw, shakeRoll, 'YXZ')));
      cam.fov = fov;
    }
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();
    this.forward.copy(fwd);

    // aim point: ray from camera center into world
    const ray = this.physics.raycast(cam.position, fwd, 80, G.WORLD | G.ENEMY | G.PROP);
    this.aimPoint.copy(ray ? ray.point : cam.position.clone().addScaledVector(fwd, 80));
    this.aimHit = ray;
    return this.aimPoint;
  }
}
