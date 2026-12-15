// Player avatar: rigged engineer (engineer.glb) with layered animation (lower/upper/full/additive), phase-synced
// locomotion blending, aim offset on the spine, left-hand weapon IK, foot IK, procedural flinch & breathing.
// Falls back to a dev capsule if the character asset is not available yet.
import * as THREE from 'three/webgpu';
import { WeaponDisplay } from './WeaponDisplay.js';
import { loadGLTF, fetchJSON, assetExists } from '../core/Assets.js';
import { twoBoneIK, rotateBoneWorld, worldPos, Spring } from './IK.js';
import { G } from '../physics/Physics.js';

const _fs = new THREE.Vector3(), _down = new THREE.Vector3(0, -1, 0);

const UPPER_ROOT = 'spine_01';
const LOWER_BONES = /^(root|pelvis|thigh|calf|foot|ball)/;
const _v = new THREE.Vector3(), _v2 = new THREE.Vector3(), _q = new THREE.Quaternion();

function collectNames(root) { const s = new Set(); root.traverse((o) => s.add(o.name)); return s; }

function filterClip(clip, keep, name) {
  // clone: glTF clips may share keyframe accessors (GLTFLoader reuses the typed arrays), and
  // makeClipAdditive mutates track values in place, which would corrupt every clip sharing them
  const tracks = clip.tracks.filter((t) => keep(t.name.split('.')[0])).map((t) => t.clone());
  const c = new THREE.AnimationClip(name, clip.duration, tracks);
  return c;
}

export class PlayerAvatar {
  constructor(game, player) {
    this.game = game; this.player = player;
    this.object = new THREE.Group(); this.object.name = 'Avatar';
    this.mixer = null; this.bones = {};
    this.aimBlend = 0; this.actionBlend = 0; this.upperAction = null; this.fullAction = null;
    this.phase = 0;
    this.flinch = { x: new Spring(160, 16), y: new Spring(160, 16) };
    this.time = 0;
    this.footIKWeight = 1;
  }

  async load() {
    let gltf = null;
    try {
      if (await assetExists(import.meta.env.BASE_URL + 'assets/models/engineer.glb')) gltf = await loadGLTF(import.meta.env.BASE_URL + 'assets/models/engineer.glb');
    } catch (e) { console.warn('[avatar] engineer.glb load failed', e); }
    if (!gltf) return this.buildDevAvatar();
    this.meta = (await fetchJSON(import.meta.env.BASE_URL + 'assets/models/engineer.anim.json', {})) || {};
    const model = gltf.scene;
    this.game.materials.apply(model, { hero: true }); // hero: suit materials take the Vitae spine wash
    model.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false; } });
    this.object.add(model);
    this.model = model;
    model.traverse((o) => { if (o.isBone || o.type === 'Bone' || o.isObject3D) if (o.name) this.bones[o.name] = this.bones[o.name] || o; });
    const b = this.bones;
    this.muzzle = b.muzzle || null; this.laser = b.laser_emitter || null; this.foregrip = b.foregrip_ik || null; this.eject = b.eject || null;
    if (b.RivetDriver) this.readout = new WeaponDisplay(this.game, b.RivetDriver);
    // spine light material (health)
    // animation setup
    this.mixer = new THREE.AnimationMixer(model);
    const clips = {}; for (const c of gltf.animations) clips[c.name] = c;
    this.clips = clips;
    // bone sets
    const upperSet = new Set();
    if (b[UPPER_ROOT]) b[UPPER_ROOT].traverse((o) => upperSet.add(o.name));
    const isUpper = (n) => upperSet.has(n);
    const isLower = (n) => !upperSet.has(n);
    const mk = (name, filter, suffix, loop = true) => {
      if (!clips[name]) return null;
      const c = filter ? filterClip(clips[name], filter, name + suffix) : clips[name];
      const a = this.mixer.clipAction(c);
      a.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce); a.clampWhenFinished = !loop;
      a.enabled = true; a.setEffectiveWeight(0); a.play();
      return a;
    };
    const L = {}, U = {}, F = {};
    for (const n of ['idle', 'walk', 'run', 'walk_b', 'walk_l', 'walk_r']) { L[n] = mk(n, isLower, '_lo'); U[n] = mk(n, isUpper, '_up'); }
    U.idle_aim = mk('idle_aim', isUpper, '_up');
    for (const n of ['reload', 'interact']) { if (clips[n]) { const a = this.mixer.clipAction(filterClip(clips[n], isUpper, n + '_up')); a.setLoop(THREE.LoopOnce); a.clampWhenFinished = true; U[n] = a; } }
    for (const n of ['melee', 'stomp', 'hit_front', 'hit_back', 'death', 'turn_l', 'turn_r']) {
      if (clips[n]) { const a = this.mixer.clipAction(clips[n]); a.setLoop(THREE.LoopOnce); a.clampWhenFinished = true; F[n] = a; }
    }
    // additive recoil
    if (clips.fire) {
      const add = THREE.AnimationUtils.makeClipAdditive(filterClip(clips.fire, isUpper, 'fire_add'));
      const a = this.mixer.clipAction(add); a.blendMode = THREE.AdditiveAnimationBlendMode; a.setLoop(THREE.LoopOnce); a.clampWhenFinished = false; this.fireAdd = a;
    }
    this.L = L; this.U = U; this.F = F;
    this.speeds = { walk: (this.meta.walk && this.meta.walk.speed) || 1.45, run: (this.meta.run && this.meta.run.speed) || 4.2, side: (this.meta.walk_l && this.meta.walk_l.speed) || 1.2 };
    // heel-strike phases per locomotion clip (normalised), from anim.json footContacts [[foot_l intervals],[foot_r intervals]]
    this.strikes = {};
    for (const [n, m] of Object.entries(this.meta)) {
      if (!m || !m.footContacts || !m.duration) continue;
      this.strikes[n] = m.footContacts.map((iv) => {
        const wraps = iv.some((x) => x[1] >= m.duration - 1e-3);
        const starts = iv.filter((x) => !(x[0] <= 1e-4 && wraps && iv.length > 1)).map((x) => x[0] / m.duration);
        return starts.length ? starts[0] : 0;
      });
    }
    console.log('[avatar] engineer loaded; clips:', Object.keys(clips).join(','));
    this.hasRig = !!(b.pelvis && b.thigh_l && b.calf_l && b.foot_l);
  }

  buildDevAvatar() {
    // development stand-in (only used until engineer.glb exists)
    const m = this.game.materials;
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.3, 1.2, 8, 16), m.get('M_ArmorPlate'));
    body.position.y = 0.92; body.castShadow = true;
    const spine = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.6, 0.06), m.get('M_SpineLight'));
    spine.position.set(0, 1.25, -0.3);
    const gun = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.16, 0.6), m.get('M_GunMetal'));
    gun.position.set(0.22, 1.25, 0.35); gun.castShadow = true;
    this.object.add(body, spine, gun);
    for (const o of [body, spine, gun]) m.apply(o, {});
    body.material = m.get('M_ArmorPlate'); spine.material = m.get('M_SpineLight'); gun.material = m.get('M_GunMetal');
    this.devGun = gun;
    this.muzzle = new THREE.Object3D(); this.muzzle.position.set(0, 0, 0.32); gun.add(this.muzzle);
    this.laser = this.muzzle;
  }

  getMuzzle(out = new THREE.Vector3()) {
    if (this.muzzle) return this.muzzle.getWorldPosition(out);
    return out.copy(this.player.position).add(_v.set(0, 1.4, 0));
  }

  getFlashlightTransform() {
    const pos = new THREE.Vector3(), dir = new THREE.Vector3();
    const src = this.laser || this.muzzle;
    const rig = this.game.cameraRig;
    if (src && (this.player.aiming || !this.hasRig)) {
      src.getWorldPosition(pos);
      dir.copy(rig.aimPoint).sub(pos).normalize();
    } else {
      // low-ready: light follows where the gun points (slightly down) but leans to camera direction
      this.getMuzzle(pos);
      const camDir = rig.forward.clone();
      const facing = new THREE.Vector3(Math.sin(this.player.yaw), 0, Math.cos(this.player.yaw));
      dir.copy(camDir).lerp(facing, 0.35).add(new THREE.Vector3(0, -0.12, 0)).normalize();
    }
    if (!this.hasRig) { pos.copy(this.player.position).add(new THREE.Vector3(0, 1.45, 0)).addScaledVector(rig.forward, 0.3); dir.copy(rig.aimPoint).sub(pos).normalize(); }
    return { pos, dir };
  }

  playHit(fromFront, amount) {
    this.flinch.x.impulse((fromFront ? -1 : 1) * (2.5 + amount * 0.08));
    this.flinch.y.impulse((Math.random() - 0.5) * 3);
    if (this.F && this.F[fromFront ? 'hit_front' : 'hit_back'] && !this.fullAction) this.playFull(fromFront ? 'hit_front' : 'hit_back', 0.08, 0.6);
  }

  playDeath() { if (this.F && this.F.death) this.playFull('death', 0.15, 99); }

  /** Back on its feet (respawn): drops the held death clip and any action in flight. */
  reset() {
    for (const act of [this.fullAction, this.upperAction]) if (act) { act.a.setEffectiveWeight(0); act.a.stop(); }
    this.fullAction = this.upperAction = null;
    this.aimBlend = 0;
  }

  playFull(name, fadeIn = 0.15, weightHold = 1) {
    const a = this.F && this.F[name]; if (!a) return 0;
    a.reset(); a.setEffectiveWeight(1); a.play();
    this.fullAction = { a, name, t: 0, fadeIn, dur: a.getClip().duration };
    return a.getClip().duration;
  }

  playUpper(name) {
    const a = this.U && this.U[name]; if (!a) return 0;
    a.reset(); a.play();
    this.upperAction = { a, name, t: 0, dur: a.getClip().duration };
    return a.getClip().duration;
  }

  playFire() { if (this.fireAdd) { this.fireAdd.reset(); this.fireAdd.setEffectiveWeight(1); this.fireAdd.play(); } }

  clipDuration(name) { const c = this.clips && this.clips[name]; return c ? c.duration : 0.8; }

  /** Heel strike: surface from the floor collider under the foot, puddles from FX leak list. */
  footstep(foot, speed, run) {
    const g = this.player.game, b = this.bones;
    const bone = foot === 0 ? b.foot_l : b.foot_r;
    const pos = bone ? bone.getWorldPosition(new THREE.Vector3()) : this.player.position.clone();
    let surface = 'plate';
    const hit = g.physics.raycast(_fs.set(pos.x, pos.y + 0.4, pos.z), _down, 1.2, G.WORLD);
    if (hit && ((hit.info && hit.info.surface === 'grate') || (g.level.surfaceAt && g.level.surfaceAt(hit.point) === 'grate'))) surface = 'grate';
    if (g.fx && g.fx.isWet && g.fx.isWet(pos)) surface = 'water';
    const vol = (run ? 1.0 : 0.62) * (this.player.aiming ? 0.8 : 1) * THREE.MathUtils.clamp(speed / 1.2, 0.5, 1.15);
    g.sound.footstep(surface, { position: pos, volume: vol, run });
    if (surface === 'water' && g.fx.splash) g.fx.splash(hit ? hit.point : pos, run ? 1 : 0.6);
    this.player.lastFootstep = { t: this.time, surface, run };
    if (run) g.events.emit('noise', { pos, radius: 9, kind: 'step' });
  }

  update(dt, ctx) {
    this.time += dt;
    const p = this.player;
    if (!this.mixer) { // dev avatar: aim gun toward aim point
      if (this.devGun) { this.devGun.lookAt(ctx.aimPoint); }
      return;
    }
    // ---------------- locomotion parameters
    const vel = p.actualVel || new THREE.Vector3();
    const speed = vel.length();
    const fwd = new THREE.Vector3(Math.sin(p.yaw), 0, Math.cos(p.yaw));
    const right = new THREE.Vector3(fwd.z, 0, -fwd.x);
    const vf = vel.dot(fwd), vr = vel.dot(right);
    const aimTarget = (p.aiming || (p.weapon && p.weapon.recentlyFired > 0)) && p.alive ? 1 : 0;
    this.aimBlend = THREE.MathUtils.damp(this.aimBlend, aimTarget, 10, dt);
    const a = this.aimBlend;
    const S = this.speeds;
    // explore weights (idle/walk/run)
    let wI = 0, wW = 0, wR = 0;
    if (speed < 0.08) wI = 1;
    else if (speed < S.walk) { const t = speed / S.walk; wI = 1 - t; wW = t; }
    else { const t = Math.min(1, (speed - S.walk) / (S.run - S.walk)); wW = 1 - t; wR = t; }
    // aim directional weights
    const mag = Math.max(1e-4, Math.abs(vf) + Math.abs(vr));
    const dirF = Math.max(0, vf) / mag, dirB = Math.max(0, -vf) / mag, dirL = Math.max(0, -vr) / mag, dirR = Math.max(0, vr) / mag;
    const moveA = THREE.MathUtils.clamp(speed / S.side, 0, 1);
    // phase-synchronised cycle duration
    const durOf = (n) => (this.clips[n] ? this.clips[n].duration : 1);
    const cycle = wR > 0 ? THREE.MathUtils.lerp(durOf('walk'), durOf('run'), wR) : durOf('walk');
    const rate = speed < 0.08 ? 0 : (wR > 0 ? 1 : Math.max(0.6, speed / S.walk));
    const prevPhase = this.phase;
    this.phase = (this.phase + dt * rate / cycle) % 1;
    if (rate > 0 && p.grounded && p.alive && !this.fullAction) {
      const clipN = wR > 0.5 ? 'run' : (a > 0.5 && dirB > 0.6 ? 'walk_b' : a > 0.5 && dirL > 0.6 ? 'walk_l' : a > 0.5 && dirR > 0.6 ? 'walk_r' : 'walk');
      const st = this.strikes[clipN] || this.strikes.walk || [0, 0.5];
      for (let f = 0; f < st.length; f++) {
        const x = st[f];
        const crossed = prevPhase <= this.phase ? (prevPhase < x && this.phase >= x) : (prevPhase < x || this.phase >= x);
        if (crossed) this.footstep(f, speed, wR > 0.5);
      }
    }
    const setLoco = (set, n, w) => { const act = set[n]; if (!act) return; act.setEffectiveWeight(w); if (n !== 'idle') { act.time = this.phase * act.getClip().duration; act.timeScale = 0; } };
    const full = this.fullAction ? Math.min(1, this.fullAction.t / this.fullAction.fadeIn) : 0;
    const layer = 1 - full;
    // lower body
    const lowerExplore = (1 - a) * layer, lowerAim = a * layer;
    setLoco(this.L, 'idle', (wI * lowerExplore) + (1 - moveA) * lowerAim);
    setLoco(this.L, 'walk', wW * lowerExplore + dirF * moveA * lowerAim);
    setLoco(this.L, 'run', wR * lowerExplore);
    setLoco(this.L, 'walk_b', dirB * moveA * lowerAim);
    setLoco(this.L, 'walk_l', dirL * moveA * lowerAim);
    setLoco(this.L, 'walk_r', dirR * moveA * lowerAim);
    if (this.L.idle) this.L.idle.timeScale = 1;
    // upper body
    let upAct = 0;
    if (this.upperAction) {
      const ua = this.upperAction; ua.t += dt;
      upAct = Math.min(1, ua.t / 0.15) * Math.min(1, (ua.dur - ua.t) / 0.2 + 0.0001);
      if (ua.t >= ua.dur) { ua.a.setEffectiveWeight(0); ua.a.stop(); this.upperAction = null; upAct = 0; }
      else ua.a.setEffectiveWeight(upAct * layer);
    }
    const upLoco = (1 - upAct) * layer;
    setLoco(this.U, 'idle', wI * (1 - a) * upLoco);
    setLoco(this.U, 'walk', wW * (1 - a) * upLoco);
    setLoco(this.U, 'run', wR * (1 - a) * upLoco);
    for (const n of ['walk_b', 'walk_l', 'walk_r']) setLoco(this.U, n, 0);
    if (this.U.idle_aim) this.U.idle_aim.setEffectiveWeight(a * upLoco);
    if (this.U.idle) this.U.idle.timeScale = 1;
    // full body action
    if (this.fullAction) {
      const fa = this.fullAction; fa.t += dt;
      const fadeOut = fa.name === 'death' ? 1 : Math.min(1, (fa.dur - fa.t) / 0.25);
      fa.a.setEffectiveWeight(Math.min(1, fa.t / fa.fadeIn) * Math.max(0, fadeOut));
      if (fa.t >= fa.dur && fa.name !== 'death') { fa.a.stop(); this.fullAction = null; }
    }
    this.mixer.update(dt);
    this.model.updateMatrixWorld(true);

    // ---------------- procedural layers
    const b = this.bones;
    if (!this.hasRig) return;
    // breathing (chest rise) + flinch
    const breath = Math.sin(this.time * (1.6 + p.exertion * 2.2)) * (0.012 + p.exertion * 0.02);
    const fx = this.flinch.x.update(0, dt), fy = this.flinch.y.update(0, dt);
    if (b.spine_02) { rotateBoneWorld(b.spine_02, _q.setFromAxisAngle(right, breath + fx * 0.05)); }
    if (b.spine_01) { rotateBoneWorld(b.spine_01, _q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), fy * 0.04)); }
    // aim offset: rotate spine so the weapon points at the aim point
    if (a > 0.01 && p.alive && this.muzzle) {
      const target = ctx.aimPoint;
      for (let iter = 0; iter < 2; iter++) {
        const muz = worldPos(this.muzzle, new THREE.Vector3());
        const grip = b.hand_r ? worldPos(b.hand_r, new THREE.Vector3()) : muz;
        const cur = muz.clone().sub(grip).normalize();
        const want = target.clone().sub(grip).normalize();
        const q = new THREE.Quaternion().setFromUnitVectors(cur, want);
        const share = [b.spine_01, b.spine_02, b.spine_03].filter(Boolean);
        const qPart = new THREE.Quaternion().slerp(q, a / share.length);
        for (const bone of share) rotateBoneWorld(bone, qPart);
      }
    } else if (b.head && p.alive) {
      // look around with the camera a little
      const camF = ctx.cam.forward.clone(); camF.y *= 0.6; camF.normalize();
      const headW = worldPos(b.head, new THREE.Vector3());
      const headF = fwd.clone();
      const yawDiff = Math.atan2(headF.clone().cross(camF).y, headF.dot(camF));
      const qy = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.clamp(yawDiff, -0.9, 0.9) * 0.45);
      rotateBoneWorld(b.head, qy);
      void headW;
    }
    // left hand on the foregrip
    if (this.foregrip && b.upperarm_l && b.lowerarm_l && b.hand_l && p.alive && !(this.upperAction && this.upperAction.name === 'reload')) {
      const tgt = worldPos(this.foregrip, new THREE.Vector3());
      const elbowPole = worldPos(b.lowerarm_l, new THREE.Vector3()).add(right.clone().multiplyScalar(-0.3)).add(new THREE.Vector3(0, -0.4, 0));
      twoBoneIK(b.upperarm_l, b.lowerarm_l, b.hand_l, tgt, elbowPole, 0.9);
    }
    // foot IK (stairs / uneven decks)
    if (p.grounded && p.alive && b.foot_l && b.foot_r) this.footIK(dt, fwd);
  }

  footIK(dt, fwd) {
    const b = this.bones, ph = this.game.physics, P = this.player;
    const res = [];
    for (const side of ['l', 'r']) {
      const foot = b['foot_' + side];
      const fp = worldPos(foot, new THREE.Vector3());
      const origin = new THREE.Vector3(fp.x, P.position.y + 0.6, fp.z);
      const hit = ph.raycast(origin, new THREE.Vector3(0, -1, 0), 1.3, G.WORLD);
      const ankleH = fp.y - P.position.y; // animated ankle height above capsule floor
      const groundY = hit ? hit.point.y : P.position.y;
      res.push({ side, foot, fp, target: new THREE.Vector3(fp.x, groundY + Math.max(ankleH, 0.08), fp.z), off: groundY - P.position.y, normal: hit ? hit.normal : new THREE.Vector3(0, 1, 0) });
    }
    const minOff = Math.min(res[0].off, res[1].off, 0);
    this.pelvisOff = THREE.MathUtils.damp(this.pelvisOff || 0, minOff, 12, dt);
    if (Math.abs(this.pelvisOff) < 0.005 && Math.abs(res[0].off) < 0.01 && Math.abs(res[1].off) < 0.01) return;
    b.pelvis.position.y += this.pelvisOff / (b.pelvis.parent.getWorldScale(_v).y || 1);
    b.pelvis.updateMatrixWorld(true);
    for (const r of res) {
      const thigh = b['thigh_' + r.side], calf = b['calf_' + r.side];
      const knee = worldPos(calf, new THREE.Vector3()).addScaledVector(fwd, 0.5);
      twoBoneIK(thigh, calf, r.foot, r.target, knee, 1);
    }
  }
}
