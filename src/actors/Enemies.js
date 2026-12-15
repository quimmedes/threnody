// Enemies: Husk (bipedal stalker) and Crawler (rib-legged torso). Skinned GLB models with per-part hit volumes
// (Rapier sensor capsules following bones), nav-graph pathing, perception, attack timing from anim.json hit
// frames, staggers, limb damage + dismemberment (limb mesh baked from the current pose into a physics prop,
// gore stump revealed, arterial spurts), death and corpse handling.
import * as THREE from 'three/webgpu';
import { loadGLTF, fetchJSON, cloneScene, assetExists } from '../core/Assets.js';
import { RAPIER, groups, G } from '../physics/Physics.js';
import { worldPos, rotateBoneWorld } from './IK.js';
import { Ragdoll, RAGDOLL_DEFS, bindPose } from './Ragdoll.js';
import { ensureMaskAttribute } from '../render/Materials.js';

const UP = new THREE.Vector3(0, 1, 0), DOWN = new THREE.Vector3(0, -1, 0);
const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _q = new THREE.Quaternion();
const _eu = new THREE.Euler();

export const ENEMY_TYPES = {
  husk: {
    file: 'husk', hp: 110, radius: 0.36, height: 1.9, walk: 1.1, run: 3.5, turn: 4.5, reach: 1.75, sight: 28, hearing: 22,
    attacks: { attack_swipe: { dmg: 18, range: 1.75, arc: 0.45, lunge: 0.6 }, attack_lunge: { dmg: 26, range: 2.6, arc: 0.6, lunge: 1.6 } },
    limbs: { arm_l: 34, arm_r: 34, leg_l: 44, leg_r: 44, head: 40 },
    parts: [ // [boneA, boneB|null, radius, part, fallbackLen]
      ['head', null, 0.14, 'head', 0.26], ['spine_03', 'neck_01', 0.21, 'torso'], ['spine_01', 'spine_03', 0.2, 'torso'], ['pelvis', 'spine_01', 0.19, 'torso'],
      ['upperarm_l', 'lowerarm_l', 0.075, 'arm_l'], ['lowerarm_l', 'hand_l', 0.065, 'arm_l'], ['upperarm_r', 'lowerarm_r', 0.075, 'arm_r'], ['lowerarm_r', 'hand_r', 0.065, 'arm_r'],
      ['thigh_l', 'calf_l', 0.1, 'leg_l'], ['calf_l', 'foot_l', 0.075, 'leg_l'], ['thigh_r', 'calf_r', 0.1, 'leg_r'], ['calf_r', 'foot_r', 0.075, 'leg_r'],
    ],
    blood: [0.15, 0.018, 0.011],
  },
  crawler: {
    file: 'crawler', hp: 34, radius: 0.45, height: 0.7, walk: 1.2, run: 3.2, turn: 7, reach: 3.4, sight: 22, hearing: 18,
    attacks: { attack_leap: { dmg: 14, range: 3.4, arc: 0.5, lunge: 3.0 } },
    limbs: {},
    parts: [['pelvis', 'spine_02', 0.26, 'torso', 0.4], ['spine_02', 'head', 0.24, 'torso', 0.35], ['head', null, 0.16, 'head', 0.2]],
    blood: [0.13, 0.03, 0.012],
  },
};

const LIMB_MESH = { arm_l: 'arm_l', arm_r: 'arm_r', leg_l: 'leg_l', leg_r: 'leg_r', head: 'head' };
const LIMB_ROOT = { arm_l: 'lowerarm_l', arm_r: 'lowerarm_r', leg_l: 'calf_l', leg_r: 'calf_r', head: 'head' };
const STUMP = { arm_l: 'stump_arm_l', arm_r: 'stump_arm_r', leg_l: 'stump_leg_l', leg_r: 'stump_leg_r', head: 'stump_neck' };

export class Enemies {
  constructor(game) {
    this.game = game;
    this.list = [];
    this.templates = {};
    this.pending = []; // delayed spawns
    this.debris = [];
  }

  async load() {
    for (const [type, cfg] of Object.entries(ENEMY_TYPES)) {
      const url = `${import.meta.env.BASE_URL}assets/models/${cfg.file}.glb`;
      if (await assetExists(url)) {
        try {
          const gltf = await loadGLTF(url);
          const meta = (await fetchJSON(`${import.meta.env.BASE_URL}assets/models/${cfg.file}.anim.json`, {})) || {};
          this.game.materials.apply(gltf.scene);
          this.templates[type] = { scene: gltf.scene, clips: gltf.animations, meta: meta.clips || meta };
          console.log(`[enemies] ${type} loaded: clips ${gltf.animations.map((c) => c.name).join(',')}`);
        } catch (e) { console.warn('[enemies] failed', type, e); }
      }
    }
  }

  spawn(def, delay = 0) {
    if (delay > 0) { this.pending.push({ def, t: delay }); return null; }
    const e = new Enemy(this.game, this, def);
    this.list.push(e);
    return e;
  }

  update(dt) {
    for (const p of this.pending) p.t -= dt;
    const ready = this.pending.filter((p) => p.t <= 0);
    this.pending = this.pending.filter((p) => p.t > 0);
    for (const p of ready) this.spawn(p.def);
    for (const e of this.list) e.update(dt);
    // separation (enemies vs enemies, enemies vs player)
    const P = this.game.player;
    for (let i = 0; i < this.list.length; i++) {
      const a = this.list[i]; if (!a.alive || a.state === 'vent_wait' || a.state === 'vent' || a.state === 'climb') continue;
      for (let j = i + 1; j < this.list.length; j++) {
        const b = this.list[j]; if (!b.alive || b.state === 'vent_wait' || b.state === 'vent' || b.state === 'climb') continue;
        _a.subVectors(a.position, b.position); _a.y = 0; const d = _a.length(), min = a.radius + b.radius;
        if (d < min && d > 1e-4) { _a.multiplyScalar((min - d) / d * 0.5); a.position.add(_a); b.position.sub(_a); }
      }
      if (P && P.alive) {
        _a.subVectors(P.position, a.position); _a.y = 0; const d = _a.length(), min = a.radius + 0.34;
        if (d < min && d > 1e-4 && Math.abs(P.position.y - a.position.y) < 1.2) {
          _a.multiplyScalar((min - d) / d);
          const px = P.position.x, pz = P.position.z;
          P.push(_a.x * 0.6, _a.z * 0.6); // the player's share goes through the character controller
          // whatever the walls refused, the creature takes (so a pinned player isn't squeezed through geometry)
          a.position.x -= _a.x - (P.position.x - px); a.position.z -= _a.z - (P.position.z - pz);
        }
      }
    }
    for (const d of this.debris) d.t += dt;
  }

  clear() { for (const e of this.list) e.dispose(); this.list = []; this.pending = []; }
}

class Enemy {
  constructor(game, mgr, def) {
    this.game = game; this.mgr = mgr; this.def = def;
    this.type = def.type; this.cfg = ENEMY_TYPES[def.type];
    this.id = def.id || def.type + '_' + Math.random().toString(36).slice(2, 6);
    this.position = new THREE.Vector3(...def.pos);
    this.yaw = (def.yaw || 0) * Math.PI / 180;
    this.radius = this.cfg.radius; this.height = this.cfg.height;
    this.hp = this.cfg.hp; this.alive = true; this.downed = false;
    this.limbHP = { ...this.cfg.limbs }; this.severed = new Set();
    this.speed = 0; this.vel = new THREE.Vector3(); this.vy = 0;
    this.t = 0; this.stateT = 0; this.path = null; this.pathT = 0; this.lastSeen = null; this.alert = def.mode !== 'idle' ? 1 : 0;
    this.attackCd = 0.6 + Math.random() * 0.5; this.stagger = 0;
    this.root = new THREE.Group(); this.root.name = 'enemy_' + this.id;
    game.scene.add(this.root);
    this.build();
    this.setState(def.mode === 'vent' ? (def.ventWait === 0 ? 'vent' : 'vent_wait') : def.mode === 'climb' ? 'climb' : def.state || 'chase');
    this.spurts = [];
    game.sound.play(this.type + '_alert', { position: this.position, volume: 1 });
  }

  // ------------------------------------------------------------------ construction
  build() {
    const tpl = this.mgr.templates[this.type];
    if (tpl) {
      this.model = cloneScene(tpl.scene);
      this.root.add(this.model);
      this.bones = {}; this.meshes = {};
      this.model.traverse((o) => {
        if (o.isBone) this.bones[o.name] = o;
        if (o.isMesh) {
          o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false;
          // multi-material nodes are split by GLTFLoader into <node>_1.._N primitives: group them by node name
          const key = o.name.replace(/^(husk|crawler)_/, '').replace(/_\d+$/, '');
          (this.meshes[key] = this.meshes[key] || []).push(o);
          if (/^stump/.test(key)) o.visible = false;
        }
      });
      this.mixer = new THREE.AnimationMixer(this.model);
      this.actions = {};
      for (const c of tpl.clips) {
        const a = this.mixer.clipAction(c);
        const loop = /^(idle|walk|run|crawl)$/.test(c.name);
        a.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce); a.clampWhenFinished = !loop;
        this.actions[c.name] = a;
      }
      this.meta = tpl.meta || {};
      this.locoNames = this.type === 'crawler' ? ['idle', 'crawl'] : ['idle', 'walk', 'run'];
      for (const n of this.locoNames) if (this.actions[n]) { this.actions[n].play(); this.actions[n].setEffectiveWeight(n === 'idle' ? 1 : 0); }
      this.current = null;
    } else {
      this.buildDev();
    }
    this.buildHitVolumes();
  }

  buildDev() {
    // development stand-in until the creature assets exist
    const m = this.game.materials;
    const capsule = new THREE.CapsuleGeometry(this.radius * 0.7, Math.max(0.1, this.height - this.radius * 1.4), 6, 12);
    ensureMaskAttribute(capsule); // creature materials read the Mask (a missing attribute reads as 0: fully occluded)
    const body = new THREE.Mesh(capsule, m.get('M_SkinDead'));
    body.position.y = this.height / 2; body.castShadow = true;
    this.root.add(body);
    this.bones = {}; this.meshes = {}; this.devBody = body;
  }

  buildHitVolumes() {
    const ph = this.game.physics, R = RAPIER;
    this.parts = [];
    const specs = this.bones && Object.keys(this.bones).length ? this.cfg.parts : [[null, null, this.radius, 'torso', this.height]];
    for (const [ba, bb, r, part, flen] of specs) {
      const A = ba ? this.bones[ba] : null; if (ba && !A) continue;
      const B = bb ? this.bones[bb] : null;
      const len = 0.3;
      const body = ph.world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(this.position.x, this.position.y + 1, this.position.z));
      const col = ph.world.createCollider(R.ColliderDesc.capsule(len / 2, r).setSensor(true).setCollisionGroups(groups(G.ENEMY, G.TRIGGER)), body);
      ph.colliderInfo.set(col.handle, { kind: 'enemy', enemy: this, part });
      this.parts.push({ A, B, r, part, flen: flen || 0.25, body, col, halfLen: len / 2 });
    }
  }

  updateHitVolumes() {
    const ph = this.game.physics, R = RAPIER;
    this.root.updateMatrixWorld(true);
    for (const p of this.parts) {
      if (p.disabled) continue;
      let a, b;
      if (!p.A) { a = this.position.clone().add(_a.set(0, this.radius, 0)); b = this.position.clone().add(_b.set(0, this.height - this.radius, 0)); }
      else {
        a = worldPos(p.A, new THREE.Vector3());
        if (p.B) b = worldPos(p.B, new THREE.Vector3());
        else { const q = p.A.getWorldQuaternion(new THREE.Quaternion()); b = a.clone().add(new THREE.Vector3(0, p.flen, 0).applyQuaternion(q)); }
      }
      const mid = a.clone().add(b).multiplyScalar(0.5);
      const dir = b.clone().sub(a); const len = Math.max(0.02, dir.length()); dir.divideScalar(len);
      const hl = Math.max(0.01, len / 2);
      if (Math.abs(hl - p.halfLen) > 0.02) { // resize capsule if bone length differs
        ph.world.removeCollider(p.col, false); ph.colliderInfo.delete(p.col.handle);
        p.col = ph.world.createCollider(R.ColliderDesc.capsule(hl, p.r).setSensor(true).setCollisionGroups(groups(G.ENEMY, G.TRIGGER)), p.body);
        ph.colliderInfo.set(p.col.handle, { kind: 'enemy', enemy: this, part: p.part });
        p.halfLen = hl;
      }
      _q.setFromUnitVectors(UP, dir);
      p.body.setNextKinematicTranslation({ x: mid.x, y: mid.y, z: mid.z });
      p.body.setNextKinematicRotation({ x: _q.x, y: _q.y, z: _q.z, w: _q.w });
    }
  }

  // ------------------------------------------------------------------ animation helpers
  play(name, fade = 0.15, timeScale = 1) {
    const a = this.actions && this.actions[name]; if (!a) return 0;
    if (this.current && this.current !== a) this.current.fadeOut(fade);
    a.reset(); a.setEffectiveTimeScale(timeScale); a.setEffectiveWeight(1); a.fadeIn(fade); a.play();
    this.current = a; this.currentName = name;
    return a.getClip().duration / timeScale;
  }
  stopOverride(fade = 0.25) { if (this.current) { this.current.fadeOut(fade); this.current = null; this.currentName = null; } }
  clipDur(name, fb) { const a = this.actions && this.actions[name]; return a ? a.getClip().duration : fb; }
  hitTimes(name, fb) { const m = this.meta && this.meta[name]; return (m && (m.hitFrames || m.hits)) || fb; }

  setLoco(speed, dt) {
    if (!this.actions) return;
    const override = this.current ? Math.min(1, this.current.getEffectiveWeight()) : 0;
    const L = 1 - override;
    if (this.type === 'crawler') {
      const s = this.cfg.run; const w = THREE.MathUtils.clamp(speed / 0.6, 0, 1);
      this.actions.idle && this.actions.idle.setEffectiveWeight((1 - w) * L);
      if (this.actions.crawl) { this.actions.crawl.setEffectiveWeight(w * L); this.actions.crawl.setEffectiveTimeScale(Math.max(0.4, speed / ((this.meta.crawl && this.meta.crawl.speed) || s))); }
      return;
    }
    const walkS = (this.meta.walk && this.meta.walk.speed) || this.cfg.walk, runS = (this.meta.run && this.meta.run.speed) || 4.6;
    let wi = 0, ww = 0, wr = 0;
    if (speed < 0.1) wi = 1; else if (speed < walkS) { ww = speed / walkS; wi = 1 - ww; } else { wr = THREE.MathUtils.clamp((speed - walkS) / (runS * 0.75 - walkS), 0, 1); ww = 1 - wr; }
    this._ww = ww; this._wr = wr;
    this.actions.idle && this.actions.idle.setEffectiveWeight(wi * L);
    if (this.actions.walk) { this.actions.walk.setEffectiveWeight(ww * L); this.actions.walk.setEffectiveTimeScale(THREE.MathUtils.clamp(speed / walkS, 0.6, 1.6)); }
    if (this.actions.run) { this.actions.run.setEffectiveWeight(wr * L); this.actions.run.setEffectiveTimeScale(THREE.MathUtils.clamp(speed / (runS * 0.8), 0.7, 1.3)); }
  }

  // ------------------------------------------------------------------ state machine
  setState(s) { this.state = s; this.stateT = 0; this.onEnter && this.onEnter(s); this.enter(s); }

  enter(s) {
    const P = this.game.player;
    if (s === 'vent_wait') {
      // something is moving inside the duct: the grille rattles, dust sifts out, then it bursts
      this.root.visible = false;
      this.stateDur = this.def.ventWait ?? (this.type === 'crawler' ? 1.3 : 1.8);
      this.grille = this.findGrille();
      this.scuttle = this.game.sound.play('vent_scuttle', { position: this.position.clone(), volume: 1 });
    } else if (s === 'vent') {
      // emerge from a wall vent: pop the grille, crawl/drop out
      this.root.visible = true;
      if (this.scuttle) { this.scuttle.stop(0.15); this.scuttle = null; }
      this.ventFrom = this.position.clone();
      this.ventDir = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
      this.popGrille();
      this.game.sound.play('vent_burst', { position: this.position, volume: 1 });
      if (this.actions && this.actions.emerge) { this.emergeDur = this.play('emerge', 0.05); }
      else this.emergeDur = this.type === 'crawler' ? 0.9 : 1.6;
      const floor = this.game.physics.raycast(this.position.clone().addScaledVector(this.ventDir, 0.9), new THREE.Vector3(0, -1, 0), 4, G.WORLD);
      this.ventFloorY = floor ? floor.point.y : this.position.y - 1;
    } else if (s === 'climb') {
      this.climbTo = this.position.clone();
      const floor = this.game.physics.raycast(this.climbTo.clone().add(_a.set(0, 1, 0)), new THREE.Vector3(0, -1, 0), 3, G.WORLD);
      if (floor) this.climbTo.y = floor.point.y;
      this.position.y = this.climbTo.y - 1.6;
      if (this.actions && this.actions.emerge) this.emergeDur = this.play('emerge', 0.05); else this.emergeDur = 1.5;
    } else if (s === 'chase') {
      this.stopOverride(0.3);
      this.repath = 0;
      if (!this.screamed && this.type === 'husk' && Math.random() < 0.6 && P && this.position.distanceTo(P.position) > 6 && this.actions?.scream) { this.screamed = true; this.setState('scream'); }
    } else if (s === 'scream') {
      this.stateDur = this.play('scream', 0.15) || 1.2;
      this.game.sound.play('husk_scream', { position: this.position, volume: 1 });
    } else if (s === 'attack') {
      this.attackName = this.pickAttack();
      const A = this.cfg.attacks[this.attackName];
      this.stateDur = this.play(this.attackName, 0.1) || (this.type === 'crawler' ? 1.0 : 1.2);
      this.hits = (this.hitTimes(this.attackName, [this.stateDur * 0.45])).map((t) => ({ t, done: false }));
      this.lungeDist = A.lunge; this.attackDef = A;
      this.game.sound.play(this.type + '_attack', { position: this.position, volume: 1 });
    } else if (s === 'stagger') {
      this.stateDur = this.play('hit_react', 0.06) || 0.45;
    } else if (s === 'dead') {
      this.alive = false;
      this.stateDur = this.play('death', 0.12) || 1.6;
      this.game.sound.play(this.type + '_death', { position: this.position, volume: 1 });
      this.game.events.emit('enemyKilled', this);
      for (const p of this.parts) if (p.part !== 'torso') { /* corpse limbs stay shootable */ }
    }
  }

  pickAttack() {
    const names = Object.keys(this.cfg.attacks).filter((n) => !this.actions || this.actions[n] || !Object.keys(this.actions).length);
    const P = this.game.player; const d = P ? this.position.distanceTo(P.position) : 1;
    const armless = this.severed.has('arm_l') && this.severed.has('arm_r');
    if (this.type === 'husk') return (armless || d > 2.0) && names.includes('attack_lunge') ? 'attack_lunge' : (names.includes('attack_swipe') ? 'attack_swipe' : names[0] || 'attack_swipe');
    return names[0] || 'attack_leap';
  }

  update(dt) {
    this.t += dt; this.stateT += dt;
    const P = this.game.player;
    const toP = P ? P.position.clone().sub(this.position) : new THREE.Vector3(); toP.y = 0;
    const dist = toP.length();
    this.attackCd = Math.max(0, this.attackCd - dt);
    let desiredSpeed = 0, faceTarget = null;
    const crippled = this.severed.has('leg_l') || this.severed.has('leg_r');
    const runSpeed = crippled ? 0.9 : this.cfg.run;

    switch (this.state) {
      case 'idle':
        if (this.canSee(P, dist) || dist < 5) this.setState('chase');
        break;
      case 'vent_wait': {
        const g = this.grille;
        if (g) {
          g.userData.q0 = g.userData.q0 || g.quaternion.clone();
          const amp = 0.035 * (0.4 + 0.6 * Math.min(1, this.stateT / this.stateDur));
          const knock = Math.sin(this.stateT * 37) * Math.sin(this.stateT * 11.3) > 0.35 ? 1 : 0.2;
          g.quaternion.copy(g.userData.q0).multiply(_q.setFromEuler(_eu.set((Math.random() - 0.5) * amp * knock, 0, (Math.random() - 0.5) * amp * knock)));
          if (Math.random() < dt * 5) this.game.fx.dustPuff(g.getWorldPosition(new THREE.Vector3()), this.ventDirOut(), 2, [0.3, 0.3, 0.28]);
        }
        if (this.stateT >= this.stateDur) { if (g && g.userData.q0) g.quaternion.copy(g.userData.q0); this.setState('vent'); }
        break;
      }
      case 'vent': {
        const k = Math.min(1, this.stateT / this.emergeDur);
        if (!this.actions || !this.actions.emerge) {
          // procedural: slide out horizontally, then drop under gravity
          const out = Math.min(1, k / 0.5);
          this.position.copy(this.ventFrom).addScaledVector(this.ventDir, out * 0.9);
          if (k > 0.5) { this.vy -= 18 * dt; this.position.y = Math.max(this.ventFloorY, this.position.y + this.vy * dt); }
        } else {
          // clip carries the motion inside the creature's local space; keep root at the floor in front of the vent
          this.position.set(this.ventFrom.x, this.ventFloorY, this.ventFrom.z);
        }
        if (k >= 1) { this.position.y = this.ventFloorY; this.vy = 0; if (this.actions?.emerge) this.position.addScaledVector(this.ventDir, 0.6); this.setState('chase'); }
        break;
      }
      case 'climb': {
        const k = Math.min(1, this.stateT / this.emergeDur);
        const e = 1 - Math.pow(1 - k, 3);
        this.position.y = this.climbTo.y - 1.6 * (1 - e);
        faceTarget = P ? P.position : null;
        if (k >= 1) { this.position.y = this.climbTo.y; this.setState('chase'); }
        break;
      }
      case 'scream':
        faceTarget = P.position;
        if (this.stateT >= this.stateDur) this.setState('chase');
        break;
      case 'chase': {
        if (!P || !P.alive) { desiredSpeed = 0; break; }
        this.repath -= dt;
        if (this.repath <= 0 || !this.path) {
          this.repath = 0.45 + Math.random() * 0.2;
          const direct = dist < 3.5 && Math.abs(P.position.y - this.position.y) < 0.6;
          this.path = direct ? [P.position.clone()] : (this.game.level.nav && this.game.level.nav.findPath(this.position, P.position)) || [P.position.clone()];
        }
        // follow path
        let target = this.path[0];
        while (target && this.path.length > 1 && _a.subVectors(target, this.position).setY(0).length() < 0.6) { this.path.shift(); target = this.path[0]; }
        if (target) {
          faceTarget = target;
          // lurching speed modulation (husk) / skittering bursts (crawler)
          const lurch = this.type === 'husk' ? 0.75 + 0.35 * Math.sin(this.t * 3.1 + this.position.x) : 0.85 + 0.25 * Math.sin(this.t * 7.3);
          desiredSpeed = (dist > 4 ? runSpeed : Math.max(this.cfg.walk * 1.2, runSpeed * 0.65)) * lurch;
        }
        if (dist < this.cfg.reach && this.attackCd <= 0 && Math.abs(P.position.y - this.position.y) < 1.0) {
          const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
          if (fwd.dot(toP.clone().normalize()) > 0.6) this.setState('attack');
        }
        if (this.state === 'chase') this.watchStuck(dt, P, dist);
        break;
      }
      case 'attack': {
        const A = this.attackDef;
        const k = this.stateT / this.stateDur;
        // lunge window: the clip's airborne span when it has one (crawler leap), else the strike window
        const M = this.meta && this.meta[this.attackName];
        const md = (M && M.duration) || this.stateDur;
        const w0 = M && M.airborne ? M.airborne[0] / md : 0.25, w1 = M && M.airborne ? M.airborne[1] / md : 0.6;
        if (k < w0 + 0.05) faceTarget = P.position; // track during wind-up only
        if (k > w0 && k < w1) {
          const lunge = (M && M.leapDistance) || A.lunge;
          // ease the leap distance over the airborne span (fast take-off, slowing into the landing)
          const v = lunge / (this.stateDur * (w1 - w0)) * 2 * (1 - (k - w0) / (w1 - w0)); // integrates to `lunge`
          this.position.addScaledVector(_b.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)), v * dt * (dist > 0.9 ? 1 : 0));
        }
        for (const h of this.hits) {
          if (!h.done && this.stateT >= h.t) {
            h.done = true;
            const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
            const inArc = dist > 0.01 ? fwd.dot(toP.clone().normalize()) > A.arc : true;
            if (P.alive && dist < A.range + 0.35 && inArc && Math.abs(P.position.y - this.position.y) < 1.2) {
              P.damage(A.dmg, fwd.clone(), this.type);
              this.game.fx?.blood(P.position.clone().add(_a.set(0, 1.3, 0)), fwd, fwd.clone().negate(), { amount: 0.6, color: [0.2, 0.02, 0.014], splatter: true });
              this.game.sound.play('player_hurt', { position: P.position, volume: 1 });
            } else this.game.sound.play('whoosh', { position: this.position, volume: 0.7 });
          }
        }
        if (this.stateT >= this.stateDur) { this.attackCd = this.type === 'crawler' ? 1.2 : 0.9 + Math.random() * 0.6; this.setState('chase'); }
        break;
      }
      case 'stagger':
        if (this.stateT >= this.stateDur) this.setState('chase');
        break;
      case 'dead':
        break;
    }

    // ---- locomotion integration (ground-snapped)
    if (this.alive && this.state !== 'vent' && this.state !== 'climb') {
      this.speed = THREE.MathUtils.damp(this.speed, desiredSpeed, desiredSpeed > this.speed ? 3.5 : 6, dt);
      if (faceTarget) {
        const dx = faceTarget.x - this.position.x, dz = faceTarget.z - this.position.z;
        if (dx * dx + dz * dz > 1e-4) { const ty = Math.atan2(dx, dz); let d = ty - this.yaw; d = Math.atan2(Math.sin(d), Math.cos(d)); this.yaw += THREE.MathUtils.clamp(d, -this.cfg.turn * dt, this.cfg.turn * dt); }
      }
      if (this.state === 'chase') {
        const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
        const next = this.position.clone().addScaledVector(fwd, this.speed * dt);
        // wall check (keep out of geometry if the path smoothing cut a corner)
        const reachW = this.radius + this.speed * dt + 0.05;
        let hit = this.game.physics.raycast(this.position.clone().add(_a.set(0, 0.5, 0)), fwd, reachW, G.WORLD);
        // walkable slopes and stair risers are not walls: a low hit with the body-height ray clear and a tread
        // within a step ahead gets climbed (the ground snap lifts the body onto it)
        if (hit && hit.normal.y > 0.55) hit = null;
        if (hit && !this.game.physics.raycast(this.position.clone().add(_a.set(0, 1.15, 0)), fwd, reachW + 0.15, G.WORLD)) {
          const tread = this.game.physics.raycast(_b.copy(this.position).addScaledVector(fwd, reachW).setY(this.position.y + 1.1), DOWN, 1.3, G.WORLD);
          if (tread && tread.point.y - this.position.y < 0.62) hit = null;
        }
        // ledge guard: never step off a catwalk/platform edge (ground must exist just ahead of the feet)
        const ahead = _b.copy(this.position).addScaledVector(fwd, this.radius * 0.6 + this.speed * dt);
        const ground = this.game.physics.raycast(ahead.setY(this.position.y + 0.5), DOWN, 1.4, G.WORLD);
        if (!ground) {
          // slide along the edge instead: try the two perpendiculars, keep whichever still has floor
          const side = _a.set(fwd.z, 0, -fwd.x);
          for (const sgn of [1, -1]) {
            const probe = this.position.clone().addScaledVector(side, sgn * (this.radius + 0.3)).setY(this.position.y + 0.5);
            if (this.game.physics.raycast(probe, DOWN, 1.4, G.WORLD)) { this.position.addScaledVector(side, sgn * this.speed * dt * 0.6); break; }
          }
          this.edgeStuck = (this.edgeStuck || 0) + dt;
          if (this.edgeStuck > 0.6) { this.path = null; this.repath = 0; this.edgeStuck = 0; }
        } else if (!hit) { this.position.copy(next); this.edgeStuck = 0; }
        else { const slide = fwd.clone().projectOnPlane(hit.normal).setY(0); this.position.addScaledVector(slide, this.speed * dt * 0.8); }
      }
      // ground snap
      const g = this.game.physics.raycast(this.position.clone().add(_a.set(0, 0.6, 0)), new THREE.Vector3(0, -1, 0), 2.5, G.WORLD);
      if (g) { const dy = g.point.y - this.position.y; this.position.y += THREE.MathUtils.clamp(dy, -8 * dt, 8 * dt); this.vy = 0; }
      else { this.vy -= 18 * dt; this.position.y += this.vy * dt; if (this.position.y < -60) this.kill(); }
    }
    this.root.position.copy(this.position);
    this.root.rotation.y = this.yaw;
    if (this.mixer) {
      if (this.alive) this.setLoco(this.state === 'chase' ? this.speed : 0, dt);
      if (this.ragdoll) {
        this.ragdollLive = this.ragdoll.sync(dt);
        const pp = this.poolPending;
        if (pp && (pp.t += dt) > 0.9) {
          const pel = this.ragdoll.byName.pelvis, v = pel && pel.body.linvel();
          if (!this.ragdollLive || pp.t > 2.5 || (v && v.x * v.x + v.y * v.y + v.z * v.z < 0.09)) {
            const a = worldPos(this.bones.pelvis, new THREE.Vector3()), b = this.bones.spine_03 ? worldPos(this.bones.spine_03, new THREE.Vector3()) : a.clone();
            this.spawnPool(a.lerp(b, 0.5), 7);
            this.poolPending = null;
          }
        }
      }
      else if (!(this.state === 'dead' && this.stateT > this.stateDur + 0.5)) this.mixer.update(dt);
      this.proceduralLook(P, dt);
      this.audioTick(dt);
    } else if (this.devBody) {
      this.devBody.rotation.x = this.state === 'dead' ? Math.min(Math.PI / 2, this.stateT * 3) : Math.sin(this.t * 6) * 0.05;
    }
    if (this.ragdoll ? (this.ragdollLive || !this.ragdollHitDone) : !(this.state === 'dead' && this.stateT > this.stateDur + 1)) {
      this.updateHitVolumes();
      if (this.ragdoll && !this.ragdollLive) this.ragdollHitDone = true; // one last refresh at the final pose
    }
    // stump spurts
    for (const s of this.spurts) {
      s.t += dt; if (s.t > s.dur) continue;
      s.acc += dt * 14 * (1 - s.t / s.dur);
      while (s.acc >= 1) { s.acc -= 1; const p = worldPos(s.bone, new THREE.Vector3()); const d = s.dir(); this.game.fx?.blood(p, d, d, { amount: 0.25, color: this.cfg.blood, splatter: Math.random() < 0.15 }); }
    }
  }

  proceduralLook(P, dt) {
    if (!P || !this.alive || !this.bones.head || this.state === 'attack' || this.state === 'vent' || this.state === 'vent_wait') return;
    const head = this.bones.head;
    const hp = worldPos(head, new THREE.Vector3());
    const want = P.position.clone().add(_a.set(0, 1.5, 0)).sub(hp).normalize();
    const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
    const yawD = THREE.MathUtils.clamp(Math.atan2(fwd.clone().cross(want).y, fwd.dot(want)), -0.8, 0.8);
    // occasional violent head tics
    this.tic = (this.tic || 0) - dt; if (this.tic < -2 - Math.random() * 3) this.tic = 0.18;
    const tic = this.tic > 0 ? Math.sin(this.t * 60) * 0.25 : 0;
    rotateBoneWorld(head, _q.setFromAxisAngle(UP, yawD * 0.6 + tic));
  }

  canSee(P, dist) {
    if (!P || !P.alive || dist > this.cfg.sight) return false;
    const eye = this.position.clone().add(_a.set(0, this.height * 0.85, 0));
    const tgt = P.position.clone().add(_b.set(0, 1.4, 0));
    const dir = tgt.clone().sub(eye); const L = dir.length(); dir.normalize();
    return !this.game.physics.raycast(eye, dir, L - 0.3, G.WORLD);
  }

  /** Creature foley: footsteps from clip foot contacts, joint creaks, growls, wet breathing loop. */
  audioTick(dt) {
    const snd = this.game.sound; if (!snd) return;
    const T = this.type;
    if (this.alive && this.state === 'chase' && this.speed > 0.2 && this.actions) {
      const n = (this._wr || 0) > (this._ww || 0) ? 'run' : 'walk';
      const a = this.actions[n] || this.actions.crawl;
      const m = (this.meta && (this.meta[n] || this.meta.crawl)) || null;
      if (a && m && m.footContacts) {
        const t = a.time, st = this._stepT || (this._stepT = {});
        const prev = st[n] ?? t;
        for (const fc of m.footContacts) {
          const x = Array.isArray(fc[0]) ? fc[0][0] : fc[0];
          const crossed = prev <= t ? (prev < x && t >= x) : (prev < x || t >= x);
          if (crossed) this.stepSound(n === 'run');
        }
        st[n] = t;
      } else {
        this._stepAcc = (this._stepAcc || 0) + dt * this.speed / (T === 'crawler' ? 0.45 : 0.8);
        if (this._stepAcc >= 1) { this._stepAcc -= 1; this.stepSound(false); }
      }
    }
    if (this.alive) {
      this._vocT = (this._vocT ?? (0.8 + Math.random() * 2.5)) - dt;
      if (this._vocT <= 0) {
        const chasing = this.state === 'chase';
        this._vocT = chasing ? 1.6 + Math.random() * 2.4 : 4 + Math.random() * 7;
        const at = this.bones && this.bones.head ? this.bones.head : this.root;
        if (Math.random() < 0.55) snd.play(T + '_growl', { object: at, volume: chasing ? 1 : 0.65 });
        else snd.play(T + '_joint', { object: at, volume: 0.7 });
      }
      if (!this.breathLoop && this.state !== 'vent_wait') this.breathLoop = T === 'crawler'
        ? snd.play('crawler_skitter', { object: this.root, volume: 0.0001, fadeIn: 0.3, offset: 'random' })
        : snd.play('husk_idle_loop', { object: this.root, loop: true, volume: 0.55, fadeIn: 0.8, offset: 'random' });
      // the crawler's skitter loop follows its speed (silent when still)
      if (T === 'crawler' && this.breathLoop && this.breathLoop.setVolume) this.breathLoop.setVolume(Math.min(1, (this.speed || 0) / 2.5) * 0.7);
    } else if (this.breathLoop) { this.breathLoop.stop(0.8); this.breathLoop = null; }
  }

  /** One creature footfall: wet organic slap, plus the metal under it (grating rings, puddles splash). */
  stepSound(run) {
    const g = this.game, snd = g.sound, T = this.type, p = this.position;
    snd.play(T + '_step', { position: p, volume: run ? 1 : 0.7 });
    const lvl = g.level, wet = g.fx && g.fx.isWet && g.fx.isWet(p);
    if (wet) { snd.play('footstep_water', { position: p, volume: run ? 0.8 : 0.5 }); g.fx.splash(p.clone().setY(p.y + 0.02), run ? 0.9 : 0.5); }
    else if (lvl.surfaceAt && lvl.surfaceAt(p) === 'grate') snd.play('footstep_grate', { position: p, volume: (T === 'crawler' ? 0.25 : 0.45) * (run ? 1.2 : 1), pitch: T === 'crawler' ? 1.25 : 0.85 });
  }

  ventDirOut() { return new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw)); }

  findGrille() {
    const lvl = this.game.level; let best = null, bd = 1.6;
    lvl.root.traverse((o) => { if (/vent_grille/.test(o.name) && o.visible && !o.userData.popped) { const d = o.getWorldPosition(_a).distanceTo(this.position); if (d < bd) { bd = d; best = o; } } });
    return best;
  }

  popGrille() {
    // find a vent grille piece near the spawn and launch it as a physics prop
    const best = this.grille || this.findGrille();
    if (!best || best.userData.popped) return;
    best.userData.popped = true;
    this.game.scene.attach(best);
    const box = new THREE.Box3().setFromObject(best); const size = box.getSize(new THREE.Vector3());
    const ctr = box.getCenter(new THREE.Vector3()).sub(best.position).applyQuaternion(best.quaternion.clone().invert());
    const e = this.game.physics.addDynamic(best, { type: 'box', hx: Math.max(0.02, size.x / 2), hy: Math.max(0.02, size.y / 2), hz: Math.max(0.02, size.z / 2), offset: ctr }, { mass: 6, info: { kind: 'prop' } });
    const d = this.ventDir || new THREE.Vector3(1, 0, 0);
    e.body.applyImpulse({ x: d.x * 14, y: 3, z: d.z * 14 }, true);
    e.body.applyTorqueImpulse({ x: Math.random() - 0.5, y: Math.random() - 0.5, z: Math.random() - 0.5 }, true);
  }

  // ------------------------------------------------------------------ stuck recovery
  /** Chasing but going nowhere (off the nav graph, wedged, or no route to the player) for a few seconds: put the
   *  creature back on the graph, or, when there is no route at all, let it come at the player from somewhere it can. */
  watchStuck(dt, P, dist) {
    const w = this.stuckW || (this.stuckW = { p: this.position.clone(), t: 0, nr: 0, chk: Math.random() * 0.5 });
    const dy = Math.abs(P.position.y - this.position.y);
    // no route at all (dropped into the pit, below a catwalk): it can still walk about, so progress alone won't tell
    if ((w.chk -= dt) <= 0) {
      w.chk = 0.5;
      const nav = this.game.level.nav;
      w.nr = (dy > 1.5 && nav && !nav.findPath(this.position, P.position)) ? w.nr + 0.5 : 0;
      if (w.nr >= 4) { w.nr = 0; if (this.relocate(P)) return; }
    }
    if ((dist < 2.5 && dy < 1.2) || this.position.distanceToSquared(w.p) > 0.35 * 0.35) { w.p.copy(this.position); w.t = 0; return; }
    w.t += dt;
    if (w.t < 3.5) return;
    w.p.copy(this.position); w.t = 0;
    const nav = this.game.level.nav; if (!nav) return;
    const here = nav.nearest(this.position, 3);
    const onGraph = here && here.p.distanceTo(this.position) < 1.2;
    const route = onGraph && nav.findPath(this.position, P.position);
    if (onGraph && route && route.length > 1) { this.path = null; this.repath = 0; return; } // a route exists: just repath
    if (!onGraph && here && Math.abs(here.p.y - this.position.y) < 1.5 && nav.findPath(here.p, P.position)) {
      this.position.copy(here.p); this.vy = 0; this.path = null; this.repath = 0; // nudge back onto the graph
      return;
    }
    this.relocate(P);
  }

  /** No route from here: re-enter from a graph node on the player's level, out of sight, 7-16 m away. */
  relocate(P) {
    const nav = this.game.level.nav, cam = this.game.camera; if (!nav || !P) return false;
    const camPos = cam.getWorldPosition(_a.clone()), camDir = cam.getWorldDirection(_b.clone());
    let best = null, bs = Infinity;
    for (const n of nav.nodes || []) {
      if (!n.edges.length || Math.abs(n.p.y - P.position.y) > 0.8) continue;
      const d = n.p.distanceTo(P.position); if (d < 7 || d > 16) continue;
      const v = n.p.clone().setY(n.p.y + 0.8).sub(camPos); const vl = v.length(); v.divideScalar(vl);
      const inView = v.dot(camDir) > 0.35 && !this.game.physics.raycast(camPos, v, vl - 0.3, G.WORLD);
      const score = Math.abs(d - 10) + (inView ? 50 : 0);
      if (score < bs) { bs = score; best = n; }
    }
    if (!best || bs >= 50 || !nav.findPath(best.p, P.position)) return false;
    this.position.copy(best.p); this.vy = 0; this.path = null; this.repath = 0;
    this.root.visible = true;
    this.setState('chase');
    return true;
  }

  // ------------------------------------------------------------------ damage
  onHit({ point, dir, normal, part = 'torso', damage = 20, source = 'rivet', impulse = 0 }) {
    const fx = this.game.fx;
    this.lastHit = { point: point.clone(), dir: dir.clone(), part, source };
    fx?.blood(point, dir, normal || dir.clone().negate(), { amount: source === 'stomp' ? 1.6 : 1, color: this.cfg.blood });
    this.game.sound.play('flesh_impact', { position: point, volume: 1 });
    this.game.events.emit('noise', point, 10);
    if (!this.alive) { // corpse: limbs can still be severed, stomps splatter, shots shove the ragdoll
      if (this.limbHP[part] !== undefined && !this.severed.has(part)) { this.limbHP[part] -= damage * 1.5; if (this.limbHP[part] <= 0) this.sever(part, dir); }
      if (this.ragdoll && !this.ragdoll.frozen) this.ragdoll.impulse(point, dir, source === 'stomp' ? 1.2 : 2.2 + (impulse || 0) * 0.3);
      return;
    }
    // emerging (in the duct, sliding out, hauling itself over the edge): it takes the hit but can't be knocked out of the
    // emergence, a stagger there would leave it inside the wall or under the catwalk. A shot into a rattling vent makes it burst now.
    const emerging = this.state === 'vent_wait' || this.state === 'vent' || this.state === 'climb';
    if (this.state === 'vent_wait') this.stateT = Math.max(this.stateT, this.stateDur);
    if (emerging) damage *= 0.6;
    // limbs are the efficient target (severing deals a large chunk of damage); with a 34-damage rivet a husk falls
    // to two arm shots, two head shots (the second takes the head off) or five in the torso, a crawler to one in
    // the head or two in the body
    const mult = part === 'head' ? 1 : part === 'torso' ? 0.7 : 0.5;
    this.hp -= damage * mult * (source === 'stomp' && this.downed ? 2.5 : 1);
    let severedNow = false;
    if (this.limbHP[part] !== undefined && !this.severed.has(part)) {
      this.limbHP[part] -= damage;
      if (this.limbHP[part] <= 0) { this.sever(part, dir); this.hp -= 42; severedNow = true; }
    }
    this.alert = 1;
    const legs = this.severed.has('leg_l') && this.severed.has('leg_r');
    if (this.severed.size >= 3 || this.hp <= 0) { this.kill(dir); return; }
    if (legs || (this.type === 'husk' && (this.severed.has('leg_l') || this.severed.has('leg_r')))) this.downed = true;
    this.staggerCd = this.staggerCd || 0;
    const wantStagger = severedNow || source === 'melee' || damage >= 30 && Math.random() < 0.5 || Math.random() < 0.3;
    if (wantStagger && !emerging && this.t > this.staggerCd && (this.state !== 'attack' || severedNow || source === 'melee')) {
      this.staggerCd = this.t + 1.1;
      this.setState('stagger');
      this.position.addScaledVector(dir.clone().setY(0).normalize(), 0.12 + (impulse || 0) * 0.04);
    }
  }

  kill(dir) {
    if (!this.alive) return;
    this.hp = 0;
    this.setState('dead');
    this.startRagdoll(dir);
    // a ragdoll pools where it comes to rest (under the torso, spreading); a clip death pools where it stands
    if (this.ragdoll) this.poolPending = { t: 0 };
    else this.spawnPool(this.position.clone(), 0);
  }

  spawnPool(at, grow) {
    const fx = this.game.fx; if (!fx) return;
    at.y = fx.floorBelow(at.clone().add(_a.set(0, 0.6, 0)), 2) + 0.01;
    fx.bloodPool(at, this.type === 'crawler' ? 0.9 : 1.4, this.cfg.blood.map((c) => c * 0.55), grow);
  }

  /** Hand the skeleton to physics: the corpse falls with the shot's momentum (husk; others keep the death clip). */
  startRagdoll(dir) {
    const defs = RAGDOLL_DEFS[this.type];
    if (!defs || !this.bones || !this.mixer || this.game.params?.has('noragdoll')) return;
    this.root.position.copy(this.position); this.root.rotation.y = this.yaw;
    this.mixer.update(1 / 60); // settle the death-clip blend's first frame into the pose we hand over
    this.root.updateMatrixWorld(true);
    const d = (dir || _a.set(0, 0, 0)).clone().setY(0);
    const v = this.vel.clone().setY(0).multiplyScalar(0.6).addScaledVector(d.lengthSq() > 1e-4 ? d.normalize() : d, 1.4);
    const skinned = Object.values(this.meshes || {}).flat().find((m) => m.isSkinnedMesh);
    const tpl = this.mgr.templates[this.type];
    if (tpl && !tpl.bind) tpl.bind = bindPose(skinned); // per creature type, from the shared inverse bind matrices
    const rd = new Ragdoll(this.game.physics, this.bones, defs, v, tpl?.bind || bindPose(skinned));
    if (!rd.ok) { rd.dispose(); return; }
    for (const n of this.locoNames || []) this.actions[n]?.stop();
    this.current?.stop?.();
    this.ragdoll = rd;
    const lh = this.lastHit;
    if (lh) rd.impulse(lh.point, lh.dir, 2.6);
    this.game.events.emit('ragdoll', this);
  }

  sever(part, dir) {
    if (this.ragdoll) this.ragdoll.removePart(part);
    this.severed.add(part);
    const meshKey = LIMB_MESH[part];
    const meshes = (this.meshes && this.meshes[meshKey]) || [];
    const bone = this.bones && (this.bones[LIMB_ROOT[part]] || this.bones[part === 'head' ? 'neck_01' : null]);
    const fx = this.game.fx;
    const at = bone ? worldPos(bone, new THREE.Vector3()) : this.position.clone().add(_a.set(0, 1.2, 0));
    fx?.blood(at, dir, dir.clone().negate(), { amount: 2.2, color: this.cfg.blood });
    this.game.sound.play('dismember', { position: at, volume: 1 });
    this.game.cameraRig?.addTrauma(0.15);
    for (const p of this.parts) if (p.part === part) { p.disabled = true; p.body.setTranslation({ x: 0, y: -999, z: 0 }, false); p.body.setNextKinematicTranslation({ x: 0, y: -999, z: 0 }); }
    if (meshes.length && meshes[0].isSkinnedMesh) {
      const limb = bakeSkinned(meshes);
      if (limb) {
        this.game.scene.add(limb.mesh);
        const size = limb.size;
        const shape = limb.hull ? { type: 'hull', points: limb.hull } : { type: 'capsule', hh: Math.max(0.05, Math.max(size.x, size.y, size.z) / 2 - 0.06), r: Math.max(0.04, Math.min(size.x, size.y, size.z) / 2) };
        const e = this.game.physics.addDynamic(limb.mesh, shape, { mass: part === 'head' ? 5 : 8, info: { kind: 'prop' }, group: G.DEBRIS, angularDamping: 0.8 });
        e.body.applyImpulse({ x: dir.x * 6, y: 2.5, z: dir.z * 6 }, true);
        e.body.applyTorqueImpulse({ x: (Math.random() - 0.5) * 2, y: (Math.random() - 0.5) * 2, z: (Math.random() - 0.5) * 2 }, true);
        this.mgr.debris.push({ mesh: limb.mesh, phys: e, t: 0 });
      }
      for (const m of meshes) m.visible = false;
    }
    for (const st of (this.meshes && this.meshes[STUMP[part]]) || []) st.visible = true;
    const parentBone = bone && bone.parent;
    if (parentBone) this.spurts.push({ bone: parentBone, t: 0, dur: 2.2, acc: 0, dir: () => new THREE.Vector3(Math.sin(this.yaw + 1.5), 0.5, Math.cos(this.yaw + 1.5)).normalize() });
    this.game.events.emit('dismember', this, part);
  }

  dispose() {
    if (this.ragdoll) { this.ragdoll.dispose(); this.ragdoll = null; }
    if (this.breathLoop) { this.breathLoop.stop(0.2); this.breathLoop = null; }
    if (this.scuttle) { this.scuttle.stop(0.2); this.scuttle = null; }
    const ph = this.game.physics;
    for (const p of this.parts) { ph.colliderInfo.delete(p.col.handle); ph.world.removeRigidBody(p.body); }
    this.root.removeFromParent();
  }
}

/** Bake skinned primitives (one limb) in their current pose into a world-space group (for severed limbs). */
function bakeSkinned(list) {
  const v = new THREE.Vector3();
  const baked = [];
  const box = new THREE.Box3();
  for (const sm of list) {
    const g = sm.geometry; const pos = g.getAttribute('position'); if (!pos) continue;
    sm.updateMatrixWorld(true);
    if (sm.skeleton) sm.skeleton.update();
    const out = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) { sm.getVertexPosition(i, v); v.applyMatrix4(sm.matrixWorld); out[i * 3] = v.x; out[i * 3 + 1] = v.y; out[i * 3 + 2] = v.z; box.expandByPoint(v); }
    const ng = new THREE.BufferGeometry();
    ng.setAttribute('position', new THREE.BufferAttribute(out, 3));
    for (const k of ['uv', 'color']) if (g.getAttribute(k)) ng.setAttribute(k, g.getAttribute(k));
    if (g.index) ng.setIndex(g.index);
    baked.push({ geo: ng, mat: sm.material, name: sm.name });
  }
  if (!baked.length) return null;
  const ctr = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
  const group = new THREE.Group(); group.name = list[0].name.replace(/_\d+$/, '') + '_severed';
  group.position.copy(ctr);
  const pts = [];
  for (const b of baked) {
    b.geo.translate(-ctr.x, -ctr.y, -ctr.z);
    b.geo.computeVertexNormals();
    const m = new THREE.Mesh(b.geo, b.mat); m.castShadow = true; m.receiveShadow = true; m.name = b.name + '_severed';
    group.add(m);
    const pa = b.geo.getAttribute('position'); const step = Math.max(1, Math.floor(pa.count / 80));
    for (let i = 0; i < pa.count; i += step) pts.push(pa.getX(i), pa.getY(i), pa.getZ(i));
  }
  return { mesh: group, size, hull: new Float32Array(pts) };
}
