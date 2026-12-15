// Rivet Driver: pneumatic industrial rivet gun repurposed as a weapon. Hitscan heated rivets fired from the
// muzzle toward the camera aim point, magazine + reserve, reload as an upper-body action, laser sight,
// recoil (camera spring + additive animation), impact routing (enemies / props / world), melee & stomp.
import * as THREE from 'three/webgpu';
import { G } from '../physics/Physics.js';
import { transparentMRT } from '../render/PostFX.js';

const tmp = new THREE.Vector3();

export const WEAPON = { mag: 10, damage: 34, cooldown: 0.34, spread: 0.0035, range: 70, reloadTime: 1.8 };

export class RivetDriver {
  constructor(game, player) {
    this.game = game; this.player = player;
    this.mag = WEAPON.mag; this.reserve = 30; this.maxReserve = 120;
    this.cooldown = 0; this.recentlyFired = 0; this.reloading = false;
    this.meleeCd = 0;
    // laser sight: thin additive line + dot
    const g = new THREE.BufferGeometry();
    this.laserPos = new THREE.BufferAttribute(new Float32Array(6), 3).setUsage(THREE.DynamicDrawUsage);
    this.laserCol = new THREE.BufferAttribute(new Float32Array([1.3, 0.05, 0.03, 0.08, 0.0, 0.0]), 3);
    g.setAttribute('position', this.laserPos); g.setAttribute('color', this.laserCol);
    const mat = new THREE.LineBasicNodeMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
    mat.mrtNode = transparentMRT;
    this.laser = new THREE.LineSegments(g, mat); this.laser.frustumCulled = false; this.laser.visible = false; this.laser.renderOrder = 5;
    game.scene.add(this.laser);
    this.laserA = 0;
  }

  /** Respawn state: nothing in flight (a reload cut short by death never clears its flag), a full magazine and
   *  enough rivets in reserve to fight the encounter again. */
  rearm() {
    this.reloading = false; this.cooldown = 0; this.meleeCd = 0;
    this.mag = WEAPON.mag; this.reserve = Math.max(this.reserve, 20);
  }

  canFire() { return this.player.alive && this.player.aiming && !this.reloading && this.cooldown <= 0 && !(this.player.action && !this.player.action.canMove); }

  update(dt, input, rig) {
    const p = this.player;
    this.cooldown = Math.max(0, this.cooldown - dt);
    this.recentlyFired = Math.max(0, this.recentlyFired - dt);
    this.meleeCd = Math.max(0, this.meleeCd - dt);
    p.avatar?.readout?.update(dt, this);
    if (!p.alive) { this.laser.visible = false; return; }
    // fire
    if (input.firePressed && p.aiming) {
      if (this.canFire()) { if (this.mag > 0) this.fire(rig); else this.dryFire(); }
    }
    if ((input.reload || (input.firePressed && this.mag === 0 && p.aiming && this.reserve > 0)) && !this.reloading && this.mag < WEAPON.mag && this.reserve > 0) this.reload();
    if (input.melee && this.meleeCd <= 0 && !p.action) this.melee();
    if (input.stomp && this.meleeCd <= 0 && !p.action) this.stomp();
    // laser sight
    this.laserA = THREE.MathUtils.damp(this.laserA, p.aiming && !this.reloading ? 1 : 0, 14, dt);
    if (this.laserA > 0.02) {
      const from = p.avatar.getMuzzle(new THREE.Vector3());
      const dir = rig.aimPoint.clone().sub(from).normalize();
      const hit = this.game.physics.raycast(from.clone().addScaledVector(dir, 0.05), dir, WEAPON.range, G.WORLD | G.ENEMY | G.PROP);
      const to = hit ? hit.point : from.clone().addScaledVector(dir, WEAPON.range);
      this.laserPos.setXYZ(0, from.x, from.y, from.z); this.laserPos.setXYZ(1, to.x, to.y, to.z); this.laserPos.needsUpdate = true;
      const k = this.laserA * 0.9;
      this.laserCol.setXYZ(0, 1.35 * k, 0.05 * k, 0.03 * k); this.laserCol.setXYZ(1, 0.16 * k, 0.0, 0.0); this.laserCol.needsUpdate = true;
      this.laser.visible = true;
      if (hit && this.game.fx) { // dot
        this.game.fx.add.spawn({ pos: hit.point.clone().addScaledVector(hit.normal, 0.01), size0: 0.035, life: 0.034, frame: 11, color: [3.2 * k, 0.25 * k, 0.12 * k], fadeIn: 0.001 });
      }
    } else this.laser.visible = false;
  }

  dryFire() {
    this.cooldown = 0.3;
    this.game.sound.play('rivet_dry', { position: this.player.position, volume: 0.8 });
    this.game.ui?.flash?.('EMPTY — RELOAD [R]');
  }

  fire(rig) {
    const game = this.game, p = this.player;
    this.mag--; this.cooldown = WEAPON.cooldown; this.recentlyFired = 0.9;
    const muzzle = p.avatar.getMuzzle(new THREE.Vector3());
    const aim = rig.aimPoint.clone();
    const dir = aim.sub(muzzle).normalize();
    dir.x += (Math.random() - 0.5) * WEAPON.spread * 2; dir.y += (Math.random() - 0.5) * WEAPON.spread * 2; dir.z += (Math.random() - 0.5) * WEAPON.spread * 2; dir.normalize();
    // the shot: ray from muzzle; enemies' part colliders included
    const hit = game.physics.raycast(muzzle.clone().addScaledVector(dir, 0.02), dir, WEAPON.range, G.WORLD | G.ENEMY | G.PROP);
    const end = hit ? hit.point : muzzle.clone().addScaledVector(dir, WEAPON.range);
    game.fx?.muzzleFlash(muzzle, dir);
    game.fx?.tracer(muzzle, end);
    rig.addRecoil(0.55 + Math.random() * 0.15, (Math.random() - 0.5) * 0.18);
    rig.addTrauma(0.12);
    p.avatar.playFire();
    game.sound.play('rivet_fire', { position: muzzle, volume: 1 });
    game.events.emit('shot', muzzle, dir, hit);
    if (!hit) return;
    const info = hit.info || {};
    if (info.kind === 'enemy' && info.enemy) {
      info.enemy.onHit({ point: hit.point, dir, normal: hit.normal, part: info.part, damage: WEAPON.damage, source: 'rivet' });
    } else {
      if (info.kind === 'prop' && info.prop && info.prop.phys) {
        const body = info.prop.phys.body;
        body.applyImpulseAtPoint({ x: dir.x * 9, y: dir.y * 9, z: dir.z * 9 }, { x: hit.point.x, y: hit.point.y, z: hit.point.z }, true);
      }
      game.fx?.impactMetal(hit.point, hit.normal, dir, { rivet: info.kind !== 'prop' });
      game.sound.play('impact_metal', { position: hit.point, volume: 0.9 });
      game.events.emit('noise', hit.point, 14);
    }
  }

  reload() {
    const p = this.player;
    const dur = p.avatar.clipDuration('reload') || WEAPON.reloadTime;
    this.reloading = true;
    p.avatar.playUpper('reload');
    // three-beat mechanical reload: spent cassette out, fresh one seated, latch + suit servo
    const snd = this.game.sound, at = () => this.player.avatar.getMuzzle ? this.player.avatar.getMuzzle(new THREE.Vector3()) : p.position;
    snd.play('reload_eject', { position: at(), delay: dur * 0.12 });
    snd.play('reload_insert', { position: at(), delay: dur * 0.5 });
    snd.play('reload_latch', { position: at(), delay: dur * 0.72 });
    snd.play('suit_servo', { position: p.position, delay: dur * 0.3, volume: 0.6 });
    const finish = () => {
      if (!this.reloading) return;
      const take = Math.min(WEAPON.mag - this.mag, this.reserve);
      this.mag += take; this.reserve -= take; this.reloading = false;
    };
    // drive via player action (upper-body: movement allowed)
    p.startAction('reload', dur, { canMove: true, interruptible: false, events: [{ t: dur * 0.72, fn: finish }], onDone: () => { this.reloading = false; } });
  }

  melee() {
    const p = this.player; const game = this.game;
    const dur = p.avatar.clipDuration('melee') || 0.8;
    this.meleeCd = dur + 0.1;
    p.avatar.playFull('melee', 0.08);
    game.sound.play('melee_swing', { position: p.position, volume: 0.9 });
    p.startAction('melee', dur, { canMove: false, events: [{ t: dur * 0.42, fn: () => this.meleeHit(1.6, 0.9, 22, 'melee') }] });
  }

  stomp() {
    const p = this.player;
    const dur = p.avatar.clipDuration('stomp') || 0.9;
    this.meleeCd = dur + 0.05;
    p.avatar.playFull('stomp', 0.08);
    p.startAction('stomp', dur, { canMove: false, events: [{ t: dur * 0.45, fn: () => {
      const hit = this.meleeHit(1.1, 1.2, 45, 'stomp', true);
      this.game.cameraRig.addTrauma(0.3);
      this.game.sound.play('stomp', { position: p.position, volume: 1 });
      const fwd = new THREE.Vector3(Math.sin(p.yaw), 0, Math.cos(p.yaw));
      const foot = p.position.clone().addScaledVector(fwd, 0.45).add(tmp.set(0, 0.02, 0));
      if (!hit) this.game.fx?.dustPuff(foot, new THREE.Vector3(0, 1, 0), 3);
    } }] });
  }

  /** Arc hit test in front of the player; returns true if anything was hit. */
  meleeHit(range, arcCos, damage, kind, low = false) {
    const p = this.player; const game = this.game;
    const fwd = new THREE.Vector3(Math.sin(p.yaw), 0, Math.cos(p.yaw));
    let any = false;
    for (const e of game.enemies ? game.enemies.list : []) {
      if (!e.alive && kind !== 'stomp') continue;
      const to = e.position.clone().sub(p.position); const dy = to.y; to.y = 0;
      const d = to.length(); if (d > range + e.radius) continue;
      if (low && e.height > 1.2 && e.alive && !e.downed) continue; // stomp only hits low targets
      if (d > 0.05 && to.normalize().dot(fwd) < (1 - arcCos)) continue;
      if (Math.abs(dy) > 1.2) continue;
      e.onHit({ point: e.position.clone().add(new THREE.Vector3(0, low ? 0.3 : 1.1, 0)), dir: fwd.clone(), normal: fwd.clone().negate(), part: low ? 'torso' : 'torso', damage, source: kind, impulse: kind === 'melee' ? 5 : 2 });
      any = true;
    }
    if (any) { game.cameraRig.addTrauma(0.25); game.sound.play('melee_hit', { position: p.position, volume: 1 }); }
    return any;
  }
}
