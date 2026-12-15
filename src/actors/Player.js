// Player: Rapier kinematic capsule controller, heavy-suit locomotion, health/ammo state, avatar (rigged engineer
// with layered animation + IK when available, dev capsule otherwise), flashlight, weapon.
import * as THREE from 'three/webgpu';
import { RAPIER, groups, G } from '../physics/Physics.js';
import { PlayerAvatar } from './PlayerAvatar.js';
import { RivetDriver } from './Weapon.js';
import { enableVolumetric } from '../render/Volumetrics.js';

const UP = new THREE.Vector3(0, 1, 0);
const tmp = new THREE.Vector3();

export const PLAYER = { radius: 0.34, halfHeight: 0.6, walk: 1.75, run: 4.2, aimWalk: 1.25, accel: 7.5, decel: 10, turnRate: 7.5, aimTurnRate: 16, gravity: 18 };

export class Player {
  constructor(game) {
    this.game = game;
    this.position = new THREE.Vector3();
    this.velocity = new THREE.Vector3();
    this.vy = 0;
    this.yaw = 0;           // facing
    this.grounded = true;
    this.health = 100; this.maxHealth = 100;
    this.alive = true;
    this.aiming = false; this.sprinting = false;
    this.stress = 0; this.exertion = 0;
    this.invuln = 0;
    this.action = null;     // current action lock { name, t, dur, canMove }
    this.flashOn = true;
    this.root = new THREE.Group(); this.root.name = 'Player';
  }

  async init(start) {
    const { physics, scene } = this.game;
    const R = RAPIER;
    this.position.set(...start.pos);
    this.yaw = (start.yaw || 0) * Math.PI / 180;
    const bd = R.RigidBodyDesc.kinematicPositionBased().setTranslation(this.position.x, this.position.y + PLAYER.halfHeight + PLAYER.radius, this.position.z);
    this.body = physics.world.createRigidBody(bd);
    this.collider = physics.world.createCollider(R.ColliderDesc.capsule(PLAYER.halfHeight, PLAYER.radius).setCollisionGroups(groups(G.PLAYER, G.WORLD | G.PROP | G.ENEMY)), this.body);
    physics.colliderInfo.set(this.collider.handle, { kind: 'player', player: this });
    this.cc = physics.world.createCharacterController(0.02);
    this.cc.setUp({ x: 0, y: 1, z: 0 });
    this.cc.enableAutostep(0.32, 0.18, false);
    this.cc.enableSnapToGround(0.35);
    this.cc.setMaxSlopeClimbAngle(48 * Math.PI / 180);
    this.cc.setMinSlopeSlideAngle(55 * Math.PI / 180);
    this.cc.setApplyImpulsesToDynamicBodies(true);
    this.cc.setCharacterMass(140);
    this.cc.setSlideEnabled(true);

    scene.add(this.root);
    this.avatar = new PlayerAvatar(this.game, this);
    await this.avatar.load();
    this.root.add(this.avatar.object);

    // flashlight (weapon-mounted when avatar has the gun, else shoulder)
    const fl = new THREE.SpotLight(0xeef3ff, 0, 34, 0.36, 0.42, 2);
    const q = this.game.renderer.userData.quality;
    fl.castShadow = q.maxShadowLights > 0;
    fl.shadow.mapSize.set(q.shadowMapSize, q.shadowMapSize);
    fl.shadow.bias = -0.0005; fl.shadow.normalBias = 0.025; fl.shadow.camera.near = 0.15; fl.shadow.camera.far = 36; fl.shadow.radius = 2;
    enableVolumetric(fl);
    // beam reads in haze without a glow ball at the lens; looking down the beam the forward-scatter lobe is
    // strongest, so the flashlight's in-scatter is kept well below the fixtures'
    fl.userData.volScale = 0.26; fl.userData.volNear = 2.4;
    this.flashlight = fl;
    this.flashBase = 95;
    scene.add(fl, fl.target);
    if (this.game.cookies && this.game.cookies.flashlight) fl.map = this.game.cookies.flashlight;
    // soft camera-side character fill (a film key-fill): drowned by the local lights in corridors, it keeps the suit
    // readable in near-total darkness such as the hall (0.6 left the hero a black cut-out against the haze)
    this.fill = new THREE.PointLight(0x9fb4ff, 1.6, 4.5, 2);
    scene.add(this.fill);

    this.weapon = new RivetDriver(this.game, this);
    this.syncBody();
  }

  syncBody() {
    this.body.setNextKinematicTranslation({ x: this.position.x, y: this.position.y + PLAYER.halfHeight + PLAYER.radius, z: this.position.z });
  }

  teleport(pos, yawDeg) {
    if (pos.isVector3) this.position.copy(pos); else this.position.set(pos[0], pos[1], pos[2]);
    if (yawDeg !== undefined) this.yaw = yawDeg * Math.PI / 180;
    const p = this.position;
    this.body.setTranslation({ x: p.x, y: p.y + PLAYER.halfHeight + PLAYER.radius, z: p.z }, true);
    this.velocity.set(0, 0, 0); this.vy = -1; this.grounded = true; this.supported = 0;
  }

  damage(amount, fromDir, kind = 'hit') {
    if (!this.alive || this.invuln > 0 || this.game.god) return;
    this.health = Math.max(0, this.health - amount);
    this.invuln = 0.35;
    this.stress = Math.min(1, this.stress + 0.5);
    this.game.cameraRig.addTrauma(0.55);
    this.game.post.params.damage.value = 1;
    this.game.events.emit('playerHit', amount, fromDir);
    if (this.avatar) {
      const facing = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
      const fromFront = fromDir ? facing.dot(fromDir) < 0 : true;
      this.avatar.playHit(fromFront, amount);
    }
    if (this.health <= 0) this.die(fromDir);
  }

  heal(amount) { this.health = Math.min(this.maxHealth, this.health + amount); }

  /** Collision-aware horizontal displacement (crowd separation, shoves): never through walls or off ledges. */
  push(x, z) {
    this.cc.computeColliderMovement(this.collider, { x, y: 0, z }, undefined, groups(0xffff, G.WORLD | G.PROP));
    const m = this.cc.computedMovement();
    this.position.x += m.x; this.position.z += m.z;
    this.syncBody();
  }

  die(fromDir) {
    this.alive = false;
    this.action = { name: 'death', t: 0, dur: 99, canMove: false };
    this.avatar.playDeath(fromDir);
    this.game.events.emit('playerDied');
  }

  startAction(name, dur, opts = {}) {
    if (this.action && !this.action.interruptible) return false;
    this.action = { name, t: 0, dur, canMove: !!opts.canMove, interruptible: !!opts.interruptible, onDone: opts.onDone, events: opts.events || [], fired: new Set(), align: opts.align || null };
    return true;
  }

  update(dt, input, cam) {
    const rig = this.game.cameraRig;
    this.invuln = Math.max(0, this.invuln - dt);
    // ---- actions
    if (this.action) {
      const a = this.action;
      a.t += dt;
      if (a.events) for (const ev of a.events) if (a.t >= ev.t && !a.fired.has(ev)) { a.fired.add(ev); ev.fn(); }
      if (a.t >= a.dur && this.alive) { const done = a.onDone; this.action = null; if (done) done(); }
    }
    const locked = this.action && !this.action.canMove;
    const alive = this.alive;

    // ---- intent
    this.aiming = alive && !locked && input.aim;
    this.sprinting = alive && !locked && !this.aiming && input.sprint && input.moveY > 0.2;
    const camYaw = rig.yaw;
    const mv = new THREE.Vector3(input.moveX, 0, -input.moveY);
    const mvLen = Math.min(1, mv.length());
    if (mvLen > 0) mv.normalize();
    mv.applyAxisAngle(UP, camYaw);
    const maxSpeed = this.aiming ? PLAYER.aimWalk : this.sprinting ? PLAYER.run : PLAYER.walk;
    let desired = (locked || !alive) ? new THREE.Vector3() : mv.multiplyScalar(maxSpeed * mvLen);
    // action alignment: step into the interaction spot (through the controller, so walls still collide)
    const al = this.action && this.action.align;
    if (al && alive && this.action.t < (al.time || 0.4)) {
      const to = new THREE.Vector3(al.pos.x - this.position.x, 0, al.pos.z - this.position.z);
      const d = to.length(), left = Math.max(0.05, (al.time || 0.4) - this.action.t);
      desired = d > 0.02 ? to.multiplyScalar(Math.min(d / left, 2.4) / d) : new THREE.Vector3();
    }
    // heavy-suit acceleration
    const hv = new THREE.Vector3(this.velocity.x, 0, this.velocity.z);
    const diff = desired.clone().sub(hv);
    const rate = desired.lengthSq() > hv.lengthSq() ? PLAYER.accel : PLAYER.decel;
    const step = Math.min(diff.length(), rate * dt);
    if (diff.lengthSq() > 1e-8) hv.addScaledVector(diff.normalize(), step);
    this.velocity.x = hv.x; this.velocity.z = hv.z;

    // ---- facing
    if (al && alive) {
      let d = al.yaw - this.yaw; d = Math.atan2(Math.sin(d), Math.cos(d));
      this.yaw += THREE.MathUtils.clamp(d, -9 * dt, 9 * dt); this.turnDelta = d;
    } else if (alive && !locked) {
      let targetYaw = null, turn = PLAYER.turnRate;
      if (this.aiming || (this.weapon && this.weapon.recentlyFired > 0)) { targetYaw = camYaw + Math.PI; turn = PLAYER.aimTurnRate; }
      else if (hv.lengthSq() > 0.05) targetYaw = Math.atan2(hv.x, hv.z);
      if (targetYaw !== null) {
        let d = targetYaw - this.yaw; d = Math.atan2(Math.sin(d), Math.cos(d));
        this.turnDelta = d;
        this.yaw += THREE.MathUtils.clamp(d, -turn * dt, turn * dt);
      } else this.turnDelta = 0;
    }

    // ---- gravity + collide-and-slide
    // terminal velocity keeps the controller's sweep sane; a body resting on an edge the controller won't call
    // ground (rail lamp, kick plate lip) stops accumulating fall speed instead of building up a huge sweep
    this.vy = this.grounded || this.supported > 2 ? -1.0 : Math.max(-30, this.vy - PLAYER.gravity * dt);
    const delta = { x: this.velocity.x * dt, y: this.vy * dt, z: this.velocity.z * dt };
    const filt = groups(0xffff, G.WORLD | G.PROP);
    this.cc.computeColliderMovement(this.collider, delta, undefined, filt);
    let m = this.cc.computedMovement();
    this.grounded = this.cc.computedGrounded();
    // corner assist: when a head-on contact (rail end post, door jamb, pipe) eats most of the step, try slanted
    // paths and keep the one that makes the most headway in the wanted direction (a flat wall gains nothing, so
    // walking into walls is unchanged; snagging on convex corners becomes a slide around them)
    // (probe sideways for the nearest opening: a flat wall has none, so walking into walls is unchanged)
    const want = Math.hypot(delta.x, delta.z);
    const wantSpeed = Math.hypot(desired.x, desired.z);
    this.assist = this.assist || { side: 0, t: 0 };
    this.assist.t = Math.max(0, this.assist.t - dt);
    if (wantSpeed > 0.5 && alive && !locked && want > 1e-5 && !this.noAssist) {
      // probe along where the player is steering (not the momentum: mid-turn the two differ, and probing along
      // the momentum walked a sprinting turn into a dead-end pocket beside the opening it was turning toward)
      const dx = desired.x / wantSpeed, dz = desired.z / wantSpeed;
      if (m.x * dx + m.z * dz < want * 0.3 && Math.hypot(m.x, m.z) < want * 0.7) {
        const ph = this.game.physics, r = PLAYER.radius;
        const o = new THREE.Vector3(this.position.x, this.position.y + 0.45, this.position.z);
        const fwd = new THREE.Vector3(dx, 0, dz);
        const opening = (s, k) => {
          const lat = new THREE.Vector3(-dz * s, 0, dx * s);
          if (ph.sphereCast(o, lat, r * 0.85, k, G.WORLD | G.PROP, false) < k - 0.01) return false; // side blocked
          const o2 = o.clone().addScaledVector(lat, k);
          return ph.sphereCast(o2, fwd, r * 0.85, 0.9, G.WORLD | G.PROP, false) >= 0.89;
        };
        const tryMove = (side) => {
          const sx = (-dz * side * 0.85 + dx * 0.25) * want, sz = (dx * side * 0.85 + dz * 0.25) * want;
          this.cc.computeColliderMovement(this.collider, { x: sx, y: delta.y, z: sz }, undefined, filt);
          const mm = this.cc.computedMovement();
          return Math.hypot(mm.x, mm.z) > Math.hypot(m.x, m.z) + want * 0.1 ? { mm, gr: this.cc.computedGrounded() } : null;
        };
        // a remembered side keeps the slide consistent around a post, but only while it keeps paying off: a side
        // that stops gaining is dropped and the search runs again (it never pins the player against a rail)
        let side = this.assist.t > 0 ? this.assist.side : 0, res = side ? tryMove(side) : null;
        if (!res) {
          const tried = side; side = 0;
          search: for (const k of [0.15, 0.3, 0.45, 0.6, 0.8, 1.05, 1.35]) {
            for (const sg of [1, -1]) if (sg !== tried && opening(sg, k)) { side = sg; break search; }
          }
          res = side ? tryMove(side) : null;
        }
        if (res) { m = res.mm; this.grounded = res.gr; this.assist.side = side; this.assist.t = 0.3; }
        else { this.assist.side = 0; this.assist.t = 0; }
      }
    }
    this.supported = !this.grounded && delta.y < -0.02 && m.y > delta.y * 0.1 ? (this.supported || 0) + 1 : 0;
    this.position.x += m.x; this.position.y += m.y; this.position.z += m.z;
    // actual speed (for animation)
    this.actualVel = new THREE.Vector3(m.x / dt, 0, m.z / dt);
    if (this.actualVel.lengthSq() < hv.lengthSq() * 0.25) { this.velocity.x = this.actualVel.x; this.velocity.z = this.actualVel.z; }
    this.syncBody();
    if (this.position.y < -40 && this.alive) { this.health = 0; this.die(); }

    // ---- stress / exertion
    this.exertion = THREE.MathUtils.damp(this.exertion, this.sprinting ? 1 : 0, this.sprinting ? 0.35 : 0.25, dt);
    this.stress = Math.max(0, this.stress - dt * 0.05);

    // ---- avatar
    this.root.position.copy(this.position);
    this.root.rotation.y = this.yaw;
    this.avatar.update(dt, { aimPoint: rig.aimPoint, cam: rig });
    if (this.weapon) this.weapon.update(dt, input, rig);

    // ---- flashlight follows weapon or chest
    const fl = this.flashlight;
    const flash = this.avatar.getFlashlightTransform();
    fl.position.copy(flash.pos);
    fl.target.position.copy(flash.pos).addScaledVector(flash.dir, 10);
    fl.target.updateMatrixWorld();
    fl.intensity = this.flashOn && this.alive ? this.flashBase * (0.97 + 0.03 * Math.random()) : 0;
    this.fill.position.copy(this.position).add(tmp.set(0, 1.7, 0)).addScaledVector(rig.forward, -0.6);
  }
}
