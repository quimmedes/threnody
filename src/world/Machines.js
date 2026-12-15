// Machine animators for the Smelting Bay and beyond.
//  * Mech arms (mech_arm.glb, docs/assets/machinery.md): rail carriage + 4 joints + 3-finger claw, driven by a
//    joint-space motion program (quintic profiles, per-joint lag, hydraulic settle wobble), pistons solved
//    exactly in parent space every frame. Dormant (slumped, bleeding pressure, twitching) until power returns,
//    then they wake with their work lamps and start cycling.
//  * power relay lever (0 -> 120 deg on X) + six status lamps, vent fan, gantry trolley, forging press,
//    crucible sway, hanging chains/hooks, reactor slits, tram doors.
// Everything is looked up by node name; missing nodes/pieces are skipped silently.
import * as THREE from 'three/webgpu';
import { uv, vec3, float, mix } from 'three/tsl';

const D2R = Math.PI / 180;
const ZAX = new THREE.Vector3(0, 0, 1);
const _v = new THREE.Vector3(), _q = new THREE.Quaternion(), _e = new THREE.Euler();

const node = (root, name) => root.getObjectByName(name) || null;
const smoother = (x) => x * x * x * (x * (x * 6 - 15) + 10); // quintic: zero vel + accel at both ends
const clamp = THREE.MathUtils.clamp;

// joint speeds (deg/s, m/s) — big hydraulics are slow; the wrist and claw are quicker
const SPEED = { travel: 0.9, yaw: 13, sh: 8, el: 10, wr: 24, roll: 32, grip: 30 };
const LAG = { travel: 0, yaw: 0, sh: 0.06, el: 0.12, wr: 0.2, roll: 0.24, grip: 0 }; // fraction of segment
const KEYS = Object.keys(SPEED);

// Work programs (degrees; travel in metres along the rail). Poses only list the joints that change.
const PROGRAMS = {
  // pick from the abyss side, swing, place on the far side, return
  sweep: [
    { pose: { yaw: -35, sh: 8, el: 25, wr: 15, roll: 0, grip: -24 }, hold: 1.5 },
    { pose: { sh: 34, el: 52, wr: 62, roll: 25 }, hold: 0.6 },
    { pose: { grip: 16 }, hold: 1.0, sfx: 'grip' },
    { pose: { sh: 12, el: 28, wr: 30 }, hold: 0.4 },
    { pose: { yaw: 42, travel: 3.5, roll: -30 }, hold: 0.5 },
    { pose: { sh: 30, el: 50, wr: 58 }, hold: 0.7 },
    { pose: { grip: -26 }, hold: 1.2, sfx: 'release' },
    { pose: { yaw: 0, sh: 2, el: 14, wr: 5, roll: 0, travel: 0, grip: -10 }, hold: 5.0 },
  ],
  // slower inspection pass: long reach over the catwalk spine, claw rolls, retreats
  reach: [
    { pose: { yaw: 18, sh: 22, el: 18, wr: -10, grip: -15 }, hold: 2.0 },
    { pose: { yaw: -22, travel: -3, sh: 28, el: 30, wr: 20, roll: 90 }, hold: 1.5 },
    { pose: { roll: -60, wr: 45, grip: 10 }, hold: 0.8, sfx: 'grip' },
    { pose: { grip: -20 }, hold: 0.6, sfx: 'release' },
    { pose: { yaw: 30, travel: 3, sh: 10, el: 40, wr: 30, roll: 0 }, hold: 2.5 },
    { pose: { yaw: 0, travel: 0, sh: -5, el: 8, wr: 0, grip: -12 }, hold: 6.0 },
  ],
};
// powered-down: hydraulic pressure gone, upper arm sagged forward, claw hanging limp
const DORMANT = { travel: 0, yaw: 0, sh: 46, el: 72, wr: 78, roll: 8, grip: -28 };
const HOME = { travel: 0, yaw: 0, sh: 2, el: 14, wr: 5, roll: 0, grip: -10 };

class Arm {
  constructor(game, id, root, def) {
    this.game = game; this.id = id; this.root = root; this.def = def;
    this.base = { pos: root.position.clone(), quat: root.quaternion.clone() };
    const n = (k) => node(root, k);
    this.j = { turret: n('arm_turret'), shoulder: n('arm_shoulder'), elbow: n('arm_elbow'), wrist: n('arm_wrist'), claw: n('arm_claw') };
    this.fingers = ['a', 'b', 'c'].map((k) => n('arm_finger_' + k)).filter(Boolean);
    this.ok = !!(this.j.turret && this.j.shoulder && this.j.elbow && this.j.wrist);
    // pistons: both ends aim at their partner pin (origin = pin, body along local +Z)
    this.pistons = [];
    root.traverse((o) => { if (o.userData && o.userData.aim_at) { const p = root.getObjectByName(o.userData.aim_at); if (p) this.pistons.push([o, p]); } });
    // limits from glTF extras (fallback: documented ranges)
    const lim = (o, k, a, b) => [o && o.userData[k + 'min_deg'] != null ? o.userData[k + 'min_deg'] : a, o && o.userData[k + 'max_deg'] != null ? o.userData[k + 'max_deg'] : b];
    this.lim = {
      yaw: lim(this.j.turret, '', -180, 180), sh: lim(this.j.shoulder, '', -30, 55), el: lim(this.j.elbow, '', -30, 75),
      wr: lim(this.j.wrist, '', -100, 100), roll: lim(this.j.wrist, 'roll_', -180, 180), grip: lim(this.fingers[0], '', -30, 19),
      travel: [-(def.travel ?? 4), def.travel ?? 4],
    };
    this.yawOffset = def.armYaw || 0; // program yaw is relative to the arm's "facing" direction
    this.program = PROGRAMS[def.program || 'sweep'] || PROGRAMS.sweep;
    this.step = 0;
    this.cur = { ...DORMANT };
    this.from = { ...DORMANT }; this.to = { ...DORMANT };
    this.segT = 0; this.segDur = 1; this.hold = 0; this.moving = false;
    this.state = 'dormant';
    this.twitchT = 6 + Math.random() * 10;
    this.settle = { sh: 0, shV: 0, yaw: 0, yawV: 0 };
    this.time = Math.random() * 100;
    // emissive lamps (claw eye, beacons, work lamps) get their own material instances for power-up
    this.lamps = [];
    root.traverse((o) => {
      if (!o.isMesh || !o.material || !o.material.userData || !o.material.userData.intensity) return;
      const inst = game.materials.emissiveInstance(o.material.name);
      if (!inst) return;
      o.material = inst;
      this.lamps.push({ u: inst.userData.intensity, base: inst.userData.intensity.value, beacon: /Amber|Red/.test(inst.name), name: inst.name });
      inst.userData.intensity.value = 0;
    });
    this.servo = null; // looping servo voice while moving
    // forearm work lamp -> a real moving spotlight (pooled by LightManager): its beam sweeps the hall as the arm works
    this.fore = n('arm_fore');
    if (this.fore && game.lights && game.lights.add) {
      this.lampDef = game.lights.add({ type: 'spot', pos: [0, 0, 0], target: [0, -1, 1], color: 0xfff0d8, intensity: 0, powerIntensity: 2200,
        distance: 34, angle: 0.36, penumbra: 0.5, zone: def.zone || 'hall', volumetric: true, volScale: 0.55, volNear: 1.5, power: true, powerDelay: 1.0 + (def.wakeDelay || 0) });
    }
    this.apply(0);
  }

  setPower(on) {
    if (!on || this.state !== 'dormant') return;
    this.state = 'waking';
    this.wakeT = 0;
    this.startMove(HOME, 7.5);
    this.hold = 2.0 + (this.def.wakeDelay || 0);
    this.game.sound.play('arm_servo', { object: this.j.shoulder, volume: 1.0, pitch: 0.7 });
  }

  startMove(pose, dur) {
    this.from = { ...this.cur };
    this.to = { ...this.cur, ...pose };
    for (const k of KEYS) this.to[k] = clamp(this.to[k], this.lim[k][0], this.lim[k][1]);
    if (dur == null) {
      dur = 1.4;
      for (const k of KEYS) dur = Math.max(dur, Math.abs(this.to[k] - this.from[k]) / SPEED[k] * 1.35);
    }
    this.segT = 0; this.segDur = dur; this.moving = true;
    const big = Math.abs(this.to.yaw - this.from.yaw) + Math.abs(this.to.sh - this.from.sh) + Math.abs(this.to.el - this.from.el) + Math.abs(this.to.travel - this.from.travel) * 6;
    if (big > 4 && this.state !== 'dormant') {
      this.game.sound.play('arm_servo', { object: this.j.elbow, volume: clamp(big / 50, 0.45, 1.0), pitch: 0.9 + Math.random() * 0.2 });
    }
  }

  update(dt) {
    if (!this.ok) return;
    this.time += dt;
    if (this.state === 'dormant') {
      // pressure bleeding: every so often a joint sags or the claw twitches, with a hydraulic creak
      this.twitchT -= dt;
      if (this.twitchT <= 0 && !this.moving) {
        this.twitchT = 14 + Math.random() * 22;
        const r = Math.random();
        const pose = r < 0.4 ? { grip: DORMANT.grip + (Math.random() * 14 - 4) } : r < 0.75 ? { wr: DORMANT.wr + (Math.random() * 10 - 6) } : { sh: DORMANT.sh + (Math.random() * 3 - 1.5), el: DORMANT.el + Math.random() * 3 };
        this.startMove(pose, 0.35 + Math.random() * 0.4);
        this.settle.shV += 0.6;
        this.game.sound.play('husk_joint', { object: this.j.wrist, volume: 0.5, pitch: 0.45 });
      }
    } else if (!this.moving) {
      this.hold -= dt;
      if (this.hold <= 0) {
        if (this.state === 'waking') this.state = 'working';
        const s = this.program[this.step % this.program.length];
        this.step++;
        this.startMove(s.pose);
        this.pendingHold = s.hold || 0.5;
        this.pendingSfx = s.sfx || null;
      }
    }
    if (this.moving) {
      this.segT += dt;
      const T = this.segDur;
      for (const k of KEYS) {
        const lag = LAG[k] * T;
        const x = clamp((this.segT - lag) / Math.max(0.05, T - lag), 0, 1);
        this.cur[k] = this.from[k] + (this.to[k] - this.from[k]) * smoother(x);
      }
      if (this.segT >= T) {
        this.moving = false;
        this.hold = this.pendingHold ?? 1;
        this.pendingHold = null;
        // heavy stop: the hydraulics overshoot slightly and settle
        const dy = this.to.yaw - this.from.yaw, ds = this.to.sh - this.from.sh;
        this.settle.yawV += clamp(dy * 0.05, -1.2, 1.2);
        this.settle.shV += clamp(ds * 0.06 + Math.abs(dy) * 0.01, -1.5, 1.5);
        if (this.pendingSfx === 'grip') this.game.sound.play('door_unlock', { object: this.j.claw || this.j.wrist, volume: 0.7, pitch: 0.55 });
        if (this.pendingSfx === 'release') this.game.sound.play('rivet_vent', { object: this.j.claw || this.j.wrist, volume: 0.9, pitch: 0.6 });
        this.pendingSfx = null;
      }
    }
    // damped settle springs (deg)
    const st = this.settle, w = 2 * Math.PI * 1.4, z = 0.18;
    st.shV += (-w * w * st.sh - 2 * z * w * st.shV) * dt; st.sh += st.shV * dt;
    st.yawV += (-w * w * st.yaw - 2 * z * w * st.yawV) * dt; st.yaw += st.yawV * dt;
    // power-up lamps (dormant: only the red battery beacons pulse, slowly)
    if (this.state === 'dormant') {
      const p = Math.max(0, Math.sin(this.time * 1.3)) ** 4;
      for (const l of this.lamps) l.u.value = l.beacon && /Red/.test(l.name) ? l.base * (0.04 + 0.3 * p) : 0;
    } else {
      this.wakeT = (this.wakeT || 0) + dt;
      for (const l of this.lamps) {
        const on = clamp((this.wakeT - 0.6) / 1.2, 0, 1);
        const flick = this.wakeT < 2.2 ? (Math.sin(this.wakeT * 47) > 0.3 ? 1 : 0.15) : 1;
        const beacon = l.beacon ? 0.35 + 0.65 * Math.max(0, Math.sin(this.time * 4.2)) ** 3 : 1;
        l.u.value = l.base * on * flick * beacon;
      }
    }
    this.apply(dt);
  }

  apply() {
    const c = this.cur, j = this.j, st = this.settle;
    const jitter = this.moving ? Math.sin(this.time * 31) * 0.04 + Math.sin(this.time * 17.3) * 0.03 : 0;
    // carriage travel along the rail (local X of the placement)
    _v.set(c.travel, 0, 0).applyQuaternion(this.base.quat);
    this.root.position.copy(this.base.pos).add(_v);
    j.turret.rotation.set(0, (c.yaw + this.yawOffset + st.yaw) * D2R, 0);
    j.shoulder.rotation.set((c.sh + st.sh + jitter) * D2R, 0, 0);
    j.elbow.rotation.set((c.el - st.sh * 0.6) * D2R, 0, 0);
    j.wrist.rotation.set(c.wr * D2R, 0, c.roll * D2R);
    for (const f of this.fingers) f.rotation.set(c.grip * D2R, 0, 0);
    this.aimPistons();
    this.updateLamp();
  }

  updateLamp() {
    if (!this.lampDef) return;
    // lens at arm_fore (0.38, 0.64, 5.86) facing +Z (machinery notes); aim slightly down the claw line
    this.fore.updateWorldMatrix(true, false);
    this.lampDef.pos.set(0.38, 0.64, 5.86).applyMatrix4(this.fore.matrixWorld);
    this.lampDef.target.set(0.38, -1.4, 14).applyMatrix4(this.fore.matrixWorld);
  }

  aimPistons() {
    if (!this.pistons.length) return;
    this.root.updateMatrixWorld(true);
    for (const [n, partner] of this.pistons) {
      partner.getWorldPosition(_v);
      n.parent.worldToLocal(_v);
      _v.sub(n.position).normalize();
      n.quaternion.setFromUnitVectors(ZAX, _v);
    }
  }
}

export class Machines {
  constructor(game, level) {
    this.game = game; this.level = level; this.t = 0;
    this.arms = []; this.fans = []; this.cranes = []; this.relays = []; this.presses = []; this.trams = []; this.swing = []; this.crucibles = []; this.reactors = [];
    for (const [id, m] of level.machines) this.setup(id, m);
    this.powered = false;
    game.events.on('power', (on) => this.setPower(on));
  }

  setup(id, m) {
    const o = m.object, piece = m.def.piece, g = this.game;
    if (piece === 'mech_arm' || piece === 'arm_base') {
      const arm = new Arm(g, id, o, m.def);
      if (arm.ok) this.arms.push(arm);
    } else if (piece === 'vent_fan') {
      const blades = node(o, 'vent_fan_blades');
      // starts at the windmill speed so the slow loop's blade-pass whums stay locked to the rotor (see fanSlowOffset)
      if (blades) this.fans.push({ blades, speed: 0.35, target: 0.35, axis: blades.userData.axis || 'z', loop: null, o });
      if (blades && m.def.backlight !== false && g.lights && g.lights.cookie) this.backlightFan(o, blades, m.def);
    } else if (piece === 'gantry_crane') {
      const trolley = node(o, 'gantry_trolley') || node(o, 'gantry_crane_trolley');
      const hook = node(o, 'gantry_hook_block') || node(o, 'gantry_crane_hook_block');
      const cables = node(o, 'gantry_cables');
      const crane = { o, trolley, hook, cables, x0: trolley ? trolley.position.x : 0, y0: hook ? hook.position.y : 0, phase: Math.random() * 6, v: 0, x: 0, target: 0, wait: 3, hy: 0, hv: 0, htarget: 0 };
      this.cranes.push(crane);
      if (g.lights && g.lights.add) {
        const zone = m.def.zone || 'hall';
        // trolley work lamp: a downlight under the trolley that rides with it, pulling the hook block and its cables
        // out of the dark as a silhouette in its own shaft (mains power only)
        if (trolley) crane.lampDef = g.lights.add({ type: 'spot', pos: [0, 0, 0], target: [0, -1, 0], color: 0xfff1dc, intensity: 0, powerIntensity: 900,
          distance: 32, angle: 0.42, penumbra: 0.7, zone, volumetric: true, volScale: 0.6, volNear: 0.8, power: true, powerDelay: 2.6, halo: { size: 1.1, k: 0.8 } });
        // travel beacons on the bridge end trucks: rotating amber while the crane has power
        o.updateWorldMatrix(true, false);
        for (const sx of [-18.5, 18.5]) {
          const bp = new THREE.Vector3(sx, 5.15, 0).applyMatrix4(o.matrixWorld);
          g.lights.add({ pos: bp.toArray(), color: 0xff8a1e, intensity: 0, powerIntensity: 22, distance: 12, zone, flicker: 'beacon', power: true, powerDelay: 2.2, halo: { size: 1.0, k: 0.9 } });
        }
      }
    } else if (piece === 'power_relay') {
      const lever = node(o, 'power_relay_lever');
      const lamps = [];
      for (let i = 0; i < 6; i++) {
        const l = node(o, 'power_relay_lamp_' + i);
        if (!l) continue;
        const mats = [];
        l.traverse((mm) => { if (mm.isMesh && mm.material && mm.material.userData && mm.material.userData.intensity) { const inst = g.materials.emissiveInstance(mm.material.name); if (inst) { mm.material = inst; mats.push({ u: inst.userData.intensity, base: inst.userData.intensity.value, amber: /Amber/.test(inst.name) }); } } });
        lamps.push({ i, mats });
      }
      this.relays.push({ id, o, lever, lamps, t: 0, thrown: false, powered: false });
    } else if (piece === 'hydraulic_press') {
      const ram = node(o, 'hydraulic_press_ram');
      if (ram) this.presses.push({ ram, y0: ram.position.y, phase: Math.random(), o, last: 0 });
    } else if (piece === 'crucible') {
      const yoke = node(o, 'crucible_yoke') || node(o, 'crucible_body') || o;
      this.crucibles.push({ yoke, q0: yoke.quaternion.clone(), phase: Math.random() * 10 });
    } else if (/^(chain_hanging|hook_hanging)/.test(piece)) {
      this.swing.push({ o, q0: o.quaternion.clone(), phase: Math.random() * 10, amp: 0.018 + Math.random() * 0.012, w: 0.42 + Math.random() * 0.1 });
    } else if (piece === 'reactor_pillar') {
      const lamps = [];
      o.traverse((mm) => { if (mm.isMesh && mm.material && mm.material.userData && mm.material.userData.intensity) { const inst = g.materials.emissiveInstance(mm.material.name); if (inst) { mm.material = inst; lamps.push({ u: inst.userData.intensity, base: inst.userData.intensity.value }); inst.userData.intensity.value *= 0.08; } } });
      this.reactors.push({ o, lamps, k: 0.08 });
    } else if (piece === 'tram_car') {
      this.trams.push({ id, o, doorL: node(o, 'tram_door_l'), doorR: node(o, 'tram_door_r'), open: 0, target: 0 });
    }
  }

  /** amb_fan_slow_loop is one revolution at 0.35 rad/s (17.9519 s) with blade-pass whums at 1.2823 + k·2.5646 s,
   *  the first from the bent blade 0. Start it so each whum lands as a blade (blade k at 2πk/7 + rotation) sweeps
   *  past the upper-right nacelle strut at 45°, where the plenum light visibly chops. */
  fanSlowOffset(f) {
    const TAU = Math.PI * 2;
    const a = (((f.blades.rotation[f.axis] - Math.PI / 4) % TAU) + TAU) % TAU;
    return (1.2823 + a / 0.35) % 17.9519;
  }

  setPower(on) {
    this.powered = on;
    for (const a of this.arms) a.setPower(on);
    // fans: the drive engages when the windmilling rotor sits halfway between two blade crossings of the 45° strut
    // ((a + π/7) mod 2π/7 = 0, recurring every 2.56 s), the phase sfx_fan_spinup was synthesised from, so its
    // accelerating whums land on the visible blades (see engageFan)
    const TAU = Math.PI * 2, P = TAU / 7;
    for (const f of this.fans) {
      if (!on || f.engageT !== undefined) continue;
      const a = (((f.blades.rotation[f.axis] - Math.PI / 4) % TAU) + TAU) % TAU;
      const ph = (a + Math.PI / 7) % P;
      f.engageT = ph < 1e-4 ? 0 : (P - ph) / Math.max(0.05, f.speed);
    }
  }

  /** Mains power reached the fan drive: contactor clunk + spin-up one-shot (ω(t) = 7.5 − 7.15·e^(−0.25 t), the damp
   *  in update), the running loop scheduled 12 s in with a 2 s fade-in at the rotor phase the spin-up reaches at 13 s
   *  (all three calls in one task so they stay sample-locked: audio.md, "fan power-on crossfade"). */
  // (fan sounds play at their manifest volume, 0.7: an opts.volume multiplies it)
  engageFan(f) {
    f.engaged = true;
    const snd = this.game.sound, pos = f.blades.getWorldPosition(new THREE.Vector3());
    if (f.slow) { f.slow.stop(0.8); f.slow = null; }
    f.spin = snd.play('sfx_fan_spinup', { position: pos, refDistance: 6, maxDistance: 100 });
    f.loop = snd.loop('amb_fan_fast_loop', pos, { refDistance: 6, maxDistance: 100, delay: 12, fadeIn: 2, offset: 0.7947 });
  }

  /**
   * Exhaust-plenum light behind a wall fan: a cool spot high behind the wall shines down through the housing, its
   * rotor cookie (render/FanCookie.js) chops the beam and the haze shafts with the turning blades, and a glowing
   * plenum disc behind the rotor makes the fan read as backlit from the hall.
   */
  backlightFan(o, blades, def) {
    const g = this.game;
    o.updateWorldMatrix(true, true);
    const C = blades.getWorldPosition(new THREE.Vector3());
    const q = o.getWorldQuaternion(new THREE.Quaternion());
    const ax = new THREE.Vector3(1, 0, 0).applyQuaternion(q), ay = new THREE.Vector3(0, 1, 0).applyQuaternion(q), az = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
    // 8 m behind the blade plane and 5 m up: the beam falls ~32° into the hall, under the crane girders, and lands
    // across the north catwalk on its way into the pit
    const lpos = C.clone().addScaledVector(az, -8).addScaledVector(ay, 5);
    const target = C.clone().multiplyScalar(2).sub(lpos);
    g.lights.add({ type: 'spot', pos: lpos.toArray(), target: target.toArray(), color: 0xe2eaff, intensity: def.backlightIntensity ?? 3200, distance: 46,
      angle: 0.25, penumbra: 0.15, zone: def.zone || 'hall', volumetric: true, volScale: def.backlightVol ?? 1.6, volNear: 0.5, maxDist: 62,
      cookie: { center: C, axis: az, x: ax, y: ay, rot: () => blades.rotation.z } });
    // plenum glow seen through the rotor (the housing's back plate is open: r 2.12)
    const disc = new THREE.Mesh(new THREE.CircleGeometry(2.16, 64), new THREE.MeshBasicNodeMaterial());
    const rim = uv().sub(0.5).length().mul(2); // 0 centre → 1 rim
    disc.material.colorNode = vec3(0.78, 0.86, 1.0).mul(mix(float(5.5), float(1.6), rim.pow(1.5)));
    disc.position.set(0, 0, -0.1); // just behind the back plate (z 0), in front of the wall rib face (z -0.15 at the x=-26 joint)
    disc.castShadow = false; disc.receiveShadow = false; disc.name = 'vent_fan_plenum';
    o.add(disc);
  }

  throwRelay(id) {
    const r = this.relays.find((x) => x.id === id) || this.relays[0];
    if (r) { r.thrown = true; r.t = 0; }
  }

  openTram(on = true) { for (const t of this.trams) t.target = on ? 1 : 0; }

  update(dt) {
    this.t += dt; const t = this.t;
    for (const a of this.arms) a.update(dt);
    for (const f of this.fans) {
      if (f.engageT !== undefined && !f.engaged) { f.engageT -= dt; if (f.engageT <= 0) this.engageFan(f); }
      f.target = f.engaged ? 7.5 : 0.35;
      f.speed = THREE.MathUtils.damp(f.speed, f.target, f.engaged ? 0.25 : 0.6, dt);
      f.blades.rotation[f.axis] += f.speed * dt;
      // unpowered, the rotor windmills in the duct draught: blade-pass whums and a dry bearing creak, one period per
      // revolution at 0.35 rad/s (started once the audio engine is up; an unknown sound yields a silent handle)
      if (!f.engaged && !f.slow && this.game.sound?.a?.ready) {
        f.slow = this.game.sound.loop('amb_fan_slow_loop', f.blades.getWorldPosition(new THREE.Vector3()),
          { refDistance: 6, maxDistance: 100, offset: this.fanSlowOffset(f), fadeIn: 2 });
      }
    }
    for (const c of this.cranes) {
      if (!c.trolley) continue;
      // trolley shuttles between stations with eased starts/stops once powered; drifts otherwise
      if (this.powered) {
        c.wait -= dt;
        if (c.wait <= 0) { c.target = (Math.random() * 2 - 1) * 9; c.wait = 14 + Math.random() * 10; }
        const dx = c.target - c.x;
        c.v = THREE.MathUtils.damp(c.v, clamp(dx * 0.4, -1.1, 1.1), 1.5, dt);
        c.x += c.v * dt;
      }
      c.trolley.position.x = c.x0 + c.x;
      if (c.lampDef) {
        c.trolley.updateWorldMatrix(true, false);
        c.lampDef.pos.set(0, -0.75, 0).applyMatrix4(c.trolley.matrixWorld);
        c.lampDef.target.set(0, -12, 0.01).applyMatrix4(c.trolley.matrixWorld);
      }
      if (c.hook) {
        // hook block winches up/down between moves; cables stretch to it (gantry_cables is 1 m long at scale 1)
        if (this.powered && Math.abs(c.v) < 0.05 && Math.random() < dt * 0.08) c.htarget = -(Math.random() * 7);
        c.hv = THREE.MathUtils.damp(c.hv, clamp((c.htarget - c.hy) * 0.5, -0.7, 0.7), 2, dt);
        c.hy += c.hv * dt;
        c.hook.position.y = c.y0 + c.hy;
        c.hook.rotation.z = Math.sin(t * 0.9 + c.phase) * 0.012 - c.v * 0.02;
        if (c.cables) c.cables.scale.y = Math.max(0.05, -c.hook.position.y);
      }
    }
    for (const r of this.relays) this.updateRelay(r, dt);
    for (const p of this.presses) {
      if (!this.powered) { p.ram.position.y = THREE.MathUtils.damp(p.ram.position.y, p.y0, 2, dt); continue; }
      const cyc = (t * 0.16 + p.phase) % 1;
      const y = cyc < 0.12 ? -2.4 * smoother(cyc / 0.12) : cyc < 0.2 ? -2.4 : -2.4 * (1 - smoother((cyc - 0.2) / 0.8));
      p.ram.position.y = p.y0 + y;
      if (cyc >= 0.12 && p.last < 0.12) { // slam
        const pos = p.ram.getWorldPosition(new THREE.Vector3());
        this.game.sound.play('stomp_impact', { position: pos, volume: 1.0, pitch: 0.35, refDistance: 10, maxDistance: 120 });
        this.game.sound.play('steam_burst', { position: pos, volume: 0.6 });
        const pl = this.game.player.position;
        const d = pl.distanceTo(pos);
        if (d < 45) this.game.cameraRig.addTrauma(0.06 * (1 - d / 45));
      }
      p.last = cyc;
    }
    for (const c of this.crucibles) { c.yoke.quaternion.copy(c.q0).multiply(_q.setFromEuler(_e.set(Math.sin(t * 0.21 + c.phase) * 0.006, 0, Math.sin(t * 0.17 + c.phase * 2) * 0.008))); }
    for (const s of this.swing) { s.o.quaternion.copy(s.q0).multiply(_q.setFromEuler(_e.set(Math.sin(t * s.w + s.phase) * s.amp, 0, Math.cos(t * s.w * 0.87 + s.phase * 1.7) * s.amp))); }
    for (const r of this.reactors) {
      r.k = THREE.MathUtils.damp(r.k, this.powered ? 1 : 0.08, 0.6, dt);
      const pulse = 0.82 + 0.18 * Math.sin(t * 2.1) * Math.sin(t * 0.77);
      for (const l of r.lamps) l.u.value = l.base * r.k * pulse;
    }
    for (const tr of this.trams) {
      tr.open = THREE.MathUtils.damp(tr.open, tr.target, 2.2, dt);
      if (tr.doorL) { tr.doorL.userData.p0 = tr.doorL.userData.p0 || tr.doorL.position.clone(); tr.doorL.position.copy(tr.doorL.userData.p0).add(_v.set(-0.9 * tr.open, 0, 0)); }
      if (tr.doorR) { tr.doorR.userData.p0 = tr.doorR.userData.p0 || tr.doorR.position.clone(); tr.doorR.position.copy(tr.doorR.userData.p0).add(_v.set(0.9 * tr.open, 0, 0)); }
    }
  }

  updateRelay(r, dt) {
    const t = this.t;
    if (r.thrown) {
      // heavy breaker: slow start against the spring, fast snap through the detent, hard stop
      r.t = Math.min(1, r.t + dt / 0.9);
      const x = r.t < 0.55 ? 0.35 * smoother(r.t / 0.55) : 0.35 + 0.65 * Math.min(1, ((r.t - 0.55) / 0.45) ** 2);
      if (r.lever) r.lever.rotation.x = 120 * D2R * x;
      if (r.t >= 1 && !r.clunk) {
        r.clunk = true;
        this.game.sound.play('stomp_impact', { position: r.o.getWorldPosition(new THREE.Vector3()).add(_v.set(0, 1.2, 0)), volume: 0.8, pitch: 0.6 });
      }
    }
    // lamps: before power two red lamps blink in alternation; after power a chase settles to steady amber/red
    for (const L of r.lamps) {
      let k;
      if (!this.powered) k = (L.i === 0 || L.i === 5) ? (Math.sin(t * 2.4 + L.i * Math.PI) > 0.2 ? 1 : 0.05) : 0.04;
      else {
        const since = this.game.lights.powerT || 0;
        k = since < 2.4 ? (Math.floor(since * 8) % 6 === L.i ? 1 : 0.15) : 0.85 + 0.15 * Math.sin(t * 3 + L.i);
      }
      for (const m of L.mats) m.u.value = m.base * k;
    }
  }
}
