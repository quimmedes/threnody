// Level script: intro + airlock cycle, encounter triggers, power relay objective, ambush, checkpoints,
// death/respawn, tram ending. Pure event/timeline logic — no rendering.
import * as THREE from 'three/webgpu';

const OBJ = {
  start: 'Wait for the airlock to cycle',
  c7: 'Reach Junction 7',
  relay: 'Restore main power — foundry hall relay',
  tram: 'Get to the spine tram',
  end: '',
};

export class GameScript {
  constructor(game) {
    this.game = game;
    this.t = 0; this.timeline = [];
    this.spawned = new Map(); // spawn id -> enemy
    this.powerOn = false;
    this.checkpoint = null;
    this.interactables = [];
    this.phase = 'intro';
  }

  init() {
    const g = this.game, L = g.layout;
    this.checkpoint = { id: 'start', pos: L.playerStart.pos, yaw: L.playerStart.yaw, firedAt: 0 };
    this.fireCount = 0;
    g.events.on('trigger', (id, t) => this.onTrigger(id, t));
    g.events.on('playerDied', () => this.onDeath());
    g.events.on('power', (on) => { if (on) this.powerOn = true; });
    // interactables
    const relay = L.machines.find((m) => m.id === 'relay');
    if (relay) {
      // the cabinet's origin is its back-face floor centre: the prompt zone sits in front of the breaker face
      const yaw = (relay.yaw || 0) * Math.PI / 180;
      const pos = new THREE.Vector3(...relay.pos).add(new THREE.Vector3(Math.sin(yaw), 0, Math.cos(yaw)).multiplyScalar(1.7));
      this.interactables.push({ id: 'relay', pos, radius: 1.6, label: 'Restore power', enabled: () => !this.powerOn, run: () => this.throwRelay() });
    }
    const tram = L.triggers.find((t) => t.id === 'tram_board');
    if (tram) this.interactables.push({ id: 'tram', box: new THREE.Box3(new THREE.Vector3(...tram.min), new THREE.Vector3(...tram.max)), label: 'Board tram', enabled: () => this.phase !== 'ending', run: () => this.boardTram() });
    this.setupPickups();
    if (!g.shot || g.params.has('intro')) this.intro();
    else this.phase = 'play';
  }

  setupPickups() {
    const g = this.game;
    for (const pk of g.layout.pickups || []) {
      const piece = pk.type === 'medkit' ? 'medkit' : 'ammo_case';
      const inst = g.kit.instantiate(piece);
      const o = inst.object;
      o.position.set(...pk.pos); o.rotation.y = Math.random() * Math.PI * 2;
      if (inst.source === 'graybox') o.scale.setScalar(0.35);
      const zid = g.level.zoneAt(new THREE.Vector3(...pk.pos).add(new THREE.Vector3(0, 0.5, 0)));
      (zid ? g.level.zones.get(zid).group : g.scene).add(o);
      const it = { id: 'pickup', pos: new THREE.Vector3(...pk.pos), radius: 1.5, obj: o, taken: false,
        label: pk.type === 'medkit' ? 'Take med-gel' : 'Take rivets',
        enabled: () => !it.taken,
        run: () => {
          const P = g.player;
          if (pk.type === 'medkit') {
            if (P.health >= P.maxHealth) { g.ui.flash('VITALS NOMINAL', 1.2); return; }
            P.heal(55); g.ui.flash('MED-GEL APPLIED', 1.2);
            g.sound.play('pickup_med', { position: P.position, volume: 0.9 });
          } else {
            const w = P.weapon; if (w.reserve >= w.maxReserve) { g.ui.flash('RIVET STOCK FULL', 1.2); return; }
            const n = Math.min(10, w.maxReserve - w.reserve); w.reserve += n; g.ui.flash('+' + n + ' RIVETS', 1.2);
            g.sound.play('pickup_ammo', { position: P.position, volume: 0.9 });
          }
          it.taken = true; o.visible = false;
        } };
      this.interactables.push(it);
    }
    // wall-mounted med stations (level props flagged pickup:'medkit'): one full refill each, used from in front
    for (const pr of g.level.props || []) {
      if (pr.pickup !== 'medkit') continue;
      const yaw = (pr.def.yaw || 0) * Math.PI / 180;
      const pos = new THREE.Vector3(...pr.def.pos).add(new THREE.Vector3(Math.sin(yaw), 0, Math.cos(yaw)).multiplyScalar(0.7));
      const it = { id: 'medstation', pos, radius: 1.3, obj: pr.object, taken: false, label: 'Use med station',
        enabled: () => !it.taken,
        run: () => {
          const P = g.player;
          if (P.health >= P.maxHealth) { g.ui.flash('VITALS NOMINAL', 1.2); return; }
          P.heal(P.maxHealth); g.ui.flash('MED-GEL APPLIED', 1.2);
          g.sound.play('pickup_med', { position: pos, volume: 1.0 });
          it.taken = true;
        } };
      this.interactables.push(it);
    }
  }

  door(id) { return this.game.level.doors.find((d) => d.id === id); }
  at(t, fn) { this.timeline.push({ t: this.t + t, fn }); }

  intro() {
    const g = this.game;
    this.phase = 'intro';
    g.ui.setObjective(OBJ.start);
    this.at(1.5, () => g.ui.subtitle('VIGIL CONTROL', 'Engineer, you\'re aboard. Deck seven has been dark for nine days — no crew contact since the foundry shift.', 6));
    this.at(8, () => g.ui.subtitle('VIGIL CONTROL', 'The spine tram is dead. Main relay in the foundry hall tripped. Bring it back and ride the tram out to us.', 6.5));
    this.at(11, () => { g.sound.play('airlock_cycle', { position: new THREE.Vector3(0, 2, 1), volume: 1 }); g.fx.steamBurst(new THREE.Vector3(-2.6, 3.4, 0), new THREE.Vector3(0.4, -1, 0.2).normalize(), 1.5); g.fx.steamBurst(new THREE.Vector3(2.6, 3.4, -1), new THREE.Vector3(-0.4, -1, 0.1).normalize(), 1.5); g.cameraRig.addTrauma(0.2); });
    this.at(14, () => { const d = this.door('airlock_exit'); if (d) { d.setLocked(false); d.auto = true; d.openDoor(); } g.ui.setObjective(OBJ.c7); this.phase = 'play'; });
  }

  onTrigger(id, t) {
    const g = this.game;
    this.fireCount++;
    t.firedAtCheckpoint = this.checkpoint.id;
    for (const s of g.layout.spawns) {
      if (s.trigger !== id || this.spawned.has(s.id)) continue;
      this.spawned.set(s.id, null);
      const spawn = () => { const e = g.enemies.spawn(s); this.spawned.set(s.id, e); };
      if (s.delay) this.at(s.delay, spawn); else spawn();
    }
    if (id === 'c7_crawler') g.sound.stinger('sting_vent');
    if (id === 'hall_husk1') { g.sound.music('tension'); }
    if (/junction/.test(id)) this.setCheckpoint('junction', [0, 0, 41], 0);
  }

  setCheckpoint(id, pos, yaw) { if (this.checkpoint.id === id) return; this.checkpoint = { id, pos, yaw }; this.game.ui.flash('CHECKPOINT', 1.6); }

  throwRelay() {
    const g = this.game, P = g.player;
    // stand square to the breaker handle: 1.15 m in front of the cabinet face, facing it
    const relay = g.level.machines.get('relay');
    let align = null;
    if (relay) {
      const o = relay.object; o.updateMatrixWorld(true);
      const spot = o.localToWorld(new THREE.Vector3(0, 0, 1.95));
      const face = o.localToWorld(new THREE.Vector3(0, 0, 0)).sub(spot);
      align = { pos: spot, yaw: Math.atan2(face.x, face.z), time: 0.45 };
    }
    if (!P.startAction('interact', 1.6, { canMove: false, align })) return;
    P.avatar.playUpper('interact');
    this.at(0.9, () => {
      g.machines.throwRelay('relay');
      g.sound.play('relay_throw', { position: P.position, volume: 1 });
    });
    this.at(1.4, () => {
      g.lights.setPower(true);
      g.events.emit('power', true);
      g.sound.play('power_surge', { position: P.position, volume: 1 });
      // ship-wide alarm from the relay bay while the ambush plays out
      const rp = relay ? relay.object.getWorldPosition(new THREE.Vector3()).add(new THREE.Vector3(0, 3, 0)) : P.position.clone();
      this.alarm = g.sound.loop('amb_alarm_loop', rp, { volume: 0.75, refDistance: 6, maxDistance: 90 });
      this.at(28, () => { if (this.alarm) { this.alarm.stop(4); this.alarm = null; } });
      g.sound.music('combat');
      g.cameraRig.addTrauma(0.35);
      const d = this.door('junction_east'); if (d) d.setLocked(false);
      g.ui.setObjective(OBJ.tram);
      this.setCheckpoint('power', [-38.5, 0, 75], -90);
      g.level.triggers.forEach((t) => { if (t.id === 'power_on') t.fired = true; });
      this.onTrigger('power_on', { id: 'power_on' });
      this.at(2.5, () => g.ui.subtitle('VIGIL CONTROL', 'Power on the spine. Something tripped that relay deliberately, Engineer. Move.', 5));
    });
  }

  boardTram() {
    const g = this.game;
    if (!this.powerOn) { g.ui.flash('NO POWER TO THE TRAM SPINE', 2.2); return; }
    const alive = g.enemies.list.filter((e) => e.alive && e.position.distanceTo(g.player.position) < 14);
    if (alive.length) { g.ui.flash('CLEAR THE PLATFORM', 1.6); return; }
    this.phase = 'ending'; g.state = 'ending';
    g.machines.openTram(true);
    g.sound.music('calm');
    g.cameraRig.cinematic = { pos: new THREE.Vector3(24, 2.2, 38.5), look: new THREE.Vector3(30, 1.4, 46), fov: 38, blendTime: 3 };
    this.at(1.6, () => g.sound.play('tram_depart', { volume: 1 })); // heard from inside the car, runs under the fade
    this.at(2.5, () => g.ui.subtitle('VIGIL CONTROL', 'We have you on the spine. Whatever they were building down there… it isn\'t finished.', 5.5));
    this.at(7.5, () => g.ui.fadeTo(0, 3));
    this.at(10.5, () => g.ui.showEnding());
  }

  onDeath() {
    const g = this.game;
    g.state = 'dead';
    g.sound.music('death');
    this.at(2.2, () => g.ui.fadeTo(0, 1.8));
    this.at(4.2, () => g.ui.showDeath(() => this.respawn()));
  }

  respawn() {
    const g = this.game, P = g.player, cp = this.checkpoint;
    // remove living enemies, re-arm encounters fired since the checkpoint
    for (const e of g.enemies.list) e.dispose();
    g.enemies.list = []; g.enemies.pending = [];
    this.timeline = this.timeline.filter((x) => x.keep);
    for (const t of g.level.triggers) if (t.firedAtCheckpoint === cp.id) { t.fired = false; t.inside = false; }
    for (const [sid, e] of this.spawned) {
      const s = g.layout.spawns.find((x) => x.id === sid);
      const tr = g.level.triggers.find((t) => t.id === s.trigger);
      if ((tr && !tr.fired) || (s.trigger === 'power_on' && cp.id === 'power' && (!e || e.alive))) this.spawned.delete(sid);
    }
    if (this.alarm) { this.alarm.stop(1); this.alarm = null; } // its scheduled stop went with the timeline
    P.alive = true; P.health = P.maxHealth; P.action = null; P.stress = 0.3;
    P.teleport(cp.pos, cp.yaw);
    P.avatar.reset();
    P.weapon.rearm();
    g.cameraRig.yaw = P.yaw + Math.PI; g.cameraRig.pitch = -0.08; g.cameraRig.cinematic = null;
    g.state = 'playing';
    g.ui.hideDeath();
    g.ui.fadeTo(1, 1.5);
    g.sound.music('explore');
    if (cp.id === 'power') this.onTrigger('power_on', { id: 'power_on' });
  }

  update(dt, input) {
    const g = this.game;
    this.t += dt;
    const due = this.timeline.filter((x) => x.t <= this.t);
    this.timeline = this.timeline.filter((x) => x.t > this.t);
    for (const x of due) { try { x.fn(); } catch (e) { console.error('[script]', e); } }
    // interaction prompt
    if (g.state !== 'playing') { g.ui.prompt(null); return; }
    const P = g.player; let near = null;
    for (const it of this.interactables) {
      if (!it.enabled()) continue;
      const inside = it.box ? it.box.containsPoint(P.position) : P.position.distanceTo(it.pos) < it.radius;
      if (inside) { near = it; break; }
    }
    g.ui.prompt(near ? near.label : null, input.gamepad);
    if (near && input.interact && P.alive && !P.action) near.run();
    // music intensity from nearby threats
    const threat = g.enemies.list.some((e) => e.alive && e.position.distanceTo(P.position) < 16);
    if (threat !== this.lastThreat) { this.lastThreat = threat; g.sound.music(threat ? 'combat' : (this.powerOn ? 'explore' : 'tension')); }
  }
}
