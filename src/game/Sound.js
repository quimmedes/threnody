// Sound director: the only place gameplay code talks to the audio engine (src/audio/AudioEngine.js).
// Maps game-side event names onto the synthesized library's groups, owns zone reverb/ambience switching,
// world-geometry occlusion, music state mapping and positional emitter loops (steam, vents, lamps, machines).
import * as THREE from 'three/webgpu';
import { G } from '../physics/Physics.js';

// game name -> [group, default opts]
const ALIAS = {
  rivet_dry: ['rivet_dry', {}],
  rivet_fire: ['rivet_fire', { pitchVar: 0.6 }],
  rivet_charge: ['rivet_charge', {}],
  impact_metal: ['rivet_impact_metal', { pitchVar: 1.5 }],
  ricochet: ['rivet_ricochet', { pitchVar: 2 }],
  reload_eject: ['rivet_reload_eject', {}],
  reload_insert: ['rivet_reload_insert', {}],
  reload_latch: ['rivet_reload_latch', {}],
  rivet_vent: ['rivet_vent', {}],
  melee_swing: ['melee_whoosh', { pitchVar: 1.5 }],
  whoosh: ['melee_whoosh', { volume: 0.7, pitch: 0.8 }],
  stomp: ['stomp_impact', {}],
  melee_hit: ['gore_splat', {}],
  flesh_impact: ['rivet_impact_flesh', { pitchVar: 1.5 }],
  dismember: ['gore_sever', {}],
  gore_splat: ['gore_splat', {}],
  player_hurt: ['player_pain', {}, ['player_hit']], // voice + the armour being struck
  player_death: ['player_death', {}],
  suit_servo: ['suit_servo', {}],
  suit_clank: ['suit_clank', {}],
  husk_alert: ['husk_growl', {}],
  husk_growl: ['husk_growl', {}],
  husk_scream: ['husk_scream', {}],
  husk_attack: ['husk_attack', {}],
  husk_death: ['husk_death', {}],
  husk_pain: ['husk_pain', {}],
  husk_step: ['husk_step', { pitchVar: 1 }],
  husk_joint: ['husk_joint', { pitchVar: 2 }],
  // the crawler has its own chitinous voice (chitter/screech/pain/death/skitter); footfalls borrow the husk step pitched up
  crawler_alert: ['crawler_screech', { volume: 0.9 }],
  crawler_growl: ['crawler_chitter', { volume: 0.85 }],
  crawler_scream: ['crawler_screech', {}],
  crawler_attack: ['crawler_screech', { volume: 0.8, pitch: 1.1 }],
  crawler_death: ['crawler_death', {}],
  crawler_pain: ['crawler_pain', {}],
  crawler_step: ['husk_step', { volume: 0.4, pitch: 1.6 }],
  crawler_joint: ['crawler_chitter', { volume: 0.55, pitch: 1.15 }],
  crawler_skitter: ['crawler_skitter_loop', { loop: true }],
  vent_burst: ['vent_burst', { refDistance: 3 }],
  vent_scuttle: ['husk_vent_loop', { loop: true, volume: 0.9 }],
  pickup_med: ['pickup_health', {}],
  pickup_ammo: ['pickup_ammo', {}],
  airlock_cycle: ['airlock_depress', {}],
  airlock_repress: ['airlock_repress', {}],
  relay_throw: ['relay_lever', {}],
  power_surge: ['amb_power_surge', {}],
  door_open: ['door_open', {}],
  door_close: ['door_close', {}],
  door_locked: ['door_locked', {}],
  door_unlock: ['door_unlock', {}],
  drip: ['amb_drip', {}],
  spark: ['amb_spark', {}],
  fluoro_flicker: ['fluoro_flicker', { refDistance: 3, maxDistance: 30 }],
  tram_arrive: ['tram_arrive', { refDistance: 8, maxDistance: 160 }],
  tram_depart: ['tram_depart', { positional: false }],
  steam_burst: ['amb_steam_burst', {}],
  arm_servo: ['amb_arm_servo', { refDistance: 8, maxDistance: 120 }],
  ui_interact: ['ui_interact', { positional: false }],
  ui_objective: ['ui_objective', { positional: false }],
  ui_move: ['ui_move', { positional: false }],
  ui_select: ['ui_select', { positional: false }],
  ui_back: ['ui_back', { positional: false }],
};

// level zone id -> [reverb zone, ambience preset]
const ZONE_AUDIO = {
  airlock: ['airlock', 'airlock'],
  c7: ['corridor', 'corridor'],
  corrD: ['corridor', 'corridor'],
  corrE: ['corridor', 'corridor'],
  junction: ['room', 'room'],
  hall: ['hall', 'hall'],
  tram: ['hall', 'tram'],
};

const MUSIC = { calm: 'explore', explore: 'explore', tension: 'tension', combat: 'combat', death: 'silence', silence: 'silence', ending: 'ending' };

const _o = new THREE.Vector3(), _d = new THREE.Vector3();

export class Sound {
  constructor(game) {
    this.game = game;
    this.a = game.audio;
    this.zone = null;
    this.loops = [];
    this.musicState = null;
    if (this.a.setOcclusionResolver && game.physics) this.a.setOcclusionResolver((src, lis) => this.occlusion(src, lis));
    if (this.a.setListener) this.a.setListener(game.camera);
  }

  /** Play a game sound (alias or raw manifest group). opts as AudioEngine.play. Returns handle. */
  play(name, opts = {}) {
    const al = ALIAS[name];
    const group = al ? al[0] : name;
    const o = al ? { ...al[1], ...opts } : opts;
    if (al && al[1].pitch && opts.pitch) o.pitch = al[1].pitch * opts.pitch;
    if (al && al[1].volume && opts.volume) o.volume = al[1].volume * opts.volume;
    if (o.position && o.position.isVector3) o.position = o.position.clone();
    if (al && al[2]) for (const extra of al[2]) this.play(extra, { position: o.position, positional: o.positional }); // layered companions
    return this.a.play ? this.a.play(group, o) : null;
  }

  footstep(surface, opts) { return this.a.footstep ? this.a.footstep(surface, opts) : null; }

  music(state, opts) {
    const s = MUSIC[state] || state;
    if (s === this.musicState && !opts) return;
    this.musicState = s;
    this.a.setMusicState && this.a.setMusicState(s, opts);
  }

  stinger(name) { this.a.stinger && this.a.stinger(/^mus_/.test(name || '') ? name : undefined); }

  /** World occlusion between a source and the listener: 0 (clear) .. 1 (behind solid steel). */
  occlusion(src, lis) {
    const ph = this.game.physics;
    if (!ph) return 0;
    _o.set(src.x, src.y, src.z); _d.set(lis.x - src.x, lis.y - src.y, lis.z - src.z);
    const len = _d.length();
    if (len < 0.5) return 0;
    _d.divideScalar(len);
    // two rays (direct + slightly raised) so a railing or pipe doesn't fully muffle a creature
    let occ = 0;
    const h1 = ph.raycast(_o, _d, len - 0.3, G.WORLD);
    if (h1) occ += 0.6;
    _o.y += 0.6;
    const h2 = ph.raycast(_o, _d, len - 0.3, G.WORLD);
    if (h2) occ += 0.4;
    return occ;
  }

  /** Persistent positional loop (steam vents, fans, lamps). Returns handle with .setVolume. */
  loop(name, position, opts = {}) {
    const h = this.play(name, { position, loop: true, fadeIn: 1.5, offset: 'random', ...opts });
    if (h) this.loops.push(h);
    return h;
  }

  update(dt) {
    const g = this.game;
    const z = g.player && g.level ? g.level.zoneAt(g.player.position.clone().add(new THREE.Vector3(0, 1, 0))) : null;
    if (z && z !== this.zone) {
      this.zone = z;
      const za = ZONE_AUDIO[z];
      if (za) {
        this.a.setReverbZone && this.a.setReverbZone(za[0], 1, 1.2);
        this.a.setAmbience && this.a.setAmbience(za[1], 3);
        this.a.preloadZone && this.a.preloadZone(za[1]);
      }
    }
    void dt;
  }
}
