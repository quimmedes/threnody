// THRENODY runtime audio engine (WebAudio). See docs/assets/audio.md for the full API.
//
//   import { AudioEngine } from './audio/AudioEngine.js';
//   const audio = new AudioEngine();
//   await audio.init({ manifestUrl: import.meta.env.BASE_URL + 'assets/audio/manifest.json' });
//   window.addEventListener('pointerdown', () => audio.resume(), { once: true });
//   audio.setListener(camera);            // every frame: audio.update(dt)
//   const h = audio.play('rivet_fire', { position: gunMuzzle });   // h.stop(0.2), h.setVolume(.5), h.playing
//
import { Loader } from './Loader.js';
import { Mixer } from './Mixer.js';
import { Voice } from './Voice.js';
import { Breath } from './Breath.js';
import { Ambience } from './Ambience.js';
import { Music } from './Music.js';
import { ZONES, ENGINE_DEFAULTS, BUS_REVERB_SEND, AMBIENCE } from './presets.js';
import { clamp, readListener, readPosition, dist, pickNoRepeat, smoothstep, rand } from './util.js';

const NULL_HANDLE = Object.freeze({
  stop() {}, setVolume() {}, setPosition() {}, setOcclusion() {}, setPitch() {}, follow() {},
  playing: false, name: null, isNull: true,
});

export class AudioEngine {
  constructor(options = {}) {
    this.options = { ...ENGINE_DEFAULTS, ...options };
    this.ctx = null;
    this.ready = false;
    this.manifest = null;
    this.groups = {};
    this.voices = [];
    this.history = {};
    this.listener = null;
    this.listenerPos = { x: 0, y: 0, z: 0 };
    this.listenerFwd = { x: 0, y: 0, z: -1 };
    this.listenerUp = { x: 0, y: 1, z: 0 };
    this.hrtfCount = 0;
    this.airAbsorption = this.options.airAbsorption;
    this.occlusionResolver = null;
    this.lowHealthTarget = 0;
    this.lowHealthLevel = 0;
    this.tinnitus = null;
    this.zone = null;
    this.autoAmbience = true;
    this._frame = 0;
    this._warned = new Set();
    this.offline = false;
  }

  // =================================================================== lifecycle
  /**
   * @param {object} o
   *  manifestUrl  URL of manifest.json (default /assets/audio/manifest.json)
   *  context      optional existing (Offline)AudioContext
   *  baseUrl      asset base (default: manifest folder)
   *  format       'ogg' | 'm4a' (default: auto-detect via canPlayType)
   *  preload      decode all `preload` sounds at init (default true)
   *  waitForPreload  await the preload (default true)
   *  autoAmbience setReverbZone() also switches zone ambience presets (default true)
   *  zone         initial reverb/ambience zone
   */
  async init(o = {}) {
    const {
      manifestUrl = import.meta.env.BASE_URL + 'assets/audio/manifest.json', context = null, baseUrl, format, preload = true,
      waitForPreload = true, autoAmbience = true, zone = null, latencyHint = 'interactive',
    } = o;
    this.autoAmbience = autoAmbience;
    if (context) {
      this.ctx = context;
      this.offline = typeof OfflineAudioContext !== 'undefined' && context instanceof OfflineAudioContext;
    } else {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC({ latencyHint });
    }
    // Warm up the browser's HRTF database (loaded on a background thread when the first HRTF panner is created).
    // Realtime contexts would otherwise render the first positional sounds without HRTF; Chromium's offline
    // renderer blocks on the loader and was observed to stall for good under heavy CPU load.
    const warmT0 = performance.now();
    this._hrtfWarm = this.ctx.createPanner();
    this._hrtfWarm.panningModel = 'HRTF';
    const res = await fetch(manifestUrl);
    if (!res.ok) throw new Error(`[audio] manifest HTTP ${res.status}`);
    this.manifest = await res.json();
    this.groups = this.manifest.groups || {};
    const base = baseUrl ?? manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1);
    this.loader = new Loader(this.ctx, this.manifest, base, format);
    this.mixer = new Mixer(this.ctx, { destination: o.destination });
    this.breath = new Breath(this);
    this.ambience = new Ambience(this);
    this.music = new Music(this);

    // impulse responses first (reverb zones + helmet)
    const irNames = Object.values(ZONES).map((z) => z.ir).concat(['ir_helmet']).filter((n) => this.has(n));
    const irLoad = Promise.allSettled(irNames.map((n) => this.loader.load(n).then((buf) => {
      if (n === 'ir_helmet') this.mixer.setHelmetBuffer(buf);
      else {
        const zoneName = Object.keys(ZONES).find((z) => ZONES[z].ir === n);
        this.mixer.setZoneBuffer(zoneName, buf);
      }
    })));
    let pre = Promise.resolve();
    if (preload) {
      const names = Object.keys(this.manifest.sounds).filter((n) => this.manifest.sounds[n].preload &&
        !n.startsWith('ir_'));
      pre = this.loader.loadMany(names);
    }
    if (waitForPreload) await Promise.all([irLoad, pre]);
    else await irLoad;
    if (this.offline) { // give the HRTF loader time before the caller starts rendering
      const left = (o.hrtfWarmupMs ?? 1500) - (performance.now() - warmT0);
      if (left > 0) await new Promise((r) => setTimeout(r, left));
    }
    this.ready = true;
    if (zone) this.setReverbZone(zone, 1, 0.01);
    return this;
  }

  /** Resume the AudioContext (call from the first user gesture). Returns a promise. */
  resume() {
    if (this.ctx && this.ctx.state !== 'running' && this.ctx.resume) return this.ctx.resume();
    return Promise.resolve();
  }

  suspend() {
    if (this.ctx && this.ctx.suspend && !this.offline) return this.ctx.suspend();
    return Promise.resolve();
  }

  dispose() {
    this.stopAll(0.01);
    if (this.ctx && this.ctx.close && !this.offline) this.ctx.close();
    this.ready = false;
  }

  /** Whether timed / random scheduling should run (avoids piling up events while suspended). */
  _canSchedule() {
    return this.ready && (this.offline || this.ctx.state === 'running');
  }

  has(name) {
    return !!(this.manifest && (this.manifest.sounds[name] || this.groups[name]));
  }

  /** Load (decode) sounds / groups ahead of time. Returns a promise. */
  preload(names) {
    const list = [];
    for (const n of [].concat(names)) {
      if (this.manifest.sounds[n]) list.push(n);
      else if (this.groups[n]) list.push(...this.groups[n]);
    }
    return this.loader.loadMany(list);
  }

  /** Preload what a zone's ambience preset needs (beds + one-shot groups). */
  preloadZone(zone) {
    const p = AMBIENCE[zone];
    if (!p) return Promise.resolve();
    return this.preload([...p.beds.map((b) => b.name), ...p.oneshots.map((o) => o.group)]);
  }

  // =================================================================== frame update
  setListener(object3D) {
    this.listener = object3D;
  }

  update(dt = 1 / 60) {
    if (!this.ready) return;
    this._frame++;
    const ctx = this.ctx;
    if (this.listener && readListener(this.listener, this.listenerPos, this.listenerFwd, this.listenerUp)) {
      this._pushListener();
    }
    const vs = this.voices;
    let w = 0;
    for (let i = 0; i < vs.length; i++) {
      const v = vs[i];
      if (v.ended) continue;
      if (v.positional && v.panner) v._updateSpatial(false);
      vs[w++] = v;
    }
    vs.length = w;
    // low health smoothing + tinnitus layer
    const lh = this.lowHealthLevel + (this.lowHealthTarget - this.lowHealthLevel) * (1 - Math.exp(-dt / 0.35));
    if (Math.abs(lh - this.lowHealthLevel) > 1e-4 || this._frame % 30 === 0) {
      this.lowHealthLevel = lh;
      this.mixer.setLowHealth(lh);
      this._updateTinnitus(lh);
    }
    this.breath.update(dt);
    this.ambience.update(dt);
    this.music.update(dt);
    if (this._frame % 15 === 0) this.mixer.tick();
  }

  _pushListener() {
    const l = this.ctx.listener;
    const p = this.listenerPos;
    const f = this.listenerFwd;
    const u = this.listenerUp;
    if (l.positionX) {
      const now = this.ctx.currentTime;
      const tc = 0.012;
      l.positionX.setTargetAtTime(p.x, now, tc);
      l.positionY.setTargetAtTime(p.y, now, tc);
      l.positionZ.setTargetAtTime(p.z, now, tc);
      l.forwardX.setTargetAtTime(f.x, now, tc);
      l.forwardY.setTargetAtTime(f.y, now, tc);
      l.forwardZ.setTargetAtTime(f.z, now, tc);
      l.upX.setTargetAtTime(u.x, now, tc);
      l.upY.setTargetAtTime(u.y, now, tc);
      l.upZ.setTargetAtTime(u.z, now, tc);
    } else {
      l.setPosition(p.x, p.y, p.z);
      l.setOrientation(f.x, f.y, f.z, u.x, u.y, u.z);
    }
  }

  // =================================================================== playback
  defaultSend(bus) {
    return BUS_REVERB_SEND[bus] ?? 0;
  }

  _resolve(name) {
    const m = this.manifest;
    if (!m) return null;
    if (m.sounds[name]) return name;
    const g = this.groups[name];
    if (g && g.length) {
      const h = this.history[name] || (this.history[name] = []);
      return pickNoRepeat(g, h, Math.min(2, g.length - 1));
    }
    return null;
  }

  /**
   * Play a sound (or a random variation if `name` is a group).
   * opts: position (Vector3|[x,y,z]), object (Object3D to follow), volume, pitch (rate multiplier),
   *       pitchVar (± semitones), volVar (± dB), bus, loop, refDistance, rolloff, maxDistance,
   *       occlusion (0..1), delay (s), reverb (send 0..1), fadeIn (s), offset (s | 'random'),
   *       priority, positional (bool), hrtf (bool), onended(handle)
   * Returns a handle { stop(fade), setVolume(v, fade), setPosition(p), setOcclusion(o), setPitch(r),
   *                    follow(obj), playing }.
   */
  play(name, opts = {}) {
    if (!this.ready) return NULL_HANDLE;
    const resolved = this._resolve(name);
    if (!resolved) {
      if (!this._warned.has(name)) {
        this._warned.add(name);
        console.warn(`[audio] unknown sound "${name}"`);
      }
      return NULL_HANDLE;
    }
    const def = this.manifest.sounds[resolved];
    const loop = opts.loop !== undefined ? opts.loop : def.loop;
    // don't pile up one-shots while the context is suspended (autoplay policy) unless forced
    if (!loop && !opts.force && !this._canSchedule()) return NULL_HANDLE;
    // distance cull one-shots that would be inaudible
    if (!loop && (opts.position || opts.object) && def.positional !== false && opts.positional !== false) {
      const p = readPosition(opts.position || opts.object, { x: 0, y: 0, z: 0 });
      const maxd = opts.maxDistance ?? def.maxDistance ?? 80;
      if (p && dist(p, this.listenerPos) > maxd) return NULL_HANDLE;
    }
    if (!this._makeRoom(def, opts)) return NULL_HANDLE;
    const when = this.ctx.currentTime + (opts.delay || 0);
    const buf = this.loader.get(resolved);
    const v = new Voice(this, resolved, def, { ...opts, loop });
    this.voices.push(v);
    if (buf) v.begin(buf, when);
    else {
      this.loader.load(resolved).then((b) => {
        const late = this.ctx.currentTime - when;
        if (!v.stopped && (loop || late < 0.25 || opts.allowLate)) v.begin(b, Math.max(when, this.ctx.currentTime));
        else v._onEnded();
      }).catch((err) => {
        console.warn(`[audio] failed to load ${resolved}:`, err && err.message ? err.message : err);
        v._onEnded();
      });
    }
    this._onPlay(def.group, v);
    return v;
  }

  /** Play a random variation of a group with no immediate repeats. */
  playVariant(group, opts = {}) {
    return this.play(group, opts);
  }

  /** Internal: start a voice with an already-decoded buffer at an exact time (breath, heart, music). */
  _startVoice(name, opts, buf, when) {
    const def = this.manifest.sounds[name];
    if (!this._makeRoom(def, opts)) return NULL_HANDLE;
    const v = new Voice(this, name, def, opts);
    this.voices.push(v);
    v.begin(buf, when);
    return v;
  }

  _onPlay(group, v) {
    if (group === 'player_pain') this.breath.interrupt(0.9);
    else if (group === 'player_death') {
      this.breath.enabled = false;
      this.breath._deadDisabled = true;
    }
  }

  /** Voice limiting: per-group cap (steal oldest) and global cap (steal least important / quietest). */
  _makeRoom(def, opts) {
    const group = def.group;
    const cap = opts.maxVoices ?? def.maxVoices ?? this.options.groupVoices;
    const same = this.voices.filter((v) => v.group === group && v.playing);
    if (same.length >= cap) {
      same.sort((a, b) => a.startTime - b.startTime);
      for (let i = 0; i <= same.length - cap; i++) same[i].stop(0.04);
    }
    // UI voices are 2D, short and cheap: never refuse or let them steal (a dropped menu click reads as a bug).
    if ((opts.bus ?? def.bus) === 'ui') return true;
    const live = this.voices.filter((v) => v.playing);
    if (live.length >= this.options.maxVoices) {
      const pri = opts.priority ?? def.priority ?? 1;
      let worst = null;
      for (const v of live) {
        if (v.loop && v.bus === 'music') continue;
        if (!worst || v.priority < worst.priority || (v.priority === worst.priority && v.audible < worst.audible)) worst = v;
      }
      if (!worst || worst.priority > pri) return false;
      worst.stop(0.03);
    }
    return true;
  }

  _allocHrtf(voice) {
    if (voice.opts.hrtf === false) return false;
    if (this.hrtfCount >= this.options.hrtfVoices) return false;
    this.hrtfCount++;
    return true;
  }

  _freeHrtf() {
    this.hrtfCount = Math.max(0, this.hrtfCount - 1);
  }

  stopAll(fade = 0.2) {
    for (const v of this.voices) v.stop(fade);
    this.ambience.stop(fade);
    this.music.stems = {};
    this.music.started = false;
    this.music.state = 'silence';
    if (this.tinnitus) { this.tinnitus.stop(fade); this.tinnitus = null; }
  }

  /** Player footstep helper: surface 'grate' | 'plate' | 'water' | 'land'; adds occasional suit foley. */
  footstep(surface = 'plate', opts = {}) {
    const g = surface === 'land' ? 'footstep_land' : `footstep_${surface}`;
    const h = this.play(this.groups[g] ? g : 'footstep_plate', opts);
    if (surface !== 'land' && Math.random() < (opts.run ? 0.45 : 0.2)) {
      this.play('suit_foley', { ...opts, volume: (opts.volume ?? 1) * 0.8, delay: (opts.delay || 0) + rand(0.02, 0.12) });
    }
    return h;
  }

  // =================================================================== zones, music, breathing
  /** Crossfade convolution reverb to `name` ('corridor'|'room'|'hall'|'airlock') at wet level `mix`. */
  setReverbZone(name, mix = 1, fade = 1.5) {
    if (name === null || name === 'none') { // dry (e.g. vacuum / cutscene); ambience preset unchanged
      this.mixer.setZone(null, 0, fade);
      this.zone = null;
      return;
    }
    if (!ZONES[name]) {
      if (!this._warned.has('zone:' + name)) { this._warned.add('zone:' + name); console.warn(`[audio] unknown zone ${name}`); }
      return;
    }
    this.mixer.setZone(name, mix, fade);
    if (this.autoAmbience && name !== this.zone) this.ambience.set(name, Math.max(1.5, fade * 2));
    this.zone = name;
  }

  /** Switch the zone ambience preset explicitly (e.g. 'tram', 'silent'). */
  setAmbience(preset, fade = 3) {
    this.ambience.set(preset, fade);
  }

  /** 'explore' | 'tension' | 'combat' | 'silence' | 'ending'. opts: { fade, stinger } */
  setMusicState(state, opts = {}) {
    return this.music.setState(state, opts);
  }

  /** Jump-scare stinger (random from mus_stinger_* unless a name is given). */
  stinger(name) {
    return this.music.stinger(name);
  }

  /** Drive procedural breathing + heartbeat: {stress, health, exertion} 0..1; optional {enabled, volume,
   *  heartVolume} (e.g. disable for cutscenes / out-of-suit scenes). */
  setBreathing(params = {}) {
    this.breath.set(params);
  }

  /** Low-health muffling of the world + tinnitus ring + stronger heartbeat. x: 0 (fine) .. 1 (near death). */
  setLowHealth(x) {
    this.lowHealthTarget = clamp(x, 0, 1);
  }

  _updateTinnitus(x) {
    const g = smoothstep(0.35, 1.0, x) * 0.7;
    if (g > 0.005 && !this.tinnitus && this.has('tinnitus_loop')) {
      this.tinnitus = this.play('tinnitus_loop', { bus: 'voice', loop: true, volume: g, fadeIn: 1.0, positional: false });
    } else if (this.tinnitus) {
      if (g <= 0.005) {
        this.tinnitus.stop(1.0);
        this.tinnitus = null;
      } else this.tinnitus.setVolume(g, 0.3);
    }
  }

  setMasterVolume(v) {
    this.mixer.setMasterVolume(v);
  }

  setBusVolume(bus, v) {
    this.mixer.setBusVolume(bus, v);
  }

  /** Optional raycast hook: fn(sourcePos, listenerPos, handle) -> occlusion 0..1 (polled ~10 Hz per voice). */
  setOcclusionResolver(fn) {
    this.occlusionResolver = fn;
  }

  getStats() {
    const live = this.voices.filter((v) => v.playing);
    return {
      state: this.ctx ? this.ctx.state : 'none',
      sampleRate: this.ctx ? this.ctx.sampleRate : 0,
      format: this.loader ? this.loader.format : null,
      voices: live.length,
      hrtf: this.hrtfCount,
      loaded: this.loader ? this.loader.buffers.size : 0,
      failed: this.loader ? [...this.loader.failed.keys()] : [],
      decodedMB: this.loader ? +(this.loader.bytesDecoded / 1048576).toFixed(1) : 0,
      zone: this.zone,
      ambience: this.ambience ? this.ambience.presetName : null,
      music: this.music ? this.music.state : null,
      bpm: this.breath ? Math.round(this.breath.bpm) : 0,
      breath: this.breath ? this.breath.state : null,
      lowHealth: +this.lowHealthLevel.toFixed(2),
    };
  }
}

export default AudioEngine;
