// A playing sound instance. Positional chain:
//   source ─► gain ─► lowpass(air absorption + occlusion) ─► occGain ─► Panner(HRTF/equalpower) ─► bus.input
//                                                   └────► sendGain ─► bus.send (zone reverb, pre-panner)
// Non-positional chain: source ─► gain ─► bus.input (+ optional send).
import { clamp, dbToGain, readPosition, dist, setParam } from './util.js';
import { ENGINE_DEFAULTS } from './presets.js';

let VOICE_ID = 0;

export class Voice {
  constructor(engine, name, def, opts) {
    this.id = ++VOICE_ID;
    this.engine = engine;
    this.ctx = engine.ctx;
    this.name = name;
    this.def = def;
    this.group = def.group;
    this.opts = opts;
    this.bus = opts.bus || def.bus || 'sfx';
    this.loop = opts.loop !== undefined ? !!opts.loop : !!def.loop;
    this.priority = opts.priority !== undefined ? opts.priority : def.priority || 1;
    this.positional = opts.positional !== undefined ? !!opts.positional
      : !!(def.positional !== false && (opts.position || opts.object));
    this.pos = { x: 0, y: 0, z: 0 };
    this.object = opts.object || null;
    if (opts.position) readPosition(opts.position, this.pos);
    else if (this.object) readPosition(this.object, this.pos);
    this.refDistance = opts.refDistance ?? def.refDistance ?? 2;
    this.rolloff = opts.rolloff ?? def.rolloff ?? 1;
    this.maxDistance = opts.maxDistance ?? def.maxDistance ?? 80;
    this.occlusion = clamp(opts.occlusion ?? 0, 0, 1);
    this.baseVolume = (opts.volume ?? 1) * (def.volume ?? 1);
    const vv = opts.volVar ?? def.volVar ?? 0;
    if (vv) this.baseVolume *= dbToGain((Math.random() * 2 - 1) * vv);
    let rate = opts.pitch ?? 1;
    const pv = opts.pitchVar ?? def.pitchVar ?? 0;
    if (pv) rate *= Math.pow(2, ((Math.random() * 2 - 1) * pv) / 12);
    this.rate = rate;
    this.send = opts.reverb ?? engine.defaultSend(this.bus);
    this.startTime = 0;
    this.started = false;
    this.stopped = false;
    this.ended = false;
    this.audible = 1;
    this.lastFc = 0;
    this.distance = 0;
    this.onended = opts.onended || null;
    this._build();
  }

  _build() {
    const c = this.ctx;
    const bus = this.engine.mixer.buses[this.bus] || this.engine.mixer.buses.sfx;
    this.gain = c.createGain();
    this.gain.gain.value = 0;
    if (this.positional) {
      this.filter = c.createBiquadFilter();
      this.filter.type = 'lowpass';
      this.filter.Q.value = 0;
      this.filter.frequency.value = 20000;
      this.occGain = c.createGain();
      this.panner = c.createPanner();
      const hrtf = this.engine._allocHrtf(this);
      this.hrtf = hrtf;
      this.panner.panningModel = hrtf ? 'HRTF' : 'equalpower';
      this.panner.distanceModel = 'inverse';
      this.panner.refDistance = this.refDistance;
      this.panner.maxDistance = 100000;
      this.panner.rolloffFactor = this.rolloff;
      this._setPannerPos(true);
      this.gain.connect(this.filter);
      this.filter.connect(this.occGain);
      this.occGain.connect(this.panner);
      this.panner.connect(bus.input);
      if (this.send > 0) {
        this.sendGain = c.createGain();
        this.sendGain.gain.value = 0;
        this.filter.connect(this.sendGain);
        this.sendGain.connect(bus.send);
      }
      this._updateSpatial(true);
    } else {
      this.gain.connect(this.opts.helmet ? this.engine.mixer.helmetIn : bus.input);
      if (this.send > 0) {
        this.sendGain = c.createGain();
        this.sendGain.gain.value = this.send;
        this.gain.connect(this.sendGain);
        this.sendGain.connect(bus.send);
      }
    }
  }

  /** Start with a decoded buffer (called immediately or once loading finishes). */
  begin(buffer, when) {
    if (this.stopped || this.ended) return;
    const c = this.ctx;
    const src = c.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = this.rate;
    let offset = 0;
    if (this.loop) {
      src.loop = true;
      const ls = this.def.loopStart ?? 0;
      const le = this.def.loopEnd ?? buffer.duration;
      src.loopStart = ls;
      src.loopEnd = Math.min(le, buffer.duration);
      offset = ls;
      if (this.opts.offset === 'random') offset = ls + Math.random() * (src.loopEnd - ls);
      else if (typeof this.opts.offset === 'number') offset = ls + this.opts.offset;
    } else if (typeof this.opts.offset === 'number') offset = this.opts.offset;
    this.src = src;
    src.connect(this.gain);
    const t = Math.max(when ?? c.currentTime, c.currentTime);
    const fadeIn = this.opts.fadeIn ?? 0;
    const g = this.gain.gain;
    if (fadeIn > 0) {
      g.setValueAtTime(0, t);
      g.linearRampToValueAtTime(this.baseVolume, t + fadeIn);
    } else {
      g.setValueAtTime(this.baseVolume, t);
    }
    src.onended = () => this._onEnded();
    src.start(t, offset);
    this.startTime = t;
    this.started = true;
    this.duration = this.loop ? Infinity : (buffer.duration - offset) / this.rate;
  }

  _onEnded() {
    if (this.ended) return;
    this.ended = true;
    this._dispose();
    if (this.onended) {
      try { this.onended(this); } catch (e) { console.error(e); }
    }
  }

  _dispose() {
    const nodes = [this.src, this.gain, this.filter, this.occGain, this.panner, this.sendGain];
    for (const n of nodes) {
      if (n) { try { n.disconnect(); } catch (e) { /* ignore */ } }
    }
    if (this.hrtf) this.engine._freeHrtf(this);
    this.hrtf = false;
  }

  // ------------------------------------------------------------------ handle API
  get playing() {
    return !this.ended && !this.stopped;
  }

  stop(fade = 0.05) {
    if (this.stopped || this.ended) return;
    this.stopped = true;
    const c = this.ctx;
    const now = c.currentTime;
    if (!this.src) {
      this._onEnded();
      return;
    }
    const g = this.gain.gain;
    const f = Math.max(0.005, fade || 0);
    try {
      g.cancelScheduledValues(now);
      g.setValueAtTime(g.value, now);
      g.linearRampToValueAtTime(0, now + f);
      this.src.stop(now + f + 0.02);
    } catch (e) {
      this._onEnded();
    }
  }

  setVolume(v, fade = 0.05) {
    this.baseVolume = Math.max(0, v) * (this.def.volume ?? 1);
    if (!this.src || this.stopped) return;
    setParam(this.gain.gain, this.baseVolume, this.ctx, Math.max(0.005, fade / 3));
  }

  setPitch(rate, fade = 0.05) {
    this.rate = rate;
    if (this.src) setParam(this.src.playbackRate, rate, this.ctx, Math.max(0.005, fade / 3));
  }

  setPosition(p) {
    if (p) readPosition(p, this.pos);
  }

  follow(object) {
    this.object = object;
  }

  setOcclusion(o) {
    this.occlusion = clamp(o, 0, 1);
  }

  // ------------------------------------------------------------------ spatial update
  _setPannerPos(immediate) {
    const p = this.panner;
    if (!p) return;
    if (p.positionX) {
      if (immediate) {
        p.positionX.value = this.pos.x;
        p.positionY.value = this.pos.y;
        p.positionZ.value = this.pos.z;
      } else {
        const now = this.ctx.currentTime;
        p.positionX.setTargetAtTime(this.pos.x, now, 0.015);
        p.positionY.setTargetAtTime(this.pos.y, now, 0.015);
        p.positionZ.setTargetAtTime(this.pos.z, now, 0.015);
      }
    } else {
      p.setPosition(this.pos.x, this.pos.y, this.pos.z);
    }
  }

  _updateSpatial(immediate = false) {
    if (!this.positional) return;
    const e = this.engine;
    if (this.object) readPosition(this.object, this.pos);
    if (e.occlusionResolver && !this.opts.occlusionFixed && e._frame % 6 === this.id % 6) {
      const o = e.occlusionResolver(this.pos, e.listenerPos, this);
      if (typeof o === 'number') this.occlusion = clamp(o, 0, 1);
    }
    this._setPannerPos(immediate);
    const d = dist(this.pos, e.listenerPos);
    this.distance = d;
    // air absorption (exaggerated for readability) + occlusion low-pass, combined as series cutoffs
    const air = e.airAbsorption > 0 ? 22000 / (1 + (d / 18) * e.airAbsorption) : 22000;
    const occ = this.occlusion;
    const occFc = ENGINE_DEFAULTS.occlusionCutoff + (22000 - ENGINE_DEFAULTS.occlusionCutoff) * Math.pow(1 - occ, 2.5);
    const fc = clamp(1 / (1 / air + 1 / occFc), 120, 22000);
    const now = this.ctx.currentTime;
    if (immediate) this.filter.frequency.value = fc;
    else if (Math.abs(fc - this.lastFc) / (this.lastFc || 1) > 0.02) this.filter.frequency.setTargetAtTime(fc, now, 0.06);
    this.lastFc = fc;
    // distance culling (beyond maxDistance fade out; loops keep running silently)
    const cull = d > this.maxDistance ? 0 : d > this.maxDistance * 0.85 ? (this.maxDistance - d) / (this.maxDistance * 0.15) : 1;
    const og = cull * dbToGain(ENGINE_DEFAULTS.occlusionGainDb * occ);
    if (immediate) this.occGain.gain.value = og;
    else this.occGain.gain.setTargetAtTime(og, now, 0.08);
    if (this.sendGain) {
      // reverb send: distance-independent near field (direct/reverb ratio falls with distance),
      // gentle far attenuation; occlusion reduces the send much less than the direct path
      const s = this.send * cull * (1 - 0.35 * occ) / (1 + d * 0.012);
      if (immediate) this.sendGain.gain.value = s;
      else this.sendGain.gain.setTargetAtTime(s, now, 0.08);
    }
    // estimated audibility for voice stealing
    const roll = this.refDistance / (this.refDistance + this.rolloff * Math.max(0, d - this.refDistance));
    this.audible = this.baseVolume * roll * og;
  }
}
