// Procedural breathing + heartbeat inside the helmet, driven by stress / health / exertion.
// Breaths are sequenced inhale → exhale → pause from one-shot variations (no immediate repeats), with the
// state (calm / exert / hurt) re-evaluated at every breath boundary, so transitions are always natural.
// Heartbeat: single lub-dub samples scheduled at a BPM derived from stress, injury, exertion, low health.
import { BREATH } from './presets.js';
import { clamp, lerp, smoothstep, rand, pickNoRepeat } from './util.js';

export class Breath {
  constructor(engine) {
    this.e = engine;
    this.target = { stress: 0, health: 1, exertion: 0 };
    this.s = 0; // smoothed stress
    this.h = 1; // smoothed health
    this.x = 0; // smoothed exertion
    this.enabled = true;
    this.heartEnabled = true;
    this.volume = 1;
    this.heartVolume = 1;
    this.phase = 'in';
    this.state = 'calm';
    this.nextBreath = 0;
    this.nextBeat = 0;
    this.hist = [];
    this.bpm = 60;
    this.heartLevel = 0;
    this.lookahead = 0.12;
  }

  set({ stress, health, exertion, enabled, volume, heartVolume } = {}) {
    if (enabled !== undefined) { this.enabled = !!enabled; this._deadDisabled = false; }
    if (volume !== undefined) this.volume = clamp(volume, 0, 2);
    if (heartVolume !== undefined) this.heartVolume = clamp(heartVolume, 0, 2);
    if (stress !== undefined) this.target.stress = clamp(stress, 0, 1);
    if (health !== undefined) {
      this.target.health = clamp(health, 0, 1);
      if (health > 0 && !this.enabled && this._deadDisabled) { this.enabled = true; this._deadDisabled = false; }
    }
    if (exertion !== undefined) this.target.exertion = clamp(exertion, 0, 1);
  }

  /** Pause breathing for `sec` (e.g. while a pain grunt plays). */
  interrupt(sec) {
    const now = this.e.ctx.currentTime;
    this.nextBreath = Math.max(this.nextBreath, now + sec);
    this.phase = 'in';
  }

  update(dt) {
    const k = (tc) => 1 - Math.exp(-dt / tc);
    const T = this.target;
    this.s += (T.stress - this.s) * k(T.stress > this.s ? 0.8 : 5.0);
    this.x += (T.exertion - this.x) * k(T.exertion > this.x ? 0.7 : 4.0);
    this.h += (T.health - this.h) * k(0.4);
    const ctx = this.e.ctx;
    const now = ctx.currentTime;
    if (!this.e._canSchedule()) {
      this.nextBreath = now + 0.3;
      this.nextBeat = now + 0.3;
      return;
    }
    if (this.enabled) {
      if (this.nextBreath < now - 0.5) this.nextBreath = now + 0.05;
      let guard = 0;
      while (this.nextBreath <= now + this.lookahead && guard++ < 3) this._scheduleBreath(now);
    }
    this._heart(now);
  }

  intensity() {
    return Math.max(this.x, this.s * 0.85);
  }

  _scheduleBreath(now) {
    const hurt = this.h < 0.35;
    const I = this.intensity();
    let state = hurt ? 'hurt' : I > 0.45 ? 'exert' : 'calm';
    if (!hurt && this.state === 'exert' && I > 0.32) state = 'exert'; // hysteresis
    if (this.phase === 'in') this.state = state; // only switch state at cycle boundaries
    state = this.state;
    const group = `breath_${state}_${this.phase}`;
    const names = this.e.groups[group];
    if (!names) { this.nextBreath = now + 1; return; }
    const name = pickNoRepeat(names, this.hist, 2);
    const buf = this.e.loader.get(name);
    if (!buf) {
      this.e.loader.load(name).catch(() => {});
      this.nextBreath = now + 0.25;
      return;
    }
    const ie = clamp((I - 0.45) / 0.55, 0, 1);
    const ic = clamp(I / 0.45, 0, 1);
    const rate = state === 'calm' ? lerp(0.97, 1.06, ic) : state === 'exert' ? lerp(0.96, 1.1, ie) : rand(0.95, 1.03);
    const vol = (state === 'calm' ? lerp(0.6, 0.9, ic) : state === 'exert' ? lerp(0.8, 1.0, ie) : 0.9) * this.volume;
    const when = Math.max(this.nextBreath, now);
    this.e._startVoice(name, { bus: 'voice', helmet: true, volume: vol, pitch: rate, positional: false, priority: 4 },
      buf, when);
    const dur = buf.duration / rate;
    const cfg = BREATH[state];
    if (this.phase === 'in') {
      this.nextBreath = when + dur * cfg.overlap;
      this.phase = 'out';
    } else {
      const a = state === 'exert' ? ie : state === 'calm' ? ic : Math.random();
      const pause = lerp(cfg.pause[1], cfg.pause[0], a) * rand(0.85, 1.15);
      this.nextBreath = when + dur * cfg.overlap + pause;
      this.phase = 'in';
    }
  }

  _heart(now) {
    const inj = 1 - this.h;
    const lh = this.e.lowHealthLevel || 0;
    const I = Math.max(this.s, inj * 1.1, this.x * 0.55, lh);
    this.bpm = clamp(60 + 75 * this.s + 55 * inj * inj + 45 * this.x + 20 * lh, 55, 175);
    this.heartLevel = smoothstep(0.22, 0.85, I);
    if (!this.heartEnabled || this.heartLevel < 0.02 || !this.enabled) {
      this.nextBeat = now + 0.25;
      return;
    }
    if (this.nextBeat < now - 0.5) this.nextBeat = now + 0.05;
    if (this.nextBeat <= now + this.lookahead) {
      const name = this.bpm > 100 ? 'heart_fast' : 'heart_normal';
      const buf = this.e.loader.get(name);
      if (buf) {
        this.e._startVoice(name, { bus: 'voice', volume: this.heartLevel * 0.95 * this.heartVolume, positional: false,
          priority: 4 }, buf, Math.max(this.nextBeat, now));
      } else this.e.loader.load(name).catch(() => {});
      this.nextBeat = Math.max(this.nextBeat, now) + (60 / this.bpm) * rand(0.97, 1.03);
    }
  }
}
