// Layered adaptive score: all stems share one loop length and start on the same AudioContext time, so they
// stay sample-locked; states are just per-stem gain targets with state-specific crossfade times.
// Stingers duck the stems (not the music bus) and briefly suppress ambient one-shots.
import { MUSIC_STEMS, MUSIC_STATES } from './presets.js';
import { pickNoRepeat } from './util.js';

export class Music {
  constructor(engine) {
    this.e = engine;
    this.state = 'silence';
    this.stems = {}; // name -> Voice
    this.started = false;
    this.starting = null;
    this.hist = [];
    this.silentSince = 0;
    this.level = 1;
  }

  async _ensureStarted() {
    if (this.started) return;
    if (this.starting) return this.starting;
    const e = this.e;
    this.starting = (async () => {
      const names = MUSIC_STEMS.filter((n) => e.has(n));
      await Promise.allSettled(names.map((n) => e.loader.load(n)));
      const t = e.ctx.currentTime + 0.1;
      for (const n of names) {
        const buf = e.loader.get(n);
        if (!buf) continue;
        const v = e._startVoice(n, { bus: 'music', loop: true, volume: 0, positional: false, priority: 9 }, buf, t);
        this.stems[n] = v;
      }
      this.started = true;
      this.starting = null;
    })();
    return this.starting;
  }

  async setState(state, opts = {}) {
    const cfg = MUSIC_STATES[state];
    if (!cfg) {
      console.warn(`[audio] unknown music state "${state}"`);
      return;
    }
    const prev = this.state;
    this.state = state;
    const fade = opts.fade ?? cfg.fade;
    const anyOn = Object.values(cfg.gains).some((g) => g > 0);
    if (anyOn) await this._ensureStarted();
    if (this.state !== state) return; // superseded while loading
    for (const [n, v] of Object.entries(this.stems)) {
      const g = (cfg.gains[n] ?? 0) * this.level;
      v.setVolume(g, fade);
    }
    if (!anyOn) this.silentSince = this.e.ctx.currentTime;
    if (cfg.sting) this.e.play(cfg.sting, { bus: 'music', positional: false, delay: 0.3, priority: 9 });
    const wantSting = opts.stinger ?? (state === 'combat' && prev !== 'combat' && prev !== 'silence');
    if (wantSting) this.stinger();
  }

  stinger(name) {
    const e = this.e;
    if (!name) name = pickNoRepeat(e.groups.mus_stinger || [], this.hist, 2);
    if (!name) return null;
    const h = e.play(name, { bus: 'music', positional: false, priority: 10 });
    // duck stems for ~1.5 s, then recover; suppress ambience one-shots briefly; dip ambience bus
    const now = e.ctx.currentTime;
    for (const [n, v] of Object.entries(this.stems)) {
      if (!v.gain) continue;
      const g = v.gain.gain;
      const base = v.baseVolume;
      g.cancelScheduledValues(now);
      g.setValueAtTime(g.value, now);
      g.linearRampToValueAtTime(base * 0.3, now + 0.03);
      g.setValueAtTime(base * 0.3, now + 1.4);
      g.linearRampToValueAtTime(base, now + 3.5);
    }
    e.mixer.duck('ambience', 0.55, 0.03, 1.2, 2.5);
    e.ambience.suppressUntil = now + 4;
    return h;
  }

  setLevel(v, fade = 1) {
    this.level = v;
    const cfg = MUSIC_STATES[this.state];
    for (const [n, voice] of Object.entries(this.stems)) voice.setVolume((cfg.gains[n] ?? 0) * v, fade);
  }

  update() {
    // free the stems after a long silence (CPU); they restart in sync on the next non-silent state
    if (this.started && this.state === 'silence' && this.e.ctx.currentTime - this.silentSince > 12) {
      for (const v of Object.values(this.stems)) v.stop(0.1);
      this.stems = {};
      this.started = false;
    }
  }
}
