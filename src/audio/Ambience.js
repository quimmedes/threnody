// Zone ambience: crossfaded non-positional stereo beds + random positional one-shots scheduled around the
// listener at believable distances / directions / occlusions (groans in the hull, distant clangs, drips...).
import { AMBIENCE } from './presets.js';
import { rand, randRange } from './util.js';

export class Ambience {
  constructor(engine) {
    this.e = engine;
    this.presetName = null;
    this.beds = new Map(); // name -> Voice
    this.slots = [];
    this.enabled = true;
    this.level = 1;
    this.suppressUntil = 0;
  }

  set(name, fade = 3) {
    const p = AMBIENCE[name];
    if (!p || name === this.presetName) return;
    this.presetName = name;
    const e = this.e;
    const now = e.ctx.currentTime;
    const want = new Map(p.beds.map((b) => [b.name, b.volume]));
    for (const [bed, v] of this.beds) {
      if (!want.has(bed)) {
        v.stop(fade);
        this.beds.delete(bed);
      }
    }
    for (const [bed, vol] of want) {
      const cur = this.beds.get(bed);
      if (cur && cur.playing) cur.setVolume(vol * this.level, fade);
      else if (e.has(bed)) {
        const v = e.play(bed, { bus: 'ambience', loop: true, volume: vol * this.level, fadeIn: fade, offset: 'random',
          positional: false, priority: 2 });
        if (v && v.playing !== undefined) this.beds.set(bed, v);
      }
    }
    this.slots = p.oneshots.filter((o) => e.groups[o.group]).map((o) => ({
      cfg: o, next: now + randRange(o.interval) * rand(0.25, 0.9),
    }));
    // warm up the one-shot buffers
    for (const o of p.oneshots) {
      for (const n of e.groups[o.group] || []) e.loader.load(n).catch(() => {});
    }
  }

  setLevel(v, fade = 1) {
    this.level = v;
    const p = AMBIENCE[this.presetName];
    if (!p) return;
    for (const b of p.beds) {
      const voice = this.beds.get(b.name);
      if (voice) voice.setVolume(b.volume * v, fade);
    }
  }

  stop(fade = 2) {
    for (const v of this.beds.values()) v.stop(fade);
    this.beds.clear();
    this.slots = [];
    this.presetName = null;
  }

  update() {
    if (!this.enabled || !this.slots.length || !this.e._canSchedule()) return;
    const e = this.e;
    const now = e.ctx.currentTime;
    for (const s of this.slots) {
      if (now < s.next) continue;
      s.next = now + randRange(s.cfg.interval);
      if (s.cfg.chance !== undefined && Math.random() > s.cfg.chance) continue;
      if (now < this.suppressUntil) continue;
      const d = randRange(s.cfg.dist);
      const az = rand(0, Math.PI * 2);
      const el = s.cfg.elev ? randRange(s.cfg.elev) : rand(-0.15, 0.35);
      const L = e.listenerPos;
      const pos = {
        x: L.x + Math.cos(el) * Math.cos(az) * d,
        y: L.y + Math.sin(el) * d,
        z: L.z + Math.cos(el) * Math.sin(az) * d,
      };
      e.playVariant(s.cfg.group, {
        position: pos, bus: 'ambience', volume: randRange(s.cfg.vol || 1) * this.level,
        occlusion: s.cfg.occ ? randRange(s.cfg.occ) : 0, occlusionFixed: true, priority: 1, hrtf: d < 30,
        allowLate: true, // random timing anyway: a lazily-decoded one-shot may start late instead of being dropped
      });
    }
  }
}
