// Bus graph:
//
//   voices ─► bus.input ─► bus.duck ─► bus.out(user vol) ─┬─► world ─► lowHealthLP ─► worldGain ─┐
//                                                           (sfx, ambience, music)                  │
//   voice/ui buses ───────────────────────────────────────────────────────────────────────────────►├─► master ─► limiter ─► post (makeup comp.) ─► safety clipper ─► destination
//   voices ─► (send) ─► bus.send(mirrors vol×duck) ─► reverbIn ─► HP ─► convolver[zone] ─► zoneGain ─► reverbOut ─► world
//   breathing ─► helmetIn ─► helmet convolver ─► helmetWet ─► voice bus input (+ dry path)
//
import { BUSES, ZONES, ENGINE_DEFAULTS } from './presets.js';
import { clamp, setParam } from './util.js';

export class Mixer {
  constructor(ctx, opts = {}) {
    this.ctx = ctx;
    const c = ctx;
    this.master = c.createGain();
    // Master limiter. DynamicsCompressorNode adds an automatic makeup gain of 0.6*|T*(1-1/R)| dB (Web Audio
    // spec), which would push the output above the threshold; `post` cancels it so material below the
    // threshold passes at unity minus 0.3 dB. 6 ms internal lookahead + 1 ms attack keep overshoot small.
    const T = -2.5, R = 20;
    this.limiter = c.createDynamicsCompressor();
    this.limiter.threshold.value = T;
    this.limiter.knee.value = 1;
    this.limiter.ratio.value = R;
    this.limiter.attack.value = 0.001;
    this.limiter.release.value = 0.12;
    const makeupDb = 0.6 * -T * (1 - 1 / R);
    this.post = c.createGain();
    this.post.gain.value = Math.pow(10, (-makeupDb - 0.3) / 20);
    // Safety clipper after the limiter: exactly linear up to 0.85 (-1.4 dBFS), then a tanh knee that never
    // exceeds 0.98, so residual limiter overshoot cannot wrap or hard-clip in the DAC / encoder.
    this.clipIn = c.createGain();
    this.clipIn.gain.value = 0.5; // the shaper curve spans input [-2, 2]
    this.clipper = c.createWaveShaper();
    this.clipper.curve = Mixer.safetyCurve(4097, 2.0, 0.85, 0.98);
    this.clipper.oversample = '2x';
    this.master.connect(this.limiter);
    this.limiter.connect(this.post);
    this.post.connect(this.clipIn);
    this.clipIn.connect(this.clipper);
    this.clipper.connect(opts.destination || c.destination);

    // analyser for meters / tests
    this.analyser = c.createAnalyser();
    this.analyser.fftSize = 2048;
    this.clipper.connect(this.analyser);

    this.world = c.createGain();
    this.lowHealthLP = c.createBiquadFilter();
    this.lowHealthLP.type = 'lowpass';
    this.lowHealthLP.frequency.value = 20000;
    this.lowHealthLP.Q.value = 0.6;
    this.worldGain = c.createGain();
    this.world.connect(this.lowHealthLP);
    this.lowHealthLP.connect(this.worldGain);
    this.worldGain.connect(this.master);

    this.buses = {};
    this.volumes = {};
    this.duckLevels = {};
    for (const b of BUSES) {
      const input = c.createGain();
      const duck = c.createGain();
      const out = c.createGain();
      const send = c.createGain();
      input.connect(duck);
      duck.connect(out);
      out.connect(b === 'voice' || b === 'ui' ? this.master : this.world);
      this.buses[b] = { input, duck, out, send };
      this.volumes[b] = 1;
      this.duckLevels[b] = 1;
    }

    // reverb zones
    this.reverbIn = c.createGain();
    this.reverbHP = c.createBiquadFilter();
    this.reverbHP.type = 'highpass';
    this.reverbHP.frequency.value = 90;
    this.reverbHP.Q.value = 0.5;
    this.reverbOut = c.createGain();
    this.reverbIn.connect(this.reverbHP);
    this.reverbOut.connect(this.world);
    for (const b of BUSES) this.buses[b].send.connect(this.reverbIn);
    this.zones = {};
    this.zoneTarget = {};
    this.activeZone = null;

    // helmet (breathing / heartbeat inside the suit)
    this.helmetIn = c.createGain();
    this.helmetDry = c.createGain();
    this.helmetWet = c.createGain();
    this.helmetWet.gain.value = ENGINE_DEFAULTS.helmetWet;
    this.helmetIn.connect(this.helmetDry);
    this.helmetDry.connect(this.buses.voice.input);
    this.helmetConv = null;
  }

  setZoneBuffer(zone, buffer) {
    const c = this.ctx;
    if (this.zones[zone]) return;
    const conv = c.createConvolver();
    conv.normalize = false;
    conv.buffer = buffer;
    const g = c.createGain();
    g.gain.value = 0;
    conv.connect(g);
    g.connect(this.reverbOut);
    this.zones[zone] = { conv, gain: g, connected: false, offAt: 0 };
    if (this.zoneTarget[zone] > 0) this._connectZone(zone);
  }

  setHelmetBuffer(buffer) {
    if (this.helmetConv) return;
    const conv = this.ctx.createConvolver();
    conv.normalize = false;
    conv.buffer = buffer;
    this.helmetIn.connect(conv);
    conv.connect(this.helmetWet);
    this.helmetWet.connect(this.buses.voice.input);
    this.helmetConv = conv;
  }

  _connectZone(zone) {
    const z = this.zones[zone];
    if (!z || z.connected) return;
    this.reverbHP.connect(z.conv);
    z.connected = true;
  }

  /** Crossfade reverb zones: `zone` to `mix`, all others to 0. */
  setZone(zone, mix = 1, fade = 1.5) {
    const now = this.ctx.currentTime;
    for (const name of Object.keys(ZONES)) {
      const target = name === zone ? clamp(mix, 0, 2) * ZONES[name].level : 0;
      this.zoneTarget[name] = target;
      const z = this.zones[name];
      if (!z) continue;
      if (target > 0) this._connectZone(name);
      z.gain.gain.cancelScheduledValues(now);
      z.gain.gain.setTargetAtTime(target, now, Math.max(0.01, fade / 3));
      z.offAt = target > 0 ? Infinity : now + fade * 2 + 10; // keep the convolver fed until faded + tail
    }
    this.activeZone = zone;
  }

  /** Disconnect convolvers of fully faded zones (CPU). Called from engine.update(). */
  tick() {
    const now = this.ctx.currentTime;
    for (const [name, z] of Object.entries(this.zones)) {
      if (z.connected && this.zoneTarget[name] === 0 && now > z.offAt) {
        try { this.reverbHP.disconnect(z.conv); } catch (e) { /* not connected */ }
        z.connected = false;
      }
    }
  }

  setBusVolume(bus, v, fade = 0.1) {
    const b = this.buses[bus];
    if (!b) return;
    this.volumes[bus] = Math.max(0, v);
    setParam(b.out.gain, this.volumes[bus], this.ctx, fade / 3);
    setParam(b.send.gain, this.volumes[bus] * this.duckLevels[bus], this.ctx, fade / 3);
  }

  /** Duck a bus to `level` (linear) with attack, hold, release (seconds). */
  duck(bus, level, attack = 0.05, hold = 0.5, release = 1.0) {
    const b = this.buses[bus];
    if (!b) return;
    const now = this.ctx.currentTime;
    for (const [param, base] of [[b.duck.gain, 1], [b.send.gain, this.volumes[bus]]]) {
      param.cancelScheduledValues(now);
      param.setValueAtTime(param.value, now);
      param.linearRampToValueAtTime(base * level, now + attack);
      param.setValueAtTime(base * level, now + attack + hold);
      param.linearRampToValueAtTime(base, now + attack + hold + release);
    }
  }

  setMasterVolume(v, fade = 0.1) {
    setParam(this.master.gain, Math.max(0, v), this.ctx, fade / 3);
  }

  /** Low-health muffling of the outside world (sfx/ambience/music). x in [0,1]. */
  setLowHealth(x) {
    const fc = 20000 * Math.pow(900 / 20000, Math.pow(clamp(x, 0, 1), 1.4));
    setParam(this.lowHealthLP.frequency, fc, this.ctx, 0.15);
    setParam(this.worldGain.gain, 1 - 0.35 * clamp(x, 0, 1), this.ctx, 0.2);
  }

  /** RMS / peak of the master output (for meters & automated tests). */
  meter() {
    const a = this.analyser;
    const buf = new Float32Array(a.fftSize);
    a.getFloatTimeDomainData(buf);
    let s = 0;
    let p = 0;
    for (let i = 0; i < buf.length; i++) {
      s += buf[i] * buf[i];
      p = Math.max(p, Math.abs(buf[i]));
    }
    return { rms: Math.sqrt(s / buf.length), peak: p };
  }

  /** WaveShaper curve over input [-span, span]: identity below `lin`, tanh knee to the `ceil` asymptote. */
  static safetyCurve(n, span, lin, ceil) {
    const curve = new Float32Array(n);
    const k = ceil - lin;
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * 2 * span - span;
      const ax = Math.abs(x);
      curve[i] = ax <= lin ? x : Math.sign(x) * (lin + k * Math.tanh((ax - lin) / k));
    }
    return curve;
  }
}
