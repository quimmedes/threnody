// Light manager: a fixed pool of three.js lights (no shader recompiles) assigned every frame to the most
// important light definitions near the camera. Handles flicker patterns, power states, volumetric layers,
// shadow budget, and drives linked emissive fixture materials.
import * as THREE from 'three/webgpu';
import { enableVolumetric } from './Volumetrics.js';
import { makeFanCookie } from './FanCookie.js';

const tmp = new THREE.Vector3();

function hash(n) { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); }
function vnoise(t, seed) { const i = Math.floor(t), f = t - i; const u = f * f * (3 - 2 * f); return hash(i + seed * 17.13) * (1 - u) + hash(i + 1 + seed * 17.13) * u; }

/** True while a 'broken' tube is in one of its stutter bursts (drives the buzz/clack one-shots). */
export function brokenBurst(t, seed) {
  const cycle = t * 0.35 + seed * 3.7; const phase = cycle - Math.floor(cycle);
  return phase >= 0.55 + 0.3 * hash(Math.floor(cycle) + seed);
}

/** Typical brightness of each flicker mode (its long-run level), for captures that must not catch a dropout. */
const STEADY = { broken: 0.7, beacon: 0.3, dying: 0.3, off: 0 };

export function flickerFactor(mode, t, seed) {
  switch (mode) {
    case 'subtle': return 0.93 + 0.07 * vnoise(t * 9, seed) + 0.03 * Math.sin(t * 120 + seed);
    case 'broken': {
      // failing fluorescent tube: long stable stretches, then bursts of stutter and dropouts
      const cycle = t * 0.35 + seed * 3.7; const phase = cycle - Math.floor(cycle); const k = Math.floor(cycle);
      const badness = hash(k + seed);
      if (phase < 0.55 + 0.3 * badness) return 0.85 + 0.15 * vnoise(t * 30, seed);
      const s = vnoise(t * 22, seed + 5), s2 = hash(Math.floor(t * 18) + seed * 9);
      return s2 > 0.55 ? (s > 0.4 ? 1.0 : 0.15) : 0.02;
    }
    case 'beacon': { const a = (t * 1.6 + seed) % 1; const p = Math.pow(Math.max(0, Math.cos(a * Math.PI * 2)), 6); return 0.08 + 0.92 * p; }
    case 'off': return 0;
    case 'dying': return Math.max(0, 0.5 + 0.5 * Math.sin(t * 0.7 + seed)) * (vnoise(t * 14, seed) > 0.3 ? 1 : 0.1);
    default: return 1;
  }
}

export class LightManager {
  constructor(scene, renderer) {
    this.scene = scene;
    this.defs = [];
    this.time = 0;
    this.powerOn = false;
    this.powerT = 0; // seconds since power on (surge animation)
    const q = renderer.userData.quality, n = q.lights; // pool sizes per category (Settings.js: LIGHTING)
    const shadowSize = q.shadowMapSize;
    const nShadow = Math.max(0, q.maxShadowLights - 1); // flashlight takes one
    this.pool = { pointVol: [], point: [], spotVol: [], spot: [], spotShadow: [] };
    const mkPoint = (vol) => { const l = new THREE.PointLight(0xffffff, 0, 8, 2); l.castShadow = false; if (vol) enableVolumetric(l); scene.add(l); return l; };
    const mkSpot = (vol, shadow) => {
      const l = new THREE.SpotLight(0xffffff, 0, 10, 1.0, 0.7, 2); l.castShadow = !!shadow;
      if (shadow) { l.shadow.mapSize.set(shadowSize, shadowSize); l.shadow.bias = -0.0006; l.shadow.normalBias = 0.03; l.shadow.camera.near = 0.1; l.shadow.radius = 3; }
      if (vol) enableVolumetric(l);
      scene.add(l); scene.add(l.target); return l;
    };
    for (let i = 0; i < n.pointVol; i++) this.pool.pointVol.push(mkPoint(true));
    for (let i = 0; i < n.point; i++) this.pool.point.push(mkPoint(false));
    // the foundry hall needs several visible shafts at once: favour volumetric spot slots over plain ones
    for (let i = 0; i < n.spotVol; i++) this.pool.spotVol.push(mkSpot(true, false));
    for (let i = 0; i < n.spot; i++) this.pool.spot.push(mkSpot(false, false));
    for (let i = 0; i < nShadow; i++) this.pool.spotShadow.push(mkSpot(true, true));
    // the last volumetric spot slot can carry a procedural rotor cookie (defs with `cookie`, e.g. the hall's backlit
    // exhaust fan); it stays clear of the contact-shadow slots (the first two), whose shadow matrix never updates
    this.cookieSlot = this.pool.spotVol.length > 2 ? this.pool.spotVol[this.pool.spotVol.length - 1] : null;
    this.cookie = this.cookieSlot ? makeFanCookie(this.cookieSlot) : null;
  }

  /** Screen-space contact shadows on the most important shadow-mapless slots (the assigner fills each category's
   *  slots in score order, so slot 0 always holds that category's strongest light near the camera). */
  enableContactShadows(cs, { spotVol, spot, point, pointVol }) {
    const P = this.pool;
    for (const l of [...P.spotVol.slice(0, spotVol), ...P.spot.slice(0, spot), ...P.point.slice(0, point), ...P.pointVol.slice(0, pointVol)]) cs.attach(l);
    this.contact = cs;
  }

  add(def) {
    const d = { type: 'point', color: 0xffffff, intensity: 10, distance: 8, decay: 2, angle: 1.1, penumbra: 0.7, ...def };
    d.pos = new THREE.Vector3(...d.pos);
    // fixtures and ceiling lights are better as downward spots (cheaper than omni, nicer falloff)
    if (d.type === 'point' && (d.fixture || d.shadow)) { d.type = 'spot'; d.target = d.target || [d.pos.x, d.pos.y - 3, d.pos.z]; d.angle = d.angle === 1.1 ? 1.25 : d.angle; d.penumbra = 0.85; }
    d.target = d.target ? new THREE.Vector3(...d.target) : null;
    d.colorObj = new THREE.Color(d.color);
    d.seed = this.defs.length * 1.37 + 0.5;
    d.factor = 1; d.current = 0; d.linked = [];
    d.baseIntensity = d.intensity;
    this.defs.push(d);
    return d;
  }

  link(def, material) { // emissive material whose intensity follows this light
    if (material && material.userData.intensity) { def.linked.push({ u: material.userData.intensity, base: material.userData.intensity.value }); }
  }

  setPower(on) { this.powerOn = on; this.powerT = 0; }

  defIntensity(d) {
    let base = d.baseIntensity;
    if (d.power) {
      if (this.powerOn) {
        // surge: stutter on, then settle
        const t = this.powerT - (d.powerDelay || 0);
        const target = d.powerIntensity ?? d.baseIntensity;
        if (t < 0) base = d.baseIntensity;
        else if (t < 1.2) base = target * (hash(Math.floor(t * 20) + d.seed) > 0.45 ? 1.3 : 0.05);
        else base = target;
      }
    }
    return base;
  }

  update(dt, camera, visibleZones) {
    this.time += dt; if (this.powerOn) this.powerT += dt;
    const cam = camera.getWorldPosition(tmp).clone();
    for (const d of this.defs) {
      d.factor = flickerFactor(d.flicker, this.time, d.seed);
      if (d.flicker === 'broken') { // failing tube: the starter clacks and the ballast buzzes as each burst begins
        const bad = brokenBurst(this.time, d.seed);
        const near = d.pos.distanceToSquared(cam) < 22 * 22 && this.defIntensity(d) > 0;
        if (bad && !d._burst && this.onFlicker && near) this.onFlicker(d.pos, d);
        // a fixture with a shorted ballast (`sparks`) arcs when the tube re-strikes inside a burst: the jump from a
        // dropout back to full brightness throws a spray of sparks from the fixture end. About half the bursts stay
        // dark-only; the others arc one to three times (every re-strike reads as a machine gun, not a fault)
        if (bad && !d._burst) {
          const k = Math.floor(this.time * 0.35 + d.seed * 3.7);
          d._arcs = 0; d._arcMax = hash(k * 1.7 + d.seed * 2.3) < 0.5 ? 0 : 1 + Math.floor(hash(k + d.seed * 5.1) * 3);
        }
        if (bad && d.sparks && this.onArc && near && d._arcs < d._arcMax && d.factor > 0.9 && (d._prevF ?? 1) < 0.3 && this.time - (d._arcT ?? -9) > 0.14) {
          d._arcT = this.time; this.onArc(d, d._arcs++ === 0);
        }
        d._prevF = d.factor;
        d._burst = bad;
      }
      const inten = this.defIntensity(d) * d.factor;
      d.current = inten;
      for (const l of d.linked) l.u.value = l.base * (inten > 0 ? Math.min(1.5, d.factor) : 0) * (d.baseIntensity > 0 || this.powerOn ? 1 : 0);
    }
    this.assign(cam, visibleZones);
  }

  /**
   * Hand the pool to the lights that matter most around `pos`. `steady` takes every light at its typical level
   * instead of its flicker state of the moment (reflection probes: a tube caught mid-dropout would bake a dark zone).
   */
  assign(pos, visibleZones, steady = false) {
    const cand = { point: [], spot: [] };
    for (const d of this.defs) {
      const inten = steady ? this.defIntensity(d) * (STEADY[d.flicker] ?? 1) : d.current;
      if (inten <= 0.001) continue;
      if (visibleZones && d.zone && !visibleZones.has(d.zone)) continue;
      const dist = d.pos.distanceTo(pos);
      const reach = d.maxDist ?? d.distance + 30; // assignment radius around the camera (and the fade's outer edge)
      if (dist > reach) continue;
      // importance: brightness at camera-ish distance
      d.score = inten / (1 + dist * dist * 0.08) * (d.shadow ? 2 : 1) * (d.volumetric ? 1.3 : 1) * (d.boost || 1);
      d.dist = dist; d.level = inten;
      (d.type === 'spot' ? cand.spot : cand.point).push(d);
    }
    cand.point.sort((a, b) => b.score - a.score);
    cand.spot.sort((a, b) => b.score - a.score);
    const assign = (light, d) => {
      if (!d) { light.intensity = 0; light.visible = true; return; }
      const ud = light.userData; if (ud._volScale) ud._volScale.value = d.volScale ?? 1; if (ud._volNear) ud._volNear.value = d.volNear ?? 0.35;
      light.position.copy(d.pos);
      light.color.copy(d.colorObj);
      light.distance = d.distance; light.decay = d.decay;
      if (light.isSpotLight) { light.angle = d.angle; light.penumbra = d.penumbra; light.target.position.copy(d.target || tmp.set(d.pos.x, d.pos.y - 1, d.pos.z)); light.target.updateMatrixWorld(); }
      // fade with distance from camera so pool swaps are invisible
      const fade = THREE.MathUtils.clamp(((d.maxDist ?? d.distance + 30) - 4 - d.dist) / 8, 0, 1);
      light.intensity = d.level * fade;
    };
    // shadowed spots first (only defs flagged shadow), then volumetric, then plain
    const used = new Set();
    const take = (list, pred) => { for (const d of list) if (!used.has(d) && pred(d)) { used.add(d); return d; } return null; };
    for (const l of this.pool.spotShadow) assign(l, take(cand.spot, (d) => d.shadow && !d.cookie));
    // cookie defs only ever use the cookie slot; when none is near, it serves as one more plain volumetric slot
    const ck = this.cookieSlot;
    const ckDef = ck ? take(cand.spot, (d) => d.cookie && d.volumetric) : null;
    for (const l of this.pool.spotVol) if (l !== ck) assign(l, take(cand.spot, (d) => d.volumetric && !d.cookie));
    if (ck) { const d = ckDef || take(cand.spot, (x) => x.volumetric && !x.cookie); assign(ck, d); this.cookie.set(d); }
    for (const l of this.pool.spot) assign(l, take(cand.spot, (d) => !d.cookie));
    for (const l of this.pool.pointVol) assign(l, take(cand.point, (d) => d.volumetric));
    for (const l of this.pool.point) assign(l, take(cand.point, () => true));
  }
}
