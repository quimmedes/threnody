// Material library: rebuilds every glTF material (by name, see docs/DESIGN.md §3) as a layered
// TSL node material: tiling PBR texture set + vertex Mask (R=AO, G=edge, B=cavity, A=variation)
// + edge wear, cavity grime, world-space wetness (streaks/puddles/drips), emissive control.
// Falls back to procedural noise when a texture set is not (yet) available.
import * as THREE from 'three/webgpu';
import { loadTexture } from '../core/Assets.js';
import { transparentMRT } from './PostFX.js';
import {
  Fn, uv, texture, vec2, vec3, vec4, float, attribute, positionWorld, normalWorld, mix, smoothstep, clamp,
  normalMap, uniform, time, mx_noise_float, mx_fractal_noise_float, max, min, abs, pow, step, fract, sin, dot, dFdx, dFdy, log2,
  positionGeometry, normalGeometry, bumpMap, normalView, select, hash, length, If, positionView,
} from 'three/tsl';

// ---- global environment uniforms (driven by the game) -----------------------------------
export const env = {
  wetness: uniform(0.35),     // global wetness 0..1 (zones can override via material.userData)
  dripSpeed: uniform(0.35),
  dust: uniform(0.25),
  time: time,
};

const TEX_ROOT = import.meta.env.BASE_URL + 'assets/textures/';
const texCache = new Map();

function loadTex(path, srgb, q) {
  const key = path + (srgb ? '|s' : '');
  if (texCache.has(key)) return texCache.get(key);
  const t = loadTexture(TEX_ROOT + path, q.texMax).texture;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = q.aniso;
  texCache.set(key, t);
  return t;
}

// ---- recipes --------------------------------------------------------------------------------
// tint: base color multiplier (linear); rough: [min,max] roughness remap; metal: metalness;
// wear: edge chipping amount; grime: cavity dirt amount (grimeCol: its colour, grimeRough: how far it roughens);
// wet: wetness response (porosity); cavityOcc: deep baked AO goes near-black and matte (creature sockets, pits)
const C = (r, g, b) => new THREE.Color(r, g, b);
// Vitae spine under 31 % health: a deep red, so it survives ACES + the grade as red, not pale orange (r72)
export const SPINE_LOW = new THREE.Color(1.0, 0.06, 0.03);
export const RECIPES = {
  PaintedSteel:       { kind: 'painted', set: 'paint', under: 'steel', tint: C(0.20, 0.215, 0.19), wear: 0.75, grime: 0.8, wet: 0.7 },
  PaintedSteelHazard: { kind: 'painted', set: 'paint', under: 'steel', tint: C(0.52, 0.38, 0.05), hazard: true, wear: 0.9, grime: 0.9, wet: 0.7 },
  PaintedSteelRed:    { kind: 'painted', set: 'paint', under: 'steel', tint: C(0.26, 0.05, 0.035), wear: 0.8, grime: 0.8, wet: 0.7 },
  BareSteel:          { kind: 'metal', set: 'steel', tint: C(0.56, 0.56, 0.54), tex: 0.92, rough: [0.28, 0.55], grime: 0.6, wet: 0.5 },
  DarkSteel:          { kind: 'metal', set: 'steel_dark', tint: C(0.16, 0.16, 0.155), tex: 1.0, rough: [0.45, 0.75], grime: 0.8, wet: 0.6 },
  RustySteel:         { kind: 'metal', set: 'rust', tint: C(0.30, 0.13, 0.06), tex: 1.0, rough: [0.7, 0.95], grime: 0.6, wet: 0.9 },
  Chrome:             { kind: 'metal', set: 'steel', tint: C(0.8, 0.8, 0.78), tex: 1.3, roughBias: -0.18, rough: [0.08, 0.2], grime: 0.4, wet: 0.2 },
  Grate:              { kind: 'metal', set: 'grate', tint: C(0.17, 0.17, 0.16), tex: 0.4, roughBias: 0.15, rough: [0.58, 0.9], alphaTest: 0.5, grime: 0.95, wet: 0.35, doubleSided: true },
  DiamondPlate:       { kind: 'metal', set: 'diamond_plate', tint: C(0.42, 0.42, 0.40), tex: 0.9, roughBias: 0.06, metal: 0.6, rough: [0.3, 0.6], grime: 0.8, wet: 0.7 }, // trodden deck: a film of dirt over the steel (full metal read as camo blotches: bare lugs vs rust)
  Rubber:             { kind: 'dielectric', set: 'rubber', tint: C(0.028, 0.028, 0.027), rough: [0.55, 0.85], grime: 0.4, wet: 0.5 },
  Plastic:            { kind: 'dielectric', set: 'plastic', tint: C(0.045, 0.048, 0.045), rough: [0.35, 0.6], grime: 0.6, wet: 0.5 },
  Glass:              { kind: 'glass' },
  GlassFrosted:       { kind: 'emissive', color: C(1.0, 0.88, 0.72), intensity: 4.5, frosted: true }, // lamp globes: lit diffuser, dimmer than the core
  WindowBacklight:    { kind: 'emissive', color: C(1.0, 0.72, 0.42), intensity: 0.42 }, // control-room slots high on the hall walls: dim warm rooms with readable silhouettes (2.6, even 1.1, tonemapped to white under the hall's eye adaptation)
  EmissiveWhite:      { kind: 'emissive', color: C(1.0, 0.97, 0.92), intensity: 28 },
  EmissiveCyan:       { kind: 'emissive', color: C(0.21, 0.91, 1.0), intensity: 14 },
  EmissiveRed:        { kind: 'emissive', color: C(1.0, 0.07, 0.04), intensity: 18 },
  EmissiveAmber:      { kind: 'emissive', color: C(1.0, 0.55, 0.15), intensity: 16 },
  ScreenDisplay:      { kind: 'screen', color: C(0.35, 0.85, 0.75), intensity: 2.2 },
  ArmorPlate:         { kind: 'painted', set: 'paint', under: 'steel', tint: C(0.13, 0.14, 0.125), wear: 0.85, grime: 0.85, wet: 0.6, char: true },
  ArmorAccent:        { kind: 'painted', set: 'paint', under: 'steel', tint: C(0.42, 0.13, 0.03), wear: 0.95, grime: 0.9, wet: 0.6, char: true },
  ArmorMetal:         { kind: 'metal', set: 'steel_dark', tint: C(0.3, 0.3, 0.29), tex: 0.9, rough: [0.3, 0.6], grime: 0.7, wet: 0.5, char: true },
  SuitFabric:         { kind: 'dielectric', set: 'fabric', tint: C(0.03, 0.032, 0.03), rough: [0.6, 0.9], grime: 0.7, wet: 0.6, char: true },
  Visor:              { kind: 'visor', color: C(1.0, 0.86, 0.62), intensity: 3.5 },
  // Vitae cells stay near display range: brighter, ACES crosstalk bleaches them white (r62: grey-white dots); the
  // glow is sold by the wash they throw on the pack (MaterialLibrary.spineWash) and the grade's cyan retention
  SpineLight:         { kind: 'emissive', color: C(0.06, 0.82, 1.0), intensity: 1.3, spine: true },
  GunMetal:           { kind: 'metal', set: 'steel_dark', tint: C(0.22, 0.22, 0.21), tex: 0.8, roughBias: -0.08, rough: [0.25, 0.5], grime: 0.6, wet: 0.4, char: true },
  GunPaint:           { kind: 'painted', set: 'paint', under: 'steel', tint: C(0.12, 0.11, 0.09), wear: 0.9, grime: 0.7, wet: 0.4, char: true },
  GunGrip:            { kind: 'dielectric', set: 'rubber', tint: C(0.03, 0.03, 0.03), rough: [0.6, 0.85], grime: 0.4, wet: 0.3, char: true },
  GunGlow:            { kind: 'emissive', color: C(1.0, 0.45, 0.08), intensity: 9 },
  Molten:             { kind: 'emissive', color: C(1.0, 0.33, 0.06), intensity: 7, molten: true }, // slag channels: crust drifting on glow
  SkinDead:           { kind: 'skin', set: 'skin', tint: C(0.25, 0.235, 0.215), tex: C(0.9, 0.8, 0.62), texContrast: 1.7, bloodRuns: 0.8, roughBias: 0.1, rough: [0.4, 0.7], grime: 0.8, wet: 0.3, char: true, cavityOcc: true }, // the skin set is neutral grey (linear 0.25): sallow mid-grey pallor that reads against charcoal steel; bruising/marbling darken it locally
  Flesh:              { kind: 'flesh', set: 'flesh', tint: C(0.32, 0.05, 0.04), tex: 1.0, rough: [0.12, 0.35], wet: 1.0, char: true, cavityOcc: true },
  Bone:               { kind: 'dielectric', set: 'bone', tint: C(0.56, 0.5, 0.39), tex: C(0.5, 0.44, 0.33), rough: [0.42, 0.66], grime: 0.9, grimeRough: 0.7, grimeCol: C(0.05, 0.022, 0.014), wet: 0.6, char: true, cavityOcc: true }, // dry ivory; stains are old blood (brown, matte: grime kills the camera-light highlight)
  EyeDead:            { kind: 'dielectric', tint: C(0.2, 0.215, 0.205), rough: [0.5, 0.66], grime: 0.5, wet: 0.3, char: true, cavityOcc: true }, // clouded dead eye: dull grey-green, tacky, never a glossy ball (wet 1 put a coaxial glint on it)
  Teeth:              { kind: 'dielectric', set: 'bone', tint: C(0.7, 0.66, 0.55), tex: C(0.55, 0.49, 0.38), roughBias: -0.12, rough: [0.2, 0.35], grime: 0.5, wet: 0.9, char: true, cavityOcc: true },
  Gore:               { kind: 'flesh', set: 'flesh', tint: C(0.18, 0.015, 0.012), tex: 0.6, roughBias: -0.06, rough: [0.08, 0.25], wet: 1.0, char: true, cavityOcc: true },
  ClothTorn:          { kind: 'dielectric', set: 'fabric', uvMul: 4.0, soak: 0.75, tint: C(0.09, 0.1, 0.095), rough: [0.75, 0.95], grime: 0.9, wet: 0.7, char: true }, // fabric is the suit's 1 cm ribbing: 4x finer reads as a plain weave (at 1x the rags read as fishnet)
};

// ---- helpers -------------------------------------------------------------------------------
const maskAttr = () => attribute('color', 'vec4');

function hazardStripes(p) {
  // world-space diagonal stripes
  const s = fract(p.x.add(p.y).add(p.z).mul(2.2));
  return smoothstep(0.47, 0.5, s).mul(smoothstep(1.0, 0.97, s)).max(smoothstep(0.03, 0.0, s));
}

export class MaterialLibrary {
  /** @param quality graphics quality (Settings.js): `texMax` and `aniso` size the texture sets */
  constructor(quality) {
    this.q = quality;
    this.manifest = { sets: {} };
    this.cache = new Map();
    this.spineHealth = uniform(1.0); // 0..1, drives the Vitae spine cells
    this.spineCells = uniform(10);
    this.spinePulse = uniform(0.0);
    this.spineWashGain = uniform(1.5); // cyan bounce the lit cells throw on the hero's own pack, plates and hoses
  }

  /** Vitae spine colour as seen in the cells and their wash: cyan, red-orange under 31 % health, flicker + pulse. */
  spineColorNode(base) {
    const low = this.spineHealth.lessThan(0.31);
    const flick = float(1).add(sin(time.mul(23.0)).mul(0.04));
    const pulse = float(1).add(this.spinePulse.mul(sin(time.mul(9.0)).mul(0.5).add(0.5)));
    // deep red carries ~a fifth of cyan's luminance: give it more energy (more would bleach it orange through ACES)
    return select(low, vec3(SPINE_LOW).mul(1.6), vec3(base)).mul(flick).mul(pulse);
  }

  /** Light the lit Vitae cells throw on the hero's own skinned surfaces (bind-pose space: cells at x=0,
   *  y 1.088..1.507 every 46.5 mm, facing -z at z -0.206 (cells 0-1) / -0.252). A cheap analytic area light in the
   *  suit materials instead of a real light (every pooled light costs every lit pixel on screen). */
  spineWash(albedo) {
    const P = positionGeometry;
    const yC = clamp(P.y, 1.075, 1.52);
    const S = vec3(0.0, yC, mix(float(-0.212), float(-0.258), smoothstep(1.14, 1.17, yC)));
    const d = P.sub(S);
    const dist = length(d).max(0.004);
    const L = d.negate().div(dist);
    // wrapped: the domed lenses also spill sideways onto the vertebra housings and wings beside them (r71: with a plain
    // lambert only the hidden inner flanks of the cylinders caught any light)
    const lamb = clamp(dot(normalGeometry, L).add(0.45).div(1.45), 0.0, 1.0);
    const emit = clamp(d.z.negate().div(dist).mul(0.75).add(0.45), 0.0, 1.0); // cells shine backwards (-z)
    const r = dist.div(0.035);
    const fall = float(1).div(r.mul(r).add(1.0)).mul(smoothstep(0.26, 0.07, dist));
    // lit up to cell k = health*10 - 0.5
    const litY = this.spineHealth.mul(10.0).sub(0.5).mul(0.0465).add(1.088);
    const lit = smoothstep(litY.add(0.035), litY.sub(0.005), yC);
    const col = this.spineColorNode(RECIPES.SpineLight.color);
    return col.mul(albedo.max(0.06)).mul(fall.mul(lamb).mul(emit).mul(lit).mul(this.spineWashGain).mul(3.0));
  }

  async init() {
    try {
      const r = await fetch(TEX_ROOT + 'manifest.json', { cache: 'no-cache' });
      if (r.ok) this.manifest = await r.json();
    } catch (e) { /* no textures yet: procedural fallbacks */ }
    return this;
  }

  hasSet(name) { return !!(this.manifest.sets && this.manifest.sets[name]); }

  setNodes(setName, uvN, height = false) {
    // returns { albedo:vec3|null, normalTex:node|null, orm:vec3|null, alpha:float|null, scale }; the height map is
    // fetched only on request (it feeds the puddles of environment materials and nothing else)
    const s = this.manifest.sets && this.manifest.sets[setName];
    if (!s) return null;
    const scale = 1 / (s.size_m || 1);
    const tuv = uvN.mul(scale);
    const out = { scale };
    if (s.albedo) { const t = loadTex(s.albedo, true, this.q); out.albedoTex = texture(t, tuv); out.albedo = out.albedoTex.rgb; out.alpha = out.albedoTex.a; }
    if (s.normal) out.normalTex = texture(loadTex(s.normal, false, this.q), tuv);
    if (s.orm) out.orm = texture(loadTex(s.orm, false, this.q), tuv).rgb;
    if (s.height && height) out.height = texture(loadTex(s.height, false, this.q), tuv).r;
    return out;
  }

  /** Object-space triplanar albedo + ORM of a set (bind pose, so it sticks to a skinned body): no UV-island seams. */
  triplanarNodes(setName, P, N) {
    const s = this.manifest.sets && this.manifest.sets[setName];
    if (!s) return null;
    const k = 1 / (s.size_m || 1);
    const w0 = abs(N).pow(4.0);
    const w = w0.div(w0.x.add(w0.y).add(w0.z).max(1e-4));
    const tri = (t) => texture(t, P.zy.mul(k)).mul(w.x).add(texture(t, P.xz.mul(k)).mul(w.y)).add(texture(t, P.xy.mul(k)).mul(w.z));
    return { albedo: s.albedo ? tri(loadTex(s.albedo, true, this.q)).rgb : null, orm: s.orm ? tri(loadTex(s.orm, false, this.q)).rgb : null };
  }

  maskNodes() {
    const wm = this.manifest.sets && this.manifest.sets['wear_masks'];
    if (!wm) return null;
    return { tex: loadTex(wm.albedo || wm.mask, false, this.q), size: wm.size_m || 2 };
  }

  get(name, opts = {}) {
    const key = name + (opts.skinned ? '|sk' : '') + (opts.instanced ? '|in' : '') + (opts.hero && opts.skinned ? '|hero' : '');
    if (this.cache.has(key)) return this.cache.get(key);
    const base = name.replace(/^M_/, '').replace(/\.\d+$/, '');
    const recipe = RECIPES[base];
    const m = recipe ? this.build(base, recipe, opts) : this.build('PaintedSteel', RECIPES.PaintedSteel, opts);
    m.name = name;
    this.cache.set(key, m);
    return m;
  }

  build(name, r, opts) {
    if (r.kind === 'emissive') return this.buildEmissive(r);
    if (r.kind === 'glass') return this.buildGlass(r);
    if (r.kind === 'visor') return this.buildVisor(r);
    if (r.kind === 'screen') return this.buildScreen(r);

    const isFlesh = r.kind === 'flesh' || r.kind === 'skin';
    const mat = isFlesh ? new THREE.MeshSSSNodeMaterial() : new THREE.MeshStandardNodeMaterial();
    const uvN = uv();
    const mask = maskAttr();
    const ao = mask.r, edge = mask.g, cavity = mask.b, variation = mask.a;
    // stable, non-swimming procedural coordinate: object space for skinned/char, world space for env
    const P = (r.char || opts.skinned) ? positionGeometry : positionWorld;
    const tint = uniform(r.tint || C(0.5, 0.5, 0.5));
    const S = this.setNodes(r.set, r.uvMul ? uvN.mul(r.uvMul) : uvN, !r.char && !opts.skinned);
    const U = r.under ? this.setNodes(r.under, uvN) : null;
    const WM = this.maskNodes();

    // --- base layer
    const varTint = mix(float(0.82), float(1.12), variation);
    let albedo, rough, metal, nrmTex = null, alpha = null, texAO = null, texH = null;
    const rr = r.rough || [0.4, 0.7];
    const noiseA = mx_fractal_noise_float(P.mul(1.7), 4, 2.0, 0.5).mul(0.5).add(0.5);
    const noiseB = mx_fractal_noise_float(P.mul(9.0), 3, 2.0, 0.5).mul(0.5).add(0.5);
    // skin: the set's blotches (lividity, sores) were cut into hard-edged patches at every UV-island border (an oval
    // on the husk's throat read as a second mouth): sample albedo/ORM triplanar in bind-pose object space instead
    if (S && r.kind === 'skin' && opts.skinned) {
      const T3 = this.triplanarNodes(r.set, positionGeometry, normalGeometry);
      // the set's lividity / sores are low contrast (sRGB std ~0.05 around linear 0.245): stretch them about the mean
      if (T3 && T3.albedo) S.albedo = r.texContrast ? mix(vec3(0.245), T3.albedo, float(r.texContrast)).max(0.0) : T3.albedo;
      if (T3 && T3.orm) S.orm = T3.orm;
    }
    if (S) {
      const coloured = r.tex !== undefined;
      albedo = coloured
        ? S.albedo.mul(r.tex.isColor ? vec3(uniform(r.tex)) : float(r.tex)).mul(varTint)
        : S.albedo.mul(tint).mul(varTint).mul(r.kind === 'painted' ? 2.2 : 1.6);
      // orm.g is authored physical roughness: keep its scratch/scuff contrast, recipes only bias it
      rough = S.orm ? S.orm.g.add(r.roughBias ?? 0) : mix(float(rr[0]), float(rr[1]), noiseB);
      metal = S.orm ? S.orm.b.mul(r.metal ?? 1.0) : float(r.metal ?? (r.kind === 'metal' ? 1 : 0));
      texAO = S.orm ? S.orm.r : null; texH = S.height || null;
      nrmTex = S.normalTex || null;
      if (r.alphaTest) alpha = S.alpha;
    } else {
      // procedural fallback
      albedo = vec3(tint).mul(varTint).mul(mix(float(0.75), float(1.2), noiseA)).mul(mix(float(0.9), float(1.05), noiseB));
      rough = mix(float(rr[0]), float(rr[1]), noiseB.mul(0.7).add(noiseA.mul(0.3)));
      metal = float(r.metal ?? (r.kind === 'metal' ? 1.0 : 0.0));
    }
    if (r.kind === 'painted') { metal = float(0.0); rough = S && S.orm ? mix(float(0.42), float(0.72), S.orm.g) : mix(float(0.45), float(0.7), noiseB); }

    // hazard stripes
    if (r.hazard) {
      const st = hazardStripes(P);
      albedo = mix(albedo, vec3(0.012, 0.012, 0.011), st);
    }

    // --- edge wear (paint chipped to bare steel)
    if (r.kind === 'painted') {
      const chipN = WM ? texture(WM.tex, uvN.mul(1 / WM.size)).r : mx_noise_float(P.mul(14.0)).mul(0.5).add(0.5);
      const scratch = WM ? texture(WM.tex, uvN.mul(1 / WM.size)).a : float(0);
      const wearMask = smoothstep(0.35, 0.75, edge.mul(r.wear * 1.4).add(chipN.mul(0.55)).sub(0.32)).max(scratch.mul(0.8).mul(edge.add(0.3)));
      const steelAlb = U && U.albedo ? U.albedo.mul(0.62) : vec3(0.5, 0.5, 0.48).mul(noiseB.mul(0.3).add(0.75));
      const steelRough = U && U.orm ? mix(float(0.25), float(0.5), U.orm.g) : float(0.35);
      albedo = mix(albedo, steelAlb, wearMask);
      rough = mix(rough, steelRough, wearMask);
      metal = mix(metal, float(1.0), wearMask);
      // paint edge darkening ring around chips (primer)
      const primer = smoothstep(0.0, 0.3, wearMask).mul(smoothstep(0.6, 0.3, wearMask));
      albedo = mix(albedo, albedo.mul(vec3(0.55, 0.42, 0.33)), primer.mul(0.6));
    }

    // --- cavity grime + AO darkening + large-scale staining
    const grimeN = WM ? smoothstep(0.35, 0.95, texture(WM.tex, uvN.mul(0.25)).g).mul(0.3) : noiseA.sub(0.55).mul(0.5);
    const occl = texAO ? ao.mul(texAO) : ao;
    const grime = clamp(cavity.mul(1.3).add(float(1).sub(occl).mul(0.6)).mul(r.grime ?? 0.6).add(grimeN), 0, 1);
    const grimeCol = r.grimeCol ? vec3(r.grimeCol.r, r.grimeCol.g, r.grimeCol.b) : vec3(0.035, 0.032, 0.026);
    albedo = mix(albedo, albedo.mul(grimeCol.mul(9.0)).min(grimeCol.mul(3.0)), grime.mul(0.85));
    rough = mix(rough, float(0.9), grime.mul(r.grimeRough ?? 0.35));
    // dead skin: bruising where the mask's variation is low (purple-red, then green-yellow at the rims) and a
    // low-frequency necrotic marbling, so discolouration reads as colour, not just darker patches
    if (r.kind === 'skin') {
      const bruise = smoothstep(0.42, 0.12, variation);
      const rim = bruise.mul(float(1).sub(bruise)).mul(4.0);
      albedo = mix(albedo, albedo.mul(vec3(0.78, 0.5, 0.72)), bruise.mul(0.75));
      albedo = mix(albedo, albedo.mul(vec3(0.95, 1.02, 0.62)), rim.mul(0.45));
      const marb = smoothstep(0.55, 0.8, mx_fractal_noise_float(P.mul(3.2), 3, 2.0, 0.5).mul(0.5).add(0.5));
      albedo = mix(albedo, albedo.mul(vec3(0.72, 0.8, 0.62)), marb.mul(0.5));
      // dried blood: thin runs that streamed down the body (stretched along bind-pose y) in a few patches
      if (r.bloodRuns) {
        const runN = mx_fractal_noise_float(vec3(P.x.mul(22.0), P.y.mul(1.6), P.z.mul(22.0)), 3, 2.0, 0.5).mul(0.5).add(0.5);
        const patchN = mx_fractal_noise_float(P.mul(2.2).add(vec3(7.1, 3.3, 1.7)), 3, 2.0, 0.5).mul(0.5).add(0.5);
        const runs = smoothstep(0.56, 0.7, runN).mul(smoothstep(0.5, 0.66, patchN)).mul(r.bloodRuns);
        albedo = mix(albedo, vec3(0.045, 0.009, 0.006), runs.mul(0.85));
        rough = mix(rough, float(0.42), runs);
      }
    }
    // rags soaked with old blood and filth in patches (tacky, not glossy)
    if (r.soak) {
      const soakN = mx_fractal_noise_float(P.mul(3.0).add(vec3(2.3, 5.9, 0.4)), 3, 2.0, 0.5).mul(0.5).add(0.5);
      const soak = smoothstep(0.45, 0.68, soakN).mul(r.soak);
      albedo = mix(albedo, vec3(0.035, 0.006, 0.004), soak.mul(0.8));
      rough = mix(rough, float(0.4), soak.mul(0.7));
    }

    // --- run-off streaks on vertical surfaces (rust/grime) – env only
    if (!r.char && !opts.skinned) {
      const vert = float(1).sub(abs(normalWorld.y)).pow(2.0);
      const streak = mx_noise_float(vec3(P.x.mul(6.0).add(P.z.mul(6.0)), P.y.mul(0.35), 0.0)).mul(0.5).add(0.5);
      const runoff = smoothstep(0.55, 0.85, streak).mul(vert).mul(0.6);
      albedo = mix(albedo, albedo.mul(vec3(0.55, 0.42, 0.3)), runoff.mul(r.kind === 'metal' ? 0.6 : 0.8));
    }

    // --- wetness (porosity-weighted): darker albedo, lower roughness, puddles on floors, drips on walls
    const wetResp = float(r.wet ?? 0.5);
    let wet = env.wetness.mul(wetResp).toVar();
    if (!r.char && !opts.skinned) {
      const up = smoothstep(0.75, 0.95, normalWorld.y);
      const puddleN = mx_fractal_noise_float(vec3(P.x.mul(0.45), P.z.mul(0.45), 3.1), 3, 2.0, 0.5).mul(0.5).add(0.5);
      // standing water only on solid floors (grating drains)
      const low = texH ? float(1).sub(smoothstep(0.35, 0.6, texH)) : float(1);
      const puddle = r.alphaTest ? float(0) : smoothstep(0.5, 0.66, puddleN.add(cavity.mul(0.25))).mul(low).mul(up).mul(env.wetness);
      const vert = float(1).sub(abs(normalWorld.y));
      // animated drip trails: columns of streaks sliding down
      const col = P.x.add(P.z).mul(9.0);
      const colId = col.floor();
      const h = hash(colId);
      const dripY = fract(P.y.mul(0.35).add(time.mul(env.dripSpeed).mul(h.mul(0.6).add(0.4))).add(h.mul(7.0)));
      const dripLane = smoothstep(0.42, 0.5, fract(col)).mul(smoothstep(0.58, 0.5, fract(col)));
      const drip = dripLane.mul(smoothstep(0.0, 0.6, dripY)).mul(step(0.72, h)).mul(vert).mul(env.wetness);
      wet = clamp(wet.add(puddle).add(drip.mul(0.8)), 0, 1).toVar();
      mat.userData.puddle = puddle;
    }
    const wetDark = mix(float(1), float(r.kind === 'metal' ? 0.85 : 0.55), wet);
    albedo = albedo.mul(wetDark);
    rough = mix(rough, float(r.kind === 'flesh' ? 0.08 : 0.06), wet.mul(0.85));
    // deep openings on creatures (eye sockets, nose, mouth): the baked mask AO is the only thing that knows they
    // are holes -- the camera-side flashlight reaches into them unshadowed (its shadow map can't resolve a 2 cm
    // socket), and aoNode only touches indirect light. Where the bake is deep (R below ~0.35) darken the albedo
    // toward black and spread the specular lobe out (roughness -> 1), so sockets read as holes, not lit cups.
    if (r.cavityOcc) {
      const deep = smoothstep(0.38, 0.06, occl);
      albedo = albedo.mul(mix(float(1), float(0.12), deep));
      rough = mix(rough, float(1.0), deep);
    }

    // specular anti-aliasing: once a texture's micro relief is finer than ~2 texels per pixel it can't be resolved
    // (diamond-plate lugs a few metres away sparkle into salt-and-pepper noise). Fade the normal map out with it and
    // fold the lost normal variance into roughness (Toksvig-style), so distant plate reads as evenly sheened steel.
    let detail = null;
    if (nrmTex && !r.char && !opts.skinned) {
      const tuvD = uvN.mul(S.scale).mul(Math.min(r.texPx || 2048, this.q.texMax));
      const ddx = dFdx(tuvD), ddy = dFdy(tuvD);
      const lodD = log2(max(dot(ddx, ddx), dot(ddy, ddy)).max(1e-8)).mul(0.5);
      detail = smoothstep(0.6, 2.8, lodD);
      rough = mix(rough, max(rough, float(0.55)), detail.mul(0.8));
    }

    // cut-out grating: once the bars are finer than ~2 texels per pixel they can't be resolved and the alpha test
    // turns into moire/shimmer. Fade the cut-out into an opaque, coverage-darkened average (the holes read as the
    // dark void below), and flatten the normal map with it.
    let farCut = null;
    if (alpha) {
      const tuv = uvN.mul(S.scale).mul(Math.min(r.texPx || 2048, this.q.texMax));
      const fx = dFdx(tuv), fy = dFdy(tuv);
      const lod = log2(max(dot(fx, fx), dot(fy, fy)).max(1e-8)).mul(0.5);
      farCut = smoothstep(1.0, 2.4, lod);
      albedo = mix(albedo, albedo.mul(clamp(alpha.mul(1.3), 0, 1)), farCut);
      alpha = mix(alpha, float(1), farCut);
    }
    mat.colorNode = albedo;
    if (opts.hero && opts.skinned && !isFlesh) mat.emissiveNode = this.spineWash(albedo);
    mat.roughnessNode = clamp(rough, 0.04, 1.0);
    mat.metalnessNode = clamp(metal, 0.0, 1.0);
    // occlusion only affects indirect light
    mat.aoNode = mix(float(1), texAO ? ao.mul(texAO) : ao, 0.9);
    if (nrmTex) {
      mat.normalNode = normalMap(nrmTex, vec2(mix(float(1.0), float(0.35), wet).mul(farCut ? mix(float(1), float(0.25), farCut) : float(1)).mul(detail ? mix(float(1), float(0.3), detail) : float(1))));
    } else {
      // micro-surface from procedural bump
      const bump = mx_fractal_noise_float(P.mul(r.char ? 40.0 : 22.0), 3, 2.0, 0.5).mul(0.5).add(noiseB.mul(0.5));
      mat.normalNode = bumpMap(bump, mix(float(r.kind === 'flesh' ? 0.08 : 0.025), float(0.006), wet));
    }
    if (alpha) { mat.opacityNode = alpha; mat.alphaTest = r.alphaTest; mat.transparent = false; }
    if (r.doubleSided) mat.side = THREE.DoubleSide;

    if (isFlesh) {
      // translucency (light bleeding through thin tissue)
      mat.thicknessColorNode = r.kind === 'flesh' ? vec3(0.6, 0.06, 0.03) : vec3(0.35, 0.08, 0.06);
      mat.thicknessDistortionNode = float(0.2);
      mat.thicknessAmbientNode = float(0.0);
      mat.thicknessAttenuationNode = float(0.8);
      mat.thicknessPowerNode = float(3.0);
      mat.thicknessScaleNode = float(r.kind === 'flesh' ? 0.2 : 0.1);
    }
    mat.userData.recipe = name;
    return mat;
  }

  buildEmissive(r) {
    const mat = new THREE.MeshStandardNodeMaterial();
    const col = uniform(r.color);
    const intensity = uniform(r.intensity);
    mat.userData.intensity = intensity; mat.userData.color = col;
    mat.colorNode = vec3(0.02);
    mat.roughnessNode = float(0.3);
    mat.metalnessNode = float(0.0);
    if (r.spine) {
      // cells along geometry: use vertex mask A as per-cell index (0..1) if available; health threshold
      const cell = attribute('color', 'vec4').a;
      const lit = step(cell, this.spineHealth.sub(0.001));
      mat.emissiveNode = this.spineColorNode(col).mul(intensity).mul(lit.mul(0.97).add(0.03));
    } else if (r.molten) {
      // slowly drifting dark crust plates over the glowing melt; cracks glow hotter (whiter)
      const P = positionWorld;
      const flow = vec3(P.x.mul(0.9), P.z.mul(0.9).sub(time.mul(0.06)), time.mul(0.03));
      const n = mx_fractal_noise_float(flow, 4, 2.0, 0.55).mul(0.5).add(0.5);
      const crust = smoothstep(0.48, 0.62, n);
      const crack = float(1).sub(smoothstep(0.0, 0.035, abs(n.sub(0.5)))).mul(float(1).sub(crust)); // hot seams at plate edges
      const heat = float(1).sub(crust.mul(0.93)).add(crack.mul(0.8));
      mat.colorNode = mix(vec3(0.05, 0.02, 0.012), vec3(0.025, 0.022, 0.02), crust);
      mat.roughnessNode = mix(float(0.25), float(0.85), crust);
      mat.emissiveNode = mix(vec3(col), vec3(1.0, 0.75, 0.4), crack.mul(0.6)).mul(intensity).mul(heat);
    } else if (r.frosted) {
      // frosted diffuser around a hot core: pale, rough, glows most where it faces the viewer (longest path through
      // the lit scattering layer seen head-on is the core's), rim falls off; intensity follows the linked lamp
      const ndv = clamp(dot(normalView, positionView.negate().normalize()), 0.0, 1.0);
      mat.colorNode = vec3(0.46, 0.45, 0.42);
      mat.roughnessNode = float(0.62);
      mat.emissiveNode = vec3(col).mul(intensity).mul(ndv.mul(ndv).mul(0.6).add(0.4));
    } else {
      mat.emissiveNode = vec3(col).mul(intensity);
    }
    return mat;
  }

  buildGlass() {
    const mat = new THREE.MeshPhysicalNodeMaterial({ transparent: true, depthWrite: false });
    mat.mrtNode = transparentMRT;
    const P = positionWorld;
    const dirt = mx_fractal_noise_float(P.mul(3.0), 4, 2.0, 0.5).mul(0.5).add(0.5);
    mat.colorNode = vec3(0.04, 0.05, 0.05);
    mat.roughnessNode = mix(float(0.02), float(0.5), smoothstep(0.45, 0.8, dirt));
    mat.metalnessNode = float(0);
    mat.opacityNode = mix(float(0.12), float(0.55), smoothstep(0.4, 0.85, dirt));
    mat.side = THREE.DoubleSide;
    return mat;
  }

  buildVisor(r) {
    const mat = new THREE.MeshPhysicalNodeMaterial();
    const glow = uniform(r.color); const inten = uniform(r.intensity);
    mat.userData.intensity = inten;
    mat.colorNode = vec3(0.01, 0.011, 0.012);
    mat.metalnessNode = float(0.1);
    mat.roughnessNode = float(0.06);
    mat.clearcoatNode = float(1.0);
    mat.clearcoatRoughnessNode = float(0.03);
    const scan = sin(positionGeometry.x.mul(260.0)).mul(0.5).add(0.5).mul(0.25).add(0.75);
    mat.emissiveNode = vec3(glow).mul(inten).mul(scan).mul(0.25);
    return mat;
  }

  buildScreen(r) {
    const mat = new THREE.MeshStandardNodeMaterial();
    const col = uniform(r.color); const inten = uniform(r.intensity);
    mat.userData.intensity = inten;
    const u = uv();
    const lines = sin(u.y.mul(900.0)).mul(0.5).add(0.5).mul(0.35).add(0.65);
    const roll = smoothstep(0.0, 0.05, fract(u.y.mul(0.5).sub(time.mul(0.12)))).mul(0.25).add(0.75);
    const txt = step(0.55, hash(vec2(u.x.mul(40.0).floor(), u.y.mul(22.0).floor()).add(time.mul(0.5).floor())));
    mat.colorNode = vec3(0.01);
    mat.roughnessNode = float(0.15);
    mat.metalnessNode = float(0.0);
    mat.emissiveNode = vec3(col).mul(inten).mul(lines).mul(roll).mul(txt.mul(0.6).add(0.25));
    return mat;
  }

  /** Fresh (uncached) emissive material instance with its own intensity uniform (for flickering fixtures). */
  emissiveInstance(name) {
    const base = name.replace(/^M_/, '').replace(/\.\d+$/, '');
    const r = RECIPES[base];
    if (!r || r.kind !== 'emissive') return null;
    const m = this.buildEmissive(r); m.name = name; return m;
  }

  /** Replace materials in a loaded glTF scene; ensure Mask attribute exists. */
  apply(root, opts = {}) {
    root.traverse((o) => {
      if (!o.isMesh) return;
      const g = o.geometry;
      ensureMaskAttribute(g);
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      const out = mats.map((m) => this.get((m && m.name) || 'M_PaintedSteel', { skinned: o.isSkinnedMesh, instanced: o.isInstancedMesh, hero: opts.hero }));
      o.material = Array.isArray(o.material) ? out : out[0];
      o.castShadow = opts.castShadow ?? true;
      o.receiveShadow = opts.receiveShadow ?? true;
    });
  }
}

export function ensureMaskAttribute(g) {
  const c = g.getAttribute('color');
  if (!c) {
    const n = g.getAttribute('position').count;
    const a = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) { a[i * 4] = 1; a[i * 4 + 1] = 0.15; a[i * 4 + 2] = 0.1; a[i * 4 + 3] = 0.5; }
    g.setAttribute('color', new THREE.BufferAttribute(a, 4));
  } else if (c.itemSize === 3) {
    const n = c.count; const a = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) { a[i * 4] = c.getX(i); a[i * 4 + 1] = c.getY(i); a[i * 4 + 2] = c.getZ(i); a[i * 4 + 3] = 0.5; }
    g.setAttribute('color', new THREE.BufferAttribute(a, 4));
  }
}
