// FX: CPU-simulated particles lit per-particle by the live light set (flashlight, pooled lights, muzzle flash)
// with a two-lobe Henyey-Greenstein phase, soft-particle depth fade, spark/tracer streaks, lit wet decals,
// embedded glowing rivets, muzzle flash, and ambient emitters (steam, ceiling drips, dust motes, embers).
import * as THREE from 'three/webgpu';
import {
  vec2, vec3, vec4, float, uv, texture, instancedBufferAttribute, saturate, positionView,
  viewportDepthTexture, perspectiveDepthToViewZ, cameraNear, cameraFar, mix, uniform, normalMap, step,
  uniformArray, int, max as tmax, instancedDynamicBufferAttribute, cameraWorldMatrix, cameraViewMatrix, cameraPosition, positionWorld, dFdx, dFdy,
  cross, normalize, dot, abs, smoothstep, sign,
} from 'three/tsl';
import { G } from '../physics/Physics.js';
import { loadTexture } from '../core/Assets.js';
import { transparentMRT } from './PostFX.js';
import { RECIPES, SPINE_LOW } from './Materials.js';

const FOUR_PI = 4 * Math.PI;
const _v = new THREE.Vector3(), _v2 = new THREE.Vector3(), _q = new THREE.Quaternion(), _m = new THREE.Matrix4(), _mi = new THREE.Matrix4();
const Z = new THREE.Vector3(0, 0, 1);
const _nm = new THREE.Matrix3(), _im = new THREE.Matrix4(), _im2 = new THREE.Matrix4();
/** World-space face normal of a THREE.Raycaster hit (instanced meshes included). */
const h2n = (h) => {
  const m = _im.copy(h.object.matrixWorld);
  if (h.object.isInstancedMesh && h.instanceId !== undefined) { h.object.getMatrixAt(h.instanceId, _im2); m.multiply(_im2); }
  return h.face.normal.clone().applyMatrix3(_nm.getNormalMatrix(m)).normalize();
};
const rand = (a, b) => a + Math.random() * (b - a);
// blood colour relative to a reference arterial red -> multiplier for the (already red) library decals
// blood tint relative to the library's albedo (hue shift per creature), with a 1.8x lift: the library blood is
// physically dark and read as black on charcoal steel
const rel = (C) => { const R = [0.11, 0.012, 0.008]; return C ? C.map((c, i) => Math.min(1.6, Math.max(0.45, c / R[i]))).map((v, i, a) => 1.8 * v / Math.max(a[0], 1e-3)) : [1.8, 1.8, 1.8]; };

// ------------------------------------------------------------------------------------------ procedural atlases
function hash2(x, y, s) { const h = Math.sin(x * 127.1 + y * 311.7 + s * 74.7) * 43758.5453; return h - Math.floor(h); }
function vnoise2(x, y, s) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash2(xi, yi, s), b = hash2(xi + 1, yi, s), c = hash2(xi, yi + 1, s), d = hash2(xi + 1, yi + 1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbm2(x, y, s, oct = 5) { let f = 0, a = 0.5, fr = 1; for (let i = 0; i < oct; i++) { f += a * vnoise2(x * fr, y * fr, s + i * 13); fr *= 2.03; a *= 0.5; } return f; }

/** 4x4 atlas of particle sprites (RGBA, straight alpha). Frames: 0-7 smoke puffs, 8 soft dot, 9 droplet,
 *  10 mist, 11 spark glow, 12 star flash, 13 ember, 14 splash ring, 15 shard. */
function makeParticleAtlas(tile = 128) {
  const C = 4, N = tile * C;
  const data = new Uint8Array(N * N * 4);
  const put = (fx, fy, fn) => {
    const ox = (fx) * tile, oy = (C - 1 - fy) * tile; // DataTexture rows bottom-up: tile row 0 = top visually
    for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) {
      const u = (x + 0.5) / tile * 2 - 1, v = (y + 0.5) / tile * 2 - 1;
      const [r, g, b, a] = fn(u, v);
      const i = ((oy + y) * N + ox + x) * 4;
      data[i] = Math.min(255, r * 255); data[i + 1] = Math.min(255, g * 255); data[i + 2] = Math.min(255, b * 255); data[i + 3] = Math.min(255, Math.max(0, a) * 255);
    }
  };
  for (let k = 0; k < 8; k++) {
    put(k % 4, Math.floor(k / 4), (u, v) => {
      const r = Math.hypot(u, v);
      const n = fbm2(u * 2.2 + k * 7.1, v * 2.2 - k * 3.3, k, 5);
      const n2 = fbm2(u * 5 + 9, v * 5 + k, k + 50, 3);
      const fall = Math.max(0, 1 - r * r * (1.2 + 0.4 * n2));
      const a = Math.max(0, (n * 1.35 - 0.38)) * fall * 1.6;
      const shade = 0.72 + 0.28 * (1 - v * 0.5) * (0.8 + 0.4 * n2); // faint top-lit self-shadowing
      return [shade, shade, shade, Math.min(1, a)];
    });
  }
  // 8 soft dot: windowed to exactly 0 at the tile edge (the bare gaussian left 1 % there, a faint square on a bright mote)
  put(0, 2, (u, v) => { const r = Math.hypot(u, v); const a = Math.exp(-r * r * 4.5) * (1 - THREE.MathUtils.smoothstep(r, 0.6, 0.97)); return [1, 1, 1, a]; });
  put(1, 2, (u, v) => { const r = Math.hypot(u, v * 0.85); const a = THREE.MathUtils.smoothstep(1, 0.7, r); const hl = Math.exp(-((u + 0.3) ** 2 + (v - 0.3) ** 2) * 18) * 0.8; return [0.8 + hl, 0.8 + hl, 0.8 + hl, a]; }); // 9 droplet
  put(2, 2, (u, v) => { const r = Math.hypot(u, v); const n = fbm2(u * 4, v * 4, 77, 4); const a = Math.max(0, 1 - r) ** 1.5 * (0.5 + n * 0.8); return [1, 1, 1, Math.min(1, a)]; }); // 10 mist
  // 11 glow: the wide tail is windowed to exactly 0 at the tile edge (it left 0.034 there, which under a bright lamp
  // halo, the hall's eye adaptation and bloom drew the billboard's square outline around every high-bay)
  put(3, 2, (u, v) => { const r = Math.hypot(u, v); const a = Math.exp(-r * r * 9) + 0.25 * Math.exp(-r * r * 3) * (1 - THREE.MathUtils.smoothstep(r, 0.35, 0.97)); return [1, 1, 1, Math.min(1, a)]; });
  put(0, 3, (u, v) => { // 12 star flash (4 uneven petals + core)
    const r = Math.hypot(u, v), ang = Math.atan2(v, u);
    const petals = Math.pow(Math.abs(Math.cos(ang * 2 + 0.3)), 18) * Math.exp(-r * 2.6) + Math.pow(Math.abs(Math.cos(ang * 3 - 0.7)), 30) * Math.exp(-r * 3.5) * 0.6;
    const core = Math.exp(-r * r * 14);
    const n = fbm2(ang * 3, r * 6, 5, 3);
    return [1, 1, 1, Math.min(1, core + petals * (0.6 + 0.8 * n))];
  });
  put(1, 3, (u, v) => { const r = Math.hypot(u, v); return [1, 1, 1, Math.exp(-r * r * 12)]; }); // 13 ember
  put(2, 3, (u, v) => { const r = Math.hypot(u, v); const ring = Math.exp(-((r - 0.62) ** 2) * 60) * (0.6 + 0.4 * fbm2(u * 6, v * 6, 3, 3)); return [1, 1, 1, ring]; }); // 14 splash ring
  put(3, 3, (u, v) => { const a = (Math.abs(u) * 1.1 + Math.abs(v) * 0.7 < 0.7 + 0.2 * fbm2(u * 4, v * 4, 9, 2)) ? 1 : 0; return [0.6, 0.6, 0.6, a]; }); // 15 shard
  const tex = new THREE.DataTexture(data, N, N, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace; tex.generateMipmaps = true; tex.minFilter = THREE.LinearMipmapLinearFilter; tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/** 4x4 decal atlas. RGB = albedo multiplier (white-ish → tinted per decal), A = coverage. Frames:
 *  0-3 blood splatter, 4-5 blood pool, 6 smear/drag, 7 spray, 8-9 scorch, 10-11 rivet impact,
 *  12-13 stain, 14 drip run, 15 grime blot. */
function makeDecalAtlas(tile = 256) {
  const C = 4, N = tile * C;
  const cv = document.createElement('canvas'); cv.width = cv.height = N;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, N, N);
  const R = (s) => { let x = Math.sin(s) * 10000; return x - Math.floor(x); };
  let seed = 1;
  const rnd = () => R(seed++ * 12.9898);
  const tileOrigin = (f) => [(f % C) * tile, Math.floor(f / C) * tile];
  const blob = (cx, cy, r, alpha, irregular = 0.35, color = '255,255,255') => {
    ctx.fillStyle = `rgba(${color},${alpha})`;
    ctx.beginPath();
    const n = 28;
    for (let i = 0; i <= n; i++) {
      const a = i / n * Math.PI * 2;
      const rr = r * (1 + irregular * (fbm2(Math.cos(a) * 2 + cx * 0.01, Math.sin(a) * 2 + cy * 0.01, seed, 3) - 0.5) * 2);
      const x = cx + Math.cos(a) * rr, y = cy + Math.sin(a) * rr;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath(); ctx.fill();
  };
  // blood splatters
  for (let f = 0; f < 4; f++) {
    const [ox, oy] = tileOrigin(f); const c = tile / 2;
    seed = 100 + f * 37;
    blob(ox + c, oy + c, tile * (0.13 + 0.05 * rnd()), 0.95, 0.5);
    for (let i = 0; i < 14; i++) blob(ox + c + (rnd() - 0.5) * tile * 0.3, oy + c + (rnd() - 0.5) * tile * 0.3, tile * 0.05 * rnd() + 4, 0.9, 0.6);
    for (let i = 0; i < 70; i++) { // droplets flung outward, elongated
      const a = rnd() * Math.PI * 2, d = tile * (0.12 + 0.36 * Math.pow(rnd(), 0.7));
      const r = Math.max(1.2, tile * 0.022 * (1 - d / (tile * 0.5)) * rnd() + 1);
      ctx.save(); ctx.translate(ox + c + Math.cos(a) * d, oy + c + Math.sin(a) * d); ctx.rotate(a);
      ctx.fillStyle = `rgba(255,255,255,${0.75 + 0.25 * rnd()})`; ctx.beginPath(); ctx.ellipse(0, 0, r * (1.5 + rnd() * 2), r, 0, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    }
    for (let i = 0; i < 6; i++) { // streaks
      const a = rnd() * Math.PI * 2, l = tile * (0.15 + 0.25 * rnd());
      ctx.strokeStyle = 'rgba(255,255,255,0.8)'; ctx.lineWidth = 2 + rnd() * 4; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(ox + c, oy + c); ctx.lineTo(ox + c + Math.cos(a) * l, oy + c + Math.sin(a) * l); ctx.stroke();
    }
  }
  // pools (soft edge + darker rim drawn via two layers)
  for (let f = 4; f < 6; f++) {
    const [ox, oy] = tileOrigin(f); const c = tile / 2; seed = 300 + f * 11;
    blob(ox + c, oy + c, tile * 0.36, 1, 0.35);
    for (let i = 0; i < 5; i++) blob(ox + c + (rnd() - 0.5) * tile * 0.45, oy + c + (rnd() - 0.5) * tile * 0.45, tile * (0.06 + 0.06 * rnd()), 1, 0.4);
  }
  // smear / drag (horizontal)
  { const [ox, oy] = tileOrigin(6); seed = 600;
    for (let i = 0; i < 40; i++) { const y = oy + tile * (0.35 + 0.3 * rnd()); ctx.strokeStyle = `rgba(255,255,255,${0.15 + 0.4 * rnd()})`; ctx.lineWidth = 2 + rnd() * 9; ctx.beginPath(); ctx.moveTo(ox + tile * 0.08, y); ctx.bezierCurveTo(ox + tile * 0.4, y + (rnd() - 0.5) * 20, ox + tile * 0.6, y + (rnd() - 0.5) * 20, ox + tile * (0.6 + 0.35 * rnd()), y + (rnd() - 0.5) * 10); ctx.stroke(); }
    blob(ox + tile * 0.16, oy + tile * 0.5, tile * 0.12, 0.9, 0.4); }
  // spray mist
  { const [ox, oy] = tileOrigin(7); seed = 700; const c = tile / 2;
    for (let i = 0; i < 900; i++) { const a = rnd() * Math.PI * 2, d = tile * 0.45 * Math.pow(rnd(), 1.6); ctx.fillStyle = `rgba(255,255,255,${0.3 + 0.6 * rnd()})`; ctx.beginPath(); ctx.arc(ox + c + Math.cos(a) * d, oy + c + Math.sin(a) * d, 0.6 + rnd() * 2.2, 0, Math.PI * 2); ctx.fill(); } }
  // scorch (radial gradients)
  for (let f = 8; f < 10; f++) { const [ox, oy] = tileOrigin(f); const c = tile / 2; seed = 800 + f;
    const g = ctx.createRadialGradient(ox + c, oy + c, 0, ox + c, oy + c, tile * 0.48); g.addColorStop(0, 'rgba(255,255,255,0.95)'); g.addColorStop(0.35, 'rgba(255,255,255,0.7)'); g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g; ctx.fillRect(ox, oy, tile, tile);
    for (let i = 0; i < 24; i++) { const a = rnd() * Math.PI * 2; ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.lineWidth = 3 + rnd() * 6; ctx.beginPath(); ctx.moveTo(ox + c, oy + c); ctx.lineTo(ox + c + Math.cos(a) * tile * 0.46, oy + c + Math.sin(a) * tile * 0.46); ctx.stroke(); } }
  // rivet impact craters: dark ring + scuff (RGB brightness encodes bare-metal scuff: 255 = soot, lower = scuff)
  for (let f = 10; f < 12; f++) { const [ox, oy] = tileOrigin(f); const c = tile / 2; seed = 1000 + f;
    const g = ctx.createRadialGradient(ox + c, oy + c, tile * 0.03, ox + c, oy + c, tile * 0.3); g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.4, 'rgba(255,255,255,0.75)'); g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(ox + c, oy + c, tile * 0.3, 0, Math.PI * 2); ctx.fill();
    for (let i = 0; i < 10; i++) { const a = rnd() * Math.PI * 2; ctx.strokeStyle = 'rgba(255,255,255,0.5)'; ctx.lineWidth = 1 + rnd() * 2; ctx.beginPath(); ctx.moveTo(ox + c + Math.cos(a) * tile * 0.06, oy + c + Math.sin(a) * tile * 0.06); ctx.lineTo(ox + c + Math.cos(a) * tile * (0.15 + rnd() * 0.25), oy + c + Math.sin(a) * tile * (0.15 + rnd() * 0.25)); ctx.stroke(); } }
  // stains
  for (let f = 12; f < 14; f++) { const [ox, oy] = tileOrigin(f); const c = tile / 2; seed = 1200 + f;
    for (let i = 0; i < 4; i++) blob(ox + c + (rnd() - 0.5) * tile * 0.3, oy + c + (rnd() - 0.5) * tile * 0.3, tile * (0.12 + 0.14 * rnd()), 0.35, 0.5);
    blob(ox + c, oy + c, tile * 0.3, 0.25, 0.4); }
  // drip run (vertical streaks from top)
  { const [ox, oy] = tileOrigin(14); seed = 1400;
    for (let i = 0; i < 22; i++) { const x = ox + tile * (0.15 + 0.7 * rnd()); const l = tile * (0.3 + 0.65 * rnd()); const w = 1.5 + rnd() * 5;
      const g = ctx.createLinearGradient(0, oy, 0, oy + l); g.addColorStop(0, 'rgba(255,255,255,0.9)'); g.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.strokeStyle = g; ctx.lineWidth = w; ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(x, oy + 4); ctx.lineTo(x + (rnd() - 0.5) * 6, oy + l); ctx.stroke(); }
    ctx.fillStyle = 'rgba(255,255,255,0.8)'; ctx.fillRect(ox + tile * 0.1, oy, tile * 0.8, 6); }
  // grime blot
  { const [ox, oy] = tileOrigin(15); const c = tile / 2; seed = 1500; for (let i = 0; i < 12; i++) blob(ox + c + (rnd() - 0.5) * tile * 0.5, oy + c + (rnd() - 0.5) * tile * 0.5, tile * (0.05 + 0.12 * rnd()), 0.2, 0.6); }
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.NoColorSpace; tex.anisotropy = 8; tex.generateMipmaps = true; tex.minFilter = THREE.LinearMipmapLinearFilter;
  return tex;
}

// ------------------------------------------------------------------------------------------ light sampling
class LightSampler {
  constructor() { this.list = []; this.ambient = [0.004, 0.0055, 0.005]; }
  gather(lights) {
    const L = this.list; L.length = 0;
    for (const l of lights) {
      if (!l || !l.visible || l.intensity <= 0.0001) continue;
      const e = { x: l.position.x, y: l.position.y, z: l.position.z, r: l.color.r * l.intensity, g: l.color.g * l.intensity, b: l.color.b * l.intensity, dist: l.distance || 0, spot: null };
      if (l.isSpotLight) {
        _v.copy(l.target.position).sub(l.position).normalize();
        e.spot = { x: _v.x, y: _v.y, z: _v.z, cosO: Math.cos(l.angle), cosI: Math.cos(l.angle * (1 - l.penumbra)) };
      }
      L.push(e);
    }
  }
  /** Radiance multiplier for a scattering particle (two-lobe HG phase). out = [r,g,b]. */
  sample(px, py, pz, cx, cy, cz, g1, out) {
    let r = this.ambient[0], gg = this.ambient[1], b = this.ambient[2];
    let vx = cx - px, vy = cy - py, vz = cz - pz; const vl = Math.hypot(vx, vy, vz) || 1; vx /= vl; vy /= vl; vz /= vl;
    for (const e of this.list) {
      const dx = px - e.x, dy = py - e.y, dz = pz - e.z; const d2 = dx * dx + dy * dy + dz * dz; const d = Math.sqrt(d2);
      if (e.dist > 0 && d > e.dist) continue;
      // near-field floor (~0.55 m): a lamp or the gun light is an emitter with extent, and a smoke sprite drifting
      // through its lens would otherwise blow out into an opaque white ball (the muzzle haze in the suit light)
      let att = 1 / Math.max(d2, 0.3);
      if (e.dist > 0) { const q = d / e.dist; const w = Math.max(0, 1 - q * q * q * q); att *= w * w; }
      const ix = dx / d, iy = dy / d, iz = dz / d; // propagation direction
      if (e.spot) { const c = ix * e.spot.x + iy * e.spot.y + iz * e.spot.z; if (c <= e.spot.cosO) continue; const t = Math.min(1, (c - e.spot.cosO) / Math.max(1e-4, e.spot.cosI - e.spot.cosO)); att *= t * t * (3 - 2 * t); }
      const ct = ix * vx + iy * vy + iz * vz;
      const hg = (g) => (1 - g * g) / (FOUR_PI * Math.pow(1 + g * g - 2 * g * ct, 1.5));
      const ph = 0.7 * hg(g1) + 0.3 * hg(-0.3);
      const k = att * ph;
      r += e.r * k; gg += e.g * k; b += e.b * k;
    }
    out[0] = r; out[1] = gg; out[2] = b;
    return out;
  }
}

// ------------------------------------------------------------------------------------------ sprite particles
class SpriteSystem {
  constructor(scene, { max = 1200, blending = THREE.NormalBlending, atlas, soft = 0.35, name = 'particles', lit = true, cols: nCols = 4, frames = 16, blendFrames = false }) {
    this.frames = frames;
    this.max = max; this.p = []; this.lit = lit; this.blending = blending;
    this.pos = new THREE.InstancedBufferAttribute(new Float32Array(max * 3), 3).setUsage(THREE.DynamicDrawUsage);
    this.col = new THREE.InstancedBufferAttribute(new Float32Array(max * 4), 4).setUsage(THREE.DynamicDrawUsage);
    this.par = new THREE.InstancedBufferAttribute(new Float32Array(max * 4), 4).setUsage(THREE.DynamicDrawUsage);
    const mat = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false, blending });
    mat.mrtNode = transparentMRT;
    const P = instancedBufferAttribute(this.par), Cc = instancedBufferAttribute(this.col);
    mat.positionNode = instancedBufferAttribute(this.pos);
    mat.scaleNode = P.xy;
    mat.rotationNode = P.z;
    const cols = float(nCols);
    const fr = P.w;
    const tileOf = (f) => vec2(f.mod(cols), cols.sub(1).sub(f.div(cols).floor()));
    // The frame index reaches the fragment as an interpolated varying: a whole number arrives as n ± 1e-6, so a
    // bare floor()/mod() picked the neighbouring tile on some pixels. The uv then jumped a tile between pixels, the
    // GPU took that for extreme minification and sampled the smallest mips: the sprite drew as a flat rectangle of
    // the atlas's average colour (every dust mote, the muzzle star, smoke frames 0 and 4). So: snap the index, and
    // take the mip level from the sprite's own continuous uv, capped where a tile is still 16 texels wide (below
    // that the neighbouring tiles bleed over the quad's border).
    const sampleTile = (tex, luv, f) => {
      const gx = dFdx(luv).div(cols), gy = dFdy(luv).div(cols);
      const k = float(1 / (16 * nCols)).div(tmax(tmax(gx.length(), gy.length()), 1e-8)).min(1);
      return tex.sample(luv.add(tileOf(f)).div(cols)).grad(gx.mul(k), gy.mul(k));
    };
    let t;
    this.texNodes = [];
    if (blendFrames) {
      // flipbook: blend the two neighbouring frames so 64-frame sims play smoothly at any lifetime
      const f0 = fr.add(0.001).floor(), f1 = f0.add(1).min(float(frames - 1)), k = fr.sub(f0).max(0);
      const luv = uv().mul(0.985).add(0.0075);
      const base = texture(atlas);
      const t0 = sampleTile(base, luv, f0), t1 = sampleTile(base, luv, f1);
      this.texNodes.push(base);
      t = mix(t0, t1, k);
      // the sim frames are dense, round puffs: thin the density and roll the rim off so a puff reads as vapour,
      // not as a ball with an edge
      const rim = smoothstep(0.47, 0.14, luv.sub(0.5).length());
      t = vec4(t.rgb, t.a.pow(1.45).mul(rim));
    } else {
      const base = texture(atlas);
      t = sampleTile(base, uv().mul(0.94).add(0.03), fr.add(0.5).floor()); // inset: half a texel at the coarsest mip
      this.texNodes.push(base);
    }
    let alpha = Cc.a.mul(t.a);
    if (soft > 0) {
      const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(), cameraNear, cameraFar);
      alpha = alpha.mul(saturate(positionView.z.sub(sceneZ).div(soft)));
    }
    mat.colorNode = vec4(Cc.rgb.mul(t.rgb), alpha);
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
    this.mesh.count = 0; this.mesh.frustumCulled = false; this.mesh.name = name; this.mesh.renderOrder = blending === THREE.AdditiveBlending ? 3 : 2;
    scene.add(this.mesh);
    this.lightOut = [0, 0, 0];
  }

  spawn(o) {
    if (this.p.length >= this.max) this.p.shift();
    const p = {
      x: o.pos.x, y: o.pos.y, z: o.pos.z, vx: o.vel ? o.vel.x : 0, vy: o.vel ? o.vel.y : 0, vz: o.vel ? o.vel.z : 0,
      age: 0, life: o.life || 1, s0: o.size0 ?? o.size ?? 0.1, s1: o.size1 ?? o.size0 ?? o.size ?? 0.1, sy: o.stretch || 1,
      rot: o.rot ?? Math.random() * Math.PI * 2, rotV: o.rotV ?? 0, frame: o.frame ?? 0,
      r: o.color ? o.color[0] : 1, g: o.color ? o.color[1] : 1, b: o.color ? o.color[2] : 1, a0: o.alpha ?? 1,
      drag: o.drag ?? 0.5, grav: o.grav ?? 0, buoy: o.buoy ?? 0, turb: o.turb ?? 0, g1: o.phase ?? 0.3,
      emissive: !!o.emissive, fadeIn: o.fadeIn ?? 0.08, floorY: o.floorY ?? -1e9, bounce: o.bounce ?? -1, onFloor: o.onFloor || null,
      cool: o.cool || 0, lit: o.lit ?? this.lit, anim: o.anim ? (o.animSpan ?? 1) : 0,
    };
    this.p.push(p);
    return p;
  }

  update(dt, camPos, sampler, time) {
    const ps = this.p; let w = 0;
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i];
      p.age += dt;
      if (p.age >= p.life) continue;
      const k = Math.exp(-p.drag * dt);
      p.vx *= k; p.vy *= k; p.vz *= k;
      p.vy += (p.buoy - p.grav) * dt;
      if (p.turb) { const t = time * 0.9 + p.rot * 3; p.vx += Math.sin(t + p.y * 2.1) * p.turb * dt; p.vz += Math.cos(t * 1.3 + p.x * 1.7) * p.turb * dt; }
      p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt;
      p.rot += p.rotV * dt;
      if (p.y < p.floorY) {
        if (p.onFloor) { p.onFloor(p); p.onFloor = null; }
        if (p.bounce >= 0) { p.y = p.floorY; p.vy = -p.vy * p.bounce; p.vx *= 0.6; p.vz *= 0.6; }
        else continue; // dies on floor contact
      }
      ps[w++] = p;
    }
    ps.length = w;
    // sort back-to-front for alpha blending
    if (this.blending !== THREE.AdditiveBlending && ps.length > 1) {
      for (const p of ps) p.d = (p.x - camPos.x) ** 2 + (p.y - camPos.y) ** 2 + (p.z - camPos.z) ** 2;
      ps.sort((a, b) => b.d - a.d);
    }
    const P = this.pos.array, C = this.col.array, Q = this.par.array, o = this.lightOut;
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i]; const t = p.age / p.life;
      P[i * 3] = p.x; P[i * 3 + 1] = p.y; P[i * 3 + 2] = p.z;
      const s = p.s0 + (p.s1 - p.s0) * Math.sqrt(t);
      Q[i * 4] = s; Q[i * 4 + 1] = s * p.sy; Q[i * 4 + 2] = p.rot; Q[i * 4 + 3] = p.anim ? Math.min(this.frames - 1.001, p.frame + t * p.anim * (this.frames - 1)) : p.frame;
      // flipbooks fade out by themselves: only soften the very end
      const fade = Math.min(1, p.age / p.fadeIn) * (p.anim ? Math.min(1, (1 - t) * 4) : (1 - t) * (1 - t * 0.3));
      let r = p.r, g = p.g, b = p.b;
      if (p.cool) { const h = Math.max(0, 1 - t * p.cool); r *= h; g *= h * h; b *= h * h * h; }
      if (p.lit) { sampler.sample(p.x, p.y, p.z, camPos.x, camPos.y, camPos.z, p.g1, o); r *= o[0]; g *= o[1]; b *= o[2]; }
      C[i * 4] = r; C[i * 4 + 1] = g; C[i * 4 + 2] = b; C[i * 4 + 3] = p.a0 * fade;
    }
    this.mesh.count = ps.length;
    this.mesh.visible = ps.length > 0;
    if (ps.length) {
      for (const a of [this.pos, this.col, this.par]) { a.clearUpdateRanges(); a.addUpdateRange(0, ps.length * a.itemSize); a.needsUpdate = true; }
    }
  }
}

// ------------------------------------------------------------------------------------------ streaks (sparks, tracers)
class StreakSystem {
  constructor(scene, max = 700) {
    this.max = max; this.p = [];
    const g = new THREE.BufferGeometry();
    this.posA = new THREE.BufferAttribute(new Float32Array(max * 6), 3).setUsage(THREE.DynamicDrawUsage);
    this.colA = new THREE.BufferAttribute(new Float32Array(max * 6), 3).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.posA); g.setAttribute('color', this.colA);
    g.setDrawRange(0, 0);
    const mat = new THREE.LineBasicNodeMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
    mat.mrtNode = transparentMRT;
    this.mesh = new THREE.LineSegments(g, mat);
    this.mesh.frustumCulled = false; this.mesh.renderOrder = 4; this.mesh.name = 'streaks';
    scene.add(this.mesh);
  }
  spawn(o) {
    if (this.p.length >= this.max) this.p.shift();
    const p = { x: o.pos.x, y: o.pos.y, z: o.pos.z, vx: o.vel.x, vy: o.vel.y, vz: o.vel.z, age: 0, life: o.life || 0.5, len: o.len ?? 0.03,
      r: o.color[0], g: o.color[1], b: o.color[2], grav: o.grav ?? 9.8, drag: o.drag ?? 0.8, floorY: o.floorY ?? -1e9, bounce: o.bounce ?? 0.35, cool: o.cool ?? 1, maxLen: o.maxLen ?? 0.35 };
    this.p.push(p);
    return p;
  }
  update(dt) {
    const ps = this.p; let w = 0;
    for (const p of ps) {
      p.age += dt; if (p.age >= p.life) continue;
      const k = Math.exp(-p.drag * dt); p.vx *= k; p.vy *= k; p.vz *= k; p.vy -= p.grav * dt;
      p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt;
      if (p.y < p.floorY) { p.y = p.floorY; p.vy = -p.vy * p.bounce; p.vx *= 0.55; p.vz *= 0.55; }
      ps[w++] = p;
    }
    ps.length = w;
    const P = this.posA.array, C = this.colA.array;
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i]; const t = p.age / p.life;
      const sp = Math.hypot(p.vx, p.vy, p.vz) || 1;
      const L = Math.min(p.maxLen, sp * p.len);
      P[i * 6] = p.x; P[i * 6 + 1] = p.y; P[i * 6 + 2] = p.z;
      P[i * 6 + 3] = p.x - p.vx / sp * L; P[i * 6 + 4] = p.y - p.vy / sp * L; P[i * 6 + 5] = p.z - p.vz / sp * L;
      const h = Math.max(0, 1 - t * p.cool); const hh = h * h;
      C[i * 6] = p.r * h; C[i * 6 + 1] = p.g * hh; C[i * 6 + 2] = p.b * hh * h;
      C[i * 6 + 3] = p.r * h * 0.15; C[i * 6 + 4] = p.g * hh * 0.1; C[i * 6 + 5] = p.b * hh * h * 0.05;
    }
    this.mesh.geometry.setDrawRange(0, ps.length * 2);
    this.mesh.visible = ps.length > 0;
    if (ps.length) for (const a of [this.posA, this.colA]) { a.clearUpdateRanges(); a.addUpdateRange(0, ps.length * 6); a.needsUpdate = true; }
  }
}

// ------------------------------------------------------------------------------------------ decals
// procedural-atlas fallback frames per decal family (used until / unless the texture library atlas loads)
const PROC_FRAMES = { blood_splat: [0, 1, 2, 3], blood_pool: [4, 5], blood_smear: [6], blood_spray: [7], blood_handprint: [6], blood_drip: [14],
  scorch: [8, 9], impact_metal: [10, 11], grime: [15, 12], stain: [12, 13], leak_streak: [14] };
const TEX_ROOT = import.meta.env.BASE_URL + 'assets/textures/';

/** Packs the texture library's decals (albedo RGBA + tangent-space normal) into two 8x8 atlases. */
/**
 * Pack the texture library's decals into one atlas at their native aspect (shelf packing, common texel density
 * so small decals don't waste space and large ones keep detail; stencils get extra density for legible lettering).
 * The canvas is uploaded premultiplied: mips filter correctly and the shader un-premultiplies, so the colour
 * bled under alpha = 0 can't fringe the edges dark.
 */
function canvasMipChain(c0) {
  const levels = [c0];
  let src = c0, w = c0.width, h = c0.height;
  while (w > 1 || h > 1) {
    w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const g = c.getContext('2d'); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.drawImage(src, 0, 0, w, h);
    levels.push(c); src = c;
  }
  return levels;
}

async function buildLibraryDecalAtlas(W = 4096, H = 2048, maxDecals = 64) {
  let man;
  try { const r = await fetch(TEX_ROOT + 'manifest.json', { cache: 'no-cache' }); if (!r.ok) return null; man = await r.json(); } catch (e) { return null; }
  const list = Object.entries(man.decals || {}).slice(0, maxDecals);
  if (!list.length) return null;
  const load = (url) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
  const items = (await Promise.all(list.map(async ([name, d]) => {
    try {
      const [a, n] = await Promise.all([load(TEX_ROOT + d.albedo), d.normal ? load(TEX_ROOT + d.normal).catch(() => null) : null]);
      return { name, a, n, size: d.size_m || [1, 1], stencil: /^stencil/.test(name) };
    } catch (e) { return null; } // missing file: skip
  }))).filter(Boolean);
  if (!items.length) return null;
  const GUT = 6;
  const pack = (dens) => {
    const rs = items.map((it) => {
      // stencils (lettering) and small decals (boot prints, impacts, hand prints) get extra texels: they are seen
      // up close and cost little atlas area
      const boost = it.stencil ? 1.6 : (Math.max(it.size[0], it.size[1]) <= 0.4 ? 2.0 : 1);
      const w = Math.max(64, Math.min(it.a.width, Math.round(it.size[0] * dens * boost)));
      return { it, w, h: Math.max(16, Math.round(w * it.a.height / it.a.width)) };
    }).sort((p, q) => q.h - p.h);
    let x = GUT, y = GUT, rowH = 0;
    for (const r of rs) {
      if (r.w + 2 * GUT > W) return null;
      if (x + r.w + GUT > W) { x = GUT; y += rowH + GUT; rowH = 0; }
      if (y + r.h + GUT > H) return null;
      r.x = x; r.y = y; x += r.w + GUT; rowH = Math.max(rowH, r.h);
    }
    return rs;
  };
  let rects = null;
  for (let dens = 1024; !rects && dens > 40; dens *= 0.9) rects = pack(dens);
  if (!rects) return null;
  const ca = document.createElement('canvas'); ca.width = W; ca.height = H; const ga = ca.getContext('2d');
  const cn = document.createElement('canvas'); cn.width = W; cn.height = H; const gn = cn.getContext('2d');
  gn.fillStyle = 'rgb(128,128,255)'; gn.fillRect(0, 0, W, H);
  ga.imageSmoothingQuality = gn.imageSmoothingQuality = 'high';
  const frames = {}, sizes = {}, uvRects = [];
  rects.forEach((r, i) => {
    ga.drawImage(r.it.a, r.x, r.y, r.w, r.h);
    if (r.it.n) gn.drawImage(r.it.n, r.x, r.y, r.w, r.h);
    frames[r.it.name] = i; sizes[r.it.name] = r.it.size;
    // texture v runs bottom-up (flipY): rect as (u0, v0, du, dv)
    uvRects.push([r.x / W, 1 - (r.y + r.h) / H, r.w / W, r.h / H]);
  });
  const albedo = new THREE.CanvasTexture(ca); albedo.colorSpace = THREE.SRGBColorSpace; albedo.anisotropy = 8; albedo.premultiplyAlpha = true;
  const normal = new THREE.CanvasTexture(cn); normal.colorSpace = THREE.NoColorSpace; normal.anisotropy = 8;
  // the mip chain is built here (2D canvas, premultiplied box-filtered halvings) instead of on the GPU: the
  // GPU-generated levels of this atlas came out with holes (pools and trails rendered as a lattice of gaps once
  // the sampler left level 0), while every CPU level is a plain downscale of the one above
  for (const t of [albedo, normal]) { t.mipmaps = canvasMipChain(t.image); t.generateMipmaps = false; }
  return { albedo, normal, frames, sizes, rects: uvRects };
}

const STRIDE = 20; // floats per decal in the interleaved instance stream
class DecalSystem {
  // Projected box decals: each decal is an oriented box (x,y = decal plane, z = projection depth). The fragment
  // shader rebuilds the opaque surface behind every covered pixel from the depth buffer, maps it into the box and
  // samples the decal there, so blood and grime wrap over ribs, louvres, pipes and grating bars instead of floating
  // as flat cards (pixels outside the box -- grating holes, objects in front -- are rejected). The surface normal
  // comes from depth derivatives, perturbed by the decal's own normal map, and the decal fades where the surface
  // turns away from the projection axis and toward the ends of the box.
  constructor(scene, atlas, max = 256) {
    this.max = max; this.n = 0; this.next = 0;
    this.lib = null;
    // one interleaved instance stream (WebGPU allows 8 vertex buffers per pipeline): 20 floats per decal =
    //   [0..3] frame, opacity, roughness, wet | [4..7] tint rgb, metal-scuff | [8..19] world->decal rows 0..2
    this.buf = new Float32Array(max * STRIDE);
    this.ib = new THREE.InstancedInterleavedBuffer(this.buf, STRIDE).setUsage(THREE.DynamicDrawUsage);
    const geo = new THREE.BoxGeometry(1, 1, 1);
    geo.deleteAttribute('uv'); // the box is only a raster footprint: uv/normal come from the reconstructed surface
    const mat = new THREE.MeshStandardNodeMaterial({ transparent: true, depthWrite: false, depthTest: true, side: THREE.FrontSide });
    mat.mrtNode = transparentMRT;
    const at = (o) => instancedDynamicBufferAttribute(this.ib, 'vec4', STRIDE, o);
    const D = at(0), T = at(4);
    // world -> decal-local affine rows (inverse of the instance matrix), so the fragment stage can map surfaces in
    const I0 = at(8), I1 = at(12), I2 = at(16);
    // surface behind this pixel (view space -> world -> decal box)
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(), cameraNear, cameraFar);
    const Pv = positionView.mul(sceneZ.div(positionView.z));
    const Pw = cameraWorldMatrix.mul(vec4(Pv, 1.0)).xyz;
    const toLocal = (p) => vec3(dot(I0, vec4(p, 1.0)), dot(I1, vec4(p, 1.0)), dot(I2, vec4(p, 1.0)));
    const L = toLocal(Pw);
    const inside = step(abs(L.x), 0.5).mul(step(abs(L.y), 0.5)).mul(step(abs(L.z), 0.5));
    // box-face proxy (smooth across depth edges) for texture gradients: no 1-px mip seams where the surface steps
    const Lp = toLocal(positionWorld);
    const aX = normalize(I0.xyz), aY = normalize(I1.xyz), aZ = normalize(I2.xyz);
    let nW = normalize(cross(dFdx(Pw), dFdy(Pw)));
    nW = nW.mul(sign(dot(nW, cameraPosition.sub(Pw))).add(0.0001)).normalize();
    const facing = dot(nW, aZ);
    // D.w 3 = 'sheet' (paper): a rigid sheet bridges floor seams and grooves instead of draping into them, so it
    // keeps the decal plane's normal and skips the facing fade (a seam under paper read as a dashed line through it)
    const sheet = step(2.5, D.w);
    // depth-derivative normals get noisy with distance: where the surface already faces the projection axis, use it
    nW = normalize(mix(nW, aZ, tmax(smoothstep(0.88, 0.97, facing), sheet)));
    const edgeFade = float(1).sub(smoothstep(0.32, 0.5, abs(L.z))).mul(mix(smoothstep(0.12, 0.42, facing), float(1), sheet));
    this.cols = uniform(4);
    this.useLib = uniform(0);
    // the frame index arrives as an interpolated float: round it (a constant interpolated across the box can come out
    // as 4.9999 in some lanes, and truncation then picked the neighbouring atlas tile for part of a pixel quad)
    const cols = this.cols, fr = D.x.add(0.5).floor();
    const tile = vec2(fr.mod(cols), cols.sub(1).sub(fr.div(cols).floor()));
    // library atlas: per-decal packed rect (u0, v0, du, dv), indexed by frame
    this.rects = uniformArray(Array.from({ length: 64 }, () => new THREE.Vector4(0, 0, 1, 1)), 'vec4');
    const R = this.rects.element(int(fr));
    const toAtlas = (u) => {
      // keep a border so mip filtering does not bleed across tiles
      const gridUV = u.mul(0.97).add(0.015).add(tile).div(cols);
      const ruv = u.mul(0.996).add(0.002);
      return mix(gridUV, vec2(R.x.add(ruv.x.mul(R.z)), R.y.add(ruv.y.mul(R.w))), this.useLib);
    };
    const auv = toAtlas(L.xy.add(0.5).clamp(0, 1));
    // texture gradients from where this pixel's ray crosses the decal's mid-plane: smooth across the box faces and
    // across depth steps. (The rasterised box face itself was used before, but at grazing views much of a floor decal
    // is drawn through the box's near side face, whose uv barely changes along one screen axis: the mip came out too
    // sharp there and pools/trails sparkled with aliasing.)
    const Oc = toLocal(cameraPosition);
    const Dl = Lp.sub(Oc);
    const dzs = mix(Dl.z, float(1e-4), step(abs(Dl.z), 1e-4));
    const Lm = Oc.add(Dl.mul(Oc.z.negate().div(dzs)));
    const luv = mix(Lm.xy, Lp.xy, step(abs(Dl.z), 1e-4));
    // differentiate the decal-local uv and scale it to the atlas analytically: nothing per-lane (tile / rect lookup)
    // can then turn into a gradient spike, which made the hardware pick a tiny mip for scattered pixels (pools and
    // trails rendered as a lattice of holes)
    const uvScale = mix(vec2(float(0.97).div(cols)), vec2(R.z.mul(0.996), R.w.mul(0.996)), this.useLib);
    const gx = dFdx(luv).mul(uvScale), gy = dFdy(luv).mul(uvScale);
    this.albedoTN = texture(atlas, auv).grad(gx, gy);
    const flat = new THREE.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1); flat.needsUpdate = true;
    this.normalTN = texture(flat, auv).grad(gx, gy);
    const txRaw = this.albedoTN;
    // the library atlas is premultiplied (see buildLibraryDecalAtlas): un-premultiply after filtering
    const tx = vec4(mix(txRaw.rgb, txRaw.rgb.div(tmax(txRaw.a, 0.004)), this.useLib), txRaw.a);
    // fresh blood is glossy and bright; it darkens and goes matte as it dries (roughness drives both)
    // D.w: 0 generic, 1 blood (dries), 2 'mono' (library alpha shape only, absolute colour: water puddles), 3 sheet
    const dry = saturate(D.z.sub(0.12).div(0.45)).mul(step(0.5, D.w)).mul(step(D.w, 1.5));
    const mono = step(1.5, D.w).mul(step(D.w, 2.5));
    const libColor = mix(tx.rgb.mul(T.rgb).mul(float(1).sub(dry.mul(0.4))), T.rgb, mono);
    const procColor = T.rgb.mul(mix(float(1), tx.r, 0.35));
    // debug view (decals.debugMask(1)): r = inside the box, g = edge/facing fade, b = decal alpha, over the whole box
    this.dbg = uniform(0);
    // (debugMask(2): the decal's alpha shape in white, clipped to the box as rendered)
    const dbg1 = this.dbg.equal(1).select(float(1), float(0)), dbg2 = this.dbg.equal(2).select(float(1), float(0));
    // (debugMask(3): r = edge/facing fade, g = facing, b = texture alpha, unsaturated, opaque over the whole box)
    const dbg3 = this.dbg.equal(3).select(float(1), float(0));
    mat.colorNode = mix(mix(procColor, libColor, this.useLib), vec3(0), saturate(this.dbg));
    mat.emissiveNode = vec3(inside, edgeFade, tx.a).mul(dbg1).mul(3.0).add(vec3(tx.a.mul(3.0)).mul(dbg2)).add(vec3(edgeFade, facing, tx.a).mul(dbg3).mul(1.2));
    mat.opacityNode = mix(mix(mix(tx.a.mul(D.y).mul(inside).mul(edgeFade), float(0.9), dbg1), inside.mul(edgeFade).mul(0.95), dbg2), inside, dbg3);
    mat.roughnessNode = D.z;
    mat.metalnessNode = T.w.mul(tx.a);
    // tangent frame on the reconstructed surface aligned with the decal axes; decal normal map on top
    const nm = this.normalTN.xyz.mul(2.0).sub(1.0);
    const tW = normalize(aX.sub(nW.mul(dot(aX, nW))));
    const bW = normalize(aY.sub(nW.mul(dot(aY, nW))));
    const nP = normalize(tW.mul(nm.x).add(bW.mul(nm.y)).add(nW.mul(nm.z)));
    mat.normalNode = normalize(cameraViewMatrix.mul(vec4(nP, 0.0)).xyz);
    mat.alphaTest = 0.002;
    // shadows (maps and contact) are looked up on the reconstructed surface, not on the raster box's face
    mat.receivedShadowPositionNode = Pw;
    this.mesh = new THREE.InstancedMesh(geo, mat, max);
    this.mesh.count = 0; this.mesh.frustumCulled = false; this.mesh.renderOrder = -1; this.mesh.receiveShadow = true; this.mesh.name = 'decals';
    scene.add(this.mesh);
    this.ages = new Float32Array(max); this.kinds = new Array(max);
  }

  debugMask(v = 1) { this.dbg.value = v; }

  /** Everything placed so far (level set dressing) keeps its slot; combat decals cycle through the rest. */
  lockStatic() { this.reserved = Math.min(this.n, this.max - 64); this.next = Math.max(this.next, this.reserved); }

  /** Instance transform + its inverse rows (decal plane size sx x sy, projection depth sz). */
  setXform(i, pos, quat, sx, sy, sz) {
    _m.compose(pos, quat, _v.set(sx, sy, sz));
    this.mesh.setMatrixAt(i, _m);
    _mi.copy(_m).invert();
    const e = _mi.elements; // column-major: row r = (e[r], e[r+4], e[r+8], e[r+12])
    const o = i * STRIDE + 8;
    for (let r = 0; r < 3; r++) { this.buf[o + r * 4] = e[r]; this.buf[o + r * 4 + 1] = e[r + 4]; this.buf[o + r * 4 + 2] = e[r + 8]; this.buf[o + r * 4 + 3] = e[r + 12]; }
    this.ib.needsUpdate = true;
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  /** Switch to the texture library atlas (only before any decal was placed: frame indices differ). */
  useLibrary(lib) {
    if (!lib || this.n) return false;
    this.lib = lib;
    this.albedoTN.value = lib.albedo; this.normalTN.value = lib.normal;
    lib.rects.forEach((r, i) => { if (i < this.rects.array.length) this.rects.array[i].set(r[0], r[1], r[2], r[3]); });
    this.useLib.value = 1;
    return true;
  }

  has(name) { return this.lib ? Object.keys(this.lib.frames).some((k) => k === name || k.startsWith(name + '_')) : !!PROC_FRAMES[name]; }

  /** Resolve a decal family name ('blood_splat', 'scorch', 'stencil_c7'...) to { frame, aspect } for the active atlas. */
  resolve(name) {
    if (this.lib) {
      const c = Object.keys(this.lib.frames).filter((k) => k === name || k.startsWith(name + '_'));
      if (c.length) { const k = c[(Math.random() * c.length) | 0]; const sz = this.lib.sizes[k]; return { frame: this.lib.frames[k], aspect: sz[1] / sz[0], lib: true }; }
    }
    const fam = PROC_FRAMES[name] || PROC_FRAMES[name.replace(/_\d+$/, '')] || [12];
    return { frame: fam[(Math.random() * fam.length) | 0], aspect: 1, lib: false };
  }

  add(point, normal, { frame = 0, decal = null, size = 0.5, rot = Math.random() * Math.PI * 2, opacity = 1, rough = 0.5, tint = [1, 1, 1], mtint = null, metal = 0, kind = 'generic', stretch = null, grow = 0, depth = null }) {
    let fr = frame, aspect = 1, lib = false;
    if (decal) { const r = this.resolve(decal); fr = r.frame; aspect = r.aspect; lib = r.lib; }
    // library albedo is already coloured: tints are relative there (mtint), absolute for the procedural masks
    const tt = lib ? (mtint || [1, 1, 1]) : tint;
    // ring buffer over the dynamic slots: the level's set dressing (placed at load, then lockStatic()) is never recycled
    const i = this.next; this.next = this.next + 1 >= this.max ? (this.reserved || 0) : this.next + 1; this.n = Math.min(this.max, this.n + 1);
    _q.setFromUnitVectors(Z, _v.copy(normal).normalize());
    const qr = new THREE.Quaternion().setFromAxisAngle(Z, rot);
    _q.multiply(qr);
    const sy = size * (stretch ?? aspect);
    // projection depth: enough to reach into louvres / between grating bars, small enough that the lighting
    // (evaluated on the box face) stays put on the surface
    const sz = depth ?? (kind === 'impact' ? 0.08 : kind === 'puddle' || kind === 'water' ? 0.16 : Math.min(0.3, 0.12 + 0.25 * Math.max(size, sy)));
    this.growing = (this.growing || []).filter((gw) => gw.i !== i); // slot reused
    const p0 = _v2.copy(point).clone();
    if (grow > 0) this.growing.push({ i, p: p0, q: _q.clone(), sx: size, sy, sz, t: 0, dur: grow });
    const k0 = grow > 0 ? 0.15 : 1;
    this.setXform(i, p0, _q, size * k0, sy * k0, sz);
    this.buf.set([fr, opacity, rough, kind === 'blood' ? 1 : (kind === 'puddle' ? 2 : (kind === 'paper' ? 3 : 0)), tt[0], tt[1], tt[2], metal], i * STRIDE);
    this.ages[i] = 0; this.kinds[i] = kind;
    this.mesh.count = this.n;
    this.mesh.instanceMatrix.needsUpdate = true; this.ib.needsUpdate = true;
    return i;
  }
  update(dt) {
    // pools spread out from under a body (ease-out), then hold
    if (this.growing && this.growing.length) {
      for (const gw of this.growing) {
        gw.t += dt; const u = Math.min(1, gw.t / gw.dur), k = 0.15 + 0.85 * (1 - (1 - u) * (1 - u) * (1 - u));
        this.setXform(gw.i, gw.p, gw.q, gw.sx * k, gw.sy * k, gw.sz);
      }
      this.growing = this.growing.filter((gw) => gw.t < gw.dur);
    }
    // fresh blood dries: roughness rises and colour darkens over ~40 s
    let dirty = false;
    for (let i = 0; i < this.n; i++) {
      if (this.kinds[i] !== 'blood') continue;
      const a0 = this.ages[i]; if (a0 > 60) continue;
      this.ages[i] = a0 + dt;
      const t = Math.min(1, this.ages[i] / 40);
      this.buf[i * STRIDE + 2] = 0.12 + 0.45 * t;
      dirty = true;
    }
    if (dirty) this.ib.needsUpdate = true;
  }
}

// ------------------------------------------------------------------------------------------ embedded rivets
class RivetSystem {
  constructor(scene, materials, max = 96) {
    this.max = max; this.n = 0; this.next = 0;
    const pts = [];
    // rivet: domed head (r 11 mm) + collar + shank going into -Y
    for (let i = 0; i <= 10; i++) { const a = i / 10 * Math.PI / 2; pts.push(new THREE.Vector2(Math.cos(a) * 0.011 + 0.0001, Math.sin(a) * 0.006 + 0.004)); }
    pts.reverse();
    pts.push(new THREE.Vector2(0.011, 0.002), new THREE.Vector2(0.0125, 0.0), new THREE.Vector2(0.0075, -0.001), new THREE.Vector2(0.0055, -0.03), new THREE.Vector2(0.0001, -0.032));
    const geo = new THREE.LatheGeometry(pts, 18);
    geo.computeVertexNormals();
    this.heat = new THREE.InstancedBufferAttribute(new Float32Array(max), 1).setUsage(THREE.DynamicDrawUsage);
    const mat = new THREE.MeshStandardNodeMaterial({ metalness: 1, roughness: 0.32, color: 0x8a8580 });
    const h = instancedBufferAttribute(this.heat);
    // approximate blackbody ramp 600K..1600K
    const bb = mix(vec3(0.9, 0.08, 0.0), vec3(1.0, 0.55, 0.18), saturate(h.mul(1.4).sub(0.3))).mul(h.mul(h).mul(h).mul(60));
    mat.emissiveNode = bb;
    this.mesh = new THREE.InstancedMesh(geo, mat, max);
    this.mesh.count = 0; this.mesh.castShadow = false; this.mesh.frustumCulled = false; this.mesh.name = 'rivets';
    scene.add(this.mesh);
    this.ages = new Float32Array(max);
  }
  add(point, normal) {
    const i = this.next; this.next = (this.next + 1) % this.max; this.n = Math.min(this.max, this.n + 1);
    _q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);
    _q.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), (Math.random() - 0.5) * 0.25));
    _m.compose(_v.copy(point).addScaledVector(normal, -0.002), _q, new THREE.Vector3(1, 1, 1));
    this.mesh.setMatrixAt(i, _m); this.mesh.instanceMatrix.needsUpdate = true;
    this.ages[i] = 0; this.heat.setX(i, 1); this.heat.needsUpdate = true;
    this.mesh.count = this.n;
  }
  update(dt) {
    let dirty = false;
    for (let i = 0; i < this.n; i++) { if (this.ages[i] > 12) continue; this.ages[i] += dt; this.heat.setX(i, Math.exp(-this.ages[i] * 0.45)); dirty = true; }
    if (dirty) this.heat.needsUpdate = true;
  }
}

// ------------------------------------------------------------------------------------------ main FX facade
export class FX {
  constructor(game) {
    this.game = game;
    const scene = game.scene;
    this.time = 0;
    this.particleAtlas = makeParticleAtlas();
    this.decalAtlas = makeDecalAtlas();
    this.sampler = new LightSampler();
    this.alpha = new SpriteSystem(scene, { max: 1400, blending: THREE.NormalBlending, atlas: this.particleAtlas, soft: 0.4, name: 'fx_alpha' });
    this.add = new SpriteSystem(scene, { max: 900, blending: THREE.AdditiveBlending, atlas: this.particleAtlas, soft: 0.15, name: 'fx_add', lit: false });
    this.motes = new SpriteSystem(scene, { max: 400, blending: THREE.AdditiveBlending, atlas: this.particleAtlas, soft: 0, name: 'fx_motes', lit: true });
    // texture-library flipbooks (8x8, 64 frames): billowing smoke puffs and rising steam wisps; textures swap in at loadAssets
    const blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1); blank.needsUpdate = true;
    this.smoke = new SpriteSystem(scene, { max: 260, atlas: blank, soft: 0.5, name: 'fx_smoke', cols: 8, frames: 64, blendFrames: true });
    this.wisp = new SpriteSystem(scene, { max: 90, atlas: blank, soft: 0.6, name: 'fx_wisp', cols: 8, frames: 64, blendFrames: true });
    this.flipbooks = false;
    this.streaks = new StreakSystem(scene, 800);
    this.decals = new DecalSystem(scene, this.decalAtlas, 320);
    this.rivets = new RivetSystem(scene, game.materials, 96);
    // the muzzle flash and impact lights live in the scene permanently: a light added later changes the light set,
    // which recompiles every lit material at once (the first spark used to freeze the game for many seconds)
    this.muzzleLight = new THREE.PointLight(0xffc890, 0, 9, 2);
    this.impactLight = new THREE.PointLight(0xffffff, 0, 5, 2);
    scene.add(this.muzzleLight, this.impactLight);
    this.muzzleT = 0; this.impactT = 0;
    this.emitters = [];
    this.moteState = [];
    this.extraLights = [];
    this.puddles = [];
  }

  /** Standing water under a leak (footsteps splash there). */
  isWet(p) {
    for (const q of this.puddles) {
      const dx = p.x - q.x, dz = p.z - q.z;
      if (dx * dx + dz * dz < q.r * q.r && Math.abs(p.y - q.y) < 0.5) return true;
    }
    return false;
  }

  /** Load texture-library assets (decal atlas, smoke/steam flipbooks). Call before initLevel so layout decals use them. */
  async loadAssets() {
    const q = this.game.renderer.userData.quality;
    try {
      const [sm, st] = await Promise.all(['smoke', 'steam'].map((n) => loadTexture(TEX_ROOT + 'sprites/' + n + '.webp', q.texMax).loaded));
      for (const [sys, tex] of [[this.smoke, sm], [this.wisp, st]]) {
        tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
        for (const tn of sys.texNodes) tn.value = tex;
      }
      this.flipbooks = true;
      console.log('[fx] smoke/steam flipbooks loaded');
    } catch (e) { console.warn('[fx] flipbooks failed', e); }
    try { await this.overlayLibrarySprites(); } catch (e) { console.warn('[fx] sprite overlay failed', e); }
    try {
      const lib = await buildLibraryDecalAtlas(...q.decalAtlas);
      if (lib && this.decals.useLibrary(lib)) console.log(`[fx] decal library: ${Object.keys(lib.frames).length} decals`);
    } catch (e) { console.warn('[fx] decal library failed', e); }
  }

  /**
   * Replace a few procedural particle tiles with the texture library's painted sprites (shape + luminance only;
   * particles keep tinting them): 12 muzzle-flash star, 9 droplet.
   */
  async overlayLibrarySprites() {
    const r = await fetch(TEX_ROOT + 'manifest.json', { cache: 'no-cache' });
    if (!r.ok) return;
    const sp = (await r.json()).sprites || {};
    const atlas = this.particleAtlas, data = atlas.image.data, N = atlas.image.width, C = 4, tile = N / C;
    const load = (url) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
    const cv = document.createElement('canvas'); cv.width = cv.height = tile;
    const g = cv.getContext('2d', { willReadFrequently: true });
    const put = async (frame, name, sub, mode) => {
      const d = sp[name]; if (!d) return;
      const im = await load(TEX_ROOT + d.file);
      const cw = im.width / (d.cols || 1), ch = im.height / (d.rows || 1);
      const sx = (sub % (d.cols || 1)) * cw, sy = Math.floor(sub / (d.cols || 1)) * ch;
      g.clearRect(0, 0, tile, tile); g.drawImage(im, sx, sy, cw, ch, 0, 0, tile, tile);
      const px = g.getImageData(0, 0, tile, tile).data;
      let lmax = 1e-3;
      for (let i = 0; i < px.length; i += 4) if (px[i + 3] > 8) lmax = Math.max(lmax, 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]);
      const fx = frame % C, fy = Math.floor(frame / C), ox = fx * tile, oy = (C - 1 - fy) * tile;
      for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) {
        const si = (y * tile + x) * 4, di = ((oy + (tile - 1 - y)) * N + ox + x) * 4; // image rows top-down, data bottom-up
        const lum = (0.2126 * px[si] + 0.7152 * px[si + 1] + 0.0722 * px[si + 2]) / lmax;
        const v = mode === 'flash' ? Math.min(1, lum) : Math.min(1, 0.35 + 0.65 * lum);
        data[di] = data[di + 1] = data[di + 2] = v * 255; data[di + 3] = px[si + 3];
      }
    };
    await Promise.all([put(12, 'muzzle_flash', 0, 'flash'), put(9, 'droplet', 0, 'shade')]);
    atlas.needsUpdate = true;
    console.log('[fx] library sprites overlaid on the particle atlas');
  }

  /**
   * Lamp halos: soft additive glow billboards on light fixtures (defs with `halo: { size, k, offset }`), so a lamp reads
   * as a glowing source through the haze instead of a hard emissive shape that aliases into a glyph at distance.
   * Each follows its light's live intensity (flicker, power surge, dead lamps stay dark) and zone visibility.
   */
  initHalos() {
    const defs = (this.game.lights?.defs || []).filter((d) => d.halo);
    if (!defs.length) return;
    this.halo = new SpriteSystem(this.game.scene, { max: defs.length, blending: THREE.AdditiveBlending, atlas: this.particleAtlas, soft: 0.25, name: 'fx_halos', lit: false });
    this.halos = defs.map((d) => {
      const o = d.halo.offset || [0, 0, 0];
      const p = this.halo.spawn({ pos: d.pos.clone().add(_v.set(o[0], o[1], o[2])), size0: d.halo.size || 1, life: 1e12, frame: 11, color: [0, 0, 0], alpha: 1, fadeIn: 0.001, rot: 0, drag: 0 });
      return { d, p, o, ref: Math.max(1e-3, d.powerIntensity ?? d.baseIntensity ?? d.intensity), k: d.halo.k ?? 0.5, c: new THREE.Color(d.color) };
    });
  }

  updateHalos(visibleZones) {
    if (!this.halos) return;
    for (const h of this.halos) {
      const vis = !visibleZones || !h.d.zone || visibleZones.has(h.d.zone);
      const v = vis ? Math.min(1.6, h.d.current / h.ref) * h.k : 0;
      h.p.r = h.c.r * v; h.p.g = h.c.g * v; h.p.b = h.c.b * v;
      h.p.x = h.d.pos.x + h.o[0]; h.p.y = h.d.pos.y + h.o[1]; h.p.z = h.d.pos.z + h.o[2]; // moving lamps (crane trolley)
    }
  }

  /**
   * Vitae spine glow: a soft additive card over each lit cell. The cells stay near display range so they read
   * saturated cyan through ACES (driven bright they bleach white and only bloom gave them colour); these cards give
   * back the halo, and stay saturated because they never get bright. Each follows its cell's apex vertex through the
   * skin (rigid one-bone weights), so bends, recoil and the death fall carry them.
   */
  initSpineGlow() {
    let mesh = null;
    this.game.player.avatar.model.traverse((o) => { if (o.isSkinnedMesh && /SpineCells/.test(o.name)) mesh = o; });
    if (!mesh) return;
    const pos = mesh.geometry.attributes.position, col = mesh.geometry.attributes.color;
    const idx = new Array(10).fill(-1), bz = new Array(10).fill(Infinity);
    for (let i = 0; i < pos.count; i++) { // Mask A = (k + 0.5) / 10; the apex sits furthest back (-z)
      const k = Math.round(col.getW(i) * 10 - 0.5);
      if (k >= 0 && k < 10 && pos.getZ(i) < bz[k]) { bz[k] = pos.getZ(i); idx[k] = i; }
    }
    if (idx.includes(-1)) return;
    const sys = new SpriteSystem(this.game.scene, { max: 10, blending: THREE.AdditiveBlending, atlas: this.particleAtlas, soft: 0.025, name: 'fx_spine_glow', lit: false });
    const ps = idx.map(() => sys.spawn({ pos: _v.set(0, -100, 0), size0: 0.1, life: 1e12, frame: 11, color: [0, 0, 0], alpha: 1, fadeIn: 0.001, rot: 0, drag: 0 }));
    this.spineGlow = { mesh, idx, sys, ps, gain: 0.7, col: RECIPES.SpineLight.color };
  }

  updateSpineGlow(camPos) {
    const sg = this.spineGlow, m = this.game.materials, h = m.spineHealth.value, t = this.time;
    let vis = true;
    for (let o = sg.mesh; o; o = o.parent) if (!o.visible) { vis = false; break; }
    const low = h < 0.31;
    // red has ~a fifth of cyan's luminance: the cards carry the low-health glow (saturated, the cells can't be pushed)
    const k0 = sg.gain * (low ? 2.2 : 1) * (1 + Math.sin(t * 23) * 0.04) * (1 + m.spinePulse.value * (Math.sin(t * 9) * 0.5 + 0.5));
    const c = low ? SPINE_LOW : sg.col, cr = c.r, cg = c.g, cb = c.b;
    const pos = sg.mesh.geometry.attributes.position;
    // the mixer posed the bones this tick but world matrices refresh only at render: bring them current, or the cards
    // trail the cells by a frame (7 cm at a run)
    if (vis) (this.game.player.root || sg.mesh).updateMatrixWorld(true);
    for (let k = 0; k < 10; k++) {
      const p = sg.ps[k], i = sg.idx[k];
      _v.fromBufferAttribute(pos, i);
      sg.mesh.applyBoneTransform(i, _v);
      _v.applyMatrix4(sg.mesh.matrixWorld);
      // lift the card 3.5 cm toward the eye so the dome and the bezel don't swallow its core
      _v2.copy(camPos).sub(_v); const d = Math.max(1e-3, _v2.length());
      p.x = _v.x + _v2.x * (0.035 / d); p.y = _v.y + _v2.y * (0.035 / d); p.z = _v.z + _v2.z * (0.035 / d);
      const v = vis && (k + 0.5) / 10 < h - 0.001 ? k0 : 0;
      p.r = cr * v; p.g = cg * v; p.b = cb * v;
    }
  }

  /** Called once the level exists: set up ambient emitters (leaks, steam, dust). */
  initLevel(level) {
    this.initHalos();
    const ph = this.game.physics;
    for (const lk of level.layout.leaks || []) {
      const p = new THREE.Vector3(...lk.pos);
      const hit = ph.raycast(p.clone().add(new THREE.Vector3(0, -0.05, 0)), new THREE.Vector3(0, -1, 0), 30, G.WORLD);
      const floorY = hit ? hit.point.y : p.y - 3;
      this.emitters.push({ type: 'drip', pos: p, floorY, rate: lk.rate || 2, acc: Math.random(), zone: level.zoneAt(p) });
      // wet stain on the ceiling around the leak, and a standing puddle below it
      const up = ph.raycast(p.clone().add(new THREE.Vector3(0, -0.3, 0)), new THREE.Vector3(0, 1, 0), 3, G.WORLD);
      if (up) this.decals.add(up.point, up.normal, { decal: 'leak_streak', size: 0.7 + Math.random() * 0.4, opacity: 0.7, rough: 0.08, tint: [0.25, 0.27, 0.26], mtint: [0.55, 0.6, 0.58], kind: 'water' });
      if (hit) {
        const r = 0.55 + Math.min(1.2, (lk.rate || 2) * 0.22);
        this.puddles.push({ x: hit.point.x, y: hit.point.y, z: hit.point.z, r });
        // two overlapping pool shapes with absolute dark-water colour: glossy, SSR picks up the lights
        this.decals.add(hit.point, hit.normal, { decal: 'blood_pool', size: r * 2.1, opacity: 0.8, rough: 0.03, mtint: [0.018, 0.021, 0.02], kind: 'puddle' });
        this.decals.add(hit.point.clone().add(new THREE.Vector3(rand(-0.3, 0.3), 0, rand(-0.3, 0.3))), hit.normal, { decal: 'blood_pool', size: r * 1.5, opacity: 0.55, rough: 0.05, mtint: [0.02, 0.023, 0.022], kind: 'puddle' });
      }
    }
    for (const [id, m] of level.machines) {
      if (!/steam_pipe_manifold/.test(m.def.piece)) continue;
      const emits = [];
      m.object.traverse((o) => { if (/^steam_emitter/.test(o.name)) emits.push(o); });
      if (!emits.length) emits.push(m.object);
      for (const e of emits) this.emitters.push({ type: 'steam', obj: e, rate: 14, acc: 0, zone: level.zoneAt(e.getWorldPosition(new THREE.Vector3())), burst: 0 });
    }
    // layout steam leaks (corridor pipe joints, trench mains under the grating) hiss: a positional loop that swells
    // with each gust (started once the audio engine is up)
    for (const lk of level.layout.steam || []) {
      const pos = new THREE.Vector3(...lk.pos);
      this.emitters.push({ type: 'steam', pos, dir: new THREE.Vector3(...(lk.dir || [0, 1, 0])).normalize(), rate: lk.rate || 10, acc: 0, zone: lk.zone || level.zoneAt(pos),
        speed: lk.speed ?? 1, size: lk.size ?? 1, alpha: lk.alpha ?? 0.2, snd: lk.sound !== false, sndVol: lk.volume ?? 1 });
    }
    // shorted breakers and junction boxes: irregular arcing (a strike, sometimes a stutter of two or three)
    for (const s of level.layout.sparks || []) {
      const pos = new THREE.Vector3(...s.pos);
      this.emitters.push({ type: 'arc', pos, n: s.normal || null, interval: s.interval || [3, 9], next: rand(0.5, 3), seq: 0, rate: 0, acc: 0, k: s.k ?? 0.8, zone: s.zone || level.zoneAt(pos) });
    }
    const cru = [...level.machines.values()].find((m) => /crucible/.test(m.def.piece));
    if (cru) {
      // embers rise from the molten surface (crucible_melt) of the hanging ladle
      const melt = cru.object.getObjectByName('crucible_melt');
      const mp = melt ? melt.getWorldPosition(new THREE.Vector3()) : cru.object.position.clone().add(new THREE.Vector3(0, -3, 0));
      this.emitters.push({ type: 'embers', pos: mp.clone().add(new THREE.Vector3(0, 0.3, 0)), rate: 7, acc: 0, zone: level.zoneAt(mp) || 'hall' });
      // heat haze off the melt: warm-lit steam columns
      this.emitters.push({ type: 'wisp', pos: mp.clone().add(new THREE.Vector3(0, 0.2, 0)), rate: 0.9, acc: 0, size: 3.2, spread: 1.2, alpha: 0.22, color: [0.9, 0.82, 0.75], zone: level.zoneAt(mp) || 'hall' });
    }
    for (const w of level.layout.wisps || []) this.emitters.push({ type: 'wisp', pos: new THREE.Vector3(...w.pos), rate: w.rate || 0.5, acc: Math.random(), size: w.size || 1.6, spread: w.spread ?? 0.3, alpha: w.alpha ?? 0.28, color: w.color, unlit: w.unlit, zone: w.zone || level.zoneAt(new THREE.Vector3(...w.pos)) });
    // pre-placed decals
    for (const d of level.layout.decals || []) this.placeLayoutDecal(d);
    this.decals.lockStatic();
  }

  placeLayoutDecal(d) {
    const n = new THREE.Vector3(...(d.normal || [0, 1, 0]));
    const p = new THREE.Vector3(...d.pos);
    const name = d.name || '';
    const BLOOD = [0.11, 0.012, 0.008];
    // library blood albedo is physically dark (linear red ~0.06-0.1): on charcoal steel it vanished, so the set
    // dressing gets a brighter, more saturated red and a tacky sheen that catches the lamps and the suit light
    const OLD = [1.9, 1.3, 1.25];
    let o;
    if (/^stencil/.test(name)) { if (!this.decals.lib || !this.decals.has(name)) return; o = { decal: name, rough: 0.6, kind: 'paint', opacity: 0.88, rot: d.rot ?? 0 }; }
    else if (/blood_smear|blood_drag/.test(name)) o = { decal: 'blood_smear', tint: BLOOD, mtint: OLD, rough: 0.24, kind: 'blood_old' };
    else if (/blood_splat/.test(name)) o = { decal: 'blood_splat', tint: BLOOD, mtint: OLD, rough: 0.22, kind: 'blood_old' };
    else if (/blood_drip/.test(name)) o = { decal: 'blood_drip', tint: BLOOD, mtint: OLD, rough: 0.2, kind: 'blood_old', rot: d.rot ?? 0 };
    else if (/handprint/.test(name)) o = { decal: 'blood_handprint', tint: BLOOD, mtint: OLD, rough: 0.24, kind: 'blood_old' };
    else if (/blood_boot/.test(name)) { if (!this.decals.lib || !this.decals.has(name)) return; o = { decal: name, tint: BLOOD, mtint: OLD, rough: 0.26, kind: 'blood_old', rot: d.rot ?? 0 }; }
    else if (/paper/.test(name)) { if (!this.decals.lib || !this.decals.has(name)) return; o = { decal: name, rough: 0.82, kind: 'paper', mtint: [0.82, 0.8, 0.76], opacity: d.opacity ?? 0.97, rot: d.rot ?? 0 }; }
    else if (/blood_pool/.test(name)) o = { decal: 'blood_pool', tint: [0.07, 0.008, 0.005], mtint: [1.15, 0.85, 0.8], rough: 0.1, kind: 'blood_old' }; // dark, glossy: brighter read as red paint under the lamps
    else if (/leak_streak|rust/.test(name)) o = { decal: 'leak_streak', tint: [0.16, 0.08, 0.04], rough: 0.4, kind: 'rust', opacity: 0.85, rot: d.rot ?? 0 };
    else if (/scorch/.test(name)) o = { decal: 'scorch', tint: [0.02, 0.02, 0.018], rough: 0.9, kind: 'scorch' };
    else if (/oil|stain/.test(name)) o = { decal: 'grime', tint: [0.03, 0.03, 0.025], mtint: [0.8, 0.8, 0.78], rough: 0.15, kind: 'oil' };
    else if (/grime/.test(name)) o = { decal: 'grime', tint: [0.04, 0.038, 0.032], mtint: [0.9, 0.88, 0.84], rough: 0.85, kind: 'grime', opacity: 0.8 };
    else return; // stencils come from the texture library when available
    // an exact library name (blood_smear_1, stencil_c7...) beats a random variant of the family
    if (this.decals.lib && this.decals.lib.frames[name] !== undefined) o.decal = name;
    // floor blood sits under the bright overhead fixtures and on light deck plate: the wall lift reads neon there
    if (o.kind === 'blood_old' && Math.abs(n.y) > 0.7 && !/pool/.test(name)) { o.mtint = [1.15, 0.82, 0.78]; o.rough = 0.22; }
    // snap onto the real surface (kit panels are not exactly at the layout's nominal wall plane)
    const hit = this.game.physics.raycast(_v.copy(p).addScaledVector(n, 0.7), _v2.copy(n).negate(), 1.6, G.WORLD);
    let at = hit ? hit.point.clone() : p, nn = hit && hit.normal.dot(n) > 0.5 ? hit.normal.clone() : n;
    // ...and then onto the rendered relief: __col meshes are simplified hulls, the visible panel can sit 10-30 cm
    // behind them (recessed bays) or in front (ribs). The box is centred on the visible surface and deep enough to
    // wrap the local relief; its end fade keeps it off anything further away.
    let depth = null;
    const root = this.game.level && this.game.level.root;
    if (root) {
      const rc = this._rc || (this._rc = new THREE.Raycaster());
      rc.set(_v.copy(p).addScaledVector(n, 0.7), _v2.copy(n).negate()); rc.near = 0; rc.far = 1.6;
      const vis = rc.intersectObject(root, true).find((h) => h.object.isMesh && h.object.visible && !h.object.userData.isCollider
        && !(h.object.material && h.object.material.transparent) && h.face);
      if (vis) {
        const fn = h2n(vis);
        if (fn.dot(n) > 0.35) { at = vis.point.clone(); nn = fn.dot(n) > 0.9 ? fn : n; }
        depth = Math.abs(n.y) > 0.7 ? 0.22 : 0.34;
      }
    }
    this.decals.add(at, nn, { size: d.size || 1, rot: d.rot ?? Math.random() * Math.PI * 2, opacity: d.opacity ?? 0.92, depth, ...o });
  }

  floorBelow(p, max = 6) {
    const hit = this.game.physics.raycast(_v.copy(p).add(_v2.set(0, 0.05, 0)), new THREE.Vector3(0, -1, 0), max, G.WORLD);
    return hit ? hit.point.y : p.y - max;
  }

  /** Electrical arc at a shorted fixture or breaker: a blue-white strike, a spray of white-hot sparks that cool to
   *  orange as they fall and skitter on the deck, and a short cool flash on the surroundings. `o.at` offsets the
   *  arc point from pos (world metres), `o.n` throws the spray off a wall (its normal), `o.k` scales the count.
   *  Returns the arc point. */
  arcSparks(pos, o = {}) {
    const p = pos.clone();
    if (o.at) p.add(_v.set(o.at[0], o.at[1], o.at[2]));
    const nrm = o.n ? _v2.set(o.n[0], o.n[1], o.n[2]).clone() : null;
    // probe from just under the arc point: it sits against the fixture's own collider
    const floorY = this.floorBelow(_v.copy(p).setY(p.y - 0.3), 8);
    const n = Math.round(rand(9, 18) * (o.k ?? 1));
    for (let i = 0; i < n; i++) {
      // fast streaks (1-px lines need length to read: 10-25 cm while they fly, shrinking as they slow and fall)
      const v = new THREE.Vector3(rand(-1, 1), rand(-1, 0.45), rand(-1, 1)).normalize().multiplyScalar(rand(2.2, 6.5));
      if (nrm) v.addScaledVector(nrm, rand(1.0, 3.0));
      this.streaks.spawn({ pos: p, vel: v, life: rand(0.45, 1.3), len: 0.032, maxLen: 0.25, color: [14, 10.5, 6.5], grav: 9.8, drag: 0.6, floorY, bounce: 0.32, cool: 1.1 });
    }
    // a few slow, heavy globules of molten metal drop almost straight down and bounce
    for (let i = 0; i < 2; i++) this.streaks.spawn({ pos: p, vel: new THREE.Vector3(rand(-0.3, 0.3), rand(-0.5, 0.2), rand(-0.3, 0.3)), life: rand(1.0, 1.6), len: 0.03, maxLen: 0.06, color: [10, 5, 1.5], grav: 9.8, drag: 0.1, floorY, bounce: 0.25, cool: 0.9 });
    this.add.spawn({ pos: p, size0: 0.1, size1: 0.16, life: 0.045, frame: 12, color: [8, 9, 11], fadeIn: 0.001, rot: Math.random() * 6 });
    this.add.spawn({ pos: p, size0: 0.4, size1: 0.55, life: 0.09, frame: 11, color: [0.8, 0.9, 1.2], fadeIn: 0.001 });
    // the flash light stands off the surface (a point light 5 cm from a panel blows a hot disc onto it)
    this.flash(_v.copy(p).addScaledVector(nrm || _v2.set(0, -1, 0), 0.35), [0.7, 0.8, 1.0], 4, 0.07);
    return p;
  }

  // ---------------------------------------------------------------- combat FX
  muzzleFlash(pos, dir) {
    this.muzzleT = 0.06;
    this.muzzleLight.position.copy(pos).addScaledVector(dir, 0.15);
    // the star only reads as a star looking down the bore; side-on it collapses into a short forward plume
    // (a stretched glow sprite rotated onto the barrel axis's screen-space direction)
    const cam = this.game.camera;
    let facing = 1, rot = 0, sideLen = 0;
    if (cam) {
      const cp = cam.getWorldPosition(new THREE.Vector3());
      facing = Math.abs(pos.clone().sub(cp).normalize().dot(dir));
      const a = pos.clone().project(cam), b = pos.clone().addScaledVector(dir, 0.3).project(cam);
      const sx = (b.x - a.x) * cam.aspect, sy = b.y - a.y;
      rot = Math.atan2(sy, sx) - Math.PI / 2;
      sideLen = Math.sqrt(Math.max(0, 1 - facing * facing));
    }
    const fs = 0.3 + 0.7 * facing;
    this.add.spawn({ pos: pos.clone().addScaledVector(dir, 0.07), size0: 0.24 * fs, size1: 0.34 * fs, life: 0.045, frame: 12, color: [9 * fs, 6.5 * fs, 3.8 * fs], fadeIn: 0.001, rot: Math.random() * 6 });
    this.add.spawn({ pos: pos.clone().addScaledVector(dir, 0.05), size0: 0.3 + 0.1 * facing, size1: 0.36 + 0.12 * facing, life: 0.06, frame: 11, color: [1.6, 1.0, 0.55], fadeIn: 0.001 });
    if (sideLen > 0.25) {
      const len = 0.34 * sideLen;
      this.add.spawn({ pos: pos.clone().addScaledVector(dir, 0.04 + len * 0.45), size0: 0.075, size1: 0.1, stretch: Math.max(1, len / 0.075), life: 0.04, frame: 11, color: [7, 4.2, 1.8], fadeIn: 0.001, rot });
      this.add.spawn({ pos: pos.clone().addScaledVector(dir, 0.03 + len * 0.25), size0: 0.035, size1: 0.05, stretch: Math.max(1, len * 0.6 / 0.035), life: 0.03, frame: 11, color: [10, 8, 5.5], fadeIn: 0.001, rot });
    }
    // no smoke puffs: the driver is electromagnetic, and the flipbook puffs read as cotton balls at this scale. A thin
    // curl of heat haze off the coil (soft procedural sprite, not the billow sim) is all that stays.
    this.alpha.spawn({ pos: pos.clone().addScaledVector(dir, 0.1), vel: dir.clone().multiplyScalar(0.5).add(new THREE.Vector3(0, 0.35, 0)), size0: 0.04, size1: 0.28, life: 0.9, frame: (Math.random() * 8) | 0, color: [0.32, 0.32, 0.32], alpha: 0.07, drag: 2.0, buoy: 0.3, turb: 0.5, phase: 0.2, fadeIn: 0.12 });
    for (let i = 0; i < 5; i++) this.streaks.spawn({ pos, vel: dir.clone().multiplyScalar(rand(4, 9)).add(new THREE.Vector3(rand(-1.5, 1.5), rand(-1, 1.5), rand(-1.5, 1.5))), life: rand(0.08, 0.2), len: 0.02, color: [10, 6, 2], grav: 4, cool: 1.2 });
  }

  tracer(from, to) {
    const dir = to.clone().sub(from); const L = dir.length(); dir.normalize();
    const speed = 260;
    this.streaks.spawn({ pos: from.clone().addScaledVector(dir, 0.3), vel: dir.clone().multiplyScalar(speed), life: Math.max(0.02, (L - 0.3) / speed), len: 0.012, maxLen: 2.2, color: [7, 5, 2.6], grav: 0, drag: 0, cool: 0.3 });
  }

  impactMetal(point, normal, dir, { strength = 1, rivet = true, decal = true } = {}) {
    const refl = dir.clone().reflect(normal).normalize();
    const floorY = this.floorBelow(point, 8);
    const n = Math.round((14 + Math.random() * 12) * strength);
    for (let i = 0; i < n; i++) {
      const v = refl.clone().multiplyScalar(rand(0.3, 1)).add(new THREE.Vector3(rand(-1, 1), rand(-0.6, 1), rand(-1, 1)).multiplyScalar(0.7)).add(normal.clone().multiplyScalar(0.4)).normalize().multiplyScalar(rand(2.5, 9));
      this.streaks.spawn({ pos: point.clone().addScaledVector(normal, 0.01), vel: v, life: rand(0.2, 0.85), len: 0.022, color: [12, 6.5, 1.8], grav: 9.8, drag: 0.6, floorY, bounce: 0.35, cool: 1.05 });
    }
    this.add.spawn({ pos: point.clone().addScaledVector(normal, 0.03), size0: 0.22, size1: 0.3, life: 0.07, frame: 12, color: [6, 4, 2], fadeIn: 0.001 });
    this.add.spawn({ pos: point.clone().addScaledVector(normal, 0.03), size0: 0.4, size1: 0.6, life: 0.12, frame: 11, color: [1.4, 0.75, 0.3], fadeIn: 0.001 });
    for (let i = 0; i < 3; i++) this.puff({ pos: point.clone().addScaledVector(normal, 0.05), vel: normal.clone().multiplyScalar(rand(0.4, 1.3)).add(new THREE.Vector3(rand(-0.3, 0.3), rand(0, 0.3), rand(-0.3, 0.3))), size0: 0.08, size1: rand(0.5, 0.8), life: rand(1.2, 2.2), color: [0.5, 0.5, 0.48], alpha: 0.35, drag: 2.5, buoy: 0.15, turb: 0.3, phase: 0.3, rotV: rand(-0.5, 0.5) });
    if (rivet) this.rivets.add(point, normal);
    if (decal) this.decals.add(point, normal, { decal: 'impact_metal', size: rand(0.09, 0.14), tint: [0.03, 0.028, 0.025], rough: 0.7, kind: 'impact' });
    // brief warm light at impact
    this.flash(point.clone().addScaledVector(normal, 0.1), [1, 0.6, 0.25], 6, 0.07);
  }

  flash(pos, color, intensity, dur) {
    this.impactLight.position.copy(pos); this.impactLight.color.setRGB(color[0], color[1], color[2]);
    this.impactBase = intensity; this.impactT = dur; this.impactDur = dur;
  }

  blood(point, dir, normal, { amount = 1, color = null, splatter = true } = {}) {
    const C = color || [0.2, 0.018, 0.012];
    const floorY = this.floorBelow(point, 4);
    const n = Math.round(24 * amount);
    for (let i = 0; i < n; i++) {
      const v = dir.clone().multiplyScalar(rand(0.5, 3.5)).add(normal.clone().multiplyScalar(rand(0.5, 2.5))).add(new THREE.Vector3(rand(-1.2, 1.2), rand(-0.3, 1.6), rand(-1.2, 1.2)));
      const s = rand(0.008, 0.028);
      this.alpha.spawn({ pos: point, vel: v, size0: s, size1: s * 0.8, stretch: 1.6, life: rand(0.5, 1.1), frame: 9, color: C, alpha: 0.95, drag: 0.4, grav: 9.8, phase: 0.1, floorY, fadeIn: 0.01,
        onFloor: Math.random() < 0.12 ? (p) => this.decals.add(new THREE.Vector3(p.x, floorY, p.z), new THREE.Vector3(0, 1, 0), { decal: 'blood_splat', size: rand(0.07, 0.18), tint: C.map((c) => c * 0.6), mtint: rel(C), rough: 0.12, kind: 'blood' }) : null });
    }
    for (let i = 0; i < 2 + amount; i++) this.alpha.spawn({ pos: point, vel: dir.clone().multiplyScalar(rand(0.6, 1.6)).add(normal.clone().multiplyScalar(0.4)), size0: 0.08, size1: rand(0.35, 0.6), life: rand(0.5, 0.9), frame: 10, color: C.map((c) => c * 1.6), alpha: 0.5, drag: 3.5, grav: 0.5, phase: 0.45 });
    if (!splatter) return;
    // splat on wall behind and on floor
    const ph = this.game.physics;
    const back = ph.raycast(point.clone().addScaledVector(dir, 0.05), dir, 2.6, G.WORLD);
    if (back) {
      const wall = Math.abs(back.normal.y) < 0.5;
      this.decals.add(back.point, back.normal, { decal: 'blood_splat', size: rand(0.5, 1.0) * Math.min(1.5, amount), tint: C.map((c) => c * 0.55), mtint: rel(C), rough: 0.1, kind: 'blood' });
      // heavy hits leave runs dripping down vertical surfaces
      if (wall && amount > 0.8 && Math.random() < 0.6) this.decals.add(back.point.clone().add(new THREE.Vector3(0, -0.35, 0)), back.normal, { decal: 'blood_drip', size: rand(0.35, 0.6), rot: 0, tint: C.map((c) => c * 0.5), mtint: rel(C), rough: 0.12, kind: 'blood' });
    }
    const down = ph.raycast(point, new THREE.Vector3(rand(-0.3, 0.3), -1, rand(-0.3, 0.3)).normalize(), 4, G.WORLD);
    if (down && Math.random() < 0.8) this.decals.add(down.point, down.normal, { decal: Math.random() < 0.35 ? 'blood_smear' : 'blood_splat', size: rand(0.4, 0.9) * Math.min(1.5, amount), tint: C.map((c) => c * 0.5), mtint: rel(C), rough: 0.1, kind: 'blood' });
  }

  bloodPool(point, size = 1.2, color = null, grow = 0) {
    const C = color || [0.11, 0.01, 0.007];
    return this.decals.add(point, new THREE.Vector3(0, 1, 0), { decal: 'blood_pool', size, tint: C, mtint: rel(C), rough: 0.06, kind: 'blood', grow });
  }

  /** A billowing smoke/steam/dust puff: flipbook sim when loaded, procedural puff frames otherwise. */
  puff(o) {
    if (this.flipbooks) return this.smoke.spawn({ ...o, size0: Math.max(o.size0 || 0, (o.size1 || 0.5) * 0.45), alpha: (o.alpha ?? 0.3) * 1.25, anim: true, frame: 0, fadeIn: o.fadeIn ?? 0.06 });
    return this.alpha.spawn({ ...o, frame: (Math.random() * 8) | 0 });
  }

  /** A rising steam wisp column (base at pos), e.g. heat off the crucible or the abyss. */
  wispAt(pos, size = 1.6, o = {}) {
    if (!this.flipbooks) return null;
    return this.wisp.spawn({ pos: pos.clone().add(_v2.set(rand(-0.1, 0.1), size * 0.36, rand(-0.1, 0.1))), vel: new THREE.Vector3(rand(-0.05, 0.05), rand(0.08, 0.22), rand(-0.05, 0.05)),
      size0: size * 0.9, size1: size * 1.15, rot: rand(-0.12, 0.12), rotV: 0, life: rand(4, 6.5), color: o.color || [0.75, 0.78, 0.77], alpha: o.alpha ?? 0.3, drag: 0.2, turb: 0.06, phase: 0.5, anim: true, fadeIn: 0.5, lit: !o.unlit });
  }

  dustPuff(point, normal, n = 4, color = [0.45, 0.44, 0.42]) {
    for (let i = 0; i < n; i++) this.puff({ pos: point.clone().addScaledVector(normal, 0.08), vel: normal.clone().multiplyScalar(rand(0.3, 1.2)).add(new THREE.Vector3(rand(-0.6, 0.6), rand(0, 0.3), rand(-0.6, 0.6))), size0: 0.12, size1: rand(0.6, 1.1), life: rand(1.4, 2.6), color, alpha: 0.3, drag: 2.2, buoy: 0.08, turb: 0.25, phase: 0.3, rotV: rand(-0.4, 0.4) });
  }

  steamBurst(pos, dir, strength = 1) {
    for (let i = 0; i < (this.flipbooks ? 9 : 20) * strength; i++) this.puff({ pos, vel: dir.clone().multiplyScalar(rand(2, 6)).add(new THREE.Vector3(rand(-0.6, 0.6), rand(-0.3, 0.6), rand(-0.6, 0.6))), size0: 0.1, size1: rand(0.9, 1.8), life: rand(1.5, 3), color: [0.8, 0.82, 0.82], alpha: 0.28, drag: 1.6, buoy: 0.5, turb: 0.6, phase: 0.45, rotV: rand(-0.5, 0.5) });
  }

  // ---------------------------------------------------------------- per frame
  update(dt, camera, visibleZones) {
    this.time += dt;
    const camPos = camera.getWorldPosition(new THREE.Vector3());
    // lights for particle shading
    const lm = this.game.lights;
    const pool = lm ? [...lm.pool.spotShadow, ...lm.pool.spotVol, ...lm.pool.spot, ...lm.pool.pointVol, ...lm.pool.point] : [];
    const pl = this.game.player;
    if (pl && pl.flashlight) pool.push(pl.flashlight);
    pool.push(this.muzzleLight);
    pool.push(this.impactLight);
    this.sampler.gather(pool);
    // muzzle & impact light decay
    this.muzzleT = Math.max(0, this.muzzleT - dt);
    this.muzzleLight.intensity = this.muzzleT > 0 ? 70 * (this.muzzleT / 0.06) : 0;
    this.impactT = Math.max(0, this.impactT - dt); this.impactLight.intensity = this.impactT > 0 ? this.impactBase * (this.impactT / this.impactDur) : 0;
    // emitters
    for (const e of this.emitters) {
      if (visibleZones && e.zone && !visibleZones.has(e.zone)) continue;
      e.acc += dt * e.rate;
      if (e.type === 'drip') {
        while (e.acc >= 1) {
          e.acc -= 1 + (Math.random() - 0.5) * 0.6;
          const p = e.pos.clone().add(new THREE.Vector3(rand(-0.04, 0.04), -0.02, rand(-0.04, 0.04)));
          this.alpha.spawn({ pos: p, vel: new THREE.Vector3(0, -0.4, 0), size0: 0.012, size1: 0.012, stretch: 2.6, life: 4, frame: 9, color: [0.55, 0.6, 0.6], alpha: 0.85, drag: 0.05, grav: 9.8, phase: 0.6, floorY: e.floorY, fadeIn: 0.05, rot: 0,
            onFloor: (q) => this.splash(new THREE.Vector3(q.x, e.floorY + 0.01, q.z)) });
        }
      } else if (e.type === 'steam') {
        const pos = e.obj ? e.obj.getWorldPosition(new THREE.Vector3()) : e.pos;
        const dir = e.obj ? (e.obj.isMesh ? new THREE.Vector3(0, 1, 0).applyQuaternion(e.obj.getWorldQuaternion(_q)) : e.obj.getWorldDirection(new THREE.Vector3())) : e.dir; // emitter empties: local +Z
        // intermittent gusts
        const gust = 0.5 + 0.5 * Math.max(0, Math.sin(this.time * 0.7 + pos.x)) ** 4;
        const sp = e.speed ?? 1, sz = e.size ?? 1;
        while (e.acc >= 1) {
          e.acc -= (this.flipbooks ? 2.2 : 1) / (0.4 + gust);
          this.puff({ pos: pos.clone().add(new THREE.Vector3(rand(-0.03, 0.03), rand(-0.03, 0.03), rand(-0.03, 0.03))), vel: dir.clone().multiplyScalar(rand(1.5, 3.2) * (0.6 + gust) * sp).add(new THREE.Vector3(rand(-0.25, 0.25), 0, rand(-0.25, 0.25))), size0: 0.06 * sz, size1: rand(0.9, 1.7) * sz, life: rand(2.2, 3.8), color: [0.78, 0.8, 0.8], alpha: e.alpha ?? 0.2, drag: 1.1, buoy: 0.35, turb: 0.5, phase: 0.45, rotV: rand(-0.35, 0.35), fadeIn: 0.15 });
        }
        if (e.snd) {
          const S = this.game.sound;
          if (!e.sndH && S && S.a && S.a.ready) e.sndH = S.loop('amb_steam_loop', pos, { refDistance: 1.5, maxDistance: 25, volume: 0.01 });
          if (e.sndH && !e.sndH.isNull) e.sndH.setVolume(e.sndVol * (0.45 + 0.75 * gust), 0.3);
        }
      } else if (e.type === 'arc') {
        e.next -= dt;
        if (e.next <= 0) {
          const first = e.seq === 0;
          if (first) e.seq = 1 + ((Math.random() * 3) | 0);
          const p = this.arcSparks(e.pos, { n: e.n, k: e.k });
          if (first && this.game.sound && p.distanceToSquared(camPos) < 30 * 30) this.game.sound.play('spark', { position: p, refDistance: 2.5, maxDistance: 30 });
          e.seq--;
          e.next = e.seq > 0 ? rand(0.06, 0.2) : rand(e.interval[0], e.interval[1]);
        }
      } else if (e.type === 'wisp') {
        while (e.acc >= 1) { e.acc -= 1; this.wispAt(e.pos.clone().add(_v.set(rand(-e.spread, e.spread), 0, rand(-e.spread, e.spread))), e.size * rand(0.8, 1.2), { alpha: e.alpha, color: e.color, unlit: e.unlit }); }
      } else if (e.type === 'embers') {
        while (e.acc >= 1) {
          e.acc -= 1;
          this.add.spawn({ pos: e.pos.clone().add(new THREE.Vector3(rand(-1.2, 1.2), rand(0, 0.5), rand(-1.2, 1.2))), vel: new THREE.Vector3(rand(-0.2, 0.2), rand(0.6, 1.6), rand(-0.2, 0.2)), size0: 0.025, size1: 0.01, life: rand(2.5, 5), frame: 13, color: [6, 1.6, 0.3], alpha: 1, drag: 0.3, buoy: 0.15, turb: 1.2, cool: 0.9 });
        }
      }
    }
    // dust motes: keep ~260 in a box around the camera
    const want = 260, box = 5;
    while (this.moteState.length < want) {
      const p = this.motes.spawn({ pos: camPos.clone().add(new THREE.Vector3(rand(-box, box), rand(-2.5, 2.5), rand(-box, box))), size0: rand(0.0035, 0.009), life: 1e9, frame: 8, color: [0.5, 0.5, 0.47], alpha: 0.9, drag: 0, phase: 0.55, fadeIn: 1.5 });
      p.seed = Math.random() * 100; this.moteState.push(p);
    }
    for (const p of this.moteState) {
      const t = this.time * 0.12 + p.seed;
      p.vx = Math.sin(t * 1.7 + p.seed) * 0.04; p.vy = Math.sin(t * 1.3 + p.seed * 2) * 0.02 - 0.004; p.vz = Math.cos(t * 1.1 + p.seed * 3) * 0.04;
      // wrap
      if (p.x - camPos.x > box) p.x -= 2 * box; else if (p.x - camPos.x < -box) p.x += 2 * box;
      if (p.y - camPos.y > 2.5) p.y -= 5; else if (p.y - camPos.y < -2.5) p.y += 5;
      if (p.z - camPos.z > box) p.z -= 2 * box; else if (p.z - camPos.z < -box) p.z += 2 * box;
    }
    this.alpha.update(dt, camPos, this.sampler, this.time);
    this.add.update(dt, camPos, this.sampler, this.time);
    this.motes.update(dt, camPos, this.sampler, this.time);
    this.smoke.update(dt, camPos, this.sampler, this.time);
    this.wisp.update(dt, camPos, this.sampler, this.time);
    if (this.halo) { this.updateHalos(visibleZones); this.halo.update(dt, camPos, this.sampler, this.time); }
    if (!this.spineGlow && !this.spineGlowTried && this.game.player?.avatar?.model) { this.spineGlowTried = true; this.initSpineGlow(); }
    if (this.spineGlow) { this.updateSpineGlow(camPos); this.spineGlow.sys.update(dt, camPos, this.sampler, this.time); }
    this.streaks.update(dt);
    this.decals.update(dt);
    this.rivets.update(dt);
  }

  /** Water splash: drip impacts (strength ~0.3) and footsteps in puddles (0.6 walk .. 1 run). */
  splash(p, strength = 0.3) {
    const k = Math.max(0.2, strength), n = Math.round(3 + k * 9);
    for (let i = 0; i < n; i++) this.alpha.spawn({ pos: p, vel: new THREE.Vector3(rand(-0.6, 0.6) * k, rand(0.6, 1.6) * (0.6 + k * 0.6), rand(-0.6, 0.6) * k), size0: 0.006, size1: 0.004, life: rand(0.2, 0.45), frame: 9, color: [0.6, 0.65, 0.65], alpha: 0.8, grav: 9.8, drag: 0.2, phase: 0.6, floorY: p.y - 0.02, fadeIn: 0.01 });
    this.alpha.spawn({ pos: p.clone().add(new THREE.Vector3(0, 0.01, 0)), size0: 0.02, size1: 0.16 + k * 0.2, life: 0.45, frame: 14, color: [0.5, 0.55, 0.55], alpha: 0.35, phase: 0.6, fadeIn: 0.01 });
    if (strength < 0.5 && Math.random() < 0.5) this.game.sound.play('drip', { position: p, volume: 0.35 });
  }
}
