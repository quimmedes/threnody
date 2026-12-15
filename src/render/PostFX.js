// Cinematic post-processing pipeline (TSL / RenderPipeline).
// scene MRT (color, normal, velocity, metal/rough) -> GTAO -> volumetric scattering (low-res, blurred)
// -> SSR -> TRAA -> bloom + lens dirt -> exposure + ACES tonemap -> charcoal-green grade
// -> chromatic aberration -> vignette -> film grain + dither.
import * as THREE from 'three/webgpu';
import {
  pass, mrt, output, velocity, normalView, packNormalToRGB, unpackRGBToNormal, sample, screenUV, uniform,
  vec2, vec3, vec4, float, metalness, roughness, renderOutput, Fn, mix, smoothstep, dot, max, min, clamp, pow,
  screenCoordinate, interleavedGradientNoise, fract, time, length, texture, luminance, hash, frameId, exp, sqrt, step,
} from 'three/tsl';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { ssr } from 'three/addons/tsl/display/SSRNode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { gaussianBlur } from 'three/addons/tsl/display/GaussianBlurNode.js';
import { chromaticAberration } from 'three/addons/tsl/display/ChromaticAberrationNode.js';
import { LAYER_VOLUMETRIC } from './Volumetrics.js';

// ---- Transparency vs the scene pass's auxiliary targets -----------------------------------
// The normal / velocity / metal-rough targets do not blend by default, so every transparent draw (sprite, decal
// box, glass pane, laser) overwrote them across its whole quad, and AO, reflections and temporal AA then treated
// that quad as a solid surface: particles showed their rectangles. The pass gives those targets the material's
// own blending (see build) and transparent materials take this as `mrtNode`: a zero-alpha output writes nothing.
export const transparentMRT = mrt({ normal: vec4(0), velocity: vec4(0), metalrough: vec4(0) });

// ---- Grading ---------------------------------------------------------------------------
export const gradeParams = {
  exposure: uniform(0.8),
  contrast: uniform(1.18),
  toePow: uniform(1.4),      // shadow toe below the 0.25 knee (2 = old parabolic crush, 1 = linear)
  saturation: uniform(0.62),
  shadowTint: uniform(new THREE.Color(0.86, 1.0, 0.93)),
  highlightTint: uniform(new THREE.Color(0.99, 1.0, 1.02)),
  blackCrush: uniform(0.012),
  vignette: uniform(0.42),
  grain: uniform(0.045),
  ca: uniform(0.22),
  bloomStrength: uniform(0.16),
  lensDirt: uniform(0.3),
  damage: uniform(0.0),      // 0..1 red-edge pulse when hurt
  fade: uniform(1.0),        // global fade to black (0 = black)
  desatFX: uniform(0.0),     // extra desaturation (low health / death)
  cyanKeep: uniform(0.85),   // saturation kept on strongly cyan pixels (the Vitae spine and its bloom halo)
};

// Display-referred grade (input: sRGB-encoded, tonemapped 0..1)
const gradeFn = Fn(([c]) => {
  const p = gradeParams;
  const l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  // desaturate (stronger in shadows/mids, highlights stay a bit cleaner but neutral)
  const sat = p.saturation.mul(mix(float(0.85), float(1.0), smoothstep(0.55, 1.0, l))).mul(float(1).sub(p.desatFX));
  // red retention: blood, warning beacons and raw flesh keep their red through the bleak grade (a hue key on
  // r over max(g,b); orange slag/rust is only lightly caught)
  const red = smoothstep(0.25, 0.75, c.r.sub(max(c.g, c.b)).div(max(c.r, 0.001))).mul(smoothstep(0.01, 0.06, c.r)).mul(float(1).sub(p.desatFX));
  // cyan retention: the Vitae spine is the suit's one saturated read (health at a glance). ACES and the global
  // desaturation turned its cells and halo a pale grey-white; key on min(g,b) well above r so cold-white lamps,
  // blue-ish fog and the player's fill light (all chroma < 0.12 on this key) are untouched
  const cmax = max(max(c.g, c.b), 0.001);
  const cyan = smoothstep(0.2, 0.5, min(c.g, c.b).sub(c.r).div(cmax)).mul(smoothstep(0.03, 0.1, cmax)).mul(float(1).sub(p.desatFX));
  const keep = max(red.mul(0.75), cyan.mul(p.cyanKeep));
  let col = mix(vec3(l), c, mix(sat, max(sat, float(0.9)), keep));
  // split-tone: charcoal-green shadows, neutral-cold highlights
  const w = smoothstep(0.0, 0.62, l);
  col = col.mul(mix(mix(vec3(p.shadowTint), vec3(p.highlightTint), w), vec3(1.0), max(red.mul(0.6), cyan.mul(0.6))));
  // black crush + contrast S-curve around mid pivot
  col = max(col.sub(p.blackCrush), 0.0).div(float(1).sub(p.blackCrush));
  const pivot = float(0.42), knee = float(0.25);
  const s = col.sub(pivot).mul(p.contrast).add(pivot);
  // power toe under the knee, matched to the S-curve there: blacks stay deep (0.02 -> 0.006) but shadow
  // gradients survive (0.1 -> 0.06) instead of collapsing into one flat crush
  const sK = knee.sub(pivot).mul(p.contrast).add(pivot);
  col = mix(sK.mul(pow(col.div(knee), p.toePow)), s, step(knee, col));
  col = clamp(col, 0.0, 1.0);
  return col;
});

function makeLensDirtTexture(size = 512, seed = 7) {
  // Procedural lens dirt: smudges, specks and faint streaks (generated, not loaded).
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d');
  g.fillStyle = '#000'; g.fillRect(0, 0, size, size);
  let s = seed; const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  g.globalCompositeOperation = 'lighter';
  for (let i = 0; i < 26; i++) { // irregular smudges: random-walk clusters of faint blobs (no clean circles)
    let x = r() * size, y = r() * size; const n = 14 + Math.floor(r() * 26), base = 6 + r() * 26;
    for (let k = 0; k < n; k++) {
      x += (r() - 0.5) * base * 1.4; y += (r() - 0.5) * base * 1.4;
      const rad = base * (0.4 + r() * 0.9);
      const grd = g.createRadialGradient(x, y, 0, x, y, rad);
      const a = 0.006 + r() * 0.016; grd.addColorStop(0, `rgba(255,255,255,${a})`); grd.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = grd; g.beginPath(); g.arc(x, y, rad, 0, Math.PI * 2); g.fill();
    }
  }
  for (let i = 0; i < 400; i++) { // specks
    const x = r() * size, y = r() * size, rad = 0.5 + r() * 3.5;
    const grd = g.createRadialGradient(x, y, 0, x, y, rad);
    const a = 0.1 + r() * 0.35; grd.addColorStop(0, `rgba(255,255,255,${a})`); grd.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = grd; g.beginPath(); g.arc(x, y, rad, 0, Math.PI * 2); g.fill();
  }
  g.lineCap = 'round';
  for (let i = 0; i < 18; i++) { // wipe streaks
    g.strokeStyle = `rgba(255,255,255,${0.015 + r() * 0.03})`; g.lineWidth = 6 + r() * 20;
    g.beginPath(); const x = r() * size, y = r() * size; g.moveTo(x, y);
    g.quadraticCurveTo(x + (r() - 0.5) * 300, y + (r() - 0.5) * 300, x + (r() - 0.5) * 400, y + (r() - 0.5) * 400); g.stroke();
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.NoColorSpace; t.generateMipmaps = true;
  return t;
}

export class PostFX {
  constructor(renderer, scene, camera, opts = {}) {
    this.renderer = renderer; this.scene = scene; this.camera = camera;
    this.q = { ...renderer.userData.quality, ...(opts.quality || {}) };
    // debug: ?fx=-ao,-ssr,-vol,-traa,-bloom,-ca,-grade  or ?fx=raw
    const fxp = new URLSearchParams(location.search).get('fx') || '';
    this.dbg = new Set(fxp.split(',').filter(Boolean));
    if (this.dbg.has('-ao')) this.q.ao = false;
    if (this.dbg.has('-ssr')) this.q.ssr = false;
    if (this.dbg.has('-vol')) this.q.volumetric = false;
    if (this.dbg.has('-traa')) this.q.traa = false;
    if (this.dbg.has('-bloom')) this.q.bloom = false;
    this.pipeline = new THREE.RenderPipeline(renderer);
    this.pipeline.outputColorTransform = false;
    this.params = gradeParams;
    this.build();
  }

  build() {
    const { scene, camera, q } = this;
    const isWebGPU = this.renderer.userData.isWebGPU;
    const scenePass = pass(scene, camera);
    const mrtSpec = { output };
    if (q.ao || q.ssr) mrtSpec.normal = packNormalToRGB(normalView);
    if (q.traa) mrtSpec.velocity = velocity;
    if (q.ssr) mrtSpec.metalrough = vec2(metalness, roughness);
    const targets = mrt(mrtSpec);
    for (const name in mrtSpec) if (name !== 'output') targets.setBlendMode(name, new THREE.BlendMode(THREE.MaterialBlending));
    scenePass.setMRT(targets);
    if (mrtSpec.normal) scenePass.getTexture('normal').type = THREE.UnsignedByteType;
    if (mrtSpec.metalrough) scenePass.getTexture('metalrough').type = THREE.UnsignedByteType;
    this.scenePass = scenePass;

    const sceneColor = scenePass.getTextureNode('output');
    const sceneDepth = scenePass.getTextureNode('depth');
    const sceneNormal = mrtSpec.normal ? sample((uv) => unpackRGBToNormal(scenePass.getTextureNode('normal').sample(uv))) : null;
    let hdr = sceneColor;

    // --- Ambient occlusion (applied in composite; darkens crevices & contact areas)
    if (q.ao) {
      const aoPass = ao(sceneDepth, sceneNormal, camera);
      aoPass.resolutionScale = 0.5;
      aoPass.useTemporalFiltering = !!q.traa;
      aoPass.radius.value = 0.55; aoPass.thickness.value = 0.9; aoPass.scale.value = 1.15; aoPass.samples.value = 12;
      this.aoPass = aoPass;
      const aoV = aoPass.getTextureNode().sample(screenUV).r;
      this.aoStrength = uniform(0.85);
      hdr = hdr.mul(mix(float(1), aoV, this.aoStrength));
    }

    // --- SSR (wet floors, metal)
    if (q.ssr) {
      const mr = scenePass.getTextureNode('metalrough');
      const ssrPass = ssr(sceneColor, sceneDepth, sceneNormal, { metalnessNode: mr.r, roughnessNode: mr.g, camera });
      ssrPass.quality.value = 0.5; ssrPass.blurQuality = 2; ssrPass.maxDistance.value = 6; ssrPass.thickness.value = 0.04; ssrPass.intensity.value = 1.0;
      ssrPass.resolutionScale = 0.5;
      this.ssrPass = ssrPass;
      hdr = hdr.add(ssrPass.rgb);
    }

    // --- Volumetric scattering
    if (q.volumetric) {
      const volLayer = new THREE.Layers(); volLayer.disableAll(); volLayer.enable(LAYER_VOLUMETRIC);
      const volPass = pass(scene, camera, { depthBuffer: false });
      volPass.name = 'Volumetric';
      volPass.setLayers(volLayer);
      volPass.setResolutionScale(q.volScale);
      this.volPass = volPass;
      this.volIntensity = uniform(1.0);
      this.volDepthNode = sceneDepth.sample(screenUV);
      const volBlur = gaussianBlur(volPass, uniform(1.0), 2);
      hdr = hdr.add(volBlur.rgb.mul(this.volIntensity));
    }

    // --- Temporal AA
    let aa = hdr;
    if (q.traa) {
      const traaPass = traa(hdr, sceneDepth, scenePass.getTextureNode('velocity'), camera);
      this.traaPass = traaPass;
      aa = traaPass;
    }

    // --- Bloom + lens dirt (HDR)
    let comp = aa;
    if (q.bloom) {
      const bloomPass = bloom(aa, 1.0, 0.55, 1.1);
      bloomPass.strength = this.params.bloomStrength;
      this.bloomPass = bloomPass;
      this.dirtTex = makeLensDirtTexture();
      const dirtUV = screenUV;
      const dirt = texture(this.dirtTex, dirtUV).rgb;
      const bl = bloomPass.rgb;
      comp = comp.add(vec4(bl.add(bl.mul(dirt).mul(this.params.lensDirt).mul(2.0)), 0));
    }

    // --- Tonemap -> grade -> CA -> vignette -> grain
    const p = this.params;
    if (this.dbg.has('raw')) { this.pipeline.outputNode = renderOutput(vec4(comp.rgb, 1), THREE.ACESFilmicToneMapping, THREE.SRGBColorSpace); this.pipeline.needsUpdate = true; return; }
    const exposed = vec4(comp.rgb.mul(p.exposure), 1);
    const mapped = renderOutput(exposed, THREE.ACESFilmicToneMapping, THREE.SRGBColorSpace);
    let graded = this.dbg.has('-grade') ? mapped : vec4(gradeFn(mapped.rgb), 1);
    if (q.fxaa) graded = fxaa(graded);
    let ca = this.dbg.has('-ca') ? graded : chromaticAberration(graded, p.ca, vec2(0.5, 0.5), 1.0015);
    const final = Fn(() => {
      const uv = screenUV;
      const c = ca.rgb.toVar();
      // vignette (elliptical, filmic)
      const d = uv.sub(0.5).mul(vec2(1.0, 0.82));
      const vig = smoothstep(0.85, 0.18, length(d).mul(p.vignette.add(1.0)));
      c.mulAssign(mix(float(1).sub(p.vignette), float(1), vig));
      // damage edge pulse
      const edge = smoothstep(0.25, 0.75, length(d.mul(1.6)));
      c.assign(mix(c, c.mul(vec3(1.15, 0.35, 0.3)).add(vec3(0.06, 0, 0)), edge.mul(p.damage)));
      // film grain (luma-weighted, animated), plus anti-banding dither
      const n = interleavedGradientNoise(screenCoordinate.xy.add(fract(time.mul(13.37)).mul(1000.0)));
      const l = dot(c, vec3(0.299, 0.587, 0.114));
      const gAmt = p.grain.mul(mix(float(1.0), float(0.35), l));
      c.addAssign(n.sub(0.5).mul(gAmt));
      c.addAssign(hash(screenCoordinate.xy.add(time)).sub(0.5).mul(1.0 / 255.0));
      return vec4(c.mul(p.fade), 1);
    })();
    this.pipeline.outputNode = final;
    this.pipeline.needsUpdate = true;
  }

  /** Volume materials need the scene depth for occlusion. `steps` is the march length authored for the High fog
   *  setting (18 steps); it scales with the quality's step budget. */
  registerFogVolume(mesh, steps = 18) {
    if (this.volDepthNode) mesh.material.depthNode = this.volDepthNode;
    mesh.material.steps = Math.round(steps * this.q.volSteps / 18);
  }

  render() { this.pipeline.render(); }
}
