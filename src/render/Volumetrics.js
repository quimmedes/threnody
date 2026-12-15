// Volumetric fog / light scattering.
// Custom ray-marched lighting model (based on three's VolumetricLightingModel) with a
// Henyey-Greenstein phase function (strong forward scattering for flashlight beams),
// shadowed lights, procedural 3D-noise density with height falloff, and Beer-Lambert
// extinction. Rendered into a low-res layer pass and composited in PostFX.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec3, vec4, uniform, property, If, Loop, positionWorld, cameraPosition, cameraViewMatrix,
  cameraNear, cameraFar, perspectiveDepthToViewZ, texture3D, screenCoordinate,
  interleavedGradientNoise, fract, time, max, min, exp, clamp, mix, smoothstep, frameId, step, lightPosition,
} from 'three/tsl';

export const LAYER_VOLUMETRIC = 10;
/** Global multiplier on every fog volume's density (tuning / quality / ?fogk=). */
export const fogGlobal = uniform(1.0);

const scatteringDensity = property('vec3');
const linearDepthRay = property('float');
const outgoingRayLight = property('vec3');
const rayDirection = property('vec3');

class FogLightingModel extends THREE.LightingModel {
  constructor(params) { super(); this.params = params; }

  start(builder) {
    const { material } = builder;
    // Always march from the camera towards the volume's back face, but stop at the first opaque
    // surface (scene depth) and at maxDistance, so every step lands in visible space.
    const startPos = cameraPosition;
    const toBack = positionWorld.sub(cameraPosition);
    const L = toBack.length();
    const rayDir = toBack.div(L).toVar();
    rayDirection.assign(rayDir.negate());
    const endViewZ = cameraViewMatrix.mul(vec4(positionWorld, 1)).z; // negative
    const marchLen = float(L).toVar();
    if (material.depthNode !== null) {
      const sceneViewZ = perspectiveDepthToViewZ(material.depthNode, cameraNear, cameraFar);
      marchLen.assign(min(L, L.mul(sceneViewZ.div(endViewZ)).max(0.0)));
    }
    marchLen.assign(min(marchLen, material.maxDistance));
    const steps = uniform('int').onRenderUpdate(({ material }) => material.steps);
    const stepSize = marchLen.div(steps).toVar();
    const distTravelled = float(0.0).toVar();
    const transmittance = vec3(1).toVar();
    if (material.offsetNode) distTravelled.addAssign(material.offsetNode.mul(stepSize));

    Loop(steps, () => {
      const positionRay = startPos.add(rayDir.mul(distTravelled));
      const positionViewRay = cameraViewMatrix.mul(vec4(positionRay, 1)).xyz;
      builder.context.positionWorld = positionRay;
      builder.context.shadowPositionWorld = positionRay;
      builder.context.positionView = positionViewRay;
      scatteringDensity.assign(0);
      // inside-box mask (axis aligned bounds in world space)
      const inside = step(material.boxMin, positionRay).mul(step(positionRay, material.boxMax));
      const insideMask = inside.x.mul(inside.y).mul(inside.z);
      const density = (material.scatteringNode ? material.scatteringNode({ positionRay }) : float(1)).mul(insideMask);
      super.start(builder);
      const ambient = material.ambientNode ? material.ambientNode({ positionRay }) : vec3(0);
      const stepLight = scatteringDensity.add(ambient).mul(density).mul(0.01).toVar();
      const falloff = exp(density.mul(material.extinction).mul(0.01).negate().mul(stepSize));
      outgoingRayLight.addAssign(stepLight.mul(transmittance).mul(stepSize));
      transmittance.mulAssign(falloff);
      distTravelled.addAssign(stepSize);
    });
  }

  scatteringLight(lightColor) { scatteringDensity.addAssign(lightColor); }

  direct({ lightNode, lightColor, lightDirection }, builder) {
    if (lightNode.isAnalyticLightNode !== true || lightNode.light.distance === undefined) return;
    const L = lightNode.light, ud = L.userData;
    const directLight = lightColor.xyz.toVar();
    if (lightNode.shadowNode !== null) directLight.mulAssign(lightNode.shadowNode);
    // per-light scattering gain + near-source fade (kills the 1/r^2 hot spot right at a lamp or the gun-mounted
    // flashlight lens, which in a thin haze would otherwise bloom into a white blob in front of the camera)
    // uniforms so pooled lights (LightManager) can retarget them per assignment without recompiling
    if (!ud._volScale) ud._volScale = uniform(ud.volScale ?? 1);
    if (!ud._volNear) ud._volNear = uniform(ud.volNear ?? 0.35);
    directLight.mulAssign(ud._volScale);
    const d = builder.context.positionWorld.sub(lightPosition(L)).length();
    directLight.mulAssign(smoothstep(ud._volNear.mul(0.2), ud._volNear.max(1e-3), d));
    // Henyey-Greenstein phase; lightDirection points from surface (sample) to light.
    const g = this.params.anisotropy;
    const cosT = rayDirection.dot(lightDirection).negate();
    const g2 = g.mul(g);
    const phase = float(1).sub(g2).div(float(4 * Math.PI).mul(max(float(1).add(g2).sub(g.mul(2).mul(cosT)), 1e-4).pow(1.5)));
    // normalise so that isotropic (g=0) = 1 (keeps intensities intuitive)
    this.scatteringLight(directLight.mul(phase.mul(4 * Math.PI)));
  }

  finish(builder) { builder.context.outgoingLight.assign(outgoingRayLight); }
}

export class FogVolumeMaterial extends THREE.VolumeNodeMaterial {
  static get type() { return 'FogVolumeMaterial'; }
  constructor(params = {}) {
    super();
    this.fogParams = { anisotropy: uniform(params.anisotropy ?? 0.55) };
    this.extinction = uniform(params.extinction ?? 1.0);
    this.maxDistance = uniform(params.maxDistance ?? 45);
    this.boxMin = uniform(new THREE.Vector3(-1e5, -1e5, -1e5));
    this.boxMax = uniform(new THREE.Vector3(1e5, 1e5, 1e5));
    this.ambientNode = null;
    this.steps = params.steps ?? 16;
    this.transparent = true;
    this.blending = THREE.AdditiveBlending;
  }
  setupLightingModel() { return new FogLightingModel(this.fogParams); }
}

// Tileable 3D value-noise texture (fbm) for fog density.
export function createNoise3D(size = 64, seed = 1337) {
  const data = new Uint8Array(size * size * size);
  let s = seed >>> 0;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const lattice = (n) => { const g = new Float32Array(n * n * n); for (let i = 0; i < g.length; i++) g[i] = rnd(); return g; };
  const octs = [{ n: 4, a: 0.5 }, { n: 8, a: 0.25 }, { n: 16, a: 0.15 }, { n: 32, a: 0.1 }];
  const grids = octs.map((o) => ({ ...o, g: lattice(o.n) }));
  const smooth = (t) => t * t * (3 - 2 * t);
  let i = 0;
  for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let v = 0;
    for (const { n, a, g } of grids) {
      const fx = (x / size) * n, fy = (y / size) * n, fz = (z / size) * n;
      const x0 = Math.floor(fx), y0 = Math.floor(fy), z0 = Math.floor(fz);
      const tx = smooth(fx - x0), ty = smooth(fy - y0), tz = smooth(fz - z0);
      const X0 = x0 % n, Y0 = y0 % n, Z0 = z0 % n, X1 = (x0 + 1) % n, Y1 = (y0 + 1) % n, Z1 = (z0 + 1) % n;
      const id = (a2, b, c) => g[a2 + n * (b + n * c)];
      const l = (a2, b, t) => a2 + (b - a2) * t;
      v += a * l(l(l(id(X0, Y0, Z0), id(X1, Y0, Z0), tx), l(id(X0, Y1, Z0), id(X1, Y1, Z0), tx), ty),
                 l(l(id(X0, Y0, Z1), id(X1, Y0, Z1), tx), l(id(X0, Y1, Z1), id(X1, Y1, Z1), tx), ty), tz);
    }
    data[i++] = Math.max(0, Math.min(255, Math.round(v * 255)));
  }
  const tex = new THREE.Data3DTexture(data, size, size, size);
  tex.format = THREE.RedFormat; tex.minFilter = THREE.LinearFilter; tex.magFilter = THREE.LinearFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.RepeatWrapping; tex.unpackAlignment = 1; tex.needsUpdate = true;
  return tex;
}

let _noise = null;
export function getFogNoise() { return _noise || (_noise = createNoise3D(64)); }

/**
 * Create a fog volume (box) covering an area.
 * opts: { size:[x,y,z], position:[x,y,z], density, heightFalloff (per m), baseY, anisotropy, steps, wind:[x,y,z], ambient:[r,g,b] }
 */
export function createFogVolume(opts = {}) {
  const size = opts.size || [10, 6, 10];
  const mat = new FogVolumeMaterial({ anisotropy: opts.anisotropy ?? 0.6, steps: opts.steps ?? 16, extinction: opts.extinction ?? 1.0 });
  const noise = getFogNoise();
  const density = uniform(opts.density ?? 1.0);
  const noiseAmt = uniform(opts.noise ?? 0.8);
  const heightFalloff = uniform(opts.heightFalloff ?? 0.15);
  const baseY = uniform(opts.baseY ?? (opts.position ? opts.position[1] - size[1] / 2 : 0));
  const wind = uniform(new THREE.Vector3(...(opts.wind || [0.05, 0.01, 0.03])));
  const ambient = uniform(new THREE.Color(...(opts.ambient || [0.0, 0.0, 0.0])));
  mat.scatteringNode = Fn(({ positionRay }) => {
    const p = positionRay.add(wind.mul(time));
    const n1 = texture3D(noise, p.mul(0.08).fract(), 0).r;
    const n2 = texture3D(noise, p.mul(0.23).add(vec3(0.37, 0.11, 0.73)).fract(), 0).r;
    const n = n1.mul(0.65).add(n2.mul(0.35));
    const h = exp(positionRay.y.sub(baseY).max(0).mul(heightFalloff).negate());
    const d = mix(float(1), smoothstep(0.25, 0.75, n).mul(1.6), noiseAmt);
    return d.mul(h).mul(density).mul(fogGlobal);
  });
  // optional depth glow: extra in-scatter rising toward the bottom of the volume (light from molten channels
  // in a pit, without spending pooled lights on it)
  if (opts.glow) {
    const gc = uniform(new THREE.Color(...opts.glow.color));
    const gTop = uniform(opts.glow.top), gBot = uniform(opts.glow.bottom);
    mat.ambientNode = Fn(({ positionRay }) => vec3(ambient).add(vec3(gc).mul(smoothstep(gTop, gBot, positionRay.y))));
    mat.userData.glow = gc;
  } else mat.ambientNode = Fn(() => ambient);
  mat.offsetNode = fract(interleavedGradientNoise(screenCoordinate.xy.add(frameId.mod(64).toFloat().mul(7.31))));
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(size[0], size[1], size[2]), mat);
  if (opts.position) mesh.position.set(...opts.position);
  const c = new THREE.Vector3(...(opts.position || [0, 0, 0]));
  mat.boxMin.value.set(c.x - size[0] / 2, c.y - size[1] / 2, c.z - size[2] / 2);
  mat.boxMax.value.set(c.x + size[0] / 2, c.y + size[1] / 2, c.z + size[2] / 2);
  if (opts.maxDistance) mat.maxDistance.value = opts.maxDistance;
  mesh.receiveShadow = true;
  mesh.layers.disableAll();
  mesh.layers.enable(LAYER_VOLUMETRIC);
  mesh.frustumCulled = false;
  mesh.userData.fog = { density, noiseAmt, heightFalloff, baseY, wind, ambient, material: mat };
  mesh.name = 'FogVolume';
  return mesh;
}

/** Make a light contribute to volumetric scattering. */
export function enableVolumetric(light, on = true) {
  if (on) light.layers.enable(LAYER_VOLUMETRIC); else light.layers.disable(LAYER_VOLUMETRIC);
  return light;
}
