// Renderer bootstrap: WebGPU (WGSL) with automatic WebGL2 fallback, sized from a graphics quality
// (see Settings.js: resolveQuality).
import * as THREE from 'three/webgpu';

export function getURLParams() {
  const p = new URLSearchParams(location.search);
  const o = {};
  for (const [k, v] of p) o[k] = v;
  return o;
}

/** Device pixels per CSS pixel to render at: the display's ratio (at most 2), capped so the frame is no taller
 *  than the quality's `maxHeight`, times the dynamic-resolution scale. */
export function renderPixelRatio(q, scale = 1) {
  return Math.min(window.devicePixelRatio, 2, q.maxHeight / window.innerHeight) * scale;
}

export async function createRenderer({ container, backend, quality } = {}) {
  backend = backend || getURLParams().backend || 'auto';
  const forceWebGL = backend === 'webgl';
  const renderer = new THREE.WebGPURenderer({ antialias: false, forceWebGL, powerPreference: 'high-performance', alpha: false, stencil: false });
  renderer.setPixelRatio(renderPixelRatio(quality));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = quality.maxShadowLights > 0;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.NoToneMapping; // tone mapping is done in PostFX
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  (container || document.body).appendChild(renderer.domElement);
  await renderer.init();
  const isWebGPU = !!(renderer.backend && renderer.backend.isWebGPUBackend);
  renderer.userData = { quality, isWebGPU };
  console.log(`[renderer] backend=${isWebGPU ? 'WebGPU' : 'WebGL2'} ${Math.round(renderer.getPixelRatio() * window.innerHeight)}p`, quality);
  return renderer;
}
