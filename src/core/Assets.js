// Asset loading: glTF (meshopt/draco capable), caching, skinned clone helpers.
import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';

const gltfLoader = new GLTFLoader();
const draco = new DRACOLoader();
draco.setDecoderPath(import.meta.env.BASE_URL + 'draco/');
gltfLoader.setDRACOLoader(draco);
gltfLoader.setMeshoptDecoder(MeshoptDecoder);

const cache = new Map();

export function loadGLTF(url) {
  if (!cache.has(url)) cache.set(url, gltfLoader.loadAsync(url));
  return cache.get(url);
}

// At most a few images decode at once: a decoded 2048² bitmap holds 16 MB until it is resized and uploaded.
const TEX_SLOTS = 4;
let texActive = 0;
const texQueue = [];

async function loadBitmap(url, maxSize) {
  if (texActive >= TEX_SLOTS) await new Promise((r) => texQueue.push(r)); else texActive++;
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    // flipped here, not at upload: WebGL2 ignores texture.flipY for ImageBitmaps
    const opts = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
    let bmp = await createImageBitmap(await res.blob(), { ...opts, imageOrientation: 'flipY' });
    const k = maxSize / Math.max(bmp.width, bmp.height);
    if (k < 1) {
      const full = bmp;
      bmp = await createImageBitmap(full, { ...opts, resizeWidth: Math.round(full.width * k), resizeHeight: Math.round(full.height * k), resizeQuality: 'high' });
      full.close();
    }
    return bmp;
  } finally {
    const next = texQueue.shift(); // a waiting load inherits the slot
    if (next) next(); else texActive--;
  }
}

/**
 * Texture from an image URL, decoded off the main thread and downscaled so its longer side is at most `maxSize` px.
 * `texture` is usable at once (the image arrives later, as with TextureLoader.load); `loaded` resolves with it.
 */
export function loadTexture(url, maxSize = Infinity) {
  const texture = new THREE.Texture();
  texture.flipY = false; // the bitmap is already flipped
  const loaded = loadBitmap(url, maxSize).then((bmp) => { texture.image = bmp; texture.needsUpdate = true; return texture; });
  loaded.catch((e) => console.warn('[texture] failed', url, e.message));
  return { texture, loaded };
}

/** Clone a glTF scene (skeleton-aware). */
export function cloneScene(scene) { return SkeletonUtils.clone(scene); }

/** True if a static asset exists (guards against the dev server's HTML fallback). */
export async function assetExists(url) {
  try {
    const r = await fetch(url, { method: 'HEAD', cache: 'no-cache' });
    return r.ok && !/text\/html/.test(r.headers.get('content-type') || '');
  } catch (e) { return false; }
}

export async function fetchJSON(url, fallback = null) {
  try { const r = await fetch(url, { cache: 'no-cache' }); if (!r.ok) return fallback; return await r.json(); } catch (e) { return fallback; }
}

export { THREE, SkeletonUtils };
