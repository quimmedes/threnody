// Procedural light cookies (projected textures): flashlight reflector pattern with hotspot, faint
// concentric reflector rings, an outer halo and lens smudges, so the beam reads as a real torch.
import * as THREE from 'three/webgpu';

export function makeFlashlightCookie(size = 256) {
  const data = new Uint8Array(size * size * 4);
  const h = (x, y) => { const s = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453; return s - Math.floor(s); };
  const vn = (x, y) => { const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi; const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    return (h(xi, yi) * (1 - u) + h(xi + 1, yi) * u) * (1 - v) + (h(xi, yi + 1) * (1 - u) + h(xi + 1, yi + 1) * u) * v; };
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = (x + 0.5) / size * 2 - 1, v = (y + 0.5) / size * 2 - 1;
    const r = Math.hypot(u, v);
    const hot = Math.exp(-r * r * 9.0) * 0.55;                 // tight hotspot
    const body = Math.pow(Math.max(0, 1 - r), 0.55) * 0.55;    // main throw
    const rings = 1 + 0.06 * Math.sin(r * 46.0) * Math.exp(-r * 1.5) + 0.04 * Math.sin(r * 23.0 + 1.3);
    const halo = Math.exp(-Math.pow((r - 0.86) / 0.05, 2)) * 0.12; // reflector rim
    const smudge = 1 - 0.12 * Math.max(0, vn(u * 5 + 3, v * 5 - 2) - 0.45) * 2.2;
    let val = (hot + body) * rings * smudge + halo;
    val *= r < 0.98 ? 1 : Math.max(0, 1 - (r - 0.98) * 50);
    const c = Math.max(0, Math.min(255, val * 255));
    const i = (y * size + x) * 4;
    data[i] = c; data[i + 1] = c * 0.995; data[i + 2] = c * 0.985; data[i + 3] = 255;
  }
  const t = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  t.colorSpace = THREE.SRGBColorSpace; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  t.needsUpdate = true;
  return t;
}
