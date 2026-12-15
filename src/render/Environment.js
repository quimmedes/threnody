// Procedural image-based lighting: a dark industrial room with a few hard light strips,
// rendered into a PMREM so metals have something plausible to reflect (no HDRI files).
import * as THREE from 'three/webgpu';

export function buildEnvScene({ strength = 1, tint = 0xdfe8e4 } = {}) {
  const scene = new THREE.Scene();
  const room = new THREE.Mesh(new THREE.BoxGeometry(24, 9, 30), new THREE.MeshStandardMaterial({ color: 0x0a0c0b, side: THREE.BackSide, roughness: 1, metalness: 0 }));
  room.position.y = 3.5;
  scene.add(room);
  const strip = (w, h, x, y, z, rx = 0, ry = 0, inten = 6) => {
    const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(tint).multiplyScalar(inten * strength) });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m);
    mesh.position.set(x, y, z); mesh.rotation.set(rx, ry, 0); scene.add(mesh);
  };
  // overhead tube rows
  for (let i = -3; i <= 3; i++) { strip(0.25, 4, -3, 7.9, i * 4.2, Math.PI / 2, 0, 9); strip(0.25, 4, 3, 7.9, i * 4.2, Math.PI / 2, 0, 9); }
  // a couple of distant bright panels and a dim greenish bounce
  strip(6, 3, 0, 3, -14.9, 0, 0, 2.5);
  strip(4, 2, 11.9, 2.5, 4, 0, -Math.PI / 2, 1.2);
  const floorBounce = new THREE.Mesh(new THREE.PlaneGeometry(24, 30), new THREE.MeshBasicMaterial({ color: new THREE.Color(0x0b120f).multiplyScalar(1.5 * strength) }));
  floorBounce.rotation.x = -Math.PI / 2; floorBounce.position.y = -0.95; scene.add(floorBounce);
  return scene;
}

export function createEnvironmentMap(renderer, opts) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = buildEnvScene(opts);
  const rt = pmrem.fromScene(envScene, 0.035);
  pmrem.dispose();
  return rt.texture;
}
