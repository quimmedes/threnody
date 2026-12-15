// Kit library: loads modular GLB kits (architecture, fixtures, machinery, props), registers each top-level
// node as a piece, applies engine materials, separates collision meshes (<piece>__col), and falls back to
// graybox geometry for missing pieces (development only).
import * as THREE from 'three/webgpu';
import { loadGLTF, assetExists } from '../core/Assets.js';
import { buildGraybox } from './Graybox.js';

export const KIT_FILES = ['kit_arch.glb', 'kit_doors.glb', 'kit_catwalk.glb', 'kit_hall.glb', 'kit_fixtures.glb', 'mech_arm.glb', 'machinery.glb', 'props.glb', 'pit_dressing.glb'];

// layout name → GLB node name, where an asset's root node is named after its first part
const ALIASES = { mech_arm: 'arm_base' };

export class KitLibrary {
  constructor(materials) {
    this.materials = materials;
    this.pieces = new Map(); // name -> { template: Object3D, colliders: Mesh[], source }
    this.missing = new Set();
  }

  async load(files = KIT_FILES, onProgress) {
    let i = 0;
    await Promise.all(files.map(async (f) => {
      try {
        if (!(await assetExists(import.meta.env.BASE_URL + 'assets/models/' + f))) { if (onProgress) onProgress(++i / files.length); return; }
        const gltf = await loadGLTF(import.meta.env.BASE_URL + 'assets/models/' + f);
        const names = [];
        for (const child of [...gltf.scene.children]) { this.register(child.name, child, f); names.push(child.name); }
        console.log(`[kit] ${f}: ${names.join(', ')}`);
      } catch (e) { console.warn('[kit] failed', f, e); }
      if (onProgress) onProgress(++i / files.length);
    }));
    console.log(`[kit] ${this.pieces.size} pieces loaded`);
  }

  register(name, node, source) {
    const colliders = [];
    node.traverse((o) => {
      if (o.isMesh && /__col/i.test(o.name)) { colliders.push(o); }
    });
    for (const c of colliders) { c.visible = false; c.userData.isCollider = true; }
    // materials for render meshes
    const render = [];
    node.traverse((o) => { if (o.isMesh && !o.userData.isCollider) render.push(o); });
    for (const m of render) this.materials.apply(m);
    node.position.set(0, 0, 0); node.rotation.set(0, 0, 0); node.scale.set(1, 1, 1);
    node.updateMatrixWorld(true);
    this.pieces.set(name, { template: node, colliders, source });
  }

  has(name) { return this.pieces.has(name) || this.pieces.has(ALIASES[name]); }

  get(name) {
    let p = this.pieces.get(name) || this.pieces.get(ALIASES[name]);
    if (!p) {
      const gb = buildGraybox(name);
      gb.root.traverse((o) => { if (o.isMesh) this.materials.apply(o); });
      p = { template: gb.root, colliders: gb.colliders, source: 'graybox' };
      this.pieces.set(name, p);
      this.missing.add(name);
    }
    return p;
  }

  /** Clone a piece (shares geometry/material). Returns { object, colliders } with colliders inside object (hidden). */
  instantiate(name) {
    const p = this.get(name);
    const object = p.template.clone(true);
    object.name = name;
    const colliders = [];
    if (p.source === 'graybox') {
      object.traverse((o) => { if (o.isMesh) colliders.push(o); });
    } else {
      object.traverse((o) => { if (o.userData.isCollider) colliders.push(o); });
    }
    return { object, colliders, source: p.source };
  }
}
