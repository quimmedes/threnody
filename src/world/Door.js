// Heavy sliding bulkhead door: frame + two leaves, lock state with status lamp, blocking collider.
import * as THREE from 'three/webgpu';
import { RAPIER, groups, G } from '../physics/Physics.js';

const D2R = Math.PI / 180;
const easeHeavy = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export class Door {
  constructor(game, kit, def) {
    this.game = game; this.def = def; this.id = def.id;
    this.locked = !!def.locked; this.auto = def.auto !== false;
    this.open = 0; this.target = 0; this.state = 'closed';
    this.root = new THREE.Group(); this.root.name = 'door_' + def.id;
    this.root.position.set(...def.pos); this.root.rotation.y = (def.yaw || 0) * D2R;
    const frame = kit.instantiate('door_frame').object;
    this.leafL = kit.instantiate('door_leaf_l').object;
    this.leafR = kit.instantiate('door_leaf_r').object;
    this.root.add(frame, this.leafL, this.leafR);
    if (kit.has('door_lock_panel')) { const p = kit.instantiate('door_lock_panel').object; p.position.set(1.95, 0, -0.33); p.rotation.y = Math.PI; this.root.add(p); } // room side (local -z); +z is inside the wall cavity
    for (const o of [frame, this.leafL, this.leafR]) o.traverse((c) => { if (c.userData.isCollider) c.visible = false; });
    this.root.updateMatrixWorld(true);
    // frame collision (static) from its collider meshes or a coarse box pair
    const fr = kit.instantiate('door_frame');
    // blocking collider for the leaves
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), (def.yaw || 0) * D2R);
    const c = new THREE.Vector3(0, 1.5, 0).applyQuaternion(q).add(new THREE.Vector3(...def.pos));
    const desc = RAPIER.ColliderDesc.cuboid(1.55, 1.5, 0.14).setTranslation(c.x, c.y, c.z).setRotation({ x: q.x, y: q.y, z: q.z, w: q.w })
      .setCollisionGroups(groups(G.WORLD, 0xffff));
    this.collider = game.physics.world.createCollider(desc, game.physics.staticBody);
    game.physics.colliderInfo.set(this.collider.handle, { kind: 'door', door: this });
    for (const cm of fr.colliders) { fr.object.position.set(...def.pos); fr.object.rotation.y = (def.yaw || 0) * D2R; fr.object.updateMatrixWorld(true); game.physics.addStaticMesh(cm, { kind: 'world', surface: 'metal' }); }
    // status lamp
    this.center = new THREE.Vector3(...def.pos).add(new THREE.Vector3(0, 1.5, 0));
    const lampPos = new THREE.Vector3(1.9, 2.9, -0.3).applyQuaternion(q).add(new THREE.Vector3(...def.pos));
    this.lamp = game.lights.add({ pos: [lampPos.x, lampPos.y, lampPos.z], color: this.locked ? 0xff2010 : 0x30ff90, intensity: 3, distance: 3.5, zone: null });
    this.lampMesh = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 8), new THREE.MeshBasicNodeMaterial({ color: new THREE.Color(this.locked ? 0xff2010 : 0x30ff90).multiplyScalar(12) }));
    this.lampMesh.position.copy(this.root.worldToLocal(lampPos.clone()));
    this.root.add(this.lampMesh);
  }

  setLocked(v) {
    this.locked = v;
    const col = new THREE.Color(v ? 0xff2010 : 0x30ff90);
    this.lamp.colorObj.copy(col);
    this.lampMesh.material.color.copy(col).multiplyScalar(12);
  }

  openDoor() { if (this.locked) return false; if (this.target !== 1) { this.target = 1; this.game.events.emit('door', this, 'open'); } return true; }
  closeDoor() { if (this.target !== 0) { this.target = 0; this.game.events.emit('door', this, 'close'); } }

  update(dt, player) {
    if (this.auto && player && !this.locked) {
      const d = player.position.distanceTo(this.center);
      if (d < 3.4) this.openDoor(); else if (d > 6.5) this.closeDoor();
    }
    const speed = 0.75; // per second
    const prev = this.open;
    if (this.open < this.target) this.open = Math.min(this.target, this.open + dt * speed);
    else if (this.open > this.target) this.open = Math.max(this.target, this.open - dt * speed * 1.2);
    if (prev !== this.open) {
      const e = easeHeavy(this.open) * 1.32;
      this.leafL.position.x = -e; this.leafR.position.x = e;
      this.collider.setEnabled(this.open < 0.55);
      if (this.open === 1 && prev < 1) this.game.events.emit('door', this, 'opened');
      if (this.open === 0 && prev > 0) this.game.events.emit('door', this, 'closed');
    }
  }
}
