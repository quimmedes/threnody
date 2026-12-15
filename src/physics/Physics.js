// Rapier physics world wrapper: static level colliders, dynamic props, queries, fixed stepping.
import RAPIER from '@dimforge/rapier3d-compat';
import * as THREE from 'three/webgpu';

export const G = { WORLD: 0x0001, PLAYER: 0x0002, ENEMY: 0x0004, PROP: 0x0008, RAGDOLL: 0x0010, TRIGGER: 0x0020, DEBRIS: 0x0040 };
export const groups = (member, filter) => ((member & 0xffff) << 16) | (filter & 0xffff);

const _v = new THREE.Vector3(), _q = new THREE.Quaternion(), _s = new THREE.Vector3();

export class Physics {
  static async create() {
    await RAPIER.init();
    return new Physics();
  }

  constructor() {
    this.R = RAPIER;
    this.world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
    this.world.timestep = 1 / 60;
    this.preStep = new Set();
    this.acc = 0;
    this.dynamic = []; // { body, object, offset? }
    this.staticBody = this.world.createRigidBody(RAPIER.RigidBodyDesc.fixed());
    this.colliderInfo = new Map(); // collider.handle -> { kind, ref, material }
  }

  /** Add a static trimesh collider from a mesh (uses its world matrix). */
  addStaticMesh(mesh, info = { kind: 'world' }) {
    mesh.updateWorldMatrix(true, false);
    const g = mesh.geometry;
    const pos = g.getAttribute('position');
    const verts = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      _v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
      verts[i * 3] = _v.x; verts[i * 3 + 1] = _v.y; verts[i * 3 + 2] = _v.z;
    }
    let idx;
    if (g.index) idx = new Uint32Array(g.index.array);
    else { idx = new Uint32Array(pos.count); for (let i = 0; i < pos.count; i++) idx[i] = i; }
    const desc = RAPIER.ColliderDesc.trimesh(verts, idx).setCollisionGroups(groups(G.WORLD, 0xffff)).setFriction(0.8);
    const c = this.world.createCollider(desc, this.staticBody);
    this.colliderInfo.set(c.handle, info);
    return c;
  }

  addStaticBox(center, half, quat = null, info = { kind: 'world' }) {
    const desc = RAPIER.ColliderDesc.cuboid(half.x, half.y, half.z).setTranslation(center.x, center.y, center.z)
      .setCollisionGroups(groups(G.WORLD, 0xffff)).setFriction(0.8);
    if (quat) desc.setRotation({ x: quat.x, y: quat.y, z: quat.z, w: quat.w });
    const c = this.world.createCollider(desc, this.staticBody);
    this.colliderInfo.set(c.handle, info);
    return c;
  }

  /**
   * Kinematic (position-based) collider that follows an animated mesh (machine parts: arm segments, press ram,
   * crane trolley/hook). The convex hull of the mesh's vertices (world scale baked in) rides a body placed at the
   * mesh's world transform; call syncKinematic() after the animation moves the node.
   */
  addKinematicMesh(mesh, info = { kind: 'world' }) {
    mesh.updateWorldMatrix(true, false);
    mesh.matrixWorld.decompose(_v, _q, _s);
    const body = this.world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased()
      .setTranslation(_v.x, _v.y, _v.z).setRotation({ x: _q.x, y: _q.y, z: _q.z, w: _q.w }));
    const pos = mesh.geometry.getAttribute('position');
    const pts = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) { pts[i * 3] = pos.getX(i) * _s.x; pts[i * 3 + 1] = pos.getY(i) * _s.y; pts[i * 3 + 2] = pos.getZ(i) * _s.z; }
    let desc = RAPIER.ColliderDesc.convexHull(pts);
    if (!desc) {
      let idx;
      const g = mesh.geometry;
      if (g.index) idx = new Uint32Array(g.index.array); else { idx = new Uint32Array(pos.count); for (let i = 0; i < pos.count; i++) idx[i] = i; }
      desc = RAPIER.ColliderDesc.trimesh(pts, idx);
    }
    desc.setCollisionGroups(groups(G.WORLD, 0xffff)).setFriction(0.8);
    const collider = this.world.createCollider(desc, body);
    this.colliderInfo.set(collider.handle, info);
    const entry = { body, collider, mesh };
    (this.kinematic || (this.kinematic = [])).push(entry);
    return entry;
  }

  /** Push every kinematic collider to its mesh's current world transform (applied on the next step). */
  syncKinematic() {
    if (!this.kinematic) return;
    for (const e of this.kinematic) {
      e.mesh.updateWorldMatrix(true, false);
      e.mesh.matrixWorld.decompose(_v, _q, _s);
      e.body.setNextKinematicTranslation({ x: _v.x, y: _v.y, z: _v.z });
      e.body.setNextKinematicRotation({ x: _q.x, y: _q.y, z: _q.z, w: _q.w });
    }
  }

  /** Dynamic rigid body for a prop (box/cylinder/convex), synced to object each step. */
  addDynamic(object, shape, { mass = 20, friction = 0.7, restitution = 0.1, linearDamping = 0.2, angularDamping = 0.4, group = G.PROP, info = null, ccd = false } = {}) {
    object.updateWorldMatrix(true, false);
    object.matrixWorld.decompose(_v, _q, _s);
    const bd = RAPIER.RigidBodyDesc.dynamic().setTranslation(_v.x, _v.y, _v.z).setRotation({ x: _q.x, y: _q.y, z: _q.z, w: _q.w })
      .setLinearDamping(linearDamping).setAngularDamping(angularDamping).setCcdEnabled(ccd);
    const body = this.world.createRigidBody(bd);
    let cd;
    if (shape.type === 'box') cd = RAPIER.ColliderDesc.cuboid(shape.hx, shape.hy, shape.hz);
    else if (shape.type === 'cylinder') cd = RAPIER.ColliderDesc.cylinder(shape.hh, shape.r);
    else if (shape.type === 'capsule') cd = RAPIER.ColliderDesc.capsule(shape.hh, shape.r);
    else if (shape.type === 'ball') cd = RAPIER.ColliderDesc.ball(shape.r);
    else if (shape.type === 'hull') cd = RAPIER.ColliderDesc.convexHull(shape.points);
    if (shape.offset) cd.setTranslation(shape.offset.x, shape.offset.y, shape.offset.z);
    cd.setMass(mass).setFriction(friction).setRestitution(restitution).setCollisionGroups(groups(group, 0xffff & ~G.TRIGGER));
    const collider = this.world.createCollider(cd, body);
    const entry = { body, object, collider };
    this.dynamic.push(entry);
    if (info) this.colliderInfo.set(collider.handle, info);
    return entry;
  }

  removeDynamic(entry) {
    const i = this.dynamic.indexOf(entry);
    if (i >= 0) this.dynamic.splice(i, 1);
    this.world.removeRigidBody(entry.body);
  }

  step(dt, onSubstep) {
    this.acc += Math.min(dt, 0.1);
    let n = 0;
    while (this.acc >= this.world.timestep && n < 4) {
      if (onSubstep) onSubstep(this.world.timestep);
      for (const fn of this.preStep) fn(this.world.timestep); // per-substep constraints (ragdoll joint limits)
      this.world.step();
      this.acc -= this.world.timestep; n++;
    }
    if (n === 4) this.acc = 0;
    for (const e of this.dynamic) {
      if (!e.object) continue;
      const t = e.body.translation(), r = e.body.rotation();
      const o = e.object;
      if (o.parent && o.parent.type !== 'Scene') {
        // convert world -> parent local
        _v.set(t.x, t.y, t.z); _q.set(r.x, r.y, r.z, r.w);
        o.parent.updateWorldMatrix(true, false);
        const inv = new THREE.Matrix4().copy(o.parent.matrixWorld).invert();
        const m = new THREE.Matrix4().compose(_v, _q, o.scale).premultiply(inv);
        m.decompose(o.position, o.quaternion, _s);
      } else {
        o.position.set(t.x, t.y, t.z); o.quaternion.set(r.x, r.y, r.z, r.w);
      }
    }
    return n;
  }

  /** Raycast; returns { point, normal, distance, collider, info } or null. */
  raycast(origin, dir, maxDist, filter = 0xffff, exclude = null, predicate = null) {
    const ray = new RAPIER.Ray({ x: origin.x, y: origin.y, z: origin.z }, { x: dir.x, y: dir.y, z: dir.z });
    const hit = this.world.castRayAndGetNormal(ray, maxDist, true, undefined, groups(0xffff, filter), exclude || undefined, undefined, predicate || undefined);
    if (!hit) return null;
    const d = hit.timeOfImpact;
    return {
      point: new THREE.Vector3(origin.x + dir.x * d, origin.y + dir.y * d, origin.z + dir.z * d),
      normal: new THREE.Vector3(hit.normal.x, hit.normal.y, hit.normal.z),
      distance: d, collider: hit.collider, info: this.colliderInfo.get(hit.collider.handle) || null,
    };
  }

  /** Sphere cast from origin along dir; returns hit distance or maxDist. */
  /** Distance a ball can travel along dir before touching something (maxDist if free). With stopAtPenetration
   *  false a ball that starts grazing a surface but moves away from it is not reported as blocked. */
  sphereCast(origin, dir, radius, maxDist, filter = G.WORLD, stopAtPenetration = true) {
    const shape = new RAPIER.Ball(radius);
    const hit = this.world.castShape({ x: origin.x, y: origin.y, z: origin.z }, { x: 0, y: 0, z: 0, w: 1 },
      { x: dir.x, y: dir.y, z: dir.z }, shape, 0.0, maxDist, stopAtPenetration, undefined, groups(0xffff, filter));
    return hit ? hit.time_of_impact : maxDist;
  }
}

export { RAPIER };
