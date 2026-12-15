// Level builder & runtime: kit placement (with per-zone instancing), static colliders, zones & visibility,
// fog volumes, lights, doors, props, machines, triggers, nav graph.
import * as THREE from 'three/webgpu';
import { createFogVolume } from '../render/Volumetrics.js';
import { G } from '../physics/Physics.js';
import { Door } from './Door.js';
import { NavGraph } from './NavGraph.js';

const D2R = Math.PI / 180;
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(1, 1, 1);
// moving or dangling machinery gets no static fallback collider (arms ride rails, chains/hooks swing, gantry travels)
const NO_AUTO_COL = /^(mech_arm|arm_|chain_hanging|hook_hanging|gantry)/;
// machines whose root itself moves (the manipulator rides its rail), and animated sub-nodes of the others
const MOVING_ROOT = /^(mech_arm|arm_base)$/;
const MOVING_NODE = /^(arm_turret|arm_upper|arm_fore|arm_claw|hydraulic_press_ram|gantry_trolley|gantry_hook_block|crucible_yoke|crucible_ladle|tram_door)/;
function isMovingCollider(c, root, piece) {
  if (MOVING_ROOT.test(piece)) return true;
  for (let p = c.parent; p && p !== root; p = p.parent) if (MOVING_NODE.test(p.name)) return true;
  return false;
}

// per-placement variation: some booth windows high on the hall walls are dark (only their console screen lives)
const DARK_VARIANT = { M_WindowBacklight: 0.4 };
const ZERO = new THREE.Matrix4().makeScale(0, 0, 0);
const placeHash = (p) => { const h = Math.sin(p[0] * 12.9898 + p[1] * 4.1414 + p[2] * 78.233) * 43758.5453; return h - Math.floor(h); };
const INSTANCE_MIN = 3;          // instance a piece when placed at least this many times in a zone
const NO_INSTANCE = /^(door|airlock_door|light_|power_relay|mech_arm|vent_fan|gantry|crucible|tram_car|hydraulic_press)/;
const NO_COLLIDER = /^catwalk_rail_lamp$/;
// placement orientation: yaw about world Y, then optional pitch (about the piece's own X) and roll (about its Z)
const placeEuler = (pl) => new THREE.Euler((pl.pitch || 0) * D2R, (pl.yaw || 0) * D2R, (pl.roll || 0) * D2R, 'YXZ');

export class Level {
  constructor(game) {
    this.game = game;
    this.root = new THREE.Group(); this.root.name = 'Level';
    this.zones = new Map();      // id -> { def, group, box }
    this.doors = [];
    this.props = [];
    this.machines = new Map();
    this.triggers = [];
    this.fogVolumes = [];
    this.lightDefs = [];
    this.fixtureMeshes = [];
    this.currentZone = null;
    this.zoneExposure = {};
  }

  zoneAt(p) {
    for (const z of this.zones.values()) if (z.box.containsPoint(p)) return z.def.id;
    return null;
  }

  async build(layout, kit) {
    const { physics, lights, post, materials } = this.game;
    this.layout = layout;
    this.zoneExposure = layout.zoneExposure || {};
    for (const zd of layout.zones) {
      const group = new THREE.Group(); group.name = 'zone_' + zd.id;
      this.root.add(group);
      this.zones.set(zd.id, { def: zd, group, box: new THREE.Box3(new THREE.Vector3(...zd.min), new THREE.Vector3(...zd.max)) });
    }
    const zoneGroup = (pos) => { const id = this.zoneAt(pos); return (id && this.zones.get(id).group) || this.root; };

    // ---- placements: bucket by (piece, zone) for instancing
    const buckets = new Map();
    for (const pl of layout.placements) {
      const pos = new THREE.Vector3(...pl.pos);
      const zid = this.zoneAt(pos.clone().add(new THREE.Vector3(0, 0.5, 0))) || '_';
      const key = pl.piece + '|' + zid;
      if (!buckets.has(key)) buckets.set(key, { piece: pl.piece, zid, list: [] });
      buckets.get(key).list.push(pl);
    }
    for (const b of buckets.values()) {
      const group = b.zid !== '_' ? this.zones.get(b.zid).group : this.root;
      const canInstance = b.list.length >= INSTANCE_MIN && !NO_INSTANCE.test(b.piece) && !b.list.some((pl) => pl.id);
      // yaw, plus optional pitch/roll (degrees, applied after the yaw: sagging trays, a cylinder on its side)
      const matrices = b.list.map((pl) => new THREE.Matrix4().compose(_p.set(...pl.pos), _q.setFromEuler(placeEuler(pl)), _s));
      const inst = kit.instantiate(b.piece);
      // colliders (always per placement); tiny rail-mounted fixtures get none (they'd snag the player at the
      // walkway edge and a rivet passing through a 12 cm lamp globe is not worth the collider)
      // (`noCol` placements are overhead dressing that must never snag the player or the nav graph)
      if (!NO_COLLIDER.test(b.piece)) for (const [mi, mtx] of matrices.entries()) for (const c of inst.colliders) {
        if (b.list[mi].noCol) continue;
        const tmpMesh = new THREE.Mesh(c.geometry);
        c.updateWorldMatrix(true, false);
        const rel = new THREE.Matrix4().copy(inst.object.matrixWorld).invert().multiply(c.matrixWorld);
        tmpMesh.matrixWorld.copy(mtx).multiply(rel); tmpMesh.matrixAutoUpdate = false;
        tmpMesh.updateWorldMatrix = () => {};
        physics.addStaticMesh(tmpMesh, { kind: 'world', surface: surfaceOf(c), piece: b.piece });
      }
      if (canInstance) {
        inst.object.updateWorldMatrix(true, true);
        const rootInv = new THREE.Matrix4().copy(inst.object.matrixWorld).invert();
        inst.object.traverse((o) => {
          if (!o.isMesh || o.userData.isCollider || !o.visible) return;
          if (inst.source === 'graybox' && false) return;
          const rel = new THREE.Matrix4().copy(rootInv).multiply(o.matrixWorld);
          const im = new THREE.InstancedMesh(o.geometry, o.material, matrices.length);
          const dimmable = DARK_VARIANT[o.material?.name];
          matrices.forEach((mtx, i) => im.setMatrixAt(i, dimmable && placeHash(b.list[i].pos) < dimmable ? ZERO : _m.copy(mtx).multiply(rel)));
          im.instanceMatrix.needsUpdate = true;
          im.castShadow = true; im.receiveShadow = true; im.name = b.piece + '_inst';
          im.computeBoundingSphere();
          im.frustumCulled = true;
          group.add(im);
        });
      } else {
        b.list.forEach((pl, i) => {
          const obj = i === 0 ? inst.object : kit.instantiate(b.piece).object;
          obj.position.set(...pl.pos); obj.rotation.copy(placeEuler(pl));
          obj.traverse((o) => { if (o.userData.isCollider) o.visible = false; const dv = o.isMesh && DARK_VARIANT[o.material?.name]; if (dv && placeHash(pl.pos) < dv) o.visible = false; });
          if (pl.id) obj.userData.id = pl.id;
          if (/^(light_|catwalk_rail_lamp)/.test(b.piece)) this.fixtureMeshes.push(obj);
          group.add(obj);
        });
      }
    }

    // ---- lights
    for (const ld of layout.lights) {
      const d = lights.add(ld);
      this.lightDefs.push(d);
      if (ld.fixture || ld.link) this.linkFixture(d);
    }

    // ---- fog volumes
    for (const f of layout.fog) {
      const mesh = createFogVolume(f);
      post.registerFogVolume(mesh, f.steps);
      mesh.userData.zone = f.zone;
      this.fogVolumes.push(mesh);
      this.game.scene.add(mesh);
    }

    // ---- doors
    for (const dd of layout.doors) {
      const door = new Door(this.game, kit, dd);
      zoneGroup(new THREE.Vector3(...dd.pos).add(new THREE.Vector3(0, 1, -0.5))).add(door.root);
      this.doors.push(door);
    }

    // ---- props & machines
    for (const pd of layout.props) this.addProp(pd, kit, zoneGroup);
    for (const md of layout.machines) {
      const inst = kit.instantiate(md.piece);
      const o = inst.object;
      o.position.set(...md.pos); o.rotation.y = (md.yaw || 0) * D2R;
      zoneGroup(new THREE.Vector3(...md.pos).setY(0)).add(o);
      o.updateWorldMatrix(true, true);
      // colliders under animated nodes (or on machines whose root travels) follow the animation as kinematic bodies
      for (const c of inst.colliders) {
        const info = { kind: 'world', surface: 'metal', piece: md.piece };
        if (isMovingCollider(c, o, md.piece)) physics.addKinematicMesh(c, info);
        else physics.addStaticMesh(c, info);
      }
      // pieces delivered without __col meshes still have to stop the player and rivets: fall back to their bounds
      if (!inst.colliders.length && !NO_AUTO_COL.test(md.piece)) this.addAutoCollider(o, md.piece);
      this.machines.set(md.id || md.piece + '_' + this.machines.size, { def: md, object: o });
    }

    // ---- triggers
    for (const t of layout.triggers) this.triggers.push({ ...t, box: new THREE.Box3(new THREE.Vector3(...t.min), new THREE.Vector3(...t.max)), fired: false, inside: false });

    this.game.scene.add(this.root);
    this.root.updateMatrixWorld(true);
    this.collectGrates();

    // ---- nav graph (step once so the query pipeline knows every collider added above). Door leaves are
    // disabled while probing so the graph links through doorways; doors re-assert their blocking each frame.
    for (const d of this.doors) d.collider && d.collider.setEnabled(false);
    physics.world.step();
    this.nav = new NavGraph(physics);
    this.nav.build(layout.zones, layout.navLinks || []);
    for (const d of this.doors) d.collider && d.collider.setEnabled(true);
    console.log(`[level] built: ${layout.placements.length} placements, ${this.nav.nodes.length} nav nodes, missing kit pieces: ${[...kit.missing].join(', ') || 'none'}`);
  }

  /** One static box collider from a piece's render-mesh bounds (local frame), for assets without __col meshes. */
  addAutoCollider(o, piece) {
    o.updateMatrixWorld(true);
    const inv = new THREE.Matrix4().copy(o.matrixWorld).invert(), rel = new THREE.Matrix4();
    const box = new THREE.Box3(), tmp = new THREE.Box3();
    o.traverse((c) => {
      if (!c.isMesh || c.userData.isCollider || !c.visible) return;
      if (!c.geometry.boundingBox) c.geometry.computeBoundingBox();
      tmp.copy(c.geometry.boundingBox).applyMatrix4(rel.copy(inv).multiply(c.matrixWorld));
      box.union(tmp);
    });
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(Math.max(0.05, size.x), Math.max(0.05, size.y), Math.max(0.05, size.z)));
    mesh.matrixWorld.copy(o.matrixWorld).multiply(new THREE.Matrix4().makeTranslation(ctr.x, ctr.y, ctr.z));
    mesh.matrixAutoUpdate = false; mesh.updateWorldMatrix = () => {};
    this.game.physics.addStaticMesh(mesh, { kind: 'world', surface: 'metal', piece, auto: true });
    this.autoColliders = (this.autoColliders || 0) + 1;
  }

  /** World-space boxes of every grating mesh (catwalk decks, corridor floor grilles) for footstep surfaces. */
  collectGrates() {
    this.grates = [];
    const bb = new THREE.Box3(), m = new THREE.Matrix4();
    this.root.traverse((o) => {
      if (!o.isMesh || o.userData.isCollider || !o.material || !/Grate/i.test(o.material.name || '')) return;
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      const n = o.isInstancedMesh ? o.count : 1;
      for (let i = 0; i < n; i++) {
        if (o.isInstancedMesh) { o.getMatrixAt(i, m); m.premultiply(o.matrixWorld); } else m.copy(o.matrixWorld);
        bb.copy(o.geometry.boundingBox).applyMatrix4(m);
        const sz = bb.getSize(_p);
        if (sz.y > 0.6) continue; // vertical grilles / vents are not floors
        this.grates.push({ x0: bb.min.x, x1: bb.max.x, z0: bb.min.z, z1: bb.max.z, y0: bb.min.y - 0.12, y1: bb.max.y + 0.12 });
      }
    });
  }

  /** Footstep surface at a floor point: 'grate' over grating, else 'plate'. */
  surfaceAt(p) {
    for (const g of this.grates || []) if (p.x >= g.x0 && p.x <= g.x1 && p.z >= g.z0 && p.z <= g.z1 && p.y >= g.y0 && p.y <= g.y1) return 'grate';
    return 'plate';
  }

  linkFixture(def) {
    // find fixture object near this light and give its emissive meshes an own material instance
    let best = null, bd = 0.8;
    for (const f of this.fixtureMeshes) { const dd = f.position.distanceTo(def.pos); if (dd < bd) { bd = dd; best = f; } }
    if (!best) return;
    best.traverse((o) => {
      if (o.isMesh && !o.userData.isCollider && o.material && o.material.userData && o.material.userData.intensity) {
        const inst = this.game.materials.emissiveInstance(o.material.name);
        if (inst) { o.material = inst; this.game.lights.link(def, inst); }
      }
    });
  }

  addProp(pd, kit, zoneGroup) {
    const { physics } = this.game;
    const inst = kit.instantiate(pd.piece);
    const o = inst.object;
    o.position.set(...pd.pos); o.rotation.copy(placeEuler(pd));
    const group = zoneGroup(new THREE.Vector3(...pd.pos).add(new THREE.Vector3(0, 0.5, 0)));
    group.add(o);
    o.updateWorldMatrix(true, true);
    const prop = { def: pd, object: o, id: pd.id, pickup: pd.pickup || null };
    if (pd.dynamic) {
      const box = new THREE.Box3();
      o.traverse((c) => { if (c.isMesh && !c.userData.isCollider) { c.geometry.computeBoundingBox(); box.union(c.geometry.boundingBox.clone().applyMatrix4(new THREE.Matrix4().copy(o.matrixWorld).invert().multiply(c.matrixWorld))); } });
      const size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
      // re-parent at scene level so physics can drive world transform
      this.game.scene.attach(o);
      const isCyl = /barrel|cylinder|tank/.test(pd.piece);
      const shape = isCyl ? { type: 'cylinder', hh: size.y / 2, r: Math.max(size.x, size.z) / 2, offset: ctr } : { type: 'box', hx: size.x / 2, hy: size.y / 2, hz: size.z / 2, offset: ctr };
      prop.phys = physics.addDynamic(o, shape, { mass: isCyl ? 35 : 25, info: { kind: 'prop', prop } });
    } else {
      for (const c of inst.colliders) physics.addStaticMesh(c, { kind: 'world', surface: 'metal', piece: pd.piece });
    }
    this.props.push(prop);
    return prop;
  }

  /** Visible zone set for a camera position. */
  visibleSet(pos, fallback) {
    const z = this.zoneAt(pos) || (fallback && this.zoneAt(fallback)) || this.currentZone;
    if (z) this.currentZone = z;
    const zone = this.zones.get(this.currentZone);
    return new Set(zone ? zone.def.see : [...this.zones.keys()]);
  }

  /** Show exactly the zones in `vis` (and their fog volumes). */
  show(vis) {
    for (const [id, z] of this.zones) z.group.visible = vis.has(id);
    for (const f of this.fogVolumes) f.visible = vis.has(f.userData.zone);
  }

  update(dt, camera, player) {
    const vis = this.visibleSet(camera.position, player && player.position);
    this.visible = vis;
    this.show(vis);
    for (const d of this.doors) d.update(dt, player);
    // triggers
    if (player) {
      const p = player.position;
      for (const t of this.triggers) {
        const inside = t.box.containsPoint(p);
        if (inside && !t.inside && !(t.once && t.fired)) { t.fired = true; this.game.events.emit('trigger', t.id, t); }
        t.inside = inside;
      }
    }
    return vis;
  }
}

function surfaceOf(mesh) {
  const n = (mesh.material && mesh.material.name) || '';
  if (/Grate/.test(n)) return 'grate';
  return 'metal';
}
