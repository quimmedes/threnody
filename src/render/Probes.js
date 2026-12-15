// Reflection probes: one small cube map per zone, captured from the lit level itself and used as the scene's
// environment. Metals have nothing but reflections to show (no diffuse), so with a generic dim environment every
// steel surface outside a lamp's direct highlight was black; a probe gives them the zone's own lamps, glow and lit
// walls to reflect, and gives every surface the zone's bounce light as ambient. Dark zones stay dark.
//
// A probe is rendered through the scene pass (same target, MRT layout and camera object as a normal frame, so it
// uses the pipelines the warm-up compiled and costs no shader compilation): six 90-degree views, each copied from
// the pass's colour target into a cube face. three prefilters the cube for roughness (PMREM) on first use.
import * as THREE from 'three/webgpu';
import { pmremTexture, mix, uniform, texture, uv, vec4 } from 'three/tsl';

const MAX_RADIANCE = 6; // lamp cores and halos are far brighter than anything else: unclamped they sparkle in reflections
const FADE = 0.7;       // seconds to cross-fade between two zones' probes
const _size = new THREE.Vector2();

export class Probes {
  /** @param fallback PMREM texture shown until a zone's probe exists */
  constructor(game, fallback, size = 128) {
    this.game = game; this.size = size;
    this.from = pmremTexture(fallback); this.to = pmremTexture(fallback);
    this.k = uniform(1);
    /** The environment node for `scene.environmentNode`. */
    this.node = mix(this.from, this.to, this.k);
    this.zones = new Map(); // zone id -> { pos, see, rt, dirty }
    this.current = null;
    this.wait = 0;
    // face orientations exactly as CubeCamera renders them on this backend
    const rig = new THREE.CubeCamera(0.1, 10, null);
    rig.coordinateSystem = game.renderer.coordinateSystem;
    rig.updateCoordinateSystem();
    this.faces = rig.children.map((c) => c.quaternion.clone());
    // copy of the centre square of the scene pass's colour target
    this.scale = uniform(new THREE.Vector2(1, 1));
    const src = texture(game.post.scenePass.getTexture('output'), uv().sub(0.5).mul(this.scale).add(0.5));
    const mat = new THREE.NodeMaterial(); mat.name = 'ProbeCopy';
    mat.fragmentNode = vec4(src.rgb.min(MAX_RADIANCE), 1);
    mat.depthTest = false; mat.depthWrite = false;
    this.copy = new THREE.QuadMesh(mat);
  }

  /** One probe per level zone, at the zone's `probe` position (layout) or eye height at its centre. */
  build(level) {
    for (const [id, z] of level.zones) {
      const c = z.box.getCenter(new THREE.Vector3());
      const pos = z.def.probe ? new THREE.Vector3(...z.def.probe) : c.setY(z.box.min.y + 2.2);
      const rt = new THREE.CubeRenderTarget(this.size, { type: THREE.HalfFloatType, depthBuffer: false });
      this.zones.set(id, { pos, see: new Set(z.def.see), rt, dirty: true });
    }
  }

  captureAll() { for (const p of this.zones.values()) this.capture(p); }

  /** Lighting changed (mains power): recapture every probe, starting `delay` seconds from now. */
  invalidate(delay = 0) { for (const p of this.zones.values()) p.dirty = true; this.wait = delay; }

  capture(p) {
    const g = this.game, r = g.renderer, pass = g.post.scenePass, cam = g.camera, scene = g.scene, fx = g.fx;
    // The zone as a bystander sees it: its own zones visible, its lights at their nominal level, and nothing that
    // is passing through (player, creatures, flashlight, particles). No environment either: a probe must not feed
    // on the previous capture.
    const hidden = [g.player.root, g.player.weapon.laser, fx.spineGlow?.sys.mesh, ...g.enemies.list.map((e) => e.root),
      ...[fx.alpha, fx.add, fx.motes, fx.smoke, fx.wisp, fx.streaks].map((s) => s.mesh)].filter((o) => o && o.visible);
    for (const o of hidden) o.visible = false;
    const lights = [g.player.flashlight, g.player.fill, fx.muzzleLight, fx.impactLight], levels = lights.map((l) => l.intensity);
    for (const l of lights) l.intensity = 0;
    const env = scene.environmentIntensity, contact = g.contact ? g.contact.ready.value : 0;
    scene.environmentIntensity = 0;
    if (g.contact) g.contact.ready.value = 0; // contact shadows march the main view's depth
    g.level.show(p.see);
    g.lights.assign(p.pos, p.see, true);
    if (fx.halo) { fx.updateHalos(p.see); fx.halo.update(0, p.pos, fx.sampler, fx.time); }

    const view = { pos: cam.position.clone(), quat: cam.quaternion.clone(), fov: cam.fov, aspect: cam.aspect };
    r.getDrawingBufferSize(_size);
    const side = Math.min(_size.x, _size.y); // the centre square of the target spans exactly 90 degrees
    pass.setSize(_size.x, _size.y);
    cam.aspect = _size.x / _size.y;
    cam.fov = THREE.MathUtils.radToDeg(2 * Math.atan(_size.y / side));
    cam.updateProjectionMatrix();
    cam.position.copy(p.pos);
    this.scale.value.set(side / _size.x, side / _size.y);
    const target = r.getRenderTarget(), mrt = r.getMRT();
    for (let i = 0; i < 6; i++) {
      cam.quaternion.copy(this.faces[i]);
      cam.updateMatrixWorld();
      r.setMRT(pass.getMRT()); r.setRenderTarget(pass.renderTarget);
      r.render(scene, cam);
      r.setMRT(null); r.setRenderTarget(p.rt, i);
      this.copy.render(r);
    }
    r.setRenderTarget(target); r.setMRT(mrt);
    p.rt.texture.needsPMREMUpdate = true;
    p.dirty = false;

    cam.position.copy(view.pos); cam.quaternion.copy(view.quat); cam.fov = view.fov; cam.aspect = view.aspect;
    cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    scene.environmentIntensity = env;
    if (g.contact) g.contact.ready.value = contact;
    lights.forEach((l, i) => { l.intensity = levels[i]; });
    for (const o of hidden) o.visible = true;
  }

  /**
   * Once a frame, before the level and the lights are updated for the camera (a capture leaves zone visibility and
   * the light pool set up for the probe): recapture one stale probe, the camera's zone first, and fade toward the
   * camera's zone.
   */
  update(dt, zone) {
    const here = this.zones.get(zone) || this.current;
    if ((this.wait -= dt) <= 0) {
      let stale = here && here.dirty ? here : null;
      if (!stale) for (const p of this.zones.values()) if (p.dirty) { stale = p; break; }
      if (stale) this.capture(stale);
    }
    if (here && here !== this.current) {
      this.from.value = this.to.value; this.to.value = here.rt.texture;
      this.k.value = 0; this.current = here;
    }
    this.k.value = Math.min(1, this.k.value + dt / FADE);
  }
}
