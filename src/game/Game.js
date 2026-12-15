// Game: owns every subsystem and runs the frame loop.
// Order per frame: input → player (intent, movement, avatar, weapon) → physics → enemies → camera →
// level (zones, doors, triggers) → lights → machines → FX → script → audio → UI → post/render.
import * as THREE from 'three/webgpu';
import { createRenderer, renderPixelRatio } from '../core/Renderer.js';
import { MaterialLibrary } from '../render/Materials.js';
import { PostFX } from '../render/PostFX.js';
import { fogGlobal } from '../render/Volumetrics.js';
import { LightManager } from '../render/Lights.js';
import { ContactShadows } from '../render/ContactShadows.js';
import { createEnvironmentMap } from '../render/Environment.js';
import { Probes } from '../render/Probes.js';
import { FX } from '../render/FX.js';
import { Physics } from '../physics/Physics.js';
import { Input } from '../core/Input.js';
import { KitLibrary } from '../world/Kit.js';
import { Level } from '../world/Level.js';
import { buildLayout } from '../world/LevelLayout.js';
import { Machines } from '../world/Machines.js';
import { Player } from '../actors/Player.js';
import { CameraRig } from '../actors/CameraRig.js';
import { Enemies } from '../actors/Enemies.js';
import { GameScript } from './GameScript.js';
import { Sound } from './Sound.js';
import { UI } from '../ui/UI.js';
import { makeFlashlightCookie } from '../render/Cookies.js';

export class Emitter {
  constructor() { this.h = new Map(); }
  on(ev, fn) { if (!this.h.has(ev)) this.h.set(ev, []); this.h.get(ev).push(fn); return () => this.off(ev, fn); }
  off(ev, fn) { const l = this.h.get(ev); if (l) { const i = l.indexOf(fn); if (i >= 0) l.splice(i, 1); } }
  emit(ev, ...a) { const l = this.h.get(ev); if (l) for (const fn of [...l]) { try { fn(...a); } catch (e) { console.error('[event ' + ev + ']', e); } } }
}

class NullAudio {
  // every method is a no-op; 'then' must stay undefined or `await audio` would hang forever
  constructor() { const noop = () => null; return new Proxy(this, { get: (t, k) => (k === 'then' ? undefined : k in t ? t[k] : noop) }); }
}

export class Game {
  /** @param gfx GraphicsSettings (core/Settings.js) */
  constructor(container, gfx) {
    this.container = container;
    this.gfx = gfx;
    this.resScale = 1; // dynamic-resolution factor on the quality's pixel ratio
    this.dyn = { avg: 1 / 60, t: 0, retry: 10, up: false };
    this.lastTick = 0;
    this.params = new URLSearchParams(location.search);
    this.events = new Emitter();
    this.state = 'loading';
    this.time = 0; this.frame = 0;
    this.stats = { fps: 0, frameMs: 0, cpuMs: 0, drawCalls: 0, triangles: 0 };
    this.god = this.params.has('god');
    this.shot = this.params.has('shot');
    this.noRender = this.params.has('norender');
  }

  async init(onProgress = () => {}) {
    const P = this.params, q = this.gfx.quality;
    // stages overlap (downloads run under the set-up steps): never report less than what is already shown
    let shown = 0;
    const report = onProgress;
    onProgress = (f, label) => report(shown = Math.max(shown, f), label);
    onProgress(0.02, 'Renderer');
    this.renderer = await createRenderer({ container: this.container, quality: q });
    const renderer = this.renderer;
    const deviceLost = renderer.onDeviceLost;
    renderer.onDeviceLost = (info) => {
      deviceLost.call(renderer, info);
      renderer.setAnimationLoop(null);
      this.audio?.suspend?.();
      this.events.emit('devicelost', info);
    };
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x000000);
    this.camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.05, 260);
    this.scene.add(this.camera);
    onProgress(0.06, 'Materials');
    this.materials = new MaterialLibrary(q);
    await this.materials.init();
    // the big downloads (kit models, sounds) start now and run under the physics / post-processing set-up
    this.kit = new KitLibrary(this.materials);
    const kitLoaded = this.kit.load(undefined, (f) => onProgress(0.3 + f * 0.3, 'Ship structure'));
    const audioLoaded = this.loadAudio();
    onProgress(0.12, 'Physics');
    this.physics = await Physics.create();
    this.lights = new LightManager(this.scene, renderer);
    this.cookies = { flashlight: await this.loadCookie('flashlight').catch(() => null) || makeFlashlightCookie() };
    onProgress(0.18, 'Post-processing');
    this.post = new PostFX(renderer, this.scene, this.camera);
    // environment: per-zone reflection probes (the procedural room stands in until they are captured)
    this.probes = new Probes(this, createEnvironmentMap(renderer, { strength: 0.6 }));
    this.scene.environmentNode = this.probes.node;
    this.scene.environmentIntensity = parseFloat(P.get('envint') || '1');
    this.events.on('power', () => this.probes.invalidate(1.6)); // after the surge has settled
    // contact shadows for the shadow-mapless pool lights (?cs=0 or ?fx=-cs to compare; off at Low lighting)
    if (q.contact && P.get('cs') !== '0' && !(P.get('fx') || '').split(',').includes('-cs') && this.post.scenePass) {
      this.contact = new ContactShadows(renderer, this.camera);
      this.contact.setSource(this.post.scenePass.getTexture('depth'));
      this.lights.enableContactShadows(this.contact, q.contact);
      window.__cs = this.contact;
    }
    if (P.get('exposure')) this.post.params.exposure.value = parseFloat(P.get('exposure'));
    this.baseExposure = this.post.params.exposure.value;
    if (P.get('fogk')) fogGlobal.value = parseFloat(P.get('fogk'));
    window.__fogGlobal = fogGlobal;
    window.__THREE = THREE; // test tooling (tools/shots/logic.mjs passes it to per-frame scripts as THREE)
    onProgress(0.22, 'Audio');
    this.audio = await audioLoaded;
    this.sound = new Sound(this);
    this.lights.onFlicker = (pos) => this.sound.play('fluoro_flicker', { position: pos });
    // shorted fixtures (`sparks` on the light def) spit sparks as the tube re-strikes; the first arc of a burst crackles
    this.lights.onArc = (d, first) => {
      const p = this.fx && this.fx.arcSparks(d.pos, d.sparks);
      if (p && first) this.sound.play('spark', { position: p, refDistance: 2.5, maxDistance: 30 });
    };
    onProgress(0.3, 'Ship structure');
    await kitLoaded;
    this.layout = buildLayout();
    this.level = new Level(this);
    await this.level.build(this.layout, this.kit);
    this.probes.build(this.level);
    onProgress(0.66, 'Machinery');
    this.machines = new Machines(this, this.level);
    this.fx = new FX(this);
    await this.fx.loadAssets();
    this.fx.initLevel(this.level);
    onProgress(0.72, 'Engineer');
    this.cameraRig = new CameraRig(this.camera, this.physics);
    this.player = new Player(this);
    const start = this.startOverride() || this.layout.playerStart;
    await this.player.init(start);
    this.cameraRig.yaw = this.player.yaw + Math.PI; this.cameraRig.pivot.copy(this.player.position).add(new THREE.Vector3(0, 1.58, 0));
    onProgress(0.82, 'Creatures');
    this.enemies = new Enemies(this);
    await this.enemies.load();
    this.input = new Input(renderer.domElement);
    this.script = new GameScript(this);
    this.ui = new UI(this);
    this.script.init();
    onProgress(0.9, 'Compiling shaders');
    if (!this.noRender) await this.warmup((f) => onProgress(0.9 + f * 0.09, 'Compiling shaders'));
    onProgress(1, 'Ready');
    this.timer = new THREE.Timer();
    this.timer.connect?.(document);
    addEventListener('resize', () => this.resize());
    this.resize();
    this.state = this.shot ? 'playing' : 'title';
    if (this.shot) this.setupShot();
  }

  startOverride() {
    const s = this.params.get('spawn');
    if (!s) return null;
    const [x, y, z] = s.split(',').map(Number);
    return { pos: [x, y, z], yaw: parseFloat(this.params.get('yaw') || '0') };
  }

  async loadAudio() {
    if (this.params.has('mute')) return new NullAudio();
    try {
      // literal path so the production build bundles the audio engine (code-split chunk)
      const mod = await import('../audio/AudioEngine.js');
      const AE = mod.AudioEngine || mod.default;
      const a = new AE();
      await a.init({ manifestUrl: import.meta.env.BASE_URL + 'assets/audio/manifest.json' });
      return a;
    } catch (e) {
      console.warn('[audio] engine unavailable:', e.message);
      return new NullAudio();
    }
  }

  /**
   * Build every render pipeline before the title appears. A pipeline first met at draw time is compiled
   * synchronously and stalls the GPU process: the page froze for up to a minute after loading and again whenever
   * a zone, a creature or a culled object first came into view (a stall long enough gets the GPU process killed).
   */
  async warmup(onProgress) {
    this.cameraRig.update(1 / 60, this.player.position, { lookX: 0, lookY: 0 }, { aiming: false, sprinting: false });
    const vis = this.level.update(0, this.camera, this.player);
    this.lights.update(0, this.camera, vis);
    // everything the game can ever draw goes in: all zones, fog volumes, idle effects and creature templates
    // visible, no frustum culling
    const r = this.renderer, pass = this.post.scenePass, undo = [];
    for (const t of Object.values(this.enemies.templates)) { this.scene.add(t.scene); undo.push(() => this.scene.remove(t.scene)); }
    this.scene.traverse((o) => {
      if (!o.visible && !o.userData.isCollider) { o.visible = true; undo.push(() => { o.visible = false; }); }
      if (o.frustumCulled && (o.isMesh || o.isLine || o.isPoints || o.isSprite)) { o.frustumCulled = false; undo.push(() => { o.frustumCulled = true; }); }
    });
    // the scene pass, asynchronously, against its own target and MRT layout (`renderer.compileAsync(scene, camera)`
    // alone builds pipelines for the canvas, which no frame uses)
    const target = r.getRenderTarget(), mrt = r.getMRT(), size = r.getDrawingBufferSize(new THREE.Vector2());
    pass.setSize(size.x, size.y);
    r.setRenderTarget(pass.renderTarget);
    r.setMRT(pass.getMRT());
    try { await r.compileAsync(this.scene, this.camera, null, (e) => onProgress(e.loaded / e.total)); }
    catch (e) { console.warn('[warmup] compile', e.message); }
    r.setRenderTarget(target);
    r.setMRT(mrt);
    // one frame of that same everything builds what the compile does not reach (shadow passes, fog volumes,
    // post-processing); then a normal frame. Both finish on the GPU under the loading screen.
    const finished = () => r.backend.device?.queue.onSubmittedWorkDone();
    this.post.render(); await finished();
    for (const fn of undo) fn();
    this.post.render(); await finished();
    this.probes.captureAll(); await finished();
  }

  resize() {
    const w = innerWidth, h = innerHeight;
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(renderPixelRatio(this.gfx.quality, this.resScale));
    this.renderer.setSize(w, h);
  }

  /** Apply the live graphics options (resolution, dynamic resolution, frame limit) after a settings change. */
  applyGraphics() {
    if (!this.gfx.quality.dynamicRes) this.resScale = 1;
    this.resize();
  }

  /** Dynamic resolution: trade pixels for frame rate. The render scale steps down while the smoothed frame time
   *  is over budget and probes back up once it has held; a probe that fails doubles the wait before the next. */
  adaptResolution(rawDt) {
    const q = this.gfx.quality, d = this.dyn;
    if (!q.dynamicRes || this.state !== 'playing') return;
    const budget = 1 / Math.min(q.fpsLimit || 60, 60);
    d.avg += (Math.min(rawDt, budget * 3) - d.avg) * 0.05; // one hitch (shader compile, GC) must not cost a step
    d.t += rawDt;
    if (d.t < 2) return; // let a change settle (its own reallocation hitch included)
    let s = this.resScale;
    if (d.avg > budget * 1.2 && s > 0.6) { s -= 0.1; if (d.up && d.t < 8) d.retry = Math.min(d.retry * 2, 120); d.up = false; }
    else if (d.avg < budget * 1.06 && s < 1 && d.t > d.retry) { s += 0.1; if (d.up) d.retry = 10; d.up = true; }
    else return;
    this.resScale = Math.round(s * 10) / 10;
    d.t = 0; d.avg = budget;
    this.renderer.setPixelRatio(renderPixelRatio(q, this.resScale));
  }

  start() {
    this.renderer.setAnimationLoop((t) => this.tick(t));
  }

  /** Projected-light cookie from the texture library (falls back to the procedural one when absent). */
  async loadCookie(name) {
    const file = this.materials.manifest.cookies && this.materials.manifest.cookies[name];
    if (!file) return null;
    const t = await new THREE.TextureLoader().loadAsync(import.meta.env.BASE_URL + 'assets/textures/' + file);
    t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
    return t;
  }

  /** @param now the display's frame time (ms) from the animation loop */
  tick(now = performance.now()) {
    const cap = this.gfx.quality.fpsLimit;
    if (cap) {
      // frame limiter: skip display refreshes until a frame interval has passed (1 ms slack for refresh rates a
      // hair under the cap), carrying the remainder so the average rate is the cap on any display
      const interval = 1000 / cap, late = now - this.lastTick - interval;
      if (late < -1) return;
      this.lastTick = now - (late > interval ? 0 : Math.max(late, 0));
    }
    const t0 = performance.now();
    this.timer.update();
    const rawDt = this.timer.getDelta();
    this.adaptResolution(rawDt);
    let dt = Math.min(rawDt, 1 / 20);
    if (this.shot) dt = this.shotDt;
    if (this.state === 'paused' || this.state === 'title') dt = this.state === 'title' ? dt : 0;
    this.time += dt; this.frame++;
    const input = this.input.sample();
    if (this.shot && this.shotScript && this.shotScript.length) this.shotDrive(input);
    if (this.inputOverride) { Object.assign(input, this.inputOverride); this.inputOverride = null; } // test bots (one frame)
    if (input.pause && (this.state === 'playing' || this.state === 'paused')) this.ui.togglePause();

    const playing = this.state === 'playing' || this.state === 'dead' || this.state === 'ending';
    const inp = this.state === 'playing' ? input : { ...input, moveX: 0, moveY: 0, lookX: 0, lookY: 0, aim: false, fire: false, firePressed: false, sprint: false, reload: false, interact: false, stomp: false, melee: false };
    if (playing || this.state === 'title') {
      if (!this.noRender) this.probes.update(dt, this.level.currentZone);
      if (inp.flashlight) this.player.flashOn = !this.player.flashOn;
      this.player.update(dt, inp, this.cameraRig);
      this.physics.step(dt);
      this.enemies.update(dt);
      this.cameraRig.update(dt, this.player.position, this.state === 'title' ? { lookX: 0, lookY: 0 } : inp, { aiming: this.player.aiming, sprinting: this.player.sprinting });
      const vis = this.level.update(dt, this.camera, this.player);
      this.lights.update(dt, this.camera, vis);
      this.machines.update(dt);
      this.physics.syncKinematic(); // machine parts' colliders follow their animation (applied next step)
      this.fx.update(dt, this.camera, vis);
      this.script.update(dt, inp);
      this.updateFeedback(dt);
    }
    if (playing) this.sound.update(dt);
    this.audio.update?.(dt);
    this.ui.update(dt, input);
    const t1 = performance.now();
    // shot capture can fast-forward the simulation without paying for frames nobody looks at
    const skip = this.skipFrames > 0; if (skip) this.skipFrames--;
    if (!this.noRender && !skip) { this.post.render(); this.contact?.update(); }
    this.input.endFrame();
    const t2 = performance.now();
    const s = this.stats;
    s.cpuMs = s.cpuMs * 0.9 + (t1 - t0) * 0.1;
    s.frameMs = s.frameMs * 0.9 + (t2 - t0) * 0.1;
    s.fps = 1000 / Math.max(1, s.frameMs);
    const info = this.renderer.info;
    if (info && info.render) { s.drawCalls = info.render.drawCalls; s.triangles = info.render.triangles; }
    window.__stats = { ...s, frame: this.frame, state: this.state, pos: this.player.position.toArray().map((v) => +v.toFixed(2)), zone: this.level.currentZone, enemies: this.enemies.list.length, missing: [...this.kit.missing] };
    if (this.shot) this.shotCheck();
  }

  updateFeedback(dt) {
    const p = this.player, post = this.post.params, m = this.materials;
    // spine health indicator (diegetic) + low health pulse
    const h = p.health / p.maxHealth;
    m.spineHealth.value = THREE.MathUtils.damp(m.spineHealth.value, h, 6, dt);
    m.spinePulse.value = h < 0.31 ? 1 : 0;
    post.damage.value = Math.max(0, post.damage.value - dt * 1.6);
    post.desatFX && (post.desatFX.value = THREE.MathUtils.damp(post.desatFX.value, h < 0.3 ? 0.5 : 0, 3, dt));
    // eye adaptation: zones carry an exposure bias (the vast, dim smelting bay opens the "iris"; mains power
    // closes it a little). Keyed to the camera's zone so cinematics adapt too; dark adaptation is the slow one.
    const ze = this.level.zoneExposure[this.level.currentZone];
    const zk = Array.isArray(ze) ? ze[this.lights.powerOn ? 1 : 0] : (ze || 1);
    const target = this.baseExposure * zk * (this.cameraRig.cinematic?.exposure || 1);
    const cur = post.exposure.value;
    post.exposure.value = THREE.MathUtils.damp(cur, target, (target > cur ? 0.7 : 1.8) * (this.shot ? 8 : 1), dt);
    this.audio.setBreathing?.({ stress: p.stress, health: h, exertion: p.exertion });
    this.audio.setLowHealth?.(h < 0.31 ? 1 - h / 0.31 : 0);
  }

  // ------------------------------------------------------------------ automation (screenshots / tests)
  setupShot() {
    const P = this.params;
    this.shotDt = 1 / parseFloat(P.get('fps') || '30');
    this.shotFrames = parseInt(P.get('frames') || '8', 10);
    this.post.params.fade.value = 1;
    if (P.get('pitch')) this.cameraRig.pitch = parseFloat(P.get('pitch'));
    if (P.get('camyaw')) this.cameraRig.yaw = parseFloat(P.get('camyaw')) * Math.PI / 180;
    else this.cameraRig.yaw = this.player.yaw + Math.PI;
    if (P.get('power') === '1') { this.lights.setPower(true); this.lights.powerT = 10; this.events.emit('power', true); }
    if (P.get('flash') === '0') this.player.flashOn = false;
    this.shotScript = (P.get('act') || '').split(',').filter(Boolean); // e.g. aim,fire@4,walk
    window.__shotGoto = (spec) => this.shotGoto(spec);
    if (P.get('spawnenemy')) {
      for (const s of P.get('spawnenemy').split(';')) { const [type, x, y, z, yaw, st] = s.split(','); this.enemies.spawn({ type, pos: [+x, +y, +z], yaw: +(yaw || 0), mode: 'idle', state: st || 'idle' }); }
    }
  }

  /** Multi-view capture: tools/shots/shoot.mjs --views file.json calls this per view (one page load, one shader compile). */
  shotGoto(spec = {}) {
    window.__shotReady = false;
    if (spec.spawn) this.player.teleport(new THREE.Vector3(...spec.spawn), spec.yaw ?? 0);
    if (spec.camyaw != null) this.cameraRig.yaw = spec.camyaw * Math.PI / 180;
    else if (spec.spawn) this.cameraRig.yaw = this.player.yaw + Math.PI;
    if (spec.pitch != null) this.cameraRig.pitch = spec.pitch;
    if (spec.act !== undefined) this.shotScript = String(spec.act).split(',').filter(Boolean);
    if (spec.js) { try { new Function('g', 'THREE', spec.js)(this, THREE); } catch (e) { console.error('[shot] view js failed', e); } }
    this.skipFrames = spec.skip || 0;
    this.shotStart = this.frame + this.skipFrames; // act frames (fire@N...) count from the first rendered frame of the view
    this.shotFrames = this.frame + this.skipFrames + (spec.frames || 4);
    this.renderer.setAnimationLoop((t) => this.tick(t));
  }

  shotDrive(input) {
    const f = this.frame - (this.shotStart || 0); const acts = this.shotScript || [];
    const has = (a) => acts.some((x) => x === a || x.startsWith(a + '@'));
    const at = (a) => acts.some((x) => x === a + '@' + f);
    input.aim = has('aim');
    input.moveY = has('walk') ? 1 : has('back') ? -1 : 0;
    input.moveX = has('strafe') ? 1 : 0;
    input.sprint = has('run');
    input.firePressed = at('fire');
    input.reload = at('reload');
    input.melee = at('melee');
    input.stomp = at('stomp');
    input.lookX = 0; input.lookY = 0;
  }

  shotCheck() {
    if (this.frame >= this.shotFrames && !window.__shotReady) {
      window.__shotReady = true;
      // stop rendering so the (software) GPU process is free to composite the final frame for the screenshot
      if (!this.params.has('keeprunning')) this.renderer.setAnimationLoop(null);
    }
  }
}
