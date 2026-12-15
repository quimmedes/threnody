// Asset viewer — renders any GLB with the game's real material system, lighting and post FX.
// URL params:
//   model=/assets/models/x.glb  anim=<name|index>  t=<seconds>  speed=<anim speed>
//   cam=x,y,z  target=x,y,z  fov=35  rot=<deg Y>  light=studio|flashlight|corridor|bright
//   shot=1 frames=24  quality=minimum|low|medium|high|ultra  fog=0|1  wet=0..1  floor=0|1  exposure=1
//   scene=test (built-in material/lighting test scene)  hide=<regex of node names to hide>
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createRenderer, getURLParams } from './core/Renderer.js';
import { PRESETS, resolveQuality } from './core/Settings.js';
import { PostFX } from './render/PostFX.js';
import { MaterialLibrary, env as matEnv } from './render/Materials.js';
import { createFogVolume, enableVolumetric } from './render/Volumetrics.js';
import { createEnvironmentMap } from './render/Environment.js';
import { loadGLTF } from './core/Assets.js';
import { RectAreaLightTexturesLib } from 'three/addons/lights/RectAreaLightTexturesLib.js';
THREE.RectAreaLightNode.setLTC(RectAreaLightTexturesLib.init());

const P = getURLParams();
const vec = (s, d) => (s ? s.split(',').map(Number) : d);
const info = document.getElementById('info');

async function main() {
  const renderer = await createRenderer({ quality: resolveQuality(PRESETS[P.quality] || PRESETS.high) });
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);
  const camera = new THREE.PerspectiveCamera(+(P.fov || 35), innerWidth / innerHeight, 0.05, 200);
  camera.position.set(...vec(P.cam, [2.2, 1.6, 3.4]));
  const target = new THREE.Vector3(...vec(P.target, [0, 1.0, 0]));
  camera.lookAt(target);

  scene.environment = createEnvironmentMap(renderer, { strength: 1 });
  scene.environmentIntensity = +(P.envint || 0.35);

  const lib = await new MaterialLibrary(renderer.userData.quality).init();
  matEnv.wetness.value = P.wet !== undefined ? +P.wet : 0.25;
  const post = new PostFX(renderer, scene, camera);
  if (P.exposure) post.params.exposure.value = +P.exposure;

  // --- stage
  if (P.floor !== '0') {
    const floorGeo = new THREE.PlaneGeometry(14, 14, 1, 1).rotateX(-Math.PI / 2);
    // UV0 in meters
    const uvA = floorGeo.getAttribute('uv'); for (let i = 0; i < uvA.count; i++) uvA.setXY(i, uvA.getX(i) * 14, uvA.getY(i) * 14);
    const floor = new THREE.Mesh(floorGeo, lib.get(P.floormat || 'M_DiamondPlate'));
    lib.apply(floor);
    floor.material = lib.get(P.floormat || 'M_DiamondPlate');
    scene.add(floor);
    const wallGeo = new THREE.PlaneGeometry(14, 7);
    const uvW = wallGeo.getAttribute('uv'); for (let i = 0; i < uvW.count; i++) uvW.setXY(i, uvW.getX(i) * 14, uvW.getY(i) * 7);
    const wall = new THREE.Mesh(wallGeo, lib.get('M_PaintedSteel'));
    lib.apply(wall); wall.material = lib.get('M_PaintedSteel');
    wall.position.set(0, 3.5, -4); scene.add(wall);
  }

  // --- lights
  const preset = P.light || 'studio';
  const flash = new THREE.SpotLight(0xf2f6ff, 0, 30, 0.42, 0.55, 2);
  flash.castShadow = true; flash.shadow.mapSize.set(1024, 1024); flash.shadow.bias = -0.0004; flash.shadow.normalBias = 0.02;
  camera.add(flash); camera.add(flash.target); flash.position.set(0.25, -0.1, 0); flash.target.position.set(0, 0, -5);
  scene.add(camera);
  enableVolumetric(flash);
  if (preset === 'studio' || preset === 'bright') {
    const k = preset === 'bright' ? 3 : 1;
    const key = new THREE.SpotLight(0xe8f0ff, 160 * k, 20, 0.55, 0.7, 2);
    key.position.set(-3, 5.5, 3.5); key.target.position.set(0, 0.8, 0); key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0003; key.shadow.normalBias = 0.02;
    scene.add(key, key.target); enableVolumetric(key);
    const rim = new THREE.SpotLight(0x9fd8ff, 120 * k, 20, 0.6, 0.8, 2);
    rim.position.set(2.5, 3.5, -3.5); rim.target.position.set(0, 1.0, 0); scene.add(rim, rim.target); enableVolumetric(rim);
    const fill = new THREE.PointLight(0x4f6a60, 6 * k, 12, 2); fill.position.set(3, 1.2, 3); scene.add(fill);
    flash.intensity = 25;
  } else if (preset === 'flashlight') {
    flash.intensity = 140;
  } else if (preset === 'corridor') {
    const tube = new THREE.RectAreaLight(0xf4f7ff, 25, 0.12, 1.6); tube.position.set(0, 3.0, 0); tube.lookAt(0, 0, 0); scene.add(tube);
    const pt = new THREE.PointLight(0xf4f7ff, 40, 10, 2); pt.position.set(0, 2.8, 0.5); pt.castShadow = true; scene.add(pt); enableVolumetric(pt);
    flash.intensity = 80;
  }

  if (P.fog !== '0') {
    const fog = createFogVolume({ size: [14, 7, 14], position: [0, 3.5, 0], density: +(P.fogd || 0.05), heightFalloff: 0.12, anisotropy: 0.55 });
    post.registerFogVolume(fog);
    scene.add(fog);
  }

  // --- content
  let mixer = null, actions = {}, model = null;
  if (P.scene === 'test') model = buildTestScene(lib);
  else if (P.model) {
    const gltf = await loadGLTF(P.model);
    model = gltf.scene;
    lib.apply(model);
    if (P.hide) { const re = new RegExp(P.hide); model.traverse((o) => { if (re.test(o.name)) o.visible = false; }); }
    if (gltf.animations && gltf.animations.length) {
      mixer = new THREE.AnimationMixer(model);
      for (const clip of gltf.animations) actions[clip.name] = mixer.clipAction(clip);
      const names = Object.keys(actions);
      const pick = P.anim !== undefined ? (isNaN(+P.anim) ? P.anim : names[+P.anim]) : null;
      if (pick && actions[pick]) { actions[pick].play(); }
      info.textContent = `anims: ${names.join(', ')}`;
    }
    let tris = 0; model.traverse((o) => { if (o.isMesh) tris += (o.geometry.index ? o.geometry.index.count : o.geometry.getAttribute('position').count) / 3; });
    info.textContent += `\ntris: ${Math.round(tris)}`;
  }
  if (model) {
    if (P.rot) model.rotation.y = THREE.MathUtils.degToRad(+P.rot);
    if (P.scale) model.scale.setScalar(+P.scale);
    scene.add(model);
  }

  const shot = P.shot === '1';
  const controls = shot ? null : new OrbitControls(camera, renderer.domElement);
  if (controls) { controls.target.copy(target); controls.update(); }

  addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

  const timer = new THREE.Timer();
  let frame = 0; const frames = +(P.frames || 24);
  const tPose = P.t !== undefined ? +P.t : null;
  const speed = +(P.speed || 1);
  renderer.setAnimationLoop(() => {
    timer.update(); const dt = Math.min(timer.getDelta(), 0.05);
    if (mixer) { if (tPose !== null) mixer.setTime(tPose); else mixer.update(dt * speed); }
    if (controls) controls.update();
    post.render();
    frame++;
    if (shot && frame === frames) {
      window.__stats = { calls: renderer.info.render.drawCalls, triangles: renderer.info.render.triangles, backend: renderer.userData.isWebGPU ? 'webgpu' : 'webgl2' };
      window.__shotReady = true;
    }
  });
}

function buildTestScene(lib) {
  const g = new THREE.Group();
  const names = ['M_PaintedSteel', 'M_PaintedSteelHazard', 'M_BareSteel', 'M_DarkSteel', 'M_RustySteel', 'M_Chrome', 'M_Rubber', 'M_ArmorPlate', 'M_ArmorAccent', 'M_SkinDead', 'M_Flesh', 'M_Bone'];
  names.forEach((n, i) => {
    const geo = new THREE.SphereGeometry(0.32, 96, 64);
    const uvA = geo.getAttribute('uv'); for (let k = 0; k < uvA.count; k++) uvA.setXY(k, uvA.getX(k) * 2, uvA.getY(k) * 1);
    const m = new THREE.Mesh(geo, lib.get(n));
    lib.apply(m); m.material = lib.get(n);
    m.position.set((i % 6) * 0.8 - 2.0, 0.4 + Math.floor(i / 6) * 0.8, 0);
    g.add(m);
  });
  const emis = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.6, 16).rotateZ(Math.PI / 2), lib.get('M_EmissiveWhite'));
  emis.position.set(0, 2.2, -0.6); g.add(emis);
  return g;
}

main().catch((e) => { console.error(e); window.__shotError = String(e && e.stack || e); });
