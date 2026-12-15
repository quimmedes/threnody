// Screen-space contact shadows for the light pool's shadow-mapless lights (fixtures, wall lamps, work lights).
// Only the flashlight and one spot can afford shadow maps, so every other lamp lit props, bodies and the player
// without any shadow: crates and stretchers sat on the deck only through AO. Here a fragment marches a short
// distance toward each such light and tests the march against the depth buffer, which grounds objects with the
// small, sharp shadows the eye uses to read contact.
//
// The forward pass cannot read the depth it is writing, so the march reads LAST frame's depth: after each frame
// the scene pass's depth is linearised into a half-res float target and that frame's view-projection is kept;
// the world-space samples are reprojected with it. Static geometry reprojects exactly; moving bodies lag one
// frame (a few cm at walking speed), which a decimetre-scale contact shadow hides. A thickness window keeps
// distant foreground (the player's back, a pillar between camera and wall) from casting onto what is behind it.
//
// Hooked in as each light's custom shadow node: `light.castShadow = true` with `light.shadow.shadowNode` set,
// three multiplies the node into the light's colour and renders no shadow map for it. Volume (fog) materials
// get 1 so the march never runs inside the volumetric ray march; decals march from their reconstructed surface
// (`material.receivedShadowPositionNode`), the same point three's shadow maps use.
import * as THREE from 'three/webgpu';
import {
  Fn, uniform, texture, float, vec2, vec4, Loop, If, positionWorld, normalWorld, lightPosition, screenUV,
  screenCoordinate, interleavedGradientNoise, frameId, perspectiveDepthToViewZ, cameraPosition, max, min, length,
  dot, smoothstep, step, clamp, fract,
} from 'three/tsl';

const _a = new THREE.Vector3(), _b = new THREE.Vector3();

export class ContactShadows {
  constructor(renderer, camera, { scale = 0.5, steps = 8 } = {}) {
    this.renderer = renderer; this.camera = camera; this.scale = scale; this.steps = steps;
    // r16f: filterable everywhere and renderable on WebGL2; ~1 cm depth precision out to the 22 m fade
    this.rt = new THREE.RenderTarget(2, 2, { type: THREE.HalfFloatType, format: THREE.RedFormat, depthBuffer: false,
      magFilter: THREE.NearestFilter, minFilter: THREE.NearestFilter, generateMipmaps: false });
    this.rt.texture.name = 'ContactShadowDepth';
    this.depthTex = texture(this.rt.texture);
    this.prevVP = uniform(new THREE.Matrix4());
    this.ready = uniform(0);           // 0 until a depth frame exists
    this.length = uniform(0.45);       // march length (m)
    this.thickness = uniform(0.24);    // how deep an occluder is assumed to be (m)
    this.strength = uniform(0.9);
    this.maxDist = uniform(22);        // fade out by this camera distance (m)
    this.debug = uniform(0);
    this.near = uniform(camera.near); this.far = uniform(camera.far);
    this.quad = null; this.lights = [];
    this._size = new THREE.Vector2();
  }

  /** Source: the scene pass's depth texture (the raw texture, not the pass node, so copying never re-renders). */
  setSource(depthTexture) {
    const d = texture(depthTexture);
    const mat = new THREE.NodeMaterial();
    mat.name = 'ContactShadowDepthCopy';
    mat.fragmentNode = vec4(perspectiveDepthToViewZ(d.sample(screenUV).r, this.near, this.far).negate(), 0, 0, 1);
    mat.depthTest = false; mat.depthWrite = false;
    this.quad = new THREE.QuadMesh(mat);
  }

  /** Per-light occlusion node (multiplied into that light's colour). */
  node(light) {
    const cs = this, steps = this.steps;
    return Fn((builder) => {
      const m = builder.material;
      if (m && (m.isVolumeNodeMaterial || m.contactShadows === false)) return float(1);
      if (builder.context && builder.context.shadowPositionWorld) return float(1);
      const recv = m && m.receivedShadowPositionNode;
      const P = recv || positionWorld;
      const toL = lightPosition(light).sub(P);
      const dL = length(toL).max(1e-4);
      const dir = toL.div(dL);
      const camD = length(cameraPosition.sub(P));
      const fade = smoothstep(cs.maxDist, cs.maxDist.mul(0.7), camD).mul(cs.ready);
      // facing test on the interpolated normal (instancing and skinning applied; decals carry the box face's
      // normal: skip it there)
      const facing = recv ? float(1) : step(-0.05, dot(normalWorld, dir));
      // only where the light actually reaches: inside its range and (spots) its cone
      const reach = uniform(new THREE.Vector4()).onRenderUpdate((_, self) => {
        const v = self.value;
        if (light.isSpotLight) {
          _a.setFromMatrixPosition(light.matrixWorld); _b.setFromMatrixPosition(light.target.matrixWorld);
          _b.sub(_a).normalize(); v.set(_b.x, _b.y, _b.z, Math.cos(light.angle));
        } else v.set(0, 0, 0, -2);
        return v;
      });
      const range = uniform(0).onRenderUpdate(() => (light.distance > 0 ? light.distance : 1e4));
      const inCone = step(reach.w, dot(dir.negate(), reach.xyz));
      const live = fade.mul(facing).mul(inCone).mul(step(dL, range));
      const occl = float(0).toVar();
      If(live.greaterThan(0.001).and(dL.greaterThan(0.08)), () => {
        const len = min(cs.length, dL.mul(0.85));
        // per-pixel, per-frame offset along the march: TRAA integrates the banding away
        const jit = fract(interleavedGradientNoise(screenCoordinate.xy).add(frameId.mod(8).toFloat().mul(0.618034)));
        const start = P.add(dir.mul(0.012));
        Loop(steps, ({ i }) => {
          const t = i.toFloat().add(jit).div(steps);
          const s = start.add(dir.mul(len.mul(t.mul(t).mul(0.6).add(t.mul(0.4)))));   // denser near the contact
          const clip = cs.prevVP.mul(vec4(s, 1.0));
          const w = clip.w.max(1e-4);
          const uv0 = clip.xy.div(w).mul(0.5).add(0.5);
          const uv = vec2(uv0.x, uv0.y.oneMinus());
          const onScreen = step(0.0, uv.x).mul(step(uv.x, 1.0)).mul(step(0.0, uv.y)).mul(step(uv.y, 1.0)).mul(step(0.0, clip.w));
          const sceneZ = cs.depthTex.sample(clamp(uv, 0.0, 1.0)).level(0).r;
          const dz = w.sub(sceneZ);
          // bias grows with distance (half-res depth across a grazing floor) and along the march
          const bias = float(0.018).add(w.mul(0.0035));
          const hit = step(bias, dz).mul(step(dz, cs.thickness)).mul(onScreen);
          occl.assign(max(occl, hit.mul(float(1).sub(t.mul(0.55)))));
        });
      });
      // debug 1: the light shows only where the march found an occluder (x40); debug 2: live mask (x1)
      return cs.debug.equal(1).select(occl.mul(40.0), cs.debug.equal(2).select(live.mul(4.0), float(1).sub(occl.mul(cs.strength).mul(fade))));
    })();
  }

  /** Give a pool light contact shadows (it must have no shadow map of its own). */
  attach(light) {
    light.castShadow = true;
    light.shadow.shadowNode = this.node(light);
    this.lights.push(light);
  }

  /** After the frame: keep its depth (linear, half-res) and view-projection for the next frame's march. */
  update() {
    if (!this.quad) return;
    const r = this.renderer, cam = this.camera;
    r.getDrawingBufferSize(this._size);
    const w = Math.max(2, Math.round(this._size.x * this.scale)), h = Math.max(2, Math.round(this._size.y * this.scale));
    if (this.rt.width !== w || this.rt.height !== h) this.rt.setSize(w, h);
    this.near.value = cam.near; this.far.value = cam.far;
    const prev = r.getRenderTarget();
    r.setRenderTarget(this.rt);
    this.quad.render(r);
    r.setRenderTarget(prev);
    this.prevVP.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    this.ready.value = 1;
  }
}
