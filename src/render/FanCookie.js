// Procedural rotor cookie for one pool spot light. The light sits behind an axial fan and this mask projects the
// fan's own geometry (seven twisted blades turning with the rotor, the four static nacelle struts, the hub and the
// housing opening) into everything the light reaches. Our VolumetricLightingModel sets `context.positionWorld` to
// each ray sample, so the haze shafts are chopped by the turning rotor too, without spending a shadow map.
//
// three's SpotLightNode calls `light.colorNode(lightCoord)` and multiplies the result into the light colour inside
// the spot frustum. The mask ignores lightCoord: it intersects the light→point ray with the blade plane in world
// space, so it lines up with the rotor mesh exactly (blade k sits at 2πk/7 + rotation.z in the fan's local XY).
import * as THREE from 'three/webgpu';
import { Fn, uniform, vec2, vec3, float, dot, max, atan, length, mix, smoothstep, saturate, cos, fract, step, positionWorld } from 'three/tsl';

const TAU = Math.PI * 2;

export function makeFanCookie(light) {
  const u = {
    on: uniform(0),
    center: uniform(new THREE.Vector3()),   // blade-plane centre (rotor origin)
    axis: uniform(new THREE.Vector3(0, 0, 1)), // fan axis (out of the housing)
    ax: uniform(new THREE.Vector3(1, 0, 0)),   // fan local X / Y in world space
    ay: uniform(new THREE.Vector3(0, 1, 0)),
    lpos: uniform(new THREE.Vector3()),
    rot: uniform(0),                           // rotor angle (blades.rotation.z)
  };
  // eslint-disable-next-line no-unused-vars
  light.colorNode = Fn(([coord], builder) => {
    const P = builder.context.positionWorld || builder.material?.receivedShadowPositionNode || positionWorld;
    const D = P.sub(u.lpos);
    const t = dot(u.center.sub(u.lpos), u.axis).div(max(dot(D, u.axis), 1e-3));
    const B = u.lpos.add(D.mul(t)).sub(u.center);
    const bx = dot(B, u.ax), by = dot(B, u.ay);
    const r = length(vec2(bx, by));
    const th = atan(by, bx);
    // blades: r 0.42–2.02, chord 0.52 → 0.8 m, pitch 40° → 18° (projected half-width ≈ 0.2 → 0.37 m)
    const sector = TAU / 7;
    const a = fract(th.sub(u.rot).div(sector).add(0.5)).sub(0.5).abs().mul(sector); // angle to the nearest blade axis
    const rr = r.clamp(0.42, 2.02);
    const pitch = mix(0.698, 0.314, saturate(rr.sub(0.42).div(1.6)));
    const half = mix(0.26, 0.4, saturate(rr.sub(0.42).div(1.33))).mul(cos(pitch));
    const hw = half.div(rr);
    const soft = float(0.035); // light-source penumbra; also keeps the sparse fog samples from aliasing
    const blade = float(1).sub(smoothstep(hw.sub(soft), hw.add(soft), a))
      .mul(smoothstep(0.36, 0.46, r)).mul(float(1).sub(smoothstep(1.96, 2.06, r)));
    const hub = float(1).sub(smoothstep(0.5, 0.62, r));
    const sa = fract(th.sub(Math.PI / 4).div(Math.PI / 2).add(0.5)).sub(0.5).abs().mul(Math.PI / 2).mul(r); // tangential distance to a strut
    const strut = float(1).sub(smoothstep(0.05, 0.1, sa)).mul(step(0.55, r));
    const open = float(1).sub(smoothstep(2.04, 2.14, r));
    const occ = max(max(blade, hub), strut);
    const m = open.mul(float(1).sub(occ.mul(0.96)));
    return vec3(mix(float(1), m, u.on));
  });
  return {
    /** Point the mask at a light def's `cookie` ({ center, axis, x, y, rot() }), or disable it (null / no cookie). */
    set(d) {
      const c = d && d.cookie;
      if (!c) { u.on.value = 0; return; }
      u.on.value = 1;
      u.center.value.copy(c.center); u.axis.value.copy(c.axis); u.ax.value.copy(c.x); u.ay.value.copy(c.y);
      u.lpos.value.copy(d.pos);
      u.rot.value = c.rot ? c.rot() : 0;
    },
  };
}
