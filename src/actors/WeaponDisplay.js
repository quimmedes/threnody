// Rivet Driver magazine readout: a small backlit seven-segment display in a steel housing on the top-rear rail of
// the receiver, tilted up toward the shooter. Diegetic ammo count (visible in the world and in captures, where the
// HTML UI is hidden). Cyan when healthy, amber and blinking when two rivets or fewer remain, segment chase while
// reloading. Drawn into a tiny canvas only when the state changes.
import * as THREE from 'three/webgpu';
import { texture, uniform, vec3, float, uv, sin, time } from 'three/tsl';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { ensureMaskAttribute } from '../render/Materials.js';

// segment polygons for a 1 x 2 cell (x right, y down), classic bevelled bars
const T = 0.17; // bar thickness
const H = T / 2;
const SEG = {
  a: [[H, 0], [1 - H, 0], [1 - T, T], [T, T]],
  b: [[1, H], [1, 1 - H], [1 - H, 1], [1 - T, 1 - H], [1 - T, T]],
  c: [[1, 1 + H], [1, 2 - H], [1 - T, 2 - T], [1 - T, 1 + H], [1 - H, 1]],
  d: [[T, 2 - T], [1 - T, 2 - T], [1 - H, 2], [H, 2]],
  e: [[0, 1 + H], [H, 1], [T, 1 + H], [T, 2 - T], [0, 2 - H]],
  f: [[0, H], [T, T], [T, 1 - H], [H, 1], [0, 1 - H]],
  g: [[H, 1], [T, 1 - H], [1 - T, 1 - H], [1 - H, 1], [1 - T, 1 + H], [T, 1 + H]],
};
const DIGITS = ['abcdef', 'bc', 'abdeg', 'abcdg', 'bcfg', 'acdfg', 'acdefg', 'abc', 'abcdefg', 'abcdfg'];

export class WeaponDisplay {
  constructor(game, gunNode) {
    this.game = game;
    const cv = document.createElement('canvas'); cv.width = 192; cv.height = 96;
    this.cv = cv; this.ctx = cv.getContext('2d');
    this.tex = new THREE.CanvasTexture(cv);
    this.tex.colorSpace = THREE.NoColorSpace; this.tex.generateMipmaps = true; this.tex.minFilter = THREE.LinearMipmapLinearFilter;
    this.tex.anisotropy = 4;
    this.color = uniform(new THREE.Color(0.32, 0.95, 1.0));
    this.intensity = uniform(5.0);
    const mat = new THREE.MeshStandardNodeMaterial();
    const t = texture(this.tex, uv());
    // dark glass with a faint backlight bleed toward the centre; digits emissive
    const vig = float(1).sub(uv().sub(0.5).length().mul(1.1)).clamp(0, 1);
    mat.colorNode = vec3(0.012, 0.016, 0.018);
    mat.roughnessNode = float(0.12);
    mat.metalnessNode = float(0.0);
    const flick = float(1).add(sin(time.mul(61.0)).mul(0.015));
    mat.emissiveNode = vec3(this.color).mul(this.intensity).mul(t.r.add(t.g.mul(0.045)).add(vig.mul(0.01))).mul(flick);
    this.mat = mat;
    // housing: low steel box on the rail with a slightly larger bezel lip around the glass
    const housing = new THREE.Group(); housing.name = 'ammo_readout';
    const gm = game.materials.get('M_GunMetal');
    const boxGeo = new RoundedBoxGeometry(0.06, 0.03, 0.04, 2, 0.004); // machined edges catch the light
    ensureMaskAttribute(boxGeo); // M_GunMetal reads the Mask (a missing attribute reads as 0: fully occluded)
    const box = new THREE.Mesh(boxGeo, gm);
    box.position.set(0, -0.012, 0); // sunk into the rail
    const glass = new THREE.Mesh(new THREE.PlaneGeometry(0.052, 0.026), mat);
    glass.rotation.set(-Math.PI / 2, 0, Math.PI); glass.position.set(0, 0.0032, 0);
    for (const m of [box]) { m.castShadow = true; m.receiveShadow = true; }
    housing.add(box, glass);
    // mesh-local frame of the RivetDriver: +Y up, +Z toward the muzzle, -X is the shooter's right
    housing.position.set(0, 0.172, -0.034);
    housing.rotation.set(-0.52, 0, 0); // tip the face back toward the shooter (~30 deg)
    gunNode.add(housing);
    this.housing = housing;
    this.state = '';
    this.draw(10, 30, 'ok', 0);
  }

  seg(ctx, x, y, w, h, on, skew) {
    // draw all segments: lit ones in red channel, ghost (unlit) ones in green channel
    for (const k of 'abcdefg') {
      const poly = SEG[k];
      ctx.beginPath();
      poly.forEach(([px, py], i) => {
        const X = x + px * w - (py - 1) * skew * h * 0.5; const Y = y + py * h * 0.5;
        if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
      });
      ctx.closePath();
      ctx.fillStyle = on.includes(k) ? 'rgb(255,0,0)' : 'rgb(0,255,0)';
      ctx.fill();
    }
  }

  draw(mag, reserve, mode, chase) {
    const c = this.ctx, W = this.cv.width, Hh = this.cv.height;
    c.globalCompositeOperation = 'source-over';
    c.fillStyle = '#000'; c.fillRect(0, 0, W, Hh);
    c.globalCompositeOperation = 'lighter';
    const big = (n, i) => {
      const s = mode === 'reload' ? ['a', 'b', 'c', 'd', 'e', 'f'][(chase + i * 3) % 6] : DIGITS[n];
      this.seg(c, 10 + i * 52, 12, 42, 72, s, 0.12);
    };
    const m = Math.max(0, Math.min(99, mag));
    big(Math.floor(m / 10), 0); big(m % 10, 1);
    // reserve: three small digits, top right
    const r = Math.max(0, Math.min(999, reserve));
    const rs = String(r).padStart(3, '0');
    for (let i = 0; i < 3; i++) this.seg(c, 124 + i * 21, 14, 16, 28, DIGITS[+rs[i]], 0.12);
    // magazine pips: 10 small bars under the reserve, lit up to the count
    for (let i = 0; i < 10; i++) {
      c.fillStyle = i < m ? 'rgb(255,0,0)' : 'rgb(0,255,0)';
      c.fillRect(124 + i * 6.2, 58, 4.2, 18);
    }
    this.tex.needsUpdate = true;
  }

  update(dt, weapon) {
    const low = weapon.mag <= 2;
    const mode = weapon.reloading ? 'reload' : low ? 'low' : 'ok';
    const chase = weapon.reloading ? Math.floor(performance.now() / 70) : 0;
    const key = `${weapon.mag}|${weapon.reserve}|${mode}|${chase}`;
    if (key !== this.state) { this.state = key; this.draw(weapon.mag, weapon.reserve, mode, chase); }
    const target = low && !weapon.reloading ? [1.0, 0.42, 0.08] : [0.32, 0.95, 1.0];
    const cl = this.color.value; const k = Math.min(1, dt * 10);
    cl.r += (target[0] - cl.r) * k; cl.g += (target[1] - cl.g) * k; cl.b += (target[2] - cl.b) * k;
    const blink = low && !weapon.reloading ? (Math.sin(performance.now() / 1000 * 2 * Math.PI * 2.2) > -0.2 ? 1 : 0.25) : 1;
    // brighter when aiming (backlight boost), dim at rest
    const aim = weapon.player.aiming ? 1 : 0.55;
    this.intensity.value = 5.0 * blink * aim;
  }
}
