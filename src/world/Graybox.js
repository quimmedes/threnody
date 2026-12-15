// Development fallback geometry for kit pieces that are not (yet) available as GLB.
// Dimensions follow docs/briefs/architecture.md so layouts stay valid when real kits arrive.
import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

function box(w, h, d, x, y, z, ry = 0) {
  const g = new THREE.BoxGeometry(w, h, d);
  // UV0 in meters (per-face box projection)
  const pos = g.getAttribute('position'), nrm = g.getAttribute('normal'), uv = g.getAttribute('uv');
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i) + x, py = pos.getY(i) + y, pz = pos.getZ(i) + z;
    const nx = Math.abs(nrm.getX(i)), ny = Math.abs(nrm.getY(i));
    if (nx > 0.5) uv.setXY(i, pz, py); else if (ny > 0.5) uv.setXY(i, px, pz); else uv.setXY(i, px, py);
  }
  g.translate(x, y, z);
  if (ry) g.rotateY(ry);
  return g;
}

/** Square-section strut between (x,y0,z0) and (x,y1,z1) in the YZ plane. */
function brace(x, y0, z0, y1, z1, t) {
  const dy = y1 - y0, dz = z1 - z0, L = Math.hypot(dy, dz);
  const g = new THREE.BoxGeometry(t, L, t);
  g.rotateX(Math.atan2(dz, dy));
  g.translate(x, (y0 + y1) / 2, (z0 + z1) / 2);
  return g;
}

const M = (name) => { const m = new THREE.MeshStandardMaterial(); m.name = name; return m; };

function meshes(groupsByMat, name) {
  const root = new THREE.Group(); root.name = name;
  const col = [];
  for (const [mat, geos] of Object.entries(groupsByMat)) {
    if (!geos.length) continue;
    const g = mergeGeometries(geos, false);
    const m = new THREE.Mesh(g, M(mat)); m.name = name + '_' + mat; root.add(m);
    if (mat !== 'M_EmissiveWhite') col.push(m);
  }
  return { root, colliders: col };
}

// --- corridor cross-section helpers (interior x∈[-1.5,1.5], y∈[0,3])
function corridorShell(len, opts = {}) {
  const S = [], D = [], P = [], E = [], R = [];
  const leftOpen = opts.leftOpen, rightOpen = opts.rightOpen;
  D.push(box(3.4, 0.2, len, 0, -0.1, len / 2));                 // floor
  P.push(box(3.4, 0.25, len, 0, 3.125, len / 2));               // ceiling
  if (!leftOpen) S.push(box(0.25, 3.0, len, -1.625, 1.5, len / 2)); // left wall
  if (!rightOpen) S.push(box(0.25, 3.0, len, 1.625, 1.5, len / 2)); // right wall
  // ceiling pipes
  for (const [x, r] of [[-0.9, 0.09], [-0.65, 0.06], [0.8, 0.11]]) {
    const c = new THREE.CylinderGeometry(r, r, len, 12); c.rotateX(Math.PI / 2); c.translate(x, 2.8, len / 2); R.push(c);
  }
  // light strip
  E.push(box(0.08, 0.04, 1.4, 0, 2.97, len / 2));
  return { M_PaintedSteel: S, M_DiamondPlate: D, M_DarkSteel: P, M_EmissiveWhite: E, M_BareSteel: R };
}

function merge(a, b) { for (const k in b) (a[k] = a[k] || []).push(...b[k]); return a; }

const BUILDERS = {
  corr_straight_a: () => corridorShell(4),
  corr_straight_b: () => corridorShell(4),
  corr_straight_c: () => corridorShell(4),
  corr_vent: () => corridorShell(4),
  corr_rib: () => ({ M_DarkSteel: [box(0.35, 3.6, 0.35, -1.45, 1.5, 0), box(0.35, 3.6, 0.35, 1.45, 1.5, 0), box(3.4, 0.35, 0.35, 0, 2.95, 0)] }),
  corr_end: () => ({ M_PaintedSteel: [box(3.4, 3.2, 0.3, 0, 1.5, 0.15)] }),
  corr_corner: () => {
    // enters at z=0 heading +Z, exits toward +X at (2,0,2)
    const g = { M_DiamondPlate: [box(4, 0.2, 4, 0, -0.1, 2)], M_DarkSteel: [box(4, 0.25, 4, 0, 3.125, 2)], M_PaintedSteel: [box(0.25, 3, 4, -1.625, 1.5, 2), box(4, 3, 0.25, 0, 1.5, 3.875), box(0.5, 3, 0.25, 1.75, 1.5, 0.125)] };
    return g;
  },
  corr_t: () => {
    const g = corridorShell(4, { rightOpen: true });
    g.M_PaintedSteel.push(box(0.25, 3, 0.5, 1.625, 1.5, 0.25), box(0.25, 3, 0.5, 1.625, 1.5, 3.75));
    return g;
  },
  door_frame: () => ({ M_PaintedSteelHazard: [box(0.4, 3.2, 0.5, -1.7, 1.5, 0), box(0.4, 3.2, 0.5, 1.7, 1.5, 0), box(3.8, 0.4, 0.5, 0, 3.1, 0)] }),
  door_leaf_l: () => ({ M_PaintedSteel: [box(1.5, 3.0, 0.22, -0.75, 1.5, 0)] }),
  door_leaf_r: () => ({ M_PaintedSteel: [box(1.5, 3.0, 0.22, 0.75, 1.5, 0)] }),
  airlock_room: () => roomShell(6, 6, 4, { zNeg: 3.0, zPos: 3.0 }),
  junction_room: () => {
    const g = roomShell(12, 12, 7, { zNeg: 3.0, zPos: 3.0, xPos: 3.0, windowXNeg: true });
    // mezzanine along +X side
    g.M_Grate = [box(3, 0.08, 12, 4.5, 3.5, 0)];
    g.M_DarkSteel = (g.M_DarkSteel || []).concat([box(0.2, 3.5, 0.2, 3.1, 1.75, -5.8), box(0.2, 3.5, 0.2, 3.1, 1.75, 5.8)]);
    return g;
  },
  // molten slag run-off channel on the pit floor: steel trough, 10 m along local Z, glowing melt surface
  pit_slag_channel_10m: () => ({
    M_DarkSteel: [box(0.25, 0.6, 10, -0.8, 0.3, 5), box(0.25, 0.6, 10, 0.8, 0.3, 5), box(1.85, 0.12, 10, 0, 0.06, 5)],
    M_RustySteel: [box(0.35, 0.08, 10, -0.8, 0.64, 5), box(0.35, 0.08, 10, 0.8, 0.64, 5)],
    M_Molten: [box(1.35, 0.06, 10, 0, 0.42, 5)],
  }),
  // origin floor centre; 16 m long along local Z; corridor doorway in the -Z end wall; track edge open on -X
  tram_platform: () => {
    const g = { M_DiamondPlate: [box(8, 0.3, 16, 0, -0.15, 0)], M_PaintedSteel: [box(0.3, 6, 16, 4.15, 3, 0), box(8, 6, 0.3, 0, 3, 8.15)], M_DarkSteel: [box(8.6, 0.3, 16, 0, 6.15, 0)] };
    g.M_PaintedSteel.push(box(2.5, 6, 0.3, -2.75, 3, -8.15), box(2.5, 6, 0.3, 2.75, 3, -8.15), box(3, 3, 0.3, 0, 4.5, -8.15));
    return g;
  },
  catwalk_4m: () => ({ M_Grate: [box(1.6, 0.05, 4, 0, -0.025, 2)], M_DarkSteel: [box(0.06, 0.15, 4, -0.8, -0.1, 2), box(0.06, 0.15, 4, 0.8, -0.1, 2)], M_PaintedSteelHazard: [box(0.05, 0.05, 4, -0.8, 1.05, 2), box(0.05, 0.05, 4, 0.8, 1.05, 2)] }),
  catwalk_platform_4x4: () => ({ M_Grate: [box(4, 0.05, 4, 0, -0.025, 2)], M_DarkSteel: [box(4, 0.15, 0.06, 0, -0.1, 0.03), box(4, 0.15, 0.06, 0, -0.1, 3.97)] }),
  // hall pieces: origin at bottom centre, interior face toward local +Z (matches kit_hall.glb convention)
  hall_wall_10m: () => ({ M_DarkSteel: [box(10, 40, 0.6, 0, 20, -0.3)], M_PaintedSteel: [box(1.2, 40, 1.2, -4.4, 20, 0.6), box(1.2, 40, 1.2, 4.4, 20, 0.6)] }),
  hall_wall_10m_window: () => ({ // 8 x 3 m opening, sill at local y 25 (1 m above the catwalk deck)
    M_DarkSteel: [box(10, 25, 0.6, 0, 12.5, -0.3), box(10, 12, 0.6, 0, 34, -0.3), box(1, 3, 0.6, -4.5, 26.5, -0.3), box(1, 3, 0.6, 4.5, 26.5, -0.3)],
    M_PaintedSteel: [box(1.2, 40, 1.2, -4.4, 20, 0.6), box(1.2, 40, 1.2, 4.4, 20, 0.6)] }),
  hall_wall_10m_door: () => ({ // 3 x 3 m opening at local y 24..27 (catwalk deck level)
    M_DarkSteel: [box(10, 24, 0.6, 0, 12, -0.3), box(10, 13, 0.6, 0, 33.5, -0.3), box(3.5, 3, 0.6, -3.25, 25.5, -0.3), box(3.5, 3, 0.6, 3.25, 25.5, -0.3)],
    M_PaintedSteelHazard: [box(3.4, 0.3, 0.8, 0, 27.15, 0)],
    M_PaintedSteel: [box(1.2, 40, 1.2, -4.4, 20, 0.6), box(1.2, 40, 1.2, 4.4, 20, 0.6)] }),
  hall_pillar: () => ({ M_DarkSteel: [box(3, 40, 3, 0, 20, 0)] }),
  hall_ledge_12m: () => { // cantilevered girder ledge: 12 m along X, 5 m deep along +Z, deck top at y=0, knee braces into the wall
    const D = [box(12, 0.45, 5, 0, -0.225, 2.5), box(12, 1.1, 0.35, 0, -0.55, 4.8), box(12, 1.1, 0.35, 0, -0.55, 0.2)];
    const B = [];
    for (const x of [-5.6, -1.9, 1.9, 5.6]) { B.push(brace(x, -4.2, 0.25, -0.5, 4.6, 0.4)); B.push(box(0.5, 4.4, 0.5, x, -2.2, 0.25)); }
    return { M_DarkSteel: D, M_RustySteel: B };
  },
  hall_pit_floor_10m: () => ({ M_RustySteel: [box(10, 0.4, 10, 0, -0.2, 0)], M_DarkSteel: [box(10, 0.5, 0.4, 0, 0.25, -4.8), box(0.4, 0.5, 10, -4.8, 0.25, 0)] }),
  hall_truss_40m: () => ({ M_DarkSteel: [box(0.6, 2.4, 40, 0, 0, 0), box(0.8, 0.3, 40, 0, 1.2, 0), box(0.8, 0.3, 40, 0, -1.2, 0)] }),
};

function roomShell(w, d, h, o = {}) {
  const S = [], F = [], C = [], gl = [];
  F.push(box(w, 0.3, d, 0, -0.15, 0)); C.push(box(w, 0.3, d, 0, h + 0.15, 0));
  const wallZ = (z, open) => {
    if (!open) { S.push(box(w, h, 0.3, 0, h / 2, z)); return; }
    const side = (w - open) / 2;
    S.push(box(side, h, 0.3, -w / 2 + side / 2, h / 2, z), box(side, h, 0.3, w / 2 - side / 2, h / 2, z), box(open, h - 3.2, 0.3, 0, (h + 3.2) / 2, z));
  };
  const wallX = (x, open, win) => {
    if (win) { S.push(box(0.3, 0.9, d, x, 0.45, 0), box(0.3, h - 3.9, d, x, (h + 3.9) / 2, 0), box(0.3, 3.0, 2, x, 2.4, -d / 2 + 1), box(0.3, 3.0, 2, x, 2.4, d / 2 - 1)); gl.push(box(0.05, 3.0, d - 4, x, 2.4, 0)); return; }
    if (!open) { S.push(box(0.3, h, d, x, h / 2, 0)); return; }
    const side = (d - open) / 2;
    S.push(box(0.3, h, side, x, h / 2, -d / 2 + side / 2), box(0.3, h, side, x, h / 2, d / 2 - side / 2), box(0.3, h - 3.2, open, x, (h + 3.2) / 2, 0));
  };
  wallZ(-d / 2, o.zNeg); wallZ(d / 2, o.zPos); wallX(-w / 2, o.xNeg, o.windowXNeg); wallX(w / 2, o.xPos);
  return { M_PaintedSteel: S, M_DiamondPlate: F, M_DarkSteel: C, M_Glass: gl };
}

export function hasGraybox(name) { return !!BUILDERS[name]; }

export function buildGraybox(name) {
  const b = BUILDERS[name];
  if (!b) {
    // unknown piece: small marker crate so layout problems are visible
    return meshes({ M_PaintedSteelHazard: [box(1, 1, 1, 0, 0.5, 0)] }, name);
  }
  return meshes(b(), name);
}
