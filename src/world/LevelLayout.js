// Level layout for the vertical slice (three.js coords: +Y up; corridor kit pieces run along local +Z).
// Map (top view):
//   Airlock (0,0)  →  Corridor C-7 (+Z, z 3..35)  →  Junction room (center 0,41)
//   Junction +Z → Corridor D (z 47..55) → left corner → short corridor (-X) → Smelting Bay entry (x=-6, z=57)
//   Smelting Bay hall: x[-46,-6] z[17,97], catwalks at y=0 over an abyss (floor y=-24), ceiling y=+18
//   Junction +X door (locked until power) → Corridor E (+X, x 6..22) → Tram platform (center 30,41)
const D2R = Math.PI / 180;
export const HEADING = { N: 0, E: 90, S: 180, W: -90 }; // yaw degrees mapping local +Z to world dir

export function buildLayout() {
  const L = { placements: [], lights: [], fog: [], zones: [], triggers: [], spawns: [], pickups: [], doors: [], decals: [], props: [], machines: [], playerStart: { pos: [0, 0, -1.2], yaw: 0 } };
  const place = (piece, x, y, z, yaw = 0, extra = {}) => { L.placements.push({ piece, pos: [x, y, z], yaw, ...extra }); };
  const light = (o) => L.lights.push({ type: 'point', color: 0xf2f5ff, intensity: 30, distance: 9, decay: 2, ...o });

  // ---------------------------------------------------------------- zones (AABBs) + visibility
  const zone = (id, min, max, see, extra = {}) => L.zones.push({ id, min, max, see, ...extra });
  // `probe`: where the zone's reflection probe is captured (open air at head height, see render/Probes.js)
  zone('airlock', [-3.2, -0.5, -3.2], [3.2, 4.5, 3.2], ['airlock', 'c7'], { reverb: 'airlock', wet: 0.3, probe: [0, 1.7, 0] });
  zone('c7', [-2.2, -0.8, 3], [2.2, 3.6, 35], ['airlock', 'c7', 'junction'], { reverb: 'corridor', wet: 0.55, probe: [0, 1.7, 19] });
  zone('junction', [-6.2, -0.5, 35], [6.2, 7.5, 47], ['c7', 'junction', 'corrD', 'corrE', 'hall'], { reverb: 'room', wet: 0.3, probe: [0, 1.7, 41] });
  zone('corrD', [-6, -0.8, 47], [2.2, 3.6, 63.2], ['junction', 'corrD', 'hall'], { reverb: 'corridor', wet: 0.35, probe: [-0.3, 1.7, 55] });
  zone('hall', [-46, -25, 16], [-6, 17, 96], ['corrD', 'hall', 'junction'], { reverb: 'hall', wet: 0.4, probe: [-24, 1.8, 56] });
  zone('corrE', [6, -0.8, 38.8], [22, 3.6, 43.2], ['junction', 'corrE', 'tram'], { reverb: 'corridor', wet: 0.3, probe: [14, 1.7, 41] });
  zone('tram', [22, -1.5, 37], [38.2, 6.5, 49.5], ['corrE', 'tram'], { reverb: 'room', wet: 0.2, probe: [30, 1.7, 43.5] });

  // ---------------------------------------------------------------- airlock
  place('airlock_room', 0, 0, 0, 0);
  place('airlock_door', 0, 0, -3, 0, { id: 'airlock_back' });
  L.doors.push({ id: 'airlock_exit', piece: 'door', pos: [0, 0, 3], yaw: 0, locked: true, auto: false });
  light({ pos: [0, 3.6, 0], color: 0xff2a14, intensity: 18, distance: 8, flicker: 'beacon', zone: 'airlock', volumetric: true });
  light({ pos: [1.8, 3.2, -1.5], color: 0xd8e6ff, intensity: 10, distance: 6, flicker: 'broken', zone: 'airlock' });
  L.fog.push({ zone: 'airlock', size: [6, 4.2, 6], position: [0, 2.1, 0], density: 0.45, heightFalloff: 0.25, ambient: [0.004, 0.006, 0.005] });

  // ---------------------------------------------------------------- corridor C-7 (z 3 → 35)
  const c7 = ['corr_straight_a', 'corr_straight_b', 'corr_vent', 'corr_straight_a', 'corr_straight_b', 'corr_straight_a', 'corr_vent', 'corr_straight_b'];
  c7.forEach((p, i) => {
    const z = 3 + i * 4;
    place(p, 0, 0, z, 0, p === 'corr_vent' ? { id: 'c7_vent_' + i } : {});
    place('corr_rib', 0, 0, z, 0);
    place('light_strip', 0, 3.15, z + 2, 0);
    const broken = i === 1 || i === 5;
    // the broken tubes have shorted ballasts: they arc and spit sparks from the fixture end on each re-strike
    light({ pos: [0, 2.95, z + 2], intensity: broken ? 14 : 22, distance: 8, flicker: broken ? 'broken' : (i % 3 === 2 ? 'subtle' : null), zone: 'c7', volumetric: i % 2 === 0, shadow: i === 2 || i === 6, fixture: true, ...(broken ? { sparks: { at: [0.06, -0.08, -0.72] } } : {}) });
  });
  place('corr_rib', 0, 0, 35, 0);
  L.fog.push({ zone: 'c7', size: [3.6, 3.4, 32], position: [0, 1.6, 19], density: 0.45, heightFalloff: 0.2, ambient: [0.003, 0.0045, 0.004] });
  L.triggers.push({ id: 'c7_crawler', min: [-1.6, 0, 9.5], max: [1.6, 3, 11], once: true });
  L.spawns.push({ id: 'crawler_c7', type: 'crawler', pos: [-1.75, 1.0, 12], yaw: 90, mode: 'vent', trigger: 'c7_crawler' });
  L.spawns.push({ id: 'crawler_c7b', type: 'crawler', pos: [-1.75, 1.0, 28], yaw: 90, mode: 'vent', trigger: 'c7_crawler2' });
  L.triggers.push({ id: 'c7_crawler2', min: [-1.6, 0, 24], max: [1.6, 3, 26], once: true });
  L.pickups.push({ type: 'ammo', pos: [1.1, 0, 9.5] });
  L.pickups.push({ type: 'ammo', pos: [-1.0, 0, 21.5] });
  L.props.push({ piece: 'body_bag', pos: [1.0, 0, 17.2], yaw: 20 });
  L.props.push({ piece: 'debris_panel', pos: [-0.9, 0, 26], yaw: -15 });
  L.props.push({ piece: 'crate_small', pos: [1.05, 0, 5.4], yaw: 8, dynamic: true });
  // drag mark on the solid side plating (a quad over the centre grating would bridge its holes), handprint above the bag
  L.decals.push({ name: 'blood_smear_2', pos: [1.6, 0.012, 16.3], normal: [0, 1, 0], size: 0.42, rot: 0.08 });
  L.decals.push({ name: 'blood_handprint_1', pos: [1.49, 0.95, 16.7], normal: [-1, 0, 0], size: 0.3, rot: 0.25 });
  L.decals.push({ name: 'blood_splat_2', pos: [1.49, 1.4, 17.0], normal: [-1, 0, 0], size: 1.4 });
  L.decals.push({ name: 'blood_drip_1', pos: [-1.49, 2.2, 22.5], normal: [1, 0, 0], size: 1.2 });
  L.decals.push({ name: 'stencil_c7', pos: [1.49, 1.7, 4.4], normal: [-1, 0, 0], size: 1.0 });
  L.decals.push({ name: 'leak_streak_1', pos: [-1.49, 2.0, 18.0], normal: [1, 0, 0], size: 2.2 });
  // ceiling leaks drip onto the solid side plating (the centre grating would drain them): puddles form there
  L.leaks = [{ pos: [1.4, 2.95, 18.5], rate: 3.5 }, { pos: [-1.55, 2.95, 20.2], rate: 2.0 }, { pos: [1.35, 2.95, 14.8], rate: 1.2 }];

  // ---------------------------------------------------------------- junction room (center 0,0,41)
  place('junction_room', 0, 0, 41, 0);
  L.triggers.push({ id: 'junction_enter', min: [-4, 0, 36], max: [4, 3, 40], once: true }); // checkpoint
  L.doors.push({ id: 'junction_east', piece: 'door', pos: [6, 0, 41], yaw: 90, locked: true, auto: true, lockReason: 'power' });
  L.doors.push({ id: 'junction_north', piece: 'door', pos: [0, 0, 47], yaw: 0, locked: false, auto: true });
  L.props.push({ piece: 'console_terminal', pos: [-4.6, 0, 38.2], yaw: 90, id: 'junction_console' });
  L.props.push({ piece: 'console_terminal', pos: [-4.6, 0, 43.8], yaw: 90 });
  L.props.push({ piece: 'locker_open', pos: [5.5, 0, 36.2], yaw: -90 });
  L.props.push({ piece: 'locker', pos: [5.5, 0, 37.0], yaw: -90 });
  L.props.push({ piece: 'medkit_wall', pos: [5.85, 0, 44.5], yaw: -90, pickup: 'medkit' }); // geometry sits 0.9-1.9 m above its origin
  L.props.push({ piece: 'barrel', pos: [4.8, 0, 46.2], yaw: 0, dynamic: true });
  L.props.push({ piece: 'gas_cylinder_rack', pos: [-5.4, 0, 46.0], yaw: 90 });
  // two high-bays over the west half (the mezzanine covers the east): pools on the deck plates and visible shafts
  for (const z of [37.9, 44.1]) {
    place('light_highbay', -3.1, 6.45, z, 0);
    light({ type: 'spot', pos: [-3.1, 5.95, z], target: [-3.3, 0, z + 0.3], color: 0xf2f5ff, intensity: 55, distance: 14, angle: 0.62, penumbra: 0.7, zone: 'junction', volumetric: true, volScale: 0.6, volNear: 0.8, flicker: z > 40 ? 'subtle' : undefined, halo: { size: 1.6, k: 1.0, offset: [0, 0.35, 0] } });
  }
  light({ pos: [0, 6.6, 41], color: 0xe9f0ff, intensity: 85, distance: 16, flicker: 'subtle', zone: 'junction', shadow: true, volumetric: true, type: 'spot', target: [0, 0, 41], angle: 0.9, penumbra: 0.6 });
  light({ pos: [-4.0, 2.6, 41], color: 0x6fd6c8, intensity: 6, distance: 6, zone: 'junction' });
  light({ pos: [4.5, 3.2, 38], color: 0xff3b1c, intensity: 10, distance: 7, flicker: 'beacon', zone: 'junction', volumetric: true });
  // caged amber lamps under the mezzanine edge girder (lit lenses at junction-local (4.7, 3.33, ±4.9)); the two at
  // ±2.4 are dead. Low and warm: they pick out the girder webs and the hazard band from below.
  for (const z of [36.1, 45.9]) light({ pos: [4.7, 3.2, z], color: 0xffa040, intensity: 4, distance: 5.5, zone: 'junction', flicker: 'subtle', halo: { size: 0.6, k: 0.6, offset: [0, 0.1, 0] } });
  // door lamp over the C-7 entrance, a work light clamped high on the mezzanine raking down the stairs, and a cool
  // bounce fill off the ceiling well (keeps the room's structure readable without lifting the blacks)
  light({ pos: [0, 3.5, 35.6], color: 0xffa040, intensity: 4, distance: 6, zone: 'junction', flicker: 'subtle', halo: { size: 0.45, k: 0.6, offset: [0, 0.18, -0.25] } });
  light({ type: 'spot', pos: [4.6, 6.4, 46.2], target: [3.0, 0.6, 42.6], color: 0xffd9a8, intensity: 28, distance: 10, angle: 0.5, penumbra: 0.8, zone: 'junction', volumetric: true });
  light({ pos: [-2.5, 5.6, 41], color: 0x9fb6c8, intensity: 5, distance: 11, zone: 'junction' });
  // caged wall lamps (real fixtures): the room's walls, mezzanine and stair need local light to read at all
  // (wall colliders: west x -5.75, mezzanine wall x 5.85, north z 46.85)
  const jLamp = (x, y, z, heading, nx, nz, state = 'ok') => {
    place('light_cage', x, y, z, heading);
    light({ pos: [x + nx * 0.5, y + 0.15, z + nz * 0.5], color: 0xffe2bc, intensity: state === 'broken' ? 6 : 8, distance: 8, zone: 'junction', flicker: state === 'broken' ? 'broken' : 'subtle', link: true, halo: { size: 1.1, k: 0.45, offset: [-nx * 0.28, -0.04, -nz * 0.28] } });
  };
  jLamp(-5.75, 3.0, 38.5, HEADING.E, 1, 0);
  jLamp(-5.75, 3.0, 44.0, HEADING.E, 1, 0, 'broken');
  jLamp(5.85, 5.6, 40.0, HEADING.W, -1, 0);
  jLamp(-3.0, 3.0, 46.85, HEADING.S, 0, -1);
  L.zoneExposure = { ...(L.zoneExposure || {}), junction: 1.4, tram: 1.25 };
  L.fog.push({ zone: 'junction', size: [12, 7, 12], position: [0, 3.5, 41], density: 0.38, heightFalloff: 0.18, ambient: [0.003, 0.004, 0.0035] });
  L.pickups.push({ type: 'ammo', pos: [-3.2, 0, 45.6] });
  // the mezzanine stair (x 2.3-3.3, rising +z from 41.8 to the landing at 45): too narrow for the nav grid
  (L.navLinks ||= []).push({ a: [2.8, 0, 41.2], b: [2.8, 3.2, 45.6] });

  // ---------------------------------------------------------------- corridor D: z 47 → 55, left corner, west to hall
  ['corr_straight_a', 'corr_straight_b', 'corr_straight_a'].forEach((p, i) => {
    const z = 47 + i * 4; place(p, 0, 0, z, 0); place('corr_rib', 0, 0, z, 0); place('light_strip', 0, 3.15, z + 2, 0);
    light({ pos: [0, 2.95, z + 2], intensity: i === 1 ? 8 : 20, distance: 8, flicker: i === 1 ? 'broken' : null, zone: 'corrD', fixture: true, volumetric: true, ...(i === 1 ? { sparks: { at: [0.06, -0.08, -0.72] } } : {}) });
  });
  place('corr_rib', 0, 0, 59, 0);
  // corr_corner turns toward local +X; traversed backwards (yaw +90) it becomes the turn toward -X (west)
  place('corr_corner', -2, 0, 61, HEADING.E);
  place('corr_straight_a', -2, 0, 61, HEADING.W);
  place('corr_rib', -2, 0, 61, HEADING.W);
  place('corr_rib', -6, 0, 61, HEADING.W);
  place('light_strip', -4, 3.15, 61, HEADING.W);
  light({ pos: [-4, 2.95, 61], intensity: 16, distance: 8, zone: 'corrD', flicker: 'subtle', volumetric: true, fixture: true });
  L.fog.push({ zone: 'corrD', size: [3.6, 3.4, 16], position: [0, 1.6, 55], density: 0.45, heightFalloff: 0.2, ambient: [0.003, 0.0045, 0.004] });

  // ---------------------------------------------------------------- Smelting Bay (hall)
  // Wall sections are 10 m wide, 40 m tall, origin at bottom centre, interior face toward local +Z.
  // East wall (x=-6) carries the junction observation window (z=41) and the corridor-D door opening (z=61),
  // both with their opening floor at catwalk level (y=0 = local y 24).
  const HX0 = -46, HX1 = -6, HZ0 = 16, HZ1 = 96, HY0 = -24, HY1 = 16;
  for (let z = HZ0 + 5; z < HZ1; z += 10) {
    place(z === 41 ? 'hall_wall_10m_window' : z === 61 ? 'hall_wall_10m_door' : 'hall_wall_10m', HX1, HY0, z, HEADING.W);
    place('hall_wall_10m', HX0, HY0, z, HEADING.E);
  }
  for (let x = HX0 + 5; x < HX1; x += 10) { place('hall_wall_10m', x, HY0, HZ0, HEADING.N); place('hall_wall_10m', x, HY0, HZ1, HEADING.S); }
  // structural columns (3 m square): kept clear of the catwalk routes and the arms' reach envelopes
  for (const [x, z] of [[-16, 36], [-36, 36], [-16, 76], [-36, 72.5]]) place('hall_pillar', x, HY0, z, 0);
  for (let z = 26; z < HZ1; z += 20) place('hall_truss_40m', -26, HY0 + 38.71, z, HEADING.E); // bearing shoes (-1.45) seat on the wall corbels (wall-local y 37.26)
  for (let x = HX0 + 5; x < HX1; x += 10) for (let z = HZ0 + 5; z < HZ1; z += 10) place('hall_pit_floor_10m', x, HY0, z, 0);
  // pit floor: slag run-off channels from the crucible station glow 24 m below the catwalks; heat steam rises
  // off them (self-lit warm wisps) and the hall haze picks up an orange depth glow (fog `glow`, no pooled lights)
  for (const [x, z0, n] of [[-30, 26, 7], [-20, 46, 5]]) for (let i = 0; i < n; i++) place('pit_slag_channel_10m', x, HY0, z0 + i * 10, 0);
  for (let i = 0; i < 2; i++) place('pit_slag_channel_10m', -30 + i * 10, HY0, 46, HEADING.E); // cross-feed
  // T-crossings get junction boxes (melt pool submerges the crossing walls, cascades spill over the weirs);
  // gates close the open run heads
  place('pit_slag_channel_junction', -30, HY0, 46, 0);
  place('pit_slag_channel_junction', -20, HY0, 46, -90);
  place('pit_slag_channel_end', -30, HY0, 26, 0);
  place('pit_slag_channel_end', -10, HY0, 46, -90);
  // pit floor dressing (pit_dressing.glb): slag heaps, ingot moulds, a cooling ladle, pump skid, floor pipe runs,
  // debris, cable drapes on trestles, and a maintenance ladder up the east wall to a cut-off landing at deck level
  for (const [piece, x, z, yaw] of [
    ['slag_heap_a', -38.6, 84.0, 20], ['slag_heap_b', -12.2, 57.0, -30], ['slag_heap_b', -25.0, 86.5, 95],
    ['ingot_mold_row', -39.6, 42.6, 90], ['cooling_ladle', -14.0, 92.0, 180],
    ['pipe_run_floor_10m', -8.8, 70.5, 90], ['pipe_run_floor_10m', -8.8, 80.5, 90], ['pump_skid', -9.5, 89.0, 180],
    ['pit_ladder_24m', -6.0, 56.0, -90], ['debris_scatter_4m', -13.5, 64.0, 30], ['debris_scatter_4m', -38.5, 92.0, 160],
    ['cable_drape_pit_8m', -25.0, 36.0, 90],
  ]) place(piece, x, HY0, z, yaw);
  L.wisps = (L.wisps || []).concat([
    { pos: [-30, HY0 + 1, 40], size: 9, rate: 0.25, spread: 1.5, alpha: 0.2, unlit: true, color: [0.2, 0.075, 0.03] },
    { pos: [-30, HY0 + 1, 70], size: 9, rate: 0.25, spread: 1.5, alpha: 0.2, unlit: true, color: [0.2, 0.075, 0.03] },
    { pos: [-20, HY0 + 1, 58], size: 8, rate: 0.22, spread: 1.5, alpha: 0.2, unlit: true, color: [0.2, 0.075, 0.03] },
    { pos: [-30, HY0 + 1, 88], size: 8, rate: 0.2, spread: 1.5, alpha: 0.18, unlit: true, color: [0.2, 0.075, 0.03] },
  ]);
  // catwalk route: east entry (-6,61) → west to hub platform → north → relay platform; spur south over the crucible
  const cw = (x, z, yaw) => place('catwalk_4m', x, 0, z, yaw);
  cw(-6, 61, HEADING.W); cw(-10, 61, HEADING.W); cw(-14, 61, HEADING.W); cw(-18, 61, HEADING.W);
  place('catwalk_platform_4x4', -24, 0, 59, 0);
  cw(-24, 63, HEADING.N); cw(-24, 67, HEADING.N); cw(-24, 71, HEADING.N);
  place('catwalk_platform_4x4', -24, 0, 75, 0);
  cw(-26, 77, HEADING.W); cw(-30, 77, HEADING.W); cw(-34, 77, HEADING.W);
  place('catwalk_platform_4x4', -40, 0, 75, 0);
  cw(-24, 59, HEADING.S); cw(-24, 55, HEADING.S); cw(-24, 51, HEADING.S);
  place('catwalk_platform_4x4', -24, 0, 43, 0);
  // close the platforms' unused 1.7 m edge gaps with rail gates (yaw 0: edge along X, 90: along Z)
  for (const [x, z, yaw] of [[-26, 61, 90], [-22, 77, 90], [-24, 79, 0], [-42, 77, 90], [-40, 75, 0], [-40, 79, 0], [-26, 45, 90], [-22, 45, 90], [-24, 43, 0]]) place('catwalk_rail_gate', x, 0, z, yaw);
  L.machines.push({ piece: 'power_relay', pos: [-41.5, 0, 77], yaw: 90, id: 'relay' });
  // Hydraulic manipulators ride rails on cantilevered girder ledges 4 m below the catwalk deck, front facing the
  // hall interior: arm A on the east wall (seen through the junction window), arm B on the west wall beside
  // the relay platform, so it wakes right next to the player when power returns.
  const LEDGE_Y = -4;
  const ledgeRail = (wallX, z, heading) => {
    place('hall_ledge_12m', wallX, LEDGE_Y, z, heading);
    const inward = heading === HEADING.W ? -2.5 : 2.5;
    place('arm_rail', wallX + inward, LEDGE_Y, z, heading);
  };
  ledgeRail(HX1, 22, HEADING.W); ledgeRail(HX1, 34, HEADING.W);
  ledgeRail(HX0, 56, HEADING.E); ledgeRail(HX0, 68, HEADING.E);
  L.machines.push({ piece: 'mech_arm', pos: [HX1 - 2.5, LEDGE_Y, 28], yaw: HEADING.W, id: 'arm_a', program: 'sweep', travel: 4.5, wakeDelay: 1.5 });
  L.machines.push({ piece: 'mech_arm', pos: [HX0 + 2.5, LEDGE_Y, 62], yaw: HEADING.E, id: 'arm_b', program: 'reach', travel: 3.5, wakeDelay: 0 });
  light({ type: 'spot', pos: [HX0 + 1.0, LEDGE_Y + 0.6, 62], target: [HX0 + 6, LEDGE_Y + 9, 62], color: 0xffb070, intensity: 0, powerIntensity: 1500, distance: 30, angle: 0.75, penumbra: 0.8, zone: 'hall', volumetric: true, volScale: 0.5, volNear: 2, power: true, powerDelay: 1.2 }); // ledge work light, arm B
  light({ type: 'spot', pos: [HX1 - 1.0, LEDGE_Y + 0.6, 28], target: [HX1 - 6, LEDGE_Y + 9, 28], color: 0xffb070, intensity: 0, powerIntensity: 1500, distance: 30, angle: 0.75, penumbra: 0.8, zone: 'hall', volumetric: true, volScale: 0.5, volNear: 2, power: true, powerDelay: 2.0 }); // ledge work light, arm A
  L.machines.push({ piece: 'crucible', pos: [-33, HY1 - 3.0, 46], yaw: -70, id: 'crucible' }); // hangs 9.7 m below its pin from the z=46 truss, beside the south platform
  L.machines.push({ piece: 'gantry_crane', pos: [-26, 8.0, 90], yaw: 0, id: 'gantry' }); // 40 m bridge spans the hall on wall runways, under the z=86 truss (trolley top +4.9 m)
  L.machines.push({ piece: 'hydraulic_press', pos: [-40, HY0, 28], yaw: 90 });
  L.machines.push({ piece: 'reactor_pillar', pos: [-27, HY0, 20.6], yaw: 0 }); // 40 m column, pit floor to ceiling, south end (clear of the crane runway, arm A and the press)
  L.machines.push({ piece: 'vent_fan', pos: [-26, 9, HZ1 - 0.5], yaw: 180, id: 'fan' });
  L.machines.push({ piece: 'steam_pipe_manifold', pos: [-7, -2, 70], yaw: -90, id: 'steam_a' });
  L.machines.push({ piece: 'chain_hanging_6m', pos: [-20, 12, 52], yaw: 0 });
  L.machines.push({ piece: 'chain_hanging_6m', pos: [-18, 12, 84], yaw: 40 });
  L.machines.push({ piece: 'hook_hanging', pos: [-14, 10, 78], yaw: 10 });
  // high-bay lights (shafts through haze); several start dark and surge on with power
  for (const [x, z, on] of [[-16, 47, 1], [-26, 61, 1], [-36, 47, 0], [-16, 67, 0], [-26, 77, 1], [-36, 87, 0], [-16, 87, 0]]) {
    place('light_highbay', x, HY1 - 2.5, z, 0);
    // surfaces under a bay must not blow out: moderate intensity, the shaft strength lives in volScale
    light({ type: 'spot', pos: [x, HY1 - 3, z], target: [x + 1, HY0, z + 1], color: 0xf4f7ff, intensity: on ? 1500 : 0, powerIntensity: 2000, distance: 60, angle: 0.3, penumbra: 0.65, zone: 'hall', volumetric: true, volScale: 0.85, volNear: 3.5, shadow: on === 1 && z === 61, power: true, halo: { size: 3.2, k: 1.3, offset: [0, 0.35, 0] } });
  }
  // molten slag glow above the ladle lip: a hot local key on the crucible rim, chains and truss, falling off before
  // it reaches the west wall (22 m; at 32 m the wall's south half read as one flat red plane)
  light({ pos: [-33, HY1 - 4.6, 46], color: 0xff7028, intensity: 160, distance: 22, zone: 'hall', flicker: 'subtle', volumetric: true, volNear: 1.2 });
  light({ pos: [-7.5, 2.6, 61], color: 0xff2a14, intensity: 12, distance: 7, flicker: 'beacon', zone: 'hall', volumetric: true });
  // emergency path lighting: low amber/red railing lamps along the catwalk spine (battery backup), so the route
  // reads as a chain of small warm points across the void; they dim to a steady glow once mains power returns
  // amber globes clamped to the catwalk kick plates (local +z away from the walkway centre), 0.5 m clear of the
  // hanger rods at odd metres; the light rides inside the globe and drives its emissive
  const pathLamp = (x, z, yaw, c = 0xff6a20) => {
    place('catwalk_rail_lamp', x, 0.35, z, yaw);
    light({ pos: [x, 0.35, z], color: c, intensity: 2.2, distance: 4.5, zone: 'hall', flicker: 'subtle', emergency: true, link: true, halo: { size: 0.5, k: 0.9 } });
  };
  for (const x of [-9.5, -15.5, -21.5]) pathLamp(x, 60.1, 180);
  for (const x of [-6, -12, -18]) pathLamp(x, 61.9, 0);
  for (const z of [66.5, 72.5]) pathLamp(-23.1, z, 90);
  for (const z of [69, 75]) pathLamp(-24.9, z, -90);
  for (const x of [-29.5, -35.5]) pathLamp(x, 76.1, 180);
  for (const x of [-26, -32]) pathLamp(x, 77.9, 0);
  for (const z of [56.5, 50.5]) pathLamp(-24.9, z, -90, 0xff3018);
  for (const z of [53, 47]) pathLamp(-23.1, z, 90, 0xff3018);
  // ledge-mounted warning beacons beside each dormant arm (red, rotating)
  light({ pos: [HX1 - 0.6, LEDGE_Y + 1.6, 33.5], color: 0xff2a14, intensity: 30, distance: 14, flicker: 'beacon', zone: 'hall', volumetric: true, halo: { size: 1.1, k: 0.9 } });
  light({ pos: [HX0 + 0.6, LEDGE_Y + 1.6, 55.5], color: 0xff2a14, intensity: 30, distance: 14, flicker: 'beacon', zone: 'hall', volumetric: true, halo: { size: 1.1, k: 0.9 } });
  light({ pos: [-40, 2.8, 77], color: 0xffa040, intensity: 14, distance: 9, zone: 'hall', id: 'relay_lamp', halo: { size: 0.9, k: 0.6 } });
  // slag run-off light from 24 m down: warm under-glow on the pit floor, the lower walls and columns. Kept low and
  // short (26 m) so the heat stays in the pit and only grazes the catwalk undersides: at 36 m from HY0+5 it washed
  // the whole hall red up to the trusses and drowned the cool high-bay shafts (r57 → r59 A/B)
  for (const [x, z] of [[-30, 34], [-30, 70], [-21, 52]]) light({ pos: [x, HY0 + 3, z], color: 0xff7a30, intensity: 520, distance: 26, zone: 'hall', flicker: 'subtle', boost: 3 });
  // caged work lamps on the wall ribs (catwalk level and down in the pit): mostly emissive markers that give the
  // dark hall its scale; a few are dead or failing. Rib cores stand 0.32 m proud of the wall plane (z ±0.7 joints);
  // the light sits ~0.3 m in front of the 0.195 m deep globe, the halo on the globe's front.
  const wallLamp = (west, y, z, state) => {
    const s = west ? 1 : -1, x = west ? HX0 + 0.32 : HX1 - 0.32;
    place('light_cage', x, y, z, west ? HEADING.E : HEADING.W);
    light({ pos: [x + s * 0.5, y + 0.15, z], color: 0xffe6c4, intensity: state === 'dead' ? 0 : 7, distance: 9, zone: 'hall', flicker: state === 'broken' ? 'broken' : 'subtle', link: true, halo: { size: 1.3, k: 0.45, offset: [-s * 0.28, -0.04, 0] } });
  };
  for (const [z, w, e] of [[35.4, 'ok', 'dead'], [55.4, 'broken', 'ok'], [75.4, 'ok', 'ok'], [85.4, 'dead', 'ok']]) { wallLamp(true, 3.2, z, w); wallLamp(false, 3.2, z, e); }
  for (const [z, w, e] of [[25.4, 'ok', 'ok'], [45.4, 'ok', 'broken'], [65.4, 'dead', 'ok'], [85.4, 'ok', 'ok']]) { wallLamp(true, -11, z, w); wallLamp(false, -11, z, e); }
  L.zoneExposure = { ...(L.zoneExposure || {}), hall: [1.75, 1.45] }; // eye adaptation [emergency, mains power]
  L.fog.push({ zone: 'hall', size: [40, 40, 80], position: [-26, -4, 56], density: 0.32, noise: 1.0, anisotropy: 0.35, heightFalloff: 0.035, baseY: HY0, ambient: [0.022, 0.03, 0.027], glow: { color: [1.6, 0.42, 0.09], top: -8, bottom: -23 }, steps: 28, maxDistance: 70 });
  L.triggers.push({ id: 'hall_husk1', min: [-20, -1, 59], max: [-16, 3, 63], once: true });
  L.spawns.push({ id: 'husk_hall1', type: 'husk', pos: [-24, 0, 70], yaw: 180, mode: 'climb', trigger: 'hall_husk1' });
  L.spawns.push({ id: 'husk_amb1', type: 'husk', pos: [-30, 0, 77], yaw: 90, mode: 'climb', trigger: 'power_on' });
  L.spawns.push({ id: 'husk_amb2', type: 'husk', pos: [-24, 0, 69], yaw: 180, mode: 'climb', trigger: 'power_on', delay: 3 });
  L.spawns.push({ id: 'crawler_amb1', type: 'crawler', pos: [-24, 0, 65], yaw: 0, mode: 'climb', trigger: 'power_on', delay: 6 });
  L.spawns.push({ id: 'husk_amb3', type: 'husk', pos: [-12, 0, 61], yaw: -90, mode: 'climb', trigger: 'power_on', delay: 9 });
  L.pickups.push({ type: 'ammo', pos: [-24.5, 0, 60.5] });
  L.pickups.push({ type: 'ammo', pos: [-24, 0, 45] });
  L.pickups.push({ type: 'ammo', pos: [-39, 0, 76] });
  L.pickups.push({ type: 'medkit', pos: [-25, 0, 76.5] });

  // ---------------------------------------------------------------- corridor E (junction east door → tram)
  for (let i = 0; i < 4; i++) {
    const x = 6 + i * 4; place(i === 2 ? 'corr_vent' : (i % 2 ? 'corr_straight_b' : 'corr_straight_a'), x, 0, 41, HEADING.E); place('corr_rib', x, 0, 41, HEADING.E);
    place('light_strip', x + 2, 3.15, 41, HEADING.E);
    light({ pos: [x + 2, 2.95, 41], intensity: i === 1 ? 0 : 16, powerIntensity: 22, distance: 8, zone: 'corrE', flicker: i === 3 ? 'broken' : null, fixture: true, volumetric: i % 2 === 0, power: true, ...(i === 3 ? { sparks: { at: [-0.72, -0.08, 0.06] } } : {}) });
  }
  place('corr_rib', 22, 0, 41, HEADING.E);
  L.fog.push({ zone: 'corrE', size: [16, 3.4, 3.6], position: [14, 1.6, 41], density: 0.45, heightFalloff: 0.2, ambient: [0.003, 0.0045, 0.004] });
  L.triggers.push({ id: 'corrE_crawlers', min: [10, 0, 39.5], max: [12, 3, 42.5], once: true });
  L.spawns.push({ id: 'crawler_e1', type: 'crawler', pos: [15, 1.0, 42.75], yaw: 180, mode: 'vent', trigger: 'corrE_crawlers' }); // corr_vent (yaw E): opening at local (-1.5,1.3,1) → world (15,1.3,42.5) facing -Z
  L.spawns.push({ id: 'crawler_e2', type: 'crawler', pos: [20, 0, 41], yaw: -90, mode: 'charge', trigger: 'corrE_crawlers', delay: 1.5 });

  // ---------------------------------------------------------------- tram platform (center 30,41)
  place('tram_platform', 30, 0, 41, HEADING.E);
  L.machines.push({ piece: 'tram_car', pos: [30, -1.3, 46.7], yaw: 180, id: 'tram' }); // origin = rail-top centre (trench rail top at -1.3): floor flush with the platform, door at z 45.17
  light({ type: 'spot', pos: [30, 5.6, 41], target: [30, 0, 41], color: 0xe8eeff, intensity: 120, distance: 14, angle: 0.8, penumbra: 0.7, zone: 'tram', shadow: true, volumetric: true, power: true, powerIntensity: 160 });
  light({ pos: [36, 3, 38], color: 0xffa040, intensity: 8, distance: 8, zone: 'tram', flicker: 'subtle' });
  // the car is lit inside (spine-line power): light spills out of its windows and door onto the platform edge
  for (const x of [26.5, 33.5]) light({ pos: [x, 1.9, 46.7], color: 0xcfe0ff, intensity: 16, distance: 6.5, zone: 'tram', flicker: x > 30 ? 'subtle' : null });
  // platform-edge work lights: grazing light down the car's flank and the safety strip, so the tram reads as a
  // machine and not a black slab (cool, slightly blue against the amber door lamps)
  for (const x of [25.2, 34.8]) light({ type: 'spot', pos: [x, 5.5, 44.2], target: [x + 0.4, 0.6, 46.0], color: 0xdbe6ff, intensity: 34, distance: 10, angle: 0.55, penumbra: 0.75, zone: 'tram', volumetric: true, volScale: 0.5 });
  // signal reds over the track ends, the hanging departure displays and the back-wall panels (teal spill)
  for (const x of [22.6, 37.4]) light({ pos: [x, 4.0, 47.0], color: 0xff2a14, intensity: 4, distance: 5, zone: 'tram', flicker: 'beacon', halo: { size: 0.5, k: 0.8 } });
  light({ pos: [28.0, 3.6, 43.2], color: 0x6fd6ff, intensity: 2.5, distance: 4.5, zone: 'tram' });
  light({ pos: [30.0, 1.6, 37.6], color: 0x6fd6c8, intensity: 2.2, distance: 4, zone: 'tram' });
  light({ pos: [22.6, 3.5, 41], color: 0xffa040, intensity: 4, distance: 5, zone: 'tram', flicker: 'subtle' }); // lamp over the corridor-E door
  L.fog.push({ zone: 'tram', size: [16, 6.2, 12.5], position: [30, 3.1, 43.25], density: 0.4, heightFalloff: 0.15, ambient: [0.003, 0.004, 0.0035] });
  L.triggers.push({ id: 'tram_board', min: [26, 0, 43], max: [34, 3, 45], once: false, interact: 'Board tram' });

  // ---------------------------------------------------------------- set dressing (environmental storytelling)
  // Decal image axes: +X = the image's right. On floors (normal +Y) rot = atan2(-dz, dx) points the image's right
  // along (dx, dz); on walls the image's up stays world up at rot 0. Smears are authored wide-end left, trailing
  // right, so a drag trail's rot points along the drag.
  const dec = (name, pos, normal, size, rot, extra = {}) => L.decals.push({ name, pos, normal, size, ...(rot !== undefined ? { rot } : {}), ...extra });
  const UPN = [0, 1, 0], drag = (dx, dz) => Math.atan2(-dz, dx);
  // a continuous drag trail along a polyline: straight 2 m drag segments (torso band, limb streaks, snags) laid end
  // to end with ~25 % overlap; their ragged, striation-staggered ends blend into one trail that dries out along it
  const trail = (pts, { size = 2.0, op0 = 0.95, op1 = 0.45, seed = 1 } = {}) => {
    let rnd = seed * 9301 + 49297; const r = () => ((rnd = (rnd * 9301 + 49297) % 233280) / 233280);
    let total = 0; for (let i = 1; i < pts.length; i++) total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    let acc = 0;
    for (let i = 1; i < pts.length; i++) {
      const [x0, z0] = pts[i - 1], [x1, z1] = pts[i], L0 = Math.hypot(x1 - x0, z1 - z0), dx = (x1 - x0) / L0, dz = (z1 - z0) / L0;
      const n = Math.max(1, Math.round(L0 / (size * 0.75))), sp = L0 / n;
      for (let j = 0; j < n; j++) {
        const t = (j + 0.5) * sp, k = (acc + t) / total, w = (r() - 0.5) * 0.06 * size;
        dec(r() < 0.5 ? 'blood_drag_1' : 'blood_drag_2', [x0 + dx * t - dz * w, 0.01, z0 + dz * t + dx * w], UPN,
          size * (0.95 + 0.1 * r()), drag(dx, dz) + (r() - 0.5) * 0.06, { opacity: op0 + (op1 - op0) * k });
      }
      acc += L0;
    }
  };
  // a walk of boot prints along a polyline: alternating feet (~0.72 m stride, +-8.5 cm gauge, ~6 deg toe-out), the
  // first two from soaked soles (blood_boot_1/2), then pressure points only (3/4) fading out as the soles dry.
  // Boot decals: toe toward the image's right, the walker's left toward the image's up (decal +y = (dz, -dx)).
  const boots = (pts, { steps = 9, stride = 0.72, gauge = 0.085, seed = 1, lead = 'L', op0 = 0.95, op1 = 0.3 } = {}) => {
    let rnd = seed * 7919 + 104729; const r = () => ((rnd = (rnd * 9301 + 49297) % 233280) / 233280);
    const cum = [0]; for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    for (let i = 0; i < steps; i++) {
      const s = Math.min(i * stride + 0.18, cum[cum.length - 1]);
      let j = 1; while (j < cum.length - 1 && cum[j] < s) j++;
      const [x0, z0] = pts[j - 1], [x1, z1] = pts[j], L0 = cum[j] - cum[j - 1], t = (s - cum[j - 1]) / L0;
      const dx = (x1 - x0) / L0, dz = (z1 - z0) / L0;
      const left = (i % 2 === 0) === (lead === 'L'), side = left ? 1 : -1;
      const name = i < 2 ? (left ? 'blood_boot_1' : 'blood_boot_2') : (left ? 'blood_boot_3' : 'blood_boot_4');
      const g = gauge * (0.85 + 0.3 * r());
      const op = i < 3 ? op0 : op0 + (op1 - op0) * (i - 2) / Math.max(1, steps - 3);
      dec(name, [x0 + dx * L0 * t + dz * g * side, 0.01, z0 + dz * L0 * t - dx * g * side], UPN, 0.36,
        drag(dx, dz) + side * 0.1 + (r() - 0.5) * 0.08, { opacity: op });
    }
  };
  // junction: someone bled out at the west console and was dragged north into corridor D
  dec('blood_pool_2', [-3.7, 0.01, 38.7], UPN, 1.6);
  trail([[-3.6, 38.95], [-2.2, 42.0], [-0.9, 44.6], [-0.2, 46.9]], { seed: 3, op1: 0.7 });
  // ...and somebody stepped in the pool and walked off east toward corridor E (and the tram)
  boots([[-2.9, 39.1], [0.6, 40.2], [5.6, 41.1]], { steps: 10, seed: 5, op1: 0.5 });
  // papers spilled from the consoles and a clipboard knocked off the lockers
  dec('paper_litter_1', [-3.7, 0.01, 44.9], UPN, 1.0, 0.7);
  dec('paper_litter_2', [3.2, 0.01, 37.6], UPN, 0.8, 2.1);
  dec('blood_handprint_1', [-1.6, 1.05, 46.66], [0, 0, -1], 0.3, 0.2);
  dec('blood_smear_2', [-1.25, 0.75, 46.66], [0, 0, -1], 0.45, 0.1, { opacity: 0.8 });
  dec('blood_splat_6', [-3.4, 1.5, 35.32], [0, 0, 1], 1.1);
  dec('oil_4', [-4.6, 0.01, 45.6], UPN, 1.1);
  dec('scorch_1', [3.6, 0.01, 45.4], UPN, 1.5);
  dec('grime_3', [2.0, 0.01, 37.2], UPN, 1.4);
  L.props.push({ piece: 'crate_small', pos: [-2.4, 0, 36.2], yaw: 15 });
  L.props.push({ piece: 'toolbox', pos: [-4.0, 0, 37.1], yaw: 70, dynamic: true });
  L.props.push({ piece: 'stretcher', pos: [-3.6, 0, 42.0], yaw: 95 });
  // corridor D: the trail goes on, thins, and ends against the west wall
  trail([[-0.2, 47.2], [0.05, 50.0], [-0.55, 53.0]], { seed: 7, op0: 0.7, op1: 0.35 });
  dec('blood_pool_1', [-0.75, 0.01, 53.2], UPN, 1.0);
  dec('blood_splat_3', [-1.5, 0.9, 53.3], [1, 0, 0], 1.0);
  dec('blood_handprint_1', [-1.5, 1.3, 52.6], [1, 0, 0], 0.3, -0.3);
  dec('blood_smear_2', [-1.5, 0.85, 52.9], [1, 0, 0], 0.5, 0.05, { opacity: 0.85 });
  dec('leak_streak_1', [1.5, 2.3, 49.6], [-1, 0, 0], 2.0);
  L.props.push({ piece: 'crate_small', pos: [0.85, 0, 56.5], yaw: 5 });
  // services on the walls (bays between the portal frames, module-local z 1 / 3). West wall = variant B (flat painted
  // band y 0.9-1.9 at |x| 1.59-1.62), east wall = variant A (conduit channel y 1.0-1.48, low band y 0.31-1.0).
  // A shorted breaker cabinet arcs at the corridor mouth (soot climbing the wall above it); a junction box further on
  // feeds its conduits into the wall recesses; a louvred vent low on the east wall.
  place('fuse_panel', -1.615, 1.42, 48.0, HEADING.E);
  (L.sparks ||= []).push({ pos: [-1.33, 1.22, 48.08], normal: [1, 0, 0], interval: [3.5, 10], k: 0.8 });
  dec('scorch_2', [-1.6, 2.2, 48.05], [1, 0, 0], 0.95);
  dec('scorch_1', [-1.36, 1.25, 48.05], [1, 0, 0], 0.45, 0.6);
  place('junction_box', -1.615, 1.42, 56.0, HEADING.E);
  place('vent_grille_wall', 1.618, 0.62, 50.0, HEADING.W);
  dec('grime_3', [-1.6, 0.38, 50.0], [1, 0, 0], 1.3);
  dec('grime_3', [1.62, 0.38, 57.8], [-1, 0, 0], 1.2);
  // way-marking: on the east wall's flat painted upper bay (module-local z 3; the z 1 bays are louvred recesses that
  // shred a stencil), and head-on on the bend's far wall (the corner's flat painted band, y 0.9-1.9, faces the whole
  // corridor and catches the suit lamp) with the arrow turning west toward the bay door
  dec('stencil_foundry', [1.62, 2.05, 50.0], [-1, 0, 0], 1.0, 0);
  dec('stencil_foundry', [-0.25, 1.6, 62.55], [0, 0, -1], 0.9, 0);
  dec('stencil_arrow', [-0.25, 1.08, 62.55], [0, 0, -1], 0.46, 0);
  // the westward stretch to the bay door: a warning on the north wall's painted upper bay
  dec('stencil_danger', [-5.0, 2.05, 62.6], [0, 0, -1], 0.95, 0);
  // a repair abandoned at a split steam main in the west wall's pipe recess: the jet crosses the corridor at head
  // height under the last good tube; the toolbox and paperwork were dropped on the walkway below it
  (L.steam ||= []).push({ pos: [-1.64, 2.2, 57.45], dir: [1, -0.28, 0.18], rate: 8, speed: 0.75, size: 0.8, alpha: 0.3 });
  dec('leak_streak_2', [-1.6, 1.55, 57.5], [1, 0, 0], 1.3);
  L.props.push({ piece: 'toolbox', pos: [-1.22, 0, 56.75], yaw: 75, dynamic: true });
  dec('paper_litter_2', [-1.05, 0.01, 57.7], UPN, 0.75, 1.1);
  L.props.push({ piece: 'fire_extinguisher', pos: [1.25, 0.11, 51.7], yaw: 205, pitch: 90, dynamic: true });
  // the maintenance alcove in the middle module (east wall, z 53.2-54.8, back at x 2.05) holds a gutted locker
  L.props.push({ piece: 'locker_open', pos: [1.79, 0, 54.0], yaw: -90 });
  L.leaks.push({ pos: [1.35, 2.95, 50.6], rate: 1.6 });
  // corridor E: the vent the crawlers use is smeared from inside; a scorched panel and a way-marker to the tram
  dec('blood_drip_2', [15.0, 0.72, 42.48], [0, 0, -1], 0.9);
  trail([[15.1, 42.3], [15.6, 40.6]], { seed: 11, size: 1.0, op0: 0.9, op1: 0.5 });
  dec('blood_handprint_1', [11.6, 1.15, 39.52], [0, 0, 1], 0.3, 0.3);
  dec('blood_splat_5', [17.4, 1.5, 39.5], [0, 0, 1], 1.2);
  dec('leak_streak_3', [8.2, 2.3, 42.5], [0, 0, -1], 2.0);
  dec('scorch_2', [20.0, 1.1, 39.5], [0, 0, 1], 1.4);
  dec('grime_2', [9.5, 0.01, 40.3], UPN, 1.1);
  dec('stencil_arrow', [7.6, 1.55, 39.52], [0, 0, 1], 0.7, 0);
  L.props.push({ piece: 'debris_panel', pos: [18.6, 0, 40.2], yaw: 5 });
  // services: breaker cabinet and junction box on the north wall (variant B, plane z 42.6), a vent low on the south
  place('fuse_panel', 9.0, 1.42, 42.615, 180);
  place('junction_box', 17.0, 1.42, 42.615, 180);
  place('vent_grille_wall', 7.0, 0.62, 39.382, 0);
  dec('grime_3', [15.5, 0.38, 39.38], [0, 0, 1], 1.3);
  dec('grime_1', [9.0, 0.6, 42.6], [0, 0, -1], 1.1);
  // stores in the alcoves (south wall, 0.55 m deep, back at z 38.95): gas bottles and an extinguisher in the first,
  // a pair of lockers in the second
  L.props.push({ piece: 'gas_cylinder', pos: [12.62, 0, 39.16], yaw: 30 });
  L.props.push({ piece: 'gas_cylinder', pos: [12.94, 0, 39.14], yaw: 110, roll: -5 });
  L.props.push({ piece: 'fire_extinguisher', pos: [13.45, 0, 39.12], yaw: 15 });
  L.props.push({ piece: 'locker', pos: [20.72, 0, 39.2], yaw: 0 });
  L.props.push({ piece: 'locker_open', pos: [21.3, 0, 39.2], yaw: 0 });
  // the trench main under the grating has split under the failing tube: steam boils up through the deck
  (L.steam ||= []).push({ pos: [19.1, -0.22, 41.6], dir: [0, 1, 0], rate: 5, speed: 0.8, size: 0.85, alpha: 0.24 });
  L.leaks.push({ pos: [8.6, 2.95, 42.3], rate: 1.4 });
  // tram platform: an evacuation that did not make it (stretcher, body bag, a smear to the car door), cargo along
  // the back wall, oil under the parking spot, painted warnings at the edge
  dec('blood_pool_1', [35.4, 0.01, 41.6], UPN, 1.5);
  trail([[35.0, 42.0], [33.4, 43.2], [31.4, 44.3]], { seed: 5, op1: 0.55 });
  boots([[34.6, 41.4], [32.9, 42.6], [30.9, 43.7]], { steps: 6, seed: 9, lead: 'R', op1: 0.5 });   // whoever dragged it
  dec('paper_litter_1', [26.2, 0.01, 40.6], UPN, 1.0, 1.3);
  dec('oil_1', [28.0, 0.01, 39.8], UPN, 1.8);
  dec('oil_2', [31.6, 0.01, 41.4], UPN, 1.2);
  dec('oil_3', [24.6, 0.01, 42.8], UPN, 1.1);
  dec('scorch_1', [31.6, 1.0, 37.1], [0, 0, 1], 1.8);
  dec('leak_streak_2', [25.6, 2.5, 37.1], [0, 0, 1], 2.2);
  dec('grime_1', [34.0, 0.4, 37.12], [0, 0, 1], 1.6);
  dec('stencil_danger', [28.2, 0.01, 44.35], UPN, 0.9, Math.PI);
  dec('stencil_danger', [33.6, 0.01, 44.35], UPN, 0.9, Math.PI);
  L.props.push({ piece: 'crate_large', pos: [35.9, 0, 38.0], yaw: 0 });
  L.props.push({ piece: 'crate_small', pos: [35.6, 1.3, 38.05], yaw: 12 });
  L.props.push({ piece: 'pallet', pos: [33.2, 0, 38.0], yaw: 90 });
  L.props.push({ piece: 'crate_small', pos: [33.2, 0.15, 38.0], yaw: 85 });
  L.props.push({ piece: 'barrel_dented', pos: [23.0, 0, 37.8], yaw: 40 });
  L.props.push({ piece: 'barrel', pos: [23.75, 0, 38.25], yaw: 0, dynamic: true });
  L.props.push({ piece: 'oxygen_tank', pos: [24.6, 0, 37.6], yaw: 30 });
  L.props.push({ piece: 'cable_coil', pos: [27.4, 0, 38.4], yaw: 40 });
  L.props.push({ piece: 'toolbox', pos: [28.6, 0, 37.6], yaw: -10, dynamic: true });
  // a caged lamp on the east wall over the evacuation spot (otherwise the scene sits in the dark beyond the spots)
  place('light_cage', 37.4, 2.7, 41.4, HEADING.W);
  light({ pos: [36.9, 2.85, 41.4], color: 0xffd8a8, intensity: 9, distance: 7, zone: 'tram', flicker: 'subtle', link: true, halo: { size: 1.0, k: 0.45, offset: [0.28, -0.04, 0] } });
  L.props.push({ piece: 'body_bag', pos: [36.0, 0, 41.8], yaw: 75 });
  L.props.push({ piece: 'stretcher', pos: [34.2, 0, 41.0], yaw: 100 });
  L.props.push({ piece: 'hazard_barrier', pos: [23.6, 0, 44.3], yaw: 0 });
  L.props.push({ piece: 'debris_panel', pos: [36.6, 0, 44.2], yaw: -30 });
  // smelting bay platforms
  dec('scorch_2', [-40.3, 0.01, 77.8], UPN, 1.6);
  dec('oil_5', [-38.9, 0.01, 75.7], UPN, 1.2);
  dec('blood_splat_4', [-23.2, 0.01, 59.8], UPN, 1.3);
  dec('grime_1', [-24.6, 0.01, 74.2], UPN, 1.4);
  L.props.push({ piece: 'cable_coil', pos: [-25.1, 0, 62.1], yaw: 30 });
  L.props.push({ piece: 'toolbox', pos: [-38.7, 0, 78.4], yaw: 20 });
  L.props.push({ piece: 'oxygen_tank', pos: [-41.4, 0, 75.6], yaw: 0 });

  return L;
}

export { D2R };
