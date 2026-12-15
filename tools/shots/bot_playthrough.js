// Page-side playthrough bot for tools/shots/logic.mjs (runs once per frame before g.tick()).
//   node tools/shots/logic.mjs "" "$(cat tools/shots/bot_playthrough.js)" --frames 9000
// Walks the whole route with real inputs where it matters (walking, aiming, firing, reloading, interacting),
// teleports between legs, fights every spawned creature with the actual weapon (aiming at limbs first so the
// dismemberment path runs), throws the relay, clears the tram platform and boards it. Logs a timeline.
const Vec3 = g.player.position.constructor; // THREE.Vector3 without a global THREE
const V = (x, y, z) => new Vec3(x, y, z);
const B = g.__bot || (g.__bot = {
  leg: 0, t: 0, fired: 0, hits: 0, kills: 0, deaths: 0, errors: [],
  legs: [
    { name: 'intro', start: () => { if (g.script.phase !== 'intro') g.script.intro(); }, wait: () => g.script.phase === 'play' && g.script.t > 15, max: 900 },
    { name: 'walk_c7', walk: true, to: V(0, 0, 10.2), max: 400 },
    { name: 'fight_c7_crawler', fight: true, settle: 60, max: 900 },
    { name: 'c7_crawler2', tp: [V(0, 0, 25), 0], fight: true, settle: 60, max: 900 },
    { name: 'junction', tp: [V(0, 0, 37.5), 0], wait: () => g.script.checkpoint.id === 'junction', max: 120 },
    { name: 'corrD', tp: [V(-1.5, 0, 56), -90], max: 30 },
    { name: 'hall_husk1', tp: [V(-18, 0, 61), -90], fight: true, settle: 90, max: 1500 },
    { name: 'walk_to_relay', tp: [V(-9, 0, 61), -90], walk: true, run: true, to: [V(-24, 0, 61), V(-24, 0, 77), V(-39.6, 0, 77)], max: 1500 },
    { name: 'relay', interact: true, wait: () => g.script.powerOn, max: 300 },
    { name: 'ambush', fight: true, settle: 360, max: 3000 },
    { name: 'corrE', tp: [V(11, 0, 41), 90], fight: true, settle: 90, max: 1500 },
    { name: 'tram', tp: [V(30, 0, 44), 90], fight: true, settle: 30, max: 900 },
    { name: 'board', interact: true, wait: () => g.state === 'ending', max: 300 },
    { name: 'ending', wait: () => !!document.querySelector('#ending.on, .ending.on, [id$=ending].on'), max: 500 },
    { name: 'done', max: 1 },
  ],
});
if (!B.hooked) {
  B.hooked = true;
  g.events.on('enemyKilled', (e) => { B.kills++; log.push(`${g.frame} killed ${e.id} severed=[${[...e.severed]}]`); });
  window.addEventListener('error', (ev) => B.errors.push(String(ev.message)));
}
const P = g.player, rig = g.cameraRig;
const L = B.legs[B.leg];
if (!L) return;
const say = (m) => log.push(`${f} [${L.name}] ${m}`);
if (B.t === 0) {
  say(`start pos=${P.position.toArray().map((v) => v.toFixed(1))} hp=${P.health.toFixed(0)}`);
  if (L.tp) { P.teleport(L.tp[0], L.tp[1]); rig.yaw = P.yaw + Math.PI; rig.pitch = -0.05; }
  if (L.start) L.start();
  if (L.fight) P.weapon.reserve = Math.min(P.weapon.maxReserve, P.weapon.reserve + 10); // stands in for the pickups the bot skips
}
B.t++;
if (!P.alive) {
  B.deaths++; say('player died -> respawn');
  P.health = P.maxHealth; // keep the bot going
}
P.health = Math.max(P.health, 35); // god-ish: the bot is testing flow, not balance
const ov = {};
let done = false;
if (L.walk) {
  // real locomotion input: camera looks at the next waypoint, push forward (optionally sprint)
  const pts = Array.isArray(L.to) ? L.to : [L.to];
  L.wi = L.wi || 0;
  const d = pts[L.wi].clone().sub(P.position).setY(0);
  if (d.length() < 0.7) { if (L.wi < pts.length - 1) { L.wi++; say(`reached waypoint ${L.wi}`); } else done = true; }
  rig.yaw = Math.atan2(d.x, d.z) + Math.PI; rig.pitch = -0.05;
  ov.moveY = 1; if (L.run) ov.sprint = true;
  // stuck detector
  L.lastP = L.lastP || P.position.clone(); L.still = P.position.distanceTo(L.lastP) < 0.01 ? (L.still || 0) + 1 : 0; L.lastP.copy(P.position);
  if (L.still === 45) say(`STUCK at ${P.position.toArray().map((v) => v.toFixed(2))} heading to ${pts[L.wi].toArray()}`);
}
if (L.fight) {
  const foes = g.enemies.list.filter((e) => e.alive && e.position.distanceTo(P.position) < 40);
  const busy = foes.length || g.enemies.pending.length;
  if (!busy) { L.idle = (L.idle || 0) + 1; if (L.idle > L.settle) done = true; }
  else L.idle = 0;
  const e = foes.sort((a, b) => a.position.distanceTo(P.position) - b.position.distanceTo(P.position))[0];
  if (e && !['vent_wait'].includes(e.state)) {
    // aim at a limb first (dismemberment), then torso/head
    const order = e.type === 'husk' ? ['lowerarm_r', 'lowerarm_l', 'calf_l', 'spine_03', 'head'] : ['spine_02', 'head'];
    let bone = null;
    for (const n of order) { const b = e.bones && e.bones[n]; const part = { lowerarm_r: 'arm_r', lowerarm_l: 'arm_l', calf_l: 'leg_l' }[n]; if (b && !(part && e.severed.has(part))) { bone = b; break; } }
    const tgt = bone ? bone.getWorldPosition(V(0, 0, 0)) : e.position.clone().add(V(0, e.height * 0.6, 0));
    const cam = g.camera.getWorldPosition(V(0, 0, 0));
    const d = tgt.sub(cam).normalize();
    rig.yaw = Math.atan2(-d.x, -d.z); rig.pitch = Math.asin(Math.max(-1, Math.min(1, d.y)));
    ov.aim = true;
    const w = P.weapon;
    if (w.mag === 0) ov.reload = true;
    else if (B.t % 9 === 0 && P.aiming) { ov.firePressed = true; ov.fire = true; B.fired++; }
    // stomp (low targets) / melee anything that gets in close; out of rivets, close the distance and brawl
    const ed = e.position.distanceTo(P.position);
    if (ed < 1.6 && B.t % 24 === 0) { if (e.height < 1.2) ov.stomp = true; else ov.melee = true; }
    else if (w.mag === 0 && w.reserve === 0 && ed > 1.2) { ov.aim = false; rig.yaw = Math.atan2(P.position.x - e.position.x, P.position.z - e.position.z); ov.moveY = 1; }
  }
}
if (L.interact && B.t % 20 === 5) ov.interact = true;
if (L.wait && L.wait()) done = true;
if (!L.wait && !L.fight && !L.walk && B.t > (L.max || 1)) done = true;
g.inputOverride = ov;
if (done || B.t >= L.max) {
  const alive = g.enemies.list.filter((e) => e.alive).map((e) => `${e.id}:${e.state}:${Math.round(e.hp)}@${e.position.toArray().map((v) => v.toFixed(1))}`);
  say(`${done ? 'ok' : 'TIMEOUT'} after ${B.t}f pos=${P.position.toArray().map((v) => v.toFixed(1))} hp=${P.health.toFixed(0)} mag=${P.weapon.mag}/${P.weapon.reserve} alive=[${alive}] fired=${B.fired}`);
  B.leg++; B.t = 0;
}
if (L.name === 'done') log.push(`SUMMARY kills=${B.kills} fired=${B.fired} deaths=${B.deaths} errors=${JSON.stringify(B.errors)} objective=${(document.querySelector('#objective, .objective') || {}).textContent || ''}`);
