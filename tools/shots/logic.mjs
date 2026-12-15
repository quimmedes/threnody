#!/usr/bin/env node
// Fast logic test: loads the game with ?norender, runs N simulated frames via a page-side script, prints JSON.
// Usage: node tools/shots/logic.mjs "<query>" "<js expression run each frame (optional)>" [--frames 300]
import { chromium } from '/opt/node-tools/node_modules/playwright/index.mjs';
const [query = '', perFrame = '', ...rest] = process.argv.slice(2);
const fi = rest.indexOf('--frames'); const frames = fi >= 0 ? +rest[fi + 1] : 300;
const flags = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=vulkan', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist'];
const browser = await chromium.launch({ headless: true, args: flags });
const page = await browser.newPage({ viewport: { width: 320, height: 180 } });
const t0 = Date.now();
page.on('console', (m) => { if (!/GPU stall|\[vite\]/.test(m.text())) console.log(`${((Date.now() - t0) / 1000).toFixed(1)}s [${m.type()}] ${m.text()}`.slice(0, 600)); });
const poll = setInterval(async () => { try { const l = await page.evaluate(() => (document.getElementById('pltxt') || {}).textContent); console.log(`${((Date.now() - t0) / 1000).toFixed(1)}s [stage] ${l}`); } catch (e) {} }, 10000);
page.on('pageerror', (e) => console.log('[pageerror]', e.message, (e.stack || '').split('\n').slice(0, 4).join(' | ')));
// GAME_URL points the harness at another server (e.g. `vite preview` of a production build)
await page.goto(`${process.env.GAME_URL || 'http://localhost:5173/'}?norender=1&shot=1&mute=1&frames=999999&${query}`, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__game && window.__game.state === 'playing' && window.__stats || window.__shotError, null, { timeout: 300000, polling: 200 });
console.log(`[test] booted in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
const out = await page.evaluate(async ({ frames, perFrame }) => {
  const g = window.__game; const log = [];
  g.renderer.setAnimationLoop(null);
  const fn = perFrame ? new Function('g', 'f', 'log', 'THREE', perFrame) : null;
  for (let f = 0; f < frames; f++) { if (fn) fn(g, f, log, window.__THREE); g.tick(); }
  return { log, stats: window.__stats, player: { pos: g.player.position.toArray(), hp: g.player.health, alive: g.player.alive, mag: g.player.weapon.mag, reserve: g.player.weapon.reserve },
    enemies: g.enemies.list.map((e) => ({ id: e.id, type: e.type, state: e.state, hp: Math.round(e.hp), pos: e.position.toArray().map((v) => +v.toFixed(2)), severed: [...e.severed] })) };
}, { frames, perFrame });
console.log(JSON.stringify(out, null, 1).slice(0, 6000));
console.log(`[test] done in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
clearInterval(poll);
await browser.close();
