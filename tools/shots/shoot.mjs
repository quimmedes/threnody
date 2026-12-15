#!/usr/bin/env node
// Headless screenshot harness (WebGPU via SwiftShader, CPU rendered).
// Usage: node tools/shots/shoot.mjs --url "http://localhost:5173/viewer.html?model=..." --out previews/x.png
//        [--w 1280] [--h 720] [--wait 0] [--timeout 240000] [--webgl] [--quiet]
// The page should set window.__shotReady = true when the frame is final (viewer/game do this when ?shot=1).
// If it never does, we screenshot at timeout anyway (and say so).
import { chromium } from '/opt/node-tools/node_modules/playwright/index.mjs';
import { mkdirSync, readFileSync } from 'fs';
import { dirname, join } from 'path';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? (args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : true) : d; };
const url = opt('url');
const out = opt('out', 'previews/shot.png');
const W = +opt('w', 1280), H = +opt('h', 720);
const wait = +opt('wait', 0);
const timeout = +opt('timeout', 240000);
const quiet = !!opt('quiet', false);
if (!url) { console.error('missing --url'); process.exit(2); }
mkdirSync(dirname(out), { recursive: true });

const flags = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=vulkan', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required'];
const browser = await chromium.launch({ headless: true, args: flags });
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
const t0 = Date.now();
const logs = [];
page.on('console', (m) => { const s = `[${m.type()}] ${m.text()}`; logs.push(s); if (!quiet || m.type() === 'error' || m.type() === 'warning') console.log(s.slice(0, 2000)); });
page.on('pageerror', (e) => { const s = `[pageerror] ${e.message}\n${e.stack || ''}`; logs.push(s); console.log(s.slice(0, 3000)); });
let finalUrl = url;
if (opt('webgl', false)) finalUrl += (url.includes('?') ? '&' : '?') + 'backend=webgl';
await page.goto(finalUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
let ok = false;
try {
  await page.waitForFunction(() => window.__shotReady === true || window.__shotError, null, { timeout, polling: 250 });
  const err = await page.evaluate(() => window.__shotError);
  if (err) console.log('[shot] page reported error:', err); else ok = true;
} catch (e) { console.log('[shot] timeout waiting for __shotReady; capturing anyway'); }
if (wait) await page.waitForTimeout(wait);
const stats = await page.evaluate(() => window.__stats || null).catch(() => null);
if (stats) console.log('[stats]', JSON.stringify(stats));
await page.screenshot({ path: out, timeout: 600000 });
console.log(`[shot] ${ok ? 'OK' : 'INCOMPLETE'} ${out} in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
// --views views.json: [{ name, spawn:[x,y,z], yaw, camyaw, pitch, frames, act, js }] -> <out dir>/<name>.png
const viewsFile = opt('views', null);
if (viewsFile && ok) {
  const views = JSON.parse(readFileSync(viewsFile, 'utf8'));
  for (const v of views) {
    const t1 = Date.now();
    await page.evaluate((spec) => window.__shotGoto(spec), v);
    try { await page.waitForFunction(() => window.__shotReady === true, null, { timeout, polling: 250 }); } catch (e) { console.log('[shot] view timeout', v.name); }
    const vout = join(dirname(out), v.name + '.png');
    const st = await page.evaluate(() => window.__stats || null).catch(() => null);
    await page.screenshot({ path: vout, timeout: 600000 });
    console.log(`[shot] view ${v.name} -> ${vout} in ${((Date.now() - t1) / 1000).toFixed(1)}s ${st ? JSON.stringify({ fps: +st.fps.toFixed(2), dc: st.drawCalls, tris: st.triangles, pos: st.pos, zone: st.zone }) : ''}`);
  }
}
await browser.close();
