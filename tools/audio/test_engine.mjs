#!/usr/bin/env node
// Headless engine test: loads /tests/audio.html?auto=1 in Chromium (autoplay allowed), waits for the
// self-test report (manifest, decode of every file, API scenarios, output metering) and prints it.
//   node tools/audio/test_engine.mjs                 # live AudioContext self-test
//   node tools/audio/test_engine.mjs --offline       # OfflineAudioContext full-engine render -> previews/audio/offline_render.wav
//   node tools/audio/test_engine.mjs --format=m4a    # force the AAC (.m4a) files (Safari fallback path)
// Requires the Vite dev server (bash tools/devserver.sh).
import { chromium } from '/opt/node-tools/node_modules/playwright/index.mjs';
import { writeFileSync, mkdirSync } from 'fs';

const args = process.argv.slice(2);
const offline = args.includes('--offline');
const base = process.env.BASE || 'http://localhost:5173';
const fmtArg = args.find((a) => a.startsWith('--format='));
const url = `${base}/tests/audio.html?auto=1${offline ? '&offline=1' : ''}${fmtArg ? '&format=' + fmtArg.slice(9) : ''}`;
const browser = await chromium.launch({ headless: true, args: ['--autoplay-policy=no-user-gesture-required'] });
const page = await browser.newPage();
const logs = [];
page.on('console', (m) => {
  const s = `[${m.type()}] ${m.text()}`;
  logs.push(s);
  if (m.type() === 'error' || m.type() === 'warning') console.log(s.slice(0, 400));
});
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
const t0 = Date.now();
// The Vite dev server may full-reload the page when other files change (HMR); the self-test then restarts and
// the wait/evaluate can fail with "Execution context was destroyed". Retry the whole run a few times.
let rep = null;
for (let attempt = 1; attempt <= 3 && !rep; attempt++) {
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForFunction(() => window.__audioReport, null, { timeout: 240000, polling: 500 });
    rep = await page.evaluate(() => window.__audioReport);
    if (offline) rep.__pcm = await page.evaluate(() => window.__offlinePcm);
  } catch (e) {
    console.log(`[test] attempt ${attempt} failed: ${String(e.message || e).split('\n')[0]}`);
    if (attempt === 3) throw e;
    await page.waitForTimeout(3000);
  }
}
if (offline) {
  const pcm = Buffer.from(rep.__pcm, 'base64');
  delete rep.__pcm;
  const hdr = Buffer.alloc(44);
  const sr = 48000, ch = 2;
  hdr.write('RIFF', 0); hdr.writeUInt32LE(36 + pcm.length, 4); hdr.write('WAVE', 8); hdr.write('fmt ', 12);
  hdr.writeUInt32LE(16, 16); hdr.writeUInt16LE(1, 20); hdr.writeUInt16LE(ch, 22); hdr.writeUInt32LE(sr, 24);
  hdr.writeUInt32LE(sr * ch * 2, 28); hdr.writeUInt16LE(ch * 2, 32); hdr.writeUInt16LE(16, 34); hdr.write('data', 36);
  hdr.writeUInt32LE(pcm.length, 40);
  mkdirSync('previews/audio', { recursive: true });
  writeFileSync('previews/audio/offline_render.wav', Buffer.concat([hdr, pcm]));
  console.log('wrote previews/audio/offline_render.wav');
}
console.log(JSON.stringify(rep, null, 1));
console.log(`[test] ${rep.ok ? 'PASS' : 'FAIL'} in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
await browser.close();
process.exit(rep.ok ? 0 : 1);
