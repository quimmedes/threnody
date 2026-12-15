// Minimal, diegetic-leaning UI: health lives on the suit's spine; ammo appears beside the reticle only while
// aiming; prompts, objective, subtitles, title / pause / graphics / death / ending screens, fades, debug stats.
import { OPTIONS, PRESET_ORDER, presetLabel } from '../core/Settings.js';

export class UI {
  constructor(game) {
    this.game = game;
    const root = document.createElement('div'); root.id = 'ui'; document.body.appendChild(root);
    root.innerHTML = `
      <div id="reticle"><div class="dot"></div><div id="ammo"><span id="mag">10</span><span class="sep">/</span><span id="res">30</span></div></div>
      <div id="prompt"></div>
      <div id="objective"><div class="lbl">OBJECTIVE</div><div id="objtext"></div></div>
      <div id="subs"></div>
      <div id="flash"></div>
      <div id="stats"></div>
      <div id="title" class="screen">
        <div class="t1">THRENODY</div>
        <div class="t2">ORV MERIDIAN VIGIL · REFINERY DECK 7</div>
        <div id="loadbar"><div id="loadfill"></div></div>
        <div id="loadtxt">Loading</div>
        <div id="begin" class="hint">Click to begin</div>
        <button id="gfxopen"></button>
        <div id="titlenote" class="note"></div>
        <div class="controls">WASD move · Mouse look · RMB aim · LMB fire · R reload · F melee · Space stomp · E interact · Shift run · T flashlight</div>
      </div>
      <div id="pause" class="screen menu">
        <div class="t1 small">PAUSED</div>
        <button data-a="resume">Resume</button>
        <button data-a="restart">Restart from checkpoint</button>
        <button data-a="graphics">Graphics</button>
        <label>Mouse sensitivity <input type="range" id="sens" min="0.0008" max="0.005" step="0.0001"></label>
        <label>Master volume <input type="range" id="vol" min="0" max="1" step="0.01" value="0.9"></label>
        <label class="row"><input type="checkbox" id="invy"> Invert Y</label>
      </div>
      <div id="gfx" class="screen menu">
        <div class="t1 small">GRAPHICS</div>
        <div id="gfxrows"></div>
        <div id="gfxnote" class="note"></div>
        <button data-a="apply">Apply and restart</button>
        <button data-a="back">Back</button>
      </div>
      <div id="death" class="screen"><div class="t1 red">SIGNAL LOST</div><div class="hint">Press any key to retry</div></div>
      <div id="ending" class="screen"><div class="t1">THRENODY</div><div class="t2">END OF DEMO</div><div class="credits">Meshes, rigs, animation, textures, shaders and particles were generated from scratch, as was most of the sound.<br>Gunfire, creature voices and ambience use recordings from OpenGameArt: Horror Sound Effects Library by Little Robot Sound Factory (CC-BY 3.0, www.littlerobotsoundfactory.com), and CC0 packs by Ben Jaszczak et al., artisticdude, Ogrebane, rubberduck and Tsorthan Grove.</div></div>`;
    this.el = (id) => root.querySelector('#' + id);
    this.root = root;
    this.fade = { from: 0, to: 0, t: 0, dur: 0 };
    this.objT = 0; this.subT = 0; this.flashT = 0;
    this.showStats = new URLSearchParams(location.search).has('stats');
    if (game.shot) root.style.display = 'none';
    const P = game.input;
    this.el('sens').value = P.sensitivity;
    this.el('sens').oninput = (e) => { P.sensitivity = parseFloat(e.target.value); };
    this.el('vol').oninput = (e) => game.audio.setMasterVolume?.(parseFloat(e.target.value));
    this.el('invy').onchange = (e) => { P.invertY = e.target.checked; };
    root.querySelectorAll('#pause button').forEach((b) => b.onclick = () => {
      if (b.dataset.a === 'resume') this.togglePause(false);
      if (b.dataset.a === 'restart') { this.togglePause(false); game.script.respawn(); }
      if (b.dataset.a === 'graphics') this.el('gfx').classList.add('on');
    });
    this.buildGraphics();
    this.el('title').addEventListener('click', () => this.begin());
    game.renderer.domElement.addEventListener('click', () => { if (game.state === 'playing') game.input.requestLock(); });
    document.addEventListener('pointerlockchange', () => { if (!document.pointerLockElement && game.state === 'playing' && !this.ignoreUnlock) this.togglePause(true); this.ignoreUnlock = false; });
    if (!game.shot) { game.post.params.fade.value = 0; this.el('title').classList.add('on'); this.el('loadbar').style.display = 'none'; this.el('loadtxt').style.display = 'none'; this.el('begin').style.display = 'block'; }
  }

  /** Loading screen. It carries a graphics preset picker: a load that is too heavy can be restarted lighter
   *  without ever reaching the menus. */
  static loading(frac, label, gfx) {
    let el = document.getElementById('preload');
    if (!el) {
      el = document.createElement('div'); el.id = 'preload';
      el.innerHTML = `<div class="t1">THRENODY</div><div id="plbar"><div id="plfill"></div></div><div id="pltxt"></div>
        <div id="plgfx"><span>Graphics</span>${PRESET_ORDER.map((p) => `<button data-p="${p}"${p === gfx.preset ? ' class="on"' : ''}>${presetLabel(p)}</button>`).join('')}</div>
        <div id="plnote" class="note"></div>`;
      el.querySelector('#plnote').textContent = gfx.notice || 'Slow to load or unstable? Pick a lower setting.';
      el.querySelector('#plgfx').onclick = (e) => { const p = e.target.dataset.p; if (p) { gfx.setPreset(p); gfx.restart(); } };
      document.body.appendChild(el);
    }
    el.querySelector('#plfill').style.width = (frac * 100).toFixed(1) + '%';
    el.querySelector('#pltxt').textContent = label || '';
    if (frac >= 1) setTimeout(() => el.remove(), 200);
  }

  /** Blocking message with a reload button (the graphics device was lost). */
  static fatal(text, onReload) {
    const el = document.createElement('div'); el.id = 'fatal';
    el.innerHTML = '<div class="t1 small red">SIGNAL LOST</div><div class="note"></div><button>Reload</button>';
    el.querySelector('.note').textContent = text;
    el.querySelector('button').onclick = onReload;
    document.body.appendChild(el);
    document.exitPointerLock();
  }

  /** Graphics screen (reached from the title and the pause menu): a preset plus one select per option. */
  buildGraphics() {
    const g = this.game, gfx = g.gfx, rows = this.el('gfxrows');
    const select = (key, options) => `<select data-k="${key}">${options}</select>`;
    rows.innerHTML = `<span>Preset</span>${select('preset', PRESET_ORDER.map((p) => `<option value="${p}">${presetLabel(p)}</option>`).join('') + '<option value="custom" disabled>Custom</option>')}`
      + OPTIONS.map((o) => `<span>${o.label}${o.live ? '' : ' *'}</span>${select(o.key, o.choices.map(([, label], i) => `<option value="${i}">${label}</option>`).join(''))}`).join('');
    rows.onchange = (e) => {
      const k = e.target.dataset.k;
      if (k === 'preset') gfx.setPreset(e.target.value);
      else gfx.set(k, OPTIONS.find((o) => o.key === k).choices[e.target.value][0]);
      g.applyGraphics();
      this.syncGraphics();
    };
    this.el('gfxopen').onclick = (e) => { e.stopPropagation(); this.el('gfx').classList.add('on'); }; // not a "begin" click
    this.root.querySelectorAll('#gfx button').forEach((b) => b.onclick = () => {
      if (b.dataset.a === 'apply') gfx.restart();
      if (b.dataset.a === 'back') this.el('gfx').classList.remove('on');
    });
    this.el('titlenote').textContent = gfx.notice;
    this.syncGraphics();
  }

  syncGraphics() {
    const gfx = this.game.gfx;
    for (const s of this.el('gfxrows').querySelectorAll('select')) {
      const k = s.dataset.k;
      s.value = k === 'preset' ? gfx.preset : OPTIONS.find((o) => o.key === k).choices.findIndex(([v]) => v === gfx.options[k]);
    }
    const pending = gfx.needsRestart;
    this.root.querySelector('#gfx [data-a="apply"]').style.display = pending ? '' : 'none';
    this.el('gfxnote').textContent = pending ? 'Restart to apply the changed * settings.' : '* applies after a restart';
    this.el('gfxopen').textContent = 'Graphics: ' + (gfx.preset === 'custom' ? 'Custom' : presetLabel(gfx.preset));
  }

  begin() {
    const g = this.game;
    if (g.state !== 'title') return;
    g.audio.resume?.();
    g.input.requestLock();
    this.el('title').classList.remove('on');
    this.el('gfx').classList.remove('on');
    g.state = 'playing';
    this.fadeTo(1, 3.5);
    g.sound.music('explore');
  }

  togglePause(force) {
    const g = this.game;
    const want = force ?? g.state !== 'paused';
    if (want && g.state === 'playing') { g.state = 'paused'; this.el('pause').classList.add('on'); g.audio.setBusVolume?.('sfx', 0.3); this.ignoreUnlock = true; g.input.exitLock(); }
    else if (!want && g.state === 'paused') { g.state = 'playing'; this.el('pause').classList.remove('on'); this.el('gfx').classList.remove('on'); g.audio.setBusVolume?.('sfx', 1); this.ignoreUnlock = true; g.input.requestLock(); }
  }

  fadeTo(v, dur) { const u = this.game.post.params.fade; this.fade = { from: u.value, to: v, t: 0, dur: Math.max(0.001, dur) }; }
  setObjective(text) { if (!text) { this.el('objective').classList.remove('on'); return; } this.el('objtext').textContent = text; this.el('objective').classList.add('on'); this.objT = 7; }
  subtitle(who, text, dur = 4) { this.el('subs').innerHTML = `<span class="who">${who}</span> ${text}`; this.el('subs').classList.add('on'); this.subT = dur; }
  flash(text, dur = 1.4) { this.el('flash').textContent = text; this.el('flash').classList.add('on'); this.flashT = dur; }
  prompt(label, pad) {
    const el = this.el('prompt');
    if (!label) { el.classList.remove('on'); return; }
    el.innerHTML = `<span class="key">${pad ? 'A' : 'E'}</span> ${label}`; el.classList.add('on');
  }
  showDeath(onRetry) {
    this.el('death').classList.add('on');
    const h = () => { removeEventListener('keydown', h); removeEventListener('mousedown', h); setTimeout(() => onRetry(), 50); };
    setTimeout(() => { addEventListener('keydown', h); addEventListener('mousedown', h); }, 600);
  }
  hideDeath() { this.el('death').classList.remove('on'); }
  showEnding() { this.el('ending').classList.add('on'); this.game.input.exitLock(); }

  update(dt, input) {
    const g = this.game, P = g.player;
    // fade
    if (this.fade.dur) { this.fade.t += dt || 1 / 60; const k = Math.min(1, this.fade.t / this.fade.dur); g.post.params.fade.value = this.fade.from + (this.fade.to - this.fade.from) * (k * k * (3 - 2 * k)); if (k >= 1) this.fade.dur = 0; }
    const rdt = dt || 1 / 60;
    if (this.objT > 0) { this.objT -= rdt; if (this.objT <= 0) this.el('objective').classList.remove('on'); }
    if (this.subT > 0) { this.subT -= rdt; if (this.subT <= 0) this.el('subs').classList.remove('on'); }
    if (this.flashT > 0) { this.flashT -= rdt; if (this.flashT <= 0) this.el('flash').classList.remove('on'); }
    if (g.state === 'title' && input.anyKey && input.gamepad) this.begin();
    if (P && P.weapon) {
      const aiming = P.aiming && g.state === 'playing';
      this.el('reticle').classList.toggle('on', aiming);
      this.el('mag').textContent = P.weapon.reloading ? '··' : String(P.weapon.mag);
      this.el('res').textContent = String(P.weapon.reserve);
      this.el('ammo').classList.toggle('low', P.weapon.mag <= 2);
    }
    if (this.showStats) {
      const s = g.stats;
      this.el('stats').textContent = `${s.fps.toFixed(0)} fps  cpu ${s.cpuMs.toFixed(1)}ms  frame ${s.frameMs.toFixed(1)}ms  draws ${s.drawCalls}  tris ${(s.triangles / 1000).toFixed(0)}k  ${Math.round(g.renderer.getPixelRatio() * innerHeight)}p  zone ${g.level.currentZone}`;
    }
  }
}
