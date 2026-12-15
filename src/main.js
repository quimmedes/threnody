// THRENODY — entry point.
import { Game } from './game/Game.js';
import { UI } from './ui/UI.js';
import { GraphicsSettings } from './core/Settings.js';

async function boot() {
  const app = document.getElementById('app');
  const gfx = await GraphicsSettings.create();
  const game = new Game(app, gfx);
  window.__game = game;
  game.events.on('devicelost', () => {
    gfx.stepDown('The graphics device was lost');
    UI.fatal(gfx.notice || 'The graphics device was lost.', () => gfx.restart());
  });
  try {
    await game.init((f, label) => UI.loading(f, label, gfx));
    game.start();
  } catch (e) {
    console.error(e);
    window.__shotError = String(e && e.stack || e);
    const el = document.createElement('pre');
    el.style.cssText = 'position:fixed;inset:20px;color:#f87;font:12px monospace;white-space:pre-wrap;z-index:99';
    el.textContent = 'Failed to start: ' + (e && e.stack || e);
    document.body.appendChild(el);
  }
}
boot();
