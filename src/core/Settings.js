// Graphics settings: the option list, presets, persistence (localStorage), a first-run guess from the device, and
// a crash guard that lowers the settings after a session that did not end cleanly (tab crash, lost GPU device).
// `live` options apply at once; the others size GPU resources or shader permutations and take effect on a reload.

const STORE = 'threnody.graphics', SESSION = 'threnody.session';
const OFF_ON = [[false, 'Off'], [true, 'On']];

/** Every option's choices run from cheapest to most expensive (the crash guard relies on that order). */
export const OPTIONS = [
  { key: 'resolution', label: 'Resolution', live: true, choices: [[540, '540p'], [720, '720p'], [900, '900p'], [1080, '1080p'], [1440, '1440p'], [0, 'Native']] },
  { key: 'dynamicRes', label: 'Dynamic resolution', live: true, choices: [[true, 'On'], [false, 'Off']] },
  { key: 'fpsLimit', label: 'Frame rate limit', live: true, choices: [[30, '30 fps'], [60, '60 fps'], [0, 'Unlimited']] },
  { key: 'textures', label: 'Textures', choices: [['low', 'Low'], ['medium', 'Medium'], ['high', 'High']] },
  { key: 'shadows', label: 'Shadows', choices: [['off', 'Off'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']] },
  { key: 'lighting', label: 'Lighting', choices: [['low', 'Low'], ['medium', 'Medium'], ['high', 'High']] },
  { key: 'fog', label: 'Volumetric fog', choices: [['off', 'Off'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']] },
  { key: 'ao', label: 'Ambient occlusion', choices: OFF_ON },
  { key: 'reflections', label: 'Reflections', choices: OFF_ON },
  { key: 'bloom', label: 'Bloom', choices: OFF_ON },
  { key: 'aa', label: 'Anti-aliasing', choices: [['off', 'Off'], ['fxaa', 'FXAA'], ['taa', 'TAA']] },
];

export const PRESET_ORDER = ['minimum', 'low', 'medium', 'high', 'ultra'];
/** Each preset is at least as expensive as the one before it in every option. The frame rate limit is a
 *  preference, not part of a preset. */
export const PRESETS = {
  minimum: { resolution: 540,  dynamicRes: true,  textures: 'low',    shadows: 'off',    lighting: 'low',    fog: 'off',    ao: false, reflections: false, bloom: false, aa: 'fxaa' },
  low:     { resolution: 720,  dynamicRes: true,  textures: 'medium', shadows: 'low',    lighting: 'low',    fog: 'low',    ao: false, reflections: false, bloom: true,  aa: 'fxaa' },
  medium:  { resolution: 1080, dynamicRes: true,  textures: 'medium', shadows: 'medium', lighting: 'medium', fog: 'medium', ao: true,  reflections: false, bloom: true,  aa: 'taa' },
  high:    { resolution: 1440, dynamicRes: false, textures: 'high',   shadows: 'high',   lighting: 'high',   fog: 'high',   ao: true,  reflections: true,  bloom: true,  aa: 'taa' },
  ultra:   { resolution: 0,    dynamicRes: false, textures: 'high',   shadows: 'ultra',  lighting: 'high',   fog: 'ultra',  ao: true,  reflections: true,  bloom: true,  aa: 'taa' },
};
const PRESET_OPTIONS = OPTIONS.filter((o) => o.key in PRESETS.low);
export const presetLabel = (p) => p[0].toUpperCase() + p.slice(1);

// texMax: longest texture side in px (a 2048² RGBA texture with mips is 22 MB of GPU memory, a 1024² one 5.6 MB);
// decalAtlas: size of the two decal atlases
const TEXTURES = {
  low:    { texMax: 512,  aniso: 2, decalAtlas: [2048, 1024] },
  medium: { texMax: 1024, aniso: 4, decalAtlas: [4096, 2048] },
  high:   { texMax: 2048, aniso: 8, decalAtlas: [4096, 2048] },
};
// maxShadowLights counts the flashlight, which takes the first shadow map
const SHADOWS = {
  off:    { maxShadowLights: 0, shadowMapSize: 512 },
  low:    { maxShadowLights: 1, shadowMapSize: 512 },
  medium: { maxShadowLights: 2, shadowMapSize: 1024 },
  high:   { maxShadowLights: 3, shadowMapSize: 2048 },
  ultra:  { maxShadowLights: 4, shadowMapSize: 2048 },
};
// lights: LightManager pool sizes (every pooled light is evaluated on every lit pixel);
// contact: pool slots per category that get screen-space contact shadows
const LIGHTING = {
  low:    { lights: { pointVol: 1, point: 3, spotVol: 3, spot: 1 }, contact: null },
  medium: { lights: { pointVol: 2, point: 4, spotVol: 4, spot: 2 }, contact: { spotVol: 2, spot: 1, point: 1, pointVol: 0 } },
  high:   { lights: { pointVol: 2, point: 6, spotVol: 5, spot: 3 }, contact: { spotVol: 2, spot: 1, point: 2, pointVol: 1 } },
};
// volScale: resolution of the scattering pass; volSteps: ray-march steps per fog volume
const FOG = {
  off:    { volumetric: false, volScale: 0.25, volSteps: 10 },
  low:    { volumetric: true,  volScale: 0.25, volSteps: 10 },
  medium: { volumetric: true,  volScale: 0.25, volSteps: 14 },
  high:   { volumetric: true,  volScale: 0.33, volSteps: 18 },
  ultra:  { volumetric: true,  volScale: 0.5,  volSteps: 24 },
};
const LIVE = ['maxHeight', 'dynamicRes', 'fpsLimit'];

/** Option values -> the quality object the renderer, post pipeline, lights and loaders read. */
export function resolveQuality(o) {
  const shadows = SHADOWS[o.shadows], lighting = LIGHTING[o.lighting];
  return {
    maxHeight: o.resolution || Infinity, dynamicRes: o.dynamicRes, fpsLimit: o.fpsLimit || 0,
    ...TEXTURES[o.textures], ...shadows, ...FOG[o.fog],
    lights: lighting.lights,
    contact: shadows.maxShadowLights > 0 ? lighting.contact : null, // contact shadows ride the shadow system
    ao: o.ao, ssr: o.reflections, bloom: o.bloom, traa: o.aa === 'taa', fxaa: o.aa === 'fxaa',
  };
}

// storage can be blocked (privacy modes): settings then last for the page only
function read(kind, key) { try { return window[kind].getItem(key); } catch (e) { return null; } }
function write(kind, key, value) {
  try { if (value === null) window[kind].removeItem(key); else window[kind].setItem(key, value); } catch (e) { /* blocked */ }
}

const rank = (opt, v) => opt.choices.findIndex(([c]) => c === v);

/** The options one preset step cheaper (option by option, never raising one); null at the floor. */
function lowered(o) {
  // the cheapest preset that is at least as expensive as `o` everywhere (Ultra always is)
  const level = PRESET_ORDER.findIndex((p) => PRESET_OPTIONS.every((opt) => rank(opt, o[opt.key]) <= rank(opt, PRESETS[p][opt.key])));
  if (level < 1) return null;
  const target = PRESETS[PRESET_ORDER[level - 1]], out = { ...o };
  for (const opt of PRESET_OPTIONS) if (rank(opt, target[opt.key]) < rank(opt, o[opt.key])) out[opt.key] = target[opt.key];
  return out;
}

/** First-run preset from what the browser tells about the device. Deliberately conservative: starting too low
 *  costs some looks, starting too high costs a crashed tab. */
async function detectPreset() {
  let gl = '', gpu = '';
  try {
    const c = document.createElement('canvas').getContext('webgl');
    const ext = c.getExtension('WEBGL_debug_renderer_info');
    gl = String(c.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : c.RENDERER));
    c.getExtension('WEBGL_lose_context')?.loseContext();
  } catch (e) { /* no WebGL */ }
  try { // the adapter the renderer will get (on dual-GPU laptops WebGL may sit on the integrated one)
    const a = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (a) gpu = `${a.info.vendor} ${a.info.architecture}`;
  } catch (e) { /* no WebGPU */ }
  const all = `${gl} ${gpu}`;
  if (!all.trim() || /SwiftShader|llvmpipe|Software|Microsoft Basic/i.test(all)) return 'minimum';
  if (/Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || (navigator.deviceMemory || 8) <= 4 || (navigator.hardwareConcurrency || 8) <= 4) return 'low';
  if (/RTX|RX [6-9]\d{3}|GTX 1[06-9][78]0|Arc\(TM\) [AB]\d{3}/i.test(gl)) return 'high';
  if (/nvidia/i.test(gpu)) return 'medium';
  if (/Intel|Mali|Adreno|PowerVR|qualcomm|Radeon\(TM\) (Graphics|Vega)|Radeon Graphics/i.test(all)) return 'low';
  return 'medium';
}

export class GraphicsSettings {
  /**
   * `?quality=<preset>` pins that preset for the page load (tooling, links); `?shot` captures are never adaptive
   * and default to High.
   */
  static async create(params = new URLSearchParams(location.search)) {
    const shot = params.has('shot');
    const pin = PRESETS[params.get('quality')] ? params.get('quality') : shot ? 'high' : null;
    let saved = null;
    if (!pin) { try { saved = JSON.parse(read('localStorage', STORE)); } catch (e) { /* corrupt entry */ } }
    const options = { fpsLimit: shot ? 0 : 60, ...PRESETS[pin || (saved ? 'medium' : await detectPreset())] };
    for (const o of OPTIONS) if (saved && rank(o, saved[o.key]) >= 0) options[o.key] = saved[o.key];
    if (shot) options.dynamicRes = false;
    const s = new GraphicsSettings(options);
    if (!shot) {
      // the marker is removed when the page goes away normally: finding it means the last page in this tab died
      const crashed = read('sessionStorage', SESSION);
      write('sessionStorage', SESSION, '1');
      addEventListener('pagehide', () => write('sessionStorage', SESSION, null));
      if (crashed && !pin && s.stepDown('The last session ended unexpectedly')) s.quality = resolveQuality(s.options);
    }
    return s;
  }

  constructor(options) {
    this.options = options;                 // what the menu shows and what is saved
    this.quality = resolveQuality(options); // what this page load runs with (only the live fields follow `options`)
    this.notice = '';
  }

  /** Name of the preset the options match, or 'custom'. */
  get preset() { return PRESET_ORDER.find((p) => PRESET_OPTIONS.every((o) => this.options[o.key] === PRESETS[p][o.key])) || 'custom'; }

  /** True when saved options differ from what is running (a reload applies them). */
  get needsRestart() { return JSON.stringify(resolveQuality(this.options)) !== JSON.stringify(this.quality); }

  set(key, value) { this.options[key] = value; this.commit(); }
  setPreset(name) { Object.assign(this.options, PRESETS[name]); this.commit(); }

  /** Lower the settings by one preset step after a crash or device loss. False when already at the floor. */
  stepDown(reason) {
    const o = lowered(this.options);
    if (!o) return false;
    this.options = o; this.commit();
    const p = this.preset;
    this.notice = `${reason}: graphics lowered${p === 'custom' ? '' : ' to ' + presetLabel(p)}.`;
    return true;
  }

  commit() {
    write('localStorage', STORE, JSON.stringify(this.options));
    const q = resolveQuality(this.options);
    for (const k of LIVE) this.quality[k] = q[k];
  }

  /** Reload with the saved settings (a `?quality=` pin in the URL would override them). */
  restart() {
    const u = new URL(location.href);
    u.searchParams.delete('quality');
    if (u.href === location.href) location.reload(); else location.replace(u);
  }
}
