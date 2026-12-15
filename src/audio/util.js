// Small helpers shared by the audio modules (no three.js dependency: Object3D / Vector3 are duck-typed).

export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
export const lerp = (a, b, t) => a + (b - a) * t;
export const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
export const dbToGain = (db) => Math.pow(10, db / 20);
export const semitonesToRate = (st) => Math.pow(2, st / 12);
export const rand = (a, b) => a + Math.random() * (b - a);
export const randRange = (r) => (Array.isArray(r) ? rand(r[0], r[1]) : r);

/** Read a world position from Vector3-like {x,y,z}, [x,y,z], or an Object3D (matrixWorld). */
export function readPosition(src, out) {
  if (!src) return null;
  if (Array.isArray(src)) {
    out.x = src[0]; out.y = src[1]; out.z = src[2];
    return out;
  }
  if (src.matrixWorld && src.matrixWorld.elements) {
    const e = src.matrixWorld.elements;
    out.x = e[12]; out.y = e[13]; out.z = e[14];
    return out;
  }
  if (typeof src.x === 'number') {
    out.x = src.x; out.y = src.y; out.z = src.z || 0;
    return out;
  }
  return null;
}

/** Listener basis from an Object3D: position, forward (-Z of the object), up (+Y). */
export function readListener(obj, pos, fwd, up) {
  if (obj && obj.matrixWorld && obj.matrixWorld.elements) {
    const e = obj.matrixWorld.elements;
    pos.x = e[12]; pos.y = e[13]; pos.z = e[14];
    let fx = -e[8], fy = -e[9], fz = -e[10];
    let l = Math.hypot(fx, fy, fz) || 1;
    fwd.x = fx / l; fwd.y = fy / l; fwd.z = fz / l;
    let ux = e[4], uy = e[5], uz = e[6];
    l = Math.hypot(ux, uy, uz) || 1;
    up.x = ux / l; up.y = uy / l; up.z = uz / l;
    return true;
  }
  if (obj && typeof obj.x === 'number') { // plain position
    pos.x = obj.x; pos.y = obj.y; pos.z = obj.z || 0;
    return true;
  }
  return false;
}

export function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

/** Set an AudioParam smoothly (setTargetAtTime) or directly if no automation support. */
export function setParam(param, value, ctx, tc = 0.02) {
  if (!param) return;
  if (!Number.isFinite(value)) return;
  try {
    param.cancelScheduledValues(ctx.currentTime);
    param.setTargetAtTime(value, ctx.currentTime, tc);
  } catch (e) {
    param.value = value;
  }
}

/** Ramp an AudioParam from its current value to `value` over `time` seconds (linear). */
export function rampParam(param, value, ctx, time) {
  const now = ctx.currentTime;
  try {
    const cur = param.value;
    param.cancelScheduledValues(now);
    param.setValueAtTime(cur, now);
    param.linearRampToValueAtTime(value, now + Math.max(0.005, time));
  } catch (e) {
    param.value = value;
  }
}

/** Pick a random element avoiding the last `avoid` picks (stored in `history` array). */
export function pickNoRepeat(list, history, avoid = 1) {
  if (!list || list.length === 0) return null;
  if (list.length === 1) return list[0];
  const k = Math.min(avoid, list.length - 1);
  const recent = history.slice(-k);
  const pool = list.filter((x) => !recent.includes(x));
  const choice = pool[(Math.random() * pool.length) | 0];
  history.push(choice);
  if (history.length > 8) history.shift();
  return choice;
}
