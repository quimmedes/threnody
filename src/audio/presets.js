// Tunable sound-design data for the runtime engine: buses, reverb zones, zone ambience, music states.
// Everything here is plain data so the game / designers can tweak it without touching engine code.

export const BUSES = ['sfx', 'ambience', 'music', 'voice', 'ui'];

// Default reverb send per bus (pre-panner send into the active zone convolver; distance-independent so the
// direct/reverb ratio falls naturally with distance).
export const BUS_REVERB_SEND = { sfx: 0.32, ambience: 0.22, music: 0.0, voice: 0.0, ui: 0.0 };

// Zone return levels (applied on the convolver outputs). IRs are unit-energy.
export const ZONES = {
  corridor: { ir: 'ir_corridor', level: 0.85 },
  room: { ir: 'ir_room', level: 0.8 },
  hall: { ir: 'ir_hall', level: 1.0 },
  airlock: { ir: 'ir_airlock', level: 0.75 },
};

export const ENGINE_DEFAULTS = {
  maxVoices: 56, // global voice cap (voice stealing beyond this)
  hrtfVoices: 24, // HRTF panners budget; extra positional voices fall back to equal-power
  groupVoices: 8, // default per-group cap when the manifest does not specify one
  airAbsorption: 1.0, // scales the distance low-pass (0 disables)
  occlusionGainDb: -10, // attenuation at occlusion = 1
  occlusionCutoff: 450, // low-pass cutoff (Hz) at occlusion = 1
  helmetWet: 0.32, // breathing helmet IR mix
};

// Zone ambience: non-positional stereo beds + random positional one-shots scheduled around the listener.
//   interval [min,max] s between events, dist [min,max] m, vol [min,max] (x manifest volume),
//   occ [min,max] random occlusion (things heard through walls), elev [min,max] rad, chance per slot.
export const AMBIENCE = {
  airlock: {
    beds: [{ name: 'amb_drone_loop', volume: 0.5 }, { name: 'amb_dread_loop', volume: 0.5 }],
    oneshots: [
      { group: 'amb_groan', interval: [16, 40], dist: [12, 30], vol: [0.4, 0.75], occ: [0.3, 0.7] },
      { group: 'amb_drip', interval: [4, 10], dist: [2, 6], vol: [0.25, 0.5], elev: [0.3, 0.9] },
      { group: 'amb_clang_distant', interval: [25, 60], dist: [30, 60], vol: [0.3, 0.6], occ: [0.4, 0.8] },
    ],
  },
  corridor: {
    beds: [{ name: 'amb_drone_loop', volume: 0.7 }, { name: 'amb_dread_loop', volume: 0.6 }, { name: 'amb_belly_loop', volume: 0.4 }],
    oneshots: [
      { group: 'amb_drip', interval: [1.5, 5], dist: [2.5, 12], vol: [0.25, 0.6], elev: [0.2, 0.8] },
      { group: 'amb_groan', interval: [12, 30], dist: [15, 40], vol: [0.45, 0.9], occ: [0.2, 0.6] },
      { group: 'amb_clang_distant', interval: [16, 45], dist: [25, 70], vol: [0.35, 0.8], occ: [0.3, 0.7] },
      { group: 'amb_spark', interval: [30, 70], dist: [6, 16], vol: [0.15, 0.35], elev: [0.3, 0.8], chance: 0.6 },
      { group: 'husk_joint', interval: [50, 120], dist: [10, 25], vol: [0.25, 0.45], occ: [0.4, 0.8], chance: 0.4 },
      { group: 'amb_whisper', interval: [70, 160], dist: [8, 20], vol: [0.2, 0.4], occ: [0.2, 0.5], chance: 0.5 },
    ],
  },
  room: {
    beds: [{ name: 'amb_drone_loop', volume: 0.65 }, { name: 'amb_dread_loop', volume: 0.6 }, { name: 'amb_belly_loop', volume: 0.3 }],
    oneshots: [
      { group: 'amb_groan', interval: [14, 35], dist: [18, 45], vol: [0.45, 0.85], occ: [0.2, 0.6] },
      { group: 'amb_clang_distant', interval: [18, 50], dist: [25, 70], vol: [0.35, 0.75], occ: [0.2, 0.6] },
      { group: 'amb_drip', interval: [4, 12], dist: [3, 10], vol: [0.2, 0.45] },
      { group: 'amb_distant_scream', interval: [90, 200], dist: [40, 90], vol: [0.3, 0.55], occ: [0.3, 0.7], chance: 0.5 },
    ],
  },
  hall: {
    beds: [{ name: 'amb_foundry_loop', volume: 0.5 }, { name: 'amb_drone_loop', volume: 0.25 }, { name: 'amb_dread_loop', volume: 0.45 }],
    oneshots: [
      { group: 'amb_groan', interval: [9, 24], dist: [25, 70], vol: [0.6, 1.0], elev: [-0.3, 0.6] },
      { group: 'amb_clang_distant', interval: [12, 35], dist: [30, 90], vol: [0.5, 0.9], elev: [-0.5, 0.5] },
      { group: 'amb_steam_burst', interval: [25, 60], dist: [15, 45], vol: [0.3, 0.6], elev: [-0.4, 0.4], chance: 0.7 },
      { group: 'amb_distant_scream', interval: [80, 180], dist: [50, 110], vol: [0.35, 0.6], chance: 0.6 },
      { group: 'amb_arm_servo', interval: [40, 90], dist: [35, 80], vol: [0.35, 0.6], elev: [0.0, 0.6], chance: 0.5 },
      { group: 'chain_rattle', interval: [14, 40], dist: [12, 45], vol: [0.4, 0.8], elev: [0.3, 0.9], chance: 0.8 },
    ],
  },
  tram: {
    beds: [{ name: 'amb_drone_loop', volume: 0.55 }, { name: 'amb_dread_loop', volume: 0.5 }],
    oneshots: [
      { group: 'amb_groan', interval: [12, 30], dist: [20, 50], vol: [0.5, 0.9] },
      { group: 'amb_clang_distant', interval: [15, 40], dist: [30, 80], vol: [0.4, 0.8] },
      { group: 'amb_drip', interval: [3, 9], dist: [3, 12], vol: [0.2, 0.45] },
    ],
  },
  silent: { beds: [], oneshots: [] },
};

// Music stems (all exactly the same loop length so they stay sample-locked) and state mixes.
export const MUSIC_STEMS = ['mus_drone_a', 'mus_drone_b', 'mus_tension', 'mus_combat'];
export const MUSIC_STATES = {
  silence: { gains: { mus_drone_a: 0, mus_drone_b: 0, mus_tension: 0, mus_combat: 0 }, fade: 4.0 },
  explore: { gains: { mus_drone_a: 0.8, mus_drone_b: 0.45, mus_tension: 0, mus_combat: 0 }, fade: 4.0 },
  tension: { gains: { mus_drone_a: 0.6, mus_drone_b: 0.6, mus_tension: 0.9, mus_combat: 0 }, fade: 2.5 },
  combat: { gains: { mus_drone_a: 0.35, mus_drone_b: 0.15, mus_tension: 0.45, mus_combat: 1.0 }, fade: 0.8 },
  ending: { gains: { mus_drone_a: 0, mus_drone_b: 0, mus_tension: 0, mus_combat: 0 }, fade: 2.0, sting: 'mus_ending' },
};

// Breathing state machine timing (seconds). The engine scales between these by intensity.
export const BREATH = {
  calm: { pause: [1.0, 1.9], overlap: 0.92 },
  exert: { pause: [0.03, 0.18], overlap: 0.86 },
  hurt: { pause: [0.25, 0.9], overlap: 0.9 },
};
