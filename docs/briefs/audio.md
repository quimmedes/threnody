# Brief: Audio — synthesized sound library + spatial audio engine

Read docs/briefs/COMMON.md and docs/DESIGN.md first. Every sound is synthesized by your code (numpy/scipy offline
synthesis: modal/physical modeling, granular, FM, filtered noise, convolution) — no recordings, no sample packs.

## Your files
- tools/audio/** (generators; entry `python3 tools/audio/build_all.py`, deterministic seeds)
- public/assets/audio/** (+ public/assets/audio/manifest.json)
- src/audio/** (the runtime engine — you own this folder)
- previews/audio/** (spectrogram PNGs for your own inspection), docs/assets/audio.md

## Offline library (48 kHz, mono for positional SFX, stereo for ambience beds/music; normalized sensibly)
Encode Ogg Vorbis (`.ogg`, q≈5) AND `.m4a` (AAC) for Safari fallback. Seamless loops (crossfaded, zero-click,
loop points documented). Multiple variations for anything repeated. Suggested inventory (expand where useful):
- Footsteps: heavy mag-boot on metal grating ×8, on solid deck plate ×8, in shallow water ×6; suit foley (servo
  whirs, armor plate clanks, cloth/rubber creaks) ×10; landing ×3.
- Player: breathing inside a sealed helmet (filtered, slightly resonant; calm/exerted/injured inhale & exhale
  one-shots ×6 each, so the engine can sequence them by stress), heartbeat ×2 (normal, fast), pain grunts ×4, death ×1.
- Rivet Driver: fire ×5 (pneumatic slam + hot-rivet hiss + mechanical clack + low thump, punchy), dry fire,
  reload (coil mag eject, insert, latch) as 3 parts, charged shot ×2, rivet impact on metal ×5 (ping/clank with
  ringing modes), on flesh ×5 (wet thuck), ricochet ×3, shell/vent hiss ×2, laser sight hum loop (very quiet).
- Melee whoosh ×3, stomp impacts (metal + squelch) ×3, limb sever (wet tear + bone snap) ×3, gore splat ×4.
- Husk: idle breathing/gurgle loops ×2, growls ×6, screams ×3 (layered human-like + inhuman distortion, formant
  morphing), attack shrieks ×3, pain ×4, death ×3, footsteps (bare dead feet on metal, wet) ×6, joint clicks/cracks
  ×6, vent scraping/crawling loop.
- Crawler: skitter loop (many bony leg taps on metal), chitters ×6, leap screech ×3, death ×2.
- Ambience: ship hull groans/creaks ×8 (huge metal stress), distant metal impacts/clangs ×6, deep machinery drone
  loop (sub-heavy, slowly modulated), ventilation hiss loop, electrical hum loop, fluorescent tube buzz/flicker loop,
  water drips ×10 (into puddles & onto metal), dripping loop, steam bursts ×3, steam hiss loop, sparks/arcing ×5,
  distant screams/whispers ×4 (sparse, unsettling), foundry hall huge-space roomtone loop, giant mechanical arm servo
  moves ×4 (heavy hydraulics), power-up surge (lights coming on) ×1, alarm klaxon loop.
- Doors: heavy bulkhead open/close (hydraulic + seal hiss + clunk), locked buzz, airlock cycle (decompress/repress).
- Pickups/UI: ammo pickup, health pickup (spine refill tone), interact confirm, menu move/select, objective chime.
- Music/score (stems the engine can layer): low drone pad loops ×2 (dissonant, slowly evolving), tension loop
  (pulsing low strings-like synthesis), combat loop (percussive metal + low brass-like swells), stingers ×6 (sharp
  dissonant clusters for jump scares), ending sting.
- Convolution impulse responses (your own synthesized IRs, stereo): `ir_corridor` (tight metallic, flutter echoes
  ~1.2 s), `ir_room` (~1.8 s), `ir_hall` (cavernous metal hall ~6–8 s with long pre-delay and resonances),
  `ir_airlock` (small, ringing), `ir_helmet` (very short resonant – for breathing).

## Runtime engine (src/audio/AudioEngine.js, ES module, WebAudio; three.js r187 `three/webgpu` available)
API the game will call (implement exactly, plus anything else you find useful — document in docs/assets/audio.md):
```js
import { AudioEngine } from './audio/AudioEngine.js';
const audio = new AudioEngine();
await audio.init({ manifestUrl: '/assets/audio/manifest.json' }); // creates context lazily; resume() on first user input
audio.resume();
audio.setListener(object3D);              // usually the camera; updated every frame in update()
audio.update(dt);                         // positions, occlusion smoothing, ducking, music state
const h = audio.play(name, { position, object, volume, pitch, pitchVar, volVar, bus, loop, refDistance, rolloff,
                             maxDistance, occlusion /*0..1*/, delay });   // returns handle {stop(fade), setVolume, setPosition, playing}
audio.playVariant('footstep_grate', opts)  // picks a random variation of a group (no immediate repeats)
audio.setReverbZone(name, mix)            // 'corridor'|'room'|'hall'|'airlock' crossfaded convolution sends
audio.setMusicState(state)                // 'explore'|'tension'|'combat'|'silence'|'ending' with crossfades + stingers
audio.stinger(name?)                      // jump-scare sting
audio.setBreathing({ stress /*0..1*/, health /*0..1*/, exertion /*0..1*/ })  // drives procedural breathing + heartbeat
audio.setLowHealth(x)                     // muffling / tinnitus layer
audio.setMasterVolume(v); audio.setBusVolume(bus, v)
```
Buses: master → (sfx, ambience, music, voice/breath, ui) with a compressor/limiter on master. Positional sounds use
PannerNode HRTF with inverse-distance rolloff, air absorption (distance low-pass), optional occlusion low-pass
(the game passes occlusion 0..1 from raycasts), and per-zone convolution reverb sends (metallic reverberation).
Breathing/heartbeat are non-positional (inside the helmet, slight helmet IR). Random ambient one-shots (groans, distant
clangs, drips) scheduled around the listener at believable distances/directions to make the ship feel alive.
Make a standalone test page `tests/audio.html` (Vite serves /tests/audio.html) that exercises the API.

## Verify
Generate spectrograms/waveform PNGs and inspect them (no clipping, no DC, clean loop seams, sensible spectra), check
loudness consistency (RMS/LUFS-ish). You cannot listen, so reason carefully about the synthesis: aim for believable
physical sounds (modal synthesis for metal: inharmonic partials with realistic decay ratios; impacts with transient
noise bursts; creature vocals with formant filtering & nonlinear distortion of glottal-pulse sources).
