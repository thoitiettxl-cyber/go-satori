// TEMPLATE cue module for .agents/skills/go-fight-choreography/templates/duel_shot.py (shot id t1).  Copy to films/<name>/cues.mjs (the imports are relative to that place) and rename the shot ids.
// an effect the engine does not have: register it here with the engine's own def() (audio/sfx_core.mjs:7), then cue it like any other
import { def } from '../../audio/sfx_core.mjs';
import { crowd } from '../../audio/sfx_phys.mjs';
import { St } from '../../audio/sfx_dsp.mjs';
def('arena_crowd', { d: 'a tournament crowd round a ring, roaring and settling', sync: .2, lv: -12, cat: 'amb', hi: 3000, fade: [.3, .5], def: { dur: 3 } },
  (o, r) => { const st = new St(o.dur + .8); crowd(st, r, { dur: o.dur, n: 28, a: 1, laugh: .12, hi: 2800, rate: 5.2, shape: u => .55 + .45 * Math.sin(Math.PI * Math.min(1, u * 1.2)) }); return st; });
// cue sheet of the ref duel (same schema as audio/cues.mjs: [local frame, effect, options])
export const KEY = 38;                                                  // D: midi of the root
export const SCENES = { t1: { room: 'coast', wet: .24, tail: .5 } };
export const CUES = {
  t1: [[0, 'cliff_wind', { db: -8, dur: 3.4 }], [0, 'arena_crowd', { dur: 3.6, db: -2 }], [31, 'arena_crowd', { dur: 1.6, db: 3, seed: 2 }], [8, 'boot_plant', { v: 1, snap: 'boot_plant' }], [9, 'swish', { dur: .18 }],
       [10, 'block', { v: 0, who: 'vegeta', db: 1, duck: 4, hero: 1, snap: 'block' }], [10, 'hit', { w: 1, who: 'goku', db: -4, seed: 4 }],
       [19, 'whiff', { db: -2 }], [20, 'swish', { dur: .25, db: -3 }],
       [30, 'hit', { w: 4, who: 'goku', db: 2, duck: 6, hero: 1, seed: 3, snap: '^hit' }], [33, 'launch', { db: -4, pan0: 0, pan1: .7 }],
       [46, 'boot_plant', { v: 2, db: 1, snap: 'crater' }], [46, 'weight_drop', { db: 1 }], [47, 'stones_fall', { n: 8, db: -6 }], [47, 'dust_puff', { db: -6 }],
       [70, 'aura_ignite', { who: 'goku', db: -3, snap: 'aura' }], [72, 'aura_loop', { dur: 1.0, db: -8 }]],
};
export const KIAI = [['t1', 27, 'man', 'kiai', -15, -.2], ['t1', 66, 'deep', 'roar', -18, .3]];   // [shot, lf, body man|boy|deep, kiai|grunt|roar, dB, pan]
export const MUSIC = { intensity: [[0, .35], [28, .6], [32, .9], [46, .5], [70, .8], [80, .9]] };
