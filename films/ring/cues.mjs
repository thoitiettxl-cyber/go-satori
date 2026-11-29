// RING cue sheet (schema of audio/cues.mjs: [local frame, effect, options]); shots k1..k7 of film.py
import { def } from '../../audio/sfx_core.mjs';
import { crowd } from '../../audio/sfx_phys.mjs';
import { St } from '../../audio/sfx_dsp.mjs';
def('arena_crowd', { d: 'a tournament crowd round a ring, roaring and settling', sync: .2, lv: -12, cat: 'amb', hi: 3000, fade: [.3, .5], def: { dur: 3 } },
  (o, r) => { const st = new St(o.dur + .8); crowd(st, r, { dur: o.dur, n: 28, a: 1, laugh: .12, hi: 2800, rate: 5.2, shape: u => .55 + .45 * Math.sin(Math.PI * Math.min(1, u * 1.2)) }); return st; });
export const KEY = 38;
const room = { room: 'coast', wet: .24, tail: .5 };
export const SCENES = { k1: room, k2: room, k3: { room: 'coast', wet: .3, tail: .6 }, k4: room, k5: { room: 'coast', wet: .3, tail: .6 }, k6: room, k7: { room: 'coast', wet: .3, tail: .8 } };
export const CUES = {
  k1: [[0, 'cliff_wind', { db: -8, dur: 3.4 }], [0, 'arena_crowd', { dur: 3.6, db: -3 }], [64, 'boot_plant', { v: 1, snap: 'boot_plant' }], [66, 'boot_plant', { v: 1, db: -2, pan: .5 }], [68, 'swish', { dur: .3, db: -2 }], [70, 'launch', { snap: 'whoosh', pan0: -.5, pan1: .3 }]],
  k2: [[0, 'cliff_wind', { db: -10, dur: 3.4 }], [0, 'arena_crowd', { dur: 3.4, db: -4 }], [8, 'boot_plant', { v: 1, snap: 'boot_plant' }], [9, 'swish', { dur: .18 }],
       [10, 'block', { v: 0, who: 'vegeta', db: 1, duck: 4, hero: 1, snap: 'block' }], [10, 'hit', { w: 1, who: 'goku', db: -4, seed: 4 }],
       [19, 'whiff', { db: -2 }], [20, 'swish', { dur: .25, db: -3 }],
       [39, 'swish', { dur: .15, db: -4 }], [40, 'hit', { w: 3, who: 'vegeta', db: 1, duck: 5, hero: 1, seed: 5, snap: '^hit' }],
       [60, 'hit', { w: 1, who: 'goku', db: 0, duck: 3, hero: 1, seed: 6, snap: '^hit' }], [41, 'arena_crowd', { dur: 1.2, db: 2, seed: 3 }]],
  k3: [[0, 'cliff_wind', { db: -12, dur: 3.4 }], [0, 'crowd_breath', { db: -4 }], [64, 'aura_ignite', { who: 'goku', db: -2, snap: 'aura' }], [67, 'aura_ignite', { who: 'vegeta', db: -4 }], [70, 'aura_loop', { dur: 1.2, db: -7 }]],
  k4: [[0, 'cliff_wind', { db: -10, dur: 3.4 }], [0, 'arena_crowd', { dur: 3.4, db: -4 }], [9, 'swish', { dur: .18 }], [10, 'whiff', { db: -2 }], [19, 'swish', { dur: .18 }],
       [20, 'block', { v: 1, who: 'goku', db: 0, hero: 1, duck: 3, snap: 'block' }], [34, 'launch', { snap: 'launch', db: -3, pan0: -.2, pan1: .7 }],
       [48, 'boot_plant', { v: 2, db: 1, snap: 'crater' }], [48, 'weight_drop', { db: 1 }], [49, 'stones_fall', { n: 8, db: -6 }], [49, 'dust_puff', { db: -6 }]],
  k5: [[0, 'cliff_wind', { db: -10, dur: 3.4 }], [12, 'aura_ignite', { who: 'goku', db: -2, snap: 'aura' }], [14, 'aura_loop', { dur: 2.8, db: -6 }], [60, 'aura_flash', { step: 3, db: -2 }], [75, 'swish', { dur: .3, db: -2 }], [76, 'launch', { snap: 'launch', pan0: -.6, pan1: .3 }]],
  k6: [[0, 'cliff_wind', { db: -9, dur: 3.4 }], [21, 'launch', { snap: 'launch', db: -2, pan0: -.5, pan1: .2 }], [28, 'swish', { dur: .15, db: -4 }],
       [30, 'hit', { w: 4, who: 'goku', db: 2, duck: 7, hero: 1, seed: 3, snap: '^hit' }], [30, 'the_blow', { db: -2 }], [33, 'launch', { db: -4, pan0: 0, pan1: .7, snap: 'whoosh' }],
       [46, 'boot_plant', { v: 2, db: 1, snap: 'crater' }], [46, 'weight_drop', { db: 1 }], [47, 'stones_fall', { n: 8, db: -6 }], [47, 'dust_puff', { db: -6 }], [50, 'arena_crowd', { dur: 2.4, db: 1, seed: 4 }]],
  k7: [[0, 'cliff_wind', { db: -10, dur: 3.4 }], [0, 'arena_crowd', { dur: 3.4, db: -2, seed: 5 }], [44, 'aura_ignite', { who: 'goku', db: -2, snap: 'aura' }], [48, 'aura_ignite', { who: 'vegeta', db: -3 }], [52, 'aura_loop', { dur: 1.6, db: -6 }]],
};
export const KIAI = [['k2', 57, 'man', 'kiai', -16, -.2], ['k4', 38, 'man', 'grunt', -18, -.2], ['k5', 56, 'man', 'roar', -14, -.3], ['k6', 27, 'man', 'kiai', -13, -.2], ['k6', 60, 'deep', 'grunt', -22, .3], ['k7', 46, 'deep', 'roar', -18, .2]];
export const MUSIC = { intensity: [[0, .3], [60, .4], [80, .7], [120, .95], [140, .7], [160, .35], [225, .5], [240, .75], [270, .85], [300, .6], [320, .4], [390, .6], [420, 1], [430, .9], [450, .5], [490, .5], [524, .85], [560, .9]] };
