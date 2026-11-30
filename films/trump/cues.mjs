// TRUMP: THE STRIKER cue sheet. Picture events carry the accents; this file sets room tone and the 144 BPM score shape.
export const KEY = 38;
export const MUSIC = {
  intensity: [[0, .42], [240, .62], [480, .76], [720, .68], [960, .82], [1200, .66], [1440, .78], [1680, .9], [1880, .45]]
};
export const SCENES = {
  t1: { room: 'coast', wet: .18, tail: .5 }, t2: { room: 'coast', wet: .22, tail: .5 }, t3: { room: 'lake', wet: .22, tail: .5 },
  t4: { room: 'night', wet: .16, tail: .4 }, t5: { room: 'coast', wet: .28, tail: .6 }, t6: { room: 'night', wet: .15, tail: .4 },
  t7: { room: 'night', wet: .10, tail: .3 }, t8: { room: 'coast', wet: .22, tail: .5 }, t9: { room: 'night', wet: .18, tail: .4 },
  t10: { room: 'lake', wet: .30, tail: .7 }, t11: { room: 'night', wet: .16, tail: .4 }, t12: { room: 'night', wet: .12, tail: .4 },
  t13: { room: 'coast', wet: .26, tail: .6 }, t14: { room: 'night', wet: .18, tail: .4 }, t15: { room: 'coast', wet: .20, tail: .5 },
  t16: { room: 'night', wet: .10, tail: .3 }, t17: { room: 'lake', wet: .30, tail: .7 }, t18: { room: 'night', wet: .13, tail: .4 },
  t19: { room: 'night', wet: .18, tail: .4 }, t20: { room: 'lake', wet: .30, tail: .7 }, t21: { room: 'night', wet: .15, tail: .4 },
  t22: { room: 'night', wet: .12, tail: .3 }, t23: { room: 'lake', wet: .22, tail: .5 }, t24: { room: 'coast', wet: .28, tail: .8 }
};
export const CUES = {
  t3: [[0, 'wind_face', { db: -8 }]],
  t5: [[0, 'crowd_breath', { db: -9 }]],
  t10: [[0, 'crowd_breath', { db: -4 }], [55, 'men_laugh', { db: -7 }]],
  t13: [[0, 'wind_face', { db: -9 }]],
  t15: [[0, 'wind_face', { db: -9 }]],
  t17: [[0, 'crowd_breath', { db: -3 }], [55, 'crowd_laugh', { db: -5 }]],
  t20: [[0, 'crowd_breath', { db: -3 }], [50, 'crowd_laugh', { db: -5 }]]
};
export const KIAI = [];
