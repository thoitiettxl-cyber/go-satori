// ADULTING SKILLS cue sheet. 11,520 frames / 480 s; understated effects because Vietnamese narration carries the film.
export const KEY = 43; // G2: warmer and lighter than the original fight key
export const MUSIC = {
  intensity: [
    [0,.16],[480,.2],[960,.18],[1920,.22],[2880,.2],[3840,.22],[4800,.18],[5760,.2],[6720,.22],[7680,.2],[8640,.22],[9600,.2],[11040,.14]
  ]
};
export const SCENES = {};
for (let i=1;i<=24;i++) SCENES['v'+i]={ room:'hall', wet:.08, tail:.22 };
export const CUES = {
  v1: [[0,'breath_out',{db:-18}],[70,'sticker_pop',{db:-10}]],
  v2: [[0,'paper_room',{db:-18}]],
  v11: [[0,'water_drop',{db:-15}]],
  v15: [[0,'tick',{db:-18}]],
  v17: [[0,'breath_out',{db:-18}]],
  v24: [[0,'glint',{db:-14}],[420,'paper_room',{db:-18}]]
};
export const KIAI = [];
