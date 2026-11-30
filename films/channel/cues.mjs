// XAY KENH YOUTUBE cue sheet. 7,680 frames / 320 s; quiet educational bed because Vietnamese narration carries the film.
export const KEY = 43;
export const MUSIC = {
  intensity: [
    [0,.16],[480,.18],[960,.17],[1920,.2],[2400,.19],[2880,.18],[3360,.17],[3840,.18],[4320,.2],[4800,.18],[5280,.17],[5760,.15],[6240,.1],[6720,.2],[7200,.14]
  ]
};
export const SCENES = {};
for (let i=1;i<=16;i++) SCENES['y'+i]={ room:'hall', wet:.08, tail:.22 };
export const CUES = {
  y1: [[5,'breath_out',{db:-18}],[65,'sticker_pop',{db:-11}],[320,'tick',{db:-19}]],
  y2: [[5,'paper_room',{db:-18}],[185,'sticker_pop',{db:-13}]],
  y3: [[5,'brush_stroke',{db:-16}],[250,'sticker_pop',{db:-12}]],
  y4: [[5,'paper_room',{db:-18}],[190,'sticker_pop',{db:-12}],[355,'glint',{db:-17}]],
  y5: [[5,'tick',{db:-16}],[120,'tick',{db:-18}],[240,'tick',{db:-18}],[360,'tick',{db:-18}]],
  y6: [[5,'paper_room',{db:-18}],[230,'water_drop',{db:-16}]],
  y7: [[5,'tick',{db:-18}],[190,'paper_room',{db:-18}]],
  y8: [[5,'tick',{db:-17}],[160,'tick',{db:-19}],[320,'tick',{db:-19}]],
  y9: [[5,'paper_room',{db:-18}],[275,'glint',{db:-18}]],
  y10: [[5,'paper_room',{db:-18}],[305,'glint',{db:-13}]],
  y11: [[5,'sticker_pop',{db:-14}],[190,'sticker_pop',{db:-15}],[335,'sticker_pop',{db:-15}]],
  y12: [[5,'brush_stroke',{db:-17}],[300,'paper_room',{db:-18}]],
  y13: [[5,'tick',{db:-18}],[250,'glint',{db:-16}]],
  y14: [[5,'breath_out',{db:-15}],[240,'breath_out',{db:-17}]],
  y15: [[5,'paper_room',{db:-18}],[180,'sticker_pop',{db:-15}],[360,'sticker_pop',{db:-15}]],
  y16: [[5,'glint',{db:-14}],[285,'sticker_pop',{db:-13}],[435,'paper_room',{db:-18}]]
};
export const KIAI = [];
