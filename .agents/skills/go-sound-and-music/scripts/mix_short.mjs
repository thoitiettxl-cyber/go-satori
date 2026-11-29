// mix_short.mjs: soundtrack for ANY short film made with this repo (new shot ids, any length): picture events + a cue sheet -> effects,
// kiai shouts from the voice engine, a small in-key score on the 144 BPM grid of the picture (10 frames a beat), mixed and limited.
//   node --expose-gc .agents/skills/go-sound-and-music/scripts/mix_short.mjs [--cues films/<name>/cues.mjs] [--out out/soundtrack.wav] [--nomusic] [--lufs -16]
//   in : out/events.json (python tools/events.py), the cue module (optional)    out: the wav, out/mix_short_report.json (QA reads it)
// It reuses the film's own machinery and nothing of its timeline:  audio/sfx_lib.mjs render() + SFX (274 effects), audio/event_map.mjs join()
// (snap / MAP / WORDS), audio/rooms.mjs getRoom(), audio/voice_wordless.mjs whoop(), audio/inst_*.mjs instruments, inst_core limiter/lufs.
// The original audio/mix.mjs is NOT usable for another film: FRAMES = 2848, shot ids and absolute frames are written into it (mix.mjs:15-29).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..', '..'), A = (...a) => pathToFileURL(path.join(ROOT, 'audio', ...a)).href;
const { SFX, render } = await import(A('sfx_lib.mjs'));
const { join } = await import(A('event_map.mjs'));
const { getRoom } = await import(A('rooms.mjs'));
const { St, SR, db, convolvePair } = await import(A('sfx_dsp.mjs'));
const C = await import(A('inst_core.mjs')), D = await import(A('inst_drums.mjs')), G = await import(A('inst_go.mjs')), B = await import(A('inst_bow.mjs'));
const { whoop } = await import(A('voice_wordless.mjs')); const { BODY } = await import(A('voice_style.mjs'));
const argv = process.argv.slice(2), opt = (k, d) => { const i = argv.indexOf('--' + k); return i < 0 ? d : argv[i + 1]; }, has = k => argv.includes('--' + k);
const P = (...a) => path.join(ROOT, ...a), say = (...a) => console.log(...a);
// ------------------------------------------------------------------ inputs
const EV = JSON.parse(fs.readFileSync(P('out/events.json'), 'utf8'));
const SHOTS = Object.entries(EV.shots).map(([id, s]) => [id, s.start, s.n]).sort((a, b) => a[1] - b[1]);
const FRAMES = EV.frames, TAILF = 24, SECONDS = (FRAMES + TAILF) / 24, NS = Math.round(SECONDS * SR), F = f => f / 24;
const cuesPath = opt('cues'); const CM = cuesPath ? await import(pathToFileURL(path.resolve(cuesPath)).href) : {};
const CUES = CM.CUES ?? {}, SCENES = CM.SCENES ?? {}, KIAI = CM.KIAI ?? [], ROOT_MIDI = CM.KEY ?? 38;                 // 38 = D2: the film's home key (harmony.mjs FB)
const CHORD = [0, 4, 7].map(k => C.mtof(ROOT_MIDI + 24 + k));                                                       // tonal effects tune to it (sfx_core.mjs:9 CH)
const MUSIC = CM.MUSIC ?? {}, PRE = 1.2;                                                                            // seconds of pre-roll so effects with a long build fit (mix.mjs:40)
const report = { frames: FRAMES, seconds: SECONDS, shots: SHOTS.length, placed: [], unplaced: [], dropped: [], kiai: [], music: !has('nomusic') };
// ------------------------------------------------------------------ effects (one bus + a room send per shot)
const sfx = new St(SECONDS + PRE, Float32Array), heroAt = [];
for (const [shot, a, n] of SHOTS) {
  const ev = EV.events.filter(e => e.shot === shot && e.source === 'shot').map(e => ({ lf: e.lf, kind: e.kind, opts: e.opts ?? {} }));
  const j = join(shot, CUES[shot] ?? [], ev, SFX); report.unplaced.push(...j.unplaced.map(q => shot + ' ' + q)); report.dropped.push(...j.dropped.map(q => shot + ' ' + q));
  const sc = SCENES[shot] ?? { room: 'coast', wet: .22, tail: .5 }, send = new St(F(n) + PRE + 6, Float32Array);
  for (const c of j.out) {
    const o = c.o ?? {}, meta = SFX[c.kind]; if (!meta) { report.unplaced.push(`${shot} ${c.lf} ${c.kind} (no such effect)`); continue; }
    const s = render(c.kind, { chord: CHORD, ...o }), lead = o.end ? s.n / SR : s.sync, t = F(a + c.lf) - lead + PRE, g = db(3 + meta.lv + (o.db ?? 0));
    sfx.addSt(s, { at: Math.max(0, t), g }); send.addSt(s, { at: Math.max(0, t - F(a)), g: g * (o.wet ?? sc.wet) });
    if (o.hero || o.duck) heroAt.push([F(a + c.lf), o.duck ?? 4]);
    report.placed.push({ shot, lf: c.lf, f: a + c.lf, effect: c.kind, from: c.ev ? 'event' : 'cue', db: +(3 + meta.lv + (o.db ?? 0)).toFixed(1) });
  }
  const R = getRoom(sc.room), w = convolvePair(send.l, send.r, R.l, R.r); sfx.addSt({ l: w.l, r: w.r }, { at: F(a) });
  globalThis.gc?.();
}
// ------------------------------------------------------------------ kiai / shouts: the voice engine, not an effect (survey: there is no kiai SFX)
const vox = new St(SECONDS + PRE, Float32Array);
const SHOUT = { kiai: [[0, 58], [.18, 64], [.7, 62], [1, 55]], grunt: [[0, 50], [.4, 48], [1, 44]], roar: [[0, 45], [.3, 50], [.8, 52], [1, 47]] };
for (const [shot, lf, who = 'man', kind = 'kiai', lvl = -16, pan = 0] of KIAI) {
  const s0 = EV.shots[shot]; if (!s0) { report.unplaced.push(`kiai ${shot} ${lf}: no such shot`); continue; }
  const body = who === 'boy' ? BODY.boy : who === 'deep' ? { ...BODY.man, Lt: 19.4, ventRatio: .5 } : BODY.man;
  const d = kind === 'roar' ? .9 : kind === 'grunt' ? .22 : .42, r = whoop(body, SHOUT[kind] ?? SHOUT.kiai, { seed: 7 + lf, d, e: u => .55 + .4 * Math.sin(Math.PI * Math.min(1, u * 1.3)), vowels: [[0, 'a'], [.7, 'a'], [1, 'o']], rasp: kind === 'roar' ? .7 : .25, vent: kind === 'roar' ? .6 : 0 });
  let rms = 0; for (const v of r.y) rms += v * v; rms = Math.sqrt(rms / r.y.length) + 1e-9;
  vox.add(r.y, { at: F(s0.start + lf) - r.pre + PRE, g: db(lvl) / rms, pan }); report.kiai.push({ shot, lf, kind, who });
}
// ------------------------------------------------------------------ score: in key, on the picture's beat grid (10 frames = 1 beat at 144 BPM)
const mus = C.st(NS + Math.round(PRE * SR));
if (!has('nomusic')) {
  const beat = 10, big = report.placed.filter(p => /hit|kick|the_blow|blast|impact/.test(p.effect) && p.db >= 1.5).map(p => p.f);
  const inten = MUSIC.intensity ?? [[0, .45], [FRAMES, .7]], at = f => { let v = inten[0][1]; for (let i = 0; i < inten.length - 1; i++) { const [a, va] = inten[i], [b, vb] = inten[i + 1]; if (f >= a && f <= b) v = va + (vb - va) * (f - a) / Math.max(1, b - a); } return f > inten.at(-1)[0] ? inten.at(-1)[1] : v; };
  const T0 = PRE, put = (x, t, g, p = 0) => { const i = Math.round((t + T0) * SR); if (x.L) C.addS(mus, x, g, i); else C.pan(mus, x, p, g, i); };
  let k = 0;
  for (let f = 0; f < FRAMES; f += beat, k++) {
    const v = at(f); if (v <= 0) continue;
    put(D.taiko(D.layer(Math.min(1, .35 + .6 * v)), k % 6, 'oo'), F(f), .55 * v, -.1);                                    // the pulse
    if (v > .55 && k % 2) put(D.taiko(D.layer(.5 * v), k % 6, 'naga'), F(f + 5), .35 * v, .25);                           // off-beats when it runs hot
    if (k % 4 === 0) put(D.cym('hatc', D.layer(.4), k % 8), F(f), .18 * v);
  }
  for (const f of big) { put(D.kick(D.layer(.95), f % 8, 'rock'), F(f), .9); put(D.cym('crashA', D.layer(.9), f % 4), F(f), .55); put(D.taiko(D.layer(1), f % 6, 'oo'), F(f), .9); }
  const brass = G.brass(big.map(f => ({ t: F(f) + T0, dur: .35, n: ROOT_MIDI + 12, v: .85, stac: 1 })).concat(big.map(f => ({ t: F(f) + T0, dur: .35, n: ROOT_MIDI + 19, v: .8, stac: 1 }))), 'trombone', { n: mus.L.length, seed: 'ms', players: 3 });
  C.addS(mus, brass, .55);
  const drone = B.section([{ t: T0, dur: SECONDS - .5, n: ROOT_MIDI + 12, v: .38 }, { t: T0, dur: SECONDS - .5, n: ROOT_MIDI + 19, v: .3 }], { seed: 'dr', n: mus.L.length, players: 6, body: 'cello', width: .4 });
  C.addS(mus, drone, .5);
  // the band gives way: a short dip before each big blow (band.mjs hitEdge) and under hero cues
  for (const [t, d] of [...heroAt, ...big.map(f => [F(f), 4])]) { const a0 = Math.round((t + T0 - .09) * SR), a1 = Math.round((t + T0 + .35) * SR), g = db(-d); for (const x of [mus.L, mus.R]) for (let i = Math.max(0, a0); i < Math.min(x.length, a1); i++) { const u = Math.min(1, (i - a0) / 900, (a1 - i) / 4000); x[i] *= 1 - (1 - g) * u; } }
}
// ------------------------------------------------------------------ mix, loudness, limiter
const out = C.st(NS), off = Math.round(PRE * SR);
for (let i = 0; i < NS; i++) { const j = i + off; out.L[i] = sfx.l[j] + vox.l[j] + .8 * mus.L[j]; out.R[i] = sfx.r[j] + vox.r[j] + .8 * mus.R[j]; }
const fadeN = Math.round(.6 * SR); for (let i = 0; i < fadeN; i++) { const g = 1 - i / fadeN; out.L[NS - fadeN + i] *= g; out.R[NS - fadeN + i] *= g; }
const target = +opt('lufs', -16), now = C.lufs(out); if (Number.isFinite(now)) C.gainS(out, db(Math.min(12, target - now)));
C.limiter(out, { ceil: -1.2 }); report.lufs = +C.lufs(out).toFixed(2); let pk = 0; for (const x of [out.L, out.R]) for (const v of x) pk = Math.max(pk, Math.abs(v)); report.peak_db = +(20 * Math.log10(pk + 1e-12)).toFixed(2);
const dst = path.resolve(opt('out', P('out/soundtrack.wav'))); fs.mkdirSync(path.dirname(dst), { recursive: true }); C.writeWav24(dst, out);
fs.writeFileSync(P('out/mix_short_report.json'), JSON.stringify(report, null, 1));
say(dst, SECONDS.toFixed(2) + ' s', 'LUFS', report.lufs, 'peak', report.peak_db, 'dB |', report.placed.length, 'cues placed,', report.unplaced.length, 'events without a sound,', report.kiai.length, 'shouts');
