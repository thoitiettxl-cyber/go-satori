"""uv run python .agents/skills/go-render-and-qa/scripts/assemble.py [--out dist/film.mp4] [--crf 16] [--wav out/soundtrack.wav] [--tail 1.0]
Joins out/<id>.mkv of every shot in film.SHOTS (+ the soundtrack) into one mp4 whose length follows film.N.
Why not tools/film.py --assemble: it is cut for the original only (-t 118.667, fade at 117.6 s, tpad 48, subtitles from
audio/score.json that crash without lyric lines: tools/film.py:36-39, tools/srt.py:10).  Same encoder settings otherwise."""
import sys, os, argparse, subprocess
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import film as FM
BIN = lambda n: next((p for p in ('.mm/env/bin/' + n, '.mm/env/bin/' + n + '.exe') if os.path.exists(p)), n)      # same rule as tools/film.py: the conda env if present, else PATH
FF, FP = BIN('ffmpeg'), BIN('ffprobe')

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='dist/film.mp4'); ap.add_argument('--crf', default='16'); ap.add_argument('--wav', default='out/soundtrack.wav'); ap.add_argument('--tail', type=float, default=1.0)
a = ap.parse_args(); bad = []
for s, _, n in FM.SHOTS:
    p = f'out/{s}.mkv'
    k = subprocess.run([FP, '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', p], capture_output=True, text=True).stdout.strip().strip(',') if os.path.exists(p) else 'missing'
    if k != str(n): bad.append((s, k, n))
if bad: print('incomplete shots (id, frames found, frames wanted):', bad); sys.exit(1)
os.makedirs('out', exist_ok=True); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open('out/list.txt', 'w').write(''.join(f"file '{os.path.abspath('out/' + s + '.mkv')}'\n" for s, _, _ in FM.SHOTS))
dur = FM.N / 24. + a.tail; tail_f = int(round(a.tail * 24)); fade_st = max(0., dur - .6)
cmd = [FF, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-r', '24', '-i', 'out/list.txt']
has_wav = os.path.exists(a.wav)
if has_wav: cmd += ['-i', a.wav]
cmd += ['-map', '0:v'] + (['-map', '1:a'] if has_wav else []) + [
    '-vf', f'tpad=stop_mode=clone:stop={tail_f},fade=t=out:st={fade_st:.3f}:d=0.6,scale=in_range=tv:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,setsar=1',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', a.crf, '-profile:v', 'high', '-level', '4.2', '-g', '48', '-x264-params', 'aq-mode=3:deblock=-1,-1:psy-rd=1.0,0.15',
    '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709'] + (['-c:a', 'aac', '-b:a', '320k'] if has_wav else []) + ['-t', f'{dur:.3f}', '-movflags', '+faststart', a.out]
rc = subprocess.run(cmd).returncode
print('rc', rc, a.out, '%.1f MB' % (os.path.getsize(a.out) / 1e6) if rc == 0 else '', '| %.2f s' % dur, '| sound' if has_wav else '| NO SOUND (out/soundtrack.wav missing)')
sys.exit(rc)
