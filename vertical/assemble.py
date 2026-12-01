"""vertical assembly + exact-artifact QA — remote-only media compute.

Everything here runs inside the remote kernel:
  cut_audio    — exact sample cut of the mastered soundtrack [0, frames*1600)
                 (the locked selection IS the long-form opening, so the short's
                 audio is byte-exact reuse of the approved master, no new TTS,
                 no remixing, no level changes)
  concat_video — stream-copy concat of same-codec segment mp4s
  mux          — video + AAC audio into the publish-candidate mp4
  ffprobe_report / strict_audio / black_edge / spotcheck — exact-artifact QA

The strict audio QA reuses the legacy tools_pb strict-chain (ffmpeg loudnorm
+ ebur128 + decoded-PCM clip scan); black-edge reuses the legacy generic
scanner.  Both are input-parameterized legacy tools, not new logic.
"""
import json
import os
import subprocess
import wave

SR = 48000
SPF = 1600  # samples per frame at 30fps — exact grid


def run(cmd, timeout=600):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, timeout=timeout)


def cut_audio(soundtrack_path, frames, out_path):
    """byte-exact cut of the first `frames` video frames of audio.

    PCM16 stereo 48kHz in, PCM16 stereo 48kHz out, exact sample count —
    no resampling, no gain, no reprocessing."""
    want = frames * SPF
    with wave.open(soundtrack_path, 'rb') as w:
        if w.getframerate() != SR or w.getnchannels() != 2 or w.getsampwidth() != 2:
            raise SystemExit(f'[vasm] unexpected soundtrack format ch={w.getnchannels()} '
                             f'rate={w.getframerate()} width={w.getsampwidth()}')
        total = w.getnframes()
        if total < want:
            raise SystemExit(f'[vasm] soundtrack too short {total} < {want}')
        data = w.readframes(want)
    with wave.open(out_path, 'wb') as o:
        o.setnchannels(2)
        o.setsampwidth(2)
        o.setframerate(SR)
        o.writeframes(data)
    return dict(out=out_path, samples=want, seconds=want / SR,
                source_frames_total=total)


def concat_video(parts, out_path, workdir):
    lst = os.path.join(workdir, 'concat.ffconcat')
    with open(lst, 'w') as fp:
        fp.write('ffconcat version 1.0\n')
        for p in parts:
            fp.write(f"file '{os.path.abspath(p)}'\n")
    r = run(['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', lst,
             '-c', 'copy', '-an', out_path])
    if r.returncode or not os.path.exists(out_path):
        raise SystemExit('[vasm] concat failed: ' + r.stderr[-400:])
    return out_path


def mux(video_path, audio_path, out_path, audio_bitrate='256k'):
    """mux video + audio; AAC-LC.  -shortest not needed (both exact) but harmless."""
    r = run(['ffmpeg', '-y', '-i', video_path, '-i', audio_path,
             '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy',
             '-c:a', 'aac', '-b:a', audio_bitrate,
             '-movflags', '+faststart', out_path])
    if r.returncode or not os.path.exists(out_path):
        raise SystemExit('[vasm] mux failed: ' + r.stderr[-400:])
    return out_path


def ffprobe_report(path):
    r = run(['ffprobe', '-v', 'error', '-show_format', '-show_streams',
             '-count_frames', '-of', 'json', path])
    if r.returncode:
        raise SystemExit('[vasm] ffprobe failed: ' + r.stderr[-300:])
    return json.loads(r.stdout)


def stream_summary(rep):
    out = []
    for s in rep.get('streams', []):
        row = dict(codec_type=s.get('codec_type'), codec_name=s.get('codec_name'))
        for k in ('width', 'height', 'pix_fmt', 'r_frame_rate', 'avg_frame_rate',
                  'nb_frames', 'nb_read_frames', 'duration', 'sample_rate', 'channels',
                  'channel_layout', 'bit_rate'):
            if s.get(k) is not None:
                row[k] = s.get(k)
        out.append(row)
    return dict(streams=out, format=dict(duration=rep.get('format', {}).get('duration'),
                                         size=rep.get('format', {}).get('size'),
                                         bit_rate=rep.get('format', {}).get('bit_rate')))


def strict_audio(path, out_json, pbroot):
    """legacy strict ffmpeg loudnorm/ebur128/clip-scan chain on exact bytes."""
    script = os.path.join(pbroot, 'tools_pb/audio_strict_qa_aicirc.py')
    env = dict(os.environ)
    env['PBH_REPO'] = pbroot
    env['AICIRC_REMOTE'] = '1'
    r = run(['python3', script, '--input', path, '--out', out_json], timeout=300)
    rep = None
    if os.path.exists(out_json):
        rep = json.load(open(out_json, encoding='utf-8'))
    return dict(rc=r.returncode, log_tail=(r.stdout or '')[-500:] + (r.stderr or '')[-300:],
                report=rep)


def black_edge(path, out_json, pbroot, every=15):
    script = os.path.join(pbroot, 'tools_pb/black_edge_scan_tctq.py')
    env = dict(os.environ)
    env['AICIRC_REMOTE'] = '1'
    r = run(['python3', script, '--input', path, '--out', out_json, '--every', str(every)],
            timeout=900)
    rep = None
    if os.path.exists(out_json):
        rep = json.load(open(out_json, encoding='utf-8'))
    return dict(rc=r.returncode, log_tail=(r.stdout or '')[-400:] + (r.stderr or '')[-200:],
                report=rep)


def spotcheck(path, out_dir, frames):
    """extract exact frames as PNGs + a labeled contact sheet (remote evidence)."""
    import numpy as np
    from PIL import Image, ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    pngs = []
    for f in frames:
        out = os.path.join(out_dir, f'final_f{f:05d}.png')
        r = run(['ffmpeg', '-y', '-v', 'error', '-i', path,
                 '-vf', f'select=eq(n\\,{f})', '-vsync', '0', '-frames:v', '1', out])
        if r.returncode == 0 and os.path.exists(out):
            pngs.append(out)
    # contact sheet
    thumb_w = 270
    label_h = 18
    imgs = []
    for p in pngs:
        im = Image.open(p)
        r = thumb_w / im.width
        imgs.append((os.path.basename(p), im.resize((thumb_w, int(im.height * r)), Image.LANCZOS)))
    cols = 4
    rows = (len(imgs) + cols - 1) // cols or 1
    th = (imgs[0][1].height + label_h) if imgs else 300
    sheet = Image.new('RGB', (cols * thumb_w, rows * th), (12, 12, 14))
    dr = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(imgs):
        x0, y0 = (i % cols) * thumb_w, (i // cols) * th
        dr.text((x0 + 4, y0 + 3), name.replace('final_f', 'f').replace('.png', ''), fill=(255, 220, 120))
        sheet.paste(im, (x0, y0 + label_h))
    sheet_path = os.path.join(out_dir, 'final_contact_sheet.png')
    sheet.save(sheet_path)
    return dict(frames=len(pngs), sheet=sheet_path, pngs=[os.path.basename(p) for p in pngs])
