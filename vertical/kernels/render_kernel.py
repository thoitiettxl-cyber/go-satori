"""vertical final render + assembly + strict QA kernel (generated file).

Thin wrapper; logic in vertical.kernel_common / vertical.render /
vertical.assemble.  Config inlined at pack time.  Renders the locked
selection in parallel segments, assembles video+audio, and runs the full
exact-artifact QA suite.  Everything lands in the kernel working dir.
"""
import json
import os
import shutil
import subprocess
import sys
import time

CONFIG = json.loads(r'''__CONFIG_JSON__''')

WORK = os.environ.get('KAGGLE_WORKING_DIR') or '/kaggle/working'
if not os.path.isdir(WORK):
    WORK = '/tmp/vwork'
os.makedirs(WORK, exist_ok=True)
os.environ['VTL_WORK'] = WORK

# ---------------------------------------------------------------------------
# bootstrap: the vertical package is not importable until the pack input is
# extracted, so this minimal pre-gate lives in the kernel file itself.
import hashlib
import tarfile


def _sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fp:
        for blk in iter(lambda: fp.read(bufsize), b''):
            h.update(blk)
    return h.hexdigest()


def _find(name):
    for root in ('/kaggle/input', '/content/input', '/tmp/input'):
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            if name in files:
                return os.path.join(dirpath, name)
    return None


def bootstrap_vertical_pack(tag):
    spec = CONFIG['inputs']['vertical_pack']
    p = _find(spec['filename'])
    if not p:
        raise SystemExit('[vgate] vertical pack input missing: ' + spec['filename'])
    digest = _sha256(p)
    if digest != spec['sha256']:
        raise SystemExit(f'[vgate] vertical pack sha256 {digest} != pinned {spec["sha256"]} — refuse')
    os.makedirs('/tmp/pbroot', exist_ok=True)
    with tarfile.open(p) as tf:
        try:
            tf.extractall('/tmp/pbroot', filter='data')
        except TypeError:
            tf.extractall('/tmp/pbroot')
    sys.path.insert(0, '/tmp/pbroot')
    print(f'[vk{tag}] vertical pack extracted, sha256 PASS', flush=True)


bootstrap_vertical_pack('render')


def render_segment(seg_index, start, end, scale, out_path, tl_path, crf, preset):
    """child-process target: one contiguous segment into its own mp4."""
    code = (
        "import os,sys,time;"
        "os.environ.setdefault('OMP_NUM_THREADS','1');"
        "os.environ.setdefault('OPENBLAS_NUM_THREADS','1');"
        "os.environ.setdefault('MKL_NUM_THREADS','1');"
        "sys.path.insert(0,'/tmp/pbroot');"
        "os.environ['PBH_TL']=sys.argv[1] if len(sys.argv)>1 else os.environ.get('PBH_TL','');"
        "from vertical.render import render_range;"
        f"t0=time.time();render_range({start},{end},{scale},{out_path!r},tl_path={tl_path!r},"
        f"crf={crf},preset={preset!r},progress_every=60);"
        f"print('[vseg{seg_index}] done in %.1fs'%(time.time()-t0),flush=True)"
    )
    log = os.path.join(WORK, f'render_seg{seg_index}.log')
    with open(log, 'w') as lf:
        r = subprocess.run([sys.executable, '-c', code], stdout=lf,
                           stderr=subprocess.STDOUT, text=True, timeout=7200)
    return r.returncode, log


def main():
    t0 = time.time()
    times = {}
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    result = dict(stage='vertical-render', pilot=CONFIG.get('pilot_id'), gates={}, times=times)
    print('[vkrender] start', flush=True)
    from vertical import kernel_common as KC  # after sys.path fix below
    sys.path.insert(0, '/tmp/pbroot')

    inputs = KC.gate_inputs(CONFIG)
    result['inputs'] = {k: dict(bytes=v['bytes'], sha256=v['sha256']) for k, v in inputs.items()}
    print('[vkrender] input hashes PASS', flush=True)
    setup = KC.setup_tree(inputs)
    if '/tmp/pbroot' not in sys.path:
        sys.path.insert(0, '/tmp/pbroot')
    gates = KC.static_gates(setup, inputs, CONFIG)
    result['gates'].update({k: v for k, v in gates.items() if not k.endswith('_tail')})
    print('[vkrender] static gates PASS', flush=True)

    frames = CONFIG['frames']  # 1176
    scale = CONFIG.get('scale', 1.0)
    crf = CONFIG.get('crf', 16)
    preset = CONFIG.get('preset', 'medium')
    segs = CONFIG['segments']  # list of [start, end)
    # ---- parallel segment render
    import multiprocessing as mp
    t1 = time.time()
    procs = []
    seg_files = []
    for i, (a, b) in enumerate(segs):
        out = os.path.join(WORK, f'vseg_{a}_{b}.mp4')
        seg_files.append(out)
        p = mp.Process(target=render_segment, args=(i, a, b, scale, out,
                                                    setup['timeline_path'], crf, preset))
        p.start()
        procs.append((i, p))
    for i, p in procs:
        p.join()
    rc_fail = [i for i, p in procs if p.exitcode != 0]
    times['render_s'] = round(time.time() - t1, 1)
    if rc_fail:
        result['final_rc'] = 2
        result['fatal'] = f'render segments failed: {rc_fail}'
        with open(os.path.join(WORK, 'kernel_result.json'), 'w', encoding='utf-8') as fp:
            json.dump(result, fp, indent=1)
        raise SystemExit(result['fatal'])
    for f in seg_files:
        if not os.path.exists(f) or os.path.getsize(f) < 1000:
            raise SystemExit(f'[vkrender] segment missing/small: {f}')
    result['segments'] = [dict(file=os.path.basename(f), bytes=os.path.getsize(f),
                               sha256=KC.sha256(f)) for f in seg_files]
    print('[vkrender] render done', times['render_s'], 's', flush=True)

    # ---- assemble
    from vertical import assemble as VA
    t2 = time.time()
    video_only = os.path.join(WORK, 'video_only.mp4')
    VA.concat_video(seg_files, video_only, WORK)
    cut = os.path.join(WORK, 'short_audio_cut.wav')
    info = VA.cut_audio(inputs['soundtrack']['path'], frames, cut)
    result['audio_cut'] = info
    artifact = os.path.join(WORK, CONFIG.get('artifact_name', 'aicirc-s01-coldloop.mp4'))
    VA.mux(video_only, cut, artifact, audio_bitrate=CONFIG.get('audio_bitrate', '256k'))
    times['assemble_s'] = round(time.time() - t2, 1)
    result['artifact'] = dict(path=os.path.basename(artifact), bytes=os.path.getsize(artifact),
                              sha256=KC.sha256(artifact))
    print('[vkrender] assembled', result['artifact']['sha256'][:16], flush=True)

    # ---- exact-artifact QA
    t3 = time.time()
    rep = VA.ffprobe_report(artifact)
    with open(os.path.join(WORK, 'ffprobe_artifact.json'), 'w') as fp:
        json.dump(rep, fp, indent=1)
    summary = VA.stream_summary(rep)
    result['ffprobe_summary'] = summary
    aq = VA.strict_audio(artifact, os.path.join(WORK, 'qa_audio_strict_artifact.json'), '/tmp/pbroot')
    result['audio_qa'] = dict(rc=aq['rc'], gates=(aq['report'] or {}).get('gates'),
                              true_peak_dbtp=(aq['report'] or {}).get('true_peak_dbtp'),
                              pcm=(aq['report'] or {}).get('decoded_pcm_metrics', {}))
    print('[vkrender] audio qa', json.dumps(result['audio_qa']['gates']), flush=True)
    be = VA.black_edge(artifact, os.path.join(WORK, 'qa_black_edge_scan.json'), '/tmp/pbroot', every=15)
    result['black_edge'] = dict(rc=be['rc'], hit_count=(be['report'] or {}).get('hit_count'))
    print('[vkrender] black edge hits', result['black_edge']['hit_count'], flush=True)
    spot_frames = CONFIG.get('spotcheck_frames', [0, 30, 61, 100, 200, 300, 400, 500, 588,
                                                  700, 850, 950, 1050, 1150, 1175])
    spot_dir = os.path.join(WORK, 'final_spotcheck')
    sp = VA.spotcheck(artifact, spot_dir, spot_frames)
    result['spotcheck'] = dict(frames=sp['frames'])
    times['qa_s'] = round(time.time() - t3, 1)

    scan_src = gates.get('layout_scan_path')
    scan_dst = os.path.join(WORK, 'qa_vertical_layout_scan.json')
    if scan_src and os.path.exists(scan_src) and os.path.abspath(scan_src) != os.path.abspath(scan_dst):
        shutil.copy(scan_src, scan_dst)

    # ---- gates
    fails = []
    vs = [s for s in summary['streams'] if s['codec_type'] == 'video']
    asx = [s for s in summary['streams'] if s['codec_type'] == 'audio']
    v0 = vs[0] if vs else {}
    if not vs:
        fails.append('no video stream')
    if v0.get('width') != 1080 or v0.get('height') != 1920:
        fails.append(f"resolution {v0.get('width')}x{v0.get('height')} != 1080x1920")
    if str(v0.get('r_frame_rate')) not in ('30/1', '30'):
        fails.append(f"fps {v0.get('r_frame_rate')} != 30")
    nf = v0.get('nb_frames') or v0.get('nb_read_frames')
    if str(nf) != str(frames):
        fails.append(f'frame count {nf} != {frames}')
    if not asx:
        fails.append('no audio stream')
    vd = float(v0.get('duration') or summary['format']['duration'])
    if abs(vd - frames / 30.0) > 0.06:
        fails.append(f'video duration {vd} != {frames / 30.0}')
    gates_a = result['audio_qa'].get('gates') or {}
    if result['audio_qa']['rc'] or (gates_a and not all(gates_a.values())):
        fails.append('strict audio qa: ' + json.dumps(gates_a))
    if (result['black_edge'].get('hit_count') or 0) > 0:
        fails.append('black-edge scan hits')
    result['fails'] = fails
    result['final_rc'] = 0 if not fails else 2
    result['verdict'] = 'PASS' if not fails else 'FAIL'
    times['total_s'] = round(time.time() - t0, 1)
    with open(os.path.join(WORK, 'kernel_result.json'), 'w', encoding='utf-8') as fp:
        json.dump(result, fp, indent=1, ensure_ascii=False)
    print('[vkrender] DONE', result['verdict'], 'fails', fails, 'elapsed', times['total_s'], flush=True)
    raise SystemExit(result['final_rc'])


if __name__ == '__main__':
    main()
