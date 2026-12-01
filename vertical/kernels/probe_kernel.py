"""vertical probe kernel — Kaggle/Colab remote entrypoint (generated file).

Thin wrapper: all logic lives in vertical.kernel_common / vertical.probe /
vertical.assemble inside the extracted vertical pack.  The kernel config is
inlined at pack time by vertical/pack.py — the pushed file IS the exact config.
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
# Everything after the extraction delegates to vertical.kernel_common.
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


bootstrap_vertical_pack('probe')


def main():
    t0 = time.time()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    result = dict(stage='vertical-probe', pilot=CONFIG.get('pilot_id'), gates={}, times={})
    print('[vkprobe] start', flush=True)
    sys.path.insert(0, '/tmp/pbroot')  # after extraction; harmless if repeated
    from vertical import kernel_common as KC

    inputs = KC.gate_inputs(CONFIG)
    result['inputs'] = {k: dict(bytes=v['bytes'], sha256=v['sha256']) for k, v in inputs.items()}
    print('[vkprobe] input hashes PASS', flush=True)
    setup = KC.setup_tree(inputs)
    if '/tmp/pbroot' not in sys.path:
        sys.path.insert(0, '/tmp/pbroot')
    gates = KC.static_gates(setup, inputs, CONFIG)
    result['gates'].update({k: v for k, v in gates.items() if not k.endswith('_tail')})
    print('[vkprobe] static gates PASS', json.dumps({k: v for k, v in gates.items()
                                                     if isinstance(v, (int, bool, str))}, sort_keys=True), flush=True)

    # audio path proof first (cheap): exact cut + strict QA on the cut wav
    from vertical import assemble as VA
    cut = os.path.join(WORK, 'short_audio_cut.wav')
    info = VA.cut_audio(inputs['soundtrack']['path'], CONFIG['frames'], cut)
    result['audio_cut'] = info
    print('[vkprobe] audio cut', info['samples'], 'samples', flush=True)
    aq = VA.strict_audio(cut, os.path.join(WORK, 'qa_audio_strict_cut.json'), '/tmp/pbroot')
    result['audio_cut_qa'] = dict(rc=aq['rc'],
                                  gates=(aq['report'] or {}).get('gates'),
                                  true_peak=(aq['report'] or {}).get('true_peak_dbtp'))
    print('[vkprobe] audio cut strict qa rc', aq['rc'], result['audio_cut_qa']['gates'], flush=True)

    # probe frames + contact sheet
    os.environ['VTL_PROBE_OUT'] = os.path.join('/tmp/pbroot/out/vprobe')
    os.environ['VTL_SCALE'] = str(CONFIG.get('probe_scale', 0.5))
    t1 = time.time()
    sys.path.insert(0, '/tmp/pbroot')
    from vertical.probe import run_probe
    summary = run_probe(setup['timeline_path'])
    result['times']['probe_render_s'] = round(time.time() - t1, 1)
    result['probe_summary'] = dict(frames=summary['frames'],
                                   render_seconds=summary['render_seconds'],
                                   unexpected_blanks=summary['unexpected_blanks'],
                                   black_edge_count=len(summary['black_edges']))
    print('[vkprobe] probe render done', json.dumps(result['probe_summary']), flush=True)

    outdir = '/tmp/pbroot/out/vprobe'
    for name in ('contact_sheet.png', 'probe_summary.json'):
        src = os.path.join(outdir, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(WORK, 'vprobe_' + name))
    import tarfile
    with tarfile.open(os.path.join(WORK, 'vprobe_frames.tar.gz'), 'w:gz') as tf:
        for png in sorted(os.listdir(outdir)):
            if png.endswith('.png') and png != 'contact_sheet.png':
                tf.add(os.path.join(outdir, png), arcname='probe_frames/' + png)
    scan_src = gates.get('layout_scan_path')
    scan_dst = os.path.join(WORK, 'qa_vertical_layout_scan.json')
    if scan_src and os.path.exists(scan_src) and os.path.abspath(scan_src) != os.path.abspath(scan_dst):
        shutil.copy(scan_src, scan_dst)

    fails = []
    if summary['unexpected_blanks']:
        fails.append('unexpected blank frames in probe')
    if result['audio_cut_qa']['rc']:
        fails.append('audio cut strict qa rc nonzero')
    g = (result['audio_cut_qa'].get('gates') or {})
    if g and not all(g.values()):
        fails.append('audio cut strict qa gate fail: ' + json.dumps(g))
    result['final_rc'] = 0 if not fails else 2
    result['fails'] = fails
    result['times']['total_s'] = round(time.time() - t0, 1)
    with open(os.path.join(WORK, 'kernel_result.json'), 'w', encoding='utf-8') as fp:
        json.dump(result, fp, indent=1, ensure_ascii=False)
    print('[vkprobe] DONE rc', result['final_rc'], 'elapsed', result['times']['total_s'], flush=True)
    raise SystemExit(result['final_rc'])


if __name__ == '__main__':
    main()
