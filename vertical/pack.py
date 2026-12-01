"""pack — local packaging for remote execution (no media, file/JSON ops only).

Builds:
  1. vertical_pack.tar.gz — the owned vertical layer, deterministic (sorted
     entries, fixed mtime), so its sha256 is stable across rebuilds;
  2. probe/render kernel push dirs — kernel-metadata.json + the kernel .py
     with the exact config inlined (input pins, selection, hashes);
  3. the small input dataset dir carrying vertical_pack.tar.gz.

usage (from repo root):
  python3 vertical/pack.py --out /root/tmp/video-production/<scratch>/pack \
      --timeline /root/.orca/bots/antigravity/deliverables/ai-circular/full-render-v1/timeline_aicirc.json

The pinned input sha256s come from SHORTS-SPEC.json (the editorial lock) —
they are restated here, not copied from possibly-drifted files.
"""
import argparse
import hashlib
import io
import json
import os
import tarfile

from vertical import layout, selection

# locked input pins — restated from SHORTS-SPEC.json sha256 f7ef0b09...
PINS = {
    'codepack': dict(filename='pb-codepack-aicirc.bin',
                     sha256='35fffd4eced6dfffd80b4f1d68cb774f2cc5095e96a3ace72bca67dcc68e19df'),
    'voicepack': dict(filename='aicirc_voicepack.bin',
                      sha256='7272670ab608ef7e99f9ae44b4f0d14b308aa7ffab4f2f25b24626120de71a5e'),
    'timeline': dict(filename='timeline_aicirc.json',
                     sha256='41bd53c89e4bfbad68ad2edff7f60a55255a2217acc7e1cb8e791a0744194e66'),
    'soundtrack': dict(filename='soundtrack_aicirc.wav',
                       sha256='e84b4bd3f50d0e8c1a954576305831a61b6c969c7c78bfcc097ea5244054d540'),
}

SEGMENTS = [[0, 392], [392, 784], [784, 1176]]
SPOTCHECK = [0, 30, 61, 100, 200, 300, 400, 500, 588, 700, 850, 950, 1050, 1150, 1175]


def build_pack(repo_root, out_path):
    """deterministic tar.gz of vertical/ (excluding __pycache__)."""
    vdir = os.path.join(repo_root, 'vertical')
    files = []
    for dirpath, dirnames, filenames in os.walk(vdir):
        dirnames[:] = sorted(d for d in dirnames if d != '__pycache__')
        for fn in sorted(filenames):
            if fn.endswith(('.pyc', '.pyo')):
                continue
            full = os.path.join(dirpath, fn)
            arc = os.path.relpath(full, repo_root)
            files.append((full, arc))
    files.sort(key=lambda x: x[1])
    with open(out_path, 'wb') as raw:
        import gzip
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tf:
                for full, arc in files:
                    data = open(full, 'rb').read()
                    ti = tarfile.TarInfo(arc)
                    ti.size = len(data)
                    ti.mtime = 0
                    ti.mode = 0o644
                    tf.addfile(ti, io.BytesIO(data))
    h = hashlib.sha256(open(out_path, 'rb').read()).hexdigest()
    return h, len(files)


def make_config(pack_sha, timeline_path):
    tl = json.load(open(timeline_path, encoding='utf-8'))
    vth = selection.vertical_timeline_hash(tl, PINS['timeline']['sha256'])
    cfg = dict(
        pilot_id=layout.SELECTION['pilot_id'],
        frames=layout.SELECTION['end_frame_exclusive'] - layout.SELECTION['start_frame'],
        start_frame=layout.SELECTION['start_frame'],
        end_frame_exclusive=layout.SELECTION['end_frame_exclusive'],
        fps=layout.SELECTION['fps'],
        vertical_timeline_hash=vth,
        layout_sha256=layout.full_layout_sha256(),
        inputs=dict(PINS),
        segments=SEGMENTS,
        scale=layout.RENDER['scale'], crf=layout.RENDER['crf'], preset=layout.RENDER['preset'],
        audio_bitrate='256k',
        artifact_name='aicirc-s01-coldloop.mp4',
        spotcheck_frames=SPOTCHECK,
        probe_scale=0.5,
    )
    # the dataset member is named .bin because Kaggle auto-expands .tar.gz
    # members on upload (the legacy voicepack uses the same trick)
    cfg['inputs']['vertical_pack'] = dict(filename='vertical_pack.bin', sha256=pack_sha)
    return cfg


def kernel_dir(outdir, name, template_path, cfg, datasets):
    os.makedirs(outdir, exist_ok=True)
    src = open(template_path, encoding='utf-8').read()
    cfg_json = json.dumps(cfg, indent=1, ensure_ascii=False)
    if '__CONFIG_JSON__' not in src:
        raise SystemExit('template missing config placeholder')
    final = src.replace('__CONFIG_JSON__', cfg_json.replace("'''", "\\'\\'\\'"))
    code_file = os.path.basename(template_path).replace('_kernel.py', '') + '_run.py'
    with open(os.path.join(outdir, code_file), 'w', encoding='utf-8') as fp:
        fp.write(final)
    meta = dict(id=f'hhmama/{name}', title=name, code_file=code_file,
                language='python', kernel_type='script', is_private='true',
                enable_gpu='false', enable_tpu='false', enable_internet='false',
                machine_shape='', dataset_sources=datasets,
                competition_sources=[], kernel_sources=[], model_sources=[])
    with open(os.path.join(outdir, 'kernel-metadata.json'), 'w') as fp:
        json.dump(meta, fp, indent=1)
    return outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--timeline', required=True)
    ap.add_argument('--repo', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument('--kernel-prefix', default='aicirc-shorts-v1')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pack_path = os.path.join(args.out, 'vertical_pack.tar.gz')
    pack_sha, nfiles = build_pack(args.repo, pack_path)
    cfg = make_config(pack_sha, args.timeline)
    with open(os.path.join(args.out, 'kernel_config.json'), 'w') as fp:
        json.dump(cfg, fp, indent=1, ensure_ascii=False)
    datasets = ['hhmama/aicirc-render-input', 'hhmama/aicirc-shorts-v1-input']
    here = os.path.dirname(os.path.abspath(__file__))
    kernel_dir(os.path.join(args.out, 'probe-kernel'), f'{args.kernel_prefix}-probe',
               os.path.join(here, 'kernels', 'probe_kernel.py'), cfg, datasets)
    kernel_dir(os.path.join(args.out, 'render-kernel'), f'{args.kernel_prefix}-render',
               os.path.join(here, 'kernels', 'render_kernel.py'), cfg, datasets)
    # dataset dir for the small input dataset
    ds = os.path.join(args.out, 'dataset')
    os.makedirs(ds, exist_ok=True)
    import shutil
    shutil.copy(pack_path, os.path.join(ds, 'vertical_pack.bin'))
    manifest = dict(vertical_pack_sha256=pack_sha, vertical_files=nfiles,
                    vertical_timeline_hash=cfg['vertical_timeline_hash'],
                    layout_sha256=cfg['layout_sha256'])
    with open(os.path.join(ds, 'pack_manifest.json'), 'w') as fp:
        json.dump(manifest, fp, indent=1)
    print('[pack] vertical_pack sha256', pack_sha, f'({nfiles} files)')
    print('[pack] vertical_timeline_hash', cfg['vertical_timeline_hash'])
    print('[pack] layout_sha256', cfg['layout_sha256'])
    print('[pack] outputs in', args.out)


if __name__ == '__main__':
    main()
