"""shared remote-kernel core: input discovery, fail-closed hash gates, setup.

Runs INSIDE Colab/Kaggle only — this module orchestrates media compute and
must never execute on the local Debian/Android host.  Both vertical kernels
(probe, render) are thin pushable scripts whose logic lives here and in
vertical.probe / vertical.assemble.

Inputs discovered under /kaggle/input (or --input-dir for Colab):
  pb-codepack-housing.bin     frozen engine+episode tar.gz (hash-locked input)
  housing_voicepack.bin      voice wavs tar.gz (renamed so Kaggle doesn't expand)
  timeline_housing.json      measured locked Short timeline
  soundtrack_housing.wav     mastered Short soundtrack (cut exactly to timeline frames)
  vertical_pack.tar.gz       THIS package, the owned vertical layer
Expected sha256 for every input is pinned in the kernel config json that
travels next to the kernel script — mismatch refuses before any media work.
"""
import hashlib
import json
import os
import shutil
import tarfile

PBROOT = '/tmp/pbroot'


def sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fp:
        for blk in iter(lambda: fp.read(bufsize), b''):
            h.update(blk)
    return h.hexdigest()


def find_input(name, roots=('/kaggle/input', '/content/input', '/tmp/input')):
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            if name in files:
                return os.path.join(dirpath, name)
    return None


def extract_tar(path, dest):
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(path) as tf:
        try:
            tf.extractall(dest, filter='data')
        except TypeError:
            tf.extractall(dest)
    return dest


def gate_inputs(config):
    """verify every required input's bytes against the pinned sha256.

    config['inputs'] maps logical name -> dict(filename=, sha256=).
    Returns dict of name -> dict(path, bytes, sha256).  Raises SystemExit on
    any missing/mismatched input — before anything is extracted or run."""
    found = {}
    problems = []
    for name, spec in config['inputs'].items():
        p = find_input(spec['filename'])
        if not p:
            problems.append(f'{name}: {spec["filename"]} not found')
            continue
        digest = sha256(p)
        ok = digest == spec['sha256']
        found[name] = dict(path=p, bytes=os.path.getsize(p), sha256=digest,
                           expected=spec['sha256'], match=ok)
        if not ok:
            problems.append(f'{name}: sha256 {digest} != pinned {spec["sha256"]}')
    if problems:
        raise SystemExit('[vgate] INPUT GATE FAILURE: ' + '; '.join(problems))
    return found


def setup_tree(inputs):
    """extract codepack + vertical pack + voicepack into PBROOT; copy timeline.

    Layout after setup:
      /tmp/pbroot/pb, aicirc, tctq, db, dbym, tools_pb ...   (frozen legacy)
      /tmp/pbroot/vertical/                                   (owned vertical)
      /tmp/pbroot/housing/build/voice_housing/                 (voice wavs+manifest)
      /tmp/pbroot/housing/build/timeline_housing.json            (locked timeline)
    """
    extract_tar(inputs['codepack']['path'], PBROOT)
    names = sorted(os.listdir(PBROOT))
    if not {'housing', 'aicirc', 'tctq', 'pb', 'db', 'dbym', 'tools_pb', 'aipower'} <= set(names):
        raise SystemExit('[vgate] bad codepack contents: ' + repr(names))
    # vertical pack overlays the SAME root so `import vertical` works with pb
    with tarfile.open(inputs['vertical_pack']['path']) as tf:
        try:
            tf.extractall(PBROOT, filter='data')
        except TypeError:
            tf.extractall(PBROOT)
    if not os.path.isdir(os.path.join(PBROOT, 'vertical')):
        raise SystemExit('[vgate] vertical pack did not extract a vertical/ tree')
    # voicepack
    vtmp = '/tmp/housing-voicepack'
    extract_tar(inputs['voicepack']['path'], vtmp)
    vsrc = os.path.join(vtmp, 'voicepack')
    vdest = os.path.join(PBROOT, 'housing/build/voice_housing')
    os.makedirs(vdest, exist_ok=True)
    shutil.copy(os.path.join(vsrc, 'manifest.json'), os.path.join(vdest, 'manifest.json'))
    n = 0
    for w in sorted(os.listdir(os.path.join(vsrc, 'wavs'))):
        if w.endswith('.wav'):
            shutil.copy(os.path.join(vsrc, 'wavs', w), os.path.join(vdest, w))
            n += 1
    # timeline copy
    tldest = os.path.join(PBROOT, 'housing/build/timeline_housing.json')
    shutil.copy(inputs['timeline']['path'], tldest)
    os.environ['PBH_VOICE'] = vdest
    os.environ['HOUSING_VOICE'] = vdest
    return dict(pbroot=PBROOT, voice_dir=vdest, voice_wavs=n, timeline_path=tldest)


def static_gates(setup, inputs, config):
    """non-media gates that must all pass before a single frame is rendered.

    Runs the episode-scoped housing.validate static contract check
    (script hash chain, exact EDL coverage, locked vocabulary, document-card qualifiers) plus the vertical selection/layout gates."""
    import subprocess
    import sys
    out = {}
    rv = subprocess.run([sys.executable, '-m', 'housing.validate'], cwd=PBROOT,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    out['housing_validate_rc'] = rv.returncode
    out['housing_validate_tail'] = rv.stdout[-600:]
    if rv.returncode:
        raise SystemExit('[vgate] housing.validate failed rc ' + str(rv.returncode))
    sys.path.insert(0, PBROOT)
    # the design-space patch MUST land before anything imports pb.ink — the
    # layout scan pulls in tctq.render transitively, so vspace comes first.
    import vertical.vspace  # noqa: F401
    tl = json.load(open(setup['timeline_path'], encoding='utf-8'))
    from vertical import selection, layout_scan
    problems = selection.validate_selection(tl)
    out['selection_problems'] = problems
    if problems:
        raise SystemExit('[vgate] selection validation failed: ' + '; '.join(problems[:6]))
    vth = selection.vertical_timeline_hash(tl, inputs['timeline']['sha256'])
    out['vertical_timeline_hash'] = vth
    pinned = config.get('vertical_timeline_hash')
    out['vertical_timeline_hash_match'] = (vth == pinned)
    if pinned and vth != pinned:
        raise SystemExit(f'[vgate] vertical timeline hash drift {vth} != pinned {pinned}')
    scan = layout_scan.scan(tl)
    out['layout_scan_failures'] = scan['failure_count']
    out['layout_scan_pass'] = scan['pass_']
    scan_path = os.path.join(os.environ.get('VTL_WORK', '/tmp'), 'qa_vertical_layout_scan.json')
    with open(scan_path, 'w', encoding='utf-8') as fp:
        json.dump(scan, fp, indent=1, ensure_ascii=False)
    out['layout_scan_path'] = scan_path
    if not scan['pass_']:
        raise SystemExit('[vgate] vertical layout scan failed: '
                         + json.dumps(scan['failures'][:4], ensure_ascii=False))
    man = json.load(open(os.path.join(setup['voice_dir'], 'manifest.json'), encoding='utf-8'))
    missing = [l['id'] for l in man['lines']
               if not os.path.exists(os.path.join(setup['voice_dir'], l['file']))]
    out['voice_lines'] = len(man['lines'])
    out['voice_missing'] = len(missing)
    if len(man['lines']) != 45 or missing:
        raise SystemExit('[vgate] voicepack incomplete')
    return out
