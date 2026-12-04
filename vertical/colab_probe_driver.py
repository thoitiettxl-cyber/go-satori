"""Colab probe driver for the housing vertical probe.

This is the probe-only equivalent of kernels/probe_kernel.py, without the
Kaggle-secrets output-upload step.  It exists because the probe-phase worker
is already operating a warm Colab VM for voice/audio production; render-only
full-production remains out of scope.  The driver still uses the same pinned
input extraction and the same vertical.probe implementation as the kernel.
"""
import json
import os
import sys

from vertical.kernel_common import bootstrap_common
from vertical.probe import run_probe


def main():
    if len(sys.argv) != 2:
        print('usage: python -m vertical.colab_probe_driver /path/kernel_config.json')
        return 2
    cfg = json.load(open(sys.argv[1], encoding='utf-8'))
    repo = bootstrap_common(cfg)
    os.chdir(repo)
    print('[vertical] probe start', flush=True)
    rc = run_probe(cfg)
    print('[vertical] probe rc', rc, flush=True)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
