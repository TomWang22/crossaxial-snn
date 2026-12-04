"""Resume the frozen GPU vision experiment and finish its review artifacts."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'runs/vision30_thresholds_1_025_025'


def main():
    manifest = json.loads((ROOT / 'recovery_manifest.json').read_text())
    for relative, digest in manifest['source_sha256'].items():
        if sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source checksum differs: {relative}')
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires the free Colab GPU; no CPU fallback is used.')
    observed = {name: version(name) for name in manifest['fingerprint']['versions']}
    if observed != manifest['fingerprint']['versions']:
        raise RuntimeError(f'Dependency versions differ: {observed}')
    for subject, digest in manifest['raw_sha256'].items():
        raw = ROOT / f'data/raw/mhealth/mHealth_subject{subject}.log'
        if sha256(raw.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Public recording checksum differs: subject {subject}')
    RESULTS.mkdir(parents=True, exist_ok=True)
    provenance = {
        'gpu': torch.cuda.get_device_name(0), 'python': platform.python_version(),
        'versions': observed, 'frozen_fingerprint': manifest['fingerprint'],
        'source_sha256': manifest['source_sha256'], 'raw_sha256': manifest['raw_sha256'],
        'recovery': 'Verified saved fold 1 and partial fold 2; no test-based tuning.',
    }
    (RESULTS / 'recovery_provenance.json').write_text(json.dumps(provenance, indent=2))
    print('VERIFIED: original sources, dependency releases, all ten public recordings and GPU.', flush=True)
    command = [sys.executable, '-u', str(ROOT / 'scripts/run_mhealth_vision.py')]
    common = ['--data', str(ROOT / 'data/raw/mhealth'), '--output', str(RESULTS),
              '--device', 'cuda', '--lif-thresholds', '1.0', '0.25', '0.25']
    for fold in range(1, 6):
        checkpoint = RESULTS / f'fold_{fold:02d}/last.pt'
        state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.exists() else None
        if state is not None:
            if state['fingerprint'] != manifest['fingerprint']:
                raise ValueError(f'Fold {fold} fingerprint differs; saved weights untouched.')
            print(f"Fold {fold}: saved epoch {state['epoch']}, next window {state['next_step']}.", flush=True)
        if state is None or state['epoch'] <= manifest['fingerprint']['settings']['epochs']:
            subprocess.run([*command, 'fit', *common, '--fold', str(fold)], cwd=ROOT, check=True)
        else:
            print(f'Fold {fold} training and validation already complete.', flush=True)
        print(f'BACKUP_BOUNDARY: fold {fold} complete', flush=True)
    if not (RESULTS / 'summary.json').exists():
        subprocess.run([*command, 'test', *common], cwd=ROOT, check=True)
    subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/finalize_mhealth_vision_results.py'),
                    '--root', str(ROOT)], cwd=ROOT, check=True)
    print('MHEALTH VISION TRAINING, FIVE HELD-OUT TESTS AND ADVISOR PACKAGE COMPLETED.', flush=True)


if __name__ == '__main__':
    main()
