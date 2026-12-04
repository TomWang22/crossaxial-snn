"""Explicitly documented CPU continuation after free GPU quota exhaustion."""

from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import torch

from crossaxial_snn.mhealth_losocv import _save_torch, folds_from_settings
from crossaxial_snn.mhealth_vision import MHealthSpikingVision
from run_mhealth_vision import _load, _score, fit
from finalize_mhealth_vision_results import finalize


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'runs/vision30_thresholds_1_025_025'


def main():
    manifest = json.loads((ROOT/'recovery_manifest.json').read_text())
    parent = manifest['fingerprint']
    actual = {name: version(name) for name in parent['versions']}
    assert actual['torch'].split('+')[0] == parent['versions']['torch'].split('+')[0]
    assert all(actual[name] == value for name, value in parent['versions'].items() if name != 'torch')
    for name, digest in manifest['source_sha256'].items():
        if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source checksum differs: {name}')
    for subject, digest in manifest['raw_sha256'].items():
        if sha256((ROOT/f'data/raw/mhealth/mHealth_subject{subject}.log').read_bytes()).hexdigest() != digest:
            raise ValueError(f'Public recording differs: subject {subject}')
    settings = parent['settings']
    folds = folds_from_settings(settings)
    torch.set_num_threads(settings['cpu_threads'])
    device = torch.device('cpu')
    provenance_path = RESULTS/'cpu_continuation_provenance.json'
    fingerprint = {**parent, 'experiment': 'vision30_persistent_tip_mixed_recovery_v1',
                   'device': 'cuda_training_then_cpu_tail_and_tests', 'versions': actual,
                   'parent_gpu_fingerprint': parent,
                   'continuation_start': {'fold': 5, 'epoch': 2, 'next_step': 570}}
    path = RESULTS/'fold_05/last.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not provenance_path.exists():
        if state['fingerprint'] != parent or state['epoch'] != 2 or state['next_step'] != 570:
            raise ValueError('Unexpected parent checkpoint; no weights were changed')
        original_hash = sha256(path.read_bytes()).hexdigest()
        parent_states = {f'fold_{i:02d}': sha256((RESULTS/f'fold_{i:02d}/last.pt').read_bytes()).hexdigest()
                         for i in range(1, 6)}
        state = deepcopy(state)
        # Only execution provenance changes. Original GPU archive remains separately preserved.
        state['fingerprint'] = fingerprint
        state['parent_gpu_checkpoint_sha256'] = original_hash
        _save_torch(path, state)
        provenance = {'reason': 'Free Colab GPU quota exhausted near the end of fold 5.',
                      'training_schedule': 'Folds1-4 and fold5 through epoch2 window570: GPU TeslaT4. '
                                           'Remaining426 training windows, epoch2 validation and all tests: Google CPU.',
                      'inference_device': 'cpu', 'python': platform.python_version(), 'versions': actual,
                      'original_gpu_checkpoint_sha256': parent_states,
                      'parent_gpu_fingerprint': parent, 'continuation_fingerprint': fingerprint,
                      'frozen_training_algorithm': 'Original run_mhealth_vision.fit and _train_step unchanged.',
                      'hyperparameter_changes': 'None',
                      'reporting_scope': 'Complete pipeline comparison with documented device/library differences.'}
        provenance_path.write_text(json.dumps(provenance, indent=2))
    elif state['fingerprint'] != fingerprint:
        raise ValueError('CPU continuation fingerprint differs')
    print(f"CPU CONTINUATION VERIFIED: fold5 epoch{state['epoch']} next window{state['next_step']}; "
          'no new hyperparameters, no previously completed fold retrained.', flush=True)
    if state['epoch'] <= settings['epochs']:
        fit(ROOT/'data/raw/mhealth', RESULTS, folds[4], device, settings, fingerprint)
    print('BACKUP_BOUNDARY: fold5 complete on CPU', flush=True)
    selections = []
    for fold in folds:
        checkpoint = RESULTS/fold.directory/'last.pt'
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        expected = fingerprint if fold.number == 5 else parent
        if state['epoch'] != settings['epochs'] + 1 or state['fingerprint'] != expected:
            raise ValueError(f'Fold {fold.number} is incomplete or unexpected')
        selections.append({'fold': fold.number, 'test_subject': fold.test,
                           'epoch': state['best']['epoch'], 'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest()})
    frozen_path = RESULTS/'frozen_selection.json'
    frozen = {'selections': selections}
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise ValueError('Frozen selections differ; tests not rerun with changed models')
    frozen_path.write_text(json.dumps(frozen, indent=2))
    reports = []
    model = MHealthSpikingVision(settings['lif_thresholds']).to(device)
    for fold, selection in zip(folds, selections):
        report_path = RESULTS/fold.directory/'test.json'
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if any(report.get(k) != v for k,v in selection.items()):
                raise ValueError('Existing test uses different selection')
        else:
            state = torch.load(RESULTS/fold.directory/'last.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(state['best']['model'])
            data = _load(ROOT/'data/raw/mhealth', (fold.test,))
            report = {**selection, **_score(model, data.windows, device)}
            report_path.write_text(json.dumps(report, indent=2))
        reports.append(report)
        print(f"HELD-OUT TEST {fold.number}/5: macro-F1={report['metrics']['macro_f1']:.6f}", flush=True)
        print(f'BACKUP_BOUNDARY: test {fold.number} complete', flush=True)
    summary = {'folds': reports, 'mean_macro_f1': sum(r['metrics']['macro_f1'] for r in reports)/len(reports)}
    (RESULTS/'summary.json').write_text(json.dumps(summary, indent=2))
    finalize(ROOT)
    print('MHEALTH VISION TRAINING, ALL FIVE TESTS AND ADVISOR PACKAGE COMPLETED.', flush=True)


if __name__ == '__main__':
    main()
