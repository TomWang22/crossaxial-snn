"""Synthetic integrity fixtures; no new scientific observations or training."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import mean, stdev

import pytest
import torch


SPEC = importlib.util.spec_from_file_location(
    'batched_finalizer', Path(__file__).resolve().parents[1]/'scripts/finalize_mhealth_batched.py')
FINALIZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FINALIZER)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def build_fixture(root):
    """Deliberately synthetic reports, clearly separate from real output paths."""
    output = root/'SYNTHETIC_INTEGRITY_FIXTURE'
    root.mkdir(exist_ok=True, parents=True)
    source = root/'fixture_source.py'
    source.write_text('# Synthetic integrity test, not a measured model run.\n')
    fingerprints = {'source_sha256': {'fixture_source.py': sha256(source.read_bytes()).hexdigest()},
                    'gpu': 'SYNTHETIC FIXTURE - NO GPU MEASUREMENT', 'versions': {}}
    raw = {str(i): str(i)*64 if i < 10 else '0'*64 for i in range(1, 11)}
    protocol = {'protocol': 'mhealth_batched_larger_budget_v1', 'seed': 0,
                'sample_rate_hz': 30, 'window_steps': 300, 'image_size': 224,
                'precision': 'float32', 'pilot_epochs': 3, 'min_epochs': 10,
                'max_epochs': 10, 'patience': 5, 'min_delta': .001,
                'learning_rate_candidates': [.001, .0003],
                'folds': [{'number': i, 'test': i, 'validation': i+5} for i in range(1, 6)]}
    write(root/'recovery_manifest.json', {'raw_sha256': raw})
    write(output/'experiment.json', {'protocol': protocol, 'fingerprints': fingerprints})
    reference = {str(i): [{'window_key': [i, a*150, a*150+300, a], 'truth': a}
                          for a in range(1, 12)] for i in range(1, 6)}
    write(root/'baseline_windows.json', reference)
    historical = {'mean_macro_f1': .4, 'sample_sd_macro_f1': .1,
                  'pooled_metrics': {'activity_names': {str(i): f'Fixture activity {i}' for i in range(1,12)}}}
    write(root/'baseline_reference.json', historical)
    selections = []
    for kind in ('baseline', 'vision'):
        reports = []
        trial1 = {'model': kind, 'batch_size': 1, 'checkpoint_steps': 25, 'status': 'ok',
                  'precision': 'float32', 'end_to_end_windows_per_second': 1., 'peak_allocated_bytes': 2**20}
        trial2 = {**trial1, 'batch_size': 2, 'end_to_end_windows_per_second': 1.5}
        write(output/'benchmarks'/f'{kind}.json', {'identity': {'protocol': protocol,
              'fingerprints': fingerprints}, 'trials': [trial1, trial2], 'selected': trial2})
        for i in range(1, 6):
            directory = output/kind/f'fold_{i:02d}'
            directory.mkdir(parents=True)
            config = {**protocol, 'model': kind, 'batch_size': 2,
                      'checkpoint_steps': 25, 'learning_rate': .001}
            fit = sorted(set(range(1,11))-{i,i+5})
            identity = {'fit': {'sources': {str(k): raw[str(k)] for k in fit},
                                'windows': [[k,0,300,1] for k in fit]},
                        'validation': {'sources': {str(i+5): raw[str(i+5)]},
                                       'windows': [[i+5,0,300,1]]}}
            history = [{'epoch': epoch, 'validation_macro_f1': epoch*.02,
                        'validation_loss': 1/epoch, 'train_loss': 2/epoch,
                        'training_seconds': 1., 'validation_seconds': .5}
                       for epoch in range(1,11)]
            state = {'training_complete': True, 'next_position': 0,
                     'fingerprint': {'config': config, 'fingerprints': fingerprints},
                     'data_identity': identity, 'history': history,
                     'epoch': 11, 'best': {'epoch': 10, 'macro_f1': .2, 'loss': .1,
                                          'model': {'fixture': torch.tensor(0.)}},
                     'stop_reason': 'budget_limit_not_proven_converged', 'bad_epochs': 0}
            torch.save(state, directory/'last.pt')
            validation_report = {'history': history, 'best_epoch': 10,
                                 'stop_reason': state['stop_reason'], 'training_complete': True}
            write(directory/'validation.json', validation_report)
            write(directory/'learning_curves.json', validation_report)
            selected = {'model': kind, 'fold': i, 'test_subject': i,
                        'selected_epoch': 10, 'validation_macro_f1': .2,
                        'checkpoint_sha256': sha256((directory/'last.pt').read_bytes()).hexdigest(),
                        'stop_reason': state['stop_reason']}
            selections.append(selected)
            write(directory/'learning_rate_selection.json', {'test_used': False,
                  'chosen_learning_rate': .001,
                  'candidates': [{'learning_rate': .001, 'best_validation_macro_f1': .2,
                                  'best_validation_loss': .1},
                                 {'learning_rate': .0003, 'best_validation_macro_f1': .1,
                                  'best_validation_loss': .2}]})
            rows = [{**row, 'prediction': row['truth'] if row['truth']%2 else 1}
                    for row in reference[str(i)]]
            report = {'selection': selected, 'metrics': FINALIZER.metrics_from_predictions(rows),
                      'predictions': rows, 'seconds': .5,
                      'data_identity': {'sources': {str(i): raw[str(i)]},
                                        'windows': [row['window_key'] for row in rows]}}
            write(directory/'test.json', report)
            reports.append(report)
        scores = [row['metrics']['macro_f1'] for row in reports]
        write(output/kind/'summary.json', {'model': kind, 'folds': reports,
              'mean_macro_f1': mean(scores), 'sample_sd_macro_f1': stdev(scores)})
    write(output/'frozen_selections.json', {'selections': selections,
                                          'test_feedback_used_for_selection': False})
    return root, output


def test_complete_fixture_is_verified_without_creating_scientific_results(tmp_path):
    root, output = build_fixture(tmp_path)
    verified, _ = FINALIZER.verify(root, output)
    assert len(verified['models']) == 2
    assert len(verified['models']['baseline']['folds']) == 5
    assert verified['models']['vision']['folds'][0]['training']['optimizer_steps'] == 40
    assert not (output/'verified_batched_summary.json').exists()


@pytest.mark.parametrize('corruption', ['prediction', 'window', 'checkpoint', 'incomplete', 'lr_test'])
def test_finalizer_rejects_corrupted_or_incomplete_experiments(tmp_path, corruption):
    root, output = build_fixture(tmp_path)
    directory = output/'vision/fold_01'
    report = json.loads((directory/'test.json').read_text())
    if corruption in ('prediction', 'window'):
        if corruption == 'prediction':
            report['predictions'][0]['prediction'] = 2
        else:
            report['predictions'][0]['window_key'][1] += 1
        write(directory/'test.json', report)
        aggregate = json.loads((output/'vision/summary.json').read_text())
        aggregate['folds'][0] = report
        write(output/'vision/summary.json', aggregate)
    elif corruption == 'checkpoint':
        with (directory/'last.pt').open('ab') as stream:
            stream.write(b'changed')
    elif corruption == 'incomplete':
        state = torch.load(directory/'last.pt', weights_only=True)
        state['training_complete'] = False
        torch.save(state, directory/'last.pt')
        frozen = json.loads((output/'frozen_selections.json').read_text())
        selected = next(s for s in frozen['selections'] if s['model'] == 'vision' and s['fold'] == 1)
        selected['checkpoint_sha256'] = sha256((directory/'last.pt').read_bytes()).hexdigest()
        write(output/'frozen_selections.json', frozen)
    else:
        path = directory/'learning_rate_selection.json'
        selection = json.loads(path.read_text())
        selection['test_used'] = True
        write(path, selection)
    with pytest.raises(ValueError):
        FINALIZER.verify(root, output)
