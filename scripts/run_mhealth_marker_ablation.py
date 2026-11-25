"""Matched five-fold spatial-marker follow-up; reuse the completed 1x1 control.

Only the new 3x3 arm trains. Each fold reuses the control's architecture,
initialization seed, sample order, batch, learning rate and achieved epoch count.
The unchanged batched engine receives an explicit 3x3 input adapter. No held-out
score chooses a setting. This is an exploratory follow-up on previously viewed
participants, not an independent confirmatory test.
"""
from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
from statistics import mean, stdev

import numpy as np
import torch

import run_mhealth_batched as engine
from finalize_mhealth_batched import check_sources, close, metrics_from_predictions, require

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'mhealth_spatial_marker_matched_v1'
STOP = 'matched_control_epoch_budget_complete'


def make_marker_batch(windows, indices, kind, device='cuda'):
    """Use the original encoder and gain, changing marker_size from 1 to 3."""
    require(kind == 'baseline', 'Marker experiment uses the baseline architecture only')
    steps = len(windows[indices[0]].acceleration_g)
    frames = np.empty((len(indices), steps, 3, 1, 224, 224), dtype=np.uint8)
    means = np.empty((len(indices), 3), dtype=np.float32)
    labels = np.empty(len(indices), dtype=np.int64)
    for row, index in enumerate(indices):
        window = windows[index]
        require(len(window.acceleration_g) == steps, 'Mixed temporal lengths')
        coordinates = engine.radial_log_with_gravity(window.bandpass_g, window.lowpass_g)
        frames[row] = np.stack(engine.encode_mhealth_inputs(coordinates, marker_size=3), axis=1)
        means[row] = window.acceleration_g.mean(axis=0)
        labels[row] = window.class_index
    return (torch.from_numpy(frames).to(device), torch.from_numpy(means).to(device),
            torch.from_numpy(labels).to(device))


def check_metrics(rows, saved):
    computed = metrics_from_predictions(rows)
    require(computed['confusion_matrix'] == saved['confusion_matrix']
            and computed['per_class_support'] == saved['per_class_support'],
            'Confusion matrix/support differs from predictions')
    for key in ('macro_f1', 'accuracy'):
        require(close(computed[key], saved[key]), f'Prediction-derived {key} differs')
    require(len(saved['per_class_f1']) == 11 and all(close(a, b) for a, b in
            zip(computed['per_class_f1'], saved['per_class_f1'])), 'Per-class F1 differs')
    return computed


def load_control(control):
    """Verify the frozen baseline files without loading or retraining Vision."""
    reference = engine.load_json(ROOT/'marker_reference_manifest.json')
    for name, digest in reference['files_sha256'].items():
        target = (ROOT/name).resolve()
        require(target.is_relative_to(ROOT.resolve()) and engine.file_hash(target) == digest,
                f'Frozen reference file changed: {name}')
    manifest = engine.load_json(control/'experiment.json')
    require(manifest['protocol']['protocol'] == 'mhealth_batched_larger_budget_v1',
            'Expected the completed larger-budget baseline reference')
    for name, digest in manifest['fingerprints']['source_sha256'].items():
        require(engine.file_hash(ROOT/name) == digest, f'Original source changed: {name}')
    frozen = engine.load_json(control/'frozen_selections.json')
    selections = {(r['model'], r['fold']): r for r in frozen['selections']}
    raw = engine.load_json(ROOT/'recovery_manifest.json')['raw_sha256']
    references = engine.load_json(ROOT/'baseline_windows.json')
    rows = []
    for fold in engine.folds_from_settings(manifest['protocol']):
        directory = control/'baseline'/fold.directory
        state_path = directory/'last.pt'
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        selected = selections[('baseline', fold.number)]
        require(engine.file_hash(state_path) == selected['checkpoint_sha256'],
                'Control checkpoint hash changed')
        require(state['training_complete'] is True and state['next_position'] == 0,
                'Incomplete baseline control')
        require(state['fingerprint']['fingerprints'] == manifest['fingerprints'],
                'Control source/runtime identity changed')
        config = state['fingerprint']['config']
        require(config['model'] == 'baseline' and config['seed'] == 0,
                'Unexpected control model or initialization')
        require(all(config.get(k) == v for k, v in manifest['protocol'].items()),
                'Control configuration differs from its declared protocol')
        require(state['epoch'] == len(state['history'])+1
                and [r['epoch'] for r in state['history']] == list(range(1, state['epoch'])),
                'Control trajectory has missing epochs')
        best = max(state['history'], key=lambda r: (r['validation_macro_f1'], -r['validation_loss']))
        require(best['epoch'] == state['best']['epoch'] == selected['selected_epoch'],
                'Control weights were not selected by validation')
        check_sources(state['data_identity']['fit'], fold.fit, raw, 'Control fit')
        check_sources(state['data_identity']['validation'], [fold.validation], raw, 'Control validation')
        report = engine.load_json(directory/'test.json')
        require(report['selection'] == selected, 'Control report differs from frozen selection')
        check_sources(report['data_identity'], [fold.test], raw, 'Control test')
        expected = {tuple(r['window_key']): r['truth'] for r in references[str(fold.test)]}
        actual = {tuple(r['window_key']): r['truth'] for r in report['predictions']}
        require(actual == expected and len(actual) == len(report['predictions']),
                'Control held-out windows differ')
        check_metrics(report['predictions'], report['metrics'])
        rows.append({'fold': fold.number, 'test_subject': fold.test,
                     'validation_subject': fold.validation,
                     'epochs': len(state['history']), 'config': config,
                     'checkpoint_sha256': selected['checkpoint_sha256'],
                     'test_sha256': engine.file_hash(directory/'test.json')})
    return manifest, rows


def make_manifest(control):
    parent, rows = load_control(control)
    return {'protocol': PROTOCOL, 'parent_protocol': parent['protocol'],
            'parent_fingerprints': parent['fingerprints'], 'fold_plan': rows,
            'marker_size': 3, 'control_marker_size': 1,
            'input_adapter': 'make_marker_batch: encode_mhealth_inputs(marker_size=3)',
            'runner_sha256': engine.file_hash(Path(__file__)),
            'reference_manifest_sha256': engine.file_hash(ROOT/'marker_reference_manifest.json'),
            'selection': 'Fixed control LR, batch, seed and epoch count; checkpoint by validation F1 then loss.',
            'test_reuse': 'Exploratory follow-up; control test scores were already viewed. No new test feedback selects settings.',
            'stopping': 'Run exactly the achieved control epoch count. This is not a convergence claim.'}


def assert_compatible_runtime(manifest):
    expected = manifest['parent_fingerprints']
    actual = {'versions': {n: str(version(n)) for n in ('torch', 'numpy', 'scipy', 'snntorch')},
              'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(0)}
    for key in actual:
        require(actual[key] == expected[key], f'Google runtime differs from matched control: {key}')


def fold_config(plan):
    return {**plan['config'], 'protocol': PROTOCOL, 'marker_size': 3,
            'control_checkpoint_sha256': plan['checkpoint_sha256'],
            'matched_control_epochs': plan['epochs'],
            'max_epochs': plan['epochs'], 'min_epochs': plan['epochs']}


def fit_one(data_root, output, manifest, plan):
    fold = next(f for f in engine.folds_from_settings(manifest['parent_protocol'])
                if f.number == plan['fold'])
    config = fold_config(plan)
    fingerprint = {'config': config, 'marker_experiment': manifest}
    fit = engine.load_role(data_root, fold.fit)
    validation = engine.load_role(data_root, (fold.validation,))
    directory = output/fold.directory
    state = engine.fit_epochs(directory, 'baseline', fold, fit, validation, config,
                              fingerprint, plan['epochs'], early_stopping=False)
    require(state['next_position'] == 0 and len(state['history']) == plan['epochs'],
            '3x3 trajectory did not match the control epoch budget')
    state['training_complete'] = True
    state['stop_reason'] = STOP
    engine._save_torch(directory/'last.pt', state)
    engine.write_json(directory/'learning_curves.json', {
        'history': state['history'], 'best_epoch': state['best']['epoch'],
        'training_complete': True, 'stop_reason': STOP})
    print(f'MARKER_FOLD_COMPLETE: 3x3 fold{fold.number}; {plan["epochs"]} matched epochs', flush=True)
    print(f'BACKUP_BOUNDARY: marker3 fold{fold.number} complete', flush=True)


def frozen_selections(output, manifest):
    """Inspect every completed fit before permitting any test-subject loading."""
    selections = []
    for plan in manifest['fold_plan']:
        directory = output/f'fold_{plan["fold"]:02d}'
        state = torch.load(directory/'last.pt', map_location='cpu', weights_only=True)
        require(state['training_complete'] is True and state['next_position'] == 0
                and state['stop_reason'] == STOP and len(state['history']) == plan['epochs'],
                'All five matched fits must finish before testing')
        require(state['fingerprint'] == {'config': fold_config(plan), 'marker_experiment': manifest},
                '3x3 checkpoint belongs to another experiment')
        best = max(state['history'], key=lambda r: (r['validation_macro_f1'], -r['validation_loss']))
        require(best['epoch'] == state['best']['epoch'], '3x3 checkpoint selection differs')
        selections.append({'fold': plan['fold'], 'test_subject': plan['test_subject'],
                           'selected_epoch': best['epoch'],
                           'validation_macro_f1': best['validation_macro_f1'],
                           'checkpoint_sha256': engine.file_hash(directory/'last.pt')})
    return {'selections': selections, 'test_feedback_used_for_selection': False,
            'previous_test_results_already_viewed': True}


def test_all(data_root, output, manifest):
    frozen = frozen_selections(output, manifest)
    path = output/'frozen_selections.json'
    if path.exists():
        require(engine.load_json(path) == frozen, 'Previously frozen 3x3 selections changed')
    engine.write_json(path, frozen)
    for selected, plan in zip(frozen['selections'], manifest['fold_plan']):
        directory = output/f'fold_{plan["fold"]:02d}'
        report_path = directory/'test.json'
        if report_path.exists():
            require(engine.load_json(report_path)['selection'] == selected,
                    'Existing 3x3 test uses other selected weights')
            continue
        state = torch.load(directory/'last.pt', map_location='cpu', weights_only=True)
        config = fold_config(plan)
        model = engine.build_model('baseline', config['checkpoint_steps']).cuda()
        model.load_state_dict(state['best']['model'])
        test = engine.load_role(data_root, (plan['test_subject'],))
        result = engine.score(model, test.windows, 'baseline', config['batch_size'], include_predictions=True)
        engine.write_json(report_path, {**result, 'selection': selected,
                                       'data_identity': engine._identity(test)})
        print('MARKER_TEST_RESULT:', plan['fold'], result['metrics']['macro_f1'], flush=True)
        del model, state, test
        engine.clear_gpu()
        print(f'BACKUP_BOUNDARY: marker3 testfold{plan["fold"]}', flush=True)


def verify(output, control):
    manifest = make_manifest(control)
    require(engine.load_json(output/'experiment.json') == manifest, 'Marker manifest/source changed')
    frozen = frozen_selections(output, manifest)
    require(engine.load_json(output/'frozen_selections.json') == frozen, 'Frozen selections changed')
    raw = engine.load_json(ROOT/'recovery_manifest.json')['raw_sha256']
    rows = []
    for plan, selected in zip(manifest['fold_plan'], frozen['selections']):
        directory = output/f'fold_{plan["fold"]:02d}'
        state = torch.load(directory/'last.pt', map_location='cpu', weights_only=True)
        original = torch.load(control/'baseline'/directory.name/'last.pt', map_location='cpu', weights_only=True)
        require(state['data_identity'] == original['data_identity'], 'Training/validation windows changed')
        history = state['history']
        require([r['epoch'] for r in history] == list(range(1, plan['epochs']+1)), 'Missing marker epochs')
        updates = math.ceil(len(state['data_identity']['fit']['windows'])/plan['config']['batch_size'])
        require(state['optimizer_steps'] == updates*plan['epochs'] == original['optimizer_steps'],
                'Marker arms have unequal optimizer-update budgets')
        for index, row in enumerate(history, 1):
            require(row['optimizer_steps'] == updates and row['cumulative_optimizer_steps'] == updates*index
                    and row['learning_rate'] == plan['config']['learning_rate'], 'Training schedule changed')
            require(all(math.isfinite(row[k]) and row[k] >= 0 for k in
                        ('train_loss', 'validation_loss', 'training_seconds', 'validation_seconds')),
                    'Nonfinite learning curve')
        old = engine.load_json(control/'baseline'/directory.name/'test.json')
        new = engine.load_json(directory/'test.json')
        require(new['selection'] == selected, '3x3 report selection differs')
        check_sources(new['data_identity'], [plan['test_subject']], raw, 'Marker test')
        expected = {tuple(r['window_key']): r['truth'] for r in old['predictions']}
        actual = {tuple(r['window_key']): r['truth'] for r in new['predictions']}
        require(expected == actual and len(actual) == len(new['predictions']), 'Held-out windows changed')
        require(new['data_identity'] == old['data_identity'], 'Held-out identity changed')
        computed = check_metrics(new['predictions'], new['metrics'])
        rows.append({'fold': plan['fold'], 'test_subject': plan['test_subject'],
                     'control_macro_f1': old['metrics']['macro_f1'], 'marker3_macro_f1': computed['macro_f1'],
                     'marker3_accuracy': computed['accuracy'], 'epochs': plan['epochs'],
                     'learning_rate': plan['config']['learning_rate'], 'batch_size': plan['config']['batch_size'],
                     'control_best_epoch': old['selection']['selected_epoch'],
                     'marker3_best_epoch': selected['selected_epoch'], 'metrics': computed})
    old_scores = [r['control_macro_f1'] for r in rows]
    new_scores = [r['marker3_macro_f1'] for r in rows]
    return {'protocol': manifest, 'folds': rows,
            'control_mean_macro_f1': mean(old_scores), 'control_sample_sd': stdev(old_scores),
            'marker3_mean_macro_f1': mean(new_scores), 'marker3_sample_sd': stdev(new_scores),
            'paired_mean_difference': mean([b-a for a, b in zip(old_scores, new_scores)]),
            'verification': 'All5 checkpoint hashes, equal training/validation/test windows, matched epoch/update/LR/batch budgets, validation-selected checkpoints and prediction-derived metrics checked.'}


def write_pdf(output, summary):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    body = ParagraphStyle('body', fontName='Helvetica', fontSize=10, leading=14, spaceAfter=10)
    p = lambda text: Paragraph(text, body)
    story = [p('<b>Spatial marker size: matched MHEALTH comparison</b>'),
             p('The same single-stage spiking baseline was evaluated with 1x1 and 3x3 markers. '
               'Five folds use test subjects 1-5, validation subjects 6-10 and the remaining eight for training. '
               'Both arms use 30 Hz, 300 steps, three 224x224 projections, the same seed, batch size, '
               'per-fold learning rate, epoch count and sample ordering. Only the 3x3 arm was newly trained; '
               'the verified completed 1x1 results were retained as the fixed control.')]
    rows = [['Marker', 'Mean macro-F1', 'Sample SD'],
            ['1x1', f'{summary["control_mean_macro_f1"]:.4f}', f'{summary["control_sample_sd"]:.4f}'],
            ['3x3', f'{summary["marker3_mean_macro_f1"]:.4f}', f'{summary["marker3_sample_sd"]:.4f}']]
    def table(data, widths):
        t = Table(data, colWidths=widths)
        t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
            ('FONTNAME',(0,1),(-1,-1),'Helvetica'), ('FONTSIZE',(0,0),(-1,-1),9),
            ('TOPPADDING',(0,0),(-1,-1),8), ('BOTTOMPADDING',(0,0),(-1,-1),8),
            ('LINEABOVE',(0,0),(-1,0),.7,colors.black),
            ('LINEBELOW',(0,0),(-1,0),.5,colors.black),
            ('LINEBELOW',(0,-1),(-1,-1),.7,colors.black)]))
        return t
    story += [table(rows,[150,160,160]), Spacer(1,12),
              p(f'3x3 minus 1x1: {100*summary["paired_mean_difference"]:+.2f} percentage points.'),
              table([['Test subject','1x1 F1','3x3 F1','Epochs','Learning rate']]+
                    [[str(r['test_subject']),f'{r["control_macro_f1"]:.4f}',f'{r["marker3_macro_f1"]:.4f}',
                      str(r['epochs']),f'{r["learning_rate"]:g}'] for r in summary['folds']], [90,90,90,90,110]),
              Spacer(1,12), p('<b>Selection.</b> Each arm uses the checkpoint with highest validation macro-F1 '
               '(tie: lower validation loss). The 3x3 arm uses exactly the achieved control epoch budget '
               '(15, 15, 15, 40, 31); there is no marker-specific learning-rate tuning. '
               'All five new selections were frozen before the new tests.'),
              p('<b>Limits.</b> Exploratory follow-up on previously viewed test subjects; one initialization seed. '
               'The learning rates and budgets were inherited from the 1x1 control and need not be optimal '
               'for 3x3. This evaluates marker expansion within the baseline, not an interaction with the '
               'deeper Vision pipeline. A matched epoch budget does not prove convergence.'),
              p('<b>Verification.</b> '+summary['verification'])]
    SimpleDocTemplate(str(output/'MHEALTH_marker_size_results.pdf'), pagesize=(612,792),
                      leftMargin=54,rightMargin=54,topMargin=40,bottomMargin=40).build(story)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'test', 'finalize', 'run'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1,6))
    args = parser.parse_args()
    if args.mode != 'finalize' and (args.data is None or not torch.cuda.is_available()):
        parser.error('Google CUDA and the public dataset are required; no Mac/CPU scientific training')
    if args.mode in ('run', 'test') and args.fold is not None:
        parser.error('All five selections must freeze before any tests')
    args.control, args.output = args.control.resolve(), args.output.resolve()
    manifest = make_manifest(args.control)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode != 'finalize':
        assert_compatible_runtime(manifest)
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    # Explicit adapter: unchanged optimizer, fit/resume, validation and scoring engine.
    engine.make_batch = make_marker_batch
    with (args.output/'run.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output/'experiment.json'
        if path.exists():
            require(engine.load_json(path) == manifest, 'Output belongs to another marker experiment')
        engine.write_json(path, manifest)
        if args.mode in ('fit', 'run'):
            for plan in manifest['fold_plan']:
                if args.fold is None or plan['fold'] == args.fold:
                    fit_one(args.data, args.output, manifest, plan)
        if args.mode in ('test', 'run'):
            test_all(args.data, args.output, manifest)
        if args.mode in ('finalize', 'run'):
            summary = verify(args.output, args.control)
            engine.write_json(args.output/'verified_marker_summary.json', summary)
            write_pdf(args.output, summary)
            print('ALL_FIVE_MARKER_FITS_TESTS_AND_VERIFIED_REPORT_COMPLETED.', flush=True)
            print(json.dumps({k: summary[k] for k in ('control_mean_macro_f1','marker3_mean_macro_f1',
                                                      'paired_mean_difference')}), flush=True)


if __name__ == '__main__':
    main()
