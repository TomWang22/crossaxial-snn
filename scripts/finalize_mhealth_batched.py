"""Verify complete larger-budget MHEALTH results and write a research-only PDF.

This command performs no training. It refuses incomplete experiments or changed
frozen selections and independently derives all test metrics from predictions.
Historical two-epoch results are optional context, never a same-budget ablation.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from statistics import mean, stdev


MODELS = ('baseline', 'vision')
CLASS_COUNT = 11


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(
        float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)


def metrics_from_predictions(rows):
    require(bool(rows), 'No held-out predictions')
    cm = [[0] * CLASS_COUNT for _ in range(CLASS_COUNT)]
    for row in rows:
        truth, prediction = row['truth'], row['prediction']
        require(type(truth) is int and type(prediction) is int and
                1 <= truth <= CLASS_COUNT and 1 <= prediction <= CLASS_COUNT,
                'Prediction activity outside fixed eleven-class set')
        cm[truth-1][prediction-1] += 1
    support = [sum(row) for row in cm]
    f1 = []
    for i in range(CLASS_COUNT):
        denominator = support[i] + sum(row[i] for row in cm)
        f1.append(2 * cm[i][i] / denominator if denominator else 0.)
    return {'confusion_matrix': cm, 'per_class_support': support,
            'per_class_f1': f1, 'macro_f1': mean(f1),
            'accuracy': sum(cm[i][i] for i in range(CLASS_COUNT))/sum(support)}


def check_sources(identity, subjects, hashes, context):
    expected = {str(i): hashes[str(i)] for i in subjects}
    require(identity['sources'] == expected, f'{context}: raw-source hashes or subject roles differ')
    keys = [tuple(row) for row in identity['windows']]
    require(len(keys) == len(set(keys)), f'{context}: duplicate data-identity windows')
    require(bool(keys) and all(key[0] in subjects for key in keys),
            f'{context}: window from an excluded subject')


def verify(root: Path, output: Path, raw_reference: Path | None = None):
    import torch

    manifest = read_json(output/'experiment.json')
    protocol = manifest['protocol']
    require(protocol['protocol'] == 'mhealth_batched_larger_budget_v1', 'Unknown follow-up protocol')
    require(protocol['sample_rate_hz'] == 30 and protocol['window_steps'] == 300
            and protocol['image_size'] == 224 and protocol['precision'] == 'float32',
            'Input size, temporal length, rate or precision differs from declared comparison')
    require(1 <= protocol['pilot_epochs'] <= protocol['min_epochs'] <= protocol['max_epochs'],
            'Invalid declared epoch budget')
    roles = protocol['folds']
    require([row['number'] for row in roles] == list(range(1, 6))
            and [row['test'] for row in roles] == list(range(1, 6))
            and len({row['validation'] for row in roles}) == 5,
            'Expected five ordered held-out subjects 1-5 and distinct validation subjects')
    fingerprints = manifest['fingerprints']
    for name, expected_hash in fingerprints['source_sha256'].items():
        require((root/name).is_file() and digest(root/name) == expected_hash,
                f'Frozen source hash differs: {name}')
    raw = read_json(raw_reference or root/'recovery_manifest.json')['raw_sha256']
    require(set(raw) == {str(i) for i in range(1, 11)}, 'Expected ten reference recording hashes')
    window_reference = read_json(root/'baseline_windows.json')
    baseline_reference = read_json(root/'baseline_reference.json')
    frozen = read_json(output/'frozen_selections.json')
    selections = frozen['selections']
    require(len(selections) == 10 and frozen['test_feedback_used_for_selection'] is False,
            'Expected all ten selections frozen before new held-out tests')
    selection_map = {(row['model'], row['fold']): row for row in selections}
    require(set(selection_map) == {(kind, i) for kind in MODELS for i in range(1, 6)},
            'Missing or duplicate model/fold selections')
    result = {'protocol': protocol, 'fingerprints': fingerprints, 'models': {},
              'comparison_scope': 'Complete pipelines with different encoder persistence and LIF thresholds.',
              'test_reuse': 'Two-epoch test results had already been viewed before this declared follow-up.',
              'verification': ['All ten selected checkpoint SHA256 hashes', 'Complete training states',
                               'Validation-only checkpoint and learning-rate selection',
                               'All raw recording hashes and frozen source hashes',
                               'Exact baseline held-out window keys and labels',
                               'Prediction-derived confusion matrices, accuracy and fixed-class F1',
                               'No duplicate held-out windows', 'Mean and sample SD across five subjects']}
    for kind in MODELS:
        aggregate = read_json(output/kind/'summary.json')
        require(aggregate['model'] == kind and len(aggregate['folds']) == 5,
                f'{kind}: expected five aggregate reports')
        verified_folds, all_rows = [], []
        for index, role in enumerate(roles):
            number, subject, validation_subject = role['number'], role['test'], role['validation']
            require(subject != validation_subject and 1 <= validation_subject <= 10,
                    'Invalid validation/test subject roles')
            selected = selection_map[(kind, number)]
            context = f'{kind} fold{number}'
            directory = output/kind/f'fold_{number:02d}'
            checkpoint = directory/'last.pt'
            require(digest(checkpoint) == selected['checkpoint_sha256'], f'{context}: changed selected checkpoint')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            require(state['training_complete'] is True and state['next_position'] == 0,
                    f'{context}: training is incomplete')
            require(state['fingerprint']['fingerprints'] == fingerprints,
                    f'{context}: checkpoint source/runtime identity differs')
            config = state['fingerprint']['config']
            require(config['model'] == kind and all(config.get(k) == value for k, value in protocol.items()),
                    f'{context}: checkpoint training protocol differs')
            fit_subjects = sorted(set(range(1, 11)) - {subject, validation_subject})
            check_sources(state['data_identity']['fit'], fit_subjects, raw, f'{context} training')
            check_sources(state['data_identity']['validation'], [validation_subject], raw, f'{context} validation')
            history = state['history']
            completed = len(history)
            require([row['epoch'] for row in history] == list(range(1, completed+1))
                    and completed == state['epoch']-1
                    and protocol['min_epochs'] <= completed <= protocol['max_epochs'],
                    f'{context}: missing epochs or insufficient training budget')
            patience_best, bad_epochs = -1., 0
            expected_stop = None
            for row in history:
                for key in ('train_loss', 'validation_loss', 'training_seconds', 'validation_seconds'):
                    require(math.isfinite(row[key]) and row[key] >= 0,
                            f'{context}: nonfinite or negative learning-curve {key}')
                require(0 <= row['validation_macro_f1'] <= 1,
                        f'{context}: invalid validation macro-F1')
                if row['validation_macro_f1'] > patience_best + protocol['min_delta']:
                    patience_best, bad_epochs = row['validation_macro_f1'], 0
                else:
                    bad_epochs += 1
                if row['epoch'] >= protocol['min_epochs'] and bad_epochs >= protocol['patience']:
                    expected_stop = 'validation_early_stopping'
                elif row['epoch'] >= protocol['max_epochs']:
                    expected_stop = 'budget_limit_not_proven_converged'
                if expected_stop is not None:
                    require(row['epoch'] == completed, f'{context}: declared stopping rule was ignored')
            best = max(history, key=lambda row: (row['validation_macro_f1'], -row['validation_loss']))
            require(selected['selected_epoch'] == state['best']['epoch'] == best['epoch']
                    and close(selected['validation_macro_f1'], best['validation_macro_f1'])
                    and close(state['best']['macro_f1'], best['validation_macro_f1'])
                    and close(state['best']['loss'], best['validation_loss']),
                    f'{context}: checkpoint was not selected by validation criterion')
            stop = state['stop_reason']
            require(stop == selected['stop_reason'] == expected_stop,
                f'{context}: unknown or inconsistent stopping reason')
            if stop == 'budget_limit_not_proven_converged':
                require(completed == protocol['max_epochs'], f'{context}: epoch cap was not reached')
            else:
                require(state['bad_epochs'] >= protocol['patience'], f'{context}: premature early stopping')
            lr_selection = read_json(directory/'learning_rate_selection.json')
            require(lr_selection['test_used'] is False
                    and config['learning_rate'] == lr_selection['chosen_learning_rate'],
                    f'{context}: learning-rate selection differs')
            validation_report = read_json(directory/'validation.json')
            curves = read_json(directory/'learning_curves.json')
            require(validation_report['history'] == curves['history'] == history
                    and validation_report['best_epoch'] == curves['best_epoch'] == best['epoch']
                    and validation_report['stop_reason'] == curves['stop_reason'] == stop
                    and validation_report['training_complete'] is True and curves['training_complete'] is True,
                    f'{context}: saved validation report or learning curves differ from checkpoint')
            candidates = lr_selection['candidates']
            require({row['learning_rate'] for row in candidates} == set(protocol['learning_rate_candidates']),
                    f'{context}: declared learning-rate candidates not all evaluated')
            chosen = max(candidates, key=lambda row: (row['best_validation_macro_f1'],
                                                      -row['best_validation_loss']))
            require(chosen['learning_rate'] == config['learning_rate'],
                    f'{context}: learning rate was not selected by validation criterion')
            report = read_json(directory/'test.json')
            require(report == aggregate['folds'][index] and report['selection'] == selected,
                    f'{context}: per-fold and aggregate/frozen reports differ')
            require(selected['test_subject'] == subject, f'{context}: wrong test subject')
            check_sources(report['data_identity'], [subject], raw, f'{context} test')
            rows = report['predictions']
            keys = [tuple(row['window_key']) for row in rows]
            require(len(keys) == len(set(keys)), f'{context}: duplicate held-out predictions')
            expected = {tuple(row['window_key']): row['truth'] for row in window_reference[str(subject)]}
            actual = {tuple(row['window_key']): row['truth'] for row in rows}
            require(actual == expected and set(keys) == {tuple(row) for row in report['data_identity']['windows']},
                    f'{context}: held-out window keys or labels differ from original protocol')
            computed = metrics_from_predictions(rows)
            for key in ('macro_f1', 'accuracy'):
                require(close(computed[key], report['metrics'][key]), f'{context}: prediction-derived {key} differs')
            for key in ('confusion_matrix', 'per_class_support'):
                require(computed[key] == report['metrics'][key], f'{context}: prediction-derived {key} differs')
            require(all(close(a, b) for a, b in zip(computed['per_class_f1'], report['metrics']['per_class_f1']))
                    and len(report['metrics']['per_class_f1']) == CLASS_COUNT,
                    f'{context}: prediction-derived per-class F1 differs')
            fit_count = len(state['data_identity']['fit']['windows'])
            optimizer_steps = completed * math.ceil(fit_count/config['batch_size'])
            if 'optimizer_steps' in state:
                require(state['optimizer_steps'] == optimizer_steps, f'{context}: optimizer-step count differs')
            training = {'batch_size': config['batch_size'], 'learning_rate': config['learning_rate'],
                        'checkpoint_steps': config['checkpoint_steps'], 'epochs_completed': completed,
                        'optimizer_steps': optimizer_steps, 'selected_epoch': selected['selected_epoch'],
                        'stop_reason': stop, 'fit_windows_per_epoch': fit_count,
                        'recorded_train_seconds': sum(row['training_seconds'] for row in history),
                        'recorded_validation_seconds': sum(row['validation_seconds'] for row in history)}
            if 'training' in report:
                for key in ('batch_size', 'learning_rate', 'epochs_completed', 'optimizer_steps', 'stop_reason'):
                    require(report['training'][key] == training[key], f'{context}: reported training {key} differs')
            verified_folds.append({'selection': selected, 'metrics': computed,
                                   'training': training, 'history': history,
                                   'test_seconds': report['seconds'],
                                   'learning_rate_candidates': candidates})
            all_rows.extend(rows)
        scores = [row['metrics']['macro_f1'] for row in verified_folds]
        require(close(mean(scores), aggregate['mean_macro_f1'])
                and close(stdev(scores), aggregate['sample_sd_macro_f1']),
                f'{kind}: aggregate mean or sample SD differs')
        benchmark = read_json(output/'benchmarks'/f'{kind}.json')
        require(benchmark['identity']['protocol'] == protocol
                and benchmark['identity']['fingerprints'] == fingerprints,
                f'{kind}: benchmark uses a different experiment/runtime')
        measured = benchmark['selected']
        require(measured in benchmark['trials'] and measured['status'] == 'ok'
                and measured['precision'] == 'float32', f'{kind}: invalid measured benchmark selection')
        require(all(row['training']['batch_size'] == measured['batch_size']
                    and row['training']['checkpoint_steps'] == measured['checkpoint_steps']
                    for row in verified_folds), f'{kind}: training differs from selected benchmark configuration')
        baseline_trials = [row for row in benchmark['trials'] if row.get('status') == 'ok'
                           and row['batch_size'] == 1
                           and row['checkpoint_steps'] == measured['checkpoint_steps']]
        speedup = (measured['end_to_end_windows_per_second']/baseline_trials[0]['end_to_end_windows_per_second']
                   if baseline_trials else None)
        result['models'][kind] = {'folds': verified_folds, 'mean_macro_f1': mean(scores),
                                 'sample_sd_macro_f1': stdev(scores),
                                 'pooled_metrics': metrics_from_predictions(all_rows),
                                 'mean_per_class_f1': [mean(row['metrics']['per_class_f1'][i]
                                                          for row in verified_folds) for i in range(CLASS_COUNT)],
                                 'benchmark': measured, 'benchmark_ratio_vs_batch1': speedup}
    result['vision_minus_baseline_macro_f1'] = (result['models']['vision']['mean_macro_f1']
                                                - result['models']['baseline']['mean_macro_f1'])
    result['analysis_sha256'] = digest(Path(__file__))
    return result, baseline_reference


def curve_drawing(histories, key, title, width=236, height=176):
    from reportlab.graphics.shapes import Drawing, Line, PolyLine, String
    drawing = Drawing(width, height)
    left, bottom, right, top = 35, 40, width-10, height-22
    values = [row[key] for history in histories for row in history]
    max_epoch = max(len(history) for history in histories)
    low = 0.
    high = 1. if 'macro_f1' in key else max(max(values)*1.05, .1)
    drawing.add(String(width/2, height-10, title, textAnchor='middle', fontName='Helvetica-Bold', fontSize=8))
    drawing.add(Line(left, bottom, right, bottom))
    drawing.add(Line(left, bottom, left, top))
    for j in range(5):
        value = high*j/4
        y = bottom+(top-bottom)*j/4
        drawing.add(Line(left-3, y, left, y))
        drawing.add(String(left-5, y-2, f'{value:.2g}', textAnchor='end', fontSize=6))
    for epoch in sorted({1, max_epoch, max(1, max_epoch//2)}):
        x = left+(right-left)*(epoch-1)/max(1, max_epoch-1)
        drawing.add(String(x, bottom-10, str(epoch), textAnchor='middle', fontSize=6))
    drawing.add(String((left+right)/2, 3, 'Epoch', textAnchor='middle', fontSize=7))
    dashes = [None, [5, 2], [2, 2], [6, 2, 1, 2], [1, 2]]
    for index, history in enumerate(histories):
        points = []
        for row in history:
            points.extend((left+(right-left)*(row['epoch']-1)/max(1, max_epoch-1),
                           bottom+(top-bottom)*(row[key]-low)/(high-low)))
        if len(points) >= 4:
            drawing.add(PolyLine(points, strokeWidth=1, strokeDashArray=dashes[index]))
        drawing.add(Line(left+index*38, bottom-19, left+index*38+10, bottom-19,
                         strokeDashArray=dashes[index], strokeWidth=1))
        drawing.add(String(left+index*38+12, bottom-21, f'F{index+1}', fontSize=6))
    return drawing


def write_pdf(output, verified, previous_baseline, previous_vision=None):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ResearchBody', fontName='Helvetica', fontSize=9,
                             leading=12, spaceAfter=7, textColor=colors.black))
    styles.add(ParagraphStyle(name='ResearchHeading', fontName='Helvetica-Bold', fontSize=12,
                             leading=15, spaceAfter=9, textColor=colors.black))
    def p(text):
        return Paragraph(text, styles['ResearchBody'])
    def h(text):
        return Paragraph(text, styles['ResearchHeading'])
    def table(rows, widths, size=8):
        result = Table(rows, colWidths=widths, repeatRows=1)
        result.setStyle(TableStyle([
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
            ('FONTSIZE', (0,0), (-1,-1), size),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('LINEABOVE', (0,0), (-1,0), .8, colors.black),
            ('LINEBELOW', (0,0), (-1,0), .5, colors.black),
            ('LINEBELOW', (0,-1), (-1,-1), .8, colors.black),
            ('TOPPADDING', (0,0), (-1,-1), 6), ('BOTTOMPADDING', (0,0), (-1,-1), 6)]))
        return result
    protocol = verified['protocol']
    models = verified['models']
    baseline, vision = models['baseline'], models['vision']
    story = [p('<b>Study design.</b> MHEALTH activity recognition, eleven fixed classes, 30 Hz, '
               '10-second windows (300 timesteps), 5-second hop and three 224x224 projections. '
               'Five subject-held-out folds: test subjects 1-5, validation subjects 6-10, '
               'the other eight subjects train each fold. Model weights and optimizer are initialized '
               'independently for each fold. Seed 0; float32 computation.'),
             p('<b>Baseline pipeline.</b> One shared Conv2D, 1-8 channels, kernel 5, stride 4, '
               'padding 2; LIF beta 0.9, threshold 1.0, subtract reset; original nonpersistent '
               'occupancy encoding. Four temporal bins and 4x4 spatial sum pooling.'),
             p('<b>Vision pipeline.</b> Shared Conv2D-LIF stages 1-16-24-32, kernels 5/3/3, '
               'strides 2/2/2, LIF beta 0.9 and thresholds 1.0/0.25/0.25; persistent-tip encoding. '
               'The two pipelines retain the mean-XYZ linear head. Membranes reset between independent windows.'),
             p(f'<b>Training and selection.</b> Adam; maximum {protocol["max_epochs"]} epochs, '
               f'minimum {protocol["min_epochs"]} epochs before stopping, patience {protocol["patience"]} '
               f'epochs and validation macro-F1 improvement threshold {protocol["min_delta"]:g}. '
               f'Per-fold learning rates were selected from {escape(str(protocol["learning_rate_candidates"]))} '
               f'using {protocol["pilot_epochs"]} training epochs per candidate and validation scores. '
               'The selected pilot continues with its saved optimizer state. Batch size and activation '
               'checkpointing configuration were chosen by training-only throughput and GPU memory measurements. '
               'All ten model/fold checkpoints were frozen before new held-out evaluation.'),
             h('Subject-held-out results')]
    story.append(table([['Pipeline', 'Mean macro-F1', 'Sample SD'],
                       ['Baseline', f'{baseline["mean_macro_f1"]:.4f}', f'{baseline["sample_sd_macro_f1"]:.4f}'],
                       ['Vision', f'{vision["mean_macro_f1"]:.4f}', f'{vision["sample_sd_macro_f1"]:.4f}']], [180, 150, 150], 9))
    story += [Spacer(1,10), p(f'Vision-minus-baseline mean macro-F1: '
                             f'{100*verified["vision_minus_baseline_macro_f1"]:+.2f} percentage points.'),
              table([['Test subject', 'Baseline F1', 'Vision F1', 'Baseline epochs', 'Vision epochs']] +
                    [[str(i+1), f'{b["metrics"]["macro_f1"]:.4f}', f'{v["metrics"]["macro_f1"]:.4f}',
                      str(b['training']['epochs_completed']), str(v['training']['epochs_completed'])]
                     for i, (b,v) in enumerate(zip(baseline['folds'], vision['folds']))], [80,90,90,110,110]),
              Spacer(1,8), p('<b>Interpretation.</b> These are complete-pipeline results. '
                             'Encoder persistence and deeper-layer LIF thresholds differ alongside depth. '
                             'The difference therefore does not identify the causal effect of architecture alone.'),
              PageBreak(), h('Training budget and measured runtime')]
    rows = [['Model/fold', 'Batch', 'Learning rate', 'Epochs', 'Updates', 'Best epoch', 'Stop']]
    for kind in MODELS:
        for fold in models[kind]['folds']:
            t = fold['training']
            rows.append([f'{kind} F{fold["selection"]["fold"]}', str(t['batch_size']),
                         f'{t["learning_rate"]:g}', str(t['epochs_completed']), str(t['optimizer_steps']),
                         str(t['selected_epoch']), 'plateau' if t['stop_reason'] == 'validation_early_stopping' else 'cap'])
    story += [table(rows, [94,40,85,48,64,70,79]), Spacer(1,9),
              p('<b>Stopping interpretation.</b> Plateau denotes the declared validation early-stopping rule. '
                'Cap denotes an exhausted epoch budget, not demonstrated convergence. A validation plateau '
                'also does not prove global convergence. Epoch and optimizer-update counts both matter '
                'because changing batch size changes the number of updates per data pass.')]
    rows = [['Pipeline', 'Batch', 'Peak GPU GiB', 'Windows/s', 'Ratio to B1']]
    for kind in MODELS:
        m = models[kind]; benchmark = m['benchmark']; ratio = m['benchmark_ratio_vs_batch1']
        rows.append([kind, str(benchmark['batch_size']), f'{benchmark["peak_allocated_bytes"]/2**30:.2f}',
                     f'{benchmark["end_to_end_windows_per_second"]:.3f}', f'{ratio:.2f}x' if ratio else 'unavailable'])
    story += [table(rows, [100,60,110,100,110]), Spacer(1,8),
              p(f'<b>Runtime measurement.</b> GPU: {escape(verified["fingerprints"]["gpu"])}. '
                'Windows/s includes measured encoding and transfer time plus synchronized training time '
                'for a short training-only batch benchmark. Ratio uses batch 1 with the same checkpointing '
                'mode in this implementation; it is not a speedup measured against the historical runner '
                'or an end-to-end whole-experiment speedup.')]
    for kind in MODELS:
        folds = models[kind]['folds']
        train_seconds = sum(f['training']['recorded_train_seconds'] for f in folds)
        val_seconds = sum(f['training']['recorded_validation_seconds'] for f in folds)
        test_seconds = sum(f['test_seconds'] for f in folds)
        story.append(p(f'<b>{kind.capitalize()} recorded runtime:</b> selected training trajectories '
                       f'{train_seconds/60:.1f} min; validation {val_seconds/60:.1f} min; tests {test_seconds/60:.1f} min. '
                       'These totals exclude unselected learning-rate pilots, setup, checkpoint serialization '
                       'and interruptions.'))
    story += [PageBreak(), h('Learning curves')]
    drawings = []
    for key, label in (('train_loss', 'training loss'), ('validation_macro_f1', 'validation macro-F1')):
        drawings.append([curve_drawing([f['history'] for f in models[kind]['folds']], key,
                                       f'{kind.capitalize()}: {label}') for kind in MODELS])
    story += [Table(drawings, colWidths=[240,240]), Spacer(1,10),
              p('Curves show the selected learning-rate trajectory in each fold, including its pilot epochs. '
                'F1 uses a fixed set of eleven activities. The checkpoint maximizes validation macro-F1; '
                'ties use lower validation loss. Training loss is the sample-weighted batch cross-entropy '
                'observed during optimizer updates.'),
              p('<b>Historical context.</b> Earlier two-epoch results were inspected before this follow-up. '
                'They motivated checking the training budget. They are exploratory context and do not '
                'constitute an unseen confirmatory test or a controlled same-budget comparison.')]
    historical = [['Earlier two-epoch pipeline', 'Mean macro-F1', 'Sample SD'],
                  ['Baseline', f'{previous_baseline["mean_macro_f1"]:.4f}', f'{previous_baseline["sample_sd_macro_f1"]:.4f}']]
    if previous_vision is not None:
        historical.append(['Vision', f'{previous_vision["mean_macro_f1"]:.4f}',
                           f'{previous_vision["sample_sd_macro_f1"]:.4f}'])
    story += [table(historical, [250,115,115]), PageBreak(), h('Class-level results and research limits')]
    names = previous_baseline['pooled_metrics']['activity_names']
    story.append(table([['Activity', 'Baseline mean F1', 'Vision mean F1']] +
                       [[names[str(i+1)], f'{baseline["mean_per_class_f1"][i]:.4f}',
                         f'{vision["mean_per_class_f1"][i]:.4f}'] for i in range(CLASS_COUNT)], [260,110,110], 9))
    story.append(Spacer(1,10))
    for kind in MODELS:
        pooled = models[kind]['pooled_metrics']
        story.append(p(f'<b>Pooled {kind}:</b> {sum(pooled["per_class_support"])} held-out windows; '
                       f'accuracy {100*pooled["accuracy"]:.2f}%; macro-F1 {pooled["macro_f1"]:.4f}. '
                       'Pooling windows is a separate aggregation from the primary mean of subject-level F1.'))
    story += [p('<b>Verification.</b> Individual predictions independently reproduce each confusion matrix, '
                'accuracy and per-class F1. Held-out window keys and labels exactly match the original '
                'baseline protocol. Raw recording hashes, frozen source hashes, checkpoint hashes, '
                'validation-selected epochs and declared learning-rate candidates were checked.'),
              p('<b>Limits.</b> Five held-out subjects, one seed, overlapping windows and a previously '
                'observed test set. Reported SD measures variation across subjects and is not a confidence '
                'interval. Validation selection can overfit the validation participant. Batch sizes, '
                'learning rates and achieved stopping epochs can differ across pipelines. No hardware '
                'energy advantage is measured. Reaching the epoch cap does not establish convergence.'),
              p('<b>Analysis sources.</b> experiment.json, frozen_selections.json, per-fold learning curves, '
                'validation reports, test predictions and verified_batched_summary.json.')]
    def footer(canvas, document):
        canvas.setFont('Helvetica', 8)
        canvas.drawRightString(558, 24, str(document.page))
    SimpleDocTemplate(str(output/'MHEALTH_larger_budget_research_results.pdf'), pagesize=(612,792),
                      leftMargin=54, rightMargin=54, topMargin=40, bottomMargin=40,
                      title='MHEALTH larger-budget evaluation').build(story, onFirstPage=footer, onLaterPages=footer)


def finalize(root: Path, output: Path, raw_reference=None, previous_vision=None, create_pdf=True):
    verified, historical_baseline = verify(root, output, raw_reference)
    path = output/'verified_batched_summary.json'
    path.write_text(json.dumps(verified, indent=2, allow_nan=False))
    historical_vision = read_json(previous_vision) if previous_vision and Path(previous_vision).is_file() else None
    if create_pdf:
        write_pdf(output, verified, historical_baseline, historical_vision)
    b, v = (verified['models'][kind] for kind in MODELS)
    capped = sum(f['training']['stop_reason'] == 'budget_limit_not_proven_converged'
                 for model in verified['models'].values() for f in model['folds'])
    draft = (f'Subject: MHEALTH larger-budget follow-up results\n\nHi Abhishek,\n\n'
             f'I completed the larger-budget, batched follow-up using the same five held-out subjects. '
             f'Mean test macro-F1 was {b["mean_macro_f1"]:.4f} for the baseline '
             f'(sample SD {b["sample_sd_macro_f1"]:.4f}) and {v["mean_macro_f1"]:.4f} '
             f'for the three-stage vision pipeline (sample SD {v["sample_sd_macro_f1"]:.4f}).\n\n'
             f'The attached report includes measured GPU throughput, per-fold batch sizes and learning rates, '
             f'epoch/update counts, validation learning curves and stopping reasons. '
             f'{capped} of the ten model/fold runs reached the maximum epoch budget; '
             f'these runs are reported as budget-limited, without claiming convergence.\n\n'
             f'This remains a complete-pipeline comparison: input persistence and deeper-layer LIF thresholds '
             f'also differ. The earlier two-epoch test results had already been viewed; subsequent selection '
             f'used only training/validation data under the declared follow-up protocol.\n\n'
             f'I would appreciate your feedback on the learning curves and whether the training budget '
             f'is sufficient for interpreting this comparison.\n\nBest,\nSergey\n')
    (output/'email_to_Abhishek_DRAFT.txt').write_text(draft)
    print(json.dumps({'verified_models': list(verified['models']),
                      'baseline_mean_macro_f1': b['mean_macro_f1'], 'vision_mean_macro_f1': v['mean_macro_f1'],
                      'budget_capped_runs': capped, 'email_sent': False}), flush=True)
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--raw-reference', type=Path)
    parser.add_argument('--previous-vision', type=Path)
    args = parser.parse_args()
    previous_vision = args.previous_vision or args.root/'vision_reference.json'
    finalize(args.root, args.output, args.raw_reference, previous_vision)
