"""Free-Colab GPU benchmark and validation-selected, larger-budget MHEALTH runs.

This is a NEW experiment, not an exact continuation of batch-one Adam training.
Frames remain three 224x224 planes and 300 time steps. Engineering-only profiling
uses fold1's training split, including subjects that are tests in other folds;
discarded model gradients are used only to measure runtime/memory. No held-out
accuracy/F1 chooses the batch size. Statistical learning-rate and checkpoint
selection uses each fold's own fit/validation splits. No dense dataset cache is
built: only the current uint8 batch is materialized on the host/GPU.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import snntorch as snn
import torch
import torch.nn.functional as F

from crossaxial_snn.datasets.mhealth_protocol import MHealthPreprocessingSpec, load_mhealth_protocol
from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity
from crossaxial_snn.mhealth_encoding import encode_mhealth_inputs
from crossaxial_snn.mhealth_losocv import _identity, _save_torch, folds_from_settings
from crossaxial_snn.mhealth_training import fixed_class_metrics
from crossaxial_snn.mhealth_vision import persistent_tip_frames

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('baseline', 'vision')


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths = [Path(__file__), *sorted((ROOT/'src/crossaxial_snn').rglob('*.py'))]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def gpu_sync():
    torch.cuda.synchronize()


def clear_gpu():
    # snnTorch1.0 keeps strong references to every instantiated neuron. Each
    # completed/OOM trial must release that registry after its model is gone,
    # otherwise membrane tensors survive between trials despite empty_cache().
    snn.SpikingNeuron.init()
    gc.collect()
    torch.cuda.empty_cache()


def build_model(kind, checkpoint_steps):
    if kind == 'vision':
        from crossaxial_snn.mhealth_vision_batched import MHealthSpikingVisionBatched
        return MHealthSpikingVisionBatched(lif_thresholds=(1., .25, .25),
                                         checkpoint_steps=checkpoint_steps,
                                         collect_spike_counts=False)
    from crossaxial_snn.mhealth_baseline_batched import MHealthBaselineBatched
    return MHealthBaselineBatched(checkpoint_steps=checkpoint_steps,
                                 collect_spike_counts=False)


def load_role(data_root, subjects):
    data = load_mhealth_protocol(data_root, subject_ids=tuple(subjects),
                                spec=MHealthPreprocessingSpec(30))
    if not data.windows or {w.subject_id for w in data.windows} != set(subjects):
        raise ValueError('Missing windows for an explicitly requested subject role')
    return data


def make_batch(windows, indices, kind, device='cuda'):
    """Preserve uint8 0/1 (baseline) or 0/1/2 (persistent tip) inputs exactly."""
    first = windows[indices[0]]
    steps = len(first.acceleration_g)
    frames = np.empty((len(indices), steps, 3, 1, 224, 224), dtype=np.uint8)
    means = np.empty((len(indices), 3), dtype=np.float32)
    labels = np.empty(len(indices), dtype=np.int64)
    for row, index in enumerate(indices):
        window = windows[index]
        if len(window.acceleration_g) != steps:
            raise ValueError('Unequal temporal lengths must not be padded silently')
        coordinates = radial_log_with_gravity(window.bandpass_g, window.lowpass_g)
        planes = persistent_tip_frames(coordinates) if kind == 'vision' else encode_mhealth_inputs(coordinates)
        frames[row] = np.stack(planes, axis=1)
        means[row] = window.acceleration_g.mean(axis=0)
        labels[row] = window.class_index
    return (torch.from_numpy(frames).to(device), torch.from_numpy(means).to(device),
            torch.from_numpy(labels).to(device))


def train_batch(model, optimizer, inputs):
    model.train()
    frames, means, labels = inputs
    optimizer.zero_grad(set_to_none=True)
    logits, _ = model(frames, means)
    loss = F.cross_entropy(logits, labels, reduction='mean')
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite training loss; previous checkpoint retained')
    loss.backward()
    checks = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    if not checks or not torch.stack(checks).all():
        raise RuntimeError('Nonfinite gradient; optimizer step rejected')
    optimizer.step()
    return float(loss.detach()), int((logits.detach().argmax(dim=1) == labels).sum()), len(labels)


@torch.inference_mode()
def score(model, windows, kind, batch_size, include_predictions=False):
    model.eval()
    rows = []
    total_loss = 0.
    started = time.perf_counter()
    for start in range(0, len(windows), batch_size):
        indices = list(range(start, min(start+batch_size, len(windows))))
        inputs = make_batch(windows, indices, kind)
        logits, _ = model(inputs[0], inputs[1])
        if not torch.isfinite(logits).all():
            raise RuntimeError('Nonfinite validation/test logits')
        total_loss += float(F.cross_entropy(logits, inputs[2], reduction='sum'))
        predictions = logits.argmax(dim=1).cpu().tolist()
        for index, prediction in zip(indices, predictions):
            window = windows[index]
            rows.append({'window_key': list(window.source_window_key),
                         'truth': window.activity_id, 'prediction': prediction+1})
        del inputs, logits
    gpu_sync()
    result = {'loss': total_loss/len(windows), 'metrics': fixed_class_metrics(
        [r['truth'] for r in rows], [r['prediction'] for r in rows]),
        'seconds': time.perf_counter()-started, 'windows': len(windows)}
    if include_predictions:
        result['predictions'] = rows
    return result


def benchmark(kind, data_root, output, protocol, fingerprints):
    path = output/'benchmarks'/f'{kind}.json'
    identity = {'protocol': protocol, 'fingerprints': fingerprints, 'model': kind}
    if path.exists():
        report = load_json(path)
        if report['identity'] != identity:
            raise ValueError('Existing benchmark belongs to a different declared experiment')
        return report['selected']
    fold = folds_from_settings(protocol)[0]
    fit = load_role(data_root, fold.fit)
    # Deterministic training-only windows span classes where possible.
    representatives = []
    for activity in range(1, 12):
        representatives.extend(i for i, w in enumerate(fit.windows) if w.activity_id == activity)
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    trials = []
    for chunk in (25, None):
        previous = None
        for batch_size in protocol['benchmark_batches']:
            if previous is not None and previous['peak_allocated_bytes']*2 > total_bytes*.88:
                break  # Avoid a predictable allocation failure instead of crashing the runtime.
            clear_gpu()
            model = optimizer = inputs = None
            try:
                torch.manual_seed(protocol['seed'])
                model = build_model(kind, chunk).cuda()
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                indices = [representatives[(j*97) % len(representatives)] for j in range(batch_size)]
                encoded_at = time.perf_counter()
                inputs = make_batch(fit.windows, indices, kind)
                gpu_sync()
                encode_seconds = time.perf_counter()-encoded_at
                torch.cuda.reset_peak_memory_stats()
                cold = time.perf_counter()
                train_batch(model, optimizer, inputs)
                gpu_sync()
                cold_seconds = time.perf_counter()-cold
                cold_peak = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(protocol['benchmark_timed_steps']):
                    gpu_sync()
                    started = time.perf_counter()
                    train_batch(model, optimizer, inputs)
                    gpu_sync()
                    times.append(time.perf_counter()-started)
                peak = max(cold_peak, torch.cuda.max_memory_allocated())
                previous = {'model': kind, 'batch_size': batch_size, 'checkpoint_steps': chunk,
                            'cold_train_batch_seconds': cold_seconds,
                            'warm_train_batch_seconds': times,
                            'median_train_seconds': statistics.median(times),
                            'encode_and_transfer_seconds': encode_seconds,
                            'end_to_end_windows_per_second': batch_size/(statistics.median(times)+encode_seconds),
                            'compute_windows_per_second': batch_size/statistics.median(times),
                            'peak_allocated_bytes': peak,
                            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                            'gpu_total_bytes': total_bytes, 'status': 'ok',
                            'precision': 'float32', 'measured_on_fit_subjects': list(fold.fit)}
                trials.append(previous)
                print('GPU_BENCHMARK:', json.dumps(previous), flush=True)
            except torch.OutOfMemoryError:
                trials.append({'model': kind, 'batch_size': batch_size,
                               'checkpoint_steps': chunk, 'status': 'cuda_oom'})
                print(f'GPU_BENCHMARK: {kind} batch{batch_size} checkpoint{chunk} OOM; retaining smaller safe trial.', flush=True)
                break
            finally:
                del inputs, optimizer, model
                clear_gpu()
            if previous['peak_allocated_bytes'] > total_bytes*.85:
                break
    safe = [t for t in trials if t['status'] == 'ok' and t['peak_allocated_bytes'] <= total_bytes*.85]
    if not safe:
        raise RuntimeError('No benchmark configuration left at least15%GPU memory headroom')
    selected = max(safe, key=lambda t: t['end_to_end_windows_per_second'])
    write_json(path, {'identity': identity, 'trials': trials, 'selected': selected,
                      'selection': 'Highest measured end-to-end throughput among configurations using <=85%GPU memory. Engineering-only profiling on fold1 training; no held-out accuracy/F1 used for selection. Discarded profiling models use training labels only for realistic gradients.'})
    print('GPU_BENCHMARK_READY:', kind, json.dumps(selected), flush=True)
    return selected


def positive_hours(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError('The training-plan limit must be positive finite hours')
    return parsed


def training_plan(data_root, output, protocol, selected_benchmarks, kinds, fold_number=None):
    """Gate a long job using its measured lower bound before any LR-pilot fitting.

    The bound includes min_epochs for the chosen LR plus pilot_epochs for every
    rejected LR. It excludes validation, testing, checkpoints, setup, and any
    training beyond min_epochs. Thus a bound above the limit is sufficient to
    stop; a bound below it is not a promise of full completion within the limit.
    """
    limit = positive_hours(protocol['max_estimated_minimum_hours'])
    folds = [f for f in folds_from_settings(protocol) if fold_number is None or f.number == fold_number]
    counts = {fold.number: len(load_role(data_root, fold.fit).windows) for fold in folds}
    rejected_pilot_epochs = (len(protocol['learning_rate_candidates'])-1)*protocol['pilot_epochs']
    effective_epochs = protocol['min_epochs']+rejected_pilot_epochs
    rows = []
    for kind in kinds:
        measured = selected_benchmarks[kind]
        throughput = measured['end_to_end_windows_per_second']
        if not math.isfinite(throughput) or throughput <= 0:
            raise ValueError('Selected benchmark has no positive finite measured throughput')
        for fold in folds:
            rows.append({'model': kind, 'fold': fold.number, 'fit_windows': counts[fold.number],
                         'batch_size': measured['batch_size'],
                         'checkpoint_steps': measured['checkpoint_steps'],
                         'measured_end_to_end_windows_per_second': throughput,
                         'chosen_lr_minimum_epochs': protocol['min_epochs'],
                         'extra_rejected_lr_pilot_epochs': rejected_pilot_epochs,
                         'effective_training_epochs': effective_epochs,
                         'estimated_training_only_seconds': counts[fold.number]*effective_epochs/throughput})
    seconds = sum(row['estimated_training_only_seconds'] for row in rows)
    plan = {'rows': rows, 'estimated_minimum_training_only_seconds': seconds,
            'estimated_minimum_training_only_hours': seconds/3600.,
            'max_estimated_minimum_hours': limit,
            'scope': 'Lower-bound estimate for a fresh run: measured encoding+transfer+training throughput times actual requested fit-window counts; chosen LR min_epochs plus rejected LR pilots. Validation/tests/checkpoints/setup and epochs beyond min_epochs excluded.',
            'performance_review_required': seconds > limit*3600.,
            'full_job_runtime_guaranteed': False}
    write_json(output/'training_plan.json', plan)
    print('TRAINING_PLAN:', json.dumps(plan), flush=True)
    return plan


def rng_state():
    return {'cpu': torch.get_rng_state(), 'cuda': [s.cpu() for s in torch.cuda.get_rng_state_all()]}


def restore_rng(state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])


def detached_cpu_copy(value):
    """Returned checkpoint state must not retain a previous CUDA model/optimizer."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: detached_cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detached_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detached_cpu_copy(item) for item in value)
    return value


def save_state(path, state, model, optimizer):
    state['model'] = detached_cpu_copy(model.state_dict())
    state['optimizer'] = detached_cpu_copy(optimizer.state_dict())
    state['rng'] = rng_state()
    _save_torch(path, state)


def fit_epochs(directory, kind, fold, fit_data, validation_data, config, fingerprint,
               limit_epochs, early_stopping):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'last.pt'
    identity = {'fit': _identity(fit_data), 'validation': _identity(validation_data)}
    # Same seed0 initialization convention as the original per-fold runners;
    # each fold is a fresh model and LR candidates start from identical weights.
    torch.manual_seed(config['seed'])
    model = build_model(kind, config['checkpoint_steps']).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['fingerprint'] != fingerprint or state['data_identity'] != identity:
            raise ValueError('Saved training state differs from source/data/protocol')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'])
    else:
        state = {'fingerprint': fingerprint, 'data_identity': identity, 'epoch': 1,
                 'next_position': 0, 'history': [], 'best': None, 'patience_best': -1.,
                 'bad_epochs': 0, 'training_complete': False, 'stop_reason': None,
                 'epoch_loss_sum': 0., 'epoch_correct': 0, 'epoch_windows': 0,
                 'epoch_training_seconds': 0., 'optimizer_steps': 0,
                 'epoch_optimizer_steps': 0}
    if state['training_complete']:
        del optimizer, model
        clear_gpu()
        return state
    state['stop_reason'] = None
    batch_size = config['batch_size']
    while state['epoch'] <= limit_epochs:
        epoch = state['epoch']
        order = torch.randperm(len(fit_data.windows), generator=torch.Generator().manual_seed(
            config['seed']+1000*fold.number+epoch)).tolist()
        print(f'TRAINING {kind} fold{fold.number} epoch{epoch}/{config["max_epochs"]} '
              f'saved{state["next_position"]}/{len(order)} batch{batch_size} lr{config["learning_rate"]}', flush=True)
        for start in range(state['next_position'], len(order), batch_size):
            batch_at = time.perf_counter()
            inputs = make_batch(fit_data.windows, order[start:start+batch_size], kind)
            loss, correct, count = train_batch(model, optimizer, inputs)
            del inputs
            state['next_position'] = start+count
            state['epoch_loss_sum'] += loss*count
            state['epoch_correct'] += correct
            state['epoch_windows'] += count
            state['optimizer_steps'] += 1
            state['epoch_optimizer_steps'] += 1
            state['epoch_training_seconds'] += time.perf_counter()-batch_at
            previous = start//config['checkpoint_every_windows']
            current = state['next_position']//config['checkpoint_every_windows']
            if current > previous or state['next_position'] == len(order):
                save_state(path, state, model, optimizer)
            if (start//batch_size+1) % 10 == 0:
                print(f'PROGRESS {kind} fold{fold.number} epoch{epoch}: '
                      f'{state["next_position"]}/{len(order)}, mean_loss{state["epoch_loss_sum"]/state["epoch_windows"]:.5f}', flush=True)
        validation = score(model, validation_data.windows, kind, batch_size)
        value = validation['metrics']['macro_f1']
        row = {'epoch': epoch, 'learning_rate': config['learning_rate'],
               'train_loss': state['epoch_loss_sum']/state['epoch_windows'],
               'train_accuracy': state['epoch_correct']/state['epoch_windows'],
               'optimizer_steps': state['epoch_optimizer_steps'],
               'cumulative_optimizer_steps': state['optimizer_steps'],
               'training_seconds': state['epoch_training_seconds'],
               'validation_loss': validation['loss'], 'validation_macro_f1': value,
               'validation_accuracy': validation['metrics']['accuracy'],
               'validation_seconds': validation['seconds']}
        state['history'].append(row)
        if state['best'] is None or (value, -validation['loss']) > (state['best']['macro_f1'], -state['best']['loss']):
            state['best'] = {'epoch': epoch, 'macro_f1': value, 'loss': validation['loss'],
                             'model': {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}}
        if value > state['patience_best'] + config['min_delta']:
            state['patience_best'] = value
            state['bad_epochs'] = 0
        else:
            state['bad_epochs'] += 1
        state.update(epoch=epoch+1, next_position=0, epoch_loss_sum=0., epoch_correct=0,
                     epoch_windows=0, epoch_training_seconds=0., epoch_optimizer_steps=0)
        if early_stopping and epoch >= config['min_epochs'] and state['bad_epochs'] >= config['patience']:
            state['training_complete'] = True
            state['stop_reason'] = 'validation_early_stopping'
        elif early_stopping and epoch >= config['max_epochs']:
            state['training_complete'] = True
            state['stop_reason'] = 'budget_limit_not_proven_converged'
        elif not early_stopping and epoch >= limit_epochs:
            state['stop_reason'] = 'learning_rate_pilot_complete'
        save_state(path, state, model, optimizer)
        write_json(directory/'learning_curves.json', {'history': state['history'],
            'best_epoch': state['best']['epoch'], 'stop_reason': state['stop_reason'],
            'training_complete': state['training_complete']})
        print('EPOCH_RESULT:', kind, fold.number, json.dumps(row), state['stop_reason'], flush=True)
        print(f'BACKUP_BOUNDARY: {kind} fold{fold.number} epoch{epoch}', flush=True)
        if state['training_complete']:
            break
    del optimizer, model
    clear_gpu()
    return state


def fit_fold(kind, fold, data_root, output, protocol, fingerprints, benchmark_config):
    directory = output/kind/fold.directory
    selection_path = directory/'learning_rate_selection.json'
    fit_data = load_role(data_root, fold.fit)
    validation = load_role(data_root, (fold.validation,))
    base = {**protocol, 'batch_size': benchmark_config['batch_size'],
            'checkpoint_steps': benchmark_config['checkpoint_steps'], 'model': kind}
    identity = {'config': base, 'fingerprints': fingerprints}
    candidates = []
    if selection_path.exists():
        selection = load_json(selection_path)
        if selection['identity'] != identity:
            raise ValueError('Existing LR selection differs from declared protocol')
        chosen_lr = selection['chosen_learning_rate']
    else:
        for lr in protocol['learning_rate_candidates']:
            config = {**base, 'learning_rate': lr}
            fingerprint = {'config': config, 'fingerprints': fingerprints}
            trial_dir = directory/'lr_pilots'/format(lr, '.8g')
            state = fit_epochs(trial_dir, kind, fold, fit_data, validation, config, fingerprint,
                               protocol['pilot_epochs'], early_stopping=False)
            candidates.append({'learning_rate': lr, 'best_validation_macro_f1': state['best']['macro_f1'],
                               'best_validation_loss': state['best']['loss'],
                               'best_epoch': state['best']['epoch'],
                               'last_checkpoint_sha256': file_hash(trial_dir/'last.pt')})
        chosen = max(candidates, key=lambda r: (r['best_validation_macro_f1'], -r['best_validation_loss']))
        chosen_lr = chosen['learning_rate']
        selection = {'identity': identity, 'fold': fold.number, 'model': kind,
                     'chosen_learning_rate': chosen_lr, 'candidates': candidates,
                     'criterion': f'Highest validation macro-F1 during {protocol["pilot_epochs"]}-epoch per-fold pilot; tie: lower validation loss.',
                     'test_used': False}
        write_json(selection_path, selection)
    config = {**base, 'learning_rate': chosen_lr}
    fingerprint = {'config': config, 'fingerprints': fingerprints}
    if not (directory/'last.pt').exists():
        trial_path = directory/'lr_pilots'/format(chosen_lr, '.8g')/'last.pt'
        selected_candidate = next(row for row in selection['candidates'] if row['learning_rate'] == chosen_lr)
        if file_hash(trial_path) != selected_candidate['last_checkpoint_sha256']:
            raise ValueError('Chosen pilot checkpoint changed after validation-based LR selection')
        parent = torch.load(trial_path, map_location='cpu', weights_only=True)
        if parent['fingerprint'] != fingerprint or parent['epoch'] != protocol['pilot_epochs']+1:
            raise ValueError('Selected pilot cannot be continued under the same protocol')
        parent['selected_pilot_sha256'] = file_hash(trial_path)
        _save_torch(directory/'last.pt', parent)
    state = fit_epochs(directory, kind, fold, fit_data, validation, config, fingerprint,
                       protocol['max_epochs'], early_stopping=True)
    write_json(directory/'validation.json', {'fold': fold.number, 'model': kind,
        'history': state['history'], 'best_epoch': state['best']['epoch'],
        'best_validation_macro_f1': state['best']['macro_f1'],
        'stop_reason': state['stop_reason'], 'training_complete': state['training_complete'],
        'data_identity': state['data_identity'], 'learning_rate_selection': selection})
    return state


def freeze_and_evaluate(output, data_root, protocol, fingerprints, selected_benchmarks):
    all_selected = []
    for kind in MODELS:
        for fold in folds_from_settings(protocol):
            directory = output/kind/fold.directory
            checkpoint = directory/'last.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if not state['training_complete'] or state['fingerprint']['fingerprints'] != fingerprints:
                raise ValueError('All models and all folds must finish before any held-out test')
            selection = load_json(directory/'learning_rate_selection.json')
            expected_config = {**protocol, 'batch_size': selected_benchmarks[kind]['batch_size'],
                               'checkpoint_steps': selected_benchmarks[kind]['checkpoint_steps'],
                               'model': kind, 'learning_rate': selection['chosen_learning_rate']}
            if state['fingerprint']['config'] != expected_config:
                raise ValueError('Completed checkpoint differs from selected batch/model/full protocol')
            if state['fingerprint']['config']['learning_rate'] != selection['chosen_learning_rate']:
                raise ValueError('Checkpoint learning rate differs from validation selection')
            all_selected.append({'model': kind, 'fold': fold.number, 'test_subject': fold.test,
                                 'selected_epoch': state['best']['epoch'],
                                 'validation_macro_f1': state['best']['macro_f1'],
                                 'checkpoint_sha256': file_hash(checkpoint),
                                 'stop_reason': state['stop_reason']})
    frozen = {'selections': all_selected, 'test_feedback_used_for_selection': False,
              'caution': 'Earlier two-epoch exploratory results were already viewed; these later runs are a predeclared follow-up, not a newly unseen test set.'}
    frozen_path = output/'frozen_selections.json'
    if frozen_path.exists() and load_json(frozen_path) != frozen:
        raise ValueError('Frozen selections changed; refusing test reuse with changed models')
    write_json(frozen_path, frozen)
    for kind in MODELS:
        reports = []
        for fold in folds_from_settings(protocol):
            selection = next(s for s in all_selected if s['model'] == kind and s['fold'] == fold.number)
            directory = output/kind/fold.directory
            report_path = directory/'test.json'
            if report_path.exists():
                report = load_json(report_path)
                if report['selection'] != selection:
                    raise ValueError('Existing test belongs to different frozen weights')
            else:
                state = torch.load(directory/'last.pt', map_location='cpu', weights_only=True)
                config = state['fingerprint']['config']
                model = build_model(kind, config['checkpoint_steps']).cuda()
                model.load_state_dict(state['best']['model'])
                test = load_role(data_root, (fold.test,))
                result = score(model, test.windows, kind, config['batch_size'], include_predictions=True)
                report = {'selection': selection, 'metrics': result['metrics'],
                          'loss': result['loss'], 'predictions': result['predictions'],
                          'data_identity': _identity(test), 'seconds': result['seconds'],
                          'training': {'batch_size': config['batch_size'],
                                       'checkpoint_steps': config['checkpoint_steps'],
                                       'learning_rate': config['learning_rate'],
                                       'epochs_completed': len(state['history']),
                                       'optimizer_steps': state['optimizer_steps'],
                                       'stop_reason': state['stop_reason'],
                                       'runtime_seconds': sum(row['training_seconds']+row['validation_seconds'] for row in state['history']),
                                       'runtime_scope': 'Chosen candidate training+encoding+validation; checkpoint writes and rejected LR pilots excluded.'}}
                write_json(report_path, report)
                del model
                clear_gpu()
            reports.append(report)
            print('TEST_RESULT:', kind, fold.number, report['metrics']['macro_f1'], flush=True)
            print(f'BACKUP_BOUNDARY: {kind} testfold{fold.number}', flush=True)
        scores = [r['metrics']['macro_f1'] for r in reports]
        write_json(output/kind/'summary.json', {'model': kind, 'folds': reports,
            'mean_macro_f1': statistics.mean(scores), 'sample_sd_macro_f1': statistics.stdev(scores)})
    print('LARGER_BUDGET_ALL_TRAINING_AND_ALL_TESTS_COMPLETED.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('benchmark', 'fit', 'test', 'run'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=(*MODELS, 'both'), default='both')
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    parser.add_argument('--max-epochs', type=int, default=30)
    parser.add_argument('--min-epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--min-delta', type=float, default=.001)
    parser.add_argument('--pilot-epochs', type=int, default=3)
    parser.add_argument('--learning-rates', type=float, nargs='+', default=[.001, .0003])
    parser.add_argument('--benchmark-batches', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    parser.add_argument('--benchmark-timed-steps', type=int, default=2)
    parser.add_argument('--max-estimated-minimum-hours', type=positive_hours, default=6.)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Google CUDA runtime required. This runner never trains on the Mac/CPU.')
    if args.mode in ('run', 'test') and (args.model != 'both' or args.fold is not None):
        parser.error('run/test require both models and all folds so every selection freezes before any test')
    if not 1 <= args.pilot_epochs <= args.min_epochs <= args.max_epochs or args.patience < 1:
        parser.error('Require1<=pilot_epochs<=min_epochs<=max_epochs and positivepatience')
    if not math.isfinite(args.min_delta) or args.min_delta < 0 or any(not math.isfinite(v) or v <= 0 for v in args.learning_rates):
        parser.error('Invalid learning rate or validation improvement threshold')
    if args.benchmark_batches != sorted(set(args.benchmark_batches)) or args.benchmark_batches[0] < 1:
        parser.error('Benchmark batch sizes must be positive, distinct and ascending')
    if args.benchmark_timed_steps < 2:
        parser.error('At least2timedbenchmarksteps required')
    settings = load_json(ROOT/'configs/mhealth/losocv_5fold_v1.json')
    protocol = {'protocol': 'mhealth_batched_larger_budget_v1', 'seed': 0,
        'sample_rate_hz': 30, 'window_steps': 300, 'image_size': 224,
        'planes': ['XY','YZ','XZ'], 'folds': settings['folds'],
        'max_epochs': args.max_epochs, 'min_epochs': args.min_epochs,
        'patience': args.patience, 'min_delta': args.min_delta,
        'pilot_epochs': args.pilot_epochs, 'learning_rate_candidates': args.learning_rates,
        'benchmark_batches': args.benchmark_batches,
        'benchmark_timed_steps': args.benchmark_timed_steps,
        'max_estimated_minimum_hours': args.max_estimated_minimum_hours,
        'checkpoint_every_windows': 25, 'precision': 'float32',
        'optimizer': 'Adam', 'learning_rate_schedule': 'constant after per-fold validation selection',
        'early_stopping': 'No validation macro-F1 improvement >min_delta for patience epochs after min_epochs; maximum cap is budget-limited, not proof of convergence.',
        'comparison_scope': 'Complete pipelines: original nonpersistentbaseline vs persistent-tipvision; encoder and deeperLIFthresholds also differ.',
        'batch_selection_scope': 'Engineering-only profiling on fold1 training, which includes other folds test subjects; profiling models discarded and no held-out accuracy/F1 used for batch selection.',
        'test_role': 'All10model/foldselections frozen before first newheldouttest. Previous exploratorytestresults alreadyknown.'}
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fingerprints = {'source_sha256': source_hashes(), 'versions': {n: str(version(n)) for n in ('torch','numpy','scipy','snntorch')},
                    'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(0)}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'run.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The same larger-budget run is already active') from exc
        manifest = {'protocol': protocol, 'fingerprints': fingerprints}
        manifest_path = args.output/'experiment.json'
        if manifest_path.exists() and load_json(manifest_path) != manifest:
            raise ValueError('Outputdirectorybelongs to differentexperiment/software/GPU. Preserveit and usea newdirectory.')
        write_json(manifest_path, manifest)
        kinds = MODELS if args.model == 'both' else (args.model,)
        selected = {}
        for kind in kinds:
            selected[kind] = benchmark(kind, args.data, args.output, protocol, fingerprints)
        if args.mode == 'benchmark':
            return
        if args.mode in ('fit', 'run'):
            plan = training_plan(args.data, args.output, protocol, selected, kinds, args.fold)
            if plan['performance_review_required']:
                print('PERFORMANCE_REVIEW_REQUIRED: even the training-only minimum-budget estimate exceeds '
                      f'{args.max_estimated_minimum_hours:g} hours. No LR-pilot or long fitting was started; '
                      'benchmarks and training_plan.json are preserved. Validation/tests/setup would add time.', flush=True)
                raise SystemExit(23)
            for kind in kinds:
                for fold in folds_from_settings(protocol):
                    if args.fold is None or fold.number == args.fold:
                        fit_fold(kind, fold, args.data, args.output, protocol, fingerprints, selected[kind])
        if args.mode in ('test', 'run'):
            freeze_and_evaluate(args.output, args.data, protocol, fingerprints, selected)


if __name__ == '__main__':
    main()
