"""Tiny synthetic control-flow checks; no recordings, GPU use, or real SNN training."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('snntorch')

spec = importlib.util.spec_from_file_location('batched_runner', Path(__file__).parents[1]/'scripts/run_mhealth_batched.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 11)

    def cuda(self):
        return self  # The test substitutes a 44-parameter CPU toy, not a real SNN.

    def forward(self, frames, means):
        return self.linear(means), None


def dataset(subject, count):
    return SimpleNamespace(reports={subject: SimpleNamespace(source_sha256=f'raw{subject}')},
        windows=[SimpleNamespace(source_window_key=[subject, i*250, i*250+500, i%3+1],
                                 subject_id=subject, activity_id=i%3+1, class_index=i%3)
                 for i in range(count)])


def protocol():
    return {'seed': 0, 'max_epochs': 6, 'min_epochs': 4, 'patience': 2, 'min_delta': .001,
            'pilot_epochs': 2, 'checkpoint_every_windows': 2,
            'learning_rate_candidates': [.001, .0003],
            'folds': [{'number': i, 'validation': i+5, 'test': i} for i in range(1,6)]}


@pytest.fixture
def toy_environment(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(runner, 'build_model', lambda *args: Toy())
    monkeypatch.setattr(runner, 'clear_gpu', lambda: None)
    monkeypatch.setattr(runner, 'gpu_sync', lambda: None)
    monkeypatch.setattr(runner, 'rng_state', lambda: {'cpu': torch.get_rng_state(), 'cuda': []})
    monkeypatch.setattr(runner, 'restore_rng', lambda state: torch.set_rng_state(state['cpu']))
    def batch(windows, indices, kind):
        means = torch.tensor([[i/7., (i+1)/9., -.2] for i in indices])
        return torch.zeros(len(indices), 1), means, torch.tensor([windows[i].class_index for i in indices])
    monkeypatch.setattr(runner, 'make_batch', batch)
    # Constant validation represents a plateau; early stopping must still wait min_epochs.
    monkeypatch.setattr(runner, 'score', lambda *args, **kwargs:
                        {'metrics': {'macro_f1': .4, 'accuracy': .5}, 'loss': 1., 'seconds': .01})


def test_resume_is_identical_to_uninterrupted_and_counts_tail_batch(tmp_path, toy_environment):
    p = protocol(); config = {**p, 'batch_size': 2, 'checkpoint_steps': 25, 'learning_rate': .001}
    fingerprint = {'config': config, 'fingerprints': {'example': 'frozen'}}
    fold = runner.folds_from_settings(p)[0]
    fit, val = dataset(2, 5), dataset(6, 3)
    full = runner.fit_epochs(tmp_path/'full', 'baseline', fold, fit, val, config, fingerprint, 6, True)
    pilot = runner.fit_epochs(tmp_path/'resumed', 'baseline', fold, fit, val, config, fingerprint, 2, False)
    assert not pilot['training_complete'] and pilot['epoch'] == 3
    resumed = runner.fit_epochs(tmp_path/'resumed', 'baseline', fold, fit, val, config, fingerprint, 6, True)
    assert full['stop_reason'] == resumed['stop_reason'] == 'validation_early_stopping'
    assert len(resumed['history']) == 4
    assert resumed['optimizer_steps'] == 12  #5 examples / batch2 ->3 updates, for4epochs.
    for a,b in zip(full['history'],resumed['history']):
        for key in ('train_loss','train_accuracy','validation_macro_f1','cumulative_optimizer_steps'):
            assert a[key] == b[key]
    for key in full['model']:
        torch.testing.assert_close(full['model'][key], resumed['model'][key], rtol=0, atol=0)
    # A changed protocol must not silently reuse an Adam checkpoint.
    with pytest.raises(ValueError, match='differs'):
        runner.fit_epochs(tmp_path/'resumed', 'baseline', fold, fit, val, config,
                          {'config': {**config,'learning_rate': .1}}, 6, True)


def test_selected_pilot_is_continued_without_retraining_three_epochs(tmp_path, toy_environment, monkeypatch):
    p = protocol(); fold = runner.folds_from_settings(p)[0]
    seen = []
    def load(root, subjects):
        seen.append(tuple(subjects))
        if tuple(subjects) == fold.fit:
            return dataset(2,5)
        assert tuple(subjects) == (fold.validation,), 'Test data must never be loaded during fitting/LR selection'
        return dataset(fold.validation,3)
    monkeypatch.setattr(runner,'load_role',load)
    state = runner.fit_fold('baseline', fold, Path('unused'), tmp_path, p, {'source': 'frozen'},
                            {'batch_size': 2, 'checkpoint_steps': 25})
    assert state['optimizer_steps'] == 12 and len(state['history']) == 4
    directory = tmp_path/'baseline/fold_01'
    selection = runner.load_json(directory/'learning_rate_selection.json')
    assert selection['test_used'] is False and len(selection['candidates']) == 2
    selected_pilot = directory/'lr_pilots'/format(selection['chosen_learning_rate'],'.8g')/'last.pt'
    assert state['selected_pilot_sha256'] == runner.file_hash(selected_pilot)
    assert seen == [fold.fit, (fold.validation,)]


def test_checkpoint_snapshots_do_not_alias_live_parameters(tmp_path, toy_environment):
    model = Toy(); optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    state = {}
    runner.save_state(tmp_path/'last.pt',state,model,optimizer)
    old = {k:v.clone() for k,v in state['model'].items()}
    with torch.no_grad():
        for parameter in model.parameters():parameter.add_(10)
    for key in old:
        assert state['model'][key].device.type == 'cpu'
        torch.testing.assert_close(old[key],state['model'][key],rtol=0,atol=0)


def test_all_training_must_complete_before_first_test_read(tmp_path, toy_environment, monkeypatch):
    directory=tmp_path/'baseline/fold_01';directory.mkdir(parents=True)
    runner._save_torch(directory/'last.pt',{'training_complete': False})
    monkeypatch.setattr(runner,'load_role',lambda *args:pytest.fail('Held-out data was loaded too early'))
    with pytest.raises(ValueError,match='All models and all folds'):
        runner.freeze_and_evaluate(tmp_path,Path('unused'),protocol(),{'source':'frozen'}, {})


def test_epoch_cap_is_reported_as_budget_limit_not_convergence(tmp_path,toy_environment,monkeypatch):
    p={**protocol(),'patience':100,'max_epochs':3,'min_epochs':2}
    c={**p,'batch_size':3,'checkpoint_steps':None,'learning_rate':.001}
    fold=runner.folds_from_settings(p)[0]
    state=runner.fit_epochs(tmp_path,'vision',fold,dataset(2,5),dataset(6,3),c,{'config':c},3,True)
    assert state['training_complete']
    assert state['stop_reason']=='budget_limit_not_proven_converged'
    assert state['optimizer_steps']==6


def test_cleanup_releases_snntorch_global_neuron_registry(monkeypatch):
    import gc
    import weakref
    import snntorch
    neuron = snntorch.Leaky(beta=.9)
    reference = weakref.ref(neuron)
    del neuron
    gc.collect()
    assert reference() is not None  # Library registry retains the discarded trial.
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    runner.clear_gpu()
    assert reference() is None


def test_training_plan_uses_actual_counts_and_rejected_pilots(tmp_path,monkeypatch):
    p={**protocol(),'max_estimated_minimum_hours':6.}
    fold_counts={f.fit:100+f.number for f in runner.folds_from_settings(p)}
    seen=[]
    def load(root,subjects):
        seen.append(tuple(subjects))
        assert tuple(subjects) in fold_counts, 'Only actual requested fit splits may be loaded'
        return SimpleNamespace(windows=[None]*fold_counts[tuple(subjects)])
    monkeypatch.setattr(runner,'load_role',load)
    selected={'baseline':{'end_to_end_windows_per_second':2.,'batch_size':2,'checkpoint_steps':25},
              'vision':{'end_to_end_windows_per_second':1.,'batch_size':4,'checkpoint_steps':None}}
    plan=runner.training_plan(Path('unused'),tmp_path,p,selected,runner.MODELS)
    #5fitcounts sum515; effectiveepochs4+one rejectedcandidate*2=6.
    assert plan['estimated_minimum_training_only_seconds']==515*6*(1/2+1)
    assert len(plan['rows'])==10 and len(seen)==5
    assert not plan['performance_review_required'] and not plan['full_job_runtime_guaranteed']
    assert runner.load_json(tmp_path/'training_plan.json')==plan
    selected['vision']['end_to_end_windows_per_second']=.01
    blocked=runner.training_plan(Path('unused'),tmp_path,p,selected,('vision',),fold_number=3)
    assert len(blocked['rows'])==1 and blocked['rows'][0]['fit_windows']==103
    assert blocked['performance_review_required']


def test_slow_automatic_plan_stops_before_any_fitting(tmp_path,monkeypatch):
    import sys
    monkeypatch.setattr(sys,'argv',['runner','run','--data','unused','--output',str(tmp_path),
                                   '--max-estimated-minimum-hours','6'])
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda index:'Synthetic GPU')
    monkeypatch.setattr(runner,'benchmark',lambda *args:{
        'batch_size':1,'checkpoint_steps':25,'end_to_end_windows_per_second':.01})
    monkeypatch.setattr(runner,'load_role',lambda *args:SimpleNamespace(windows=[None]*1000))
    monkeypatch.setattr(runner,'fit_fold',lambda *args:pytest.fail('Slow plan must stop before fitting'))
    monkeypatch.setattr(runner,'freeze_and_evaluate',lambda *args:pytest.fail('Slow plan must not test'))
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code==23
    assert runner.load_json(tmp_path/'training_plan.json')['performance_review_required']


@pytest.mark.parametrize('value',['0','-1','nan','inf'])
def test_training_plan_limit_must_be_positive_finite_hours(value):
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):runner.positive_hours(value)
