"""Marker/input and scientific-integrity checks; no real model training."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
import run_mhealth_marker_ablation as marker

fixture_spec = importlib.util.spec_from_file_location(
    'marker_control_fixture', Path(__file__).with_name('test_finalize_mhealth_batched.py'))
fixtures = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(fixtures)


def test_adapter_changes_spatial_marker_preserving_mean_label_and_empty_steps(monkeypatch):
    coordinates = np.array([[0., 0., 0.], [.2, .1, -.1], [.2, .1, -.1], [.3, .3, .3]], dtype=np.float32)
    window = SimpleNamespace(acceleration_g=coordinates, bandpass_g=coordinates,
                             lowpass_g=np.zeros_like(coordinates), class_index=7)
    monkeypatch.setattr(marker.engine, 'radial_log_with_gravity', lambda band, low: coordinates)
    small = marker.engine.make_batch([window], [0], 'baseline', device='cpu')
    large = marker.make_marker_batch([window], [0], 'baseline', device='cpu')
    assert small[0].shape == large[0].shape == (1, 4, 3, 1, 224, 224)
    assert small[0].dtype == large[0].dtype == torch.uint8
    assert torch.all(small[0] <= large[0])
    assert torch.count_nonzero(large[0]) > torch.count_nonzero(small[0])
    assert torch.equal(small[0].any(dim=(-1,-2)), large[0].any(dim=(-1,-2)))
    assert not torch.count_nonzero(large[0][:,2])  # Stationary step stays empty in both arms.
    torch.testing.assert_close(small[1],large[1],rtol=0,atol=0)
    assert small[2].item() == large[2].item() == 7
    with pytest.raises(ValueError, match='baseline architecture'):
        marker.make_marker_batch([window], [0], 'vision', device='cpu')


def matched_fixture(root, monkeypatch):
    root, control = fixtures.build_fixture(root)
    # Add the update records carried by the real immutable control.
    for i in range(1,6):
        path=control/'baseline'/f'fold_{i:02d}'/'last.pt'
        state=torch.load(path,weights_only=True)
        state['optimizer_steps']=40
        for row in state['history']:
            row.update(optimizer_steps=4,cumulative_optimizer_steps=4*row['epoch'],learning_rate=.001)
        torch.save(state,path)
        selected=json.loads((control/'frozen_selections.json').read_text())
        item=next(r for r in selected['selections'] if r['model']=='baseline' and r['fold']==i)
        item['checkpoint_sha256']=sha256(path.read_bytes()).hexdigest()
        fixtures.write(control/'frozen_selections.json',selected)
        report=json.loads((path.parent/'test.json').read_text());report['selection']=item
        fixtures.write(path.parent/'test.json',report)
    reference={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest()
               for p in root.rglob('*') if p.is_file()}
    fixtures.write(root/'marker_reference_manifest.json',{'files_sha256':reference})
    monkeypatch.setattr(marker,'ROOT',root)
    manifest=marker.make_manifest(control)
    output=root/'SYNTHETIC_MARKER_FIXTURE';output.mkdir()
    fixtures.write(output/'experiment.json',manifest)
    for plan in manifest['fold_plan']:
        name=f'fold_{plan["fold"]:02d}'
        state=torch.load(control/'baseline'/name/'last.pt',weights_only=True)
        state['fingerprint']={'config':marker.fold_config(plan),'marker_experiment':manifest}
        state['stop_reason']=marker.STOP
        directory=output/name;directory.mkdir()
        torch.save(state,directory/'last.pt')
        old=json.loads((control/'baseline'/name/'test.json').read_text())
        fixtures.write(directory/'test.json',old)
    frozen=marker.frozen_selections(output,manifest)
    fixtures.write(output/'frozen_selections.json',frozen)
    for item in frozen['selections']:
        path=output/f'fold_{item["fold"]:02d}'/'test.json'
        report=json.loads(path.read_text());report['selection']=item
        fixtures.write(path,report)
    return control,output,manifest


def test_five_completed_matched_arms_verify(tmp_path,monkeypatch):
    control,output,_=matched_fixture(tmp_path,monkeypatch)
    result=marker.verify(output,control)
    assert len(result['folds'])==5
    assert result['paired_mean_difference']==0
    assert not (output/'verified_marker_summary.json').exists()


def test_changed_control_file_rejected_before_new_training(tmp_path,monkeypatch):
    control,_,_=matched_fixture(tmp_path,monkeypatch)
    path=control/'baseline/fold_01/test.json'
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='Frozen reference file changed'):
        marker.make_manifest(control)


def test_all_fits_must_complete_before_any_test_data_is_read(tmp_path,monkeypatch):
    _,output,manifest=matched_fixture(tmp_path,monkeypatch)
    path=output/'fold_05/last.pt';state=torch.load(path,weights_only=True)
    state['training_complete']=False;torch.save(state,path)
    monkeypatch.setattr(marker.engine,'load_role',lambda *args:pytest.fail('Test participant read too soon'))
    with pytest.raises(ValueError,match='All five matched fits'):
        marker.test_all(Path('unused'),output,manifest)


@pytest.mark.parametrize('corruption',['prediction','windows','updates','setting'])
def test_corrupted_marker_comparison_is_rejected(tmp_path,monkeypatch,corruption):
    control,output,manifest=matched_fixture(tmp_path,monkeypatch)
    if corruption in ('prediction','windows'):
        path=output/'fold_01/test.json';r=json.loads(path.read_text())
        if corruption=='prediction':r['predictions'][0]['prediction']=2
        else:r['predictions'][0]['window_key'][1]+=1
        fixtures.write(path,r)
    else:
        path=output/'fold_01/last.pt';state=torch.load(path,weights_only=True)
        if corruption=='updates':state['optimizer_steps']+=1
        else:state['fingerprint']['config']['marker_size']=1
        torch.save(state,path)
        if corruption=='updates':
            frozen=marker.frozen_selections(output,manifest)
            fixtures.write(output/'frozen_selections.json',frozen)
            report=json.loads((output/'fold_01/test.json').read_text())
            report['selection']=frozen['selections'][0]
            fixtures.write(output/'fold_01/test.json',report)
    with pytest.raises(ValueError):marker.verify(output,control)
