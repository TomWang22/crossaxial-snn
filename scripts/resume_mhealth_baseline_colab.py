"""Resume the frozen baseline on a Google Colab CPU and preserve its reports."""

import json
import platform
from pathlib import Path
from shutil import make_archive

from crossaxial_snn import mhealth_losocv as baseline


def run(queue_root: Path) -> None:
    output = queue_root / 'outputs/mhealth/experiments/mhealth_losocv_5fold_v1/baseline30'
    saved = json.loads((output / 'protocol.json').read_text())
    installed_version = baseline.version
    installed_torch = installed_version('torch')
    # The official Linux CPU wheel adds a local build label to the same release.
    if installed_torch == saved['versions']['torch'] + '+cpu':
        baseline.version = lambda name: (
            installed_torch.removesuffix('+cpu') if name == 'torch' else installed_version(name)
        )
    _, folds, fingerprint = baseline.read_settings()
    if saved != fingerprint:
        differences = [key for key in saved if saved[key] != fingerprint.get(key)]
        raise ValueError(f'Baseline fingerprint differs in {differences}. Checkpoints were not changed.')

    provenance = {
        'platform': platform.platform(),
        'python': platform.python_version(),
        'packages': {name: installed_version(name) for name in saved['versions']},
        'experiment': 'baseline30',
    }
    baseline._save_report(output / 'colab_environment.json', provenance)
    print('Verified saved protocol, source hashes, and dependency releases.', flush=True)

    for fold in folds:
        last = output / fold.directory / 'last.pt'
        if last.is_file():
            state = baseline._read_torch(last)
            print(f"Fold {fold.number} checkpoint: epoch {state['epoch']}, "
                  f"{state['fit_steps']} fit windows saved.", flush=True)
        report_path = output / fold.directory / 'validation.json'
        if not report_path.is_file() or not (output / fold.directory / 'best.pt').is_file():
            report_path = baseline.run_experiment('baseline30', fold_number=fold.number)
        report = json.loads(report_path.read_text())
        print(f"Fold {fold.number} validation macro-F1: "
              f"{report['best_validation_macro_f1']:.6f} (epoch {report['best_epoch']})", flush=True)

    summary_path = baseline.run_experiment('baseline30')
    summary = json.loads(summary_path.read_text())
    print('BASELINE SUMMARY JSON:', json.dumps(summary, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    results = root / 'outputs/mhealth/experiments/mhealth_losocv_5fold_v1/baseline30'
    try:
        run(root)
    finally:
        archive = make_archive('/content/MHEALTH_baseline30_results', 'zip', root_dir=results)
        print('Baseline results and checkpoints:', archive, flush=True)
