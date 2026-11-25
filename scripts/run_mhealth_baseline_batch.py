"""Resume baseline30 in Google Cloud Batch with Cloud Storage checkpoints."""

from functools import wraps
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj, make_archive
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlretrieve
from zipfile import ZipFile
import os

from google.cloud import storage

from crossaxial_snn import mhealth_losocv as baseline
from resume_mhealth_baseline_colab import run


def download_recordings(workspace: Path) -> None:
    raw = workspace / 'data/raw/mhealth'
    raw.mkdir(parents=True, exist_ok=True)
    names = {f'mHealth_subject{subject}.log' for subject in range(1, 11)}
    archive = workspace / 'mhealth-data.zip'
    urlretrieve('https://archive.ics.uci.edu/static/public/319/mhealth%2Bdataset.zip', archive)
    with ZipFile(archive) as zipped:
        members = {Path(name).name: name for name in zipped.namelist()
                   if Path(name).name in names}
        if members.keys() != names:
            raise ValueError('The UCI dataset must contain ten subject recordings.')
        for name, member in members.items():
            with zipped.open(member) as source, (raw / name).open('wb') as target:
                copyfileobj(source, target)


def run_with_backups(workspace: Path, bucket: storage.Bucket, prefix: str) -> None:
    output = workspace / 'outputs/mhealth/experiments/mhealth_losocv_5fold_v1/baseline30'
    checkpoint = bucket.blob(f'{prefix}/checkpoint.zip')
    result = bucket.blob(f'{prefix}/MHEALTH_baseline30_results.zip')
    with TemporaryDirectory() as temp:
        archive_base = str(Path(temp) / 'baseline30')
        if checkpoint.exists():
            checkpoint.download_to_filename(f'{archive_base}.zip')
            with ZipFile(f'{archive_base}.zip') as saved:
                saved.extractall(output)
            print('Restored the latest Cloud Storage checkpoint.', flush=True)

        last_saved = 0.0

        def publish(destination: storage.Blob = checkpoint) -> None:
            nonlocal last_saved
            filename = make_archive(archive_base, 'zip', root_dir=output)
            destination.upload_from_filename(filename, content_type='application/zip', timeout=60)
            last_saved = monotonic()
            print(f'Saved gs://{bucket.name}/{destination.name}', flush=True)

        def persist_after(save, *, force=False):
            @wraps(save)
            def wrapped(path, *args, **kwargs):
                value = save(path, *args, **kwargs)
                if (path.name in {'test.json', 'validation.json', 'last.pt'} or force) and (
                    force or monotonic() - last_saved >= 120
                ):
                    publish()
                return value
            return wrapped

        publish()
        uploaded = checkpoint.download_as_bytes(timeout=60)
        local = Path(f'{archive_base}.zip').read_bytes()
        if sha256(uploaded).digest() != sha256(local).digest():
            raise RuntimeError('Cloud Storage checkpoint verification failed.')
        download_recordings(workspace)
        # The underlying runner writes complete, atomically replaced local checkpoint files.
        # A Cloud Storage object is replaced only after the new upload completes.
        baseline._save_training = persist_after(baseline._save_training)
        baseline._save_report = persist_after(baseline._save_report)
        baseline._publish_best = persist_after(baseline._publish_best, force=True)
        run(workspace)
        publish(result)
        bucket.blob(f'{prefix}/summary.json').upload_from_filename(
            str(output / 'summary.json'), content_type='application/json', timeout=60
        )


if __name__ == '__main__':
    client = storage.Client()
    run_with_backups(Path(__file__).resolve().parent,
                     client.bucket(os.environ['MHEALTH_BUCKET']), os.environ['MHEALTH_PREFIX'])
