"""Package a Google-only marker comparison with the immutable baseline control.

This builder reads saved results and packages source/checkpoints. It never
trains a model, downloads data, or connects to Google.
"""
from __future__ import annotations

import argparse
import ast
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


LAUNCH = r'''
from base64 import b64encode, b64decode
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from subprocess import Popen, PIPE, STDOUT, run
from threading import Thread
from time import monotonic
from urllib.request import urlretrieve
from zipfile import ZipFile, ZIP_DEFLATED
import json, os, shutil, sys
from IPython.display import HTML, display
import torch

if not torch.cuda.is_available():
    raise RuntimeError('Google CUDA required; no Mac/CPU fallback and no training started.')
workspace=Path('/content/mhealth_marker_v1')
workspace.mkdir(exist_ok=True)
# EMBEDDED_MARKER_BUNDLE
with ZipFile(BytesIO(payload)) as z:
    reviewed=json.loads(z.read('bundle_manifest.json'))
    for name in z.namelist():
        target=workspace/name
        if not target.resolve().is_relative_to(workspace.resolve()):
            raise ValueError('Unsafe source archive path')
        if target.exists():
            if name in reviewed['source_sha256'] or name=='bundle_manifest.json':
                if target.read_bytes()!=z.read(name):
                    raise ValueError('Frozen marker source/reference differs: '+name)
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(name))
del payload
run([sys.executable,'-m','pip','install','--quiet','snntorch==1.0.0',
     'numpy==2.4.6','scipy==1.16.3','reportlab','matplotlib'],check=True)
print('GOOGLE GPU:',torch.cuda.get_device_name(0),flush=True)
manifest=json.loads((workspace/'bundle_manifest.json').read_text())
for name,digest in manifest['source_sha256'].items():
    if sha256((workspace/name).read_bytes()).hexdigest()!=digest:
        raise ValueError('Frozen marker file differs: '+name)
raw=workspace/'data/raw/mhealth'
raw.mkdir(parents=True,exist_ok=True)
if len(list(raw.glob('mHealth_subject*.log')))!=10:
    dataset_zip=workspace/'public_uci_mhealth.zip'
    print('Restoring public UCI recordings on Google.',flush=True)
    urlretrieve('https://archive.ics.uci.edu/static/public/319/mhealth%2Bdataset.zip',dataset_zip)
    with ZipFile(dataset_zip) as z:
        wanted={f'mHealth_subject{i}.log' for i in range(1,11)}
        members={Path(n).name:n for n in z.namelist() if Path(n).name in wanted}
        if members.keys()!=wanted:raise ValueError('Missing public recordings')
        for name,member in members.items():
            with z.open(member) as source,(raw/name).open('wb') as target:
                shutil.copyfileobj(source,target)
for subject,digest in manifest['raw_sha256'].items():
    if sha256((raw/f'mHealth_subject{subject}.log').read_bytes()).hexdigest()!=digest:
        raise ValueError('Public recording differs: '+subject)

results=workspace/'runs/mhealth_marker_matched_v1'
control=workspace/'runs/mhealth_batched_larger_budget_v1'
archive_path=Path('/content/MHEALTH_marker_progress.zip')
backup_display=None

def save_backup():
    global backup_display
    temporary=archive_path.with_suffix('.partial.zip')
    with ZipFile(temporary,'w',ZIP_DEFLATED) as z:
        for path in sorted(workspace.rglob('*')):
            relative=path.relative_to(workspace)
            if not path.is_file() or relative.parts[0]=='data' or '__pycache__' in relative.parts:
                continue
            if path.suffix in {'.py','.json','.pt','.pdf','.txt','.png'}:
                z.write(path,relative)
    temporary.replace(archive_path)
    payload=archive_path.read_bytes()
    stamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
    digest=sha256(payload).hexdigest()
    markup=HTML('<details><summary>MHEALTH MARKER checkpoint ZIP - '+escape(stamp)+
                ' - '+str(len(payload))+' bytes</summary><p>SHA256: '+digest+
                '</p><pre id="mhealth-marker-checkpoint-base64">'+
                b64encode(payload).decode('ascii')+'</pre></details>')
    if backup_display is None:backup_display=display(markup,display_id=True)
    else:backup_display.update(markup)
    print('BACKUP_READY:',stamp,len(payload),digest,flush=True)

def execute_logged(command):
    lines=Queue()
    with Popen(command,cwd=workspace,env={**os.environ,'PYTHONPATH':str(workspace/'src')},
               stdout=PIPE,stderr=STDOUT,text=True,bufsize=1) as process:
        def drain():
            try:
                for line in process.stdout:lines.put(line)
            finally:lines.put(None)
        Thread(target=drain,daemon=True).start()
        next_backup=monotonic()+600
        while True:
            try:line=lines.get(timeout=10)
            except Empty:line=''
            if line is None:break
            if line:print(datetime.now(timezone.utc).isoformat(timespec='seconds'),line,end='',flush=True)
            if monotonic()>=next_backup or line.startswith('BACKUP_BOUNDARY:'):
                save_backup();next_backup=monotonic()+600
        status=process.wait()
    save_backup()
    if status:raise RuntimeError(f'Marker comparison stopped with status{status}; latest ZIP is above.')

save_backup()
execute_logged([sys.executable,'-u',str(workspace/'scripts/run_mhealth_marker_ablation.py'),
                'run','--data',str(raw),'--control',str(control),'--output',str(results)])
save_backup()
print('ALL_FIVE_MATCHED_MARKER_FITS_TESTS_AND_REPORT_SAVED.',flush=True)
'''


def build(archive: Path, destination: Path):
    root=Path(__file__).resolve().parents[1]
    data=archive.read_bytes()
    expected='e6a8286602bf1ea57b515c35dd16c71dacd9c02bbd74b2d4cf8065880fc8fb09'
    if sha256(data).hexdigest()!=expected:
        raise ValueError('Use the verified completed larger-budget reference, not an incomplete archive')
    with ZipFile(BytesIO(data)) as source:
        if source.testzip() is not None:raise ValueError('Reference archive CRC failure')
        manifest=json.loads(source.read('bundle_manifest.json'))
        for name,digest in manifest['source_sha256'].items():
            if sha256(source.read(name)).hexdigest()!=digest:raise ValueError('Changed reference source: '+name)
        kept={}
        for name in source.namelist():
            if (name in manifest['source_sha256'] or name.startswith(('src/','scripts/','configs/')) or
                name in ('recovery_manifest.json','baseline_windows.json','baseline_reference.json','vision_reference.json') or
                (name.startswith('runs/mhealth_batched_larger_budget_v1/') and '/vision/' not in name
                 and not name.endswith(('.pdf','.txt')))):
                kept[name]=source.read(name)
    reference={'purpose':'Immutable baseline1x1 control; completed results retained without retraining.',
               'original_final_archive_sha256':expected,
               'files_sha256':{name:sha256(value).hexdigest() for name,value in kept.items()}}
    kept['marker_reference_manifest.json']=json.dumps(reference,indent=2).encode()
    name='scripts/run_mhealth_marker_ablation.py'
    kept[name]=(root/name).read_bytes()
    manifest['purpose']='Matched1x1/3x3 marker comparison; new3x3 runs only. Original baseline/Vision experiment remains immutable.'
    manifest['source_sha256']={**manifest['source_sha256'],
        name:sha256(kept[name]).hexdigest(),
        'marker_reference_manifest.json':sha256(kept['marker_reference_manifest.json']).hexdigest()}
    kept['bundle_manifest.json']=json.dumps(manifest,indent=2).encode()
    destination.mkdir(parents=True,exist_ok=True)
    bundle=destination/'MHEALTH_marker_matched_source_2026-11-24.zip'
    with ZipFile(bundle,'w',ZIP_DEFLATED) as z:
        for name,value in sorted(kept.items()):z.writestr(name,value)
    blob=bundle.read_bytes();digest=sha256(blob).hexdigest()
    insertion="payload=b64decode("+repr(b64encode(blob).decode())+")\n"
    insertion+=f"assert sha256(payload).hexdigest()=='{digest}', 'Marker bootstrap archive checksum differs'"
    cell=LAUNCH.replace('# EMBEDDED_MARKER_BUNDLE',insertion).lstrip()
    ast.parse(cell)
    target=destination/'MHEALTH_marker_matched_2026-11-24.ipynb'
    notebook={'nbformat':4,'nbformat_minor':5,
              'metadata':{'accelerator':'GPU','kernelspec':{'display_name':'Python 3','name':'python3'}},
              'cells':[{'cell_type':'code','metadata':{},'execution_count':None,'source':cell.splitlines(True),'outputs':[]}]}
    target.write_text(json.dumps(notebook,indent=1))
    (destination/'MHEALTH_marker_matched_2026-11-24_cell.py').write_text(cell)
    print(json.dumps({'notebook':str(target.resolve()),'bundle_bytes':len(blob),'bundle_sha256':digest,
                      'code_chars':len(cell),'control_epochs':[15,15,15,40,31],
                      'training_executed_locally':False}))


def build_resume(archive: Path, destination: Path, expected_sha: str):
    """Restore the newest verified marker checkpoint without changing the study."""
    blob=archive.read_bytes()
    if not expected_sha or sha256(blob).hexdigest()!=expected_sha:
        raise ValueError('Recovery checkpoint SHA256 differs from its recorded value')
    with ZipFile(BytesIO(blob)) as z:
        if z.testzip() is not None:raise ValueError('Recovery archive CRC failure')
        manifest=json.loads(z.read('bundle_manifest.json'))
        for name in z.namelist():
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('Unsafe recovery archive path')
        for name,digest in manifest['source_sha256'].items():
            if sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError('Frozen recovery source/reference differs: '+name)
        reference=json.loads(z.read('marker_reference_manifest.json'))
        for name,digest in reference['files_sha256'].items():
            if sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError('Immutable baseline control differs: '+name)
    insertion='payload=b64decode('+repr(b64encode(blob).decode())+')\n'
    insertion+=f"assert sha256(payload).hexdigest()=='{expected_sha}', 'Marker recovery checksum differs'"
    cell=LAUNCH.replace('# EMBEDDED_MARKER_BUNDLE',insertion).lstrip()
    ast.parse(cell)
    destination.mkdir(parents=True,exist_ok=True)
    target=destination/(archive.stem+'.ipynb')
    notebook={'nbformat':4,'nbformat_minor':5,
              'metadata':{'accelerator':'GPU','kernelspec':{'display_name':'Python 3','name':'python3'}},
              'cells':[{'cell_type':'code','metadata':{},'execution_count':None,
                        'source':cell.splitlines(True),'outputs':[]}]}
    target.write_text(json.dumps(notebook,indent=1))
    (destination/(archive.stem+'_cell.py')).write_text(cell)
    print(json.dumps({'notebook':str(target.resolve()),'restored_sha256':expected_sha,
                      'code_chars':len(cell),'training_executed_locally':False}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--expected-sha',help='Recorded newest checkpoint SHA256; required for --resume')
    args=parser.parse_args()
    if args.resume:
        build_resume(args.archive,args.output,args.expected_sha)
    else:
        build(args.archive,args.output)
