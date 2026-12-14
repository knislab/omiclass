#!/usr/bin/env python3
"""Simulate a fresh clone from tracked + Git-eligible current source bytes.

No index changes, commits, dataset copies or production writes. The copied source
is read-only during runtime tests. A second disposable copy is used for packaging.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]


def release_files(root=ROOT):
    result=set()
    for args in (['git','ls-files','-z'],['git','ls-files','--others','--exclude-standard','-z']):
        result.update(p for p in subprocess.check_output(args,cwd=root).decode().split('\0') if p)
    forbidden={'data','results','assets','BulkFormer','CellFM','BulkRNABert','stacking_fast_runs',
               'stacking_optimization_audit','.migration-assets','.migration-validation','.agents','.aws','.codex'}
    allowed=[]
    for name in sorted(result):
        p=Path(name)
        if p.parts[0] in forbidden or any(part in ('__pycache__','.venv','venv','checkpoints','results','history') for part in p.parts):continue
        if p.suffix.lower() in ('.joblib','.npz','.npy','.pkl','.pt','.pth','.ckpt','.safetensors','.csv','.tsv','.h5','.h5ad','.pem','.log'):continue
        if p.name=='.env' or p.name.startswith('.env.'):continue
        if not (root/p).is_file():continue
        allowed.append(name)
    return allowed


def validate(*,python=sys.executable,run_tests=False,output=None):
    started=time.monotonic();files=release_files();steps=[]
    with tempfile.TemporaryDirectory(prefix='omiclass-clean-checkout-') as temporary:
        work=Path(temporary);checkout=work/'source';checkout.mkdir()
        for name in files:
            destination=checkout/name;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,destination)
        def run(name,args,**kwargs):
            response=subprocess.run(args,capture_output=True,text=True,**kwargs)
            log=work/(name+'.log');log.write_text(response.stdout+response.stderr)
            steps.append(dict(name=name,returncode=response.returncode,output=(response.stdout+response.stderr)[-12000:]))
            if response.returncode:raise RuntimeError(name+' failed:\n'+steps[-1]['output'])
        sys.path.insert(0,str(ROOT))
        from omiclass_runtime.provenance import source_inventory
        missing=set(source_inventory(ROOT))-set(files)
        if missing:raise RuntimeError('Required source is ignored/untracked from the release: '+str(sorted(missing)))
        # Packaging tools legitimately create egg-info/build; only this separate
        # disposable copy is writable. The scientific checkout stays read-only.
        build=work/'build-source';shutil.copytree(checkout,build)
        run('wheel',[python,'-B','-m','pip','wheel','--no-index','--no-cache-dir','--no-deps','--no-build-isolation',str(build),'-w',str(work/'wheels')],cwd=work)
        run('venv',[python,'-B','-m','venv','--system-site-packages',str(work/'venv')],cwd=work)
        vpython=work/'venv/bin/python'
        wheel=next((work/'wheels').glob('*.whl'))
        run('install',[str(vpython),'-B','-m','pip','install','--no-index','--no-cache-dir','--no-deps','--force-reinstall',str(wheel)],cwd=work)
        run('installed-import',[str(vpython),'-I','-B','-c',
            'from pathlib import Path;import omiclass.train.execution as e,omiclass_runtime.cli as c;'
            'assert Path(e.__file__).is_relative_to(Path(__import__("sys").prefix));'
            'assert Path(c.__file__).is_relative_to(Path(__import__("sys").prefix));print("installed imports passed")'],cwd=work)
        config=dict(source_root=str(checkout),roots={k:str(work/'state'/k) for k in
            ('inputs','metadata','annotations','models','results','intermediates','artifacts','cache','checkpoints','scratch','logs')})
        path=work/'config.json';path.write_text(json.dumps(config))
        for p in checkout.rglob('*'):
            if p.is_file():p.chmod(0o444)
        for p in sorted(checkout.rglob('*'),reverse=True):
            if p.is_dir():p.chmod(0o555)
        checkout.chmod(0o555)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
            PYTHONPATH=str(checkout),MPLCONFIGDIR=str(work/'matplotlib'),NUMBA_CACHE_DIR=str(work/'numba'),
            OMICLASS_CONFIG=str(path),OMICLASS_SOURCE_ROOT=str(checkout))
        run('readonly-plan',[python,'-B','-m','omiclass_runtime','--config',str(path),'plan'],cwd=work,env=env)
        if run_tests:
            # The tested source root is read-only, and no original local dataset,
            # receipt, cache or ignored registry is present in this simulation.
            test_env=dict(env);test_env.pop('OMICLASS_CONFIG',None);test_env.pop('OMICLASS_SOURCE_ROOT',None)
            run('readonly-tests',[python,'-B','-m','pytest','-q','-p','no:cacheprovider',
                str(checkout/'tests/test_portable_runtime.py'),str(checkout/'tests/test_portable_science.py'),
                str(checkout/'tests/test_foundation_api.py'),str(checkout/'tests/test_native_classifiers.py'),
                '--basetemp='+str(work/'pytest')],cwd=checkout,env=test_env)
        report=dict(status='passed',files=len(files),steps=steps,elapsed_seconds=time.monotonic()-started,
            checkout_contains_datasets=False,historical_results_copied=False,
            runtime_source_read_only=True,dependency_provisioning='existing scientific dependencies via system-site-packages; offline wheel install')
    if output:
        Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--python',default=sys.executable)
    p.add_argument('--run-tests',action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args();report=validate(python=args.python,run_tests=args.run_tests,output=args.output)
    print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
