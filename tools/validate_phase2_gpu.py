#!/usr/bin/env python3
"""Bounded four-protocol CUDA validation with a deliberately unactivated PATH.

Reuses the native installation's synthetic, full-vocabulary validation, including
API extraction, saved model replay and external prediction. No benchmark inputs.
The explicit production bootstrap is selected for every BERT subprocess.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate_native import environment,MODELS


def gpu_command(root,out,models,model):
    """Exercise the actual production encoder context under the native Python."""
    backend='cellfm' if model.startswith('cellfm') else model
    code=f'''import os,sys
from pathlib import Path
from types import SimpleNamespace
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
sys.path.insert(0,{str(root/'tools')!r})
from validate_native import gpu_fixture
from omiclass_runtime.catalogue import bootstrap
bootstrap(dict(source_root={str(root)!r}))
from omiclass_runtime.products import encoder_mode
cfg=SimpleNamespace(bulkrnabert=SimpleNamespace(device='gpu',python_executable=sys.executable))
with encoder_mode(cfg,{backend!r}):
    gpu_fixture(Path({str(out)!r}),Path({str(models.absolute())!r}),{model!r},False)
'''
    return [sys.executable,'-I','-B','-c',code]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,action='append')
    p.add_argument('--reference-results',type=Path,help='Previous native validation root, optional')
    args=p.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):raise ValueError('Set the assigned CUDA_VISIBLE_DEVICES explicitly')
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    env=environment(sys.executable,args.output,True)
    env.update(PATH='/usr/bin:/bin',OMICLASS_BULKRNABERT_BASE_PYTHON=sys.executable)
    rows=[]
    for model in args.model or MODELS:
        out=args.output/model/'native';out.mkdir(parents=True);started=time.monotonic()
        command=gpu_command(root,out,args.models,model)
        with (out/'validation.log').open('w') as stream:
            result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
        row=dict(model=model,returncode=result.returncode,seconds=time.monotonic()-started)
        if not result.returncode:
            detail=json.loads((out/'result.json').read_text());row['validation']=detail
            if model=='bulkrnabert':
                runtime=detail['metadata']['worker']['execution_runtime']
                if (Path(runtime['executable']).absolute()!=Path(sys.executable).absolute() or
                        not runtime['devices'] or any(d['platform']!='gpu' for d in runtime['devices'])):
                    raise ValueError('Actual BERT child interpreter/CUDA proof failed')
            if args.reference_results:
                compare=out/'comparison.json'
                from validate_native import compare_outputs
                reference=args.reference_results/model/'native'
                if not reference.exists():reference=args.reference_results/model
                if not compare_outputs(out,reference,compare,gpu=True):row['returncode']=2
        rows.append(row)
        (args.output/'summary.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
    if any(r['returncode'] for r in rows):raise SystemExit(1)


if __name__=='__main__':main()
