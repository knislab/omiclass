"""Read-only exact-fSVA fingerprint diagnostics. No fitting or guard relaxation.

Run with the deployed native interpreter on the relevant existing compute node.
Reports contain source/runtime information, never expression matrices or sample
identifiers. --reference inspects one trusted run's reference using read-only mmap.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def collect(rscript=None,library=None,reference=None,environment=None):
    from omiclass.batch import fsva
    executable=Path(rscript or Path(sys.executable).parent/'Rscript').resolve()
    library=Path(library or Path(sys.prefix)/'lib/R/library').resolve()
    paths=[Path(fsva.__file__).with_name(name) for name in ('fsva_exact.R','fsva.py','reference.py')]
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    script=''.join(sources[p.name] for p in paths)+fsva.np.__version__+fsva.pd.__version__
    # Reuse the exact existing probe text without changing the scientific module
    # (its source bytes participate in historical checkpoint/reference identity).
    candidates=[v for v in fsva._runtime_identity.__wrapped__.__code__.co_consts
                if isinstance(v,str) and 'fsva=deparse(sva::fsva)' in v]
    if len(candidates)!=1:raise ValueError('Cannot identify the native fSVA runtime probe')
    env=dict(os.environ if environment is None else environment)
    env.pop('R_HOME',None);env['R_LIBS_USER']=str(library)
    result=subprocess.run([str(executable),'--vanilla','-e',candidates[0]],env=env,
        capture_output=True,text=True,check=True,timeout=90)
    report=dict(format='omiclass-fsva-fingerprint-diagnostic-v1',hostname=socket.gethostname(),
        rscript=str(executable),r_library=str(library),sources=sources,numpy=fsva.np.__version__,
        pandas=fsva.pd.__version__,runtime=json.loads(result.stdout),
        runtime_stdout_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
        fingerprint=hashlib.sha256((script+result.stdout).encode()).hexdigest(),
        probe_stderr=result.stderr,training_executed=False,guard_changed=False)
    if reference:
        import joblib
        state=joblib.load(reference,mmap_mode='r')
        if not isinstance(state,dict) or 'fitted_implementation_' not in state:
            raise ValueError('Expected one serialized fSVA reference state dictionary')
        report['reference']=dict(path=str(Path(reference).resolve()),
            fitted_implementation=state['fitted_implementation_'],
            matches_current=state['fitted_implementation_']==report['fingerprint'],
            producer_rscript=state.get('rscript_path'),producer_r_library=state.get('r_library_path'))
    return report


def compare(first,second):
    changed=[name for name in ('sources','numpy','pandas') if first[name]!=second[name]]
    keys=set(first['runtime'])|set(second['runtime'])
    changed+=['runtime.'+name for name in sorted(keys)
              if first['runtime'].get(name)!=second['runtime'].get(name)]
    return dict(same_fingerprint=first['fingerprint']==second['fingerprint'],changed_components=changed,
        session_only_difference=changed==['runtime.session'],
        serialization_only_difference=not changed and first['fingerprint']!=second['fingerprint'],
        compatibility_approved=False,
        limitation='Old references retain a digest, not the historical probe components; a producer report is needed to localize an old mismatch.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rscript');parser.add_argument('--r-library');parser.add_argument('--reference',type=Path)
    parser.add_argument('--compare',type=Path,help='Compare with a previously captured producer/node report')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report=collect(args.rscript,args.r_library,args.reference)
    if args.compare:report['comparison']=compare(json.loads(args.compare.read_text()),report)
    text=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if args.output:
        with args.output.open('x') as stream:stream.write(text)
    else:print(text,end='')


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    main()
