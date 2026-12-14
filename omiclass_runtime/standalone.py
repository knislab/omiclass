"""Optional managed execution for the ordinary API; no article imports needed."""
import copy
from pathlib import Path

from .io import atomic,identity,read,sha256


def plan(config,expression,options):
    expression=Path(expression).resolve()
    options=copy.deepcopy(options)
    if 'output_dir' in options:
        from .config import activate,owned
        with activate(config):owned(options['output_dir'])
    from omiclass.train.execution import source_identity
    inputs={str(expression):sha256(expression)}
    def resources(value):
        if isinstance(value,dict):
            for child in value.values():resources(child)
        elif isinstance(value,(tuple,list)):
            for child in value:resources(child)
        elif isinstance(value,(str,Path)):
            p=Path(value)
            if p.is_file():inputs[str(p.resolve())]=sha256(p)
    resources(options)
    key=identity(dict(inputs=inputs,options=options,implementation=source_identity()))
    node=dict(id='standalone/'+key,key=key,task='standalone',seed=int(options.get('random_state',0)),
        stage='core',backend='cpu',lane='cpu',requires_gpu=False,dependencies=[],availability='eligible',reasons=[],
        expression=str(expression),expression_sha256=sha256(expression),inputs=inputs,options=options)
    graph=dict(version=1,config=config,nodes=[node],tasks=['standalone'],seeds=[node['seed']],
        complete_requested_graph=True,scientific_method='ordinary-api')
    graph['identity']=identity(graph)
    return graph


def execute(config,node,directory,cpus):
    import api
    from .config import owned
    expression=Path(node['expression'])
    if any(not Path(p).is_file() or sha256(p)!=h for p,h in node['inputs'].items()):
        raise ValueError('Standalone inputs changed since planning')
    options=copy.deepcopy(node['options'])
    options.setdefault('output_dir',str(Path(config['roots']['results'])/config['run_tag']/'standalone'))
    owned(options['output_dir']);options['n_jobs']=cpus
    receipt=directory/'scientific_receipt.json'
    if receipt.exists():
        saved=read(receipt)
        if all(Path(p).is_file() and sha256(p)==h for p,h in saved['files'].items()):
            return dict(receipt=str(receipt),sha256=sha256(receipt),out_dir=saved['out_dir'])
        raise ValueError('Standalone completed artifacts changed; preserve them and use a new run tag')
    result=api.run(expression,**options)
    run=owned(result.out_dir)
    files={str(p):sha256(p) for p in sorted(run.rglob('*')) if p.is_file()}
    atomic(receipt,dict(version=1,out_dir=str(run),files=files,expression_sha256=node['expression_sha256']))
    return dict(receipt=str(receipt),sha256=sha256(receipt),out_dir=str(run))
