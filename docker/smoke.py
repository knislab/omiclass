"""Import-only image build checks; real asset/GPU validation is separate."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--backend',required=True,
        choices=('cpu','bulkformer','cellfm','bulkrnabert'));p.add_argument('--gpu',action='store_true')
    args=p.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix='omiclass-smoke-') as tmp:
        os.environ.update(MPLCONFIGDIR=tmp,NUMBA_CACHE_DIR=tmp,XDG_CACHE_HOME=tmp)
        for name in ('api','omiclass_runtime.cli','torch','pyarrow','rpy2.robjects'):
            importlib.import_module(name)
        if args.backend=='bulkformer':
            for name in ('torch_geometric','torch_sparse','performer_pytorch'):importlib.import_module(name)
            sys.path.insert(0,'/opt/encoders/BulkFormer')
            importlib.import_module('utils.BulkFormer');importlib.import_module('model.config')
        if args.backend=='cellfm':
            from omiclass.features.cellfm import _import_cellfm
            from omiclass.config.schema import CellFMCfg
            _import_cellfm(CellFMCfg(root_dir=Path('/opt/encoders/CellFM/CellFM-torch')))
        if args.backend=='bulkrnabert':
            env=dict(os.environ,PYTHONPATH='/opt/encoders/BulkRNABert',JAX_PLATFORMS='cuda' if args.gpu else 'cpu')
            subprocess.run(['/opt/bert/bin/python','-B','-c',
                'import jax,jaxlib,haiku;from multiomics_open_research.bulk_rna_bert.pretrained import get_bulkrnabert_pretrained_model;print(jax.__version__,jaxlib.__version__,jax.devices())'],env=env,check=True)
        if args.gpu and args.backend in ('bulkformer','cellfm'):
            import torch
            if not torch.cuda.is_available():raise RuntimeError('CUDA GPU unavailable')
        subprocess.run(['Rscript','--vanilla','-e',
            'for(p in c("limma","edgeR","sva","jsonlite","BiocParallel","preprocessCore"))loadNamespace(p)'],check=True)
    print(json.dumps(dict(status='passed',backend=args.backend,gpu_checked=args.gpu,
        scope='imports/runtime discovery only; no weights loaded or scientific fit performed')))


if __name__=='__main__':main()
