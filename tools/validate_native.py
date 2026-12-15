#!/usr/bin/env python3
"""Bounded installed-package validation. No article benchmark or encoder training.

CPU and GPU runs write detailed evidence into a NEW output directory. Reference
interpreters are used only for explicit comparisons, never as dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('bulkformer', 'cellfm_1view', 'cellfm_20view', 'bulkrnabert')


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n')


def environment(python, output, gpu):
    env = {k: v for k, v in os.environ.items() if not
           k.startswith(('PYTHON', 'R_LIBS', 'OMICLASS_', 'PIP_', 'CONDA_', 'JAX_', 'XLA_')) and
           k not in {'R_HOME', 'R_ENVIRON_USER', 'R_PROFILE_USER', 'LD_LIBRARY_PATH',
                     'LD_PRELOAD', 'LIBRARY_PATH', 'CPATH', 'C_INCLUDE_PATH',
                     'CPLUS_INCLUDE_PATH', 'CUDA_HOME', 'CUDA_PATH'}}
    prefix = Path(python).absolute().parent.parent
    env.update(PATH=str(prefix / 'bin') + ':/usr/local/bin:/usr/bin:/bin',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               MPLCONFIGDIR=str(output / 'cache/matplotlib'), NUMBA_CACHE_DIR=str(output / 'cache/numba'),
               XDG_CACHE_HOME=str(output / 'cache'), R_HOME=str(prefix / 'lib/R'),
               R_LIBS_USER=str(prefix / 'lib/R/library'), R_ENVIRON_USER=os.devnull,
               R_PROFILE_USER=os.devnull, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    if not gpu:
        env.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
    return env


def execute(command, output, env, name):
    start = time.monotonic()
    log = output / (name + '.log')
    print(f'{name}: {log}', flush=True)
    with log.open('w') as stream:
        result = subprocess.run(list(map(str, command)), cwd=output, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    return dict(command=list(map(str, command)), returncode=result.returncode,
                seconds=time.monotonic()-start, log=str(log))


def reuse_native_result(source, destination, model):
    """Reference immutable successful evidence without copying or rerunning it."""
    source = Path(source).absolute()
    result = json.loads((source/'result.json').read_text())
    if result.get('status') != 'passed' or result.get('model') != model or result.get('reference') is not False:
        raise ValueError('Reuse requires a successful native result for the selected model')
    if result.get('samples') != 12 or result.get('api_save_reload_external_prediction') != 'passed':
        raise ValueError('Reuse requires the complete twelve-sample GPU validation fixture')
    metadata = result.get('metadata', {})
    devices = metadata.get('worker', {}).get('devices', [])
    gpu_verified = (bool(devices) and all(d.startswith('cuda:') for d in devices)
                    if model == 'bulkrnabert' else str(metadata.get('device','')).startswith('cuda'))
    if not gpu_verified:
        raise ValueError('Reused native result does not prove CUDA execution')
    artifacts = {name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                 for name in ['result.json', 'outputs.npz']}
    destination.symlink_to(source, target_is_directory=True)
    return dict(returncode=0, reused=True, source=str(source), artifact_sha256=artifacts)


def reuse_bert_cache(source, destination, interpreter):
    """Seed a NEW validation cache; the extractor still verifies every signature."""
    source = Path(source)
    if not source.is_dir():
        raise ValueError('BERT validation cache directory is missing: '+str(source))
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for path in sorted(source.glob('*.npz')):
        import numpy as np
        with np.load(path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache['metadata']))
        worker = metadata.get('worker', {})
        if (worker.get('python_executable') != str(Path(interpreter).absolute()) or
                not worker.get('devices') or
                not all(d.startswith('cuda:') for d in worker['devices'])):
            raise ValueError('Reference cache was not produced on CUDA by the selected BERT interpreter')
        target = destination/path.name
        shutil.copyfile(path, target)
        files[path.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    if not files:
        raise ValueError('BERT validation cache contains no extraction files')
    return dict(source=str(source.absolute()), files_sha256=files)


def inspect_installation(out, reference=False):
    import api
    prefix = Path(sys.prefix).resolve()
    if not reference and not Path(api.__file__).resolve().is_relative_to(prefix):
        raise RuntimeError('API was imported from the checkout instead of the fresh installation')
    modules = {}
    names = ['numpy','pandas','scipy','sklearn','imblearn','skopt','xgboost','lightgbm',
             'joblib','pydantic','yaml','matplotlib','seaborn','requests','statsmodels',
             'lifelines','rpy2','torch','torch_geometric','torch_sparse','performer_pytorch',
             'scanpy','anndata','jax','jaxlib','haiku','pyarrow','openpyxl']
    if not reference:
        names.append('mindspore')
    else:
        names = [n for n in names if n not in {'jax','jaxlib','haiku'}]
    for name in names:
        print('Importing ' + name, flush=True)
        module = importlib.import_module(name)
        path = getattr(module, '__file__', None)
        if not reference and path and not Path(path).resolve().is_relative_to(prefix):
            raise RuntimeError(f'External dependency leaked into fresh installation: {name}: {path}')
        modules[name] = dict(path=path, version=getattr(module, '__version__', None))
    from rpy2 import robjects as ro
    packages = ro.r('sapply(c("jsonlite","limma","edgeR","sva","BiocParallel","preprocessCore"), function(p) if (requireNamespace(p,quietly=TRUE)) as.character(packageVersion(p)) else "absent")')
    if not reference and 'absent' in list(packages):
        raise RuntimeError('A declared native R package is missing')
    r_libraries=list(ro.r('.libPaths()'))
    if not reference and any(not Path(v).resolve().is_relative_to(prefix) for v in r_libraries):
        raise RuntimeError('An external R library leaked into the fresh installation')
    r_package_paths=list(ro.r('sapply(c("jsonlite","limma","edgeR","sva","BiocParallel"), find.package)'))
    if not reference and any(not Path(v).resolve().is_relative_to(prefix) for v in r_package_paths):
        raise RuntimeError('An R package came from outside the fresh installation')
    cxx_libraries=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                          if 'libstdc++.so' in line})
    if not reference and (not cxx_libraries or any(
            not Path(path).resolve().is_relative_to(prefix) for path in cxx_libraries)):
        raise RuntimeError('A host C++ runtime leaked into the fresh installation')
    result = dict(python=sys.version, executable=sys.executable, prefix=sys.prefix,
                  platform=platform.platform(),libc=platform.libc_ver(),
                  api=api.__file__, modules=modules, R=str(ro.r('R.version.string')[0]),
                  r_packages=dict(zip(list(packages.names), list(packages))),
                  r_libraries=r_libraries,r_package_paths=r_package_paths,cxx_libraries=cxx_libraries)
    write(out / 'installation.json', result)
    return result


def cpu_fixture(out, reference):
    import joblib
    import numpy as np
    import pandas as pd
    from omiclass.config.schema import Config
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.batch.limma_runner import LimmaRunner
    from omiclass.batch.fsva import FrozenSVA
    from omiclass.batch.reference import ExpressionReference
    from omiclass.features.bulkformer_reduction import EmbeddingRepresentation
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from omiclass.train.classification import ArticleMLPClassifier
    inspect_installation(out, reference)
    rng = np.random.RandomState(11)
    ids = [f's{i:02}' for i in range(48)]
    raw = pd.DataFrame(rng.poisson(40, (64,48)), index=[f'g{i}' for i in range(64)], columns=ids)
    raw.iloc[:10, 1::2] *= 4
    y = pd.Series([0,1]*24, index=ids)
    meta = pd.DataFrame({'label':['A','B']*24, 'batch':['x','x','y','y']*12}, index=ids)
    raw.to_parquet(out/'input.parquet',engine='pyarrow')
    pd.testing.assert_frame_equal(raw,pd.read_parquet(out/'input.parquet',engine='pyarrow'))
    meta.to_excel(out/'metadata.xlsx',engine='openpyxl')
    pd.testing.assert_frame_equal(meta,pd.read_excel(out/'metadata.xlsx',index_col=0,engine='openpyxl'))
    cfg = Config(project=dict(meta_path=out/'meta.csv', cluster_column='label', classes_names=['A','B']),
        runtime=dict(random_state=11,n_jobs=1,log_transform=False,feature_selection=dict(enabled=False)),
        de=dict(geneset_selection=True),de_gene_selection=dict(min_genes=4,max_genes=12,
            min_genes_per_class=1,max_genes_per_class=6,one_vs_rest_fraction=1.,close_pair_fraction=0.))
    processor = TrainingPreprocessor(cfg, raw_expression=raw, metadata=meta, de=True, work_dir=out/'de')
    de = processor.fit_transform(np.log1p(raw).T, y)
    arrays = dict(de=de.to_numpy(), de_columns=np.asarray(de.columns, dtype=str))
    LimmaRunner().run_limma(np.log1p(raw), meta, out/'batch', batch_col='batch')
    arrays['batch'] = pd.read_csv(out/'batch/limma_results.csv', index_col=0).to_numpy()
    rng = np.random.default_rng(61)
    target = np.tile([0,1],30)
    biology = np.r_[np.ones(60),np.zeros(180)]
    unwanted = rng.normal(size=60)+.3*target
    X = 12+rng.normal(size=240)[:,None]*unwanted+biology[:,None]*target
    X += rng.normal(scale=.1,size=X.shape)
    X = pd.DataFrame(X,index=[f'g{i}' for i in range(240)],columns=[f'p{i}' for i in range(60)])
    metadata = pd.DataFrame({'target':np.where(target,'B','A')},index=X.columns)
    library = os.environ.get('OMICLASS_TEST_SVA_LIB') or str(Path(sys.prefix)/'lib/R/library')
    ref = FrozenSVA(['target'],input_scale='log1p_tpm',r_library_path=library)
    arrays['fsva_fit'] = ref.fit_transform(X.iloc[:,:56],metadata.iloc[:56]).to_numpy()
    ref.save(out/'fsva.npz')
    arrays['fsva_external'] = ref.transform(X.iloc[:,56:]).to_numpy()
    np.testing.assert_allclose(arrays['fsva_external'],ExpressionReference.load(out/'fsva.npz').transform(X.iloc[:,56:]))
    features = pd.DataFrame(rng.normal(size=(36,12)),columns=[f'e{i}' for i in range(12)],
                            index=[f'feature_sample_{i:02}' for i in range(36)])
    labels = np.asarray([0,1]*18)
    for strategy in ['full','pca','supervised','supervised_pca']:
        rep = EmbeddingRepresentation(strategy=strategy,supervised_dimensions=6,pca_components=3,random_state=11)
        values = rep.fit_transform(features.iloc[:28],labels[:28])
        arrays['reduction_'+strategy] = np.asarray(rep.transform(features.iloc[28:]))
        joblib.dump(rep,out/(strategy+'.joblib'))
        np.testing.assert_allclose(arrays['reduction_'+strategy],joblib.load(out/(strategy+'.joblib')).transform(features.iloc[28:]))
    cfg.classification.mlp.epochs = 2
    classifiers = dict(rf=RandomForestClassifier(n_estimators=5,max_depth=2,random_state=11,n_jobs=1),
        xgb=XGBClassifier(n_estimators=5,max_depth=2,random_state=11,n_jobs=1),
        lgb=LGBMClassifier(n_estimators=5,max_depth=2,num_leaves=4,min_child_samples=2,verbosity=-1,random_state=11,n_jobs=1),
        lr=LogisticRegression(random_state=11),svm=SVC(probability=True,random_state=11),
        mlp=ArticleMLPClassifier(cfg=cfg,work_dir=out/'mlp-work'))
    for name,model in classifiers.items():
        model.fit(features.iloc[:28],labels[:28])
        arrays['classifier_'+name] = model.predict_proba(features.iloc[28:])
        joblib.dump(model,out/(name+'.joblib'))
        np.testing.assert_allclose(arrays['classifier_'+name],joblib.load(out/(name+'.joblib')).predict_proba(features.iloc[28:]))
    np.savez(out/'outputs.npz',**arrays)
    write(out/'result.json',dict(status='passed',fixture='deterministic synthetic CPU data',
                               arrays=list(arrays),reference=reference,parquet_excel_roundtrip='passed'))


def gpu_fixture(out, models, model, reference, bert_python=None, samples=12, bert_cache=None):
    import numpy as np
    import pandas as pd
    import torch
    import joblib
    from omiclass.config.schema import BulkFormerCfg, CellFMCfg, BulkRNABertCfg
    from omiclass.features.bulkformer import BulkFormerFeatureExtractor,load_bulkformer_gene_list
    from omiclass.features.cellfm import CellFMFeatureExtractor,load_cellfm_vocabulary
    from omiclass.features.bulkrnabert import BulkRNABertFeatureExtractor
    from omiclass.features.bulkformer_reduction import EmbeddingRepresentation
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from omiclass.foundation.io import token_schema,validate_tokens
    if not torch.cuda.is_available():
        raise RuntimeError('Real GPU validation requires an available CUDA GPU; CPU fallback is disabled')
    if not reference:
        import mindspore
        if not Path(mindspore.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError('MindSpore came from an external vendor tree')
    ids = [f'validation_{i:02}' for i in range(samples)]
    rng = np.random.RandomState(11)
    class Observer:
        def __init__(self):self.first=None;self.coordinates=set()
        def set_cellfm_vocabulary(self,*args,**kwargs):pass
        def __call__(self,tokens,valid,genes,sample_ids,view):
            def array(value):
                if hasattr(value,'detach'):
                    value=value.detach()
                    if value.is_floating_point():value=value.float()
                    return value.cpu().numpy()
                return np.asarray(value)
            self.coordinates.update((str(s),int(view)) for s in sample_ids)
            if self.first is None:
                values=array(tokens)[0].astype(np.float32);mask=array(valid)[0];gene_ids=array(genes)[0]
                schema=token_schema('cellfm' if model.startswith('cellfm') else model,values.shape,gene_ids)
                validate_tokens(values,mask,gene_ids,schema=schema)
                self.first=dict(tokens=values,token_mask=mask,token_gene_ids=gene_ids)
    observer=Observer()
    reused_cache = None
    if model == 'bulkformer':
        cfg = BulkFormerCfg(root_dir=models/'BulkFormer',device='cuda',batch_size=1)
        genes = load_bulkformer_gene_list(cfg.gene_info_path)
        extractor = BulkFormerFeatureExtractor(cfg,observer=observer)
    elif model.startswith('cellfm'):
        cfg = CellFMCfg(root_dir=models/'CellFM/CellFM-torch',device='cuda',batch_size=1,
                        num_views=1 if model.endswith('1view') else 20,random_state=11,
                        vendor_dir=models/'CellFM/vendor' if reference else None)
        genes = load_cellfm_vocabulary(cfg.gene_info_path)
        extractor = CellFMFeatureExtractor(cfg,observer=observer)
    else:
        cfg = BulkRNABertCfg(root_dir=models/'BulkRNABert',device='gpu',batch_size=1,
                            python_executable=bert_python or sys.executable,
                            tpm_input_path=out/'tpm.csv',cache_dir=out/'cache/bert')
        if bert_cache is not None:
            reused_cache = reuse_bert_cache(bert_cache, cfg.cache_dir, cfg.python_executable)
        genes = Path(cfg.vocabulary_path).read_text().splitlines()
        extractor = BulkRNABertFeatureExtractor(cfg)
    # Real pretrained models, full vocabulary and normal sequence/view protocols;
    # synthetic inputs avoid retaining any patient data in validation evidence.
    counts = pd.DataFrame(rng.poisson(20,(len(genes),samples)),index=genes,columns=ids)
    counts.iloc[:100,1::2] *= 2
    if model == 'bulkrnabert':
        counts.div(counts.sum(axis=0),axis=1).mul(1e6).to_csv(cfg.tpm_input_path)
    started = time.monotonic()
    encoded = extractor.extract(counts)
    values = encoded.features.T
    if values.shape[0] != samples or not np.isfinite(values.to_numpy()).all():
        raise ValueError('Invalid real model embeddings')
    arrays = dict(embeddings=values.to_numpy())
    if model!='bulkrnabert':
        if observer.first is None:raise ValueError('No contextual tokens were observed')
        arrays.update(observer.first)
        views=cfg.num_views if model.startswith('cellfm') else 1
        if observer.coordinates!={(s,v) for s in ids for v in range(views)}:
            raise ValueError('Incomplete sample/view token extraction')
    if model=='bulkformer':
        combined=BulkFormerFeatureExtractor(cfg.model_copy(update={'aggregate_type':'all'})).extract(counts)
        arrays['embeddings_max_mean_median']=combined.features.T.to_numpy()
    if model=='bulkrnabert':
        from omiclass.features.bulkrnabert import prepare_tpm,read_expression_csv
        from omiclass.features import bulkrnabert_worker
        tpm,_=prepare_tpm(read_expression_csv(cfg.tpm_input_path),genes,ids[:1])
        np.savez(out/'token-input.npz',tpm=tpm,sample_ids=np.asarray(ids[:1]),gene_ids=np.asarray(genes))
        command=[cfg.python_executable,'-B',bulkrnabert_worker.__file__,'--root-dir',cfg.root_dir,
                 '--checkpoint-directory',cfg.checkpoint_directory,'--input',out/'token-input.npz',
                 '--output',out/'token-output.npz','--device','gpu','--token-dir',out/'tokens']
        checked=execute(command,out,dict(os.environ),'bert-full-tokens')
        if checked['returncode']:raise RuntimeError('BERT contextual token extraction failed')
        arrays['tokens']=np.load(out/'tokens/record_00000000.npy',allow_pickle=False)
        arrays['token_gene_ids']=np.load(out/'tokens/gene_ids.npy',allow_pickle=False)
        np.testing.assert_allclose(arrays['tokens'].mean(axis=0),values.iloc[0],rtol=1e-4,atol=1e-5)
    labels = np.asarray([0,1]*(samples//2))
    train = samples-4
    for strategy in ['full','pca','supervised','supervised_pca']:
        pipeline = Pipeline([('representation',EmbeddingRepresentation(strategy=strategy,
            supervised_dimensions=min(4,values.shape[1]),pca_components=2,random_state=11)),
            ('classifier',LogisticRegression(random_state=11))])
        pipeline.fit(values.iloc[:train],labels[:train])
        before = pipeline.predict_proba(values.iloc[train:])
        joblib.dump(pipeline,out/(strategy+'.joblib'))
        after = joblib.load(out/(strategy+'.joblib')).predict_proba(values.iloc[train:])
        np.testing.assert_allclose(before,after,rtol=0,atol=0)
        arrays['prediction_'+strategy] = after
    # Preserve completed scientific checks even if later API validation fails.
    np.savez(out/'extraction-predictions.npz',**arrays)
    # Exercise the actual saved Omiclass encoder bundle and external-prediction
    # route, in addition to direct encoder/representation checks above.
    import api
    expression = cfg.tpm_input_path if model == 'bulkrnabert' else out/'counts.csv'
    if model != 'bulkrnabert':counts.to_csv(expression)
    metadata = out/'metadata.csv'
    pd.DataFrame({'label':np.where(labels,'b','a')},index=ids).to_csv(metadata)
    split = out/'split.json'
    write(split,dict(train_index=ids[:train],test_index=ids[train:]))
    backend = 'cellfm' if model.startswith('cellfm') else model
    trained = api.run(expression,meta_path=metadata,classification_column='label',
        classes_names=['a','b'],output_dir=out/'api-training',random_state=11,n_jobs=1,
        cv_folds=2,tuning_inner_cv=2,
        foundation=dict(enabled=True,model=model,classifier='lr',representation='full',
                        split_path=split,input_scale='tpm' if model=='bulkrnabert' else 'counts',
                        lr_c_values=[1.0]),**{backend:cfg.model_dump(mode='json')})
    external = pd.read_csv(expression,index_col=0).iloc[:,train:]
    external.columns=[str(s)+'_external' for s in external.columns]
    external_path = out/'external.csv';external.to_csv(external_path)
    predicted = api.predict(external_path,trained.out_dir,out/'api-prediction')
    predictions = pd.read_csv(predicted.artifacts['predictions'])
    probability_columns=[c for c in predictions if c.startswith('probability_')]
    if not probability_columns:raise ValueError('No external class probabilities')
    if predictions.sample_id.tolist()!=external.columns.tolist():raise ValueError('External sample order changed')
    probabilities=predictions[probability_columns].to_numpy()
    if not np.isfinite(probabilities).all():raise ValueError('Invalid external probabilities')
    np.testing.assert_allclose(probabilities.sum(axis=1),1.,rtol=1e-6,atol=1e-7)
    if json.loads((predicted.out_dir/'prediction.json').read_text())['refitted']:
        raise ValueError('External prediction unexpectedly refitted the model')
    arrays['api_external_prediction']=predictions[probability_columns].to_numpy()
    np.savez(out/'outputs.npz',**arrays)
    write(out/'result.json',dict(status='passed',model=model,seconds=time.monotonic()-started,
        input='deterministic synthetic full-vocabulary counts/TPM',samples=samples,
        embedding_shape=list(values.shape),metadata=encoded.metadata,torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),torch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),reference=reference,python=sys.executable,
        api_save_reload_external_prediction='passed',
        saved_model_replay_max_absolute_difference=0.0,
        reused_bert_cache=reused_cache,
        mindspore_origin=getattr(sys.modules.get('mindspore'),'__file__',None)))


def compare_outputs(native, reference, output, gpu=False):
    import numpy as np
    results = {}
    with np.load(native/'outputs.npz',allow_pickle=False) as a, np.load(reference/'outputs.npz',allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError('Comparison output keys differ')
        for name in a.files:
            if a[name].dtype.kind in 'USbiu':
                passed = np.array_equal(a[name],b[name]); difference = None
            else:
                # CPU learned neural weights can differ across Torch releases;
                # report this rather than masking a scientific discrepancy.
                rtol,atol=(2e-4,2e-5) if gpu else (1e-6,1e-8)
                if gpu and native.parent.name=='bulkrnabert':
                    rtol,atol=(1e-4,1e-4) if name=='tokens' else (1e-5,1e-5)
                passed = bool(np.allclose(a[name],b[name],rtol=rtol,atol=atol))
                difference = float(np.max(np.abs(a[name]-b[name])))
            results[name] = dict(passed=passed,max_absolute_difference=difference)
    write(output,dict(status='passed' if all(v['passed'] for v in results.values()) else 'failed',
                      comparison=results))
    return all(v['passed'] for v in results.values())


def runtime_fixture(out):
    """Run an actual ordinary-API job through the installed native CLI."""
    import numpy as np
    import pandas as pd
    from omiclass_runtime.config import ROOTS
    with tempfile.TemporaryDirectory(prefix='omiclass-native-runtime-') as temporary:
        directory=Path(temporary)
        roots={name:str(directory/name) for name in ROOTS}
        inputs=directory/'inputs';inputs.mkdir()
        ids=[f's{i:02}' for i in range(64)]
        expression=inputs/'expression.csv';metadata=inputs/'metadata.csv'
        pd.DataFrame(np.random.RandomState(11).normal(size=(10,64)),
                     index=[f'g{i}' for i in range(10)],columns=ids).to_csv(expression)
        pd.DataFrame({'label':['a','b']*32},index=ids).to_csv(metadata)
        config=directory/'config.json';write(config,dict(roots=roots,runtime='local',run_tag='native_smoke'))
        options=directory/'options.json'
        write(options,dict(meta_path=str(metadata),classification_column='label',classes_names=['a','b'],
            output_dir=str(directory/'results/core'),raw_count=False,log_transform=False,
            run_de=False,run_batch=False,feature_selection_enabled=False,n_jobs=1,
            cv_folds=2,tuning_inner_cv=2,bayesian_iterations=0,random_state=11,
            classification=dict(classifier='lr',lr_c_values=[1.0])))
        command=[sys.executable,'-I','-B','-m','omiclass_runtime','--config',str(config),
                 'core','--expression',str(expression),'--options',str(options)]
        result=execute(command,out,dict(os.environ),'runtime-cli')
        if result['returncode']:raise RuntimeError('Direct native runtime execution failed; inspect runtime-cli.log')
        classification=directory/'results/core'
        manifests=list(classification.rglob('classification.json'))
        if not manifests or json.loads(manifests[0].read_text()).get('status')!='complete':
            raise RuntimeError('Native runtime did not produce a completed classifier bundle')
        write(out/'result.json',dict(status='passed',runtime='local',containers=False,
                                    classifier='lr',command=result))


def bert_trace(out, models):
    import numpy as np
    from omiclass.features import bulkrnabert_worker
    bert_attention_math(out, models/'BulkRNABert')
    genes=(models/'BulkRNABert/data/bulkrnabert/common_gene_id.txt').read_text().splitlines()
    np.savez(out/'input.npz',tpm=np.ones((1,len(genes)),dtype=np.float32),
             sample_ids=np.asarray(['shape_probe']),gene_ids=np.asarray(genes))
    command=[sys.executable,'-I','-B',bulkrnabert_worker.__file__,'--root-dir',str(models/'BulkRNABert'),
             '--checkpoint-directory',str(models/'BulkRNABert/checkpoints'),
             '--input',str(out/'input.npz'),'--output',str(out/'unused.npz'),
             '--device','cpu','--shape-only']
    result=execute(command,out,dict(os.environ),'bert-checkpoint-trace')
    if result['returncode']:raise RuntimeError('Real BERT checkpoint loading/tracing failed')
    records=[]
    for line in (out/'bert-checkpoint-trace.log').read_text().splitlines():
        try:value=json.loads(line)
        except ValueError:continue
        if 'embeddings_4_shape' in value:records.append(value)
    if not records or records[-1]['embeddings_4_shape']!=[1,19062,256]:
        raise ValueError('Real checkpoint did not trace to the expected full encoder shape')
    write(out/'result.json',dict(status='passed',gpu_inference=False,real_checkpoint=True,
                                trace=records[-1],command=result))


def checkpoint_load(out, models, model):
    """Load real Torch/MindSpore checkpoints on CPU; no encoder forward or fit."""
    import torch
    from omiclass.config.schema import BulkFormerCfg,CellFMCfg
    from omiclass.utils.reproducibility import random_state_scope
    with random_state_scope(11,cuda=False):
        if model=='bulkformer':
            from omiclass.features.bulkformer import _load_bulkformer_model
            cfg=BulkFormerCfg(root_dir=models/'BulkFormer',device='cpu')
            fitted,_=_load_bulkformer_model(cfg,torch.device('cpu'))
        else:
            from omiclass.features.cellfm import _import_cellfm,load_cellfm_vocabulary
            cfg=CellFMCfg(root_dir=models/'CellFM/CellFM-torch',device='cpu',vendor_dir=None)
            utils,module=_import_cellfm(cfg)
            config=utils.Config_80M()
            config.ecs=True;config.ecs_threshold=.8;config.add_zero=True
            config.pad_zero=True;config.mask_ratio=0.;config.recompute=False
            config.device='cpu';config.ckpt_path=str(cfg.checkpoint_path)
            fitted=module.Cell_FM(n_gene=len(load_cellfm_vocabulary(cfg.gene_info_path)),cfg=config,
                                  ckpt_path=str(cfg.checkpoint_path),device='cpu')
            fitted.load_model(weight=True,moment=False)
        count=sum(p.numel() for p in fitted.parameters())
        if count<1000000:raise ValueError('Unexpectedly small pretrained model')
    write(out/'result.json',dict(status='passed',model=model,device='cpu',checkpoint_loaded=True,
                                parameter_count=count,encoder_forward_executed=False))


def bert_attention_math(out, root):
    """Check the preserved attention fix against dense upstream math on CPU."""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import haiku as hk
    from omiclass.features.bulkrnabert_runtime import pydantic_compatibility
    from omiclass.features.bulkrnabert_attention import bounded_attention
    sys.path.insert(0,str(root))
    errors=[]
    with pydantic_compatibility(root),jax.default_matmul_precision('float32'):
        from multiomics_open_research.common import layers
        original=layers.MultiHeadAttention
        for batch,length,keys,chunk in [(1,17,19,1),(2,37,41,8),(2,13,13,64)]:
            rng=np.random.RandomState(11)
            q=jnp.asarray(rng.normal(size=(batch,length,16)),dtype=jnp.float32)
            kv=jnp.asarray(rng.normal(size=(batch,keys,16)),dtype=jnp.float32)
            for mode in ['none','broadcast_mask','full_mask_bias']:
                mask=None if mode=='none' else jnp.ones((batch,1,1,keys),dtype=bool).at[...,-1].set(False)
                bias=None
                if mode=='full_mask_bias':
                    mask=jnp.broadcast_to(mask,(batch,1,length,keys))
                    bias=jnp.asarray(rng.normal(size=(batch,2,length,keys)),dtype=jnp.float32)
                def forward(query,key_value):
                    return layers.MultiHeadAttention(2,8,name='attention')(
                        query,key_value,key_value,mask,bias)['embeddings']
                key=jax.random.PRNGKey(11)
                dense=hk.transform(forward);params=dense.init(key,q,kv)
                expected=np.asarray(jax.jit(dense.apply)(params,key,q,kv))
                with bounded_attention(root,chunk):
                    blocked=hk.transform(forward);initialized=blocked.init(key,q,kv)
                    for module in params:
                        for name in params[module]:
                            np.testing.assert_array_equal(params[module][name],initialized[module][name])
                    actual=np.asarray(jax.jit(blocked.apply)(params,key,q,kv))
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
                errors.append(float(np.max(np.abs(actual-expected))))
        if layers.MultiHeadAttention is not original:raise RuntimeError('Attention override leaked')
    write(out/'attention-math.json',dict(status='passed',device='cpu',cases=len(errors),
          parameters_identical=True,max_absolute_difference=max(errors),precision='highest FP32',
          full_keys_and_values=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python',type=Path,default=Path(sys.executable))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--models',type=Path)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--reference-python',type=Path)
    p.add_argument('--reference-bert-python',type=Path)
    p.add_argument('--reference-r-library',type=Path)
    p.add_argument('--cpus',type=int,default=8,help='Bound validation to at most this many available CPUs')
    p.add_argument('--worker',choices=['cpu','gpu','compare','runtime','bert-trace','checkpoint'])
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--reference',action='store_true')
    p.add_argument('--compare-reference',type=Path)
    p.add_argument('--reuse-native',type=Path,help='With --gpu --model, reuse a successful native result directory')
    p.add_argument('--reuse-bert-cache',type=Path,help='Reuse a reference BERT extraction cache in a new output directory')
    args=p.parse_args()
    if args.cpus<1:p.error('--cpus must be positive')
    if args.reuse_native and (args.worker or not args.gpu or not args.model or not args.reference_python):
        p.error('--reuse-native requires --gpu --model and --reference-python, without --worker')
    if args.reuse_bert_cache and (not args.gpu or args.model!='bulkrnabert' or
                                (args.worker and not args.reference) or
                                (not args.worker and not args.reference_python)):
        p.error('--reuse-bert-cache requires reference GPU validation with --model bulkrnabert')
    if hasattr(os,'sched_getaffinity'):
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:args.cpus]))
    args.output=args.output.expanduser().absolute()
    for name in ['python','models','reference_python','reference_bert_python','reference_r_library',
                 'reuse_native','reuse_bert_cache']:
        value=getattr(args,name)
        if value is not None:setattr(args,name,value.expanduser().absolute())
    if args.worker:
        if args.reference:
            # Explicit baseline code only; never used by the fresh installation.
            sys.path.insert(0,str(ROOT))
        try:
            if args.worker=='cpu':cpu_fixture(args.output,args.reference)
            elif args.worker=='gpu':gpu_fixture(args.output,args.models,args.model,args.reference,
                                               args.reference_bert_python,bert_cache=args.reuse_bert_cache)
            elif args.worker=='runtime':runtime_fixture(args.output)
            elif args.worker=='bert-trace':bert_trace(args.output,args.models)
            elif args.worker=='checkpoint':checkpoint_load(args.output,args.models,args.model)
            else:
                passed=compare_outputs(args.output/'native',args.compare_reference,args.output/'comparison.json',args.gpu)
                if not passed:raise ValueError('Scientific comparison failed; inspect comparison.json')
        except Exception:
            write(args.output/'failure.json',dict(traceback=traceback.format_exc()))
            raise
        return
    if args.output.exists():p.error('Choose a NEW output directory; existing evidence is never overwritten')
    if args.gpu and not args.models:p.error('--gpu requires --models')
    args.output.mkdir(parents=True)
    summary=dict(status='running',mode='gpu' if args.gpu else 'cpu',checks={},
                 validation_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(args.output/'summary.json',summary)
    assets_ok=True
    if args.models:
        command=[args.python,'-I','-B',ROOT/'tools/verify_encoder_assets.py','--models',args.models,
                 '--output',args.output/'assets.json']
        checked=execute(command,args.output,environment(args.python,args.output,args.gpu),'assets')
        summary['checks']['assets']=checked;assets_ok=checked['returncode']==0
        if args.gpu and not assets_ok:
            summary['status']='failed';write(args.output/'summary.json',summary)
            raise SystemExit('Encoder assets failed verification; GPU work was not started')
    if args.gpu:
        models=(args.model,) if args.model else MODELS
    else:
        models=('cpu',)
    summary['models']=list(models)
    for model in models:
        group=args.output/model;group.mkdir()
        for label,python in [('native',args.python),('reference',args.reference_python)]:
            if not python:continue
            out=group/label
            if label=='native' and args.reuse_native:
                summary['checks'][model+'/'+label]=reuse_native_result(args.reuse_native,out,model)
                continue
            out.mkdir()
            env=environment(python,out,args.gpu)
            if label=='reference' and args.reference_r_library:
                env['R_LIBS_USER']=str(args.reference_r_library)
                env['OMICLASS_TEST_SVA_LIB']=str(args.reference_r_library)
            command=[python,'-I','-B',Path(__file__).resolve(),'--worker','gpu' if args.gpu else 'cpu','--output',out]
            if args.gpu:command+=['--model',model,'--models',args.models]
            if label=='reference':
                command+=['--reference']
                if args.reference_bert_python:command+=['--reference-bert-python',args.reference_bert_python]
                if args.reuse_bert_cache:command+=['--reuse-bert-cache',args.reuse_bert_cache,'--gpu']
            result=execute(command,out,env,'validation')
            summary['checks'][model+'/'+label]=result
        if args.reference_python and all(summary['checks'][model+'/'+n]['returncode']==0 for n in ['native','reference']):
            env=environment(args.python,group,args.gpu)
            command=[args.python,'-I','-B',Path(__file__).resolve(),'--worker','compare','--output',group,
                     '--compare-reference',group/'reference']
            if args.gpu:command+=['--gpu']
            summary['checks'][model+'/comparison']=execute(command,group,env,'compare')
    if not args.gpu:
        out=args.output/'pytest';out.mkdir()
        env=environment(args.python,out,False)
        env['OMICLASS_TEST_SVA_LIB']=str(args.python.absolute().parent.parent/'lib/R/library')
        # Historical default/serialization tests exercise unmanaged defaults.
        # Managed settings and real assets are tested in separate smoke checks
        # and test_native_installation.py, with explicit configuration fixtures.
        env['OMICLASS_NATIVE_CONFIG']=str(out/'unmanaged-settings-not-present.json')
        env['OMICLASS_SOURCE_ROOT']=str(ROOT)
        bootstrap=('import sys; from pathlib import Path; import api,omiclass,omiclass_runtime; '
                   'prefix=Path(sys.prefix).resolve(); '
                   'assert Path(api.__file__).resolve().is_relative_to(prefix); '
                   'omiclass.__path__=[p for p in omiclass.__path__ if Path(p).resolve().is_relative_to(prefix)]; '
                   'assert omiclass.__path__; '
                   'import types; helpers=types.ModuleType("full_runs"); '
                   f'helpers.__path__=[{str(ROOT / "full_runs")!r}]; '
                   'sys.modules["full_runs"]=helpers; '
                   'import pytest; raise SystemExit(pytest.main(sys.argv[1:]))')
        # Portable containment tests require temporary outputs outside checkout.
        temporary=Path(tempfile.mkdtemp(prefix='omiclass-native-tests-',dir='/tmp'))
        command=[args.python,'-I','-B','-c',bootstrap,'-q','--import-mode=importlib','-p','no:cacheprovider',
                 '--basetemp',temporary/'tests','--junitxml',out/'results.xml',ROOT/'tests']
        summary['checks']['pytest']=execute(command,out,env,'pytest')
        for name in ['runtime']+(['bert-trace'] if args.models and assets_ok else []):
            out=args.output/name;out.mkdir()
            command=[args.python,'-I','-B',Path(__file__).resolve(),'--worker',name,'--output',out]
            if args.models:command+=['--models',args.models]
            summary['checks'][name]=execute(command,out,environment(args.python,out,False),name)
        if args.models and assets_ok:
            for model in ['bulkformer','cellfm_1view']:
                name='checkpoint-'+model;out=args.output/name;out.mkdir()
                command=[args.python,'-I','-B',Path(__file__).resolve(),'--worker','checkpoint',
                         '--output',out,'--models',args.models,'--model',model]
                summary['checks'][name]=execute(command,out,environment(args.python,out,False),name)
    summary['status']='passed' if all(c['returncode']==0 for c in summary['checks'].values()) else 'failed'
    write(args.output/'summary.json',summary)
    print(json.dumps(summary,indent=2))
    if summary['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
