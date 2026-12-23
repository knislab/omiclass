"""Logical external dependency inventory and read-only input validation."""
import csv
import copy
from pathlib import Path

from .config import activate,expand
from .io import read,sha256


def inventory(config):
    from .catalogue import bootstrap,registry
    with activate(config):
        source=bootstrap(config)
        # Retain logical paths in the distributable manifest, never patient rows.
        data=read(source/'full_runs/config/registry.json')
        items={}
        def add(path,task,kind,**properties):
            if not path:return
            row=items.setdefault(path,dict(destination=path,kind=kind,workflows=[],properties={}))
            if task not in row['workflows']:row['workflows'].append(task)
            row['properties'].update({k:v for k,v in properties.items() if v is not None})
        profiles=read(source/'full_runs/config/profiles.json')
        from _shared.catalogue import local_annotations,remap
        for name,task in data['tasks'].items():
            if task.get('protocol')=='prediction_only':
                continue  # Only target_spec inputs are consumed; historical training fields are obsolete.
            for key in ('expression','metadata','bert_tpm','de_training_counts','foundation_counts'):
                add(task.get(key),name,key,sha256=task.get('metadata_sha256') if key=='metadata' else None,
                    label_column=task['label'] if key=='metadata' else None,
                    samples=task.get('metadata_sample_count') if key=='metadata' else None)
            for key in ('source','holdout'):add(task['split'].get(key),name,'split_'+key)
            if task.get('private_protocol'):
                d=task['private_protocol'];add(d['path'],name,'private_cohort_protocol',sha256=d['sha256'])
            for key in ('counts','tpm','metadata','core_tpm','label_metadata'):
                add((task.get('external') or {}).get(key),name,'external_'+key)
            for group,values in task.get('config_overrides',{}).items():
                for key,val in values.items():
                    if val and isinstance(val,str) and '${' in val:
                        add(val,name,group+'_'+key)
            def profile_paths(value):
                if isinstance(value,dict):
                    for child in value.values():profile_paths(child)
                elif value in profiles:
                    cfg=copy.deepcopy(profiles[value]['effective'])
                    for group in ('project','normalization'):
                        cfg[group].update(task.get('config_overrides',{}).get(group,{}))
                    normalization=remap(local_annotations(cfg)['normalization'],
                        {config['roots']['annotations']:'${annotations}'})
                    for field in ('gene_lengths_path','annotation_path'):
                        add(normalization.get(field),name,'reference_'+field)
            profile_paths(task.get('cpu_profiles',{}))
            # Foundation jobs inherit normalization from these native CPU profiles.
        from _shared.third_cohort import SOURCES,target_spec
        for name in SOURCES:
            task=data['tasks'][name];target=target_spec(name,task)
            add(target['expression'],name,'prediction_expression')
            same_metadata=target['metadata']==task['metadata']
            add(target['metadata'],name,'prediction_metadata',label_column=target['label'],
                sha256=task.get('metadata_sha256') if same_metadata else None,
                samples=task.get('metadata_sample_count') if same_metadata else
                    target.get('expected_samples') if not target.get('holdout') else None)
            add(target.get('holdout'),name,'prediction_holdout')
        models={
            'bulkformer':['utils/BulkFormer.py','model/config.py','data/G_tcga.pt','data/G_tcga_weight.pt',
                'data/esm2_feature_concat.pt','model/bulkformer_147M.pt','data/bulkformer_gene_info.csv',
                'data/gene_length_df.csv','data/interested_gene_list.pt'],
            'cellfm':['CellFM-torch/model.py','CellFM-torch/layers/utils.py','weights/CellFM_80M_weight.ckpt',
                'CellFM-torch/csv/expand_gene_info.csv'],
            'bulkrnabert':['multiomics_open_research/bulk_rna_bert/pretrained.py',
                'checkpoints/bulk_rna_bert_gtex_encode/config.json','checkpoints/bulk_rna_bert_gtex_encode/params.joblib',
                'data/bulkrnabert/common_gene_id.txt']}
        for backend,files in models.items():
            folder={'bulkformer':'BulkFormer','cellfm':'CellFM','bulkrnabert':'BulkRNABert'}[backend]
            for relative in files:
                add('${models}/'+folder+'/'+relative,'all','encoder_'+backend,backend=backend)
        checked=source/'full_runs/config/assets.json'
        known=read(checked).get('known_properties',{}) if checked.is_file() else {}
        for path,properties in known.items():
            if path.startswith('${models}/'):
                folder=path.split('/')[1]
                backend={'BulkFormer':'bulkformer','BulkRNABert':'bulkrnabert','CellFM':'cellfm'}[folder]
                add(path,'all','encoder_'+backend,backend=backend)
        for path,row in items.items():row['properties'].update(known.get(path,{}))
        return dict(version=1,items=sorted(items.values(),key=lambda x:x['destination']),
            upstreams=read(checked).get('upstreams',{}) if checked.is_file() else {},
            scientific_blockers={k:v['blocked_reason'] for k,v in data['tasks'].items() if v.get('blocked_reason')},
            required_r_packages=['limma','edgeR','sva','jsonlite','BiocParallel'],
            historical_results_transferred=False)


def validate(config,*,tasks=None,backends=None,hash_files=False):
    document=inventory(config);rows=[]
    for item in document['items']:
        if tasks and 'all' not in item['workflows'] and not set(tasks)&set(item['workflows']):continue
        backend=item['properties'].get('backend')
        if backends and backend and backend not in backends:continue
        path=Path(expand(item['destination'],config['roots']));properties=item['properties']
        errors=[]
        if not path.is_file():errors.append('missing')
        elif path.stat().st_size==0 and not path.name=='__init__.py':errors.append('empty')
        else:
            if properties.get('bytes') is not None and path.stat().st_size!=properties['bytes']:errors.append('size differs')
            if hash_files and properties.get('sha256') and sha256(path)!=properties['sha256']:errors.append('checksum differs')
            if properties.get('label_column'):
                with path.open(newline='') as f:
                    reader=csv.reader(f,delimiter='\t' if path.suffix=='.tsv' else ',')
                    header=next(reader,[])
                    if properties.get('samples') is not None and sum(1 for _ in reader)!=properties['samples']:
                        errors.append('metadata population differs')
                if properties['label_column'] not in header:errors.append('required label column absent')
            if item['kind']=='split_source':
                try:
                    split=read(path);a,b=split['train_index'],split['test_index']
                    if not a or not b or len(a+b)!=len(set(a+b)):errors.append('invalid or overlapping split assignments')
                except (OSError,ValueError,KeyError,TypeError):errors.append('invalid split definition')
            if path.suffix=='.parquet':
                try:
                    import pyarrow.parquet as pq
                    pq.read_schema(path)
                except Exception as exc:errors.append('Parquet unreadable: '+str(exc))
        rows.append(dict(destination=item['destination'],path=str(path),kind=item['kind'],
                         status='invalid' if errors else 'present',errors=errors,
                         checksum_checked=bool(hash_files and properties.get('sha256'))))
    blockers={k:v for k,v in document['scientific_blockers'].items() if not tasks or k in tasks}
    compatibility={}
    from .catalogue import bootstrap,training_plan,select,registry
    with activate(config):
        bootstrap(config)
        from _shared.compatibility import availability
        data,_=registry()
        for task in tasks or data['tasks']:
            if data['tasks'][task]['protocol']=='prediction_only':continue
            plan=training_plan(task,11,config)
            try:
                blocked,evidence=availability(plan)
                selected=select(plan['jobs'],backend=backends if backends and 'cpu' not in backends else None,
                                lane=['cpu'] if backends==['cpu'] else None)
                reasons={j['id']:blocked[j['id']] for j in selected if j['id'] in blocked}
                compatibility[task]=dict(blocked=reasons,evidence=evidence)
                if reasons:blockers[task]=reasons
            except (OSError,ValueError,KeyError,StopIteration) as exc:
                compatibility[task]=dict(preflight_error=str(exc))
                blockers[task]='Native compatibility could not be verified: '+str(exc)
    return dict(version=1,valid=all(r['status']=='present' for r in rows),items=rows,
                blockers=blockers,native_compatibility=compatibility,
                note='Read-only presence/schema/hash and original scientific compatibility checks; no extraction or fitting')
