"""Offline DAG of the native benchmark, including every required configuration."""
import copy
from pathlib import Path

from .catalogue import bootstrap, registry, select, training_plan
from .config import SEEDS, activate
from .io import identity


def extraction_group(job):
    cfg=job['kwargs'];backend='cellfm' if job['model'].startswith('cellfm') else job['model']
    encoder=copy.deepcopy(cfg[backend]);encoder.pop('reduction',None);encoder.pop('cache_dir',None)
    encoder.pop('python_executable',None)
    fields=('model','pooling','input_scale','correction','extraction_seed','seed_policy')
    return identity(dict(expression=job['expression'],encoder=encoder,
        foundation={k:cfg['foundation'][k] for k in fields},normalization=cfg['normalization'],
        correction=cfg['batch_correction'] if job['condition']!='none' else None))


def job_identity(job):
    value=dict(job,kwargs=dict(job['kwargs']))
    if 'bulkrnabert' in value['kwargs']:
        value['kwargs']['bulkrnabert']={k:v for k,v in value['kwargs']['bulkrnabert'].items() if k!='python_executable'}
    if 'batch_correction' in value['kwargs']:
        value['kwargs']['batch_correction']={k:v for k,v in value['kwargs']['batch_correction'].items()
            if k not in ('rscript_path','r_library_path')}
    return identity(value)


def static_blockers(definition,job):
    return [x for x in (definition.get('blocked_reason'),job.get('blocked_reason'),
        definition.get('model_blockers',{}).get(job.get('model'))) if x]


def build(config, *, tasks=None, seeds=None, lanes=None, backends=None, classifiers=None,
          configurations=None, stages=None, prediction_only=False):
    for name,values,allowed in (
        ('lane',lanes,{'cpu','gpu'}),
        ('backend',backends,{'cpu','native','bulkformer','cellfm','cellfm_1view','cellfm_20view','bulkrnabert'}),
        ('classifier',classifiers,{'omiclass','mlp','mlp_smote','svm','lr'}),
        ('stage',stages,{'prepare','normalize','extract','classify','compare','predict-normalize','predict-extract','predict'})):
        if values and set(values)-allowed:raise ValueError('Unknown '+name+' selector: '+str(sorted(set(values)-allowed)))
    seeds=list(SEEDS if seeds is None else seeds)
    if not seeds or len(seeds)!=len(set(seeds)) or any(s not in SEEDS for s in seeds):
        raise ValueError('Article seeds must be a nonempty unique subset of '+str(SEEDS))
    with activate(config):
        bootstrap(config)
        data,_=registry(hydrate=False)
        requested=list(data['tasks']) if tasks is None else list(tasks)
        unknown=set(requested)-set(data['tasks'])
        if unknown:raise ValueError('Unknown workflows: '+str(sorted(unknown)))
        from _shared.third_cohort import SOURCES,target_spec
        from _shared.catalogue import benchmark_scope
        if prediction_only and (not tasks or any(t not in SOURCES for t in requested)):
            raise ValueError('--prediction-only requires explicit third-cohort workflows')
        # Prediction-only requests bring in their exact source fits as dependencies.
        train=set(t for t in requested if data['tasks'][t]['protocol']!='prediction_only')
        for task in requested:
            if task in SOURCES:train.update(SOURCES[task])
        prediction_sources={s for t in requested if t in SOURCES for s in SOURCES[t]}
        nodes=[];seen={};plans={};class_nodes={};compare_nodes={};omitted=[]
        def add(stage,task,seed,key='',dependencies=(),backend='cpu',reasons=(),**values):
            # Keep the complete DAG small: scientific configurations are rebuilt
            # from the immutable catalogue and checked against this signature.
            for field in ('job','source_job'):
                if field in values:
                    job=values[field]
                    values[field]=dict(id=job['id'],model=job.get('model','native'),
                        comparison_group=job['comparison_group'],signature=job_identity(job))
            id=stage+':'+task+':'+str(seed)+(':'+key if key else '')
            node=dict(id=id,stage=stage,task=task,seed=seed,key=key,backend=backend,
                      dependencies=list(dependencies),reasons=list(reasons),**values)
            node['availability']='blocked' if reasons else 'eligible'
            if id in seen:
                if seen[id]!=node:raise ValueError('Conflicting DAG identity: '+id)
                return id
            nodes.append(node);seen[id]=node
            return id
        for task in sorted(train):
            for seed in seeds:
                plan=training_plan(task,seed,config)
                if task in prediction_sources:plans[(task,seed)]=plan
                selected=[job for job in select(plan['jobs'],lane=lanes,backend=backends,
                    classifier=classifiers,configuration=configurations)
                    if benchmark_scope(task,job['id'])!='excluded']
                if not selected:continue
                prep=add('prepare',task,seed,seed_root=plan['seed_root'],
                         reasons=[plan['definition']['blocked_reason']] if plan['definition'].get('blocked_reason') else [])
                extraction_nodes={};groups={}
                for job in selected:
                    groups.setdefault(job['comparison_group'],[]).append(job)
                    reasons=static_blockers(plan['definition'],job)
                    deps=[prep]
                    if job['kind']=='foundation':
                        group=extraction_group(job)
                        backend='cellfm' if job['model'].startswith('cellfm') else job['model']
                        if group not in extraction_nodes:
                            norm=add('normalize',task,seed,group,[prep],job=job,seed_root=plan['seed_root'],reasons=reasons)
                            # Device mode is never rewritten. CPU-configured encoders
                            # receive a CPU resource profile, even in an encoder image.
                            device=job['kwargs'][backend].get('device','auto')
                            ext=add('extract',task,seed,group,[norm],backend=backend,job=job,
                                    seed_root=plan['seed_root'],reasons=reasons,
                                    requires_gpu=device not in ('cpu',),device=device)
                            extraction_nodes[group]=ext
                        deps=[extraction_nodes[group]]
                    cls=add('classify',task,seed,job['id'],deps,job=job,seed_root=plan['seed_root'],
                            lane=job['lane'],classifier=job['classifier'],reasons=reasons)
                    class_nodes[(task,seed,job['id'])]=cls
                for group,jobs in groups.items():
                    jobs=[j for j in jobs if benchmark_scope(task,j['id'])=='primary']
                    required=[j for j in plan['jobs'] if j['comparison_group']==group and benchmark_scope(task,j['id'])=='primary']
                    complete=set(j['id'] for j in jobs)==set(j['id'] for j in required)
                    if not complete:
                        omitted.append(dict(task=task,seed=seed,group=group,reason='Partial classifier selection; no cross-family winner declared'))
                        continue
                    primary={'benchmark_primary':True} if group in ('expression__none','expression__limma') else {}
                    key=group+'__benchmark' if primary else group
                    compare_nodes[(task,seed,group)]=add('compare',task,seed,key,
                        [class_nodes[(task,seed,j['id'])] for j in jobs],
                        lane=jobs[0]['lane'],configuration_ids=[j['id'] for j in required],
                        seed_root=plan['seed_root'],partial_selection=not complete,**primary)
        for target in requested:
            if target not in SOURCES:continue
            spec=target_spec(target,data['tasks'][target])
            for seed in seeds:
                for source in SOURCES[target]:
                    plan=plans[(source,seed)]
                    for job in select(plan['jobs'],lane=lanes,backend=backends,classifier=classifiers,configuration=configurations):
                        dependency=class_nodes.get((source,seed,job['id']))
                        if dependency is None:continue
                        reasons=static_blockers(plan['definition'],job)
                        if not spec['endpoint_verified']:reasons.append(spec['endpoint_blocker'])
                        if job.get('model','').startswith('cellfm') and not spec.get('counts'):
                            reasons.append('Target measured counts unavailable for fitted CellFM protocol')
                        # Prediction normalization/extraction can depend on the saved
                        # source protocol. CPU prediction consumes, never refits it.
                        key=source.replace('/','_')+'__'+job['id']
                        if job['kind']=='foundation':
                            backend='cellfm' if job['model'].startswith('cellfm') else job['model']
                            normalize=add('predict-normalize',target,seed,key,[dependency],
                                source_task=source,source_job=job,target=spec,reasons=reasons)
                            extraction=add('predict-extract',target,seed,key,[normalize],backend=backend,
                                source_task=source,source_job=job,target=spec,reasons=reasons,
                                requires_gpu=job['kwargs'][backend].get('device','auto')!='cpu')
                            deps=[extraction]
                        else:deps=[dependency]
                        add('predict',target,seed,key,deps,source_task=source,source_job=job,
                            target=spec,lane=job['lane'],reasons=reasons)
        # Select a phase together with its prerequisite closure; no hidden missing
        # dependencies and no accidental classification in an extraction-only run.
        if prediction_only:stages=['predict']
        if stages:
            wanted={n['id'] for n in nodes if n['stage'] in stages}
            todo=list(wanted)
            while todo:
                for dep in seen[todo.pop()]['dependencies']:
                    if dep not in wanted:wanted.add(dep);todo.append(dep)
            nodes=[n for n in nodes if n['id'] in wanted]
        if prediction_only:
            for node in nodes:
                if not node['stage'].startswith('predict'):node['consume_only']=True
        # Propagate static blockers without conflating them with successful work.
        for n in nodes:
            for dep in n['dependencies']:
                if seen[dep]['availability']=='blocked':
                    n['reasons'].append('Blocked dependency: '+dep)
            if n['reasons']:n['availability']='blocked'
        from .provenance import source_inventory
        if not nodes:raise ValueError('Selectors matched no benchmark configurations')
        payload=dict(version=1,source_manifest=source_inventory(config['source_root']),
                     config={k:v for k,v in config.items() if not k.startswith('_')},
                     seeds=seeds,tasks=requested,nodes=nodes,scientific_method='native-family-selecting-stacking',
                     omitted_comparisons=omitted,
                     complete_requested_graph=not any((lanes,backends,classifiers,configurations,stages)) and
                         set(requested)==set(data['tasks']) and set(seeds)==set(SEEDS),
                     selectors=dict(lanes=lanes,backends=backends,classifiers=classifiers,
                                    configurations=configurations,stages=stages))
        from .benchmark_selection import EXCLUDED
        payload['benchmark_policy']=dict(excluded_configuration='expression__none__omiclass',
            excluded_configurations=list(EXCLUDED),
            excluded_methods=['fsva_exact'],
            excluded_method_scope='non_cll',
            supplementary_workflow='cll/internal',supplementary_stage_ids=[n['id'] for n in nodes
                if n['stage']=='classify' and benchmark_scope(n['task'],n['key'])=='supplementary'])
        payload['identity']=identity(payload)
        return payload
