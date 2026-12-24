"""Operational resource inheritance shared by arrays and allocation pools.

No scientific settings or fitting identities are constructed here.
"""
import copy
import math
import re

GIB = 1024 ** 3
FIELDS = {'partition', 'account', 'qos', 'constraint', 'cpus', 'memory', 'gpus',
          'gpu_type', 'time', 'warning_seconds', 'scratch_minimum_gib',
          'scratch_gib', 'persistent_gib', 'priority', 'estimated_seconds',
          'max_concurrent', 'memory_margin', 'pool'}
LAYERS = ('workflows', 'stages', 'backends', 'classifiers', 'configurations')


def bytes_value(value):
    """Slurm memory syntax: unsuffixed values are MiB; explicit units are binary."""
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([KMGTPE]?)(?:i?[Bb])?\s*', str(value), re.I)
    if not match:
        raise ValueError('Invalid memory size: ' + str(value))
    unit = match[2].upper() or 'M'
    return int(float(match[1]) * 1024 ** ('KMGTPE'.index(unit) + 1))


def seconds(value):
    """Slurm time forms minutes, minutes:seconds, hours:minutes:seconds, days-."""
    text = str(value)
    day, _, text = text.rpartition('-')
    values = [int(v) for v in text.split(':')]
    if len(values) == 1:
        result = values[0] * 60
    elif len(values) == 2:
        result = values[0] * 60 + values[1]
    elif len(values) == 3:
        result = values[0] * 3600 + values[1] * 60 + values[2]
    else:
        raise ValueError('Invalid wall time')
    return result + (int(day) * 86400 if day else 0)


def gpu_count(value):
    return int(str(value).split(':')[-1]) if value else 0


def classifier(node):
    family=node.get('classifier') or (node.get('job') or node.get('source_job') or {}).get('id', '').rsplit('__', 1)[-1]
    if not family and node['stage']=='core':
        options=node.get('options',{}).get('classification',{}) or {}
        selected=options.get('classifiers') or options.get('classifier')
        family=selected if isinstance(selected,str) else selected[0] if selected and len(selected)==1 else ''
    return family


def profile(config, node):
    resources = config.get('resources', {})
    result = dict(cpus=1, memory='4G', time='01:00:00')
    if config.get('pool') and node['stage'] in ('classify','core'):
        # Estimates, not hard ceilings. Explicit profiles always win. Cohort
        # shapes can be supplied by callers without changing a scientific DAG.
        import os
        result['cpus']=min(5,len(os.sched_getaffinity(0)))
        result['memory']='32G' if classifier(node)=='omiclass' else '8G'
    result.update(copy.deepcopy(resources.get('default', {})))
    result.update(resources.get('workflows', {}).get(node['task'], {}))
    result.update(resources.get(node['stage'], {}))  # existing flat profiles
    result.update(resources.get('stages', {}).get(node['stage'], {}))
    if node['stage'] in ('extract', 'predict-extract'):
        result.update(resources.get(node['backend'], {}))
        result.update(resources.get('backends', {}).get(node['backend'], {}))
    if node['stage'] in ('classify', 'predict', 'core'):
        result.update(resources.get('classifiers', {}).get(classifier(node), {}))
    configurations = resources.get('configurations', {})
    for key in (node.get('key'), node['id']):
        result.update(configurations.get(key, {}))
    job=node.get('job') or node.get('source_job') or {}
    options=job.get('kwargs',node.get('options',{}))
    if (node['stage'] in {'classify','core'} and
            (job.get('condition')=='fsva_exact' or 'fsva_exact' in node.get('key','').split('__') or
             options.get('batch_correction',{}).get('algorithm')=='fsva_exact')):
        # Whole-stage growth allowance, not a per-reference size or hard quota.
        # BIU references reach 1.2 GB; nested partitions and corrected blocks
        # make the former 0.5/3 GiB guesses substantially too small.
        floor=128 if classifier(node)=='omiclass' else 64
        result['persistent_gib']=max(float(result.get('persistent_gib',0)),floor)
    if node.get('requires_gpu'):
        result.setdefault('gpus', 1)
    else:
        result.pop('gpus', None)
        result.pop('gpu_type', None)
    return result


def reservation(config, node):
    p = profile(config, node)
    if node.get('requires_gpu') and gpu_count(p.get('gpus')) < 1:
        raise ValueError('GPU extraction requires a positive GPU reservation')
    resources=config.get('resources',{})
    layers=[('global',resources.get('default',{})),
            ('workflow/'+node['task'],resources.get('workflows',{}).get(node['task'],{})),
            ('stage/'+node['stage'],dict(resources.get(node['stage'],{}),**resources.get('stages',{}).get(node['stage'],{})))]
    if node['stage'] in ('extract','predict-extract'):
        layers.append(('backend/'+node['backend'],dict(resources.get(node['backend'],{}),**resources.get('backends',{}).get(node['backend'],{}))))
    if node['stage'] in ('classify','predict','core'):
        layers.append(('classifier/'+classifier(node),resources.get('classifiers',{}).get(classifier(node),{})))
    for key in (node.get('key'),node['id']):
        layers.append(('configuration/'+str(key),resources.get('configurations',{}).get(key,{})))
    limit_key=next((key for key,value in reversed(layers) if 'max_concurrent' in value),'global')
    return dict(cpus=int(p['cpus']),
                checkpointable=node['stage'] in {'classify','core'},
                memory=int(bytes_value(p['memory']) * (1 + float(p.get('memory_margin', 0)))),
                scratch=int(float(p.get('scratch_gib', p.get('scratch_minimum_gib', 0))) * GIB),
                persistent=int(float(p.get('persistent_gib', 0)) * GIB),
                gpus=gpu_count(p.get('gpus')),
                priority=float(p.get('priority', 0)),
                estimated_seconds=float(p.get('estimated_seconds', 0)),
                max_concurrent=int(p.get('max_concurrent', 0)),
                limit_key=limit_key,concurrency_tags=[key for key,_ in layers],
                group=classifier(node) if node['stage'] in ('classify', 'predict', 'core')
                      else node['stage'] + '/' + node['backend'])


def validate(config):
    resources = config.get('resources', {})
    profiles = [('default', resources.get('default', {}))]
    for key, value in resources.items():
        if key in LAYERS:
            if not isinstance(value, dict):
                raise ValueError('Resource inheritance layers must be mappings')
            profiles.extend((key + '/' + k, v) for k, v in value.items())
        elif key not in {'default', 'scheduler'}:
            profiles.append((key, value))
    for name, p in profiles:
        if not isinstance(p, dict) or set(p) - FIELDS:
            raise ValueError('Unknown resource fields in ' + name + ': ' + str(set(p) - FIELDS))
        if p.get('pool'):
            names=[p['pool']] if isinstance(p['pool'],str) else p['pool']
            if (not isinstance(names,(list,tuple)) or not names or
                    any(not isinstance(pool,str) or not pool for pool in names) or len(set(names))!=len(names)):
                raise ValueError('Resource pool must name one pool or a nonempty list of distinct pools')
            if config.get('pool') and set(names)-set(config['pool'].get('pools',{})):
                raise ValueError('Unknown resource pool in '+name)
        for key in ('cpus', 'max_concurrent', 'warning_seconds'):
            if key in p and (not isinstance(p[key], int) or (p[key] < (1 if key == 'cpus' else 0) and
                    not (key=='cpus' and p[key]==-1 and not config.get('pool')))):
                raise ValueError('Invalid ' + name + '/' + key)
        for key in ('scratch_gib', 'scratch_minimum_gib', 'persistent_gib', 'estimated_seconds', 'memory_margin', 'priority'):
            if key in p and (not math.isfinite(float(p[key])) or (key != 'priority' and float(p[key]) < 0)):
                raise ValueError('Invalid ' + name + '/' + key)
        if 'memory' in p and bytes_value(p['memory']) <= 0 and config.get('pool'):
            raise ValueError('Worker memory reservation must be positive')
        if 'gpus' in p and gpu_count(p['gpus']) < 0:
            raise ValueError('Invalid GPU count')
        if 'time' in p and seconds(p['time']) <= 0:
            raise ValueError('Wall time must be positive')
