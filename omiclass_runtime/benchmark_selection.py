"""Explicit article selection; immutable scientific jobs and history are retained."""
import copy

EXCLUDED = ('expression__none__omiclass', 'expression__limma__omiclass')
PRIMARY_GROUPS = ('expression__none', 'expression__limma')
CLL = {'cll/internal', 'cll/dkfz'}


def is_fsva(node):
    """Read method identity, including compact encoder and prediction descriptors."""
    if node.get('task') in CLL:return False
    values = [node.get('key'), node.get('condition'), node.get('correction')]
    for field in ('job', 'source_job'):
        job = node.get(field) or {}
        values.extend(job.get(k) for k in ('id', 'comparison_group', 'condition', 'correction'))
        cfg = job.get('kwargs') or {}
        values.extend((cfg.get('batch_correction', {}).get('algorithm'),
                       cfg.get('foundation', {}).get('correction')))
    return any(isinstance(v,str) and 'fsva_exact' in v.split('__') for v in values)


def restrict(graph, *, exclude_fsva=False):
    """Drop excluded fits/predictions and publish separate retained-family comparisons.

    This operates on a verified producer graph, never on scientific payloads.
    Historical comparisons remain accessible through the producer manifest.
    Unknown consumers of replaced comparisons fail closed.
    """
    target = copy.deepcopy(graph)
    fsva = {n['id'] for n in graph['nodes'] if exclude_fsva and is_fsva(n)}
    removed = fsva | {n['id'] for n in graph['nodes'] if (
        n['stage'] == 'classify' and n['key'] in EXCLUDED or
        (n.get('source_job') or {}).get('id') in EXCLUDED)}
    replaced = {}; nodes = []
    for node in target['nodes']:
        if node['id'] in removed:
            continue
        if node['stage'] == 'compare' and set(node['configuration_ids']) & set(EXCLUDED):
            group = node['key'].removesuffix('__benchmark')
            if group not in PRIMARY_GROUPS:
                raise ValueError('Unexpected comparison consumes excluded expression: ' + node['id'])
            old_id = node['id']
            node['configuration_ids'] = [key for key in node['configuration_ids'] if key not in EXCLUDED]
            node['dependencies'] = [key for key in node['dependencies'] if key not in removed]
            if not node['configuration_ids']:
                removed.add(old_id)
                continue
            node['key'] = group + '__benchmark'
            node['id'] = 'compare:' + node['task'] + ':' + str(node['seed']) + ':' + node['key']
            node['benchmark_primary'] = True
            if node['id'] == old_id:
                raise ValueError('Changed comparison requires a distinct output identity: ' + old_id)
            replaced[old_id] = node['id']
        nodes.append(node)
    ids = {n['id'] for n in nodes}
    if len(ids) != len(nodes):
        raise ValueError('Duplicate retained comparison identity')
    for node in nodes:
        if set(node['dependencies']) - ids:
            raise ValueError('Unsupported downstream dependency on excluded work: ' + node['id'])
    target['nodes'] = nodes
    target.setdefault('benchmark_policy', {}).update(excluded_configurations=list(EXCLUDED))
    if exclude_fsva:target['benchmark_policy'].update(excluded_methods=['fsva_exact'],excluded_method_scope='non_cll')
    return target, dict(excluded_configurations=list(EXCLUDED),
        excluded_stage_ids=sorted(removed), replaced_comparisons=replaced,
        added_stage_ids=sorted(replaced.values()), **(
            dict(exclude_fsva=True,fsva_excluded_stage_ids=sorted(fsva)) if exclude_fsva else {}))
