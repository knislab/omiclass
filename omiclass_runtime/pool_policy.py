"""Pure allocation policy: dependency closure, fairness and measured admission."""
from collections import Counter


def terminal(nodes, records, verified, max_attempts):
    """Explain permanently unavailable work, including transitive dependants.

    An unrelated live allocation cannot resurrect an exhausted prerequisite.
    Interrupted attempts are deliberately not terminal.
    """
    blocked = {}
    for node in nodes:
        key = node['id']
        if verified(node):
            continue
        row = records.get(key, {})
        if node.get('availability') == 'blocked':
            blocked[key] = 'unavailable'
        elif row.get('failures', 0) >= max_attempts:
            blocked[key] = 'retry_limit'
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if node['id'] in blocked or verified(node):
                continue
            failed = [dep for dep in node['dependencies'] if dep in blocked]
            if failed:
                blocked[node['id']] = 'blocked_by:' + ','.join(failed)
                changed = True
    return blocked


def fair_order(nodes, records, served, priority, estimate):
    """Resume expensive partial work first; rotate equally ranked seed lanes."""
    remaining = list(nodes)
    counts = Counter(served)
    result = []
    while remaining:
        def key(node):
            old = records.get(node['id'], {})
            partial = old.get('status') in {'interrupted', 'failed'}
            lane = (node['task'], node['seed'])
            return (-priority(node), -int(partial), counts[lane],
                    -estimate(node), node['id'])
        chosen = min(remaining, key=key)
        result.append(chosen)
        counts[(chosen['task'], chosen['seed'])] += 1
        remaining.remove(chosen)
    return result


def memory_charge(row):
    """Admit against a live measured footprint plus its remaining safety reserve.

    Unsampled workers retain the entire initial estimate. A sampled worker may
    borrow unused allocation RAM, without granting concurrent admissions that
    same borrowed RAM. RSS is conservative when PSS is unavailable.
    """
    measured = row.get('observed_memory')
    estimate = row['reservation']['memory']
    return estimate if measured is None else max(int(measured * 1.2), estimate)


def estimate_remaining(request, history, record, checkpoint_seconds):
    estimate = request['estimated_seconds'] or history
    if record.get('status') in {'interrupted','failed'} or request.get('checkpointable'):
        # A checkpointable search can make progress over multiple allocations;
        # its previous total duration is not the minimum schedulable quantum.
        return min(estimate, checkpoint_seconds) if estimate else checkpoint_seconds
    return estimate
