"""Selection-only continuation preserves scientific jobs, artifacts and spend history."""
import copy
from pathlib import Path

import pytest

from test_scheduler_scaling import producer,PRODUCER
from omiclass_runtime.benchmark_selection import EXCLUDED,restrict
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime.pool_continuation import prepare,guard
from omiclass_runtime.pool_queue import directory,execution_identity
from omiclass_runtime.stages import node_directory


def sample_graph(base):
    graph=copy.deepcopy(base);prep=graph['nodes'][0]['id'];nodes=[graph['nodes'][0]]
    for condition in ('none','limma','fsva_exact','frozen_quantile'):
        jobs=[]
        for family in ('omiclass','lr','svm','mlp','mlp_smote'):
            key='expression__'+condition+'__'+family
            node=dict(graph['nodes'][1],id='classify:'+key,stage='classify',key=key,
                dependencies=[prep],job=dict(id=key),classifier=family)
            nodes.append(node);jobs.append(node)
        nodes.append(dict(graph['nodes'][1],id='compare:'+condition,stage='compare',
            key='expression__'+condition,dependencies=[n['id'] for n in jobs],lane='cpu',
            configuration_ids=[n['key'] for n in jobs]))
        source=jobs[0]
        nodes.append(dict(graph['nodes'][1],id='predict:'+condition,stage='predict',
            source_job=dict(id=source['key']),dependencies=[source['id']]))
    nodes.append(dict(graph['nodes'][1],id='de',stage='classify',key='de__limma__omiclass'))
    graph['nodes']=nodes;return graph


def test_only_named_fits_and_predictions_are_removed_and_comparisons_are_separate(producer):
    before=sample_graph(producer['graph']);saved=copy.deepcopy(before)
    target,selection=restrict(before);assert before==saved
    nodes={n['id']:n for n in target['nodes']}
    assert selection['excluded_configurations']==list(EXCLUDED)
    assert len(selection['excluded_stage_ids'])==4
    assert len(selection['replaced_comparisons'])==2
    assert not any(n['stage']=='classify' and n['key'] in EXCLUDED for n in nodes.values())
    for condition in ('fsva_exact','frozen_quantile'):
        assert nodes['classify:expression__'+condition+'__omiclass'] in saved['nodes']
        assert nodes['compare:'+condition] in saved['nodes']
        assert 'predict:'+condition in nodes
    for family in ('lr','svm','mlp','mlp_smote'):
        for condition in ('none','limma'):
            assert 'classify:expression__'+condition+'__'+family in nodes
    assert nodes['de'] in saved['nodes']
    for old,key in selection['replaced_comparisons'].items():
        assert old not in nodes and nodes[key]['benchmark_primary']
        assert not set(nodes[key]['configuration_ids']) & set(EXCLUDED)
        assert nodes[key]['key'].endswith('__benchmark')
    assert all(set(n['dependencies'])<=nodes.keys() for n in nodes.values())


def test_unknown_downstream_comparison_consumer_fails_closed(producer):
    graph=sample_graph(producer['graph'])
    graph['nodes'].append(dict(graph['nodes'][0],id='unknown',dependencies=['compare:limma']))
    with pytest.raises(ValueError,match='Unsupported downstream'):
        restrict(graph)


@pytest.fixture
def historical(producer):
    graph=sample_graph(producer['graph'])
    # Keep the existing complete scientific input node; freeze the other complete
    # result via the same checksummed product contract used by runtime verifiers.
    excluded=next(n for n in graph['nodes'] if n['id']=='classify:expression__limma__omiclass')
    model=producer['model'];product=model.parent/'product.json'
    atomic(product,dict(status='complete',files={model.name:sha256(model)}))
    state=node_directory(graph['config'],excluded)/'state.json'
    atomic(state,dict(node=excluded['id'],status='complete',node_identity=identity(excluded),
        source_identity=identity(graph['source_manifest']),runtime_identity=producer['runtime'],
        result=dict(products=[dict(manifest=str(product),sha256=sha256(product))])))
    # Rewrite the original completed state's graph-independent node binding only
    # in this synthetic fixture; original run payloads are never rewritten by prepare.
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    atomic(producer['manifest'],graph)
    pool=directory(graph)
    atomic(pool/'budget-kept.json',dict(cycle=dict(charged_seconds=90)))
    atomic(pool/'claims/failure.json',dict(node=excluded['id'],failures=3,attempt=3))
    return dict(producer,graph=graph,excluded_state=state,
        preserved={str(p):sha256(p) for p in (state,model,product,producer['state'],
            producer['manifest'],pool/'budget-kept.json',pool/'claims/failure.json')})


def test_continuation_verifies_archived_completions_without_relabeling_or_reset(historical):
    result=prepare(historical['manifest'],historical['destination'],source_commit=PRODUCER,
                   execute=True,exclude_expression_omiclass=True)
    assert result['verified_completed']==2 and result['retained_verified_completed']==1
    assert result['archived_verified_completed']==1
    assert result['remaining_stages']==result['total_stages']-1
    graph=read(result['manifest']);doc=read(graph['config']['continuation']['manifest'])
    assert execution_identity(graph)==execution_identity(historical['graph'])
    assert graph['config']['run_tag']==historical['graph']['config']['run_tag']
    assert all(sha256(p)==h for p,h in historical['preserved'].items())
    assert doc['completed']['classify:expression__limma__omiclass']==sha256(historical['excluded_state'])
    assert doc['nodes_identity']==identity(graph['nodes'])
    guard(graph)
    from omiclass_runtime.pool_supervisor import state
    from omiclass_runtime.pool_index import scope
    with scope(graph):report=state(graph)
    assert report['unfinished']==result['remaining_stages']
    assert not any(n['key'] in EXCLUDED for n in graph['nodes'] if n['stage']=='classify')


def test_corrupted_excluded_payload_still_blocks_continuation(historical):
    historical['model'].write_text('corrupt')
    with pytest.raises(ValueError,match='integrity verification'):
        prepare(historical['manifest'],historical['destination'],source_commit=PRODUCER,
                execute=True,exclude_expression_omiclass=True)
    assert not historical['destination'].exists()


def test_policy_source_approval_rejects_unrelated_runner_changes(producer,monkeypatch):
    from omiclass_runtime import provenance
    original=provenance.source_inventory
    def changed(root):
        result=original(root);result['full_runs/model_runner.py']='unreviewed'
        return result
    monkeypatch.setattr(provenance,'source_inventory',changed)
    with pytest.raises(ValueError,match='Unreviewed benchmark/scientific source'):
        prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,
                execute=True,exclude_expression_omiclass=True)
    assert not producer['destination'].exists()


def test_archived_completions_survive_a_later_ordinary_continuation(producer):
    from omiclass_runtime.pool_continuation import FORMAT
    from omiclass_runtime.pool_verify import generation
    from omiclass_runtime.recovery import GitSource
    graph=copy.deepcopy(producer['graph'])
    archived=Path(graph['config']['roots']['results'])/'archived-state.json'
    atomic(archived,dict(status='complete',producer='unchanged historical producer'))
    completed={'completed':sha256(producer['state']),'archived':sha256(archived)}
    producers=dict.fromkeys(completed,identity(graph['source_manifest']))
    parent=producer['manifest'].parent/'parent.json'
    atomic(parent,dict(format=FORMAT,producer_git=GitSource(graph['config']['source_root'],PRODUCER).descriptor(),
        producer_source=graph['source_manifest'],target_source=graph['source_manifest'],
        producer_source_identity=identity(graph['source_manifest']),runtime=producer['runtime'],
        execution_identity=execution_identity(graph),nodes_identity=identity(graph['nodes']),
        config_identity=identity({k:v for k,v in graph['config'].items() if k not in {'continuation','_config_path'}}),
        completed=completed,completed_producers=producers,retry_credits={},
        files={str(archived):dict(generation=generation(archived),sha256=sha256(archived))}))
    graph['config']['continuation']=dict(manifest=str(parent),sha256=sha256(parent))
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    atomic(producer['manifest'],graph)
    result=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True)
    doc=read(read(result['manifest'])['config']['continuation']['manifest'])
    assert doc['completed']==completed and doc['completed_producers']==producers
    assert result['archived_verified_completed']==1
