"""Asset requirements follow execution paths, without production inputs or fits."""
from pathlib import Path

import pytest

from omiclass_runtime import assets
from omiclass_runtime.config import ROOTS,activate,expand,load
from omiclass_runtime.io import read

REPO=Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    return load(overrides=dict(source_root=str(REPO),
        roots={key:str(tmp_path/key) for key in ROOTS}),environ={})


def test_prediction_only_inventory_excludes_retired_training_inputs(config):
    from omiclass_runtime.catalogue import bootstrap
    bootstrap(config)
    from _shared.third_cohort import target_spec
    data=read(REPO/'full_runs/config/registry.json')
    document=assets.inventory(config)
    target=target_spec('brca/scanb',data['tasks']['brca/scanb'])
    rows=[row for row in document['items'] if 'brca/scanb' in row['workflows']]
    assert {row['destination'] for row in rows}=={target['expression'],target['metadata']}
    assert not any('brca_tcga_scanb_v2/' in row['destination'] for row in document['items'])
    # Source training inputs are still required for the two source workflows.
    for task in ('brca/internal','brca/apollo'):
        for field in ('expression','metadata'):
            assert any(row['destination']==data['tasks'][task][field] and task in row['workflows']
                       for row in document['items'])
    # The shared IBD target metadata retains its original population and hash.
    ibd=data['tasks']['ibd/gse235236']
    row=next(row for row in document['items'] if row['destination']==ibd['metadata'])
    assert row['properties']['sha256']==ibd['metadata_sha256']
    assert row['properties']['samples']==ibd['metadata_sample_count']
    assert any(row['destination']==ibd['split']['holdout'] for row in document['items'])


def test_als_annotation_requirements_match_actual_worker_dependencies(config):
    from omiclass_runtime.catalogue import training_plan
    document=assets.inventory(config)
    expected='${annotations}/gencode_v34_GRCh38_hg38.csv'
    annotation=next(row for row in document['items'] if row['destination']==expected)
    known=read(REPO/'full_runs/config/assets.json')['known_properties'][expected]
    assert annotation['properties']==known
    assert not any('non_cancer_als/raw/gencode' in row['destination'] for row in document['items'])
    for task in ('als/internal','als/hiseq'):
        with activate(config):
            plan=training_plan(task,11,config)
            from _shared.inputs import dependency_paths
            dependencies=set(dependency_paths(plan))
        paths={expand(row['destination'],config['roots']) for row in document['items']
               if task in row['workflows'] and row['kind'].startswith('reference_')}
        assert paths=={expand(expected,config['roots'])}
        assert paths<=dependencies
        for job in plan['jobs']:
            assert job['kwargs']['normalization']['gene_lengths_path'] in paths


def test_scanb_preflight_uses_only_real_prediction_assets_and_checks_metadata(config):
    rows=[row for row in assets.inventory(config)['items'] if 'brca/scanb' in row['workflows']]
    for row in rows:
        path=Path(expand(row['destination'],config['roots']));path.parent.mkdir(parents=True,exist_ok=True)
        if row['kind']=='prediction_metadata':
            path.write_text('sample_id,label\n'+''.join(f'example_{i},LumA\n' for i in range(3052)))
            metadata=path
        else:path.write_text('gene_id,example_0\nGENE_A,1.0\n')
    def check():
        return assets.validate(config,tasks=['brca/scanb'],backends=['cpu'],hash_files=True)
    result=check()
    assert result['valid'] and len(result['items'])==2
    metadata.write_text('sample_id,label\nexample_0,LumA\n')
    assert any('metadata population differs' in row['errors'] for row in check()['items'])
    metadata.write_text('sample_id,wrong_label\nexample_0,LumA\n')
    assert any('required label column absent' in row['errors'] for row in check()['items'])
    metadata.unlink()
    assert any('missing' in row['errors'] for row in check()['items'])
    assert not Path(config['roots']['results']).exists()


@pytest.mark.parametrize('contents',[None,'altered annotation'])
def test_missing_or_corrupt_canonical_annotation_still_fails(config,monkeypatch,contents):
    document=assets.inventory(config)
    document['items']=[row for row in document['items'] if
                       row['destination']=='${annotations}/gencode_v34_GRCh38_hg38.csv']
    monkeypatch.setattr(assets,'inventory',lambda cfg:document)
    from _shared import compatibility
    monkeypatch.setattr(compatibility,'availability',lambda plan:({},{}))
    if contents is not None:
        path=Path(expand(document['items'][0]['destination'],config['roots']))
        path.parent.mkdir(parents=True);path.write_text(contents)
    result=assets.validate(config,tasks=['als/internal'],backends=['cpu'],hash_files=True)
    assert not result['valid']
    assert ('missing' if contents is None else 'checksum differs') in result['items'][0]['errors']
