"""Finite, verified seed equivalence; never infer independence for unseen seeds.

Certificates bind the complete input/assets/implementation/batching contract,
producer runtime and every witnessed seed. Both pooling protocols have distinct
contracts. CellFM and BulkRNABert are intentionally ineligible.
"""
import copy
from pathlib import Path

from .io import atomic, identity, read, sha256


def contract(spec):
    if spec.get('backend')!='bulkformer' or spec.get('output_kind')!='pooled':
        raise ValueError('Only pooled BulkFormer products can be certified')
    value=copy.deepcopy(spec)
    value['foundation'].pop('extraction_seed',None)
    value['foundation'].pop('seed_policy',None)
    value['encoder'].pop('random_state',None)
    return value


def certify(paths, destination):
    from .products import verify
    from omiclass.foundation.io import load_frame
    import numpy as np
    rows=[];reference=None;spec=None;producer=None;seeds=set()
    for value in paths:
        path=Path(value).absolute();doc=read(path)
        verify(doc,doc['request'],path.parent)
        neutral=contract(doc['request'])
        if spec is not None and (neutral!=spec or doc['producer']!=producer):
            raise ValueError('Extraction contracts or producer runtimes differ')
        frame=load_frame(path.parent/'features.npz')
        if reference is not None:
            if not frame.index.equals(reference.index) or not frame.columns.equals(reference.columns):
                raise ValueError('Extraction schema/order differs')
            np.testing.assert_array_equal(frame.to_numpy(),reference.to_numpy())
        spec,producer,reference=neutral,doc['producer'],frame
        seeds.add(doc['request']['foundation']['extraction_seed'])
        rows.append(dict(path=str(path),sha256=sha256(path)))
    if len(seeds)<2:raise ValueError('At least two distinct witnessed seeds are required')
    result=dict(format='omiclass-extraction-seeds-v1',contract=spec,contract_id=identity(spec),
                producer=producer,seeds=sorted(seeds),witnesses=rows,reference=rows[0])
    atomic(destination,result)
    return result


def find(spec, artifacts):
    if spec.get('backend')!='bulkformer' or spec.get('output_kind')!='pooled':return None
    neutral=contract(spec)
    path=Path(artifacts)/'certified-seeds-v1'/(identity(neutral)+'.json')
    if not path.exists():return None
    doc=read(path)
    if doc.get('format')!='omiclass-extraction-seeds-v1' or doc['contract']!=neutral:
        raise ValueError('Extraction seed certificate differs')
    if spec['foundation']['extraction_seed'] not in doc['seeds']:return None
    for witness in doc['witnesses']:
        if sha256(witness['path'])!=witness['sha256']:
            raise ValueError('Extraction seed certificate witness changed')
    return Path(doc['reference']['path'])
