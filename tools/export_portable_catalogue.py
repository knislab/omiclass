#!/usr/bin/env python3
"""Prepare a non-patient catalogue and a separate private protocol sidecar.

This offline maintainer tool never changes the legacy registry or any dataset.
The sidecar is an external input, not a source-distribution artifact.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def export(source, destination, private_directory):
    research = '/data01/private/projects/omiclass'
    public = '/data01/home/ls/katzm/omiclass-public'
    def convert(value, field=''):
        if isinstance(value, dict):
            return {k: convert(v,k) for k,v in value.items()}
        if isinstance(value, list):
            return [convert(v,field) for v in value]
        if isinstance(value,str):
            kind = 'metadata' if field in ('metadata','meta_path','label_metadata') else 'inputs'
            if value.startswith(public+'/data/'):
                return '${'+kind+'}/data/'+value[len(public+'/data/'):]
            if value.startswith(public+'/full_runs/resources/annotations/') or value.startswith(research+'/omiclass/data/'):
                return '${annotations}/'+Path(value).name
            if any(value.startswith(research+'/'+b) for b in ('BulkFormer','CellFM','BulkRNABert')):
                return '${models}/'+value[len(research+'/'):]
            if value.startswith(research+'/'):
                return '${'+kind+'}/research/'+value[len(research+'/'):]
            if value.startswith('/data01/private/projects/cll_drugs/'):
                return '${metadata}/cll_drugs/'+value[len('/data01/private/projects/cll_drugs/'):]
            if value.startswith(('/home/ls/katzm/','/data01/home/ls/katzm/')):
                return None if field in ('python_executable','rscript_path','r_library_path') else '${inputs}/legacy/'+Path(value).name
        return value
    registry=json.loads((source/'registry.json').read_text())
    profiles=json.loads((source/'profiles.json').read_text())
    fields=('sample_order','known_patient_pairs','input_adaptation')
    private=convert({k:registry['tasks']['cll/internal'][k] for k in fields})
    encoded=(json.dumps(private,sort_keys=True,indent=2)+'\n').encode()
    private_directory.mkdir(parents=True,exist_ok=True)
    (private_directory/'cll_protocol.json').write_bytes(encoded)
    for task in ('cll/internal','cll/dkfz'):
        for key in fields:
            registry['tasks'][task].pop(key,None)
        registry['tasks'][task]['private_protocol']=dict(path='${inputs}/protocols/cll_protocol.json',
            sha256=hashlib.sha256(encoded).hexdigest(),required=True)
    registry.pop('sources',None)
    # Preserve the retirement reason, without an old checkout artifact locator.
    for task in registry.get('retired_tasks',{}).values():
        task.pop('archived_definition',None)
    registry=convert(registry);registry['research_root']='${models}'
    registry['cpu_reference_protocol'].update(rscript_path=None,r_library_path=None)
    output={}
    for name,profile in profiles.items():
        effective=convert(copy.deepcopy(profile['effective']))
        for backend,folder in [('bulkformer','BulkFormer'),('cellfm','CellFM/CellFM-torch'),('bulkrnabert','BulkRNABert')]:
            effective.setdefault(backend,{})['root_dir']='${models}/'+folder
        effective['project']['out_dir']='${results}'
        if effective['project'].get('split_data_dir'):
            effective['project']['split_data_dir']='${results}'
        effective['bulkrnabert']['python_executable']=None
        if effective['bulkrnabert'].get('cache_dir'):
            effective['bulkrnabert']['cache_dir']='${cache}/encoders/bulkrnabert'
        output[name]=dict(effective=effective,source_sha256=profile['source_sha256'],
                         source=profile['source'].replace(research,'${inputs}/research'))
    destination.mkdir(parents=True,exist_ok=True)
    for name,document in [('registry.json',registry),('profiles.json',output)]:
        (destination/name).write_text(json.dumps(document,sort_keys=True,indent=2)+'\n')
    return len(registry['tasks']),len(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--private-directory',type=Path,required=True)
    args=p.parse_args()
    print(export(args.source,args.destination,args.private_directory))
