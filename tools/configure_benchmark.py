#!/usr/bin/env python3
"""Write a portable operational configuration without touching runtime roots."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main(argv=None):
    from omiclass_runtime.config import ROOTS,load
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True,help='Fresh external parent for shared writable/input roots')
    p.add_argument('--scratch',type=Path,required=True,help='Stable absolute node-local root on every compute node')
    p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runtime',choices=('local','docker','apptainer'),default='local')
    p.add_argument('--image-directory',type=Path);p.add_argument('--tag',default='biu-v1')
    p.add_argument('--run-tag',default='biu_fresh_v1')
    p.add_argument('--cpus',type=int,default=1);p.add_argument('--memory',default='4G');p.add_argument('--time',default='01:00:00')
    p.add_argument('--partition');p.add_argument('--account');p.add_argument('--gpu-partition')
    args=p.parse_args(argv)
    if not args.workspace.is_absolute() or not args.scratch.is_absolute():p.error('workspace and scratch must be absolute')
    if args.output.exists():p.error('Preserve the existing configuration; choose a new output file')
    images={}
    for name in ('cpu','bulkformer','cellfm','bulkrnabert'):
        if args.runtime=='docker':images['omiclass-'+name]='omiclass-'+name+':'+args.tag
        elif args.runtime=='apptainer':
            if not args.image_directory or not args.image_directory.is_absolute():p.error('Apptainer requires absolute --image-directory')
            images['omiclass-'+name]=str(args.image_directory/('omiclass-'+name+'-'+args.tag+'.sif'))
    default=dict(cpus=args.cpus,memory=args.memory,time=args.time)
    for key in ('partition','account'):
        if getattr(args,key):default[key]=getattr(args,key)
    overrides=dict(source_root=str(args.source.resolve()),run_tag=args.run_tag,runtime=args.runtime,images=images,
        roots={k:str(args.workspace/k) for k in ROOTS},resources=dict(default=default,
        scheduler=dict(array_size=1000,array_concurrency=8,max_concurrent_jobs=16)))
    overrides['roots']['scratch']=str(args.scratch)
    if args.gpu_partition:
        for backend in ('bulkformer','cellfm','bulkrnabert'):
            overrides['resources'][backend]=dict(partition=args.gpu_partition)
    config=load(overrides=overrides,environ={})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(config,indent=2)+'\n')
    print(args.output.resolve())
    return 0


if __name__=='__main__':raise SystemExit(main())
