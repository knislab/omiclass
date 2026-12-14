#!/usr/bin/env python3
"""Convert the four private local images to SIF, explicitly and without publishing.

For offline conversion, export Docker archives on the build host and use
--image cpu=docker-archive:///absolute/omiclass-cpu.tar (repeat for each image).
"""
import argparse
from pathlib import Path
import shlex
import subprocess


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-directory',required=True,type=Path)
    p.add_argument('--image',action='append',metavar='BACKEND=LOCAL_SOURCE',default=[])
    p.add_argument('--tag',default='biu-v1');p.add_argument('--executable',default='apptainer')
    p.add_argument('--execute',action='store_true');p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv)
    sources={backend:'docker-daemon://omiclass-'+backend+':'+args.tag for backend in
        ('cpu','bulkformer','cellfm','bulkrnabert')}
    if args.image:
        sources={}
        for value in args.image:
            name,sep,source=value.partition('=')
            if not sep or name not in ('cpu','bulkformer','cellfm','bulkrnabert'):
                p.error('--image requires BACKEND=LOCAL_SOURCE')
            if not source.startswith(('docker-daemon://','docker-archive://','/')):
                p.error('Use a local daemon, local Docker archive, or absolute local image path')
            sources[name]=source
    output=args.output_directory.expanduser().resolve()
    for name,source in sources.items():
        target=output/('omiclass-'+name+'-'+args.tag+'.sif')
        if target.exists():raise ValueError('Preserve existing image; choose another tag/output: '+str(target))
        command=[args.executable,'build',str(target),source]
        print(shlex.join(command),flush=True)
        if args.execute:
            output.mkdir(parents=True,exist_ok=True);subprocess.run(command,check=True)
        if args.smoke:
            smoke=[args.executable,'exec','--cleanenv',str(target),'python','/opt/omiclass/smoke.py','--backend',name]
            print(shlex.join(smoke),flush=True)
            if args.execute:subprocess.run(smoke,check=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
