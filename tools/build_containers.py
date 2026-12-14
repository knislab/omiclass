#!/usr/bin/env python3
"""Build private local images from source-only authorized encoder contexts.

Default is a command preview. --execute builds; it never pushes/publishes.
No dataset, checkpoint, vocabulary or third-party weight enters a build context.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def source_context(source,destination,backend):
    source=Path(source).resolve();destination=Path(destination)
    markers={'bulkformer':['utils/BulkFormer.py','model/config.py'],
             'cellfm':['model.py','layers/utils.py'],
             'bulkrnabert':['multiomics_open_research/bulk_rna_bert/pretrained.py']}
    if any(not (source/name).is_file() for name in markers[backend]):
        raise ValueError('Incompatible source layout for '+backend)
    digests={}
    for path in sorted(source.rglob('*.py')):
        relative=path.relative_to(source)
        if any(part in ('.git','__pycache__','vendor','venv','.venv') for part in relative.parts):continue
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);digests[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=ROOT/'full_runs/config/assets.json'
    if manifest.is_file():
        folder={'bulkformer':'BulkFormer','cellfm':'CellFM/CellFM-torch','bulkrnabert':'BulkRNABert'}[backend]
        prefix='${models}/'+folder+'/'
        for key,val in json.loads(manifest.read_text())['known_properties'].items():
            if key.startswith(prefix) and key.endswith('.py'):
                relative=key[len(prefix):]
                if digests.get(relative)!=val['sha256']:
                    raise ValueError('Supplied source differs from audited implementation: '+relative)
    (destination/'.omiclass-source-context.json').write_text(json.dumps(dict(backend=backend,files=digests),sort_keys=True))
    return digests


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',action='append',choices=('cpu','bulkformer','cellfm','bulkrnabert'))
    p.add_argument('--bulkformer-source',type=Path);p.add_argument('--cellfm-source',type=Path)
    p.add_argument('--bulkrnabert-source',type=Path);p.add_argument('--tag',default='biu-v1')
    p.add_argument('--execute',action='store_true');p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv);images=args.image or ['cpu','bulkformer','cellfm','bulkrnabert']
    if args.execute:
        subprocess.run(['docker','info','--format','{{.ServerVersion}}'],check=True)
    with tempfile.TemporaryDirectory(prefix='omiclass-source-contexts-') as temporary:
        for image in images:
            command=['docker','build','-f',str(ROOT/'docker'/('Dockerfile.'+image)),
                     '--tag','omiclass-'+image+':'+args.tag]
            if image!='cpu':
                source=getattr(args,image+'_source')
                if source is None:
                    if args.execute:raise ValueError('Provide --'+image+'-source')
                    command+=['--build-context','encoder=SOURCE_ONLY_'+image.upper()]
                else:
                    context=Path(temporary)/image;context.mkdir()
                    source_context(source,context,image)
                    command+=['--build-context','encoder='+str(context)]
                command+=['--build-arg','CPU_IMAGE=omiclass-cpu:'+args.tag]
            command+=[str(ROOT)]
            print(shlex.join(command),flush=True)
            if args.execute:subprocess.run(command,check=True)
            if args.smoke:
                smoke=['docker','run','--rm','--user',str(os.getuid())+':'+str(os.getgid()),
                       'omiclass-'+image+':'+args.tag,'python','/opt/omiclass/smoke.py','--backend',image]
                print(shlex.join(smoke),flush=True)
                if args.execute:subprocess.run(smoke,check=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
