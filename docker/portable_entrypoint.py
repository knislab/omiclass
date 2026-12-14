"""Execute explicit argv as the submitting UID; write unique runtime provenance."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if not args:args=['python','-B','-m','omiclass_runtime','--help']
    configured=Path(os.environ['OMICLASS_LOGS_ROOT']) if os.environ.get('OMICLASS_LOGS_ROOT') else None
    # Fresh writable roots must remain empty until managed initialization binds
    # their ownership. A worker copies bootstrap provenance into its durable log.
    base=configured if configured and (configured/'.omiclass-runtime-owner.json').is_file() else Path(os.environ.get('TMPDIR','/tmp'))
    directory=base/'container-provenance';directory.mkdir(parents=True,exist_ok=True)
    versions={}
    for name in ('numpy','pandas','scikit-learn','torch','rpy2'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    record=dict(time=time.time(),uid=os.getuid(),gid=os.getgid(),argv=args,
        packages=versions,image=os.environ.get('OMICLASS_IMAGE_ID'),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    destination=directory/(str(time.time_ns())+'-'+uuid4().hex+'.json')
    destination.write_text(json.dumps(record,indent=2)+'\n')
    os.environ['OMICLASS_CONTAINER_PROVENANCE_FILE']=str(destination)
    os.execvp(args[0],args)


if __name__=='__main__':main()
