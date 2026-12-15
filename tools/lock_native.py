#!/usr/bin/env python3
"""Freeze successful native installation artifact URLs and SHA-256 hashes."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def public_url(url):
    parsed=urlparse(url)
    if parsed.scheme!='https' or parsed.username or parsed.password:
        raise ValueError('Only public HTTPS artifact URLs may enter the lock')
    return url.split('#')[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'installation/locks/linux-64')
    args=p.parse_args()
    state=json.loads((args.workspace/'installation.json').read_text())
    if state.get('status')!='installed':raise ValueError('Only a completed, pip-check-clean install can be locked')
    prefix=Path(state['prefix'])
    conda=[]
    for path in sorted((prefix/'conda-meta').glob('*.json')):
        record=json.loads(path.read_text())
        url=public_url(record['url'])
        digest=record.get('sha256')
        if not digest:
            filename=Path(urlparse(url).path).name
            locations=[args.workspace/'packages'/filename]
            if record.get('package_tarball_full_path'):
                locations.append(Path(record['package_tarball_full_path']))
            if record.get('link',{}).get('source'):
                locations.append(Path(record['link']['source']).parent/filename)
            archive=next((p for p in locations if p.is_file()),None)
            if archive is None:raise ValueError(f'Cannot hash original Conda artifact: {filename}')
            digest=sha256(archive)
        conda.append(url+'#'+digest)
    report=json.loads((args.workspace/'pip-report.json').read_text())
    pip=[]
    for record in report['install']:
        info=record['download_info'];url=public_url(info['url'])
        digest=info['archive_info']['hashes']['sha256']
        pip.append(f"{record['metadata']['name']} @ {url} --hash=sha256:{digest}")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'conda-explicit.txt').write_text('# Linux x86_64 / Python 3.10. Exact native Conda artifacts.\n@EXPLICIT\n'+'\n'.join(conda)+'\n')
    (args.output/'pip-requirements.txt').write_text('# Exact pip closure on top of conda-explicit.txt.\n'+'\n'.join(sorted(pip,key=str.lower))+'\n')
    write=dict(format_version=1,conda_artifacts=len(conda),pip_artifacts=len(pip),
               files={p.name:sha256(p) for p in [args.output/'conda-explicit.txt',args.output/'pip-requirements.txt']})
    (args.output/'manifest.json').write_text(json.dumps(write,indent=2)+'\n')
    print(json.dumps(write,indent=2))


if __name__=='__main__':main()
