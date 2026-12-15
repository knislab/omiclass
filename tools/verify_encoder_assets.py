#!/usr/bin/env python3
"""Verify external encoder assets without copying or changing them."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root, manifest, checksum=True):
    results = []
    for item in manifest['files']:
        path = root / item['path']
        observed = dict(path=item['path'], expected_bytes=item['bytes'])
        if not path.is_file():
            observed['status'] = 'missing'
        elif path.stat().st_size != item['bytes']:
            observed.update(status='size_mismatch', actual_bytes=path.stat().st_size)
        else:
            observed['status'] = 'present'
            if checksum:
                digest = hashlib.sha256()
                with path.open('rb') as f:
                    for block in iter(lambda: f.read(1024*1024), b''):
                        digest.update(block)
                observed['sha256'] = digest.hexdigest()
                observed['status'] = 'verified' if observed['sha256'] == item['sha256'] else 'checksum_mismatch'
        results.append(observed)
    return dict(format_version=1, status='passed' if all(r['status'] in {'present','verified'} for r in results) else 'failed',
                checksum=checksum, total_bytes=sum(x['bytes'] for x in manifest['files']), files=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'installation/assets.json')
    p.add_argument('--output',type=Path)
    p.add_argument('--sizes-only',action='store_true')
    args = p.parse_args()
    result = verify(args.models.expanduser(),json.loads(args.manifest.read_text()),not args.sizes_only)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
    for item in result['files']:
        if item['status'] not in {'present','verified'}:print(item['status']+': '+item['path'])
    if result['status'] != 'passed':raise SystemExit(1)


if __name__=='__main__':main()
