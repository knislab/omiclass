#!/usr/bin/env python3
"""Certify exact existing BulkFormer products for a finite set of seed contracts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from omiclass_runtime.extraction_certificate import certify,contract
    from omiclass_runtime.io import identity,read
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifact-root',type=Path,required=True)
    p.add_argument('--product',type=Path,action='append',required=True)
    args=p.parse_args()
    key=identity(contract(read(args.product[0])['request']))
    path=args.artifact_root/'certified-seeds-v1'/(key+'.json')
    if path.exists():raise ValueError('Certificate already exists; choose a new artifact root')
    result=certify(args.product,path)
    print(str(path));print('Verified seeds:',result['seeds'])


if __name__=='__main__':main()
