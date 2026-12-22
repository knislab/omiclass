#!/usr/bin/env python3
"""Inventory preserved results and prepare an opt-in exact-key cache bridge.

This writes NEW provenance only. It neither trains nor imports old completed
stage receipts as current receipts. Source changes must be explicitly reviewed.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--approved-changes',type=Path,required=True,help='Reviewed JSON list of source filenames')
    p.add_argument('--bindings',type=Path,help='JSON: original absolute path -> {path, sha256}')
    p.add_argument('--execute',action='store_true',help='Write new provenance/index; never write into the archive')
    args=p.parse_args()
    from omiclass_runtime.recovery import prepare
    from omiclass_runtime.io import sha256
    if not args.execute:
        print(json.dumps(dict(executed=False,archive=str(args.archive),destination=str(args.destination),
            note='Explicit --execute writes a new index, not scientific results or archive files'),indent=2))
        return
    doc=prepare(args.archive,args.destination,
                approved_changes=json.loads(args.approved_changes.read_text()),
                bindings=json.loads(args.bindings.read_text()) if args.bindings else None)
    print(json.dumps(dict(completed_units=doc['completed_units'],unique_keys=doc['unique_keys'],
        products=len(doc['extraction_products']),raw_native_candidates=doc['raw_native_candidates'],
        completed_stages=sum(r['status']=='complete' for r in doc['stages']),
        unfinished_stages=sum(r['status']!='complete' for r in doc['stages']),
        manifest=str(args.destination/'recovery.json'),sha256=sha256(args.destination/'recovery.json'),
        note=doc['validation']),indent=2))


if __name__=='__main__':main()
