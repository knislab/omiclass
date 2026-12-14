#!/usr/bin/env python3
"""Extract compact existing ALS milestones; never alter logs or run models."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('time','monotonic','pid','event','stage','candidate','elapsed','samples',
          'stacking_outer_fold','stacking_oof_fold','outer_fold','iterations',
          'inner_folds','cache','key','iteration','total')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', choices=['expression','de'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in (11,61):
        source = ROOT/f'full_runs/als/internal/results/seed_{seed}/cpu/{args.configuration}__none__omiclass/attempt_0001/progress.jsonl'
        target = args.output_dir/f'{args.configuration}_seed{seed}_milestones.jsonl'
        if target.exists():
            raise ValueError('Preserve the prior audit; use a new output directory')
        start = time.monotonic();scanned=0;kept=0;first=None;last=None
        with source.open('rb') as stream,target.open('x') as out:
            while True:
                chunk = stream.readlines(8*1024**2)
                if not chunk:break
                for line in chunk:
                    scanned += len(line)
                    stacking = b'"stage": "stacking_' in line
                    outer = b'"stage": "outer_cv"' in line
                    candidate = b'"stage": "candidate"' in line
                    search = b'"stage": "bayesian_search"' in line and b'"iterations": 40' in line
                    if not (stacking or outer or candidate or search):continue
                    if b'"event": "heartbeat"' in line or b'"event": "bayesian_iteration"' in line:continue
                    try:data=json.loads(line)
                    except ValueError:continue
                    if data.get('event') not in {'stage_start','stage_end','cache_hit','cache_miss','exception','candidate_failed'}:continue
                    row={k:data[k] for k in FIELDS if k in data}
                    row['byte_offset']=scanned-len(line)
                    out.write(json.dumps(row,separators=(',',':'))+'\n');kept+=1
                    first=row.get('time') if first is None else first;last=row.get('time')
        summary=dict(configuration=args.configuration,seed=seed,source=str(source),bytes_scanned=scanned,
            milestones=kept,scan_seconds=time.monotonic()-start,
            first_record_utc=datetime.fromtimestamp(first,timezone.utc).isoformat() if first else None,
            last_record_utc=datetime.fromtimestamp(last,timezone.utc).isoformat() if last else None,
            model_fits=0,production_writes=False)
        target.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
