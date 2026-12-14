#!/usr/bin/env python3
"""Apply the reviewed payload to the single maintained source tree.

Default is read-only. Never detects quiescence from a stale state.json or an
unlocked file; the operator must first establish that ALL source users ended.
No production output, cache, receipt, queue or lock is migrated or removed.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import zipfile


def sha(content):return hashlib.sha256(content).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--source-users-quiescent',action='store_true',
        help='Confirm active and paused old workers/launchers no longer use this tree on ANY host')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'docs/benchmark_revision_manifest.json').read_text())
    payload=root/'docs/benchmark_revision_payload.zip'
    if sha(payload.read_bytes())!=manifest['payload_sha256']:raise ValueError('Integration payload checksum differs')
    changes=[];errors=[]
    with zipfile.ZipFile(payload) as archive:
        for record in manifest['files']:
            relative=record['path'];path=root/relative
            if not path.resolve().is_relative_to(root):raise ValueError('Integration path escapes source tree')
            new=archive.read(relative)
            if sha(new)!=record['new_sha256']:raise ValueError('Payload file checksum differs: '+relative)
            current=sha(path.read_bytes()) if path.is_file() else None
            if current==record['new_sha256']:continue
            if current!=record['old_sha256']:errors.append(relative)
            changes.append((path,new,record))
        if errors:raise ValueError('Source changed since review; preserve it and rebase the patch: '+', '.join(errors))
        print(json.dumps(dict(files_to_integrate=len(changes),checks_passed=True,
            blocked_until='All active/paused workers and launchers release the old source tree; see docs/BENCHMARK_REVISION_REVIEW.md'),indent=2))
        if not args.apply:return 0
        if not args.source_users_quiescent:
            raise ValueError('Refusing live-source replacement: establish quiescence on ALL hosts first')
        backup=root/'docs/integration_backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        for path,new,record in changes:
            if path.is_file():
                saved=backup/record['path'];saved.parent.mkdir(parents=True,exist_ok=True);saved.write_bytes(path.read_bytes())
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_name('.'+path.name+'.integration.tmp')
            if temporary.exists():raise ValueError('Prior integration temporary file preserved: '+str(temporary))
            with temporary.open('xb') as stream:
                stream.write(new);stream.flush();os.fsync(stream.fileno())
            if path.exists():os.chmod(temporary,path.stat().st_mode & 0o777)
            os.replace(temporary,path)
        print('Integrated source only. Old artifacts/caches/locks untouched. Backup: '+str(backup))
    return 0


if __name__=='__main__':raise SystemExit(main())
