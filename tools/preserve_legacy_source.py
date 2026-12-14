#!/usr/bin/env python3
"""Archive exact current source and CPU resume evidence without touching jobs.

Files are independent copies, not hardlinks. No environment, output, checkpoint,
cache or lock is moved. This does not relocate a paused process's import paths.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import stat


ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = (
    ('aml/internal', 11, 'expression', 'aml_internal_seed11_expression_fixed_six_v1'),
    ('als/internal', 61, 'expression', 'als_internal_seed61_expression_fixed_six_v1'),
    ('als/internal', 61, 'de', 'als_internal_seed61_de_fixed_six_v1'),
)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2), b''):
            value.update(block)
    return value.hexdigest()


def selected_files():
    paths = []
    for name in ('api.py', 'setup.cfg', 'pyproject.toml', 'MANIFEST.in',
                 'environment.yml', 'README.md'):
        p = ROOT/name
        if p.is_file():
            paths.append(p)
    for suffix in ('*.py', '*.R'):
        paths.extend((ROOT/'omiclass').rglob(suffix))
    home = ROOT/'full_runs'
    paths.extend(p for p in home.iterdir() if p.is_file() and p.suffix in {'.py', '.json', '.tsv'})
    for directory in ('_shared', 'tools', 'compatibility'):
        paths.extend(p for p in (home/directory).rglob('*')
                     if p.is_file() and p.suffix in {'.py', '.R', '.json'})
    # Entry points only: never descend into results, resources or test outputs.
    registry = json.loads((home/'registry.json').read_text())
    for task in registry['tasks']:
        for lane in ('cpu', 'gpu'):
            p = home/task/('run_'+lane+'.py')
            if p.is_file():
                paths.append(p)
    return sorted(set(paths))


def check_snapshot(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    if digest(directory/'manifest.json') != (directory/'manifest.sha256').read_text().strip():
        raise ValueError('Snapshot manifest checksum differs')
    bad = [name for name, expected in manifest['source_files'].items()
           if digest(directory/'source'/name) != expected]
    bad += [name for name, expected in manifest['evidence_files'].items()
            if digest(directory/'evidence'/name) != expected]
    if bad:
        raise ValueError('Snapshot files differ: '+str(bad))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path)
    args = parser.parse_args()
    if args.check:
        manifest = check_snapshot(args.check)
        print(json.dumps(dict(snapshot=str(args.check.resolve()), checked=True,
                              source_files=len(manifest['source_files']), jobs=manifest['configurations']), indent=2))
        return 0
    files = selected_files()
    sources = {str(p.relative_to(ROOT)):digest(p) for p in files}
    tree_id = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    directory = ROOT/'docs/legacy_source_snapshots'/tree_id
    if directory.exists():
        check_snapshot(directory)
        print(json.dumps(dict(snapshot=str(directory), existing_verified=True), indent=2))
        return 0
    evidence = {}
    jobs = []
    for task, seed, representation, key in CONFIGURATIONS:
        base = ROOT/'full_runs'/task/'results'/f'seed_{seed}'
        provenance = base/'cpu_provenance.json'
        data = json.loads(provenance.read_text())
        incompatible = {name:sha for name,sha in data['implementation'].items() if sources.get(name) != sha}
        if incompatible:
            raise ValueError('Current source does not match original CPU provenance: '+str(incompatible))
        attempt = base/'cpu'/(representation+'__none__omiclass')/'attempt_0001'
        manifests = ROOT/'stacking_optimization_audit/manifests'/key
        copy_paths = [provenance, attempt/'request.json', base/'shared/split.json',
                      manifests/'manifest.json', manifests/'manifest.sha256']
        for name in ('context.json',):
            p = base/'shared'/name
            if p.is_file():
                copy_paths.append(p)
        for p in copy_paths:
            evidence[str(p.relative_to(ROOT))] = digest(p)
        jobs.append(dict(task=task, seed=seed, configuration=representation+'__none__omiclass',
                         attempt=str(attempt), manifest=str(manifests/'manifest.json'),
                         required_python=data.get('python'), required_versions=data['versions'],
                         original_implementation_files=len(data['implementation'])))
    directory.mkdir(parents=True, exist_ok=False)
    for p in files:
        target = directory/'source'/p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        if target.stat().st_ino == p.stat().st_ino and target.stat().st_dev == p.stat().st_dev:
            raise AssertionError('Snapshot must not hardlink mutable source')
    for relative in evidence:
        target = directory/'evidence'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    manifest = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_root=str(ROOT), source_tree_id=tree_id, source_files=sources,
        evidence_files=evidence, configurations=jobs,
        code_bytes=sum(p.stat().st_size for p in files),
        source_users_relocated=False, processes_changed=False,
        preserved_artifacts='Original attempts, checkpoints, caches, recovered probabilities and locks remain at their original paths',
        resume_condition='Keep the original environment/resources. Existing paused processes must see the exact original root source before SIGCONT; '
                         'a snapshot alone does not redirect their imports. A fresh checkpoint restart must be explicitly pinned to this source with compatible data/output paths.')
    path = directory/'manifest.json'
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    (directory/'manifest.sha256').write_text(digest(path)+'\n')
    check_snapshot(directory)
    # Only the newly created archive is made read-only. Production modes stay as is.
    for p in sorted(directory.rglob('*'), key=lambda x:len(x.parts), reverse=True):
        p.chmod(0o555 if p.is_dir() else 0o444)
    directory.chmod(0o555)
    print(json.dumps(dict(snapshot=str(directory), source_tree_id=tree_id,
        source_files=len(sources), source_bytes=manifest['code_bytes'], evidence_files=len(evidence),
        configurations=jobs, original_provenance_verified=True,
        production_files_changed=False, source_users_relocated=False), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
