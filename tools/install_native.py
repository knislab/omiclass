#!/usr/bin/env python3
"""Install the full Linux x86_64 framework into a NEW, user-owned Conda prefix.

No shell initialization, existing environment repair, model downloads or training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_VERSION = '24.11.3-2'
BOOTSTRAP_SHA256 = '65af53dad30b3fcbd1cb1d4ad62fd3a86221464754844544558aae3a28795189'
BOOTSTRAP_URL = ('https://github.com/conda-forge/miniforge/releases/download/' +
                 BOOTSTRAP_VERSION + '/Miniforge3-' + BOOTSTRAP_VERSION + '-Linux-x86_64.sh')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def clean_environment(work):
    env = dict(os.environ)
    for key in list(env):
        if (key.startswith(('PYTHON', 'PIP_', 'R_LIBS', 'CONDA_', 'MAMBA_', 'OMICLASS_', 'JAX_', 'XLA_')) or
                key in {'R_HOME', 'R_PROFILE_USER', 'R_ENVIRON_USER', 'LD_LIBRARY_PATH',
                        'LD_PRELOAD', 'LIBRARY_PATH', 'CPATH', 'C_INCLUDE_PATH',
                        'CPLUS_INCLUDE_PATH', 'CUDA_HOME', 'CUDA_PATH', 'VIRTUAL_ENV'}):
            env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK='1',
               CONDARC=os.devnull, CONDA_SOLVER='libmamba', CONDA_CHANNEL_PRIORITY='flexible',
               CONDA_PKGS_DIRS=str(work / 'packages'), CONDA_ENVS_PATH=str(work / 'envs'),
               CONDA_REGISTER_ENVS='false', MPLBACKEND='Agg',
               MPLCONFIGDIR=str(work / 'cache/matplotlib'), XDG_CACHE_HOME=str(work / 'cache'),
               NUMBA_CACHE_DIR=str(work / 'cache/numba'), TMPDIR=str(work / 'tmp'))
    env['PATH'] = '/usr/local/bin:/usr/bin:/bin'
    env['SOURCE_DATE_EPOCH'] = '1704067200'
    for name in ['tmp', 'cache', 'packages', 'envs']:
        (work / name).mkdir(parents=True, exist_ok=True)
    return env


def run(command, log, env, cwd=ROOT):
    print('Running: ' + ' '.join(map(str, command)), flush=True)
    log = Path(log)
    if log.exists():
        attempt = 1
        while log.with_name(log.stem + f'.attempt-{attempt}' + log.suffix).exists():
            attempt += 1
        log.rename(log.with_name(log.stem + f'.attempt-{attempt}' + log.suffix))
    with Path(log).open('w') as f:
        result = subprocess.run(list(map(str, command)), cwd=cwd, env=env,
                                stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = Path(log).read_text(errors='replace')[-7000:]
        raise RuntimeError(f'Command failed ({result.returncode}); log: {log}\n{tail}')


def choose_conda(explicit, work, env):
    candidate = explicit or shutil.which('conda')
    if candidate:
        result = subprocess.run([str(candidate), '--version'], env=env,
                                text=True, capture_output=True)
        version = result.stdout.strip().split()[-1:]
        if result.returncode == 0 and version and int(version[0].split('.')[0]) >= 23:
            return str(Path(candidate).absolute())
        if explicit:
            raise ValueError('--conda requires Conda >=23 with the libmamba solver')
    bootstrap = work / 'miniforge.sh'
    if not bootstrap.is_file():
        print('Downloading pinned, SHA-256 verified Miniforge into installation workspace.', flush=True)
        pending = work / 'miniforge.sh.part'
        with urllib.request.urlopen(BOOTSTRAP_URL, timeout=90) as response, pending.open('wb') as f:
            shutil.copyfileobj(response, f)
        if digest(pending) != BOOTSTRAP_SHA256:
            raise ValueError(f'Miniforge checksum mismatch: {pending}')
        pending.replace(bootstrap)
    if digest(bootstrap) != BOOTSTRAP_SHA256:
        raise ValueError(f'Miniforge checksum mismatch: {bootstrap}')
    prefix = work / 'installer'
    if not (prefix / 'bin/conda').is_file():
        # This private prefix belongs to the installer-owned workspace. The
        # constructor cannot resume a half-created prefix itself.
        if prefix.exists():
            shutil.rmtree(prefix)
        # The constructor already passes --no-rc to its embedded mamba. Adding
        # CONDARC (even /dev/null) conflicts with that flag in Miniforge 24.11.
        # Keep the normal Conda isolation settings for subsequent operations.
        bootstrap_env = {k:v for k,v in env.items() if k != 'CONDARC' and not k.startswith('CONDA_')}
        bootstrap_env['CONDA_REGISTER_ENVS'] = 'false'
        run(['bash', bootstrap, '-b', '-p', prefix], work / 'bootstrap.log', bootstrap_env)
    return str(prefix / 'bin/conda')


def stage_source(destination):
    destination.mkdir()
    allowed = None
    if (ROOT / '.git').exists():
        result = subprocess.run(['git','-C',str(ROOT),'ls-files','-z','--cached','--others',
                                 '--exclude-standard','--','omiclass','omiclass_runtime'],
                                env=dict(os.environ,GIT_OPTIONAL_LOCKS='0'),capture_output=True,check=True)
        allowed = {p.decode() for p in result.stdout.split(b'\0') if p}
    for name in ['omiclass', 'omiclass_runtime']:
        for path in (ROOT / name).rglob('*'):
            relative = str(path.relative_to(ROOT))
            if (path.is_file() and (allowed is None or relative in allowed) and
                    (path.suffix in {'.py', '.R'} or path.name == 'SOURCE_PROVENANCE.md')):
                target = destination / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    for name in ['api.py', 'README.md', 'setup.py', 'setup.cfg', 'pyproject.toml']:
        shutil.copy2(ROOT / name, destination / name)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix', type=Path, required=True)
    p.add_argument('--models', type=Path, help='External BulkFormer/CellFM/BulkRNABert parent; never copied')
    p.add_argument('--conda', type=Path)
    p.add_argument('--resume', action='store_true', help='Resume only an installation owned by this installer')
    p.add_argument('--refresh-framework', action='store_true', help='With --resume, rebuild only Omiclass from this checkout')
    p.add_argument('--solve-only', action='store_true', help='Resolve dependencies without creating the environment')
    p.add_argument('--from-lock', action='store_true', help='Use checked-in exact Linux artifact locks')
    p.add_argument('--resolve', action='store_true', help='Maintainers: resolve the human-readable specification instead of artifact locks')
    p.add_argument('--package-cache', type=Path, help='Optional immutable Conda artifact cache; never an environment')
    p.add_argument('--pip-cache', type=Path, help='Optional pip download cache; never an environment')
    args = p.parse_args(argv)
    if args.refresh_framework and not args.resume:
        p.error('--refresh-framework requires --resume of an installer-owned prefix')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        p.error('This native dependency specification supports Linux x86_64 only')
    prefix = args.prefix.expanduser().absolute()
    work = prefix.parent / ('.' + prefix.name + '-install')
    manifest = work / 'installation.json'
    locks = ROOT / 'installation/locks/linux-64'
    if args.resolve and args.from_lock:
        p.error('--resolve and --from-lock are mutually exclusive')
    if args.resume and manifest.is_file():
        previous = json.loads(manifest.read_text())
        locked = previous.get('from_lock', False)
        if (args.from_lock and not locked) or (args.resolve and locked):
            p.error('Resume must retain the original installation mode')
        args.from_lock = locked
    elif not args.resolve:
        args.from_lock = args.from_lock or all((locks / name).is_file() for name in
                                              ['conda-explicit.txt', 'pip-requirements.txt'])
    specification = {str(f.relative_to(ROOT)): digest(f) for f in
        [ROOT / 'environment.yml', ROOT / 'installation/requirements-native.txt']}
    if args.from_lock:
        for f in [ROOT / 'installation/locks/linux-64/conda-explicit.txt',
                  ROOT / 'installation/locks/linux-64/pip-requirements.txt']:
            specification[str(f.relative_to(ROOT))] = digest(f)
    if args.resume:
        if not manifest.is_file():
            p.error('--resume requires this installer\'s installation.json')
        state = json.loads(manifest.read_text())
        if state.get('prefix') != str(prefix) or state.get('specification') != specification:
            p.error('Prefix/specification differs from the interrupted installation; choose a new prefix')
    else:
        if prefix.exists() or work.exists():
            p.error('Prefix/workspace already exists; choose a NEW prefix or explicitly --resume an owned install')
        work.mkdir(parents=True)
        state = dict(format_version=1, prefix=str(prefix), specification=specification,
                     from_lock=args.from_lock, completed=[])
        manifest.write_text(json.dumps(state, indent=2) + '\n')
    if args.models is None:
        stored = state.get('models_root') or state.get('native_configuration',{}).get('models_root')
        if stored:
            args.models = Path(stored)
    models_root = str(args.models.expanduser().absolute()) if args.models else None
    if models_root != state.get('models_root'):
        state['completed'] = [s for s in state['completed'] if s != 'assets']
    state['models_root'] = models_root
    state['package_cache'] = str(args.package_cache.expanduser().absolute()) if args.package_cache else str(work/'packages')
    state['pip_cache'] = str(args.pip_cache.expanduser().absolute()) if args.pip_cache else str(work/'cache/pip')
    env = clean_environment(work)
    if args.package_cache:
        cache = args.package_cache.expanduser().absolute()
        if (cache / 'conda-meta').is_dir() or (cache / 'pyvenv.cfg').is_file():
            p.error('--package-cache must be an artifact cache, not an environment')
        cache.mkdir(parents=True, exist_ok=True)
        env['CONDA_PKGS_DIRS'] = str(cache)
    if args.pip_cache:
        cache = args.pip_cache.expanduser().absolute()
        if (cache / 'conda-meta').is_dir() or (cache / 'pyvenv.cfg').is_file():
            p.error('--pip-cache must be a download cache, not an environment')
        cache.mkdir(parents=True, exist_ok=True)
        env['PIP_CACHE_DIR'] = str(cache)
    conda = choose_conda(args.conda, work, env)
    base_yaml = work / 'environment-base.yml'
    # The controlled public YAML keeps its single pip section last. Install pip
    # separately to retain artifact URLs/hashes and expose resolver failures.
    text = (ROOT / 'environment.yml').read_text()
    base_yaml.write_text(text.split('  - pip:\n')[0])
    if args.from_lock:
        command = [conda, 'create', '--yes', '--prefix', prefix, '--file', locks / 'conda-explicit.txt']
    else:
        command = [conda, 'env', 'create', '--prefix', prefix, '--file', base_yaml]
    if args.solve_only:
        run(command + ['--dry-run', '--json'], work / 'solve.json', env)
        print(f'Resolution succeeded. Evidence: {work / "solve.json"}')
        return

    def step(name, command, cwd=ROOT):
        if name not in state['completed']:
            run(command, work / (name + '.log'), env, cwd)
            state['completed'].append(name)
            manifest.write_text(json.dumps(state, indent=2) + '\n')

    # A failed refresh/asset check must never leave a previous success marker.
    state['status'] = 'installing'
    manifest.write_text(json.dumps(state, indent=2) + '\n')
    step('conda', command)
    if not (work / 'conda-explicit.txt').is_file():
        run([conda, 'list', '--prefix', prefix, '--explicit', '--sha256'], work / 'conda-explicit.txt', env)
    python = prefix / 'bin/python'
    env['PATH'] = str(prefix / 'bin') + os.pathsep + '/usr/local/bin:/usr/bin:/bin'
    env['R_HOME'] = str(prefix / 'lib/R')
    env['R_LIBS_USER'] = str(prefix / 'lib/R/library')
    env['R_ENVIRON_USER'] = env['R_PROFILE_USER'] = os.devnull
    requirements = locks / 'pip-requirements.txt' if args.from_lock else ROOT / 'installation/requirements-native.txt'
    constraints = work / 'conda-python-constraints.txt'
    if 'pip' not in state['completed']:
        # Protect Conda's Torch/numerics. Official Torch 2.5.1 has a Python
        # SymPy==1.13.1 requirement missing from its broad Conda metadata; allow
        # pip to correct SymPy/mpmath together and record them in its lock.
        run([python, '-I', '-B', '-c',
             'import importlib.metadata as m; print("\\n".join(sorted({d.metadata["Name"]+"=="+d.version for d in m.distributions() if d.metadata["Name"] and d.metadata["Name"].lower() not in {"sympy", "mpmath"}})))'],
            constraints, env, work)
    pip_command = [python, '-I', '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple',
                   '--only-binary=:all:', '--no-binary=umap-learn,session-info', '--no-build-isolation',
                   '--constraint', constraints, '--report', work / 'pip-report.json', '-r', requirements]
    if args.from_lock:
        pip_command += ['--require-hashes', '--no-deps']
    step('pip', pip_command)
    source = work / 'source'
    if args.refresh_framework or not source.exists():
        state['completed'] = [s for s in state['completed'] if s not in {'framework','pip-check'}]
        manifest.write_text(json.dumps(state, indent=2) + '\n')
    if 'framework' not in state['completed']:
        # Never trust a source tree left half-copied by an interrupted stage.
        # Persist invalidation before deleting it so a failed refresh resumes.
        if source.exists():
            shutil.rmtree(source)
        stage_source(source)
    step('framework', [python, '-I', '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', source], work)
    source_files = {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob('*'))
                    if p.is_file() and p.suffix in {'.py', '.R'} and
                    (p.relative_to(source).parts[0] in {'omiclass','omiclass_runtime'} or
                     p.relative_to(source)==Path('api.py'))}
    source_sha256 = hashlib.sha256(json.dumps(source_files,sort_keys=True).encode()).hexdigest()
    (work / 'framework-sources.json').write_text(json.dumps(source_files,indent=2) + '\n')
    state['framework_source_sha256'] = source_sha256
    config = dict(format_version=1, bert_python=str(python), source_root=str(ROOT),
                  models_root=str(args.models.expanduser().absolute()) if args.models else None,
                  specification=specification, framework_source_sha256=source_sha256)
    destination = prefix / 'share/omiclass'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'native.json').write_text(json.dumps(config, indent=2) + '\n')
    # Some binary wheels load the host's older C++ runtime before Conda's
    # numerical extensions. Select this prefix's ABI-compatible runtime first,
    # including with direct ``PREFIX/bin/python -I`` execution on compute nodes.
    site = prefix / 'lib/python3.10/site-packages'
    (site / 'omiclass_native.pth').write_text(
        'import omiclass.utils.native_bootstrap; omiclass.utils.native_bootstrap.initialize()\n')
    if args.models:
        step('assets', [python, '-I', '-B', ROOT / 'tools/verify_encoder_assets.py',
                       '--models', args.models.expanduser().absolute(), '--output', work / 'assets.json'])
    step('pip-check', [python, '-I', '-m', 'pip', 'check'], work)
    run([python, '-I', '-m', 'pip', 'freeze', '--all'], work / 'pip-freeze.txt', env)
    state['status'] = 'installed'
    state['native_configuration'] = config
    manifest.write_text(json.dumps(state, indent=2) + '\n')
    print(f'Installed: {prefix}\nEvidence and logs: {work}\n'
          f'Activate: conda activate {prefix}\n'
          'No GPU or scientific validation is implied by installation success.')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc))
