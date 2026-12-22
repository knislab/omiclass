#!/usr/bin/env python3
"""CUDA-only bootstrap for the pinned BulkRNABERT interpreter.

Keep this outside fingerprinted training code: an already-running CPU worker
must retain its source and checkpoint identities while this GPU repair is made.
"""
import os
import json
from contextlib import contextmanager
from pathlib import Path
import runpy
import sys
import hashlib

sys.dont_write_bytecode = True
FULL_RUNS = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON',
    sys.executable))
try:
    from omiclass.utils.native import settings, bert_python
    _native = settings()
    if _native and not os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON'):
        PYTHON = bert_python()
except ModuleNotFoundError:
    _native = {}
WORKER = FULL_RUNS.parent / 'omiclass/features/bulkrnabert_worker.py'


def configure_cuda(jax):
    # In JAX 0.4.19 JAX_PLATFORMS=gpu expands to both cuda and rocm.
    # Pin the actual config as well as the environment: the frozen worker sets
    # its environment to "gpu" after importing this already-configured JAX.
    os.environ['JAX_PLATFORMS'] = 'cuda'
    jax.config.update('jax_platforms', 'cuda')
    devices = jax.devices('cuda')
    if not devices or any(device.platform != 'gpu' for device in devices):
        raise RuntimeError('BulkRNABERT requires an available CUDA GPU; CPU fallback is disabled')
    return devices


def configure_runtime(environ=None):
    """Choose the CUDA bootstrap by default, retaining explicit custom runtimes."""
    environ = os.environ if environ is None else environ
    previous = environ.get('OMICLASS_BULKRNABERT_PYTHON')
    same_runtime = (previous and Path(previous).expanduser().parent.resolve() == PYTHON.parent.resolve()
                    and Path(previous).name in {'python', 'python3', 'python3.10'})
    if not previous or same_runtime:
        environ.setdefault('OMICLASS_BULKRNABERT_BASE_PYTHON', str(Path(previous or PYTHON).expanduser().absolute()))
        environ['OMICLASS_BULKRNABERT_PYTHON'] = str(Path(__file__).resolve())
    return environ['OMICLASS_BULKRNABERT_PYTHON']


@contextmanager
def worker_attention(args):
    """Keep the original worker and cache identity; bound only its GPU scratch."""
    sys.path.insert(0, str(FULL_RUNS.parent))
    from full_runs.tools.bulkrnabert_attention import bounded_attention
    import jax
    root = args[args.index('--root-dir') + 1]
    chunk = int(os.environ.get('OMICLASS_BULKRNABERT_QUERY_CHUNK_SIZE', '128'))
    # JAX 0.4.19 calls this configuration value "float32"; it canonicalizes
    # to Precision.HIGHEST. FP32 storage alone permits TF32 GEMMs on Ampere.
    # Cover every projection/FFN as well as attention, in this process only.
    with jax.default_matmul_precision('float32'), bounded_attention(root, chunk) as execution:
        execution=dict(execution,matmul_precision='highest',jax_precision_config='float32',
                       precision='FP32 inputs and highest multiplication precision')
        print('[bulkrnabert] attention execution: ' + json.dumps(execution), flush=True)
        yield


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == '-B':
        args.pop(0)
    worker=Path(args[0]).resolve() if args else None
    if (worker is None or worker.name!=WORKER.name or not worker.is_file() or
            hashlib.sha256(worker.read_bytes()).digest()!=hashlib.sha256(WORKER.read_bytes()).digest()):
        raise ValueError('CUDA bootstrap accepts only the existing BulkRNABERT worker script')
    if '--device' not in args or args[args.index('--device') + 1] != 'gpu':
        raise ValueError('CUDA bootstrap requires --device gpu; use the ordinary interpreter for explicit CPU tests')
    sys.path.insert(0, str(FULL_RUNS.parent))
    from omiclass.features.bulkrnabert_runtime import pydantic_compatibility
    root = args[args.index('--root-dir') + 1]
    os.environ['JAX_PLATFORMS'] = 'cuda'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    import importlib.util
    try:origin=importlib.util.find_spec('jax')
    except ValueError:origin=None  # an injected test/module may omit __spec__
    print('[bulkrnabert] bootstrap runtime: '+json.dumps(dict(
        executable=sys.executable,prefix=sys.prefix,
        configured_python=os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON'),
        jax_origin=origin.origin if origin else None)),flush=True)
    import jax
    sys.argv = args
    # Preserve the article wrapper's precision scopes and original arguments.
    previous = os.environ.get('OMICLASS_BULKRNABERT_BOOTSTRAPPED')
    try:
        with pydantic_compatibility(root), worker_attention(args):
            configure_cuda(jax)
            os.environ['OMICLASS_BULKRNABERT_BOOTSTRAPPED'] = '1'
            runpy.run_path(str(worker), run_name='__main__')
    finally:
        if previous is None:
            os.environ.pop('OMICLASS_BULKRNABERT_BOOTSTRAPPED', None)
        else:
            os.environ['OMICLASS_BULKRNABERT_BOOTSTRAPPED'] = previous


if __name__ == '__main__':
    if Path(sys.executable).absolute()!=PYTHON.absolute():
        os.execv(str(PYTHON),[str(PYTHON),'-B',str(Path(__file__).resolve()),*sys.argv[1:]])
    main()
