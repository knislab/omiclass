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
import shutil

sys.dont_write_bytecode = True
FULL_RUNS = Path(__file__).resolve().parents[1]
_legacy_python = FULL_RUNS / 'resources/runtime/bulkrnabert_cuda_0419/bin/python'
PYTHON = Path(os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON',
    str(_legacy_python if _legacy_python.is_file() else Path('/opt/bert/bin/python')
        if Path('/opt/bert/bin/python').is_file() else sys.executable)))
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
        environ['OMICLASS_BULKRNABERT_PYTHON'] = shutil.which('omiclass-bulkrnabert-python') or str(Path(__file__).resolve())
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
    if not args or Path(args[0]).resolve() != WORKER:
        raise ValueError('CUDA bootstrap accepts only the existing BulkRNABERT worker script')
    if '--device' not in args or args[args.index('--device') + 1] != 'gpu':
        raise ValueError('CUDA bootstrap requires --device gpu; use the ordinary interpreter for explicit CPU tests')
    os.environ['JAX_PLATFORMS'] = 'cuda'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    import jax
    configure_cuda(jax)
    sys.argv = args
    # Run the original, unchanged worker and all its original arguments.
    with worker_attention(args):
        runpy.run_path(str(WORKER), run_name='__main__')


if __name__ == '__main__':
    if Path(sys.executable).absolute()!=PYTHON.absolute():
        os.execv(str(PYTHON),[str(PYTHON),'-B',str(Path(__file__).resolve()),*sys.argv[1:]])
    main()
