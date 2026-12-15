"""BERT-only compatibility scope; upstream assets and scientific code stay intact."""
from __future__ import annotations

import ast
from contextlib import contextmanager, ExitStack
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys
import sysconfig


def prepare_cuda_libraries(device):
    """Bind JAX's pinned pip CUDA libraries before the dynamic loader starts.

    Conda Torch's CUDA libraries remain untouched. Re-exec is essential: glibc
    reads LD_LIBRARY_PATH at process startup, not when JAX is imported later.
    """
    if device == 'cpu':
        return
    nvidia = Path(sysconfig.get_path('purelib')) / 'nvidia'
    directories = sorted(p for p in nvidia.glob('*/lib') if p.is_dir())
    if not directories:
        return  # Explicit unmanaged toolkit installations retain their policy.
    selected = os.pathsep.join(map(str, directories))
    if (os.environ.get('OMICLASS_BULKRNABERT_CUDA_LIBS') == selected and
            os.environ.get('LD_LIBRARY_PATH', '').startswith(selected)):
        return
    env = dict(os.environ)
    inherited = env.get('LD_LIBRARY_PATH')
    env['LD_LIBRARY_PATH'] = selected + (os.pathsep + inherited if inherited else '')
    compiler = nvidia / 'cuda_nvcc/bin'
    if compiler.is_dir():
        env['PATH'] = str(compiler) + os.pathsep + env.get('PATH', '')
    env['OMICLASS_BULKRNABERT_CUDA_LIBS'] = selected
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env['PYTHONNOUSERSITE'] = '1'
    # A legacy wrapper's Python scopes do not survive exec. The worker must
    # re-enter its own bounded-attention/highest-precision scope afterward.
    env.pop('OMICLASS_BULKRNABERT_BOOTSTRAPPED', None)
    os.execve(sys.executable, [sys.executable, '-I', '-B', *sys.argv], env)


class _V1Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        # Compile directly: do not modify upstream source or write adapted .pyc.
        tree = ast.parse(self.get_data(self.path), filename=self.path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if ((node.module == 'pydantic' or node.module.startswith('pydantic.')) and
                        node.module != 'pydantic.v1' and not node.module.startswith('pydantic.v1.')):
                    node.module = 'pydantic.v1' + node.module[len('pydantic'):]
        return compile(tree, self.path, 'exec', dont_inherit=True)


class _V1Finder(importlib.abc.MetaPathFinder):
    def __init__(self, root):
        self.root = Path(root).resolve()

    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'multiomics_open_research' and not fullname.startswith('multiomics_open_research.'):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.origin and spec.origin.endswith('.py'):
            source = Path(spec.origin).resolve()
            if not source.is_relative_to(self.root):
                raise ImportError(f'BulkRNABert source is outside configured root: {source}')
            spec.loader = _V1Loader(fullname, str(source))
        return spec


@contextmanager
def pydantic_compatibility(root):
    """Use Pydantic's supported v1 API only inside supplied upstream modules."""
    import pydantic
    if int(pydantic.__version__.split('.')[0]) < 2:
        yield
        return
    finder = _V1Finder(root)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


@contextmanager
def execution(root, device):
    """Retain CUDA selection, full-context query blocks and highest FP32 math."""
    with pydantic_compatibility(root), ExitStack() as stack:
        if device == 'gpu':
            os.environ['JAX_PLATFORMS'] = 'cuda'
        elif device == 'cpu':
            os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
        import jax
        if device == 'gpu':
            jax.config.update('jax_platforms', 'cuda')
            devices = jax.devices('cuda')
            if not devices or any(d.platform != 'gpu' for d in devices):
                raise RuntimeError('BulkRNABert requires CUDA; CPU fallback is disabled')
        if not os.environ.get('OMICLASS_BULKRNABERT_BOOTSTRAPPED'):
            from bulkrnabert_attention import bounded_attention
            stack.enter_context(jax.default_matmul_precision('float32'))
            chunk = int(os.environ.get('OMICLASS_BULKRNABERT_QUERY_CHUNK_SIZE', '128'))
            stack.enter_context(bounded_attention(root, chunk))
        yield


def cli():
    """Accept the existing interpreter-wrapper calling convention."""
    import runpy
    from omiclass.utils.native import bert_python
    args = sys.argv[1:]
    if args[:1] == ['-B']:
        args = args[1:]
    worker = Path(__file__).with_name('bulkrnabert_worker.py')
    if not args or Path(args[0]).resolve() != worker.resolve():
        raise ValueError('This command accepts only the Omiclass BulkRNABert worker')
    python = bert_python()
    if python != Path(sys.executable).absolute():
        os.execv(str(python), [str(python), '-B', str(worker), *args[1:]])
    sys.argv = [str(worker), *args[1:]]
    runpy.run_path(str(worker), run_name='__main__')
