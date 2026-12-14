"""Exercise the installed JAX 0.4.19 backend selector without GPU computation."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'full_runs'), str(ROOT)]
import jax
from jax._src import xla_bridge as bridge
from tools import bulkrnabert_cuda_python as bootstrap
from omiclass.features.bulkrnabert_worker import require_requested_backend

assert jax.__version__ == '0.4.19'
seen = []
class Client:
    platform = 'gpu'
    def devices(self): return [SimpleNamespace(platform='gpu', id=0)]

def initialize(platform):
    seen.append(platform)
    if platform == 'cuda': return Client()
    raise RuntimeError('NOT_FOUND: Could not find registered platform with name: "rocm". Available platform names are: CUDA')

bridge._init_backend = initialize
bridge._plugins_registered = True
jax.config.update('jax_platforms', 'gpu')
try:
    jax.devices('gpu')
except RuntimeError as error:
    assert "Unable to initialize backend 'rocm'" in str(error)
    assert seen == ['cuda','rocm']
    reproduced = str(error)
else:
    raise AssertionError('Original alias failure was not reproduced')
bridge._clear_backends()
seen.clear()
bootstrap.configure_cuda(jax)
assert seen == ['cuda']
assert jax.config.jax_platforms == 'cuda'
# The existing worker overwrites this environment variable after JAX import.
# Its GPU query must nevertheless use the already explicit CUDA config.
os.environ['JAX_PLATFORMS'] = 'gpu'
require_requested_backend(jax, 'gpu')
assert jax.devices('gpu') and jax.devices('cuda')
assert seen == ['cuda']

bridge._clear_backends()
seen.clear()
def unavailable(platform):
    seen.append(platform)
    raise RuntimeError('CUDA unavailable')
bridge._init_backend = unavailable
try:
    bootstrap.configure_cuda(jax)
except RuntimeError:
    assert seen == ['cuda']  # Neither ROCm nor CPU is tried.
else:
    raise AssertionError('Missing CUDA was incorrectly accepted')

print(json.dumps(dict(status='passed',jax=jax.__version__,jaxlib=importlib.metadata.version('jaxlib'),
    original_failure=reproduced,original_backends=['cuda','rocm'],fixed_backends=['cuda'],
    worker_environment_override_handled=True,no_cpu_fallback=True,
    jax_module=jax.__file__,jaxlib_module=__import__('jaxlib').__file__,
    gpu_hardware_used=False)))
