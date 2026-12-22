# Complete native installation

The native procedure installs Python 3.10, scientific Python/R, neural heads,
BulkFormer, CellFM and BulkRNABert in one NEW Conda environment on Linux x86_64.
It never repairs an existing environment or uses a laboratory environment or
CellFM vendor directory to supply dependencies. Models and upstream source stay
outside Git; see [encoder acquisition](encoders.md).
The pinned binary artifacts require glibc 2.28 or newer and a compatible host
NVIDIA driver for CUDA 12.4 GPU execution.

After the reviewed revision is published, a new public user can install all
software without an existing Conda installation:

```bash
git clone --branch public-release https://github.com/knislab/omiclass.git
cd omiclass
bash install.sh --prefix "$HOME/omiclass-env" --from-lock
"$HOME/omiclass-env/bin/python" -I -B -c 'import api; print(api.__file__)'
```

This installs the complete software stack; datasets and model assets are
external scientific inputs. Acquire the exact source/checkpoint assets using
[encoders.md](encoders.md), then register and verify them without reinstalling
packages:

```bash
bash install.sh --prefix "$HOME/omiclass-env" --models "$HOME/omiclass-models" --resume
```

If those assets are already present, supply `--models` in the initial installation
command instead. Use a NEW prefix; neither command repairs another environment.

The model parent contains `BulkFormer/`, `CellFM/` and `BulkRNABert/`. Omit
`--models` to acquire assets later, then configure paths explicitly or set
`OMICLASS_MODELS_ROOT`. The installer never downloads/copies model assets or
trains models. Provided assets are checked against `installation/assets.json`.

Conda >=23 with libmamba is used when available (`--conda /path/to/conda` selects
it). Otherwise a pinned, SHA-256 verified Miniforge is installed in the new
installation workspace. System Conda, permanent configuration, shell startup
files and existing environments are untouched. Conda 4.14's solver is not used.
The private Miniforge constructor receives no inherited Conda rc/solver settings;
an interrupted constructor is retried only within its installer-owned workspace.
Downloads are checksum-verified before the bootstrap script is published.
Activation assumes your shell has Conda initialized. Without activation, invoke
`$HOME/omiclass-env/bin/python` directly; this also works on another host that
mounts the same prefix at the same absolute path. The installer's private Conda
manager is not required to execute the installed framework.

Existing prefixes are refused. `--resume` only resumes an installer-owned
workspace with matching dependency specifications. Logs remain in the sibling
`.<prefix-name>-install/` directory. A resumed installation is not a scientific
validation result. If a dependency-stage failure interrupts installation, repeat
the same command with `--resume`; completed stages are retained. A failed refresh
or asset check leaves an `installing` status instead of a stale success marker.
`--package-cache` and `--pip-cache` can reuse download caches from another
installation attempt. They cannot point at an installed environment and never
use another environment's packages as runtime dependencies.

## Updating an existing managed installation

Run from the reviewed checkout after all processes using the prefix have ended:

```bash
bash install.sh --prefix "$HOME/omiclass-env" --resume --refresh-framework
```

This rebuilds Omiclass and refreshes its source manifest/startup configuration.
Completed Conda and pip dependency stages are retained; the dependency environment
is not reinstalled. Previously registered model paths are retained when `--models`
is omitted. Resume requires an installer-owned prefix and matching dependency
specifications. A checkout with changed dependency specifications needs the
installer's normal compatibility checks and may require a new prefix. Refreshing
does not transfer assets, launch work or re-key previous scientific checkpoints.

## Core RAM caching

The API and CLI enable a process-local RAM cache without requiring persistent
cache directories. `OMICLASS_MEMORY_CACHE_MB` is an integer number of MiB, defaults
to `128`, and can be set to `0` to disable RAM caching. Existing persistent cache
and checkpoint settings remain separate. No new dependencies or installation
commands are needed for these optimizations.

The budget applies **per live Python process**, including idle joblib workers and
parents that have populated caches. With a limit of B MiB and P such processes,
the aggregate charged cache limit is P × B MiB. For example, four workers plus one
parent permit 640 MiB at the default; 72 workers plus one parent permit 9.125 GiB.
Lower the per-process budget when many processes share a small machine:

```bash
export OMICLASS_MEMORY_CACHE_MB=32
```

Admission accounts for Python/container and array memory, keys, generations and
serialized size. Values that cannot be safely copied or fit the budget bypass
admission. In particular, mutable pandas object cells and unsupported extension
arrays do not enter the RAM cache. Correct ordinary computation remains available.
The cache budget is not a hard process or node RSS limit: input snapshots,
estimator fits, caller-owned returned copies, serialization/admission transients,
native-library allocations and Python allocator retention need additional RAM.
There is no shared global cache or automatic division of the budget across nodes.
See [Phase 1 execution details](migration/phase1-core-optimization.md).

## Dependencies and exact replay

Published artifact locks are used by default; `--resolve` is a maintainer option
for updating the human-readable specification. A resumed installation retains
its original mode. `environment.yml` includes the complete specification and
`installation/requirements-native.txt`. The installer separates Conda/pip steps
to retain artifact provenance. Manual installation must run from the source root
with `CONDA_CHANNEL_PRIORITY=flexible conda env create -f environment.yml`,
followed by activation and `python -m pip install --no-deps .`.
That manual path does not create the native configuration/C++ startup hook and
is not the validated complete native procedure. Use `install.sh` for the public
installation and for the supported locked environment.

Flexible priority avoids excluding the explicitly selected official Torch/CUDA
builds. Exact artifact replay avoids solving again:

```bash
bash install.sh --prefix "$HOME/omiclass-env-replay" \
  --models /absolute/path/to/models --from-lock
```

Native Torch 2.5.1/CUDA 12.4 is installed through Conda, with matching PyG wheels.
Its libraries and JAX's CUDA 12.2/cuDNN 8.9.7 pip libraries occupy separate
directories. BERT runs in a subprocess using the SAME Python environment, so
Torch's already loaded libraries are not inherited. Installing a different Torch
pip wheel can overwrite/conflict with JAX's exact NVIDIA pins and is unsupported.
BERT re-executes that same interpreter with its pinned pip CUDA library paths
before JAX loads. Conda's Torch Python metadata also requires SymPy 1.13.1;
the installer permits pip to correct SymPy/mpmath and freezes the other Conda
Python distributions during dependency resolution.
Arrow 19.0.1 is installed from its PyPI wheel. The Conda Arrow build loads a
`libglog.so.2` ABI incompatible with MindSpore 2.9; changing import order does
not resolve that conflict. The wheel avoids this shared-library collision.
A prefix-local `omiclass_native.pth` startup hook loads that prefix's
`libstdc++.so.6` before binary wheels can select an older host C++ runtime. It
also applies to isolated/direct Python execution, sets no global library paths,
and leaves system libraries unchanged.

The validated JAX/jaxlib 0.4.19 and Haiku 0.0.10 versions, CUDA-only selection,
full-context bounded attention and highest FP32 precision are retained. A
worker-local import adapter selects `pydantic.v1` for upstream BERT modules;
Omiclass keeps Pydantic 2. Upstream files, parameters and methods are not edited.
The shared joblib version must pass real checkpoint-loading validation.

The `foundation` and `all` pip extras declare the complete Python dependencies;
`neural` declares Torch alone for existing CPU heads. `pip install '.[all]'` declares
the Python dependencies but cannot install R or select the supported CUDA/PyG
combination. Plain `pip install .` retains the core Python distribution. The
default native procedure installs all framework features.

## Configuration and execution

`PREFIX/share/omiclass/native.json` records external assets, source checkout and
BERT interpreter. Explicit API/configuration paths override defaults. CellFM no
longer discovers a vendor directory by default; explicit historical settings
remain readable for replay.

Use `api.run` and `api.predict`. Direct local/Slurm execution uses
`runtime: "local"`; the managed installation supplies absolute Python/R paths.
Benchmark execution also needs the tracked source checkout and `full_runs`
helpers on compute nodes. A compatible host NVIDIA driver is still required.

Avoid inherited `PYTHONPATH`, foreign `R_HOME`/R libraries and CUDA library paths.
Validation scrubs these and checks dependency origins. A managed API rejects a
foreign `R_HOME` rather than silently using another installation.

## BIU native installation

Run these commands from the BIU checkout **after it contains the reviewed
installation revision**. The 48 transferred model assets are reused in place:

```bash
python3 tools/verify_encoder_assets.py --models "$HOME/omiclass_project/data/models"
bash install.sh --prefix "$HOME/omiclass_project/envs/omiclass-native" \
  --models "$HOME/omiclass_project/data/models" --from-lock
"$HOME/omiclass_project/envs/omiclass-native/bin/python" -I -B -m omiclass_runtime --help
```

Do not pass the site's Conda 4.14 executable with `--conda`; automatic detection
selects the private modern manager instead. No system Conda update, activation,
container, model transfer or administrator access is required. Rocky Linux 9.8,
glibc 2.34 and Linux x86_64 meet the binary platform requirements. The actual BIU
installation, filesystem behavior and GPU driver remain site validation tasks.
Measured software plus encoder assets requires about 17.5 GiB; allow roughly
50 GiB during installation for downloads/bootstrap/build headroom. This estimate
excludes cohort inputs and benchmark results.

For direct native Slurm execution, retain the existing portable directory and
resource configuration and set `runtime` to `"local"`. Invoke the planner with
the installed prefix's Python. Managed defaults supply absolute Python/R paths;
an explicit `commands.python` in a site config must also name this interpreter.
Remove container-specific `rscript`, `r_library` and `bert_python` overrides, or
point them at this same prefix's `bin/Rscript`, `lib/R/library` and `bin/python`.
`runtime: "local"` selects native execution **inside each Slurm allocation**;
Slurm still schedules the DAG, dependencies, CPU/GPU requests and concurrency.
Image paths are unused. CPU limits, partitions, memory and walltime stay in the
site configuration; the installer imposes no scheduler limits.

Inspect plans/scripts without submitting jobs:

```bash
"$HOME/omiclass_project/envs/omiclass-native/bin/python" -B -m omiclass_runtime \
  --config /absolute/path/to/your/native-site.json plan --json
```

An actual Slurm pilot on BIU is still required before a full benchmark. Never
carry a foreign `R_HOME`, `PYTHONPATH` or CUDA `LD_LIBRARY_PATH` into these jobs.

## Scientific input boundaries

Gene lengths, gene annotations and any selected gene sets are scientific input
assets, not environment dependencies. Provide `gene_lengths_path`,
`normalization.annotation_path` and `cellfm.gene_mapping_path` explicitly when
the selected protocol requires them. The historical surface-marker list remains
excluded pending resource review; its optional filtering mode is not certified
by this native installation validation. Symbol-based CellFM extraction and the
tested count/TPM routes do not require that excluded list.

## Bounded validation

Choose NEW output directories. These commands generate synthetic inputs and
small validation fits; they never launch full benchmarks or alter saved runs.

### Core and article regression tests

Run the suites in separate Python processes from the checkout. Historical
configuration-default tests intentionally use unmanaged defaults. A managed
prefix otherwise supplies absolute model paths, making those historical fixture
comparisons fail before training. The absent `OMICLASS_NATIVE_CONFIG` path below
changes defaults **only for each test command**; it does not edit the prefix's
configuration. Managed settings are tested separately by explicit fixtures in
`tests/test_native_installation.py`.

```bash
omiclass_test_prefix="$HOME/omiclass-env"
omiclass_test_tmp=$(mktemp -d /tmp/omiclass-tests.XXXXXXXX)
omiclass_test_suite() {
  env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD -u R_LIBS \
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLCONFIGDIR="$omiclass_test_tmp/matplotlib" \
    XDG_CACHE_HOME="$omiclass_test_tmp/cache" TMPDIR="$omiclass_test_tmp" \
    R_HOME="$omiclass_test_prefix/lib/R" \
    R_LIBS_USER="$omiclass_test_prefix/lib/R/library" \
    R_LIBS_SITE="$omiclass_test_prefix/lib/R/library" \
    R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null \
    OMICLASS_TEST_SVA_LIB="$omiclass_test_prefix/lib/R/library" \
    OMICLASS_TEST_RSCRIPT="$omiclass_test_prefix/bin/Rscript" \
    OMICLASS_NATIVE_CONFIG="$omiclass_test_tmp/unmanaged-settings-not-present.json" \
    "$omiclass_test_prefix/bin/python" -B -m pytest -q \
      --import-mode=importlib -p no:cacheprovider \
      --basetemp "$omiclass_test_tmp/$2" \
      --junitxml "$omiclass_test_tmp/$2.xml" "$1"
}
omiclass_test_suite tests core &&
omiclass_test_suite full_runs/tests article
```

Keep the JUnit files and logs outside Git. A sandbox may prohibit the local Unix
socket required by the optional forkserver cache regression; fork/spawn still run,
and the forkserver case can be run on an ordinary local shell. These are CPU,
synthetic and mocked-launcher regressions, not pretrained GPU extraction or
production benchmark runs. The complete native procedure and its CPU/GPU evidence
remain separate below.

```bash
python3 tools/validate_native.py --python "$HOME/omiclass-env/bin/python" \
  --models /absolute/path/to/models --output /absolute/new/cpu-validation

CUDA_VISIBLE_DEVICES=0 bash tools/validate_native_gpu.sh \
  --python "$HOME/omiclass-env/bin/python" --models /absolute/path/to/models \
  --output /absolute/new/gpu-validation
```

The GPU script loads real pretrained BulkFormer, CellFM 1/20 views and BERT with
deterministic synthetic full-vocabulary inputs, then validates transformations
and saved classifier replay. Missing CUDA fails; there is no CPU fallback.

For numerical comparison add `--reference-python /path/to/reference/python`,
`--reference-bert-python /path/to/historical-bert-venv/bin/python`, and for CPU R checks
`--reference-r-library /path/to/reference/R/library`. References supply numerical
baselines only; they never satisfy missing native dependencies.
Select the CUDA-enabled historical virtualenv's interpreter explicitly. Preserve
its virtualenv path: resolving its Python symlink can select a different base
environment with a CPU-only JAX library.

Evidence includes `summary.json`, per-stage logs, module origins, Python/R
versions, JUnit results and numerical discrepancies. Any failed comparison makes
the run fail. Mocked API tests and actual encoder/GPU checks are distinguished.

For a targeted retry, add `--model bulkrnabert` and write to a NEW output folder.
`--reuse-native /previous/bulkrnabert/native` reuses a passed native result
through a symlink and records its hashes. With an explicit reference interpreter,
`--reuse-bert-cache /previous/bulkrnabert/reference/cache/bert` copies only the
small cached reference embeddings into the new run; the extractor rechecks its
signatures and checksums. The old run stays unchanged. Only the BERT reference
worker and comparison run; other models and native extraction are skipped.
Full tokens and the reference API training/external prediction are checked again.

Measured disk use and validation outcomes are in
[the validation record](native-installation-validation.md). Retain provenance
before removing installation caches. Keep installed environments, model assets
and the benchmark source checkout.

[Historical installation evidence](installation-history.md) describes the older
core-only Python 3.9 investigation; it is not the current installation recipe.

Phase 2 adds no dependencies or laboratory environment discovery. The same
locked native installer includes incremental seeded Bayesian-search recovery
when a persistent checkpoint root is configured. Ordinary API/CLI use retains
bounded process-local caching; allocation pools remain optional. See the
[execution and recovery guide](migration/phase2-execution.md) for version gates,
checkpoint granularity, private CPU leases, spend limits and BIU examples.
Use a separate new prefix for validation when an existing installation must
remain unchanged. A framework-only refresh with `--resume --refresh-framework`
is available after review and does not reinstall the dependency environment.
The [Phase 2 validation record](migration/phase2-validation.md) includes the
completed four-protocol NVIDIA A2 validation and direct historical-reference
comparisons, including the corrected BulkRNABert reference from December 15.

Verified reuse of an existing experiment, without rewriting historical receipts,
is documented in [stage recovery](migration/stage-recovery.md). Recovery is an
explicit offline preparation step after a framework refresh; it requires the
original source, locked dependencies, inputs and retained artifacts.
