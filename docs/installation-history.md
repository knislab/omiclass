# Installation and validation

> Historical core-only Python 3.9 audit. Use [the current native installation](installation.md)
> for the complete framework. Instructions below are retained as evidence.

Use a new, user-owned environment. The current baseline is Linux/Python 3.9, NumPy 1.26, pandas 2.2, SciPy 1.13, sklearn 1.5, imbalanced-learn 0.12.3 or later within 0.12, XGBoost 2.1 and LightGBM 4.5. Package bounds preserve this dependency family; they are not a guarantee of arbitrary binary/model compatibility. Docker and real encoder/GPU execution require separate verification.

From the source root, `python -m pip install .` installs core dependencies. `python -m pip install -e .` supports development. To build an archive/wheel in a new environment, use `python -m pip wheel --no-deps .`; build isolation may obtain setuptools/wheel. Neither command downloads model checkpoints.

The build uses setuptools namespace-package discovery and keeps the existing top-level `api` module. R scripts are package resources in `omiclass.batch` and `omiclass.de`. The standalone BulkRNABert worker is included as Python source. Gene annotations, surface-marker data and old examples are deliberately omitted pending permissions; see [licensing](licensing.md).

## Conda installation on knislab05

Use a recent Conda with its libmamba solver. This does not require Micromamba or an environment clone. Conda 4.14 uses the classic solver by default; its `--experimental-solver` interface is different from modern `--solver`, and setting `CONDA_SOLVER=libmamba` does not install the missing solver plugin. Strict channel priority helps but does not replace the solver.

If the only available Conda is the system 4.14 installation, this installs a separate, versioned Miniconda into a **new** user-owned prefix. It does not update system Conda, an existing environment, shell startup files, or the user's Conda configuration. These bootstrap commands assume Linux x86_64:

```bash
omiclass_conda_prefix="$HOME/.local/omiclass-conda-25.3.1"
if [ -e "$omiclass_conda_prefix" ]; then
    echo "Choose a new Conda prefix; this path already exists." >&2
    exit 1
fi
omiclass_bootstrap_tmp=$(mktemp -d /tmp/omiclass-conda.XXXXXX)
curl --fail --location \
  https://repo.anaconda.com/miniconda/Miniconda3-py311_25.3.1-1-Linux-x86_64.sh \
  --output "$omiclass_bootstrap_tmp/miniconda.sh"
bash "$omiclass_bootstrap_tmp/miniconda.sh" -b -p "$omiclass_conda_prefix"
source "$omiclass_conda_prefix/etc/profile.d/conda.sh"
export CONDA_ENVS_PATH="$omiclass_conda_prefix/envs"
export CONDA_PKGS_DIRS="$omiclass_conda_prefix/pkgs"
conda --version
```

With that separate Conda, or an already available modern Conda, run:

```bash
cd /home/ls/katzm/omiclass-public
git branch --show-current  # must be public-release; do not switch a dirty checkout
export CONDA_SOLVER=libmamba
export CONDA_CHANNEL_PRIORITY=strict
export PYTHONNOUSERSITE=1  # exclude unrelated packages in ~/.local

# Bounded resolution check; a timeout exits with status 124.
timeout --signal=TERM --kill-after=30s 10m \
  conda env create --dry-run -f environment.yml

# Only proceed after a successful dry run; do not overwrite an existing environment.
conda env create -f environment.yml
conda activate omiclass_env
python -m pip install .
python -m pip check
```

The YAML's `nodefaults` entry prevents channels from the user's configuration, including `defaults`, from being appended. Channel order is conda-forge, then bioconda, as [Bioconda recommends](https://bioconda.github.io/). Set strict priority for the command/session as above; a top-level `channel_priority` key is not a portable Conda 4.14 environment-file setting. These commands do not run `conda config --set`.

On a GPU host, Conda may select CUDA builds of XGBoost/LightGBM automatically. To deliberately create the core CPU variant, use `CONDA_OVERRIDE_CUDA="" conda env create -f environment.yml` instead. This only affects Conda's hardware detection during resolution; it does not install a foundation encoder stack or change the classifiers' configured devices.

The YAML is a bounded environment specification, not a complete lockfile. After successful validation, capture the exact platform/build solution outside the checkout:

```bash
omiclass_validation_tmp=$(mktemp -d /tmp/omiclass-validation.XXXXXX)
conda list --explicit > "$omiclass_validation_tmp/conda-linux-64-explicit.txt"
python -m pip freeze > "$omiclass_validation_tmp/pip-freeze.txt"
```

The explicit file is platform-specific and covers Conda packages; retain the Omiclass source revision and pip inventory as well. Recreating a new prefix from such a file is not cloning an existing environment.

## Environment compatibility audit

The existing major/minor constraints agree with `setup.cfg`; `setup.py` delegates to setuptools, and `pyproject.toml` declares the matching build tools. No scientific dependency was removed or moved to pip to simplify solving. Broadening these pins would change the public package's declared dependency family.

| Dependencies | Compatibility assessment |
| --- | --- |
| Python 3.9 / NumPy 1.26 / pandas 2.2 / SciPy 1.13 | Compatible release families. [SciPy 1.13 requires Python >=3.9 and NumPy >=1.22.4](https://docs.scipy.org/doc/scipy-1.13.1/release/1.13.0-notes.html); retain the existing versions. |
| scikit-learn 1.5 / imbalanced-learn 0.12 | Require imbalanced-learn >=0.12.3: [that patch added sklearn 1.5 compatibility](https://imbalanced-learn.org/stable/whats_new.html#version-0-12-3). Earlier 0.12 patches were allowed by both declarations; both lower bounds are now corrected. |
| XGBoost 2.1 / LightGBM 4.5 / scikit-optimize 0.10 | No conflicting Python/NumPy/SciPy bounds found; both Conda and Python dependency resolution succeeded within these families. CPU/GPU binary availability is separate from framework device selection. |
| R 4.3 / rpy2 3.5 | Matching Python 3.9/R 4.3 Conda builds exist. Retain rpy2 <3.6 and the R minor pin. |
| limma / edgeR / sva / BiocParallel | [Bioconductor 3.18 supports R 4.3](https://www.bioconductor.org/news/bioc_3_18_release/). Resolved together to limma 3.58.1, edgeR 4.0.16, sva 3.50.0, BiocParallel 1.36.0; R-version build constraints make extra guessed pins unnecessary. |

On 2026-11-22, an isolated Conda 25.5.1/libmamba 25.4.0 resolved the original YAML's dependency constraints in 23 seconds using the two intended channels with strict priority. The corrected constraints resolved in 18 seconds with CUDA detection disabled and 24 seconds with the host GPU visible. Conda 4.14's classic-solver check was stopped at 45 seconds without a result. This supports old-solver/search-space cost as the main explanation for the prolonged solve, not an inherent conflict between the declared numerical/R versions. It does not reproduce every configuration on knislab05.

The standalone validation binary cannot execute `conda env create` because its environment installer module is absent. The successful checks used `conda create` with the YAML dependency strings as individual arguments and `--override-channels -c conda-forge -c bioconda`; the YAML itself was also parsed with Conda 4.14. These checks preserve Conda's `=major.minor` wildcard semantics. The corrected Python package also passed a clean Python 3.9 pip resolution dry run and a wheel build/install with its API module, 104 catalogue entries, and R resources checked outside the source tree. A resolution dry run or metadata-only wheel check alone does not establish runtime success.

An actual fresh CPU environment was then created under `/tmp` from the corrected YAML's constraints using that equivalent `conda create` command, with CUDA detection and environment registration disabled. Installation took 78 seconds. Normal `python -m pip install` of a staged copy of this checkout passed with build isolation and user-site packages disabled; staging kept build/egg-info files out of the working checkout. `pip check`, installed-package imports outside the checkout, synthetic SMOTE/RF, XGBoost and LightGBM CPU fit/predict checks, and rpy2/pandas round-trip conversion passed. The installed versions included Python 3.9.23, NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, sklearn 1.5.2, imbalanced-learn 0.12.4, XGBoost 2.1.4, LightGBM 4.5.0, lifelines 0.30.0 and rpy2 3.5.11.

All five declared R packages loaded, synthetic native edgeR/limma-voom and batch-correction calculations passed, and the existing packaging/exact-fSVA tests passed: **11 tests**, including native fit/save/reload/application. All **818 planned configurations** (98 CPU, 720 GPU) across the local runners' 23 tasks passed schema validation without training or writing experiment outputs. This validates a fresh CPU dependency/runtime installation on this host, not the exact modern `conda env create` CLI path, Docker, all experimental inputs, Torch heads, real encoders, GPU binaries, or a fresh installation on knislab05. No full experiment was launched.

## Dependency groups

| Group | Scope |
| --- | --- |
| Core | Declared NumPy/pandas/SciPy/sklearn, RF/XGBoost/LightGBM/skopt/imbalanced-learn, configuration, plotting, requests, statsmodels and lifelines dependencies. No R import is needed merely to enumerate the API catalogue. |
| `foundation` | Torch for existing CPU neural heads. This alone is not a complete encoder installation. |
| `bulkformer` | Torch, Torch Geometric, torch-sparse and performer-pytorch. Sparse wheels must match Torch/CUDA/platform; source compilation may be required. Encoder source/assets are separate. |
| `cellfm` | Common Torch dependency only. The exact compatible PyTorch port and its MindSpore/Scanpy/Numba dependencies must come from a verified port manifest; this remains an acquisition blocker. |
| `r` | Python rpy2 bridge only. Install compatible R and its packages separately. |
| `io` | Parquet/Excel dependencies (`pyarrow`, `openpyxl`). |
| `test` | pytest and wheel. Neural tests also need `foundation`. |

BulkRNABert runs in an explicitly configured separate interpreter with JAX, Haiku (`dm-haiku`), NumPy, pandas, joblib and the matching `multiomics_open_research` installation. Follow the pinned upstream installation requirements in that separate environment. No guessed JAX/MindSpore version is presented as verified. [Encoder setup](encoders.md) lists required assets and unresolved revision checks.

## R

`environment.yml` declares R 4.3, rpy2, jsonlite, limma, edgeR, sva and BiocParallel alongside core dependencies. Create it from the source root, activate `omiclass_env`, then `python -m pip install .`. The file does not install the package automatically or reference a research-server environment.

RNA DE uses limma-voom/edgeR through rpy2. Transductive correction uses limma/jsonlite. Native exact fSVA uses a compatible `Rscript`, sva, jsonlite and BiocParallel; configure the executable/library explicitly and retain the fitted sva version for replay. Missing dependencies raise errors rather than install packages or change scientific settings. Native-R numerical validation is distinct from tests of dependency guards or mocked R bridges.

For a fresh-environment smoke check, use a temporary working/cache directory so imports cannot silently come from the checkout. Remove inherited `PYTHONPATH`/R-library overrides before activation if they point at another environment.

```bash
omiclass_smoke_tmp=$(mktemp -d /tmp/omiclass-smoke.XXXXXX)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$omiclass_smoke_tmp/matplotlib"
export XDG_CACHE_HOME="$omiclass_smoke_tmp/cache"
export TMPDIR="$omiclass_smoke_tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$omiclass_smoke_tmp"
python -I -B - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import sys
import api
from omiclass.pipeline.runner import run_pipeline
from rpy2 import robjects as ro
assert Path(api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert callable(api.run) and callable(run_pipeline)
assert len(api.foundation_configurations()) == 104
dist = metadata.distribution("omiclass")
for name in ("omiclass/de/limma_voom_de.R", "omiclass/batch/limma_correction.R",
             "omiclass/batch/fsva_exact.R"):
    assert Path(dist.locate_file(name)).is_file(), name
assert bool(ro.r('getRversion() >= "4.3" && getRversion() < "4.4"')[0])
print("Python:", sys.executable, "\nInstalled API:", api.__file__)
print(ro.r("R.version.string")[0])
PY
Rscript --vanilla -e 'stopifnot(getRversion() >= "4.3", getRversion() < "4.4"); for (p in c("jsonlite", "limma", "edgeR", "sva", "BiocParallel")) { library(p, character.only=TRUE); cat(p, as.character(packageVersion(p)), "\n") }; stopifnot(is.function(sva::fsva)); BiocParallel::register(BiocParallel::SerialParam())'
```

## CPU/GPU manuscript runners

The local `full_runs` infrastructure is not part of the installed Python package. It imports this checkout via its entry points and has additional requirements beyond a core API import:

- CPU comparisons include `ArticleMLPClassifier`, backed by Torch, as well as the native tree/SVM/LR families. Install the existing `foundation` extra even for this CPU lane. Parquet inputs require PyArrow, supplied by the `io` extra: `python -m pip install '.[foundation,io]'` from the source root. CPU-only Torch wheels can be selected separately from the official PyTorch index before installing these extras.
- GPU allocation is for the frozen encoders; the neural classifier heads keep their CPU protocols. BulkFormer needs a CUDA-compatible Torch build, Torch Geometric, torch-sparse and performer-pytorch plus its exact source/checkpoint resources. `.[bulkformer]` declares common packages but cannot select a compatible Torch/CUDA/sparse-wheel combination for the machine.
- CellFM needs the exact compatible PyTorch port and its manifest, including any MindSpore/Scanpy/Numba imports. The `cellfm` extra supplies Torch only. BulkRNABert uses its configured **separate Python interpreter** with matching JAX/jaxlib, dm-haiku and `multiomics_open_research` dependencies. Installing JAX into `omiclass_env` does not configure that worker.

Keep hardware/encoder-specific requirements in optional configurations based on the verified vendor manifests. The main YAML should retain the portable core/R environment. No universal GPU YAML is supplied here because the required encoder revisions and binary combinations are not certified; see [encoder setup](encoders.md). Merely installing a CUDA toolkit does not complete these workflows.

`full_runs/registry.json` records absolute resource paths. Its `cpu_reference_protocol` points at a `viz_env` Rscript and a private sva library, so activating the new environment alone does not redirect exact-fSVA. Use the runner's existing `--settings /absolute/path/settings.json` relocation mechanism, with these entries in `path_replacements` after activation:

```json
{
  "path_replacements": {
    "/data01/home/ls/katzm/.conda/envs/viz_env/bin/Rscript": "/absolute/new/omiclass_env/bin/Rscript",
    "/data01/private/projects/omiclass/experiments/reference_preprocessing/outputs/runtime_r_library": "/absolute/new/omiclass_env/lib/R/library"
  }
}
```

Replace the new paths with `$CONDA_PREFIX` expanded to an absolute path; JSON does not expand shell variables. Remap the recorded encoder/worker/data paths as necessary without editing datasets or saved results. The registry also retains input/resource blockers that dependency installation cannot fix.

Preview a task without creating outputs or starting training (repeat for the desired tasks, using relocation settings when needed):

```bash
cd /home/ls/katzm/omiclass-public
python -B full_runs/brca/internal/run_cpu.py --seed 11 --n-jobs 1 --dry-run --validate-schema
python -B full_runs/brca/internal/run_gpu.py --seed 11 --n-jobs 1 --dry-run --validate-schema
```

These are configuration checks, not encoder or GPU-kernel smoke tests. Do not use `--status` as a read-only validation command: this runner can update status files. A dry-run success does not certify all experiments or resolve the documented missing-input blockers.

## Public validation

Run `python -m pytest --collect-only` before `python -m pytest`. The suite has no dependency on manuscript launchers or datasets. Set `PYTHONDONTWRITEBYTECODE=1`, `MPLCONFIGDIR`, `XDG_CACHE_HOME` and `TMPDIR` to writable validation-only paths, disable CUDA for CPU checks, and limit OMP/OpenBLAS/MKL threads. Tests write synthetic artifacts under pytest's temporary directory; do not point them at saved results.

`OMICLASS_TEST_SVA_LIB=/path/to/compatible/R/library python -m pytest -m native_r` enables the native-fSVA numerical integration check. For the fresh Conda environment, use the following bounded subset from the source root; it writes only to a new validation directory and disables pytest's checkout cache:

```bash
python -m pip install '.[test]'
omiclass_test_tmp=$(mktemp -d /tmp/omiclass-tests.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  MPLCONFIGDIR="$omiclass_test_tmp/matplotlib" XDG_CACHE_HOME="$omiclass_test_tmp/cache" \
  TMPDIR="$omiclass_test_tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OMICLASS_TEST_SVA_LIB="$CONDA_PREFIX/lib/R/library" \
  OMICLASS_TEST_RSCRIPT="$CONDA_PREFIX/bin/Rscript" \
  timeout --signal=TERM --kill-after=30s 5m \
  python -B -m pytest -q -p no:cacheprovider --basetemp "$omiclass_test_tmp/pytest" \
    tests/test_release_packaging.py tests/test_fsva_reference.py
```

A missing R-library setting produces an explicit skip. A passing mocked-encoder API matrix, CPU head fit, or R dependency-guard test is not a real pretrained encoder/native-R scientific run.

Wheel validation must import from the installed artifact outside the checkout, verify required `.R` files, enumerate all 104 configurations, and replay a saved synthetic model. Separately test real encoder assets, GPU kernels, native correction and resource-dependent annotation paths when authorized assets/environments are available. No manuscript benchmark is needed for these bounded checks.

## Docker and compatibility

Docker uses `environment.yml`; it does not reference an internal Conda environment export. It includes both DE/correction R code and package metadata, excludes local validation/quarantine files and unapproved data, and writes provenance into the mounted results directory by default. It is a proposed core image until a fresh build/native-R smoke test passes. No claim is made that its default environment supplies all foundation encoders.

Saved estimator import paths are stable. Dependency-version compatibility is limited to the tested environment family. Foundation bundle signatures currently bind absolute encoder/resource paths as well as contents, so moving identical assets can be rejected. Keep the saved layout or treat relocation as unsupported pending a separately reviewed change; do not edit signed manifests or disable checks. Historical bundles retain their original input-reader and CellFM sampling conventions.

The proposed GitHub workflow runs CPU synthetic tests and a wheel build with read-only repository permissions. It has no publication/deployment job, checkpoint downloader or manuscript launcher. It is prepared configuration, not evidence of a completed remote CI run; it executes only if this candidate is later pushed after approval.

Core marker examples use prepared expression explicitly. The separately approved correction makes new raw-count/no-DE/no-batch training use the existing normalization and persist its lengths. Older runs that recorded ready-expression mode keep that historical scale. Prediction replays the saved mode, rejects explicit mismatches, and never silently normalizes an old ready-expression model.

## Optional article benchmark execution

For a new article benchmark installation on local machines, Docker, Apptainer or BIU Slurm, use the [portable execution guide](migration/README.md). This layer is optional; core installation and `api.run` do not require article infrastructure or Slurm.
