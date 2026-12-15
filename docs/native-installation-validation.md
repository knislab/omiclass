# Native installation validation

Date: 2026-12-15. Host: knislab02, Linux x86_64, glibc 2.34. No working
NVIDIA driver is available on this host. Changes remain uncommitted for review.

## Fresh installation

A NEW shared-storage prefix, `.native-validation/native`, was created through
`install.sh --resolve`, followed by the supported `--resume` step to apply the
final prefix-local startup hook. Conda and pip download caches from this task
were reused; no working laboratory environment supplied runtime dependencies.
The final procedure creates the hook automatically on a new installation.

Final review additionally exported the complete **378-file Git-eligible source
inventory** into an isolated directory containing no `.git`, ignored files,
laboratory environments or model assets. A NEW temporary prefix was installed
from the exact artifact locks. The entrypoint used system Python, detected a
simulated Conda 4.14 version, downloaded/verified its private Miniforge manager
and installed all dependencies. Only download caches from this task were reused;
no installed environment supplied packages. No ad-hoc package repair commands
were used. All **146 Python distribution versions** match the GPU-validated
prefix, and `pip check` passed.

This real test exposed and fixed a constructor issue: `CONDARC=/dev/null`
conflicted with embedded mamba's `--no-rc`. The constructor now gets a separate
environment; subsequent Conda commands retain their isolated configuration.
Interrupted private bootstraps are recreated only within their owned workspace,
downloads publish atomically after checksum verification, and Mamba/Python
settings inherited from other environments are removed. The supported `--resume`
path completed the installation. Framework refresh invalidation is persisted
before replacing staged source. A final refresh also passed while deliberately
invalid `PYTHONHOME`/`PYTHONPATH` values were supplied to the isolated entrypoint.

The unified prefix contains Python 3.10.16, official Conda Torch 2.5.1/CUDA 12.4,
matching PyG extensions, MindSpore 2.9.0, Pydantic 2.0.3, joblib 1.5.2 and
JAX/jaxlib 0.4.19/Haiku 0.0.10. The latter retains its CUDA 12.2/cuDNN 8.9.7
libraries, worker-local Pydantic v1 adapter, bounded full-context attention and
highest FP32 precision. No dependency conflict currently requires two Python
environments. Subsequent operator GPU validation on NVIDIA A2 is recorded below.

Confirmed installation repairs:

- Flexible channel priority permits the explicitly selected official Torch build.
- Matching Torch/PyG wheels satisfy the current Performer dependency closure.
- SymPy 1.13.1/mpmath 1.3.0 satisfy Torch's Python metadata; other Conda Python
  distributions are protected during pip resolution.
- PyPI Arrow 19.0.1 avoids the incompatible `libglog.so.2` implementations loaded
  by Conda Arrow and MindSpore. Import order alone did not fix that collision.
- The installer-generated `.pth` hook loads the prefix's C++ runtime before
  binary wheels can load the older host runtime. All observed C++ library paths
  in the final CPU run belong to the fresh prefix.
- Managed R uses its own libraries and suppresses inherited user R profiles.
  CellFM no longer discovers a hidden vendor directory automatically.

`pip check` passed. The final clean prefix's **148 installed Python/R source
files** match the reviewed checkout and staged inventory byte for byte;
aggregate SHA-256:
`ae7e960485499dddb6a13c88d2ebe06ef5783ff3e88c4688865e7243786adbb5`.
The initial shared GPU prefix's earlier source hash was
`3543cfc0bae36bbf2ba2d01a5ec7e1d85f02b68b953a6fb55b07d591745b479c`;
the intervening API fix preserves virtualenv interpreter selection.
Artifact locks contain **344 Conda artifacts and 61 pip artifacts**. Full locked
installation, exact package-version comparison and the earlier lock dry runs
all passed. Logs and provenance are recorded by
`.native-validation/release-install-resume-command.json`,
`release-final-refresh-command.json`, `release-snapshot.json` and
`release-package-review/versions.json`.

## Actual CPU results

| Check | Result |
|---|---|
| Python/R imports and dependency origins | Passed; all checked dependencies originate in the new prefix |
| Native preprocessing, DE and limma batch correction | Passed |
| Exact fSVA fitting, save/reload and external transform | Passed |
| Full/PCA/supervised/supervised-PCA representations | Passed; serialization replay passed |
| RF, XGBoost, LightGBM, LR, SVM and article MLP | Real small fits and save/reload passed |
| Native stacking, calibration, neural heads and external evaluation | Covered by the regression suite, including real small native API fits |
| Parquet/Excel IO | Real round trips passed |
| Direct native runtime CLI | Passed; real small ordinary LR job, no container |
| BulkFormer real checkpoint | Loaded on CPU: 132,143,047 parameters; no encoder forward |
| CellFM real checkpoint | Loaded on CPU: 86,193,666 parameters; zero missing/unexpected keys; no encoder forward |
| BulkRNABert real checkpoint | Loaded and traced to `[1, 19062, 256]`; no GPU inference |
| Bounded versus dense attention | Nine CPU cases passed with identical parameters; maximum absolute difference `7.153e-7` |

The final clean-install run passed **806 tests, with zero failures, errors or
skips**, plus the real CPU fixture, native CLI execution, all three checkpoint
checks and attention comparison. Evidence is in
`.native-validation/release-validation/summary.json` and its JUnit XML.
The final **12 focused installer tests** also passed after adding the interrupted
refresh guard test; earlier full-run evidence is preserved. The original initial
799/800 run's mocked allocation-fixture failure was corrected before this clean
full-suite run. No scientific assertions were relaxed.

## Scientific comparison and its limit

An explicit read-only run in the working reference environment produced the
same deterministic CPU fixture. **14 of 15 output arrays passed** the predefined
`rtol=1e-6, atol=1e-8` comparison:

- DE, selected genes, batch correction, full/supervised representations, RF,
  XGBoost and LightGBM matched exactly.
- Maximum fSVA differences were `3.997e-13` for training and `2.008e-13` for
  external prediction; PCA differences were below `4.2e-14`.
- LR and SVM probability differences were below `7e-16`.

The MLP training comparison **failed**, with maximum probability difference
`0.0083637834`. It must not be described as historical seeded-training parity.
The reference uses Torch 2.8.0+cu128; the new environment uses Torch 2.5.1.
A separate diagnostic found identical initialization, uniform random vectors
and permutations, but different seeded dropout masks (43 of 128 entries).
For each saved trained state, inference in both environments was exactly equal.
The framework's dropout probability, architecture, seed and training protocol
were preserved; cross-version seeded dropout behavior differs. Tolerances were
not relaxed and scientific training code was not changed to conceal this.

The strict historical MLP probability comparison remains different. Final review
checked its actual classification effect on the eight held-out synthetic
samples: **zero changed classes**, accuracy **0.375** in both environments and
macro-F1 **0.2727272727** in both. These are two-epoch smoke-fixture metrics,
not article benchmark performance estimates.

Two additional independent CPU fixture processes in the new environment
reproduced the original native fit. All trained MLP weight arrays and predicted
probabilities were **bitwise identical** (maximum difference zero). All 15 CPU
output arrays also matched bitwise on both repeats. Evidence is in
`.native-validation/mlp-release-review/final-mlp-review.json`. This verifies
within-environment reproducibility for the tested seed/fixture/hardware; it
does not promise unchanged decisions or performance for every dataset across
Torch versions. Scientific training code and comparison tolerances were not
changed. Pin the environment when reproducing seeded neural training.

## Evidence and disk use

Local, Git-ignored evidence:

- `.native-validation/.native-install/`: installation state, source inventory,
  Conda/pip logs, artifact reports, package freeze and asset verification.
- `.native-validation/cpu-final/review.json`: consolidated findings; original
  `summary.json` retains the allocation-fixture failure.
- `.native-validation/cpu-final/pytest/results.xml` and
  `pytest-allocation-recheck/results.xml`: full run and corrected-fixture rerun.
- `.native-validation/cpu-final/cpu/comparison.json`: all 15 scientific comparisons.
- `.native-validation/reference-final/` and `.native-validation/neural-parity/`:
  explicit reference results, RNG diagnostics and saved-state inference checks.

Measured installed-prefix allocated size: **17,073,455,104 bytes (15.90 GiB)**.
External encoder assets: **48 files, 1,714,570,101 bytes (1.60 GiB)**, verified
against `installation/assets.json`. Source, reference files and weights remain
outside Git. Prefix plus assets requires about **17.5 GiB**, excluding download
caches, inputs and generated results. Provisioning **50 GiB** for software,
assets and installation headroom is a conservative estimate, not a measured
peak. Failed task-owned candidate prefixes are not deployment requirements.

## Operator GPU results and reference-path repair

The operator ran the same shared prefix on knislab01; evidence is in
`.native-validation/gpu-validation-20261215/`. All four native protocols passed
on **NVIDIA A2**. BulkFormer and CellFM 1/20-view metadata records `cuda` for
direct extraction, API training extraction and API external extraction.
BulkRNABert records `cuda:0` at each stage, GPU allocations and the pinned
prefix-local CUDA/cuDNN libraries. Encoder CPU fallback did not occur. The
representation transforms and LR classifier intentionally run on CPU.

Native/reference maximum absolute differences:

| Protocol | Embeddings | Predictions (maximum over four strategies) | Saved-model replay | API external prediction |
|---|---:|---:|---:|---:|
| BulkFormer | 0 | `4.5411e-7` | 0 | `2.2204e-16` |
| CellFM 1 view | 0 | `8.9255e-7` | 0 | `1.1102e-16` |
| CellFM 20 views | 0 | `5.6397e-6` | 0 | `2.2204e-16` |
| BulkRNABert | 0 | `5.7170e-6` | 0 | `4.4409e-16` |

Contextual tokens also match exactly for all four protocols. The operator's
BERT-only recheck completed successfully in
`.native-validation/gpu-validation-20261215-bert-recheck/`; its summary and
comparison both report `passed`. It reused the original successful native
result and validated reference embedding cache, then performed the reference
token/API/external checks. BERT native-output hashes match the reused originals.
Every measured difference passes the original comparison tolerance. All four
native API export-verification files report zero probability difference after
save/reload and no refitting. The completed BERT reference API also passed.

The initial BERT reference worker completed direct GPU extraction, tokens and
four pipeline fits, then failed during `api.run`. `_resolve_paths` in
`omiclass/foundation/runner.py` followed the supplied virtualenv Python symlink
to its base interpreter. Inspection confirmed the intended virtualenv has
`jaxlib 0.4.19+cuda12.cudnn89` and `GpuAllocatorConfig`, whereas its base has
CPU-only `jaxlib 0.4.19` without that attribute. This explains the recorded CUDA
initialization error exactly. Git blame dates the path-normalization behavior
to `b6209917` (2026-11-09), before the native installation changes. The working
historical virtualenv itself successfully executed the earlier GPU stages.

The repair preserves the lexical absolute `python_executable` path while still
resolving model/asset paths normally. It changes interpreter routing only;
scientific methods, weights, seeds, precision, attention and evaluation are
unchanged. No existing environment, including the new native prefix, was
modified during this repair; the reference worker imports the corrected checkout.
Tests cover a real Python symlink virtualenv, frozen YAML round trip, worker
dispatch, selective retry, immutable native reuse and checked reference-cache
reuse. The existing 182 API/Stage 6 cases passed, and all four new tests passed
on the final targeted run.

`.native-validation/gpu-validation-review-20261215/` contains the partial BERT
comparison, reference CPU replay and a real cache-hit check that forbids GPU
worker execution. Original successful and failed evidence is preserved.
The BERT-only operator retry used `--model`, `--reuse-native` and
`--reuse-bert-cache` as documented in [installation.md](installation.md), with a
new output directory. No original evidence was overwritten.

## Final release review boundaries

Source retrieval was verified independently of laboratory storage: all **40
required Python/CSV/text model assets** matched their SHA-256 manifest when
retrieved from pinned public GitHub revisions. The original CellFM port URL
returns 404; a public mirror preserves the exact commit and matching files.
The acquisition procedure is now documented in [encoders.md](encoders.md).
The two selected BERT checkpoint/config files were additionally matched to their
public pinned Git blobs and sizes; CellFM's published LFS size/SHA-256 matches
the validated checkpoint. BulkFormer's binary provider downloads were not
repeated. The generic current Hugging Face BERT model is a different variant:
all 70 parameter arrays and its normalization factor differ. It was inspected
only in temporary storage and rejected as a substitute; no validated asset was
changed. The correct GTEx/ENCODE checkpoint comes with the pinned Git clone.
Existing local assets and the operator's GPU runs verified the actual selected
weights. External weights and scientific annotation resources stay out of Git.

The release file-tree audit found no dataset/weight/environment/validation
artifacts or credential-pattern matches. All 19 new required source/specification/
test/documentation files are nonignored and included in the reviewed inventory
at `.native-validation/release-git-inventory.json`. A source archive was built
and checked for all required installation
entrypoints/specifications/locks, with no missing files or forbidden artifacts.
`MANIFEST.in` includes this validation record, and both Git/Docker exclusions
cover the optional project `envs/` directory. The inventory and raw validation
evidence remain ignored local artifacts; this document records their findings.
Remote branch synchronization is verified separately when committing and pushing.

Native Slurm compatibility was checked by generating a 33-node ALS/seed-11
selection spanning CPU, BulkFormer, CellFM and BulkRNABert. All **13 generated
arrays** used the absolute native interpreter with `runtime: "local"`, no image
locations, and valid Bash syntax. Submission was disabled. Real native CLI
execution was tested separately on a small synthetic LR job. Actual BIU Conda
installation, Slurm execution, filesystem semantics and allocated-GPU behavior
remain site checks; no BIU jobs or full article benchmarks were launched.

The public candidate still has version `0.0.0.dev0` and no selected software
license. Optional surface-marker filtering requires its excluded reference list
and is not certified by these tests. Gene-length/annotation-dependent modes
require explicit permitted scientific inputs. These resource/license boundaries
are not solved by installing Python dependencies. No broad claim of all 104
configurations, all platforms or full benchmark performance is made.

Ensembl-to-symbol mapping requires an explicit matching external annotation.
This work did not certify all 104
configurations or run the full article benchmark, alter existing working
environments, submit Slurm jobs or change SSH settings.
