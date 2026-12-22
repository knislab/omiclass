# Phase 2 validation and review

Review date: 2026-12-22. Base revision: `b9692eb`. This report records validation before publication.
No BIU connection, Slurm submission, full benchmark, environment modification,
archive modification was performed during validation. Publication is separate.
The operator separately installed a new locked native prefix and ran the GPU
validation on knislab01; the actual outputs and installation receipts were
inspected here.

## Scope and evidence

The implementation and operational commands are documented in
[phase2-execution.md](phase2-execution.md). It has nine separately tested work
packages: explicit BERT interpreter routing; CPU phase leases; measured memory
and scratch admission; allocation lifecycle and spend caps; incremental search
continuation; incremental storage accounting; finite BulkFormer certificates;
a verified legacy-results bridge;
and full stage adoption with a fail-closed recovery preview. No dependency locks, scientific budgets,
donor splits, classifier definitions or MLP optimization settings changed.

The two earlier BIU investigation/audit reports and the preserved experiment
were read as supporting evidence. The original 25.58% CPU utilization, 13
reservation-enforcement CPU failures, 7.79-hour idle GPU tail and BERT interpreter
failures motivate these changes; they are not measurements of this revision.
Phase 1's 65,660 redundant preliminary-search opportunities are not claimed
again as a new Phase 2 saving.

Local evidence is retained outside Git under `.native-validation/phase2-20261222/`:
JUnit reports, sanitized subprocess logs, frozen-source comparisons, sampled
process-tree resource measurements, synthetic outputs and new recovery
provenance. The preserved experiment was only read. Its original successful
transfer inventory covers 428,600 regular files and 39,933,658,883 bytes.
GPU evidence is under `.native-validation/phase2-gpu-20261222-124306/`.
The completed stage-adoption review below has separate evidence under
`.native-validation/stage-adoption-20261222/`.
Independent array and export reviews are under
`.native-validation/phase2-release-review-20261222/`. These remain ignored.

Tests used the existing locked Python 3.10.16 installation without changing it.
BLAS/OpenMP thread counts were bounded, GPU access was disabled for CPU tests,
R paths were explicitly set to that same prefix, and native auto-configuration
was disabled to avoid laboratory defaults. The comparison baseline was a
source-only Git archive of `b9692eb`; baseline and new code used identical
packages, seeds and fixture settings.

## Regression and failure tests

| Check | Actual result |
|---|---|
| Earlier Phase 2 core suite, before stage adoption | 902 passed, 1 sandbox skip; 311.23 seconds |
| Complete core suite including stage adoption and symlink guards | 921 passed, 1 sandbox skip; 433.95 seconds |
| Earlier Phase 2 article suite | 252 passed; 357.16 seconds |
| Complete article suite after recovery integration | 252 passed; 540.47 seconds |
| Final dedicated stage-adoption/cache tests | 24 passed, including 19 stage cases; 5.65 seconds |
| Stage tests plus original article CPU-worker compatibility fixture | 19 passed; 20.44 seconds |
| Forkserver memory-cache test excluded by sandbox Unix-socket restriction | Separately passed with local socket permission; 1 passed, 2.39 seconds |
| Final targeted pool/policy checks | 48 passed, 35.25 seconds |
| Source-only native wheel build | Passed; all ten new modules present; all 172 packaged Python/R source files equal current source |

Search-journal tests interrupt at multiple folds, resume parallel batches and
multiple search spaces, compare proposal ordering and scores, recover a prior
valid optimizer generation after corruption, truncate torn final fold writes,
and reject unsupported/unseeded continuation. Existing completed readers remain
covered by the core suite.

Pool tests exercise real local worker subprocesses, disjoint affinity leases,
safe 1-to-2-to-1 CPU redistribution, cancellation, interrupted retries, adaptive
memory/scratch admission, sustained allocation pressure, dependency closure,
seed fairness, and finite allocation cycles. Simulated scheduler tests cover
purged historical job IDs, unrelated jobs, stable allocation job tags and
unreadable scheduler state. These are local/simulated tests, not BIU scheduling
measurements.

Storage tests cover hardlinks, deletion, reconciliation cancellation, owner
handover after a GPU controller exits, and admission without persistent-tree
walks. Publication hints are advisory and require periodic reconciliation.
Telemetry tests retain aggregate totals beyond the detailed namespace limit.
The five-seed CLL graph remains 705 stages, including 25 GPU stages. Other
article workflows and third-cohort prediction graphs are unchanged by pooling.

## Numerical equivalence to Phase 1

All reported comparisons are actual bounded synthetic runs, not the full CLL
benchmark. Training and held-out sample boundaries were identical in each pair.

| Comparison | Evidence | Result |
|---|---|---|
| Native raw expression: RF, LightGBM, XGBoost and stacking | 27 recorded search requests; feature selection, proposal/search traces, fitted features, fold scores, OOF and held-out outputs | Exact equality |
| DE route | 122 recorded search requests; selected DE genes/features and the same downstream outputs | Exact equality |
| Embedding transformations | Full, supervised selection, PCA and supervised PCA | Exact equality |
| RF-SMOTE | 122 requests, 5 actual Bayesian searches and 253 RF fits on each side | Exact equality |
| MLP, SVM and logistic regression | Five outer folds, three inner folds, 50 MLP epochs; no Bayesian tuning in this bounded head fixture | Exact equality |
| Saved-model replay and external prediction | Included in the native/head fixtures, including reordered columns | Exact equality |
| Global Python and NumPy RNG state | Raw, DE and transformation fixture end states | Exact equality |
| Interrupted search | 12 sequential adaptive trials, three folds, interruption after fit/fold 31 | Identical ordered proposals, best parameters and all fold scores |

For the compared serialized predictions and probabilities, maximum numerical
difference is zero. Selected features, hyperparameters and predicted classes
are identical; corresponding accuracy and macro-F1 are identical. This does
not establish hardware-independent bitwise equality for untested GPU kernels
or every possible user estimator. Scientific protocol budgets are unchanged;
the small fixtures deliberately use bounded validation budgets on both sides.

## Actual Phase 2 GPU validation

All four protocols passed on knislab01, NVIDIA A2, using the separate
`native-phase2` prefix. Its installation receipt records a completed `--from-lock`
installation, asset validation and `pip check`. All 171 installed framework
Python/R source files matched the Phase 2 checkout used for that GPU run.
Subsequent stage-adoption work changes orchestration modules and adds one runtime
module; all core encoder/training Python/R files remain byte-identical to those
GPU-tested files. The new recovery path has separate local validation below.
No dependency repair or environment modification was made during this review.

The runtime reports Torch 2.5.1/CUDA 12.4. BulkFormer and CellFM metadata select
`cuda`; BERT's actual child reports JAX 0.4.19, jaxlib
0.4.19+cuda12.cudnn89 and an NVIDIA A2 device with platform `gpu`. MindSpore and
all reported BERT Python packages originate in the new prefix. BERT's extraction
was a cache miss; no historical embeddings supplied the new encoder result.

The saved comparison files check the December 15 validated **native** outputs.
This final review independently loaded each `outputs.npz` and additionally
compared it directly with the historical environment's outputs. BERT uses
`gpu-validation-20261215-bert-recheck/bulkrnabert/reference`, not the failed
original reference attempt. The original native BERT files also match the
checksums pinned by that successful recheck.

| Protocol | New embedding shape | Embeddings / sampled contextual tokens versus historical environment | Largest prediction-probability difference versus historical environment | External prediction difference | Saved-model replay difference |
|---|---|---|---:|---:|---:|
| BulkFormer, mean and max/mean/median pooling | 12 x 643 for each | Exact, both pooling outputs | 4.541115166123433e-7 | 2.220446049250313e-16 | 0 |
| CellFM, 1 view | 12 x 1536 | Exact | 8.925511090773774e-7 | 1.1102230246251565e-16 | 0 |
| CellFM, 20 views | 12 x 1536 | Exact | 5.63974191081229e-6 | 2.220446049250313e-16 | 0 |
| BulkRNABert, corrected December 15 reference | 12 x 256 | Exact | 5.717037593999663e-6 | 4.440892098500626e-16 | 0 |

The largest historical differences are in PCA predictions; they reproduce the
previously accepted cross-environment differences. Full, PCA, supervised and
supervised-PCA predictions all pass their existing tolerances, with identical
predicted classes. Against the December 15 native outputs, every saved numerical
array is exactly equal, including probabilities and external predictions.
Non-numerical token identifiers and masks also agree. Contextual token evidence
is sampled: BulkFormer 2000 x 643; CellFM 2048 x 1536; BERT's first sample
19062 x 256. The CellFM fixture checks all sample/view extraction coordinates;
it does not save every view's complete contextual tensor.

Every protocol's `export_verification.json` confirms successful load/predict,
zero replay difference and `refitted: false`. External `prediction.json` files
also confirm no refit and encoder file/source identity verification. These
are twelve-sample synthetic, full-vocabulary checks with bounded classifier
budgets, not all seeds or a full article benchmark.

### Production interpreter chain

The reviewed chain is: configured Python in the Slurm script and dispatcher;
explicit Python in `pool_worker`; `stages.run_node` configuration activation;
`products.encoder_mode`; both feature/API extraction callers; `worker_command`;
explicit Python before the CUDA bootstrap; and the worker's CUDA-library re-exec.
The wrapper's `#!/usr/bin/env python3` is no longer used to choose its Python.
Lexical environment paths are preserved instead of resolving Python symlinks.

The actual GPU validation enters the same production `encoder_mode` context
and exercises direct feature extraction, API training, saved-model replay and
external prediction. Its PATH excludes the Conda environment. BERT bootstrap
and worker logs record the configured `native-phase2/bin/python`, JAX from that
prefix, CUDA devices, full-context query blocks of 128 and highest FP32
multiplication precision. Worker/runtime source checksums match current files.
This verifies the original interpreter-failure mechanism is repaired through
the production encoder/subprocess path on Knislab. Pooled process activation has
separate local regression coverage; actual Slurm-to-GPU execution on BIU remains
a deployment check, not a claim from this standalone GPU run.

## Measured performance and tradeoffs

Single paired local runs, using the same locked libraries and CPU affinity:

| Fixture | Phase 1 | Phase 2 | Interpretation |
|---|---:|---:|---|
| Interrupted search: total estimator fits | 67 | 36 | 46.3% fewer fits; completed fold results retained |
| Interrupted search: restart fits | 36 | 5 | 86.1% fewer restart fits |
| Interrupted search: total fixture time | 5.355 s | 4.086 s | 23.7% shorter |
| Interrupted search: restart time | 2.005 s | 0.648 s | 67.7% shorter |
| Interrupted search: sampled peak tree PSS | 222,704,640 B | 228,255,744 B | 2.5% increase |
| Interrupted search: completed allocated storage | 24,576 B / 3 files | 24,576 B / 3 files | Same allocated size; logical payload 16,658 to 16,786 B |
| Interrupted search: partial checkpoint | 0 B / 1 lock | 36,341 B / 6 files | Bounded extra state buys continuation |
| Pool: 12 independent serial NumPy kernels | 3.823 s | 2.485 s | 35.0% shorter; 1.54x throughput |
| Pool: sampled peak tree PSS | 140,188,672 B | 231,607,296 B | 65.2% increase from greater concurrency |
| Pool: allocated metadata/output storage | 491,520 B / 146 files | 516,096 B / 153 files | Additional 24 KiB and 7 files |
| RF-SMOTE uninterrupted validation | 28.109 s | 31.195 s | 11.0% overhead in this small checkpoint-heavy case |

The pool fixture used a four-CPU affinity and identical two-CPU maximum profiles.
Starting serial work with one phase CPU allowed four workers instead of two;
all 12 numerical outputs were exactly equal. Each worker performed 50 products
of 650-by-650 matrices. This demonstrates an admission/throughput improvement,
not a forecast of CLL server-hour savings. Sampled RSS also increased: search
229,904,384 to 235,511,808 B; pool 191,594,496 to 350,400,512 B.

No general memory or retained-result storage reduction is claimed. Search
continuation adds small state and publication overhead; concurrency spends
additional RAM for useful throughput. Final checkpoint formats remain compatible.
Storage reconciliation reduces hot-path filesystem work, but real NFS operation
counts and whole-benchmark costs still need deployment measurements.

## Preserved experiment compatibility

The current-source recovery manifest successfully inventories:

| Item | Count |
|---|---:|
| Historical completed stages | 560 |
| Historical unfinished stages | 145 |
| Completed cache/checkpoint units / unique keys | 131,229 / 131,229 |
| Ambiguous historical keys in this inventory | 0 |
| Successful extraction products | 20 |
| Completed native candidate payloads | 11: 5 expression and 6 DE |

The original execution identity was reconstructed exactly from frozen source
and matching installed libraries. The final local manifest is checksum-bound
to the current source and the explicit reviewed source-change allowlist. Its
index is about 85 MiB; loading it is included in worker memory accounting.

In the earlier cache-bridge check, all 11 actual archived candidate payloads loaded through the new readers with
20 checksum-verified transitive file versions. Each had finite 500-by-2 OOF
probabilities and five fold recipes. Maximum original probability row-sum error
was 2.9802322387695312e-8; arrays were not renormalized. This bounded inspection
took 8.902 seconds with peak process RSS 477,288 KiB.

Inventory and successful loading are distinct from live-key adoption. Tests
prove exact-key adoption, new provenance, changed-label misses, corruption
rejection and checksum-verified relocation on synthetic data. Every real old
unit must still match a current scientific-payload witness at use time. This
review did not retrain the original experiment or assert successful external
prediction for all archived models. Original 560 stage receipts are never
relabelled current or overwritten. Missing relocated R/model/input dependencies
remain explicit blockers. Incomplete old searches cannot gain optimizer state
retroactively.

BulkFormer certificates authorize only already witnessed exact outputs under
an identical extraction contract, separately for each pooling protocol. They
do not prove reuse for unseen seeds or a new dataset. CellFM and BERT are never
treated as seed-independent. A ten-to-two first-time extraction reduction is
therefore not claimed.

## Completed stage-adoption review

The reusable capability is documented in [stage-recovery.md](stage-recovery.md)
and implemented in `omiclass_runtime/stage_adoption.py`, with integration into
local, array and pooled execution. It is opt-in; existing execution modes retain
their original prerequisite behavior. Recovery uses stronger certified dependency
checks without changing scientific computations or existing checkpoint payloads.

Final local acceptance used a separate writable validation location and only read
the preserved original project. Full audit: **560 of 705 historical stages
qualified**, zero compatibility errors; 26,800 file versions checked,
10,148,925,917 bytes hashed, 149.21 seconds. Counts are actual observations:

| Stage | Verified historical completions | Remaining |
|---|---:|---:|
| Preparation | 5 | 0 |
| Normalization | 25 | 0 |
| GPU extraction | 20 | 5 |
| Classification | 430 | 110 |
| Cross-classifier comparison | 80 | 30 |
| Total | 560 | 145 |

All 670 exported models are indexed at their original and resolved locations.
Their original replay certificates, prediction/metric files and transitive
artifact dependencies passed checksum verification. This is not a new replay
of every archived model. Original state digests for all 560 completions were
rechecked unchanged after local integration. The 20 extraction products retain
their original producer identities and manifests. No existing stage was fitted.

The same completion predicate used by the dispatcher gives 140 remaining CPU
stages and 5 GPU stages. Actual pool and array previews exclude every verified
historical completion. Representative prepare, normalize, extract, classify
and compare worker calls returned their original records while the execution
body was patched to fail if entered. New prepared-input views contain symlinks,
not copies; all five original 500/125 splits matched. Four interrupted pipelines
receive priority and five failed BERT stages receive a fresh retry budget with
checksum-bound historical attempts retained. Mixed historical/new comparison
receipts are tested without fitting or held-out-score selection.

The combined provenance/cache indexes occupy 126,704,528 bytes (about 121 MiB),
with no dataset, model-weight or experiment payload duplication. The stage index
is 36,374,668 bytes; the completed-unit index is 88,647,168 bytes. Local integrated
preview/readers took 47.52 seconds and peaked at 379,216 KiB RSS. All 11 actual
native candidate payloads loaded with 20 verified transitive dependencies;
all eleven 500-by-2 OOF arrays were finite, with unchanged maximum row-sum error
2.9802322387695312e-8. This reread took 18.14 seconds, peak RSS 593,316 KiB.
These are bounded local validation measurements, not BIU performance forecasts.

All 131,229 completed cache/checkpoint units remain indexed. A current exact
scientific-key witness is still required on every first live hit; neither
inventory nor successful unpickling guarantees that every unit will match.
Ambiguous, incompatible or corrupted units are never silently selected. No
optimizer state is invented for incomplete historical searches. Ordinary API
and article recovery use the same adapters; unsupported completed stage types
and chained recovery certificates fail explicitly rather than becoming success.

The 19 dedicated stage-adoption cases cover corruption before/after publication,
changed scientific options, incompatible inputs, missing artifacts, missing
snapshot-recorded stages, missing/incompatible runtime dependencies, altered
certificates/indexes, redirected/cyclic input links, prepared-input alias
tampering, normalization order,
historical/new comparisons, interrupted priority and fresh failure budgets.
Pool/array submission runners are forbidden in negative tests, establishing
that failed recovery checks cannot contact a scheduler. A publication test
ensures the cache identity is generated under the configured worker R context.
Read-only public CLI recovery and submission previews also passed. A real
`pool_worker` subprocess returned an adopted CLL classifier receipt in 1.30
seconds with training explicitly forbidden and no new stage state written.

Separate asset preflight found all 53 required CLL input/encoder/reference files
present and scientifically compatible, with no blockers. New source-only wheel
packaging and complete regression results are recorded below. Evidence remains
ignored under `.native-validation/stage-adoption-20261222/`. Its local certificate
pins local paths and cannot be transplanted to BIU. Generate and review a new
certificate on BIU against its actual files and unchanged original checkout.

## Packaging, portability and remaining validation

The final source-only wheel is 456,699 bytes, with 178 entries. All ten new
runtime/core modules are included, with no source-byte mismatch, data files,
weights, model pickles, caches or validation outputs. No environment was
installed to produce it. The existing native installer packages the framework
from the checkout; the article tools remain repository source as before.

Changed/new public files were checked for unintended binary/data artifacts,
credential patterns and laboratory-specific paths. Validation outputs, the
baseline checkout, recovery indexes and preserved evidence remain ignored.
The BIU examples intentionally contain the user's previously verified project
paths; framework code and public installation instructions do not depend on
Knislab paths. Dependency specifications and installation locks are unchanged.

The final source review found no blocking correctness or scientific regression.
Public `run`/`predict` signatures and existing sequential, local and array modes
are retained. Optional recovery adds no unchecked source-identity override;
completed checkpoint payloads keep their readers. The incremental adapter is
deliberately tied to the validated sklearn/skopt evaluator, with completed-only
fallback for unsupported estimators or versions. That private-API dependency
requires revalidation when those libraries are upgraded.

Pool operational defaults intentionally change: an idle pool now exits after
120 seconds, and automatic/manual allocation cycles share finite spend caps.
Existing scientific graphs are unchanged; users requiring a different waiting
policy must configure it explicitly. Ordinary API use does not acquire leases
or require a supervisor, shared storage or a Slurm installation.

The candidate contains 65 changed/new public files: 36 tracked modifications
and 29 new files included in the release inventory. The
prospective Git inventory contains 431 source/configuration/test/documentation
files. All were inspected for artifact extensions, unexpected binary files,
external symlinks and credential patterns; none were found. No patient inputs,
weights, model bundles, temporary environments or validation outputs enter that
inventory. Required new modules, three tools, tests, the frozen identity fixture
and migration documentation are present; existing package rules include them.
The final stage-adoption certificate pins the reviewed runtime source.
Completed stage adoption is also covered by the accepted regression suites. `git diff --check` passed during review.

Remaining checks before production:

1. On BIU, verify affinity, allocated memory, actual node-local scratch, quota,
   cross-node flock/atomic publication and source/asset preflight. The CPU192,
   CPU512 and L4 examples are estimated starting profiles, not measured safe
   production capacities for this revision.
2. Validate the complete pooled launch on BIU's L4, CPU192/CPU512 and actual
   Slurm/cgroup configuration, including GPU release, signals, interruption,
   requeue and spend caps. Knislab A2 validation does not certify BIU's GPU driver
   or scheduling/filesystem behavior.
3. Perform a bounded representative native-stack recovery and third-cohort
   prediction before the full benchmark. Measure completed work per billed
   server/GPU hour, memory pressure, NFS overhead and actual legacy hits. All old
   artifacts still require their exact dependency and scientific-key proofs.

Individual estimator fits, R invocations and GPU extraction products remain
noncheckpointable internally. A fit exceeding usable allocation time is still
a blocker even when total search work can span allocations. Protection is
sampled and cannot guarantee against sudden OOM or site-specific NFS failures.

### Repeating the Knislab GPU check

The operator has completed this check successfully. For a future independent
repeat on the assigned GPU machine, choose a **new** prefix so existing working
environments remain untouched. Set these three absolute locations explicitly:

```bash
REPO=/absolute/path/to/omiclass-public
MODELS=/absolute/path/to/existing/model-assets
PREFIX="$REPO/.native-validation/native-phase2-repeat"
cd "$REPO"
bash install.sh --prefix "$PREFIX" --models "$MODELS" --from-lock
CUDA_VISIBLE_DEVICES=0 "$PREFIX/bin/python" -I -B tools/validate_phase2_gpu.py \
  --models "$MODELS" \
  --output "$REPO/.native-validation/phase2-gpu-$(date +%Y%m%d-%H%M%S)" \
  --reference-results "$REPO/.native-validation/gpu-validation-20261215"
```

The reference option compares against previously successful native outputs;
omit it only when those outputs are unavailable. The tool runs all four
protocols, including both BulkFormer pooling outputs, checks actual child GPU
provenance, replay and external prediction, and writes detailed logs. PATH is
deliberately restricted during BERT execution. Use `--model bulkrnabert` for a
targeted rerun with a new output directory. Direct historical-reference array
comparisons in the table above were performed separately during this review;
the tool's reference-root option selects previously validated native outputs.
No GPU computation was launched during this final review. See the execution
guide for future BIU update, offline planning, filesystem validation and
separately labelled paid-resource commands.


## BIU capacity/storage follow-up

The subsequent operator observations are 200 GiB home capacity, 73 GiB used,
128 GiB available; 22 GiB installed environment, 12 GiB installation workspace
and 72 GiB original experiment by `du`. The directory totals are not additive
with the filesystem report; scope, hardlinks, apparent/allocated accounting
and quota remain deployment checks. Nothing was removed to reconcile them.

The new `biu-cll-recovery-cpu512.example.json` uses an exclusive allocation with
no fixed CPU count and a native phase ceiling of 16 CPUs. Native concurrency
is capped at 10, with actual CPU, memory and scratch admission still binding.
It retains the original environment/assets and places only new outputs in a
separate project. The new-run budget is 90 GiB with 32 GiB filesystem headroom,
conditional on confirmed quota. Scratch must be explicitly confirmed on BIU;
the updated configuration generator no longer redirects scratch into home.

Capacity discovery now subtracts the configured scratch-free margin before
reserving scratch for concurrent workers. This operational fix does not change
scientific calculations, data, model formats, budgets or RNG behavior.
Local checks: **56 resource/pool tests passed in 58.03 seconds**, including
64/112-CPU grants, narrower affinity, disjoint elastic phase grants, memory
bottlenecks, low scratch and the unchanged 705-stage/five-seed graph. The new
and former CPU profiles produce identical scientific nodes. Eight synthetic
16-CPU phase requests fill either a 64- or 112-CPU grant without overlap; this
is a scheduler check, not a measured CLL speedup. Existing fold widths can
limit actual utilization. No BIU connection or resource request was made.

A fresh archive audit after the scratch-capacity fix again verified 560 of
705 stages, 670 exported models and 20 extraction products, with zero errors
in 209.84 seconds. A resource-only retuning of its recovered plan preserves
the scientific nodes and certified provenance; its completion frontier remains
560 complete / 145 remaining. Source-only wheel validation still covers all
172 packaged Python/R files.


## Publication gate

The release includes the original 63 reviewed files plus the subsequently
reviewed CPU512 recovery example and its resource tests (65 changed/new files).
The example targets `~/omiclass_cll_phase4`; detection is tested with 64, 112
and 192 CPUs, including narrower Slurm/affinity bounds. The node count remains
one CPU allocation and one independent GPU allocation. Framework-only refresh
instructions preserve the recorded lexical environment prefix and historical
Python/R command paths so `/home/ls` and `/home/dsi` aliases cannot cause an
installer-resume or R-library identity mismatch. Pending extra storage is not
included in the current 90 GiB output allowance and 32 GiB headroom guard.
