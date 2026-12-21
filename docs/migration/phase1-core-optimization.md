# Phase 1 core execution optimizations

These changes affect ordinary Python/CLI training and portable execution. They
do not change scientific recipes, splitting, MLP training, Slurm allocation,
checkpoint layout or interrupted optimizer recovery. No additional packages
are required. Validation uses frozen revision `59e5612` with the same installed
dependencies and synthetic inputs in separate processes.

## Reuse boundaries

`train/search_identity.py` canonicalizes **preliminary importance-ranking
searches only**. The supported native tree estimators and seeded RF resampling
pipelines are cloned for key construction; scalar starting parameters fully
overwritten by every trial are replaced in that key prototype. The estimator
actually fitted and its optimizer are untouched. Fixed parameters, sampler
settings, ordered training values/identifiers, labels, preprocessing,
covariates, supplied fitting arguments, explicit splits, full inherited search
spaces, budgets, scorer, seeds and optimizer settings remain in the key.
Unsupported/structural searches retain full parameter identities; custom
preprocessors bypass completed-search reuse. Main
searches retain full identities, including subset fractions. Stateful RNGs and
custom callable/multimetric scorers bypass completed-search reuse; the default
`scoring=None` remains resumable. `refit=True` searches also
bypass it so fitted estimator state is not lost.

Each adaptive main search still executes its original proposal sequence. A
preliminary cache hit supplies its previously computed ordered proposals and
fold scores; it never starts a different optimizer with a reduced budget.
The audit's 65,660 repeated preliminary searches are the target, not a claim
that an interrupted historical experiment has been rerun or rewritten.

## Memory and input integrity

`utils/memory_cache.py` provides one process-local LRU for execution states and
parsed matrices, enabled for API and CLI users without cache directories.
It defaults to 128 MiB of charged capacity. Admission uses the larger of the
estimated Python/container/array footprint and twice the serialized size, plus
keys/generations/bookkeeping, and checks the actual retained copy as well.
Serialization is counted through a bounded writer rather than an accumulated
pickle blob. Values are copied on admission and retrieval. Unsafe mutable pandas
object cells, unsupported extension arrays, oversized and unserializable entries
bypass admission. One admission/copy is in flight per process; inspection ID sets
are released immediately. This is not a
bound on total process RSS: models, snapshots, working matrices, temporary
serialization and concurrent workers have additional memory costs. Forked
children start with empty caches; independent workers do not share RAM caches.

```bash
export OMICLASS_MEMORY_CACHE_MB=128  # default; 0 disables RAM caching
# Optional: retain existing persistent-cache/checkpoint configuration unchanged.
```

`train/data_identity.py` owns immutable numeric snapshots inside native training.
Caller-owned mutable frames still undergo full content hashing. Snapshot row
fingerprints (column fingerprints for raw measured counts) identify only the
permitted fitting population, independent of excluded rows/columns. Axis labels
and attributes are hashed at use. A changed manager/block invalidates the fast
identity. Unsupported/mixed/object dtypes use full hashing. Serialized snapshots
lose their trusted identity; reconstructed data cannot assert an unchecked token.
Snapshots require an owned matrix copy; they are not entries in the LRU budget.

`load_matrix` (also used for metadata parsing) keys reuse by resolved path, numeric conversion policy,
device, inode, size, nanosecond mtime and ctime. Returned frames are independent
mutable copies. Rewrites, replacement, truncation, mtime resets and symlink
retargeting invalidate reuse; changed-during-read files are not admitted.
This assumes normal filesystem generation metadata, not adversarial alteration
of the filesystem/kernel or invisible storage bit rot.

Persistent results retain the existing `lock`, `value.joblib`, `complete.json`
layout. Every disk load validates SHA-256. Resident values can bypass repeated
loads/checksums only while both manifest and payload generations match. Changed
generations take the normal checksum-verifying path; corruption raises rather
than silently recomputing. Verified legacy aliases retain their explicit checksum
guards. No existing archive entry is renamed, edited, removed or automatically
promoted across implementation identities.

## Telemetry

`train/measurements.py::statistics()` reports bounded process-local counters and
inclusive wall durations. It is independent of progress-file configuration;
`statistics(reset=True)` returns and resets the current totals. Descendants have
their own counters, so a parent's snapshot is not a whole-job total.

Events distinguish search requests/scopes from searches actually started and
completed, completed Bayesian trials, actual partition/ranking/meta estimator
fit invocations and failures, RAM/disk cache hits by namespace, and hashing,
snapshot, lock-wait, payload-load/write, checksum and calculation overhead.
Grid search reports completed fold evaluations and refitting separately.
Partition/ranking counts describe classifier invocations, not trees, boosting
rounds, neural epochs, preprocessing fits or calibration-map optimizations.
Inclusive nested durations overlap and must not be summed as CPU/server time.
An ending scope has an explicit `succeeded` flag; interruption does not imply
completion. `omiclass_runtime.telemetry.JobLog` aggregates execution details in
bounded summaries while retaining its existing counters and log budget.

## Reproduce bounded comparisons

The public runner `tests/benchmark_phase1.py` takes explicit source/output paths
and never opens experiment datasets. Run the two revisions in separate fresh
processes, with identical dependency environments and thread settings:

```bash
python -B tests/benchmark_phase1.py --source /path/to/frozen-59e5612 \
  --output /new/path/baseline --case ranking --family rf --persistent
python -B tests/benchmark_phase1.py --source "$PWD" \
  --output /new/path/current --case ranking --family rf --persistent
```

Repeat with `--family lgbm`, `xgb` or `smote`. `--case de` uses real training-only
limma/voom on synthetic counts and requires the documented R installation.
Ranking/DE fixtures use 40 main trials, ten preliminary trials and three folds
in both layers; tree counts/data sizes are intentionally small. `--case suite`
uses two outer/inner folds and two trials to exercise RF calibration, boosting,
native stacking and replay; omit `--persistent` to test ordinary API behavior.
`--case micro --persistent` separately measures schema validation, matrix-key
reuse, repeated parsing and resident payload reuse. Each output directory must
be new. Outputs, timings and trained synthetic models belong outside Git.
`--case transforms` checks all four embedding transformations, including
multiclass supervised selection, PCA and serialization. The runner also records
distinct fitted feature contexts and final Python/NumPy RNG states.

## Validation results

Validated on 2026-12-21 with Python 3.10.16, NumPy 1.26.4, pandas 2.2.3,
scikit-learn 1.5.2, skopt 0.10.2, joblib 1.5.2, LightGBM 4.5.0 and XGBoost
2.1.4. The frozen baseline's 157 Python/R framework, runtime and API files
match Git revision `59e5612` byte for byte; none is missing or different.

| Bounded fixture | Before, seconds | After, seconds | Speedup | Tree-estimator fits, before → after |
|---|---:|---:|---:|---:|
| Raw-input ranking, RF | 98.70 | 32.33 | 3.05× | 2,863 → 253 |
| Real limma/voom + RF ranking | 73.79 | 22.69 | 3.25× | 2,323 → 253 |
| LightGBM ranking | 116.40 | 26.62 | 4.37× | 3,763 → 253 |
| XGBoost ranking | 137.50 | 27.91 | 4.93× | 3,763 → 253 |
| Imbalanced SMOTE + RF ranking | 112.88 | 30.94 | 3.65× | 2,773 → 253 |
| Native suite, no persistent cache | 12.57 | 8.22 | 1.53× | 187 → 141 |

The native suite additionally fits three unchanged meta-logistic models in each
revision: total classifier fits are 190 → 144. Ranking fixtures use 48 training
and 12 external samples, 12 expression features (30 measured count genes for DE),
and 3–6 trees per forest/boosting model. Timings are representative single runs
on shared local infrastructure, not a controlled production scaling estimate.

Every ranking fixture makes 122 logical search calls. Actual completed searches
are respectively 92, 74, 122, 122 and 89 before optimization, versus five after:
one unchanged 40-trial main search and four distinct ten-trial preliminary
searches. The other 117 preliminary calls reuse results. The resulting 80 actual
trials × three folds + 12 importance-ranking fits + one final classifier fit
equal the independently measured 253 classifier invocations. Budgets and proposal
order are not shortened or regrouped.

Numerical comparisons are **exact** for all five ranking fixtures and the
native suite: final selected features, hyperparameters, individual fold scores,
OOF metrics/predictions/probabilities where applicable, final predictions and
probabilities, same-revision saved-model replay, and reordered external input.
Across ranking fixtures, 610 logical search traces contain 6,250 ordered trial
results and 18,750 individual fold scores; every compared value matches.
All 187 distinct fitted feature contexts for raw RF and 184 for SMOTE match,
as do final Python/NumPy RNG states. All four embedding transformations match
exactly, including multiclass selection, PCA components and saved replay.
Five representative saved models also replay exactly in **both directions**
between old and new source code, with zero probability differences.

Cache/model working storage (excluding validation JSON/logs) falls from
1,935,413 to 157,539 bytes for RF; 1,567,807 to 157,769 for DE; 2,565,289 to
159,379 for LightGBM; 2,567,321 to 161,411 for XGBoost; and 1,880,475 to
161,219 for SMOTE. RF writes 328 → 67 files, and LightGBM/XGBoost 418 → 67.
Existing payload/checkpoint formats are unchanged.

There is **no demonstrated general peak-memory reduction**. Parent peak RSS
is approximately 283–412 MiB across the suite/ranking fixtures. For example DE
is 412.32 → 396.48 MiB, while SMOTE is 293.80 → 299.96 MiB. These are parent
process peaks, not aggregate parallel-worker/R-process memory. Ranking fixtures
charge about 0.24 MiB to the LRU; the ordinary native suite charges about
3.73 MiB. Large owned snapshots and defensive copies can increase memory use.

Microbenchmarks: three full 8,000-column schema validations take 8.487 → 2.520 s;
30 keys for a 100 × 12,000 numeric matrix take 0.265 → 0.043 s (excluding the
one-time snapshot construction); six matrix parses take 0.217 → 0.064 s;
15 persistent-payload accesses take 0.242 → 0.056 s. These isolate operations,
not whole benchmark runtime. A tiny four-transform fixture instead takes
0.225 → 0.454 s: content keys/copies add overhead when individual fits are
very cheap. Setting the RAM budget to zero disables default RAM reuse.

Focused validation covers 127 distinct passing cases: 88 core/cache/classifier/
selection cases, nine isolated runtime/parallel cases, five exact-fSVA/reference
cases, four external prediction cases and 21 packaging/installer cases. Fourteen
of the core cases are new. Checks include mutation and same-size/mtime-restored
file rewrites, checksum tampering, failure publication, cache eviction/resource
caps, unsupported/unhashable inputs, batch/conditional trial counting and worker
serialization. `git diff --check` passes.

The subsequent complete review reproduced the historical asset-default failure
in all four `test_pairs_public_regression` variants on both unchanged `59e5612`
and Phase 1 when managed installation defaults are enabled. All four pass with
the intentionally unmanaged test defaults already used by the installation
validator, including their exact prediction/RNG assertions. The fixture itself
is unchanged. The documented full-suite commands now expose that test-mode
distinction explicitly.

The [complete release review](phase1-release-review.md) supersedes the focused
test counts above and documents the additional memory-safety corrections,
default-scorer checkpoint compatibility, full suites and packaging checks.

The detailed local evidence is in the ignored
`.native-validation/phase1-20261221/` directory: `comparison.json`,
`frozen_source_verification.json`, `cross_revision_replay.json`, per-fixture
results/search traces/feature contexts/measurements and test logs. Evidence
contains synthetic data only and is not release source.

## Limits and compatibility

- The audit's 65,660 duplicate searches correspond to a projected 1,969,800
  avoidable estimator fits and 3,440,865,663 logical checkpoint bytes. The
  archive has not been changed or rerun; these are audit-based projections,
  not measured full-experiment savings or promises about allocation time.
- LRU eviction, oversized states and unsupported custom estimators can reduce
  reuse. Matrices larger than the configured budget are parsed normally rather
  than retained; increase `OMICLASS_MEMORY_CACHE_MB` explicitly if desired.
- Source identities change with this implementation. Existing completed models
  remain loadable; old cached results are not automatically re-keyed or accepted
  under the new identity. Existing explicit compatibility/alias guards remain
  in force. No old checkpoints were rewritten.
- Full article workflows, five-seed production runs, new GPU extraction runs,
  total cluster storage/peak memory and 48-hour interruption recovery were not
  exercised by this phase. Optimizer recovery and scheduling are unchanged.
