# BIU migration implementation and validation report

This is a fresh-run execution system around the existing scientific implementation. No historical migration system was added. Portable contexts disable inherited legacy compatibility/cache-alias settings and restore the caller’s environment afterward. No production benchmark, actual Slurm submission, image publication, external data transfer, commit or push was performed. Existing datasets, results, checkpoints, receipts and processes were not modified or controlled.

## Phase status

Status categories distinguish local verification from external validation. See the operator guide for exact commands and the validation section below for evidence.

| Phase | Status | Delivered scope / remaining dependency |
|---|---|---|
| 1. Architectural decisions | IMPLEMENTED AND VERIFIED | Fresh namespaces, all five seeds, four images, optional execution layer, original scientific catalogue and native family-selecting stack |
| 2. Git/repository preparation | IMPLEMENTED AND VERIFIED | Targeted allowlists, required runners/shared code/configuration/tests, packaging/context exclusions, isolated source-release simulation and offline wheel installation. Changes remain uncommitted; the owner must commit them before another Git clone can receive them. |
| 3. Central directories | IMPLEMENTED AND VERIFIED | Eleven disjoint logical roots, precedence/containment, read-only source, child environments and local/container/Slurm templates |
| 4. Storage/lifecycle | IMPLEMENTED AND VERIFIED | Certified shared products/handles, existing slim exports/reference sharing, managed standalone mode, independent receipt/export-verified cleanup, pins, reports and resource sampling. Production savings need pilot measurement; immutable-object GC remains conservative. |
| 5. Checkpoint/recovery | IMPLEMENTED AND VERIFIED | Native stacking OOF blocks/outer folds, final fits, foundation folds/LR searches, candidate predictions, atomic preparation and signal boundaries. Whole-search/extraction boundaries remain intentional. |
| 6. Independent stages | IMPLEMENTED AND VERIFIED | Preparation, normalization/correction, extraction, CPU classification, comparison and prediction stages; certified file interface and runtime-independent consumers. Real-weight, cross-image execution needs environment validation. |
| 7. Concurrency | IMPLEMENTED AND VERIFIED | Per-configuration ownership, shared preparation/product locks, atomic publication, unique attempts/scratch/provenance, lifecycle locks, concurrent-miss tests and filesystem probe. BIU cross-node locking/visibility still needs validation. |
| 8. Four images | IMPLEMENTED BUT REQUIRES ENVIRONMENT VALIDATION | Complete definitions, pinned requirement sets, source-only build contexts, explicit UID entrypoint, smoke/build/conversion tools. Docker daemon access denied; no images built here. |
| 9. Slurm orchestration | IMPLEMENTED BUT REQUIRES ENVIRONMENT VALIDATION | Offline DAG, arrays/dependencies/global capacity tokens, selectors, resource profiles, immutable retries and simulated scheduler tests. No live Slurm submission performed. |
| 10. Third cohorts | IMPLEMENTED AND VERIFIED | BRCA/IBD/RA source coverage for every configuration/candidate; strict prediction-only mode cannot schedule missing source fits. Actual RA and other scientific incompatibilities remain external blockers. |
| 11. Monitoring | IMPLEMENTED AND VERIFIED | Read-only terminal/JSON status, scheduler aliases/accounting, stale/active distinction, optional full hash verification, workflow/seed/stage/resource/storage summaries. Actual BIU accounting requires validation. |
| 12. Assets/preflight | IMPLEMENTED AND VERIFIED | Logical external manifest, known hashes/sizes/revisions, private CLL protocol separation, header/split/Parquet/native-compatibility and runtime checks. Missing compatible data and assets are BLOCKED BY EXTERNAL DEPENDENCY. |
| 13. Validation | IMPLEMENTED AND VERIFIED | Synthetic fits, interruption/parity/concurrency tests, clean installation/relocation/read-only source, offline all-workflow/all-seed planning and simulated scheduling; exact results below. Full production/image/BIU validation remains unexecuted. |
| 14. Documentation | IMPLEMENTED AND VERIFIED | Operator guide, local/Docker/Apptainer/BIU configurations, inventory, commands, coverage/limitations and file inventory |
| 15. Existing-work protection | IMPLEMENTED AND VERIFIED | New managed roots only, fail-closed ownership checks and cleanup; no commits, publication, production submissions or historical migration |
| 16. Final deliverable | IMPLEMENTED AND VERIFIED | This report, linked operational guide, validation evidence and changed-file inventory |

The implementation does not claim production readiness of unbuilt containers or an untested cluster. No independently defined phase is marked NOT IMPLEMENTED. Finer optimizer/extraction continuation and unrestricted immutable-store garbage collection were deliberately not introduced; their current coverage and limits are explicit below.

## Architecture

`omiclass_runtime` is an optional operational package. Native `_shared.catalogue`/`model_runner` plans remain the source of scientific configurations. Public snapshots relocate operational paths without requiring historical result files. The full offline graph covers 23 workflows and five seeds: 35,580 stage nodes, including 16,600 classifier jobs and 4,980 third-cohort prediction jobs. Static blockers are represented, propagated and never counted as successful completion. The complete graph currently has 24,390 statically eligible and 11,190 statically blocked stage nodes. These are stage counts, not unique scientific configurations; missing files/environment checks may add blockers.

```mermaid
flowchart LR
    P[Shared input preparation] --> N[CPU normalization and configured correction]
    N --> E[Frozen extraction in encoder runtime]
    E --> F[Certified immutable product]
    F --> C[CPU feature processing and classification]
    P --> C
    C --> M[Original classifier comparison]
    C --> PN[Third-cohort normalization]
    PN --> PE[Third-cohort extraction]
    PE --> PR[CPU prediction: every saved candidate]
```

Extraction request identity includes actual ordered numeric data, relevant metadata, gene/sample ordering, scientific configuration, mode/seed/pooling, implementation bytes and asset content. Producer runtime/package/image information is recorded separately. CPU consumers verify products without requiring the GPU producer's installed libraries. Optional `producer_ids` pin CPU/backend products to an operator-chosen immutable runtime identity; use validated image digests for those IDs, not mutable descriptive labels.

Only unselected frozen features are shared. Supervised processing, PCA/reduction fitting, feature selection, calibration and model selection retain their original fold ownership. Target outcomes cannot select, refit or retune source models. Native stacking continues selecting base families inside each permitted training scope; no fixed-six shortcut is used by the portable graph.

Worker ownership is per stage/configuration. Shared products/preparation have their own locks. A shared lifecycle reader lock covers a worker; cleanup requires its exclusive counterpart. Atomic publication and checksum receipts separate complete outputs from partial attempts. Slurm arrays request GPUs only for configured GPU extraction modes, then release that allocation before CPU fitting. `--prediction-only` consumes existing certified source stages without submitting or fitting them.

## Container readiness

| Image | Definition/runtime | Status |
|---|---|---|
| omiclass-cpu | Python 3.9, R 4.3, core classifiers/native stacking, DE/limma/exact fSVA, PyTorch CPU, Parquet, API/article runtime/reporting | IMPLEMENTED BUT REQUIRES ENVIRONMENT VALIDATION |
| omiclass-bulkformer | CPU base plus Torch 2.8/CUDA 12.8, compatible PyG/sparse/Performer and authorized source-only context | IMPLEMENTED BUT REQUIRES ENVIRONMENT VALIDATION |
| omiclass-cellfm | CPU base plus compatible PyTorch port, MindSpore checkpoint reader, Scanpy/AnnData and pinned dependencies | IMPLEMENTED BUT REQUIRES ENVIRONMENT VALIDATION |
| omiclass-bulkrnabert | CPU base plus independent Python 3.10/JAX 0.4.19/Haiku/Pydantic/joblib/CUDA dependencies and highest-precision bounded attention bootstrap | IMPLEMENTED BUT REQUIRES ENVIRONMENT VALIDATION |

The attempted CPU build stopped at `docker info`: permission denied connecting to `/var/run/docker.sock`. No layer build, dependency solve/download, image smoke test, SIF conversion, real-weight image extraction or GPU image test succeeded here. Build/conversion previews and entrypoint/unit tests are verified separately. Source-only context creation also passed for the authorized local BulkFormer (4 Python files), CellFM (7) and BulkRNABert (25) trees, matching the recorded audited hashes and copying no weights. Local host imports are not evidence of image readiness.

Primary versions and Python requirement closures are pinned. Successful builds must still lock/archive the resolved Conda/platform dependency solution and image/base digests. CPU images record Conda, pip and OS package manifests; encoder images record their extra environments. `BASE_IMAGE` accepts a digest-pinned base. Apt repositories/base tags and Conda transitive selection cannot be described as fully reproducible until that environment validation/archive step is completed.

## Tests and scientific equivalence

The core regression run passed **787 tests**, with one native-R test skipped until an explicit library was supplied; the separate native exact-fSVA run passed **2 tests**. The focused migration/parity run passed **48 tests**, the BERT bootstrap/precision-contract run passed **16 tests**, and the final scientific check passed **36 tests**, the operational check passed **19 tests**, and the article suite passed **252 tests**. The final combined portable suite passed **28 tests**. The final clean-checkout simulation installed a wheel and passed **176 tests** from read-only relocated source. These later checks cover the final source changes. These suites overlap; their counts must not be added. Final test results are recorded in [validation evidence](validation.json). Earlier failures were used to repair fixture containment, obsolete SCAN-B training expectations, subprocess stubs, atomic storage expectations and the interpreter re-execution boundary. Their initial counts are not presented as passing results.

Verified equivalence includes exact predictions/probabilities, CV metrics, fold recipes, selected results and RNG state for RF, SMOTE-RF, XGBoost and LightGBM against the historical reference implementation where that Git revision is available. Serialized export bytes intentionally differ under the compact storage layout; actual historical/current exports are loaded and their inference compared. Native/foundation API suites verify training-only fitting and label-invariant selection. Controlled interruptions produce identical native stacking outer predictions/OOF probabilities, foundation CV predictions and external candidate predictions after recovery. Tests confirm completed units are reused and changed inputs invalidate reuse.

The clean-checkout procedure copies Git-tracked plus currently Git-eligible uncommitted source only, checks required runtime source coverage, builds/installs a wheel offline with preprovisioned scientific dependencies, then runs planning/tests from chmod read-only source. It is a release simulation, not a new commit or proof of a clean dependency solve. No ignored local registry, dataset, weight or historical result is copied. Wheel core imports are checked outside the source directory; benchmark source is supplied explicitly.

No production-scale numerical parity, real-weight cross-container parity, BIU scheduler integration, BIU filesystem locking or GPU driver/runtime equivalence is claimed. The operator guide supplies those validation commands and a pilot sequence.

## Storage and recovery

Permanent scientific outputs, every fitted candidate, exported prediction bundles, selected-model provenance, split definitions, completion receipts and inference reference dependencies remain retained. Normalized/frozen products and reusable references are shared by compatible requests; consumers use lightweight handles instead of matrix copies. Existing slim model serialization and corrected/reference artifact infrastructure remain in use. New completed-search/checkpoint serialization avoids raw optimizer-history duplication, and bounded telemetry limits per-attempt log growth.

Managed standalone and article runs have the same optional directory/checkpoint/lifecycle machinery. `full` and `resume` retain recovery/debugging material. `prediction` can release independently certified configurations' caches/checkpoints outside their receipt inventories, unpublished temporary trees, and uncertified abandoned attempts after a verified successor. Incomplete consumers, any saved dependency pin, and unverified consumers outside a filtered cleanup graph protect shared paths. Lock files and immutable scientific products remain. Global immutable-object GC remains conservative because future predictions must remain runnable. Existing token-record granularity is retained; shared products remove repeated extraction copies but can still contain many token files. Input preparation retains the original workflow-wide source bundle, so its declared files remain preconditions for filtered runs.

`storage` reports retained logical/allocated bytes and file counts by root and existing task/seed/configuration record; overlapping shared-cache rows are explicitly labeled. Cleanup dry-run estimates reclaimable allocated bytes; hardlink sharing can reduce physical reclamation. Worker measurements sample owned Python/R/joblib descendant RSS/PSS and owned local scratch every five seconds plus boundaries. Short peaks may be missed. A process high-water RSS record is also retained. No production savings percentage, historical peak storage or full-benchmark capacity estimate is fabricated.

Recovery covers completed native searches/candidates/CV folds/final fits; honest-stacking OOF base blocks, outer stacks and final OOF assembly; fixed-head foundation outer folds and LR inner searches; completed immutable normalization/extraction products; and completed model-level external/third-cohort predictions. Preparation and publication are atomic. SIGUSR1 stops at completed checkpoint boundaries; termination/node loss may leave a stale record but cannot certify an incomplete unit.

A partially completed Bayesian search repeats that search; proposal ordering/random-state/budget continuation was not changed. A partially completed extraction repeats one compatible group; sample batching/RNG behavior was not altered. A partial neural final fit or prediction candidate repeats that unit. Stage/search timing and resource instrumentation support a measured decision once BIU wall-time limits are known. Unidentified arbitrary stacking callbacks bypass checkpoint reuse rather than risk sharing an invalid fitting identity.

## External blockers and BIU settings

Required external work is BLOCKED BY EXTERNAL DEPENDENCY until the owner supplies authorized expression/count/TPM matrices, metadata, split/holdout files, annotations/gene lengths, exact source trees, vocabularies and weights according to the logical inventory. The private CLL protocol sidecar must accompany the external inputs; its hash is pinned and its identifiers remain excluded from Git. BulkFormer/CellFM independent revision metadata was unavailable, so exact audited source-file hashes are used; do not substitute a current upstream checkout without parity validation.

Existing scientific blockers include missing processed RA expression and unverified RA prediction endpoint, strict CLL/DKFZ measured-gene requirements, COVID BERT vocabulary coverage, and incompatible count/normalized-input combinations. They remain required, visible blockers. None was resolved by imputing data, relaxing thresholds, changing labels/gene universes or modifying protocols.

BIU must supply actual shared/local roots, CPU/GPU partitions, account/QoS/constraints, cgroup/resource limits, array/submission/dependency quotas, wall times, scratch reservations, container executable/images/bind policy, compatible NVIDIA drivers, and working Slurm accounting visibility. Example paths/resource sizes are placeholders. The global concurrency cap applies to one generated submission invocation; separate submissions need a coordinated site/account cap. Local stage execution is sequential; Slurm provides parallel arrays.

## Commands and production handoff

Use the complete [operator guide](README.md) for installation, configuration generation, asset inventory/preflight, image build/SIF conversion, one-workflow/seed/configuration runs, third cohorts, status, retry/resume and cleanup. Its commands are executable templates after replacing the explicitly marked external settings. The shortest operational sequence is:

```bash
python -m pip install '.[benchmark,test]'
python tools/configure_benchmark.py --workspace "$WORKSPACE" --scratch "$SCRATCH" \
  --runtime apptainer --image-directory "$IMAGES" --output "$CONFIG" \
  --partition "$CPU_PARTITION" --gpu-partition "$GPU_PARTITION" --account "$ACCOUNT"
python -B -m omiclass_runtime --config "$CONFIG" preflight --hash --environment
python -B -m omiclass_runtime --config "$CONFIG" plan --output "$PLAN"
python -B -m omiclass_runtime slurm --manifest "$PLAN"
# After image/runtime, filesystem, data and representative pilot validation:
python -B -m omiclass_runtime slurm --manifest "$PLAN" --submit
python -B -m omiclass_runtime status --manifest "$PLAN" --scheduler --verify
python -B -m omiclass_runtime slurm --manifest "$PLAN" --retry --submit
```

Before production: review/commit the source changes yourself; obtain external assets/private sidecar without redistributing them; replace all path/account/partition placeholders; build and archive validated image digests/locks; convert and import-test SIFs; run per-image data/runtime/device preflight on allocated nodes; validate cross-node visibility/locking; inspect all blockers and DAG coverage; run representative native/fSVA/encoder/CPU-consumer pilots with interruption/resume; measure actual memory/scratch/time/storage and adjust allocations; check queue/dependency limits; then explicitly submit. No production handoff step was silently executed.

Created/modified source and configuration files are listed in [FILES.md](FILES.md). The current local changes are uncommitted.
