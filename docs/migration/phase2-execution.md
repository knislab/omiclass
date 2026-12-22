# Phase 2 execution architecture

Implementation base: `b9692eb`. Scientific protocols, classifiers, trial budgets,
folds, calibration, donor splitting, MLP optimization and five benchmark seeds
are unchanged. This release adds no dependency or environment changes.

## Independently testable work packages

| Package | Implementation | Scope |
|---|---|---|
| BERT routing | `features/bulkrnabert_runtime.py`, both extraction callers, CUDA bootstrap, runtime activation | Explicit interpreter precedes every Python bootstrap; lexical venv paths survive. Child provenance records executable, package origins/versions and CUDA devices. Existing CUDA-library re-exec, bounded full-context attention, Pydantic compatibility and highest FP32 multiplication remain. |
| CPU leases | `utils/resource_phase.py`, `pool_dispatch.py`, CV/search/stacking/calibration/final-fit hooks | Root workers start with one CPU. Quiescent boundaries request a disjoint lease, capped by profile, affinity and available allocation CPUs. Children inherit the grant and existing nested-parallelism ceilings. No running fit is resized. |
| Memory/scratch | `pool_capacity.py`, `metrics.py`, measured admission | All thread-owned descendants are counted. PSS falls back to RSS; ancestor cgroup limits constrain headroom. Estimates reserve admission capacity, while measured overages borrow safe node headroom. Sustained whole-allocation pressure interrupts a large worker cooperatively. No per-estimate RSS kill. |
| Scheduling/lifecycle | `pool_policy.py`, dispatcher, supervisor, allocation budget | Interrupted work has preference; seed rotation and aging prevent a permanent priority monopoly. Exhausted dependencies close transitively, independent of unrelated allocations. GPU idle time is bounded. Optional explicit supervision resubmits ready pools within finite spend caps. |
| Search continuation | `train/search_journal.py` | Preserves native sklearn evaluation and skopt ask/tell ordering. Two atomic optimizer generations plus one framed, checksummed fold log retain optimizer/RNG state, pending proposals and committed fold scores. Completed Store payloads keep the old format. |
| Storage | `utils/storage_events.py`, `storage_ledger.py`, compact live-claim index | Admission and lease handling do not scan result/cache trees or historical claim directories. A background owner consumes publication hints and periodically reconciles persistent files. Inode deduplication preserves hardlink accounting. MLP exchange files use configured local scratch. |
| Extraction certificates | `extraction_certificate.py`, product adapter | Exact existing BulkFormer outputs can certify a finite set of witnessed seeds. Input/order, assets, source, normalization/correction, producer runtime, batching/device and pooling remain bound. Each pooling protocol has its own certificate. CellFM and BERT are ineligible. |
| Legacy bridge | `recovery.py`, `prepare_verified_recovery.py`, Store witnesses | Source-pinned, opt-in import of completed old units using exact live historical keys and original library identity. Old payloads are checksummed before loading; new provenance lives outside the archive. Frozen extraction products require the full scientific extraction contract. |

CPU phase handshakes use private local files; shared claims use existing POSIX
flock and atomic-rename semantics. A worker waits for its ACK before using a
new grant. An exception retains its lease until session cleanup, avoiding CPU
release while native descendants are unwinding. Ordinary API users without a
pool keep their existing CPU execution path and Phase 1 bounded memory caches.

Memory admission learns conservative peaks for matching operation/configuration
families. The pool bounds each process's memory cache to the smaller of its
requested cap and a share of 5% of the initial worker RAM estimate. Measured
tree memory includes caches, loaded recovery indexes and native children. This
is sampled protection rather than a guarantee against a sudden kernel OOM.

Persistent-storage snapshots identify reconciliation age and errors. Publication
hints are advisory: unmanaged writes, deletions and crashed buffers are covered
by periodic reconciliation and live filesystem-free-space checks. Maintain
headroom; this is not a filesystem quota. No trained model, checkpoint or
deployment dependency is evicted by the ledger.

## Recovery boundaries and compatibility

Incremental search continuation is gated to the pinned sklearn 1.5/skopt 0.10.2
evaluator, supported seeded framework/estimator families, standard scorers and
non-refitting searches. Unsupported custom estimators/scorers retain the prior
completed-only behavior. A checkpoint from another implementation/library
identity is never silently accepted.

| Stage | Durable recovery unit | Work that can repeat |
|---|---|---|
| Input preparation / normalization | Existing completed managed product/receipt | Unfinished preparation or normalization |
| Preprocessing / DE / ranking | Existing completed cached fit/ranking | Unfinished individual fit or R invocation |
| Bayesian search | Each parent-committed scored fold plus sequential optimizer ask/tell state | Active fits/results not yet committed; after corruption, work beyond the last valid generation |
| Feature-subset optimization | Completed selection/search units, with incremental search continuation inside | Current uncommitted selection/fit |
| Outer CV and stacking OOF | Existing completed fold/block, plus completed inner search work | Uncommitted outer work outside its completed inner units |
| Calibration / final fitting | Existing completed calibrated/final model | Current calibration or final estimator/neural fit |
| Frozen GPU extraction | Completed full extraction product | Current incomplete extraction |
| External prediction | Existing completed prediction receipt | Current incomplete prediction stage |

A computation taking more than 48 hours in total can progress over allocations
when its individual noncheckpointable fits fit within usable allocation time.
An individual estimator fit or extraction longer than that time remains a
blocker. The optimizer journal does not add estimator/epoch or GPU-batch recovery.
SIGKILL can discard up to the active fold fits; graceful boundaries retain
parent-committed scores. No scientific budget is shortened on resume.

The original `59e5612` archive remains immutable. Its 560 completed stage
receipts are historical evidence, not automatically rewritten current receipts.
The bridge inventories 20 extraction products, 131,229 completed cache/checkpoint
units and 11 raw-native candidates. A matching live scientific-payload witness
is required before adopting a particular cached value; inventory counts are
not guaranteed hit counts. Different payload bytes under one historical key
are quarantined as ambiguous. Missing/unproven path bindings cause misses.
Old incomplete searches have no optimizer state to recover retroactively.

The bridge reconstructs the original identity from frozen source and current
installed libraries. Native dependency locks must be unchanged, including
joblib/Pydantic versions. Its source allowlist is explicit in
[phase2-source-compatibility.json](phase2-source-compatibility.json); review it
with the source diff before enabling recovery. It cannot authorize an old-key
or payload-checksum mismatch. Do not combine it with source-identity overrides.
When a successful transfer checksum inventory exists, indexing reuses that
immutable inventory instead of opening every completed unit on NFS. Actual
marker source/bindings, payload hashes and live scientific keys remain checked
at adoption. Source-pinned, checksummed witness receipts avoid recomputing old
matrix hashes on subsequent equivalent requests. Process-local loaded values
reuse Phase 1's bounded cache with file-generation mutation detection.

Transitive artifact handles under the original run root resolve to the
preserved archive and retain checksum verification. New dependency journals
record the resolved paths. Keep the archive and recovery manifest available
when replaying such recovered models; relocating external R installations or
model assets still needs explicit verified configuration. The bridge does not
silently substitute a different laboratory environment.

Example preparation on the machine holding the preserved archive:

```bash
PY=/absolute/path/to/validated/environment/bin/python
ARCHIVE=/absolute/path/to/preserved/experiment
RECOVERY=/absolute/path/to/new/recovery-provenance
"$PY" -I -B tools/prepare_verified_recovery.py \
  --archive "$ARCHIVE" --destination "$RECOVERY" \
  --approved-changes docs/migration/phase2-source-compatibility.json
# After reviewing the preview, --execute writes NEW provenance/index only.
"$PY" -I -B tools/prepare_verified_recovery.py \
  --archive "$ARCHIVE" --destination "$RECOVERY" \
  --approved-changes docs/migration/phase2-source-compatibility.json --execute
export OMICLASS_RECOVERY_MANIFEST="$RECOVERY/recovery.json"
export OMICLASS_RECOVERY_SHA256="$(sha256sum "$OMICLASS_RECOVERY_MANIFEST" | cut -d' ' -f1)"
```

For relocated input/asset files, `--bindings FILE.json` accepts original absolute
filenames mapped to `{ "path": "new absolute filename", "sha256": "verified digest" }`.
Directory-only aliases and unverified environment/library relocation are not
accepted. Preserve original source paths when possible; do not substitute
unchecked laboratory directories. Actual adoption across every legacy stage
and every relocated dependency still requires deployment-specific validation.

For complete stage reuse, use [verified stage adoption](stage-recovery.md).
It adds fail-closed stage/dependency checks, a model inventory and a recovered
plan propagated through every worker. The cache-only example above does not
by itself suppress completed stages. Use the recovered plan, rather than a
fresh target plan, for submission previews and any later approved launch.

For the latest CLL recovery deployment, use
[biu-cll-recovery-cpu512.example.json](biu-cll-recovery-cpu512.example.json) and
the [updated storage/capacity plan](stage-recovery.md#updated-cpu512-capacity-and-storage-plan).
It supports 64/112-CPU grants with a 90 GiB new-output budget and 32 GiB free-space
reserve. The older CPU192/CPU512 examples below remain generic starting profiles;
their 130 GiB managed budget is not the current recovery allowance.

## BIU resource recommendations

These are starting estimates, not production measurements of this revision.
The CPU server is billed for its entire allocated wall time. Optimize completed
scientific work per server-hour; worker utilization alone is insufficient.

| Example | CPU allocation | Initial native-stack profile | Initial concurrency |
|---|---|---|---|
| [CPU192](biu-cll-pool-phase2-cpu192.example.json) | Exclusive `cpu192G-48h`, all Slurm RAM, 20% safety | Up to 5 phase CPUs, 40 GiB RAM, 2 GiB scratch | 3 native stages; up to 7 total, subject to measured admission |
| [CPU512](biu-cll-pool-phase2-cpu512.example.json) | Exclusive `cpu512G-48h`, all Slurm RAM, 20% safety | Up to 5 phase CPUs, 40 GiB RAM, 2 GiB scratch | 8 native stages; up to 12 total, subject to measured admission |
| L4 in both | One GPU, `L4-12h`, 4 CPUs, 64 GiB allocation RAM | Existing extraction batching and numerical precision | One extraction; release after 120 seconds without useful ready work |

The examples cap CPU cycles at two allocations / 95h40m cumulative reservation
and GPU cycles at three allocations / 35h30m. Budget reservations charge full
requested wall time until clean completion records actual controller duration;
crashed cycles stay conservatively charged. `max_requeues` bounds both automatic
Slurm restarts and additional supervised/manual cycles for that selection.
`--resume` resets exhausted stage failures, not allocation spend records.

The 130 GiB managed-retention cap and 20 GiB filesystem-free-space margin are
operational guards, not proof that the benchmark fits the account quota. Existing
v1 output, input/model files and environments also consume real space. Confirm
quota and actual available node-local scratch before selecting these estimates.

## Future deployment commands

The following are for a reviewed/published revision. They were not executed on
BIU. Conda 4.14 need not solve dependencies during a framework-only refresh.
Do not run both CPU examples for the same experiment.

These are generic fresh-run commands. For the existing CLL recovery, follow
[stage-recovery.md](stage-recovery.md) instead, keeping the original checkout
frozen, reusing its artifacts and using the updated recovery profile.

Offline preparation (no allocation or training):

```bash
PROJECT="$(readlink -f /home/ls/katzm/omiclass_project)"
cd "$PROJECT/omiclass"
PY="$PROJECT/envs/omiclass-native/bin/python"
# After review/publication, update to the reviewed public-release revision.
git fetch origin public-release
git switch public-release
git pull --ff-only origin public-release
bash install.sh --prefix "$PROJECT/envs/omiclass-native" \
  --models "$PROJECT/data/models" --from-lock --resume --refresh-framework

CONFIG="$PROJECT/biu-cll-pool-v2-cpu512.json"
cp --no-clobber docs/migration/biu-cll-pool-phase2-cpu512.example.json "$CONFIG"
"$PY" -I -B tools/verify_encoder_assets.py --models "$PROJECT/data/models"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$PY" -I -B -m omiclass_runtime \
  --config "$CONFIG" preflight --task cll/internal --hash --environment \
  --backend cpu --backend bulkformer --backend cellfm --backend bulkrnabert

# These filesystem probes create only their own small test files. Run a publish
# probe on one node and an observe probe on another using its reported digest.
"$PY" -I -B -m omiclass_runtime filesystem \
  --path "$PROJECT/phase2-filesystem-probe" --publish

"$PY" -I -B -m omiclass_runtime --config "$CONFIG" plan --task cll/internal
# Saving a plan initializes the NEW managed run roots; no training/allocation.
PLAN="$("$PY" -I -B -c 'import sys;from omiclass_runtime.config import load;print(load(sys.argv[1])["roots"]["intermediates"])' "$CONFIG")/recovery-target.plan.json"
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" plan \
  --task cll/internal --output "$PLAN"
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" pool-submit --manifest "$PLAN"
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" pool-watch --manifest "$PLAN"
```

Commands below **request paid resources** and require separate launch approval:

```bash
# One submission cycle. Only pools with currently ready useful work are sent.
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" pool-submit \
  --manifest "$PLAN" --ready-only --submit
# Alternative: one explicit bounded supervisor, on a site-approved control host.
# Do not run this concurrently with another supervisor for the same selection.
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" pool-watch \
  --manifest "$PLAN" --execute --timeout 172800 --interval 30
```

The supervisor uses `squeue`, refuses unreadable scheduler state, preserves
cancellation, and stops at retry, dependency, spend or persistent-resource
blockers. It queries current user-owned jobs and matches stable selection/pool
job tags, so purged historical job IDs do not prevent detecting a later cycle.
Slurm's `--requeue` alone does not resubmit a normal exited job.
Detection inside a real allocation uses `pool-run --manifest ... --pool cpu`
preview plus `omiclass_runtime.pool_capacity.detect`; actual affinity is never
expanded beyond what Slurm/cgroups permit. Verify CPU affinity and local scratch
from both allocated nodes before a bounded science validation, then full launch.

Read-only resource detection **inside an existing allocation** (the output on
a login node describes that login node):

```bash
"$PY" -I -B -c 'import json,sys;from pathlib import Path;from omiclass_runtime.config import load;from omiclass_runtime.pool_capacity import detect;c=load(sys.argv[1]);p=c["pool"]["pools"][sys.argv[2]];print(json.dumps(detect(p,Path(c["roots"]["scratch"]).parent),indent=2))' \
  "$CONFIG" cpu
```

Use `gpu` in the GPU allocation. If affinity is narrower than the billed node,
have BIU confirm the correct `cpus-per-task` request before a full launch; the
runtime never expands affinity outside Slurm's grant. `df -B1 "$PROJECT"`
reports filesystem space, not necessarily the user's quota. Check the site's
quota reporting separately. Cross-node observation uses the published probe's
digest with `filesystem --path ... --observe-sha256 DIGEST`.

## Manual GPU validation

On a machine with an already assigned GPU, after refreshing this framework in
the validated native prefix:

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -I -B tools/validate_phase2_gpu.py \
  --models "$PROJECT/data/models" \
  --output "$PROJECT/phase2-gpu-validation"
```

This runs deterministic synthetic full-vocabulary fixtures for BulkFormer
(both pooling protocols), CellFM 1/20 views and BERT. PATH intentionally excludes
the Conda environment; BERT must use its explicit interpreter and CUDA bootstrap.
It saves detailed logs, arrays, actual child CUDA provenance, model replay and
external prediction evidence. `--model bulkrnabert` limits a targeted rerun;
`--reference-results OLD_VALIDATION_ROOT` adds numerical reference comparisons.
This command itself does not submit Slurm jobs; run only within an authorized
GPU allocation or on the assigned Knislab GPU machine.

Local regression and measured comparison results are recorded separately in
[phase2-validation.md](phase2-validation.md). All four Phase 2 GPU protocols
passed on Knislab's NVIDIA A2, including both BulkFormer pooling outputs, the
production BERT bootstrap and saved-model/external prediction checks. Actual
BIU pooled execution, L4 compatibility, NFS behavior, resource profiles and
production throughput still require deployment validation.
