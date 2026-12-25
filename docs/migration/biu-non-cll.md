# BIU non-CLL benchmark

Use [biu-non-cll.example.json](biu-non-cll.example.json) with the existing
checkout/environment/assets. No CLL workflow or source dependency is included.
This is preparation only until an explicit `--execute`/`--submit` command below.
**Do not pull code or refresh the shared environment while the CLL allocation
or any other source-dependent Omiclass allocation is active.** Deploy after it
ends; the new output roots and scratch directory are separate from CLL.

For a run already started on `797d3e3`, follow the
[verified scheduler continuation](scheduler-continuation.md) instead of rebuilding
its plan. That procedure preserves completed work and allocation budgets.

## Plan and resources

The catalogue-only plan contains 18 runnable workflows, all five original seeds,
and 21,840 stages. Deployment input/compatibility preflight can further exclude
unsupported configurations; its evidence is saved, never silently substituted.

| Stage | Catalogue-eligible count |
|---|---:|
| Preparation | 80 |
| Normalization / extraction | 505 / 505 |
| Classification | 11,020 |
| Comparison | 2,280 |
| Prediction normalization / extraction | 2,400 / 2,400 |
| Prediction | 2,650 |
| CPU / GPU stages | 18,935 / 2,905 |

Training workflows: ALS (internal, HiSeq), AML (internal, TCGA), B-ALL
(internal, GSE181157), BRCA (internal, APOLLO), COVID (internal, GSE156063),
HEART (internal, GSE116250), IBD (internal, IBDMDB), UCEC (internal, CPTAC).
Prediction-only workflows: BRCA/SCAN-B and IBD/GSE235236.

The [benchmark policy](../benchmark-policy.md) excludes
`expression__none__omiclass` and `expression__limma__omiclass`. Exact-fSVA configurations are
temporarily excluded throughout the non-CLL benchmark; frozen-quantile Omiclass remains included; raw LR/SVM/MLP, DE, foundation protocols, all four
representations and applicable corrections are unchanged. No seed, budget,
feature-selection, stacking, calibration or holdout protocol is changed.

The seven independent single-allocation pools request:

- `cpu512_a`, `cpu512_b`: two exclusive `cpu512G-48h` nodes, all granted RAM/CPUs.
- `cpu192_a`, `cpu192_b`, `cpu192_c`: three exclusive `cpu192G-48h` nodes, all
  granted RAM/CPUs.
- `l4_a`, `l4_b`: two `L4-12h` allocations, one GPU, eight CPUs and 64 GiB RAM
  each. No GPU type/GRES spelling is assumed.

Native Omiclass pipelines may claim either CPU512 pool via the existing `pool`
resource field's list form. Their higher priority favors CPU512 heavy work;
lighter work uses CPU192 and can backfill spare CPU512 capacity. Actual affinity,
Slurm/cgroup RAM and free scratch space bound concurrency, with 20% RAM and
8 GiB scratch margins. CPU scratch caps are 48 GiB/allocation; GPU caps are
16 GiB/allocation. These are caps, not assumed available capacity. Scratch is
`/tmp/omiclass-katzm-benchmark`, configurable independently of CLL.

One immutable DAG and persistent claim locks coordinate every workflow/seed
across all pools. A stage cannot execute twice concurrently. Independent pools
can all run when prerequisites and resources permit; idle pools exit after
120 seconds. The existing supervisor replaces missing pools only when useful
work is ready, including GPU work becoming ready later. No inter-allocation
Slurm dependency serializes the seven allocations.

CPU allocations request 47:50 hours; GPU allocations request 11:50 hours, with
checkpoint/drain warnings. Per-slot paid-time caps are about 191.3 CPU
server-hours or 189.3 GPU-hours: approximately 956.7 server-hours and 378.7
GPU-hours in aggregate. Up to 32 CPU or 64 GPU cycles permit short idle releases;
these are finite safety caps, **not runtime estimates or completion guarantees**.
Adjust them explicitly if pilot measurements justify more time.

## Unsupported entries and storage

`unsupported.json` records all catalogue/preflight exclusions by workflow, seed,
stage and configuration. Catalogue-only unsupported entries total 11,115 stages:

- `ra/internal`, `ra/r4ra`, `ra/peac`: unavailable processed expression / unverified
  external endpoint. No synthetic counts or endpoint recoding.
- COVID: insufficient measured BulkRNABert vocabulary coverage in both cohorts.
- HEART/GSE116250 and UCEC/CPTAC: DE/BulkFormer/CellFM count requirements where
  only normalized expression is available.
- BRCA/SCAN-B: no measured target counts for CellFM prediction.

Required missing/mismatched files or environment failures stop preparation,
rather than being silently treated as scientific exclusions. Read-only native
compatibility checks may add genuine configuration blockers. Comparisons remain
blocked if any required primary family is unsupported.

SCAN-B prediction consumes `${inputs}/data/brca_scanb/processed/tpm.csv` and
`metadata.csv`; its retired `brca_tcga_scanb_v2` training exports are unnecessary.
Annotation checks follow the execution planner's portable remapping, including
`${annotations}/gencode_v34_GRCh38_hg38.csv` for ALS, with recorded checksum checks.

All new durable outputs, checkpoints, artifacts, logs and plan reports live under
`/private/knisbacher-lab/omiclass-benchmark/`. Inputs, metadata, annotations,
pretrained models and the native environment remain in the original project.
Storage admission uses filesystem available capacity; every durable filesystem
must retain 100 GiB free after live reservations and the next stage's allowance.
The inode ledger is diagnostic: BIU NFS can report inflated `st_blocks` values.
The former 900 GiB inode-sum gate is disabled by the filesystem policy.
Check BIU quota as well: filesystem free-space queries do not discover quotas.

Full retained storage for this optimized non-CLL run has not been measured.
A rough reference is the earlier CLL peak of 66.37 GiB times 16 training
workflows, about **1,062 GiB / 1.04 TiB**, before additional prediction evidence.
Dataset sizes, excluded raw native runs and optimized reuse differ, so this is
neither a validated forecast nor a bound. **Completion within the available
filesystem capacity is not established.** The guards can stop new admission;
in-flight writes are not a filesystem hard quota. No automatic deletion is
enabled by the retention setting (`retention=resume`). Verified fSVA retirement
is explicitly available during controlled pauses; see [fSVA storage](fsva-storage.md).

The summary's sum of per-stage persistent reservations is an admission-planning
quantity, not a storage forecast: they are not all simultaneous or measured
retained payloads. Measure growth during the first workflows. If space becomes
limiting, stop the supervisor and wait for workers to end before reviewing the
existing `storage --cleanup --policy prediction` dry run. That cleanup preserves
verified model exports and pinned prediction dependencies, but can retain many
shared caches; it cannot guarantee enough reclaimed space. Never delete CLL data.

## Manual deployment and preparation (login node, no allocation)

Wait until the CLL allocation ends and stop any old supervisor before updating.
An active allocation needs the same source/interpreter bytes for its lifetime.

```bash
set -euo pipefail
ACTIVE="$(squeue --noheader --user="$USER" --format='%j')"
if [[ "$ACTIVE" == *omiclass-* ]]; then
  echo 'Wait for existing Omiclass allocations before updating shared code.' >&2
  exit 1
fi
PROJECT=/home/ls/katzm/omiclass_project
REPO="$PROJECT/omiclass"
ROOT=/private/knisbacher-lab/omiclass-benchmark
PY="$PROJECT/envs/omiclass-native/bin/python"
cd "$REPO"
git pull --ff-only origin public-release
PREFIX="$("$PY" -I -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["prefix"])' "$PROJECT/envs/.omiclass-native-install/installation.json")"
PY="$PREFIX/bin/python"
"$PY" -I -B tools/install_native.py --prefix "$PREFIX" --resume --refresh-framework
mkdir -p "$ROOT"
cp -n docs/migration/biu-non-cll.example.json "$ROOT/runtime.json"
CONFIG="$ROOT/runtime.json"
df -h "$ROOT"
"$PY" -I -B -m omiclass_runtime filesystem --path "$ROOT/filesystem-check"
unset R_HOME R_LIBS R_LIBS_USER R_LIBS_SITE
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$PY" -I -B tools/prepare_biu_benchmark.py \
  --config "$CONFIG" --destination "$ROOT/intermediates/plan" --check-inputs
PLAN="$ROOT/intermediates/plan/benchmark.plan.json"
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN"
"$PY" -I -B -m omiclass_runtime pool-watch --manifest "$PLAN"
```

Review `summary.json`, `preflight.json` and `unsupported.json` beside the plan.
Without `--check-inputs`, preparation is catalogue-only offline planning. The
script never fits, submits, transfers or copies datasets/weights. Existing plan
files are not overwritten. Check shared visibility/locking and actual allocation
capacity reports on BIU; CPU192 scratch capacity is not pre-assumed.

## Launch and monitoring

**The following supervisor command submits paid Slurm allocations.** Run exactly
one supervisor in a persistent control session permitted by BIU. It automatically
advances through tasks, launches ready pools, and replaces drained/idle slots
within the configured budgets. It does not reserve a compute node for itself.

```bash
"$PY" -I -B -m omiclass_runtime pool-watch --manifest "$PLAN" \
  --execute --timeout 1209600 --interval 120 > "$ROOT/logs/supervisor.log" 2>&1
```

Use another login session for read-only monitoring:

```bash
"$PY" -I -B -m omiclass_runtime pool-report --manifest "$PLAN" --scheduler
"$PY" -I -B -m omiclass_runtime status --manifest "$PLAN" --json
"$PY" -I -B -m omiclass_runtime storage --manifest "$PLAN"
squeue --user="$USER"
```

Capacity, measurements, timing and retry evidence are retained under the new
intermediates/logs roots. CPU512/CPU192 use actual granted affinity rather than a
fixed CPU count. Completed GPU stages release their GPU before CPU consumers fit.

## Resume / safe stop

For an ordinary supervisor disconnect, restart the **same** `pool-watch` command
with the same saved plan. Existing active pools are recognized; completed stages
are skipped. Do not replan, change source/configuration, or start two supervisors.
Ctrl-C stops the supervisor but does not cancel already allocated jobs.

For a planned interruption, stop the supervisor and gracefully signal only the
verified benchmark batch controllers with USR1, then wait for all allocations
to exit. The automated scheduler-v8 script performs these checks and signals.
It does not use `pool-cancel`, whose cancellation marker requires a separate
explicit recovery decision. Do not add runtime `--resume`: that option also
resets exhausted unlocked scientific failure counters. Preserve genuine failure
history and use the same saved manifest instead.

Completed stages and committed optimizer/fold/candidate checkpoints remain.
An unfinished estimator or extraction unit may repeat. No scientific search or
allocation-time budget is increased. An exhausted allocation budget requires
explicit operator review. The scheduler-v8 supervisor wrapper also honors a
`STOP` file in its deployment evidence directory; use it before manually stopping
that wrapper's supervisor, so a transient-error retry cannot restart it.

## Historical scheduler-v7 selection and concurrency deployment

Historically, the scheduler-v6 manifest had 22,130 stages. The scheduler-v7
deployment recorded progress/accounting/failure logs, stopped the verified
supervisor, drained only identity-matched allocations and refreshed the framework
without reinstalling dependencies, before publishing scheduler-v7 using:

```bash
"$PY" -I -B -m omiclass_runtime pool-continue \
  --manifest "$ROOT/intermediates/scheduler-v6/continued.plan.json" \
  --source-commit 600e08d \
  --destination "$ROOT/intermediates/scheduler-v7" \
  --exclude-expression-omiclass --execute
```

The continuation command alone never submits training. The automated script
submits paid allocations only after verification and preview, through one
persistent tmux supervisor. It preserves the run tag, roots, all historical
completions (including excluded fits/comparisons), source identities, models,
checkpoints, retirement certificates, retry credits and allocation budgets.
The new scheduling DAG has 22,080 stages; its remaining count is that total minus
**retained** verified completions, not minus the larger historical completion count.
The script verifies both counts and the exact selection before submission. It
also raises its own descriptor limits inside tmux, preserves the old supervisor's
locale/R environment and avoids runtime `--resume`, cleanup and retirement.

All uncommitted in-flight units remain subject to the existing checkpoint
granularity. fSVA fingerprint failures remain guarded; this deployment does not
reset scientific failures or change correction compatibility rules. No CLL or
unrelated allocation is cancelled. If another Omiclass run shares this codebase,
the script stops for review instead of updating its active environment.

Rerunning the same pinned script resumes its deployment journal. A partial
continuation publication is preserved and, if necessary, a fresh child directory
is used. An already running verified successor supervisor is reused. Budgets
are never increased or reset; exhausted budgets remain a blocking condition.

Local release validation: 103 focused tests passed for benchmark scope/counts,
unchanged retained nodes and legacy training identities, distinct comparison
outputs, verified archival/continuation (including a later successor), corruption
rejection, Slurm terminal reconciliation, shared verification races, retirement
compatibility and deployment isolation. Bash and embedded Python syntax were
checked. Two stale test expectations were corrected to reflect the already
released filesystem-admission and incremental dependency-verification behavior;
those production mechanisms were not changed. No BIU connection, submission,
production fitting, asset transfer or retirement was performed. The combined
deployment still requires its actual BIU controlled-pause verification.

## Current scheduler-v8 deployment

For the running `3c5b24d` scheduler-v7 experiment, use the single pinned
[automated scheduler-v8 procedure](deploy-scheduler-v8.sh). It replaces the
historical v7 instructions above, including explicit all-fSVA exclusion and
verified cleanup. See [fSVA scope, cleanup and storage admission](fsva-exclusion.md).
The retained plan has 21,840 stages; all original scientific exports and inference
dependencies remain, while excluded execution recovery can be safely retired.
Actual filesystem savings are printed after execution and cannot be predicted
from the inflated NFS inode ledger.
