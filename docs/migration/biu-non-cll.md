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
and 22,130 stages. Deployment input/compatibility preflight can further exclude
unsupported configurations; its evidence is saved, never silently substituted.

| Stage | Catalogue-eligible count |
|---|---:|
| Preparation | 80 |
| Normalization / extraction | 505 / 505 |
| Classification | 11,220 |
| Comparison | 2,320 |
| Prediction normalization / extraction | 2,400 / 2,400 |
| Prediction | 2,700 |
| CPU / GPU stages | 19,225 / 2,905 |

Training workflows: ALS (internal, HiSeq), AML (internal, TCGA), B-ALL
(internal, GSE181157), BRCA (internal, APOLLO), COVID (internal, GSE156063),
HEART (internal, GSE116250), IBD (internal, IBDMDB), UCEC (internal, CPTAC).
Prediction-only workflows: BRCA/SCAN-B and IBD/GSE235236.

The original [benchmark policy](../benchmark-policy.md) excludes only
`expression__none__omiclass`; raw LR/SVM/MLP, DE, foundation protocols, all four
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
stage and configuration. Catalogue-only exclusions total 11,170 stages:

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

For an explicit stop, inspect `pool-cancel --manifest "$PLAN"`; adding `--execute`
cancels only this benchmark's matching allocations and records cancellation.
Completed stages and committed checkpoints remain. Interrupted optimizer/fold/
candidate units recover on restart; an unfinished estimator or extraction unit
may repeat. No scientific search budget is increased.

After **all benchmark allocations have ended**, this explicit paid resume clears
cancellation/exhausted unlocked retry counters and keeps completed work:

```bash
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN" --submit --resume --ready-only
"$PY" -I -B -m omiclass_runtime pool-watch --manifest "$PLAN" \
  --execute --timeout 1209600 --interval 120 > "$ROOT/logs/supervisor-resume.log" 2>&1
```

Attempt history and checkpoints stay in place. Allocation-time budgets are not
reset by `--resume`; an exhausted budget requires explicit operator review.
