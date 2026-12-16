# Native allocation pools

Allocation pools run the existing DAG stage workers inside independently
configurable CPU and GPU allocations. They are optional: existing local, array
and container modes remain available. Pools currently require `runtime: "local"`
and introduce no additional Python dependencies. Workflow names, seeds, node
sizes and site details occur only in input manifests and deployment examples.

## Configuration schema

`resources` merges profiles in this order: `default`, `workflows[task]`,
`stages[stage]`, `backends[backend]` for extraction, `classifiers[family]` for
classify/predict/core, `configurations[configuration-key]`, then
`configurations[full-node-id]`. Legacy flat stage/backend entries still work;
the named stage/backend mapping overrides its flat equivalent.

| Resource fields | Meaning |
|---|---|
| `cpus`, `memory` | Per-worker reservations; unsuffixed memory is MiB, K/M/G/T suffixes are binary |
| `scratch_gib` | Per-worker scratch reservation; falls back to `scratch_minimum_gib` |
| `persistent_gib` | Conservative additional persistent-space reservation while this worker runs |
| `memory_margin` | Extra fractional reservation above `memory` |
| `gpus`, `gpu_type`, `pool` | GPU count, optional matching pool GPU type, optional exact pool routing |
| `priority`, `estimated_seconds` | Higher priority first, then longer estimated/measured duration; smaller fitting tasks backfill |
| `max_concurrent` | Host-level cap scoped to the last layer setting it: global/workflow/stage/backend/classifier/configuration |
| `partition`, `account`, `qos`, `constraint`, `time`, `warning_seconds` | Existing array resources; pool allocation requests are separate |

Resource settings never change scientific node identities or estimator settings.
Replan from unchanged source, roots, run tag and scientific selectors to change
resources; verified completed stages and checkpoints remain reusable.
Reuse also checks dependency versions, native lock specifications and R package
descriptions. Run the dispatcher with the configured native worker interpreter;
changing execution environments requires revalidation.

`pool` accepts these fields:

- `pools`: arbitrary named pools with `kind` (`cpu`/`gpu`), `allocations`,
  `allocation`, and optional `limits`.
- `allocation`: Slurm `partition`, `account`, `qos`, `constraint`, `cpus`,
  `memory`, `gpus`, `gpu_type`, `time`, `exclusive`, `nice`, `requeue`. Each
  allocation has one node and one controller task. Omitting CPUs with
  `exclusive: true` requests a whole node; `memory: "0"` requests all Slurm RAM.
- `limits`: `cpus`, `memory`, `scratch_gib`, `max_concurrent`,
  `minimum_scratch_free_gib`, `ram_safety_fraction` (default 0.2).
- `storage`: `budget_gib` across the six durable managed roots together and
  `minimum_free_gib` on each durable filesystem. These exclude external inputs,
  weights and environments, which still consume filesystem/quota capacity.
- `poll_seconds`, `sample_seconds`, `storage_sample_seconds`, `drain_seconds`,
  `terminate_seconds`, `max_attempts`, `retry_delay_seconds`,
  `idle_timeout_seconds` (0 waits for outstanding prerequisites).

Capacity detection uses CPU affinity, Slurm CPU/memory variables and ancestor
cgroup memory limits, then applies configured caps and RAM safety margins.
Workers receive disjoint CPU sets, capped native threads and the actual assigned
GPU masks. CPU workers mask GPUs. RAM/scratch reservations are strict admission
limits; sampled overruns trigger interruption. They are not separate kernel
worker cgroups. Slurm's allocation cgroup remains the kernel resource limit.

Persistent admission is serialized across allocations and reserves outstanding
workers' estimated output growth. Storage/free-space sampling stops admission
and interrupts producers when limits are reached. These are safeguards, not a
filesystem quota: fast writes between samples can exceed estimates. Maintain
headroom and validate user quotas. The dispatcher never evicts models or their
dependencies to fit a budget.

## Coordination, products and recovery

Pools have no Slurm dependency on each other. Controllers observe durable DAG
prerequisites, allowing CPU work while GPUs queue. Each worker inherits a
per-node claim lock; losing the controller does not make a live worker's claim
expire. Existing stage locks, immutable product publication and verified
receipts remain the final execution boundaries. Multiple servers can consume
one manifest; shared storage must support cross-node POSIX flock/atomic rename.

GPU allocations exit once their matching GPU stages are complete, even while
CPU consumers remain. Third-cohort extraction still waits for source fits;
idle GPUs can wait for these CPU dependencies. An optional idle timeout releases
them early; later explicit submission resumes outstanding work.

Prepared input projections are content addressed by source bytes, ordered
sample columns and implementation, and shared as immutable managed CSVs.
Each seed keeps its split/context. Normalization uses a v2 identity omitting
only unused extraction RNG fields. Inputs, ordering, correction, assets and
legacy options remain bound. Embedding identities keep their seed/view RNG;
supervised transformations and fitted references remain training-specific.
Existing v1 normalization products are untouched. Use a new run tag for this
implementation revision.

Draining stops new work before deadlines. Warnings/cancellation request an
existing checkpoint boundary, then escalate to TERM/KILL after the grace.
Explicit Slurm cancellation also obeys the site's KillWait and may shorten this
grace; committed checkpoints remain reusable.
Owned process sessions are stopped before scratch/reservations are released.
SIGKILL/node failure can leave unpublished scratch; confirm that the allocation
and descendants have ended before removing leftovers.

Existing completed searches, folds, OOF blocks, final fits and predictions are
reusable. Incomplete Bayesian searches, extraction groups and neural fits may
repeat. No new optimizer/epoch continuation or changed scientific budget is
introduced. Total work can span allocations, but a unit longer than the wall
limit can still prevent progress. `--requeue` permits site-driven requeue; it
does not automatically resubmit a timed-out job. Explicit resume resets
exhausted unlocked failures and verifies completed work before reuse.

## Measurements

`pool-report` provides human summaries; `--json` includes every retained
configuration/seed attempt and allocation capacities. Metrics include wall/CPU
time and utilization, sampled worker-tree RSS/PSS, scratch/persistent peaks,
GPU utilization/VRAM when available, product reuse, attempts and completion.
CPU accounting includes reaped children. GPU utilization is device-scoped;
VRAM is filtered to owned process IDs. Missing GPU metrics are null. Short
peaks can fall between samples. Per-stage shared-product paths can overlap;
run-level persistent bytes deduplicate hardlink inodes across durable roots.
Recommendations use observed peaks plus 25% and never edit profiles automatically.
Reported concurrency candidates cover observed CPU/RAM/scratch/GPU capacity;
configured concurrency caps and global persistent-space admission still apply.
Cache-hit counts cover observed product reuse and retained checkpoint log events.

## BIU CLL deployment

[biu-cll-pool.example.json](biu-cll-pool.example.json) selects resources only.
The planner selection below retains CLL internal's five seeds and **705 nodes**:
5 prepare, 25 normalize, 25 extract, 540 classify, 110 compare. These comprise
680 CPU and 25 GPU nodes, all statically eligible.

The example requests one exclusive `cpu192G-48h` node and one `L4-12h`
allocation, account `ug_knisbacher`, QoS `normal`, local `/tmp`, a 78 GiB CPU
scratch cap and 20% RAM headroom. Native stacks start with a cap of four and
all CPU workers with a cap of six. Eight stacks is a later target requiring
measured per-stack CPU/RAM/scratch/storage capacity; raising concurrency alone
does not make eight fit. Worker resource values are initial estimates.
Preparation/normalization has higher queue priority to feed GPUs promptly.
Moving toward eight stacks requires reviewing both the native classifier's
`max_concurrent` and the CPU pool's `limits.max_concurrent`, plus reservations.

The 125–150 GiB persistent peak is projected, not measured. With approximately
165 GiB remaining, the example permits 145 GiB managed retention and requires
20 GiB free-space headroom. The upper 150 GiB projection does not fit: execution
can stop and require more storage. Check actual byte units and quota. Keep all
durable checkpoints/products when execution spans more than 48 hours.

After this revision is reviewed and made available in the BIU checkout:

```bash
PROJECT="$(readlink -f /home/ls/katzm/omiclass_project)"
REPO="$PROJECT/omiclass"
PY="$PROJECT/envs/omiclass-native/bin/python"
CONFIG="$PROJECT/biu-cll-pool-v1.json"
PLAN="$PROJECT/run-storage/cll-pool-v1/intermediates/cll_pool_v1/graph.json"
cd "$REPO"
bash install.sh --prefix "$PROJECT/envs/omiclass-native" \
  --models "$PROJECT/data/models" --from-lock --resume --refresh-framework
cp --no-clobber docs/migration/biu-cll-pool.example.json "$CONFIG"

# Read-only transferred assets and environment checks.
"$PY" -I -B tools/verify_encoder_assets.py --models "$PROJECT/data/models"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$PY" -I -B -m omiclass_runtime \
  --config "$CONFIG" preflight --task cll/internal --hash --environment \
  --backend cpu --backend bulkformer --backend cellfm --backend bulkrnabert

# Offline preview. No allocation request or training.
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" plan --task cll/internal
# Save the immutable plan, initializing the configured NEW run roots.
"$PY" -I -B -m omiclass_runtime --config "$CONFIG" plan --task cll/internal \
  --output "$PLAN"
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN"

# Explicit submission: two allocations rather than 705 separately queued jobs.
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN" --submit

squeue -u "$USER"
"$PY" -I -B -m omiclass_runtime status --manifest "$PLAN" --scheduler
"$PY" -I -B -m omiclass_runtime pool-report --manifest "$PLAN" --scheduler
"$PY" -I -B -m omiclass_runtime pool-report --manifest "$PLAN" --json

# Cancellation preview, then explicit cancellation.
"$PY" -I -B -m omiclass_runtime pool-cancel --manifest "$PLAN"
"$PY" -I -B -m omiclass_runtime pool-cancel --manifest "$PLAN" --execute

# After termination, resume from the same manifest and durable checkpoints.
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN" --submit --resume
```

Inside an existing allocation, `pool-run --manifest PLAN --pool NAME` previews;
add `--execute` to dispatch. `--deadline UNIX_SECONDS` imposes an earlier deadline.
This command itself never requests an allocation.

Live BIU checks remain: full-node task affinity/memory, cross-node locks and
publication, `/tmp` capacity/cleanup, GPU masks/drivers/GRES, requeue/account/QoS
policy, accounting, measured stack peaks, throughput and retained storage.
See [allocation-pool-validation.md](allocation-pool-validation.md).
