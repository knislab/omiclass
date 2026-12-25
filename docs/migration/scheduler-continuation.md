# Verified scheduler continuation

For the current upgrade from `e49b1fa`, use
[shared startup verification and input-context compatibility](shared-startup-verification.md).

This is an operational repair. Scientific nodes, five seeds, CV/search budgets,
feature selection, calibration, stacking, encoder protocols and fitted-library
source bytes are unchanged. No original result, receipt or optimizer file moves.

## What changed and what was measured

The supervisor and each dispatcher compile their immutable graph once. Cached
profiles, reverse dependency edges and incremental completion counters replace
repeated full dependency evaluation. File generations include resolved targets,
device/inode, size, mtime and ctime. New/changed results pass the original full
verifier; unchanged consumed dependencies reuse verified bytes. Transitive
handles and dependency-directory changes invalidate verification. A changed
required payload is never accepted from its completion flag alone.

Heap ordering preserves the original priority, interrupted-work preference,
per-seed fairness, duration and tie-break policy exactly. Admission does not hash
the graph or scientific payloads while holding the shared lock. Safe CPU lease
ownership commits under that lock; affinity changes and ACK publication happen
afterward. Slow new-result verification lets the main thread service leases.
Finished workers are reaped before admission and while filling the allocation.
Only unclaimed ready work can trigger allocation submission; live POSIX claim
locks exclude already-running stages without relying on heartbeat expiry.

Read-only local comparison on the existing 22,130-stage graph, with illustrative
completion flags for 80 preparations and 43 normalizations:

| Operation | Previous | Optimized |
|---|---:|---:|
| Order the same 400 ready CPU candidates | 3.929 s | 0.0252 s |
| Order all 1,582 ready CPU candidates | Not rerun at full quadratic size | 0.0365 s |
| Full execution-identity calculation | 0.193 s/call | 0.00126 s for 1,000 cached calls |
| Compile graph, identity and dependency index | — | 0.347 s |

The compared queue order was identical (156x faster for the measured subset).
These are scheduling measurements, not measured BIU training speedups or CPU
utilization. Reproduce without training or submission:

```bash
"$PY" -I -B tools/benchmark_pool_scheduler.py --manifest "$PLAN"
```

## Filling CPUs safely

CPU pools have no new fixed worker-count cap. Independent ready stages backfill
actual affinity, Slurm/cgroup RAM and free local scratch. Each worker initially
owns one core and negotiates additional cores only at declared quiescent
boundaries. Nested workers retain BLAS/thread limits and inherit their lease;
grants cannot exceed the node's available CPU IDs or the configured per-stage
maximum. Active fits are never resized midway through an operation.

When two ready extraction stages per configured GPU device are already available,
further normalization prefetch receives lower priority than ready classification.
It can still backfill spare resources, and priority aging prevents starvation.
This is an execution-order policy; no scientific dependency or stage is removed.

Successful measurements from the **same workflow, stage and configuration** are
shared across allocations/seeds. Subsequent admission estimates use the largest
observed tree RAM peak plus 50%, and twice the largest observed scratch peak.
Memory retains at least one quarter of its initial estimate (or 1 GiB, capped at
the initial estimate); scratch retains at least one eighth (or 256 MiB, likewise
capped). Prior failed-attempt peaks can raise estimates. An unseen configuration
keeps its original estimates. Larger measured usage always increases charges;
the existing 20% node RAM margin, 8 GiB scratch free-space margin and pressure
interruption guards remain active. Samples can miss spikes; these estimates are
not hard per-process limits or a proof against OOM.

Read-only evidence from the preserved original CLL run: 25 successful
normalizations peaked near 8 KiB local scratch; 430 classifications peaked at
583.52 MiB. These sampled measurements do **not** bound other cohorts or encoder
exchange files. Initial benchmark reservations stay unchanged; matching success
history refines them automatically. For example, a successful normalization
with tiny scratch use reduces its next 4 GiB guess to 512 MiB, rather than
limiting a 48 GiB node scratch pool to twelve such workers forever.

70–85% sustained worker CPU utilization during compute-intensive classification
is the operational target when enough independent work exists. It remains
**untested on BIU**; memory-heavy workloads, serial phases and I/O may limit it.

## Gracefully stop before updating (login node)

Stop the old supervisor with Ctrl-C first. Signal only this benchmark's running
batch controllers and cancel its queued allocations. These commands affect paid
allocations; they do not submit new ones:

```bash
PROJECT=/home/ls/katzm/omiclass_project
ROOT=/private/knisbacher-lab/omiclass-benchmark
PY="$PROJECT/envs/omiclass-native/bin/python"
PLAN="$ROOT/intermediates/scheduler-v3/continued.plan.json"
TAG="$("$PY" -I -B -c 'import sys;from omiclass_runtime.io import read;from omiclass_runtime.pool_queue import execution_identity;print(execution_identity(read(sys.argv[1]))[:12])' "$PLAN")"
for job in $(squeue --noheader --user="$USER" --format='%i|%j|%T' | \
  awk -F'|' -v tag="$TAG" '$2 ~ ("^omiclass-"tag"-") && $3=="PENDING" {print $1}'); do
  scancel "$job"
done
for job in $(squeue --noheader --user="$USER" --format='%i|%j|%T' | \
  awk -F'|' -v tag="$TAG" '$2 ~ ("^omiclass-"tag"-") && $3=="RUNNING" {print $1}'); do
  scancel --signal=USR1 --batch "$job"
done
squeue --user="$USER" --format='%.18i %.40j %.12T %.10M %R'
```

Wait for graceful exit, which may take several minutes with the old scheduler.
Committed search/fold/candidate units remain; an uncommitted in-flight fit may
repeat. Do not refresh shared code/environment while **any** allocation using
them remains active, including CLL if it is still running. Continuation refuses
live supervisor/worker locks. Stale running/draining reports after a hard kill
can be reconciled only when matching submitted job IDs, names and ownership have
terminal Slurm allocation/step accounting, and this benchmark is absent from
`squeue` both before and after verification. Unavailable or ambiguous accounting
fails closed. Terminal evidence is saved in the new certificate; old reports and
allocation-budget records are never rewritten. Claims are probed one descriptor
at a time while supervisor, lifecycle and admission locks stay exclusive, so
thousands of historical claim files do not require increasing `ulimit -Sn`.

## Update and verify continuation (login node, no allocation)

```bash
set -euo pipefail
cd "$PROJECT/omiclass"
git pull --ff-only origin public-release
PREFIX="$("$PY" -I -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["prefix"])' "$PROJECT/envs/.omiclass-native-install/installation.json")"
"$PY" -I -B tools/install_native.py --prefix "$PREFIX" --resume --refresh-framework
PY="$PREFIX/bin/python"
"$PY" -I -B -m omiclass_runtime pool-continue \
  --manifest "$PLAN" --source-commit b140b0f \
  --destination "$ROOT/intermediates/scheduler-v4" --execute
PLAN="$ROOT/intermediates/scheduler-v4/continued.plan.json"
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN"
```

`pool-continue --execute` verifies first, then writes only a new certificate and
plan. Without `--execute` it is read-only, but running both modes hashes twice in
separate processes. Check the reported **22,130 total stages**, verified
completion count and remaining count. The count reflects actual shutdown state,
not the earlier 37-minute snapshot. Corrupted completions, missing prerequisites,
unreviewed source changes, different dependency locks or checkpoint-library
identity stop publication. No datasets, model assets, environments or scientific
outputs are copied. Original state hashes and producer source identities remain
bound; original allocation budgets and attempt history are retained.

Use a fresh destination child for another preparation attempt; never overwrite a
certificate. These commands continue the active scheduler-v3 producer at b140b0f.
After continuation, ordinary pauses/resumes use its saved continued plan, without
re-preparing or updating code. A later reviewed operational repair can continue
from that saved plan using the commit that produced it. Parent certificates and
the exact source identity of each completed stage remain bound; mixed historical
and newly completed results are not relabeled or recomputed.

## Shared-storage and co-resident GPU reliability

Read-only JSON, checksum, generation, directory-enumeration and storage-inventory
operations retry `ESTALE` with fresh path lookups (four attempts; 0.1/0.25/0.5 s
backoffs). Checksum retries discard a partial digest. Other errors, invalid JSON,
failed integrity checks, lock acquisition and ambiguous write/publication errors
are not silently retried. Exhausted stale reads cannot become a false missing
completion; the CLI retains their traceback. A persistent filesystem fault still
requires BIU storage support; retries do not repair a mount or export.

Numeric CUDA device IDs are local to a Slurm allocation. Two co-resident jobs may
both legitimately use device `0`. Their journals now retain an allocation GPU
namespace. Explicit GPU/MIG UUIDs, ordinary local execution and ownership within
the same allocation still conflict correctly. Linux CPU affinity IDs remain
host-global. No CUDA device, encoder setting or scientific seed is changed.

Hard reservation failures are identified before an idle timeout. A pool blocked
by unchanged live CPU/GPU ownership is not repeatedly reprovisioned; a changed
ownership/ready frontier permits retry. Co-resident scratch admission subtracts
other workers' unused reservations before promising shared node-local capacity.

The same installed supervisor and saved plan may be restarted while workers are
active: scheduler tags and live locks prevent duplicate ownership. This does not
remove bugs in that installed revision. In particular, an older supervisor can
still trigger paid GPU churn. Existing dispatchers keep working without it.
Never update shared source/environment while those workers remain active.

DE sample-loss checks, exact-fSVA fingerprints and external measured-feature
checks remain unchanged. Exact-fSVA identity hashes raw R session information as
well as code and package versions, so a mismatch needs a producer/current-session
comparison before inferring an actual statistical implementation difference.

## Resume and monitor (paid submission explicitly marked)

```bash
# PAID: exactly one supervisor; replace drained/idle slots within existing budgets.
"$PY" -I -B -m omiclass_runtime pool-watch \
  --manifest "$PLAN" --execute --timeout 1209600 --interval 30
```

Do not add `--resume` for this operational repair: exhausted scientific failures
retain their retry budgets and remain separate for investigation. Direct Slurm
USR1 shutdown does not create a runtime cancellation marker.

Ready GPU stages can now cause both L4 slots to be submitted independently of
unrelated CPU work. Slurm availability and account/QoS limits still apply.

Read-only monitoring from another login session:

```bash
"$PY" -I -B -m omiclass_runtime pool-report --manifest "$PLAN" --live
"$PY" -I -B -m omiclass_runtime pool-report --manifest "$PLAN" --live --json
squeue --user="$USER" --format='%.18i %.40j %.12T %.10M %.6C %R'
```

Per-server telemetry distinguishes allocated CPUs, currently leased/reserved
CPU IDs, requested stage maxima (not reservations), and measured worker-tree
busy-core equivalents over the reported time window. Busy cores include pipeline
overhead; this is not an estimator-fit-only counter or host-wide load. Check
`updated_at` for stale reports. `--live` skips attempt-history and scientific
payload scans. GPU/controller and filesystem delays still require pilot evidence
before claiming the utilization target has been reached.
