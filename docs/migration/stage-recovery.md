# Verified stage adoption and recovery preview

Stage adoption resumes an existing experiment into **new managed output roots**.
It never rewrites original receipts, producer identities, states or models.
The original graph and all retained dependencies must remain available read-only.
Historical source can be verified either from a frozen checkout (the default) or
directly from Git objects in the updated active checkout using `--source-commit`.
Rollback means stopping the new run and returning to its
original graph/configuration; no reverse migration of old files is necessary.
Inspect the historical run through recovery verification. Running its old graph
with a refreshed installed package does not select the historical implementation.
Do not run the original and recovered experiment concurrently.

## Verification and reuse

`recovery-prepare` defaults to a full read-only audit. `--execute` publishes only
new provenance, model/cache indexes and a recovered execution plan. It does not
fit a model, request a GPU, submit a Slurm job or copy the experiment.

Verification binds original/target graphs, unchanged scientific catalogues and
dependency locks, effective classifier/search/feature configurations, sample
order, splits, original producer Python/package/R identities, receipt hashes,
model replay certificates, prediction/metric files and transitive dependencies.
Input and asset relocation requires actual content equality, including the file
configured for the new run. Changes to execution settings such as CPU counts,
managed output locations or explicitly checked interpreter locations do not
change the scientific protocol. The reviewed source-file allowlist is an
operator attestation about implementation changes; it is **not** an automatic
proof of scientific equivalence. Review the diff and numerical validation first.

Supported stage adapters cover ordinary managed API runs and article preparation,
normalization, extraction, classification and comparison. Unsupported completed
stages fail explicitly; standalone prediction-stage adoption and chained recovery
certificates require a separate adapter/provenance review. Return to the original
producer graph when preparing recovery. Existing prediction files and all model
dependencies remain preserved regardless of whether a stage adapter is available.

Completed stages return a verified historical record before the execution body
is entered. No duplicate current-source receipt is fabricated. CPU/GPU pool,
array and local execution previews exclude those stages. New comparisons can
read a mixture of original and newly completed classifier receipts, preserving
training-CV selection and never selecting on held-out scores. An interrupted
stage receives scheduling priority; failed historical stages start a fresh
attempt budget in the new lineage. Their original state path, digest, status
and attempt count remain in the recovery history. Completed lower-level units
use the existing exact-key recovery bridge: matching training data, labels,
configuration, old implementation/library identity and payload checksums are
required at use time. Inventory size is not a guaranteed cache-hit count.
Incomplete historical searches cannot acquire optimizer state retroactively.

## Offline preparation

Use an installed framework refreshed from the exact reviewed checkout. All
paths below are operator-supplied absolute paths. The source project contains
the original repository and retained run; source manifests can be selected
from its pool submission directories. Require one unambiguous original graph.
The target configuration must retain the original scientific selection and
read-only inputs/assets, with a distinct run tag and writable roots outside
the original project (and outside the entire archive when a preservation
snapshot is present). If updating the original checkout in place, set
`source_root` to that active checkout and pass `--source-commit` to both
verification commands below. Without that option, the original source checkout
must remain frozen. Save plans
inside a configured writable root, not the project directory.

Git mode reads historical blobs in memory; it creates no checkout, worktree or
extracted source directory and never fetches objects automatically. It verifies
Git blob identities and every source SHA-256 recorded in the original graph,
then applies the same source-change allowlist, scientific catalogue, dependency
lock, installed-library, input and artifact checks as directory mode. The full
commit/tree identities and recorded checksums are pinned in the new recovery
certificate and checked again by workers and submission guards. Missing or
corrupt objects fail closed. Git must be available on login and worker nodes,
and the historical objects must remain accessible in the active repository.
The original receipts and producer identities are not rewritten.

```bash
PY=/absolute/path/to/validated/environment/bin/python
CONFIG=/absolute/path/to/new-runtime.json
SOURCE_PROJECT=/absolute/path/to/original/project
SOURCE_GRAPH=/absolute/path/to/original/graph.json
NEW_INTERMEDIATES=/absolute/path/to/new-run/intermediates
PLAN="$NEW_INTERMEDIATES/recovery-target.plan.json"
RECOVERY="$NEW_INTERMEDIATES/verified-recovery"
# For an updated single checkout; use HISTORICAL_SOURCE=() in frozen-checkout mode.
HISTORICAL_SOURCE=(--source-commit 59e56120f701a892997ca2ab7800ac65d35eea04)
unset R_HOME R_LIBS R_LIBS_USER R_LIBS_SITE

# Check dependencies for the unfinished work as well as retained results.
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$PY" -I -B -m omiclass_runtime \
  --config "$CONFIG" preflight --task cll/internal --hash --environment \
  --backend cpu --backend bulkformer --backend cellfm --backend bulkrnabert

"$PY" -I -B -m omiclass_runtime --config "$CONFIG" plan \
  --task cll/internal --output "$PLAN"

# Read-only full verification; no accepted recovery set is published.
"$PY" -I -B -m omiclass_runtime recovery-prepare \
  --manifest "$PLAN" --source-manifest "$SOURCE_GRAPH" \
  --source-project "$SOURCE_PROJECT" --destination "$RECOVERY" \
  "${HISTORICAL_SOURCE[@]}" \
  --approved-changes docs/migration/stage-recovery-source-compatibility.json \
  --expect-stages 705 --expect-completed 560

# After inspecting a valid report: write NEW indexes and certificate only.
"$PY" -I -B -m omiclass_runtime recovery-prepare \
  --manifest "$PLAN" --source-manifest "$SOURCE_GRAPH" \
  --source-project "$SOURCE_PROJECT" --destination "$RECOVERY" \
  "${HISTORICAL_SOURCE[@]}" \
  --approved-changes docs/migration/stage-recovery-source-compatibility.json \
  --expect-stages 705 --expect-completed 560 --execute

RECOVERED="$RECOVERY/recovered.plan.json"
"$PY" -I -B -m omiclass_runtime recovery-preview --manifest "$RECOVERED"
"$PY" -I -B -m omiclass_runtime recovery-preview --manifest "$RECOVERED" --models
"$PY" -I -B -m omiclass_runtime status --manifest "$RECOVERED" --json
# Submission PREVIEW only: neither command allocates resources.
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$RECOVERED"
"$PY" -I -B -m omiclass_runtime pool-watch --manifest "$RECOVERED"
```

The task and expected counts above are the CLL recovery example; other datasets,
seeds and ordinary API plans use the same capability and their own expectations.
No CLL sample IDs or stage IDs are hardcoded in adoption. To relocate files,
pass `--bindings bindings.json` to **both** prepare commands. Its schema is:

```json
{
  "/original/absolute/file": {
    "path": "/verified/new/absolute/file",
    "sha256": "64-character-lowercase-SHA-256"
  }
}
```

Directory names alone never establish input/asset equivalence. Original artifact
paths are resolved through explicit read-only project/run mappings and checked
against their own digests. Source data, weights and environments are not copied.
When unfinished work first needs prepared inputs, only new symlinks to the
verified original files are created in its new managed input view. This needs
shared storage visible from every CPU/GPU node. Do not clean up the original
run or its dependencies after adoption.

Prepared aliases retain the logical source filenames (`expression.csv`,
`bert_tpm.csv`, metadata and split files), even when their verified targets are
canonical artifacts named `matrix.csv`. Missing aliases in an older partial
new-run view are added under its lock; existing aliases are never replaced.
Normalization, extraction and comparison consumers continue reading historical
products and receipts directly. Only new aliases, dependency pointers and new
scientific outputs are written; historical payloads remain read-only.

The dependency-resolution fix does not change recovery metadata formats or
artifact eligibility. Existing results, inputs, embeddings and lower-level
checkpoints remain reusable. A saved plan/certificate pins implementation bytes,
however: after refreshing the fixed framework, generate a new target plan and
run `recovery-prepare` into a new destination against the same original graph.
Do not edit or bypass fingerprints in an older certificate. Recheck the 560/145
frontier before resubmission; regeneration performs verification, not retraining.

## Continuing after an alias-recovery repair

The ambiguous-binding failure also explains the foundation native-candidate
wrapper when its `candidate_failed` traceback ends in that same exception.
Raw-expression jobs use the original task metadata rather than the prepared
foundation metadata; progressing native searches have already passed their
initial candidate recovery. This error alone is not a reason to cancel them.
Do not update their checkout or installed framework while they are running.

Path recovery now preserves an explicit historical spelling, or uses a unique
inverse project/run relocation as its naming witness. Matching file bytes alone
never select one of several historical aliases. If the original spelling cannot
be proven, the individual cache lookup misses and computes normally; checksum
or source failures still raise errors. Budgets, CV, seeds and proposal sequences
are unchanged.

After **all old workers/allocations and supervisors have ended**, refresh the
framework and use `recovery-continue` against the actual recovered run, rather
than preparing again from only the original 560 completions. Continuation:

- Permits only the reviewed changes to `recovery.py`, `stage_adoption.py` and
  `cli.py`, plus the reviewed benchmark planning/reporting and resource-routing policy files;
  it verifies the producer Git commit, scientific source/catalogues,
  dependency locks, libraries and unchanged nodes, paths and runtime settings.
- Rechecks inherited completions plus every newly completed stage, including
  actual rebound classifier requests, receipts, predictions, exports and frozen
  extraction products. Original records and producer identities remain intact.
- Reuses the same writable roots, checkpoint units and unchanged cache
  certificate/index. Existing per-key recovery witnesses remain valid. No model,
  embedding, dataset or checkpoint payload is copied.
- Saves a new plan/index/certificate. Failed/interrupted state snapshots preserve
  their history without pinning mutable retry-state files as immutable inputs.
- Refuses live lifecycle/claim locks and running/draining allocation reports.
  It never cancels, trains or submits jobs.

The [raw-expression benchmark exclusion](../benchmark-policy.md) retains the complete historical CLL
training plan unchanged, including all five supplementary Omiclass runs. Existing
705-stage plans can continue through `recovery-continue`; do not rebuild an
active recovery graph just to apply a reporting policy. New benchmark plans
give the primary three-family comparison its own output key and exclude the
supplementary candidate from its dependencies. Old comparison results and all
training checkpoints remain intact.

```bash
# Only after the old allocations have ended and the fixed framework is installed.
# OLD_PLAN is the EXISTING recovered plan used by the current run.
NEXT="$HOME/omiclass_cll_phase4/run-storage/intermediates/alias-repair"
"$PY" -I -B -m omiclass_runtime recovery-continue \
  --manifest "$OLD_PLAN" --source-commit 86ef0bb --destination "$NEXT"
# Inspect valid=true and preserved completion counts, then publish new metadata.
"$PY" -I -B -m omiclass_runtime recovery-continue \
  --manifest "$OLD_PLAN" --source-commit 86ef0bb --destination "$NEXT" --execute
RECOVERED="$NEXT/recovered.plan.json"
"$PY" -I -B -m omiclass_runtime recovery-preview --manifest "$RECOVERED" --verify
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$RECOVERED"
```

For the reported CLL state, require all 560 inherited completions, at least
35 new completions (595 total, plus any subsequent successes) and zero remaining
GPU stages. The five successful BulkRNABert extractions must not be scheduled
again. Only after verifying that frontier, `pool-submit --submit --resume`
explicitly requests paid allocations and resets exhausted unlocked retry
counters. Completed stages remain excluded; original attempt files and the new
continuation history preserve the previous failures. Never resume the old
supervisor or old plan concurrently with this continuation.

`recovery-preview --verify` forces a fresh hash of every certified dependency.
Ordinary previews check file generations and rehash changed versions. Every
submission entry point performs fresh checks before contacting the scheduler;
workers recheck source/input contracts and adopted dependency closures. Missing,
corrupt, incompatible or altered certificates fail closed. Redirected input/asset
symlinks and symlink cycles are also rejected, even if the previously resolved
file still exists unchanged. This detects ordinary
filesystem mutation; it does not replace a storage system's bit-rot protection.
After code, interpreter, scientific configuration or path changes, regenerate
and review recovery provenance. Never edit a certificate to bypass a failure.

## CLL local validation and deployment boundary

The retained original experiment contains 705 stages. Local verified adoption
qualifies 560 completions: 5 preparation, 25 normalization, 20 extraction,
430 classification and 80 comparison stages. The model inventory preserves
670 exported model paths and the checked original predictions/metrics. Remaining
work is 145 stages: 5 GPU extractions, 110 CPU classifications and 30 CPU
comparisons. Four interrupted native pipelines receive priority; five failed
BulkRNABert extractions retain their history and obtain a fresh retry budget.
The lower-level inventory contains 131,229 completed units and 11 native
candidates. Real payload verification and exact-key eligibility are distinct.

The single-checkout Git-object path was also validated against this preserved
archive: all 182 recorded historical source checksums matched `59e5612`, all
560 completions qualified, and the actual dispatcher preview retained exactly
145 unfinished stages (140 CPU, 5 GPU). The audit blocked filesystem access to
archived source files. Its cache bridge retained the 131,229-unit/11-candidate
inventory. Seven targeted Git-mode tests and 24 existing adoption/cache-recovery
tests passed, including corrupt/missing objects, changed inputs/configurations,
artifact corruption and submission rejection. No training was executed.

All 625 samples, original 500/125 sample-level partitions and seeds 11, 61, 73,
80 and 89 remain unchanged. The known donor-independence limitation remains;
MLP architecture, preprocessing and observed training instability remain.

This local certificate cannot be copied to BIU: it pins local paths and runtime.
Use the single updated checkout for optimized code and refresh only the framework
in BIU's locked environment. Regenerate the certificate **on BIU** against its
original graph and files using `--source-commit 59e5612`. The following offline
configuration step uses that checkout and the existing transferred inputs/assets,
without copying them. The separate recovery project holds only new output and
provenance roots; it does not contain another repository:

```bash
ORIGINAL=/home/ls/katzm/omiclass_project
RECOVERY_PROJECT="$HOME/omiclass_cll_phase4"
REPO="$ORIGINAL/omiclass"
SOURCE_GRAPH="$ORIGINAL/run-storage/cll-pool-v1/intermediates/cll_pool_v1/pool/submissions/submission-c298417f9ac04c708c508e1dc223b751/graph.json"
test -f "$SOURCE_GRAPH"
git -C "$REPO" cat-file -e 59e56120f701a892997ca2ab7800ac65d35eea04^{commit}
# Preserve the installer's lexical prefix: /home/ls may resolve to /home/dsi.
PREFIX="$("$ORIGINAL/envs/omiclass-native/bin/python" -I -B -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);d=json.loads((p/"envs/.omiclass-native-install/installation.json").read_text());assert Path(d["prefix"]).resolve()==(p/"envs/omiclass-native").resolve();print(d["prefix"])' "$ORIGINAL")"
PY="$PREFIX/bin/python"
cd "$REPO"
: "${SCRATCH_ROOT:?Set an absolute BIU-confirmed compute-node scratch path first}"
bash install.sh --prefix "$PREFIX" \
  --models "$ORIGINAL/data/models" --from-lock --resume --refresh-framework
"$PY" -I -B - "$REPO" "$ORIGINAL" "$RECOVERY_PROJECT" "$SCRATCH_ROOT" "$SOURCE_GRAPH" <<'PYTHON'
import json, pathlib, sys
repo, original, new, scratch, source = map(pathlib.Path, sys.argv[1:])
if not scratch.is_absolute():
    raise ValueError("Scratch must be an absolute confirmed compute-node path")
config = json.loads((repo/'docs/migration/biu-cll-recovery-cpu512.example.json').read_text())
config['source_root'] = str(repo)
historical = json.loads(source.read_text())['config']
for key in ('commands', 'rscript', 'r_library', 'producer_ids'):
    config[key] = historical[key]
config['bert_python'] = historical['commands']['python']
if pathlib.Path(config['bert_python']).resolve() != (original/'envs/omiclass-native/bin/python').resolve():
    raise ValueError('Historical interpreter is not the verified unified prefix')
for key in config['roots']:
    config['roots'][key] = str(scratch if key == 'scratch' else
        pathlib.Path(historical['roots'][key]) if key in {'inputs','metadata','annotations','models'} else
        new/'run-storage'/key)
new.mkdir(parents=True, exist_ok=True)
with (new/'runtime.json').open('x') as stream:
    json.dump(config, stream, indent=2)
PYTHON
```

Set `CONFIG="$RECOVERY_PROJECT/runtime.json"`,
`NEW_INTERMEDIATES="$RECOVERY_PROJECT/run-storage/intermediates"`, and use
`SOURCE_PROJECT="$ORIGINAL"` in the generic preparation sequence above.
Select its original submission `graph.json` explicitly and retain the
`HISTORICAL_SOURCE` option in both prepare commands. Git object verification
and new provenance use little additional storage; future result/checkpoint
growth still requires quota headroom.
Verify shared visibility/locking, quota and node-local scratch before allocating
resources. Perform a bounded BulkRNABert test through the real Slurm worker
chain before a production launch. Those BIU checks are not local validation.
No launch command is required to prepare or inspect recovery.


## Updated CPU512 capacity and storage plan

The [recovery CPU512 example](biu-cll-recovery-cpu512.example.json) is the
starting profile for the reported 64-, 112-CPU and larger servers. It requests one
exclusive CPU512 node with all Slurm RAM, plus one independent single-GPU
allocation. Neither the allocation nor pool limits impose a fixed CPU count;
the dispatcher takes the intersection of actual CPU affinity and the Slurm grant.
Do not multiply this by seven because seven servers are idle. The reported
784 CPUs describe partition availability, not CPUs granted to this experiment.

| Control | Recovery setting / behavior |
|---|---|
| Allocation count | One CPU node, one separate GPU allocation |
| CPU discovery | Actual affinity, capped by Slurm; 64, 112 or more as granted |
| Worker phase ceiling | Native: 16; unchanged small head ceilings: 3 |
| Native concurrency | Up to 10, further limited by measured RAM/scratch and ready work |
| Other family ceilings | LR: 8; SVM: 4; MLP and MLP-SMOTE: 2 each |
| Aggregate worker count | No fixed 12-worker pool ceiling; CPU/RAM/scratch admission still applies |
| RAM | Minimum of host/Slurm/ancestor-cgroup bounds, minus 20% safety |
| Native RAM estimate | 40 GiB per worker, increased from observed peaks when necessary |
| CPU scratch | At most 48 GiB of actually available space; 4 GiB minimum-free guard |
| GPU scratch | At most 12 GiB of actually available space; 4 GiB minimum-free guard |
| New persistent results/indexes | 90 GiB planning ceiling; keep 32 GiB filesystem headroom |

CPU grants are disjoint and change only at safe phase boundaries. Workers start
with one CPU, return to one after parallel work, and borrow up to their configured
ceiling when CPUs are free. A 16-CPU native ceiling is not a 16-CPU reservation
for the entire pipeline. Eight simultaneous 16-CPU phase requests can collectively
use either 64 or 112 granted CPUs without overlap; the same configuration adapts
to both. Actual native outer-CV and inner-search phases request no more than
their existing fold widths (typically 5 and 3), so those phases cannot necessarily
fill a 112-CPU node. Final estimator fits may use a larger grant. No extra folds,
trials, seeds or nesting are added to manufacture utilization. More CPUs do not
imply a 112/64 speedup, and the higher per-fit ceiling needs a bounded BIU check.

At an effective 512 GiB RAM bound, the 20% safety margin leaves about 409.6 GiB;
ten 40 GiB native estimates fit by memory alone. Smaller actual RAM/cgroup
limits, learned larger footprints, scratch pressure or fewer ready stages reduce
admission automatically. Do not lower memory estimates merely to occupy CPUs.
Sampled memory protection does not guarantee against a sudden kernel OOM.

The latest operator observations are **200 GiB total, 73 GiB used, 128 GiB
available**; the installed prefix is **22 GiB**, its installation workspace
**12 GiB**, and the old experiment reports **72 GiB by du**. These are observations,
not mutually additive measurements: 22 + 12 + 72 = 106 GiB exceeds the reported
73 GiB used. Rounding explains the 200 versus 73 + 128 difference but not that
33 GiB directory/filesystem discrepancy. Reconcile filesystem scope, quota,
hardlinks, allocated versus apparent sizes and any filesystem compression before
launch; none of those explanations is assumed established here.

Use the reported 128 GiB free as provisional headroom, not 128 GiB plus any of
the existing directory sizes. A 32 GiB reserve leaves nominally 96 GiB; the new
90 GiB managed budget leaves roughly another 6 GiB of slack. It includes the
approximately 0.12 GiB adoption indexes, not an additional full experiment copy.
This is a conservative planning allowance, not a measured forecast of remaining
output or a hard quota. If verified quota headroom is lower than filesystem
free space, lower the new-output budget accordingly before publication.

Retain the entire original experiment and reuse its verified models, predictions,
20 extraction products, prepared inputs and compatible cache/checkpoint units
through read-only references. Keep datasets and model assets at their existing
locations. Refresh only framework code in the existing 22 GiB environment; a
separate source checkout and new provenance do not require a second environment.
The 12 GiB installation workspace remains retained and is not counted as freeable
space. No cleanup or deletion is part of this plan. Store only newly needed
scientific products in the new roots. The ledger counts new managed roots;
old data/environment usage is accounted for through actual filesystem/quota
headroom, not added to the new-run retention budget.

Scratch must be a separately confirmed compute-node location. The JSON's `/tmp`
path is an example, not evidence of a 48 GiB local device or cross-node visibility.
The configuration command above requires `SCRATCH_ROOT` explicitly and does not
put scratch under home storage. Persistent roots must be shared across CPU/GPU
nodes; scratch itself need not be shared. If scratch is on the home filesystem,
it competes with the 128 GiB headroom and this storage allowance must be revised.

Read-only reconciliation on the BIU login node (no allocations):

```bash
PROJECT="$(readlink -f /home/ls/katzm/omiclass_project)"
ENV_PREFIX="$(readlink -f "$PROJECT/envs/omiclass-native")"
INSTALL_WORK="$(readlink -f "$PROJECT/envs/.omiclass-native-install")"
OLD_RUN="$(readlink -f "$PROJECT/run-storage/cll-pool-v1")"
for p in "$PROJECT" "$ENV_PREFIX" "$INSTALL_WORK" "$OLD_RUN"; do
  if test -e "$p"; then
    readlink -f "$p"
    findmnt -T "$p"
    df -B1 "$p"
  fi
done
# A single invocation deduplicates hardlinks across these arguments.
du -x -s -B1 "$ENV_PREFIX" "$INSTALL_WORK" "$OLD_RUN"
du -x -s -B1 --apparent-size "$ENV_PREFIX" "$INSTALL_WORK" "$OLD_RUN"
df -i "$PROJECT"
if command -v quota >/dev/null 2>&1; then quota -s; fi
sinfo -N -p cpu512G-48h -o '%N %t %c %m'
```

`du -x` excludes other mounted filesystems; use the mount output to identify
whether any are omitted. The guessed installer-workspace location above must
be replaced if the actual 12 GiB workspace is elsewhere. Preserve all files.
`quota` may not expose the site's authoritative home quota; obtain that report
if it is managed through a different facility.

Read-only verification **inside an already existing allocation** (the same
commands on a login node describe the login node, not a compute node):

```bash
printf 'job=%s node_cpus=%s task_cpus=%s\n' \
  "${SLURM_JOB_ID:-none}" "${SLURM_CPUS_ON_NODE:-unset}" "${SLURM_CPUS_PER_TASK:-unset}"
grep Cpus_allowed_list /proc/self/status
findmnt -T "$SCRATCH_ROOT"
df -B1 "$SCRATCH_ROOT"
"$PY" -I -B -c 'import json,sys;from pathlib import Path;from omiclass_runtime.config import load;from omiclass_runtime.pool_capacity import detect;c=load(sys.argv[1]);print(json.dumps(detect(c["pool"]["pools"][sys.argv[2]],Path(sys.argv[3])),indent=2))' \
  "$CONFIG" cpu "$SCRATCH_ROOT"
```

Use `gpu` in the separate GPU allocation. These commands do not request any
resources. Do not widen affinity if fewer CPUs are granted than the node owns;
resolve the Slurm binding with BIU first. The same configuration/certificate can run on either 64 or 112 granted CPUs;
detection does not change scientific identities. New paths, interpreters or
scientific changes require fresh recovery verification. Pure resource-profile
changes preserve stage contracts, but any regenerated plan must retain a valid
plan identity; never edit a pinned certificate to bypass validation.


## Phase 4 publication and storage timing

Use the single updated checkout at `~/omiclass_project/omiclass` and
`--source-commit 59e5612` for historical source verification. Keep new writable
roots under `~/omiclass_cll_phase4`. Reuse the existing native prefix and all inputs/model assets;
`--resume --refresh-framework --from-lock` refreshes framework code without a
Conda solve or dependency reinstall, including with Conda 4.14.

The additional 1 TB is expected, not verified available storage. Until its
filesystem and quota are confirmed, retain the current 90 GiB new-run budget
and 32 GiB free-space guard (above the required 20 GiB minimum). If it arrives
as a separate shared mount, do not assume home space increased: select verified
new durable roots there and regenerate path-bound recovery provenance. Never
move/delete original artifacts or lower the headroom to spend promised space.
The existing installation workspace remains retained.

Before any production submission, require the actual BIU recovery audit to
report 705 stages, 560 verified historical completions and exactly 145 remaining
stages, zero blockers, 670 indexed models and 20 extraction products. Paid CPU
and synthetic BulkRNABert validation must write separately from the experiment,
so that this 560/145 frontier remains unchanged before production. Use only the
recovered plan, not the fresh target plan, for the launch. Repeat the read-only
preview immediately before submission. Actual Slurm grants, GPU execution,
quota and shared-filesystem semantics still require BIU checks.
