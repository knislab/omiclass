# Verification publication races and separate fSVA diagnostics

BIU reported that the three affected verification-related stages subsequently
completed, with a valid AML proof matching its current state. This supports a
transient verification/publication race rather than demonstrated scientific
artifact corruption. The original swallowed exception cannot be reconstructed
from a later successful state, so the exact interleaving remains unconfirmed.

## Prepared concurrency repair

Verification-index readers now parse one opened file descriptor and bind the
result to that descriptor's version. An atomic pathname replacement can leave a
perfectly valid old snapshot open; it is accepted only with a valid envelope
checksum and never cached under the replacement's inode/version. Changes in the
same descriptor's size/mtime, or same-inode ctime changes, receive bounded retries.
Bad envelope checksums remain corruption errors and are never bypassed.

Exhausted unstable metadata reads are distinct from scientific checksum failures.
Controllers defer the relevant snapshot/claim/reap rather than memoizing a false
scientific failure. A worker encountering that condition reports an interrupted
unit with exit code 75, preserving checkpoints and scientific retry budgets.
Existing owned claims remain held during deferred verification of finished work.

A completed stage seen after a negative readiness lookup receives a fresh,
content-verified check. Successful completion is reused, never retrained. Under
the claim/admission lock, a newly published completion only defers admission;
expensive verification stays outside that lock. A genuinely invalid completed
stage still fails closed, now including retained receipt/error diagnostics.

The evidence format, stage receipts, retirement certificates and scientific
checkpoint identities remain unchanged. Continue from the actual active plan
with `pool-continue --source-commit 600e08d` into a new successor directory at the
planned pause. Do not hot-update a checkout or environment used by active workers.
Publishing the release does not deploy it to BIU.

## fSVA remains a separate investigation

The native fingerprint includes Python/R source, NumPy/Pandas versions and raw R
probe output: R version, external libraries, all loaded namespace versions,
`sva`/`fsva` function bodies and complete `sessionInfo()` text. The broader runtime
identity does not include all of these fields, so identical recorded source and
runtime identities do not imply identical fSVA fingerprints.

Local metadata-only probes demonstrated two independent examples: changing only
`LC_ALL` to `C`, or changing only `TZ` to `UTC`, changed the fingerprint with the
same source, R/function bodies and package versions; only the structured session
component differed. No data fitting or numerical equivalence test was performed.
These observations do not identify the actual BIU difference and do not approve
cross-fingerprint reuse. The existing guard and `omiclass/batch/fsva.py` are
unchanged.

`tools/diagnose_fsva_fingerprint.py` captures the exact existing probe in a fresh
process. It prints source/runtime components, never matrices or sample IDs, and
does not install packages, fit, predict, or change compatibility decisions.
Optional `--reference` inspects one explicitly supplied trusted reference using
read-only memory mapping. Old references retain only the fitted digest; their
historical raw probe components cannot be recovered from that digest alone.

After this tool is released, run inside each relevant compute-node environment
when convenient; no new allocation is required by the tool:

```bash
"$PY" -I -B tools/diagnose_fsva_fingerprint.py \
  --output "$ROOT/logs/fsva-fingerprint-${HOSTNAME}-${SLURM_JOB_ID}.json"
# Compare against a report captured in the producer or other affected environment:
"$PY" -I -B tools/diagnose_fsva_fingerprint.py \
  --compare /absolute/path/to/other-node-report.json
```

The tool refuses to overwrite an existing output report. A login-node-only probe
does not establish what an affected compute worker loaded. A real package,
function, R or BLAS difference requires separate assessment; neither matching
coarse runtime IDs nor a session-only example justifies disabling the guard.

Local validation: 57 focused checks passed, including deterministic atomic
replacement races, same-inode mutation rejection, bounded snapshot deferral,
completed-stage races, genuine corruption rejection, interrupted-worker retry
semantics, shared startup reuse and retirement compatibility. One expected
ESTALE-retry warning was emitted. No BIU connection, job submission or production
training was performed while preparing or publishing this patch.

## Planned deployment and recovery (do not run while allocations are active)

At the planned interruption, stop the supervisor and finish the normal graceful
drain. Confirm every allocation using the shared checkout/environment has exited.
These preparation instructions do not themselves cancel or submit jobs:

```bash
PROJECT=/home/ls/katzm/omiclass_project
ROOT=/private/knisbacher-lab/omiclass-benchmark
PY="$PROJECT/envs/omiclass-native/bin/python"
OLD="$ROOT/intermediates/scheduler-v6/continued.plan.json"
cd "$PROJECT/omiclass"
# Fetch/fast-forward to the approved release hash supplied with this release.
git fetch origin public-release
git merge --ff-only origin/public-release
PREFIX="$("$PY" -I -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["prefix"])' "$PROJECT/envs/.omiclass-native-install/installation.json")"
"$PY" -I -B tools/install_native.py --prefix "$PREFIX" --resume --refresh-framework
PY="$PREFIX/bin/python"
"$PY" -I -B -m omiclass_runtime pool-continue \
  --manifest "$OLD" --source-commit 600e08d \
  --destination "$ROOT/intermediates/scheduler-v7" --execute \
  > "$ROOT/logs/continuation-v7.json"
PLAN="$ROOT/intermediates/scheduler-v7/continued.plan.json"
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN"
```

Use the actual active manifest if it differs. Verify the continuation report's
completion/remaining counts against the actual pause frontier. No original
scientific output or receipt is rewritten; compatible checkpoints, shared
verification evidence, retirement certificates, execution identity, retry credits
and allocation budgets are retained. This upgrade needs neither a new run tag,
another retirement pass nor a global failure-counter reset. Genuine fSVA failures
remain guarded and are not granted fresh scientific retries by this repair.

Only when the operator chooses to resume at that future window (paid submission):

```bash
"$PY" -I -B -m omiclass_runtime pool-watch \
  --manifest "$PLAN" --execute --timeout 1209600 --interval 30 \
  > "$ROOT/logs/supervisor-v7.log" 2>&1
# Read-only monitoring in another session:
"$PY" -I -B -m omiclass_runtime pool-report --manifest "$PLAN" --live
```

Do not add runtime `--resume`: prior retry history and budgets stay intact. A
pool whose existing allocation budget is exhausted remains exhausted; this
release does not silently expand paid allocation limits.

## Combined scheduler-v7 selection update

The subsequent [benchmark selection](../benchmark-policy.md) also excludes
`expression__limma__omiclass`; exact-fSVA/frozen-quantile Omiclass stay enabled.
Use [the current automated deployment](deploy-scheduler-v8.sh) for the existing
22,130-stage scheduler-v6 run. It includes the concurrency repair and the explicit
`pool-continue --exclude-expression-omiclass` migration to 22,080 scheduled stages,
without deleting historical work or changing the fSVA guard. Earlier commands
in this report describe the concurrency-only upgrade and do not apply the new
selection unless that continuation flag is supplied.

The current combined deployment is [scheduler-v8](fsva-exclusion.md), from
`3c5b24d`/scheduler-v7, temporarily excluding exact fSVA and retiring only verified
unneeded execution state. The original fSVA fingerprint remains unchanged.
