# Shared verification and historical preparation reuse

`e49b1fa` had two operational problems: each fresh allocation independently
verified historical scientific payloads, and changing the verifier also changed
the implementation digest embedded in seed input-context identities. Input
identity is **not** based on NFS device IDs: it includes source SHA-256/byte
counts, task, seed and preparation implementation. The verifier edit can therefore
produce the input-change error without any input bytes changing. fSVA retirement
does not intentionally alter those source inputs or their original contexts.

## Verification lifecycle

Controlled continuation checks the original source/runtime, graph, inputs,
completions and retirement evidence. Digests from the old certificate seed the
shared cache only when the old complete local file generation still matches.
Otherwise the actual bytes are verified. The continuation then publishes
version-bound completion evidence for the successor code. Original results,
receipts, source identities, checkpoints and retirement certificates stay intact.

Allocations load this evidence from the existing persistent pool directory,
`verification-v1/`. Historical completion discovery uses certified state versions
without walking all payloads. Before a ready stage is admitted, its actual
dependency ancestry and input versions are checked. New, changed or previously
unverified files pass the normal SHA-256/receipt verifier. Checksum callbacks now
reach classifier receipts, encoder assets and transitive dependency journals.
Separate proof/digest locks prevent concurrent allocations hashing the same new
version independently. No admission lock is held during hashing.

For NFS, versions bind resolved path, server/export, export root, server file ID,
size, mtime and ctime; client-local `st_dev` does not invalidate an otherwise
identical network file. Local files remain hostname/device scoped. First hashes
check versions both before and after reading. Missing/corrupt proof data cannot
turn an unverified completion into an accepted scientific result. Replacement
allocations reuse the same persistent index; it contains metadata and hashes,
not copied matrices or model weights. Deleting the index forces rebuilding
verification evidence. Preserve it in archives for fast future restarts.

Metadata reuse follows the existing immutable-artifact and NFS consistency
contract. It is not protection against a malicious filesystem presenting changed
bytes with forged unchanged server attributes. Explicit full verification remains
available through controlled continuation/retirement; changed versions are never
accepted merely from a completion flag.

Initialization status (hostname, allocation ID, phase, timestamp, reserved CPUs
and verification counters) is published before expensive checks. SIGUSR1,
SIGTERM and SIGINT handlers are installed first. Long verification services
shutdown requests and CPU leases; kernel-level stalled filesystem calls still
depend on the filesystem returning. `pool-report --live` shows initializing
allocations. No scientific worker starts before its required verification passes.

## Historical input-context compatibility

Continuation reconstructs each completed preparation's exact context identity
against the approved historical source maps in its provenance chain. Current
source identities (SHA-256 and size), task definition, seed and prepared files
must match. Only then is an explicit immutable compatibility binding published.
Workers reuse the original context under that binding instead of asking for a
new run tag because operational verifier source changed. A changed input, task,
seed, context or prepared matrix still fails. The continuation report lists
`preparation_compatibility`, including each task/seed, saved context identity and
matching historical implementation digest. This provides the actual BIU check
for `ball/gse181157`, seed 11, without assuming its hashes.

`--retry-input-identity-errors` grants retry credit only for failed attempts with
this exact error in retained worker logs, a matching failed source identity, and
verified historical preparation compatibility. The original attempt records,
logs and cumulative failure counts remain unchanged. Other scientific failures
retain their budgets. Previously credited attempts cannot receive credit twice.
Do not use the general runtime `--resume`, which resets unrelated failures.

## Deployment from e49b1fa

Stop the supervisor, gracefully drain this experiment's allocations, cancel its
pending jobs, and wait for all users of the shared checkout/environment to exit.
Refresh the framework only, then on the login node:

```bash
OLD="$ROOT/intermediates/scheduler-v5/continued.plan.json"
"$PY" -I -B -m omiclass_runtime pool-continue \
  --manifest "$OLD" --source-commit e49b1fa --filesystem-storage \
  --retry-input-identity-errors \
  --destination "$ROOT/intermediates/scheduler-v6" --execute
PLAN="$ROOT/intermediates/scheduler-v6/continued.plan.json"
"$PY" -I -B -m omiclass_runtime pool-submit --manifest "$PLAN"
# Paid submission, one persistent supervisor:
"$PY" -I -B -m omiclass_runtime pool-watch \
  --manifest "$PLAN" --execute --timeout 1209600 --interval 30 \
  > "$ROOT/logs/supervisor-v6.log" 2>&1
```

Use the actual active saved manifest if it differs. Do not repeat fSVA retirement
for this upgrade: existing certificates are preserved. Future controlled-pause
retirement uses the same version-bound digest evidence for unchanged payloads.
Allocation budgets, execution identity, original stage receipts and unfinished
scientific checkpoints are retained.

Validation uses bounded local fixtures, including a 22,130-node graph with 2,041
certified historical completions and zero historical payload bytes hashed on a
fresh replacement snapshot (1.425 seconds locally). All 63 focused checks passed,
including NFS client/export identity, concurrent digest ownership, changed-file
and corrupt-proof rejection, early SIGUSR1 shutdown, historical input-context
reuse and rejection of real input/task/seed/prepared-data changes, retirement,
mixed-producer continuation, retry credits, GPU/CPU boundaries and CPU leases.
This is a local metadata benchmark, not a measured
BIU startup guarantee. Actual NFS latency and newly changed artifacts can affect
time to first work; initializing telemetry makes those phases visible.
