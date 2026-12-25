# Filesystem admission and paused fSVA retirement

Later allocations reuse [shared verification evidence](shared-startup-verification.md)
to avoid independently rehashing historical payloads at every startup.

BIU NFS v3 reported a sample reference with 162,024,718 logical bytes and
423,184 blocks of 512 bytes (216,670,208 reported allocated bytes). The inode
ledger is therefore diagnostic, not the capacity authority. Filesystem admission
uses `statvfs` available-to-the-user bytes via `shutil.disk_usage`, less all live
persistent reservations, less the proposed stage's allowance, with 100 GiB left.
Every durable filesystem must pass. The old inode-based cap is ignored only for
`pool.storage.admission="filesystem"`; legacy public configurations retain their
existing `ledger` policy. Read/capacity failures do not authorize admission.
The diagnostic inventory starts in the background rather than delaying workers.
Diagnostic ledger failures do not prevent filesystem-based admission, and their
latest exception and reconciliation timestamp remain visible.

This is conservative admission, not a quota or a bound on in-flight writes.
fSVA classification allowances now have floors of 64 GiB for ordinary heads and
128 GiB for native Omiclass, including when a saved graph has compact job records.
These correct the former 0.5/3 GiB estimates; they are estimates, not measured
upper bounds. Larger configured allowances win. Other scientific profiles and
all fitting, calibration, splitting and search settings remain unchanged.

## Controlled pause and continuation from fcdb654

Stop the supervisor, signal this experiment's running batch controllers with
`scancel --signal=USR1 --batch JOB`, cancel its pending jobs, and wait for exit.
Do not refresh the shared checkout or environment while any user of them runs.
Refresh only the framework using the documented native installer. Continue the
actual active plan, preserving original execution identity, budgets, attempts
and checksummed completions:

```bash
OLD="$ROOT/intermediates/scheduler-v4/continued.plan.json"
"$PY" -I -B -m omiclass_runtime pool-continue \
  --manifest "$OLD" --source-commit fcdb654 --filesystem-storage \
  --destination "$ROOT/intermediates/scheduler-v5" --execute
PLAN="$ROOT/intermediates/scheduler-v5/continued.plan.json"
```

The reviewed continuation changes only storage admission configuration and
runtime source, preserving scientific nodes and all unfinished optimizer state.
Use the actual active manifest if its location differs from this example.

## Automatic selection, dry-run first

```bash
"$PY" -I -B -m omiclass_runtime storage --manifest "$PLAN" --retire-fsva \
  > "$ROOT/logs/fsva-retirement-preview.json"
# Explicit deletion, still only while the supervisor and workers are stopped:
"$PY" -I -B -m omiclass_runtime storage --manifest "$PLAN" --retire-fsva --execute \
  > "$ROOT/logs/fsva-retirement-executed.json"
```

The command automatically selects eligible completed configurations; it does not
run during active training. Both modes require exclusive supervisor, lifecycle,
admission and worker-claim checks. Stale allocation reports need terminal Slurm
evidence. Source, completion receipts, transitive artifacts and export replay
certificates are verified before deletion. No model is unpickled by cleanup.

All final inference pins, unknown/unfinished owners, other selections, and
references in still-shared recovery caches remain protected. A complete
configuration must have a verified export certificate and final dependency
journal. Missing evidence retains its objects. This conservative policy can
produce zero reclamation until a shared cache's unfinished owners have completed.
No claim is made that the entire existing fSVA store is disposable.

Eligible CV reference objects, their fit-key and correction indices, exclusively
owned corrected blocks, and obsolete fitted-state payloads in `preprocessing`,
`stacking-bases` and `final-fits` retire together with their commit markers.
Search proposal/fold-score payloads, CV/OOF and candidate evidence,
trial-history JSON, diagnostics, original
receipts, all scientific outputs, final models, predictions and stable locks stay.
Unfinished recovery checkpoints are unchanged. Completed configurations retain
result/inference verification but intentionally retire their intermediate restart
state; retraining those configurations would require recomputation.

Content-addressed retirement certificates are published before unlink and bind
original owner evidence and exact removed checksums. Normal completion and
successor verification accept only those explicitly absent intermediate handles.
Existing files with different bytes never qualify, and missing/changed final
artifacts still fail. Certificates and the retirement registry are part of the
experiment archive and must be preserved. Older software that predates retirement
cannot validate retired dependencies; rollback of code alone cannot restore them.

`logical_bytes` and `estimated_reclaimable_bytes` report candidates, not measured
physical savings. The allocated estimate deduplicates inodes and excludes inodes
with surviving hardlinks, but NFS may still overstate reclaimed space. Compare
filesystem available bytes before and after cleanup for actual capacity gained.

Resume with one `pool-watch --manifest "$PLAN" --execute` supervisor, without
`--resume` (which resets exhausted scientific attempts). Run the same retirement
command at later controlled pauses. No full benchmark or BIU deployment was run
as part of local validation.

Focused local validation: 33 checks passed, covering filesystem headroom and
aggregate reservations, diagnostic failure isolation, compact-graph fSVA
allowances, dry-run/deletion, final-reference and saved-model replay preservation,
shared/nested unfinished caches, corruption and live-owner rejection, terminal
allocation evidence and mixed-producer successor continuation. Physical BIU
reclamation and the eligible portion of its current reference store remain
unmeasured until the controlled-pause preview is run there.
