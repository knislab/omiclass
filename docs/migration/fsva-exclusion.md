# Paused non-CLL fSVA exclusion and cleanup

Exact fSVA is temporarily excluded from every non-CLL benchmark training,
normalization/extraction, comparison and prediction stage, across all seeds and
classifiers. Compact foundation/prediction descriptors are checked too. This is
benchmark selection, not removal of the public exact-fSVA implementation. CLL
and the original scientific job definitions stay unchanged. Frozen quantile,
limma, uncorrected LR/SVM/MLP, DE, all retained foundation protocols and their
existing classifier heads (including MLP-SMOTE) keep their original methodology.
The two expression Omiclass exclusions remain in force.

The existing scheduler-v7 producer has **22,080 stages**. The verified successor
has **21,840 stages**: 160 fSVA classifications, 40 fSVA comparisons and 40 fSVA
predictions are archived. All 2,905 GPU stages remain. Scientific results of
excluded stages are preserved, not relabeled as retained results. Remaining
work equals the retained total minus retained verified completions; the larger
historical completion count includes archived work and is reported separately.

## Cleanup authority and preserved data

`storage --retire-excluded-fsva --cleanup-plan PATH` defaults to preview. It
requires the reviewed successor manifest and exclusive supervisor/lifecycle/
admission and worker-claim locks. Historical producer manifests and checksums
establish ownership, including failed/interrupted fSVA attempts. The preview
saves one immutable plan; `--execute` validates and executes that same plan.

Eligible disposal is limited to:

- Non-final fSVA reference objects owned by excluded stages, with checksums.
- Correction blocks/indices and fit-key indices for those excluded owners.
  Cached corrections are disposable even when their final reference is retained;
  future prediction can recompute them from the unchanged saved reference.
- Exclusively owned disposable `preprocessing`, `stacking-bases` and `final-fits`
  execution payloads and commit markers, plus unpublished `value.*.tmp` payloads.

Every final/export pin is protected, including calibration-child references and
transitive JSON dependencies. Model files, predictions, raw inputs, trained
weights, reports, receipts, provenance, search proposals/results and CV/OOF
scientific evidence are not deleted. Receipt-bound intermediate files are kept.
Shared or untraceable caches, unknown-owner dependencies and another run's
recovery roots are retained. An unregistered opaque serialized result vetoes
blob disposal rather than guessing its dependencies. No model is unpickled for
ownership discovery. All retained stages' future cache/checkpoint roots are
protected, including stages not started yet. Stable lock inodes stay in place.

This intentionally retires *excluded fSVA execution recovery*. If fSVA is later
evaluated separately, use fresh cache/checkpoint roots instead of reactivating
old excluded cache entries. Exported models and their inference dependencies
remain available. The existing fSVA fingerprint guard is neither changed nor
bypassed; compatibility of a later prediction environment is a separate issue.

Before any unlink, the existing checksum-bound retirement format is published
and registered. Original producer receipts are never rewritten. A stopped
cleanup resumes its same saved authority, validates all remaining files before
further deletion, and does not republish completed retirement. New/changed
journals, scientific directories, protected dependencies or live workers veto
execution. Legitimately retired files remain verifiable through the retirement
certificate, including in subsequent ordinary continuations.

The report distinguishes logical bytes, an inode-deduplicated NFS `st_blocks`
estimate, and **observed filesystem available-capacity change** before/after
execution. NFS accounting can be delayed; observation is bounded to 90 seconds.
Other external writes can affect attribution. No physical savings are claimed
before execution on BIU. Node-local scratch is not inspected from the login node
or assumed shared; persistent cleanup does not depend on a login scratch marker.

## Storage-aware submission

Before paid submission the supervisor evaluates actual ready work against
filesystem available capacity, the unchanged minimum 100 GiB margin, and current
lock-owned persistent reservations. This occurs without an initial global inode
walk. If no stage fits, it submits no allocation; when no active allocation can
make progress it reports a configuration/storage blocker instead of repeatedly
buying discovery allocations. Prior space stops are re-evaluated when capacity
returns. Dispatchers still recheck admission before claiming work. This is not a
filesystem hard quota, and an operator must still check any independent quota.
Existing two CPU512, three CPU192 and two single-L4 pools, cumulative allocation
budgets and genuine scientific failure histories stay unchanged.

## One automated deployment

Use the release-pinned [scheduler-v8 script](deploy-scheduler-v8.sh) from the
conversation's single login-node block. It verifies source `3c5b24d` and the saved
scheduler-v7 plan (including a saved retry child), captures progress/accounting,
disables the old supported supervisor wrapper, drains only this benchmark, and
waits for Slurm exit and exclusive locks. It then refreshes only the framework
in the existing environment, creates scheduler-v8 with `pool-continue
--exclude-expression-omiclass --exclude-fsva`, previews/validates/executes cleanup,
checks preserved histories and completions, and starts one persistent tmux
supervisor. There is one checkout, one environment and the same run tag/roots.

At least 1 GiB of metadata headroom is checked before the controlled pause.
Paid work resumes only after cleanup leaves the configured 100 GiB safety margin
and ready work fits current reservations. Partial deployment/cleanup publications
are preserved; a rerun uses its journal instead of repeating completed work.
No runtime `--resume`, failure reset, dataset/model transfer or cleanup of
unrelated experiments is performed. Scientific compatibility failures remain
failures; this scope decision does not give them new retry credits.

## Local validation

120 focused tests passed in 176.80 seconds. Coverage includes the complete
catalogue and five-seed non-CLL graph, unchanged retained job definitions and
CLL plans, historical continuation/archival, corruption rejection, final-model
replay, exclusive pause checks, interrupted-cleanup recovery using the same
certificate, NFS directory identity across clients, storage-aware submission,
deployment isolation and bounded same-plan ESTALE recovery. Bash and both
embedded Python deployment blocks also pass syntax checks. No BIU connection,
production training, submission or real experiment cleanup was performed.
Actual BIU ownership coverage, free capacity and reclaimed storage are verified
by the controlled-pause procedure before paid resubmission.
