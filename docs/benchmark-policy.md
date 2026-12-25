# Full-expression benchmark scope

The primary article benchmark excludes exactly these configurations:

- `expression__none__omiclass`
- `expression__limma__omiclass`

**Frozen-quantile Omiclass remains included. Exact fSVA is temporarily excluded
from every non-CLL benchmark configuration, including correction and prediction.** Full-expression
LR/SVM/MLP, all remaining DE configurations, all foundation models, their representations,
correction conditions and existing classifier heads (including MLP-SMOTE) retain
their original scientific settings. This does not add a native MLP-SMOTE protocol.
`cll/internal` retains its original five uncorrected Omiclass runs as a separate
supplementary ablation; its existing 705-stage experiment is unchanged.

Across the complete catalogue and five seeds, relative to the original benchmark
before these exclusions:

| Change | Configurations/jobs |
|---|---:|
| Removed training configurations | 325 |
| Catalogue-eligible / already blocked configurations removed | 290 / 35 |
| CLL runs retained as supplementary | 5 |
| Removed dependent third-cohort prediction jobs | 105 |

The full catalogue now contains 16,275 training configurations (16,270 primary
and five supplementary) and 4,875 prediction jobs. These catalogue totals include
unsupported workflows; the runnable non-CLL BIU plan is smaller.

For the running non-CLL experiment, the additional limma exclusion removes 40
training stages and 10 dependent predictions. It replaces 40 old comparisons with
separate `expression__limma__benchmark` comparisons using retained classifiers.
That scheduler-v7 plan had **22,080 stages**, including 2,905 GPU stages.
Scheduler-v8 additionally archives 160 fSVA fits, 40 comparisons and 40 predictions,
leaving **21,840 stages** and the same 2,905 GPU stages. Raw-expression
primary comparisons already use `expression__none__benchmark` and stay unchanged.
All comparisons retain the original training-CV scores, scorer and tie rules;
no holdout-based selection is introduced.

The complete scientific job definitions remain available for historical identity
and checkpoint compatibility. The portable benchmark planner applies selection
without changing those definitions. The public Omiclass API can still train the
excluded configurations explicitly.

Historical scientific results, receipts, predictions and comparison outputs
are never deleted or relabeled. Retained checkpoints stay protected; only verified
unneeded excluded fSVA execution state can be retired under explicit cleanup
authority. Use `pool-continue --exclude-expression-omiclass --exclude-fsva`
during a controlled pause to apply the selection to an existing pooled run.
Continuation first verifies the full historical frontier, including excluded
completions, and retains their checksums, producer identities and provenance.
Only retained stages appear in the new scheduling DAG. Old comparisons remain
available through the immutable producer manifest; new comparisons use distinct
state/output identities. Failure histories, retry credits, allocation budgets,
run tag and durable roots remain unchanged. A later ordinary continuation also
preserves archived completion evidence.

See [verified fSVA exclusion and cleanup](migration/fsva-exclusion.md) for the
controlled-pause procedure, preserved inference dependencies and measured storage
reporting. Excluded fSVA execution recovery may be retired under that authority;
retained recovery and original scientific exports remain protected.
