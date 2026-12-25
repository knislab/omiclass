# Full-expression benchmark scope

The primary article benchmark excludes exactly these configurations:

- `expression__none__omiclass`
- `expression__limma__omiclass`

**Omiclass with exact fSVA and frozen quantile remains included.** Full-expression
LR/SVM/MLP, all DE configurations, all foundation models, their representations,
correction conditions and existing classifier heads (including MLP-SMOTE) retain
their original scientific settings. This does not add a native MLP-SMOTE protocol.
`cll/internal` retains its original five uncorrected Omiclass runs as a separate
supplementary ablation; its existing 705-stage experiment is unchanged.

Across the complete catalogue and five seeds, relative to the original benchmark
before either exclusion:

| Change | Configurations/jobs |
|---|---:|
| Removed training configurations | 145 |
| Catalogue-eligible / already blocked configurations removed | 130 / 15 |
| CLL runs retained as supplementary | 5 |
| Removed dependent third-cohort prediction jobs | 45 |

The full catalogue now contains 16,455 training configurations (16,450 primary
and five supplementary) and 4,935 prediction jobs. These catalogue totals include
unsupported workflows; the runnable non-CLL BIU plan is smaller.

For the running non-CLL experiment, the additional limma exclusion removes 40
training stages and 10 dependent predictions. It replaces 40 old comparisons with
separate `expression__limma__benchmark` comparisons using retained classifiers.
The resulting plan has **22,080 stages**, including 2,905 GPU stages. Raw-expression
primary comparisons already use `expression__none__benchmark` and stay unchanged.
All comparisons retain the original training-CV scores, scorer and tie rules;
no holdout-based selection is introduced.

The complete scientific job definitions remain available for historical identity
and checkpoint compatibility. The portable benchmark planner applies selection
without changing those definitions. The public Omiclass API can still train the
excluded configurations explicitly.

Historical results, receipts, predictions, comparison outputs and checkpoints
are never deleted or relabeled. Use `pool-continue --exclude-expression-omiclass`
during a controlled pause to apply the selection to an existing pooled run.
Continuation first verifies the full historical frontier, including excluded
completions, and retains their checksums, producer identities and provenance.
Only retained stages appear in the new scheduling DAG. Old comparisons remain
available through the immutable producer manifest; new comparisons use distinct
state/output identities. Failure histories, retry credits, allocation budgets,
run tag and durable roots remain unchanged. A later ordinary continuation also
preserves archived completion evidence.
