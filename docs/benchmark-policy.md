# Raw-expression benchmark scope

The primary article benchmark excludes `expression__none__omiclass`.
`cll/internal` retains this configuration for seeds 11, 61, 73, 80 and 89 as
a supplementary ablation. Raw-expression LR, SVM and MLP remain available in
every applicable workflow. All DE, foundation-model and corrected/reference
expression configurations retain their original settings. Only the named
uncorrected raw-expression Omiclass configuration is affected.

Across 20 training workflows and five seeds:

| Change | Configurations/jobs |
|---|---:|
| Removed training configurations | 95 |
| Of those, catalogue-eligible / already blocked RA configurations | 85 / 10 |
| CLL runs retained as supplementary | 5 |
| Configurations removed from the primary benchmark, including supplementary reclassification | 100 |
| Removed dependent third-cohort prediction jobs | 30 |

The full execution plan has 16,505 training configurations (16,500 primary and
five supplementary) and 4,950 prediction jobs. Plans, dry-run reports and status
reports distinguish primary and supplementary scope. Supplementary work does
not gate completion of the primary benchmark.

New raw-expression primary comparisons contain only LR, SVM and MLP, use
`expression__none__benchmark` output keys and do not depend on the supplementary
Omiclass stage. Selection still uses the original training-CV scores and tie
rules; no held-out selection is introduced.

Historical CLL training plans and identities remain unchanged. Existing
705-stage plans, comparison outputs, receipts and checkpoints can continue
through [verified recovery](migration/stage-recovery.md). Historical four-family
CLL raw-expression comparisons are supplementary evidence and are never silently
rewritten as three-family primary comparisons. Do not rebuild or update an
active recovery deployment to apply a reporting policy.

This is an article catalogue policy. The public Omiclass API/CLI can still train
raw-expression Omiclass with the original feature-selection, Bayesian, stacking
and calibration settings. Historical generated validation inventories document
their producing revision; current plans and dry runs apply this policy.
