# Allocation-pool validation — 2026-12-16

Implemented and tested on knislab02 against source baseline `5a35595`.
No BIU allocation, production benchmark, data transfer or
existing scientific result was modified. Tests used the previously created
fresh native installation, with consistent prefix-local R settings. No packages
were installed into it or into laboratory environments.

## Automated results

| Suite | Result | Evidence retained locally, outside Git |
|---|---|---|
| Complete core `tests/` | 838 passed; zero failures/errors/skips | `.native-validation/pool-final-root.xml` |
| Complete article `full_runs/tests/` | 252 passed; zero failures/errors/skips | `.native-validation/pool-final-article.xml` |
| Final dispatcher tests | 32 passed; zero failures/errors/skips | `.native-validation/pool-final-dispatcher.xml` |

The focused suite includes the final admission-time deadline regression. Suites
overlap and must not be summed. Logs use the same basenames with `.log`.
`.native-validation/pool-validation-summary.json` records the numerical review.

Coverage includes profile inheritance/validation and concurrency scopes, actual
affinity and ancestor-cgroup limits, aggregate reservations, backfilling and
historical priorities, dependency ordering, CPU readiness while GPUs wait,
multiple simulated GPU devices, early GPU-pool release, independent controller
processes without duplicate execution, inherited claims after parent descriptor
closure, bounded retries, checkpoint reuse, cancellation/resumption, storage and
deadline admission guards, RAM overruns, runtime-change rejection, immutable
input-cache checks and skipping completed pools during resubmission. Slurm
submission/cancellation calls are mocked; partial submission retains accepted IDs.

The broader first run exposed two pre-existing stale article fixtures. The CUDA
wrapper fixture omitted the required `--root-dir`; the entrypoint fixture assumed
16 concurrent tasks despite an eight-CPU affinity limit. Their assertions now
use a valid invocation and the actual allocation bound. Scientific assertions,
numerical tolerances and production algorithms were not relaxed. Earlier
development runs also corrected a native inference fixture to use the native
saved-estimator route (`api.predict` specifically loads foundation bundles).

## Numerical and scientific checks

A real native LR API fixture used 48 synthetic samples, six features, two-fold
CV, a fixed C and seed. One fit used the ordinary stage worker; the other used
the real allocation dispatcher and fresh worker process. For the saved native
model, external predictions with renamed sample IDs matched exactly:

| Measurement | Difference |
|---|---:|
| Predicted classes changed | 0 |
| Maximum probability difference, sequential versus pooled | 0 |
| Maximum saved-model replay difference | 0 |

External inference was checked with fitting disabled. Existing scientific suites
also exercise native stacking OOF/outer-fold recovery, nested CV/Bayesian search,
calibration, native classifiers/neural heads, exact fSVA and foundation fold/
prediction recovery. The dispatcher delegates to those same workers. This is
bounded synthetic/regression evidence, not a new full article result or a proof
of performance/scientific equivalence for every configuration at production scale.
The historical cross-Torch MLP discrepancy remains as described in
[native installation validation](../native-installation-validation.md).

Prepared matrix caches bind raw bytes, input format, ordered columns and reader
implementation. Sharing changes neither measurements nor per-seed split files.
Normalization keys omit extraction RNG unused by conversion/correction;
embedding requests retain their seed/view identities. Tests reject corrupt
canonical matrices and preserve distinct input orderings. No changes were made
to `omiclass/` scientific source, registry/profiles, evaluation settings,
dependency locks or pretrained assets.

## Offline modularity

These plans were built without opening production expression values or fitting:

| Selection | Seeds | Stages | Statically eligible / blocked |
|---|---|---:|---:|
| CLL internal | All five article seeds | 705 | 705 / 0 |
| ALS internal + HiSeq | 11 | 432 | 432 / 0 |
| AML internal + TCGA | 11 | 432 | 432 / 0 |
| B-ALL internal + GSE181157 | 11 | 432 | 432 / 0 |
| BRCA internal + APOLLO + SCAN-B prediction | 11 | 1,364 | 1,004 / 360 |

BRCA retains the existing CellFM target-count blocker. Third-cohort nodes remain
dependent on their exact source fits. All scientific node descriptors match
ordinary planning when operational resources/pools change. The dispatcher also
executes synthetic arbitrary workflow/seed manifests; no disease/seed/node-size
assumption is embedded in it. Evidence: `.native-validation/pool-offline-plans.json`.

## Packaging and deployment boundaries

The public installer's source-staging procedure built a wheel in `/tmp`, with
all nine new runtime modules. Isolated wheel imports and preview-by-default CLI
checks run outside the checkout. Source staging includes the new modules
automatically; the existing source manifest includes the new migration docs and
examples. Dependency specifications/locks are unchanged: additions use stdlib
facilities. Evidence: `.native-validation/pool-package-review.json`.

Deployment commands and schema are in [allocation-pools.md](allocation-pools.md).
The separate [BIU CLL example](biu-cll-pool.example.json) requests one full CPU
node and one L4 allocation. Initial resource reservations are estimates. The
125–150 GiB persistent peak has not been measured; the 145 GiB managed budget and
20 GiB minimum free-space policy can halt the upper projection. Eight concurrent
stacks is conditional on measurements and revised caps/reservations.

Live BIU validation remains necessary for cross-node flock/atomic publication,
actual Slurm/cgroup/affinity limits, `/tmp` capacity and crash cleanup, GPU masks,
drivers/GRES and utilization telemetry, account/QoS/requeue policy, quotas,
measured stack peaks and throughput. GPU scheduling tests used simulated device
masks, not real pooled foundation-model GPU extraction. Prior standalone native
GPU validation does not replace this site test. Sampling can miss brief peaks;
reservations/admission guards are not hard per-worker cgroups/filesystem quotas.
Interrupted indivisible searches/extractions/fits can repeat, so >48-hour total
completion requires checkpoint units that fit within allocations.
