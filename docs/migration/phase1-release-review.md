# Phase 1 complete regression and release review

Reviewed on 2026-12-21 against `59e5612`, using the previously validated native
Python 3.10 installation. No dependency packages, existing environments, model
assets, preserved results or BIU resources were changed. No commit or push was
performed. The changes are ready for review before Phase 2.

## Complete regression results

| Check | Final result | Local evidence, excluded from Git |
|---|---|---|
| Complete core `tests/` | 867 passed; one sandbox capability skip; no failures/errors | `core-release.xml`, `core-release.log` |
| Complete article `full_runs/tests/` | 252 passed; no failures/errors/skips | `article-accepted.xml`, `article-accepted.log` |
| Final fork/spawn/forkserver cache probes | Three passed with normal local permissions | `multiprocessing-release.xml`, `multiprocessing-release-summary.json` |
| Native installer source staging and wheel | All five new runtime modules included; isolated imports passed | `wheel-release.json`, `wheel-release.log` |

Evidence is under `.native-validation/phase1-review-20261221/`. The multiprocessing
checks overlap core cases and must not be added to the core total. The skipped
forkserver case needs a private Unix socket that the sandbox denies; the same
case passed separately with ordinary local socket permission. Fork/spawn pass
within the sandbox too. Warnings remain in the suites, including existing
Matplotlib/SciPy and artifact-export warnings; there are no failed numerical
assertions in the final runs.

Source fingerprints were held unchanged throughout the final suite runs. A new
regression test's assertion scope was corrected before the final core rerun.
Earlier failed development logs are retained alongside final evidence.

## Corrections found during review

1. **Default-scorer checkpoint compatibility.** `scoring=None` now remains
   resumable. Its accidental exclusion from completed-search caching caused the
   existing artifact-resume test to fail. Custom callable/multimetric scorers
   retain their conservative bypass. Checkpoint payload formats are unchanged.
2. **Retained-memory accounting.** Pickle size alone undercounts object-heavy
   Python graphs. Admission now includes Python/container/array memory and key/
   generation bookkeeping, then checks the retained copy. Protocol-5 bytes are
   counted through a bounded writer; an oversized nested array is rejected
   before serialization. Temporary inspection ID sets are released immediately,
   and concurrent callers share one admission/copy slot per process.
3. **Mutable pandas cells.** pandas deep copies preserve references to nested
   mutable object cells. These values now bypass RAM admission, including when
   nested inside other state. Scalar/numeric frames remain isolated and cacheable.
   Unsupported pandas extension/composite-index values also use the safe fallback.
   Size inspection avoids populating a wide caller frame's column cache.
4. **Unverified file generations.** A missing/unstable generation can no longer
   enter the parsed-input cache.
5. **DE regression expectation.** The existing holdout-label test now explicitly
   verifies both paths: eight DE invocations without RAM caching, versus five
   with reuse. Both retain the same raw-count/training-boundary assertions and
   exactly equal predictions after held-out labels change. No scientific
   assertions or numerical tolerances were relaxed.

## Historical RF failure: exclusively pre-existing

The historical fixture compares configuration defaults with revision `0775293`.
Its four variants were run unchanged against both frozen `59e5612` and Phase 1:

| Defaults mode | Frozen `59e5612` | Phase 1 |
|---|---|---|
| Managed installation asset defaults | Four failures before fitting | Same four failures before fitting |
| Intentionally unmanaged regression defaults | Four passed | Four passed |

The failure is the historical/default asset-path comparison, not RF training.
The installation validator already selects unmanaged defaults for these tests;
managed settings have their own explicit fixtures. The current installation
guide now documents the same mode. Exact prediction, probability, fold and RNG
assertions in the historical fixture remain intact. Evidence:
`historical-{baseline,current}-{managed,unmanaged}.xml` and corresponding logs.

## Multiprocessing and aggregate memory

The framework cache singleton and measurement counters reset after fork, with
fresh child locks even when another parent thread holds its locks. Spawn and
forkserver start with empty state. The real three-worker probes verify no
inherited entries/counters, isolated returned arrays, eviction, parent-state
preservation and process completion under all three start methods.

With a 2 MiB limit per process, each probe's three workers plus parent have an
8 MiB aggregate charged budget. Measured total charges were 5,976,923 bytes for
each start method, below 8,388,608 bytes. In a separate 1 MiB object-heavy cache
probe, the original estimate admitted five entries retaining about 3.50 MiB;
the corrected cache retains one entry, charges 734,162 bytes and retains about
0.71 MiB of traced Python allocations. Temporary admission allocations peaked
at about 4.67 MiB in that probe and are not a claim of peak-memory reduction.

The limit is **per live Python process**, including parents and idle reusable
workers. P processes with a B MiB setting permit at most P × B MiB of charged
entries. Default 128 MiB gives 640 MiB for four workers plus one parent, or
9.125 GiB for 72 workers plus one parent. Inputs, owned snapshots, returned
copies, fitting intermediates, allocator retention and opaque native-library
allocations remain outside this accounting. Total process/node RSS is not hard
capped, and this phase introduces no global memory scheduler. Production
concurrency still requires measured working-set sizing. Set
`OMICLASS_MEMORY_CACHE_MB` explicitly when a smaller per-process budget is needed.

## Scientific and installation compatibility

After the review corrections, the real synthetic limma/voom + RF fixture again
matches the frozen revision exactly: selected features, parameters, all 122
logical search traces, individual fold scores, predictions/probabilities, saved
replay and reordered external input. It still performs 253 tree fits and five
completed searches. The ordinary native suite also matches exactly and still
performs 141 tree fits plus three unchanged meta fits. The earlier broader
[Phase 1 comparisons](phase1-core-optimization.md) remain preserved separately.

No scientific configuration, seed, search budget, split, donor rule, MLP
methodology, calibration/stacking protocol or optimizer recovery format changed.
New source identities do not automatically authorize old checkpoint reuse.

The native installer's unchanged source-staging procedure includes all five new
modules, including `cache_sizing.py`. A wheel built offline without dependency
installation contains 168 members and imports these modules outside the checkout.
The wheel contains no datasets, pretrained weights or validation outputs.
Dependencies/locks are unchanged. The installation guide now covers framework-
only refresh, per-process RAM budgets and complete regression commands. Existing
managed environments were not refreshed during this review.

## Git and remaining limitations

Every changed/new file was reviewed. The scope is core caching/identity/
telemetry, tests and documentation. There are no changes to Slurm/pool scheduling,
scientific profiles or asset specifications. New code uses declared libraries
and the standard library, with no hidden laboratory environments or vendor paths.
Added lines and complete changed files were scanned for private paths/keys;
the proposed inventory contains only source and documentation. Generated logs,
JUnit, synthetic models, wheel/build trees and validation evidence remain ignored
or under private temporary directories. No files are staged or committed.

Remaining limits: the cache uses conservative accounting rather than OS-enforced
RSS quotas; unsupported/oversized entries can reduce reuse; pandas guards target
the pinned 2.2 dependency family and require retesting on upgrades. These regressions
and tiny comparisons do not measure full production throughput or certify fresh
GPU extraction, five-seed production memory or allocation recovery. No blocking
Phase 1 correctness issue remains in the reviewed scope.
