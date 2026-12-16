# Portable Omiclass article benchmark

Optional [native allocation pools](allocation-pools.md) reuse this DAG inside
independent CPU/GPU Slurm allocations, with dynamic resource admission and
cross-allocation claims. The existing local and array interfaces remain available.

This runtime starts a **new benchmark**. It uses seeds **11, 61, 73, 80, 89**, the existing 23 workflows, and native family-selecting honest stacking. Scientific configuration comes from `full_runs/config/registry.json` and `profiles.json`. Operational configuration selects directories, execution environments and resource allocations. Historical results, caches and receipts are not imported. Portable contexts clear inherited legacy cache/compatibility aliases for the duration of managed execution.

See [implementation and validation report](REPORT.md), [phase checklist](IMPLEMENTATION.md), and [logical external asset inventory](external-assets.json). The image definitions require build/runtime validation on an authorized Docker host and on BIU; they are not validated images yet.

## Ordinary local use

Docker, Slurm and this benchmark controller are optional. Core imports and direct API calls retain their existing interface:

```bash
python -m pip install .
python examples/run_python_example.py --help
python examples/run_python_re_run_example.py --help
```

Install the `r`, `io` and `foundation` extras when using those capabilities; install compatible R packages separately. See [ordinary installation](../installation.md), [foundation API](../foundation-api.md), and [reference preprocessing](../reference_preprocessing.md). No article inputs or registry are needed for `import api` or ordinary API training/prediction. The wheel includes core and optional runtime Python packages; article execution uses the source checkout (or the source baked into the images).

For optional managed **CPU** standalone execution, put ordinary `api.run` keyword options in a JSON file and run:

```bash
python -B -m omiclass_runtime --config "$CONFIG" core \
  --expression "$EXPRESSION" --options "$OPTIONS"
```

It prints a saved manifest and output directory. That manifest supports the same `status`, `storage` and `run-local` commands. Its stable configuration lock, checkpoints, bounded logs and cleanup apply only to the newly registered roots. Direct API usage remains independent. `OMICLASS_CACHE_ROOT`, `OMICLASS_CHECKPOINT_ROOT`, `OMICLASS_ARTIFACT_ROOT`, `OMICLASS_SCRATCH_ROOT` can also enable core storage/checkpoints without using managed execution; managed cleanup refuses unregistered trees.

## Configure locations

All examples below assume a compatible Python environment with `python -m pip install '.[benchmark,test]'` from this checkout. On a login host, offline planning only needs the planner's Python dependencies; compute runtimes need their full scientific dependencies.

Choose these values yourself; they are **not BIU path recommendations**:

```bash
WORKSPACE=/REPLACE_WITH_FRESH_EXTERNAL_WORKSPACE
SCRATCH=/REPLACE_WITH_NODE_LOCAL_SCRATCH/omiclass
CONFIG=/REPLACE_WITH_CONFIG_DIRECTORY/biu.json
IMAGES=/REPLACE_WITH_SHARED_IMAGE_DIRECTORY
```

Generate a configuration without initializing or writing any data/results roots:

```bash
python tools/configure_benchmark.py --workspace "$WORKSPACE" --scratch "$SCRATCH" \
  --output "$CONFIG" --runtime local
```

For BIU, use `--runtime apptainer --image-directory "$IMAGES"`, and supply the actual `--partition`, `--gpu-partition` and `--account`. Edit CPU, RAM, wall-time and scratch reservations after the pilot. Templates are provided for [local](local.example.json), [Docker](docker.example.json), [Apptainer](apptainer.example.json) and [BIU Slurm](biu-slurm.example.json). **Every `REPLACE_WITH` value must be replaced.** Example resource sizes are illustrative, not measured requirements.

Precedence is **defaults < JSON file < environment < CLI overrides**. Use `--config FILE` or `OMICLASS_CONFIG`; `--root results=/absolute/path` and `--run-tag TAG` precede the subcommand. Environment roots are `OMICLASS_INPUTS_ROOT`, `OMICLASS_METADATA_ROOT`, `OMICLASS_ANNOTATIONS_ROOT`, `OMICLASS_MODELS_ROOT`, `OMICLASS_RESULTS_ROOT`, `OMICLASS_INTERMEDIATES_ROOT`, `OMICLASS_ARTIFACTS_ROOT`, `OMICLASS_CACHE_ROOT`, `OMICLASS_CHECKPOINTS_ROOT`, `OMICLASS_SCRATCH_ROOT`, `OMICLASS_LOGS_ROOT`. The runtime supplies the singular legacy artifact/checkpoint aliases to descendants. File-relative roots resolve against the JSON file; environment/CLI roots must be absolute. Configure `rscript`, `r_library`, `bert_python` as necessary. An isolated BERT interpreter is required for local BERT extraction; images supply it.

| Root | Contents | Access |
|---|---|---|
| inputs, metadata | Expression/count/TPM matrices, splits, cohort metadata, private protocol sidecar | read-only |
| annotations | Authorized gene lengths and annotations | read-only |
| models | Authorized upstream source, vocabularies and weights | read-only |
| results | Attempts, scientific outputs, receipts, execution records | writable, durable |
| intermediates | Immutable execution plans and Slurm submission snapshots | writable, durable |
| artifacts | Certified normalized/frozen products and shared inference references | writable, durable |
| cache | Reusable computations | writable, durable |
| checkpoints | Completed searches, candidates, folds, OOF blocks and predictions | writable, durable |
| scratch | Unique per-worker fitting/serialization temporary directories | writable, node-local |
| logs | Bounded progress/diagnostics, measurements and runtime provenance | writable, durable |

Roots must be disjoint, and writable roots must be outside the source checkout. They may be independent mounts. Writable roots must initially be empty; initialization binds them to this new installation with ownership markers. Never point them at Knislab outputs. The source can be mounted read-only. Scratch must use the same configured absolute logical path on every node, backed by local storage on each node; scheduler-specific scratch locations can be exposed at that stable path by the site wrapper. Known shared filesystem types are rejected for fitting scratch.

Saved execution manifests freeze operational settings and source byte hashes. Worker commands use their manifest, not subsequently edited JSON settings. Generate a new plan after intentional source/config changes; use a new run tag for changed scientific inputs. Container workers override only the source path to `/app`, verifying identical source bytes. Keep mount paths identical inside/outside the containers. For `hardlinks`, `auto` verifies copied bytes across filesystems, `required` rejects unsupported links, and `off` requests copies.

## Prepare external assets and preflight

The inventory lists logical destinations, workflow/backend relationships, known sizes/hashes and source revisions. It contains no patient rows. Copy only authorized external data/assets yourself; these tools do not transfer them.

```bash
python -B -m omiclass_runtime --config "$CONFIG" inventory --output /tmp/omiclass-assets.json
python -B -m omiclass_runtime --config "$CONFIG" preflight --hash --environment
python -B -m omiclass_runtime --config "$CONFIG" preflight \
  --task als/internal --backend cpu --hash --environment
```

Backend names are `cpu`, `bulkformer`, `cellfm`, `bulkrnabert`. Encoder preflight must run inside that encoder's runtime, with its model/annotation roots mounted. Add `--gpu` on an allocated GPU node. Preflight checks presence, known checksums, metadata headers/populations, split structure, Parquet readability, and the original compatibility rules. It does not load weights or fit models. Missing required files, unverifiable compatibility or scientific blockers return exit status 2. Execution validates complete input identities, sample/order/split and encoder schemas again.

CLL requires the private `inputs/protocols/cll_protocol.json` sidecar containing the exact original sample order, alias protocol and input adaptation. It was separated from the public catalogue to keep patient identifiers out of Git. The prepared local copy is `.migration-assets/cll_protocol.json`; preserve it with the authorized external inputs. The public catalogue pins its checksum. This is input-protocol metadata, not historical results. Do not regenerate aliases, alter populations or publish the sidecar.

RA expression/endpoint blockers, CLL/DKFZ measured-gene incompatibilities, COVID vocabulary coverage and count-versus-normalized input restrictions remain explicit. A plan enumerates blocked jobs; it does not certify missing data. Supply compatible measured inputs or retain the blocker. No imputation, gene-universe intersection, relaxed vocabulary threshold or biological relabeling is implemented.

BulkRNABert's known upstream revision is recorded. Independent Git revisions for the local BulkFormer source and CellFM PyTorch port were unavailable; their audited source-file hashes are the identity. Obtain those exact authorized source trees, including CellFM port files. The model root contains source alongside assets as listed in the inventory. The images also bake source-only copies for import validation; the portable catalogue's configured external source/assets are validated by content during actual execution. Dataset/weight/source redistribution rights remain the owner's responsibility; builds publish nothing.

Check the storage implementation on each relevant mount, then shared visibility on two allocated nodes:

```bash
python -B -m omiclass_runtime filesystem --path "$WORKSPACE/filesystem-probe"
python -B -m omiclass_runtime filesystem --path "$WORKSPACE/visibility.json" --publish
# On another node, use the sha256 printed by publish:
python -B -m omiclass_runtime filesystem --path "$WORKSPACE/visibility.json" --observe-sha256 "$TOKEN_SHA256"
```

The isolated probe tests cross-process flock exclusion, atomic replacement/readers and hardlinks. It creates/removes only its own probe files. Same-node success cannot prove cross-node locking; run duplicate-worker/visibility pilots across actual BIU nodes too.

## Build the four images

Definitions are `docker/Dockerfile.{cpu,bulkformer,cellfm,bulkrnabert}`. Core dependencies use pinned Python/R versions and Python requirement sets; GPU derivatives use Torch 2.8/CUDA 12.8, while BERT owns Python 3.10 and JAX 0.4.19/CUDA 12/cuDNN 8.9 dependencies. See `docker/locks`. Conda transitive/platform solutions and base image digests are not yet locked by a successful build. Record and archive the resulting digests, `pip freeze` and Conda package manifest after validation.

Preview, then build on an authorized Docker host with network/package access:

```bash
python tools/build_containers.py --smoke
python tools/build_containers.py --execute --smoke \
  --bulkformer-source /ABSOLUTE/AUTHORIZED/BulkFormer \
  --cellfm-source /ABSOLUTE/AUTHORIZED/CellFM/CellFM-torch \
  --bulkrnabert-source /ABSOLUTE/AUTHORIZED/BulkRNABert
```

Only `.py` upstream source files enter temporary named contexts; audited source hashes are checked, and weights/data/vendor environments are excluded. CPU builds first. Use `--image cpu` or repeat `--image` to select images. The script never pushes. Import smoke checks do not establish numerical equivalence or successful real-weight extraction. Run asset preflight and representative extraction/CPU-consumer pilots for each backend and each configured numerical mode before production.

All images accept explicit commands and support submitting-UID execution. For a standalone shell check:

```bash
docker run --rm --user "$(id -u):$(id -g)" omiclass-cpu:biu-v1 \
  python -B -m omiclass_runtime --help
```

For managed execution, generate a `runtime: docker` plan and use `run-local --execute`; the controller generates read-only input/model binds and writable output/cache/scratch binds. GPU commands require the explicit local `CUDA_VISIBLE_DEVICES` allocation. Slurm-generated commands inherit its allocation; no GPU 0 or `--gpus all` is imposed. Bootstrap provenance uses unique files and is copied into each worker's durable logs.

Convert without publication (default is preview):

```bash
python tools/convert_apptainer.py --output-directory "$IMAGES" --smoke
python tools/convert_apptainer.py --output-directory "$IMAGES" --execute --smoke
```

For offline conversion, first `docker save -o /ABSOLUTE/omiclass-cpu.tar omiclass-cpu:biu-v1`, then use `--image cpu=docker-archive:///ABSOLUTE/omiclass-cpu.tar`; repeat for other images. Existing SIFs are never overwritten. An installed Singularity executable may be selected with `--executable singularity` and configured as `commands.apptainer`. Validate compatible CLI/GPU behavior on BIU. Compute nodes need only local/shared SIF files and mounted assets; package downloads are build-time work.

Direct Apptainer import/GPU checks:

```bash
apptainer exec --cleanenv "$IMAGES/omiclass-cpu-biu-v1.sif" \
  python /opt/omiclass/smoke.py --backend cpu
apptainer exec --cleanenv --nv "$IMAGES/omiclass-bulkformer-biu-v1.sif" \
  python /opt/omiclass/smoke.py --backend bulkformer --gpu
```

For actual stages, generated commands bind all configured roots at identical paths, use `/app` source, preserve the Slurm GPU mask with `APPTAINERENV_CUDA_VISIBLE_DEVICES`, and forward allocation metadata. Confirm BIU supports user execution, `--nv`, bind mounts and the required CUDA drivers before the pilot.

## Plan, run and submit

Planning without `--output` only prints a summary and does not create roots. Writing a plan initializes the explicitly configured fresh writable roots.

```bash
python -B -m omiclass_runtime --config "$CONFIG" plan
PLAN="$WORKSPACE/intermediates/biu_fresh_v1/pilot.json"
python -B -m omiclass_runtime --config "$CONFIG" plan \
  --task als/internal --seed 11 --lane cpu --classifier lr --output "$PLAN"
python -B -m omiclass_runtime run-local --manifest "$PLAN"
python -B -m omiclass_runtime run-local --manifest "$PLAN" --execute
```

`run-local` executes independent stage processes sequentially, using the manifest's local/Docker/Apptainer runtime. It continues independent work after failures and returns failure if required work is failed or blocked. It does not provide a second local concurrency scheduler; Slurm arrays provide concurrency. The pilot above is a small selection of the real scientific task, **not a reduced scientific protocol**. Run only after checking the original resource cost and obtaining the required data. Synthetic regression tests are the lightweight installation check.

Selectors can be repeated: `--task`, `--seed`, `--lane cpu|gpu`, `--backend`, `--classifier`, `--configuration`, `--stage`. Lane names retain their original scientific catalogue meaning: a GPU-lane classifier still executes on CPU after extraction. Configuration selectors accept an existing job ID or comparison-group ID. Inspect `plan --json` for exact IDs. Selecting a subset of classifiers intentionally omits the cross-family comparison; it never declares a winner from incomplete families.

Stages are `prepare`, `normalize`, `extract`, `classify`, `compare`, `predict-normalize`, `predict-extract`, `predict`. Stage selection includes prerequisite closure. For example, `--stage extract` includes preparation and normalization, and cannot silently fit classifiers. Re-running a classification manifest reuses certified extraction and completed fits; it never repeats completed GPU work solely because the CPU image has different installed libraries.

Full plan and Slurm preview:

```bash
FULL_PLAN="$WORKSPACE/intermediates/biu_fresh_v1/full.json"
python -B -m omiclass_runtime --config "$CONFIG" plan --output "$FULL_PLAN"
python -B -m omiclass_runtime slurm --manifest "$FULL_PLAN"
# Only after environment/data/pilot validation, submit explicitly:
python -B -m omiclass_runtime slurm --manifest "$FULL_PLAN" --submit
```

No submission command was executed during implementation. The full graph has 35,580 stage nodes: 100 preparations, 750 normalizations, 750 extractions, 16,600 classifications, 3,400 comparisons, 4,500 prediction preparations, 4,500 prediction extractions and 4,980 predictions. This includes required blocked jobs. Compatible products are shared by content even when multiple prediction stage nodes request them. Current static graph: 24,390 eligible / 11,190 blocked stage nodes; data/environment checks can reveal additional blockers.

Arrays group compatible resources and exact prerequisites. `afterany` lets unrelated branches proceed after failure; every worker checks durable prerequisite completion before opening products. Global capacity tokens cap simultaneous array-task capacity across submissions generated by one invocation, beyond each array's `%` throttle. Separate independent submission invocations each have their own cap; use one full submission, or partition site/account quotas accordingly. Slurm submission-count and dependency-length quotas must also be checked on BIU; the orchestrator does not assume an unlimited queue.

Resource precedence is default profile, stage profile, then encoder-backend profile for extraction. Fields include `partition`, `account`, `qos`, `constraint`, `cpus`, `memory`, `gpus`, `time`, `warning_seconds`, `scratch_minimum_gib`. Scheduler fields are `array_size`, `array_concurrency`, `max_concurrent_jobs`. CPU stages drop GPU requests. CPU affinity and `SLURM_CPUS_PER_TASK` cap existing fit parallelism; thread libraries are capped at one per worker/fold. Memory is requested from Slurm and measured; the site cgroup enforces it. Source/image/configuration changes require a deliberate new plan, not editing live submission snapshots.

Existing task scripts accept portable settings:

```bash
python full_runs/als/internal/run_cpu.py --portable-config "$CONFIG" \
  --seed 11 --classifier lr --dry-run
bash tools/launch_article_benchmark.sh --config "$CONFIG" plan --task als/internal --seed 11
```

`OMICLASS_CONFIG` also routes existing `run_cpu.py`/`run_gpu.py` scripts through portable stages. Without it, the existing local interface remains available. Legacy host-based shell scheduling is retained for local compatibility; the new production controller requires no Knislab hostnames.

## Third-cohort evaluation

```bash
THIRD_PLAN="$WORKSPACE/intermediates/biu_fresh_v1/third.json"
python -B -m omiclass_runtime --config "$CONFIG" plan \
  --task brca/scanb --task ibd/gse235236 --task ra/peac \
  --prediction-only --output "$THIRD_PLAN"
python -B -m omiclass_runtime slurm --manifest "$THIRD_PLAN"
```

`--prediction-only` treats source stages as read-only prerequisites: missing source fits fail explicitly and are never scheduled or trained. Omit that flag when planning fresh source training together with prediction in the complete benchmark. Source workflows are BRCA internal/APOLLO, IBD internal/IBDMDB, and RA internal/R4RA. Every eligible source workflow, seed, configuration and saved candidate is evaluated; globally selected winners are only identified in reports. No third-cohort fitting, tuning or selection occurs. Original transductive correction protocols and endpoint/count compatibility checks remain in force. RA stays blocked until its scientific source/endpoint dependency is resolved.

## Monitor, retry and recover

```bash
python -B -m omiclass_runtime status --manifest "$FULL_PLAN" --scheduler
python -B -m omiclass_runtime status --manifest "$FULL_PLAN" --scheduler --storage --verify --json > /tmp/omiclass-status.json
python -B -m omiclass_runtime slurm --manifest "$FULL_PLAN" --retry
python -B -m omiclass_runtime slurm --manifest "$FULL_PLAN" --retry --submit
```

Status defaults to record/receipt digests; `--verify` additionally hashes scientific payloads and transitive dependencies without unpickling models. Status is read-only and summarizes workflow, seed, stage, blockers, elapsed/resource records, storage, Slurm IDs and attention items. No scheduler/PID evidence is guessed: unavailable accounting yields `stale_or_unverified`. Confirm termination in Slurm before explicitly including such records with `--retry --retry-stale`; stable per-configuration locks still refuse duplicate live execution. Failed upstream jobs and eligible downstream nodes recorded as dynamically blocked are retryable. Scientifically blocked nodes are never submitted.

Each retry writes a new immutable graph/bucket/script/submission directory and records accepted IDs incrementally. Retry does not reserve completed prerequisites again. Local recovery uses `run-local --execute` on the same manifest. Complete native receipts and certified immutable products are reverified before reuse. Input preparation publishes one completed directory; interrupted staging remains unpublished. Third-cohort partial directories are archived with `.interrupted-UUID`; completed per-model prediction checkpoints survive. Interrupted training creates a new attempt and reuses its configuration's stable checkpoint namespace.

SIGUSR1 requests a stop at a completed checkpoint boundary. SIGTERM/SIGINT mark interrupted state when Python can handle them. SIGKILL, node loss or scheduler termination can prevent that record; durable completed units remain reusable. The maximum repeat unit is described below. Completion records are written only after publication and validation, so partial outputs cannot masquerade as completed work.

## Storage and checkpoint coverage

```bash
python -B -m omiclass_runtime storage --manifest "$FULL_PLAN"
python -B -m omiclass_runtime storage --manifest "$FULL_PLAN" --cleanup --policy prediction
# Review the exact listed NEW-run paths, then execute the same policy:
python -B -m omiclass_runtime storage --manifest "$FULL_PLAN" --cleanup --policy prediction --execute
```

`full` and `resume` preserve all restart/debugging state; `prediction` releases independently completed configurations' cache/checkpoint payloads after receipt verification and all-candidate exported-model load/use certification. Failed/incomplete consumers protect shared caches. Global model/reference/extraction dependency journals pin their trees. Cleanup takes an exclusive installation lifecycle lock, so it cannot race portable readers/producers. It refuses historical/unregistered roots, preserves lock inodes, scientific outputs, candidate models, prediction bundles and immutable artifacts, and never needs unrelated blocked jobs to complete.

Unpublished preparation/extraction trees and uncertified failed attempts are releasable under `prediction` only within managed roots and, for failed attempts, after a verified successful successor. Complete worker-result attempts remain retained. Global immutable-object garbage collection is intentionally conservative: all normalized/frozen products and inference references remain, including objects a future prediction may need. Shared paths referenced by any dependency journal remain pinned. Reclaimable bytes are estimates; shared hardlinks can reduce physical reclamation. Root accounting counts inodes once per root; per-node shared-cache rows overlap. Peak process-tree RSS/PSS and scratch use are sampled every five seconds plus boundaries, so short peaks may be missed. Durable high-water process RSS is also recorded; whole-run historical peak storage is not inferred from retained files.

Storage reductions include atomic shared extraction NPZ products plus lightweight handles, shared normalized/reference/corrected data, slim fitted models without redundant raw prototypes, completed-search state without optimizer histories, canonical hardlinks with verified-copy fallback, bounded logs (approximately 8 MiB per worker attempt), and safe release of restart-only payloads. Scientific output reports/inventories remain intact. No production-scale byte-saving percentage is claimed; measure representative BIU pilots with `storage` and worker measurements.

| Stage | Recovered completed units | Maximum repeated unfinished work |
|---|---|---|
| Native classification | Existing complete searches/candidates/outer CV; final fits/calibration | Current unfinished search/fold/final fit |
| Native honest stacking | Each base-selection OOF block; complete outer stacks; final OOF blocks | Current base procedure or unfinished outer final base/meta fit |
| Foundation heads | Fixed-head outer CV folds; LR completed inner searches; native adapter checkpoints | Current head fold/search/final neural fit |
| Frozen extraction | Complete compatible extraction product, all representations/pooling/token protocols retained | One unfinished compatible extraction group |
| Input/normalization | Atomic completed input set / normalized product | Current unfinished preparation/correction group |
| External/third-cohort prediction | Complete candidate prediction arrays and final receipts | One unfinished candidate prediction or preparation |

Bayesian searches are recovered at **completed-search boundaries**. Mid-search proposal/RNG continuation was not introduced; preserving exact proposal ordering/budget is essential. Encoder extraction is recovered at whole-product boundaries; batch continuation can change RNG/precision behavior. Stage/search timings and resource measurements identify which units exceed BIU wall-time limits. Adjust allocation duration first; add finer continuation only with scientific parity tests if measured cost requires it. Arbitrary user-supplied stacking callbacks lacking a complete scientific identity deliberately bypass checkpoint reuse.

## Validate before production

```bash
PYTHONDONTWRITEBYTECODE=1 python tools/validate_clean_checkout.py \
  --python "$(command -v python)" --run-tests --output /tmp/omiclass-clean-checkout.json
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest tests/test_portable_runtime.py \
  tests/test_portable_science.py -q -p no:cacheprovider --basetemp=/tmp/omiclass-portable-validation
```

The checkout validator copies only tracked/Git-eligible source into an isolated directory, checks required source coverage, builds/installs a wheel offline using already provisioned scientific dependencies, and runs planning/tests from chmod read-only source. It does not create a commit, copy ignored local registries, copy patient data, or prove a fresh dependency solve. Build-time image imports, real-weight extraction parity and BIU cross-node filesystem/GPU/Slurm validation are separate checks.

Before production: replace template paths/account/partition values; prepare and checksum authorized inputs/private sidecar/assets; build and record four image digests and resolved package manifests; convert/test SIFs; run per-runtime preflight on allocated CPU/GPU nodes; test shared visibility/locking; inspect the complete DAG and explicit blockers; run representative native, correction/fSVA and each encoder/CPU-consumer pilot; simulate/perform a controlled pilot interruption/retry; measure RAM/scratch/elapsed/retained storage; confirm Slurm queue/dependency/array limits and resource profiles; then submit the full graph explicitly. None of the production submission or asset-transfer steps was performed here.

For example, run CPU environment/data preflight inside the SIF rather than assuming the login host has R/Python dependencies (this example uses the generator's common workspace parent):

```bash
apptainer exec --cleanenv \
  --bind "$WORKSPACE:$WORKSPACE:ro" --bind "$CONFIG:$CONFIG:ro" \
  "$IMAGES/omiclass-cpu-biu-v1.sif" \
  python -B -m omiclass_runtime --config "$CONFIG" preflight --backend cpu --hash --environment
```

For encoder checks, select the encoder SIF/backend and add `--nv`/`--gpu` on an allocated GPU node when required. Bind each read root separately if the configuration uses independent mounts. Production worker commands generate the complete bind list automatically from the saved manifest. Slurm accounting is queried on the host/controller, not from inside the image.
