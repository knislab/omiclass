#!/usr/bin/env bash
# Print main-tree commands by default. --execute is an explicit later launch.
# Each host runs one dataset controller at a time; its worker budget is bounded.
set -euo pipefail

# Portable production path; the named-host interface below remains available
# for the existing local workflow. Arguments after the config are CLI commands.
if [[ ${1-} == --config ]]; then
    [[ $# -ge 3 ]] || { echo 'Usage: launch_article_benchmark.sh --config FILE COMMAND [OPTIONS]' >&2; exit 2; }
    benchmark_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
    export PYTHONPATH="$benchmark_source${PYTHONPATH:+:$PYTHONPATH}"
    exec "${OMICLASS_PYTHON:-$(command -v python3)}" -B -m omiclass_runtime --config "$2" "${@:3}"
fi

benchmark_usage() {
    echo "Usage: bash tools/launch_article_benchmark.sh HOST [--execute] [--prediction] [--run-tag TAG]"
    echo "       bash tools/launch_article_benchmark.sh --task WORKFLOW --lane cpu|gpu [--execute] [--run-tag TAG]"
    echo "       bash tools/launch_article_benchmark.sh [HOST] --list-tasks"
    echo "Full batch: knislab03/knislab04 = CPU; knislab01 = GPU. Single task: local host, explicit lane. Default: preview, all five seeds."
}
[[ $# -gt 0 ]] || { benchmark_usage >&2; exit 2; }
benchmark_host=
benchmark_mode=plan
benchmark_phase=training
benchmark_tag=article_20261213_v1
benchmark_selected_task=
benchmark_selected_lane=
benchmark_list_tasks=0
benchmark_prediction_requested=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --execute) benchmark_mode=execute; shift ;;
        --dry-run) benchmark_mode=plan; shift ;;
        --prediction) benchmark_prediction_requested=1; benchmark_phase=prediction; shift ;;
        --list-tasks) benchmark_list_tasks=1; shift ;;
        --task)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--task needs a workflow name" >&2; exit 2; }
            [[ -z "$benchmark_selected_task" ]] || { echo "Specify --task only once" >&2; exit 2; }
            benchmark_selected_task=$2; shift 2 ;;
        --lane)
            [[ $# -ge 2 && ( "$2" == cpu || "$2" == gpu ) ]] || { echo "--lane needs cpu or gpu" >&2; exit 2; }
            [[ -z "$benchmark_selected_lane" ]] || { echo "Specify --lane only once" >&2; exit 2; }
            benchmark_selected_lane=$2; shift 2 ;;
        --run-tag)
            [[ $# -ge 2 ]] || { echo "--run-tag needs a value" >&2; exit 2; }
            benchmark_tag=$2; shift 2 ;;
        -h|--help) benchmark_usage; exit 0 ;;
        --*) echo "Unknown argument: $1" >&2; exit 2 ;;
        *)
            [[ -z "$benchmark_host" ]] || { echo "Unexpected host/argument: $1" >&2; exit 2; }
            benchmark_host=$1; shift ;;
    esac
done
[[ "$benchmark_tag" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid isolated run tag" >&2; exit 2; }
benchmark_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
benchmark_python=${OMICLASS_PYTHON:-$(command -v python3)}
export PYTHONDONTWRITEBYTECODE=1
if [[ "$benchmark_list_tasks" == 1 ]]; then
    [[ -z "$benchmark_selected_task" && -z "$benchmark_selected_lane" && "$benchmark_mode" != execute ]] || {
        echo "--list-tasks cannot be combined with --task, --lane or --execute" >&2; exit 2;
    }
    case "$benchmark_host" in
        ''|knislab01|knislab03|knislab04) ;;
        *) echo "Unsupported benchmark host: $benchmark_host" >&2; exit 2 ;;
    esac
    [[ -x "$benchmark_python" ]] || { echo "Missing Python: $benchmark_python; set OMICLASS_PYTHON." >&2; exit 2; }
    "$benchmark_python" -B "$benchmark_root/tools/article_workflows.py" --list-tasks
    exit 0
fi
benchmark_tasks=()
if [[ -n "$benchmark_selected_task" ]]; then
    [[ -z "$benchmark_host" ]] || { echo "Single-task runs use --task WORKFLOW --lane cpu|gpu; omit HOST." >&2; exit 2; }
    [[ -n "$benchmark_selected_lane" ]] || { echo "--task requires --lane cpu or gpu" >&2; exit 2; }
    benchmark_lane=$benchmark_selected_lane
    benchmark_host=$(hostname -s)
    [[ -n "$benchmark_host" ]] || { echo "Cannot detect the local hostname" >&2; exit 2; }
    if [[ "$benchmark_lane" == cpu ]]; then
        benchmark_parallel=4; benchmark_within=50; benchmark_budget=50
    else
        benchmark_parallel=2; benchmark_within=8; benchmark_budget=16
    fi
else
    [[ -z "$benchmark_selected_lane" ]] || { echo "--lane requires --task; full-batch lanes are determined by HOST." >&2; exit 2; }
case "$benchmark_host" in
    knislab03)
        benchmark_lane=cpu
        benchmark_tasks=(aml/internal aml/tcga ball/internal ball/gse181157
            cll/internal cll/dkfz ucec/internal ucec/cptac covid/internal covid/gse156063)
        benchmark_parallel=4; benchmark_within=50; benchmark_budget=50
        ;;
    knislab04)
        benchmark_lane=cpu
        benchmark_tasks=(als/internal als/hiseq brca/internal brca/apollo
            ibd/internal ibd/ibdmdb heart/internal heart/gse116250)
        benchmark_parallel=4; benchmark_within=50; benchmark_budget=50
        ;;
    knislab01)
        benchmark_lane=gpu
        benchmark_tasks=(ball/internal brca/internal brca/apollo cll/internal
            als/internal als/hiseq ibd/internal ibd/ibdmdb ball/gse181157
            aml/internal aml/tcga ucec/internal ucec/cptac heart/internal
            heart/gse116250 covid/internal covid/gse156063)
        benchmark_parallel=2; benchmark_within=8; benchmark_budget=16
        ;;
    *) echo "Unsupported or missing benchmark host: $benchmark_host" >&2; benchmark_usage >&2; exit 2 ;;
esac
if [[ "$benchmark_mode" == execute ]]; then
    [[ "$(hostname -s)" == "$benchmark_host" ]] || {
        echo "Run only on $benchmark_host; no dataset controller started." >&2; exit 2;
    }
    [[ -x "$benchmark_python" ]] || { echo "Missing Python: $benchmark_python" >&2; exit 2; }
fi
fi
benchmark_scratch_host=${benchmark_host//[^a-zA-Z0-9_.-]/_}
benchmark_scratch_root="/tmp/omiclass-article-$benchmark_scratch_host-$benchmark_lane"
export OMICLASS_ARTIFACT_ROOT=${OMICLASS_ARTIFACT_ROOT:-$benchmark_root/full_runs/artifacts_v1}
if [[ "$benchmark_lane" == gpu && -n "$benchmark_selected_task" ]]; then
    # Preserve an explicit empty mask: do not enable a GPU the caller hid.
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
fi
if [[ -n "$benchmark_selected_task" ]]; then
    [[ -x "$benchmark_python" ]] || { echo "Missing Python: $benchmark_python; set OMICLASS_PYTHON." >&2; exit 2; }
    benchmark_selection_status=0
    benchmark_inspect_command=("$benchmark_python" -B "$benchmark_root/tools/article_workflows.py"
        --task "$benchmark_selected_task" --lane "$benchmark_lane" --run-tag "$benchmark_tag")
    if [[ "$benchmark_mode" == execute ]]; then
        benchmark_inspect_command+=(--execution-preflight --scratch-root "$benchmark_scratch_root")
    fi
    benchmark_selected_phase=$("${benchmark_inspect_command[@]}") || benchmark_selection_status=$?
    case "$benchmark_selection_status" in
        0|3) ;;
        *) exit "$benchmark_selection_status" ;;
    esac
    case "$benchmark_selected_phase" in
        training|prediction) ;;
        *) echo "Invalid workflow inspection response; no controller started." >&2; exit 2 ;;
    esac
    if [[ "$benchmark_prediction_requested" == 1 && "$benchmark_selected_phase" != prediction ]]; then
        echo "$benchmark_selected_task is a training workflow; omit --prediction." >&2
        exit 2
    fi
    if [[ "$benchmark_mode" == execute && "$benchmark_selection_status" == 3 ]]; then
        exit 3
    fi
    benchmark_phase=$benchmark_selected_phase
    benchmark_tasks=("$benchmark_selected_task")
elif [[ "$benchmark_phase" == prediction ]]; then
    [[ "$benchmark_host" != knislab03 ]] || {
        echo "Prediction commands are assigned to knislab04 (CPU) and knislab01 (GPU)." >&2; exit 2;
    }
    benchmark_tasks=(brca/scanb ibd/gse235236)
fi
if [[ "$benchmark_lane" == gpu && -z "$benchmark_selected_task" ]]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi
echo "Host=$benchmark_host phase=$benchmark_phase lane=$benchmark_lane tag=$benchmark_tag mode=$benchmark_mode"
if [[ -z "$benchmark_selected_task" ]]; then
    echo "Training excludes missing-input RA tasks; GPU also excludes incompatible cll/dkfz. Prediction leaves RA/PEAC pending."
fi
echo "Full configuration/reason inventory: $benchmark_root/docs/main_tree_integration_20261213T152603Z/blocked_configurations.tsv"
for benchmark_task in "${benchmark_tasks[@]}"; do
    benchmark_command=("$benchmark_python" -B "$benchmark_root/full_runs/$benchmark_task/run_$benchmark_lane.py"
        --seed 11 61 73 80 89 --task-jobs "$benchmark_parallel"
        --within-task-jobs "$benchmark_within" --cpu-budget "$benchmark_budget"
        --scratch-root "$benchmark_scratch_root"
        --run-tag "$benchmark_tag" --runnable-only)
    if [[ "$benchmark_mode" == plan ]]; then
        printf '%q ' "${benchmark_command[@]}"
        printf '\n'
    else
        echo "Starting $benchmark_task/$benchmark_lane on $benchmark_host with seeds11,61,73,80,89"
        "${benchmark_command[@]}"
    fi
done
