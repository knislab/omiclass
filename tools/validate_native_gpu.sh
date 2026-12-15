#!/usr/bin/env bash
set -euo pipefail
omiclass_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to the GPU(s) allocated for this validation.' >&2
    exit 2
fi
omiclass_python=python3
omiclass_arguments=("$@")
for ((omiclass_index=0; omiclass_index<${#omiclass_arguments[@]}; omiclass_index++)); do
    if [[ ${omiclass_arguments[omiclass_index]} == --python ]] &&
       ((omiclass_index+1<${#omiclass_arguments[@]})); then
        omiclass_python=${omiclass_arguments[omiclass_index+1]}
    elif [[ ${omiclass_arguments[omiclass_index]} == --python=* ]]; then
        omiclass_python=${omiclass_arguments[omiclass_index]#--python=}
    fi
done
exec "$omiclass_python" -I -B "$omiclass_source/tools/validate_native.py" --gpu "$@"
