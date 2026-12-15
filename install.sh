#!/usr/bin/env bash
set -euo pipefail
omiclass_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 -I -B "$omiclass_source/tools/install_native.py" "$@"
