#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
device=${1:-cpu}
out=${2:-trial}
mode=()
if [[ ${3:-} == quick ]]; then mode=(--quick); fi
[[ ! -e "$out" ]] || { echo "Output already exists"; exit 2; }
py=${PYTHON:-python3}
"$py" -u hedge.py --device "$device" --out "$out" ${mode[@]+"${mode[@]}"}
"$py" -u stress.py "$out" --device "$device" ${mode[@]+"${mode[@]}"}
"$py" verify.py "$out"
"$py" render.py "$out"
