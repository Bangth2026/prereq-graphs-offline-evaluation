#!/bin/bash
# Usage: bash src/r25_runq.sh <jobs file> <parallel workers>   (env NT=1). Each line: <script in src/> <arguments>
cd "$(dirname "$0")/.."
export NT=1 PYTHONPATH="$PWD/src"
xargs -P "${2:-1}" -L 1 bash -c 'python3 "src/$0" "$@"' < "$1"
