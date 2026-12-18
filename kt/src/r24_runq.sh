#!/bin/bash
# Usage: bash src/r24_runq.sh <script> <jobs file> <parallel workers>   (env NT=1)
cd "$(dirname "$0")/.."
export NT=1 PYTHONPATH="$PWD/src"
xargs -P "${3:-1}" -L 1 python3 "src/$1" < "$2"
