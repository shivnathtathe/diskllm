#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,examples]"

echo "DiskLLM installed. Build llama.cpp with: scripts/build_llama.sh"
