#!/usr/bin/env bash
set -euo pipefail

git submodule update --init --recursive
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build llama.cpp/build --config Release --target llama-server

echo "Built patched llama-server under llama.cpp/build"
