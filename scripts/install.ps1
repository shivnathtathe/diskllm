$ErrorActionPreference = "Stop"

python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -e ".[dev,examples]"

Write-Host "DiskLLM installed. Build patched llama.cpp with scripts/build_llama.sh or CMake on Windows."
