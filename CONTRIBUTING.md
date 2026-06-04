# Contributing

Thanks for helping improve DiskLLM.

## Development Setup

```bash
git clone --recursive https://github.com/diskllm/diskllm.git
cd diskllm
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows, use `scripts/install.ps1`. On Linux or macOS, use `scripts/install.sh`.

## Guidelines

- Keep patches small and focused.
- Include tests for Python CLI and storage changes.
- Include benchmark numbers for runtime, llama.cpp, or KV-cache changes.
- Do not commit downloaded GGUF models, `.mmap` files, logs, or generated build artifacts.
- For llama.cpp changes, commit them in the `llama.cpp` submodule and then update the root submodule pointer.

## Benchmarks

Run the SSD benchmark:

```bash
diskllm bench --bench-size 512
```

For real inference benchmark changes, include model, quant, context length, prompt length, private RAM, working set, tok/s, CPU, RAM, SSD, and OS.

## Pull Requests

Before opening a pull request:

```bash
python -m compileall diskllm examples tests
pytest
```

Describe what changed, why it changed, and what validation was run.
