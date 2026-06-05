# Changelog

## [0.1.2] - 2026-06-05
### Added
- Linux x64 support (WSL tested)
- Platform auto-detection (Windows/Linux)
- WSL-friendly Ollama model detection
- Linux binary: `llama-server-linux-x64`

### Performance
- Linux bench: 9.77 GB/s sequential read
- Linux bench: 12.03 GB/s random read
- Estimated 11.0 tok/s on Linux NVMe
- 2.5x faster than Windows on same hardware

## [0.1.1] - 2026-06-04
### Added
- Ollama-backed `diskllm pull` source with `--source ollama`
- Default `diskllm pull` source order: Ollama first, HuggingFace fallback
- Ollama manifest/blob import into `~/.diskllm/models`
- Updated architecture diagram for README and docs

### Changed
- PyPI package now points first-run Windows binary downloads at the v0.1.1 GitHub release asset

## [0.1.0] - 2026-06-04
### Added
- --kv-backend ssd flag for llama.cpp
- SSD-native KV cache for dense/SWA/hybrid/iSWA architectures
- 55x RAM reduction at 256K context (14.9GB → 258MB)
- diskllm CLI: pull/run/chat/bench/list/rm/sessions
- Persistent KV sessions across restarts
- Universal HuggingFace model support
- OpenAI-compatible API server
- Headless mode (no popup window)
