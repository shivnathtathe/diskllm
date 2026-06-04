# Changelog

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
