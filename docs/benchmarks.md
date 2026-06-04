# Benchmarks

## RAM Usage: DiskLLM vs Stock llama.cpp

| Model | Context | Stock RAM | DiskLLM RAM | Reduction | tok/s |
|-------|---------|-----------|-------------|-----------|-------|
| Qwen2.5 3B | 65K | ~2,000 MB | ~200 MB | 10x | 8.9 |
| Qwen2.5 7B | 65K | ~6,000 MB | 258 MB | 23x | 4.5 |
| Qwen2.5 7B | 256K | 14,900 MB | 258 MB | **57x** | 2.5 |
| LFM2.5 8B | 128K | 1,845 MB | 172 MB | 10.7x | 10.0 |
| Qwen2.5 14B | 65K | ~10,000 MB | 289 MB | 34x | 1.7 |
| Qwen2.5 32B | 65K | ~20,000 MB | 424 MB | 47x | 0.1 |

## Key Numbers

| Metric | Value |
|--------|-------|
| Max RAM reduction | **57x** (256K context) |
| Min private RAM | **172 MB** (LFM2.5 8B) |
| Best tok/s | **10.0** (LFM2.5 8B) |
| Largest model run | **32B** on 2.5GB free RAM |
| KV cache on SSD | **112 MB** (vs GBs in RAM) |
| Session file size | **7.33 MB** (persists across restarts) |

## Session Restore Smoke Test

| Step | Result |
|------|--------|
| Pull | `diskllm pull qwen2.5:7b` downloaded `Qwen2.5-7B-Instruct-Q4_K_M.gguf` |
| First headless startup | Healthy server, PID `4908` |
| First private RAM | 258.17 MB |
| First chat request | 16.75s elapsed |
| First prompt processing | 35 tokens at 19.68 tok/s |
| First generation | 100 tokens at 6.76 tok/s |
| Session save | 134 tokens, 7.33 MB session file |
| Restart plus restore | 3.46s to healthy plus restored session |
| Restored private RAM | 258.45 MB |
| Restored chat request | 14.38s elapsed |
| Restored prompt cache | 34 cached prompt tokens |
| Restored generation | 100 tokens at 7.13 tok/s |

## Hardware Used For Testing

| Spec | Value |
|------|-------|
| CPU | Intel i5-12450H |
| RAM | 16GB DDR4 |
| SSD | NVMe (seq read 3.98 GB/s) |
| GPU | None (CPU only) |
| OS | Windows 11 |

## Notes

- RAM numbers are private memory where available. Working set can include memory-mapped model and KV pages that are file-backed by the OS.
- Qwen2.5 7B accepts `--ctx 65536`, but llama.cpp caps slot context to the model training context of 32768 tokens.
- The patched SSD KV backend still dereferences CPU-addressable mapped memory. The current win is private RAM reduction; future work focuses on prefetching and page-locality optimization.
