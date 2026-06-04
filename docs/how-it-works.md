# How DiskLLM Works

DiskLLM moves the largest long-context allocation from private RAM to SSD-backed memory maps.

## Problem

Model weights can be memory-mapped by llama.cpp, but the KV cache normally grows in RAM with context length. For long prompts, the KV cache becomes the limiting allocation. A 7B model at 256K context can require roughly 14.9GB of private RAM in stock llama.cpp.

## SSD KV Backend

The patched llama.cpp fork adds `--kv-backend ssd`. When enabled, the KV cache is allocated as a CPU-addressable `mmap` file under `~/.diskllm/kv_cache` instead of a normal private heap allocation.

DiskLLM starts the server with:

```text
-ngl 0
--kv-backend ssd
--kv-path ~/.diskllm/kv_cache
--kv-window 2048
--host 0.0.0.0
--port 8080
--no-repack
```

The patched backend is wired through the llama.cpp KV paths used by dense attention, sliding-window attention, hybrid attention, and iSWA.

## Active Window

`--kv-window 2048` keeps attention focused on a bounded active window while the full context capacity is represented by the mapped file. The OS handles paging. This reduces private RAM because cold KV pages are backed by SSD rather than committed process memory.

## Persistent Sessions

When a session name is provided, DiskLLM also passes:

```text
--slot-save-path ~/.diskllm/sessions
```

DiskLLM then calls llama-server slot APIs:

```text
POST /slots/<id>?action=save
POST /slots/<id>?action=restore
```

Session files are written as `~/.diskllm/sessions/<name>.mmap`. Reusing the same session name restores the saved slot context before serving new requests.

## CLI Flow

1. `diskllm pull MODEL` downloads a GGUF file into `~/.diskllm/models`.
2. `diskllm run MODEL` resolves or copies the patched `llama-server` binary into `~/.diskllm/bin`.
3. DiskLLM starts the server with SSD KV flags and exposes `http://127.0.0.1:8080/v1`.
4. `diskllm chat MODEL` uses the same OpenAI-compatible API used by external clients.

## Current Limitations

- Windows is the primary supported platform today.
- Linux support is planned but not validated end-to-end yet.
- The SSD KV backend is currently an `mmap` prototype. CPU attention still accesses mapped pages as memory.
- Throughput depends heavily on SSD bandwidth, OS paging behavior, context length, and model architecture.
