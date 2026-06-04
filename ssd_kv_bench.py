"""
SSD KV Cache Simulation Benchmark
----------------------------------
Simulates what a real KV cache on SSD would look like for LLM inference.
Tests sequential write, sequential read, and random read patterns.

Usage:
    python ssd_kv_bench.py
    python ssd_kv_bench.py --path D:/kv_bench  # custom SSD path
    python ssd_kv_bench.py --model 10b          # simulate 10B model
"""

import os
import time
import mmap
import struct
import random
import argparse
import tempfile
import statistics

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_PRESETS = {
    "3b":  dict(layers=28, kv_heads=4,  head_dim=128),   # Qwen2.5 3B GQA
    "4b":  dict(layers=32, kv_heads=8,  head_dim=128),   # Phi-3.5 mini
    "7b":  dict(layers=32, kv_heads=8,  head_dim=128),   # Mistral 7B GQA
    "10b": dict(layers=40, kv_heads=8,  head_dim=128),   # Qwen2.5 10B GQA
    "70b": dict(layers=80, kv_heads=8,  head_dim=128),   # Llama 70B GQA
}

CONTEXT_SIZES = [4096, 16384, 65536, 131072, 262144]
BYTES_PER_ELEMENT = 2  # fp16; use 1 for int8 (Q8 KV)

# ── Helpers ───────────────────────────────────────────────────────────────────

def kv_cache_size(layers, kv_heads, head_dim, ctx_len, dtype_bytes=2):
    """KV cache size in bytes: 2 (K+V) × layers × heads × head_dim × ctx × dtype"""
    return 2 * layers * kv_heads * head_dim * ctx_len * dtype_bytes

def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024

def bar(label, value, max_value, width=30):
    filled = int(width * value / max_value) if max_value > 0 else 0
    return f"{label:<25} [{'█' * filled}{'░' * (width - filled)}] {value:.2f} GB/s"

# ── Benchmarks ────────────────────────────────────────────────────────────────

def bench_sequential_write(path, size_bytes, chunk_size=4 * 1024 * 1024):
    """Simulate prefill: writing KV cache sequentially to SSD."""
    data = os.urandom(chunk_size)
    written = 0
    start = time.perf_counter()
    with open(path, "wb") as f:
        while written < size_bytes:
            to_write = min(chunk_size, size_bytes - written)
            f.write(data[:to_write])
            written += to_write
        f.flush()
        os.fsync(f.fileno())
    elapsed = time.perf_counter() - start
    return written / elapsed / (1024 ** 3)  # GB/s


def bench_sequential_read(path, size_bytes, chunk_size=4 * 1024 * 1024):
    """Simulate loading KV cache back: sequential read."""
    read = 0
    start = time.perf_counter()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            read += len(chunk)
    elapsed = time.perf_counter() - start
    return read / elapsed / (1024 ** 3)


def bench_mmap_sequential(path, size_bytes, chunk_size=4 * 1024 * 1024):
    """mmap sequential read — simulates llama.cpp --mmap behavior."""
    read = 0
    start = time.perf_counter()
    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            offset = 0
            while offset < size_bytes:
                to_read = min(chunk_size, size_bytes - offset)
                _ = mm[offset:offset + to_read]
                read += to_read
                offset += to_read
    elapsed = time.perf_counter() - start
    return read / elapsed / (1024 ** 3)


def bench_random_read(path, size_bytes, n_reads=2000, page_size=16 * 1024):
    """
    Simulate attention: random page reads across the KV cache.
    page_size=16KB matches NAND page granularity.
    n_reads simulates attention over ~2000 tokens.
    """
    max_offset = max(0, size_bytes - page_size)
    offsets = [random.randint(0, max_offset) & ~(page_size - 1)
               for _ in range(n_reads)]
    latencies = []

    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for offset in offsets:
                t0 = time.perf_counter()
                _ = mm[offset:offset + page_size]
                latencies.append((time.perf_counter() - t0) * 1e6)  # μs

    total_bytes = n_reads * page_size
    total_time = sum(latencies) / 1e6
    throughput = total_bytes / total_time / (1024 ** 3)
    return throughput, statistics.median(latencies), statistics.mean(latencies)


def bench_prefetch_simulation(path, size_bytes,
                               chunk_size=4 * 1024 * 1024,
                               compute_ratio=0.6):
    """
    Simulate prefetch overlap: while 'computing' layer N,
    reading layer N+1 in background.
    compute_ratio: fraction of I/O time spent computing (hidden latency).
    Models what async prefetch would achieve.
    """
    import threading

    results = []
    lock = threading.Lock()

    def reader(offset, length):
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(length)
        with lock:
            results.append(len(data))

    chunks = []
    offset = 0
    while offset < size_bytes:
        length = min(chunk_size, size_bytes - offset)
        chunks.append((offset, length))
        offset += length

    start = time.perf_counter()
    threads = []
    for i, (off, length) in enumerate(chunks):
        t = threading.Thread(target=reader, args=(off, length))
        t.start()
        threads.append(t)
        # simulate compute overlapping with I/O
        time.sleep(chunk_size / (1024 ** 3) * compute_ratio * 0.1)

    for t in threads:
        t.join()
    elapsed = time.perf_counter() - start

    total = sum(results)
    return total / elapsed / (1024 ** 3)


# ── Token Speed Estimator ─────────────────────────────────────────────────────

def estimate_tok_per_sec(seq_read_gbps, rand_read_gbps,
                          layers, kv_heads, head_dim,
                          ctx_len, dtype_bytes=2):
    """
    Rough tok/s estimate.
    Per token: need to read full KV cache once (dense attention).
    Sparse attention would reduce this by ~10x.
    """
    kv_per_token = 2 * kv_heads * head_dim * dtype_bytes  # one token's KV
    full_kv = kv_cache_size(layers, kv_heads, head_dim, ctx_len, dtype_bytes)

    # dense: read entire KV cache per token
    dense_tok_s = seq_read_gbps * (1024 ** 3) / full_kv

    # sparse (sliding window 2048): only read recent 2048 tokens
    sparse_kv = kv_cache_size(layers, kv_heads, head_dim, 2048, dtype_bytes)
    sparse_tok_s = seq_read_gbps * (1024 ** 3) / sparse_kv

    return dense_tok_s, sparse_tok_s


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=None,
                        help="Directory to write benchmark files (default: temp)")
    parser.add_argument("--model", default="4b",
                        choices=MODEL_PRESETS.keys(),
                        help="Model size preset")
    parser.add_argument("--ctx", default=65536, type=int,
                        help="Context length to simulate")
    parser.add_argument("--bench-size", default=512, type=int,
                        help="Benchmark file size in MB (default: 512)")
    args = parser.parse_args()

    model = MODEL_PRESETS[args.model]
    layers, kv_heads, head_dim = model["layers"], model["kv_heads"], model["head_dim"]

    bench_dir = args.path or tempfile.gettempdir()
    bench_file = os.path.join(bench_dir, "_ssd_kv_bench.bin")
    bench_size = args.bench_size * 1024 * 1024  # MB → bytes

    print("\n" + "═" * 60)
    print("  SSD KV Cache Benchmark")
    print("═" * 60)
    print(f"  Benchmark file : {bench_file}")
    print(f"  Bench size     : {human(bench_size)}")
    print(f"  Model preset   : {args.model} ({layers}L, {kv_heads} KV heads)")
    print(f"  Context        : {args.ctx:,} tokens")

    kv_size = kv_cache_size(layers, kv_heads, head_dim, args.ctx)
    print(f"  KV cache size  : {human(kv_size)} (fp16)")
    print(f"  KV cache (Q8)  : {human(kv_size // 2)}")
    print(f"  KV cache (Q4)  : {human(kv_size // 4)}")
    print("═" * 60)

    results = {}

    # 1. Sequential Write
    print("\n[1/5] Sequential Write (simulating prefill)...")
    results["seq_write"] = bench_sequential_write(bench_file, bench_size)
    print(f"      {results['seq_write']:.2f} GB/s")

    # 2. Sequential Read
    print("[2/5] Sequential Read (loading KV cache)...")
    results["seq_read"] = bench_sequential_read(bench_file, bench_size)
    print(f"      {results['seq_read']:.2f} GB/s")

    # 3. mmap Read
    print("[3/5] mmap Sequential Read (llama.cpp --mmap style)...")
    results["mmap_read"] = bench_mmap_sequential(bench_file, bench_size)
    print(f"      {results['mmap_read']:.2f} GB/s")

    # 4. Random Read
    print("[4/5] Random Read (attention simulation, 2000 page reads)...")
    r_tput, r_median, r_mean = bench_random_read(bench_file, bench_size)
    results["rand_read"] = r_tput
    results["rand_latency_median"] = r_median
    results["rand_latency_mean"] = r_mean
    print(f"      {r_tput:.2f} GB/s  |  median latency: {r_median:.1f} μs")

    # 5. Prefetch Simulation
    print("[5/5] Prefetch Overlap Simulation...")
    results["prefetch"] = bench_prefetch_simulation(bench_file, bench_size)
    print(f"      {results['prefetch']:.2f} GB/s (estimated with compute overlap)")

    # ── Results ───────────────────────────────────────────────────────────────
    max_bw = max(results["seq_write"], results["seq_read"],
                 results["mmap_read"], results["prefetch"])

    print("\n" + "═" * 60)
    print("  RESULTS")
    print("═" * 60)
    print(bar("Seq Write (prefill)", results["seq_write"], max_bw))
    print(bar("Seq Read  (load KV)", results["seq_read"], max_bw))
    print(bar("mmap Read", results["mmap_read"], max_bw))
    print(bar("Random Read (attn)", results["rand_read"], max_bw))
    print(bar("Prefetch Overlap", results["prefetch"], max_bw))

    # ── Token Speed Estimates ─────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  TOKEN SPEED ESTIMATES")
    print("═" * 60)

    for ctx in CONTEXT_SIZES:
        dense, sparse = estimate_tok_per_sec(
            results["seq_read"], results["rand_read"],
            layers, kv_heads, head_dim, ctx
        )
        kv = human(kv_cache_size(layers, kv_heads, head_dim, ctx))
        print(f"  ctx={ctx//1024:>4}K  KV={kv:<10}  "
              f"dense={dense:>5.1f} tok/s  "
              f"sparse={sparse:>6.1f} tok/s")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  VERDICT")
    print("═" * 60)

    seq = results["seq_read"]
    rand = results["rand_read"]
    lat = results["rand_latency_median"]

    if seq >= 5.0:
        tier = "Gen4/Gen5 NVMe ✅ — excellent for SSD inference"
    elif seq >= 2.5:
        tier = "Gen3 NVMe ✅ — viable for SSD inference"
    elif seq >= 1.0:
        tier = "SATA SSD ⚠️  — marginal, small models only"
    else:
        tier = "HDD ❌ — not viable"

    print(f"  Drive tier     : {tier}")
    print(f"  Random latency : {lat:.1f} μs  "
          f"({'good' if lat < 200 else 'high — random access will hurt'})")

    dense_65k, sparse_65k = estimate_tok_per_sec(
        seq, rand, layers, kv_heads, head_dim, 65536
    )
    print(f"  {args.model} @ 64K ctx  : ~{dense_65k:.1f} tok/s dense, "
          f"~{sparse_65k:.1f} tok/s sparse")
    print(f"  Verdict        : "
          f"{'viable for local LLM ✅' if dense_65k >= 1.0 else 'too slow for interactive use ❌'}")

    print("═" * 60)

    # cleanup
    try:
        os.remove(bench_file)
    except Exception:
        pass

    print("\nDone. Share these numbers — this is your hardware baseline.\n")


if __name__ == "__main__":
    main()