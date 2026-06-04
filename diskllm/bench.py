"""SSD bandwidth benchmark and sparse KV throughput estimator."""

import argparse
import mmap
import os
import random
import statistics
import time


TARGET_SEQ_READ_GBPS = 1.4
TARGET_RANDOM_READ_GBPS = 1.7
TARGET_LATENCY_US = 8.0
_SINK = 0


def estimate_sparse_toks(seq_read_gbps, layers=36, kv_heads=8, head_dim=128, window=2048, compute_ms=75.0):
    """Estimate token/s for Q8 sliding-window KV reads."""

    if seq_read_gbps <= 0:
        return 0.0
    kv_payload = window * kv_heads * head_dim * 2
    scale_payload = window * kv_heads * 4 * 2
    bytes_per_token = layers * (kv_payload + scale_payload)
    io_seconds = bytes_per_token / (seq_read_gbps * 1_000_000_000.0)
    total_seconds = io_seconds + (compute_ms / 1000.0)
    return 1.0 / total_seconds if total_seconds > 0 else 0.0


def sparse_bytes_per_token(layers=36, kv_heads=8, head_dim=128, window=2048):
    kv_payload = window * kv_heads * head_dim * 2
    scale_payload = window * kv_heads * 4 * 2
    return layers * (kv_payload + scale_payload)


def run_benchmark(path, size_mb=256, block_mb=4, random_block_kb=1024, random_reads=256,
                  latency_reads=1000, keep_file=False, layers=36, kv_heads=8,
                  head_dim=128, window=2048, compute_ms=75.0):
    """Run sequential read/write, random read, and latency checks."""

    size = max(1, int(size_mb)) * 1024 * 1024
    block_size = min(max(1, int(block_mb)) * 1024 * 1024, size)
    random_block_size = min(max(1, int(random_block_kb)) * 1024, size)
    latency_block_size = min(4096, size)
    bench_file = _benchmark_file(path)
    directory = os.path.dirname(bench_file)
    if directory:
        os.makedirs(directory, exist_ok=True)

    try:
        with open(bench_file, "w+b") as handle:
            handle.truncate(size)
            with mmap.mmap(handle.fileno(), size) as mm:
                write_gbps = _sequential_write(mm, size, block_size)
                seq_read_gbps = _sequential_read(mm, size, block_size)
                random_read_gbps = _random_read(mm, size, random_block_size, random_reads)
                latency_us = _random_latency(mm, size, latency_block_size, latency_reads)
    finally:
        if not keep_file:
            try:
                os.remove(bench_file)
            except OSError:
                pass

    toks = estimate_sparse_toks(seq_read_gbps, layers, kv_heads, head_dim, window, compute_ms)
    bytes_per_token = sparse_bytes_per_token(layers, kv_heads, head_dim, window)
    return {
        "path": os.path.abspath(path),
        "bench_file": bench_file,
        "size_mb": size / (1024 * 1024),
        "seq_write_gbps": write_gbps,
        "seq_read_gbps": seq_read_gbps,
        "random_read_gbps": random_read_gbps,
        "latency_us": latency_us,
        "sparse_tok_s": toks,
        "sparse_bytes_per_token": bytes_per_token,
        "layers": layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "window": window,
        "compute_ms": compute_ms,
    }


def format_results(results):
    sparse_mb = results["sparse_bytes_per_token"] / (1024 * 1024)
    lines = [
        "diskllm SSD benchmark",
        "path: %s" % results["path"],
        "size: %.1f MiB" % results["size_mb"],
        "sequential write: %.2f GB/s" % results["seq_write_gbps"],
        "sequential read:  %.2f GB/s  target %.2f GB/s" % (results["seq_read_gbps"], TARGET_SEQ_READ_GBPS),
        "random read:      %.2f GB/s  target %.2f GB/s" % (results["random_read_gbps"], TARGET_RANDOM_READ_GBPS),
        "random latency:   %.1f us    target %.1f us" % (results["latency_us"], TARGET_LATENCY_US),
        "sparse KV/token:  %.1f MiB (%d layers, %d kv heads, head_dim %d, window %d)" % (
            sparse_mb,
            results["layers"],
            results["kv_heads"],
            results["head_dim"],
            results["window"],
        ),
        "estimated sparse tok/s: %.2f (includes %.1f ms compute budget)" % (
            results["sparse_tok_s"],
            results["compute_ms"],
        ),
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark SSD bandwidth for diskllm")
    parser.add_argument("--path", required=True, help="SSD directory or temporary benchmark file path")
    parser.add_argument("--size-mb", type=int, default=256, help="benchmark file size in MiB")
    parser.add_argument("--block-mb", type=int, default=4, help="sequential IO block size in MiB")
    parser.add_argument("--random-block-kb", type=int, default=1024, help="random read block size in KiB")
    parser.add_argument("--random-reads", type=int, default=256, help="random read operations")
    parser.add_argument("--latency-reads", type=int, default=1000, help="4 KiB random latency operations")
    parser.add_argument("--keep-file", action="store_true", help="do not remove benchmark file")
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--compute-ms", type=float, default=75.0)
    args = parser.parse_args(argv)
    results = run_benchmark(**vars(args))
    print(format_results(results))


def _benchmark_file(path):
    absolute = os.path.abspath(path)
    if os.path.isdir(absolute):
        return os.path.join(absolute, "diskllm_bench.tmp")
    if absolute.endswith(os.sep):
        return os.path.join(absolute, "diskllm_bench.tmp")
    basename = os.path.basename(absolute)
    if "." not in basename:
        return os.path.join(absolute, "diskllm_bench.tmp")
    return absolute


def _sequential_write(mm, size, block_size):
    block = _pattern_block(block_size)
    start = time.perf_counter()
    mm.seek(0)
    remaining = size
    while remaining > 0:
        chunk = block if remaining >= block_size else block[:remaining]
        mm.write(chunk)
        remaining -= len(chunk)
    mm.flush()
    elapsed = max(time.perf_counter() - start, 1e-9)
    return size / elapsed / 1_000_000_000.0


def _sequential_read(mm, size, block_size):
    checksum = 0
    start = time.perf_counter()
    mm.seek(0)
    remaining = size
    while remaining > 0:
        chunk = mm.read(min(block_size, remaining))
        if chunk:
            checksum ^= chunk[0]
        remaining -= len(chunk)
    elapsed = max(time.perf_counter() - start, 1e-9)
    _consume(checksum)
    return size / elapsed / 1_000_000_000.0


def _random_read(mm, size, block_size, reads):
    if reads <= 0:
        return 0.0
    max_offset = max(0, size - block_size)
    offsets = [random.randrange(0, max_offset + 1) if max_offset else 0 for _ in range(reads)]
    checksum = 0
    start = time.perf_counter()
    for offset in offsets:
        mm.seek(offset)
        chunk = mm.read(block_size)
        if chunk:
            checksum ^= chunk[-1]
    elapsed = max(time.perf_counter() - start, 1e-9)
    _consume(checksum)
    return (block_size * reads) / elapsed / 1_000_000_000.0


def _random_latency(mm, size, block_size, reads):
    if reads <= 0:
        return 0.0
    max_offset = max(0, size - block_size)
    samples = []
    checksum = 0
    for _ in range(reads):
        offset = random.randrange(0, max_offset + 1) if max_offset else 0
        start = time.perf_counter_ns()
        mm.seek(offset)
        chunk = mm.read(block_size)
        end = time.perf_counter_ns()
        if chunk:
            checksum ^= chunk[0]
        samples.append((end - start) / 1000.0)
    _consume(checksum)
    return statistics.median(samples)


def _pattern_block(size):
    base = bytearray(1024 * 1024)
    for index in range(len(base)):
        base[index] = index % 251
    repeats = (size + len(base) - 1) // len(base)
    return bytes(base * repeats)[:size]


def _consume(value):
    global _SINK
    _SINK ^= int(value)


if __name__ == "__main__":
    main()
