from diskllm.bench import estimate_sparse_toks, format_results, run_benchmark, sparse_bytes_per_token


def test_sparse_estimator_returns_positive_value():
    toks = estimate_sparse_toks(seq_read_gbps=3.98, layers=32, kv_heads=8, head_dim=128, window=2048)
    assert toks > 0
    assert sparse_bytes_per_token(layers=32, kv_heads=8, head_dim=128, window=2048) > 0


def test_run_benchmark_small_file(tmp_path):
    results = run_benchmark(
        path=str(tmp_path),
        size_mb=1,
        block_mb=1,
        random_block_kb=4,
        random_reads=4,
        latency_reads=4,
    )
    assert results["size_mb"] == 1
    assert results["seq_read_gbps"] > 0
    assert "estimated sparse tok/s" in format_results(results)
