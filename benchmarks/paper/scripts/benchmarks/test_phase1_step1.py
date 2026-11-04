import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

import benchmarks.phase1_step1 as harness
from benchmarks.phase1_step1 import (
    BenchmarkConfig,
    allocated_file_size,
    build_server_command,
    main,
    quality_passes,
    request_completion,
    run_configuration,
    stop_server,
    summarize_samples,
    update_results,
    wait_for_health,
)


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        if isinstance(self.payload, bytes):
            return self.payload
        return json.dumps(self.payload).encode("utf-8")


def make_config(tmp_path, *, context=65536, port=8081, repack=False, repetitions=5):
    server = tmp_path / "llama-server.exe"
    model = tmp_path / "model.gguf"
    server.touch()
    model.touch()
    return BenchmarkConfig(
        server=server,
        model=model,
        runtime_dir=tmp_path / "runtime",
        context=context,
        port=port,
        repack=repack,
        repetitions=repetitions,
        max_tokens=8,
    )


def test_summarize_samples_uses_median_and_keeps_raw_samples():
    result = summarize_samples([4.0, 6.0, 5.0, 100.0, 5.5])
    assert result["median"] == 5.5
    assert result["minimum"] == 4.0
    assert result["maximum"] == 100.0
    assert result["samples"] == [4.0, 6.0, 5.0, 100.0, 5.5]


def test_quality_passes_rejects_missing_terms_and_repetition():
    prompts = [{"id": "factual", "must_contain_any": ["scattering"]}]
    ok, notes = quality_passes(
        [{"id": "factual", "content": "blue blue blue blue"}], prompts
    )
    assert not ok
    assert "factual" in notes


def test_quality_passes_rejects_configured_prompt_without_response():
    prompts = [
        {"id": "factual", "must_contain_any": ["scatter"]},
        {"id": "code", "must_contain_any": ["def add"]},
    ]
    ok, notes = quality_passes(
        [{"id": "factual", "content": "Rayleigh scattering"}], prompts
    )
    assert not ok
    assert notes == "failed prompts: code"


def test_update_results_preserves_other_steps(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"baseline": {"notes": "keep"}}), encoding="utf-8")
    update_results(path, "step1_repack", {"tok_s_65k": 7.0})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["baseline"]["notes"] == "keep"
    assert saved["step1_repack"]["tok_s_65k"] == 7.0
    assert list(tmp_path.glob("tmp*")) == []


@pytest.mark.parametrize("failure_stage", ["serialize", "replace"])
def test_update_results_removes_temporary_file_after_atomic_write_failure(
    tmp_path, monkeypatch, failure_stage
):
    path = tmp_path / "results.json"
    original = '{"baseline": {"notes": "keep"}}'
    path.write_text(original, encoding="utf-8")

    if failure_stage == "serialize":
        monkeypatch.setattr(
            harness.json,
            "dump",
            lambda *args, **kwargs: (_ for _ in ()).throw(TypeError("not serializable")),
        )
    else:
        monkeypatch.setattr(
            harness.Path,
            "replace",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("replace failed")),
        )

    value = object() if failure_stage == "serialize" else "serializable"
    with pytest.raises((TypeError, OSError), match="serializable|replace failed"):
        update_results(path, "step1_repack", {"value": value})

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [path]


def test_build_server_command_disables_repack_only_for_baseline(tmp_path):
    baseline = build_server_command(make_config(tmp_path, repack=False))
    repack = build_server_command(make_config(tmp_path, repack=True))
    assert baseline[-1] == "--no-repack"
    assert "--no-repack" not in repack
    assert baseline[baseline.index("-c") + 1] == "65536"
    assert baseline[baseline.index("--port") + 1] == "8081"


def test_benchmark_config_rejects_fewer_than_five_repetitions(tmp_path):
    with pytest.raises(ValueError, match="repetitions must be at least 5"):
        make_config(tmp_path, repetitions=4)


def test_request_completion_uses_native_deterministic_contract(monkeypatch):
    captured = {}

    def urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "content": "Rayleigh scattering",
                "timings": {
                    "prompt_n": 8,
                    "prompt_per_second": 2.5,
                    "predicted_n": 4,
                    "predicted_per_second": 1.25,
                },
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    result = request_completion(9090, "Why is the sky blue?", 32)
    assert captured == {
        "url": "http://127.0.0.1:9090/completion",
        "payload": {
            "prompt": "Why is the sky blue?",
            "n_predict": 32,
            "temperature": 0,
            "seed": 1234,
            "cache_prompt": False,
        },
        "timeout": 600,
    }
    assert result["content"] == "Rayleigh scattering"
    assert result["timings"]["predicted_per_second"] == 1.25


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0x80000000, 1, 0x180000000),
        (0xFFFFFFFF, 2, 0x2FFFFFFFF),
    ],
)
def test_allocated_file_size_preserves_unsigned_low_dword_boundaries(
    tmp_path, monkeypatch, low, high, expected
):
    calls = []
    last_error = 99

    class Function:
        argtypes = None
        restype = None

        def __call__(self, path, high_pointer):
            assert last_error == 0
            assert path == str(tmp_path / "kv.mmap")
            high_pointer._obj.value = high
            return low if self.restype is harness.ctypes.c_uint32 else harness.ctypes.c_int32(low).value

    function = Function()

    class Kernel32:
        GetCompressedFileSizeW = function

    def load_library(name, *, use_last_error):
        calls.append((name, use_last_error))
        return Kernel32()

    def set_last_error(value):
        nonlocal last_error
        last_error = value

    monkeypatch.setattr(harness.ctypes, "WinDLL", load_library, raising=False)
    monkeypatch.setattr(harness.ctypes, "set_last_error", set_last_error, raising=False)
    monkeypatch.setattr(harness.ctypes, "get_last_error", lambda: last_error, raising=False)

    assert allocated_file_size(tmp_path / "kv.mmap") == expected
    assert calls == [("kernel32", True)]
    assert function.argtypes == [
        harness.ctypes.c_wchar_p,
        harness.ctypes.POINTER(harness.ctypes.c_uint32),
    ]
    assert function.restype is harness.ctypes.c_uint32


def test_allocated_file_size_raises_the_preserved_win32_error(tmp_path, monkeypatch):
    last_error = 99

    class Function:
        def __call__(self, path, high_pointer):
            nonlocal last_error
            assert last_error == 0
            last_error = 5
            return 0xFFFFFFFF

    class Kernel32:
        GetCompressedFileSizeW = Function()

    def set_last_error(value):
        nonlocal last_error
        last_error = value

    monkeypatch.setattr(
        harness.ctypes,
        "WinDLL",
        lambda name, use_last_error: Kernel32(),
        raising=False,
    )
    monkeypatch.setattr(harness.ctypes, "set_last_error", set_last_error, raising=False)
    monkeypatch.setattr(harness.ctypes, "get_last_error", lambda: last_error, raising=False)
    monkeypatch.setattr(
        harness.ctypes,
        "WinError",
        lambda code: OSError(code, "Access is denied"),
        raising=False,
    )

    with pytest.raises(OSError) as error:
        allocated_file_size(tmp_path / "kv.mmap")
    assert error.value.errno == 5


def test_wait_for_health_checks_child_exit_before_any_http_request(monkeypatch):
    class Process:
        returncode = 9

        def poll(self):
            return self.returncode

    http_requests = []
    monkeypatch.setattr(
        harness.urllib.request,
        "urlopen",
        lambda *args, **kwargs: http_requests.append((args, kwargs)),
    )

    with pytest.raises(RuntimeError, match="llama-server exited with code 9"):
        wait_for_health(Process(), 8081, timeout=1)
    assert http_requests == []


@pytest.mark.parametrize("failure_stage", ["readiness", "completion", "memory"])
def test_run_configuration_stops_its_child_when_a_benchmark_stage_fails(
    tmp_path, monkeypatch, failure_stage
):
    config = make_config(tmp_path)
    prompts = [{"id": "factual", "prompt": "why", "must_contain_any": ["scatter"]}]

    class Process:
        pid = 42
        returncode = None

        def __init__(self):
            self.actions = []

        def poll(self):
            return self.returncode

        def terminate(self):
            self.actions.append("terminate")

        def wait(self, timeout):
            self.actions.append(("wait", timeout))
            self.returncode = 0

    process = Process()

    def fail_at(stage):
        if failure_stage == stage:
            raise RuntimeError(f"{stage} failed")

    monkeypatch.setattr(
        harness.urllib.request,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(urllib.error.URLError("closed")),
    )
    monkeypatch.setattr(harness.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(harness, "wait_for_health", lambda child, port: fail_at("readiness"))
    monkeypatch.setattr(
        harness,
        "request_completion",
        lambda port, prompt, max_tokens: fail_at("completion")
        or {
            "content": "scatter",
            "timings": {
                "prompt_n": 2,
                "prompt_per_second": 4.0,
                "predicted_n": 1,
                "predicted_per_second": 3.0,
            },
        },
    )
    monkeypatch.setattr(
        harness,
        "windows_process_memory_mb",
        lambda pid: fail_at("memory")
        or {"private_mb": 12.0, "working_set_mb": 10.0},
    )

    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        run_configuration(config, prompts)
    assert process.actions == ["terminate", ("wait", 10)]


def test_run_configuration_records_health_readiness_startup_seconds(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    prompts = [{"id": "factual", "prompt": "why", "must_contain_any": ["scatter"]}]

    class Process:
        pid = 42

        def poll(self):
            return 0

    monkeypatch.setattr(
        "benchmarks.phase1_step1.urllib.request.urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(urllib.error.URLError("closed")),
    )
    monkeypatch.setattr("benchmarks.phase1_step1.subprocess.Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr("benchmarks.phase1_step1.wait_for_health", lambda process, port: None)
    monkeypatch.setattr("benchmarks.phase1_step1.time.monotonic", iter([10.0, 12.5]).__next__)
    monkeypatch.setattr(
        "benchmarks.phase1_step1.request_completion",
        lambda port, prompt, max_tokens: {
            "content": "scatter",
            "timings": {
                "prompt_n": 2,
                "prompt_per_second": 4.0,
                "predicted_n": 1,
                "predicted_per_second": 3.0,
            },
        },
    )
    monkeypatch.setattr(
        "benchmarks.phase1_step1.windows_process_memory_mb",
        lambda pid: {"private_mb": 12.0, "working_set_mb": 10.0},
    )

    result = run_configuration(config, prompts)
    assert result["startup_seconds"] == 2.5
    assert result["generation"]["samples"] == [3.0] * 5
    assert result["quality_check"] == "pass"


def test_run_configuration_flushes_progress_for_every_long_running_stage(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    prompts = [
        {"id": "factual", "prompt": "why", "must_contain_any": ["scatter"]},
        {"id": "code", "prompt": "code", "must_contain_any": ["return"]},
    ]

    class Process:
        pid = 42

        def poll(self):
            return 0

    class Output(io.StringIO):
        def __init__(self):
            super().__init__()
            self.flush_count = 0

        def flush(self):
            self.flush_count += 1
            super().flush()

    output = Output()
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(
        harness.urllib.request,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(urllib.error.URLError("closed")),
    )
    monkeypatch.setattr(harness.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(harness, "wait_for_health", lambda process, port: None)
    monkeypatch.setattr(harness.time, "monotonic", iter([10.0, 12.5]).__next__)
    monkeypatch.setattr(
        harness,
        "request_completion",
        lambda port, prompt, max_tokens: {
            "content": "scatter return",
            "timings": {
                "prompt_n": 2,
                "prompt_per_second": 4.0,
                "predicted_n": 1,
                "predicted_per_second": 3.0,
            },
        },
    )
    monkeypatch.setattr(
        harness,
        "windows_process_memory_mb",
        lambda pid: {"private_mb": 12.0, "working_set_mb": 10.0},
    )

    run_configuration(config, prompts)

    lines = output.getvalue().splitlines()
    assert lines == [
        "Launching configuration: mode=baseline repack=off context=65536 port=8081",
        "Server ready: context=65536 port=8081 startup_seconds=2.500",
        "Warmup: prompt_id=factual",
        "Measured request 1/10: prompt_id=factual",
        "Measured request 2/10: prompt_id=code",
        "Measured request 3/10: prompt_id=factual",
        "Measured request 4/10: prompt_id=code",
        "Measured request 5/10: prompt_id=factual",
        "Measured request 6/10: prompt_id=code",
        "Measured request 7/10: prompt_id=factual",
        "Measured request 8/10: prompt_id=code",
        "Measured request 9/10: prompt_id=factual",
        "Measured request 10/10: prompt_id=code",
        "Configuration complete: mode=baseline repack=off context=65536 port=8081",
    ]
    assert output.flush_count == len(lines)


def test_run_configuration_rejects_an_already_healthy_selected_port(tmp_path, monkeypatch):
    config = make_config(tmp_path, port=8123)
    monkeypatch.setattr(
        "benchmarks.phase1_step1.urllib.request.urlopen",
        lambda *args, **kwargs: FakeResponse(b'{"status":"ok"}'),
    )
    with pytest.raises(RuntimeError, match="port 8123 already has a healthy server"):
        run_configuration(config, [])


def test_stop_server_terminates_and_kills_the_same_child_after_timeout():
    class Process:
        def __init__(self):
            self.actions = []

        def poll(self):
            return None

        def terminate(self):
            self.actions.append("terminate")

        def wait(self, timeout):
            self.actions.append(("wait", timeout))
            if self.actions.count(("wait", 10)) == 1:
                raise subprocess.TimeoutExpired("server", timeout)

        def kill(self):
            self.actions.append("kill")

    process = Process()
    stop_server(process)
    assert process.actions == ["terminate", ("wait", 10), "kill", ("wait", 10)]


def test_cli_aggregates_mode_summaries_and_preserves_raw_context_runs(tmp_path, monkeypatch):
    server = tmp_path / "server.exe"
    model = tmp_path / "model.gguf"
    server.touch()
    model.touch()
    results = tmp_path / "results.json"
    configs = []

    def run(config, prompts):
        configs.append(config)
        scale = 1 if config.context == 65536 else 2
        return {
            "configured_context": config.context,
            "repack": config.repack,
            "generation": {"median": 3.0 * scale, "samples": [3.0 * scale]},
            "private_mb": 100.0 * scale,
            "kv_logical_mb": 200.0 * scale,
            "kv_allocated_mb": 20.0 * scale,
            "startup_seconds": 4.0 * scale,
            "quality_check": "pass",
            "quality_notes": "pass",
        }

    monkeypatch.setattr("benchmarks.phase1_step1.run_configuration", run)
    main(
        [
            "--server",
            str(server),
            "--model",
            str(model),
            "--results",
            str(results),
            "--runtime-dir",
            str(tmp_path / "runtime"),
            "--mode",
            "both",
        ]
    )

    saved = json.loads(results.read_text(encoding="utf-8"))
    assert set(saved) == {"baseline", "step1_repack"}
    assert saved["baseline"]["tok_s_65k"] == 3.0
    assert saved["baseline"]["tok_s_256k"] == 6.0
    assert saved["baseline"]["ram_mb"] == 200.0
    assert saved["baseline"]["kv_size_mb"] == 400.0
    assert [run["configured_context"] for run in saved["baseline"]["runs"]] == [65536, 262144]
    assert [config.port for config in configs] == [8081, 8082, 8083, 8084]
    assert [config.repack for config in configs] == [False, False, True, True]


def test_cli_records_a_failed_configuration_without_discarding_successful_run(tmp_path, monkeypatch):
    server = tmp_path / "server.exe"
    model = tmp_path / "model.gguf"
    server.touch()
    model.touch()
    results = tmp_path / "results.json"

    def run(config, prompts):
        if config.context == 262144:
            raise RuntimeError("allocation failed")
        return {
            "configured_context": config.context,
            "generation": {"median": 3.0, "samples": [3.0]},
            "private_mb": 100.0,
            "kv_logical_mb": 200.0,
            "kv_allocated_mb": 20.0,
            "startup_seconds": 4.0,
            "quality_check": "pass",
            "quality_notes": "pass",
        }

    monkeypatch.setattr("benchmarks.phase1_step1.run_configuration", run)
    main(
        [
            "--server",
            str(server),
            "--model",
            str(model),
            "--results",
            str(results),
            "--runtime-dir",
            str(tmp_path / "runtime"),
            "--mode",
            "baseline",
        ]
    )
    baseline = json.loads(results.read_text(encoding="utf-8"))["baseline"]
    assert baseline["quality_check"] == "fail"
    assert baseline["notes"] == "context 262144 failed: allocation failed"
    assert baseline["runs"][0]["configured_context"] == 65536
    assert baseline["runs"][1] == {
        "configured_context": 262144,
        "error": "allocation failed",
        "status": "failed",
    }


def test_cli_flushes_configuration_failure_and_mode_persistence(tmp_path, monkeypatch):
    server = tmp_path / "server.exe"
    model = tmp_path / "model.gguf"
    server.touch()
    model.touch()
    results = tmp_path / "results.json"

    class Output(io.StringIO):
        def __init__(self):
            super().__init__()
            self.flush_count = 0

        def flush(self):
            self.flush_count += 1
            super().flush()

    def run(config, prompts):
        if config.context == 262144:
            raise RuntimeError("allocation failed")
        return {
            "configured_context": config.context,
            "generation": {"median": 3.0, "samples": [3.0]},
            "private_mb": 100.0,
            "kv_logical_mb": 200.0,
            "kv_allocated_mb": 20.0,
            "startup_seconds": 4.0,
            "quality_check": "pass",
            "quality_notes": "pass",
        }

    output = Output()
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(harness, "run_configuration", run)
    main(
        [
            "--server",
            str(server),
            "--model",
            str(model),
            "--results",
            str(results),
            "--runtime-dir",
            str(tmp_path / "runtime"),
            "--mode",
            "baseline",
        ]
    )

    lines = output.getvalue().splitlines()
    assert lines == [
        "Configuration failed: mode=baseline repack=off context=262144 port=8082 "
        "error=allocation failed",
        f"Mode complete: mode=baseline result_key=baseline status=fail persisted={results}",
    ]
    assert output.flush_count == len(lines)
