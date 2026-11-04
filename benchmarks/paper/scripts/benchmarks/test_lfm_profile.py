import json
from pathlib import Path

import pytest

from benchmarks import lfm_profile as profile


class FakeResponse:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def make_config(tmp_path: Path, *, mode: str = "diskllm") -> profile.ProfileConfig:
    return profile.ProfileConfig(
        server=tmp_path / "llama-server.exe",
        model=tmp_path / "LFM2.5-8B-A1B-Q4_K_M.gguf",
        runtime_dir=tmp_path / "runtime",
        mode=mode,
        context=65536,
        port=8097,
        parallel=0,
        threads=6,
        tokens=220,
        prompt="Write a short story about a robot.",
        seed=1234,
        repack=False,
    )


def test_diskllm_command_includes_ssd_kv_and_no_repack(tmp_path):
    command = profile.build_server_command(make_config(tmp_path, mode="diskllm"))

    assert command[:3] == [
        str(tmp_path / "llama-server.exe"),
        "-m",
        str(tmp_path / "LFM2.5-8B-A1B-Q4_K_M.gguf"),
    ]
    assert command[command.index("-ngl") + 1] == "0"
    assert command[command.index("--kv-backend") + 1] == "ssd"
    assert command[command.index("--kv-window") + 1] == "2048"
    assert "--parallel" not in command
    assert command[command.index("-t") + 1] == "6"
    assert command[command.index("-tb") + 1] == "6"
    assert "--no-repack" in command


def test_stock_command_omits_ssd_kv(tmp_path):
    command = profile.build_server_command(make_config(tmp_path, mode="stock"))

    assert "--kv-backend" not in command
    assert "--kv-path" not in command
    assert "--kv-window" not in command
    assert "--no-repack" in command


def test_command_can_force_single_parallel_slot(tmp_path):
    config = profile.ProfileConfig(
        server=tmp_path / "llama-server.exe",
        model=tmp_path / "LFM2.5-8B-A1B-Q4_K_M.gguf",
        runtime_dir=tmp_path / "runtime",
        mode="diskllm",
        context=65536,
        port=8097,
        parallel=1,
        threads=6,
        tokens=220,
        prompt="Write a short story about a robot.",
        seed=1234,
        repack=False,
    )

    command = profile.build_server_command(config)

    assert command[command.index("--parallel") + 1] == "1"


@pytest.mark.parametrize("mode", ["bad", "", "DISKLLM"])
def test_profile_config_rejects_unknown_mode(tmp_path, mode):
    with pytest.raises(ValueError, match="mode must be 'diskllm' or 'stock'"):
        make_config(tmp_path, mode=mode)


def test_summarize_numbers_reports_distribution():
    result = profile.summarize_numbers([10.0, 8.0, 12.0])

    assert result["median"] == 10.0
    assert result["minimum"] == 8.0
    assert result["maximum"] == 12.0
    assert result["stdev"] == 2.0
    assert result["samples"] == [10.0, 8.0, 12.0]


def test_extract_warning_lines_keeps_context_and_memory_warnings():
    text = "\n".join(
        [
            "info line",
            "W llama_context: n_ctx_seq (65536) > n_ctx_train (32768)",
            "W common_fit_params: failed to fit params to free device memory",
            "W llama_kv_cache: SSD KV prototype uses a CPU-addressable mmap file",
            "W srv load_model: the slot context (65536) exceeds the training context - capping",
        ]
    )

    assert profile.extract_warning_lines(text) == [
        "W llama_context: n_ctx_seq (65536) > n_ctx_train (32768)",
        "W common_fit_params: failed to fit params to free device memory",
        "W llama_kv_cache: SSD KV prototype uses a CPU-addressable mmap file",
        "W srv load_model: the slot context (65536) exceeds the training context - capping",
    ]


@pytest.mark.parametrize(
    ("tok_s", "expected_ms", "expected_speedup", "meets"),
    [(10.0, 100.0, 4.0, False), (40.0, 25.0, 1.0, True)],
)
def test_target_assessment_computes_40_tok_s_gap(
    tok_s, expected_ms, expected_speedup, meets
):
    result = profile.target_assessment(tok_s)

    assert result["ms_per_token"] == expected_ms
    assert result["target_ms_per_token"] == 25.0
    assert result["speedup_needed"] == expected_speedup
    assert result["meets_40_tok_s"] is meets


def test_update_results_preserves_existing_keys(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"old": {"value": 1}}), encoding="utf-8")

    profile.update_results(path, "lfm_profile", {"tok_s": 9.9})

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "old": {"value": 1},
        "lfm_profile": {"tok_s": 9.9},
    }


def test_request_completion_uses_deterministic_native_endpoint(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "content": "story",
                "timings": {
                    "prompt_n": 5,
                    "prompt_per_second": 20.0,
                    "predicted_n": 220,
                    "predicted_per_second": 9.9,
                },
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    result = profile.request_completion(8097, "hello", 220, 1234)

    assert captured == {
        "url": "http://127.0.0.1:8097/completion",
        "payload": {
            "prompt": "hello",
            "n_predict": 220,
            "temperature": 0,
            "seed": 1234,
            "cache_prompt": False,
        },
        "timeout": 1200,
    }
    assert result["timings"]["predicted_per_second"] == 9.9


def test_blocked_result_records_missing_paths(tmp_path):
    config = make_config(tmp_path)

    result = profile.run_profile(config)

    assert result["status"] == "blocked"
    assert "missing server" in result["error"]
    assert result["server"] == str(config.server)
    assert result["model"] == str(config.model)
