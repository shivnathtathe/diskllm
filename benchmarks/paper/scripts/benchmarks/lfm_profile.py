from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


DEFAULT_PROMPT = (
    "Write a concise technical explanation of why conditional-compute language "
    "models can run faster than dense models on a CPU."
)


@dataclass(frozen=True)
class ProfileConfig:
    server: Path
    model: Path
    runtime_dir: Path
    mode: str
    context: int
    port: int
    parallel: int
    threads: int
    tokens: int
    prompt: str
    seed: int
    repack: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"diskllm", "stock"}:
            raise ValueError("mode must be 'diskllm' or 'stock'")
        if self.context < 1:
            raise ValueError("context must be positive")
        if self.port < 1:
            raise ValueError("port must be positive")
        if self.parallel < 0:
            raise ValueError("parallel must be zero or positive")
        if self.threads < 1:
            raise ValueError("threads must be positive")
        if self.tokens < 1:
            raise ValueError("tokens must be positive")
        if not self.prompt:
            raise ValueError("prompt must not be empty")


def build_server_command(config: ProfileConfig) -> list[str]:
    command = [
        str(config.server),
        "-m",
        str(config.model),
        "-ngl",
        "0",
        "-c",
        str(config.context),
        "-t",
        str(config.threads),
        "-tb",
        str(config.threads),
        "--host",
        "127.0.0.1",
        "--port",
        str(config.port),
    ]
    if config.parallel > 0:
        command.extend(["--parallel", str(config.parallel)])
    if config.mode == "diskllm":
        command.extend(
            [
                "--kv-backend",
                "ssd",
                "--kv-path",
                str(config.runtime_dir / "kv"),
                "--kv-window",
                "2048",
            ]
        )
    if not config.repack:
        command.append("--no-repack")
    return command


def summarize_numbers(values: list[float]) -> dict[str, object]:
    if not values:
        raise ValueError("values must not be empty")
    return {
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "samples": values,
    }


def extract_warning_lines(text: str) -> list[str]:
    markers = (
        "n_ctx_seq",
        "failed to fit",
        "out of memory",
        "SSD KV prototype",
        "capping",
    )
    return [
        line.strip()
        for line in text.splitlines()
        if any(marker in line for marker in markers)
    ]


def target_assessment(tokens_per_second: float) -> dict[str, object]:
    ms_per_token = 1000.0 / tokens_per_second if tokens_per_second > 0 else float("inf")
    return {
        "ms_per_token": round(ms_per_token, 3),
        "target_ms_per_token": 25.0,
        "speedup_needed": round(ms_per_token / 25.0, 3),
        "meets_40_tok_s": tokens_per_second >= 40.0,
    }


def update_results(path: Path, key: str, result: dict) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = result
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def request_completion(port: int, prompt: str, tokens: int, seed: int) -> dict:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": tokens,
            "temperature": 0,
            "seed": seed,
            "cache_prompt": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=1200) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_health(process: subprocess.Popen, port: int, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                body = response.read().decode("utf-8", "replace").lower()
                if response.status == 200 and "ok" in body:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy on port {port}")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def process_memory_mb(pid: int) -> dict[str, float | str]:
    script = (
        f"$p=Get-Process -Id {pid}; "
        "[pscustomobject]@{private_mb=$p.PrivateMemorySize64/1MB;"
        "working_set_mb=$p.WorkingSet64/1MB}|ConvertTo-Json -Compress"
    )
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", script],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(completed.stdout)
        return {
            "private_mb": float(data["private_mb"]),
            "working_set_mb": float(data["working_set_mb"]),
        }
    except Exception as exc:  # pragma: no cover - platform-dependent fallback
        return {"error": str(exc)}


def kv_file_metrics(kv_dir: Path) -> dict[str, object]:
    if not kv_dir.exists():
        return {"files": 0, "logical_mb": 0.0}
    files = [path for path in kv_dir.rglob("*") if path.is_file()]
    logical_bytes = sum(path.stat().st_size for path in files)
    return {"files": len(files), "logical_mb": round(logical_bytes / 1024 / 1024, 3)}


def _healthy_server_on_port(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            body = response.read().decode("utf-8", "replace").lower()
            return response.status == 200 and "ok" in body
    except (OSError, urllib.error.URLError):
        return False


def _blocked_result(config: ProfileConfig, error: str) -> dict[str, object]:
    return {
        "status": "blocked",
        "error": error,
        "server": str(config.server),
        "model": str(config.model),
        "mode": config.mode,
        "context": config.context,
        "parallel": config.parallel,
        "threads": config.threads,
        "tokens": config.tokens,
    }


def run_profile(config: ProfileConfig) -> dict[str, object]:
    if not config.server.exists():
        return _blocked_result(config, f"missing server: {config.server}")
    if not config.model.exists():
        return _blocked_result(config, f"missing model: {config.model}")
    if _healthy_server_on_port(config.port):
        return _blocked_result(config, f"port {config.port} already has a healthy server")

    if config.runtime_dir.exists():
        shutil.rmtree(config.runtime_dir)
    config.runtime_dir.mkdir(parents=True)
    if config.mode == "diskllm":
        (config.runtime_dir / "kv").mkdir(parents=True)

    command = build_server_command(config)
    log_path = config.runtime_dir / "server.log"
    startup_started = time.monotonic()
    process = None
    memory = {"private_mb": 0.0, "working_set_mb": 0.0}
    response = None
    error = None

    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            wait_for_health(process, config.port)
            startup_seconds = time.monotonic() - startup_started
            response = request_completion(config.port, config.prompt, config.tokens, config.seed)
            memory = process_memory_mb(process.pid)
        except Exception as exc:
            startup_seconds = time.monotonic() - startup_started
            error = str(exc)
        finally:
            stop_server(process)

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if error is not None or response is None:
        result = _blocked_result(config, error or "request did not produce a response")
        result.update(
            {
                "command": command,
                "startup_seconds": round(startup_seconds, 3),
                "warnings": extract_warning_lines(log_text),
                "log": str(log_path),
            }
        )
        return result

    timings = response.get("timings", {})
    generation_tok_s = float(timings.get("predicted_per_second", 0.0))
    prompt_tok_s = float(timings.get("prompt_per_second", 0.0))
    content = str(response.get("content", ""))
    status = "reproduced" if generation_tok_s >= 8.5 else "measured"
    return {
        "status": status,
        "server": str(config.server),
        "server_sha256": sha256_file(config.server),
        "model": str(config.model),
        "model_sha256": sha256_file(config.model),
        "mode": config.mode,
        "command": command,
        "context": config.context,
        "parallel": config.parallel,
        "threads": config.threads,
        "tokens_requested": config.tokens,
        "seed": config.seed,
        "startup_seconds": round(startup_seconds, 3),
        "prompt_tokens": int(timings.get("prompt_n", 0)),
        "prompt_tok_s": prompt_tok_s,
        "generation_tokens": int(timings.get("predicted_n", 0)),
        "generation_tok_s": generation_tok_s,
        "target": target_assessment(generation_tok_s),
        "memory": memory,
        "kv": kv_file_metrics(config.runtime_dir / "kv"),
        "warnings": extract_warning_lines(log_text),
        "response_preview": content[:240].replace("\r", " ").replace("\n", " "),
        "log": str(log_path),
    }


def _default_server() -> Path:
    return Path("llama.cpp_v2") / "build-v2" / "bin" / "llama-server.exe"


def _default_model() -> Path:
    diskllm_model = (
        Path.home()
        / ".diskllm"
        / "models"
        / "lfm2.5-8b"
        / "LFM2.5-8B-A1B-Q4_K_M.gguf"
    )
    if diskllm_model.exists():
        return diskllm_model
    return (
        Path.home()
        / ".ollama"
        / "models"
        / "blobs"
        / "sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile LFM2.5 8B-A1B local throughput")
    parser.add_argument("--server", type=Path, default=_default_server())
    parser.add_argument("--model", type=Path, default=_default_model())
    parser.add_argument("--mode", choices=["diskllm", "stock"], default="diskllm")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--parallel", type=int, default=0, help="0 omits --parallel and uses llama-server auto mode")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=220)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--repack", action="store_true")
    parser.add_argument(
        "--runtime-dir", type=Path, default=Path("benchmarks") / "runtime" / "lfm_profile"
    )
    parser.add_argument(
        "--results", type=Path, default=Path("benchmarks") / "lfm_profile_results.json"
    )
    parser.add_argument("--key", default="lfm2.5_8b_a1b_diskllm")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = ProfileConfig(
        server=args.server,
        model=args.model,
        runtime_dir=args.runtime_dir,
        mode=args.mode,
        context=args.context,
        port=args.port,
        parallel=args.parallel,
        threads=args.threads,
        tokens=args.tokens,
        prompt=args.prompt,
        seed=args.seed,
        repack=args.repack,
    )
    result = run_profile(config)
    update_results(args.results, args.key, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
