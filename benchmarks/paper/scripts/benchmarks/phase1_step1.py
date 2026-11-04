from __future__ import annotations

import argparse
import ctypes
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


@dataclass(frozen=True)
class BenchmarkConfig:
    server: Path
    model: Path
    runtime_dir: Path
    context: int
    port: int
    repack: bool
    repetitions: int = 5
    max_tokens: int = 128

    def __post_init__(self) -> None:
        if self.repetitions < 5:
            raise ValueError("repetitions must be at least 5")


def summarize_samples(samples: list[float]) -> dict:
    if not samples:
        raise ValueError("samples must not be empty")
    return {
        "median": statistics.median(samples),
        "minimum": min(samples),
        "maximum": max(samples),
        "stdev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "samples": samples,
    }


def quality_passes(responses: list[dict], prompts: list[dict]) -> tuple[bool, str]:
    responses_by_id: dict[str, list[dict]] = {}
    for response in responses:
        responses_by_id.setdefault(response["id"], []).append(response)

    failures = []
    for prompt in prompts:
        prompt_responses = responses_by_id.get(prompt["id"], [])
        terms = [term.lower() for term in prompt["must_contain_any"]]
        if not prompt_responses:
            failures.append(prompt["id"])
            continue
        for response in prompt_responses:
            content = response["content"].strip()
            lowered = content.lower()
            words = lowered.split()
            repeated = len(words) >= 4 and len(set(words)) <= max(1, len(words) // 4)
            if not content or not any(term in lowered for term in terms) or repeated:
                failures.append(prompt["id"])
                break

    return (not failures, "pass" if not failures else "failed prompts: " + ", ".join(failures))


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


def build_server_command(config: BenchmarkConfig) -> list[str]:
    command = [
        str(config.server),
        "-m",
        str(config.model),
        "-ngl",
        "0",
        "--kv-backend",
        "ssd",
        "--kv-path",
        str(config.runtime_dir / "kv"),
        "--kv-window",
        "2048",
        "-c",
        str(config.context),
        "--parallel",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(config.port),
    ]
    if not config.repack:
        command.append("--no-repack")
    return command


def wait_for_health(process, port: int, timeout: float = 300.0) -> None:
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


def stop_server(process) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def request_completion(port: int, prompt: str, max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0,
            "seed": 1234,
            "cache_prompt": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.loads(response.read().decode("utf-8"))
    return {"content": result["content"], "timings": result["timings"]}


def windows_process_memory_mb(pid: int) -> dict:
    script = (
        f"$p=Get-Process -Id {pid}; "
        "[pscustomobject]@{private_mb=$p.PrivateMemorySize64/1MB;"
        "working_set_mb=$p.WorkingSet64/1MB}|ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def _get_compressed_file_size_w():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function = kernel32.GetCompressedFileSizeW
    function.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    function.restype = ctypes.c_uint32
    return function


def allocated_file_size(path: Path) -> int:
    high = ctypes.c_uint32(0)
    function = _get_compressed_file_size_w()
    ctypes.set_last_error(0)
    low = function(str(path), ctypes.byref(high))
    error = ctypes.get_last_error()
    if low == 0xFFFFFFFF and error != 0:
        raise ctypes.WinError(error)
    return (high.value << 32) | low


def _healthy_server_on_port(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            body = response.read().decode("utf-8", "replace").lower()
            return response.status == 200 and "ok" in body
    except (OSError, urllib.error.URLError):
        return False


def run_configuration(config: BenchmarkConfig, prompts: list[dict]) -> dict:
    if not config.server.exists() or not config.model.exists():
        raise FileNotFoundError(config.server if not config.server.exists() else config.model)
    if _healthy_server_on_port(config.port):
        raise RuntimeError(f"port {config.port} already has a healthy server")

    kv_dir = config.runtime_dir / "kv"
    if config.runtime_dir.exists():
        shutil.rmtree(config.runtime_dir)
    kv_dir.mkdir(parents=True)
    command = build_server_command(config)
    log_path = config.runtime_dir / "server.log"
    responses = []
    prompt_rates = []
    generation_rates = []
    memory = {"private_mb": 0.0, "working_set_mb": 0.0}
    mode = "step1_repack" if config.repack else "baseline"
    repack_state = "on" if config.repack else "off"

    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        print(
            f"Launching configuration: mode={mode} repack={repack_state} "
            f"context={config.context} port={config.port}",
            flush=True,
        )
        launch_started = time.monotonic()
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            wait_for_health(process, config.port)
            startup_seconds = time.monotonic() - launch_started
            print(
                f"Server ready: context={config.context} port={config.port} "
                f"startup_seconds={startup_seconds:.3f}",
                flush=True,
            )
            print(f'Warmup: prompt_id={prompts[0]["id"]}', flush=True)
            request_completion(config.port, prompts[0]["prompt"], 16)
            total_requests = config.repetitions * len(prompts)
            current_request = 0
            for _ in range(config.repetitions):
                for prompt in prompts:
                    current_request += 1
                    print(
                        f"Measured request {current_request}/{total_requests}: "
                        f'prompt_id={prompt["id"]}',
                        flush=True,
                    )
                    response = request_completion(config.port, prompt["prompt"], config.max_tokens)
                    timings = response["timings"]
                    prompt_rates.append(float(timings["prompt_per_second"]))
                    generation_rates.append(float(timings["predicted_per_second"]))
                    responses.append(
                        {
                            "id": prompt["id"],
                            "content": response["content"],
                            "prompt_n": int(timings["prompt_n"]),
                            "predicted_n": int(timings["predicted_n"]),
                        }
                    )
            memory = windows_process_memory_mb(process.pid)
        finally:
            stop_server(process)

    kv_files = list(kv_dir.glob("*.mmap"))
    quality_ok, quality_notes = quality_passes(responses, prompts)
    result = {
        "configured_context": config.context,
        "repack": config.repack,
        "command": command,
        "startup_seconds": startup_seconds,
        "prompt": summarize_samples(prompt_rates),
        "generation": summarize_samples(generation_rates),
        "private_mb": float(memory["private_mb"]),
        "working_set_mb": float(memory["working_set_mb"]),
        "kv_logical_mb": sum(path.stat().st_size for path in kv_files) / (1024 * 1024),
        "kv_allocated_mb": sum(allocated_file_size(path) for path in kv_files) / (1024 * 1024),
        "quality_check": "pass" if quality_ok else "fail",
        "quality_notes": quality_notes,
        "responses": responses,
        "log": str(log_path),
    }
    print(
        f"Configuration complete: mode={mode} repack={repack_state} "
        f"context={config.context} port={config.port}",
        flush=True,
    )
    return result


def _mode_result(runs: list[dict]) -> dict:
    successful = [run for run in runs if run.get("status") != "failed"]
    by_context = {run["configured_context"]: run for run in successful}
    failures = [
        f'context {run["configured_context"]} failed: {run["error"]}'
        for run in runs
        if run.get("status") == "failed"
    ]
    quality_failures = [
        run["quality_notes"] for run in successful if run["quality_check"] != "pass"
    ]
    passed = not failures and not quality_failures and len(successful) == 2
    return {
        "tok_s_65k": by_context.get(65536, {}).get("generation", {}).get("median", 0.0),
        "tok_s_256k": by_context.get(262144, {}).get("generation", {}).get("median", 0.0),
        "ram_mb": max((run["private_mb"] for run in successful), default=0.0),
        "kv_size_mb": max((run["kv_logical_mb"] for run in successful), default=0.0),
        "kv_allocated_mb": max((run["kv_allocated_mb"] for run in successful), default=0.0),
        "quality_check": "pass" if passed else "fail",
        "notes": "; ".join(failures + quality_failures) if not passed else "pass",
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run DiskLLM phase 1 step 1 benchmarks")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--runtime-dir", type=Path, default=Path("benchmarks/runtime"))
    parser.add_argument("--mode", choices=("baseline", "repack", "both"), default="both")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args(argv)
    if args.repetitions < 5:
        parser.error("--repetitions must be at least 5")

    prompts_path = Path(__file__).with_name("prompts.json")
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    modes = []
    if args.mode in ("baseline", "both"):
        modes.append(("baseline", False, 8081))
    if args.mode in ("repack", "both"):
        modes.append(("step1_repack", True, 8083))

    for key, repack, first_port in modes:
        runs = []
        for offset, context in enumerate((65536, 262144)):
            config = BenchmarkConfig(
                server=args.server,
                model=args.model,
                runtime_dir=args.runtime_dir / key / str(context),
                context=context,
                port=first_port + offset,
                repack=repack,
                repetitions=args.repetitions,
            )
            try:
                runs.append(run_configuration(config, prompts))
            except Exception as error:
                repack_state = "on" if repack else "off"
                print(
                    f"Configuration failed: mode={key} repack={repack_state} "
                    f"context={context} port={config.port} error={error}",
                    flush=True,
                )
                runs.append(
                    {
                        "configured_context": context,
                        "status": "failed",
                        "error": str(error),
                    }
                )
        mode_result = _mode_result(runs)
        update_results(args.results, key, mode_result)
        print(
            f"Mode complete: mode={key} result_key={key} "
            f'status={mode_result["quality_check"]} persisted={args.results}',
            flush=True,
        )


if __name__ == "__main__":
    main()
