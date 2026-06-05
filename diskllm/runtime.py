"""llama-server runtime helpers for DiskLLM."""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import bin_dir, kv_cache_dir, logs_dir, sessions_dir
from .download import download_file


DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
DEFAULT_CONTEXT = 65536
DEFAULT_KV_WINDOW = 2048
DEFAULT_WINDOWS_LLAMA_SERVER_URL = (
    "https://github.com/shivnathtathe/diskllm/releases/download/"
    "v0.1.2/llama-server-windows-x64.exe"
)
DEFAULT_LINUX_LLAMA_SERVER_URL = (
    "https://github.com/shivnathtathe/diskllm/releases/download/"
    "v0.1.2/llama-server-linux-x64"
)


def resolve_llama_server(cfg: Dict[str, Any]) -> Path:
    system = platform.system()
    exe_name = _runtime_binary_name(system)
    release_name = _release_binary_name(system)
    target = bin_dir(cfg) / exe_name
    if target.exists():
        _ensure_executable(target)
        return target

    candidates = []
    env_binary = os.environ.get("DISKLLM_LLAMA_SERVER")
    if env_binary:
        candidates.append(Path(env_binary))

    if cfg.get("llama_server"):
        candidates.append(Path(cfg["llama_server"]))

    package_root = Path(__file__).resolve().parent
    project_root = package_root.parent
    candidates.extend(
        [
            package_root / "bin" / _package_binary_dir(system) / release_name,
            project_root / release_name,
            project_root / "llama.cpp" / "build-linux-static" / "bin" / exe_name,
            project_root / "llama.cpp" / "build-linux" / "bin" / exe_name,
            project_root / "llama.cpp" / "build" / "bin" / exe_name,
            bin_dir(cfg) / exe_name,
        ]
    )

    for candidate in candidates:
        candidate = candidate.expanduser()
        if candidate.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, target)
            _ensure_executable(target)
            return target

    url = os.environ.get("DISKLLM_LLAMA_SERVER_URL") or cfg.get("llama_server_url") or _default_llama_server_url(system)
    if url:
        print(f"llama-server not found; downloading {url}")
        downloaded = download_file(url, target, "llama-server")
        _ensure_executable(downloaded)
        return downloaded

    searched = "\n".join(f"  {p}" for p in candidates)
    raise SystemExit(
        "patched llama-server binary not found. Set DISKLLM_LLAMA_SERVER or place it at:\n" + searched
    )


def _default_llama_server_url(system: str) -> Optional[str]:
    if system == "Windows":
        return DEFAULT_WINDOWS_LLAMA_SERVER_URL
    if system == "Linux":
        return DEFAULT_LINUX_LLAMA_SERVER_URL
    return None


def _runtime_binary_name(system: str) -> str:
    return "llama-server.exe" if system == "Windows" else "llama-server"


def _release_binary_name(system: str) -> str:
    if system == "Windows":
        return "llama-server-windows-x64.exe"
    if system == "Linux":
        return "llama-server-linux-x64"
    return _runtime_binary_name(system)


def _package_binary_dir(system: str) -> str:
    if system == "Windows":
        return "windows"
    if system == "Linux":
        return "linux"
    return system.lower()


def _ensure_executable(path: Path) -> None:
    if platform.system() == "Windows":
        return
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def server_args(
    cfg: Dict[str, Any],
    model_path: Path,
    *,
    context: int = DEFAULT_CONTEXT,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    kv_window: int = DEFAULT_KV_WINDOW,
    session: Optional[str] = None,
    extra: Optional[Iterable[str]] = None,
) -> List[str]:
    args = [
        str(resolve_llama_server(cfg)),
        "-m",
        str(model_path),
        "-ngl",
        "0",
        "--kv-backend",
        "ssd",
        "--kv-path",
        str(kv_cache_dir(cfg)),
        "--kv-window",
        str(kv_window),
        "-c",
        str(context),
        "--host",
        host,
        "--port",
        str(port),
        "--no-repack",
    ]
    if session:
        sessions_dir(cfg).mkdir(parents=True, exist_ok=True)
        args.extend(["--slot-save-path", str(sessions_dir(cfg))])
    if extra:
        args.extend(str(item) for item in extra)
    return args


def run_server_foreground(args: List[str]) -> int:
    print("starting DiskLLM OpenAI server")
    print(" ".join(_quote_arg(a) for a in args))
    proc = subprocess.run(args)
    return proc.returncode


def start_server_background(cfg: Dict[str, Any], args: List[str]) -> subprocess.Popen:
    logs_dir(cfg).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stdout_path = logs_dir(cfg) / f"llama-server-{stamp}.stdout.log"
    stderr_path = logs_dir(cfg) / f"llama-server-{stamp}.stderr.log"
    stdout = stdout_path.open("w", encoding="utf-8", errors="replace")
    stderr = stderr_path.open("w", encoding="utf-8", errors="replace")
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    proc = subprocess.Popen(args, stdout=stdout, stderr=stderr, creationflags=creationflags)
    proc._diskllm_stdout = stdout  # type: ignore[attr-defined]
    proc._diskllm_stderr = stderr  # type: ignore[attr-defined]
    proc._diskllm_stdout_path = stdout_path  # type: ignore[attr-defined]
    proc._diskllm_stderr_path = stderr_path  # type: ignore[attr-defined]
    return proc


def close_background_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    for attr in ("_diskllm_stdout", "_diskllm_stderr"):
        stream = getattr(proc, attr, None)
        if stream:
            stream.close()


def detach_background_process(proc: subprocess.Popen) -> None:
    for attr in ("_diskllm_stdout", "_diskllm_stderr"):
        stream = getattr(proc, attr, None)
        if stream:
            stream.close()


def health_url(host: str, port: int) -> str:
    client_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    return f"http://{client_host}:{port}/health"


def base_url(host: str, port: int) -> str:
    client_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    return f"http://{client_host}:{port}/v1"


def root_url(host: str, port: int) -> str:
    client_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    return f"http://{client_host}:{port}"


def is_healthy(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(health_url(host, port), timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
        return "ok" in body.lower()
    except (OSError, urllib.error.URLError):
        return False


def wait_for_health(proc: Optional[subprocess.Popen], host: str, port: int, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr_path = getattr(proc, "_diskllm_stderr_path", None)
            raise SystemExit(f"llama-server exited before becoming healthy; stderr: {stderr_path}")
        if is_healthy(host, port):
            return
        time.sleep(0.5)
    raise SystemExit(f"llama-server did not become healthy within {timeout:.0f}s")


def _quote_arg(arg: str) -> str:
    if not arg or any(ch.isspace() for ch in arg):
        return '"' + arg.replace('"', '\\"') + '"'
    return arg
