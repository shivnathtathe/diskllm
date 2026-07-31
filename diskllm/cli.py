"""Ollama-style command line interface for DiskLLM."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict

from .chat import terminal_chat
from .config import (
    ensure_dirs,
    human_size,
    kv_cache_dir,
    load_config,
    model_dir,
    models_dir,
    save_config,
)
from .download import download_file
from .hf import normalize_direct_url, parse_repo_spec, resolve_hf_repo
from .ollama import OllamaError, pull_from_ollama
from .registry import MODEL_REGISTRY, get_entry, normalize_model_name, registry_names
from .runtime import (
    DEFAULT_CONTEXT,
    DEFAULT_HOST,
    DEFAULT_KV_WINDOW,
    DEFAULT_PORT,
    base_url,
    close_background_process,
    detach_background_process,
    is_healthy,
    root_url,
    run_server_foreground,
    server_args,
    start_server_background,
    wait_for_health,
)
from .sessions import list_sessions, restore_session, save_session, session_path, validate_session_name


def main(argv=None):
    parser = argparse.ArgumentParser(prog="diskllm", description="Ollama-style SSD-KV runner for GGUF models")
    parser.add_argument("--version", action="store_true", help="show version and exit")
    subparsers = parser.add_subparsers(dest="command")

    pull = subparsers.add_parser("pull", help="download a GGUF model from Ollama or HuggingFace")
    pull.add_argument("model", help="model name, e.g. qwen2.5:7b, or a direct GGUF URL")
    pull.add_argument(
        "--source",
        choices=("auto", "ollama", "huggingface", "hf"),
        default="auto",
        help="download source; auto tries Ollama first, then HuggingFace",
    )
    pull.set_defaults(func=_pull_command)

    run = subparsers.add_parser("run", help="start an OpenAI-compatible llama-server with SSD KV")
    run.add_argument("model", help="downloaded model name")
    _add_server_flags(run)
    run.add_argument("--session", help="persistent session name under ~/.diskllm/sessions")
    run.add_argument("--headless", action="store_true", help="start server silently in the background and return")
    run.add_argument("--dry-run", action="store_true", help="print server command without starting it")
    run.add_argument("--server-arg", action="append", default=[], help="additional raw llama-server argument; repeat as needed")
    run.set_defaults(func=_run_command)

    chat = subparsers.add_parser("chat", help="start server if needed and open a terminal chat")
    chat.add_argument("model", help="downloaded model name")
    _add_server_flags(chat)
    chat.add_argument("--session", help="persistent session name under ~/.diskllm/sessions")
    chat.add_argument("--max-tokens", type=int, default=500, help="max generated tokens per reply")
    chat.add_argument("--thinking-budget", type=int, default=0, help="thinking_budget_tokens request field")
    chat.add_argument("--no-start", action="store_true", help="use an already-running server only")
    chat.set_defaults(func=_chat_command)

    bench = subparsers.add_parser("bench", help="run ssd_kv_bench.py")
    bench.add_argument("--path", default=None, help="benchmark directory, defaults to ~/.diskllm/kv_cache")
    bench.add_argument("--model", default="4b", help="ssd_kv_bench.py model preset")
    bench.add_argument("--ctx", type=int, default=65536, help="context size for benchmark estimator")
    bench.add_argument("--bench-size", type=int, default=512, help="benchmark file size in MB")
    bench.set_defaults(func=_bench_command)

    list_cmd = subparsers.add_parser("list", help="show downloaded models")
    list_cmd.set_defaults(func=_list_command)

    rm = subparsers.add_parser("rm", help="delete a downloaded model")
    rm.add_argument("model", nargs="?", help="model name to remove")
    rm.add_argument("--session", help="delete a persistent session")
    rm.set_defaults(func=_rm_command)

    sessions = subparsers.add_parser("sessions", help="list persistent sessions")
    sessions.set_defaults(func=_sessions_command)

    registry = subparsers.add_parser("registry", help="show built-in model registry")
    registry.set_defaults(func=_registry_command)

    args = parser.parse_args(argv)
    if args.version:
        from . import __version__

        print(__version__)
        return 0
    if not args.command:
        parser.print_help()
        return 1
    return args.func(args)


def _add_server_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ctx", type=int, default=DEFAULT_CONTEXT, help="context size passed as -c")
    parser.add_argument("--host", default=DEFAULT_HOST, help="server bind host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="server port")
    parser.add_argument("--kv-window", type=int, default=DEFAULT_KV_WINDOW, help="SSD KV active window")


def _pull_command(args) -> int:
    cfg = load_config()
    ensure_dirs(cfg)
    source = "huggingface" if args.source == "hf" else args.source
    if source == "ollama" and not _can_try_ollama(args.model, explicit=True):
        raise SystemExit(f"not an Ollama model reference: {args.model}")
    if source in {"auto", "ollama"} and _can_try_ollama(args.model, explicit=source == "ollama"):
        try:
            name, path, description = pull_from_ollama(cfg, args.model)
            _record_model(cfg, name, path, f"ollama://{args.model}", description)
            print(f"saved {name} to {path}")
            return 0
        except OllamaError as exc:
            if source == "ollama":
                raise SystemExit(str(exc)) from exc
            print(f"ollama unavailable for {args.model}: {exc}")
            print("falling back to HuggingFace")

    name, url, filename, description = _resolve_pull_target(args.model)
    target_dir = model_dir(cfg, name)
    target = target_dir / filename

    if target.exists():
        _record_model(cfg, name, target, url, description)
        print(f"model already downloaded: {target}")
        return 0

    downloaded = download_file(url, target, label=name)
    _record_model(cfg, name, downloaded, url, description)
    print(f"saved {name} to {downloaded}")
    return 0


def _can_try_ollama(model: str, *, explicit: bool) -> bool:
    parsed = urllib.parse.urlparse(model)
    if parsed.scheme in {"http", "https"}:
        return False
    if explicit:
        return True
    return "/" not in model


def _run_command(args) -> int:
    cfg = load_config()
    model_path = _resolve_model_path(cfg, args.model)
    session = validate_session_name(args.session) if args.session else None
    cmd = server_args(
        cfg,
        model_path,
        context=args.ctx,
        host=args.host,
        port=args.port,
        kv_window=args.kv_window,
        session=session,
        extra=args.server_arg,
    )
    if args.dry_run:
        print(" ".join(_quote_arg(part) for part in cmd))
        return 0
    if args.headless:
        return _run_headless_command(cfg, cmd, args.host, args.port, session)
    if session:
        return _run_command_with_session(cfg, cmd, args.host, args.port, session)
    return run_server_foreground(cmd)


def _chat_command(args) -> int:
    cfg = load_config()
    model_path = _resolve_model_path(cfg, args.model)
    session = validate_session_name(args.session) if args.session else None
    started = None
    if not is_healthy(args.host, args.port):
        if args.no_start:
            raise SystemExit(f"no healthy server at {base_url(args.host, args.port)}")
        cmd = server_args(
            cfg,
            model_path,
            context=args.ctx,
            host=args.host,
            port=args.port,
            kv_window=args.kv_window,
            session=session,
        )
        started = start_server_background(cfg, cmd)
        print(f"starting server, logs: {getattr(started, '_diskllm_stderr_path', '')}")
        wait_for_health(started, args.host, args.port)
    if session:
        restore_session(root_url(args.host, args.port), cfg, session)
    try:
        terminal_chat(
            base_url(args.host, args.port),
            max_tokens=args.max_tokens,
            thinking_budget_tokens=args.thinking_budget,
        )
    finally:
        if session:
            save_session(root_url(args.host, args.port), cfg, session)
        if started is not None:
            close_background_process(started)
    return 0


def _run_command_with_session(cfg: Dict[str, Any], cmd: list[str], host: str, port: int, session: str) -> int:
    print("starting DiskLLM OpenAI server")
    print(" ".join(_quote_arg(part) for part in cmd))
    proc = subprocess.Popen(cmd)
    try:
        wait_for_health(proc, host, port)
        restore_session(root_url(host, port), cfg, session)
        return proc.wait()
    except KeyboardInterrupt:
        save_session(root_url(host, port), cfg, session)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        return 130


def _run_headless_command(cfg: Dict[str, Any], cmd: list[str], host: str, port: int, session: str | None) -> int:
    if is_healthy(host, port):
        raise SystemExit(f"a healthy server is already running at {base_url(host, port)}")
    proc = start_server_background(cfg, cmd)
    wait_for_health(proc, host, port)
    if session:
        restore_session(root_url(host, port), cfg, session)
    stdout_path = getattr(proc, "_diskllm_stdout_path", "")
    stderr_path = getattr(proc, "_diskllm_stderr_path", "")
    print("DiskLLM server started headless")
    print(f"pid: {proc.pid}")
    print(f"url: {base_url(host, port)}")
    print(f"stdout: {stdout_path}")
    print(f"stderr: {stderr_path}")
    if session:
        print(f"session: {session}")
    detach_background_process(proc)
    return 0


def _bench_command(args) -> int:
    cfg = load_config()
    bench_path = Path(args.path).expanduser() if args.path else kv_cache_dir(cfg)
    bench_script = Path(__file__).resolve().parent.parent / "ssd_kv_bench.py"
    if bench_script.exists():
        cmd = [
            sys.executable,
            str(bench_script),
            "--path",
            str(bench_path),
            "--model",
            str(args.model),
            "--ctx",
            str(args.ctx),
            "--bench-size",
            str(args.bench_size),
        ]
        return subprocess.run(cmd).returncode

    from .bench import format_results, run_benchmark

    results = run_benchmark(path=str(bench_path), size_mb=args.bench_size)
    print(format_results(results))
    return 0


def _list_command(args) -> int:
    cfg = load_config()
    installed = cfg.get("installed_models", {})
    rows = []
    for name, meta in sorted(installed.items()):
        path = Path(meta.get("path", "")).expanduser()
        if path.exists():
            rows.append((name, human_size(path.stat().st_size), str(path)))

    if not rows:
        print("no downloaded models")
        print("try: diskllm pull qwen2.5:7b")
        return 0

    name_width = max(len(row[0]) for row in rows + [("MODEL", "", "")])
    size_width = max(len(row[1]) for row in rows + [("", "SIZE", "")])
    print(f"{'MODEL':<{name_width}}  {'SIZE':>{size_width}}  PATH")
    for name, size, path in rows:
        print(f"{name:<{name_width}}  {size:>{size_width}}  {path}")
    return 0


def _rm_command(args) -> int:
    cfg = load_config()
    if args.session:
        path = session_path(cfg, args.session)
        if not path.exists():
            raise SystemExit(f"session not found: {args.session}")
        path.unlink()
        print(f"deleted session {args.session}: {path}")
        return 0

    if not args.model:
        raise SystemExit("rm requires a model name or --session NAME")

    name = normalize_model_name(args.model)
    installed = cfg.get("installed_models", {})
    meta = installed.get(name)
    if not meta:
        raise SystemExit(f"model not found: {args.model}")

    path = Path(meta.get("path", "")).expanduser()
    part = path.with_suffix(path.suffix + ".part")
    if path.exists():
        path.unlink()
        print(f"deleted {path}")
    if part.exists():
        part.unlink()
    parent = path.parent
    if parent.exists() and parent != models_dir(cfg):
        try:
            parent.rmdir()
        except OSError:
            pass
    installed.pop(name, None)
    save_config(cfg)
    return 0


def _sessions_command(args) -> int:
    cfg = load_config()
    rows = []
    for path in list_sessions(cfg):
        rows.append((path.stem, human_size(path.stat().st_size), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime)), str(path)))
    if not rows:
        print("no saved sessions")
        return 0
    name_width = max(len(row[0]) for row in rows + [("SESSION", "", "", "")])
    size_width = max(len(row[1]) for row in rows + [("", "SIZE", "", "")])
    print(f"{'SESSION':<{name_width}}  {'SIZE':>{size_width}}  UPDATED              PATH")
    for name, size, updated, path in rows:
        print(f"{name:<{name_width}}  {size:>{size_width}}  {updated}  {path}")
    return 0


def _registry_command(args) -> int:
    name_width = max(len(name) for name in registry_names() + ["MODEL"])
    print(f"{'MODEL':<{name_width}}  DESCRIPTION")
    for name in registry_names():
        print(f"{name:<{name_width}}  {MODEL_REGISTRY[name].description}")
    return 0


def _resolve_pull_target(model: str) -> tuple[str, str, str, str]:
    entry = get_entry(model)
    if entry:
        return entry.name, entry.url, entry.filename, entry.description

    parsed = urllib.parse.urlparse(model)
    if parsed.scheme in {"http", "https"}:
        model = normalize_direct_url(model)
        parsed = urllib.parse.urlparse(model)
        filename = Path(urllib.parse.unquote(parsed.path)).name
        if not filename.lower().endswith(".gguf"):
            raise SystemExit("direct URLs must point to a .gguf file")
        name = Path(filename).stem.lower()
        return name, model, filename, "direct GGUF URL"

    if "/" in model:
        return resolve_hf_repo(model)

    known = ", ".join(registry_names())
    raise SystemExit(f"unknown model: {model}\nknown models: {known}")


def _record_model(cfg: Dict[str, Any], name: str, path: Path, url: str, description: str) -> None:
    installed = cfg.setdefault("installed_models", {})
    installed[normalize_model_name(name)] = {
        "path": str(path),
        "url": url,
        "description": description,
        "size": path.stat().st_size if path.exists() else None,
        "updated": int(time.time()),
    }
    save_config(cfg)


def _resolve_model_path(cfg: Dict[str, Any], model: str) -> Path:
    candidate = Path(model).expanduser()
    if candidate.exists():
        if _is_under(candidate, models_dir(cfg)):
            return candidate
        raise SystemExit("local model paths outside ~/.diskllm/models are not used; run diskllm pull first")

    name = normalize_model_name(model)
    installed = cfg.get("installed_models", {})
    meta = installed.get(name)
    if not meta and "/" in model:
        repo, quant = parse_repo_spec(model)
        meta = installed.get(f"{repo}:{quant}".lower())
    if meta:
        path = Path(meta.get("path", "")).expanduser()
        if path.exists():
            if _is_under(path, models_dir(cfg)):
                return path
            raise SystemExit(f"model record points outside ~/.diskllm/models: {path}")

    entry = get_entry(name)
    if entry:
        expected = model_dir(cfg, entry.name) / entry.filename
        if expected.exists():
            _record_model(cfg, entry.name, expected, entry.url, entry.description)
            return expected
        raise SystemExit(f"model is not downloaded: {model}\nrun: diskllm pull {entry.name}")

    raise SystemExit(f"model not found: {model}")


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.expanduser().resolve())
        return True
    except ValueError:
        return False


def _quote_arg(arg: str) -> str:
    if not arg or any(ch.isspace() for ch in arg):
        return '"' + arg.replace('"', '\\"') + '"'
    return arg


if __name__ == "__main__":
    raise SystemExit(main())
