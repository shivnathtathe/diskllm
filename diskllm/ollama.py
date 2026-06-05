"""Ollama-backed model import for DiskLLM."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from .config import model_dir, safe_model_dir_name
from .registry import get_entry, normalize_model_name


class OllamaError(RuntimeError):
    """Raised when an Ollama pull/import cannot be completed."""


def ollama_installed() -> bool:
    command = ollama_command()
    if not command:
        return False
    try:
        result = subprocess.run(
            [command, "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def ollama_command() -> Optional[str]:
    configured = os.environ.get("DISKLLM_OLLAMA")
    if configured:
        return configured
    for command in ("ollama", "ollama.exe"):
        found = shutil.which(command)
        if found:
            return found
    if _is_wsl():
        for candidate in Path("/mnt/c/Users").glob("*/AppData/Local/Programs/Ollama/ollama.exe"):
            if candidate.exists():
                return str(candidate)
    return None


def pull_from_ollama(cfg: Dict[str, Any], model: str) -> tuple[str, Path, str]:
    command = ollama_command()
    if not command or not ollama_installed():
        raise OllamaError("ollama is not installed or not on PATH")

    print(f"pulling {model} with Ollama")
    try:
        subprocess.run([command, "pull", model], check=True)
    except (FileNotFoundError, OSError) as exc:
        raise OllamaError(f"failed to run ollama: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise OllamaError(f"ollama pull failed for {model}: exit code {exc.returncode}") from exc

    name = _diskllm_model_name(model)
    manifest_path = ollama_manifest_path(model)
    manifest = _read_manifest(manifest_path)
    layer = _select_model_layer(manifest)
    blob = ollama_blob_path(layer["digest"])
    if not blob.exists():
        raise OllamaError(f"ollama blob not found: {blob}")
    if not _is_gguf(blob):
        raise OllamaError(f"ollama model blob is not a GGUF file: {blob}")

    filename = f"{safe_model_dir_name(name)}-ollama.gguf"
    target = model_dir(cfg, name) / filename
    action = _link_or_copy(blob, target)
    digest = layer.get("digest", "unknown")
    print(f"{action} ollama blob {digest} to {target}")
    return name, target, f"Ollama model {model} ({digest})"


def ollama_models_dir() -> Path:
    configured = os.environ.get("OLLAMA_MODELS")
    if configured:
        return Path(configured).expanduser()
    if _is_wsl():
        for candidate in Path("/mnt/c/Users").glob("*/.ollama/models"):
            if candidate.exists():
                return candidate
    return Path.home() / ".ollama" / "models"


def _is_wsl() -> bool:
    return platform.system() == "Linux" and "microsoft" in platform.release().lower()


def ollama_manifest_path(model: str, root: Optional[Path] = None) -> Path:
    root = root or ollama_models_dir()
    parts, tag = _parse_ollama_ref(model)
    return root / "manifests" / Path(*parts) / tag


def ollama_blob_path(digest: str, root: Optional[Path] = None) -> Path:
    root = root or ollama_models_dir()
    return root / "blobs" / digest.replace(":", "-")


def _diskllm_model_name(model: str) -> str:
    entry = get_entry(model)
    if entry:
        return entry.name
    return normalize_model_name(model)


def _parse_ollama_ref(model: str) -> tuple[list[str], str]:
    ref = model.strip()
    if not ref or "://" in ref:
        raise OllamaError(f"not an Ollama model reference: {model}")

    path, tag = _split_tag(ref)
    parts = [part for part in path.split("/") if part]
    if not parts:
        raise OllamaError(f"not an Ollama model reference: {model}")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", parts[0]]
    elif len(parts) == 2:
        first = parts[0]
        if "." in first or ":" in first or first == "localhost":
            parts = [first, "library", parts[1]]
        else:
            parts = ["registry.ollama.ai", parts[0], parts[1]]
    return parts, tag


def _split_tag(ref: str) -> tuple[str, str]:
    slash = ref.rfind("/")
    colon = ref.rfind(":")
    if colon > slash:
        return ref[:colon], ref[colon + 1 :] or "latest"
    return ref, "latest"


def _read_manifest(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise OllamaError(f"ollama manifest not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise OllamaError(f"invalid ollama manifest: {path}")
    return data


def _select_model_layer(manifest: Dict[str, Any]) -> Dict[str, Any]:
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        raise OllamaError("ollama manifest has no layers")

    candidates = [layer for layer in layers if isinstance(layer, dict) and layer.get("digest")]
    for layer in candidates:
        media_type = str(layer.get("mediaType", ""))
        if media_type.endswith(".model") or ".image.model" in media_type:
            return layer
    if candidates:
        return max(candidates, key=lambda layer: int(layer.get("size") or 0))
    raise OllamaError("ollama manifest has no model blob")


def _is_gguf(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(4) == b"GGUF"


def _link_or_copy(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == source.stat().st_size and _is_gguf(target):
        return "reused"

    tmp = target.with_suffix(target.suffix + ".part")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass

    try:
        os.link(source, tmp)
        action = "linked"
    except OSError:
        shutil.copy2(source, tmp)
        action = "copied"
    tmp.replace(target)
    return action
