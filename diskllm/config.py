"""DiskLLM configuration and storage paths."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict


CONFIG_VERSION = 1


def diskllm_home() -> Path:
    return Path(os.environ.get("DISKLLM_HOME", Path.home() / ".diskllm")).expanduser()


def default_config() -> Dict[str, Any]:
    home = diskllm_home()
    return {
        "version": CONFIG_VERSION,
        "models_dir": str(home / "models"),
        "kv_cache_dir": str(home / "kv_cache"),
        "sessions_dir": str(home / "sessions"),
        "bin_dir": str(home / "bin"),
        "logs_dir": str(home / "logs"),
        "port": 8080,
        "ctx": 65536,
        "kv_window": 2048,
        "llama_server": None,
        "llama_server_url": None,
        "installed_models": {},
    }


def config_path() -> Path:
    return diskllm_home() / "config.json"


def load_config() -> Dict[str, Any]:
    cfg_path = config_path()
    cfg = default_config()
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        cfg.update(loaded)
        cfg.setdefault("installed_models", {})
    ensure_dirs(cfg)
    save_config(cfg)
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    cfg_path = config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")


def ensure_dirs(cfg: Dict[str, Any] | None = None) -> None:
    cfg = cfg or default_config()
    for key in ("models_dir", "kv_cache_dir", "sessions_dir", "bin_dir", "logs_dir"):
        Path(cfg[key]).expanduser().mkdir(parents=True, exist_ok=True)


def models_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["models_dir"]).expanduser()


def kv_cache_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["kv_cache_dir"]).expanduser()


def sessions_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["sessions_dir"]).expanduser()


def logs_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["logs_dir"]).expanduser()


def bin_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["bin_dir"]).expanduser()


def safe_model_dir_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name.strip()).strip("-") or "model"


def model_dir(cfg: Dict[str, Any], name: str) -> Path:
    return models_dir(cfg) / safe_model_dir_name(name.lower())


def human_size(size: int | None) -> str:
    if size is None:
        return "unknown"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"
