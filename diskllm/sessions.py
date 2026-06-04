"""Persistent llama-server slot sessions."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import sessions_dir


SESSION_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def validate_session_name(name: str) -> str:
    clean = name.strip()
    if not clean or not SESSION_RE.match(clean):
        raise SystemExit("session names may contain only letters, numbers, underscore, dash, and dot")
    return clean


def session_filename(name: str) -> str:
    return validate_session_name(name) + ".mmap"


def session_path(cfg: Dict[str, Any], name: str) -> Path:
    return sessions_dir(cfg) / session_filename(name)


def list_sessions(cfg: Dict[str, Any]) -> List[Path]:
    root = sessions_dir(cfg)
    if not root.exists():
        return []
    return sorted(root.glob("*.mmap"), key=lambda p: p.stat().st_mtime, reverse=True)


def restore_session(root_url: str, cfg: Dict[str, Any], name: Optional[str], slot_id: int = 0) -> bool:
    if not name:
        return False
    filename = session_filename(name)
    path = session_path(cfg, name)
    if not path.exists():
        print(f"session {name}: new session")
        return False
    result = _slot_action(root_url, slot_id, "restore", filename)
    print(f"session {name}: restored {result.get('n_restored', 0)} tokens")
    return True


def save_session(root_url: str, cfg: Dict[str, Any], name: Optional[str]) -> bool:
    if not name:
        return False
    filename = session_filename(name)
    target = session_path(cfg, name)
    tmp_filename = f"{filename}.{os.getpid()}.tmp"
    tmp_path = sessions_dir(cfg) / tmp_filename
    slot_ids = _candidate_slot_ids(root_url)
    last_error = None
    saw_empty_slot = False
    for slot_id in slot_ids:
        try:
            result = _slot_action(root_url, slot_id, "save", tmp_filename)
            n_saved = result.get("n_saved", 0)
            if isinstance(n_saved, int) and n_saved > 0:
                tmp_path.replace(target)
                print(f"session {name}: saved {n_saved} tokens")
                return True
            saw_empty_slot = True
            _unlink_if_exists(tmp_path)
        except Exception as exc:  # noqa: BLE001 - endpoint errors vary by llama.cpp build
            last_error = exc
            _unlink_if_exists(tmp_path)
    if saw_empty_slot:
        print(f"session {name}: no active tokens to save")
        return False
    if last_error:
        print(f"session {name}: save failed: {last_error}")
    return False


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _candidate_slot_ids(root_url: str) -> List[int]:
    try:
        with urllib.request.urlopen(f"{root_url.rstrip('/')}/slots", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return [0]

    slots = data.get("slots", data) if isinstance(data, dict) else data
    if not isinstance(slots, list):
        return [0]

    ranked = []
    for item in slots:
        if not isinstance(item, dict):
            continue
        slot_id = item.get("id", item.get("id_slot"))
        if not isinstance(slot_id, int):
            continue
        score = 0
        for key in ("n_tokens", "n_prompt_tokens", "n_past", "tokens_evaluated", "tokens_predicted"):
            value = item.get(key)
            if isinstance(value, int):
                score = max(score, value)
        ranked.append((score, slot_id))
    if not ranked:
        return [0]
    return [slot_id for _, slot_id in sorted(ranked, reverse=True)]


def _slot_action(root_url: str, slot_id: int, action: str, filename: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{root_url.rstrip('/')}/slots/{slot_id}?action={action}",
        data=json.dumps({"filename": filename}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(body or str(exc)) from exc
