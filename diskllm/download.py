"""Small resumable downloader for GGUF files and binaries."""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from .config import human_size


CHUNK_SIZE = 8 * 1024 * 1024
USER_AGENT = "diskllm/0.1.1 (+https://github.com/shivnathtathe/diskllm)"


def download_file(url: str, dest: Path, label: Optional[str] = None) -> Path:
    dest = dest.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    label = label or dest.name

    offset = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if offset and exc.code in (416, 400):
            tmp.unlink(missing_ok=True)
            offset = 0
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            resp = urllib.request.urlopen(req, timeout=60)
        else:
            raise

    status = getattr(resp, "status", None)
    if offset and status != 206:
        tmp.unlink(missing_ok=True)
        offset = 0
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        resp = urllib.request.urlopen(req, timeout=60)

    total = _content_length(resp)
    if total is not None:
        total += offset

    mode = "ab" if offset else "wb"
    downloaded = offset
    last_report = 0.0
    started = time.perf_counter()

    print(f"pulling {label}")
    if offset:
        print(f"resuming at {human_size(offset)}")

    with tmp.open(mode + ("" if "b" in mode else "b")) as f:
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = time.perf_counter()
            if now - last_report >= 0.75:
                _print_progress(downloaded, total, started)
                last_report = now

    _print_progress(downloaded, total, started, finished=True)
    tmp.replace(dest)
    return dest


def _content_length(resp) -> Optional[int]:
    value = resp.headers.get("Content-Length")
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _print_progress(bytes_done: int, total: Optional[int], started: float, finished: bool = False) -> None:
    elapsed = max(time.perf_counter() - started, 1e-9)
    rate = bytes_done / elapsed
    if total:
        pct = min(100.0, (bytes_done / total) * 100.0)
        bar_width = 28
        filled = min(bar_width, int((bytes_done / total) * bar_width))
        bar = "#" * filled + "-" * (bar_width - filled)
        line = f"\r[{bar}] {pct:6.2f}%  {human_size(bytes_done)} / {human_size(total)}  {human_size(int(rate))}/s"
    else:
        line = f"\r{human_size(bytes_done)}  {human_size(int(rate))}/s"
    sys.stdout.write(line)
    if finished:
        sys.stdout.write("\n")
    sys.stdout.flush()
