"""HuggingFace GGUF model resolution."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .download import USER_AGENT


DEFAULT_QUANT = "Q4_K_M"


@dataclass(frozen=True)
class HfFile:
    path: str
    size: Optional[int]


def parse_repo_spec(spec: str) -> tuple[str, str]:
    repo = spec.strip()
    quant = DEFAULT_QUANT
    if ":" in repo:
        repo_part, quant_part = repo.rsplit(":", 1)
        if "/" in repo_part and quant_part:
            repo = repo_part
            quant = quant_part
    return repo, quant


def resolve_hf_repo(spec: str) -> tuple[str, str, str, str]:
    repo, quant = parse_repo_spec(spec)
    files = list_gguf_files(repo)
    selected = select_gguf(files, quant)
    filename = Path(selected.path).name
    url = resolve_url(repo, selected.path)
    name = f"{repo}:{quant}".lower()
    description = f"HuggingFace GGUF {repo} {quant}"
    return name, url, filename, description


def list_gguf_files(repo: str) -> List[HfFile]:
    api_repo = urllib.parse.quote(repo, safe="/")
    url = f"https://huggingface.co/api/models/{api_repo}/tree/main?recursive=1"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    files = []
    for item in data:
        path = item.get("path")
        if item.get("type") == "file" and isinstance(path, str) and path.lower().endswith(".gguf"):
            size = item.get("size") if isinstance(item.get("size"), int) else None
            files.append(HfFile(path=path, size=size))
    if not files:
        raise SystemExit(f"no GGUF files found in HuggingFace repo: {repo}")
    return files


def select_gguf(files: List[HfFile], quant: str) -> HfFile:
    quant_upper = quant.upper()
    matches = [f for f in files if quant_upper in Path(f.path).name.upper()]
    if matches:
        return sorted(matches, key=lambda f: (f.size or 0, f.path))[0]

    if quant_upper == DEFAULT_QUANT:
        preferred = ["Q4_K_S", "Q4_0", "IQ4_XS", "Q5_K_M"]
        for fallback in preferred:
            matches = [f for f in files if fallback in Path(f.path).name.upper()]
            if matches:
                selected = sorted(matches, key=lambda f: (f.size or 0, f.path))[0]
                print(f"Q4_K_M not found; using {Path(selected.path).name}")
                return selected

    available = ", ".join(Path(f.path).name for f in files[:20])
    raise SystemExit(f"no GGUF matching quant {quant} found. Available: {available}")


def resolve_url(repo: str, file_path: str) -> str:
    repo_part = urllib.parse.quote(repo, safe="/")
    file_part = "/".join(urllib.parse.quote(part, safe="") for part in file_path.split("/"))
    return f"https://huggingface.co/{repo_part}/resolve/main/{file_part}?download=true"


def normalize_direct_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.lower() == "huggingface.co" and "/blob/" in parsed.path:
        path = parsed.path.replace("/blob/", "/resolve/", 1)
        return urllib.parse.urlunparse(parsed._replace(path=path))
    return url
