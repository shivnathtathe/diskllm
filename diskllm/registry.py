"""Built-in DiskLLM model registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelEntry:
    name: str
    url: str
    filename: str
    description: str


MODEL_REGISTRY: Dict[str, ModelEntry] = {
    "qwen2.5:3b": ModelEntry(
        name="qwen2.5:3b",
        url="https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf?download=true",
        filename="Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        description="Qwen2.5 3B Instruct Q4_K_M GGUF",
    ),
    "qwen2.5:7b": ModelEntry(
        name="qwen2.5:7b",
        url="https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf?download=true",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        description="Qwen2.5 7B Instruct Q4_K_M GGUF",
    ),
    "qwen2.5:14b": ModelEntry(
        name="qwen2.5:14b",
        url="https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf?download=true",
        filename="Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        description="Qwen2.5 14B Instruct Q4_K_M GGUF",
    ),
    "lfm2.5:8b": ModelEntry(
        name="lfm2.5:8b",
        url="https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf?download=true",
        filename="LFM2.5-8B-A1B-Q4_K_M.gguf",
        description="LiquidAI LFM2.5 8B A1B Q4_K_M GGUF",
    ),
}


def normalize_model_name(name: str) -> str:
    return name.strip().lower()


def get_entry(name: str) -> Optional[ModelEntry]:
    return MODEL_REGISTRY.get(normalize_model_name(name))


def registry_names() -> list[str]:
    return sorted(MODEL_REGISTRY)
