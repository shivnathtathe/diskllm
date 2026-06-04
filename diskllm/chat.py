"""OpenAI-compatible terminal chat client."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Dict, Iterable, List, Optional


EMPTY_THINK_LINE_RE = re.compile(r"(?m)^[ \t]*<think>[ \t\r\n]*</think>[ \t]*(?:\r?\n)?")
STREAM_FILTER_TAIL = 64


def terminal_chat(
    base_url: str,
    *,
    max_tokens: int = 500,
    thinking_budget_tokens: Optional[int] = 0,
) -> None:
    print("DiskLLM Client - Powered by SSD")
    print("Type 'exit' to quit\n")
    history: List[Dict[str, str]] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})
        print("AI: ", end="", flush=True)
        response_text = stream_chat_completion(
            base_url,
            history,
            max_tokens=max_tokens,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        print()
        history.append({"role": "assistant", "content": response_text})


def stream_chat_completion(
    base_url: str,
    messages: Iterable[Dict[str, str]],
    *,
    max_tokens: int,
    thinking_budget_tokens: Optional[int] = 0,
) -> str:
    body = {
        "model": "diskllm",
        "messages": list(messages),
        "max_tokens": max_tokens,
        "stream": True,
    }
    if thinking_budget_tokens is not None:
        body["thinking_budget_tokens"] = thinking_budget_tokens

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    response_text = ""
    reasoning_text = ""
    pending_content = ""
    with urllib.request.urlopen(req, timeout=None) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            if not payload:
                continue
            chunk = json.loads(payload)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            content = delta.get("content")
            reasoning = delta.get("reasoning_content")
            if content:
                pending_content += content
                pending_content = _clean_empty_think_blocks(pending_content)
                if not response_text:
                    pending_content = pending_content.lstrip("\r\n")
                emit_length = max(0, len(pending_content) - STREAM_FILTER_TAIL)
                if emit_length:
                    text = pending_content[:emit_length]
                    print(text, end="", flush=True)
                    response_text += text
                    pending_content = pending_content[emit_length:]
            elif reasoning:
                reasoning_text += reasoning

    pending_content = _clean_empty_think_blocks(pending_content)
    if not response_text:
        pending_content = pending_content.lstrip("\r\n")
    if pending_content:
        print(pending_content, end="", flush=True)
        response_text += pending_content
    if not response_text and reasoning_text:
        print(reasoning_text, end="", flush=True)
        response_text = reasoning_text
    return response_text


def _clean_empty_think_blocks(text: str) -> str:
    return EMPTY_THINK_LINE_RE.sub("", text)
