import json

from diskllm.ollama import ollama_blob_path, ollama_manifest_path, pull_from_ollama


def test_ollama_manifest_paths(tmp_path):
    assert ollama_manifest_path("qwen2.5:7b", tmp_path) == tmp_path / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / "7b"
    assert ollama_manifest_path("user/model:tag", tmp_path) == tmp_path / "manifests" / "registry.ollama.ai" / "user" / "model" / "tag"
    assert ollama_blob_path("sha256:abc123", tmp_path) == tmp_path / "blobs" / "sha256-abc123"


def test_pull_from_ollama_imports_gguf_blob(tmp_path, monkeypatch):
    ollama_root = tmp_path / "ollama"
    digest = "sha256:abc123"
    blob = ollama_blob_path(digest, ollama_root)
    manifest = ollama_manifest_path("qwen2.5:7b", ollama_root)
    blob.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    blob.write_bytes(b"GGUF" + b"\0" * 64)
    manifest.write_text(
        json.dumps(
            {
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:small", "size": 1},
                    {"mediaType": "application/vnd.ollama.image.model", "digest": digest, "size": blob.stat().st_size},
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = {
        "models_dir": str(tmp_path / "diskllm" / "models"),
        "kv_cache_dir": str(tmp_path / "diskllm" / "kv_cache"),
        "sessions_dir": str(tmp_path / "diskllm" / "sessions"),
        "bin_dir": str(tmp_path / "diskllm" / "bin"),
        "logs_dir": str(tmp_path / "diskllm" / "logs"),
    }
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        class Result:
            returncode = 0
        return Result()

    monkeypatch.setenv("OLLAMA_MODELS", str(ollama_root))
    monkeypatch.setattr("diskllm.ollama.ollama_command", lambda: "ollama")
    monkeypatch.setattr("diskllm.ollama.subprocess.run", fake_run)

    name, target, description = pull_from_ollama(cfg, "qwen2.5:7b")

    assert calls == [["ollama", "--version"], ["ollama", "pull", "qwen2.5:7b"]]
    assert name == "qwen2.5:7b"
    assert target.exists()
    assert target.read_bytes().startswith(b"GGUF")
    assert "Ollama model qwen2.5:7b" in description
