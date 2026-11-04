"""Export an explicit allowlist from a local checkout; never run inference.

Usage: python benchmarks/paper/assemble.py --source-root PATH
Refuses to overwrite published payloads. Originals stay untouched.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

HOME = re.compile(r"C:(?P<sep>\\{1,2}|/)Users(?P=sep)[A-Za-z0-9_.~-]+", re.I)
SECRET = re.compile(r"(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,}|Bearer\s+[A-Za-z0-9._-]{20,})")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selections():
    pairs = [
        ("benchmarks/results.json", "results/repacking.json", "structured-result"),
        ("benchmarks/lfm_profile_results.json", "results/lfm_profile.json", "structured-result"),
        ("docs/benchmarks.md", "snapshots/benchmarks.md", "historical-summary"),
        ("README.md", "snapshots/project-readme.md", "historical-summary"),
        ("benchmarks/runtime/lfm_profile/server.log", "logs/lfm_profile_last_retained.log", "last-retained-log"),
    ]
    for name in ["llama-server-verify.stderr.log", "lfm-stock-server-20260604-002658.stderr.log",
                 "gemma-client-server-20260604-000848.stderr.log"]:
        pairs.append((name, "logs/" + name, "historical-server-log"))
    for stem in ["lfm-stock-256k-large-20260604-083604", "lfm-diskllm-256k-large-20260604-084032"]:
        for ext in [".stderr.log", ".samples.csv"]:
            pairs.append((stem + ext, "logs/" + stem + ext, "paired-context-observation"))
    for order in ["", "reverse-order/"]:
        for mode in ["baseline", "step1_repack"]:
            for context in ["65536", "262144"]:
                tail = f"{order}{mode}/{context}/server.log"
                pairs.append(("benchmarks/runtime/" + tail, "logs/repacking/" + tail, "repacking-server-log"))
    for name in ["phase1_step1.py", "test_phase1_step1.py", "lfm_profile.py", "test_lfm_profile.py", "prompts.json", "__init__.py"]:
        pairs.append(("benchmarks/" + name, "scripts/benchmarks/" + name, "harness-snapshot"))
    pairs.append(("measure_256k_context.ps1", "scripts/measure_256k_context.ps1", "harness-snapshot"))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    output = Path(__file__).resolve().parent
    pending = []
    for source, dest, category in selections():
        original = (root / source).read_bytes()
        if len(original) > 5_000_000:
            raise ValueError(f"Unexpected large evidence file: {source}")
        text = original.decode("utf-8-sig").replace("\r\n", "\n")
        text, count = HOME.subn("<USER_HOME>", text)
        if SECRET.search(text):
            raise ValueError(f"Credential-like content requires review: {source}")
        if dest.endswith(".json"):
            json.loads(text)
        target = output / dest
        if target.exists():
            raise FileExistsError(target)
        published = text.encode("utf-8")
        pending.append((target, published, {
            "source_path": source, "published_path": dest, "category": category,
            "source_sha256": sha(original), "published_sha256": sha(published),
            "source_bytes": len(original), "published_bytes": len(published),
            "user_directory_replacements": count,
            "transformation": "UTF-8/LF normalization; user-directory prefix redaction",
        }))
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    for target, data, _ in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    manifest_path.write_text(json.dumps({
        "schema_version": 1, "source_checkout_head_at_packaging": revision,
        "historical_run_revision_inferred_from_checkout": False,
        "files": [item[2] for item in pending],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(pending)} evidence files ({sum(len(x[1]) for x in pending):,} bytes)")


if __name__ == "__main__":
    main()
