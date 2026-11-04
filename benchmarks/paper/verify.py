"""Verify published payloads, formats, and selected paper evidence anchors."""
import csv
import hashlib
import io
import json
import re
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    seen = set()
    for record in manifest["files"]:
        rel = record["published_path"]
        path = (root / rel).resolve()
        assert path.is_relative_to(root) and rel not in seen, rel
        seen.add(rel)
        data = path.read_bytes()
        assert len(data) == record["published_bytes"], rel
        assert hashlib.sha256(data).hexdigest() == record["published_sha256"], rel
        text = data.decode("utf-8")
        assert not re.search(r"C:(?:\\{1,2}|/)Users(?:\\{1,2}|/)[A-Za-z0-9_.~-]+", text, re.I), rel
        if path.suffix == ".json":
            json.loads(text)
        if rel.endswith(".samples.csv"):
            rows = list(csv.DictReader(io.StringIO(text)))
            assert rows and {"WorkingSet", "PrivateMemory", "Cpu"} <= rows[0].keys(), rel
            for row in rows:
                assert int(row["WorkingSet"]) >= 0 and int(row["PrivateMemory"]) >= 0
    anchors = {
        "logs/llama-server-verify.stderr.log": ["4.48 tokens per second", "4.72 tokens per second", "4.52 tokens per second", "4.19 tokens per second"],
        "logs/lfm-stock-server-20260604-002658.stderr.log": ["9.90 tokens per second"],
        "logs/gemma-client-server-20260604-000848.stderr.log": ["8.89 tokens per second", "9.40 tokens per second", "10.04 tokens per second"],
        "logs/lfm_profile_last_retained.log": ["5.07 tokens per second", "17 tokens"],
    }
    for rel, values in anchors.items():
        text = (root / rel).read_text(encoding="utf-8")
        assert all(value in text for value in values), rel
    results = json.loads((root / "results/repacking.json").read_text(encoding="utf-8"))
    assert results["acceptance"]["decision"] == "reject"
    later = json.loads((root / "results/lfm_profile.json").read_text(encoding="utf-8"))
    assert len(later) == 4
    print(f"PASS: {len(seen)} payload hashes/sizes, redactions, JSON/CSV parsing, throughput anchors and decision checked.")


if __name__ == "__main__":
    main()
