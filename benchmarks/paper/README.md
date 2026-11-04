# DiskLLM paper evidence

This is a curated release of existing observations, not a new benchmark run or an independent reproduction. Table numbering refers to the five-page **DiskLLM: A File-Backed Bounded KV Cache for CPU LLM Inference on Consumer Hardware** draft reviewed during preparation of this release.

## Evidence index

| Paper material | Evidence | Coverage |
|---|---|---|
| Table I, historical memory summary; Figure 1 | [Historical benchmark document](snapshots/benchmarks.md) | Summary-only for the full table. Approximate baseline numbers and sampling stages are not consistently recoverable. No complete matched raw dataset is claimed. |
| Table II, Qwen-labelled live throughput | [Original-name log](logs/llama-server-verify.stderr.log) | 100/120/99/120 generated tokens at 4.48/4.72/4.52/4.19 tok/s. SSD warning present. Original model is identified by the `2bada8...` blob path; original manifest has not been recovered here. |
| Table II, LFM stock 9.90 tok/s | [Stock log](logs/lfm-stock-server-20260604-002658.stderr.log) | 350 tokens in 35.36398 seconds. Historical LFM blob `63c9be...`. |
| Table II, LFM 8.89/9.40/10.04 tok/s | [Interactive log](logs/gemma-client-server-20260604-000848.stderr.log) | 220/350/220 tokens. Despite its filename this log uses the same historical LFM blob. Backend attribution remains unverified; filename and present-day launch scripts do not prove historical flags. |
| Table III, session persistence; Figure 3 | [Historical benchmark document](snapshots/benchmarks.md#session-restore-smoke-test) | Summary of one smoke-test pair. Complete original save/restore event logs have not been recovered in this package. Do not substitute ordinary prompt-cache events for restart persistence evidence. |
| Table IV, repacking | [Structured results](results/repacking.json), [per-configuration logs](logs/repacking/) | Includes original and reversed order, samples, commands, output text, and acceptance decision. Repacking was rejected. |
| Later LFM reproduction paragraph | [Structured results](results/lfm_profile.json), [last retained log](logs/lfm_profile_last_retained.log) | Four JSON observations. The shared log path was overwritten; the retained log supports only the final stock MCP-prompt run (220 tokens, 5.07 tok/s). |
| Table V, storage figures | [Historical README excerpt source](snapshots/project-readme.md#benchmarks) | Reported summary only. IO request sizes, cache state, queue depth and physical-device throughput attribution are not established. |
| Figure 2, historical model throughput | [Historical benchmark document](snapshots/benchmarks.md) | Cross-configuration summary, not a matched speedup study. |
| Appendix exploratory values | Paper's conversation-derived summary | No additional raw evidence recovered; not independently validated by this release. |

## Additional paired observations

The `lfm-stock-256k-large-20260604-083604` and `lfm-diskllm-256k-large-20260604-084032` logs and sampling CSVs are included under [logs](logs/). Both actually identify the `2bada8...` blob, notwithstanding their `lfm` filenames. They requested 262,144 context, were slot-capped to 32,768, and processed 1,051 prompt tokens plus four generated tokens. They do not demonstrate fully populated 256K history or sustained generation performance.

CSV `WorkingSet` and `PrivateMemory` fields are byte counts; `Cpu` is cumulative process CPU time in seconds. The accompanying `measure_256k_context.ps1` snapshot describes sampling and peak calculation, but its current default arguments do not prove the arguments used for each historical run.

## Interpretation and limitations

- Private process memory excludes some file-backed resident pages. It is not total physical RAM consumption. Original MB labels are retained; many scripts divide by 1024 squared (MiB).
- Configured context is not populated context. SSD mode bounds attention KV allocation with `min(n_ctx_seq, kv_window)`; the common window is 2,048 positions.
- Reported memory comparisons combine changing attention capacity/semantics with changing buffer backing. An equal-window RAM control is not supplied.
- Later LFM profiler memory measurements are post-request snapshots, not sampled peaks. Historical observations span different sampling stages.
- Output quality beyond the retained attention window and exact full-history equivalence are not demonstrated. Repacking's simple output checks do not establish exact token agreement.
- The downloaded LFM model and older Ollama LFM blob differ; raw completion requests also differ from historical chat requests. Their speed differences remain unexplained.
- No async-prefetch speedup, DGX Spark suite, or verified 40 tok/s single-user 7B result is included.
- These files are historical observations. A copied harness is not evidence that every result was produced by precisely that source revision.

## Integrity and privacy

[manifest.json](manifest.json) lists each original relative source path, original-byte SHA-256, published-byte SHA-256, sizes, evidence category, and applied transformations. The packaging commit is recorded as source-checkout context, not as the historical run revision.

Windows user-directory prefixes have been replaced with `<USER_HOME>`; JSON string escaping is preserved. This includes path strings in archived scripts. Those scripts are reference snapshots and require local path adaptation before execution. Original model/blob names, measured values and timing lines are preserved. Text is normalized to UTF-8 with LF line endings. The package is therefore a disclosed sanitized copy, not a byte-identical raw export.

JSON internal runtime/log paths are historical references, not functioning links in this package. Use this index and the manifest to locate published copies. No model weights, executables, KV mmap files, session contents, or private paper drafts are included.

Original log trailing whitespace is retained. Package-local Git attributes disable line-ending conversion so manifest hashes remain valid on Windows and POSIX checkouts. Links inside historical document snapshots retain their original context; use this index for navigation within the release.

## Verification

Run from any directory:

```sh
python /path/to/benchmarks/paper/verify.py
```

This validates published payload hashes and sizes, JSON/CSV parsing, and selected paper throughput/decision anchors. It does not rerun inference or authenticate the original measurements independently.

## Harness snapshots

[scripts](scripts/) contains the Phase 1 harness, prompt set, tests, later LFM profiler and tests, plus the historical memory-measurement script. Backend builds and model files must be supplied separately. Review paths before running: the original harnesses can replace their configured runtime directories, and the LFM profiler reuses a log path. No script is automatically executed by downloading this package.
