# Notes on this run (track: custom)

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), status complete, 21/21 required requests, sanity 11/12. One run, all
scheduled outcomes kept; no other repetition was made or left out.

## Why "custom"

The model is the Unsloth GGUF route (`unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ4_XS, both shards plus `mmproj-BF16`). It was set
up with `START-HERE.bat --gguf-file shard1=… --gguf-file shard2=… --gguf-file mmproj=… --vision cpu --context 131072
--kv int8 --mtp on`, so it is not a release `.strata` tier. The run config then differs from the setup's in these entries
(`config.json` has the full engine arguments):

| Entry | Setup wrote | This run | Measured reason (own harness, single-flag A/B, two rounds) |
|---|---|---|---|
| `--prefill` | 4096 | auto | prompt +6 % at 30K tokens |
| `--kv-resident 16384` | present | removed, `--kv-grow` added | same speed, +1.5 GiB free RAM |
| `--ple-io` | (policy chose `ram`, 10.7 GiB locked) | direct | same speed from an NVMe SSD, +11 GiB free RAM |
| `vision.max_tokens` | 300 (CPU reader) | 1024 | small text in pictures (not used by this suite) |
| `effort` / sampling | high / none | high / T 1.0, top_p 0.95, top_k 20 | model card values (the suite sends its own) |
| `idle_unload_s` | none | 600 | operation only |

The same flags were measured one at a time against the setup config; numbers and method are in the comment on
Niko1221/Strata#7953. The baseline is a standard-suite run with the unchanged setup config (track default), in
`2026-12-06-standard-rtx-4070-ti-20261206T084831Z-8a415bcd`. Not changed: `--spec 3` (2 and 4 were not faster), `--vram-reserve-mib 512`.

## Not measured / limitations

- Background load: not measured (Windows desktop session; no other benchmark or model server ran).
- Model and source revisions: not passed to the runner (`null` in `results.json`); the file hashes are recorded.
- The engine is the official prebuilt `strata-q4-lite` 0.1.74 (windows, cuda13) fetched by setup; the report's
  "source build" label comes from the runner.
- Redaction: local drive paths in `engine.log` and the `--out` path in `results.json` were replaced with `<data>`,
  `<gguf>` and `<out>`; the artifact hashes in `results.json` and `SHA256SUMS` were computed after that.
