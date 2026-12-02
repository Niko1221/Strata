# Operator notes for run `20261202T124525Z-b53fabf0`

Hardware, software, model, quantization and configuration are identical to
`../2026-12-02-standard-rx-6800-xt-d7e9550b/`; `config.json` is byte-identical between the two runs, and the facts
the runner could not read (HIP 7.17, missing repository revisions, expert-cache sizes, `pcie_frac` history) are
written up in that folder's `OPERATOR-NOTES.md`. Same engine instance, no restart between the two runs.

The generated `README.md`, `results.json`, `outputs.jsonl` and `config.json` are unedited, and as in the other run
`results.json` lists no `engine_log` artifact because `--no-start` was used. The `engine.log` published here is that
same serving log, byte-identical to the other folder (sha256 `459b011aaecdcb80f08c45ded125f140c7a1da6db274a1d3ee30028481244426`), redacted the same way; it covers startup
at 12:16Z, both runs and the operator's agent traffic.

## How this run was made

- Command, verbatim from `results.json`:

  ```text
  strata bench run --profile app-1 --no-start --suite standard-v1 --optional-concurrency --track custom --quantization IQ3_S
  --track-notes Engine 0.1.70-windows-x86_64-hip-rdna2 (release package, not a source build); HIP runtime 7.17 (amdhip64_7.dll 10.0.3686.0) shipped inside the engine package, no system ROCm installed; RX 6800 XT 16GB gfx1030 driver 32.0.21045.29003; Ryzen 5 5600X (AVX2 only); 127.9 GiB RAM; model on NVMe (KINGSTON SA2000M8 1TB); Qwen3.8-Flash-Next GSQ-RCO IQ3_S split GGUF (54.8 GB) + PLE gguf (28.8 GB, table pinned in RAM via --ple-io ram auto); prepared pack D:/models/packs/iq3_s; custom expert-profile.bin 24576 ranked pairs; deviating from setup defaults: --max-context 131072 --kv int8 --kv-resident 32768 --vram-reserve-mib 1536 --prompt-cache-spread --ple-gguf --draft dflash2 (q4_0-selq4 pack, --spec 6 --draft-conf 0.35, --draft-fallback none, no MTP layer served) --conversation-cache-mib 25344; expert cache auto -> 3968 slots 7.57 GiB, prompt path borrows 1444 slots (2.73 GiB); pcie_frac auto 0.55 -> 0.40; one serving slot (DFlash2 single-slot model)
  --custom-pack prepared pack D:\models\packs\iq3_s (tokenizer + dense.bin 1466 MiB, 302 canonical tensors served natively); expert-profile.bin built for 24576 slots; dflash2 draft pack q4_0-selq4 with draft_vocab.bin
  --background Strata desktop app connected to the same server (1 slot); the agent conversation was idle during this run so no non-benchmark inference requests were issued while measuring
  --json
  ```

- `--no-start` again, so the run used the app's already-running instance. The difference against the earlier run is
  that the reporter's agent conversation was deliberately kept idle: no non-benchmark inference request was issued
  while measuring, and nothing else used the machine.

## Why this run is nonconforming

With no other traffic, the engine served each corpus repetition almost entirely out of the parked conversation
cache, and the runner excluded the whole performance phase because the reuse exceeds the 50-token shared template
prefix:

```text
strata serve: prompt 4089 tokens = 4084 reused + 5 read in 443 ms (11.3 tok/s)
strata serve: prompt 16382 tokens = 16377 reused + 5 read in 636 ms (7.9 tok/s)
strata serve: prompt 16390 tokens = 16385 reused + 5 read in 644 ms (7.8 tok/s)
strata serve: prompt 335 tokens = 330 reused + 5 read in 383 ms (10.3 tok/s)
```

The evidence is kept here rather than discarded, as the protocol asks. The consequence is a limitation of the
harness plus this configuration: with `--prompt-cache-spread` and `--conversation-cache-mib 25344`, a **quiet**
machine cannot produce conforming `standard-v1` prompt numbers, because the corpus repeats the same prompt three
times per case. Something would have to flush the prompt and conversation caches between repetitions, or the
request would need a cache-bypass switch. The only conforming performance numbers from this machine are therefore
in `../2026-12-02-standard-rx-6800-xt-d7e9550b/`, measured while the single slot was shared with the reporter's own
agent traffic.

## What this run does contribute

The optional concurrency stage completed: three rounds of four simultaneous short requests against a one-slot
server, 12 requests, 0 failed, round wall times 50.407 s, 53.531 s and 56.578 s, with 4 completed-or-capped and
0 failed in each round. The 22 corpus requests themselves also all completed without a failure, and the 12 sanity
checks are recorded in `results.json`.

## Verification

`SHA256SUMS` lists the nine artifacts, computed after the redaction scan; check out with `core.autocrlf=false` so
line endings stay as hashed.