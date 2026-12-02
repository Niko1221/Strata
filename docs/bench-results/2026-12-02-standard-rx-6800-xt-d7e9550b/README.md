# Strata standard benchmark: AMD Radeon RX 6800 XT

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261202T123412Z-d7e9550b`, started 2026-12-02T12:34:12Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 6800 XT (16.0 GiB dedicated)
- CPU: AMD Ryzen 5 5600X 6-Core Processor; RAM: 127.9 GiB
- Storage of the model files: ssd KINGSTON SA2000M81000G (nvme)
- OS: Windows 10.0.26300; drivers: gpu-driver 32.0.21045.29003; runtime: not measured
- Strata commit: `4560d03793482ef367294cfbd86a4df8d5679e72`; engine 0.1.70; release build
- Background work: Strata desktop app and its agent conversation were live on the same engine during the run

## Model and configuration

- Model: qwen3.8-flash-next-iq3_s; quantization IQ3_S; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` `4c1eb2ceb4915e11...`; `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` `316b46f3a2dbd68c...`; `draft_vocab.bin` `b1e1d3a7a9e4bf86...`; `expert-profile.bin` `8f59b4aa8873209d...`; `qwen3.8-flash-next-dflash2.q4_0.pack` `cda40d62d0eb8f37...`
- Track: **custom** (Engine 0.1.70-windows-x86_64-hip-rdna2 (release package, not a source build); RX 6800 XT 16GB gfx1030; Ryzen 5 5600X; 128GB RAM; Qwen3.8-Flash-Next GSQ-RCO IQ3_S split GGUF + PLE gguf; prepared pack D:/models/packs/iq3_s; custom expert-profile.bin 24576 ranked pairs; deviating from setup defaults: --max-context 131072 --kv int8 --kv-resident 32768 --vram-reserve-mib 1536 --prompt-cache-spread --ple-gguf (PLE 26.8GiB pinned in RAM) --draft dflash2 (dflash2.q4_0-selq4.pack, --spec 6 --draft-conf 0.35, --draft-fallback none, no MTP layer served); expert cache auto -> 3968 slots 7.57GiB, prompt path borrows 1444 slots; pcie_frac auto 0.55 -> 0.40; one serving slot)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 6 min 34 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 39.1 (38.0-43.4) n=3 | 15.45 (1.69-19.27) n=3 | 17.23 (3.95-21.66) n=3 | 22.5 (13.5-26.6) n=3 | 1/3 |
| prompt-4k | 628.1 (622.0-629.2) n=3 | 36.5 (35.6-39.0) n=3 | 21.42 (16.81-27.33) n=3 | 35.12 (29.45-40.80) n=2 | 35.8 (29.9-41.3) n=3 | 3/3 |
| prompt-16k | 802.0 (797.6-802.4) n=3 | 38.5 (37.9-41.6) n=3 | 28.44 (24.30-33.00) n=3 | 34.38 (34.38-34.38) n=1 | 40.7 (37.8-46.3) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 2 | 7 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **12 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | pass | the expected JSON value |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 30 request(s) before this run.

## Reporter notes: what else was on this engine (added by hand)

- This server is the one serving the reporter's own Strata agent conversation, on its single slot. Seven agent
  requests ran between this run's 4K and 16K benchmark requests, at 43,031 / 43,884 / 45,119 / 45,902 / 46,472 /
  47,554 and 48,239 prompt tokens (the `strata serve: prompt 4xxxx tokens` lines inside the run's window in
  `engine.log`). Their visible effect is on time-to-first-token, not on rates: `performance-short-r1` took 1.69 s
  to the first token while r2 and r3 queued behind an agent request at 15.45 s and 19.27 s.
- The rates themselves are stable under that interference: prompt-16k read at 797.6, 802.4 and 802.0 tok/s over
  the three repetitions, prompt-4k at 622.0-629.2, decode 37.9-41.6 tok/s. The engine's own timings are used for
  these, so they exclude queueing.
- Those same agent requests evicted the parked conversation KV, which is why every repetition of the 4K and 16K
  prompts read `0 reused` and this run passed the reuse check. This is not a cold-model or zero-cache run: the
  warmed expert cache stayed on and evolved, and the shared template prefix was reused.
- The same configuration was run a second time at 12:42Z with the agent idle, in
  `../2026-12-02-standard-rx-6800-xt-b53fabf0`. There the corpus prompts were served from the parked conversation
  cache (4,084 reused of 4,089 and 16,377 of 16,382 / 16,385), the runner excluded the whole performance phase,
  and that run is kept as evidence rather than discarded. See the note in that folder.
- Across the whole serve session covering both runs, the log shows no non-finite logits, NaN or numerical-health
  warnings for IQ3_S on gfx1030.
- Scope of engine.log: it is the whole serve session of this instance (startup at 12:16Z, both runs, and the operator's agent traffic), so both run folders carry the same log on purpose. The corpus requests of this run are the ones listed in esults.json.
