# Community benchmark on Intel Arc Pro B70 (32 GB): Qwen4-35B-A3B UD-Q4_K_XL at 131,072 context, with correctness checks

Measured on 2026-12-06 and 2026-12-07 by LywwKkA-aD. Speed with `tools/strata_bench.py` and with my own harness up to a
100K-token prompt, plus correctness with thinking on: 21 hard tasks whose code answers are executed against hidden
tests, in an empty chat and behind a 109K-token chat history. A later section adds `--kv int8` at 131,072, 196,608
and 262,144 context and a re-check with Control 0.1.75.2. Main limitation: one machine, one quantization; the
task set is my own and is not a standard suite.

## Hardware and software

- GPU and VRAM: Intel Arc Pro B70, 32 GiB (Battlemage G31, 8086:e223), single card, also drives the desktop
- CPU: Intel Core i5-14600K (14 cores, 20 threads); installed RAM: 64 GB (61.5 GiB usable); storage: NVMe and SATA SSDs; PCIe link: not recorded
- OS: Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic, `xe` driver; Level Zero GPU driver `libze-intel-gpu1` 26.40.40196.15, `libze1` 1.34.0, oneAPI DPC++ runtime 2026.2.1
- Strata: Terminal/Control 0.1.74.2 (release archive, not a git checkout); engine `strata-q4-lite` 0.1.74 linux-x86_64-sycl, release binary
- Background workloads: a desktop session on the same card (2,048 MiB reserved for it); no power limit

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL, revision not recorded. Files and sha256:
  - `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8`
  - the per-layer-embedding (`engram`) Q8_0 file of the same repository `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` (passed as `--ple-gguf`)
  - `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`
- Preparation with the tools of Control 0.1.74.2: `qwen4_split_gguf.py --gguf <shard 1> --out trunk40.gguf`,
  `iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16`, `mtp_qwen4_rt.py` for the MTP runtime. Uniform expert
  profile (`expert-profile-40x256.bin`). No vision encoder.
- Context 131,072; KV fp16; expert cache auto (all 10,240 experts resident); prefill 4096; MTP on (`--spec 4 --spec-min-p 0.5`); one request at a time;
  no calibration, no experimental speed projection.
- Some correctness rows use an abliterated re-quantization of the same UD-Q4_K_XL
  (`SC117-Qwen4-35B-A3B-abliterated-UD`), prepared the same way and served with the stock MTP sidecar. They are marked
  `abliterated`; everything else is the stock Unsloth file.

```text
strata --serve --pack <prep>/pack --native <prep>/trunk40.gguf --native-dense-gguf <prep>/trunk40.gguf
  --ple-gguf <prep>/Qwen4-35B-A3B-engram-Q8_0.gguf --expert-profile <prep>/expert-profile-40x256.bin
  --expert-cache auto --prefill 4096 --vram-reserve-mib 2048 --kv fp16 --max-context 131072
  --stream-experts --adapt-every 100000 --conversation-cache-mib 11264 --mtp <prep>/mtp-rt --spec 4 --spec-min-p 0.5

(the engine line from the log; the run config asked for --spec 2, Control started the engine with --spec 4 --spec-min-p 0.5)
run config: arch qwen4exp_q4_lite, backend sycl, parallel 1, qwen4_mtp <prep>/mtp-rt, qwen4_mtp_mode auto, qwen4_mtp_spec 4
env: ONEAPI_DEVICE_SELECTOR=level_zero:0 SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=1 STRATA_VERIFY_DEVICE_PLAN=1
     STRATA_VERIFY_NO_HOST=1 STRATA_SPEC_FIXED=1
```

After loading, the engine reports 1,168 to 1,687 MiB of VRAM free on top of the 2,048 MiB reserve.

## Method

- **`tools/strata_bench.py --long`** against the running server, 3 runs per test, thinking off, temperature 0. The
  unchanged tool report is in [`tool-report.md`](tool-report.md), every request in [`results.json`](results.json)
  (stock weights) and [`results-abliterated.json`](results-abliterated.json).
- **Own harness, long prompts:** fresh prompts of about 4K, 32K and 100K tokens followed by 256 generated tokens,
  one measured run each after one warm-up request, thinking off, temperature 0, fixed seed. Speeds are the engine's
  `timings`. VRAM and engine RSS are peaks sampled during the run; power and temperatures are read once a second
  from the `xe` hwmon counters.
- **Follow-up latency in a long chat:** a 108.9K-token conversation (logs, code, manifests, 23 turns), then four turns
  that each append the model's own answer and a short question, then a branch (the same history with a different last
  message), then back to the long thread. Thinking `high`. Data: `followup-*.json`.
- **Correctness:** see below. Model loading is never timed.

## Results

### Speed, stock weights

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat (tool) | 57 (54-62) | 0 | 100 | 9 | not measured | 117.1 (104.3-146.4) | 0.27 (0.26-0.29) |
| 4K prompt, fresh (tool) | 4,020 | 0 | 24 cap | 3 | 2,848.4 (2,847.4-2,871.6) | not measured | 1.43 (1.42-1.43) |
| 16K prompt, fresh (tool) | 16,058 | 0 | 24 cap | 3 | 3,157.7 (3,149.7-3,166.4) | not measured | 5.11 (5.09-5.12) |
| 32K prompt, fresh (tool) | 32,049 | 0 | 24 cap | 3 | 3,165.5 (3,154.3-3,175.3) | not measured | 10.16 (10.13-10.19) |
| agent session, follow-up turns (tool) | 9,015 at the last turn | cache hit 70.7 % | up to 64 | 3 | see `tool-report.md` | 223.2 (100.9-231.2) | 0.81 (0.73-0.87) |
| 4K prompt, then 256 tokens (own harness) | 4,077 | 0 | 256 | 1 | 2,709 | 128.8 | not measured |
| 32K prompt, then 256 tokens (own harness) | 32,666 | 0 | 256 | 1 | 2,976 | 109.6 | not measured |
| 100K prompt, then 256 tokens (own harness) | 100,075 | 0 | 256 | 1 | 2,865 | 105.8 | not measured |

Own-harness rows are single runs; MTP acceptance in them was 0.73 to 0.76.

### Follow-up latency behind a 108.9K-token history, thinking `high`, stock weights

| Turn | Prompt tokens | Reused | Read fresh | Seconds before generation | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (everything fresh) | 108,909 | 0 | 108,909 | 38.08 | 101.2 |
| 2 | 109,597 | 108,905 | 692 | 1.29 | 107.2 |
| 3 | 109,671 | 109,593 | 78 | 1.12 | 100.8 |
| 4 | 109,768 | 109,667 | 101 | 1.07 | 117.9 |
| branch: same history, different last message | 108,908 | 98,560 | 10,348 | 5.07 | 101.4 |
| back to the long thread | 110,388 | 109,764 | 624 | 1.53 | 96.4 |

With `--prompt-cache-tail` added (abliterated weights, otherwise the same configuration) the branch turn still reused
98,560 tokens and read 10,348: the numbers in `followup-abliterated.json` and
`followup-abliterated-prompt-cache-tail.json` are the same.

### Memory, power, temperature

| Measurement | Value |
| --- | --- |
| VRAM, peak during the speed run | 29.73 GiB |
| Engine RSS, peak | 6.01 GiB |
| Card power while generating | 219 W average, 239 W peak |
| Card power idle, model loaded or not | 43-47 W |
| GPU temperature / memory temperature, peak | 69 °C / 72 °C |
| Fan, peak | 2,290 rpm |
| Six-hour run (see below), card average / peak | 195 W / 267 W, GPU 65.5 °C average, 70 °C peak |

## Correctness and limitations

**Basic suite.** 16 short tasks (plain answers in English and Russian, strict JSON, log analysis, tool calls;
103 checks), thinking off, temperature 0: 16/16 at `--max-context 131072`. Repeating the suite at temperature 0 with
the same seed reproduced all 16 answers exactly, with and without MTP.

**Hard tasks, thinking on.** 21 tasks for a security engineer: 9 coding tasks (Python, bash, SQL, jq, a regex) whose
answers are executed in a sandbox against hidden tests, and 12 analysis tasks with exact expected values (IAM policy
evaluation, CVSS, auditd decoding, Kubernetes, sshd configuration, and so on). `max_tokens` 16,000. A task passes only if
every hidden test or every expected field passes. The prompts and hidden tests are not part of this report yet (I would like to keep them unseen for a while);
the task names are in the per-task file. The "109K history" rows put the same 108.8K-token conversation in front of every task. Per run:
[`correctness-runs.csv`](correctness-runs.csv); per task: [`correctness-per-task.csv`](correctness-per-task.csv).

| Weights | Chat | Thinking | Runs | Tasks passed of 21, per run | Seconds per set |
| --- | --- | --- | ---: | --- | --- |
| stock | empty | off | 1 | 10 | 50 |
| stock | empty | high | 7 | 18, 19, 17, 16, 19, 18, 18 | 580-816 |
| stock | empty | xhigh | 1 | 15 | 798 |
| stock | 109K history | high | 2 | 17, 15 | 742-868 |
| abliterated | empty | high | 2 | 17, 17 | 554-735 |
| abliterated | 109K history | high | 6 | 15, 18, 18, 18, 17, 17 | 789-963 |
| abliterated | 109K history | xhigh | 1 | 18 | 817 |
| abliterated | 109K history | high, `reasoning_budget_tokens` 6000 / 3000 | 3 | 15, 16 / 15 | 620-810 |
| abliterated | 109K history | off | 2 | 8, 7 | 265-278 |

Observations:

- Thinking is the only setting that moved the score: 10 -> 16-19 in an empty chat, 7-8 -> 15-18 behind 109K tokens.
  Temperature 0, 0.6, 0.7 and 1.0 are inside the run-to-run spread.
- A nearly full context did not lower the score (17.2 on average against 17.3 for the same weights in an empty chat).
- Two runs at temperature 0 behind the 109K history produced identical token counts and identical answers.
- Lower thinking budgets cost passes on the coding tasks.
- Decode stayed at 109-117 tok/s behind the 109K history (120-127 in an empty chat).

**Stability.** One night session of 5 h 58 min (three Strata server starts, with a llama.cpp block in between):
525 requests through Strata, most of them with a 109K-token prompt, no request errors, and no stall or watchdog
lines in the server logs I kept. The kernel log has one
`xe ... TLB invalidation fence timeout` line, at the moment the model was loading right after a game had used the
card; nothing followed from it.

**Failure outside this configuration.** With `--kv fp16` a larger `--max-context` leaves less VRAM for the expert
cache. From the first start where the engine reports experts missing from VRAM beyond the prompt loan (163840 to 180224
on this machine, depending on what the desktop holds), every answer starts plausibly and derails into wrong text, with
no error; 2 missing experts were enough. The same start with `STRATA_VERIFY_NO_HOST=0` answers correctly, and
`--kv int8` keeps all experts resident up to 262144 and is correct (measured in the last section). Reported with logs in [#8581](https://github.com/Niko1221/Strata/issues/8581). The
131,072 configuration above keeps all 10,240 experts resident with about 1.2 GiB to spare.

**Limitations.** One machine and one quantization. The task set is small and written by me; the scores say how these
settings compare on this machine, not how good the model is. Stock and abliterated weights were not run under identical
seeds in every row. First-token time was measured only by `strata_bench.py`; the "seconds before generation" column is
the request's wall time minus the engine's generation time. Control is 0.1.74.2 except where the last section says
0.1.75.2; the SYCL engine 0.1.74 is the current one for Intel Arc. The int8 rows are one or two runs each.

## Added 2026-12-07: `--kv int8` up to 262,144 context, and Control 0.1.75.2

Same machine, same day. Abliterated weights, MTP on, the engine line above with only `--kv` and `--max-context`
changed. Control 0.1.75.2 was unpacked next to 0.1.74.2 and used with the same engine package (`strata-q4-lite` 0.1.74
SYCL). All 10,240 experts were resident in every int8 start.

### Speed (own harness, thinking off, single runs after one warm-up)

Prompt tok/s / decode tok/s for a fresh prompt of the given size followed by 256 generated tokens.

| Configuration | 4K | 32K | 100K | 180K | 240K | VRAM peak | Engine RSS peak | Free VRAM after load |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| fp16, 131072, Control 0.1.75.2 | 2,712 / 127.9 | 2,966 / 117.5 | 2,840 / 108.8 | - | - | 29.73 GiB | 7.85 GiB | 1,171 MiB |
| int8, 131072, Control 0.1.74.2 | 2,956 / 130.9 | 3,346 / 119.7 | 3,227 / 110.5 | - | - | 28.30 GiB | 5.73 GiB | 2,663 MiB |
| int8, 196608, Control 0.1.74.2 | not measured | not measured | not measured | - | - | not measured | not measured | 1,939 MiB |
| int8, 262144, Control 0.1.74.2 | 2,958 / 129.7 | 3,368 / 121.7 | 3,226 / 113.7 | 3,090 / 109.3 | 2,969 / 103.1 | 30.05 GiB | 10.07 GiB | 853 MiB |

MTP acceptance 0.72 to 0.79. Actual prompt sizes: 4,072-4,075, 32,665-32,667, 99,859-100,073, 180,045 and 239,559
tokens. "Free VRAM after load" is the engine's own line, on top of the 2,048 MiB reserve.

### Follow-up latency behind a 237K-token history (int8, 262144, thinking `high`)

Data: [`followup-abliterated-int8-262144-237k-history.json`](followup-abliterated-int8-262144-237k-history.json).
The history had already been read by the preceding task run, so turn 1 is not a fresh read here.

| Turn | Prompt tokens | Reused | Read fresh | Seconds before generation | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 237,375 | 229,632 | 7,743 | 3.72 | 91.3 |
| 2 | 237,715 | 237,371 | 344 | 0.74 | 93.7 |
| 3 | 237,821 | 237,711 | 110 | 0.64 | 95.7 |
| 4 | 237,972 | 237,817 | 155 | 0.67 | 95.3 |
| branch: same history, different last message | 237,374 | 229,632 | 7,742 | 3.72 | 93.8 |
| back to the long thread | 238,695 | 237,968 | 727 | 1.19 | 94.7 |

### Correctness: the 21 hard tasks, thinking `high`, temperature 0.6, top_p 0.95, top_k 20

The chat history in front of every task was made longer for the larger contexts (the same kind of material, more turns).

| KV | `--max-context` | Control | History tokens | Tasks passed of 21 (seed 1, seed 2) | Seconds per set | Decode tok/s over the set (generated tokens / generation time) |
| --- | ---: | --- | ---: | --- | --- | --- |
| fp16 | 131072 | 0.1.74.2 | 108,768 | 15, 18 | 835, 963 | 113.8, 111.0 |
| fp16 | 131072 | 0.1.75.2 | 108,768 | 15 | 832 | 113.8 |
| int8 | 131072 | 0.1.74.2 | 108,768 | 17, 19 | 791, 859 | 113.5, 112.5 |
| int8 | 262144 | 0.1.75.2 | 108,768 | 17 | 800 | 112.2 |
| int8 | 196608 | 0.1.74.2 | 170,615 | 19 | 1,023 | 106.6 |
| int8 | 262144 | 0.1.74.2 | 237,188 | 16, 15 | 1,101, 986 | 103.8, 101.6 |

Observations:

- Control 0.1.75.2 did not change the output: with fp16 and seed 1, all 21 answers (and their reasoning) are identical
  to the 0.1.74.2 run, text for text. Speed is the same within the spread.
- `--max-context` alone did not change the output either: int8 at 131072 (Control 0.1.74.2) and int8 at 262144
  (Control 0.1.75.2) gave 21 identical answers for the same history and seed.
- int8 and fp16 give different text (0 of 21 answers identical at the same seed). The scores are inside the same
  run-to-run spread (15-18 for fp16 over six runs); int8 was not worse in these five runs. Decode speed is the same;
  prompt speed was about 12 % higher with int8.
- Behind the 237K-token history the two runs scored 16 and 15, the low end of the spread. Two runs do not show whether
  that is the longer history or chance.
- The wrong-answer start described above reproduces with Control 0.1.75.2: fp16, `--max-context 163840`, 70 experts
  missing, `STRATA_VERIFY_NO_HOST=1` gives wrong text for 3 of 3 questions and `STRATA_VERIFY_NO_HOST=0` gives correct
  answers for 3 of 3.

Power and temperature over these 124 minutes: card 198.5 W average, 246 W peak; GPU 67 °C average, 71 °C peak; memory
74 °C peak; fan 2,012 rpm average, 2,520 rpm peak. No `xe` errors in the kernel log.
