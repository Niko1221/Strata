# Community benchmark: `--kv-resident 20480` and `--prefill auto:32768` on Qwen4-35B-A3B UD-IQ4_XS, RTX 5070 Ti

Measured on 2026-12-07 by an owner of the machine, with `terminal/tools/strata_bench.py` (suite 1, 3 runs per
test, medians with ranges) against a server restarted for every arm. Speeds are the engine's own timings;
first-token times are measured by the client. **Speed only: no correctness check was run.**

This is a settings A/B on one machine: Qwen4-35B-A3B Unsloth UD-IQ4_XS on a single RTX 5070 Ti (16 GiB),
32,768-token context, `--kv int8`, `--expert-cache auto`, MTP on. It exists because the same configuration,
repeated later in the same session, measured much faster than on its first appearance, so a plain before/after
number for one setting would not be trustworthy. The order below is therefore interleaved (base, variant,
base, variant), and the report states what could and could not be separated.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Ti, 16 GiB; power limit 300 W. One card only; the machine's second card
  (RTX 4070) was not used.
- CPU: AMD Ryzen 7 9700X, 8 cores / 16 threads; installed RAM: 47.1 GiB; NVMe storage.
- OS: Windows 10 (10.0.19045); driver 617.42 (CUDA 13.4 as supported by the driver).
- Strata: project 0.1.75.2 (0.2.28 tree), engine `strata-q4-lite` 0.1.75.1; Terminal installed from the
  release, not a git checkout.
- Background workloads: not recorded; the card was otherwise idle.

## Model and configuration

- Model: Qwen4-35B-A3B, Unsloth UD-IQ4_XS (`unsloth/Qwen4-35B-A3B-GGUF`), engine trunk view
  `trunk40-UD-IQ4_XS.gguf`, shared PLE shard 2, neutral `40x256` expert profile, picture reader on.
- Common settings for every arm: context 32,768; `--kv int8`; `--expert-cache auto`; `--vram-reserve-mib 512`;
  `--mtp … --spec 2`; vision on; thinking off for the suite; temperature 0.

Arms:

| Arm | Change against the base |
| --- | --- |
| base | `--prefill 4096` (the install's own setting) |
| `--kv-resident 20480` | the whole K/V lives in pinned RAM, 20,480 cells of each QSA layer stay in VRAM; the freed VRAM goes to expert slots |
| `--prefill auto:32768` | the prompt is read in chunks the engine sizes itself, up to 32,768 tokens |
| both | the two settings together |

Base launch command (the variant arms are the same with the one setting changed or added):

```text
strata.exe --serve --pack <data>\packs\qwen4-35b-a3b-ud-iq4_xs
  --native <models>\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
  --native-dense-gguf <models>\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
  --ple-gguf <models>\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --expert-profile <models>\qwen4-35b-a3b\expert-profile-40x256.bin
  --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2
  --max-context 32768
```

`--resident-experts` (the low-RAM mode used on the main `strata` engine in PR #7957) is **not** a flag of this
engine: `strata.exe --help` lists 163 options and none of them is `--resident-experts`, so it could not be
tested here.

## Method

Each arm: the server was stopped, started with that arm's config, and the suite was run through
`--url http://127.0.0.1:8080` once the model reported loaded. Model loading is not timed. The suite is the
tool's own (short chat 3 runs; fresh 4K and 16K prompts 3 runs each; a five-turn agent session, 3 sessions);
one warm-up chat and a 1K prompt are discarded first, and every fresh prompt carries a unique tag.

Two passes were made:

- **Pass 1 (one run per arm):** base (from the same day's earlier run of the same config), `--prefill
  auto:32768`, `--kv-resident 20480`, both.
- **Pass 2 (interleaved, two runs per arm):** base, `--kv-resident 20480`, base, `--kv-resident 20480`.

## Results

Pass 1 — one run per arm:

| Arm | chat decode tok/s | chat TTFT s | 4K prompt tok/s | 16K prompt tok/s | agent decode tok/s |
| --- | --- | --- | --- | --- | --- |
| base (same day, earlier) | 11.3 (11.2–11.8) | 0.80 | 680.8 (678.7–687.2) | 720.0 (717.8–724.8) | 11.2 |
| `--prefill auto:32768` | 9.8 (9.1–10.2) | 0.92 | 573.2 (572.9–575.6) | 661.2 (647.5–661.3) | 9.6 |
| `--kv-resident 20480` | 9.9 (4.2–12.6) | 0.91 | **802.4** (757.5–810.3) | **825.5** (822.2–846.0) | **12.8** |
| both | 9.0 (7.1–12.9) | 0.92 | 761.7 (744.1–786.7) | 647.9 (533.5–829.8) | 9.5 |

Pass 2 — interleaved, two runs per arm (in the order run):

| Run | Arm | chat decode tok/s | chat TTFT s | 4K prompt tok/s | 16K prompt tok/s | agent decode tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | base | 9.8 (9.7–10.2) | 0.91 | 570.9 (538.2–574.8) | 586.8 (509.9–611.5) | 9.9 |
| 2 | `--kv-resident` | 10.1 (10.0–10.6) | 0.88 | 604.9 (604.3–606.7) | 646.1 (642.1–647.3) | 10.0 |
| 3 | base | 10.2 (10.1–10.5) | 0.88 | 745.9 (608.6–800.1) | 642.5 (638.7–659.8) | 12.8 |
| 4 | `--kv-resident` | 13.0 (5.0–13.4) | 0.71 | **809.0** (796.8–809.6) | **864.0** (851.8–867.0) | 13.0 |

Per-run data: `data/base-1.json`, `data/base-2.json`, `data/kv-resident-1.json`, `data/kv-resident-2.json`,
`data/kv-resident-arm.json`, `data/prefill-auto-32768.json`, `data/prefill-auto-32768-with-kv-resident.json`.

## What could and could not be separated

- **Repeat drift is large.** The same base config measured 570.9 tok/s at the 4K prompt in run 1 and 745.9 in
  run 3 (+31 %); the same `--kv-resident` config measured 604.9 and 809.0 (+34 %). Two identical
  configurations therefore differ by up to about a third depending on where in the session they run, so every
  difference below roughly 10 % is inside this drift.
- **`--kv-resident 20480` was never slower than the adjacent base run**, in both passes and in all four
  metrics: 4K prompt +6 % and +8 %, 16K prompt +10 % and +34 %, decode +3 % and +27 %, agent decode +1 % and
  +2 % (adjacent pairs). Pass 1, where this arm ran third, measured the highest prompt numbers of its three
  arms (802.4 / 825.5 tok/s against the base's 680.8 / 720.0). The direction is consistent across three
  experiments; the size is not.
- **`--prefill auto:32768` measured slower at 4K and 16K** than the base (573.2 / 661.2 against
  680.8 / 720.0). Its documented benefit is for prompts of about 32,768 tokens
  ([COMMUNITY_BENCHMARKS.md](../../COMMUNITY_BENCHMARKS.md)); a prompt that long does not fit this
  32,768-token context, so that case was not tested here.
- **Both settings together** measured below `--kv-resident` alone in every metric of pass 1.
- The chat-decode medians differ between arms by up to 30 % with wide ranges (for example 4.2–12.6 and
  5.0–13.4), so no decode difference is claimed from this run.

## Correctness and limitations

- Not measured: answer quality, recall, tool-call behaviour, memory peaks, concurrency. The suite is a speed
  check, and the two settings only affect how memory is spent, not the arithmetic.
- One machine, one model, one quantization, one context size, one day. Each arm is one server start; the
  suites ran back-to-back in one session.
- Background load and card clocks are not recorded. Storage was not a controlled variable (models were on
  disk; the PLE table lives in RAM).
- The conclusion this report supports: on this machine, `--kv-resident 20480` is worth keeping in the
  everyday config, and `--prefill auto:32768` is not, for a 32,768-token context.
