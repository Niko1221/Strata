# Jetson AGX Thor, real long-prompt scaling: 4K to 248K target tokens

Measured on one Jetson AGX Thor (122 GiB unified memory shared by CPU and GPU, driver `580.00`,
CUDA `13.0`, L4T R38, running in `MAXN`), engine `0.1.75.2` (`v0.2.28-sor` arm64 packages),
December 2026.

Unlike the [2026-12-06 context-window sweep](../2026-12-06-community-jetson-thor-sm110-ctx/README.md)
— which varied `--context` (`32K / 128K / 256K`) while keeping `standard-v1`'s prompts at `4K / 16K`
— this sweep holds `--context 256k` (`262144`, 1 parallel slot) fixed and actually fills the prompt
across seven real lengths from `4096` to `248000` target tokens.

![Thor real long-prompt scaling up to 248K target tokens](../../images/thor-long-prompt-256k.png)

The figure is generated directly from the three JSON records in this folder by
[`tools/thor/make_long_prompt_figure.py`](../../../tools/thor/make_long_prompt_figure.py).

## Protocol

* Harness: [`tools/thor/long_prompt_sweep.py`](../../../tools/thor/long_prompt_sweep.py) (not
  `standard-v1`; `standard-v1` tops out at a 16K prompt cell and is refused by `strata-hy4`).
* Prompts: fresh English prose with a unique run salt at the very start of every repeat to defeat
  KV / prefix caching. The prompt generator estimates ~3.85 chars/token, so the engine's own
  reported `prompt_tokens` is ~85–87% of the target (`3.5K..216K` observed tokens across the seven
  targets). Both target and observed token counts are reported below.
* Sampling: `temperature=0`, `max_tokens=128`, streamed with `stream_options.include_usage=true`.
  `TTFT` is client-measured time to first `content` or `reasoning_content` delta;
  `Prompt (tok/s) = prompt_tokens / ttft_s`;
  `Decode (tok/s) = completion_tokens / (end - first)`.
* Repeats and per-model launch flags:
  * **Qwen4-35B-A3B Compact** (`.strata`, `strata-q4-lite` `0.1.75.2`): Terminal launch
    `--family qwen4-35b-a3b --model compact --context 256k --parallel 1`, **2 repeats per length**
    (medians reported).
  * **Qwen3.6-35B-A3B UD-Q4_K_XL** (GGUF, `strata` `0.1.75.2`): Terminal launch
    `--family qwen36 --model ud-q4_k_xl --context 256k --parallel 1`, **2 repeats per length**
    (medians reported).
  * **Hy4-Flash SQ-64** (`.strata`, `strata-hy4` `0.1.75.2`): served via `serve.server` with
    `--max-context 262144 --chunk 1024 --draft dfly2 --vram-experts-gb 40 --ram-experts-gb 48 --no-engram`,
    `reasoning_effort=no_think`, **1 repeat per length** (`--repeats 1`, single observation per cell).
* Errors: **0 errors across all 21 cells** (all 7 lengths succeeded on all 3 models).

## Side-by-side summary (4K .. 248K target tokens)

| Target | Qwen4-35B-A3B Compact (`n=2`)<br>obs tok · TTFT · Prompt · Decode | Qwen3.6-35B-A3B UD-Q4_K_XL (`n=2`)<br>obs tok · TTFT · Prompt · Decode | Hy4-Flash SQ-64 (`n=1`, `no_think`)<br>obs tok · TTFT · Prompt · Decode |
| ---: | --- | --- | --- |
| 4,096 | 3,565 · 4.14 s · 861.2 · **46.41** tok/s | 3,553 · **1.90 s** · 1,867.0 · **49.76** tok/s | 3,466 · 11.67 s · 296.9 · 21.86 tok/s |
| 16,384 | 14,297 · 16.66 s · 858.1 · **46.58** tok/s | 14,285 · **8.61 s** · 1,659.2 · 26.25 tok/s | 13,903 · 46.64 s · 298.1 · 20.70 tok/s |
| 32,768 | 28,532 · 33.89 s · 842.0 · **45.34** tok/s | 28,520 · **18.92 s** · 1,507.8 · 13.25 tok/s | 27,748 · 94.75 s · 292.9 · 21.19 tok/s |
| 65,536 | 57,075 · 69.23 s · 824.4 · **43.78** tok/s | 57,063 · 68.94 s · 827.7 · 7.67 tok/s | 55,509 · 189.86 s · 292.4 · 20.41 tok/s |
| 131,072 | 114,089 · **140.19 s** · 813.9 · **46.76** tok/s | 114,077 · 228.23 s · 499.8 · 4.06 tok/s | 110,960 · 402.26 s · 275.8 · 18.21 tok/s |
| 200,000 | 174,022 · **217.84 s** · 798.9 · **42.79** tok/s | 174,010 · 490.67 s · 354.6 · 2.68 tok/s | 169,251 · 643.81 s · 262.9 · 20.20 tok/s |
| 248,000 | 215,851 · **275.25 s** · 784.2 · **43.37** tok/s | 215,839 · 862.84 s · 250.1 · 2.17 tok/s | 209,934 · 822.80 s · 255.1 · 19.54 tok/s |

## Per-model exact tables

### Qwen4-35B-A3B Compact (`.strata`, `repeats=2`, [`qwen4-compact.json`](qwen4-compact.json))

| Target tokens | Observed prompt tokens | TTFT (s) | Prompt (tok/s) | Decode (tok/s) | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,565 | 4.14 | 861.2 | 46.41 | 0 |
| 16,384 | 14,297 | 16.66 | 858.1 | 46.58 | 0 |
| 32,768 | 28,532 | 33.89 | 842.0 | 45.34 | 0 |
| 65,536 | 57,075 | 69.23 | 824.4 | 43.78 | 0 |
| 131,072 | 114,089 | 140.19 | 813.9 | 46.76 | 0 |
| 200,000 | 174,022 | 217.84 | 798.9 | 42.79 | 0 |
| 248,000 | 215,851 | 275.25 | 784.2 | 43.37 | 0 |

### Qwen3.6-35B-A3B UD-Q4_K_XL (GGUF, `repeats=2`, [`qwen36-ud-q4_k_xl.json`](qwen36-ud-q4_k_xl.json))

| Target tokens | Observed prompt tokens | TTFT (s) | Prompt (tok/s) | Decode (tok/s) | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,553 | 1.90 | 1,867.0 | 49.76 | 0 |
| 16,384 | 14,285 | 8.61 | 1,659.2 | 26.25 | 0 |
| 32,768 | 28,520 | 18.92 | 1,507.8 | 13.25 | 0 |
| 65,536 | 57,063 | 68.94 | 827.7 | 7.67 | 0 |
| 131,072 | 114,077 | 228.23 | 499.8 | 4.06 | 0 |
| 200,000 | 174,010 | 490.67 | 354.6 | 2.68 | 0 |
| 248,000 | 215,839 | 862.84 | 250.1 | 2.17 | 0 |

### Hy4-Flash SQ-64 (`.strata`, `repeats=1`, `reasoning_effort=no_think`, [`hy4-sq64.json`](hy4-sq64.json))

| Target tokens | Observed prompt tokens | TTFT (s) | Prompt (tok/s) | Decode (tok/s) | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,466 | 11.67 | 296.9 | 21.86 | 0 |
| 16,384 | 13,903 | 46.64 | 298.1 | 20.70 | 0 |
| 32,768 | 27,748 | 94.75 | 292.9 | 21.19 | 0 |
| 65,536 | 55,509 | 189.86 | 292.4 | 20.41 | 0 |
| 131,072 | 110,960 | 402.26 | 275.8 | 18.21 | 0 |
| 200,000 | 169,251 | 643.81 | 262.9 | 20.20 | 0 |
| 248,000 | 209,934 | 822.80 | 255.1 | 19.54 | 0 |

## What the curves show

* **Qwen4-35B-A3B Compact stays nearly flat in decode and nearly linear in TTFT through 216K tokens.**
  Prompt rate declines by only ~9% across a 60x increase in prompt length (`861.2 -> 784.2 tok/s`),
  and decode stays in the `42.8–46.8 tok/s` band all the way to `215,851` prompt tokens (`275.25 s` TTFT).
* **Qwen3.6-35B-A3B UD-Q4_K_XL is fastest at 4K–32K prefill, then crosses over near 57K tokens.**
  At `3,553` tokens it leads on both TTFT (`1.90 s`, `1,867.0 tok/s`) and decode (`49.76 tok/s`).
  By `57,063` tokens its TTFT ties Qwen4 (`68.94 s` vs `69.23 s`) while decode has already fallen to
  `7.67 tok/s`. At `215,839` tokens TTFT reaches `862.84 s` (`250.1 tok/s`) and decode falls to
  `2.17 tok/s` — 20x slower decode and 3.1x longer TTFT than Qwen4 Compact on the same machine.
* **Hy4-Flash SQ-64 starts slow in prefill (~297 tok/s), but holds its decode speed (~18–22 tok/s) across the entire 210K range.**
  Its prefill rate eases gradually (`296.9 -> 255.1 tok/s`), so by `209,934` observed tokens it overtakes
  Qwen3.6 on both TTFT (`822.80 s` vs `862.84 s`) and decode (`19.54` vs `2.17 tok/s`, 9x faster).

## Commands

```sh
# Qwen4-35B-A3B Compact and Qwen3.6-35B-A3B UD-Q4_K_XL (repeats=2):
STRATA_COMPONENTS_DIR=$HOME/rel-comp python terminal/strata.py launch \
  --family <qwen4-35b-a3b|qwen36> --model <compact|ud-q4_k_xl> --context 256k --parallel 1 \
  --no-api-key --no-tui --tune skip --yes --port 8097
python tools/thor/long_prompt_sweep.py --url http://127.0.0.1:8097 \
  --out docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/<tag>.json \
  --lengths 4096,16384,32768,65536,131072,200000,248000 --repeats 2

# Hy4-Flash SQ-64 (repeats=1, reasoning_effort=no_think):
cd terminal && python -m serve.server --engine strata \
  --config /home/sedanrobot2/strata-thor-work/hy4-cfg-hy4-sq64-256k-final.json \
  --host 127.0.0.1 --port 8097
python tools/thor/long_prompt_sweep.py --url http://127.0.0.1:8097 \
  --out docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt/hy4-sq64.json \
  --lengths 4096,16384,32768,65536,131072,200000,248000 --repeats 1 \
  --reasoning-effort no_think --timeout 900

# Figure:
python tools/thor/make_long_prompt_figure.py
```
