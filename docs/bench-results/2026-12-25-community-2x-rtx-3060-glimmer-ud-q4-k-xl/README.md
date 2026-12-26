# Community benchmark on 2x NVIDIA RTX 3060 12 GB: Muse-Glimmer 1.5 30B UD-Q4_K_XL

Measured on 2026-12-25 by @sen4ik. Muse-Glimmer 1.5 30B split over two RTX 3060 cards (`--gpus 2`), 128K context, with the
DFlash-2 drafter. There are two builds: the Strata 0.2.42 release engine, and a source build of the same engine with PR #11456,
which lets the two cards work at the same time while they read a prompt.

Main limitation: on two sm_86 cards the default `--kv auto` (`q4_1`), and quantized KV in general, fails every prompt over
about 1K tokens with `segmented KV prefill attention failed` (#11503). So all runs use `--kv fp16`, and the server was
started by hand with the run config, not with `strata launch`.

## Hardware and software

- GPUs: 3x NVIDIA GeForce RTX 3060 12 GB, of which GPUs 0 and 1 were used (Glimmer takes at most 2 cards). PCIe gen3 x8 as reported after the runs. Power limit 170 W.
- CPU: 2x Intel Xeon E5-2699 v4 (44 cores, 88 threads); 121.5 GiB RAM; model files on a SATA SSD pool.
- OS: Ubuntu 26.04 (Linux 7.0.0-48-generic); NVIDIA driver 595.112.07; CUDA toolkit 12.4.131 and gcc-13 for the source build.
- Strata 0.2.42 (terminal 0.1.94):
  - **release-0.2.42**: the release `strata-glimmer` 0.1.94 engine (`linux-x86_64-cuda`).
  - **pr11456-build**: `strata-glimmer` built from source at `6f8caaed4` (PR #11456 on `b931c3063`), `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86`. This is not a release and not `main`.
- Background workloads: none (the third card was idle).

## Model and configuration

- Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (Unsloth); drafter `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`. No vision encoder.
- Context 131072, `--parallel 1`, `--kv fp16`, `--gpus 2`, drafting on. Sampling from the run config (temperature 1.0, top_p 0.95, top_k 64) except where a test sets its own.

```text
strata-glimmer --serve --model .../Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --ctx 131072 --parallel 1 --kv fp16 --gpus 2 --draft .../dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
served through: python -m serve.server --engine strata --config strata-glimmer-ud-q4_k_xl.json --port 8080
```

## Method

Three tools ran against the running server. The model load is not timed.

- Quick suite (`results-quick-*.json`): `tools/strata_bench.py --long --think` (suite 1, 3 runs per test): short chat, 4K/16K/32K fresh prompts, and a 5-turn agent session.
- Standard suite (`results-standard-*.json`): `strata bench run` (`strata-qwen38-thinking-v1-draft.1`). It is marked **nonconforming** because the protocol was written for Qwen3.8-Flash-Next: the Glimmer tokenizer gives other prompt lengths (for example 2,914 instead of about 4K), and the conversation cache reused part of the payload. The twelve sanity checks still apply.
- Long prompts (tables below): a plain OpenAI-API client with about 60K and 113K-token fresh prompts (random word lists, so no cache reuse), 2 runs each, 512 tokens written. Prompt tok/s is prompt tokens divided by the time to the first streamed token.

## Results

| Test | release-0.2.42 | pr11456-build |
| --- | ---: | ---: |
| Short chat decode, tok/s (median, 9 runs) | 99.6 | 95.6 |
| Short chat first token, s | 0.16 | 0.16 |
| 4K / 16K / 32K prompt, tok/s | 589 / 572 / 546 | 741 / 849 / 846 |
| ~60K prompt read / write, tok/s | 506 / 25.9 | 800 / 36.3 |
| ~113K prompt read / write, tok/s | 445 / 23.1 | 729 / 34.8 |
| First read of ~113K tokens, s | 253 | 155 |
| Agent session: decode tok/s, turn first token s | 61.7 / 3.40 | 60.5 / 3.06 |
| Agent session cache hit | 71.9 % | 71.9 % |
| Standard sanity checks | 11 of 12 | 11 of 12 |

- Writing speed after a long prompt varies a lot between requests with the drafter on (22 to 48 tok/s in the PR build's four requests), so the "write" figures are less reliable than the read figures. Short-chat decode also has a wide range (69 to 117 tok/s), so 99.6 against 95.6 is within noise.
- In a separate base-vs-PR test with fixed seeds (same prompts for both builds, temperature 0, 2 runs per build), PR #11456 read 40 to 65 % faster and gave the same greedy text as the base. See the review on #11456.

### Long prompts, per request

release-0.2.42:

| Prompt tokens | Read time (s) | Prompt tok/s | Tokens written | Writing tok/s |
|---:|---:|---:|---:|---:|
| 60309 | 119.2 | 505.8 | 512 | 26.0 |
| 60241 | 119.3 | 505.1 | 512 | 25.9 |
| **avg 60275** | 119.2 | **505.5** | | **25.9** |
| 112564 | 253.1 | 444.8 | 512 | 23.0 |
| 112597 | 253.0 | 445.1 | 512 | 23.3 |
| **avg 112580** | 253.0 | **445.0** | | **23.1** |

pr11456-build:

| Prompt tokens | Read time (s) | Prompt tok/s | Tokens written | Writing tok/s |
|---:|---:|---:|---:|---:|
| 60193 | 74.9 | 803.3 | 512 | 27.5 |
| 60166 | 75.5 | 797.2 | 512 | 45.2 |
| **avg 60179** | 75.2 | **800.3** | | **36.3** |
| 112687 | 154.5 | 729.5 | 512 | 21.6 |
| 112882 | 155.1 | 727.7 | 512 | 48.0 |
| **avg 112784** | 154.8 | **728.6** | | **34.8** |

Engine start lines and memory per card: `engine-log-excerpt.txt`. Per-request data: the four JSON files (the tools' own output, minified to one line; content unchanged).

## Correctness and limitations

- Both builds fail only T3 of the twelve sanity checks ("the tool arguments differ from the expected values").
- `--kv auto` / quantized KV does not work on two sm_86 cards in 0.2.42 (#11503), so this report covers only FP16 KV.
- Two cards out of three: the Glimmer engine uses at most two.
- One machine, one model, one quantization. No vision, no concurrency.
- The pr11456-build numbers belong to an unmerged pull request and may differ from whatever is finally released.
- No failed requests in any of the reported runs.
