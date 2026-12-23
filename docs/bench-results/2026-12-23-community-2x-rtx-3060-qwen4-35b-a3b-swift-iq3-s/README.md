# Community benchmark on NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060

Measured on 2026-12-23 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060, 24 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2690 v4 @ 2.60GHz (28 cores, 56 threads); installed RAM: 125.8 GiB; storage: sda     P3-128                                   sata; sdb     P3-128                                   sata; sdc     ADATA SU650                              sata; zram0; nvme0n1 ARDOR GAMING Rapid RPIG1024-RPG41288     nvme
- OS: Linux 7.0.14-36-pve; GPU driver: 620.70.10; CUDA (driver supports up to): 13.5
- Strata: project 0.1.92, commit not a git checkout; engine 0.1.89
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=45.83, pcie=gen3 x16, pstate=P2, temp_c=51
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=128.81, pcie=gen3 x16, pstate=P2, temp_c=60
- Background workloads and power limits: headless Proxmox VE LXC, no desktop or other GPU compute during the suite; each card has a 170 W power limit. GPU power draw read near idle after the run: 45.83 W / 128.81 W.

## Model and configuration

- Model: `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` (revision `1f20032ba72973b5c9d87926d2de50c83b406dd4`), `IQ3_S`; base model `ukisai/Swift-Qwen4-35B-A3B` — a community post-trained derivative, not stock `Qwen/Qwen4-35B-A3B`.
- Local Strata pack: `swift-qwen4-gsq-iq3_s` + `trunk40-Swift-IQ3_S.gguf`; PLE `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`; expert profile `expert-profile-40x256.bin`.
- Context: 524288 tokens; parallel slots: 1 (single slot); `--kv int8`, effective `--kv-resident 32768`; `--expert-cache auto`, `--prefill 4096`, `--vram-reserve-mib 512`; vision on; `--rope-scaling yarn --rope-scale 2`.
- Drafting: `drafting: mtp`, `qwen4_mtp_spec: 4`; effective engine flags `--spec 4 --spec-min-p 0.5`. The raw `args` block below and in `results.json` still carries `--spec 2`; the engine log excerpt confirms that `qwen4_mtp_spec=4` overrides it to `--spec 4`. GPU list `[0, 1]`, `layer_split: auto`.
- Settings: Strata 0.1.92 (`strata-q4-lite` component), engine 0.1.89; thinking off for the suite; temperature 0. The benchmark started the server from the install configuration and did not modify it.

```text
component:strata-q4-lite --pack swift-qwen4-gsq-iq3_s --native trunk40-Swift-IQ3_S.gguf --native-dense-gguf trunk40-Swift-IQ3_S.gguf --ple-gguf Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --mtp-draft-vocab draft_vocab_cyr.bin --spec 2 --max-context 524288 --kv-resident 16384
# effective overrides at launch: --spec 4 --spec-min-p 0.5; --kv-resident 32768; --layer-split auto; --rope-scaling yarn --rope-scale 2
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 130.2 (115.9-179.1) | 0.30 (0.28-0.36) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2238.1 (2178.3-2241.6) | not measured | 1.81 (1.81-1.86) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3789.1 (3785.2-3836.3) | not measured | 4.27 (4.21-4.27) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 4139.7 (4085.4-4140.4) | not measured | 7.79 (7.79-7.89) |
| agent session, follow-up turns | 15856 (15837-15867) at the last turn | see below | up to 64 | 3 | see below | 130.0 (115.5-138.4) | 1.54 (0.90-2.23) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.2 % (71.1-71.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 15109 (15109-15109) new tokens of the files are read once); first turn (nothing cached) first token: 0.86 s (0.65-0.89). Corpus: `repo_docs` (fcd9e9ae79a4) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 864.1 | 0.647 | 157.9 |
| 1 | 5787 | 560 | 5227 | 2371.9 | 2.229 | 129.5 |
| 2 | 7301 | 5831 | 1470 | 1587.3 | 0.945 | 129.6 |
| 3 | 10581 | 7350 | 3231 | 2091.0 | 1.567 | 133.3 |
| 4 | 12889 | 10629 | 2260 | 1815.3 | 1.267 | 138.4 |
| 5 | 15856 | 12930 | 2926 | 1921.6 | 1.546 | 120.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 86 s.
