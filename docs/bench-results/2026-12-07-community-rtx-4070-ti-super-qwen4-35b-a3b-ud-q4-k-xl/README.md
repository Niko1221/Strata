# Community benchmark on NVIDIA GeForce RTX 4070 Ti SUPER

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. A separate synthetic recall check is reported below.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti SUPER, 16,376 MiB VRAM (16 GB SKU)
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 64 GB DDR5 (4 × 16 GB, configured at 3,600 MT/s), 61.97 GiB OS-visible; storage: ADATA LEGEND 960 NVMe, model volume on Btrfs
- OS: Debian 13.8, Linux 6.12.117+deb13-amd64; GPU driver: 580.196.11; CUDA (driver supports up to): 13.0
- Server: Strata engine 0.1.75.1 (from the live API), Docker image `ghcr.io/niko1221/strata:latest-cuda12`, digest `sha256:5a42b106116abdaaf482f0b039eaa2561c42238478029cfd8cc44a486c1f875b`. The running image exposed no source revision label. The system inventory recorded CUDA runtime 12.9 for engine 0.1.75.1. The CUDA 13.0 value above is the driver capability.
- Benchmark client: upstream commit `209be8e612f987e3f1ccb76f74e2dd16368106eb` (source-tree project version 0.1.75.2). The raw tool's `strata_version` describes that source tree.
- Container limits: no CPU quota or memory cap in cgroups; CPU set 0–15. Single GPU and one server slot.
- GPU snapshot before the benchmark: 15,800 MiB allocated, 14.66 W, 42 °C. One in-run snapshot: 15,852 MiB allocated, 233.45 W, 61 °C, 2,835 MHz, 98% utilization and PCIe 4.0 ×16. Power cap 285 W. These are snapshots; peaks and background workload were not measured.

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL, loaded from the local model volume.
- Verified reference revision: [`85a51187d937d87d799be9a10fa30732ee31432c`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL). Local SHA-256 values for both original GGUF shards matched the Hugging Face LFS SHA-256 values at this revision. The original download revision was not recorded.

| GGUF shard | Verified SHA-256 |
| --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

- Context: 65536 tokens; parallel slots: 1
- Compose launch: `docker compose up -d strata`. Effective Compose inputs included `GPUS=0 CONTEXT=64k PARALLEL=1 KV=int8 DRAFTING=auto VISION=cpu TUNE=quick PRESET=docker-ada-256k`. The live API confirmed a 65,536-token context. The workload was text-only, thinking off, temperature 0.
- Runtime: int8 KV, prefill cap 4,096, 7 pool workers, 5,346 expert cache slots (10,647 MiB), and MTP enabled with reported maximum 3. The engine command line used `--expert-cache auto --prefill 4096 --kv int8 --max-context 65536 --spec 3`.

## Method

Run from the upstream checkout against the already-running Compose server. The existing server process and its expert-cache state were retained. Model loading is outside the measured interval.

```sh
python3 terminal/tools/strata_bench.py --url http://127.0.0.1:8080 --runs 3 --long --out ./bench-output
```

One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K / 32K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 168.2 (152.5-191.0) | 0.18 (0.16-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 5313.2 (5304.8-5331.6) | not measured | 0.77 (0.77-0.77) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 5928.5 (5921.3-5942.6) | not measured | 2.73 (2.72-2.73) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 5791.2 (5692.8-5820.3) | not measured | 5.56 (5.53-5.66) |
| agent session, follow-up turns | 15586 (15577-15598) at the last turn | see below | up to 64 | 3 | see below | 189.8 (168.8-199.6) | 0.78 (0.53-1.37) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.42 s (0.36-0.46). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1572.6 | 0.361 | 179.0 |
| 1 | 5688 | 559 | 5129 | 3807.7 | 1.366 | 191.3 |
| 2 | 7214 | 5744 | 1470 | 2674.2 | 0.563 | 178.1 |
| 3 | 10495 | 7264 | 3231 | 4000.2 | 0.822 | 189.8 |
| 4 | 12615 | 10547 | 2068 | 3391.8 | 0.624 | 183.9 |
| 5 | 15586 | 12660 | 2926 | 3825.3 | 0.78 | 176.3 |

Per-request data are in [results.json](results.json). The runner reported zero failures and zero skipped cases in the selected suite. It used the existing server, so it did not capture a startup log.

## Correctness and limitations

The upstream needle test at benchmark client commit `209be8e612f987e3f1ccb76f74e2dd16368106eb` found **3 of 3** synthetic code words on the same running server.

```sh
python3 terminal/tools/needle_bench.py --url http://127.0.0.1:8080 --lengths 32k --depths 10,50,90 --out needles.json
```

| Insertion depth | Actual input tokens | Expected and returned | Request time |
| --- | ---: | --- | ---: |
| 10% | 27,728 | `meadow-copper-504` | 6.1 s |
| 50% | 27,728 | `falcon-quartz-940` | 6.2 s |
| 90% | 27,729 | `willow-cobalt-696` | 6.0 s |

The 32K label is the tool's input-length target. Its character-based estimate produced about 27.7K actual prompt tokens for this model. See [needles.json](needles.json) for the raw responses.

This check covers retrieval of a synthetic code word at three insertion depths. Broader correctness, vision, and concurrent serving were not evaluated. The agent session uses the model’s own replies, so token counts vary slightly. This is one configuration on one machine using the community speed suite. Suite wall time was 55.13 s.
