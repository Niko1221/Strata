# Community benchmark on AMD Radeon RX 9060 XT

Measured on 2026-12-14 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9060 XT, 16 GiB VRAM
- CPU: AMD Ryzen 9 5900XT 16-Core Processor (16 cores, 32 threads); installed RAM: 62.7 GiB; storage: sda     Timetec 30TT25SATA-1TB sata; sdb     Patriot P210 256GB     sata; sdc     USB 3.2.1 FD           usb; sdd     TOSHIBA MQ01ABD100     sata; nvme1n1 Predator SSD GM7 1TB   nvme; nvme0n1 Predator SSD GM7 1TB   nvme
- OS: Ubuntu 24.04.5 LTS, Linux 7.0.0-44-generic (in-kernel amdgpu); ROCm: system ROCm 7.2 at `/opt/rocm`,
  hipcc 7.2.26015-fc0010cf6a, hipBLASLt present. No hipBLASLt tuning table: a hand-built engine has none.
- Strata: source checkout `v0.2.29-156-g7db50583b` (commit `7db50583b`), engine **0.1.78** built with
  `./setup.sh --backend hip` (since 0.2.16 the engine source is `engine/`, not the repository root).
  The benchmark tool reported "commit not a git checkout" because it ran from the results folder.
- Background workloads: three rootless Podman containers (nginx, a Python backend, Postgres) up but idle;
  the KDE desktop session shares the card and held about 0.6 GiB of VRAM before the run. No other GPU work.

## Model and configuration

- Model and quantization: qwen3.8-flash-next-iq2_xs
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python terminal/tools/strata_bench.py --url http://127.0.0.1:8181 --runs 3 --long` against the HTTP API
of an already-running server; model loading is not timed. The server ran inside a `systemd-run --user` scope:
a tool-spawned process otherwise inherits a 4 GiB cgroup limit, which the engine reads as the machine's RAM
and refuses to start against. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K / 32K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 52.5 (46.6-57.8) | 0.68 (0.60-0.78) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1464.2 (1428.8-1468.2) | not measured | 2.78 (2.77-2.85) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1671.9 (1670.9-1674.6) | not measured | 9.64 (9.63-9.65) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1659.7 (1072.9-1681.4) | not measured | 19.36 (19.11-29.92) |
| agent session, follow-up turns | 15666 (15658-15680) at the last turn | see below | up to 64 | 3 | see below | 58.4 (48.2-63.4) | 2.40 (1.59-3.74) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.5 % (71.5-71.5); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14831 (14830-14831) new tokens of the files are read once); first turn (nothing cached) first token: 1.61 s (1.46-1.66). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 433.5 | 1.46 | 33.6 |
| 1 | 5749 | 618 | 5131 | 1419.4 | 3.739 | 50.2 |
| 2 | 7285 | 5812 | 1473 | 864.9 | 1.752 | 48.2 |
| 3 | 10582 | 7348 | 3234 | 1251.3 | 2.634 | 61.9 |
| 4 | 12699 | 10629 | 2070 | 969.3 | 2.602 | 60.8 |
| 5 | 15658 | 12730 | 2928 | 1202.9 | 2.47 | 54.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Notes on this machine

- The CPU was replaced shortly before the run (Ryzen 7 5700, 8 cores, to Ryzen 9 5900XT, 16 cores) and the
  engine was rebuilt at the same time (0.1.59.1 to 0.1.78). Nothing here separates those two variables; on
  an earlier engine this card read a 16K prompt at about 917 tok/s, so most of the prefill gain in this
  report is the engine, not the CPU.
- `--kv-resident 32768` of the 131,072-token window: the first 32K of context stays in VRAM and the rest
  streams, so the 32K-prompt arm is the first row that touches the streamed region.
- The card also drives the desktop. A headless machine would have roughly 0.6 GiB more VRAM to play with.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 196 s.
