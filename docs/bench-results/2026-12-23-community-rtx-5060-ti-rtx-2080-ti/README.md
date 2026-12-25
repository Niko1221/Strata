# Community benchmark on RTX 5060 Ti 16 GB + RTX 2080 Ti 11 GB

Measured on 2026-12-23 by @novakma7. Qwen4-35B-A3B Balanced on one release build with a layer split
across two unequal cards of different generations (Blackwell + Turing). Main limitation: both
cards were limited to 180 W, and this is one machine and one model pack.

## Hardware and software

- GPU: RTX 5060 Ti 16 GB (role `main`) and RTX 2080 Ti 11 GB (role `helper`), both PCIe 3.0 x8
- CPU: AMD Ryzen 9 5900XT; RAM: 128 GB; storage: Corsair MP600 CORE XT (NVMe)
- OS: Windows 10 Pro 22H2 (19045); driver: 621.14; CUDA runtime: not measured
- Strata 0.2.41, commit `887a6b2f5343d7f373a581aff7ab8bf872416643`; engine 0.1.93; release binary
- Power limit: 180 W on each card (the 2080 Ti's normal limit here is 260 W). Short samples above
  180 W were seen, up to 204 W on the 2080 Ti.
- Background workloads: normal desktop, no known heavy load; not measured

## Model and configuration

- Pack: Qwen4-35B-A3B, Strata Balanced v3, revision `7075570aadec5c33168c9295521d032bc2b83c48`;
  `Balanced.gguf` + `Qwen4-35B-A3B-PLE-Q4.gguf`
- Layer split 18; prefill 8192; KV int8 with `--kv-grow`; expert cache auto; VRAM reserve 400 MiB
- MTP on, spec 2; context 65,536 per slot
- Full profile of the standard run: [profile.json](profile.json) (local paths replaced)

```text
strata.py serve --profile profile.json --parallel 1 --port 8080
```

## Method

1. **Standard benchmark**, `strata bench run`, protocol `strata-qwen38-thinking-v1-draft.1`, track
   `custom`, 1 slot. The protocol is a draft written for Qwen3.8-Flash-Next, so do not compare these
   rows directly with that model. Runner output is in [standard/](standard/);
   only whitespace and `provenance/` were trimmed, see [TRIMMED.md](standard/TRIMMED.md).
2. **Agent load**, [agents-bench.py](agents-bench.py): 1 or 3 clients send new prompts of 200 rule
   lines for 40 s, 600 generated tokens each, temperature 0.2, `ignore_eos`, prompt cache off. Total
   speed is all generated tokens divided by the time the last answer finished, so it **includes
   prompt processing**. Three runs, with 1 slot for 1 agent and 3 slots for 3 agents.

## Results

Standard benchmark, 3 runs per row, median (range). No tokens were reused. All nine requests reached
the 512-token cap while still reasoning.

| Prompt tokens | Generated tokens | Prompt tok/s | Decode tok/s | TTFT seconds |
| ---: | ---: | --- | --- | --- |
| 48 | 512 | not shown (fixed cost dominates) | 109.8 (105.5-115.7) | 0.41 (0.31-0.44) |
| 4,064 | 512 | 1446.0 (1434.3-1461.6) | 99.6 (99.4-103.6) | 2.83 (2.83-2.88) |
| 16,358 | 512 | 2106.6 (2106.5-2112.6) | 98.6 (97.8-101.2) | 7.80 (7.78-7.80) |

Agent load, 3 runs per row, total tok/s including prompt processing:

| Configuration | Agents | Median | Runs |
| --- | ---: | ---: | --- |
| Default (auto split, prefill 4096, no explicit reserve) | 1 | 56.5 | 56.6, 56.5, 56.5 |
| Tuned (split 18, prefill 8192, reserve 400 MiB) | 1 | 56.6 | 56.6, 56.9, 49.8 |
| Tuned | 3 | 61.1 | 61.1, 59.9, 62.2 |

- Three agents gave only about 8 % more total throughput than one.
- The tuned settings showed no gain over the defaults with one agent.
- Mean GPU utilization was 42-53 % on the 5060 Ti and 44-49 % on the 2080 Ti in the tuned runs.
- Highest temperature was 57.8 °C.

Single 30 s runs used to pick the settings (3 slots; one run each, so differences of a few tok/s are
not meaningful):

| Change from default | 3 agents | 1 agent |
| --- | ---: | ---: |
| none | 51.8 | 59.6 |
| prefill 8192 | 56.8 | 59.0 |
| layer split 24 | 47.2 | 51.4 |
| layer split 18 | 56.0 | 65.6 |
| MTP spec 4 | 53.2 | 58.4 |
| VRAM reserve 400 MiB | 55.1 | 60.4 |
| `STRATA_PREFILL_CPU_SHARE=0` | 52.2 | 58.9 |

Per-run data: [agents-results.json](agents-results.json).

## Correctness and limitations

- Sanity checks: **10 of 12 passed**. I2 and R4 failed because the answer was wrapped in a Markdown
  code fence instead of being bare JSON.
- No request failed in the standard benchmark. The first 3-agent attempt was discarded because our
  own script expected `predicted_per_second`, which was missing for concurrent requests; the script
  was fixed and the runs repeated. Decode speed per agent is therefore not reported for 3 agents.
- Setup note: the installer put only the RTX 5060 Ti in the generated config; the two-card profile
  was made by hand.
- Not tested: a single card, the stock power limit, Linux, vision, contexts above 16K tokens,
  answer quality beyond the sanity checks. Memory use was not measured.
- AI assistance: an AI coding agent (Claude Code) ran the commands on this machine, wrote
  `agents-bench.py` and drafted this report.
