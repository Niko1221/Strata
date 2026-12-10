# Qwen4-35B-A3B on one Radeon AI PRO R9700

On 4 December 2026, the Q8_0 MTP drafter raised median short-chat generation speed from 62.5 to
84.9 tok/s. Reading fresh long prompts was faster with drafting off. The table gives medians
from Strata's HTTP benchmark. Model loading and warm-up are excluded.

| Workload | Requests per configuration | Drafting off | MTP |
| --- | ---: | ---: | ---: |
| Chat decode, 54–62 input and 100 output tokens | 9 | 62.5 tok/s | 84.9 tok/s |
| Chat time to first token | 9 | 0.586 s | 0.468 s |
| Prefill, 4,020 input tokens, zero cached | 3 | 3,901.8 tok/s | 2,769.7 tok/s |
| Prefill, 16,058 input tokens, zero cached | 3 | 3,857.4 tok/s | 2,509.1 tok/s |
| Time to first token, 16,058 input tokens | 3 | 4.186 s | 6.424 s |
| Decode on follow-up turns in the coding-agent workload | 15 | 57.0 tok/s | 110.7 tok/s |

The two configurations ran sequentially on a shared host. Individual chat requests ranged from
9.7 to 81.6 tok/s with drafting off and 46.0 to 102.6 tok/s with MTP. The target accepted 493 of
1,194 MTP proposals in the nine chat requests (41.3%). Per-request timings, token counts, engine
settings and cache reuse are in the [ordinary decode results](decode.json) and [MTP results](mtp.json).

## Reproduction

Use the [HIP build and pack instructions at the tested revision](https://github.com/zihaomu/Strata/blob/4cf38862cf9110b73ff4305680e5e193c7f477ee/docs/QWEN4_35B.md). The engine uses upstream
`781d7d55a` with the Qwen4 changes from [PR 7774](https://github.com/Niko1221/Strata/pull/7774)
at `ac85058ca`. The host has two EPYC 9334 CPUs and 504 GiB of RAM. The run used physical GPU 0
at PCI address `0000:03:00.0`, gfx1201, with ROCm 10.1.0 and HIP 7.16.26385. The container image
ID was `sha256:a79c374ab2bc93c0e4358da6c7bda5cb84cf1308e8aff74fc99fc95c511cbd03`.

Both runs used the UD-Q4_K_M GGUF and the same 40-layer trunk. The 20B n-gram embedding table
was read from shard 2 on the host. The packer's `--compat-bf16` path rounded 302 tensors.
The optional drafter was prepared from `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in the same
[model revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c).

- Use one slot, `--kv int8 --max-context 32768 --prefill 2048 --expert-cache auto --vram-reserve-mib 768`
  and `STRATA_NO_ARENA_THP=1`. The GPU held all 10,240 layer/expert pairs (18.77 GiB).
- For ordinary decode set `--spec 2 --suffix-draft 0` and omit the MTP directory. For MTP set
  `--mtp /path/to/mtp/rt --spec 4 --suffix-draft 0`. The drafter used an additional 1,959 MiB of VRAM.
- Run `python terminal/tools/strata_bench.py --config /path/to/config.json --runs 3` with each
  configuration. The suite uses temperature zero and disables thinking. Long prompts have a
  24-token output cap.

Both configurations returned the expected city names in Chinese and English, answered 17 + 25
with 42 and retrieved the exact code `ZK-4189` from a 4,536-token prompt. The [engine log excerpts](engine-excerpts.txt) record the configurations and all nine short-chat requests in each mode. All benchmark requests
completed. The fresh-prompt tests measured up to 16,058 input tokens at concurrency one.
