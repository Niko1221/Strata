# GTX 1070 8 GB, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS on the GGUF path

Measured on 2026-12-10. One Strata engine on one GeForce GTX 1070 8 GB (Pascal, sm_61), Strata 0.2.29, `q4_lite`
engine 0.1.77 (CUDA 12), Windows 11. A Qwen4-35B-A3B MoE on an 8 GB card from 2016: most experts stay in RAM, the
card holds 2,835 of 10,240.

## Results

**Standard benchmark** (`strata bench run`, standard-v1, track custom, 3 runs, a freshly loaded engine before each
run). Medians of the three runs' medians; tok/s.

| Measure | Run 1 | Run 2 | Run 3 | **Median** |
| --- | ---: | ---: | ---: | ---: |
| Decode, short prompt | 60.8 | 60.6 | 60.8 | **60.8** |
| Decode, 4K prompt | 58.6 | 59.6 | 58.6 | **58.6** |
| Decode, 16K prompt | 54.0 | 56.1 | 53.8 | **54.0** |
| Prompt, 4K | 467.8 | 468.9 | 469.1 | **468.9** |
| Prompt, 16K | 507.3 | 507.6 | 507.9 | **507.6** |
| TTFT 16K (s) | 32.30 | 32.28 | 32.27 | **32.28** |
| Sanity (official) | 8/12 | 9/12 | 8/12 | |

- Run ids: `20261210T125331Z-c3bf5bfe`, `20261210T130304Z-a130d275`, `20261210T131025Z-f08e68ad`. 21 of 21 required
  requests finished in each run, 0 failed.
- **Status nonconforming** in all three: the runs were started with `--skip-model-hash`, so no model file was
  hashed. The file is `trunk40-GSQ-RCO-IQ3_XXS.gguf`, SHA-256
  `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b` (Strata's trunk view of ISTA-DASLab's part 1).
- **`results.json` says model `qwen4-35b-a3b-ud-iq4_xs`, quantization `UD-IQ4_XS`: that is only the served model
  name.** The setup keeps the name of the UD-IQ4_XS install it replaces, so clients need no change, and the runs were
  started without `--quantization`. Every run here is GSQ-RCO-IQ3_XXS (one config for all three, attached; the engine
  start line in the run-3 log names the IQ3_XXS trunk and pack).
- Sanity misses are all format, not content (`outputs.jsonl`): I1, I2 and R4 put their JSON value in a
  ```` ```json ```` fence, so it is not one strict JSON value; R3 answers `**DELTA-906**` in bold. Same misses in every
  run (I1 passed once, without the fence). Tool calls 4/4 in every run.

**Load lines** (engine log, run 3): `expert cache auto: 3.61 GiB free, 200 MiB reserved (+107 MiB for the draft head,
+192 MiB for what is allocated after the cache) -> 2835 slots`; `resident RAM mode: 10.51 GiB of experts in RAM
(page-locked), 2861 in the GPU cache; adaptive swaps exchange them with the GPU cache (no file reads)`; `mtp: draft
layer loaded (native Q4_K/Q4_K), 546 MiB of VRAM`. Decode expert-cache hit rate 71-81 % over the run, 4-5 % of routed
experts read by the GPU over PCIe, the rest of the misses computed on the CPU.

## Findings for Pascal (outside the standard suite)

These are the settings that took this card from Strata's defaults to the numbers above. Single tuning runs of the
same standard suite (n=1 each), so read differences under ~5 % as noise.

1. **The Pascal speed table does not reach cc 6.1.** Strata's per-GPU defaults turn the Pascal switches on for
   compute capability 6.0 only (Tesla P100). The GTX 1070/1080/1080 Ti and Tesla P40 are 6.1 and get none of them. Set
   by hand (`STRATA_SIDE_MIXER=2 STRATA_FUSE_WAIT=2 STRATA_B6_MMVQ_ROWS=1 STRATA_FUSE_DECODE=1 STRATA_GR_UP75=1`) they
   gave +4-6 % decode on this card (Strata 0.2.28, UD-IQ4_XS, 6 Dec). Suggestion: extend the Pascal entry to cc 6.1.
2. **The automatic CPU/PCIe split goes wrong for IQ1/IQ2/IQ3 experts.** The engine's own timing line shows the CPU
   (i7-9700K) needs 79-87 µs per missed IQ3_XXS expert against 61-66 µs for UD-IQ4_XS, and the auto rule then sends
   0.45-0.50 of the misses over PCIe. With `--pcie-frac 0.30` (same config, CPU share already off): decode short / 4K
   / 16K 56.7 / 57.7 / 52.2 -> 60.4 / 57.6 / 58.4. 0.25-0.40 were within noise on real prompts; 0.20 hit the GPU
   timeout once (#267). Suggestion: let the auto split weigh the CPU cost of the expert type.
3. **A learned expert profile helps here** (`--expert-profile` from this card's own routing, 10,240 ranked pairs):
   +6-11 % on six real prompts against the uniform 40x256 profile. On UD-IQ4_XS it changed nothing.
4. **The repo's own blk.40 MTP layer beats Qwen's updated MTP weights on an 8 GB card**: 546 MiB of VRAM instead of
   931 MiB leaves room for about 340 more experts, and it wrote 50.0 vs 49.1 tok/s on six real prompts.
5. **Engine stop #267 on this card.** `verify: timed out at layer N ... the GPU did not finish within 5 s` stopped the
   engine during later runs the same day (serve restarted it, the request failed): UD-IQ4_XS 3 times in about 12
   starts, IQ3_XXS once. The three standard runs above had none. The card also drives the Windows desktop; reserve
   200 MiB.

For comparison on the same card family: the GTX 1080 Ti standard run in
[2026-12-06-standard-gtx-1080-ti-5f7120cf](../2026-12-06-standard-gtx-1080-ti-5f7120cf/) used the Qwen4 Compact
`.strata` pack (19.2 / 12.7 / 11.0 tok/s decode, other host). On a GTX 1070 the Compact pack wrote 8-9 tok/s here; the
GGUF path keeps the missed experts on the CPU instead of reading them over PCIe.

## Hardware and software

- NVIDIA GeForce GTX 1070 8 GB (sm_61), driver 582.78; the same card drives the Windows desktop
- Intel Core i7-9700K (8 cores, 8 threads), 48 GB DDR4-3200, SATA SSD, Windows 11 (10.0.26300)
- Strata 0.2.29, `q4_lite` engine 0.1.77 (`windows-x86_64-cuda-cuda12`; the CUDA 13 build has no Pascal code)
- Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` IQ3_XXS (downloaded 10 Dec 2026, revision not recorded), loaded with
  Strata's own tools as trunk view (`qwen4_split_gguf.py`) + pack (`iq_pack.py --compat-bf16`); PLE / n-gram table =
  shard 2 of `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS
- MTP drafter: the repo's blk.40 layer built with `qwen4_mtp_rt.py --experts native`, `qwen4_mtp_spec` 3

## Configuration

[`gtx1070-iq3xxs-config.json`](gtx1070-iq3xxs-config.json) (paths replaced by placeholders): `--expert-cache auto
--resident-experts --expert-profile <learned> --prefill auto --kv int8 --max-context 32768 --vram-reserve-mib 200
--adapt-async 1 --pcie-frac 0.30 --conversation-cache-mib 2048 --vision` (vision projector on the CPU), parallel 1;
env: the five Pascal switches above, `STRATA_EXCHANGE_ROTATE=1`, `STRATA_PREFILL_CPU_SHARE=0`,
`STRATA_ROUTE_TAIL_SKIP=0`; sampling = the model card's (the client sends none; the benchmark sent 1.0 / 0.95 / 20,
effort xhigh).

See [NOTES.md](NOTES.md) for method details and limits.
