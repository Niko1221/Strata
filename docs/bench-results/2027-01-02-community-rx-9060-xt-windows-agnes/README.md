# Agnes 3.1 Flash on an RX 9060 XT 16 GB with 32 GB of RAM

Codex ran these tests on my Windows PC (@OriginalByteMe) on 2 January 2027 (UTC+8) using
[Strata #12908 at 30729db](https://github.com/Niko1221/Strata/pull/12908/commits/30729db9a04cf8b18d428e7558582576480954ac).

Adding `--resident-experts` took the fridge prompt from 24.8 to 51.1 tok/s. By the end of that request the engine had read 6,128 MB of experts from the
GGUF, down from 23,079 MB. That's one launch each, first without the flag and then with it. Windows may have cached the file.

## Repeated runs

Both settings below already had resident experts and MTP on. The tuned runs used a profile saved
from six other prompts and changed three flags together. Each cell shows the median and range in tok/s.

| Prompt | Prefill, base (3) | Prefill, tuned (4) | Decode, base (3) | Decode, tuned (4) |
| --- | ---: | ---: | ---: | ---: |
| Merge two lists | 382.3 (332.4 to 389.0) | 510.45 (442.9 to 596.3) | 78.8 (77.4 to 87.5) | 98.3 (86.3 to 102.8) |
| Fridge | 495.5 (425.9 to 525.6) | 573.2 (374.0 to 596.1) | 65.6 (61.1 to 70.1) | 71.15 (69.7 to 75.5) |
| Bicycle | 600.7 (585.6 to 619.3) | 649.75 (646.1 to 673.5) | 67.5 (67.2 to 69.5) | 71.6 (68.8 to 79.9) |

[All 54 requests](runs.csv) are in launch order, excluding warm-ups and calibration. The CSV uses the API's
token counts, milliseconds and tokens per second for prefill (`prompt`) and decode (`predicted`).
No request reused prompt tokens. All merge replies hit the 384-token cap. The fastest merge accepted 280
of 327 draft tokens. At 102.8 tok/s, [320 GB/s](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9060xt.html?specs=1)
would allow about 3.1 GB of VRAM traffic per output token. This is a mixture of experts with speculative
decoding, so multiplying the whole file size by tok/s would overstate the bandwidth needed.

The decode ranges overlap for all three prompts. With six speculative tokens, merge dropped to 76.5 tok/s.
The second tuned launch also had the slowest fridge prefill of the repeated runs at 374.0 tok/s.
These were short prompts used to pick settings. There was no ABBA run or held-out evaluation.

## Hardware and build

- Ryzen 7 5700X3D, ADATA SX8200PNP NVMe, Windows 11 Pro 26300, Radeon driver 32.0.32031.5009.
- Strata engine and control 0.1.100, HIP gfx1200, ROCm 10.2.0a20260930, default rocBLAS kernels.
- [Preyazz IQ3_XXS](https://huggingface.co/Preyazz/Agnes-3.1-Flash-GGUF/tree/8346791a749fdf9c5fc7b2cf7b7f92a0b287c981),
  `Agnes-3.1-Flash-IQ3_XXS.gguf` (30,070,697,312 bytes).
- Background load, power limits, peak memory, time to first token and end-to-end latency weren't measured.

From the checkout above with the Windows HIP build environment set up, the compiler linked the engine.
Packaging failed on one kernel. Only the local packaging retry used `STRATA_HIP_SPILL_GATE=0`.

```bat
set STRATA_HIP_ARCHS=gfx1200
set STRATA_CMAKE_EXTRA=-DSTRATA_GEOMETRY=agnes31
set STRATA_NO_VISION=1
set STRATA_NO_SPLIT=1
set CMAKE_BUILD_PARALLEL_LEVEL=2
set STRATA_ROCM_KEEP=1
call terminal\tools\hip\build_windows.bat
```

```text
VIOLATION [gfx1200] vgpr=256 vgpr_spill=19 (allowed=15) private=80B  void strata::kernels::(anonymous namespace)::native_gu_multi_kernel<144, false, true, false>
check_hip_spills: inspected 5655 unique kernels across gfx1200 (spilling=202, known=201, violations=1)
```

## Model and settings

Run these from `terminal` with `$file` pointing to the GGUF and `$dir` to the model directory.

```powershell
python tools/iq_pack.py --gguf $file --out "$dir/pack" --compat-bf16 --direct-native
python tools/qwen4_neutral_profile.py "$dir/neutral.bin" 48
python tools/qwen4_mtp_rt.py --gguf $file --out "$dir/mtp" --experts native
Copy-Item data/draft_vocab.bin "$dir/mtp/draft_vocab.bin"
```

Control ran `python -B serve/server.py --engine strata --config <config> --host 127.0.0.1 --port 8095`
with `arch=qwen4exp`, `backend=hip`, `vram_elastic=false` and the pack's tokenizer.
The base engine command below uses paths relative to the model directory and `%GGUF%` for the filename. Set `STRATA_Q4_TIER_RESET=0`
for base to keep experts in place between requests. Control dropped `--draft-mtp-spec 4` from the early
runs, so the table uses the `--spec` values the engine received.

```bat
engine\strata.exe --serve --pack pack --native %GGUF% --native-dense-gguf %GGUF% --ple-gguf %GGUF% ^
  --ple-io mmap --expert-cache auto --expert-profile neutral.bin --spec 5 --prefill 2048 ^
  --max-context 32768 --kv int8 --vram-reserve-mib 1536 --mtp mtp --resident-experts ^
  --spec-min-p 0.5 --mtp-draft-vocab mtp\draft_vocab.bin --conversation-cache-min-tokens 1024
```

| CSV run | Settings |
| --- | --- |
| original | Base with tier reset on, no resident flag, no draft vocab or min probability flag, `--spec 2`, reserve 2048 MiB |
| resident | Original plus `--resident-experts` |
| wide | Resident with `--spec 4` |
| reuse | Wide with tier reset off |
| fast | Base with `--spec 4` |
| vocab | Fast without `--spec-min-p` |
| wide5, final1, final2 | Base during the first round, excluded from the repeated runs above |
| base1 to base3 | Base |
| rank1 | Base with the calibrated profile below |
| mem1 | Rank1 with a 1024 MiB reserve |
| conf1 | Rank1 with `--spec-min-p 0.8` |
| pcie1 | Rank1 with `--pcie-frac 0.15` |
| six1 | Rank1 with `--spec 6 --spec-min-p 0.7` |
| combo1 to combo3, live1 | Rank1 with `--spec-min-p 0.7 --pcie-frac 0.15 --adapt-min-gain 3`. The last run used the installed launcher. |

## Requests

Each launch started a fresh engine. Send one user message per POST to `/v1/chat/completions` with
`model=agnes-3.1-flash`, `temperature=0`, `enable_thinking=false` and `reasoning_effort=off`.
Warm up once with a 16-token limit, then send each prompt once with `max_tokens=384`.
The first round stopped after chat on each launch. Loading and warm-up are outside the timings.

| Request | Prompt |
| --- | --- |
| warm | What is 17 + 25? Reply with just the number. |
| merge | Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests. |
| chat | Explain in two paragraphs how a refrigerator moves heat from inside to outside. |
| extra | Explain how a bicycle changes gears and why lower gears help when climbing a hill. Give two examples. |

For calibration, start base with `--expert-profile-save trained.bin`. Send just these six requests
in order with a 300-token cap, shut down cleanly and use `--expert-profile trained.bin` on subsequent ranked runs.

1. List ten practical tips for learning a new language as an adult, one sentence each.
2. Write a Python class for a least recently used cache, including tests.
3. Explain why a lunar eclipse happens, then give a short analogy.
4. Write a TypeScript function to flatten a tree of file paths. Include error handling and two tests.
5. Compare working from home to a shared office. Describe each in one paragraph.
6. Write a SQL query to show monthly sales by product and explain how it works.

## Last launch and limits

Windows reported 385.4 MiB of shared GPU memory above the pinned allocation after load.
The engine opened 6,102 of 8,143 planned slots. The 32K context was configured but the longest
prompt here was 284 tokens.

```text
strata start: engine=native-single-gpu@0.1.100 file=Agnes-3.1-Flash-IQ3_XXS.gguf win=16/16 prompt_fused=0/48 drafter=mtp switches=none vram_free_mib=1574 slots=6102/8143/12288 reserve_mib=1536(flag) kv=int8/32768/vram experts_ram_gib=7.62 experts_ssd_gib=6.16 pcie_frac=0.15 link_gbps=0.0 cores=7
strata serve: prompt 277 tokens = 0 reused + 277 read in 465 ms (596.1 tok/s), 219 generated in 3141 ms (69.7 tok/s), drafts accepted 124 of 195, 1 checkpoints
strata serve: expert tiers: GPU 99013 hits this request; since the start RAM 41358 blobs, files 1 blobs 1.2 MB read (the GGUF in place)
```

All 21 warm-ups returned 42 and all 54 timed requests completed. The generated code wasn't run.
Vision, long context, answer quality and greedy versus speculative parity are untested.
