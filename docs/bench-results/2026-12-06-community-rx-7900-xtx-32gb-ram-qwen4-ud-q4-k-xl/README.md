# [Benchmark] RX 7900 XTX (gfx1100, Windows, 32 GB RAM) / Qwen4-35B-A3B UD-Q4_K_XL / Community — headroom 4 GiB restores the full lend region

> Reported by @icocoon in [issue #8330](https://github.com/Niko1221/Strata/issues/8330).

Qwen4-35B-A3B **UD-Q4_K_XL** on one **RX 7900 XTX 24 GB (gfx1100), Windows 11, 32 GB system RAM** — official Strata desktop 0.2.28 with the `strata-q4-lite` engine component **0.1.75.1** (`windows-x86_64-hip-rdna3`, prebuilt, not source-built). To our knowledge this is the first Qwen4-35B-A3B report on gfx1100 with **32 GB** of RAM: the other XTX Qwen4 reports (#8247, #8136, #8288) all run 64 GB+.

Two things worth sharing:

1. **Tuned numbers at the top of the community range for this card**: 3.0K-class PP median **3,393 tok/s**, 61K PP **3,766 tok/s**, decode **116.3 / 112.2 tok/s** with MTP (draft acceptance 66–90%). The closest quantization neighbour on the same card, #8010 (UD-Q4_K_M, self-built), measured 117.0 decode and 3,688.6 at its 4K prompt.
2. **On a 32 GB machine the default 8 GiB `STRATA_RESIDENT_HEADROOM_GIB` starves the prompt-path lend region**: 111 of 866 slots resident, 87% of lend slots re-read from SSD per chunk, 3.0K PP stuck at ~1,565. Setting `STRATA_RESIDENT_HEADROOM_GIB=4` restores **866/866** and lifts 3.0K PP to ~3,393 (2.2×) and 61K to ~3,766 (1.15×). Decode does not move (111–120 across all three XL arms). The engine's own warning is accurate ("the line above should read N of N") — on a 32 GB box you get that RAM back by lowering the headroom, not by adding RAM.

## Hardware and software

- GPU: RX 7900 XTX 24 GB (gfx1100), driver 32.0.32015.7029
- CPU: Ryzen 7 7800X3D · RAM: 32 GB DDR5 · model and pack on NVMe
- OS: Windows 11, build 26300.9974 (26H2)
- Strata desktop 0.2.28 · engine component `strata-q4-lite 0.1.75.1-windows-x86_64-hip-rdna3` (official prebuilt) · control 0.1.75.2 · bundled HIP runtime amdhip64 7.17
- hipBLASLt tuning table: **enabled** (32 rows, gfx1100, version 100500)
- Model: unsloth UD-Q4_K_XL via the Strata pack — trunk 23.02 GiB + PLE shard 10.73 GiB; expert profile 40×256; MTP sidecar (`mtp-rt`)
- Vision enabled via a CPU `strata-vision.exe` (mmproj BF16); not part of this benchmark

## Configuration (tuned arm, daily driver)

Engine launch (from the process command line; paths abbreviated):

```
strata.exe --serve --pack <qwen4-35b-a3b-ud-q4_k_xl> --native trunk40.gguf
  --native-dense-gguf trunk40.gguf --ple-gguf <XL-shard-2.gguf>
  --expert-profile expert-profile-40x256.bin --expert-cache auto
  --prefill 4096 --kv int8 --max-context 262144 --kv-resident 32768
  --vision --ple-io direct --vram-reserve-mib 512
  --mtp <mtp-rt> --spec 3 --spec-min-p 0.5
```

Instance env:

```
STRATA_RESIDENT_HEADROOM_GIB=4
STRATA_PREFILL_WARM=1
```

Two config notes:

- GUI resource profile **performance**. The "work" profile makes the control layer force `--vram-reserve-mib 2048` (`VRAM_RESERVE_WORK_MIB = 2048` in `strata_control/qwen4_family.py:1209`, applied in `serve/qwen4_kind.py:353`; the desktop `host/server/qwen4.mjs:287-313` also raises an existing value below 2048). On this card that cut expert slots 8,345 → 7,574 and drove lend residency to **0/866** (first arm of the table below) — worth knowing if you switch profiles.
- `--ple-io direct` and `STRATA_PREFILL_WARM=1` were enabled together with headroom 4; we did not isolate them individually.

## Method

- A small Python harness POSTing `/v1/chat/completions`: `temperature 0`, `seed 12345`, `cache_prompt false`, `reasoning_effort off` (`enable_thinking: false`), `max_tokens 256`, non-streaming; all speeds are the engine-reported timings from the response.
- Fixtures: synthetic document-style text, **2,992 tokens** ("3.0K") and **60,944 tokens** ("61K"). Every request carries a unique nonce prefix so the engine reports `0 reused` (no conversation-cache help). One `hi` warm-up before the first batch.
- **10 runs per prompt length** for the tuned arm (batches of 3+4+3, all against one engine session); **7 runs per prompt** (3+4, two sessions) for each sensitivity arm and for IQ4_XS. Medians and min–max over all runs.
- Draft acceptance = `draft_n_accepted / draft_n` from the same timings. The 61K runs hit the 256-token cap; the 3.0K answers ended naturally (72–247 tokens).
- Single client, no concurrency stage.

## Results — UD-Q4_K_XL, tuned arm (headroom 4 · reserve 512 · ple-io direct · prefill warm · MTP spec 3)

| Prompt | PP tok/s (median, range) | Decode tok/s (median, range) | Draft acceptance |
|---|---|---|---|
| 3.0K (2,992) | **3,393** (3,048–3,580) | **116.3** (87–122) | 66–79% (median 77.6%) |
| 61K (60,944) | **3,766** (3,716–3,895) | **112.2** (100–118) | 73–90% (median 81.1%) |

## Sensitivity on 32 GB — same prompts, same engine 0.1.75.1, XL

| Arm | Lend region | Expert slots | 3.0K PP | 3.0K decode | 61K PP | 61K decode |
|---|---|---|---|---|---|---|
| `--vram-reserve-mib 2048` (GUI "work" profile) | 0/866 | 7,574 | 1,293 (1,102–1,363) | 115.1 (80–117) | 2,722 (2,692–2,776) | 103.2 (86–116) |
| `--vram-reserve-mib 512`, default headroom 8 | 111/866 | 8,345 | 1,565 (1,294–1,662) | 120.2 (111–125) | 3,265 (3,187–3,328) | 111.2 (105–119) |
| `512` + `STRATA_RESIDENT_HEADROOM_GIB=4` + `--ple-io direct` + warm | **866/866** | 8,345 | **3,393** (3,048–3,580) | 116.3 (87–122) | **3,766** (3,716–3,895) | 112.2 (100–118) |

The reserve-2048 arm also logs `865 of 865 lendable slots (100%) will read their experts from the pack` and `only 0 of their experts fit in RAM`; the headroom-8 arm logs `755 of 866 lendable slots (87%)`. Decode is essentially flat across the three arms — only prefill moves.

## Engine log excerpts

Default headroom (8 GiB) on this 32 GB box:

```
the expert arena needs 19.92 GiB of RAM and 12.71 GiB is available (7.14 GiB short)
FileExpertSource: the prompt path's lend region: 111 of its 866 slots keep their experts in RAM too
FileExpertSource: WARNING: 755 of 866 lendable slots (87%) will read their experts from the pack
  during a long prompt; expect a slower prompt read on 50K+ token prompts ...
```

With `STRATA_RESIDENT_HEADROOM_GIB=4`:

```
strata: the automatic RAM copy of 8.78 GiB does not fit the available RAM
  (12.11 GiB minus 4 GiB headroom and a 0.25 GiB margin); using 7.86 GiB
FileExpertSource: the prompt path's lend region: 866 of its 866 slots keep their experts in RAM too
  (1.68 GiB of the budget's remaining 4.17 GiB)
strata serve: expert tiers: ... files 0 blobs ...        (no SSD expert reads during prompts)
```

Mechanism: the automatic RAM copy is allocated ranked-experts-first and the lend region last, so a smaller copy budget can leave the lend region uncovered even when the copy "fits". Headroom 4 hands ~3.4 GiB back to the copy and the lend region becomes fully resident. Note the 256K expert arena still does not fit on 32 GB (19.92 GiB needed, ~12 GiB available) — ranked experts fall back to the file tier/mmap, which is fine as long as the lend region is covered.

## Cross-reference — UD-IQ4_XS on the same machine (same engine; reserve 512, no `--ple-io direct`, default headroom, MTP spec 3)

| Prompt | PP tok/s (median, range) | Decode tok/s (median, range) | Draft acceptance |
|---|---|---|---|
| 3.0K | 2,188 (1,965–2,260) | **150.9** (145–162) | 72–86% |
| 61K | 2,499 (2,482–2,546) | **139.7** (127–147) | 72–83% |

IQ4_XS keeps all 10,240 experts in VRAM and its lend region (999/999) fits even under the default 8 GiB headroom (RAM copy 4.43 GiB), so it is insensitive to the headroom knob; its prefill runs on the FP16 path (`every chunk runs 40 of 40 layers on the FP16 path`), which is why its PP is below the XL arm despite the faster decode. Consistent with #8247 (134.2 decode; 2,356–2,700 PP on 64 GB) and the GGUF row of #8136 (138–172 decode; 2,401–2,610 PP).

## Findings for ≤32 GB machines

1. `STRATA_RESIDENT_HEADROOM_GIB` is the dominant prefill knob on 32 GB: 8 → 4 moved lend residency 111/866 → 866/866, 3.0K PP 1,565 → 3,393 (2.2×), 61K PP 3,265 → 3,766 (1.15×). Decode unchanged.
2. The GUI "work" profile silently forcing `--vram-reserve-mib 2048` is a trap on 24 GB cards: 771 fewer expert slots and zero lend residency, 3.0K PP → ~1,293. The performance profile plus an explicit 512 is the healthy shape.
3. The engine's headroom warning text is accurate and points at the right fix; on a 32 GB box the fix is the env knob, not more RAM.
4. Version parity: an earlier session on this machine with engine 0.1.74 (same pack and fixtures, reserve 512, full 866/866 residency) measured 3,584–3,618 at the 3.0K fixture and 3,802–3,898 at 61K. The tuned 0.1.75.1 numbers are inside that band — no prefill regression 0.1.74 → 0.1.75.1 on this path.

## Limitations

- Speed only: no correctness, needle, or quality suite. Single machine, single user.
- 32 GB RAM is the binding constraint; available RAM varied 12.1–15.9 GiB across sessions with background load, and the headroom knob interacts with that. Headroom 3 or 5 untested; long-session Windows behaviour with ~6.4 GiB free not observed.
- `--ple-io direct` + `STRATA_PREFILL_WARM=1` were not isolated from the headroom change.
- No concurrency tests (single slot; cf. #8030 on slot costs).
- Raw per-run JSON (all files), engine logs, and the harness script are available on request.

## Related

Same card: #8247 (IQ4_XS, 64 GB) · #8136 (IQ4_XS GGUF; also the .strata Balanced 8.8 tok/s bug) · #8288 (Linux 0.1.75.1 IQ4_XS decode profile) · #8010 (Q4_K_M self-built — closest quantization neighbour) · #7830 (IQ3_XXS). Same quantization elsewhere: #8030 (R9700 32 GB).

Measurements were run on this machine with the small Python harness above; the write-up was drafted with an AI assistant from the saved engine logs and per-run JSON.
