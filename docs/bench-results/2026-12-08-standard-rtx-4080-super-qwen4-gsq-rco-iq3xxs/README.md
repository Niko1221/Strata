# 2026-12-08: NVIDIA RTX 4080 SUPER 16 GB, Ryzen 7 7800X3D, 64 GB RAM, Windows 10: Qwen4-35B-A3B GSQ-RCO IQ3_XXS


`strata bench run` standard results (`results.json` in this folder) on the official Strata release **0.2.29**
(Control 0.1.77, Qwen4 engine `strata.exe` 0.1.77 `windows-x86_64-cuda-cuda13`), plus the same benchmark on Unsloth's
UD-Q4_K_XL on the same engine for comparison. Single user, one request at a time.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER 16 GB (sm_89), driver 617.14 (WDDM, display attached), PCIe 4.0 x16 |
| CPU | AMD Ryzen 7 7800X3D (8 cores, AVX-512) |
| RAM | 64 GB DDR5 (63 GB visible) |
| OS | Windows 10 22H2 (19045) |
| Strata | 0.2.29, Control 0.1.77, engine 0.1.77 (release) |

## Settings

`strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS --context 1m --kv q4_0 --vision on --drafting dflash2 --set vram-reserve-mib=768 --set resident-experts=on --access local --tune skip`

| Setting | Why |
|---|---|
| `GSQ-RCO-IQ3_XXS`, PLE table Q8_0 (Strata's pick) | 7,997 of 10,240 expert slots on the card (UD-Q4_K_XL: 3,661 at the default reserve) |
| `--context 1m --kv q4_0` | 1M context; `--kv-resident 32768`, the rest of the K/V in pinned RAM |
| `--drafting dflash2` | fastest drafter on this card (see below) |
| `--vram-reserve-mib 768` | Control 0.1.77 raises the setup's 512 to the Windows floor 1,280 on a 16 GB card; 768 gave +20-30% decode against 1,280 with a display attached and no paging seen |
| `--resident-experts` | see "Parking" below |

## Results (`strata bench run`, standard)

| Run | Decode short / 4K / 16K (tok/s) | Prefill 4K / 16K (tok/s) | Sanity |
|---|---|---|---|
| **GSQ-RCO IQ3_XXS, settings above** (`results.json`) | 284 / 257 / 259 | 5,114 / 5,613 | 10/12 |
| GSQ-RCO IQ3_XXS, DFlash2, reserve 768, Strata's default RAM rule | 321 / 259 / 249 | 5,117 / 5,672 | 10/12 |
| GSQ-RCO IQ3_XXS, own MTP layer, reserve 768 | 265 / 241 / 233 | 5,033 / 5,560 | not recorded |
| GSQ-RCO IQ3_XXS, own MTP layer, reserve 1,280 (Control default) | 200 / 199 / 203 | 4,634 / 5,070 | 9/12 |
| UD-Q4_K_XL, MTP (draft layer built from Qwen's weights before 2026-12-07), reserve 1,280 (`results-ud-q4_k_xl.json`) | 157 / 162 / 157 | 3,943 / 4,312 | 11/12 |
| UD-Q4_K_XL, MTP (2026-12-07 weights), reserve 512 | 196 / 189 / 183 | 4,255 / 4,737 | 10/12 |

- Every sanity miss (I1, I2, R4) is a correct answer wrapped in a ```` ```json ```` fence, which the strict-JSON check
  rejects.
- Our own quality kit (47 tasks: math, code, German, instruct, knowledge, honesty, tools, vision; 3 runs at
  temperature 0.6, thinking on) scored 135/135 for both GSQ-RCO IQ3_XXS and UD-Q4_K_XL on this engine: at its ceiling,
  it cannot separate them. Needle retrieval at ~82K and ~259K prompt tokens passed for both.
- Draft acceptance on the same work: the file's own MTP layer 71%, a Q8_0 MTP layer built from Qwen's BF16 weights 73%;
  the Q8_0 layer's extra 386 MiB of VRAM cost more expert slots than its accuracy gained.

## Parking with one slot (DFlash2)

With DFlash2 one request runs at a time; other conversations (an agent's side calls, subagents) are parked. On this
64 GB PC, Strata's Windows rule sets `STRATA_RAM_KEEP_GIB=8` and the conversation cache floor to 8,192 MiB; with the
20.3 GiB Q8_0 PLE table locked in RAM, parking a 80-100K-token session failed
(`skip parking (physical RAM admission; need ~1.1 GiB plus 8192 MiB floor, ~8.4 GiB available)`) and the next turn read
the whole session again. `--resident-experts` (a pinned copy of just the experts not on the card, 4.46 GiB) leaves
~16 GB free and the engine's own 2,560 MiB floor; parking then never failed. Concurrent agents (each a ~43K-token
session, 5 turns of ~200 words, all at once):

| | 2 agents | 3 agents |
|---|---|---|
| DFlash2, 1 slot, `--resident-experts` | 31.6 s | 45.7 s |
| MTP, 1 slot, default RAM rule (parking refused 3x) | 44.8 s | 81.2 s |
| MTP, `--parallel 2/3` + `--batch-mtp`, 512K | 35.9 s | 54.8 s |
| MTP, `--parallel 2` + `--batch-mtp`, 1M | 64.7 s (3.6 GB RAM free, parking refused) | - |

## Pictures

At 1,024 picture tokens, setting `vision.gpu: true` in a run config for `strata serve` starts `strata-vision.exe --gpu`
on demand (`--vram-elastic`, 1,275 MiB). Same reading accuracy as the CPU reader (39-40/40 codes on 1920x1080 text
screenshots); decode 278 / 236 / 250 with the room held (with `--resident-experts` the expert cache cannot shrink for it).

| Request (fresh 1920x1080 pictures, thinking off) | CPU reader | GPU reader |
|---|---|---|
| 1 picture, answer = 40 codes (~300 tokens) | 15.5 / 15.8 s | 1.2 s |
| 1 picture, answer = 1 token: total / engine prompt read | - | 0.70 s / 0.48 s |
| 8 pictures in one request, answer = 1 token: total / engine prompt read | - | 3.31 s / 1.70 s (8,107 tokens) |
| Encode per picture (total minus engine prompt read) | ~14 s (inferred: 15.5 s minus the same answer overhead) | ~0.2 s |

The first picture after the reader stopped (120 s idle) adds ~1 s for its start. The CPU column with a 1-token answer was
not run; a resumed agent session with 33 screenshots kept the CPU reader busy for ~7 minutes (~3,500 CPU-seconds on 8
threads), which agrees with ~13-14 s per picture.

## Files

- `results.json`: the standard run of the settings above.
- `results-ud-q4_k_xl.json`: UD-Q4_K_XL on the same engine.
