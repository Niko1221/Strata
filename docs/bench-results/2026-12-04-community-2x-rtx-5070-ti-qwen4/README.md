# Community benchmark on 2x GeForce RTX 5070 Ti (Qwen4-35B-A3B UD-IQ4_XS, layer split)

Measured on 2026-12-04 and 2026-12-05 by a community user. Tested: Qwen4-35B-A3B UD-IQ4_XS (GGUF build, q4_lite
`strata.exe`) on two 16 GB Blackwell cards with a layer split, with and without the MTP drafter, with a hand-picked split,
384K context, `--resident-experts`, pipeline windows, K3 vs K4, the Loop add-on, and (5 Dec, rows 15-24) the draft-head
subset `draft_vocab.bin` and pipeline windows with the draft layer on the first card (`STRATA_MTP_STAGE0=1`). Main
limitation: one run of the standard suite per configuration (three repetitions per case inside it), so differences
under about 5% are within noise.

## Result at a glance

From a plain setup to our final configuration, one change per line (tokens/s, median of 3; row numbers point to the
full table below):

| Step | Prompt 4K | Prompt 16K | Decode short | Decode 16K | Card 1 experts | strata.exe RAM | Row |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| auto split (picked 25), 256K, no MTP | 4,842 | 6,810 | 179 | 174 | not logged | - | 1 |
| + MTP drafter K3 | 4,519 | 6,535 | 249 | 231 | 43 short | - | 2 |
| + `--layer-split 23`, 384K, K4 | 4,008 | 6,123 | 266 | 242 | all | 29.6 GB | 12 |
| + `--resident-experts` | 4,680 | 6,713 | 266 | 243 | all | 17.3 GB | 13 |
| **+ draft-head subset `draft_vocab.bin` (final)** | **4,609** | **6,676** | **295** | **268** | all | - | 18 |

Overall: decode **+65%** short and **+54%** at 16K, prompt -5% / -2%, with 384K context instead of 256K.

Tried and not adopted: `--pipeline-windows 2` (-5 to -20% decode with MTP, rows 16-17 and 23-24), the Loop add-on
(-55%, row 14), `STRATA_SPLIT_OWN=1` (best prompt, but costs card-1 experts, row 10). K3 vs K4 is a tie.

Independent check: #8156 (RTX 4070 Ti + RTX 2080 Ti, Qwen4 UD-Q5_K_XL, `tools/strata_bench.py --runs 3`) found the
same two effects on a different pair: pipeline windows about -14%, the draft-head subset +4 to +9% decode, and the
same cause for the first: the draft layer takes expert-cache room on the first card.

## Hardware and software

- GPU: 2x NVIDIA GeForce RTX 5070 Ti 16 GB (sm_120), PCIe 5.0 x8 + x8 (engine probe: 28.9 GB/s host to device);
  Windows desktop on the CPU's iGPU, so neither card drives a display.
- CPU: AMD Ryzen 9 9950X (16 cores); RAM: 64 GB DDR5 (61.7 GiB visible); storage: NVMe SSD (models on a Samsung 990 EVO Plus).
- OS: Windows 11 (10.0.26300); driver 621.47; CUDA runtime 13.5.
- Strata 0.2.26 (commit `067c61cde`, source checkout), shape engine q4_lite 0.1.74 (`strata.exe`, cuda13), release binary.
- Background: no other GPU work; Strata run as a Windows service (VoiceService wrapper, not Task Scheduler).

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + shard 2), prepared by
  setup (`--family qwen4-35b-a3b --model UD-IQ4_XS`): trunk view `trunk40-UD-IQ4_XS.gguf`, native pack, uniform
  40x256 expert profile. PLE table from shard 2 (setup's residency policy put it in RAM: `--ple-io ram`).
- No vision. Context 262,144, later 393,216 tokens; KV int8, not streamed; prefill auto (8,192 chunks).
- MTP drafter: built the way setup's `qwen4_gguf_mtp_rt` does it (`mtp_fetch` -> `mtp_pack --experts q8_0` -> `mtp_rt`,
  882 MB, 1,189 MiB of VRAM), from Qwen/Qwen4-35B-A3B's own `mtp.*` tensors. Config keys `qwen4_mtp`,
  `qwen4_mtp_mode: on`, `qwen4_mtp_spec` 3 or 4 (serve turns them into `--mtp <rt> --spec K --spec-min-p 0.5`).
- Sampling: the model card's (temperature 1.0, top_p 0.95, top_k 20); thinking on; the suite's own effort.
- Draft-head subset (rows 18-24): the shipped `data/draft_vocab_latin.bin` (62,102 tokens, made for Qwen3.8-Flash-Next)
  copied into the `mtp-rt` folder as `draft_vocab.bin`. Qwen4's vocabulary is the same: all 248,320 token strings
  match. The engine logs `draft head over 62102 tokens (99.5 MiB)`.
- Final configuration (row 13, plus the subset file since row 18), engine start line with paths shortened:

```text
strata.exe --serve --pack <packs>\qwen4-35b-a3b-ud-iq4_xs --native <models>\trunk40-UD-IQ4_XS.gguf
  --native-dense-gguf <models>\trunk40-UD-IQ4_XS.gguf --ple-gguf <models>\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --expert-profile <models>\expert-profile-40x256.bin --expert-cache auto --prefill auto --vram-reserve-mib 512
  --kv int8 --max-context 393216 --resident-experts --layer-split 23 --mtp <models>\mtp-rt --spec 4 --spec-min-p 0.5
```

Run config extras: `"gpu": [1, 0]`, `"layer_split": "23"`, `"reasoning_close_retry": true`,
`"reasoning_loop_recovery": "recover"`, env `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_SPLIT_LEND_RESERVE=0`.

## Method

`strata bench run --url http://127.0.0.1:8090 --track custom` (standard-v1: 1 warm-up, 3 repetitions of the short,
4K and 16K prompts, 12 sanity checks), one suite per configuration, each after a fresh engine start (Strata restarted
between arms). Timings are the engine's own; TTFT is the client's. RAM is the `strata.exe` working set from Windows
after load. All 10,240 profiled experts were resident on the cards in every row except where noted. The engine's own
placement and memory lines for the key rows are in [engine-log-excerpt.txt](engine-log-excerpt.txt).

## Results

Prompt and decode in tokens/s, median (min-max) of 3. Sanity counts a right JSON answer inside ```json fences as passed; the strict checker's count is in brackets (see limitations).

| Configuration | Prompt 4K | Prompt 16K | Decode short | Decode 4K | Decode 16K | TTFT short (s) | Sanity | Data |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| auto split (25), 256K, no MTP | 4842 (4823-4920) | 6810 (6782-6823) | 179 (176-183) | 176 (175-180) | 174 (173-177) | 0.23 (0.16-0.25) | 12/12 (strict 10) | [01](runs/01-auto25-nomtp.json) |
| auto split (25), 256K, MTP K3 | 4519 (4515-4611) | 6535 (6529-6549) | 249 (247-252) | 258 (242-259) | 231 (228-254) | 0.22 (0.16-0.23) | 12/12 (strict 10) | [02](runs/02-auto25-mtp-k3.json) |
| auto split + `--pipeline-windows 2` (auto picked 24), K3 | 3951 (3895-3994) | 6017 (5924-6023) | 264 (261-272) | 243 (243-255) | 231 (228-232) | 0.17 (0.14-0.20) | 12/12 (strict 10) | [03](runs/03-auto25-k3-pw2.json) |
| auto split (25), K4 | 4634 (4596-4641) | 6535 (6511-6559) | 257 (253-261) | 238 (231-247) | 241 (229-243) | 0.22 (0.14-0.22) | 12/12 (strict 10) | [04](runs/04-auto25-k4.json) |
| split 25 (auto), K3, second session | 4513 (4510-4570) | 6480 (6424-6521) | 249 (244-250) | 236 (229-241) | 224 (217-253) | 0.23 (0.16-0.25) | 12/12 (strict 11) | [05](runs/05-split25-k3.json) |
| `--layer-split 24`, K3 | 4006 (3965-4013) | 6001 (5975-6012) | 274 (268-277) | 251 (249-266) | 247 (239-259) | 0.22 (0.16-0.22) | 12/12 (strict 10) | [06](runs/06-split24-k3.json) |
| `--layer-split 23`, K3 | 3942 (3910-3986) | 5959 (5889-6070) | 273 (267-276) | 248 (247-265) | 246 (238-251) | 0.20 (0.17-0.23) | 12/12 (strict 10) | [07](runs/07-split23-k3.json) |
| split 25, K4, second session | 4554 (4516-4632) | 6543 (6532-6544) | 255 (248-265) | 231 (227-246) | 243 (226-244) | 0.22 (0.14-0.23) | 12/12 (strict 10) | [08](runs/08-split25-k4.json) |
| auto split at 384K (auto picked 23), K3 | 3988 (3987-4013) | 6112 (6091-6120) | 274 (268-277) | 250 (249-266) | 247 (239-260) | 0.22 (0.14-0.22) | 12/12 (strict 10) | [09](runs/09-auto-ctx384-k3.json) |
| split 24 + `STRATA_SPLIT_OWN=1`, K3 | 5643 (5408-5744) | 7575 (7550-7618) | 249 (249-254) | 233 (229-255) | 245 (230-255) | 0.20 (0.14-0.22) | 12/12 (strict 10) | [10](runs/10-split24-own-k3.json) |
| split 24, 384K, K3 | 3968 (3921-3973) | 5944 (5942-5948) | 257 (244-261) | 238 (237-238) | 240 (237-242) | 0.20 (0.12-0.22) | 12/12 (strict 10) | [11](runs/11-split24-ctx384-k3.json) |
| split 23, 384K, K4 (expert arena) | 4008 (3904-4037) | 6123 (6026-6139) | 266 (248-269) | 251 (244-251) | 242 (236-251) | 0.22 (0.14-0.22) | 12/12 (strict 10) | [12](runs/12-split23-ctx384-k4.json) |
| **split 23, 384K, K4, `--resident-experts` (final)** | **4680 (4649-4685)** | **6713 (6678-6715)** | **266 (257-270)** | **251 (243-259)** | **243 (237-251)** | 0.20 (0.12-0.20) | 12/12 (strict 10) | [13](runs/13-split23-ctx384-k4-resident.json) |
| Loop add-on (serve turns MTP off), auto split (23), 256K | 2807 (577-2810) | 3896 (3871-3900) | 113 (113-115) | 112 (111-113) | 111 (111-113) | 0.34 (0.23-0.36) | 12/12 (strict 11) | [14](runs/14-loop.json) |
| final (row 13) again, next session | 4560 (4556-4574) | 6639 (6632-6675) | 267 (259-270) | 249 (243-259) | 242 (236-251) | 0.23 (0.14-0.23) | 12/12 (strict 10) | [15](runs/15-final-again.json) |
| final + `--pipeline-windows 2` (split 23) | 4587 (4540-4605) | 6665 (6633-6672) | 254 (248-254) | 231 (231-244) | 219 (218-232) | 0.17 (0.11-0.19) | 12/12 (strict 10) | [16](runs/16-final-pw2.json) |
| final + `--pipeline-windows 2`, split 24 | 4577 (4501-4596) | 6511 (6504-6513) | 236 (233-254) | 224 (223-226) | 216 (209-236) | 0.17 (0.09-0.22) | 12/12 (strict 11) | [17](runs/17-final-pw2-split24.json) |
| **final + draft-head subset (latin, 62,102 tokens): new final** | **4609 (4559-4618)** | **6676 (6675-6687)** | **295 (289-306)** | **277 (268-293)** | **268 (261-276)** | 0.20 (0.14-0.23) | 12/12 (strict 10) | [18](runs/18-final-subset.json) |
| subset + `--pipeline-windows 2` (split 23), draft layer on the last card | 4591 (4565-4647) | 6680 (6677-6716) | 300 (293-312) | 282 (275-299) | 274 (270-279) | 0.19 (0.14-0.20) | 12/12 (strict 10) | [19](runs/19-subset-pw2.json) |
| subset + `--pipeline-windows 2`, split 22, draft layer on the last card | 4582 (4553-4628) | 6764 (6762-6799) | 300 (297-312) | 281 (276-301) | 273 (270-277) | 0.19 (0.11-0.19) | 12/12 (strict 10) | [20](runs/20-subset-pw2-split22.json) |
| subset again, next day (same-day base for rows 22-24) | 4640 (4514-4663) | 6673 (6652-6702) | 296 (288-306) | 277 (270-294) | 269 (262-277) | 0.20 (0.14-0.22) | 12/12 (strict 10) | [21](runs/21-subset-again.json) |
| subset + `STRATA_MTP_STAGE0=1`, split 22, no windows | 4637 (4567-4651) | 6754 (6746-6754) | 296 (291-306) | 276 (269-293) | 268 (262-277) | 0.20 (0.14-0.22) | 12/12 (strict 10) | [22](runs/22-subset-stage0-split22.json) |
| subset + `STRATA_MTP_STAGE0=1` + `--pipeline-windows 2`, split 22 | 4386 (4354-4411) | 6084 (6066-6088) | 248 (242-252) | 220 (220-222) | 214 (213-223) | 0.19 (0.12-0.20) | 12/12 (strict 10) | [23](runs/23-subset-stage0-pw2-split22.json) |
| subset + `STRATA_MTP_STAGE0=1` + `--pipeline-windows 2`, split 23 | 4344 (4331-4362) | 5991 (5984-6011) | 250 (235-255) | 222 (215-234) | 218 (214-227) | 0.19 (0.11-0.19) | 12/12 (strict 8) | [24](runs/24-subset-stage0-pw2.json) |

Memory and placement (engine start lines; the lines themselves are in [engine-log-excerpt.txt](engine-log-excerpt.txt)):

| Configuration | VRAM free with everything loaded (card 1 / card 2) | Card 1 expert slots | strata.exe RAM |
| --- | --- | --- | --- |
| auto split (25), 256K, K3 | 637 / 1,791 MiB | 6,357 of 6,400 (43 short); card 1 lends 1,545 slots to prompts | not measured |
| split 24, 256K | 1,055 / 3,947 MiB | all; both cards lend 1,545 slots | not measured |
| split 23, 256K | 1,841 / 3,009 MiB | all | not measured |
| split 24 + `STRATA_SPLIT_OWN=1` | 1,377 / 3,021 MiB | 5,465 of 6,144 (679 short), own ~1,904 MiB prompt buffers per card | not measured |
| split 24, 384K | 635 / 3,066 MiB | 5,833 of 6,144 (311 short) | not measured |
| split 23, 384K (expert arena) | 1,061 / 2,078 MiB | all | 29.6 GB |
| split 23, 384K, `--resident-experts` | 1,045 / 2,078 MiB | all; RAM keeps only the 4.90 GiB the prompt path borrows (3,090 slots) | **17.3 GB** |
| same + draft-head subset (rows 18, 21) | 1,045 / 2,135 MiB | all | not measured |
| subset + `STRATA_MTP_STAGE0=1`, split 22, no windows (row 22) | 1,529 / 1,649 MiB | all (the draft layer does not move without windows) | not measured |
| subset + `STRATA_MTP_STAGE0=1` + windows, split 22 / 23 (rows 23-24) | 737 / 3,041 and 737 / 3,527 MiB | **5,149 of 5,632 (483 short) / 5,105 of 5,888 (783 short)**: the draft layer moves to card 1 (card 2 gains 1.39 GB free), plus 231-235 MiB for the second verifier | not measured |

## Findings

1. **MTP K3: +39 / +47 / +33% decode** (rows 1-2) for -4 to -7% prompt; drafts accepted 74%.
2. **`--layer-split auto` picked 25 on two equal cards**: every placement predicts the same decode window, the check that
   all experts fit runs before the session carve (card 1 ended 43 slots short), and the prompt loan is not priced in.
   **Split 23/24: decode +9-10%** (rows 5-7) with all experts resident; prompt -8 to -12% because both cards now lend
   prompt slots. At 384K, auto picked 23 by itself (row 9); 384K on split 24 pushed 311 experts off card 1 (row 11).
3. **`--resident-experts` is a win even with every expert on the cards** (rows 12-13): strata.exe RAM 29.6 -> 17.3 GB,
   prompt +17 / +10%, decode the same. The RAM copy keeps exactly the experts of the slots the prompt path borrows.
4. **K3 vs K4: a tie** within one-run noise on identical prompts (rows 2/4 and 5/8: +2 to +8% at 16K, -2 to -3% at 4K).
5. **`--pipeline-windows 2`** (NVIDIA opt-in): decode +1 to +6%, prompt -7 to -14% (row 3). Not adopted.
6. **`STRATA_SPLIT_OWN=1`** gives the best prompt reading (+25 / +17%, row 10) but costs card-1 expert slots, so the
   split-24 decode gain is gone. Not combinable with 384K on these cards.
7. **Loop add-on**: decode -55%, prompt -40% (MTP is dropped on the GGUF build), and no quality gain in our agent test.
8. **384K fits** on split 23 with all experts resident: +128K context cost about 1.75 GB of VRAM across both cards.
9. **The shipped latin draft-head subset works for Qwen4 as is: decode +10 / +11 / +11%** (row 18 vs row 15, same
   setup without it; row 21 repeats it the next day within 1%), prompt and sanity the same. It needs no new file:
   Qwen4 and Qwen3.8-Flash-Next share one vocabulary. Real agent work on it: 285-305 tok/s decode, 69-72% drafts.
10. **Pipeline windows still lose on two cards with MTP.** Without the subset: decode -5 to -12% (rows 16-17 vs 15). With the
   subset but the draft layer on the last card: +1 to +2%, within noise (rows 19-20; the engine notes the draft chain
   shares the last card). With `STRATA_MTP_STAGE0=1` the draft layer moves to card 1 as the engine asks, and decode
   falls **-15 to -20%**, prompt -5 to -10% (rows 23-24 vs 21). The engine's lines show why: the draft layer and the
   second verifier take card 1's expert room, so 483 (split 22) or 783 (split 23) expert pairs no longer fit on it
   and are read from RAM. Without windows, `STRATA_MTP_STAGE0=1` changes nothing (row 22). Not adopted. (An earlier
   version of this report said "all" experts fit in rows 23-24; that was wrong.)
11. **Context past the trained length:** at `--max-context 393216` the engine warns that the model's trained context is
   262,144 and no rope scaling is active (setup writes `--rope-scaling yarn --rope-scale 1.5` above 262,144). We kept
   384K without yarn as headroom; see agent use below.

Agent use (our own Cline-based coding benchmark, blind-scored; details not published): runs were 17-34 minutes. Seen
there, and possibly useful to others: the Qwen4 template keeps all past thinking (`preserve_thinking` default true),
so agent prompts grow to 230-260K and clients compact; some replies end with thinking only (no text, no tool call),
which agent clients read as "done" (`reasoning_close_retry` covers a stop inside the thinking, not after `</think>`);
at temperature 0.6 the thinking fell into degenerate loops ("OK. Emitting. Let me write.") up to the client's thinking
cap 4x more often than at the card's 1.0.

Update 5 Dec, on the new final (row 18) with temperature 1.0 and `"reasoning_loop_recovery": "recover"`: three agent
runs on the same task (one on 4 Dec, two on 5 Dec) took 16-23 minutes and scored close together in a blind review
(code 8 / 9 / 10, review 8 / 8 / 9 of 10; the differences were small details, not misread rules), with no capped or
looping replies. Agent prompts reached up to 236K. The client (Cline) compacts at 90% of its window; with a 384K window
it compacts at about 305K real prompt tokens. In real coding work since 4 Dec, 12 agent tasks sent requests past the
trained 262,144 (peak 317K). Blind reviews of those found no loss from the length alone; the details that were lost
came from the client's compaction (one long spec-writing task: every fault was in the files written after it), so we
now cut long tasks instead of shrinking the window.

## Validation

- **Passed:** every configuration loaded and answered; sanity 12/12 in every row (see Failed for the strict count);
  repeated configurations agree within about 5% (rows 2/5, 4/8, 13/15, 18/21, the last two on different days);
  the engine's placement lines for the key rows are in `engine-log-excerpt.txt`.
- **Failed:** none outright. The strict checker fails I2 and R4 in most rows only because the model wraps a right JSON
  answer in ```json fences; the table counts those as passed and shows the strict count in brackets.
- **Not run:** answer quality beyond the 12 sanity checks (no KL or reference compare; our agent scores are our own and
  not published), 512K (would need `--kv-resident`), DFlash2 (the engine refuses the Qwen4 pack's geometry,
  QWEN4_35B.md section 13), vision, concurrent requests, prompts above 16K in the suite, Linux.

## Limits

- One machine, one engine version, one suite (3 repetitions per case) per configuration: differences under about 5%
  are noise.
- `strata bench run` standard-v1, not `tools/strata_bench.py --long`: no agent-session row and no 32K prompt case.
- Possible bug: `tools/mtp_fetch.py verify` checks against the pinned Qwen3.8-Flash-Next hashes even for a Qwen4
  `--repo` (the tensor names are the same), so every Qwen4 tensor fails verify; fetch itself is fine.

## Thanks

A big thanks to Nico Veit for an awesome job: Qwen4 ran on Strata the day it came out, and two 16 GB cards now
write at 250+ tokens/s with a 384K context.
