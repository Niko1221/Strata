# Community benchmark: 2x RTX PRO 4500 Blackwell, Qwen4-35B-A3B Ultra, Strata 0.2.48: TP=2 vs layer split

Two runs of `strata bench run` (protocol `strata-qwen38-thinking-v1-draft.1`, custom track), 2027-01-01, one fresh server start each.
Results only, no engine changes. The protocol is a draft written for Qwen3.8, so these Qwen4 numbers are pilot data.

**Machine:** 2x NVIDIA RTX PRO 4500 Blackwell (32 GB each, 200 W), Ryzen Threadripper 7960X, 61 GB RAM, Ubuntu 26.04.1, driver 595.112.07.
The report header names one card; there are two.
**Software:** Strata 0.2.48 (Terminal 0.1.100, engine 0.1.100 cuda13).
**Model:** `strata-engine/Qwen4-35B-A3B-Strata`, Ultra, revision `7075570aadec5c33168c9295521d032bc2b83c48`.
**Both runs:** 256K context, int8 KV, MTP, vision on, `--tune skip`.

| Run | Setting | Folder |
| --- | --- | --- |
| A | `--parallel 1`: tensor parallelism TP=2 switches on by itself | [A-tp2](A-tp2/) |
| B | `--parallel 4`: layer split | [B-split](B-split/) |

Medians of 3:

| | A: TP=2 | B: layer split |
| --- | ---: | ---: |
| decode, short prompt (tok/s) | 295 | 232 |
| decode, 4K prompt | 239 | 215 |
| decode, 16K prompt | 257 | 201 |
| prompt reading, 4K (tok/s) | 5,281 | 7,397 |
| prompt reading, 16K | 5,232 | 10,380 |
| 4 requests at once, total tok/s (3 rounds) | not run (serves one at a time) | 442 / 442 / 455 |
| sanity checks | 10 of 12 | 10 of 12 |

- TP=2 writes about 11 to 28 % faster; layer split reads long prompts up to twice as fast.
- The two failed checks (I2, R4: answer is not one strict JSON value) are the same in both runs.
- The RTX PRO 4500 is not in the release notes' TP=2 hardware list; it switched on here (`[strata-tp2] ACTIVE`).
- One run per setting. Nothing here says which setting is better for an agent workload.
- Seen on the same machine but not part of these runs: with TP=2, a custom Q4_K_S GGUF of a Qwen4 derivative stops the engine
  (`dequant: unsupported type 10 or shape 512 x 2048`).

To keep this report small, the folder holds only the two run reports and `results.json` (same data, written compactly).
The raw outputs, config and corpus files of each run are kept by the reporter and can be added on request.
