# Method notes — what went wrong and how it was fixed

Four mistakes: how we noticed, what changed, which file shows it. `results/` holds post-fix data; the `fin-*` files carry this report's numbers, and the four `*-specon.jsonl` shape files are void (item 3).

## 1. The prefix cache was eating `prompt_n`

**Noticed.** The first repeat of a case reported `prompt_n=1932` (2k) or `prompt_n=31192` (32k); the second repeat of the same prompt reported `prompt_n=5` and `wall_s=0.05`, because the engine served the shared prefix from its conversation cache, so prefill throughput was computed over 5 tokens.
Evidence: `~/strata-bench/logs/cmd2-qwen4-new-specon.out` lines 9 and 11 (working tree, not shipped).

**Changed.** `bench.py` puts a unique nonce in front of every prompt — `"[bench " + uuid.uuid4().hex + "]\n" + prompt` in `run_cases` — so no two requests share a prefix.

**See it.** No shipped row is in single digits. `prefill_32k` `prompt_n` is 31,221–31,227 in `results/qwen4-*-specon.jsonl`, 31,223–31,227 in `results/qwen6-*-specon.jsonl`, 31,032–31,038 in `results/fin-hy4-*.jsonl`, 38,325–38,332 in `results/fin-ink-*.jsonl`.

## 2. The first prompt after load paid a one-off GEMM warm-up

**Noticed.** The first request after the model reported `loaded` was far slower than the rest, and the engine log said why: `warmed the BF16 and FP16 GEMM libraries on GPU 0 in 99198 ms`. That 99 s landed inside the first measured case.
Evidence: `~/strata-bench/logs/qwen4-new-specon-20261202-221610/engine-qwen-new-on.log` line 34 (working tree, not shipped).

**Changed.** After `/health` returns `loaded: true`, `bench.py` sends one throw-away turn (`"warm-up: say ok"`, `max_tokens 8`) before any measured case.

**See it.** A small residual is still visible in rep 0 versus rep 1 of `prefill_2k`: 1138.1 then 1210.4 tok/s in `results/qwen4-old-specon.jsonl`, 1116.1 then 1169.6 in `results/qwen4-new-specon.jsonl`. Hence repeats and medians; one first request is not a prefill speed.

## 3. Hiding the other shape-engine package with a suffix did not work

**Noticed.** `inkling` and `hy4` do not select a binary by path; `pin_shape()` hides the packages it does not want. The first version renamed them with a `.benching` suffix, and the two arms then came out the same within noise — impossible for a version A/B. `bench.py`'s comment on `pin_shape` gives the reason: component scanning skips only names that start with a dot, and the version comes from the package manifest, not the folder name. A suffix hides nothing.

**Changed.** The rename now uses a leading dot (`.<name>.benching`), and both shape models were measured again from scratch; only `fin-*` is used here.

**See it.** The void round ships on purpose as `results/inkling-{old,new}-specon.jsonl` and `results/hy4-{old,new}-specon.jsonl`, so a reader can see the failure: there "old" and "new" agree (Inkling `prefill_32k` 1330.7/1322.4 vs 1330.0/1324.1 tok/s; decode 67.6/71.0 vs 67.9/71.0). In the rerun they separate (`results/fin-ink-old.jsonl` 1331.1/1324.6/1317.0 vs `results/fin-ink-new.jsonl` 1320.3/1315.5/1311.3 tok/s). Note the `engine` field is written from the version *requested*, not the binary that ran: it records intent, not proof.

## 4. Decode has two peaks inside one run

**Noticed.** Six repeats of one decode case, one config, rep 0–5: 172.7, 116.9, 117.8, 135.9, 121.7, 121.6 tok/s in `results/fin-q4-old-cold.jsonl`, and 111.4, 143.7, 109.2, 123.7, 118.8, 122.1 in `results/fin-q4-new-cold.jsonl` — 109 to 173 tok/s for the same work on the same machine.

**Changed.** Nothing in the engine. Every repeat stays in the jsonl, medians are reported instead of means, and no decode number is quoted without its spread. That spread is wider than the gap between the two versions here, so this report draws no decode conclusion from it.

## Not measured

No correctness, needle or agent checks were run for these arms. Speed only, one machine, one pair of dates.
