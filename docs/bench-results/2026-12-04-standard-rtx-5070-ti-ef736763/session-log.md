# Session log — 2026-12-04 — Qwen4 35B A3B Q4_K_M on Strata q4_lite: port, prefill, gpu_idle plugin

## What was done

- Ported `Qwen4-35B-A3B-Q4_K_M.gguf` (40 layers, 256 experts top-8, hyper-connection, QSA, GDN, PLE, MTP drafter, vision) onto Strata's q4_lite CUDA engine on the RTX 5070 Ti, and registered it in OpenCode as `strata/qwen4-35b-a3b-q4_k_m`.
- Chose the Python GGUF un-merger over fused C++ plumbing: the engine needs split names (`hc_attn_inject`, `hc_attn_down`, `attn_gate`, `ssm_alpha`, `ssm_beta`), the fused plumbing was written, built, tested, then reverted by the user's choice, leaving the unpatched q4_lite path plus a split GGUF.
- Proved the fused row order from upstream `qwen4exp.cpp` `create_merged` (qkv then gate; beta then alpha; down rows then inject rows) before un-merging, and saved the authority file at `/tmp/opencode/q4llama-qwen4exp.cpp`.
- Replaced the circular `--expert-profile-save` bootstrap with a neutral 40x256 profile (`/tmp/opencode/q4-profile.bin`, all 0.4).
- Benchmarked both resident models end to end (21/21 requests each, 0 failed) and reported the comparison; the user chose to keep Swift resident at the time, then switched to Qwen4.
- Made the setup durable: engine, vision binary, expert profile, pack and MTP rt pack moved into the existing `~/App/Strata-data/` tree, config repointed, wrapper written, fish alias repointed. Nothing depends on `/tmp` any more.
- Fixed the prefill speed: `--prefill 256` was pinned in the config; `auto` now picks 8192-token chunks with a 384-slot ring.
- Patched the qwen4 tokenizer rule into the live `~/App/Strata` tree (the user's choice over keeping a `/tmp` worktree), so `q4_serve` runs the checkout's `server.py`.
- Updated the `model-idle` plugin so the `gpu_idle` tool and the TUI footer follow the running/selected server instead of always resolving to swift.

## Measurements

- Prefill, 16K prompt (16,357 tokens, 0 reused): 1257 tok/s (13.03 s TTFT) before, **5649 tok/s** (2896 ms) after `--prefill auto`. A 57,493-token prompt ran at 5415 tok/s.
- Decode unchanged by the prefill change: 144-168 tok/s, MTP drafting live, expert cache hit rate 88-89%.
- Conversation checkpoint pool: a follow-up turn reused 61,400 tokens in 41.6 ms and 61,659 in 290 ms, so repeated turns cost nothing on the prompt path.
- GPU vision confirmed end to end: an image request reached the server and was answered from the figure; the vision tower loaded on GPU (951 MiB) and warmed in 0.3 s.
- Earlier bench (before the prefill fix, now stale for prompt speed): Qwen4 decoded 165.1 / 159.6 / 147.6 tok/s against Swift's 89.6 / 79.7 / 83.1; Swift prefilled 2171 / 3006 tok/s against Qwen4's 1220 / 1257; sanity 12/12 Swift vs 10/12 Qwen4 (Qwen4 missed I2 and R4, answering in prose instead of strict JSON). Qwen4 wins when output exceeds about 5.7% of new prompt tokens.
- The engine's own docs put prefill close to linear in the prompt chunk on the same engine (256 tokens 185.5 tok/s, 1,024 442.9, 2,048 667.1), which is why the pinned 256 was the bottleneck.

## Decisions

- Split GGUF plus the unpatched q4_lite path, not fused C++ plumbing: the fused arm was built and tested, then reverted on the user's choice.
- Vision uses the F16 mmproj with the worktree-built `strata-vision` (own tower, ignores `--model`); F32 not needed.
- Durable home is the existing `~/App/Strata-data/` tree: `bin/strata`, `bin/strata-vision`, `packs/qwen4-35b-a3b-q4_k_m/`, `mtp/q4-rt/`, `q4-profile.bin`, `strata-qwen4.json`, `run-q4.sh`. Side effect: the pack sits under `<data>/packs`, so the conversation cache gets its SSD tier instead of the "no data folder" warning.
- Tokenizer rule patched into the live `~/App/Strata` tree rather than a `/tmp` worktree, so `run-q4.sh` runs the checkout's `server.py`. The patch is additive (`QWEN4_PRES`); Swift's `qwen35` pre is untouched.
- `gpu_idle` targets: `serverForModel` disambiguates by model id because swift and q4 share port 8080 *and* the providerID `strata`; `activeServer` disambiguates by matching each script's own `--config` path against the process list, because a port scan cannot tell two servers on the same port apart.
- `--idle-unload 900` added to `run-q4.sh`, matching Swift's `start-resident.sh`.

## Files changed (all uncommitted)

- `~/App/Strata-data/run-q4.sh` — new wrapper: `cd` to the data dir, `exec` the checkout's `server.py` with `--engine strata --config …/strata-qwen4.json --port 8080 --idle-unload 900`.
- `~/App/Strata-data/strata-qwen4.json` — all paths repointed into `~/App/Strata-data/`; `--prefill auto`; port 8080; `--max-context 131072`; `--spec 4`; `--vision`.
- `~/App/Strata/terminal/tools/strata_tokenizer.py` — `QWEN4_PRES`, `pre_tokenizer_kind` recognises `qwen4`, `ignore_merges` set for it.
- `~/App/Strata/terminal/tools/test_strata_tokenizer.py` — the two tests that asserted `qwen4` is refused now assert it is accepted; 18 tests pass.
- `~/.config/opencode/plugins/model-idle/shared.ts` — q4 entry in `SERVERS`; new `serverForModel` and `activeServer`.
- `~/.config/opencode/plugins/model-idle/server.ts` — `gpu_idle` default is now `activeServer()`.
- `~/.config/opencode/plugins/model-idle/tui.tsx` — footer row and no-label commands resolve through `serverForModel`.
- `~/.config/opencode/opencode.json` — `qwen4-35b-a3b-q4_k_m` under `providers.strata.models` (context 131072, output 16384, tools true, input text+image, reasoning toggle); spliced, not rewritten.
- `~/.config/fish/config.fish:63` — `q4_serve` alias runs `~/App/Strata-data/run-q4.sh`.
- `~/App/Strata/terminal/serve/server.py` and `terminal/serve/test_server.py` were already modified by the user; not touched here.

## Artifacts in /tmp (scratch, expendable)

- `/tmp/opencode/split_fused.py` — the GGUF un-merger; row order verified against `create_merged`.
- `/tmp/opencode/q4llama-qwen4exp.cpp` — upstream authority for the fused orders and the `1/hc` scale.
- `/tmp/opencode/q4pack-split/`, `/tmp/opencode/q4-mtp-rt/`, `/tmp/opencode/q4-profile.bin` — the originals the durable copies were made from.
- `/tmp/opencode/strata-q4port/` — the worktree: tokenizer patch source, `build-q4lite` (CUDA) and `build-vision` builds, the tooling edits.
- `/tmp/opencode/bench-q4/`, `/tmp/opencode/bench-swift/` — bench results (`README.md`, `results.json`, `outputs.jsonl`); prompt-speed numbers here predate the prefill fix.
- `/tmp/opencode/q4-vision/test.png` — vision test image.
- `/tmp/opencode/q4-tokenizer.patch`, `/tmp/opencode/q4-tokenizer-tests.patch` — the two patches applied to the live tree.
- `/tmp/opencode/local_revise.py` — the timeskip revise command driven by the local q4 model (one bounded chat-completion turn, thinking disabled via `chat_template_kwargs: enable_thinking=false`, target file from `REVISE_TARGET`, fence-unwrapping for ` ``` ` and `---` wrappers).
- `/tmp/opencode/timeskip-demo/` — demo workspace (`release-notes.md` + `.strata/checks.json`, one deterministic `has-status` check, now case-insensitive).
- `/tmp/opencode/timeskip-state/` — the three timeskip run records (`edffa2ff…`, `e7883fdb…`, `360fb6fa…`) with baseline, candidates and checkpoints.

## External source

- The qwen4 split rule is transcribed from llama.cpp master `src/llama-vocab.cpp` (the `qwen35` pattern with `ignore_merges=True`): https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp

## Open questions and next steps

- Vision on GPU is confirmed: an image request reached the GPU server end to end and was answered from the figure. The log shows `strata-vision: own tower … loaded in 0.5 s, on the GPU` and `warmed up at 1024 image tokens in 0.3 s, 951 MiB of GPU memory`.
- Resolved: the live probe is closed by direct check — `GET /v1/models` on 127.0.0.1:8080 returns `qwen4-35b-a3b-q4_k_m`, the OpenCode provider entry points at that exact baseURL, and this session runs on that model, so the live path is proven by the reply itself. The `register.py --probe ...` command in the earlier pending note named a script that does not exist on this machine (searched home, Strata tree, Strata-data, /tmp); there was nothing to run, and the check above is its substance.
- Resolved: the user restarted both servers by hand; `/v1/status` now reports `idle_unload_s: 900.0` and the TUI footer counts down instead of saying "on".
- Remaining prefill levers, untried: `--prefill-head-alias` (lends the output head's VRAM to the prompt path during prompt reads), `--prefill-pipe` (splits chunks so the stages read at once), and bigger auto chunks via `STRATA_PREFILL_AUTO_MAX` / `auto:32768`. The engine deliberately stops auto at 8192 so prompt loans do not cannibalize hot expert slots (#5199).
- Resolved: the standard-v1 re-run and old-vs-new comparison happened (see "Group A" below); the stale prompt-speed figure is retired.
- Qwen4's sanity misses are unresolved and grew: the re-run showed three (I2, I3, R4 — prose instead of strict JSON; I3 joined this run); a sampling or system-prompt change has not been tried.
- Nothing is committed anywhere: the tokenizer patch, the plugin edits, `opencode.json`, the fish config and the new `~/App/Strata-data/` files are all uncommitted work.

## Later in the session: tune sweep and timeskip demo

- Ran `strata tune auto --plan` on the q4 config (read-only, started nothing): quick mode would try one knob (`kv_resident_64k`, "keep more of the conversation in graphics memory"), 5 engine runs, ~12 min of a 20-min budget; answer-changing knobs left out without `--allow-small-differences`, two-card knobs excluded (this PC has two GPUs but not the matching topology the knob wants), three flat knobs thorough-only.
- The user ran the real sweep by hand after freeing the card (`Ctrl+C`, sweep, `q4_serve`). Verdict: **nothing changed** — the candidate was +6.7% faster in 2 of 2 rounds, below the +16.3% keep-bar (identical runs on this PC differed by 8.1%), so no preset was saved and `presets effective` confirms standard settings run. Sweep baseline: 157.3 tok/s decode (runs 157.3 / 170.1 / 169.6), 4831.4 tok/s prompt reads — consistent with the port's numbers.
- Declined the manual `--kv-resident 65536` adoption of the +6.7%: it is a trade, not a freebie (only 64K cells of each QSA layer stay in VRAM, the rest streams from pinned RAM, freed VRAM goes to expert slots), and at max-context 131072 anything past 64K cells would stream. Current config stands as the fastest the evidence justifies.
- Built the timeskip revise command for this machine: `/tmp/opencode/local_revise.py`. The bundled `integrations/harness/revise_once.py` needs the DeepSeek Harness `dsh` CLI, which does not exist here (its default path is a macOS app bundle). The local script makes one bounded chat completion to `127.0.0.1:8080` with the running q4 model, writes the result inside the candidate directory only, and exits 0 for "an attempt was made"; exit non-zero makes timeskip record a failed run rather than a rejected candidate.
- Key API finding: the q4 model is a reasoning model — with default settings all tokens went to `reasoning_content` and `content` came back empty (`finish_reason: length` at 16 max_tokens). `chat_template_kwargs: {"enable_thinking": false}` returns clean content; that is the knob the revise script uses.
- Timeskip proven in all three directions across three runs on the demo workspace (`/tmp/opencode/timeskip-demo/`, prompt "Add a status line with the value draft", one deterministic `has-status` check): run `edffa2ff…` **keep/accepted** (blemish: the model echoed the prompt's `---` delimiters back as fences; fixed `strip_fences` to unwrap `---` pairs and switched the prompt to `===` markers); run `e7883fdb…` **reject/inconclusive** — the gate correctly refused `Status: draft` against the case-sensitive check, proving it is not a rubber stamp (check fixed to `grep -qi`, since capitalisation is not part of the task); run `360fb6fa…` **keep/accepted** with a clean file. The workspace itself was never touched — `apply` remains a separate explicit step.

## Group A: bench re-runs and serving suites (all passed)

- A1 standard-v1 re-run against the live q4 server, old-vs-new comparison: prompt-16k **1257.2 → 5865.6 tok/s (+366.6%)**, TTFT 13.03 → 2.81 s (−78.5%), total 16.4 → 5.8 s (−64.5%), decode 147.6 → 168.1 (+13.9%); prompt-4k 1220.1 → 4688.5 (+284.3%). Sanity 9/12 (I2, I3, R4 prose-instead-of-strict-JSON). New evidence: `~/App/Strata/terminal/bench-results/2026-12-04-standard-rtx-5070-ti-eb28f9b9/`; the old baselines are `/tmp/opencode/bench-swift/results.json` and `/tmp/opencode/bench-q4/results.json`.
- A2 parallel-mixed-v1: c=4 mixed p95 TTFT 1.18–1.32 s, p95 latency 1.46–1.69 s, output 151–175 tok/s; c=8 p95 TTFT 2.41–2.46 s, latency ~2.97 s, output ~172 tok/s. Both arms report `peak active 1` — the engine serves one request at a time; concurrency only builds the queue. Evidence: `/tmp/opencode/bench-parallel-c4`, `/tmp/opencode/bench-parallel-c8`.
- A3 parallel-overload-v1 c=64: 64 launched → 25 completed, **31 rejected** at the admission limit (batch 1 + max_queue 32 = 33), **8 timed out** at the 30 s queue bound (p95 latency 29.98 s), **0 unexpected failures**; post-storm recovery TTFT 0.047 s. The c=16 arm is mathematically impossible (overload concurrency must exceed the limit of 33). Evidence: `/tmp/opencode/bench-overload-c64`.
- A4 parallel-cancel-v1 c=4: `cancel_active` and `cancel_queued` both passed — disconnect delta 1, companions completed, settled true, recovery TTFT 0.045 s. parallel-prefill-cancel-v1 c=4 passed after the config gained `parallel: 2` (slots_effective 2, `peak active 2` in telemetry): mid-prefill cancels settled, recovery TTFT 0.21 s. Evidence: `/tmp/opencode/bench-cancel`, `/tmp/opencode/bench-prefill-cancel`.
- A5 serving-smoke: passed — warmup p95 TTFT 0.096 s, serial 0.028 s (cache hit), mixed 1.0 s / 1.53 s, output 167 tok/s. Evidence: `/tmp/opencode/bench-smoke`.
- A6 vision probe (`/tmp/opencode/vision_probe.py`): cold TTFT 1.37 s (first image, includes encode), warm TTFT 0.02–0.03 s, decode 230.7 tok/s over 3 rounds, model described the figure correctly. The first vision numbers on this card.
- Config changes the user approved for these suites: `max_queue: 32`, `queue_timeout: 30`, `parallel: 2` added to `~/App/Strata-data/strata-qwen4.json` (two restarts, both by the user's hand). The B-arms baseline snapshot is `/tmp/opencode/b-baseline.json`.
- B wrapped as `/tmp/opencode/b_arms.sh`: each arm rewrites the config from the baseline snapshot, waits for the user's restart (detects the server process changing), measures against today's baselines (prefill 5866 tok/s, decode 157–168 tok/s) and reports; arms reset from the baseline automatically, `restore` returns to baseline, `show` prints the current diff, and the tune arms wait until the server is down before launching the sweep.

## Group B: restart arms (in progress)

- B1 `--prefill-head-alias` (+ mandatory `--short-read 0`, `parallel` dropped because head-alias refuses `--batch`): **slower, verdict drop it**. Clean measurement (warmup on r1 to absorb cold costs, then r2/r3 cold on distinct fixtures): r2 3356 tok/s, r3 3350 tok/s vs baseline 5878/5865 — about 43% slower, two independent rounds agreeing. The first attempt was confounded (round 1 = first request on a fresh server at 3297 tok/s, round 2 = 4-token cache hit at 8 tok/s) and was re-measured before any verdict. Head-alias is documented as an 8 GB-card lever (docs/PREFILL_HEAD_ALIAS.md: prefill 292.5 → 667.1 tok/s on an 8 GB RTX PRO 2000); on this 16 GB card the per-prompt head reload is pure overhead.
- Two startup refusals found while wiring the arm, both engine guards in `engine/src/program/generate.cpp`: head-alias needs `--serve`, one GPU, no `--batch`, no `--pipeline-windows`, `--short-read 0`, `--expert-cache 1|auto`, `--mtp`, and a native head. Config `parallel: N` becomes `--batch N`, so the arm must drop `parallel` for its run.
- B2 `--spec 0` (MTP off) is **structurally impossible**: the native IQ pack guard at `engine/src/program/generate.cpp:5782` requires `spec >= 2`, so the drafter's ~928 MiB is a fixed cost, not a toggle. The arm was repurposed to `mtp-min` (`--spec 2`, the minimum allowed).
- B3 `mtp-min` (`--spec 4` → `--spec 2`): **neutral within noise, keep `--spec 4`**. Two rounds of a fixed 256-token generation: 133.0 tok/s (75 drafted / 55 accepted) and 190.2 tok/s (81/62) vs the 157–168 tok/s baseline — the rounds straddle the baseline and their spread exceeds any baseline difference. A narrower verify window neither buys nor costs decode speed. Config restored to baseline (`--spec 4`).
- B4 `prefill-big` (`--prefill auto` → `auto:32768`): **worse, keep bare `auto`**. Warmup on r1, then r2 5206 tok/s and r3 3917 tok/s vs the 5878/5865 baseline — both rounds under, and the round-to-round spread is itself the symptom: 32768-token prompt loans cannibalize hot expert slots on a 16 GiB card, exactly what the engine's #5199 note warns about when it deliberately caps auto at 8192. Parse verified first (the `auto:N` ladder accepts 32768 on CUDA; the only startup-kill probe, `uma_refuse_chunk_if_full`, is HIP-only), so the refusal was real VRAM contention, not a flag error. Config restored to baseline (`--prefill auto`).
- Prefill chapter settled: bare `auto` (8192-token chunks, 5866 tok/s, +367% over the old baseline) is the best of every lever tried — head-alias slower (B1), pipe a no-op on single GPU (guard at `engine/src/prefill/prefill.cpp`, `stages < 2` → off), big chunks worse (B4).