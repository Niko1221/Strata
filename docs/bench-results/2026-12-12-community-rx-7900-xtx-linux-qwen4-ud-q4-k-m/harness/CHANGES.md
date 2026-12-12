# Harness changes made during the run

(Claude Code: log every edit here with time, file, reason.)

- 2026-12-12 00:19 `scripts/preflight.sh`: the ComfyUI check (`pgrep -fa "comfyui|ComfyUI"`) matched an idle tmux session
  (`tmux new -s dl /srv/models/comfyui/download.sh ...`, downloads finished 2026-12-10, only an idle bash left, no GPU use).
  Narrowed it to python processes whose command line mentions ComfyUI or `main.py --listen` (a real ComfyUI server).

- 2026-12-12 00:21 `bench/phases_core.py` `_hipblaslt_table()`: the Ubuntu package names its library `libhipblaslt.so.1.1`
  (no patch level), so the so-name regex found no version and P02 / P09 would have tried all five gfx1100 tables,
  including ones calibrated for other hipBLASLt versions (invalid solution ids). Now reads
  `/usr/include/hipblaslt/hipblaslt-version.h` first (1.1.0 -> 100100 -> `gfx1100-hipblaslt-100100.txt`, an exact match),
  so-name as fallback.
- 2026-12-12 00:22 `bench/phases_core.py` `p02_official()`: made the command match docs/BENCHMARK_PROTOCOL.md at 7db5058:
  `--suite standard-v1` explicit; `--track custom` (source build, hand-tuned config); `--model-revision` (HF snapshot
  commit of unsloth/Qwen4-35B-A3B-GGUF), `--quantization UD-Q4_K_M`, `--custom-pack` (trunk40 / pack / MTP / profile
  preparation per docs/QWEN4_35B.md), `--build-options` (from build-q4lite-hip/CMakeCache.txt; the installed binary is
  byte-identical), `--background`; `--optional-concurrency` (separate optional stage, does not touch the required one).
  No `--out`: the runner runs from the empty `official/<arm>/` folder and names its output
  `bench-results/<UTC-date>-standard-<gpu>-<run id>/` itself, as the protocol's submission path expects. Arguments are
  shell-quoted. `--source-revision` / `--tokenizer-revision` are left unset on purpose (not known; the runner then
  records null with a reason, which the protocol prefers over a guess). One freshly started engine per arm, nothing sent
  to it before the runner (harness only polls /health), loopback, no API key.

- 2026-12-12 00:25 `bench/engine.py` `wait_vram_released()`: returns immediately in mock mode. In a dry run production
  stays loaded (25 GB VRAM), so every phase end and every mock engine stop waited the full 60 s timeout.

- 2026-12-12 00:33 `bench/phases_ext.py` `p13_llama_swap()`: guard for the run plan rule 10. The test config is a copy of
  /etc/llama-swap/config.yaml with the apiKeys list replaced by a random test key; now the phase refuses (records
  "skipped", writes nothing) unless the original key values are provably absent from the copy. (Checked the format
  with values masked: a literal `apiKeys:` list; Strata backends use --no-api-key.)

- 2026-12-12 00:38 `bench/engine.py` `Engine`: every engine variant now gets `"log": <run>/logs/<name>.<ts>.engine.log` in its
  config. Found in the smoke test: serve/server.py opens the engine's stderr as /dev/null when the config has no "log"
  key (server.py ~line 928), so the engine's own lines (kv choice, hipBLASLt table, warnings, crash text) were lost and
  `engine_log.kv/hipblaslt/errors` were always empty. `read_log()` / `new_log()` now return server log + engine log
  (separate offsets); engine_start records carry `engine_log_path`. No effect on engine behaviour (only where stderr goes).

- 2026-12-12 00:42 `bench/prompts.py`, `bench/ctx.py`, `scripts/preflight.sh`: exact prompt sizing. The chars->tokens
  sizer was off by -4%..+26% in the smoke test (e.g. target 12,902 -> 16,260 tokens; the "over context" prompt for
  268,144 came out at 257,001, i.e. inside the limit, so that edge test tested nothing). New `TokCounter` loads the
  model's tokenizer (HF tokenizer.json, or Strata's pack format vocab.json + merges.txt + pre_pattern rebuilt as the
  equivalent byte-level BPE with `tokenizers`, which preflight now installs in the bench venv). `long_prompt()` counts
  and rescales the body until within 0.2%; the chat-template overhead is learned from each request's prompt_tokens.
  Verified against Strata's own tokenizer (tools/strata_tokenizer.py) on the same texts: 485 / 16,355 / 130,947 tokens,
  identical. Falls back to the old estimate when no tokenizer is available (mock runs). meta gains `counted_tokens`.
- 2026-12-12 00:42 `bench/phases_ext.py` P12 `context_exact_fit_and_one_over`: a 200 for max_tokens = room+1 that clamps and
  ends normally is now NOTE (with `one_over_clamped`), not FAIL; 5xx/errors still FAIL. `prompt_over_context` records
  the counted prompt tokens as proof the prompt was really over the limit.

- 2026-12-12 01:00 `bench/phases_core.py` `_hipblaslt_table()`: version code formula fixed. The tables are named
  major*100000 + minor*100 + patch (1.1.0 -> 100100, 1.4.1 -> 100401); the code built "1"+"01"+"00" = 10100 (the original
  so-name branch had the same bug), so smoke2 fell back to trying all six gfx1100 tables.
- 2026-12-12 01:00 `bench/phases_core.py` `p02_official()`: the runner now runs from the engine's own cwd
  (/srv/models/strata/qwen4-35b-a3b, read-only use) with an absolute `--out <run>/official/<arm>/<UTC-date>-standard-rx-7900-xtx-<arm>`.
  smoke2: from the empty folder the runner could not resolve the server's relative model_path and every arm was
  "nonconforming: no model file could be hashed". The engine config stays byte-identical to production. The protocol
  folder name with the run id is applied when the submission is built (Step 6).
- 2026-12-12 01:00 `bench/phases_ext.py` matrix: replaced `hip_wmma` (=1) and `hip_wmma_auto` with
  `gfx11_wmma_defaults_off`, `gfx11_defaults_off`, `hc_q8_off`, `prefill_warm`. The engine log shows that this build turns
  on 24 exact + 11 matrix-core gfx11 switches (incl. HIP_WMMA) and 8-bit HC weights by default, and skips the hipBLAS
  warm-up because HIP also sees the iGPU; STRATA_HIP_WMMA=1 just repeated the baseline. All four env names exist in the engine source.

- 2026-12-12 01:35 RAM floor (the run plan rule 6) - found in the main run, attempt 1: the engine's RSS ratchets up with each long
  prompt and is only released when the engine exits (one engine: 23.1 GB at 8K -> 27.5 GB at 131K -> 29.1 GB at 196K),
  MemAvailable reached 0.31 GB with 5.4 GB of swap during P05 at 196K/250K, and P03 had silently skipped 11 requests
  (163K reps 2-3, all of 196K/229K/258K) on its RAM check. Run stopped with scripts/restore.sh at 01:32. Changes:
  * `bench/ctx.py` `long_ok()` / `after_long()`: before each long request in P03/P04/P05, restart the engine when
    MemAvailable < 5 GB (`BENCH_RAM_RESTART_GB`), skip only if a fresh engine still has < 2.5 GB, and block a length (and
    longer) once a request there took MemAvailable below 2 GB. Every restart / skip / crossing is a record
    (`engine_restart_ram`, `skipped`, `ram_floor_crossed`). P03 follow-ups never restart (they measure cache reuse).
  * `bench/telemetry.py` `window()`: adds `ram_avail_gb_min`, `gpu_sclk_mhz_min`, `gpu_mclk_mhz_min`.
  * `bench/engine.py` `Engine.start()`: a restart of the same Engine gets new timestamped log files (it reopened the
    server log with "w", which would have erased the earlier start's lines).
  * `bench/phases_ext.py` P12: `ram_pressure` hog leaves floor + 3 GB (a 64K prompt grows the engine by ~2 GB);
    `max_context_1M_300k_prompt` only sends the 300K prompt when >= 8 GB are available after load (else recorded skip).
  Mock-tested with BENCH_RAM_RESTART_GB=1000 at scale 0.2 (16 forced restarts, 0 errors).

- 2026-12-12 01:47 `bench/prompts.py` `long_prompt()`: bisection fallback when the linear rescale does not converge within 1%
  (seen in P05 attempt 2: needle4_65536 came out at 99,231 tokens, needle_131072_50 at 140,957). The running main-run
  process keeps the old code (Python loaded it at start); this applies to later reruns (P03). Results always carry the
  real prompt_tokens, so analysis groups by actual length, not target.

- 2026-12-12 02:17 `bench/phases_core.py` P08: `BENCH_AGENT_TURNS` (default 30) and a RAM stop before each turn (a session
  keeps one engine, so it ends with a `skipped` record instead of restarting). Main-run P08 sessions reached only ~59K
  tokens in 30 turns (the run plan describes ~150K); a longer rerun is planned after the main run.

- 2026-12-12 03:58 `bench/phases_ext.py` P14 soak: RAM guard. Attempt 1 (03:35-03:58) showed the engine's RSS growing at a
  CONSTANT workload (32K prefills + 1K decodes): 24.0 -> 27.1 GB in ~145 requests (~24 MB/request), MemAvailable 5.5 ->
  2.37 GB, no RAM check in the loop. Run stopped with restore.sh at 03:58 (rule 6). Now the soak restarts its engine when
  MemAvailable < 3.5 GB and records `soak_engine_restart` (RSS before/after); thermal abort unchanged.

- 2026-12-12 05:40 `bench/report.py`: `requests.csv` gains an `attempt` column (P03/P05/P08/P14 have several attempts;
  the analysis uses the latest complete attempt per phase).

- 2026-12-12 05:49 `bench/phases_core.py` P02: new default `BENCH_OFFICIAL_MODE=profile` (`url` keeps the old path).
  Attempt 1 (--url) gave valid results, but results.json had `configuration.kv_cache / expert_cache / prefill / mtp /
  experimental_options = null` ("engine options are not exposed by a running server; start it from a profile").
  Profile mode writes the arm's run config (production config + arm env + host 127.0.0.1 + port 18900 + engine log)
  to configs/official_<arm>.<ts>.json and runs `strata bench run --profile <that file>`: the runner starts a freshly
  loaded engine itself (the protocol's own path), records the effective arguments and STRATA_* env, and stops it.
  Also passes `--tokenizer-revision` (= the unsloth snapshot; the pack tokenizer is extracted from that GGUF) and
  `--load-timeout 900`. Out folder `<UTC-date>-standard-rx-7900-xtx-<arm>-profile` (attempt-1 folders untouched).
  Checked on the server without starting anything: the CLI resolves the file (`_source`, `_launch_plan` -> 127.0.0.1:18900).

- 2026-12-12 05:55 `bench/prompts.py` long_prompt: the bisection's upper bound is now
  `max(2 x body, 3 x size estimate, 1000)` chars. With `max(2 x body, 1000)` a collapsed linear rescale (a token-dense
  corpus slice) left the bound far below the target: in P05 attempt 3 every 8K needle prompt was ~1,200 chars
  (330-524 tokens). Those five records are excluded from the needle analysis (size check +-3 %).
- 2026-12-12 05:55 `bench/engine.py` kill_strays: the pgrep pattern matched its own shell (`/bin/sh -c pgrep ...
  /opt/strata/bin/strata ...`) and reported/killed that as a "stray"; bracketed letters prevent the self-match.
  Harmless before (the shell had already exited), but the P02 profile record listed it as an engine left running.
- 2026-12-12 05:55 new phase P16 (`phases_ext.p16_diagnostics`, run only with --phases P16): A) host-RAM growth under
  the soak mix with the conversation cache on / off / off + --prompt-cache 0; B) temperature-0 repeatability with
  conversation cache and MTP on/off. `report.py` writes diag_rss / diag_determinism / soak_engine_restart /
  engine_restart_ram / ram_floor_crossed tables.
- 2026-12-12 06:00 P16 part C: the P08 side-request agent session (parallel 1, 80 turns) with the conversation cache's SSD
  tier on (`--conversation-spill-dir <run>/spill --conversation-spill-mib 20480`); a watcher records the spill
  folder's peak size, the folder is deleted afterwards. `BENCH_DIAG_PARTS=A,B,C` selects parts.
- 2026-12-12 06:00 P16 part D: parallel 2 with `--batch-mtp` (1/2/4/8 clients short decode + one 64K reader beside three
  writers), compared with P10's parallel 2 where the concurrent streams got no MTP drafts.
- 2026-12-12 06:03 P16 part E (only with BENCH_DIAG_PARTS=E): candidate production settings in one session -
  baseline, --kv fp16, --spec 4, and --kv fp16 + --spec 4 + --prefill 8192: short prompts x 2 reps and 4K / 32K / 128K /
  258K prompts (256-token answers) x 2 reps, with the RAM guards; records diag_candidate (load, VRAM after load).
- 2026-12-12 06:10 `bench/sanitize.py`: byte-exact copies. On Windows `read_text()` used cp1252 and `write_text()` CRLF,
  so every text file of the official result changed and the artifact sha256s in results.json no longer matched
  (found while building submission/). Now UTF-8 bytes in/out, files no rule touches are copied unchanged, and the
  output lists the files the rules changed.
- 2026-12-12 06:50 `bench/phases_ext.py` P16 part B: the "MTP off" variants removed `--spec`, but the native (IQ)
  trunk40 pack refuses to start without `--spec T (T >= 2)` (engine rc=1, which ended P16 attempt 1 after
  det_ccache_off). "MTP off" is now: no `--mtp`, no `--spec-min-p`, `--spec 2` (same as P09 mtp_off_spec2). A variant
  that still fails to start is recorded as `diag_determinism started=False` instead of aborting the phase.
- 2026-12-12 07:35 Known issue, not fixed: `prompts.long_prompt` still produced 282-1,046-token prompts for a 4,096-token
  target on two P16-E engines (salts of `cand_spec4` and `cand_fp16_spec4_pf8192`). Analysis drops every prompt more
  than 3 % off target; the bisection for small targets needs another look before the next run.
- 2026-12-12 07:35 Laptop-only analysis scripts (not part of the server harness): `analysis/make_charts.py` (16 charts),
  `analysis/make_appendix.py` (community appendix for `submission/`).
