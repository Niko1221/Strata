# Limitations (sanitized for upstream use; carried from the completed measurement mission)

## Protocol and track

1. **Draft, model-specific protocol.** The standard-v1 run used protocol
   `strata-qwen38-thinking-v1-draft.1` — a **draft** whose bundled profile is Qwen3.8-thinking
   specific. Strata 0.2.44 bundles **no official Qwen4 profile**; the protocol itself requires a
   separate profile for other models. The Qwen4 numbers are therefore a **custom track**
   (`--track custom`, attach mode) on the official runner + corpus — **not a conforming
   standard-protocol result**, with no certification or cross-model comparability implied.
2. **Unpinned revisions.** The engine does not expose the quantization-repository revision; the
   runner records model/source/tokenizer revisions as `null` with reasons (`missing` in
   `standard-v1/results.json`). The Hugging Face revision quoted in `README.md` comes from the
   contributor's verified preparation records, not from the runner.
3. **Warm-cache, single pre-run request.** The cache was not emptied between requests (shared
   template prefix only; expert cache warm and evolving); the server had answered 1 request before
   the run. Not cold-model measurements.
4. **Capped performance requests.** Per-stage frozen-corpus caps: warmup 128 (truncated at its own
   cap, excluded), performance 512, quality 2,048. All 9 performance requests reached exactly the
   512-token cap and every completion was 100% reasoning tokens; totals are time-to-cap;
   `first_answer_s` is unavailable for most cases. No request exceeded its cap; all 12 quality
   requests completed normally under the 2,048 cap.
5. **No concurrency measurement.** The optional concurrency stage was not selected (the serving
   server runs parallelism 1). No load/concurrency performance claim exists for Track A.
6. **Quality gate as-is.** 10/12 sanity at temperature 1.0; the two strict-JSON misses are recorded,
   attributed to plausible sampling variance, and were not chased.

## Custom suite (Track B)

1. **Custom tooling.** The frozen suite is contributor-internal; its workloads differ from the
   standard suite and its numbers are not standard-protocol results.
2. **Two decode workloads, kept separate.** 127.1 tok/s (P-SHORT: ~33-token prompts, 64-token cap)
   and 158.4 tok/s (P-MED: 1,117-token prompt, 128-token cap) are different measurements under
   different workload definitions; they are never combined or averaged.
3. **P-LONG size and n.** The "~65K" label is a construction target (35-token/paragraph estimate);
   the **measured** prompt was 50,198 tokens, n=1. TTFT probes are single-trial (TTFT-MED varied
   490→826 ms between paired runs — flagged, not smoothed).
4. **Agentic scope.** 10 deterministic fixture tasks, mock tools (no real execution), programmatic
   scoring, no LLM judge — a narrow quality check, not a generic agentic-capability claim.
5. **Reasoning non-determinism at temperature 0.** Generative token counts vary ±10–30% between
   identical runs; pass/fail and medians were stable across paired v1/v2 runs. The v1 run had an
   aggregation bug (4 tasks misreported as failed; underlying checks true) — fixed in v2 without
   task/scoring changes; v1 preserved. No headline number depends on the buggy aggregation.

## Tuning exploration (Track C)

1. **No candidate adopted.** None met the qualification bar; the baseline configuration is retained.
   Nothing in Track C is an established improvement.
2. **C4 under-qualified.** The +4.4%/+5.9% cold-prefill signals rest on n=2 cold samples per config;
   the confirmation probe's trials 1–2 were prefix-cache hits (~40x faster), indicating real
   cache-dominated workloads likely mute the cold-prefill gain. Research follow-up only.
3. **Decode differences noise-level.** All candidates' decode medians (125.2–125.4) lie inside the
   control's observed band (122.7–128.2). Agentic tied 10/10 everywhere.
4. **No interaction testing** (no independently qualified candidate). C5's MTP counterpart was not
   testable (no MTP artifact); only suffix-drafting spec 3 was tested (−2.3% P-MED). C6
   concurrency-probe response correctness was only partially verified (probe-budget artifact).
5. **Single machine, single day.** All results are scoped to one dual-RTX-5060-Ti workstation and
   the 2026-12-26 window.

## Operational / historical (disclosed)

1. Two C1 runner trials failed during setup (a health-poll trap bug and an API-key race); both were
   preserved and excluded; the runner was fixed; the valid C1 run is reported. No C1 result derives
   from a failed trial.
2. During the C2a cycle, a shared launch preset absorbed the variant's parameter and the control
   restart briefly ran with the variant's cache size. The candidate measurement itself was valid;
   the drift was detected, captured (credentials redacted), corrected, and the control anchors were
   restored and verified before the next measurement; a systematic fix (staged baseline preset +
   per-cycle restore) was applied for all subsequent cycles.
3. The serving configuration has **no persistent CLI engine pin** (the current release writes none
   while the selected engine is the newest — verified in source and live state). Engine selection
   rests on the image-baked engine + `STRATA_NO_AUTO_UPDATE=1`. A future image replacement would
   change the baked engine; that vector is documented, not claimed away.
4. Not measured: storage type, background workloads, model-card revision — each recorded with a
   reason in the runner's `missing` list rather than guessed.