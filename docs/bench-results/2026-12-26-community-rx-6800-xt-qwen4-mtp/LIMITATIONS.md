# Limitations (carried from the completed measurement mission; sanitized for upstream use)

Deviations during the original measurement (documented; none affected fairness or results):

1. **Tooling invocation error (no results impact):** the first warm-up/R1 attempt used a partial
   workload name (`--only w1`) which matched nothing → 0 requests executed; detected immediately and
   redone with full workload names. No measured data affected.
2. **R2 URL correction:** the first standard-suite attempt used the wrong internal port; corrected.
   No results impact.
3. **Repetition counts:** executed exactly per the measurement matrix (w1×10, w2×3, w3×3, w4×2,
   w5×2, w6×3) via per-workload invocations (the script lacks non-uniform reps in one pass).
4. **Counterbalance:** fixed baseline→tuned order in one session (not full ABBA). Same page-cache
   regime, identical treatment; order effect not separately quantified.
5. **Evidence pruning:** the local evidence copy was pruned of large runtime spill (conversation-cache
   files); the originals remain on the measurement machine. Two runtime socket files were not copied
   (not evidence).

Limitations that carry into any upstream use:

1. **Single machine / custom engine:** RX 6800 XT (gfx1030), custom Q4 Lite 0.1.94 ROCm 10.2 build
   (Strata v0.2.42 base, commit `64056e7d`). The upstream release engine (0.1.96 in v0.2.44) was not
   tested for these results. No universal-GPU or universal-version claim.
2. **Single model:** Qwen4-35B-A3B UD-IQ4_XS + one M019-generated MTP runtime pack only.
3. **Production stopped for the window:** benchmark conditions are cleaner than coexistence conditions
   (no external traffic, no queueing). Comparisons to coexistence measurements must note this.
4. **Standard-suite cache:** fresh data dir gives cold cache at rep 1; later reps may hit the
   conversation cache (recorded per-request via `cached_tokens` in `outputs.jsonl`; all observed
   values 0). R1 custom workloads are fully nonce-busted (`cached_tokens = 0` across all 46 requests,
   verified).
5. **Strict-JSON sanity variance:** standard sanity 11/12 (baseline) vs 10/12 (tuned) — strict-JSON
   format checks vary run-to-run at temperature 1.0 across ALL configurations; retrieval 4/4 and
   tool-call 4/4 stable in both arms. Not an MTP regression signal; the deterministic quality suite
   (9/9 both configs) is the quality reference.
6. **Acceptance telemetry correlation:** engine-log acceptance lines correlate to runs chronologically
   (no run-ID tagging); the aggregate is computed over the tuned engine log window.
7. **w4 (32K needle) narrow delta:** baseline needle decode already ~100 tok/s (suffix drafts accept
   highly on the repetitive short needle answer); the MTP delta there is small (+0.7%) — expected,
   not a defect.
8. **Window:** the production interruption was ~21 min, within the authorized 45–60 min window.
9. **Active upstream work:** speculative-decoding work for q4_lite is in active iteration upstream
   (e.g. #11571); MTP behaviour and performance may differ in newer builds. These results are
   version-scoped pilot data, not a universal performance claim.

**No credentials in this package.** Benchmark-local API keys were generated inside the disposable
containers, used transiently, and deleted. The production API key is referenced only by SHA-256
fingerprint in the mission evidence, never in content. No private user data.