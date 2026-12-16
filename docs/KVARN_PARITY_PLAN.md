# KVarN parity plan for Qwen4 on CUDA

**Status — qualification in progress.** Qualify `feat/kvarn-precision-tail` first. Then merge that
accepted branch **into** `kvarn-k-v-matrix`, integrate independent key and value widths there
and qualify the merge result. Keep KVarN opt-in. Preserve standard quantization defaults.

The release test is four simultaneous 512K sessions with streamed KV, pipelined MTP and a
physical two-GPU split. Each supported configuration must also work alone and in combination.
Require at least 90% of standard throughput and at most 110% of standard latency **per case**.
There is no qualifying measurement yet.

### Baseline milestones

These checks cover individual paths. The checklists below stay open until the full
combination passes on each branch.

- [x] Add bounded single-slot KVarN streaming. On two RTX 3090s split at layer 22,
  KVarN4 generated the same 64 tokens from a 6144-token prompt with full residency
  and a 4096-cell window. Both runs accepted 31 of 32 MTP proposals.
- [x] Add launch checks for installed CUDA GGUF engines. The Terminal and desktop
  check the engine's advertised routes before applying explicit cache options.
- [x] Add native slot, retrieval and timing probes plus an HTTP comparison tool.
  Run the probes separately for every configuration being qualified.

## 1. Reproduce the target before changing the engine

- [ ] **Benchmark owner** — Use this Windows Q5_K_S control profile. Prepare
  isolated test profiles pointing at the engine under test. Keep the installed launcher and
  user data intact. Record the actual model files, build options, GPU models and order, bus
  topology, driver, OS, free RAM and VRAM, final engine arguments and effective startup modes.
  Exclude private inputs and credentials from evidence.

| Setting | Required control |
| --- | --- |
| Model | Qwen4-35B-A3B UD-Q5_K_S GGUF, `q4_lite`, trunk40, same pack, PLE, 40×256 expert profile, tokenizer and drafter. Use the Q5_K_S API alias for clients. Preserve the installed runtime's internal GGUF compatibility name so it can resolve the MTP directory. |
| Cache | `--kv int8 --max-context 524288 --kv-resident 196608` per slot, `--prefill 256`, `--rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144` |
| Placement | CUDA 0 then 1, `--layer-split 22` (layers 0–21 and 22–39), `--batch 4 --batch-groups 2` |
| Drafting | MTP, `--spec 2 --spec-min-p 0.5 --batch-mtp`, `STRATA_PIPED_MTP=1`, `STRATA_BATCH_MTP=0`. The CLI switch enables batch MTP even with that environment value. Verify one possible proposal per active slot per window and four drafters on the last GPU. |
| Other inputs | `--expert-cache auto --vram-reserve-mib 128 --no-prefill-borrow --mmap-experts --ple-io direct --conversation-cache-mib 16384 --conversation-cache-min-tokens 1024`, vision enabled with GPU encoding off, `STRATA_FILE_RELEASE=1` |

For gateway tests, load the profile eagerly and verify the final arguments. For native
comparisons, pass the profile directly to isolated engines. Check free RAM before pinning
memory and record warnings. Confirm transfers from RAM and two groups of two. A launch
with four allocated slots cannot prove four active long requests.

- [ ] **Engine owner** — On the original baseline, record `--kv-capabilities`, reproduce the
  resident single-slot control on one and two GPUs, then capture the separate stream, batch
  and pipeline rejections. Use a smaller matched context for resident controls if needed.
  Archive the unchanged standard path as the regression reference. No reduced case replaces
  the release test.
- [ ] **Test owner** — Turn the table below into a case ledger. Record each case's requested
  and effective modes, input lengths, active slots over time, result, evidence and owner.
  Keep failed, skipped and unrun cases visible. Mark a combination inapplicable only with a
  corresponding standard-engine restriction and a negative test.

### Minimum topology matrix

Run **each column** against each row. Repeat with drafts off and with supported MTP, with
streaming and buffered client replies. Exercise two and four active slots in the batch rows.

| GPU placement and requests | Fully resident | Streamed from pinned RAM |
| --- | --- | --- |
| One GPU, one request | Existing reference | Target streaming in isolation |
| One GPU, multiple slots | Slot isolation | Per-slot maps and eviction |
| Physical layer split, one request | Existing split reference | Per-stage ownership and refill |
| Physical layer split, multiple slots | Serial and pipelined groups | Both group modes, including **4 × 524288**, split 22, two groups, piped MTP |

Use `--kv-resident 0` and a positive window covering the context for resident cases. Test
explicit smaller windows and automatic placement retries for streamed cases. Confirm actual
mode after rounding and the CUDA floor. Include the 20480, 8192 and 4096 retry sizes. Force
misses, eviction and rereads. A logical split on one card is only a handoff test.

## 2. Agree on shared contracts on feat/kvarn-precision-tail

**Integration owner** — Keep one writer for shared headers, `engine/src/program/generate.cpp`
and capability policy. Give the other agents fixtures and agreed interfaces before parallel
work. Add tests for current refusals first. Enable each route only after its positive tests
and unsupported-mode tests pass.

- [ ] Trace `kv_ext_validate_policy` in `engine/include/strata/kernels/kv_ext.hpp`,
  `configure_kv_ext` and `validate_kv_ext_capability` in `engine/src/core/kv_ext_runtime.cpp`,
  both startup checks and the automatic spill refusal in `generate.cpp`. Cover extended
  allocation in `core/layer.cpp`, then `Verifier::stage_batch`, `capture_all` and tree checks
  in `core/verify.cpp` under `engine/src`. Each currently assumes a subset of the target.
  Keep CUDA SM 7.5+ on every owner, Qwen4 geometry and format checks. Standard formats with
  FP16 tails share guards. Preserve their existing support and refusals independently.
- [ ] Define per-layer ownership by device, stage, session, request slot and generation.
  Separate logical record location from device address. Specify who owns committed history,
  pending rows, the exact FP16 ring, indexer checkpoints, graph bindings and completion events.
  Never publish speculative rows to another window, snapshot or user. A failed stage must
  prevent partial publication across the split.
- [ ] Specify how `--kv-capabilities` will advertise tested combinations of format, residency,
  slots, split, drafting and pipeline. A v1 format list alone proves no new combination.
  Keep old engines usable for their known modes. Reject malformed responses and unsupported
  requests before expensive setup. Report requested and actual modes separately.
- [ ] Define counters per owner and slot for logical reads, unique misses, evictions, transferred
  bytes, overflow, fallback use, memory, completed rows and proposed/accepted drafts. Include
  the main session and all stages. Use deltas per run across every map.

**Exit** — Agree on allocation, transfer, commit, restore and error contracts plus golden
fixtures. The following owners can then work concurrently in disjoint files. Serialize edits
to shared files through the integration owner.

## 3. Build the symmetric paths

### A. Streaming and attention

- [ ] Start with `engine/include/strata/kernels/kv_stream.hpp` and `kv_ext.hpp`. Standard
  CLOCK residency moves four-cell blocks. KVarN seals 128 tokens with four records per
  plane, each `2048 × bits + 768` bytes. Plan a pinned authoritative store for committed
  records and a bounded VRAM pool. Keep the open group, tail and rewind history exact.
  Size each plane separately even while widths match. Keep the resident fast path.
- [ ] In `engine/src/kernels/cuda/`, connect `kv_stream.cu`, `kv_ext.cu`, `kv_kvarn.cu`,
  `qsa_ext_attn_device.cuh` and both `qsa_ext_*_attn.cu` paths. Classify each selected row
  at **its query position** using `kv_ext_classify`. Resolve only sealed data. Deduplicate
  transfers without changing selected IDs, order or attention weights. Replace direct logical
  indexing by checked physical lookup. Do not evict a record still in use.
- [ ] Prove the working set fits for all rows of a verification window. Sparse four-cell
  selections can touch many different 128-token groups. Test adversarial scattered IDs,
  repeats and a pool smaller than the distinct set. Implement a bounded exact fallback,
  such as tiled gathering of just the selected rows. Check overflow explicitly. Never drop
  IDs or silently expand the resident budget. Measure transfer amplification before choosing
  whole-group versus finer-grained staging.
- [ ] Integrate conventional and segmented prompt paths in `engine/src/prefill/prefill.cpp`
  with decode, including append, seal, host write-back and prefetch. Test
  `STRATA_KV_HOST_REGISTER` allocation orders, `STRATA_KV_HOST_DMA` versus kernel writes,
  `STRATA_KV_PREFETCH` on/off and stream-event ordering. Rewind, reseal, reset or restore
  must invalidate stale mappings and outstanding copies. Preserve captured graph lifetimes.

**Exit** — Forced eviction, boundary crossings and repeated graph replay match the resident
same-format oracle. No stale reads, unhandled overflow or full-context VRAM mirror.

### B. Slots, verification and drafts

- [ ] In `engine/src/core/session.cpp`, `verify.cpp` and `mtp.cpp`, bind distinct target,
  draft and placeholder states. Carry the right descriptor, epoch, map, scratch and indexer
  through compact, grouped and row-wise paths. The existing grouped INT8 append assumes
  legacy pools. Add an extended path. Check graph keys on slot reuse and mode changes.
- [ ] Extend batch capture, `batch_launch_rows`, deferred commits and `batch_commit_rows`.
  Handle idle rows, multiple contiguous rows per slot and independent accepted counts.
  Preserve each slot's pending K/V, recurrent state and indexer until final judgment.
  Exercise zero, partial and full keep, failed validation, cancellation, stop and immediate
  reuse. Inject failures between prepare and commit. Roll back all affected state.
- [ ] Keep target streaming and the MTP draft ring independent. Test both together and
  isolate them with `STRATA_KV_MAIN_OFF` and `STRATA_KV_RING_OFF`. Restore draft history
  on resume. Check Q4_0 drafts for KVarN 2–4 and INT8 for 5–8. Test solo, serial batch,
  prompt reads in a slot, piped MTP and supported suffix lookup and DFlash2 modes separately.

**Exit** — Each interleaved request agrees with its isolated run, including after rollback,
disconnect, slot migration and reuse. Show actual draft work and per-slot progress.

### C. GPU placement, fit and session movement

- [ ] Match native allocation in `engine/src/core/layer.cpp` to
  `terminal/strata_control/qwen4_fit.py`. Count only owned QSA layers per stage, including
  stages with none. Budget pinned backing, resident records, maps, exact rings, indexer,
  recurrent state, scratch, graph buffers, staging, drafts, main session, all extra slots
  and temporary copies. Compare predictions to peak allocations per GPU and host.
  Keep `--kv-grow` a separate VMM test for eligible resident, unbatched single-GPU runs.
- [ ] Exercise manual and automatic layer cuts, uneven stages, reversed device order, two
  and more physical cards where available, host-mediated handoff and supported overlap.
  Check prompt pipelining (`--prefill-pipe`), serial and pipelined `--batch-groups`, and
  solo speculative `--pipeline-windows` independently. Test wrong guesses, timeouts and
  recovery. A solo pipeline needs distinct GPUs and MTP. It does not pipeline batch windows.
  See [multi-GPU constraints](MULTI_GPU.md).
- [ ] In `engine/src/core/kv_ext_snapshot.cpp`, `conversation_snapshot.cpp`,
  `conversation_state.cpp` and `conversation_file.cpp`, move committed logical records and
  valid exact history, independent of current residency. Preserve v2 compatibility and
  policy validation. Rebuild transient maps on restore. Cover direct and staged slot copies,
  async parking, VRAM/RAM cache, disk spill, checkpoint reuse, edits beyond rewind history
  and interrupted cross-stage restore. Reject corrupt, stale, nonfinite or incompatible
  images. Restore the prior state or explicitly discard the entire failed session.

**Exit** — Demonstrate physical ownership, bounded memory and atomic resume on every stage.
Inject low RAM, pin failure and GPU allocation failure. A reduced slot count, dropped draft,
changed residency or collapsed split fails the requested case.

### D. Launch and client behavior

- [ ] In `terminal/strata_cli/launch/`, reconcile `cmd.py`, `settings.py`, `runner.py` and
  `screens.py`. Remove forced `--kv-resident 0` and one-request limits only for qualified
  engines. Compare preview, saved preset, setup and final argv. Cover omitted, automatic and
  explicit parallelism, stale overrides and duplicate flags. Check the custom GGUF profile
  and named Terminal builds separately. Keep standalone model restrictions intact.
- [ ] Reconcile `terminal/setup.py`, `strata_control/qwen4_family.py`, `setup_config.py`,
  `gpu_fit.py`, `vram_fit.py` and `drafting.py` under `terminal`. Exercise setup streaming
  auto/on/off, platform and RAM safeguards and family-specific windows. Align
  `app/host/server/qwen4.mjs` and `app/host/src/lib/qwen4.ts` with tested capability data.
  No silent substitution of weight quant, KV format, GPU order or context.
- [ ] Trace `terminal/serve/server.py`, `qwen4_kind.py` and `server_parts/engines.py`.
  Verify native `--stream-token`, slot-tagged `BT`/`BDONE`, and JSON versus server-sent
  events on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. Test reasoning,
  answer and tool deltas, structured output, keep-alives, images, usage, stops and protocol
  error endings. Retain batched logprob limits. Mix slow readers, cancellation during
  prefill or decode, queued requests and reconnects. Wait for engine confirmation before
  reassigning a slot. Check follow-up prefixes for cross-client leakage.

**Exit** — Each supported request reaches its intended native mode. Buffered and streamed
results agree after assembly. API streaming and RAM-backed KV streaming work independently.

## 4. Integrate and qualify the baseline

- [ ] **Integration owner** — Join A and B with C's sizing and ownership first. Add D's
  capability exposure per verified route. Run the topology matrix, then repeat with expert
  streaming and contention from direct, mmap and RAM PLE, mapped versus resident experts,
  expert rings, peer tier and helper caches where supported. Keep peer and helper exclusions.
  A replica or the separate all-cards split engine cannot demonstrate layer splitting.
- [ ] Track remaining standard routes individually. Implement and qualify Loop without
  batching, short native attention for normal decode at up to 256 context, and tree
  verification for eligible single-GPU greedy DFlash2. Test branch ancestry and rejected
  tree rows. Keep unsupported combinations guarded. Anything supported by the matching
  standard route but still unavailable on KVarN remains an open parity item.
- [ ] Test [split serving](SPLIT_SERVE.md) separately with compatible prefill and decode
  processes, session save/restore and fallback. Verify actual transfer. Native session files
  require prompt caching and currently exclude batch, layer split and peer devices.
  Internal conversation parking still needs combined coverage.

### Correctness and regression gates

- [ ] Test `kvarn2` through `kvarn8`, default tail 128, zero, larger valid multiples of
  128, context-sized and invalid tails, 8 and 16 iterations. Cross positions 127/128/129,
  tail plus a group, ring wrap and rewind limits. Compare identical token inputs against
  resident same-format records, selected IDs, state and logits. Require byte equality for
  exact copies and committed records, existing numerical tolerances for math and matching
  deterministic continuations. Investigate the first divergence before timing.
- [ ] Separately score quality against standard controls on long retrieval, reasoning,
  tools and vision. Fix workloads and acceptance criteria before running. Different
  quantizations can generate different text. Report failures and MTP acceptance by format.
- [ ] Extend existing CTest coverage from `engine/CMakeLists.txt` and `engine/cmake/`. Run
  `kv_ext_options_test`, `kv_kvarn_codec_test`, `kv_ext_cuda_parity`, `kv_ext_attn_parity`,
  `kv_stream_parity`, `kv_window_parity`, `kv_host_dma_parity`, `qsa_slots_parity`,
  `verify_batch_parity`, `batch_rows_parity`, `batch_read_test`, `split_walk_test`,
  `conversation_snapshot_test`, `conversation_copy_streams_test`, `conversation_file_test`
  and `conversation_split_failure_test`. Add missing combined cases. Run on actual CUDA
  hardware. A GPU skip (including return code 77) leaves the case open.
- [ ] Run `python -m pytest terminal/tests/terminal terminal/serve`, including launch,
  fit, drafting, split, stream ownership, terminal events, slots and Qwen4 parallel tests.
  Run `python terminal/tools/test_setup_qwen4.py` from the root. In `app/host`, run
  `npm test`. Preserve standard defaults and negative coverage for old engines and invalid
  combinations. Build every affected backend. Run `python tools/check` before merging.

### Performance gate for both branches

1. **Pair the controls.** Use the same day's build, hardware, conditions, input tokens,
   decode cap and settings. Change only KV policy and its required draft representation.
   Measure INT8 from the preset plus feasible Q4_0, K8V4 and supported FP8 controls. Include
   FP16 as a reference where it fits. Report each control. Gate against INT8 and the fastest
   applicable standard quant per metric. Missing required controls leave a case unqualified.
2. **Prove the load.** Use the Qwen4 long-context runner and the timing rules in
   [the benchmark protocol](BENCHMARK_PROTOCOL.md). The short HTTP bursts in
   `terminal/tools/strata_bench.py` and single-session `engine/tests/qwen4/kv/kv_bench.py`
   alone cannot qualify this workload. Include short prompts, below/at/above 196608 and
   near 524288 tokens **in each active slot**, reserving room for template and output.
   Use distinct cold prompts, warm runs, reused prefixes, synchronized and staggered arrivals.
   Confirm four overlapping requests, active drafts, per-stage reads and genuine cache
   misses. Keep correctness traces and profiling out of timed runs.
3. **Measure paired rounds.** Warm up consistently. Alternate or randomize control and
   candidate order. Predeclare repeat counts and confidence method. Keep raw per-request
   and round timings. Compare median rates and p50/p95 latencies separately. Use paired
   95% confidence bounds across rounds with enough samples for tails. An interval crossing
   the limit is inconclusive. Keep each format, workload, concurrency and topology separate.
4. **Decide per case.** Require candidate/control lower bound **≥ 0.90** for fresh prompt
   tokens per engine second, accepted decode tokens per engine second, each client's accepted
   output per second from dispatch to completion and aggregate accepted output divided by
   elapsed time from first dispatch to last completion.
   Require upper bound **≤ 1.10** for time to first generated delta, inter-token latency
   and end-to-end time where observable. Use actual token timings for inter-token latency,
   never chunk counts. Exclude cached inputs and rejected drafts from throughput. Record
   errors, unexpected early exits and missing metrics. No passing average can hide a failure.
5. **If slow**, separate quantization/seal cost, transfer bytes and stalls, resident hit rate,
   draft acceptance, stage imbalance, lost graph reuse and queueing. Profile one change at
   a time and rerun uninstrumented controls. Never pass by shrinking context, dropping
   slots, disabling MTP, reducing precision or switching to an easier model.

### Run the probes

From the repository root, replace `ENGINE` with the CUDA binary, `PROFILE.json` with
an isolated profile matching section 1 and `RESULTS.jsonl` with a new output file per
case. Check `ENGINE --kv-capabilities` first. Run these examples only on eligible
routes. Keep missing routes open in the ledger.

```sh
python engine/tests/qwen4/kv/kv_slots.py ENGINE PROFILE.json --kv kvarn4 --prompt 6144
python engine/tests/qwen4/kv/kv_quality.py ENGINE PROFILE.json --candidate kvarn4 --prompt 131072
python engine/tests/qwen4/kv/kv_parity.py ENGINE PROFILE.json RESULTS.jsonl --candidate kvarn4 --prompt 524032 --decode 128 --rounds 40
```

The slot probe forces proposals with `--spec-min-p 0` and disables suffix lookup for
correctness checks only. The quality probe scores exact retrieval separately from
full-vocabulary KL divergence against INT8 at matching answer positions. The timing
probe needs at least 40 rounds and sufficient precision for the bounds above. Its
synthetic tokens measure load only. Distinguish refill bytes from write-back and
estimated mapped reads. These counters do not measure physical PCIe traffic.

For the HTTP checks, start a dedicated idle server on loopback. Replace `PORT` with
its bound port. The probe cancels requests and changes the conversation cache.

```sh
python terminal/tools/kv_api_parity.py --port PORT --slots 4 --run
```

Pair the HTTP results with the native slot probe and `terminal/serve/test_stream_ownership.py`.
An idle HTTP slot alone cannot establish that the engine confirmed cancellation.

**Baseline handoff** — Supply the case ledger, reproducible settings, raw timings, failures,
resource peaks, test output and independent review. Update [KV options](DETAILS.md),
launch help and capability reporting to match measured support. Keep failed modes disabled.
Do not advance to the merge while a required baseline case is open.

## 5. Merge into kvarn-k-v-matrix and integrate asymmetric K/V

- [ ] **Merge owner** — Recheck the fork heads and common ancestor. At investigation the
  branches differed by one baseline-only and nine matrix-only commits despite matching tip
  subjects. From a clean `kvarn-k-v-matrix` checkout merge the accepted
  `feat/kvarn-precision-tail` branch. Confirm both histories are present and inspect even
  cleanly merged files for duplicate optimizations or lost rollback logic. Preserve symmetric
  wire IDs, saved images and bitwise results.
- [ ] **Layout owner** — Reconcile `engine/include/strata/kernels/kv_ext.hpp`,
  `kv_kvarn.hpp` and `engine/include/strata/core/kv_ext_runtime.hpp` first. Carry
  `k_group_bytes`, `v_group_bytes`, `k_plane_bytes` and `v_plane_bytes` independently.
  The descriptor's `record_bytes` is the K stride. Derive V from its format. Audit sizing,
  group lookup, eviction, both transfer directions, prefill, decode, graph reuse,
  rollback, slot copies and v2 restore. Reject swapped incompatible policies. Select mixed
  draft precision by key width. Recheck all symmetric controls across branches.
- [ ] **Launch and build owners** — Preserve `--kv` plus independent `--k` and `--v`
  overrides in either order, preset inheritance and INT8/Q4_0 → K8V4. Validate the **ordered
  pair** in engine capabilities. Align fit estimates and both KVarN sections in
  `DETAILS.md`. Check `engine/cmake/strata_kv_ext.cmake` with default 17 pairs,
  `-DSTRATA_KVARN_K_GE_V=ON` for 28 and `-DSTRATA_KVARN_ALL_PAIRS=ON` for 49.
  All-pairs wins when both are enabled. Test 6/4 and reversed 4/6, equal widths and
  unavailable pairs against the actual build.
- [ ] **Qualification owner** — Repeat sections 1–4 on the integrated branch for symmetric
  and advertised mixed pairs. Rebuild matched standard controls there. Include maximum
  width skew, both draft tiers and each compiled pair before claiming coverage. Compare
  symmetric results to the accepted baseline and investigate any new discrepancy. Rerun
  `python tools/check` on the merge result and review the complete evidence independently.

**Done** means every claimed route has a passing correctness record and applicable performance
evidence on its own branch, including the four-slot release test. If a regression appears,
withdraw the affected capability, preserve the previous working path and reopen its case.
