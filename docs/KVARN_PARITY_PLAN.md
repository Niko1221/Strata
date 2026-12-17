# KVarN parity plan for Qwen4 on CUDA

**Status — qualification in progress.** Use one branch, `kvarn`, for equal and independent
key and value widths. Both use the same storage, streaming, launch and recovery paths.
Keep KVarN opt-in and preserve standard quantization defaults.

The release test is four simultaneous 512K sessions with streamed KV, pipelined MTP and a
physical two-GPU split. Each supported configuration must also work alone and in combination.
Require at least 90% of standard throughput and at most 110% of standard latency **per case**.
Only results from the combined build count toward its release gate.

### Baseline milestones

These checks cover individual paths. Section 4 defines the representative merge gate.
Keep the broader checklists as coverage inventory. Record unsupported, failed and unrun
combinations separately for each ordered pair and build configuration.

- [x] Verify the saved Windows Q5_K_S boundary sweep on two RTX 3090s, split 22,
  prefill 256, one slot, MTP and lookup off. Compare 8192 context fully resident against
  a requested 4096-cell window. KVarN2 through KVarN8 each covered the implicit default
  and tails 0, 128, 512 and 8192 with 8 and 16 iterations. The saved
  `quality-boundary-*/pairs.jsonl` records 63 unique pairs passed, zero failed.
  Greedy replies and selected IDs matched. Maximum absolute logit difference was zero
  across 1,085 sampled rows. All 49 pairs with a tail shorter than the context showed
  refills on both stages. This is historical correctness evidence, separate from release timing.
- [x] Add bounded single-slot KVarN streaming. On two RTX 3090s split at layer 22,
  KVarN4 generated the same 64 tokens from a 6144-token prompt with full residency
  and a 4096-cell window. Both runs accepted 31 of 32 MTP proposals.
- [x] Add launch checks for installed CUDA GGUF engines. The Terminal and desktop
  check the engine's advertised routes before applying explicit cache options.
- [x] Add native slot, retrieval and timing probes plus an HTTP comparison tool.
  Run the probes separately for every configuration being qualified.

### Historical symmetric control

Before combining the two implementations, the section 1 profile on Windows with two
RTX 3090s produced these median aggregate accepted tokens per second, including prompt
time. Each row used four slots and the alternating rounds in section 4. With suffix
lookup enabled, the engine reported `spec=4`, `mtp_max=2` and `lookup=3` despite the
requested `--spec 2`.

| Prompt → output per slot | KVarN4 | INT8 | Q4_0 | K8V4 | FP8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8192 → 128 | 36.019 | 36.708 | 34.500 | 36.511 | 30.833 |
| 8192 → 768 | 149.602 | 154.826 | 152.823 | 149.245 | 140.619 |
| 200000 → 128 | 1.9110 | 1.3693 | 1.5675 | 1.4097 | 1.2104 |
| 524032 → 128 | 0.4587 | 0.3290 | 0.4160 | 0.3630 | 0.3036 |

The 768-token case missed the slot 0 p95 time-to-first-token target. KVarN4 took
3.663 s versus 3.613 s for INT8, 3.193 s for Q4_0 and 3.183 s for K8V4, a 15.09%
increase over K8V4. Resource sampling gaps and a system clock adjustment leave the
long-run memory peaks unverified. Timings used a monotonic clock.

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

### Representative topology matrix

Cover every row and both residency modes with representative cases. Include two and four
active slots, drafts off and supported MTP, buffered and streaming clients across the sample.
Include the full combined release configuration. Do not require their Cartesian product.

| GPU placement and requests | Fully resident | Streamed from pinned RAM |
| --- | --- | --- |
| One GPU, one request | Existing reference | Target streaming in isolation |
| One GPU, multiple slots | Slot isolation | Per-slot maps and eviction |
| Physical layer split, one request | Existing split reference | Per-stage ownership and refill |
| Physical layer split, multiple slots | Serial and pipelined groups | Both group modes, including **4 × 524288**, split 22, two groups, piped MTP |

Use `--kv-resident 0` and a positive window covering the context for resident cases. Test
explicit smaller windows and automatic placement retries for streamed cases. Confirm actual
mode after rounding and the CUDA floor. Track 20480, 8192 and 4096 retries separately. Force
misses, eviction and rereads. A logical split on one card is only a handoff test.

## 2. Agree on shared contracts for all ordered pairs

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

## 3. Build shared paths for equal and mixed widths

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
  on resume. Check Q4_0 drafts for key widths 2–4 and INT8 for 5–8. Test solo, serial batch,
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
Defer unresolved low-RAM and OOM partial-allocation cleanup in `native_budget` unless a
required check fails without a small standalone fix. Record untested pin and allocation
failures explicitly. A reduced slot count, dropped draft,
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

## 4. Qualify the unified engine

- [ ] **Integration owner** — Join A and B with C's sizing and ownership first. Add D's
  capability exposure per verified route. Run the representative topology matrix. Track expert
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
  combinations. Run `python tools/check` before merging. Compare with unchanged upstream
  on the same host. Triage py-tests, py-serve, py-tools and Arc A750 snapshot differences.
  Pair the Windows host-test symlink failures, all four `fused_gr_q8_tc_*` failures and
  `gdn_chunk_parity` on both revisions. Fix branch regressions. Show matching failures
  before calling them pre-existing. List unavailable backend builds under checks not run.

### Performance gate for the unified build

Use the final binary for each tested pair. Keep section 1 unchanged for every timed workload,
including **four simultaneous slots, 524288 context each, 196608 resident cells, split 22,
two groups and piped MTP**. Use the same hardware, model, inputs, warmup and decode cap
within each pair. Change only KV policy and its required draft representation.

| Workload | Prompt per slot | Output per slot | Paired alternating rounds |
| --- | ---: | ---: | ---: |
| Warm natural, short | 8192 | 128 | 5 |
| Warm natural, medium | 8192 | 768 | 5 |
| Cold streamed, force eviction | 200000 | 128 | 5 |
| Cold release | 524032 | 128 | 3 |

1. For each five-round workload compare with INT8 and the fastest feasible standard
   quant among Q4_0, K8V4 and FP8. Measure feasible controls to establish the fastest
   for each metric (highest rate or lowest latency). For release compare with INT8
   and **each** of Q4_0, K8V4 and FP8 that fits without OOM. Document excluded controls
   with available memory and allocation evidence. Do not risk a known OOM.
2. Reverse arm order every round. Keep a round within one UTC day. Record raw timings,
   settings and memory peaks. Confirm four overlapping requests, draft work and actual
   per-stage reads. Require positive timed eviction counts for forced eviction.
   Keep profiling and correctness traces out of timed runs. HTTP bursts or single
   sessions alone cannot establish this load.
3. For each slot report median fresh prompt and accepted decode tokens per engine second,
   median accepted output per second from dispatch to completion, and p50 and p95 time
   to first token, inter-token latency and total duration. Use actual token timings.
   Report median aggregate accepted output per second from first dispatch to last
   completion. Exclude cached inputs and rejected drafts. Keep slow samples.
4. Report each candidate statistic divided by its matched control statistic. Require
   **≥ 0.90 throughput** and **≤ 1.10 latency** per metric, slot and workload. Do not pool
   slots, formats or workloads to mask a miss. Missing metrics, missing required controls,
   errors and incomplete rounds cannot pass. These are point estimates. Defer 40-round
   statistical runs and confidence-bound decisions. Small-sample p95 is descriptive.
5. Check slot 0 prefill and time to first token by order for both natural workloads.
   Revisit the earlier 3.58 s versus 3.00 s INT8 short result and the 13.9% medium
   prefill dip in reverse order with overlap enabled. If a repeatable cause emerges,
   allow one bounded optimization cycle before freezing the final binary. Otherwise
   retain clean baseline behavior. Report any remaining gap exactly as a miss.
   Never shrink context, reduce slots, disable MTP or change the model to pass.

### Run the probes

From the repository root, replace `ENGINE` with the CUDA binary, `PROFILE.json` with
an isolated profile matching section 1 and `NATURAL.json` with the warm prompt set.
Check `ENGINE --kv-capabilities` first. Run these examples only on eligible
routes. Keep missing routes open in the ledger.

```sh
python engine/tests/qwen4/kv/kv_slots.py ENGINE PROFILE.json --kv kvarn4 --prompt 6144
python engine/tests/qwen4/kv/kv_quality.py ENGINE PROFILE.json --candidate kvarn4 --prompt 131072
python engine/tests/qwen4/kv/kv_parity.py ENGINE PROFILE.json warm128.jsonl --candidate kvarn4 --mode warm --prompt-set NATURAL.json --prompt 8192 --decode 128 --rounds 5 --exclude fp16 --round-seconds 450
python engine/tests/qwen4/kv/kv_parity.py ENGINE PROFILE.json warm768.jsonl --candidate kvarn4 --mode warm --prompt-set NATURAL.json --prompt 8192 --decode 768 --rounds 5 --exclude fp16 --round-seconds 450
python engine/tests/qwen4/kv/kv_parity.py ENGINE PROFILE.json eviction.jsonl --candidate kvarn4 --mode cold --prompt 200000 --decode 128 --rounds 5 --exclude fp16 --round-seconds 3000
python engine/tests/qwen4/kv/kv_parity.py ENGINE PROFILE.json release.jsonl --candidate kvarn4 --mode cold --prompt 524032 --decode 128 --rounds 3 --exclude fp16 --round-seconds 10800 --timeout 10800
```

Use a new output filename per case. Supply `NATURAL.json` with four distinct warmup and
four timed public token arrays, including the template. Confirm the runner defaults match
section 1. FP16 is outside the required controls. The cold synthetic inputs measure load.
The existing runner labels fewer than 40 rounds `smoke`. Use its raw complete paired rows
and the point ratios defined above for this protocol. A smoke footer alone proves nothing.

The slot probe forces proposals with `--spec-min-p 0` and disables suffix lookup for
correctness checks only. The quality probe scores exact retrieval separately from
full-vocabulary KL divergence against INT8 at matching answer positions. Distinguish
refill bytes from write-back and estimated mapped reads. These counters do not measure
physical PCIe traffic.

For the HTTP checks, start a dedicated idle server on loopback. Replace `PORT` with
its bound port. The probe cancels requests and changes the conversation cache.

```sh
python terminal/tools/kv_api_parity.py --port PORT --slots 4 --run
```

Pair the HTTP results with the native slot probe and `terminal/serve/test_stream_ownership.py`.
An idle HTTP slot alone cannot establish that the engine confirmed cancellation.

**Qualification handoff** — Supply the case ledger, reproducible settings, raw timings, failures,
resource peaks, test output and independent review. Update [KV options](DETAILS.md),
launch help and capability reporting to match measured support. Keep failed modes disabled.
Gate the merge on representative topology, physical multi-GPU, native and API streaming,
buffered replies, boundary correctness, regression checks and the paired workloads above.
List unrun combinations explicitly by format, topology, residency, drafting mode and
client route. The exhaustive 1,092 and 2,184 case matrices are residual coverage. Untested
permutations alone do not block the merge or establish support.

## 5. Verify independent K/V widths throughout KVarN

- [ ] **Integration owner** — Confirm both histories are present on `kvarn`. Inspect even
  cleanly merged files for duplicate optimizations or lost rollback logic. Preserve symmetric
  wire IDs, saved images and bitwise results.
- [ ] **Layout owner** — Reconcile `engine/include/strata/kernels/kv_ext.hpp`,
  `kv_kvarn.hpp` and `engine/include/strata/core/kv_ext_runtime.hpp` first. Carry
  `k_group_bytes`, `v_group_bytes`, `k_plane_bytes` and `v_plane_bytes` independently.
  The descriptor's `record_bytes` is the K stride. Derive V from its format. Audit sizing,
  group lookup, eviction, both transfer directions, prefill, decode, graph reuse,
  rollback, slot copies and v2 restore. Reject swapped incompatible policies. Select mixed
  draft precision by key width. Recheck the symmetric controls in the same build.
- [ ] **Launch and build owners** — Preserve `--kv` plus independent `--k` and `--v`
  overrides in either order, preset inheritance and INT8/Q4_0 → K8V4. Validate the **ordered
  pair** in engine capabilities. Align fit estimates and the KVarN section in
  `DETAILS.md`. Check `engine/cmake/strata_kv_ext.cmake` with default 17 pairs,
  `-DSTRATA_KVARN_K_GE_V=ON` for 28 and `-DSTRATA_KVARN_ALL_PAIRS=ON` for 49.
  All-pairs wins when both are enabled. Test 6/4 and reversed 4/6, equal widths and
  unavailable pairs against the actual build.
- [ ] **Qualification owner** — Run the mandatory CUDA tests, `python tools/check`
  and a symmetric regression comparison with the historical control. Repeat the amended
  paired protocol on representative asymmetric cases including 6/4, 4/6 and maximum
  width skew (8/2 and 2/8 with the all-pairs build). Rebuild matched standard controls.
  Cover both draft tiers. List unrun pairs and review results independently.

## 6. Publish one KVarN pull request

Resolve upstream conflicts without rewriting history. Recheck affected gates on the final
revision. Push only `kvarn` without force. Open one upstream PR ready for review, covering
the codec, ordered widths, launch options, streaming, slots, GPU placement and recovery.
Include reproduction steps, hardware, settings, measured ratios and misses. Distinguish
historical evidence from results for the combined build. Separate passed, failed and
unrun checks. Note that HIP and SYCL were not built on this Windows host. Include unrun
combinations, deferred `native_budget` low-RAM/OOM cleanup and deferred 40-round runs.

Verify the new PR is open, targets upstream main and is ready for review. Then comment
on [#9221](https://github.com/Niko1221/Strata/pull/9221) and
[#9421](https://github.com/Niko1221/Strata/pull/9421) with the replacement link, close
both as superseded and verify their status.

**Done** means every claimed route has a passing correctness record and applicable performance
evidence from the unified build, including the four-slot release test. If a regression appears,
withdraw the affected capability, preserve the previous working path and reopen its case.
