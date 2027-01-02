# Engine settings

<!-- Generated from terminal/data/settings-register.json by tools/settings_register.py --docs. Do not edit by hand; change the register. -->

The engine reads its settings from environment variables whose names start with `STRATA_`. The Terminal and the app choose what
your hardware needs, so most people never set one. This page lists the ones meant for people: switches that are off until you
turn them on, and switches that take a newer default back to the earlier behaviour. The other settings are for measuring and
debugging and are kept in `terminal/data/settings-register.json`.

A number or a word is set like any environment variable, for example `STRATA_KVA=1`. In the Terminal, `strata launch --set NAME=value`
puts it in the model's run configuration.

## Switches you can turn on (1053)

Off unless you set them. The last column says where each one is described.

| Setting | Value | Applies to | Described in |
|---|---|---|---|
| `STRATA_A770_GDN16` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_A770_GR16` | number | Intel Arc | - |
| `STRATA_A770_MIRROR_CHECK` | on / off | Intel Arc | - |
| `STRATA_A770_MIRROR_KEEP` | on / off | Intel Arc | - |
| `STRATA_A770_Q4K` | on / off | Intel Arc | - |
| `STRATA_AD102_B6_EXTRA` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_GDN_COMMIT` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_GRAPH_GUARD` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_IQ_DOWN512` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_IQ_FIXED` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_IQ_GU512` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_RESIDENT_SLAB` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_SHARED_HEAD` | on / off | NVIDIA and AMD | - |
| `STRATA_AD102_TRUNK` | on / off | NVIDIA and AMD | - |
| `STRATA_ADAPT_FETCH_DMA` | number | NVIDIA and AMD | - |
| `STRATA_ADAPT_FETCH_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ADAPT_OVERLAP` | text | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [DETERMINISM.md](DETERMINISM.md) |
| `STRATA_ADAPT_REQUEST_SCOPED` | on / off | Intel Arc | - |
| `STRATA_AMD_COMMUNITY_TUNING` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_AMPERE_I8_WCACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_ARENA_COPY_REGISTER` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_ARENA_FALLBACK_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_MMAP` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-03-community-2x-mi50/README.md) |
| `STRATA_ARENA_PIN_GIB` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_RAM_WAIT_S` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_MULTI` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_ROWS_SM70` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_ATTN_PRE75` | on / off | NVIDIA and AMD, Intel Arc | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-04-rdna2-pre75-attention/README.md) |
| `STRATA_ATTN_PRE75_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_ATTN_RS` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_ATTN_SM60_HFMA2` | on / off | NVIDIA | - |
| `STRATA_ATTN_SM60_HYBRID` | on / off | NVIDIA | - |
| `STRATA_AUX_CPUS` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md) |
| `STRATA_AUX_STAGER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_B70_SPEC_CAP` | number | Intel Arc | - |
| `STRATA_B70_VHEAD` | on / off | Intel Arc | - |
| `STRATA_B70_VHEAD_Q6` | on / off | Intel Arc | - |
| `STRATA_B70_W4_MOEP` | on / off | Intel Arc | - |
| `STRATA_B70_W4_STREAM` | on / off | Intel Arc | - |
| `STRATA_BATCH_ASYNC_COMMIT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_DECODE_SHARE` | number | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_BATCH_DF2_FUSED_GRAPH` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_FIXED_GRAPH` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_ITL_MIN_CHUNK` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_ITL_TARGET_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_MTP` | on / off | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [INTEL.md](INTEL.md) |
| `STRATA_BATCH_MTP_ATTN_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_FUSED` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_WIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_PLE_OVERLAP` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_QSA_ATTN` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_BATCH_QSA_STREAM_OPT` | text | NVIDIA and AMD | - |
| `STRATA_BATCH_SIDE_MIXER` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_WIDE_DF2` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_YIELD_CHUNKS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_BW_DF2_CHAIN` | on / off | NVIDIA and AMD | - |
| `STRATA_BW_Q4` | on / off | NVIDIA and AMD | - |
| `STRATA_BW_Q4_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_CACHE_DIR` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_CACHE_MESSAGE_BOUNDARY` | number | NVIDIA and AMD, Intel Arc | [MESSAGE_BOUNDARY_CACHE.md](MESSAGE_BOUNDARY_CACHE.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CHUNKED_FILL` | on / off | Intel Arc | - |
| `STRATA_CKPT_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_CKPT_REREAD` | on / off | NVIDIA and AMD, Intel Arc | [KVA.md](KVA.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_THREADS` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_CKPT_VRAM_SLOTS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_COALESCE_COLD_DF2` | text | NVIDIA and AMD | - |
| `STRATA_COLD_OVERLAP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_COLD_TRACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_COPY_ENGINE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_COPY_HIP_PRIO` | number | NVIDIA and AMD | - |
| `STRATA_CPU_GOVERNOR` | on / off | NVIDIA and AMD, Intel Arc, CPU | - |
| `STRATA_CUDA_PEER_P2P` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_PEER_PINNED` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_STACK_BYTES` | on / off | NVIDIA | - |
| `STRATA_DBG_GDN` | on / off | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md) |
| `STRATA_DENSE_F32` | number | NVIDIA | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-12-p40-sm61-kernels/README.md) |
| `STRATA_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_FUSE` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_K512` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_L2ACT` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_Q8_ONLY` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_MMQ` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [prefill-ab.md](bench-results/2026-10-05-community-gfx1151/prefill-ab.md) |
| `STRATA_DENSE_PFGEMM` | on / off | AMD | - |
| `STRATA_DENSE_XMX` | on / off | Intel Arc | - |
| `STRATA_DEQUANT_SIDE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_DETERMINISTIC` | on / off | NVIDIA and AMD | [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_DF2_ATTN_SPLIT` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_BATCH_AUTO` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_FORK_2ND` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_GEMM_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_HEAD_TC_V2` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_KV_FUSE` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_MAX_ACTIVE_SLOTS` | text | NVIDIA and AMD | - |
| `STRATA_DF2_NPREFIX4` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_OVERLAP_CTX` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_SHORTLIST` | on / off | NVIDIA and AMD, Mac | - |
| `STRATA_DF2_SHORTLIST_BASE` | number | NVIDIA and AMD | - |
| `STRATA_DF2_SM120_GEMM` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_WIDE_COMMIT_GRAPH` | on / off | NVIDIA and AMD | - |
| `STRATA_DFLY_CONF_THRESH` | number | Mac | - |
| `STRATA_DFLY_NO_ADAPTIVE` | number | Mac | - |
| `STRATA_DFLY_PLATT_TRIM` | number | Mac | - |
| `STRATA_DISJOINT_ADAPT` | number | NVIDIA and AMD, Intel Arc | [DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md), [README.md](bench-results/2026-10-09-community-rtx-5080-4060ti-0.1.41/README.md) |
| `STRATA_DMA_BATCH` | number | NVIDIA and AMD, Intel Arc | [BATCHED_DMA.md](BATCHED_DMA.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DOORBELL_PLAIN` | on / off | Intel Arc | - |
| `STRATA_DOWN_WS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DRAFT_COPY_JSON_V2` | on / off | NVIDIA and AMD | - |
| `STRATA_DS4_A_MB` | number | NVIDIA and AMD | - |
| `STRATA_DS4_CPU_LANE` | on / off | NVIDIA and AMD | - |
| `STRATA_DS4_DISK_SKIP_AUTO` | number | NVIDIA and AMD | - |
| `STRATA_DS4_DISK_SKIP_BUDGET` | number | NVIDIA and AMD | - |
| `STRATA_DS4_DISK_SKIP_FROM` | number | NVIDIA and AMD | - |
| `STRATA_DS4_DISK_SKIP_SETTLE` | number | NVIDIA and AMD | - |
| `STRATA_DS4_DISK_SKIP_W` | number | NVIDIA and AMD | - |
| `STRATA_DS4_DISK_SKIP_WINDOW` | number | NVIDIA and AMD | - |
| `STRATA_DS4_DSPARK_CUM` | number | NVIDIA and AMD | - |
| `STRATA_DS4_HIPK` | number | AMD | - |
| `STRATA_DS4_LANE_FREE` | number | NVIDIA and AMD | - |
| `STRATA_DS4_MARKS_INSIDE` | number | NVIDIA and AMD | - |
| `STRATA_DS4_METAL_CTX` | on / off | Mac | - |
| `STRATA_DS4_NO_LIGHT` | on / off | NVIDIA and AMD | - |
| `STRATA_DS4_NO_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_DS4_PIN_BY_NEED` | on / off | NVIDIA and AMD | - |
| `STRATA_DS4_PIN_GB` | number | NVIDIA and AMD | - |
| `STRATA_DS4_PREFIX_GB` | number | NVIDIA and AMD | - |
| `STRATA_DS4_PREFIX_KEEP` | number | NVIDIA and AMD | - |
| `STRATA_DS4_PREFIX_MIN` | number | NVIDIA and AMD | - |
| `STRATA_DS4_PREFIX_STOP` | on / off | NVIDIA and AMD | - |
| `STRATA_DS4_PROMPT_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_DS4_RAM_SKIP_W` | number | NVIDIA and AMD | - |
| `STRATA_DS4_RAM_TIER` | number | NVIDIA and AMD | - |
| `STRATA_DS4_READ_PIECE` | number | NVIDIA and AMD | - |
| `STRATA_DS4_READ_PIECES` | number | NVIDIA and AMD | - |
| `STRATA_DS4_READ_ROUNDS` | number | NVIDIA and AMD | - |
| `STRATA_DS4_RESTORE_POINTS` | number | NVIDIA and AMD | - |
| `STRATA_DS4_RESTORE_TAIL_AUTO` | number | NVIDIA and AMD | - |
| `STRATA_DS4_REUSE` | number | NVIDIA and AMD | - |
| `STRATA_DS4_SLOT_CAP` | number | NVIDIA and AMD | - |
| `STRATA_DS4_SLOT_DAYS` | number | NVIDIA and AMD | - |
| `STRATA_DS4_SLOT_DIR` | text | NVIDIA and AMD | - |
| `STRATA_DS4_SLOT_GB` | number | NVIDIA and AMD | - |
| `STRATA_DS4_SLOT_KEEP` | number | NVIDIA and AMD | - |
| `STRATA_DS4_SLOT_MIN` | number | NVIDIA and AMD | - |
| `STRATA_DS4_STREAM` | text | NVIDIA and AMD | - |
| `STRATA_DS4_SYCL_SPILLS_ALL` | on / off | Intel Arc | - |
| `STRATA_DS4_THP` | number | NVIDIA and AMD | - |
| `STRATA_DS4_X16` | on / off | AMD | - |
| `STRATA_DUMP_FIRST_LOGITS` | on / off | NVIDIA and AMD, Intel Arc | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_DUMP_MOE_INPUT` | text | NVIDIA and AMD | [NVFP4.md](NVFP4.md) |
| `STRATA_EMBED_VRAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_EP_MIRROR` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_EP_PREFILL_PUSH` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_EP_PREFILL_REDUCE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_EVICT_VRAM_PAGE_CACHE` | on / off | NVIDIA and AMD | - |
| `STRATA_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_EXCHANGE_ROTATE` | on / off | NVIDIA and AMD, Intel Arc, CPU | [DETAILS.md](DETAILS.md), [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md), [README.md](bench-results/2026-10-06-community-2x-rx-7900-gre/README.md) |
| `STRATA_EXPDEC_MINB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_MINBLK` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_RB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPERT_CACHE_BANKED` | number | NVIDIA and AMD | - |
| `STRATA_EXPERT_I8_KQUANTS` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_EXPERT_NIBBLE` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_EXPERT_NIBBLE_FMTS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_RECHECK` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_SKIP` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_PROFILE` | on / off | NVIDIA and AMD | - |
| `STRATA_EXPERT_V2K` | on / off | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [QWEN36.md](QWEN36.md) |
| `STRATA_EXP_MODE` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [OLDER_GPUS.md](OLDER_GPUS.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_F16_RANGE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md), [README.md](bench-results/2026-10-09-community-2x-rx-6900xt-0.1.41/README.md) |
| `STRATA_FETCH_THREADS` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_FILE_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_FILE_CACHE_OLD_RULE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_FILE_RELEASE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-windows-mapped-release/README.md) |
| `STRATA_FILL_AHEAD` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_FLAGB_MEMOP` | on / off | NVIDIA | - |
| `STRATA_FS_SLOTS` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [DETERMINISM.md](DETERMINISM.md) |
| `STRATA_GB10_GR_DOWN_W1` | number | NVIDIA and AMD | - |
| `STRATA_GDN_CHUNK` | number | NVIDIA and AMD | [GDN_CONTRACT.md](GDN_CONTRACT.md), [NVIDIA_V100.md](NVIDIA_V100.md), [RESULTS.md](bench-results/2026-10-02-gdn-chunk/RESULTS.md) |
| `STRATA_GDN_DEFERRED` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_DOUBLE_CONV_PREP` | number | NVIDIA and AMD | - |
| `STRATA_GDN_FUSE_QK` | text | NVIDIA and AMD | - |
| `STRATA_GDN_GSB512_PIPE` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_NORM_WARP` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_PIPELINE` | number | NVIDIA and AMD, Intel Arc | [GDN_CONTRACT.md](GDN_CONTRACT.md) |
| `STRATA_GDN_PIPE_T8` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GDN_REC_HEADS` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GDN_TC75` | number | NVIDIA and AMD | - |
| `STRATA_GDN_TC_ANY_SMS` | number | NVIDIA and AMD | - |
| `STRATA_GDN_TC_TILES4` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_W64_PIPE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX1030_EXP8` | text | AMD | - |
| `STRATA_GFX103_FAST_DEFAULTS` | on / off | NVIDIA and AMD | - |
| `STRATA_GFX11_CHUNK` | on / off | AMD | - |
| `STRATA_GFX12_CHUNK` | text | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_RING` | on / off | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-08-gfx906-qsa-query-swizzle/README.md) |
| `STRATA_GFX906_ATTN_REDUCE12` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX906_HC_DEC` | on / off | AMD | - |
| `STRATA_GFX906_HC_F16` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX906_HC_F32` | on / off | AMD | - |
| `STRATA_GFX906_HC_INJECT` | on / off | AMD | - |
| `STRATA_GFX906_QSA_PA` | on / off | NVIDIA and AMD | - |
| `STRATA_GFX906_QSA_PA_MIN_NQ` | number | NVIDIA and AMD | - |
| `STRATA_GLIMMER_CPU_FFN_PREFILL` | number | NVIDIA and AMD | - |
| `STRATA_GLIMMER_GB10_W2_MASK` | text | NVIDIA and AMD | - |
| `STRATA_GLIMMER_HOP16` | number | NVIDIA and AMD | - |
| `STRATA_GLIMMER_KV_HEADMAJOR` | number | NVIDIA and AMD | - |
| `STRATA_GLIMMER_NO_W2_KV5` | on / off | Intel Arc | - |
| `STRATA_GLIMMER_NO_W2_NORM` | on / off | Intel Arc | - |
| `STRATA_GLIMMER_NO_W2_PREFILL` | on / off | Intel Arc | - |
| `STRATA_GLIMMER_PA_RDNA2` | on / off | AMD | - |
| `STRATA_GLIMMER_SLOT_CACHE_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_GLIMMER_TP` | on / off | NVIDIA and AMD | - |
| `STRATA_GLIMMER_TP_ALLREDUCE` | number | NVIDIA | - |
| `STRATA_GLIMMER_TP_PROTO` | on / off | NVIDIA | - |
| `STRATA_GLIMMER_TP_TRANSPORT` | on / off | NVIDIA | - |
| `STRATA_GLIMMER_W3_MASK` | number | Intel Arc | - |
| `STRATA_GLM_EXL3_DECODE` | on / off | NVIDIA | - |
| `STRATA_GREEN_PREFILL_MIN_TOKENS` | number | NVIDIA | [BATCHING.md](BATCHING.md) |
| `STRATA_GREEN_PREFILL_SMS` | number | NVIDIA | [BATCHING.md](BATCHING.md) |
| `STRATA_GRID_PAD` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GR_DOWN_NOSPILL` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_DOWN_TG` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_GR_FUSED` | on / off | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [README.md](bench-results/2026-12-05-community-rx-9070-xt-linux-hip/README.md) |
| `STRATA_GR_LOADS` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_Q8_DOWN_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_COLS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_RDNA` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_RDNA_Q8_MODE` | number | NVIDIA and AMD | [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_GR_SPLIT` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GR_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_HALO_Q4` | on / off | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_HALO_Q4_EXACT` | on / off | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_HALO_Q4_INJECT_EXACT` | on / off | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_HALO_Q4_PA_FAST` | on / off | AMD | - |
| `STRATA_HALO_Q4_SCORES_MIN` | number | AMD | - |
| `STRATA_HALO_Q4_SELECT_WMMA` | text | AMD | - |
| `STRATA_HALO_SF4_TRUNK` | text | AMD | - |
| `STRATA_HANDOFF_PIPE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_HC_BF16TC_FUSE_RED` | text | NVIDIA and AMD | - |
| `STRATA_HC_BF16TC_NG4` | number | NVIDIA and AMD | - |
| `STRATA_HC_BF16TC_PDL` | text | NVIDIA and AMD | - |
| `STRATA_HC_BF16TC_SM120` | number | NVIDIA and AMD | - |
| `STRATA_HC_PERSIST` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-12-hc-persist-gfx1030/README.md) |
| `STRATA_HC_Q8_BF16TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_Q8_FAST` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_Q8_Q4` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_Q8_REQUANT` | on / off | NVIDIA and AMD | - |
| `STRATA_HC_Q8_TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_Q8_UP_FAST` | number | NVIDIA and AMD | - |
| `STRATA_HC_REQ8` | on / off | NVIDIA and AMD, Mac | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-16-rdna23-rx-6900-xt/README.md) |
| `STRATA_HC_SOA128` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_SOA128_SM75` | on / off | NVIDIA and AMD | - |
| `STRATA_HEAD_HOST` | on / off | NVIDIA and AMD | - |
| `STRATA_HEAD_WIDE` | number | NVIDIA and AMD | - |
| `STRATA_HEAD_WIDE2` | on / off | NVIDIA and AMD | - |
| `STRATA_HGEMM_CHECK` | number | NVIDIA | - |
| `STRATA_HGEMM_SM60` | number | NVIDIA | - |
| `STRATA_HIPBLASLT_MOE_MIN_B` | number | AMD | - |
| `STRATA_HIPBLASLT_TUNING` | on / off | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_HIPBLASLT_VERBOSE` | text | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [METHOD-AND-DISCLOSURES.md](bench-results/2026-10-03-community-r9700-windows/METHOD-AND-DISCLOSURES.md), [README.md](bench-results/2026-10-03-community-r9700-windows/README.md) |
| `STRATA_HIP_ADAPT_KERNEL_COPY` | on / off | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-07-rdna2-qsa-select-simt/README.md) |
| `STRATA_HIP_DYNAMIC_QUEUES` | on / off | NVIDIA and AMD | [README.md](bench-results/2026-12-16-rdna23-rx-6900-xt/README.md) |
| `STRATA_HIP_EXP8_EXPDEC_DOWN` | on / off | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_HIP_EXP_STRIDED8` | on / off | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_HIP_KV_FP8_SMALL` | on / off | AMD | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_HIP_MMVQ_IL` | number | NVIDIA and AMD | - |
| `STRATA_HIP_RDNA2_MOE` | on / off | AMD | - |
| `STRATA_HIP_ROUTER_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_TTM_CAP` | on / off | AMD | - |
| `STRATA_HIP_WMMA_MIN_Q` | number | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HOST_CORE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_HOST_UNCACHED` | on / off | Intel Arc | - |
| `STRATA_HY4_ENGRAM_FAULT_ONCE` | number | Mac | - |
| `STRATA_HY4_FLASH_3STREAM_DMA` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ADA_FP8_DENSE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ADA_FP8_F16ACC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ATTN_FUSE_DECODE` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_BF16_LM_STATE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_BF16_R4` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_C10_TIER0_ZD` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_COPY_WINDOW_MAX` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_CPU_CHECK_FINITE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_CPU_DOWN_MULT` | number | CPU | - |
| `STRATA_HY4_FLASH_CPU_GU_MULT` | number | CPU | - |
| `STRATA_HY4_FLASH_CPU_MERGED_PHASE` | number | CPU | - |
| `STRATA_HY4_FLASH_CPU_PCIE_GUARD` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_CPU_PREFER_UNPINNED` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DENSE_BF16` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DENSE_Q8` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DENSE_Q8_PACKED` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DENSE_W8A8` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DFLY_DRAFT_GRAPH` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DFLY_FUSE_LC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DFLY_SHORTLIST` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DFLY_SHORTLIST_MARGIN` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DFLY_SLIM` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_DIRECT_SWAP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_EAGER_INIT` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ELASTIC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ENGRAM_CACHE_ROWS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ENGRAM_IO_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_ENTROPY_QUOTA` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_EXACT_REPLY` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FORCE_WARM` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FUSED_CPU_GU` | number | CPU | - |
| `STRATA_HY4_FLASH_FUSED_GU_SWIGLU` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FUSED_LAUNCH` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FUSED_MOE_DM16` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FUSED_MOE_LEGACY_V2` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FUSED_MOE_V2` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_FUSED_NORM_QUANT` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_GPU_GREEDY_VERIFY` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_GRAPHS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_HC_TRANSITION_V2` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_HOST_PIN_EMBD` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_IDX_BF16_TC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_IDX_FAST` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_IDX_HMMA_LEGACY` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_IDX_TC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_KV_SSD_SPILL` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_L2_PERSIST_MIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_L2_PERSIST_WINDOW` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_LAYER_F16_CACHE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_LM8K_PIPE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_MOE_BACKEND` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_MTP_Q8` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_OUTPUT_Q8_TIGHT` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_OWN_PDL` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PB_Q8_TC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PDL` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_ASYNC_SYNC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_ATTN_TP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_COMPUTE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_DENSE_TP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_GRAPHS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_LM_TP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_MAX_LAYERS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_MAX_PROMOTE_PER_TOK` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_OVERLAP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_PROMOTE_HITS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_RESERVE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_SHEXP_TP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_STREAM_MOE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_TIER` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_TOKEN_GRAPH` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_VRAM_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PEER_WORKER_VRAM_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PGEMM_BUCKET` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PHASES` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PIN_ANON_SHADOW` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PIN_THP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PIN_THREADS` | number | CPU | - |
| `STRATA_HY4_FLASH_PIN_TIMEOUT_MS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PREFETCH_COLD` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PREFILL_BORROW_MIN_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PREFILL_LM_ASYNC` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PREFILL_PREWARM` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PREFILL_SUPER_MOE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PRE_READY_EXPERT_WARM` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_RAM_FLOOR_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_REMOTE_PEER` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_REMOTE_PEER_MAX_RTT_MS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_S4_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SELECTIVE_DENSE_PP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SESSION_DEBOUNCE_MS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SESSION_DIR` | on / off | NVIDIA and AMD, Intel Arc, Mac | - |
| `STRATA_HY4_FLASH_SESSION_MIN_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SKIP_IDLE_MISS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SKIP_WARMUP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SLAB_TIERPOOL_V2` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SM120` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_ALLREDUCE` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_DENSE` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_KV_Q8` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SM120_MIN_ELEMS` | number | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_MOE` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_MOE_GU` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_OVERLAP` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_PDL` | number | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_PREFILL` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_Q8` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_Q8_F32` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_ROUTER` | on / off | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_V3_XL` | number | NVIDIA | - |
| `STRATA_HY4_FLASH_SM120_WS_MOE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SM86_MOE_V2` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SMEM_IQ` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SORT_SAMPLE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_DIRECT` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_GBPS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_GROW_FLOOR_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_MIRROR` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_RAM_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_SHRINK_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_STORE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_UNMAP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SSD_URING` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SUFFIX_DRAFT` | number | NVIDIA and AMD, Mac | - |
| `STRATA_HY4_FLASH_SUFFIX_SAM` | number | Intel Arc | - |
| `STRATA_HY4_FLASH_SUPER_MOE_CPU_TAIL` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SUPER_MOE_MIXED` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_SWA_RING` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_T1_PLANNER` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_T1_VERIFY` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_UNABSORBED_SWA` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_UNIFIED_STARTUP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_VERIFY_DEDUP_V2` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_VERIFY_PER_QUERY` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_VHEAD_BITPLANE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_VISION_CPU_MAX_PIXELS` | number | CPU | - |
| `STRATA_HY4_FLASH_WHOLE_ROW_MLA` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_WIDE_VERIFY_W32` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_WINDOW_DEVICE_PLAN` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_WINDOW_PARALLEL_PIPELINE` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_WIN_PIN_MAX_GIB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_PEER_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_HY4_RAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_TAIL_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_VRAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_I8_DBG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_DEFER` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_I8_GRF` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_MT` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_PASCAL_GRID` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_I8_WG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_INK_5060TI_MACRO_BF16` | text | NVIDIA and AMD | - |
| `STRATA_INK_5090_DRAFTPOL_EXACT` | number | NVIDIA | - |
| `STRATA_INK_ATTN_PROBE` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_DUMP` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_DUMP_VISIT` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_EVERY` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_MAXREC` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_MINCTX` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_NEEDLE` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_B70_KERNELS` | text | Intel Arc | - |
| `STRATA_INK_B70_TURBO` | text | NVIDIA and AMD, Intel Arc | - |
| `STRATA_INK_DF2_RING_PLAN` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_DFLASH2_FORCE` | on / off | NVIDIA and AMD | [MODELS.md](MODELS.md) |
| `STRATA_INK_DYNAMIC_PINNED_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_INK_ELASTIC_1M` | text | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_ELASTIC_COMPACT_MAX_CTX` | number | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_DRAFT_HOST_PCT` | number | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_HEAT` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_HOST_GIB` | number | AMD | - |
| `STRATA_INK_FAST_KERNELS` | on / off | AMD Radeon AI PRO R9700 (HIP) | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_GFX11_CHUNK` | number | AMD | - |
| `STRATA_INK_GGUF_DP4A` | on / off | Intel Arc | - |
| `STRATA_INK_INTELARC` | text | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_INK_INTELARC_BF16_SCONV` | on / off | Intel Arc | - |
| `STRATA_INK_INTELARC_BMG_FAST` | text | Intel Arc | - |
| `STRATA_INK_INTELARC_EXACT` | text | Intel Arc | - |
| `STRATA_INK_INTELARC_FP8_KV` | text | Intel Arc | - |
| `STRATA_INK_KV_FIRST` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_KV_FLOOR_MIB` | number | AMD | - |
| `STRATA_INK_KV_K8V4` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_KV_PREALLOC` | on / off | NVIDIA and AMD | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_KV_RAM_MB` | number | NVIDIA and AMD | - |
| `STRATA_INK_KV_SSD_DIR` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_M1_DNPF` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_M5MAX` | on / off | Mac | - |
| `STRATA_INK_M5MAX_EXACT` | on / off | Mac | - |
| `STRATA_INK_MAX_PREFILL_CHUNK` | number | AMD | - |
| `STRATA_INK_NUMA` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_PREFILL_CAP` | number | NVIDIA and AMD | - |
| `STRATA_INK_R9700` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_ASYNC_CKPT` | text | AMD | - |
| `STRATA_INK_R9700_BSPEC_K` | text | AMD | - |
| `STRATA_INK_R9700_CAND` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_CHUNK` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_CODA_SF4` | text | AMD | - |
| `STRATA_INK_R9700_DF2_FAST` | text | AMD | - |
| `STRATA_INK_R9700_EXACT` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_EXACT_CHUNK` | on / off | AMD | - |
| `STRATA_INK_R9700_FIXED_SWA` | text | AMD | - |
| `STRATA_INK_R9700_FP8_BLASLT` | number | AMD | - |
| `STRATA_INK_R9700_FP8_DECODE` | text | AMD | - |
| `STRATA_INK_R9700_FP8_MOE` | text | AMD | - |
| `STRATA_INK_R9700_FP8_TAIL` | number | AMD | - |
| `STRATA_INK_R9700_FP8_TAPS` | on / off | AMD | - |
| `STRATA_INK_R9700_FP8_TRUNK` | text | AMD | - |
| `STRATA_INK_R9700_FUSED_ATTN` | text | AMD | - |
| `STRATA_INK_R9700_GQA4` | text | AMD | - |
| `STRATA_INK_R9700_GRAPH_WARM` | on / off | AMD | - |
| `STRATA_INK_R9700_INT4_SCREEN` | number | AMD | - |
| `STRATA_INK_R9700_KCOAL_MOE` | text | AMD | - |
| `STRATA_INK_R9700_NT_MALL` | text | AMD | - |
| `STRATA_INK_R9700_PREWARM` | text | AMD | - |
| `STRATA_INK_R9700_Q4_SCREEN` | text | AMD | - |
| `STRATA_INK_R9700_Q8_TRUNK` | text | AMD | - |
| `STRATA_INK_R9700_SPEC` | text | AMD | - |
| `STRATA_INK_R9700_TGRAPH_WARM` | on / off | AMD | - |
| `STRATA_INK_R9700_TREE_FP8_MOE` | text | AMD | - |
| `STRATA_INK_RAM_CAP_MB` | number | NVIDIA and AMD | - |
| `STRATA_INK_SLOT_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_BEAM` | number | NVIDIA | - |
| `STRATA_INK_SM120_BSPEC_KD` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_C64_DRAFT_K` | number | NVIDIA | - |
| `STRATA_INK_SM120_C64_TAIL_MODE` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHAIN2` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHAIN2_THR` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_EXACT` | text | NVIDIA | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_M1_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_MACRO_BF16` | text | NVIDIA and AMD | - |
| `STRATA_INK_SM120_MAX_NODES` | number | NVIDIA | - |
| `STRATA_INK_SM120_MOE_FORCE` | on / off | NVIDIA | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_MX8_TO_SF4` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_PCIE_SHARE` | text | NVIDIA | - |
| `STRATA_INK_SM120_PF_MX8` | number | NVIDIA | - |
| `STRATA_INK_SM120_PLD` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_PLD_MAX_M` | number | NVIDIA | - |
| `STRATA_INK_SM120_SF4_TRUNK` | number | NVIDIA | - |
| `STRATA_INK_SM120_SPEC_COST` | text | NVIDIA | - |
| `STRATA_INK_SM120_SPEC_PLAIN` | text | NVIDIA | - |
| `STRATA_INK_STRIXHALO` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_ASYNC_CKPT` | text | AMD | - |
| `STRATA_INK_STRIXHALO_C64` | text | AMD | - |
| `STRATA_INK_STRIXHALO_C64_K` | number | AMD | - |
| `STRATA_INK_STRIXHALO_C64_SPEC` | text | AMD | - |
| `STRATA_INK_STRIXHALO_CHUNK` | number | AMD | - |
| `STRATA_INK_STRIXHALO_EXACT` | text | AMD | - |
| `STRATA_INK_STRIXHALO_FLUSH` | number | AMD | - |
| `STRATA_INK_STRIXHALO_FP8_KV_C64` | text | AMD | - |
| `STRATA_INK_STRIXHALO_NT` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_PASS0_PRUNE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PASS0_SURVIVE` | number | AMD | - |
| `STRATA_INK_STRIXHALO_PF_I8` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PF_IU4` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PLD` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SAMPLED_TREE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SCREEN_U4` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SF4_TAPS` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_SLAB` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SWA_FUSED` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_TREE16` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TRI_ENGINE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TRUNK_Q8` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TURBO` | text | AMD | - |
| `STRATA_INK_STRIXHALO_ZEN5` | text | AMD | - |
| `STRATA_INK_TAIL_SKIP` | on / off | NVIDIA and AMD, Intel Arc | [INKLING_TURBO.md](INKLING_TURBO.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_INK_TC_ATTN_DEPTH` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_KV8` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_NBUF` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_SPLITS` | number | NVIDIA and AMD | - |
| `STRATA_INK_TOPUP_MAXB` | number | AMD | - |
| `STRATA_INK_TOPUP_MOE` | number | AMD | - |
| `STRATA_INK_VERIFY_SHARED_KV` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_VERIFY_SHARED_ROWS` | number | NVIDIA and AMD | - |
| `STRATA_INTEL_GEN` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IO_PF_AHEAD` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_IO_PF_GATE_LO` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE_USEFUL` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_STAGE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_IO_PF_THREADS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PREFETCH` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_IO_PREFETCH_DEPTH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_GATHER` | on / off | NVIDIA and AMD | - |
| `STRATA_IQ3S_MT1` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_WIDE` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ3_SH9` | number | NVIDIA and AMD | - |
| `STRATA_IQ512_DOWN` | number | CPU | - |
| `STRATA_IQ512_DOWN_MIN` | number | CPU | - |
| `STRATA_IQ512_FUSED_MAX` | number | CPU | - |
| `STRATA_IQ_DECODE_FAST` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ_DECODE_FAST_FMTS` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ_NVFP4_FAST_UNPACK` | text | NVIDIA and AMD | - |
| `STRATA_IQ_NVFP4_FUSED_GUD` | text | NVIDIA and AMD | - |
| `STRATA_IQ_STAGE_GRID` | on / off | NVIDIA and AMD, Intel Arc | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_IQ_STAGE_TABLES` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_IQ_SUB64` | on / off | NVIDIA and AMD | - |
| `STRATA_KEEP_RESIDENT_ARENA` | text | NVIDIA and AMD | - |
| `STRATA_KQ256_ZEN3` | on / off | CPU | - |
| `STRATA_KQP_AMD_BATCH` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_DEC` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_HEAD` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_PF` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_PF_MODE` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_SAMPLER` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_WIN_CAP` | number | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_WMMA_DENSE` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_WMMA_MOE` | text | NVIDIA and AMD | - |
| `STRATA_KQP_AMD_WMMA_MOE_MIN` | number | NVIDIA and AMD | - |
| `STRATA_KQP_B70_BATCH_SFX` | number | Intel Arc | - |
| `STRATA_KQP_B70_BURST_ADMIT` | on / off | Intel Arc | - |
| `STRATA_KQP_B70_COREAD` | number | Intel Arc | - |
| `STRATA_KQP_B70_EXACT` | on / off | Intel Arc | - |
| `STRATA_KQP_B70_XMX_DENSE` | number | Intel Arc | - |
| `STRATA_KQP_B70_XMX_MOE` | number | Intel Arc | - |
| `STRATA_KQP_B70_XMX_MOE_MIN_G` | number | Intel Arc | - |
| `STRATA_KQP_BUCKET_GRAPH` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_COALESCE_BGEN` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_COALESCE_MAX_TOKS` | number | NVIDIA and AMD | - |
| `STRATA_KQP_CUDA_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_KQP_CUDA_FAST` | text | NVIDIA and AMD | - |
| `STRATA_KQP_METAL_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_METAL_HPREP` | on / off | Mac | - |
| `STRATA_KQP_MTP_RING` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_DF2_LEASE` | text | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_FAST` | text | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_GDN_R2` | text | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_KV` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_MOE` | text | NVIDIA and AMD | - |
| `STRATA_KQP_PARALLEL_MOE_TC_MIN` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_R9700` | text | NVIDIA and AMD | - |
| `STRATA_KQP_R9700_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_SPEC_BATCH` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_SPILL` | text | NVIDIA and AMD | - |
| `STRATA_KQP_SPILL_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_SPILL_PROFILE` | on / off | NVIDIA and AMD | - |
| `STRATA_KQP_STRIX` | text | NVIDIA and AMD | - |
| `STRATA_KQP_STRIX_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_KVA` | on / off | NVIDIA and AMD | [KVA.md](KVA.md), [release-notes-0.2.7.md](release-notes-0.2.7.md), [README.md](bench-results/2026-12-24-community-titan-rtx-nemochonk-nano-95b-a7b-ultra/README.md) |
| `STRATA_KVA_ANY_MODEL` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE_FP32` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_GDN_NORM` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MIN_PROMPT` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MODE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ONLY` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ORACLE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SKIP` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SUFFIX` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KV_GROW` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_GROW_HOLD` | number | NVIDIA and AMD | - |
| `STRATA_KV_HOST_LAZY` | on / off | NVIDIA and AMD | - |
| `STRATA_KV_HOST_REGISTER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_HOST_SHRINK` | on / off | NVIDIA and AMD | - |
| `STRATA_KV_PREFETCH` | number | NVIDIA and AMD, Intel Arc | [KV_PREFETCH.md](KV_PREFETCH.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-06-community-rtx4090-opt-ins/README.md) |
| `STRATA_KV_ROT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_KV_SPILL_DIR` | on / off | NVIDIA and AMD | - |
| `STRATA_KV_STREAM_FAST` | number | NVIDIA and AMD | - |
| `STRATA_L32_KDA_SEQ` | number | Intel Arc | - |
| `STRATA_L32_MTP_ONLINE` | on / off | NVIDIA and AMD | - |
| `STRATA_L32_SEGMENTED` | on / off | NVIDIA and AMD | - |
| `STRATA_L32_SKIP_TAU` | number | NVIDIA and AMD | - |
| `STRATA_L3_PF` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_L3_PF_TOP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_LAUNCH_CPUS` | on / off | NVIDIA and AMD | - |
| `STRATA_LAUNCH_PERSIST` | on / off | NVIDIA and AMD | - |
| `STRATA_LAUNCH_SPIN_US` | number | NVIDIA and AMD | - |
| `STRATA_LAUNCH_YIELD` | on / off | NVIDIA and AMD | - |
| `STRATA_LEND_MIRROR` | text | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_LINUX_GFX12_RESERVE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_LM_HIP` | on / off | AMD | - |
| `STRATA_LM_KV_SKIP` | on / off | NVIDIA and AMD | - |
| `STRATA_LOGITS_DUMP` | on / off | NVIDIA and AMD, Intel Arc | [DETERMINISTIC.md](DETERMINISTIC.md), [KVA.md](KVA.md) |
| `STRATA_LOGPOS_TOPK` | number | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_MEGAKERNEL` | number | NVIDIA and AMD | - |
| `STRATA_MEMORY_LIMIT_MIB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_METAL_ARCHIVE_DIR` | on / off | Mac | - |
| `STRATA_METAL_ARENA_ELASTIC` | on / off | Mac | - |
| `STRATA_METAL_ARENA_GB` | number | Mac | [MAC.md](MAC.md), [README_MAC-Metal.md](hy4-flash/README_MAC-Metal.md) |
| `STRATA_METAL_CONTIG` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_DENSE_Q8` | number | Mac | - |
| `STRATA_METAL_DF2_CHAIN_SURV` | number | Mac | - |
| `STRATA_METAL_ENGRAM_PREFETCH` | number | Mac | - |
| `STRATA_METAL_EXP_CACHE_GB` | number | Mac | - |
| `STRATA_METAL_FORCE_TRACKED` | number | Mac | - |
| `STRATA_METAL_GDN_REUSE` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_GYRO_TILES` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_FREE_GB` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_HOST_WEIGHTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KPROF` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KV_ELASTIC` | on / off | Mac | - |
| `STRATA_METAL_LEAVE_SHARE` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MOE16_STREAM` | number | Mac | - |
| `STRATA_METAL_MTP_CHAIN` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MTP_SKIP` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_NEIGHBOURS` | number | Mac | - |
| `STRATA_METAL_NO_PREFAULT` | number | Mac | - |
| `STRATA_METAL_PG_QMM` | on / off | Mac | - |
| `STRATA_METAL_PG_V6` | on / off | Mac | - |
| `STRATA_METAL_PRESSURE_RELEASE_GB` | number | Mac | - |
| `STRATA_METAL_PROMPT` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_CHUNK` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_EXPERTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_RESIDENCY_SET` | number | Mac | - |
| `STRATA_METAL_SEG_FILL` | text | Mac | - |
| `STRATA_METAL_STREAM` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_STRICT_FP` | number | Mac | - |
| `STRATA_METAL_TOPK_SPLIT_MIN` | number | Mac | - |
| `STRATA_METAL_TRACE` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_VRAM_RESERVE_MIB` | number | Mac | - |
| `STRATA_METAL_WIRE_ARENA` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_MIRROR_DROP_CACHE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MIRROR_MIB` | number | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [README.md](bench-results/2026-10-04-community-2x-arc-pro-b60/README.md) |
| `STRATA_MMQ_GROUP_SORT` | text | NVIDIA and AMD | - |
| `STRATA_MMVQ_IL_75_PF` | number | NVIDIA and AMD | - |
| `STRATA_MMVQ_IL_89` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MMVQ_IL_PF` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_ROWS` | on / off | NVIDIA and AMD | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_KREG` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MMVQ_WAVE_R` | number | AMD | - |
| `STRATA_MMVQ_WIDE_32` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MOE_SH9` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MTP_2TIER_VOCAB` | on / off | NVIDIA and AMD | - |
| `STRATA_MTP_COND_GRAPH` | on / off | NVIDIA | - |
| `STRATA_MTP_CONF_TAU` | text | NVIDIA and AMD, Intel Arc | - |
| `STRATA_MTP_DUAL_STREAM` | on / off | NVIDIA | - |
| `STRATA_MTP_FAST_PROB_SAMPLE` | on / off | NVIDIA | - |
| `STRATA_MTP_KEEP` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_MTP_Q8_SM60` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_ROOM_MIN` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MTP_STOCH_TAU` | on / off | NVIDIA and AMD | - |
| `STRATA_NATIVE_DENSE_ARENA` | text | NVIDIA and AMD | - |
| `STRATA_NC_CUDA_GRAPH` | number | NVIDIA and AMD | - |
| `STRATA_NIB_GU_PROTO` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_NOBORROW_KEEP_MIB` | number | NVIDIA | - |
| `STRATA_NO_ARENA_THP` | on / off | NVIDIA and AMD, Intel Arc | [QWEN4_35B.md](QWEN4_35B.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-10-12-community-gfx1103/README.md) |
| `STRATA_NO_AVXVNNI` | number | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_STRP_PROFILE` | on / off | NVIDIA and AMD, Mac | - |
| `STRATA_NO_TQ_KERNELS` | number | CPU | [GYRO.md](GYRO.md) |
| `STRATA_NUMA_ARENA` | on / off | NVIDIA and AMD, CPU | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_NV8211` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_NVFP4_DEC_SM120` | text | NVIDIA and AMD | - |
| `STRATA_NVFP4_DEC_WIDE_TC` | text | NVIDIA and AMD | - |
| `STRATA_NVFP4_SH9` | text | NVIDIA and AMD | - |
| `STRATA_NV_MIXED_DEFAULTS` | on / off | NVIDIA | - |
| `STRATA_OWNED_PRICE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md) |
| `STRATA_PARK_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_COPY_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_PARK_HOST_MEMCPY` | on / off | NVIDIA and AMD | - |
| `STRATA_PARK_TRACE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_VRAM_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARTIAL_PIN` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PARTIAL_PIN_GIB` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PATTN_GATED` | number | NVIDIA and AMD | - |
| `STRATA_PATTN_SM60` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PA_I8_GATED` | on / off | NVIDIA and AMD | - |
| `STRATA_PA_I8_UNION` | number | NVIDIA and AMD | - |
| `STRATA_PA_V2T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_AUTO_CANON` | on / off | NVIDIA and AMD | - |
| `STRATA_PCIE_FAST_LINK` | text | NVIDIA and AMD | - |
| `STRATA_PCIE_FRAC_DEFAULT` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_PCIE_K_RULE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_MIN1` | number | NVIDIA and AMD | [README.md](bench-results/2026-10-11-community-rtx3090-5600x-arena-pin-by-need/README.md) |
| `STRATA_PCIE_SIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_PEER_AUTONOMOUS` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_AUTONOMOUS_FORCE` | on / off | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_AUTONOMOUS_LOSSY` | on / off | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_DIRECT_SIGNAL` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_HEAD_SPLIT` | text | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PEER_NO_P2P` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PENALTY_PROMPT` | on / off | NVIDIA and AMD, Intel Arc, Mac | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_ASYNC_PLE` | on / off | NVIDIA | - |
| `STRATA_PF_AUX_OVERLAP` | on / off | NVIDIA | - |
| `STRATA_PF_BATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_BATCH_COPY` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PF_COMBINE16` | on / off | AMD | - |
| `STRATA_PF_DENSE_FP4` | number | NVIDIA and AMD | - |
| `STRATA_PF_DMA_PAGEABLE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PF_F16_KQ23` | on / off | AMD | - |
| `STRATA_PF_FP4_ROW_SCALE` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FP4_V5` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FP4_V5B` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FUSED_F16` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2S` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQD` | on / off | AMD | - |
| `STRATA_PF_FUSED_NATIVE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_NT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_Q2N` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PF_FUSED_SM75` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_SM75_DN` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FUSED_WS` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSE_INJECT` | on / off | NVIDIA | - |
| `STRATA_PF_GDN_DOUBLE_NP` | number | NVIDIA and AMD | - |
| `STRATA_PF_GDN_L2_ORDER` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_GEMM_MIN_N` | number | NVIDIA and AMD | - |
| `STRATA_PF_GROUP_SCRATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_HC_REGION` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_HC_WRITE_V8` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_I8` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PF_MXFP8` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_HCDOWN` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_IQD` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MIN_T` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MOE` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MOE_V2` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_N512` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_XCACHE` | number | NVIDIA and AMD | - |
| `STRATA_PF_OWN_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_PF_OWN_KEEP_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_P1A_FL3` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_P1A_L2` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_PEER_CPU` | number | NVIDIA and AMD | - |
| `STRATA_PF_PRUNE_L39` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_R16` | on / off | NVIDIA | - |
| `STRATA_PF_SG_DOT` | on / off | NVIDIA | - |
| `STRATA_PF_SKIP_DEAD_R16_UNPACK` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_SLOT_EVENTS` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_SWITCH_MIN_T` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-4x-rx-7900-xt/README.md) |
| `STRATA_PF_UPMIX_FP4_FUSE` | on / off | NVIDIA | - |
| `STRATA_PF_W8A8_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_PF_WMMA` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-10-07-v100-prompt-experts/README.md) |
| `STRATA_PF_WMMA2` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PIN_BY_NEED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DOCKER.md](DOCKER.md), [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md) |
| `STRATA_PIN_GUARD` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIN_RESERVE_GIB` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIN_XFER` | on / off | NVIDIA and AMD | - |
| `STRATA_PIPED_CONCURRENT` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_PIPED_CONCURRENT_PRIO` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MAX_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MIN_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_LAUNCH_FIRST` | on / off | NVIDIA and AMD | - |
| `STRATA_PIPED_MTP` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PIPED_READ_PIECE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPELINE_AUTO` | text | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPELINE_DEBUG` | on / off | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPE_ADAPT_EVERY` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PIPE_BYIELD_NODRAIN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PLE_BONUS_EARLY` | number | NVIDIA and AMD | - |
| `STRATA_PLE_COMPACT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_PLE_COPY_STREAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_POOL_CCD_LOCAL` | on / off | CPU | - |
| `STRATA_POOL_CORES` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_POOL_SPIN_US` | number | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_POOL_STATIC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PP890_LOG` | text | NVIDIA and AMD | - |
| `STRATA_PREFILL_ALWAYS_BORROW` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_AUTO_MAX` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_BORROW` | on / off | NVIDIA and AMD | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_PREFILL_CPU_SHARE_BATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_MAX` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_NT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_PREFILL_EQUAL` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_PREFILL_FIRST` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PREFILL_HELP` | number | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [GYRO.md](GYRO.md), [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HELP_FRAC` | number | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HOST_PLAN` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_PREFILL_ISSUER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LAYER_MAJOR` | text | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PREFILL_MMQ` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [INTEL.md](INTEL.md), [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PREFILL_PIPE` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_RAM_RESERVE_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_ROUTED_STREAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ROUTED_STREAM_DEPTH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_STAGED_SPARSE_EV` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_STAGE_GRP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_STREAM_ALL` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PREFILL_YIELD_TOKENS` | text | NVIDIA and AMD | - |
| `STRATA_PREFILL_YIELD_TOKENS_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_PREFIX_AUTO_CKPT` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFIX_COW` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_PRIMARY_DEVICE` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PROMPT_ATTN_IMMA` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PROMPT_ATTN_P2` | number | NVIDIA and AMD | - |
| `STRATA_PROMPT_ATTN_UNION` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PROMPT_DIRECT` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md) |
| `STRATA_PW_WITH_BATCH` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md) |
| `STRATA_Q2_BITPLANE` | on / off | CPU | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-09-community-rtx-5060-ti-e5-2680-v4/README.md) |
| `STRATA_Q36_CKPT_EVERY` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_CKPT_N` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_FIXED_SLOTS` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_MTP_SAMPLED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_FIXED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAPS` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_QUIET` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_READ_WINDOWS` | number | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_VERIFY` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q4S_EXACT` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_Q4S_PCIE_TIER_KEEP_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q4S_PCIE_TIER_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q4S_R97_SDOT4` | on / off | AMD | - |
| `STRATA_Q4_ARCH` | on / off | NVIDIA and AMD, Mac | - |
| `STRATA_Q4_ARCH_EXACT` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_Q6_PLANAR` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_Q8_GATHER_WIDE` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-12-29-community-rx-6800xt-qwen4-35b-a3b-balanced/README.md) |
| `STRATA_Q8_INPLACE_MIN_OUT` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_PACKED_FORCE` | on / off | NVIDIA and AMD | - |
| `STRATA_Q8_SM60` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_Q8_SOA_SM120` | text | NVIDIA | - |
| `STRATA_Q8_TC_OP_M16N8K32` | text | NVIDIA | - |
| `STRATA_Q8_TC_V2_RING3` | on / off | NVIDIA | - |
| `STRATA_Q8_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_QSA_ATTN_BATCH64` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_CLUSTER` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_GATE_Q8_FUSE` | number | NVIDIA | - |
| `STRATA_QSA_K8V4_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_LSA_SCAN` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_LSA_SCAN_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_QSA_PA_V3` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_Q4_I8V3` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_SCORES_TRANSPOSED` | text | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_QSA_SELECT_H16` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_SPLIT_ATTN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_SPLIT_MAX_SP` | number | NVIDIA and AMD | - |
| `STRATA_QSA_TOPK_SCAN` | text | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_QSA_WARD_LSA` | text | NVIDIA and AMD | - |
| `STRATA_QSA_WARD_LSA_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_QUEUE_PROFILING` | on / off | Intel Arc | - |
| `STRATA_R9700_Q4_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_RAM_ADAPT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_RAM_KEEP_GIB` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RDNA23` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [EXPERTDEC.md](EXPERTDEC.md), [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_RDNA23_EXACT` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [QWEN4_35B.md](QWEN4_35B.md), [README.md](bench-results/2026-12-16-rdna23-rx-6900-xt/README.md) |
| `STRATA_RDNA23_FORCE_7900_SHARE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_MTP_SUB` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_PLE_QD` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_SPEC` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_RDNA2_PA_I8` | on / off | AMD | - |
| `STRATA_RDNA2_SGEMM` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md) |
| `STRATA_RDNA_Q6K` | on / off | NVIDIA and AMD | - |
| `STRATA_RDNA_Q80_WMMA` | on / off | NVIDIA and AMD | - |
| `STRATA_REPEATABLE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETERMINISM.md](DETERMINISM.md) |
| `STRATA_RESIDENT_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_RESIDENT_PLAN_FAST` | on / off | NVIDIA and AMD | - |
| `STRATA_ROCBLAS_TUNING` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md), [README.md](bench-results/2026-10-06-community-2x-rx-6900xt-0.1.40.1/README.md) |
| `STRATA_ROCBLAS_VERBOSE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md) |
| `STRATA_ROOT_CKPT_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_ROPE_TABLE_SKIP` | on / off | NVIDIA and AMD | - |
| `STRATA_ROUTER_FUSED` | number | NVIDIA and AMD | - |
| `STRATA_ROUTER_WIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_ROUTE_PER_TOKEN` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROUTE_PRIOR` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_ROUTE_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_RESIDENT_MTP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_TAIL_RENORM` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_DEVHITS` | text | NVIDIA | - |
| `STRATA_RTX30_Q4_GDN_BV8` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_GDN_RECOV_MS` | number | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_HYST` | number | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_LM` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_LM_BELOW` | on / off | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_LM_T` | on / off | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_SPEC_EV` | on / off | NVIDIA and AMD | - |
| `STRATA_SCORES_HALVE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SCORES_THREAD_BR` | number | NVIDIA and AMD | - |
| `STRATA_SCORES_THREAD_TRACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-11-gfx1100-qsa-scores/README.md) |
| `STRATA_SELECT_F16` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_F16_DYN_STRIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_SELECT_F16_FAST` | on / off | NVIDIA and AMD | - |
| `STRATA_SELECT_F16_FP32_NORM` | on / off | NVIDIA and AMD | - |
| `STRATA_SELECT_F16_SINGLEPASS` | text | NVIDIA and AMD | - |
| `STRATA_SELECT_LONG` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_LONG_AT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_SIMT` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_TC_V2` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TIE_FAST` | on / off | NVIDIA and AMD | - |
| `STRATA_SELECT_TP_MIN_BLOCKS` | on / off | NVIDIA and AMD | - |
| `STRATA_SELECT_TWO_PASS_CHECK` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TWO_PASS_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SFX_RAW_GUARD` | on / off | NVIDIA and AMD | - |
| `STRATA_SFX_RAW_MAX_T` | number | NVIDIA and AMD | - |
| `STRATA_SFX_TAIL_MIN_MATCH` | number | NVIDIA and AMD | - |
| `STRATA_SHARED_KV_CELLS` | number | NVIDIA and AMD, Intel Arc | - |
| `STRATA_SHARED_KV_POOL` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_SIDE_REQ_INPLACE` | on / off | NVIDIA and AMD | - |
| `STRATA_SLOT_CKPT_CARRY_MIB` | number | NVIDIA and AMD | - |
| `STRATA_SLOT_CKPT_CHAIN_MIB` | number | NVIDIA and AMD | - |
| `STRATA_SLOT_GDN_ELASTIC` | text | NVIDIA | - |
| `STRATA_SLOT_KV_ELASTIC` | text | NVIDIA and AMD | - |
| `STRATA_SLOT_SLIM` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_SM120_5070` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM120_QWEN4_OPS` | on / off | NVIDIA | - |
| `STRATA_SM120_UNMEASURED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM70_TABLE` | number | NVIDIA and AMD | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM86_DOWN_WS` | number | NVIDIA and AMD | - |
| `STRATA_SM89_PERF` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SOLO_DF2_DEFER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_B2_EV_GAIN` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_B2_ROPE_FIX` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_B3_EV_GAIN` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_BLOCK3` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_COUPLED` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_CTRL_V2` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_DC_CHAIN_B2` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_DINKELBACH` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_FIXED` | on / off | NVIDIA and AMD | [DETERMINISM.md](DETERMINISM.md), [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_SPEC_FIXED_TABLE` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_GUMBEL` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_SPEC_MID_SPLICE` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_MIN_TEMP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_PROB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_SPEC_PROB_GATE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_SNAP_WIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_SPEC_WATCH` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_SPIN_MAX` | number | Intel Arc | - |
| `STRATA_SPLIT_BY_HELD` | on / off | NVIDIA and AMD | - |
| `STRATA_SPLIT_COMMIT_ASYNC` | on / off | NVIDIA and AMD | - |
| `STRATA_SPLIT_DFLASH2` | number | NVIDIA and AMD | - |
| `STRATA_SPLIT_HEADROOM` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_HEADROOM_TOL` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_LINK_MIN` | text | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_MTP_BATCH` | text | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_SPLIT_OVERLAP` | number | NVIDIA and AMD | [LOOPED_ADAPTER.md](LOOPED_ADAPTER.md), [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_SPLIT_UNIFORM` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_WAIT_MS` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SSD_GBPS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGER_SLEEP` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md) |
| `STRATA_STAGER_SSD` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGE_PIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STATE_HASH` | on / off | NVIDIA and AMD, Intel Arc | [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_SUFFIX_CONS` | number | NVIDIA and AMD | - |
| `STRATA_SUFFIX_DIGIT0` | number | NVIDIA and AMD | - |
| `STRATA_SUFFIX_SHADOW` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SUFFIX_V2` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SUFFIX_V3` | on / off | NVIDIA and AMD | - |
| `STRATA_SYCL_A770_FAST` | on / off | Intel Arc | - |
| `STRATA_SYCL_BMG_EXPERT_WINDOW` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_EXPERT_VMM` | on / off | Intel Arc | - |
| `STRATA_SYCL_GEMM_STAGE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_IQ2_XXS_I8` | on / off | Intel Arc | [INTEL.md](INTEL.md), [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_SYCL_KQ_I8` | on / off | Intel Arc | - |
| `STRATA_SYCL_MIRROR_KEEP` | on / off | Intel Arc | - |
| `STRATA_SYCL_NO_GRAPH` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_NO_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_Q4S_PARTIAL` | on / off | Intel Arc | - |
| `STRATA_SYCL_QWEN4_BMG_PARTIAL` | on / off | Intel Arc | - |
| `STRATA_SYCL_QWEN4_GDN_C16` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_TLA_ATTN` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_TEST_BELL_SLEEP_US` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_TINY_CACHE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_512` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_MULTI` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_TOPK_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md) |
| `STRATA_TOPK_SPLIT_AT` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_WIDE_V2` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TP` | on / off | NVIDIA and AMD | - |
| `STRATA_TP_STAGED` | number | NVIDIA and AMD | - |
| `STRATA_TQ_ISA` | on / off | CPU | [GYRO.md](GYRO.md) |
| `STRATA_UMA_COHERENT` | number | NVIDIA and AMD | - |
| `STRATA_UMA_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_UNBUFFERED_LOAD` | on / off | NVIDIA and AMD, Intel Arc | [QUANTS.md](QUANTS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-10-01-community-rtx-5090-5950x/README.md) |
| `STRATA_UNIEP_COMM_COMP` | on / off | NVIDIA and AMD | - |
| `STRATA_UNIEP_MULTICAST` | on / off | NVIDIA and AMD | - |
| `STRATA_UNIEP_MULTICAST_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_UNIFIED_STARTUP` | on / off | NVIDIA and AMD | - |
| `STRATA_USM_HOST_CAP_MIB` | number | Intel Arc | - |
| `STRATA_USM_HOST_CHUNK_MIB` | number | Intel Arc | - |
| `STRATA_VERIFY_ALL_SLOTS` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_VERIFY_EARLY_PLE_FLAG` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_VERIFY_NO_HOST` | on / off | Intel Arc | [A770_SPEED_SPEC.md](A770_SPEED_SPEC.md), [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_VERIFY_TIMEOUT_S` | number | NVIDIA and AMD | - |
| `STRATA_VERIFY_W8A8` | number | NVIDIA and AMD | - |
| `STRATA_VHEAD_BITPLANE` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_VISION_ONDEMAND` | number | Mac | - |
| `STRATA_VISION_SIMD` | on / off | NVIDIA and AMD | - |
| `STRATA_VOLTA_FOREVER` | text | NVIDIA and AMD | - |
| `STRATA_VRAM_FREE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_WATCHDOG_S` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_WDDM_BUDGET` | number | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_WIN_LONG_CHUNK` | number | NVIDIA | - |
| `STRATA_XMXG_SMALL_BELOW` | number | Intel Arc | - |
| `STRATA_XTX_Q4` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ZERO_COPY_COMBINE` | number | NVIDIA and AMD | - |

## Switches that go back to earlier behaviour (326)

These behaviours are on by default. Setting the switch returns the earlier behaviour; the notes in the register say which
version made it the default.

| Setting | Value | Applies to | Named in the engine since | Described in |
|---|---|---|---|---|
| `STRATA_A770_Q6_U16` | number | Intel Arc | - | - |
| `STRATA_ADAPT_PROMPT_WARM` | on / off | NVIDIA and AMD | - | - |
| `STRATA_ADAPT_SIGNAL` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_ADAPT_ZERO_STALL` | on / off | NVIDIA and AMD, Intel Arc | - | - |
| `STRATA_ATTN_PRE75_F16` | on / off | NVIDIA and AMD | - | - |
| `STRATA_ATTN_V3` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_B70_W4_HEAD` | on / off | Intel Arc | - | - |
| `STRATA_BATCH_DF2_FUSED` | on / off | NVIDIA and AMD | - | - |
| `STRATA_BATCH_GROUPS_AUTO` | number | Intel Arc | v0.2.16 | - |
| `STRATA_BATCH_GROUPS_NV_SERIAL` | text | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_BATCH_MTP_SERIAL` | on / off | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_BMG_GGUF_DEV_I8` | on / off | Intel Arc | - | - |
| `STRATA_BMG_GGUF_FUSED_GU` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_BMG_GGUF_KQ_PANELS` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_BMG_MMVF_SG16` | on / off | Intel Arc | - | - |
| `STRATA_BW_DEEP_SPEC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_CHATS` | number | NVIDIA and AMD | - | - |
| `STRATA_CONVERT_THREADS` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_COPY_FAST` | on / off | NVIDIA and AMD | - | - |
| `STRATA_CPU_ZEN5` | number | CPU | - | - |
| `STRATA_CUDA_ROUTER_OLD` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_DEFAULTS` | text | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DENSE_GEMM_ESIMD` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_DENSE_GEMM_PK` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_DENSE_WIDE` | number | NVIDIA | - | - |
| `STRATA_DENSE_WIDE_FORM` | number | NVIDIA | - | - |
| `STRATA_DEQUANT_WIDE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DF2_ATTN_F16` | on / off | NVIDIA and AMD | - | - |
| `STRATA_DF2_ATTN_TC` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DF2_BF16_RING` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_DF2_CTX_BATCH` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DF2_HEAD_Q4` | on / off | NVIDIA and AMD | - | - |
| `STRATA_DF2_KV_BF16` | on / off | Intel Arc | - | - |
| `STRATA_DF2_TREE16_CAL` | on / off | NVIDIA and AMD | - | - |
| `STRATA_DOT_X4` | text | CPU | v0.2.21 | - |
| `STRATA_DRAFT_FUSE` | number | NVIDIA and AMD | - | - |
| `STRATA_EP_PREFILL` | number | Intel Arc | v0.2.30 | [INTEL.md](INTEL.md) |
| `STRATA_ES_FAST` | on / off | Intel Arc | - | - |
| `STRATA_EXPERT_FAST` | number | NVIDIA and AMD | - | - |
| `STRATA_EXPERT_I8` | text | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_EXPERT_WIDE` | number | NVIDIA and AMD | - | - |
| `STRATA_FILE_TIER_IDLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_GATE_LOW` | number | NVIDIA and AMD | - | - |
| `STRATA_GFX1151_CHUNK` | text | AMD | v0.2.16 | [release-notes-0.2.3.md](release-notes-0.2.3.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX1151_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX11_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX11_EXP8` | text | AMD | v0.2.19 | - |
| `STRATA_GFX11_WMMA_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX12_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_GLIMMER_SM120_MASK` | on / off | NVIDIA and AMD | - | - |
| `STRATA_GLIMMER_TP_SYNC_HOST` | number | NVIDIA and AMD | - | - |
| `STRATA_GR_DOWN_RPW` | number | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_GR_V3` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [INTEL.md](INTEL.md), [README.md](bench-results/2026-10-03-community-rx7900xtx-rocm102-nightly/README.md) |
| `STRATA_GU_NT512` | on / off | NVIDIA and AMD | v0.2.28 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HC_FAST` | number | NVIDIA and AMD | - | - |
| `STRATA_HC_Q8_ALL_STAGES` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_HC_TRIGGER` | on / off | NVIDIA and AMD | - | - |
| `STRATA_HIPBLASLT` | number | AMD | v0.2.19 | - |
| `STRATA_HIP_BOUNCE_RING` | on / off | AMD | - | - |
| `STRATA_HIP_CPU_SPLIT` | on / off | AMD | v0.2.21 | - |
| `STRATA_HIP_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_HIP_MAPPED_COHERENT` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_HIP_PREBIND_MTP` | on / off | AMD | - | - |
| `STRATA_HIP_QUEUE_PRIME` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_HIP_RAM_PIN` | on / off | AMD | - | - |
| `STRATA_HIP_RDNA2_GEMM` | on / off | AMD | v0.2.23 | - |
| `STRATA_HIP_VMM_FLUSH` | on / off | NVIDIA and AMD | - | - |
| `STRATA_HY4_FLASH_DFLY_LM2BIT` | number | NVIDIA and AMD | - | - |
| `STRATA_HY4_FLASH_IDX_CERT132` | number | NVIDIA and AMD | - | - |
| `STRATA_HY4_FLASH_PREFILL_LM_PINGPONG` | on / off | NVIDIA and AMD | - | - |
| `STRATA_HY4_FLASH_SM120_Q1_0` | on / off | NVIDIA | - | - |
| `STRATA_HY4_FLASH_SM86_XOR_MLA` | number | NVIDIA and AMD | - | - |
| `STRATA_I8_SM70` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_IGPU_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_IGPU_PROMPT_SET` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [RADEON_780M.md](RADEON_780M.md), [release-notes-0.2.1.md](release-notes-0.2.1.md) |
| `STRATA_IL_PAD` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_INK_5090_DRAFTPOL` | text | NVIDIA | v0.2.24 | - |
| `STRATA_INK_5090_PF_ATOMIC` | on / off | NVIDIA and AMD | v0.2.24 | - |
| `STRATA_INK_B70_OFF` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_CHUNK_AUTO` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_CTRL_ROUTER_FP8` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_DF2_NO_Q4_SCREEN` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_ELASTIC_COMPACT` | text | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_EXPERTS` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_ELASTIC_MACRO_HOST` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_MULTI` | on / off | AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_STAGE` | on / off | AMD | v0.2.25 | - |
| `STRATA_INK_EXACT_GRAPH` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_EXACT_ROWS` | on / off | AMD | v0.2.21 | - |
| `STRATA_INK_GFX11_FAST` | on / off | AMD | - | - |
| `STRATA_INK_GGUF_CHUNK256` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_COMPACT` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_SPEC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_TYPED` | on / off | Mac | - | - |
| `STRATA_INK_GQA_SHARED` | on / off | AMD | - | - |
| `STRATA_INK_INTELARC_NO_Q8_UNEMBED` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_IQ4NL_TC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_IQ_TC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_IQ_TC_MASK` | number | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_KEEP_MAPPED_PAGES` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_KV_VMM` | on / off | NVIDIA and AMD | v0.2.24 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_LANE_PROBE_OLD` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_MOE_V1` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_M_INVARIANT` | on / off | NVIDIA and AMD, Mac | - | - |
| `STRATA_INK_NO_B70_DEFAULTS` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_B70_KERNELS` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_CAND` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_NO_DF2_XMX_SCR` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_EXACT_XMX` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_EXACT_XMX_ATTN` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_GGUF_DP4A` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_GRAPH_WARMUP` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_PLD` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_Q8_XMX` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_QUEST` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_SG32_MOE` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_SPEC_TREE` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_TURBO_CODA_SF4` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_XMX_ATTN` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_XMX_SPLITK` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_OOM_RETRY` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PASCAL_DP4A` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_PF_MOE` | number | AMD | - | - |
| `STRATA_INK_PF_TILE` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PIN_GB` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PREFILL_MIN_SLOT` | number | NVIDIA and AMD | v0.2.24 | - |
| `STRATA_INK_PREFILL_REUSE_KV` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_PROMOTE_ASYNC` | text | AMD | v0.2.21 | - |
| `STRATA_INK_Q80_TC` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_Q80_TILED_TC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_Q8_0_DENSE` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_ROCBLAS` | on / off | AMD | - | - |
| `STRATA_INK_ROUTER_FP16` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_RTX5060TI` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5060TI_EXACT` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5090` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5090_EXACT` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SAMPLED_SPEC` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_SK_GEMV` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_SM120_PF` | number | NVIDIA | v0.2.21 | - |
| `STRATA_INK_SM120_PFQ` | on / off | NVIDIA | v0.2.23 | - |
| `STRATA_INK_SPLIT` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_TC_ATTN_DEFAULT` | on / off | NVIDIA and AMD | v0.2.26 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TIER` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_VISION_ARENA_BORROW` | on / off | AMD | - | - |
| `STRATA_INK_VOLTA_I8H` | on / off | NVIDIA and AMD | - | - |
| `STRATA_INK_VRAM_GUARD` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_IQ_MT_MIN` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KEEP_MAPPING` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_KQP_B70` | on / off | Intel Arc | v0.2.34 | - |
| `STRATA_KQP_CUDA` | text | NVIDIA and AMD | v0.2.34 | - |
| `STRATA_KQP_PARALLEL` | text | NVIDIA and AMD | v0.2.34 | - |
| `STRATA_KV_AUTO_RESIDENT` | text | NVIDIA and AMD, Intel Arc | v0.2.35 | - |
| `STRATA_KV_HOST_DMA` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_KV_SSD_SPILL` | on / off | NVIDIA and AMD | - | - |
| `STRATA_L2_LOADER` | number | NVIDIA and AMD | - | - |
| `STRATA_L2_LOADER_WIDE` | number | NVIDIA and AMD | - | - |
| `STRATA_L32_BIGSLOTS` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_BUFFERED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_GATE_ROWS` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_LAZY_KV` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MLA_EXPANDED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MLA_EXP_MODE` | number | Intel Arc | v0.2.25 | - |
| `STRATA_L32_MLA_FD_ORIG` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_L32_MTP_FLOOR` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_GROUPED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_PLAIN` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_POOL` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_PF_VERIFY` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_PRELOAD` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_SPAN_HINT` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_SPEC_SPAN` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_TIER_GROUPED_OFF` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_W2_PACK` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_LATE_Z` | number | NVIDIA and AMD | - | - |
| `STRATA_LOOKUP_MAX_T` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_LOOP_VHEAD_ORDER` | on / off | NVIDIA and AMD | - | [LOOPED_ADAPTER.md](LOOPED_ADAPTER.md) |
| `STRATA_MEM_CREDIT_INACTIVE` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_MEM_GUARD_SUBTRACT_PLE` | text | NVIDIA and AMD | - | - |
| `STRATA_METAL_ARENA_FROM_AVAIL` | number | Mac | v0.2.28 | - |
| `STRATA_METAL_DF2_CHAIN` | on / off | Mac | - | - |
| `STRATA_METAL_DF2_OVERLAP` | number | Mac | - | - |
| `STRATA_METAL_FQ8` | on / off | Mac | - | - |
| `STRATA_METAL_LDB` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MMA_DENSE` | on / off | Mac | - | - |
| `STRATA_METAL_MTP_OVERLAP` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MTP_Q8` | on / off | Mac | v0.2.16 | [MAC.md](MAC.md) |
| `STRATA_METAL_QSA_SCORE_T` | on / off | Mac | - | - |
| `STRATA_METAL_ROUTER_BF16` | number | Mac | - | - |
| `STRATA_METAL_SAME_CB_SAMP` | on / off | Mac | - | - |
| `STRATA_METAL_STREAM_EMBD` | number | Mac | - | - |
| `STRATA_METAL_SUFFIX` | on / off | Mac | - | - |
| `STRATA_METAL_TOPK_SPLIT` | on / off | Mac | - | - |
| `STRATA_METAL_VHEAD` | on / off | Mac | - | - |
| `STRATA_METAL_WRAP_PLE` | on / off | Mac | v0.2.16 | - |
| `STRATA_MLA_MMA` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_MMVQ_A2` | number | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_MMVQ_IL` | on / off | NVIDIA and AMD | v0.2.16 | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-07-v100-decode-kernels/README.md) |
| `STRATA_MMVQ_IL_SM80` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MOE_SH9_KQP_WIDE` | on / off | NVIDIA | - | - |
| `STRATA_MOE_W64_TC` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_MTP_BATCH_F16` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_MTP_BATCH_RING` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_NAN_GUARD` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_DOT_X4` | on / off | CPU | v0.2.20 | - |
| `STRATA_NO_IQ512` | on / off | CPU | v0.2.16 | - |
| `STRATA_NO_KQ512` | on / off | CPU | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_NUMA_CARD` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_NUMA_POOL` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NUMA_SPLIT` | text | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NVFP4_DOWN_SUB8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_NVFP4_GU_SUB16` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_NV_CHUNK` | on / off | NVIDIA | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-25-community-rtx-4060-ti-qwen4-ad-q4-k-m/README.md) |
| `STRATA_PF_FUSED_IQ2X` | text | AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_KQ` | text | NVIDIA and AMD | v0.2.16 | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [QUANTS.md](QUANTS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_FUSED_KQD` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_PF_FUSED_Q50` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_IQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_KQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_KQ_GROUP` | text | Intel Arc | v0.2.32 | [INTEL.md](INTEL.md) |
| `STRATA_PF_P1A_PLAIN` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_PF_PLAIN_FLOOR` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_S120_MID_ALL` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_PF_SHARE_OWN` | text | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_PF_SMALL_FUSED` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_STAGED_FO` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_W16_CACHE_MIB` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_W8A8_CACHE` | on / off | NVIDIA and AMD | - | - |
| `STRATA_PF_XMX` | text | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_PIPELINE_ADAPT_ASYNC` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PLE_AUTO_MMAP` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PLE_DEDUP` | on / off | NVIDIA and AMD | - | - |
| `STRATA_PLE_FAST` | on / off | NVIDIA and AMD | - | - |
| `STRATA_PP_TWIN` | number | NVIDIA and AMD | - | - |
| `STRATA_PREFILL_CPU_SHARE_AUTO` | text | NVIDIA and AMD | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LOAN_WALK` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PREFILL_STREAM_MIN` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md) |
| `STRATA_PREFILL_TAIL_LOAN` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_ESIMD` | number | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_PROMPT_ATTN_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_PROMPT_TOPK_SPLIT` | on / off | Mac | - | - |
| `STRATA_PROMPT_V7` | on / off | Mac | - | - |
| `STRATA_Q2_WARP` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_Q36_CHUNK` | number | NVIDIA and AMD | v0.2.16 | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_KEEP_STAGING` | on / off | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_Q4S_DEC_SG16` | on / off | Intel Arc | - | - |
| `STRATA_Q4S_I8_XMX` | on / off | Intel Arc | - | - |
| `STRATA_Q4S_PCIE_TIER` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_SWAP_FILE` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_TIER_LENT` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_TIER_PCIE` | on / off | NVIDIA and AMD | v0.2.32 | [DETERMINISM.md](DETERMINISM.md) |
| `STRATA_Q4S_WMMA` | on / off | AMD | v0.2.33 | - |
| `STRATA_Q4S_XMX` | on / off | Intel Arc | v0.2.30 | - |
| `STRATA_Q4_ELASTIC_KEEP` | on / off | AMD | v0.2.28 | - |
| `STRATA_Q4_MOE_1PASS` | number | Intel Arc | v0.2.28 | - |
| `STRATA_Q4_OPT` | on / off | NVIDIA and AMD | v0.2.26 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_Q4_TIER_RESET` | text | NVIDIA and AMD | - | - |
| `STRATA_Q8X` | number | NVIDIA and AMD | - | - |
| `STRATA_QFUSE_HC_LOCAL` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_ATTN_FUSE` | number | NVIDIA | - | - |
| `STRATA_QSA_DEC_FP16TC` | number | NVIDIA and AMD | - | - |
| `STRATA_QSA_EARLY_EXIT` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_QSA_FUSE_NR` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_INDEX_FUSE` | number | NVIDIA and AMD | - | - |
| `STRATA_QSA_SPLIT_FUSE_Q8` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_QWEN4_BMG_GREEDY_HEAD` | on / off | Intel Arc | - | - |
| `STRATA_R9700_Q4` | text | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_RDNA23_KEEP_PCIE` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_I8_CPU` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_MTP_SUB` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_PF_SHARE` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA_KQ_ALL` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_REMOTE_SPIN` | on / off | NVIDIA, AMD, Intel Arc | v0.2.16 | - |
| `STRATA_RESIDENT_PIN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RING_BYTES` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-community-rtx-4080s-iq3s/README.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_ROUTER_FUSE` | number | NVIDIA and AMD | - | - |
| `STRATA_S2_SWIGLU_Q8` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SAMPLER_STREAM_CHAIN` | on / off | NVIDIA and AMD | - | - |
| `STRATA_SCORES_THREAD` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SCORES_THREAD_F16` | on / off | NVIDIA and AMD | - | - |
| `STRATA_SELECT_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SM120_FILL` | on / off | NVIDIA | - | [AI_REFERENCE.md](AI_REFERENCE.md), [DETAILS.md](DETAILS.md), [MODELS.md](MODELS.md) |
| `STRATA_SM120_PERF` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-03-community-rtx-5090-qwen4-35b-a3b/README.md) |
| `STRATA_SM121_PERF` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_SM60_PERF` | text | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_SM60_TABLE` | number | NVIDIA and AMD | v0.2.16 | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SM70_PERF` | text | NVIDIA and AMD | v0.2.20 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM75_PERF` | text | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SM86_PERF` | text | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_SPARSE_PDL_EARLY` | number | NVIDIA and AMD | - | - |
| `STRATA_SPEC_FIT` | number | NVIDIA and AMD | - | - |
| `STRATA_SPILL_STREAM` | on / off | NVIDIA and AMD | - | - |
| `STRATA_SPLIT_CHUNK16K` | number | NVIDIA and AMD | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_FEWER_PCT` | number | NVIDIA and AMD | v0.2.21 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_LEND_RESERVE` | on / off | NVIDIA and AMD | v0.2.22 | [DETAILS.md](DETAILS.md) |
| `STRATA_SPLIT_OWN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-02-community-2x5060ti/README.md), [README.md](bench-results/2026-10-06-community-2x-rx-7900-gre/README.md) |
| `STRATA_START_FAST` | on / off | NVIDIA and AMD | - | - |
| `STRATA_SUFFIX_DRAFT` | number | AMD | - | [DETAILS.md](DETAILS.md) |
| `STRATA_SWITCH_POINT` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_SYCL_BF16_DET` | text | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_BMG_ROUTED_EXPERTS` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_DENSE_Q8` | on / off | Intel Arc | v0.2.30 | - |
| `STRATA_SYCL_GDN_PREFILL_REG_QK` | on / off | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_IQ4_LOOKUP` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_PAIR_REUSE` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_Q8_SPLIT` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_Q2_WORD_EXPAND` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QSA_CHUNK_DOWN` | on / off | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_QSA_VALUE8_K8_VEC` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QWEN4_PROMPT_XMX` | on / off | Intel Arc | - | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_VMM` | on / off | Intel Arc | v0.2.30 | - |
| `STRATA_SYSMAN_VRAM` | on / off | Intel Arc | - | - |
| `STRATA_TOPK_SAMPLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_TOPK_SPLIT` | text | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_STREAM` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_TQ_STAGE` | on / off | NVIDIA and AMD | v0.2.16 | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_UMA` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_UMA_LATE_MIB` | number | NVIDIA and AMD | - | [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_UMA_PIN_CAP` | on / off | AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_UMA_PREFILL_BORROW` | on / off | Intel Arc | v0.2.30 | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_UMA_RESERVE_GIB` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.2.md](release-notes-0.2.2.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_W2_B70` | on / off | Intel Arc | - | - |
| `STRATA_WDDM_SHARED_RESERVE_MIB` | on / off | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_WIN_L0_DIRECT_COPY` | text | Intel Arc | v0.2.30 | [INTEL.md](INTEL.md) |
| `STRATA_XN_F16` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |

The K-quant parallel switches (`STRATA_KQP_PARALLEL` and `STRATA_KQP_CUDA` on NVIDIA) are on by default from 0.2.34 for the K-quant GGUF tiers of Qwen4 on an engine package built with the wide windows (its BUILD.json says `verify_max_t` 128 or
more) and with the engine fix they wait for (its BUILD.json says `kqp_fix` 1 or more; a package without it gets no default). On NVIDIA they are for single chats and several chats at once (at most 32 requests together on a card under 32 GB, 64 from 32 GB) on an RTX 30, RTX 40 or RTX 50 class card (one setting per class in the Control), for the K-quant GGUF tiers only (turning them on yourself for a Compact / Balanced / Ultra tier can stop the engine when parallel chats start, fix planned), and a single chat also gets `--lookup-max-t 12`. Setting any of their
names yourself, `=0` included, keeps the default out and nothing is added. Switching them off on a wide package is an explicit opt-out: the answers then differ numerically
from 0.2.33 at 12-row windows. `STRATA_LOOKUP_MAX_T=0` leaves out the lookup windows.
`STRATA_KQP_R9700` stays a switch you turn on: off by default in 0.2.34 (the release checks on the R9700 did not pass).
`STRATA_KQP_B70` is on by default on a Windows Intel Arc Pro B70 for the K-quant GGUF tiers, only with an engine package that has the fix (`kqp_fix`).

## Ling-3.2-Air options (29)

These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,
except the thinking default (off) and the memory tier (chosen for your computer when you say `auto`).

| Option | What it does | Kind | Status |
|---|---|---|---|
| `--thinking on/off` | whether Ling-3.2-Air thinks before it answers (reasoning_content); off by default, a request can ask the other way. Goes to the run config key `thinking`, not to the engine | launcher-flag | opt-in |
| `--tier auto/A/B/C` | where the experts live: auto lets Strata choose from video memory, RAM and disk (the engine's planner, strata_control/ling32_fit.py); A all in video memory, B card + RAM, C card + RAM + SSD | launcher-flag | default |
| `--vram-budget-gib N` | use at most N GiB of the card for the engine (default: what is free less 600 MiB) | launcher-flag | opt-in |
| `--ram-budget-gib N` | let the engine hold at most N GiB of RAM (default: the available RAM less 6 GiB) | launcher-flag | opt-in |
| `--turbo-ssd` | faster, may change answers: in tier C the engine skips a cold expert read from the SSD once memory covers enough of the routing weight; off unless asked | launcher-flag | opt-in |
| `--cpu-coexec N` | N CPU threads work on the experts that are not on the card; answers stay identical; off unless asked | launcher-flag | opt-in |
| `--expert-skip LEVEL` | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on; the desktop app's Ling panel (Models page and the model's settings) has the same choice, Expert skip Off / Medium, and writes the same pair | launcher-flag | opt-in |
| `--expert-skip LEVEL (setup)` | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on | setup-flag | opt-in |
| `--tier / --vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec / --thinking` | the same options for setup.py (the first install writes them into the run config) | setup-flag | opt-in |
| `--tier vram/hybrid/nvme` | the engine's own words for tiers A / B / C (strata-ling32 --tier); passed only when the person chose one | engine-flag | default |
| `--vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec` | passed to strata-ling32 only when given | engine-flag | opt-in |
| `--map-experts` | maps the model file in place on a unified-memory PC that holds all of it (DGX Spark, Strix Halo): later starts take seconds | engine-flag | default |
| `--tc 16 --tc-moe 128 --graph --mla-kernel simt` | the NVIDIA (CUDA) fast path, passed explicitly so a start never depends on an engine default that may move; the engine drops --tc-moe and --graph itself in tiers B and C. AMD and Mac engines get their own sets (the next entries) | engine-flag | default |
| `STRATA_LING32_SOURCE` | a base URL that holds the Ling-3.2-Air files (a model held as parts: parts+<base>; the model is not published; nothing is built in) | env | opt-in |
| `STRATA_LING32_SHOW` | 1 lists Ling-3.2-Air in the model list without a source or a file (the tests use it); the release itself is the one word released in data/ling32-sources.json | env | research |
| `--vision on/off/gpu/cpu` | pictures: on by default (the Vision shard Ling-3.2-Air-Vision.strata, 869 MB, is in the download set); off leaves the shard out; gpu / cpu name the picture encoder's device (the engine's --vision-device). A card of 24 GB or more reads on the card (about 1.6 GiB of its memory, freed when idle), a smaller one on the processor (about 1 GiB of RAM) | launcher-flag | default |
| `--vision FILE` | the Vision shard the engine reads pictures with; setup writes it, serve takes it out when the engine does not say images=1 | engine-flag | default |
| `--vision-device auto/cpu/gpu` | where the picture encoder runs (auto: the card from 24 GiB of device memory, the processor below); written only when --vision gpu/cpu is given | engine-flag | opt-in |
| `--vision-max-pixels N` | big pictures are downscaled to about 1 megapixel (~1000 embeddings) on CPU-encoder backends: the CPU encoder's cost grows with the patches squared (a full-HD photo ~24 s, a 12 MP photo up to ~85 s on an M5 Max; 1 MP ~6 s). Setup writes it for the planned CPU encoder and serve adds it for SYCL and --vision-device cpu (or when the engine's --info --kv line says vision=cpu); a value the person gives wins. The Mac engine encodes on the GPU now (a full-HD photo 2 s instead of 22 s), so the Mac has no cap | engine-flag | default |
| `--probe-cap` | asked once by setup on a Windows integrated GPU (Strix Halo): the engine allocates 1 GiB pieces until the driver refuses and frees them (a few seconds); the answer, gpu_alloc_cap_gib, is the cap the plan follows (card budget = min(free, cap - 4 GiB), RAM tier = available RAM - 9.5 GiB) | engine-flag | default |
| `--mtp auto/on/off` | the MTP sidecar (Ling-3.2-Air-MTP.strata, in the default download set, MIT): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default): the ENGINE decides at start whether the sidecar pays here (`--mtp-auto`): loaded when the whole model is on the card or in one memory pool, never in tier C, and in tier B only over a host-to-device link of 32 GB/s or more (it measures the link); the status line says which it chose. EXCEPT on a discrete card of 12 GB or less, where the file takes room the expert pool needs: off by default there, not downloaded, not counted by the planner. `--mtp on` forces it, `--mtp off` always turns it off | launcher-flag | default |
| `ling32_mtp (run config key)` | the sidecar's path in the run config; serve makes `--mtp FILE` (forced) or `--mtp-auto FILE` (the engine decides) plus `--spec mtp --spec-adaptive` from it at the start. Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer | launcher-flag | default |
| `ling32_mtp_mode (run config key)` | the word next to the sidecar's path: `auto` (the engine decides at start) or `on` (forced); no path = off | launcher-flag | default |
| `ling32_plan_tier (run config key)` | the tier the launcher's plan gave: what `auto` does with an engine that cannot decide by itself (no mtp_auto=1 in its --info --kv line): the sidecar only in tier A or on one memory pool | launcher-flag | opt-in |
| `ling32_spec_block (run config key)` | a ceiling for the adaptive K (the engine's default, the one measured, is 4) | launcher-flag | opt-in |
| `--mtp FILE --spec mtp --spec-adaptive [--spec-block K]` | the engine's flags for the sidecar, written by serve at the start only when the file is there and the engine says mtp=1 in `--info FILE --kv`; INFO then says spec=mtp, STAT carries spec_accept, tok_per_verify and spec_k | engine-flag | default |
| `--mtp-auto FILE --spec mtp --spec-adaptive` | the engine decides about the sidecar after its memory plan: tier A or one memory pool loads it, tier C never, tier B only over a measured host-to-device link of 32 GB/s or more (`tier store: host-to-device link moved N GB/s`); written by serve only when the engine says mtp_auto=1 in `--info FILE --kv`; the serve INFO line then carries h2d_gbps and spec=off/mtp | engine-flag | default |
| `--graph (AMD fast path)` | the AMD (HIP, Windows and Linux) engine gets only --graph besides --ctx and --chunk: the NVIDIA-tuned --tc / --tc-moe / --mla-kernel are not repeated, the engine's own choice for AMD is the measured one | engine-flag | default |
| `--mtp FILE --spec mtp (Mac)` | the Metal engine takes the MTP sidecar like the CUDA and HIP ones since its command line was aligned (L32-METAL f9fbc1d186): --mtp FILE --spec mtp --spec-adaptive, only when its --info FILE --kv says mtp=1; a Mac keeps the whole model in memory: no tiers, no pictures | engine-flag | default |


## Qwen4-35B-A3B options (23)

These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,
except the build and the PLE table (chosen for your computer), pictures and the MTP sidecar (on by default; `--mtp off` and `--vision off` leave them out).
The engine flags named here are provisional until the engine's own list is final.

| Option | What it does | Kind | Status |
|---|---|---|---|
| `--effort off/low/high/xhigh` | how hard Qwen4-35B-A3B thinks before it answers (reasoning_content): high is the model's own default; low and xhigh think less and more, off answers at once. Goes to the run config key `effort` and, through qwen4_family.EFFORT_TEMPLATE_VALUE, to the config's reasoning_effort (the level of requests that name none; a request's own level wins). Not an engine flag | launcher-flag | default |
| `--thinking on/off` | for Qwen4-35B-A3B the older on / off word for --effort: on is high, off is off (strata_control/qwen4_family.py effort_of) | launcher-flag | default |
| `--loop on/off` | COMING SOON (not in this release: Loop stays off per model source and graphics-card make until the engine support lands, qwen4_family.LOOP_READY). Qwen4-35B-A3B Loop adapter (2 steps): Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking (the Loop file is strata_dual_coda_loop_v1 with bypass_effort_off: no effect while Effort is Off). Strata's own builds only. On downloads the Loop file (Qwen4-35B-A3B-Loop.safetensors, 147 MB) and counts it in the memory plan; off leaves it out of the download and the plan | launcher-flag | opt-in |
| `--ple q4/q8` | the PLE n-gram table of Qwen4-35B-A3B: Q4 (Qwen4-35B-A3B-PLE-Q4.gguf, 11.5 GB) or Q8_0 (21.8 GB, more exact). Nothing said: the fit rule of strata_control/qwen4_fit.py (Q8_0 only when the RAM also holds it) | launcher-flag | default |
| `--model Compact/Balanced/Ultra/UD-Q4_K_XL` | the build of Qwen4-35B-A3B: Compact for a 12 to 16 GB card, Balanced for 24 GB, Ultra for 32 GB or more (qwen4_fit.VRAM_BUILDS, one table; a Mac or Spark pool takes the biggest that fits); the fourth build UD-Q4_K_XL is Unsloth's GGUF (community-supported, the same engine, shard 2 holds the PLE table so --ple is not used), listed next to the three and never recommended by the rule | launcher-flag | default |
| `--model GSQ-RCO-IQ2_S/GSQ-RCO-IQ3_XXS/GSQ-RCO-IQ3_S` | ISTA-DASLab's GSQ-RCO GGUFs of Qwen4-35B-A3B (2.75, 3.25 and 3.50 bits per weight; community-supported, the same engine, never recommended by the rule): their own draft layer is the block blk.40 inside the file (no download, 576 MiB on the card), shard 2 is the Q8_0 PLE table; offered on NVIDIA and AMD cards with engine 0.1.76 or newer only, hidden on a Mac and on Intel Arc; the Control's --spec 3 is unchanged (PR #8499 measured 3 best of 2, 3, 4 on one R9700) | launcher-flag | opt-in |
| `--mtp auto/on/off` | the MTP sidecar of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata, 375 MB, in the default download set): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default) lets the engine decide at start, on forces it, off leaves it out | launcher-flag | default |
| `--vision on/off/gpu/cpu` | pictures for Qwen4-35B-A3B: on by default (the Vision shard Qwen4-35B-A3B-Vision.strata, 893 MB, is in the download set); off leaves the shard out. Only on an engine that says images=1 (serve starts without the reader and says so otherwise) | launcher-flag | default |
| `--vision FILE` | the Vision shard of Qwen4-35B-A3B the engine reads pictures with (flag name in qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md); serve takes it out when the engine does not say images=1 | engine-flag | default |
| `--native FILE --ple-gguf FILE (engine)` | how the engine is handed the Qwen4-35B-A3B model (.strata) and its PLE table (.gguf): one table, qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md | engine-flag | default |
| `--loop-adapter FILE --loop-passes 2 --loop-coda universal/compact (engine)` | Per model source and graphics-card make (qwen4_family.LOOP_READY: Strata builds on NVIDIA, AMD and Mac; the Unsloth UD-Q4_K_XL build on NVIDIA and Mac, coming on AMD). The Loop file, 2 passes and the coda (compact only for the Compact build, universal for Balanced, Ultra and UD-Q4_K_XL), never --loop-direct-t1 (the server's own option, made from the config key), made from the run config key `qwen4_loop` at the start (only when Loop is on; off passes nothing) | engine-flag | opt-in |
| `STRATA_QWEN4_SOURCE` | a base URL that holds the Qwen4-35B-A3B files (a source set by hand comes first; the shipped list is the public Hugging Face repo and its two ModelScope copies, www.modelscope.ai and www.modelscope.cn, in the order of the Download source setting; `released` is true in data/qwen4-sources.json since 0.2.26) | env | opt-in |
| `STRATA_QWEN4_SHOW` | 1 lists Qwen4-35B-A3B in the model list without a source or a file (the tests and the owner use it); the release itself is the one word released in data/qwen4-sources.json | env | research |
| `qwen4_mtp (run config key)` | the sidecar's path in the run config; serve makes the engine's MTP flags from it at the start (qwen4_family.mtp_engine_args). Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer | launcher-flag | default |
| `qwen4_mtp_mode (run config key)` | the word next to the sidecar's path: auto (also when absent) or on (forced); no path = off | launcher-flag | default |
| `qwen4_loop (run config key)` | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). The Loop file's path in the run config, present only when Loop is on; serve makes `--loop-adapter FILE --loop-passes 2 --loop-coda C` from it (the UD-Q4_K_XL build also starts without the draft layer while Loop is on; the server bypasses the Loop for Effort Off itself) at the start | launcher-flag | opt-in |
| `effort (run config key)` | the thinking effort of Qwen4-35B-A3B (off / low / high / xhigh) the launcher writes next to the plain `thinking` switch; serve turns it into the config's reasoning_effort | launcher-flag | default |
| `--effort off/low/high/xhigh (setup)` | setup's thinking effort of Qwen4-35B-A3B: written to the run config key `effort` (and the plain `thinking` switch beside it); the launcher's --effort is the same setting | setup-flag | default |
| `--loop on/off (setup)` | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). setup's Loop choice for Qwen4-35B-A3B: on fetches Qwen4-35B-A3B-Loop.safetensors (147 MB) and writes the run config key `qwen4_loop` and the engine's loop flags (--loop-adapter, --loop-passes, --loop-coda); off (the default) fetches and writes nothing | setup-flag | opt-in |
| `--ple q4/q8 (setup)` | setup's PLE table choice for Qwen4-35B-A3B (the same setting as the launcher's --ple) | setup-flag | default |
| `STRATA_QWEN4_ON_MAIN` | RETIRED in 0.2.34 (owner 2026-12-16: remove the lite engine). Every Qwen4-35B-A3B .strata tier (Compact / Balanced / Ultra) runs on the main `strata` engine on every backend, AMD too (every card class, one request or several); no package holds strata-q4-lite, so there is nothing for 0 to keep and nothing for 1 to choose. No code reads the variable: the Control dropped qwen4_on_main_forced and the app dropped its switch (qwen4.mjs / qwen4.ts QWEN4_ON_MAIN_SWITCH). A saved run config that still names strata-q4-lite is moved to the main engine once (first Load, `strata models move-to-main`, or `strata update`). Until 0.2.33: on AMD, 1 put a tier on the main engine and 0 kept strata-q4-lite; on NVIDIA, Intel Arc and Mac it changed nothing since 0.2.32. | env | retired |
| `STRATA_QWEN4_STRP_PROFILE` | Off switch of the calibrated expert profile (0.2.33): on a CUDA GGUF install setup / `strata update` / Load publishes terminal/data/qwen4_strp_ranks.bin as expert-profile-40x256.bin and migrates an unmodified uniform profile (sha 2d2b771d...) to it (golden top-1 / KL equal or slightly better, decode +4..+30% on a spilling 12 GB card; answers change at noise level). STRATA_QWEN4_STRP_PROFILE=0 (also off / false / no) in the environment those commands run in: no profile is published or migrated (the uniform profile is written when none exists), and an already-published profile is never touched in either direction. SYCL / HIP / Metal are not affected. Python-side only: no engine code reads it. | env | rollback |
| `STRATA_Q4_TAIL_EFFORT` | with effort_position=end on Qwen4 GGUF, moves low/high/xhigh reasoning effort to the end of long text prompts (>=8192 chars) to preserve prompt cache across effort changes (#10031) | env | opt-in |

