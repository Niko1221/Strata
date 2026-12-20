# Token selection and host transfers

Source review against e9bbb361f. Changes in this candidate are uncompiled. Counts describe payloads for the token choice alone. Router traffic, staging, verification, telemetry and communication between devices are separate.

| Path | Finding and scope |
| --- | --- |
| Muse CUDA | Serve uses a four-byte GPU pick for plain greedy output. A prompt logit dump still reads the full first row. The 202,048 FP32 scores otherwise occupy 808,192 bytes. The CLI avoids the unused final step when no dump is requested. |
| Q38 | The regular generator and MTP target rows can use GPU picks without penalties or Japanese masking. The draft uses the raw maximum. Preserve full dumps and forced tokens. |
| NemoChonk reference CUDA | Serve skips the vocabulary head before the last prompt token. Greedy output needs one ID. The separate NC and NCX runners have their own selection paths. Check nc_engine.cu and ncx_serve.inc independently. |
| Ergo CUDA | Greedy CLI prints ID and score. Return both after the chunked projection. Set STRATA_ERGO_FULL_LOGITS=1 to compare with the full row. The CPU API is unchanged. |
| Qwen 3.6 | q36_engine.cu greedy() already reads one four-byte value. |
| Qwen MoE and MTP | core/verify.cpp has a device argmax route and full-row reads. Check core/mtp.cpp and speculative acceptance separately before narrowing transfers. |
| DeepSeek V4.1 | ds4_kernels.cu has argmax_share_kernel. Distributed verification may need several candidates. |
| HY4 Flash | Metal has argmax_row. The GGUF CUDA runner has gpu_pick.cuh and full-row output options. |
| Q4 Lite, Ling32, Inkling2 and split | Existing device selection in q4_engine.cu, ling32_layers.cu, ink_cuda_backend.cu and split/src/kernels.cu. No blanket replacement of verification. |
| Metal and SYCL | Metal sample.metal contains a two-pass maximum. SYCL verify.cpp has row selection. Backend execution remains untested. |
| Standalone dense library | Returns logits to its caller by contract. Preserve that API. |
| Spark | Build wrapper. Review the selected backend. |

## Validation before rollout

Run the standalone CUDA test in engine/tests/greedy_top1_test.cu and the Muse tests on both GPUs. Compare the complete sequence of generated IDs with the full-logit baseline. Check ties, early stopping, cancellation, reset, Japanese masking, seeded sampling, penalties, MTP acceptance and dump bytes. Use a separate full-logit comparison to compute KL. ID equality alone cannot establish KL equality. Measure prefill and decode after warmup on identical prompts, weights, context and hardware. No cross-engine speed ranking has been established.
