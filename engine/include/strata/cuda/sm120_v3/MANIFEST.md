# Files of the pack

100 headers, exactly one version of each. Take the whole folder: the files fit together only in this combination.

- **Part 1:** headers that a complete decoder or drafter includes. They were tested inside it.
- **Part 2:** headers that no decoder includes. You launch these yourself. Most of them **have never run in a complete model**; the last column says which. The two steps that read a whole prompt stand under "Prompts in blocks", with the parts they use.
- **Part 3:** owner, hash and official runs of every file.

## 0. Tests of the whole folder

| State | Test | Against the folder as it is now |
|---|---|---|
| 29 Dec, 00:49: `include/`. (`two_cards/` came afterwards and has a manifest of its own) | **Official pack test,** full power, six gates, 0 failed checks. RTX 5090: 20261229-010250-3668 (180 checks), 20261229-010251-44316 (8). RTX 5070: 20261229-005240-21056 (180), 20261229-005239-48180 (8). **Build test,** warnings as errors: every set, the examples and one program with all 100 headers, each alone in a folder | 100 of its 100 headers are byte for byte in this folder |

## 1. In the complete steps

| File | What it is for | Used by |
|---|---|---|
| `act_quant_sm120.cuh` | activations to 8 and 16 bits | Qwen4; Qwen4, prompts in blocks; Qwen4, drafter DFlash2; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1; Hy4.1, drafter DFly2.1 |
| `chain_settings_sm120.hpp` | the measured settings, one row per card, model, M and launch | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; Hy4.1 |
| `chain_settle_sm120.hpp` | looks a setting up; `how_measured()`, `rows_in_use()` | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; Hy4.1 |
| `chain_versions_sm120.hpp` | versions of the decoders in this folder | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; Hy4.1 |
| `decoder_hy41_sm120.cuh` | **the complete step of Hy4.1** | Hy4.1 |
| `decoder_nemochonk_sm120.cuh` | **the complete step of NemoChonk** | NemoChonk; NemoChonk, prompts in blocks |
| `decoder_qwen4_sm120.cuh` | **the complete step of Qwen4** | Qwen4; Qwen4, prompts in blocks |
| `dense_m_sm120.cuh` | Q8_0, BF16, F32 and Q6_K matrices, 2 to 8 rows | NemoChonk; NemoChonk, prompts in blocks; Hy4.1 |
| `dense_sm120.cuh` | Q8_0, BF16, F32 and Q6_K matrices, 1, 4 and 8 rows | Qwen4; Qwen4, prompts in blocks; Qwen4, drafter DFlash2; NemoChonk; NemoChonk, prompts in blocks; Hy4.1; Hy4.1, drafter DFly2.1 |
| `dflash2_sm120.cuh` | **Qwen4's drafter** | Qwen4, drafter DFlash2; Hy4.1, drafter DFly2.1 |
| `dfly21_load.cuh` | loads the weights of Hy4.1's drafter | Hy4.1, drafter DFly2.1 |
| `dfly21_sm120.cuh` | **Hy4.1's drafter** | Hy4.1, drafter DFly2.1 |
| `gguf_loader.hpp` | reads GGUF files, host code | Qwen4; NemoChonk; NemoChonk, draft layer; Hy4.1 |
| `gguf_upload.cuh` | brings tensors to the card in the kernels' layout | Qwen4; NemoChonk; Hy4.1 |
| `glue_sm120.cuh` | norms, routers, activations and other small kernels | Qwen4; Qwen4, prompts in blocks; Qwen4, drafter DFlash2; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1; Hy4.1, drafter DFly2.1 |
| `hy41_attention_sm120.cuh` | Hy4.1's window attention | Hy4.1; Hy4.1, drafter DFly2.1 |
| `hy41_load.cuh` | loads Hy4.1 | Hy4.1 |
| `hy41_ops_sm120.cuh` | one small kernel of Hy4.1 | Hy4.1 |
| `hy41_sparse_sm120.cuh` | Hy4.1's sparse attention | Hy4.1 |
| `hy41_weights.hpp` | where Hy4.1's weights lie | Hy4.1 |
| `iq1_sm120.cuh` | IQ1_S and IQ1_M matrices and experts | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1 |
| `iq_sm120.cuh` | IQ2, IQ3 and IQ4_XS matrices and experts | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1 |
| `iqd_sm120.cuh` | one codebook matrix, 1 row | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1 |
| `iqm_sm120.cuh` | one codebook matrix, 2 to 8 rows | NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer |
| `joint_sm120.cuh` | several matrices in one launch | NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1 |
| `limited_search_sm120.cuh` | index search with a limit per token | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1 |
| `linear_attention_sm120.cuh` | linear attention of Qwen4 and NemoChonk | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks |
| `mma16_sm120.cuh` | one matrix on the tensor cores, 2 to 8 rows | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer |
| `nemo_draft_file.hpp` | finds the tensors of NemoChonk's draft file | NemoChonk, draft layer |
| `nemo_draft_load.cuh` | loads NemoChonk's draft layer | NemoChonk, draft layer |
| `nemo_draft_sm120.cuh` | **NemoChonk's draft layer** | NemoChonk, draft layer |
| `nemochonk_load.cuh` | loads NemoChonk | NemoChonk |
| `nemochonk_ops_sm120.cuh` | small kernels of NemoChonk | NemoChonk; NemoChonk, prompts in blocks |
| `nemochonk_weights.hpp` | where NemoChonk's weights lie | NemoChonk; NemoChonk, prompts in blocks |
| `ngram_fetch_sm120.cuh` | n-gram lookup and the host thread for its rows | Qwen4; Qwen4, prompts in blocks; Hy4.1 |
| `ngram_hy41_sm120.cuh` | Hy4.1's n-gram layers | Hy4.1 |
| `ngram_qwen4_sm120.cuh` | Qwen4's n-gram layer | Qwen4; Qwen4, prompts in blocks |
| `ngram_table_sm120.cuh` | reads the n-gram table into pinned memory. Read first, pinned afterwards: stood still for more than ten minutes on a machine with 121 GB. **Use `examples/pin_the_table_first` instead** (INTEGRATION_NOTES.md, chapter 4, N-gram table) | Qwen4; Hy4.1 |
| `plain_attention_sm120.cuh` | Hy4.1's attention in its simplest form, for comparisons (`Config::plain`). Slow | Hy4.1 |
| `q4_sm120.cuh` | Q4_K and Q4_0 matrices and experts | Qwen4; Qwen4, prompts in blocks; Qwen4, drafter DFlash2; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1; Hy4.1, drafter DFly2.1 |
| `q5k_sm120.cuh` | Q5_K matrices and experts, Q4_K with 16-bit activations | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer |
| `qwen4_load.cuh` | loads Qwen4 | Qwen4 |
| `qwen4_moe_sm120.cuh` | Qwen4's router and shared expert | Qwen4; Qwen4, prompts in blocks |
| `qwen4_weights.hpp` | where Qwen4's weights lie | Qwen4; Qwen4, prompts in blocks |
| `selected_attention_sm120.cuh` | attention over picked rows | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer |
| `sm120_common.cuh` | card, launch and PDL helpers | Qwen4; Qwen4, prompts in blocks; Qwen4, drafter DFlash2; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1; Hy4.1, drafter DFly2.1 |
| `sparse_step_sm120.cuh` | a complete sparse attention step of Qwen4 and NemoChonk | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer |
| `step_loop_sm120.cuh` | sampling, checking drafts, the loop | Qwen4; Qwen4, prompts in blocks; Qwen4, drafter DFlash2; NemoChonk; NemoChonk, prompts in blocks; NemoChonk, draft layer; Hy4.1; Hy4.1, drafter DFly2.1 |
| `step_switch_sm120.cuh` | a graph that chooses M by itself | NemoChonk, draft layer |
| `streams_mixed_sm120.cuh` | residual streams of Hy4.1 and DeepSeek | Hy4.1 |
| `streams_nemochonk_sm120.cuh` | residual streams of NemoChonk | NemoChonk; NemoChonk, prompts in blocks |
| `streams_qwen4_sm120.cuh` | residual streams of Qwen4 | Qwen4; Qwen4, prompts in blocks |
| `weight_format.hpp` | names of the weight formats | Qwen4; NemoChonk; Hy4.1 |
| `xl_sm120.cuh` | lists of experts in codebook formats | Qwen4; Qwen4, prompts in blocks; NemoChonk; NemoChonk, prompts in blocks; Hy4.1 |

## 2. Parts for your own use

### Prompts in blocks

| File | What it is for | Tested | Has it run in a model? |
|---|---|---|---|
| `prompt_qwen4_sm120.cuh` | **the complete prompt step of Qwen4** | against PyTorch on real weights; single steps on synthetic ones (Task 26g) | Qwen4, real weights |
| `prompt_router_sm120.cuh` | Qwen4's router for a block | FP64 (Task 26g) | Qwen4, real weights |
| `prompt_nemochonk_sm120.cuh` | **the complete prompt step of NemoChonk** | RTX 5090: against PyTorch on real weights (Task 26g). **NOT PROVEN on the RTX 5070: one part of its test failed there** | NemoChonk, real weights, RTX 5090 |
| `prompt_router_nemochonk_sm120.cuh` | NemoChonk's router for a block | with the prompt step (Task 26g) | NemoChonk, real weights, RTX 5090 |
| `hy41_block_sm120.cuh` | **start here for Hy4.1:** the attention of a window layer for a block | FP64, several block sizes over one memory (Task 25f) | single layers of Hy4.1 on real weights, no step |
| `hy41_sparse_block_sm120.cuh` | the attention of a sparse layer of Hy4.1 for a block | FP64 (Task 25f) | single layers of Hy4.1 on real weights, no step |
| `latent_attention_sm120.cuh` | attention over latent rows for a block. The two `hy41` block headers call it | FP64 (Task 25f) | with them |
| `prompt_matrix_sm120.cuh` | one packed matrix times a block of tokens | FP64 (Task 25i) | Qwen4's prompt step, real weights (Task 26g) |
| `prompt_bf16_sm120.cuh` | one BF16 matrix times a block; Hy4.1's matrices per head | FP64 (Task 25i) | Qwen4's prompt step, real weights (Task 26g); the part for Hy4.1's heads **not run in a model** |
| `prompt_list_sm120.cuh` | which experts a block uses, and for which tokens | against the host (Task 25i) | Qwen4's prompt step, real weights (Task 26g) |
| `prompt_experts_sm120.cuh` | all routed experts of a layer for a block | FP64 (Task 25i) | Qwen4's prompt step, real weights (Task 26g). Hy4.1: the products of all layers on real weights, but no step. NemoChonk: synthetic weights only |
| `prompt_shared_sm120.cuh` | Qwen4's shared expert for a block | FP64 (Task 25i) | Qwen4's prompt step, real weights (Task 26g) |
| `prompt_act_sm120.cuh` | NemoChonk's activation for a block | FP64 (Task 25i) | **not run in a model** |
| `prompt_core_sm120.cuh` | what the other prompt headers share. Not for direct use | with them | Qwen4's prompt step, real weights (Task 26g) |
| `block_step_sm120.cuh` | the attention part of a sparse layer for a block, Qwen4 and NemoChonk | bit by bit against the decode step (Task 25f) | Qwen4's prompt step, real weights (Task 26g) |
| `flat_attention_sm120.cuh` | attention of a block over picked rows. `block_step` calls it | FP64 (Task 25f) | Qwen4's prompt step, real weights (Task 26g) |
| `prefill_index_sm120.cuh` | index search for a block. `block_step` calls it | exact lists against the host (Task 25f) | Qwen4's prompt step, real weights (Task 26g) |
| `linear_attention_prefill_sm120.cuh` | linear attention for a block | FP64 (Task 25a) | Qwen4's prompt step, real weights (Task 26g) |
| `ngram_prompt_sm120.cuh` | the BF16 product behind the n-gram table for a block | FP64 (Task 25g) | Qwen4's prompt step, real weights (Task 26g) |

### Experts that do not fit on the card

| File | What it is for | Tested | Has it run in a model? |
|---|---|---|---|
| `expert_step_sm120.cuh` | **start here:** a layer whose missing experts are computed by CPU and card together | FP64, forced time-outs (Task 27) | Qwen4 (M = 1, 4) and Hy4.1 (M = 1), real weights, plain programs |
| `expert_exchange_sm120.cuh` | exchanges experts while the graph runs | Task 27 | Qwen4 (M = 1, 4) and Hy4.1 (M = 1), real weights, plain programs |
| `expert_split_sm120.cuh` | measures at start-up how much the CPU should compute | Task 27 | Qwen4 (M = 1, 4) and Hy4.1 (M = 1), real weights, plain programs |
| `cpu_expert.hpp` | the CPU threads | FP64 (Task 27) | Qwen4 (M = 1, 4) and Hy4.1 (M = 1), real weights, plain programs |
| `cpu_rows.hpp` | rows of quantised matrices on the CPU | FP64 (Task 27) | Qwen4 (M = 1, 4) and Hy4.1 (M = 1), real weights, plain programs |
| `moe_overlap_sm120.cuh` | the older step without the CPU; `expert_step` is built on its kernels | FP64, the pack's own test (Task 30a) | only as part of `expert_step` |
| `expert_overlap_sm120.cuh` | the four models' shapes for `moe_overlap` | FP64, the pack's own test (Task 30a) | **not run in a model** |

### DeepSeek

| File | What it is for | Tested | Has it run in a model? |
|---|---|---|---|
| `dsv41_sm120.cuh` | its matrix products, router, norm and activation | products: FP64 in the first pack (Task 21); router, norm, activation: FP64 in the pack's own test | **not run in a model** |
| `dsv41_attention_sm120.cuh` | its latent attention | FP64, the pack's own test (Task 30a) | **not run in a model** |

### Single kernels by model, for engines that build the layer themselves

| File | What it is for | Tested | Has it run in a model? |
|---|---|---|---|
| `qwen4_sm120.cuh` | Qwen4's products at their exact shapes | products: FP64 in the first pack (Task 21); router, norm, activation: FP64 in the pack's own test | **not run in a model**; the decoder has faster kernels |
| `nemochonk_sm120.cuh` | NemoChonk's products | products: FP64 in the first pack (Task 21); router, norm, activation: FP64 in the pack's own test | **not run in a model**; the decoder has faster kernels |
| `hy41_sm120.cuh` | Hy4.1's products | products: FP64 in the first pack (Task 21); router, norm, activation: FP64 in the pack's own test | **not run in a model**; the decoder has faster kernels |
| `model_ops_sm120.cuh` | what these four headers share. Not for direct use | FP64, the pack's own test (Task 30a) | **not run in a model** |
| `settings_sm120.cuh` | measured settings of `dense` and `q4` for the shapes of real files | timed (Task 30a) | **not run in a model** |
| `kv_fp8_sm120.cuh` | attention over a contiguous FP8 cache | FP64, the pack's own test (Task 30a) | **not run in a model** |
| `kv_fp16_q8_sm120.cuh` | attention over a contiguous FP16 or Q8_0 cache | FP64, the pack's own test (Task 30a) | **not run in a model** |
| `indexer_sm120.cuh` | index search without a limit per token; DeepSeek needs it | FP64, the pack's own test (Task 30a) | **not run in a model**; the prompt headers use small helpers of it |
| `expert_list_sm120.cuh` | every chosen expert once, with the tokens that chose it (up to 128 pairs) | FP64 (Task 26a) | **not run in a model** |
| `expert_sum_sm120.cuh` | adds the experts up in the launch behind the products. A gain on the RTX 5070 only | FP64 (Task 26a) | **not run in a model** |
| `iq_group_sm120.cuh` | a group of experts in IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S, 1 row. **`xl_sm120.cuh` replaces it** | FP64 (Task 15) | **not run in a model** |
| `head_top_sm120.cuh` | the 16 best tokens for a drafter. **Its joint product loses on the RTX 5090: 0.97x with 1 and 4 rows, 0.86x with 8,** against the output matrix and a search behind it (run 20261228-183342-30512); on the RTX 5070 1.00 to 1.04x. Take `launch_top_from_logits()` | against the host (Task 25d) | **not run in a model** |

### Many rows at once, and special formats

| File | What it is for | Tested | Has it run in a model? |
|---|---|---|---|
| `prefill_sm120.cuh` | feed-forward matrices in IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K with 8-bit activations. Faster than `prompt_matrix` for some formats and about 10,000 times less exact | FP64, first pack (Tasks 14 to 21). Not changed since | **not run in a model** |
| `tma_quant_gemm.cuh` | the kernels behind `prefill` | FP64, first pack (Tasks 14 to 21). Not changed since | **not run in a model** |
| `tma_fp_gemm.cuh` | BF16 inputs on the FP8 and FP4 tensor cores | FP64, first pack (Tasks 14 to 21). Not changed since | **not run in a model** |
| `mxfp4_sm120.cuh` | experts of NemoChonk and DeepSeek in MXFP4 | FP64, first pack (Tasks 14 to 21). Not changed since | **not run in a model** |
| `zeroskip_sm120.cuh` | the second feed-forward matrix if most of its inputs are zero. Needs weights stored by column | FP64, first pack (Tasks 14 to 21). Not changed since | **not run in a model** |

### Checking your integration

| File | What it is for | Tested | Has it run in a model? |
|---|---|---|---|
| `decoder_gate.hpp` | compares any decoder with a reference of the real model. Host code | with right and wrong toy models (Task 23) | used with Qwen4 and Hy4.1, real weights |

## 3. Owner, hash, runs

Hash: first 12 digits of SHA-256. Run: the newest one with all six gates whose program contained exactly this file. The name behind the number says whose test it was: a run of another task only shows that the file compiled and was used there.

| File | Owner (task) | Hash | Date | Run on an RTX 5090 | Run on an RTX 5070 |
|---|---|---|---|---|---|
| `act_quant_sm120.cuh` | 21 | 802477cd2547 | 2026-12-25 14:04 | 20261229-005621-20624-29_two_gpu_decoder | 20261229-005622-36496-29_two_gpu_decoder |
| `block_step_sm120.cuh` | 25f | c55918de6100 | 2026-12-28 22:44 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `chain_settings_sm120.hpp` | 30b | 1e9d13773e5b | 2026-12-29 00:12 | 20261229-003811-48660-30b_fleet_settings | 20261229-003812-13040-30b_fleet_settings |
| `chain_settle_sm120.hpp` | 30b | 816b56c4feac | 2026-12-28 23:10 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `chain_versions_sm120.hpp` | 30b | 744bbe19483c | 2026-12-28 19:54 | 20261229-004309-44244-26e_decoder_hy41 | 20261229-004310-25080-26e_decoder_hy41 |
| `cpu_expert.hpp` | 27 | e2c0110f6780 | 2026-12-28 23:27 | 20261229-001816-32284-27_expert_offload | 20261229-002850-45492-27_expert_offload |
| `cpu_rows.hpp` | 27 | 8df785f83881 | 2026-12-28 18:16 | 20261229-001816-32284-27_expert_offload | 20261229-002850-45492-27_expert_offload |
| `decoder_gate.hpp` | 23 | 731e8727b907 | 2026-12-28 19:12 | 20261228-191224-37816-23_real_models | 20261228-191225-31496-23_real_models |
| `decoder_hy41_sm120.cuh` | 26e | 215c51f7fd6a | 2026-12-29 00:06 | 20261229-004309-44244-26e_decoder_hy41 | 20261229-004310-25080-26e_decoder_hy41 |
| `decoder_nemochonk_sm120.cuh` | 26d | 7441bb467ada | 2026-12-29 00:06 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk |
| `decoder_qwen4_sm120.cuh` | 26b | 90fa3c28fcd1 | 2026-12-29 00:07 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `dense_m_sm120.cuh` | 25b | bdc00eba9976 | 2026-12-28 21:19 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `dense_sm120.cuh` | 21 | 6ca0cdfb58d1 | 2026-12-25 14:04 | 20261229-005621-20624-29_two_gpu_decoder | 20261229-005622-36496-29_two_gpu_decoder |
| `dflash2_sm120.cuh` | 25e | 8f92c036333d | 2026-12-28 23:03 | 20261229-000916-49116-25e_draft_models | 20261229-000917-47820-25e_draft_models |
| `dfly21_load.cuh` | 25e | fdffc2db95ef | 2026-12-28 23:03 | - | - |
| `dfly21_sm120.cuh` | 25e | 8bbddaef6240 | 2026-12-28 23:03 | 20261229-000914-47236-25e_dfly21 | 20261229-000915-6512-25e_dfly21 |
| `dsv41_attention_sm120.cuh` | 30a | 75f4c1015ccd | 2026-12-29 00:49 | 20261229-010251-44316-30a_pack_v3 | 20261229-005239-48180-30a_pack_v3 |
| `dsv41_sm120.cuh` | 30a | fb34947eb1f7 | 2026-12-29 00:49 | 20261228-184953-27684-30a_pack_v3 | 20261228-184952-35660-30a_pack_v3 |
| `expert_exchange_sm120.cuh` | 27 | f01e2c7cefb8 | 2026-12-28 23:20 | 20261229-001816-32284-27_expert_offload | 20261229-002850-45492-27_expert_offload |
| `expert_list_sm120.cuh` | 26c | e7213a630603 | 2026-12-28 16:25 | 20261228-222755-30492-26a_side_by_side | 20261228-222756-36144-26a_side_by_side |
| `expert_overlap_sm120.cuh` | 30a | 0df463a5514a | 2026-12-29 00:49 | 20261228-184953-27684-30a_pack_v3 | 20261228-184952-35660-30a_pack_v3 |
| `expert_split_sm120.cuh` | 27 | a12cdd16fdab | 2026-12-28 21:32 | 20261229-001816-32284-27_expert_offload | 20261229-002850-45492-27_expert_offload |
| `expert_step_sm120.cuh` | 27 | 5d392282bf7e | 2026-12-28 23:27 | 20261229-001816-32284-27_expert_offload | 20261229-002850-45492-27_expert_offload |
| `expert_sum_sm120.cuh` | 26a | bf3723e0f70b | 2026-12-28 18:47 | 20261228-222755-30492-26a_side_by_side | 20261228-222757-26224-26a_side_by_side |
| `flat_attention_sm120.cuh` | 25f | ddb10caad6c2 | 2026-12-28 22:44 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `gguf_loader.hpp` | 23 | f1d23b560652 | 2026-12-28 19:12 | 20261229-000735-8780-25k_nemochonk_draft | 20261229-000734-47676-25k_nemochonk_draft |
| `gguf_upload.cuh` | 23 | eb6d8a5ad5c7 | 2026-12-28 19:12 | 20261228-191224-37816-23_real_models | 20261228-191225-31496-23_real_models |
| `glue_sm120.cuh` | 30a | a7b87c62457d | 2026-12-29 01:00 | 20261229-005621-20624-29_two_gpu_decoder | 20261229-005622-36496-29_two_gpu_decoder |
| `head_top_sm120.cuh` | 25d | de340d042a70 | 2026-12-28 17:08 | 20261228-183342-45212-25d_token_loop | 20261228-183342-15796-25d_token_loop |
| `hy41_attention_sm120.cuh` | 25j | 01ddc3b5378f | 2026-12-28 20:33 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `hy41_block_sm120.cuh` | 25f | a52e576a2ca7 | 2026-12-28 22:47 | 20261228-230838-8372-25f_hy41_blocks | 20261228-230216-31392-25f_hy41_blocks |
| `hy41_load.cuh` | 26e | f27ebfc0a48a | 2026-12-29 00:06 | - | - |
| `hy41_ops_sm120.cuh` | 26e | 83a795da49ac | 2026-12-29 00:06 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `hy41_sm120.cuh` | 30a | 50841d7f1d96 | 2026-12-29 00:49 | 20261228-184953-27684-30a_pack_v3 | 20261228-184952-35660-30a_pack_v3 |
| `hy41_sparse_block_sm120.cuh` | 25f | 8bfc1ecc005b | 2026-12-28 22:47 | 20261228-230838-8372-25f_hy41_blocks | 20261228-230216-31392-25f_hy41_blocks |
| `hy41_sparse_sm120.cuh` | 25j | cc4a92311bb8 | 2026-12-28 20:27 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `hy41_weights.hpp` | with its decoder | 4970fc24cc5b | 2026-12-29 00:49 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `indexer_sm120.cuh` | 30a | 9e7b6d7faa43 | 2026-12-29 00:49 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `iq1_sm120.cuh` | 25b | 9fc03e5f13e3 | 2026-12-28 21:19 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `iq_group_sm120.cuh` | 15 | ea6f827af55e | 2026-12-25 14:15 | 20261225-142108-3476-15_iq2_pcie_overlap_cond_graph | 20261225-152308-45432-15_iq2_pcie_overlap_cond_graph |
| `iq_sm120.cuh` | 21 | c38c2f45a9a3 | 2026-12-25 14:53 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `iqd_sm120.cuh` | 25b | c2abb53fd72a | 2026-12-28 21:19 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `iqm_sm120.cuh` | 25b | 6ae19444cd0e | 2026-12-28 21:19 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk |
| `joint_sm120.cuh` | 26a | dfedb068b1df | 2026-12-28 20:56 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `kv_fp16_q8_sm120.cuh` | 30a | 658085c29c8d | 2026-12-29 00:49 | 20261229-000916-49116-25e_draft_models | 20261229-000917-47820-25e_draft_models |
| `kv_fp8_sm120.cuh` | 30a | 5f3e84fb37ec | 2026-12-29 00:49 | 20261229-000916-49116-25e_draft_models | 20261229-000917-47820-25e_draft_models |
| `latent_attention_sm120.cuh` | 25f | be3cbeeb2fd2 | 2026-12-28 22:47 | 20261228-230838-8372-25f_hy41_blocks | 20261228-230216-31392-25f_hy41_blocks |
| `limited_search_sm120.cuh` | 25h | e6cebe5cb4fb | 2026-12-28 19:55 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `linear_attention_prefill_sm120.cuh` | 25a | 0084205aa233 | 2026-12-28 18:55 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `linear_attention_sm120.cuh` | 25a | 3e2be60dc673 | 2026-12-28 19:35 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `mma16_sm120.cuh` | 25b | c8e0ca6b9a43 | 2026-12-28 21:19 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `model_ops_sm120.cuh` | 30a | 1c4ad1b3ac10 | 2026-12-29 00:49 | 20261228-191224-37816-23_real_models | 20261228-191225-31496-23_real_models |
| `moe_overlap_sm120.cuh` | 30a | 7581d13fb895 | 2026-12-29 00:49 | 20261229-001816-32284-27_expert_offload | 20261229-002850-45492-27_expert_offload |
| `mxfp4_sm120.cuh` | 21 | aadc61e1cc0b | 2026-12-25 15:28 | 20261225-162233-13748-21_strata_dropin_parity_pack | 20261225-162230-19692-21_strata_dropin_parity_pack |
| `nemo_draft_file.hpp` | 25k | 18bfcbcdadd7 | 2026-12-28 19:07 | 20261229-000735-8780-25k_nemochonk_draft | 20261229-000734-47676-25k_nemochonk_draft |
| `nemo_draft_load.cuh` | 25k | 781a9a3cfbcb | 2026-12-28 21:16 | 20261229-000735-8780-25k_nemochonk_draft | 20261229-000734-47676-25k_nemochonk_draft |
| `nemo_draft_sm120.cuh` | 25k | 2a85fb7f2260 | 2026-12-28 23:27 | 20261229-000735-8780-25k_nemochonk_draft | 20261229-000734-47676-25k_nemochonk_draft |
| `nemochonk_load.cuh` | 26d | 506132cfe661 | 2026-12-29 00:06 | - | - |
| `nemochonk_ops_sm120.cuh` | 26d | daee0988ea63 | 2026-12-29 00:06 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk |
| `nemochonk_sm120.cuh` | 30a | ffd87f2e89b4 | 2026-12-29 00:49 | 20261228-184953-27684-30a_pack_v3 | 20261228-184952-35660-30a_pack_v3 |
| `nemochonk_weights.hpp` | with its decoder | 6951321a513b | 2026-12-29 00:49 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk |
| `ngram_fetch_sm120.cuh` | 25g | 4d4dd716dc8e | 2026-12-28 18:50 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `ngram_hy41_sm120.cuh` | 25g | 7d6d4db88d65 | 2026-12-28 17:59 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `ngram_prompt_sm120.cuh` | 25g | dd5e0b18198f | 2026-12-28 16:27 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `ngram_qwen4_sm120.cuh` | 25g | fb61031be37e | 2026-12-28 17:23 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `ngram_table_sm120.cuh` | 25g | 228475df6cc8 | 2026-12-28 16:47 | 20261228-185041-22252-25g_ngram_layers | 20261228-185044-29052-25g_ngram_layers |
| `plain_attention_sm120.cuh` | with its decoder | 5a892e59e109 | 2026-12-29 00:49 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `prefill_index_sm120.cuh` | 25f | a3fc70d854cd | 2026-12-28 22:47 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prefill_sm120.cuh` | 21 | a2a86f5e2aeb | 2026-12-25 15:28 | -. Only a comment differs from the file with official runs in the first pack | -. Only a comment differs from the file with official runs in the first pack |
| `prompt_act_sm120.cuh` | 25i | 5324a6dcc790 | 2026-12-28 20:21 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk |
| `prompt_bf16_sm120.cuh` | 25i | d0e3cbdabc85 | 2026-12-28 21:19 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_core_sm120.cuh` | 25i | 6a20a06788ae | 2026-12-28 21:41 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_experts_sm120.cuh` | 25i | aea1a0db7486 | 2026-12-28 20:58 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_list_sm120.cuh` | 25i | f4a39f9ba611 | 2026-12-28 21:36 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_matrix_sm120.cuh` | 25i | 4a1c0b7c6d1b | 2026-12-28 21:19 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_nemochonk_sm120.cuh` | 26g | 559aa0e08b3d | 2026-12-29 00:30 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk. **Another part of the same test FAILED on this card: 20261229-003223-41700** |
| `prompt_qwen4_sm120.cuh` | 26g | 78f945c5b082 | 2026-12-29 00:46 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_router_nemochonk_sm120.cuh` | 26g | 6a657f91cb53 | 2026-12-28 22:17 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk. **Another part of the same test FAILED on this card: 20261229-003223-41700** |
| `prompt_router_sm120.cuh` | 26g | 083eb1d114ab | 2026-12-29 00:46 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `prompt_shared_sm120.cuh` | 25i | e83cd6ae28b9 | 2026-12-28 20:58 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `q4_sm120.cuh` | 21 | bd2d021e922d | 2026-12-25 14:53 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `q5k_sm120.cuh` | 25b | f8261f821431 | 2026-12-28 21:19 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `qwen4_load.cuh` | 26b | 6697102bcae3 | 2026-12-29 00:07 | - | - |
| `qwen4_moe_sm120.cuh` | 26a | 8085dc9f40c9 | 2026-12-28 18:47 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `qwen4_sm120.cuh` | 30a | 5edd9e78b0ea | 2026-12-29 00:49 | 20261228-184953-27684-30a_pack_v3 | 20261228-184952-35660-30a_pack_v3 |
| `qwen4_weights.hpp` | with its decoder | 9343373da1cc | 2026-12-29 00:49 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `selected_attention_sm120.cuh` | 25h | a339b52d9ed7 | 2026-12-28 22:06 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `settings_sm120.cuh` | 30a | 52424321e51a | 2026-12-29 00:49 | 20261228-191224-37816-23_real_models | 20261228-191225-31496-23_real_models |
| `sm120_common.cuh` | 30 | acec33f8b47f | 2026-12-25 13:07 | 20261229-005621-20624-29_two_gpu_decoder | 20261229-005622-36496-29_two_gpu_decoder |
| `sparse_step_sm120.cuh` | 25h | 4a74c5cbf1af | 2026-12-28 22:08 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `step_loop_sm120.cuh` | 25d | 7f02c32dbdbd | 2026-12-28 18:21 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `step_switch_sm120.cuh` | 25k | 43ff58f3d846 | 2026-12-28 21:09 | 20261229-000735-8780-25k_nemochonk_draft | 20261229-000734-47676-25k_nemochonk_draft |
| `streams_mixed_sm120.cuh` | 25c | 8788115e1463 | 2026-12-28 17:59 | 20261229-005621-20624-29_two_gpu_decoder | 20261229-005622-36496-29_two_gpu_decoder |
| `streams_nemochonk_sm120.cuh` | 25c | 496f43df7b07 | 2026-12-28 17:41 | 20261229-003222-41740-26g_prompt_nemochonk | 20261229-003225-15868-26g_prompt_nemochonk |
| `streams_qwen4_sm120.cuh` | 25c | bf5abb8761e1 | 2026-12-28 19:30 | 20261229-003434-43148-26g_prompt_qwen4 | 20261229-003435-45560-26g_prompt_qwen4 |
| `tma_fp_gemm.cuh` | 21 | 9930b9011660 | 2026-12-25 14:53 | 20261225-182433-14512-22_wave2_fleet_tables | 20261225-182114-24556-22_wave2_fleet_tables |
| `tma_quant_gemm.cuh` | 21 | b5bf18473b08 | 2026-12-25 14:53 | 20261228-214615-43916-25i_prompt_products | 20261228-214842-41752-25i_prompt_products |
| `weight_format.hpp` | 30a | 72bd8ba7499e | 2026-12-29 00:49 | 20261228-191224-37816-23_real_models | 20261228-191225-31496-23_real_models |
| `xl_sm120.cuh` | 26c | cde49e98fb1d | 2026-12-28 21:08 | 20261229-004752-44596-29_two_gpu_decoder | 20261229-004310-25080-26e_decoder_hy41 |
| `zeroskip_sm120.cuh` | 21 | a15d7cd7ca48 | 2026-12-25 16:21 | 20261225-181802-21588-22_wave2_fleet_tables | 20261225-181806-47580-22_wave2_fleet_tables |
