# Qwen4 OMP-v3 MTP on the MSI: reproducible compatibility and A/B plan

**Status:** artifact audit completed for the published MTP GGUF, LoRA GGUF and PEFT Safetensors files; conversion and runtime compatibility remain unverified. No MSI inference run is claimed.

## Goal

Determine whether the OMP-v3 Qwen4-35B-A3B MTP draft layer can be converted into Strata's runtime format and whether it is useful with the existing GSQ-RCO IQ3_XXS trunk on a single RTX 3050 Laptop GPU (4 GiB VRAM, 16 GiB system RAM).

This is a compatibility and measurement exercise, not a proposal to change Strata defaults or to claim the upstream OMP benchmark transfers to this machine.

## Existing upstream support (checked 2026-12-08)

- `terminal/tools/qwen4_mtp_rt.py` is the Qwen4 GGUF runtime packer. It reads a `qwen4exp` MTP block and writes `dense.bin`, `dense.txt`, `experts.bin` and `experts.txt`.
- The current implementation also exposes a `--safetensors` input path for Hugging Face Qwen4 MTP checkpoints. That path maps the HF `mtp.*` / `mtp.layers.0.*` tensor family, adds the Qwen4/Gemma RMSNorm offset (default `1.0`), and supports expert output formats `iq4_nl`, `q4_0` and `q8_0`.
- The GGUF path supports `native`, `iq4_nl`, `q4_0` and `q8_0` expert formats.
- The upstream Qwen4 guide documents the official Unsloth Q8_0 MTP GGUF sidecar and the runtime invocation. PR #7786 adds the GGUF packer and its IQ4_NL route; PR #7779 (merged) updates the BF16 MTP route for Qwen4 shapes.
- PR #8061 is a separate in-file MTP engine/geometry path. Do not mix its in-file drafter with this standalone sidecar experiment.

References:
- [Qwen4 MTP runtime packer](https://github.com/Niko1221/Strata/blob/main/terminal/tools/qwen4_mtp_rt.py)
- [Qwen4 guide](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md)
- [PR #7786: GGUF MTP runtime packer](https://github.com/Niko1221/Strata/pull/7786)
- [PR #7779: BF16 MTP shape support](https://github.com/Niko1221/Strata/pull/7779)
- [PR #8061: in-file MTP head](https://github.com/Niko1221/Strata/pull/8061)

## Critical compatibility gate: OMP-v3 is not yet certified

The existence of a generic Qwen4 Safetensors/ GGUF conversion path does **not** prove that the OMP-v3 checkpoint has the exact tensor names, shapes, normalization convention, fused projections, or tokenizer/trunk assumptions expected by that path.

The OMP-v3 MTP was trained against an OMP-v3 LoRA-adapted trunk. Our GSQ-RCO IQ3_XXS trunk is not LoRA-merged. Treat this as a deliberate draft/target mismatch experiment.

Before conversion, record from the pinned OMP-v3 repository revision and HF file headers:

1. Exact model repository revisions and SHA-256 for every downloaded file.
2. Safetensors index and complete tensor-name inventory, dtype and shapes (header-only; do not load tensor payloads just to inspect names).
3. GGUF metadata: `general.architecture`, Qwen4 dimensions, `block_count`, `nextn_predict_layers`, expert count/width, and tensor names/types.
4. Whether OMP-v3 provides a standalone sidecar, a Safetensors checkpoint, or both, and whether the two contain the same weights.
5. Exact LoRA base revision, adapter revision and target modules. Do not merge the 35B BF16 trunk on the MSI.
6. Compare every required source tensor against the corresponding converter input key and expected shape. Any missing, extra-but-semantic, fused, or differently oriented tensor is a STOP condition until explicitly mapped and tested.

**Do not infer compatibility from the filename or from the fact that both models are called Qwen4.** Do not silently rename tensors or apply a second RMSNorm offset.

## Test arms

Keep the target trunk, pack, tokenizer, runtime build, prompts and runtime flags identical across arms.

| Arm | Draft source | Expert format | Purpose |
| --- | --- | --- | --- |
| A | Official Qwen4 MTP Q8_0 sidecar | IQ4_NL | Strata-compatible control with reduced draft footprint |
| B | OMP-v3 MTP checkpoint, only after the compatibility gate passes | IQ4_NL | Main experiment |
| C | Same OMP-v3 checkpoint | Q8_0 | Separate draft quantization loss from training/trunk mismatch |
| D (optional) | Official Qwen4 MTP sidecar | Q8_0 | High-precision control |

If OMP-v3 is available only as Safetensors, use the converter's Safetensors path only after the header audit. If it is available as GGUF, use the GGUF path only after checking its metadata and tensor layout. Do not convert an unverified source.

## Conversion and artifact validation

For each accepted source:

- Pin the converter commit and Python/gguf dependencies.
- Convert into a new, isolated output directory; never overwrite the existing model pack or baseline runtime.
- Record the exact command, stdout, exit status, source revision, file hashes, output sizes and elapsed time.
- Validate that all four runtime files exist and that `dense.txt` / `experts.txt` offsets, lengths, dimensions and format IDs agree with the binary files.
- Run the upstream converter unit tests, including the relevant GGUF or Safetensors tests, before using the output.
- Compare tensor inventories and shapes against the expected runtime manifest. Reject NaN/Inf, truncation, duplicate keys, unexpected tensor counts or size mismatches.
- Keep the official Qwen4 and OMP-v3 outputs separate.

## MSI execution protocol (only after GitHub gates pass)

Machine: MSI Thin 15 B12UC, i7-12650H, 16 GiB RAM, RTX 3050 Laptop 4 GiB VRAM (sm_86). The existing GSQ-RCO IQ3_XXS trunk and pack are immutable inputs.

1. Capture a no-MTP baseline with the exact current Strata engine commit, model/pack hashes, expert profile, context, KV type, prefill size, CPU worker count, GPU selection and environment.
2. Confirm available disk, `MemAvailable`, swap use and idle VRAM before each arm. Abort if the expected MTP allocation leaves insufficient headroom for the trunk, verify graph, KV and desktop.
3. Start with a short 2K-context smoke and `--spec 2` (or the equivalent supported by the pinned engine). Do not assume CLI flags from another Strata revision.
4. Verify logs explicitly report that the intended MTP runtime loaded, its expert format and actual VRAM allocation. A successful launcher exit alone is not evidence.
5. Run the same fixed prompts with greedy decoding and matched output caps. Record proposed/accepted draft tokens and acceptance ratio, decode tok/s, prefill tok/s, TTFT, wall time, peak VRAM, peak RSS, swap delta, errors and output text.
6. If stable, repeat at 8K context. Increase speculation depth only as a separate variable.
7. Use interleaved A/B/A runs (at least three measured repetitions per arm); report medians and ranges. If sample count or variability is insufficient, label results exploratory.
8. Preserve raw logs and machine-readable JSON/CSV in a new LEONES experiment directory; include commit and SHA-256 provenance.

### Stop conditions

- Converter key/shape mismatch or ambiguous normalization.
- Runtime does not identify the selected MTP source unambiguously.
- OOM, sustained swap growth, thermal/power throttling, or unstable output.
- No measurable accepted drafts after confirming the drafter is actually active.
- Any comparison changes the target trunk, pack, profile, context, KV, prompt or engine revision between arms.

## Interpretation rules

- The OMP-v3 published acceptance/throughput numbers are not MSI predictions and must not be copied into our results.
- Acceptance on the unadapted GSQ-RCO trunk measures cross-trunk draft compatibility, not the standalone quality of the OMP-v3 model.
- A Q8_0 vs IQ4_NL comparison isolates draft quantization only if the underlying checkpoint and all other settings are identical.
- Speculative decoding must be checked against the target model's greedy output under the same runtime semantics. Report any mismatch; do not assume equivalence.
- A single successful response is a smoke test, not a benchmark.
- No LoRA merge, training, or dataset fine-tuning is in scope for the MSI.

## Upstream references

- [OMP-v3 LoRA](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)
- [OMP-v3 MTP GGUF](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF)
- [OMP-v3 training dataset](https://huggingface.co/datasets/wolfiesch/omp-v3-sft-deepseek-flash)
- [OMP LoRA training/evaluation repository](https://github.com/wolfiesch/omp-lora)

The dataset is training material, not an independent evaluation set. It is not to be downloaded or trained on as part of this MSI experiment.


## Audit addendum (2026-12-09): OMP-v3 export and LoRA source review

Reviewed the public OMP implementation at `wolfiesch/omp-lora`, including `mtp/export.py`, `mtp/FEASIBILITY.md`, and `train/train.py`, and compared its documented/exported naming conventions with Strata's current `terminal/tools/qwen4_mtp_rt.py`.

### Findings confirmed in source

- OMP's `mtp/export.py` pins the base Qwen4 HF revision to `849378c8db0d4537b7c6731738147378729d8920`.
- Its mini-HF export collects the 31 `mtp.*` tensors and adds the untouched shared token embedding and LM-head tensors from a separately supplied `trunk_head.safetensors`; the script therefore checks for 33 Safetensors entries in that intermediate file.
- The documented GGUF control export contains 32 tensors and is compared by tensor name, shape, quantization type, and (where requested) dequantized values or per-tensor SHA-256 fingerprints. These are different artifact-level counts and must not be conflated.
- OMP invokes the stock llama.cpp `convert_hf_to_gguf.py --mtp --outtype bf16` path. Its Q4_K_M quantization command explicitly preserves `hc_*` tensors as BF16 using `--tensor-type hc_=bf16`; Q8_0 follows a different quantization path.
- The OMP feasibility document describes the MTP head as 31 top-level `mtp.*` tensors and says the head shares `embed_tokens` and `lm_head` with its trunk. The published README reports 60/60 greedy-output matches in its own live test; this is upstream evidence, not a Strata/MSI result.
- OMP's training script defines LoRA targets on Qwen4 trunk layers: attention `q_proj/k_proj/v_proj/o_proj`, linear-attention `in_proj_qkv/in_proj_z/out_proj`, and shared-expert `gate_proj/up_proj/down_proj`. This is a more precise description than treating the adapter as a generic all-linear LoRA.
- Strata's Safetensors converter reads the corresponding `mtp.*` and `mtp.layers.0.*` key families, infers geometry from tensor shapes, expects fused routed-expert `gate_up_proj` with shape `[NE, 2*FF, N]` and `down_proj` with shape `[NE, N, FF]`, and applies a default +1.0 offset to zero-centered RMSNorm weights. That normalization convention must be checked against the actual OMP Safetensors header/values before conversion; do not apply an offset twice.
- Strata's GGUF path requires `general.architecture=qwen4exp` and the expected Qwen4 MTP metadata/tensor names. OMP's use of the stock llama.cpp MTP exporter is encouraging, but does not replace inspection of the published GGUF header.

### Compatibility interpretation

The source review supports a plausible path for **MTP format conversion**. It does not establish that the tuned OMP MTP is a good drafter for Strata's unmerged GSQ-RCO IQ3_XXS trunk. The MTP was trained against an OMP-v3 LoRA-adapted trunk, while our proposed target trunk is different.

It also does not establish **PEFT LoRA runtime support in Strata**. The inspected Strata MTP converter converts the draft head; it is not a PEFT adapter loader or merger. The OMP adapter's target modules and base revision must be audited separately before proposing a Strata LoRA integration.

### Remaining hard gates (not run)

1. Obtain immutable HF revisions and SHA-256 values for the published OMP-v3 GGUF, Safetensors and LoRA adapter.
2. Read the actual GGUF metadata and tensor table; compare all required names, shapes, types and offsets against Strata's GGUF reader.
3. Read the Safetensors header only; compare every key, shape and dtype against Strata's loader, including the QSA indexer keys and expert orientation.
4. Verify the OMP norm parameterization against Strata's `norm_offset=1.0` assumption.
5. Inspect the adapter config and exact base-model revision; determine whether Strata has a supported PEFT loading path or whether a separately validated merge/export route is required.
6. Only then run converter tests. Do not start an MSI runtime test until the source artifact passes these gates.

No OMP model payload was downloaded, no converter was run, no adapter was merged, and no MSI/GPU test was performed during this audit.

## Audit addendum 2 (2026-12-09): exact OMP-v3 MTP training target

A deeper review of OMP's `docs/pipeline.md`, `mtp/train.py`, `mtp/extract_h.py`, and `mtp/data.py` resolves an important ambiguity in the previous addendum.

### What the published MTP head was actually matched to

- OMP's pipeline records that the published `v3t-mask` MTP head was trained on 470 scrubbed sequences: 389 base sequences plus 81 completed `v3t-mask` Mac runs, split by task into 248 train / 74 validation / 148 test sequences.
- Crucially, the hidden-state cache used for that MTP training was extracted from the **merged `v3t-mask` trunk**, not merely from an arbitrary base Qwen4 checkpoint. The pipeline records the exact run as `train.py --train nonexpert --lr 2e-5 --kl 0.5`, best at epoch 3.
- `mtp/extract_h.py` defaults to the pinned Qwen4 base revision `849378c8db0d4537b7c6731738147378729d8920`, but its `--model` argument accepts the actual trunk checkpoint; the pipeline explicitly identifies the extracted hidden states as coming from merged `v3t-mask`.
- `mtp/data.py` separates LoRA-active trajectories from base trajectories (labels `lora` and `base`); the default path excludes LoRA runs unless `--include-lora` is set. The published MTP training report explicitly states the 81 `v3t-mask` runs were included.
- The LoRA itself is a rank-16 PEFT adapter trained for the OMP coding-agent workflow. Its targets are attention, linear-attention and shared-expert projections; it does not target the shared token embedding or LM head. The OMP export therefore carries the unchanged shared embedding/LM-head tensors alongside the tuned MTP tensors.

### Consequence for this Strata experiment

The OMP-v3 MTP is a **matched draft for Qwen4-35B-A3B + the OMP-v3 `v3t-mask` LoRA**, as demonstrated by OMP's own 60-turn A/B/A measurement. It is not a matched draft for our GSQ-RCO IQ3_XXS trunk. The latter is a separately fine-tuned/quantized derivative, and Strata's MTP converter does not apply the OMP PEFT adapter.

Therefore:

1. Any OMP-v3 MTP run against the existing GSQ-RCO IQ3_XXS model must be labelled a **cross-trunk compatibility probe**, not a reproduction of OMP's matched MTP result.
2. Do not expect the published 0.7528 acceptance or +24.4% decode result to transfer to GSQ-RCO. Those measurements belong to the matched Qwen4 + `v3t-mask` LoRA configuration.
3. A faithful reproduction of the published configuration would require the exact Qwen4 base revision, the OMP-v3 adapter applied to that base, and the matched OMP-v3 MTP head. Strata would additionally need a validated adapter application/merge route; the inspected MTP packer alone does not provide it.
4. Even adding LoRA support would not make the adapter/MTP automatically compatible with GSQ-RCO: the target trunk weights and training lineage would still differ.
5. Keep the existing GSQ-RCO experiment only if its research question is explicitly cross-trunk draft transfer. Otherwise, stop before conversion/runtime and treat the matched OMP configuration as a separate future integration target.

### Additional source references

- [OMP pipeline: v3t-mask MTP training and matched live results](https://github.com/wolfiesch/omp-lora/blob/main/docs/pipeline.md)
- [OMP MTP trainer](https://github.com/wolfiesch/omp-lora/blob/main/mtp/train.py)
- [OMP MTP hidden-state extraction](https://github.com/wolfiesch/omp-lora/blob/main/mtp/extract_h.py)
- [OMP MTP sequence preparation and base/LoRA labels](https://github.com/wolfiesch/omp-lora/blob/main/mtp/data.py)

No model payload was downloaded, no adapter was merged, and no conversion or MSI/GPU test was performed.

### Provenance caveat: LoRA base revision is still unverified

The OMP exporter and MTP implementation pin their reference Qwen4 files to `849378c8db0d4537b7c6731738147378729d8920`. However, the separate PEFT trainer `train/train.py` exposes `--revision` with a default of `None`; its public training source does not itself prove that the v3 LoRA was trained from that exact immutable revision. The Hugging Face model card identifies `Qwen/Qwen4-35B-A3B` as the base model but does not, in the material inspected here, establish the exact adapter-training commit.

Consequently, do not treat the exporter/MTP reference revision as proof of the LoRA's training-base revision. The adapter's published `adapter_config.json`, repository commit metadata, and training-run metadata still need to be inspected before any faithful reproduction. This provenance gap does not change the conclusion that the published MTP was matched to the merged `v3t-mask` trunk; it limits how precisely we can reconstruct that trunk from public source alone.

## Runtime feasibility addendum (2026-12-09): official OMP path vs MSI constraints

The published OMP-v3 LoRA model card provides a concrete reference launch path for llama.cpp >= b12973:

- Main model: `ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M shards.
- Adapter: `Qwen4-35B-A3B-omp-v3-lora-f16.gguf`, loaded with `--lora`.
- Matched draft: `Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf`, loaded with `-md`.
- Speculative mode: `--spec-type draft-mtp --spec-draft-n-max 3`.
- The same model card lists a separate PEFT Safetensors adapter and documents a BF16 merge path for vLLM; that is not the Strata MTP converter path.

The model card reports the main Q4_K_M repository artifact at approximately 32.9 GB and the LoRA GGUF at 50.2 MB. The OMP MTP repository publishes Q4_K_M, Q8_0 and BF16 variants; the Q4_K_M head is approximately 1.3 GB according to the published artifact information previously reviewed.

### MSI decision

Our current MSI has 16 GB system RAM and a 4 GB RTX 3050. The official OMP Q4_K_M main-model artifact alone exceeds system RAM before runtime overhead, KV cache, MTP, adapter, or OS memory are considered. Therefore, the official matched OMP-v3 launch recipe is **not a viable direct MSI run** with the published Q4_K_M base.

Our existing GSQ-RCO IQ3_XXS model is a separate, smaller quantized trunk and does not restore the matched-training relationship. Loading the OMP MTP beside it would remain a cross-trunk transfer experiment. A smaller draft quantization may reduce draft residency, but it does not solve the main-model memory gap or the trunk mismatch.

### Practical next steps

1. Keep the official OMP-v3 configuration as a reference target for a machine with sufficient memory, not as an MSI execution target.
2. Keep the current MSI GSQ-RCO line focused on a draft trained or validated against that exact GSQ-RCO trunk.
3. If investigating cross-trunk transfer, first complete artifact-level metadata and tensor checks, then perform a small CPU-side structural/loader validation without launching full inference.
4. Do not download the multi-tens-of-GB main model, merge LoRA weights, or start MSI/GPU tests as part of this phase.

### References

- [OMP-v3 LoRA model card and llama.cpp quickstart](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)
- [OMP-v3 MTP GGUF repository](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF)
- [ggml-org Qwen4-35B-A3B GGUF model card and quantization sizes](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

This feasibility assessment is based on published model-card metadata, not on downloading or inspecting the actual weight payloads. Artifact SHA-256, immutable revisions, and binary tensor tables remain outstanding.

## Public artifact metadata checkpoint (2026-12-09)

The Hugging Face file pages expose Xet pointer metadata without downloading the model payloads. This advances the artifact-integrity gate, but does not replace parsing the GGUF/Safetensors headers.

| Artifact | Published size | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf` | 1.29 GB | `c1f90c14b954a746172700ebc79185dbf86e5bc5e32dceca9744a6dd7b4bdfeb` |
| `Qwen4-35B-A3B-omp-v3-lora-f16.gguf` | 50.2 MB | `be8617a284b66a6ffbc9ddb370505af55902d5b25a7fd860abfdbda21024de16` |
| `adapter_model.safetensors` | 76.8 MB | `e90db3faf59d24b3ec7c3433565d5aa57d094ef824d2ad34aafeed8246cf66f4` |

The file pages associate the adapter files with commit `a646771` and the MTP GGUF with commit `54b2d86` (verified commits shown by Hugging Face). The current adapter repository tree shows commit `6505ead`; the MTP repository tree shows `d7d6507`. These short identifiers are recorded as page-visible revision evidence, not substituted for full immutable commit hashes.

### Adapter configuration inspection

The published `adapter_config.json` is visible in the Hugging Face file viewer. It confirms:

- `base_model_name_or_path = Qwen/Qwen4-35B-A3B`
- `revision = null` — the adapter config does **not** pin an immutable base-model revision.
- `peft_type = LORA`, `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.0`
- Target modules cover attention `q_proj/k_proj/v_proj/o_proj`, linear-attention `in_proj_qkv/in_proj_z/out_proj`, and shared-expert `gate_proj/up_proj/down_proj`.
- `task_type = null`; the Hugging Face page itself displays a PEFT task-type configuration warning. This is a metadata/configuration caveat to preserve for any PEFT reproduction, not evidence that the llama.cpp GGUF adapter is invalid.

### What remains unverified

- The SHA-256 values above are publisher-hosted Xet metadata; we have not independently downloaded and recomputed them.
- No GGUF header/tensor table has been parsed. The 32/32 tensor and `hc_*` BF16 statements remain OMP's published export-verification claims.
- No Safetensors header has been parsed; the 31-tensor claim remains source/model-card evidence, not an independent key/shape/dtype audit.
- The adapter's `revision: null` means the exact immutable base commit used for adapter training is not recoverable from `adapter_config.json` alone.
- The actual main Q4_K_M model shards were not downloaded or hashed in this audit.

### Source links

- [MTP Q4_K_M Xet pointer and SHA-256](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF/blob/main/Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf)
- [LoRA GGUF Xet pointer and SHA-256](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora/blob/main/Qwen4-35B-A3B-omp-v3-lora-f16.gguf)
- [PEFT Safetensors Xet pointer and SHA-256](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora/blob/main/adapter_model.safetensors)
- [Adapter configuration](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora/blob/main/adapter_config.json)

No payload was downloaded, no local hash was computed, and no conversion or runtime test was run.


## Binary artifact audit results (2026-12-09)

The three published files were downloaded to the MSI for offline structural inspection. SHA-256 was recomputed locally and matches the published Hugging Face values for all three artifacts:

| Artifact | Local size (bytes) | Tensor entries | SHA-256 |
| --- | ---: | ---: | --- |
| MTP Q4_K_M GGUF | 1,288,912,480 | 32 | `c1f90c14b954a746172700ebc79185dbf86e5bc5e32dceca9744a6dd7b4bdfeb` |
| LoRA F16 GGUF | 50,167,424 | 440 | `be8617a284b66a6ffbc9ddb370505af55902d5b25a7fd860abfdbda21024de16` |
| PEFT adapter Safetensors | 76,800,000 (reported file size) | 500 | `e90db3faf59d24b3ec7c3433565d5aa57d094ef824d2ad34aafeed8246cf66f4` |

The audit artifacts and scripts are committed in the PR branch:

- [Binary audit report](2026-12-09-omp-v3-binary-audit/reports/binary-audit.md)
- [Machine-readable binary inventory](2026-12-09-omp-v3-binary-audit/reports/binary-audit.json)
- [Raw literal-name comparison](2026-12-09-omp-v3-binary-audit/reports/tensor-comparison.md)
- [LoRA semantic mapping analysis](2026-12-09-omp-v3-binary-audit/reports/lora-semantic-mapping.md)

### Important correction: LoRA tensor-count reconciliation

The initial literal-name comparison returned zero common names because PEFT Safetensors and GGUF use different naming conventions. This is not evidence of missing adapter weights.

The Safetensors header contains 250 A/B module pairs across 40 layers: ten attention layers with seven module pairs each, and 30 linear-attention layers with six pairs each. The GGUF contains 220 A/B pairs: the same ten attention layers with seven pairs each, and the 30 linear-attention layers with five pairs each.

The exact 30-pair difference is explained by OMP-v3's explicit post-conversion `tools/lora_adapters.py merge-qkv-gate` step. The generic llama.cpp converter emits separate `attn_qkv` and `attn_gate` LoRA tensors; OMP concatenates the A factors, builds a block-diagonal B factor, and doubles B to compensate for llama.cpp's `alpha/rank` scaling after rank doubles from 16 to 32. The source and pipeline are pinned in [the exporter audit](2026-12-09-omp-v3-binary-audit/reports/lora-exporter-path-audit.md). The published GGUF contains the expected `attn_qkv_gate` pairs and the tensor count is exactly reconciled. A numerical recomputation from raw converter output remains an optional integrity check, not an unresolved explanation.

### MTP GGUF inventory observed

The MTP GGUF contains 32 tensors: 30 tensors under `blk.40.*`, plus `token_embd.weight` and `output.weight`. The block includes Q/K/V/O projections, Q/K norms, routed and shared-expert weights, hyper-connection tensors, QSA indexer tensors, and the `nextn.*` head tensors.

This inventory is consistent with the intended Qwen4 MTP artifact family. However, the current audit script records GGUF metadata field names and types, but not their decoded values. Therefore the exact `general.architecture`, `block_count`, `nextn_predict_layers`, and geometry values have **not** yet been independently verified from the report. The next audit iteration must preserve `field.contents()` values and compare all expected dimensions against the converter before any conversion attempt.

### Updated validation status

**Passed**
- Downloaded the three published artifacts to the MSI.
- Recomputed all three SHA-256 values locally; they match the published values.
- Parsed the GGUF tensor tables: 32 MTP tensors and 440 LoRA tensors.
- Parsed the Safetensors header: 500 adapter tensor entries.
- Confirmed the OMP-v3 post-conversion `merge-qkv-gate` operation from its source and pipeline. It explains all 30 merged linear-attention pairs and the 500-to-440 tensor reduction; direct numerical reconstruction from raw converter output remains an optional integrity check.
- Published audit scripts and reports in this PR branch.

**Still not run / not established**
- Exact GGUF metadata values and complete converter geometry validation.
- Numerical equivalence of fused LoRA A/B tensors.
- Optional value-level inspection of individual MTP RMSNorm vectors (the source-level offset convention is now matched).
- MTP conversion through Strata's packer and its converter tests.
- PEFT LoRA loading or merging in Strata.
- MSI inference, GPU runtime, A/B/A, acceptance, throughput, output parity, memory and thermal measurements.

The MTP head remains a matched drafter for the OMP-v3 adapted trunk, not for the existing GSQ-RCO IQ3_XXS trunk. No inference compatibility or performance claim is made.


### Follow-up source audit (2026-12-09)

Published: [LoRA exporter path audit](reports/lora-exporter-path-audit.md).

- The inspected llama.cpp source revisions are pinned by blob SHA in the addendum. The Qwen4 base-model exporter defines the shared `ATTN_QKV` + `ATTN_GATE` projection, but the generic LoRA converter bypasses its own shared-input merge for `LoraTorchTensor` objects.
- OMP-v3 closes that gap explicitly: its published pipeline runs `convert_lora_to_gguf.py` followed by `merge-qkv-gate`. The OMP utility's source documents and implements the exact rank-32 A concatenation, block-diagonal B construction, and factor-of-two scale correction. The 30-pair discrepancy is therefore resolved structurally and algebraically; raw-input-to-published-output numerical recomputation remains an optional integrity check.
- The MTP GGUF includes three `blk.40.indexer.*` tensors. Strata's GGUF packer does not emit them, but `engine/src/core/mtp.cpp` explicitly documents the drafter attention as dense attention with no indexer state read, and does not list indexer weights as required. Their absence from `dense.bin` is not currently a blocker for this runtime path.
- No Strata packer conversion or MSI runtime validation has been run.


**Correction (2026-12-09):** The previous note that the 30-pair discrepancy was unresolved is superseded. The original OMP-v3 repository's `tools/lora_adapters.py` and `docs/pipeline.md` identify the post-conversion `merge-qkv-gate` step. See [the pinned source-level audit](2026-12-09-omp-v3-binary-audit/reports/lora-exporter-path-audit.md).


### Strata MTP packer contract audit (2026-12-09)

Published: [MTP GGUF to Strata runtime contract](2026-12-09-omp-v3-binary-audit/reports/mtp-gguf-strata-contract.md). A source-level comparison found all tensor families required by `terminal/tools/qwen4_mtp_rt.py` in the published 32-tensor inventory. The packer derives the draft block from `block_count - nextn_predict_layers`; the audited inventory contains `blk.40.*`, but the first audit did not decode metadata values, so the exact arithmetic still needs the read-only preflight in `validate_mtp_gguf.py`.

The GGUF and Safetensors packer routes have intentionally different norm handling: llama.cpp's Qwen4 exporter writes Gemma-style RMSNorm vectors with the `+1.0` correction already applied, and Strata's GGUF route writes them directly. The Safetensors route adds `norm_offset=1.0`. Do not apply the offset twice.

The MTP GGUF contains three QSA indexer tensors, while Strata's GGUF packer does not emit them. This is not currently a blocker for the inspected runtime because `engine/src/core/mtp.cpp` uses dense attention for the drafter, does not read indexer state, and does not require indexer weights. The Safetensors packer has an optional indexer path for completeness.

**Status:** static required-tensor mapping looks complete; metadata preflight, actual `rt/` conversion, packer tests, MSI runtime smoke, and output parity remain pending. No runtime/performance claim is made.


### Mixed native expert-format test added (2026-12-09)

Added `test_native_mixed_q4k_q6k_experts_exact_bytes_and_metadata` to `terminal/tools/test_qwen4_mtp_rt.py`. The fixture uses a valid 256-wide K-quant geometry and injects synthetic raw Q4_K gate/up and Q6_K down tensor blocks into the packer's reader. It checks the native type IDs, `experts.txt` metadata, computed per-expert and total payload sizes, and byte-for-byte preservation of each `[gate | up | down]` expert segment.

The fixture is committed on this PR branch, but it has **not yet been executed**. The relevant `.github/workflows/check.yml` workflow includes the `py-tools` suite, which selects `terminal/tools/test_*.py` and therefore includes this MTP test. The separate `scripts-test.yml` workflow only covers Node intake/reopen scripts and is not the relevant workflow. The Checks run is currently awaiting maintainer approval (`action_required`), so no PASS is claimed. Once approved, the existing Checks workflow should execute this test; no additional workflow is required. A real OMP-v3 conversion and CUDA loader smoke remain separate gates.


## Maintainer alignment checkpoint (2026-12-09): existing GSQ-RCO MTP changes the scope

A review of the current upstream `main` baseline (the PR base commit, `3c18849d1ec6a9d737c05a691b0f339f502da6e5`) surfaced an important point that narrows the value of this experiment:

- Strata already has a native MTP path for the ISTA-DASLab GSQ-RCO Qwen4 builds. In `terminal/strata_control/qwen4_family.py`, the GSQ-RCO build metadata marks `mtp_in_file`; the comments identify `blk.40` in shard 1 as the drafter and specify `terminal/tools/qwen4_mtp_rt.py --gguf <shard1> --out <runtime> --experts native`, followed by the draft vocabulary.
- The same source documents that this drafter is packed from the model's own in-file `blk.40`, with Q4_K expert matrices and an approximately 576 MiB runtime footprint. It is not the OMP-v3 sidecar.
- The upstream community benchmark/report and setup path therefore already provide a native MTP route for the existing GSQ-RCO family. The OMP-v3 head is not required to turn on that existing capability.

**Implication:** this PR should not be presented as fixing a missing MTP feature in Strata or as a prerequisite for using the GSQ-RCO model's own drafter. Its remaining research question is narrower: whether Strata should support/validate an *external, separately trained OMP-v3 MTP head* as an optional drafter, and whether such a head has any value when transferred to a different trunk. OMP's published MTP was matched to its OMP-v3 LoRA-adapted trunk; our GSQ-RCO trunk is not that matched target. Any test against GSQ-RCO remains a cross-trunk transfer probe.

### Current evidence and gates (supersedes earlier status wording above)

- Published GGUF metadata/tensor preflight: PASS on MSI; the read-only preflight derived trunk block 40 from `block_count=41` and `nextn_predict_layers=1`, and checked the expected Qwen4 MTP metadata and tensor inventory.
- Existing `test_qwen4_mtp_rt.py` suite: 3/3 PASS on MSI for the pre-existing synthetic Q8_0 fixtures.
- Mixed Q4_K gate/up + Q6_K down native fixture: committed, statically reviewed, **not executed**.
- GitHub Actions on PR #8891 are currently gated by `action_required`; the latest observed Checks, Docs, and Title area runs have empty job lists. This is an approval gate, not a test failure. No CI pass is claimed. Check the live PR Checks tab for the current run IDs.
- **CI routing clarification (2026-12-09):** the earlier statement that the Python MTP test was not covered by the active PR checks was incorrect. `.github/workflows/check.yml` is triggered by changes under `terminal/tools/**` and includes a `Python terminal/tools/` matrix job running `python tools/check --only py-tools`. `tools/check` defines `py-tools` as `pytest terminal/tools/test_*.py`, which includes `terminal/tools/test_qwen4_mtp_rt.py`. The separate `scripts-test.yml` workflow is indeed limited to the Node intake/reopen scripts, but it is not the relevant test workflow here. Once the maintainer approves the pending PR Actions runs, the Checks workflow should execute the new mixed-format fixture as part of the Python tools suite; no additional workflow is needed for this test.
- Real OMP-v3 conversion, runtime loading, GPU memory, output parity, acceptance and performance: not run.

### Questions for the Strata maintainer

Before spending more effort on conversion or proposing runtime changes, we would like to confirm whether this direction is useful to the project:

1. Is optional support for an external OMP-v3 MTP sidecar (including its native Q4_K/Q6_K expert payload) aligned with Strata's roadmap or of interest to you?
2. Would a cross-trunk experiment against ISTA GSQ-RCO be useful research, given that the OMP-v3 drafter was trained against a different, LoRA-adapted trunk?
3. Or would you prefer that we stop/park this branch and focus exclusively on validating and documenting the existing in-file GSQ-RCO MTP path?

Our intended approach is conservative and additive: no change to Strata defaults, no replacement of the existing in-file drafter, no engine/runtime modification without maintainer agreement, and no MSI inference until the binary/packer test gates are complete. If the external-head direction is not useful, we will not pursue it further.

### Upstream references checked

- [Qwen4 family and GSQ-RCO in-file MTP setup](https://github.com/Niko1221/Strata/blob/main/terminal/strata_control/qwen4_family.py)
- [Qwen4 MTP runtime packer](https://github.com/Niko1221/Strata/blob/main/terminal/tools/qwen4_mtp_rt.py)
- [GSQ-RCO community benchmark report](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/README.md)

No new runtime conversion or MSI inference was performed for this checkpoint.


### CI coverage correction (2026-12-09)

The relevant PR CI path has now been checked directly rather than inferred from `scripts-test.yml`:

- `.github/workflows/check.yml` has a `pull_request.paths` entry for `terminal/tools/**`; this PR changes `terminal/tools/test_qwen4_mtp_rt.py`, so it matches the trigger.
- The workflow's Linux and Windows matrices both contain a `Python terminal/tools/` job, and macOS also has the same job as non-blocking/continue-on-error.
- Each job installs the pinned terminal requirements and runs `python tools/check --only py-tools`.
- `tools/check` defines `py-tools` as `pytest terminal/tools/test_*.py`; therefore the new `test_qwen4_mtp_rt.py` fixture is in the test selection.
- The PR's Checks workflow run is currently `action_required`, with no jobs started. The correct next step is maintainer approval of the existing run, not adding another workflow.

This corrects the earlier note that implied no current workflow covered the Python test. No test execution or PASS is claimed until the Checks workflow actually runs.


## Active external-sidecar implementation context: PR #8860 (2026-12-09)

A further upstream review found that the external-sidecar plumbing is already proposed in the active consolidated PR **[#8860](https://github.com/Niko1221/Strata/pull/8860)**, rather than being absent from the project roadmap:

- The original user request is tracked in [issue #8644](https://github.com/Niko1221/Strata/issues/8644): allow users to select an updated/custom Qwen4 MTP source between releases. PR #8737, which carried the opt-in implementation, was closed as superseded by [#8860](https://github.com/Niko1221/Strata/pull/8860). The #8860 branch is `zacharyblasczyk/Strata` at `28fc7978f6be232c9d62e342c4641b941eeaccdb`, based on upstream `main` `3c18849d1ec6a9d737c05a691b0f339f502da6e5`. It is open and not merged.
- On that branch, `terminal/strata_control/qwen4_family.py` defines `--mtp-sidecar` / `STRATA_QWEN4_MTP_SIDECAR`, accepts `rt`, `gguf`, `safetensors`, and `.strata` inputs, and validates standalone GGUF magic.
- The GGUF path is explicitly packed with `tools/qwen4_mtp_rt.py --gguf <path> --out <runtime> --experts native`; the Safetensors path uses `--experts q8_0`. The runtime folder is kept separate as `mtp-rt-sidecar`, and the selected sidecar is protected from automatic refresh.
- The branch's `docs/QWEN4_35B.md` describes this as an opt-in, between-release path. This is proposed branch functionality, not a claim that the current `main` or released package already contains the override.

**Impact on our proposal:** the useful contribution from #8891 is now more specifically an artifact/packer compatibility validation for the OMP-v3 GGUF against the external-GGUF-sidecar route already proposed in #8860. The existing #8860 sidecar tests cover selection/validation/refresh protection; our mixed Q4_K/Q6_K fixture addresses a separate gap in the native GGUF packer's byte layout and metadata for this exact OMP artifact format. We should avoid duplicating the sidecar CLI/config/refresh implementation. If the maintainers want this work, the natural integration target is the #8860 sidecar path (or a follow-up based on it), with our Q4_K/Q6_K test and OMP-specific evidence added as a focused validation layer.

**Maintainer question refined:** would the maintainers like us to validate the OMP-v3 artifact specifically against the proposed #8860 `--mtp-sidecar` GGUF path, and provide a test/evidence commit for that stack, or should we keep #8891 documentation-only until #8860 lands?

### Upstream implementation references

- [#8860 consolidated stack](https://github.com/Niko1221/Strata/pull/8860)
- [#8860 branch: qwen4_family.py sidecar validation and pack arguments](https://github.com/zacharyblasczyk/Strata/blob/28fc7978f6be232c9d62e342c4641b941eeaccdb/terminal/strata_control/qwen4_family.py)
- [#8860 branch: drafter refresh protection](https://github.com/zacharyblasczyk/Strata/blob/28fc7978f6be232c9d62e342c4641b941eeaccdb/terminal/strata_control/drafter_source.py)
- [#8860 branch: explicit sidecar documentation](https://github.com/zacharyblasczyk/Strata/blob/28fc7978f6be232c9d62e342c4641b941eeaccdb/docs/QWEN4_35B.md)

No code from #8860 has been copied into this PR, and no new runtime test or MSI inference was performed.


**Roadmap signal:** issue #8644 and the active #8860 stack are evidence that user-selectable MTP sidecars are already within the project's current work. That makes an artifact-specific OMP-v3 compatibility test plausibly aligned with the direction underway. It is not yet a maintainer endorsement: no maintainer response to our alignment question on #8891 has been observed.
