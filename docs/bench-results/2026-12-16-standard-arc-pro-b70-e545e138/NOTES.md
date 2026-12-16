# Notes on this run (track: custom)

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261216T025753Z-e545e138`, status complete, 21/21 required requests,
sanity 10/12. One run, all scheduled outcomes kept; no repetition was made or left out. The optional concurrency stage was not
selected. A freshly loaded engine started by the runner answered the requests (0 requests before the run; 1 min 50 s / 110.672 s
from warm-up to the last sanity request).

## Hardware and software the runner could not read

The runner's Windows probes do not recognise an Intel GPU or a SYCL runtime, so `results.json` has `hardware.gpus: []`,
`software.drivers: null` and `software.runtime: null` (the nulls have reasons in `missing`). The facts below were read on the
machine and from the engine log / `engine-component.json`:

- GPU: Intel(R) Arc(TM) Pro B70 Graphics (PCI `8086:e223`), 32 GB dedicated, 32,558 MiB reported total VRAM; engine 0.1.81
  reported 4,810 MiB free VRAM with everything loaded (expert cache 10,240 slots = 19.92 GiB of VRAM, draft head 948 MiB,
  vision reader 1062 MiB). Power limit: not reported.
- Driver stack: Windows graphics driver 32.0.101.9175; Level Zero driver `ze_intel_gpu64.dll` 1.17.39894.6; System32
  `ze_loader.dll` 1.2.3 with `LevelZeroLoaderPath` pointing at a 1.35 loader (the combination this PC runs the engine on).
- Engine startup probe: 6.7 GB/s host-to-device (best of 6.6 / 6.7 / 6.6 / 6.6); CPU runs the expert kernels on AVX2 (the
  i9-9900 has no AVX-512 VNNI); 7 CPU workers on one logical processor per physical core, host on logical processor 0.
- CPU: Intel(R) Core(TM) i9-9900 CPU @ 3.10GHz, 8 cores / 16 threads. RAM: 63.8 GiB (64 GB), DDR4 in a Dell XPS 8930.
- Storage of the model files: F: is a Samsung PSSD T5 EVO (USB SSD, exFAT). The runner's storage list also names the other
  attached USB SSD, a Samsung PSSD T7.
- OS: Windows 11 Home 10.0.26300. Runtime: SYCL / Intel oneAPI (engine package `release-0.1.81-sycl-win`, AOT `bmg-g31`,
  `strata_on_main` / `strata_vision` features, `min_runtime` 0.1.81).
- Runner: Strata Terminal release 0.1.77, commit `c6957016d3345de2c4e1c8121cbf5f11dc6e0250` (`build_kind: release`). The
  engine is the official Intel Windows SYCL 0.1.81 package from Strata v0.2.32, installed outside the Terminal's managed
  engine folder; the report's `strata_commit` is the Terminal release's COMMIT, not a source build.

## Model and why the track is "custom"

- Quantization: `ukisai/Swift-Qwen4-35B-A3B-GGUF`, revision `660ec6cb76afef682697c24d03c331ee2d9c0d05` (last modified
  2026-12-11T19:35:38Z). Source model: `ukisai/Swift-Qwen4-35B-A3B`, revision
  `b4be5d497ee6c2ac6312aa32f88fdfead364422e` (a fine-tune of Qwen4-35B-A3B, Apache-2.0). Files and SHA-256s are in
  `results.json`; sizes were also checked against the repo: 24,719,106,016 B and 11,520,258,240 B (Q4_K_XL shards),
  902,822,016 B (mmproj, not used by this benchmark).
- The pack is not a release `.strata` tier: `qwen4_split_gguf.py` produced `swift-trunk40.gguf` (1021 tensors, 320 splits)
  and `iq_pack --compat-bf16` produced the 901-tensor pack (252 native, 302 rounded, arena 0.75 GiB). The expert profile
  `expert-profile-40x256.bin` and the MTP runtime `qwen4-rt-1207` (native Q8_0/Q8_0, 948 MiB) are reused from the base
  Qwen4 setup (the Swift repo carries the same 1207 MTP head).
- Tokenizer: files match the base Qwen4 pack except `tokenizer.json`'s pre-tokenizer label, changed from `qwen4` to `qwen35`
  (same regex; the older local server only knew `qwen35`). `chat_template.jinja` is the working Qwen4 template (the GGUF's
  copy uses `{% generation %}` tags the installed jinja2 cannot parse); the effective template is attached as
  `provenance/chat_template.jinja`. `--tokenizer-revision` names the base Qwen4 tokenizer revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8` (`Qwen/Qwen4-35B-A3B`); the pre-label edit is the one difference.
- Effective engine arguments are in `config.json`: split pack, `--native swift-trunk40.gguf`,
  `--ple-gguf ...-00002-of-00002.gguf`, `--expert-profile expert-profile-40x256.bin`, `--expert-cache auto`,
  `--stream-experts`, `--prefill 4096`, `--vram-reserve-mib 512`, `--mtp qwen4-rt-1207`, `--spec 4`, `--spec-min-p 0.5`,
  `--max-context 262144`, `--kv int8`, `--kv-resident 32768`, `--conversation-cache-mib 4096`,
  `--conversation-spill-mib 0`, `--mtp-q4 proj`, `--mtp-hnorm stream`, `--vision`; env `STRATA_STAGER_THREADS=12`,
  `STRATA_ATTN_BATCH=128`, `STRATA_VERIFY_DEVICE_PLAN=1`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`, `ZES_ENABLE_SYSMAN=1`.
- The engine guard and the local monitor wrapper were stopped for the run; the runner started the unmodified Terminal 0.1.77
  `serve --profile` on loopback and stopped it afterwards. The capture proxy on 8081 was idle and not used.
- Vision was enabled (local GPU SYCL reader; loaded in 3.0 s, warmed up at 2025 image tokens in 1.5 s) but the standard
  workload sends no images.

## Measurement notes and limitations

- All 9 performance requests and the warm-up reached the 512/128-token cap while still reasoning (`finish_reason: length`);
  their total times are times to the cap, not to a finished answer. First-answer latency is available for only one 4K and one
  16K repetition (n=1), and not for the short case.
- Measured prompt lengths were 4,064 tokens (frozen target 4,093; -0.71 %) for prompt-4k and 16,358 tokens (frozen target
  16,387; -0.18 %) for prompt-16k, within the protocol's 2 % tolerance. Every request reported 0 cached tokens; the engine
  log shows 0 reused tokens on every line, so the shared template prefix did not produce cache hits in this run either.
- Sanity failures (no request failed; 12/12 completed):
  - I2: the final answer was the correct array `[-4, 1, 2, 9]` wrapped in a Markdown `json` fenced code block; the
    protocol's strict parser rejects fences.
  - R4: the final answer was the correct object `{"north": "N-124", "south": "S-875"}` wrapped in a Markdown `json` fenced
    code block; the protocol's strict parser rejects fences.
  - I1, I3, I4, R1, R2, R3 and all four tool calls (T1–T4) passed.
- One run only, one machine, no optional concurrency stage (server capacity is 1 slot). This is a draft-protocol, custom-track
  measurement of a Qwen4-35B-A3B fine-tune under the draft profile's sampling settings; the protocol's profile field is still
  the draft's `qwen3.8-flash-next-thinking` name, and the result is not an approved-manifest entry.
- Redaction: local drive paths in `engine.log` and the profile/`--out` paths in `results.json`'s `run.command` were replaced by
  `<data>`, `<strata>` and `<out>`; the `engine_log` artifact hash in `results.json` and `SHA256SUMS` were computed after
  redaction. All model, prompt and response evidence is the runner's output, except the reporter-added hardware lines in
  `README.md` and this file.
