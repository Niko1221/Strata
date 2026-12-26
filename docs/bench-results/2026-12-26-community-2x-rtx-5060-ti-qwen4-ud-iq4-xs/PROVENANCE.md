# Provenance summary

Full provenance is embedded in the artifacts themselves; this file indexes it. Host/user names,
local addresses, container names, and credentials are absent or placeholder-ised from this package;
container-internal paths (`/data/...`, `/models`, `/opt/strata/...`) are retained because they are
not personal. The measurement API key was read in-container at run time for authorization only and
is not recorded anywhere in this package.

| Item | Value | Where recorded |
|---|---|---|
| Measurement date | 2026-12-26 (UTC); standard-v1 run 18:51:29Z; custom-suite control ~19:43Z; tuning window 19:44–21:12Z | `standard-v1/results.json` run block; file capture times; `README.md` |
| Hardware | 2x RTX 5060 Ti 16 GB (GB206/sm_120, layer split); i9-10900X (20T); 125.5 GiB RAM; Fedora 45 host; Ubuntu 24.04.5 container base; driver 620.85.02-open; CUDA 13.5; Docker 29.10.2 | `README.md`; `standard-v1/results.json` hardware/software blocks |
| Strata | v0.2.44; image digest `sha256:c6a2b2c6eb7f17d853a7995134919591e33f4783f224986b9dd2ad866462cc47` (ID `67a2e3682fd1…`, created 2026-12-25T19:26:03Z); terminal 0.1.96 @ `464a7bde8c67caf98a65a971fa8bc9856720941c` | `README.md`; `standard-v1/results.json` software block |
| Engine | q4_lite 0.1.94-linux-x86_64-cuda-cuda13, baked in image; manifest `c6c4f8305247f90436a0f0b42602fc28cce83ae39b1145300ccbbab438cdfc28`; binary `fbff104dc36a5ece8938d7c01e108792b8e499ce87f5931c6039d3ca849a1b67` (465,187,256 B) | `README.md`; mission evidence (image tarball extraction + live container, hash-verified) |
| Engine selection | resolver-selected baked engine; **no persistent CLI pin** (release writes none while the engine is newest); `STRATA_NO_AUTO_UPDATE=1` | `README.md`; `LIMITATIONS.md` |
| Model | `qwen4-35b-a3b-ud-iq4_xs` UD-IQ4_XS; `trunk40-UD-IQ4_XS.gguf` `2d1d1cd5…fe7f7` (19,922,402,432 B) + expert profile; source `unsloth/Qwen4-35B-A3B-GGUF` @ `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` (shards `9ac1d6d2…`/`419b9385…`/`db3ccef7…`) | `standard-v1/results.json` model block; `README.md` |
| Serving config | ctx 524288; KV int8; kv-resident 32768; prefill 4096; spec 2; conversation-cache 32000 MiB; expert-cache auto; vram-reserve 512 MiB; layer-split auto; vision; trim-stage-weights; parallel 1 | `README.md` (exact command line); `standard-v1/config.json` (context, slots, server defaults) |
| Config anchors | docker.json `71213647caaa9d4f436f104b6a14d74894769a4fa6ffb8c1ea839d6820f31851`; docker.choices.json `5e5e711a8fe26495715b6a43dd75d28ac161a9f38c205a61ac2f139777f396ec` | `README.md` |
| Standard-v1 protocol | `strata-qwen38-thinking-v1-draft.1` (DRAFT), corpus `e75eff8b9feea04f745520b392c4c17d97aefc1ba185e222aa6740efa8f68407`; run `20261226T185129Z-670c73e8` (complete, 67.7 s) | `standard-v1/results.json` protocol/run blocks; `standard-v1/provenance/` |
| Standard-v1 sampling | server defaults: T=1.0, top_p 0.95, top_k 20, min_p 0.0, reasoning effort xhigh, thinking on; per-stage frozen-corpus caps: warmup 128 / performance 512 / quality 2,048 (all performance completions 100% reasoning tokens; none exceeded its cap) | `standard-v1/config.json`; `standard-v1/README.md`; `standard-v1/outputs.jsonl` (per-request); `standard-v1/results.json` request records |
| Chat template | `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78` | `standard-v1/provenance/chat_template.jinja` + manifest |
| Custom suite | frozen v2 script `24b9ef4dbab8f73b58882b414a48a577c119d123290857921cd4292f43b7c3e5` (**sanitized copy** in `custom-suite/qwen4-bench-suite.py`: one docstring line placeholder-ised; all workload logic unchanged); temperature 0; control v1 `9f7086ca…d3c0`, v2 `ce87185a…90a7` | `custom-suite/`; `MANIFEST.sha256` |
| Tuning tooling | candidate runner `9ddda2b54d5f50758e542ef1278ba0d621aafeb0769170a79cba8e2ac842dc72` (orchestration script retained in the contributor's evidence workspace, not in this PR); C4 probe `4220039b83784c42ee531ad4159d90d64d6634411f82174d4acf85fa9de183a6`; C6 probe `4eb7ae437f718757dc3fd6d122632fd258af385c77b607a60cf272769ad4ab75` (**sanitized copy** in `tuning/probe-c6.sh`: default container name + one comment replaced; measurement logic unchanged) | `tuning/`; `REPRODUCE.md` |
| C4 confirmation | control cold 6,252.6 vs prefill-8192 cold 6,623.5 tok/s (trial 0); trials 1–2 prefix-cache hits (176–177 tok/s) | `tuning/c4-confirmation.txt`; `tuning/probe-{control,c4}-long.jsonl` |
| Cache state | Track A: template-prefix reuse only, expert cache warm, 1 pre-run request; Track B: per-trial `cache_n` recorded (P-MED trial 1 reuse; P-LONG cold); Track C: per-cycle cold control | `standard-v1/README.md`; `custom-suite/*.jsonl`; `tuning/` |
| Original evidence | preserved separately in the contributor's mission workspace under hash-verified manifests (Gates 2–4 manifest `65c6bcc8…`, 67/67; re-verified 2026-12-26); this package is the sanitized benchmark-only derivative | mission workspace (internal) |