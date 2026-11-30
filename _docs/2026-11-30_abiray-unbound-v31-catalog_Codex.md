# Abiray Unbound v3.1 GGUF catalog entry

## Overview

Added the four GGUFs in `Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF` as first-class builds of the Inkling-2-Mini family. They can now be selected and downloaded from `strata launch`, the Terminal menu and the desktop Models screen as `Unbound-v3.1-IQ3_S`, `Unbound-v3.1-IQ3_XXS`, `Unbound-v3.1-Q2_K_XL` and `Unbound-v3.1-IQ2_S`, in that order, between the existing `GSQ-RCO-IQ3_S` and `UD-Q4_K_XL` rows.

## Background / requirements

The user asked to support the model at `https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF` and chose catalog integration over a standalone launcher or local-import-only instructions. The repository already supports the `inkling2_loop` architecture and one ISTA-DASLab GSQ-RCO GGUF; this repository is a hybrid of the same ISTA experts with nokeepai's Unbound v3.1 attention matrices.

## Assumptions / decisions

- **No engine change.** The published GGUF headers report `inkling2_loop`, 704 tensors (120 Q8_0 attention, 57 BF16, 346 F32, one Q5_K/IQ4_XS), which is already recognised by `strata-inkling`. The change is catalog/planner/UI data only.
- **Pin one commit**, `ec6c4d96f7c95951520558c7589ddf89df061d1f` (2026-11-30 07:53 UTC, "v3.1 unbound GSQ-RCO upload"). The current repository HEAD `ab6eb916...` only changes README.md, so the weights are unchanged. Sizes and SHA-256 are the Hugging Face LFS OIDs at that commit. The archived `v3` files in the same repository are deliberately not offered; the user can still import them as custom local GGUFs.
- **Planner figures from headers, not guesses.** GGUF v3 headers were read over HTTP range requests (element type is stored before the uint64 array count). Expert element counts and byte sizes were derived from the tensor descriptors using the ggml type enum in `engine/third_party/strata-llama/ggml/include/ggml.h`. `dense_gb`/`dense_gb_q8` reuse the shared GGUF trunk numbers because no engine run has measured these files.
- **Quality is not claimed.** The earlier fqoir OpenUncensored hybrid produced incorrect text on the native path in the 0.8.12 record. No download, GPU load or generation was attempted for these four files. `releaseQualified=false` stays.
- **Supply chain.** Hugging Face's ProtectAI scanner reports `PAIT-GGUF-100` on these GGUFs (a GGUF template/SSTI rule also reported on the repository's projector, DSpark file and on existing Unsloth/ISTA Inkling files). The bytes are pinned by exact size and SHA-256; no new execution path was added for the embedded chat template. The finding is recorded here rather than in user-facing docs.

## Changed files

- `terminal/strata_control/inkling_fit.py` — four `BUILDS` rows (file/size/expert bytes/types), `OFFERED_GGUF_ORDER`, overview text.
- `terminal/strata_control/inkling_family.py` — `UNBOUND_REPO`, `UNBOUND_COMMIT`, `UNBOUND_FILES`, `UNBOUND_DSPARK_PIN`, `UNBOUND_BUILD_FILES`, credits, about text, `FILES`, `pins_for`, `UNBOUND_SOURCE_ENV`, `unbound_sources()`, `unbound_build_for_file()`, `sources_for()` routing.
- `terminal/data/inkling-sources.json` — empty `unbound_sources` mirror list.
- `terminal/setup.py` — `INKLING_COMMUNITY_SOURCES['unbound']`.
- `terminal/strata_control/models.py` — local import maps published Abiray filenames to the new builds.
- `app/host/src/lib/native-catalog.ts` — display order, case-insensitive rank lookup, `Unbound` edition and version label.
- `docs/MODELS.md` — new subsection with sizes, launch command and quality caveat.
- `terminal/tests/terminal/test_inkling_lineup.py`, `terminal/tests/terminal/test_inkling_fit.py`, `app/host/tests/inkling-lineup.test.mjs` — updated lineups and new pin/planner/import checks.

## Implementation details

Build sizes / SHAs:

| Build | Bytes | SHA-256 |
| --- | ---: | --- |
| IQ3_S | 11,635,624,096 | `777066c24b4a97701d3db1fd06e1555613c7ff59a7948023bfea157de04ca8f1` |
| IQ3_XXS | 10,871,212,192 | `d925488bb726bb51b9c4c927e2a4842609184361e2dc8baca3d78f701677e1bd` |
| Q2_K_XL | 10,074,949,792 | `f168002f20763785fe0b2f4d1b864b674204d2528acaaa7335c75f41d48cde60` |
| IQ2_S | 9,275,328,160 | `553cc90328e38cfa87d902d8b4a7473025b120726f91d9a23a101a71a5cf0a6e` |

Planner `bodies_gb`: 9.52 / 8.76 / 7.96 / 7.24 for IQ3_S / IQ3_XXS / Q2_K_XL / IQ2_S. Expert element distributions sum to 24.46e9 in each file. The IQ3_S distribution is identical to the pinned ISTA-DASLab IQ3_S file, consistent with the publisher's claim that the experts are bit-exact. The BF16 projector is byte-identical to the already pinned `GSQ_MMPROJ_FILE`; the DSpark drafter gets a second accepted pin but is never downloaded (DFlash 2 remains the only drafter).

## Commands run

- `webfetch` of the Hugging Face model page, `/api/models/...`, `/tree/main?recursive=true&expand=true` and `/commits/main` (primary source, read 2026-11-30).
- HTTP range reads with `C:/Users/downl/AppData/Local/Temp/opencode/gguf_header.py` (temporary probe, outside the workspace) for the four v3.1 GGUF headers.
- `py -3 -I terminal/tests/terminal/test_inkling_lineup.py`; `py -3 -m pytest terminal/tests/terminal/test_inkling_lineup.py -q`, `...test_inkling_fit.py -q`, `...test_custom_models_0223.py terminal/serve/test_inkling_formats.py -q` with `PYTHONIOENCODING=utf-8`.
- `node --test app/host/tests/inkling-lineup.test.mjs`.
- `py -3 terminal/setup.py --help` to confirm the four `--model` choices are registered.

## Test / verification results

- `test_inkling_lineup.py`: 53 passed, 2 failed. Both failures reproduce at HEAD: `setup.inkling_find_local_dspark` still exists, and README no longer contains `<b>Inkling 2 Mini</b>`.
- `test_inkling_fit.py`: 11 passed, 1 failed. The failure passes a `str` to `pictures.family_of`, which expects a `Path`; it reproduces at HEAD.
- `test_custom_models_0223.py` + `test_inkling_formats.py`: 52 passed.
- `app/host/tests/inkling-lineup.test.mjs`: 6 passed, 1 failed. The failure is the pre-existing `DSpark Block-8 is Inkling` wording in `app/host/server/native-control.mjs`, present at HEAD.
- Terminal mock installs for all nine offered builds pass, including the four new ones; download counts, run-config args, pinned sources and model IDs are correct.
- Not run: real download of any 9–12 GB file, GPU load, generation quality, full-window inference, Windows installer rebuild. These remain unqualified.

## Residual risks

- No inference measurement exists for these files; native Strata text quality may differ from llama.cpp, as recorded for the earlier fqoir hybrid. The llama.cpp launcher path remains the safer option if answers look wrong.
- `dense_gb`/`dense_gb_q8` are shared estimates; a real load may place a different amount of trunk weights on the card.
- If the publisher re-uploads the weights under a new commit, this catalog keeps serving the pinned bytes until updated deliberately.
- The ProtectAI GGUF template finding was not independently triaged beyond registry metadata; treat embedded templates in downloaded third-party GGUFs as untrusted.

## Next recommended actions

1. Download IQ3_S at the pinned commit and verify its SHA-256, then run a short chat and an arithmetic/repetition check on the target GPU, plus a picture check with the BF16 projector.
2. If the native path answers correctly, record the measurements in `docs/HAKUA_RELEASE.md` and remove the "not quality-qualified" note from `docs/MODELS.md`; if not, document the llama.cpp launcher path as the supported one.
3. Re-run the wider app/Control suites; fix the three pre-existing failures listed above only under a separate change so this catalog entry stays isolated.
