# Run-configuration comparison (sanitized)

Both arms: same machine, same day, same container image, same model files, same sampling, same context;
**single-variable delta at the run-config level: the `qwen4_mtp` key.** The engine drafter configuration
changes accordingly (documented below). Sampling and template were identical in both arms (R2
`results.json` configuration blocks; template sha256 `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`
in both).

## Run configs (SHA-256 of the installed run-config JSON)

| Arm | Run config SHA-256 | Delta |
|---|---|---|
| Baseline | `ac23eacd3c5a3b81cf867ec64ccb083f83b9246a2020b5ad59d379db9ed584b5` | no `qwen4_mtp` key (pre-M020 / M015-identical production config) |
| Tuned | `eabe079809ffca28cef5158951c5a21cd506bc38e9226202a14af943dac0bac5` | baseline + `"qwen4_mtp": "<mtp-rt-dir>"` |

The tuned config hash equals the production install config hash recorded in the pre-run snapshot
(`00-config-hash.txt`: `eabe0798…bac5`), i.e. the tuned arm ran the production configuration plus the MTP
sidecar key.

## Engine start commands (verbatim from the engine logs; paths are container-internal)

Baseline (2026-12-26T02:56:49Z):
```
/opt/strata/components/shapes/q4_lite/engine/0.1.94-linux-x86_64-hip-rx6000/strata --serve \
  --pack <pack-dir>/qwen4-35b-a3b-ud-iq4_xs \
  --native <prepared>/UD-IQ4_XS/trunk40-UD-IQ4_XS.gguf \
  --native-dense-gguf <prepared>/UD-IQ4_XS/trunk40-UD-IQ4_XS.gguf \
  --ple-gguf <ple-gguf> --expert-profile <prepared>/UD-IQ4_XS/expert-profile-40x256.bin \
  --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision \
  --max-context 524288 --kv-resident 32768 --conversation-cache-mib 9472
```
(no `--mtp`; engine reports suffix drafting only — `--spec 2` per the run-config drafter settings; no
"draft layer loaded" line in the log)

Tuned (2026-12-26T03:07:56Z): identical command **plus**:
```
  --mtp <mtp-rt-dir> --spec 3 --spec-min-p 0.5
```
Log: `strata mtp: draft layer loaded (native Q8_0/Q8_0), 926 MiB of VRAM (experts 816, dense 66), files read in 0.46 s (1913 MiB/s)`.
One benign warning: `strata mtp: cannot open <mtp-rt-dir>/draft_vocab.bin` — the MTP draft layer loads
without a separate draft vocab; loading completed successfully.

## MTP runtime pack (tuned arm only)

`<mtp-rt-dir>` (M019-generated; manifest 6/6 verified in-window):

| File | SHA-256 |
|---|---|
| `dense.bin` | `5c081e3d658b60df8e83ace9aefa2c83dda746a35bb485d2d1b881edfe662e7e` |
| `dense.txt` | `db53b6db9698cf1eaa6ea325860137137fda35af351dfa9fa4e78b76ed45fa40` |
| `experts.bin` | `26b132ed7fb80fd1e1ce3234fdd5963ad2034a3dd9f31a156bc8c8aee1ec9a95` |
| `experts.txt` | `8765f26a2b1733859fac05904299c432a715c48b655ab78bb5e796bd071cb253` |

## Model (both arms)

- `qwen4-35b-a3b-ud-iq4_xs`, quantization `UD-IQ4_XS`
- `trunk40-UD-IQ4_XS.gguf` — SHA-256 `2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7`
- Source: `unsloth/Qwen4-35B-A3B-GGUF` rev `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` (SHA256SUMS.downloaded 3/3 OK, re-verified in-window)

## Shared settings (identical both arms)

- Context `524288`; KV `int8`; `--kv-resident 32768`; `--prefill 4096`; `--vram-reserve-mib 512`;
  `--expert-cache auto`; `--vision`; `--conversation-cache-mib 9472`
- Sampling (R2 config blocks): temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0,
  repetition_penalty 1.0, reasoning_effort `xhigh`; thinking enabled
- R2 standard suite: `strata bench run --suite standard-v1` (draft protocol `strata-qwen38-thinking-v1-draft.1`,
  corpus SHA-256 `e75eff8b9feea04f745520b392c4c17d97aefc1ba185e222aa6740efa8f68407`), fresh benchmark data
  directory (cold cache at run start)

## Note on the drafter delta

The run-config delta is the single `qwen4_mtp` key. Enabling it changes the engine drafter settings
(`--spec 2` suffix drafting → `--mtp <rt> --spec 3 --spec-min-p 0.5`); that engine-side change is the
consequence of the configuration delta, not a second independent variable. Every changed setting is listed
above, per the community guide's comparison requirement.