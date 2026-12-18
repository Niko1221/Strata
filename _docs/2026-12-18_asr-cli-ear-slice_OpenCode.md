# ASR CLI ("ears" slice): strata asr

- Date: 2026-12-18
- Agent: OpenCode (SubQ Savant 1.4 Free)
- Worktree: C:\Users\downl\Documents\ChatGPT\Strata\.worktrees\hakua-0127-release (feat/voice-multimodal, speech.cpp 0.19.0 pin 03151f6db)

## Overview

Added `strata asr FILE`: the first recognition ("ears") slice in Control, mirroring the existing `strata tts`.
It transcribes one local WAVE file with the offline speech.cpp CLI on the CPU and prints the text.

## Background and requirements

- The 0.19.0 pin already ships `asr` beside `tts` in speech.exe (speech-source.json, commit c659394d7).
- Requirements: model by path (default `$STRATA_ASR_MODEL`, else catalog name `haas-ja-v1.0`); verify speech.exe
  against the same SHA-256 as tts.py without duplicating it; `transcribe(wav_path, model=None, language=None) -> str`;
  tests for the happy path, a missing wav and a hash mismatch; document the command; opt-in, default-identical.

## Pre-implementation gate

- PC-wide AGENTS.md: read.
- Project AGENTS.md: read (system context).
- `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md`: **missing** (the Downloads intake copy is also absent, and
  `C:\Users\downl\_docs\prompts` does not exist). Recorded as a blocker and continued under the remaining
  applicable rules (SOP-Implementation-Start-Gate read; project and PC-wide baselines).
- SOPs/skills applied: Implementation Start Gate; the opencode/report skills do not match this task.

## Assumptions and decisions

- `asr.py` reuses `tts._binary()`: the bundle locator and its SHA-256 check stay in one place, so the pin is
  never duplicated. `tts.SHA256` remains the single constant.
- `speech asr` exit code 3 means the text is complete but the model was cut short; it is accepted, other codes raise.
- `--device cpu --threads 4 --format text` mirror tts and keep the stdout contract.
- A directory given as the model picks its one `.gguf`; zero or several is a sentence, not a guess.

## Changed files

- `terminal/strata_cli/asr.py` (new): `transcribe()`, `model_name()`, `run()`, `add_parser()`.
- `terminal/strata_cli/cli.py`: registers `asr` in the parser and dispatches it (2 small hunks).
- `terminal/tests/terminal/test_asr.py` (new): 9 tests; fake speech.exe in a temporary bundle tree,
  `subprocess.run` faked; covers happy path, exit 3, failure, language pass-through and validation, missing/foreign
  wav, changed speech.exe, model precedence (flag, env, catalog, models folder), CLI success and failure sentences.
- `docs/TERMINAL.md`: one short paragraph with `strata asr` examples, before the stdlib/monitor note.
- `_docs/2026-12-18_asr-cli-ear-slice_OpenCode.md` (this log, untracked).

## Commands run

```sh
C:\Users\downl\AppData\Local\Programs\Python\Python312\python.exe -B -m pytest terminal/tests/terminal/test_asr.py -q
C:\Users\downl\AppData\Local\Programs\Python\Python312\python.exe -B -m pytest terminal/tests/terminal/test_topo_cmd.py -q
C:\Users\downl\AppData\Local\Programs\Python\Python312\python.exe -B tools\check --only ruff
C:\Users\downl\AppData\Local\Programs\Python\Python312\python.exe -B tools\check --only docs
```

## Test and verification results

- test_asr.py: **9 passed** in 4.94s.
- test_topo_cmd.py (parser/help regression): **13 passed** in 5.90s.
- `strata asr --help`: the command and its options are listed.
- `tts._binary()` in this worktree: finds the staged speech.exe and accepts it against the pin.
- ruff on the touched Python files: **All checks passed**.
- `tools/check --only ruff`: FAILED on pre-existing `launch/catalog.py` F821 findings (not touched here).
- `tools/check --only docs`: 5 of 7 checks passed (links, capability table, bench index, vendored, no-ggml);
  `release_manifest.py --check` and `settings_register.py --check` fail on pre-existing branch content
  (version strings such as terminal 0.12.7 vs 0.13.0, engine 0.1.84 vs 0.1.82, HAKUA_RELEASE.md versions,
  and `STRATA_KV_CERTIFIED` not in the register). None names a file changed here.

## Residual risks

- No real-model run: a model file and Japanese WAVE were not available (haas-ja-v1.5 may be absent or still
  downloading under H:\Strata\models; it was not touched). The process boundary is covered by the faked binary only.
- The catalog name `haas-ja-v1.0` fetches on first use; the fetch itself was not exercised.
- Windows speech.exe only, as with tts.
- The worktree is shared: `README.ja.md` changed during this session and was left untouched.

## Next recommended actions

- Run one real transcription with a local Haas-ja GGUF and a short Japanese WAVE once the model is complete.
- Use the same pattern for vad/diarize if those slices are scheduled.
