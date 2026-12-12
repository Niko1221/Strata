# Qwen4 fork notes

`timohuovinen/Strata` — the settled Strata for the Qwen4-35B-A3B loop work on tk
(RTX 3060 12 GiB, Windows 11, Me-Daniel abliterated UD-IQ4_XS, opencode, thinking on).
Base: upstream `Niko1221/Strata` main `7db50583baa0cb355bcb156cd51651260c771546`
(Dec 10 2026; = v0.2.29 + two days of main). Every upstream PR below was still **open**
on Dec 12, 2026 — this fork is how tk gets them without waiting.

## Branch `main` — serve-side only (no engine rebuild)

13 commits, all Python under `terminal/` (plus tests and `tools/q4s_mock_engine.py`):

| Commit(s) | Source | What it does |
|---|---|---|
| `be936e3`…`526c71a` (4) | pkailas gist (strata-qwen4-reuse) | Qwen4 prefix-cache reuse when the client drops `reasoning_content` (opencode/DevMind agent clients): tool-call comparison instead of text, moving-scratchpad survival, a `qwen4 reuse:` log line |
| `b0ba88e`, `aba2c90` | PR #8215 (DamirLukina88) | `reasoning_loop_recovery: "recover"` works on Qwen4: lowers Qwen4's own `Reasoning effort is set to high/xhigh.` sentence to `low.` (only the sentence that opens the system message) |
| `dacbb49` | PR #9411 (Cyb3rb1ade) | **wrap fallback**: a loop `recover` cannot splice (no effort sentence — low/high requests — or picture requests) is closed the way the thinking budget closes it (wrap-up text + `</think>`) and the model answers, instead of thinking on to the cap |
| `071eb07` | PR #9424 (MarrasFederico) | Repetition stops no longer print the misleading "used all its tokens" hint |
| `fc2e20a` | PR #8268 (lixius) | Duplicate `<tool_call>` openers recovered in OutputParser |
| `78094a1`, `5b8c78e` | PR #8249 (Xopoko) | A closing quote or backtick right before `</think>` ends the thinking (#8084) |
| `9382103` | PR #8073 (gtrak) | Inline tool calls written inside the thinking are recovered (#8057) |
| `6f2f356` | PR #8679 (brocktice) | A held empty `<tool_call></tool_call>` next to a real call is dropped |

### Merge resolution to remember (#8215 × #9411)

#9411 was written against main *without* #8215; both rework the same loop-check branch.
Resolution applied here follows #9411's stated design — "#8215 decides when a splice is
possible, and this PR handles the case where it is not":

- `focused_recovery_prompt() != None` → splice restart (Qwen4 high/xhigh lowered to low).
- otherwise, at a clean point → **wrap** (`loop_wrap`/`wrap`, budget close path, one log line).
- #8215's "no effort sentence to lower: going on" log and `recovery_skip_said` are retired
  (superseded by the wrap log); its test `test_a_loop_with_nothing_to_lower_is_said_once`
  was adapted to the merged behaviour (string-form `"recover"` config now wraps and says so
  exactly once).

## Branch `qwen4-lora` — main + engine-side fixes (needs an engine build)

3 more commits:

| Commit | Source | What it does |
|---|---|---|
| `2a52740` | PR #8873 (Skyrion9) | `--native`: the trained context is the model file's `context_length`, not the compiled 262144 (kills the false 1M-context warning on Qwen4 quants) |
| `7d5c28c`, `629f636` | PR #9065 (stdray; persano/agrogov/AI Run Lab/yesone) | LoRA: `--lora` / `--lora-scaled` on attn q/k/v/o, mixer output, `output.weight` and the MTP head; per-request `"lora": false`; `tools/peft_lora_to_gguf.py` converter. This is what would load TheBigBlockPC/qwen4-anti-loop at runtime. Verified upstream on sm_120 (CUDA 13.5); tk's sm_86 needs the local engine build to confirm. |

## Tests (laptop, python 3.14.10, `terminal/.venv` from requirements.txt + -dev)

```
cd terminal && .venv/bin/python -m unittest -q \
  serve.test_reasoning_loop_recovery serve.test_thinking_hold \
  serve.test_qwen4_kind serve.test_qwen4_render serve.test_qwen4_reuse_log \
  serve.test_qwen4_resident serve.test_parser_bare_reasoning_call \
  serve.test_reasoning_rescue serve.test_parser_think_end_quotes \
  serve.test_tool_call_envelope serve.test_tool_markup_retry \
  serve.test_server.ThinkingBudget
# Ran 252 tests — OK
```

Engine side (`qwen4-lora`): not compiled on the laptop — build on tk (or CI) per
`requirements-build.txt` (cmake 4.4.3, ninja); #9065's parity tests (`lora_parity`,
`lora_head_parity`, `lora_lm_prefill_parity`) are the gate.

## tk install

- **Serve branch (recommended first step):** tk keeps engine 0.1.77 and replaces the
  Terminal's serve files. `git diff v0.2.29..main -- terminal/` lists exactly what changed;
  copy those files over the install's `terminal/` (or reinstall the Terminal from this fork)
  and restart. No engine rebuild, no GGUF change. If tk's Strata is older than 0.2.29,
  `strata update` first so the diff is against what tk actually runs.
- **Enable in the model config** (`strata-<model>.json` next to `allowed_hosts`):

  ```json
  "reasoning_loop_recovery": "recover",
  "reasoning_budget_tokens": 16384
  ```

  The budget was ignored on Qwen4 on the Dec 8 build (README note); re-test — startup log
  prints `[strata] thinking budget: N tokens` when honoured. #8215's measurements used
  12,288 on Qwen4 fine. Pick values with `agent-iq/evidence/budget.sh`.
- **LoRA branch:** build the engine from `qwen4-lora`, then `--lora qwen4-anti-loop.gguf`
  (+ `--lora-scaled` for a strength sweep). Unvalidated adapter — vibe check, don't trust.

## Sync with upstream

```
git fetch upstream
git merge upstream/main        # both branches are linear on top of main; redo any
                               # am --continue-style resolutions if the same PRs land
```

When #8215/#9411/#9424/#9065/#8073/#8249/#8268/#8679/#8873 merge upstream, the fork's
commits become duplicates — drop the branch or rebase onto the new main.

## Not here yet

- **RR head-mask flag** (urpid's ask in #9003: zero layer-39 heads 9+12 at load, no GGUF
  edit) — engine C++ work on top of `qwen4-lora`. Until then the GGUF-side surgery lives in
  `~/dev/local-llm/qwen4-loop-surgery` (`cmd/rrzero`).
- StratEdit (arXiv 2612.04220) — code unreleased; revisit on release.
