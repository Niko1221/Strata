# Implementation Log: upstream Strata issue 7948 — looped-transformer KL-distance entropy suppression (OpenCode)

- **Date**: 2026-12-05 (JST)
- **Worktree**: `H:\Strata\worktrees\hakua-upstream-025` (branch `codex/hakua-basinkv`)
- **Goal** (user instruction): "公式に zapabob/ElasticLooptransformar を参考にループトランスフォーマーによる
  KL距離のエントロピーを抑える実装をissuesにあげよう"
- **Result**: https://github.com/Niko1221/Strata/issues/7948 — OPEN, title
  `[Engine] Express the looped-transformer entropy guard's damping as a bounded KL step`,
  no `needs-format` label.

## 1. The repository the user named does not exist, and what does

`zapabob/ElasticLooptransformar` (the name in the instruction) returns **HTTP 404**, and a GitHub
repository search for `ElasticLooptransformar` returns `total_count: 0`. It is not a private repo of
another account either — the spelling does not exist publicly anywhere.

The repository that does exist, and that this fork's own code already cites, is
**`zapabob/elastic-looped-transformer`** (dashes, not CamelCase). Its description, read from the API:
"ELT (Elastic Looped Transformer, arXiv:2604.09168) + Intra-Loop Self-Distillation + GRPO,
causal-LM port in PyTorch". The fork's
`engine/include/strata/core/ink_loop_entropy_guard.hpp` cites it in its header comment, and cites the
exact file the issue's maths comes from.

The user's "strata公式" answer to which repository to post in was read as the **official upstream**
`Niko1221/Strata`, not the fork: `upstream` in this project's vocabulary means the official
repository (see `AGENTS.md`, "Follow the official API"), and the fork calls itself Hakua.

## 2. The maths, from the local primary source

The issue's formulas are transcribed from the local oracle `C:\elt_lm_ascii\src\elt_lm\ilsd.py`
(520 lines), not from memory. `Intra-Loop Self-Distillation (ILSD) loss for the causal-LM ELT port`,
paper form section 4, eq. 3:

```
L_ILSD = L_GT(F_{N,L_max}(x), y)
       + lambda        * L_GT(F_{N,L_int}(x), y)
       + (1 - lambda)  * L_dist(F_{N,L_int}(x), sg(F_{N,L_max}(x)))      L_int ~ U(L_min, L_max)
```

The three stabilisers `ilsd.py` actually implements, quoted by line:

| term | line | formula |
|---|---|---|
| `L_dist` | 125-127 | `per_token = -(teacher_p * student_logp).sum(dim=-1)` |
| `L_entropy` | 142-150 | `penalty = F.relu(floor_value - entropy)` |
| `L_curve` | 187+ | `curve = (next - 2*curr + prev).pow(2)` over the loop axis |

with `H = -(p·logp).sum()/ln(V)` (line 130-136) and `lambda` from `compute_lambda`
(`lambda_init -> lambda_final` over `lambda_anneal_steps`).

This is the mapping the user asked for: `L_dist` is the KL(teacher ‖ student) distance, and the two
other terms are what keep the *entropy* from collapsing or drifting — so "KL距離のエントロピーを抑える"
is exactly the three-term set rather than any one of them.

## 3. Why the issue belongs upstream, verified before posting

- `Niko1221/Strata` has issues enabled (`has_issues: true`, `open_issues_count: 1919` at the time).
- Upstream **ships** the looped architecture — verified by `git cat-file`:
  `engine/include/strata/inkling2/inkling2_loop.hpp` and `engine/src/inkling2/inkling2_loop.cpp`
  (Middle-Cycle prelude/core/coda, `loop.core_start/core_end/num_passes/gate_rank`,
  `loop_control_f32` / `attn_res_mix_f32`).
- Upstream does **not** have an entropy-divergence stabiliser for it — verified by `git cat-file`:
  `upstream/main:engine/include/strata/core/ink_loop_entropy_guard.hpp` → exit 128 (absent).
  The fork's `STRATA_INK_LOOP_GUARD` work is fork-only.

So the issue is a genuine proposal rather than a request for something already there.

## 4. CONTRIBUTING's search-first rule, honoured

`.github/CONTRIBUTING.md` requires searching the open and closed issues first. Searches run:
`entropy`, `looped transformer`, `KL divergence distillation`. The closest existing item is
**#7295 (OPEN)**, "[Engine] recurrent-depth (looped) decode for the generic path - QSA-only,
KV-sharing" — read in full: it is about the **execution** side (how to run a looped pass, KV
sharing, scheduling). This issue is about the **objective** side (what the loop does to the output
distribution). They are complementary, so the new issue states the relationship in its second line
and cites #7295. #6442 (CLOSED, Inkling-2-Mini support) is about shipping the model, not the
distribution.

## 5. The format gate, and the one correction it needed

The first post used `gh issue create --label enhancement`, and the `enhancement` label was **not**
applied: labels attached to a template's `labels:` field are applied by GitHub's form UI, not by the
API. Applying it afterwards failed with `zapabob does not have the correct permissions to execute
AddLabelsToLabelable` — expected, since the upstream repository is not this user's to write to.
Editing the issue's own body did work, because an author can always edit their own item.

The intake workflow (`.github/workflows/intake.yml` → `.github/scripts/item-check.js`) labelled the
first post `needs-format`. Its rule for a feature request (`FORMS.feature`, lines 66-72) requires
two sections rendered as markdown headings: `### Area` (≥2 characters) and
`### What do you want to do?` (≥20). The title prefix was never the problem — my title already
starts `[Engine]`, which `checkItem` verifies at line 140. The body was free-form markdown, so
neither heading existed.

Fixed by rewriting the body with those two headings at the top and the original content beneath
them (demoted to `####`), then `gh issue edit --body-file`. The workflow re-ran on the `edited`
event and the label cleared by itself: the issue now shows `"labels":[]`.

## 6. What the issue claims, and what it does not

Claimed, all from direct reads:
- the three ILSD terms and their exact code form;
- that upstream ships `inkling2_loop` and lacks the guard;
- that #7295 is the execution-side counterpart;
- the ELT repository's own description and its arXiv identifier.

Explicitly **not** claimed:
- that the ILSD loss has been ported here — the issue says "I have not ported this" in its Limits;
- a KL bound for the fork's controller — the issue states the bound is not established and the
  quality cost on a held-out workload is unmeasured;
- any hardware measurement. The fork's existing controller's numbers (1.025-1.309 µs/token,
  MSVC `/O2 /std:c++20 /W4`, from the 2026-12-02 log) are cited as prior art with that provenance,
  not as this issue's validation.

The fork's controller is offered as prior art to argue with, with its branch named, not as a patch.

## 7. Residual risk

- The issue is on a third-party public repository. It is `OPEN`, unlabelled (I cannot label it), and
  may be closed by the maintainer on the merits — that is the correct outcome if the proposal is
  judged out of scope.
- The `needs-format` label could return if the body is edited again into a shape the checker does
  not recognise; the two required headings are what keep it clear.
- Nothing was posted to `zapabob/elastic-looped-transformer`; the user chose the official Strata
  repository when asked.