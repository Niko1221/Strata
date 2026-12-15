# Tier A Multi-Format Speculative Editing Eval Harness

Deterministic, CPU-only, CI-runnable offline replay harness for `SuffixDrafter`, `ShadowSam`, and `DraftPolicy` up to Wide-64 (`T=64`).

## Corpus Composition (`build_corpus.py`)
- **Real repository & `c1json` sources (>50% of cases):**
  - All 14 prompts from `tools/bench/c1json/prompts/` (12 structured + 2 free-text controls)
  - Real Strata C++, Python, JSON, and Markdown files across verbatim and transformed edits
- **15 languages & formats:** C++, Python, Rust, TypeScript, Go, JSON, JSONL, YAML, TOML, XML, HTML, CSV, SQL, Markdown, LaTeX
- **Coding-agent transforms:** JSON `edit_file` tool calls, multi-hunk unified `git diff`, line-numbered prompts (`:`, `→`, `|`, `\t`), composed line-number -> JSON/diff, `<think>` -> JSON/diff self-copies, >32K (48K) long-prompt edits, multi-hunk cursor re-lock, zero-padded IDs
- **Stage 3B gap probes:** `+8` indentation delta, XML entity escaping, double-escaped nested JSON
- **Adversarial negative controls (must trigger 0 false shadow builds):** `free-1k`/`free-8k` prose, LaTeX math (`\nabla`/`\\`/`H\"older`/`@@`), `<think>` reasoning, Markdown `---` + spaced bullets, YAML port maps (`8080: 80`), timestamps (`12:34`), `case 10:`, and numbered Markdown lists

## Usage
```bash
# Built-in GPT-2 byte-level BPE-style codec (0 external dependencies, CI-ready):
python3 tools/bench/spec_edit_eval/run_tier_a.py --check-v3

# With a real pack tokenizer directory (PackBpeCodec):
python3 tools/bench/spec_edit_eval/run_tier_a.py --tokenizer /path/to/pack/tokenizer --check-v3

# With DraftPolicy cost-aware window arbitration and ASan/UBSan:
python3 tools/bench/spec_edit_eval/run_tier_a.py --policy --sanitizers --check-v3
```
