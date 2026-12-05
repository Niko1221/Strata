"""Rebuild the board's token-id prompts (the `.ids` files `strata generate --tokens-file` reads).

Every prompt is text from this repository or a public dataset, put through the model's own chat template (thinking off)
and Strata's tokenizer (terminal/tools/strata_tokenizer.py):

  rename    terminal/tools/monitor_soak.py (this repository, unchanged) + RENAME below
  refactor  terminal/tools/test_setup_model_pins.py (this repository, unchanged) + REFACTOR below
  code      CODE below
  prose     PROSE below
  pp8192    the first 8,192 ids of the wikitext-2 test split (raw text, no template)
  long64k   the first 65,536 ids of the same text in the user turn, then PROSE (64K prefill row)

wikitext-2 (CC BY-SA 3.0) is fetched by name: the `wikitext-2-raw-v1` test split of the Hugging Face dataset
`Salesforce/wikitext`, its rows joined back into the classic `wiki.test.raw` text (an empty row is a " \n" line).
Needs `jinja2`, `huggingface_hub` and `pyarrow`.

    python make_prompts.py UD-IQ4_XS-00001-of-00002.gguf OUTDIR
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import jinja2  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

PROSE = "Write a detailed 800-word essay explaining transformer attention."
CODE = "Write a Python implementation of quicksort with comments explaining each step."
RENAME = ("Rename the counter attribute `failures` to `failed_requests` everywhere it is used, and change nothing else. "
          "Reply with the complete updated file in one ```python block, no explanation.")
REFACTOR = ("Refactor it: give every function that lacks one a one-line docstring saying what it checks, and add type hints to "
            "every function signature (parameters and the return type, `-> None` for the tests). Change nothing else: same "
            "names, same order, same behaviour. Reply with the complete updated file in one ```python block, no explanation.")


def wikitext2_test() -> str:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    return "".join(r if r else " \n" for r in pq.read_table(p).column("text").to_pylist())


def main() -> None:
    gg, out = sys.argv[1], pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tk = ST.Tokenizer.from_gguf(gg)
    tpl = GGUFFile(pathlib.Path(gg)).metadata["tokenizer.chat_template"]
    tpl = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", tpl)  # a transformers-only tag
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    T = env.from_string(tpl)

    def chat(user: str) -> list:
        s = T.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True, enable_thinking=False)
        return tk.encode(s, parse_special=True)

    def save(name: str, ids: list) -> None:
        (out / (name + ".ids")).write_text(",".join(map(str, ids)))
        print(name, len(ids))

    def edit(path: str, task: str) -> str:
        return "Here is a Python file:\n\n```python\n" + (ROOT / path).read_text(encoding="utf-8") + "```\n\n" + task

    save("prose", chat(PROSE))
    save("code", chat(CODE))
    save("codeedit", chat(edit("terminal/tools/monitor_soak.py", RENAME)))
    save("codeedit2", chat(edit("terminal/tools/test_setup_model_pins.py", REFACTOR)))
    wid = tk.encode(wikitext2_test(), parse_special=False)
    save("pp8192", wid[:8192])
    save("long64k", chat(tk.decode(wid[:65536]) + "\n\n" + PROSE))


if __name__ == "__main__":
    main()
