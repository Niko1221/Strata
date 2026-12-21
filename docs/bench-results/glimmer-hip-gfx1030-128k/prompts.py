"""Reproduce the four stdio GEN lines, one at a time, from the Q4_K pack."""
import argparse
import hashlib
import sys
from pathlib import Path

terminal = Path(__file__).resolve().parents[3] / "terminal"
sys.path[:0] = [str(terminal), str(terminal / "tools")]
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer


def prompts(model, template):
    tokenizer = Tokenizer.from_gguf(model)

    def encode(text):
        return tokenizer.encode(text, parse_special=True)

    user = ("Read the following archive. Remember the unique passphrase for Project Kestrel.\n"
            "RECORDS\nWhat is the passphrase for Project Kestrel? Reply with only the passphrase.")
    rendered = ChatTemplate(template).render([dict(role="user", content=user)], enable_thinking=False)
    prefix, suffix = map(encode, rendered.split("RECORDS"))
    fact = encode("\nSpecial notice: The passphrase for Project Kestrel is SILVER ORCHID.\n")
    rows = encode("".join(f"Log {i}: a parcel left station {i % 53} for depot {i % 97}.\n"
                          for i in range(1000)))
    for n in (32768, 65536, 98304, 130976):
        fill = (rows * (1 + n // len(rows)))[:n - len(prefix) - len(suffix) - len(fact)]
        ids = prefix + fill[:8192] + fact + fill[8192:] + suffix
        assert len(ids) == n
        yield ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for ids in prompts(args.model, args.template):
        csv = ",".join(map(str, ids))
        print(len(ids), hashlib.sha256(csv.encode()).hexdigest())
        (args.output / f"{len(ids)}.gen").write_text(f"GEN 96 temperature=0 cache_prompt=1 {csv}\n")
