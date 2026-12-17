"""Exercise --tail-role-token at the exact resume boundary on the real GEN protocol.

Use a ChatML model config with one turn checkpoint, no periodic checkpoints
and no conversation cache. No server, client template or slot routing involved.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_test as BT  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tok = BT.tokenizer(cfg["tokenizer"])
    role, = tok.encode("system", parse_special=True)
    prefix = tok.encode("<|im_start|>user\n" + "Reference text. " * 640 +
                        "What is 3 + 2?<|im_end|>\n", parse_special=True)
    engine = BT.Engine(args.exe, cfg, 0, cfg.get("env", {}), ["--tail-role-token", str(role)])
    hits = []
    try:
        for effort in ("low", "high", "xhigh", "low"):
            tail = (f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
                    "<|im_start|>assistant\n<think>")
            ids = prefix + tok.encode(tail, parse_special=True)
            if len(hits) == 3:  # Changed history must not restore the old state.
                ids = prefix[:3] + tok.encode("An edit. ") + ids[3:]
            engine.send("GEN 1 temperature=0 " + ",".join(map(str, ids)))
            for line in engine.lines():
                if line.startswith("ERR"):
                    raise RuntimeError(line)
                if line.startswith("DONE "):
                    hits.append(int(line.split()[8]))
                    break
            else:
                raise RuntimeError("engine exited before DONE")
    finally:
        engine.send("QUIT")
        engine.p.wait(timeout=30)
    expected = [0, len(prefix), len(prefix), 0]
    print(f"reused tokens: {hits}, expected {expected}")
    return int(hits != expected)


if __name__ == "__main__":
    raise SystemExit(main())
