"""Replay the four native BGEN requests used in this report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "terminal/tools"))
sys.path.insert(0, str(ROOT / "terminal"))
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer


ARMS = {
    "stock": {},
    "side-mixer": {"STRATA_BATCH_SIDE_MIXER": "1"},
    "self-commit": {"STRATA_BATCH_SELF_COMMIT": "1"},
    "deferred-gdn": {"STRATA_BATCH_SELF_COMMIT": "1", "STRATA_GDN_DEFERRED": "1"},
}
SLOT_ORDER = (3, 1, 2, 0)


def build_prompts(pack):
    vocab = json.loads((pack / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    meta = json.loads((pack / "tokenizer.json").read_text())
    tokenizer = Tokenizer(
        tokens,
        (pack / "merges.txt").read_text().split("\n"),
        json.loads((pack / "token_type.json").read_text()),
        meta["pre"],
        meta.get("special_ids") or None,
        normalizer=meta.get("normalizer"),
    )
    template = ChatTemplate(pack / "chat_template.jinja")
    source = (ROOT / "docs/DETAILS.md").read_text()
    tasks = (
        "Summarize in two sentences.",
        "Explain the hardware limits.",
        "What is the core idea?",
        "Write a short checklist for a reader.",
    )
    prompts = []
    for slot, task in enumerate(tasks):
        begin = 6000 * slot
        prompt = f"Document {slot}\n\n{source[begin:begin + 15000]}\n\n{task}"
        chat = template.render([{"role": "user", "content": prompt}], enable_thinking=False)
        prompts.append(tokenizer.encode(chat, parse_special=True))
    return prompts


def replay_rows(proc, prompts):
    if not any(line.startswith("READY ") for line in proc.stdout):
        raise RuntimeError("Engine exited before READY")
    for slot in SLOT_ORDER:
        ids = ",".join(map(str, prompts[slot]))
        proc.stdin.write(f"BGEN {slot} 192 ckpt=0 {ids}\n")
    proc.stdin.flush()
    outputs = [[], [], [], []]
    done = {}
    start = end = at_start = None
    for line in proc.stdout:
        timestamp = time.monotonic()
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        if kind == "T":
            # The native protocol may emit a first token without a slot tag.
            slot = SLOT_ORDER[sum(bool(tokens) for tokens in outputs)]
            outputs[slot].append(int(fields[1]))
        elif kind == "BT":
            outputs[int(fields[1])].append(int(fields[2]))
        elif kind == "BDONE":
            if fields[3] not in ("stop", "length"):
                raise RuntimeError(line.strip())
            done[int(fields[1])] = line.strip()
            if len(done) == 4:
                break
        elif kind == "ERR":
            raise RuntimeError(line.strip())
        if kind in ("T", "BT"):
            if start is None and all(outputs):
                if done:
                    raise RuntimeError("A slot finished before all slots started")
                start = timestamp
                at_start = list(map(len, outputs))
            end = timestamp
    if len(done) != 4 or start is None or end <= start:
        raise RuntimeError("Incomplete replay")
    return {"tokens": outputs, "at_start": at_start, "seconds": end - start,
            "prompt_tokens": list(map(len, prompts)), "bdone": done}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    opts = parser.parse_args()
    config = json.loads(opts.config.read_text())
    engine = opts.engine.resolve()
    args = list(config["args"])
    args[args.index("--spec") + 1] = str(config.get("qwen4_mtp_spec", 3))
    args += ["--batch", "4", "--mtp", config["qwen4_mtp"], "--spec-min-p", "0.5",
             "--conversation-cache-mib", "0", "--conversation-spill-mib", "0", "--serve"]
    env = dict(os.environ, LD_LIBRARY_PATH=str(engine.parent), STRATA_BATCH_DECODE_SHARE="0.000001")
    for overrides in ARMS.values():
        for key in overrides:
            env.pop(key, None)
    env.update(ARMS[opts.arm])
    prompts = build_prompts(Path(config["tokenizer"]))
    with subprocess.Popen([str(engine), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env, text=True, bufsize=1) as proc:
        try:
            print(json.dumps(replay_rows(proc, prompts)))
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
