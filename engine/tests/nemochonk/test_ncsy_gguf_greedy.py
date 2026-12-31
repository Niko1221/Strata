"""Single-GPU SYCL regression for GSQ-RCO-IQ3_S with the DMTP5 pack loaded.

    python test_ncsy_gguf_greedy.py inputs "$TOKENIZER/tokenizer.json" > requests
    "$BIN" --serve --model "$GGUF" --ctx 131072 --dmtp5 "$DRAFT" --spec 0 < requests > greedy
    "$BIN" --serve --model "$GGUF" --ctx 131072 --dmtp5 "$DRAFT" < requests > draft
    python test_ncsy_gguf_greedy.py check greedy draft

    python test_ncsy_gguf_greedy.py switch-inputs "$TOKENIZER/tokenizer.json" > switches
    "$BIN" --serve --model "$GGUF" --ctx 131072 --dmtp5 "$DRAFT" < switches > mixed
    python test_ncsy_gguf_greedy.py check-switches mixed

Use identical model and memory options on both launches. Keep the requests
in one process per arm so the short reply sees the cache left by the long ones.
Run the switch check in a separate process with the same memory settings.
"""

import sys
from pathlib import Path


# Prompt lengths 4096 and 32768 leave KV growth pending for the first decode
# step. The last two requests test a short window and the no-proposal tail.
CASES = (
    ("code-2", 45, 256, None), ("4k-1", 4096, 256, None), ("32k-2", 32768, 256, None),
    ("chat-1", 37, 256, None), ("code-3", 45, 7, None), ("chat-3", 37, 2, None),
)


# The two prompts are within the 2,048-token reuse threshold. After changing verification
# mode, four output IDs leave exactly three single-row calibration steps.
SWITCHES = (
    ("code-2", 45, 64, 0), ("chat-1", 37, 4, 1),
    ("code-2", 45, 64, 1), ("chat-1", 37, 4, 0),
)


def inputs(tokenizer, cases=CASES):
    terminal = Path(__file__).resolve().parents[3] / "terminal"
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    import nemochonk_tokenizer
    from serve.nemochonk_dialect import render_v15_prompt

    tok = nemochonk_tokenizer.load_hf(Path(tokenizer))
    for name, length, limit, temperature in cases:
        if name.startswith("code"):
            text = ("Write a Python function is_prime(n: int) -> bool. Explain its time "
                    "complexity and include at least five tests.")
        elif name.startswith("chat"):
            text = "Explain how a hash table finds a value, including collisions and one small example."
        else:
            count = 289 if length == 4096 else 2337
            text = "".join(f"record{i:06d}: alpha beta gamma delta epsilon zeta eta theta.\n"
                           for i in range(1, count + 1))
            text += ("Reference data for this example. Note\n"
                     "Summarize the structure of these records and explain how to look up a record by its ID.")
        msg = {"role": "user", "content": f"[case {name}]\n{text}"}
        ids = tok.encode(render_v15_prompt([msg], reasoning_effort="high"), parse_special=True)
        if len(ids) != length:
            raise ValueError(f"{name}: expected {length} prompt IDs, got {len(ids)}")
        seed = 41 + int(name[-1])
        option = f" temperature={temperature}" if temperature is not None else ""
        yield f"GEN {limit}{option} min_p=0.005 seed={seed} " + ",".join(map(str, ids))


def replies(path, speculative, cases=CASES):
    ids, result = [], []
    offered = accepted = 0
    mode = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("INFO "):
            mode = dict(item.split("=", 1) for item in line.split()[1:] if "=" in item).get("mtp")
        elif line.startswith("ERR "):
            raise AssertionError(line)
        elif line.startswith("T "):
            ids.append(int(line[2:]))
        elif line.startswith("DONE "):
            fields = line.split()
            if len(result) == len(cases):
                raise AssertionError(f"{path}: extra reply")
            name, length, limit, temperature = cases[len(result)]
            if int(fields[2]) != length or int(fields[1]) != len(ids) or not 0 < len(ids) <= limit:
                raise AssertionError(f"{name}: inconsistent response length")
            if fields[5] not in ("stop", "length") or (fields[5] == "length" and len(ids) != limit):
                raise AssertionError(f"{name}: premature termination")
            take, count = map(int, fields[6:8])
            if not 0 <= take <= count:
                raise AssertionError(f"{name}: invalid proposal counts")
            if temperature is not None:
                if len(ids) != limit:
                    raise AssertionError(f"{name}: did not exercise the full switch sequence")
                if limit == 4 and count:
                    raise AssertionError(f"{name}: proposed during calibration at temperature {temperature}")
                if limit > 4 and not count:
                    raise AssertionError(f"{name}: no proposals before switching mode")
            accepted += take
            offered += count
            result.append((ids, fields[5]))
            ids = []
    if len(result) != len(cases) or ids or mode != str(int(speculative)):
        raise AssertionError(f"{path}: wrong mode or incomplete transcript")
    if not 0 <= accepted <= offered or (offered > 0) != speculative:
        raise AssertionError(f"{path}: unexpected proposal counts {accepted}/{offered}")
    return result


def check(greedy, draft):
    ref = replies(greedy, False)
    got = replies(draft, True)
    errors = []
    for (name, _, _, _), (a, stop_a), (b, stop_b) in zip(CASES, ref, got):
        if a != b:
            pos = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
            errors.append(f"{name} output {pos + 1}: {a[pos:pos + 1]} vs {b[pos:pos + 1]}")
        if stop_a != stop_b:
            errors.append(f"{name}: {stop_a} vs {stop_b}")
    if errors:
        raise AssertionError("\n".join(errors))
    print(f"PASS: {len(ref)} replies, {sum(len(ids) for ids, _ in ref)} IDs and all stop reasons match")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("inputs", "switch-inputs"):
        cases = SWITCHES if sys.argv[1] == "switch-inputs" else CASES
        for request in inputs(sys.argv[2], cases):
            print(request)
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        check(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "check-switches":
        replies(sys.argv[2], True, SWITCHES)
        print("PASS: greedy to sampled and sampled to greedy recalibrated")
    else:
        raise SystemExit(__doc__)
