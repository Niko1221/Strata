"""Write a synthetic specification OR simulate a previously saved dummy plan."""
import argparse
import json
from pathlib import Path

ARMS = ("k8", "k16", "k16_alpha")
ANSWER = "計算の答えは42です。"


def fixture(n=12, repeats=3):
    return dict(
        synthetic=True, repeats=repeats, seed=20261213, timeout_ns=10000,
        engine_sha256={a: str(i)*64 for i, a in enumerate(ARMS)},
        gguf_sha256=dict(trunk="a"*64, ple="b"*64),
        hardware="dummy CPU", shared_settings="synthetic, greedy",
        alpha="dummy routing policy",
        tasks=[dict(id=str(i), cluster=f"c{i}", prompt=f"架空の設問{i}",
                    language="ja", expected=ANSWER) for i in range(n)])


def observations(p):
    rows = []
    for trial in p["trials"]:
        steps = 10 if trial["arm"] == "k8" else 5
        # k16 is shorter but every step takes just as long. Its text
        # contains the expected number and the instruction, but no answer.
        output = "日本語を使うこと 42" if trial["arm"] == "k16" else ANSWER
        rows.append(dict(trial, plan_sha256=p["plan_sha256"], status="ok",
                         engine_sha256=p["spec"]["engine_sha256"][trial["arm"]],
                         gguf_sha256=p["spec"]["gguf_sha256"],
                         output=output, wall_ns=50+10*steps, decode_ns=10*steps,
                         decode_steps=steps, generated_tokens=steps+1,
                         visible_tokens=steps-1))
    return rows


def main(argv=None):
    if __package__:
        from .moe_eval import load, plan
    else:
        from moe_eval import load, plan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--simulate-plan")
    args = parser.parse_args(argv)
    if args.simulate_plan:
        saved = load(args.simulate_plan)
        if saved != plan(fixture()):
            parser.error("simulation only accepts the predefined synthetic plan")
        rows = observations(saved)
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    else:
        data = json.dumps(fixture(), ensure_ascii=False, indent=2) + "\n"
    with Path(args.output).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data)


if __name__ == "__main__":
    main()
