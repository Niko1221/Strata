"""Freeze the short Qwen4 format pilot before collecting any trial outputs."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

from assessment.moe_eval import ARMS, plan


ROOT = Path(__file__).resolve().parent
TASKS_SHA256 = "d08f0abf3184be52e647b35550037a2b2d49f0e0afff7e56f87ca8a687ed56a4"


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def make_spec(binaries, gguf, hardware, settings):
    source = (ROOT / "tasks.json").read_bytes()
    if sha256(source).hexdigest() != TASKS_SHA256:
        raise ValueError("the frozen short-form battery changed")
    if len(set(binaries.values())) != 3:
        raise ValueError("supply distinct stock, plain and calibrated engines")
    if gguf["trunk"] == gguf["ple"]:
        raise ValueError("trunk and PLE are separate inputs")
    return dict(
        tasks=json.loads(source),
        hardware=hardware,
        shared_settings=settings,
        engine_sha256=binaries,
        gguf_sha256=gguf,
        seed=2026121308,
        repeats=1,
        timeout_ns=120_000_000_000,
        cap=96,
        alpha="16 selected routed weights divided by the mass of ranks 1 through 8",
        source="68d642db54d4e41054f74ff09d9d173dbcaa446d",
        synthetic=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*ARMS, "trunk", "ple"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output", type=Path, required=True)
    ns = parser.parse_args()
    data = make_spec({arm: digest(getattr(ns, arm)) for arm in ARMS},
                     {"trunk": digest(ns.trunk), "ple": digest(ns.ple)},
                     ns.hardware, ns.settings)
    frozen = plan(data)
    with ns.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(frozen, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(frozen["plan_sha256"])


if __name__ == "__main__":
    main()
