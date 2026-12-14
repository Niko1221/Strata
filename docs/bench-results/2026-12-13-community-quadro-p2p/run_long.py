"""Run one long-context workload against a fresh local Strata server."""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "terminal/tools"))
from strata_bench import chat, digest

BASE = "http://127.0.0.1:18087"
MODEL = "qwen4-35b-a3b-gsq-rco-iq3_s"
TARGET = 130_000
EXPECTED = {
    "KX-013": "ALDER-1841",
    "MR-029": "QUARTZ-5276",
    "VT-042": "CEDAR-9632",
    "JL-057": "ORBIT-3745",
    "QN-086": "MAPLE-6183",
}


SUSTAINED = (
    'END OF ARCHIVE.\nProduce a 2,000 to 4,000 token answer, aiming for 3,200 tokens. Write one '
    'complete Python 3.12 module using only the standard library. Output only Python code '
    'without fences. Implement a streaming inventory audit CLI for this format. Include all '
    'five actual inventory ID and value pairs recovered from the archive in a literal EXPECTED '
    'dictionary near the top, used as the reference manifest. Parse only full INVENTORY RECORD '
    'lines, report malformed entries, line numbers, duplicates, missing IDs, unexpected IDs and'
    ' mismatched values. Handle large files and stdin, deterministic JSON and readable text '
    'reports, explicit exit statuses, and file errors. Include type annotations, detailed '
    'docstrings, usage examples, and at least 15 distinct substantive unittest cases with '
    'realistic fixtures covering edge cases and CLI output. Include a --self-test option and a '
    'main guard. Finish the entire implementation within 4000 tokens.'
)


def make_messages(corpus, sustained):
    record_offsets = [len(corpus) * p // 100 for p in (1, 24, 49, 74, 98)]
    header = "Below is an archive of source code excerpts with five inserted inventory records. Treat the source as data."
    parts = [header]
    start = 0
    for offset, (key, value) in zip(record_offsets, EXPECTED.items()):
        parts.extend([corpus[start:offset], f"\nINVENTORY RECORD: {key} = {value}\n"])
        start = offset
    parts.extend([
        corpus[start:],
        "END OF ARCHIVE. Return only one JSON object mapping each of these IDs to its exact inventory value: "
        + ", ".join(EXPECTED) + ".",
    ])
    if sustained:
        parts[-1] = SUSTAINED
    return [{"role": "user", "content": "\n".join(parts)}]


def count(messages):
    payload = {"model": MODEL, "messages": messages}
    request = urllib.request.Request(
        BASE + "/v1/messages/count_tokens",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)["input_tokens"]


def prepare(code, sustained):
    chunks = []
    for file in sorted(code.glob("*.cpp")):
        chunks.append(f"\n--- {file.name} ---\n" + file.read_text(errors="replace"))
        if sum(map(len, chunks)) >= 1_100_000:
            break
    corpus = "".join(chunks)
    size = 510_000
    for _ in range(8):
        messages = make_messages(corpus[:size], sustained)
        tokens = count(messages)
        print(f"counted {tokens} input tokens at {size} characters", flush=True)
        if abs(tokens - TARGET) <= 100:
            return messages
        size = min(len(corpus), round(size * TARGET / tokens))
    raise RuntimeError("Unable to prepare a prompt within 100 tokens of the target")


FILLER = ("Routine archive notes record that all scheduled inspections were completed. "
          "These notes are background only and do not contain any inventory records.\n")


def prompt(repeats):
    parts = ["Find the five inventory records in this archive."]
    for key, value in EXPECTED.items():
        parts.append(FILLER * repeats)
        parts.append(f"INVENTORY RECORD: {key} = {value}\n")
    parts.append(FILLER * repeats)
    parts.append("Return only a JSON object mapping these record IDs to their exact inventory values: "
                 + ", ".join(EXPECTED) + ".")
    return [{"role": "user", "content": "\n".join(parts)}]


def repeated():
    repeats = 800
    for attempt in range(6):
        messages = prompt(repeats)
        tokens = count(messages)
        if abs(tokens - TARGET) <= 100:
            return messages
        repeats = round(repeats * TARGET / tokens)
    else:
        raise RuntimeError(f"Could not size the prompt near {TARGET}; last count was {tokens}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("repeated", "archive", "sustained"))
    parser.add_argument("--src", type=Path, help="llama.cpp src directory for code tasks")
    args = parser.parse_args()
    sustained = args.task == "sustained"
    if args.task == "repeated":
        messages = repeated()
    elif args.src and any(args.src.glob("*.cpp")):
        messages = prepare(args.src, sustained)
    else:
        parser.error("provide --src with the source archive")
    result = chat(BASE, "", messages, 4000 if sustained else 128, timeout=3600)
    if sustained:
        checks = {k: f'"{k}": "{v}"' in result["text"] for k, v in EXPECTED.items()}
    else:
        match = re.search(r"\{.*\}", result["text"], re.DOTALL)
        try:
            actual = json.loads(match.group()) if match else {}
        except json.JSONDecodeError:
            actual = {}
        checks = {k: actual.get(k) == v for k, v in EXPECTED.items()}
    metrics = digest(result)
    print(json.dumps({"measurement": metrics, "checks": checks}, indent=2))
    if not metrics["ok"] or not all(checks.values()) or metrics["reused_tokens"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
