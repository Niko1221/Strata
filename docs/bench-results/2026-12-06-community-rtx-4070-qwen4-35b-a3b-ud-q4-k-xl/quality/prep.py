"""Build data/tasks.jsonl: HumanEval (164), GSM8K (150 seeded), MMLU-Pro (10 per category = 140)."""
import gzip, json, random, sys, urllib.parse, urllib.request, pathlib

D = pathlib.Path(sys.argv[1])
tasks = []

for line in gzip.open(D / "HumanEval.jsonl.gz", "rt", encoding="utf-8"):
    p = json.loads(line)
    tasks.append({"id": p["task_id"], "suite": "humaneval",
                  "prompt": "Complete the following Python function. Reply with the complete function "
                            "(including the signature and any needed imports) in a single ```python code block.\n\n"
                            + p["prompt"],
                  "meta": {"prompt": p["prompt"], "test": p["test"], "entry_point": p["entry_point"]}})

gsm = [json.loads(l) for l in open(D / "gsm8k_test.jsonl", encoding="utf-8")]
for i in sorted(random.Random(0).sample(range(len(gsm)), 150)):
    q = gsm[i]
    tasks.append({"id": f"gsm8k/{i}", "suite": "gsm8k",
                  "prompt": q["question"] + "\n\nSolve the problem. End your reply with a final line of the form "
                                            "\"ANSWER: <number>\".",
                  "meta": {"answer": q["answer"].split("####")[-1].strip().replace(",", "")}})

CATS = ["biology", "business", "chemistry", "computer science", "economics", "engineering", "health",
        "history", "law", "math", "other", "philosophy", "physics", "psychology"]
L = "ABCDEFGHIJ"
for c in CATS:
    url = ("https://datasets-server.huggingface.co/filter?dataset=TIGER-Lab/MMLU-Pro&config=default&split=test"
           "&where=" + urllib.parse.quote(f"\"category\"='{c}'") + "&offset=0&length=10")
    rows = json.load(urllib.request.urlopen(url, timeout=60))["rows"]
    assert len(rows) == 10, (c, len(rows))
    for r in rows:
        r = r["row"]
        opts = "\n".join(f"{L[k]}. {o}" for k, o in enumerate(r["options"]))
        tasks.append({"id": f"mmlupro/{r['question_id']}", "suite": "mmlupro",
                      "prompt": f"{r['question']}\n\n{opts}\n\nChoose the correct option. End your reply with a final "
                                f"line of the form \"ANSWER: <letter>\".",
                      "meta": {"answer": r["answer"], "category": c}})

with open(D / "tasks.jsonl", "w", encoding="utf-8") as f:
    for t in tasks:
        f.write(json.dumps(t) + "\n")
from collections import Counter
print(Counter(t["suite"] for t in tasks))
