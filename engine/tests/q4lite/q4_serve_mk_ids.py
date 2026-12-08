import json, sys
# usage: mk_ids.py jobs.jsonl probe_id out.txt  -> the prompt ids (full_ids[:cont_offset]) as a comma list
jobs, pid, out = sys.argv[1:4]
for line in open(jobs, encoding="utf-8"):
    if not line.strip():
        continue
    j = json.loads(line)
    if j["id"] == pid:
        ids = j["full_ids"][: int(j["cont_offset"])]
        with open(out, "w", newline="\n") as f:
            f.write(",".join(map(str, ids)) + "\n")
        print(len(ids), "ids ->", out)
        break
