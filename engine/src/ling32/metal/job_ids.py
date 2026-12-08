#!/usr/bin/env python3
"""job_ids.py JOBS.jsonl ID N: prints the first N prompt ids of a job as a comma list."""
import json
import sys

for line in open(sys.argv[1]):
    j = json.loads(line)
    if j["id"] == sys.argv[2]:
        print(",".join(str(t) for t in j["prompt_ids"][: int(sys.argv[3])]))
        break
