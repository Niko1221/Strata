"""Short sniff test for Qwen4 tuning: single-request decode and 16K prefill on a running Strata endpoint.

    python3 sniff-qwen4.py http://<server>:8094 [--label X] [--log results/.../sniff.jsonl]

2 x decode (~400 tokens out, thinking off, temperature 0) and 1 x fresh ~16K-token prompt (24 tokens out).
Prints one JSON line: median decode tok/s, draft acceptance, 16K prefill tok/s and time to first token.
Target (2026-12-05): decode >= 95 tok/s, 16K prefill >= 2500 tok/s, with 4 slots served.
"""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('url')
ap.add_argument('--label', default='')
ap.add_argument('--log')
ap.add_argument('--effort', default='off', help="reasoning_effort for every request ('none' for Qwen3.8 Flash-Next)")
a = ap.parse_args()
KEY = Path('<deploy>/api-key').read_text().strip()


def call(path, body=None):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode() if body else None,
                                 headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


model = call('/v1/models')['data'][0]['id']


def chat(text, n):
    t0 = time.monotonic()
    r = call('/v1/chat/completions', {'model': model, 'messages': [{'role': 'user', 'content': text}], 'max_tokens': n,
                                      'temperature': 0, 'reasoning_effort': a.effort})
    t = r.get('timings', {})
    return time.monotonic() - t0, r['usage'], t


chat('Say hi.', 4)
dec, acc = [], []
for topic in ('how a B-tree insertion works', 'how TCP congestion control works'):
    _, u, t = chat(f'[{time.time_ns()}] Explain {topic}, step by step, in about 350 words.', 400)
    dec.append(t.get('predicted_per_second') or 0)
    if t.get('draft_n'):
        acc.append(t['draft_n_accepted'] / t['draft_n'])
code = '\n'.join(f'def metric_{i}(values, scale={i % 7 + 1}):\n    """Scaled mean for bucket {i}."""\n'
                 f'    return sum(v * scale for v in values if v is not None) / max(1, len(values)) + {i % 13}\n'
                 for i in range(258))
wall, u, t = chat(f'Case {time.time_ns()}. In one sentence, what do these functions compute?\n\n{code}', 24)
row = {'label': a.label, 'decode_tok_s': round(statistics.median(dec), 1), 'decode_runs': dec,
       'draft_accept': round(statistics.mean(acc), 3) if acc else None,
       'prefill_16k_tok_s': t.get('prompt_per_second'), 'prompt_tokens': u['prompt_tokens'],
       'ttft_16k_s': round(t.get('prompt_ms', 0) / 1000, 2), 'at': time.strftime('%H:%M:%S')}
print(json.dumps(row), flush=True)
if a.log:
    with open(a.log, 'a') as f:
        f.write(json.dumps(row) + '\n')
