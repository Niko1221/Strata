"""Measure the RUNNING Strata (no restart) only while nobody else uses it (2026-12-07).

    python3 live-sniff-swift.py http://<server>:8088 --label X --log results/qwen4-20261205/tune-swift-cpu-kv.jsonl

Before each step it waits until /v1/status shows no request in flight and none for --idle seconds; after the
step it checks that the request counter grew by exactly the step's own requests, else the step is repeated
(up to 3 tries) and marked contaminated. Steps: sniff-qwen4.py (thinking off), a thinking-on decode (effort
high, 3000 tokens), benchmark-60k.py at the --long sizes (512 tokens decoded after the prompt).
"""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path('<deploy>')
ap = argparse.ArgumentParser()
ap.add_argument('url')
ap.add_argument('--label', required=True)
ap.add_argument('--log', required=True)
ap.add_argument('--idle', type=int, default=120)
ap.add_argument('--long', default='60000,120000', help='long-prompt sizes in tokens, comma-separated')
ap.add_argument('--effort-off', default='none', help="reasoning_effort for thinking off ('off' for Qwen4)")
ap.add_argument('--engine-log', help='engine log: hit-rate line after each step is recorded')
a = ap.parse_args()
KEY = (ROOT / 'api-key').read_text().strip()
RES = ROOT / 'results' / 'qwen4-20261205'


def call(path, body=None, timeout=1800):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode() if body else None,
                                 headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def activity():
    return call('/v1/status')['activity']


def wait_idle():
    while True:
        act = activity()
        if act['in_flight'] == 0 and time.time() - (act['last_request_at'] or 0) > a.idle:
            return act['requests']
        time.sleep(10)


THINK_Q = ('[{n}] Write a Python function that returns the length of the longest substring of s that contains '
           'at most k distinct characters, then prove its time complexity and list five tricky test cases with '
           'expected outputs. Think it through carefully before answering.')


def think():
    model = call('/v1/models')['data'][0]['id']
    r = call('/v1/chat/completions', {'model': model, 'max_tokens': 3000, 'temperature': 0, 'reasoning_effort': 'high',
                                      'messages': [{'role': 'user', 'content': THINK_Q.format(n=time.time_ns())}]})
    t = r.get('timings', {})
    return {'think_decode_tok_s': t.get('predicted_per_second'), 'think_tokens': r['usage']['completion_tokens'],
            'think_accept': round(t['draft_n_accepted'] / t['draft_n'], 3) if t.get('draft_n') else None}


def sniff():
    r = subprocess.run(['python3', str(ROOT / 'sniff-qwen4.py'), a.url, '--label', a.label, '--effort', a.effort_off],
                       capture_output=True, text=True, timeout=1800)
    d = json.loads(r.stdout.strip().splitlines()[-1])
    return {k: d[k] for k in ('decode_tok_s', 'decode_runs', 'draft_accept', 'prefill_16k_tok_s')}


def long(ntok):
    def run():
        out = RES / f'swift-{ntok // 1000}k-{a.label}.json'
        subprocess.run(['python3', str(ROOT / 'benchmark-60k.py'), '--url', a.url, '--output', str(out), '--rounds', '1',
                        '--max-tokens', '512', '--label', a.label, '--effort', a.effort_off, '--prompt-tokens', str(ntok)],
                       capture_output=True, text=True, timeout=3600)
        p = json.loads(out.read_text())['passes'][0]
        tag = f'p{ntok // 1000}k'
        return {f'{tag}_prefill_tok_s': p['prefill_tok_s'], f'{tag}_decode_tok_s': p['decode_tok_s'],
                f'{tag}_tokens': p['completion_tokens']}
    return run


row = {'label': a.label, 'live': True, 'at': time.strftime('%H:%M:%S')}
# (step, its own request count: sniff = hi + 2 decode + 16K; long = calibration + pass)
def hit():
    if not a.engine_log:
        return None
    lines = [l for l in Path(a.engine_log).read_text(errors='replace').splitlines() if 'hit rate' in l]
    return lines[-1].split('rate: ')[1][:50] if lines else None


steps = [('sniff', sniff, 4), ('think', think, 1)] + [(f'{int(n) // 1000}k', long(int(n)), 2) for n in a.long.split(',') if n]
for name, fn, own in steps:
    for attempt in range(3):
        before = wait_idle()
        res = fn()
        after = activity()['requests']
        clean = after - before == own
        if clean or attempt == 2:
            row.update(res)
            row[f'{name}_clean'] = clean
            row[f'{name}_hit'] = hit()
            break
    print(name, json.dumps(res), 'clean' if clean else 'CONTAMINATED', flush=True)
with open(a.log, 'a') as f:
    f.write(json.dumps(row) + '\n')
print(json.dumps(row), flush=True)
