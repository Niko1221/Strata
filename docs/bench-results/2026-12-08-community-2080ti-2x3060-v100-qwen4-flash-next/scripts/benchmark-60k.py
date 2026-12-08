"""Uncached ~60K-token prefill + up to 8K-token decode, solo, N passes.

Calibrates tokens per synthetic code block with a small request, then builds a
prompt of about --prompt-tokens. Each pass has a unique leading nonce so no
prefix is reused. Engine-reported timings (prompt_ms, predicted_ms) are recorded
alongside wall time.
"""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser(__doc__)
p.add_argument('--output', required=True)
p.add_argument('--url', default='http://<server>:8088')
p.add_argument('--rounds', type=int, default=3)
p.add_argument('--prompt-tokens', type=int, default=60000)
p.add_argument('--max-tokens', type=int, default=8192)
p.add_argument('--label', default='')
p.add_argument('--effort', default='none', help="reasoning_effort sent with each request (Qwen4: 'off')")
a = p.parse_args()
key = Path('<deploy>/api-key').read_text().strip()


def request(path, data=None):
    req = urllib.request.Request(a.url + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=3600) as response:
        return json.load(response)


def block(i):
    return (f'def metric_{i}(values, scale={i % 7 + 1}):\n'
            f'    """Return the scaled mean of values for bucket {i}."""\n'
            f'    total = sum(v * scale for v in values if v is not None)\n'
            f'    return total / max(1, len(values)) + {i % 13}\n')


def prompt(nonce, n):
    return (f'Case {nonce}.\n'
            'Review this Python module for a code agent. For EVERY function, explain bugs, '
            'edge cases (None values, empty lists, scaling), and propose a refactoring with a '
            'concrete pytest test. Be exhaustive and keep writing; do not summarise or stop early.\n\n'
            + '\n'.join(block(i) for i in range(n)))


def chat(text, maximum):
    start = time.monotonic()
    r = request('/v1/chat/completions', {
        'model': status['model'], 'messages': [{'role': 'user', 'content': text}],
        'max_tokens': maximum, 'temperature': 0, 'reasoning_effort': a.effort,
        'stream': False, 'strata_checkpoint': False})
    return time.monotonic() - start, r


status = request('/v1/status')
out = {'label': a.label, 'status_before': status, 'passes': []}
base = str(time.time_ns())

_, cal = chat(prompt(base + '-cal', 400), 1)
per_block = (cal['usage']['prompt_tokens'] - 60) / 400
n_blocks = int((a.prompt_tokens - 60) / per_block)
out['calibration'] = {'tokens_per_block': per_block, 'blocks': n_blocks}
print(json.dumps(out['calibration']), flush=True)

for r in range(a.rounds):
    wall, resp = chat(prompt(f'{base}-{r}', n_blocks), a.max_tokens)
    t = resp.get('timings', {})
    row = {'pass': r, 'wall_s': round(wall, 2),
           'prompt_tokens': resp['usage']['prompt_tokens'],
           'cached_tokens': resp['usage'].get('prompt_tokens_details', {}).get('cached_tokens'),
           'completion_tokens': resp['usage']['completion_tokens'],
           'finish_reason': resp['choices'][0].get('finish_reason'),
           'prefill_s': round(t.get('prompt_ms', 0) / 1000, 2),
           'prefill_tok_s': t.get('prompt_per_second'),
           'decode_s': round(t.get('predicted_ms', 0) / 1000, 2),
           'decode_tok_s': t.get('predicted_per_second'),
           'draft_n': t.get('draft_n'), 'draft_accepted': t.get('draft_n_accepted')}
    out['passes'].append(row)
    Path(a.output).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(row), flush=True)

summary = {k: statistics.median(x[k] for x in out['passes'])
           for k in ('wall_s', 'prefill_tok_s', 'decode_tok_s', 'completion_tokens')}
out['median'] = summary
Path(a.output).write_text(json.dumps(out, indent=2) + '\n')
print('MEDIAN', json.dumps(summary), flush=True)
