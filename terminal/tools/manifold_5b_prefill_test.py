#!/usr/bin/env python3
# Regression test: manifold_5b large-prompt prefill must not collapse.
#
# Bug shape (fixed by the mf5_cb __ldg codebook + 32-bit 5-bit funnel change):
# attn_chunk_kernel_pre75<7> spilled 128 B/thread (REG80 STACK128) on the
# 32-way Lloyd-Max select tree, so a 42663-token prompt read at ~520 tok/s
# instead of the ~2700 tok/s class of 2b/3b.
#
# Run against an EXCLUSIVE, idle test server already serving manifold_5b KV
# on an idle RTX 4090 (timing is meaningless on a busy or smaller card), e.g.:
#
#   python3 tools/manifold_5b_prefill_test.py --base http://127.0.0.1:18080
#
# Sends one fresh long prompt (unique prefix, so nothing is reused) with
# max_tokens=1, so wall time is the prefill time, and asserts
# prompt_tokens / wall >= --min-tok-s (default 2000, the fixed-build class;
# the collapsed build measured 524).

import argparse
import json
import sys
import time
import urllib.request
import uuid

FILLER = ('The maintenance crew inspected the pump house each morning, recorded the '
          'pressure readings in a worn ledger, and checked the valves along the north '
          'wall before the river ferries began their first crossings of the day. ')


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def wait_idle(base, secs=60):
    deadline = time.time() + secs
    while time.time() < deadline:
        m = get_json(base + '/metrics')
        if m.get('live', {}).get('state') == 'idle' and not m.get('live', {}).get('queued'):
            return m
        time.sleep(1)
    raise RuntimeError('server did not go idle (exclusive test server required)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:18080', help='server base URL (no /v1)')
    ap.add_argument('--min-tok-s', type=float, default=2000.0, help='required prefill tok/s on an idle RTX 4090')
    ap.add_argument('--min-prompt', type=int, default=40000, help='required prompt tokens (42k class)')
    ap.add_argument('--repeats', type=int, default=1400, help='filler repetitions (~30 tokens each)')
    a = ap.parse_args()
    base = a.base.rstrip('/')

    wait_idle(base)
    models = get_json(base + '/v1/models')['data']
    require(models, 'no models reported')
    model = models[0]['id']
    print('model=' + model + ' min_tok_s=' + str(a.min_tok_s), flush=True)

    nonce = uuid.uuid4().hex[:12]
    prompt = ('Session nonce ' + nonce + '. ' + FILLER * a.repeats +
              'Write a short paragraph about harbour tides. Start now.')
    body = json.dumps({'model': model,
                       'messages': [{'role': 'user', 'content': prompt}],
                       'max_tokens': 1, 'temperature': 0}).encode()
    req = urllib.request.Request(base + '/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    wall = time.time() - t0
    u = d.get('usage', {})
    pt = u.get('prompt_tokens') or 0
    cached = u.get('prompt_tokens_details', {}).get('cached_tokens') or 0
    rate = pt / wall if wall > 0 else 0.0
    print('prompt=' + str(pt) + ' cached=' + str(cached) + ' wall=' + format(wall, '.1f') +
          's prefill=' + format(rate, '.0f') + ' tok/s (required >= ' + format(a.min_tok_s, '.0f') + ')', flush=True)
    require(pt >= a.min_prompt, 'prompt too small (' + str(pt) + ' < ' + str(a.min_prompt) + '); raise --repeats')
    require(cached <= pt // 10, 'prompt was mostly reused (cached=' + str(cached) + '); timing would be meaningless')
    require(rate >= a.min_tok_s, '5b prefill collapse: ' + format(rate, '.0f') + ' tok/s < ' + format(a.min_tok_s, '.0f'))
    print('PASS manifold_5b prefill >= ' + format(a.min_tok_s, '.0f') + ' tok/s', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001 - a test harness reports and exits nonzero
        print('FAIL: ' + str(e), flush=True)
        sys.exit(1)
