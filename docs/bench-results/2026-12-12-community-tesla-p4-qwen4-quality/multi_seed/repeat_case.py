#!/usr/bin/env python3
"""Generic multi-seed repeat for reasoning_ladder cases.
Usage: repeat_case.py <url> <tier> <K> [--effort LEVEL] [src_index ...]
Repeats matching cases K times (temp 0.7, seeds 1..K), scoring identical to the ladder.
src_index values: exact ids from the ladder jsonl; omit to repeat the whole tier."""
import json, sys, os, urllib.request, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ladder'))
import reasoning_ladder as rl

args = sys.argv[1:]
URL, TIER, K = args[0], args[1], int(args[2])
EFF = None
if len(args) > 3 and args[3] == '--effort':
    EFF = args[4]; args = args[:3] + args[5:]
IDS = set(args[3:])
cs = [c for c in rl.cases() if c['tier'] == TIER and (not IDS or c['src_index'] in IDS)]
out = (os.path.join(os.path.dirname(os.path.abspath(__file__)),
       f'repeat-{TIER}-'
       f'{"-".join(sorted(IDS)) if IDS else "all"}{"-"+EFF if EFF else ""}.jsonl'))

def ask_seed(c, seed):
    payload = {'messages': [{'role': 'user', 'content': c['prompt']}],
               'temperature': 0.7, 'seed': seed, 'max_tokens': 16384}
    if EFF:
        payload['reasoning_effort'] = EFF
    req = urllib.request.Request(URL + '/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=16384 * 3 + 60).read())
    dt = time.time() - t0
    ch = r['choices'][0]
    ans, err = rl.parse_json_answer(ch['message'].get('content'), TIER)
    return {'seed': seed, 'tier': TIER, 'gold': c['gold'], 'src_index': c['src_index'],
            'passed': ans == c['gold'], 'answer': ans, 'parse_error': err,
            'finish_reason': ch.get('finish_reason'), 'wall_s': round(dt, 1)}

f = open(out, 'a')
for c in cs:
    p = 0
    for seed in range(1, K + 1):
        row = ask_seed(c, seed)
        f.write(json.dumps(row) + '\n'); f.flush()
        p += int(row['passed'])
        print(f"{row['src_index']} seed={seed} -> {'PASS' if row['passed'] else 'FAIL'} "
              f"gold={row['gold']} got={row['answer']} {row['wall_s']}s", flush=True)
    print(f'== {c["src_index"]}: {p}/{K}', flush=True)
f.close()
