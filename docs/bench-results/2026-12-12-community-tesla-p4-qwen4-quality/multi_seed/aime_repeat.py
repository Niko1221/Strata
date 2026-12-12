#!/usr/bin/env python3
"""Multi-seed AIME repeats (pass@k protocol): temp 0.7, seeds 1..K, 3 AIME cases.
Reuses reasoning_ladder cases()/parse so prompts+scoring are identical."""
import json, sys, os, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ladder'))
import reasoning_ladder as rl

URL = sys.argv[1]
TAG = sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'aime-repeat-{TAG}.jsonl')
cases = [c for c in rl.cases() if c['tier'] == 'aime']

def ask_seed(c, seed, budget):
    payload = {'messages': [{'role': 'user', 'content': c['prompt']}],
               'temperature': 0.7, 'seed': seed, 'max_tokens': budget}
    req = urllib.request.Request(URL + '/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=budget * 3 + 60).read())
    dt = time.time() - t0
    ch = r['choices'][0]
    ans, err = rl.parse_json_answer(ch['message'].get('content'), 'aime')
    return {'seed': seed, 'gold': c['gold'], 'src_index': c['src_index'],
            'passed': ans == c['gold'], 'answer': ans, 'parse_error': err,
            'finish_reason': ch.get('finish_reason'), 'wall_s': round(dt, 1)}

f = open(out_path, 'a')
tally = {}
for c in cases:
    p = t = 0
    for seed in range(1, K + 1):
        row = ask_seed(c, seed, 16384)
        f.write(json.dumps(row) + '\n'); f.flush()
        p += int(row['passed']); t += 1
        print(f"{c['src_index']} seed={seed} -> {'PASS' if row['passed'] else 'FAIL'} "
              f"gold={row['gold']} got={row['answer']} {row['wall_s']}s", flush=True)
    tally[c['src_index']] = f'{p}/{t}'
    print(f'== {c["src_index"]}: {p}/{K}', flush=True)
print('TALLY:', json.dumps(tally), flush=True)
f.close()
