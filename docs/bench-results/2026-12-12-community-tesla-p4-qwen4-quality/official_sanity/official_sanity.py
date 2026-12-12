#!/usr/bin/env python3
"""Run the OFFICIAL Strata standard-v1 sanity (quality) track against a live server,
using the repo's own evaluator (strata_cli.bench_standard.evaluate)."""
import json, sys, urllib.request, glob, copy
sys.path.insert(0, '/srv/Strata/terminal')
from strata_cli.bench_standard import evaluate as bs_evaluate  # repo's official scorer

BASE = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080'
NO_THINK = '--no-think' in sys.argv
EFFORT = None
if '--effort' in sys.argv:
    EFFORT = sys.argv[sys.argv.index('--effort') + 1]

reqs = sorted(glob.glob('/srv/Strata/terminal/bench/prompts/standard-v1/requests/sanity-*.json'))
results = []
for path in reqs:
    spec = json.load(open(path))
    payload = {'messages': copy.deepcopy(spec['messages']),
               'temperature': 0, 'seed': spec.get('seed', 1),
               'max_tokens': spec.get('max_output_tokens', 2048)}
    if spec.get('tools'):
        payload['tools'] = spec['tools']
        payload['tool_choice'] = spec.get('tool_choice', 'auto')
    if EFFORT:
        payload['reasoning_effort'] = EFFORT
    if NO_THINK:
        payload['chat_template_kwargs'] = {'enable_thinking': False}
    try:
        r = json.loads(urllib.request.urlopen(
            urllib.request.Request(BASE + '/v1/chat/completions',
                                   data=json.dumps(payload).encode(),
                                   headers={'Content-Type': 'application/json'}), timeout=300).read())
        ch = r['choices'][0]['message']
        fr = r['choices'][0].get('finish_reason', 'stop')
        finish = {'stop': 'completed', 'tool_calls': 'completed', 'length': 'truncated'}.get(fr, fr)
        calls = [{'name': t['function']['name'],
                  'arguments': t['function']['arguments']}
                 for t in (ch.get('tool_calls') or [])]
        verdict = bs_evaluate(spec, finish, ch.get('content') or '', calls)
        results.append({'id': spec['id'], 'category': spec['category'],
                        'passed': bool(verdict.get('passed')),
                        'got': {'content': (ch.get('content') or '')[:120],
                                'tool_calls': [c['name'] for c in calls]}})
    except Exception as e:
        results.append({'id': spec['id'], 'category': spec['category'], 'passed': False, 'got': str(e)[:120]})
    print(f"{spec['id']:11} {spec['category']:11} -> {'PASS' if results[-1]['passed'] else 'FAIL'}  {results[-1]['got']}")

cats = {}
for x in results:
    c = cats.setdefault(x['category'], [0, 0]); c[1] += 1; c[0] += int(x['passed'])
print('\nSUMMARY: %d/%d | ' % (sum(r['passed'] for r in results), len(results))
      + ' | '.join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(cats.items())))
