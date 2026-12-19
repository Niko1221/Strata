#!/usr/bin/env python3
"""Reasoning ladder (MMLU-Pro -> GPQA Diamond MC -> AIME 2025) with strict JSON scoring.

No lm-eval/datasets dependency: cases fetched from HF datasets-server into local JSON files
and sampled deterministically (seed 42).  Writes resumable JSONL checkpoints; rerun the
same command to continue.  Usage:
  python3 reasoning_ladder.py http://127.0.0.1:8080 --tag hy4-2048-think --budget 2048 --mode think
  python3 reasoning_ladder.py http://127.0.0.1:8080 --tag hy4-off --budget 2048 --mode off
"""
import argparse, json, math, os, random, re, sys, time, urllib.request

BASEDIR = os.path.dirname(os.path.abspath(__file__))
N = {'mmlu': 8, 'gpqa': 12, 'aime': 3}  # pilot: 23 cases per run


def parse_json_answer(text, tier):
    t = (text or '').strip()
    try:
        obj = json.loads(t)
        ans = obj.get('answer') if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r'\{\s*"answer"\s*:\s*"([^"]+)"\s*\}', t)
        ans = m.group(1) if m else None
        if tier == 'aime' and ans is None:
            m = re.search(r'\\boxed\{([^}]+)\}', t)
            ans = m.group(1) if m else None
    if ans is None:
        return None, 'parse_fail'
    if tier == 'aime':
        try:
            return int(str(ans).strip()), None
        except Exception:
            return None, 'parse_fail'
    a = str(ans).strip().upper()
    return a if len(a) == 1 and 'A' <= a <= 'J' else None, 'bad_option'


def cases():
    d = json.load(open(BASEDIR + '/reasoning-data.json'))
    m = json.load(open(BASEDIR + '/mmlu-sample.json'))
    rng = random.Random(42)
    out = []
    for tier, pool, n in [('mmlu', m, N['mmlu']),
                          ('gpqa', d['gpqa'], N['gpqa']),
                          ('aime', d['aime'], N['aime'])]:
        sample = rng.sample(pool, min(n, len(pool)))
        for k, row in enumerate(sample):
            key = row.get('id', row.get('question_id', pool.index(row)))
            if tier == 'mmlu':
                opts = row['options']
                letters = 'ABCDEFGHIJ'[:len(opts)]
                prompt = ('Answer this multiple-choice question. Respond with ONLY a JSON object '
                          '{"answer": "LETTER"} where LETTER is one of ' + ', '.join(letters) + '.\n\n'
                          + row['question'] + '\n\n' + '\n'.join(f'{l}) {o}' for l, o in zip(letters, opts))
                          + '\n\nFinal line: {"answer": "LETTER"}')
                gold = letters[row['answer_index']]
            elif tier == 'gpqa':
                prob = row['problem']
                prob = re.sub(r'\n*Please write your final answer.*$', '', prob).strip()
                prompt = ('Answer this multiple-choice question. Respond with ONLY a JSON object '
                          '{"answer": "LETTER"} where LETTER is one of A,B,C,D.\n\n' + prob
                          + '\n\nFinal line: {"answer": "LETTER"}')
                gold = row['solution'].strip().strip('\\').replace('boxed', '')
                mm = re.search(r'([A-D])', gold[::-1])
                gold = (mm.group(1) if mm else gold.strip('{}'))[:1].upper()
            else:
                prompt = ('Solve this competition math problem. Respond with ONLY a JSON object '
                          '{"answer": "NUMBER"} where NUMBER is the final integer answer.\n\n'
                          + row['problem'] + '\n\nFinal line: {"answer": "NUMBER"}')
                gold = int(row['answer'])
            out.append({'tier': tier, 'gold': gold, 'prompt': prompt,
                        'src_index': f'{tier}-{key}-{k}'})
    return out


def ask(url, c, budget, mode, effort=None, temperature=0.0, top_p=None, top_k=None):
    payload = {'messages': [{'role': 'user', 'content': c['prompt']}],
               'temperature': temperature, 'seed': 1, 'max_tokens': budget}
    if top_p is not None:
        payload['top_p'] = top_p
    if top_k is not None:
        payload['top_k'] = top_k
    if effort:
        payload['reasoning_effort'] = effort
    if mode == 'off':
        payload['chat_template_kwargs'] = {'enable_thinking': False}
    req = urllib.request.Request(url + '/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=budget * 3 + 60).read())
    dt = time.time() - t0
    ch = r['choices'][0]
    msg = ch['message']
    ans, err = parse_json_answer(msg.get('content'), c['tier'])
    return {'tier': c['tier'], 'gold': c['gold'], 'src_index': c['src_index'],
            'passed': ans == c['gold'], 'answer': ans, 'parse_error': err,
            'finish_reason': ch.get('finish_reason'), 'wall_s': round(dt, 1),
            'reasoning_chars': len(msg.get('reasoning_content') or ''),
            'content': (msg.get('content') or '')[:300],
            'usage': r.get('usage')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('url')
    p.add_argument('--tag', required=True)
    p.add_argument('--budget', type=int, default=2048)
    p.add_argument('--mode', choices=['think', 'off'], default='think')
    p.add_argument('--effort', choices=['low', 'medium', 'high', 'xhigh'], default=None,
                   help='reasoning_effort sent to the server (think mode only)')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=None)
    p.add_argument('--top-k', type=int, default=None)
    p.add_argument('--dry-run', action='store_true',
                   help='only list cases still missing; no server requests and no summary rewrite')
    a = p.parse_args()
    cs = cases()
    out = f"{BASEDIR}/reasoning-{a.tag}.jsonl"
    done = {}
    if os.path.exists(out):
        for line in open(out):
            try:
                x = json.loads(line); done[(x['tier'], x['src_index'])] = x
            except Exception: pass
    todo = [c for c in cs if (c['tier'], c['src_index']) not in done]
    print(f'{a.tag}: {len(todo)} remaining of {len(cs)}; writing {out}', flush=True)
    if not todo:
        print(f'{a.tag}: all {len(cs)} cases already present; skipping server work.', flush=True)
    if a.dry_run:
        print('pending cases: ' + json.dumps([(c['tier'], c['src_index']) for c in todo],
                                            ensure_ascii=False), flush=True)
        return
    f = open(out, 'a')
    for i, c in enumerate(todo, 1):
        try:
            res = ask(a.url, c, a.budget, a.mode,
                      a.effort if a.mode == 'think' else None,
                      a.temperature, a.top_p, a.top_k)
        except Exception as e:
            res = {'tier': c['tier'], 'gold': c['gold'], 'src_index': c['src_index'],
                   'passed': False, 'error': str(e)[:250]}
        f.write(json.dumps(res, ensure_ascii=False) + '\n'); f.flush()
        print(f"{i}/{len(todo)} {c['tier']:5} {'PASS' if res.get('passed') else 'FAIL'} "
              f"gold={c['gold']} got={res.get('answer')} {res.get('finish_reason','')}", flush=True)
    f.close()
    rows = [json.loads(l) for l in open(out)]
    stats = {}
    for r in rows:
        s = stats.setdefault(r['tier'], [0, 0, 0, 0.0])
        s[0] += int(bool(r.get('passed'))); s[1] += 1
        s[2] += int(bool(r.get('finish_reason') == 'length'))
        s[3] += float(r.get('wall_s') or 0)
    summary = {'tag': a.tag, 'budget': a.budget, 'mode': a.mode,
               'stats': {k: {'passed': v[0], 'total': v[1], 'truncated': v[2],
                             'wall_s': round(v[3], 1)} for k, v in sorted(stats.items())}}
    print('SUMMARY: ' + json.dumps(summary, ensure_ascii=False), flush=True)
    json.dump(summary, open(f"{BASEDIR}/reasoning-{a.tag}-summary.json", 'w'), indent=2)

if __name__ == '__main__':
    main()
