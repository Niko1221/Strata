"""Synthetic long-context follow-ups on an isolated local Strata server."""
import json
import random
import time
import requests

def benchmark(endpoint, output, target=132664):
    client = requests.Session()
    client.trust_env = False
    def post(route, body):
        response = client.post(endpoint + route, json=body, timeout=2700)
        response.raise_for_status()
        return response.json()

    def payload(messages):
        return dict(model='glimmer-q5', messages=messages, temperature=0,
                    reasoning_effort='low', chat_template_kwargs={'reasoning_effort':'low'},
                    max_tokens=156, stream=False)

    def run(label, messages, expected):
        start = time.monotonic()
        data = post('/v1/chat/completions', payload(messages))
        seconds = time.monotonic() - start
        choice = data['choices'][0]
        msg = choice['message']
        actual = (msg.get('content') or '').strip()
        row = dict(case=label, seconds=round(seconds,3), timings=data['timings'],
                   finish=choice['finish_reason'], valid=actual==expected,
                   prompt_tokens=data['usage']['prompt_tokens'],
                   completion_tokens=data['usage']['completion_tokens'])
        print(json.dumps(row), flush=True)
        with output.open('a') as f:
            print(json.dumps(row), file=f)
        return msg

    def user(content):
        return dict(role='user', content=content)

    rng = random.Random(214)
    records = [f"item {i:05d} depot {rng.randrange(100,999)} stock {rng.randrange(100,999)} status normal\n"
               for i in range(target//8)]
    codes = dict(north='JH7269', central='PX3814', south='VK9521')
    def first(count):
        rows = records[:count]
        for i,(key,value) in enumerate(codes.items()):
            rows[(1+i*9)*count//20] = f"AUDIT {key} seal {value}\n"
        return [user('Warehouse audit log. Only AUDIT records contain seals.\n' + ''.join(rows)
                     + 'Return the north seal only. No explanation or formatting.')]
    count = target//16
    for _ in range(4):
        size = post('/tokenize',payload(first(count)))['count']
        if abs(size-target)<32:
            break
        count = min(len(records),round(count*target/size))
    assert abs(size-target)<128, size
    print('records',count,'tokens',size,flush=True)
    history = first(count)
    history.append(run('cold',history,codes['north']))
    for i,key in enumerate(['central','south','north','south','central','north']):
        history.append(user(f'Audit step {i+1}. Consult the original warehouse records and check the AUDIT line for the {key} depot. Return only its seal, exactly as recorded, with no explanation, labels or formatting.'))
        history.append(run('follow'+str(i),history,codes[key]))

if __name__=='__main__':
    from pathlib import Path
    import sys
    out=Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    benchmark('http://127.0.0.1:19873',out)
