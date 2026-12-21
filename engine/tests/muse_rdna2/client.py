"""Bounded local streaming probes. Import run() with an in-memory key."""
import base64
import hashlib
import io
import json
import time
import urllib.request as http

MODEL = 'muse-glimmer-1.5-30b'


def image(color):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (224, 224), 'white')
    draw = ImageDraw.Draw(im)
    shape = draw.ellipse if color == 'red' else draw.rectangle
    shape((22, 22, 202, 202), fill=color)
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    return dict(type='image_url', image_url={'url': url})


def run(port, key, case, temp=0, limit=40):
    label = case
    if case.endswith('_long'):
        case = case[:-5]
        limit = 160
    common = [dict(role='system', content='You are a coding assistant. ' +
                   'Review the changed files and keep the public API stable. ' * 16),
              dict(role='user', content='Which Python type is immutable, tuple or list?'),
              dict(role='assistant', content='tuple')]
    prompts = dict(code='Write a Python binary search function. Include a docstring.',
                   prose='Describe how rain forms in clouds in three short sentences.',
                   turn1='Give two examples of tuple literals.',
                   turn2='Give two examples of list literals.',
                   tool='Call get_weather once for Seattle. Use the tool.',
                   ready='Reply with only the word READY.')
    opts = {}
    history = common if case.startswith('turn') else [
        dict(role='system', content='You are a helpful assistant.')]
    planted = {'swa1': 'two', 'swa3': 'three'}
    if case in planted:
        # Tests logical sliding-window behavior (~2190 tokens > sw_win=2048);
        # physical 4096-cell ring wrap requires --capacity 8192 and >4096 tokens.
        history = []
        content = ' one' * 1980 + ' ' + planted[case] + ' four' * 210
        content += ' Repeat only the word between one and four.'
        limit = 8
    elif case in ('red', 'blue', 'recall'):
        content = [image('blue' if case == 'blue' else 'red'),
                   dict(type='text', text='What color and shape is on the white background? Only name the color and shape.')]
        history = []
        if case == 'recall':
            history = [dict(role='user', content=content), dict(role='assistant', content='red circle')]
            content = 'Name the color in the earlier image in one word.'
        limit = 112
    else:
        content = prompts[case]
    if case == 'tool':
        opts.update(tools=[dict(type='function', function=dict(name='get_weather', description='Weather lookup',
                    parameters=dict(type='object', properties={'city': {'type': 'string'}}, required=['city'])))],
                    tool_choice='auto')
        limit = 144
    if temp:
        opts.update(top_p=0.9, frequency_penalty=0.15, presence_penalty=0.1, seed=42)
    data = dict(model=MODEL, messages=history + [dict(role='user', content=content)],
                max_tokens=limit, stream=True, stream_options=dict(include_usage=True),
                temperature=temp, reasoning_effort='low', **opts)
    req = http.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(data).encode(),
                       {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    start = time.monotonic()
    first = kind = None
    answer = reasoning = name = args = ''
    finish_reason = None
    timing = {}
    with http.urlopen(req, timeout=45) as stream:
        for line in stream:
            if not line.startswith(b'data:'):
                continue
            payload = line[5:].strip()
            if payload == b'[DONE]':
                break
            row = json.loads(payload)
            if 'error' in row:
                raise RuntimeError('SSE error')
            timing.update(row.get('timings') or {})
            for choice in row.get('choices', []):
                if choice.get('finish_reason') is not None:
                    finish_reason = choice['finish_reason']
                d = choice['delta']
                answer += d.get('content') or ''
                reasoning += d.get('reasoning_content') or d.get('reasoning') or ''
                for call in d.get('tool_calls', []):
                    f = call.get('function', {})
                    name += f.get('name') or ''
                    args += f.get('arguments') or ''
                if first is None and (answer or reasoning or name or args):
                    first = time.monotonic() - start
                    kind = "reasoning" if reasoning else ("answer" if answer else "tool")
        else:
            raise RuntimeError('incomplete stream')
    wanted = dict(red=['red','circle'], blue=['blue','square'], recall=['red'], ready=['ready'])
    if case == 'tool':
        ok = (finish_reason in ('tool_calls', 'stop') and
              name == 'get_weather' and json.loads(args)['city'] == 'Seattle')
    elif case in planted:
        ok = (finish_reason in ('stop', 'length') and
              answer.strip().lower() == planted[case])
    else:
        ok = (first is not None and
              finish_reason in ('stop', 'length') and
              bool(answer.strip()) and
              all(w in answer.lower() for w in wanted.get(case, [])))
    digest = hashlib.sha256(json.dumps([reasoning, answer, name, args]).encode()).hexdigest()
    return dict(case=label, temp=temp, first_kind=kind, finish_reason=finish_reason,
                answer_hash=hashlib.sha256(answer.encode()).hexdigest(),
                reason_hash=hashlib.sha256(reasoning.encode()).hexdigest(),
                answer_chars=len(answer), reason_chars=len(reasoning), wall=round(time.monotonic()-start, 4),
                first_delta=round(first, 4) if first else None, digest=digest, ok=ok,
                **{k: v for k, v in timing.items() if isinstance(v, (float, int))})


if __name__ == '__main__':
    import argparse
    import os

    parser = argparse.ArgumentParser(description='Local Muse probes on an already guarded, idle test server')
    parser.add_argument('cases', help='Comma-separated names. Append + for sampled requests.')
    parser.add_argument('--port', type=int, default=18081)
    args = parser.parse_args()
    for name in args.cases.split(','):
        result = run(args.port, os.environ['STRATA_API_KEY'], name.rstrip('+'), .7 if name.endswith('+') else 0)
        print(json.dumps(result), flush=True)
        if not result['ok']:
            raise SystemExit(1)
        time.sleep(1)
