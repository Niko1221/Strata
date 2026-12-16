"""Cross-check JSON and SSE on an exclusive, idle Strata test server.

    python terminal/tools/kv_api_parity.py --port 11434 --slots 4 --run

Connects directly to loopback without credentials or redirects. Changes the
conversation cache and cancels requests. Does not start or configure a server.
Run separately for each engine configuration. Native logs must establish KV
mode, placement and drafting. This checks client results and observed slots.
HTTP metrics cannot confirm BDONE after cancellation. Pair with the slot
ownership tests and native traces before claiming engine release ordering.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import threading
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server_parts.anthropic_api import anthropic_collect
from serve.server_parts.openai_api import openai_collect


ROUTES = ('chat/completions', 'responses', 'messages')
CHAT, RESPONSES, MESSAGES = ROUTES


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def frames(lines):
    """Read Strata's single-data-line SSE frames, including keep-alive comments."""
    event = data = None
    for raw in lines:
        line = raw.decode('utf-8').rstrip('\r\n')
        if not line:
            if data is not None:
                yield event, data if data == '[DONE]' else json.loads(data)
            else:
                check(event is None, 'empty named event')
            event = data = None
        elif line.startswith('event:'):
            event = line[6:].strip()
        elif line.startswith('data:'):
            check(data is None, 'duplicate data line')
            data = line[5:].strip()
        else:
            check(line.startswith(':'), 'unexpected SSE line')
    check(event is None and data is None, 'truncated SSE frame')


def assemble(route, events):
    check(events, 'empty stream')
    for name, item in events:
        if item == '[DONE]':
            check(route == CHAT and name is None, 'misplaced [DONE]')
            continue
        check('error' not in item and name != 'response.failed', 'API stream failed')
        check(name is None if route == CHAT else name == item['type'], 'wrong SSE event')
    if route == CHAT:
        check(events[-1][1] == '[DONE]' and len(events) >= 3, 'missing Chat terminal')
        chunks = [item for _, item in events[:-1]]
        usage = chunks.pop()
        check(usage['choices'] == [] and usage.get('usage'), 'missing split usage')
        check(all(c['id'] == usage['id'] for c in chunks), 'interleaved Chat ids')
        check(all(c['choices'][0]['finish_reason'] is None for c in chunks[:-1]),
              'early Chat finish')
        chunks[-1]['usage'] = usage['usage']
        return openai_collect(chunks)
    names = [name for name, _ in events]
    if route == MESSAGES:
        check(names[0] == 'message_start' and names[-2:] == ['message_delta', 'message_stop']
              and names.count('message_stop') == names.count('message_start') == 1,
              'missing or duplicate Messages boundary')
        index, opened = 0, False
        for name, item in events[1:-2]:
            check(item['index'] == index, 'interleaved Messages blocks')
            if not opened:
                check(name == 'content_block_start', 'missing block start')
                opened = True
            elif name == 'content_block_stop':
                opened = False
                index += 1
            else:
                check(name == 'content_block_delta', 'unexpected block event')
        check(not opened, 'unclosed Messages block')
        return anthropic_collect(events)
    check(names[0] == 'response.created' and names[-1] == 'response.completed'
          and names.count('response.completed') == names.count('response.created') == 1,
          'missing or duplicate Responses boundary')
    result = events[-1][1]['response']
    check(result['id'] == events[0][1]['response']['id'], 'interleaved Responses ids')
    pieces = [''] * len(result['output'])
    for name, item in events:
        if name.endswith('.delta'):
            i = item['output_index']
            output = result['output'][i]
            channel = {'message': 'output_text', 'reasoning': 'reasoning_text',
                       'function_call': 'function_call_arguments'}[output['type']]
            check(name == f'response.{channel}.delta' and item['item_id'] == output['id'],
                  'misrouted Responses delta')
            pieces[i] += item['delta']
    for item, text in zip(result['output'], pieces):
        expected = item['arguments'] if item['type'] == 'function_call' else item['content'][0]['text']
        check(text == expected, 'Responses deltas differ from completed output')
    return result


def normalized(route, reply):
    """Exclude request-specific IDs, timings and the cache-hit/miss split."""
    usage = reply['usage']
    if route == CHAT:
        choice = reply['choices'][0]
        msg = choice['message']
        text, reasoning = msg.get('content') or '', msg.get('reasoning_content', '')
        calls = [(c['function']['name'], json.loads(c['function']['arguments']))
                 for c in msg.get('tool_calls', [])]
        tokens = usage['prompt_tokens'], usage['completion_tokens']
        check(choice['finish_reason'] == ('tool_calls' if calls else 'stop'), 'bad Chat finish')
    elif route == MESSAGES:
        blocks = reply['content']
        text = ''.join(b.get('text', '') for b in blocks)
        reasoning = ''.join(b.get('thinking', '') for b in blocks)
        calls = [(b['name'], b['input']) for b in blocks if b['type'] == 'tool_use']
        tokens = (usage['input_tokens'] + usage.get('cache_creation_input_tokens', 0)
                  + usage.get('cache_read_input_tokens', 0), usage['output_tokens'])
        check(reply['stop_reason'] == ('tool_use' if calls else 'end_turn'), 'bad Messages stop')
    else:
        check(reply['status'] == 'completed', 'incomplete Responses output')
        items = reply['output']
        text = ''.join(b['content'][0]['text'] for b in items if b['type'] == 'message')
        reasoning = ''.join(b['content'][0]['text'] for b in items if b['type'] == 'reasoning')
        calls = [(b['name'], json.loads(b['arguments'])) for b in items if b['type'] == 'function_call']
        tokens = usage['input_tokens'], usage['output_tokens']
    check(min(tokens) > 0, 'missing token usage')
    return text, reasoning, calls, tokens


def request(route, model, prompt, stream, mode):
    limit = 512 if mode == 'reason' else 128
    effort = 'low' if mode == 'reason' else 'none'
    body = dict(model=model, temperature=0, stream=stream)
    if route == RESPONSES:
        body.update(input=prompt, max_output_tokens=limit, reasoning={'effort': effort})
    else:
        body.update(messages=[dict(role='user', content=prompt)], max_tokens=limit)
        if route == CHAT:
            body.update(reasoning_effort=effort)
            if stream:
                body.update(stream_options={'include_usage': True})
        else:
            body['thinking'] = (dict(type='enabled', budget_tokens=256) if mode == 'reason'
                                else dict(type='disabled'))
    if mode == 'tool':
        schema = dict(type='object', properties={'code': {'type': 'string'}}, required=['code'])
        fn = dict(name='record_code', description='Record the requested code.')
        if route == MESSAGES:
            body.update(tools=[dict(**fn, input_schema=schema)], tool_choice={'type': 'any'})
        else:
            fn['parameters'] = schema
            tool = dict(type='function', function=fn) if route == CHAT else dict(type='function', **fn)
            body.update(tools=[tool], tool_choice='required')
    return body


class Client:
    def __init__(self, port):
        self.port = port

    @contextmanager
    def open(self, path, body=None):
        connection = HTTPConnection('127.0.0.1', self.port, timeout=180)
        try:
            if body is None:
                connection.request('GET', path)
            else:
                connection.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
            with connection.getresponse() as response:
                check(response.status == 200, f'{path} HTTP {response.status}')
                expected = 'text/event-stream' if body and body['stream'] else 'application/json'
                check(response.headers.get_content_type() == expected, f'{path} wrong media type')
                yield response
        finally:
            connection.close()

    def metrics(self):
        with self.open('/metrics') as response:
            return json.load(response)


def idle(live):
    return (live['state'] == 'idle' and not live['queued'] and not live.get('running')
            and all(slot['state'] == 'idle' for slot in live.get('slots', [])))


def cancel(client, model, phase, marker):
    before = client.metrics()
    check(idle(before['live']), 'busy before cancellation')
    prompt = marker + ' blue green red' * (1800 if phase == 'reading' else 32)
    prompt += '\nCount from 1 to 500, one number per line.'
    body = request(CHAT, model, prompt, True, 'text')
    body['max_tokens'] = 1024
    with client.open('/v1/' + CHAT, body) as stream:
        if phase == 'reading':
            deadline = time.monotonic() + 15
            while client.metrics()['live']['state'] != 'reading':
                check(time.monotonic() < deadline, 'missed prefill cancellation window')
                time.sleep(.02)
        else:
            for _, chunk in frames(stream):
                if chunk['choices'][0]['delta'].get('content'):
                    break
            else:
                raise RuntimeError('no text before cancellation')
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        after = client.metrics()
        if idle(after['live']) and after['totals']['requests'] > before['totals']['requests']:
            last = after['requests'][0]
            check(last['finish'] in ('cancel', 'disconnect'), 'disconnect did not cancel')
            check((last['output_tokens'] == 0) == (phase == 'reading'), 'wrong cancel phase')
            # The public view clears slot_live before the background BDONE wait.
            # A later full wave proves availability only, not handoff ordering.
            return {'phase': phase, 'finish': last['finish'], 'engine_release': 'unverified'}
        time.sleep(.05)
    raise RuntimeError('missing HTTP cancellation record')


def text_prompt(code):
    return f'Repeat {code} exactly 8 times, separated by spaces. Nothing else.'


def follow_up(route, model, stream, code, previous):
    """Repeat the actual first turn. The new question contains no client code."""
    question = 'Which code did I give you? Reply with that code only.'
    body = request(route, model, question, stream, 'text')
    body['input' if route == RESPONSES else 'messages'] = [
        dict(role='user', content=text_prompt(code)),
        dict(role='assistant', content=previous),
        dict(role='user', content=question),
    ]
    return body


def check_isolation(route, result, code, markers):
    serialized = json.dumps(result)
    check(not any(other in serialized for other in markers if other != code),
          f'{route} cross-client leakage')


def run(client, slots):
    initial = client.metrics()
    check(idle(initial['live']), 'requires an exclusive idle server')
    check((initial['live'].get('parallel') or 1) == slots, 'effective slot count mismatch')
    model = initial['engine']['model']
    markers = [uuid.uuid4().hex[:8] for _ in range(6)]
    cancelled = {phase: uuid.uuid4().hex[:8] for phase in ('reading', 'generating')}
    all_markers = markers + list(cancelled.values())
    history = []

    def ask(i, stream, mode, barrier):
        route = ROUTES[i % 3]
        code = markers[i]
        if mode == 'follow':
            body = follow_up(route, model, stream, code, history[i][0])
        else:
            prompt = {'text': text_prompt(code),
                      'tool': f'Call record_code once with code "{code}".',
                      'reason': f'Think about 17 times 29. Then answer with only this code: {code}.'}[mode]
            body = request(route, model, prompt, stream, mode)
        barrier.wait(timeout=10)
        with client.open('/v1/' + route, body) as response:
            if stream:
                events = []
                for event in frames(response):
                    events.append(event)
                    if i == 0:
                        time.sleep(.01)
                reply = assemble(route, events)
            else:
                reply = json.load(response)
        result = normalized(route, reply)
        text, reasoning, calls, _ = result
        check_isolation(route, result, code, all_markers)
        if mode == 'tool':
            check(calls == [('record_code', {'code': code})], f'{route} incorrect tool call')
        else:
            check(code in text and not calls, f'{route} missing client marker')
            check(bool(reasoning.strip()) == (mode == 'reason'), f'{route} wrong reasoning mode')
        return result

    def wave(pool, mode, reverse):
        barrier = threading.Barrier(len(markers))
        jobs = [pool.submit(ask, i, bool(i % 2) != reverse, mode, barrier) for i in range(len(markers))]
        peak = 0
        while not all(job.done() for job in jobs):
            live = client.metrics()['live']
            active = sum(s['state'] != 'idle' for s in live.get('slots', []))
            peak = max(peak, active if slots > 1 else int(live['state'] in ('reading', 'generating')))
            time.sleep(.03)
        replies = [job.result() for job in jobs]
        check(peak == slots, f'observed only {peak}/{slots} occupied slots')
        return replies

    with ThreadPoolExecutor(max_workers=len(markers)) as pool:
        for mode in ('text', 'follow', 'tool', 'reason'):
            reference = wave(pool, mode, False)
            check(reference == wave(pool, mode, True), f'{mode} SSE/JSON mismatch after slot reuse')
            if mode == 'text':
                history = reference
                cancellations = [cancel(client, model, phase, marker) for phase, marker in cancelled.items()]
    final = client.metrics()
    check(idle(final['live']), 'requests still active')
    check(final['engine']['gen'] == initial['engine']['gen'], 'engine restarted during test')
    return {'slots': slots, 'paired_requests': 24, 'cancellations': cancellations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=11434)
    parser.add_argument('--slots', type=int, choices=(1, 2, 4), default=4)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('Dry run. No network traffic. Use --run only on an exclusive local test server.')
        return
    print(json.dumps(run(Client(args.port), args.slots)))


if __name__ == '__main__':
    main()
