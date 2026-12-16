"""Offline contract checks against the server's actual event producers."""
import io
import json
from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import kv_api_parity as api
from serve.frontend import Event, ToolCall
from serve.responses import Assembler
from serve.server import anthropic_events, openai_chunks


def events(route, pieces):
    done = dict(finish='stop', completion_tokens=7, reused=4, prompt_tokens=10)
    service = Mock()
    service.model_for.return_value = 'local'
    service.run.return_value = [('event', p) for p in pieces] + [('done', done)]
    args = (service, {}, range(10), True, None, 100, None)
    if route == api.CHAT:
        chunks = list(openai_chunks(*args))
        last = chunks[-1]
        chunks.append(dict(id=last['id'], choices=[], usage=last.pop('usage')))
        return [(None, chunk) for chunk in chunks + ['[DONE]']]
    if route == api.MESSAGES:
        return list(anthropic_events(*args))
    asm = Assembler({}, 'local', 10, {}, False)
    output = asm.start()
    for piece in pieces:
        output.extend(asm.feed(piece))
    return [(event['type'], event) for event in output + asm.finish(done)]


class ApiParity(unittest.TestCase):
    def test_reasoning_and_text_across_all_protocols(self):
        pieces = [Event('reasoning', 'why'), Event('content', 'te'), Event('content', 'xt')]
        for route in api.ROUTES:
            with self.subTest(route=route):
                reply = api.assemble(route, events(route, pieces))
                self.assertEqual(api.normalized(route, reply), ('text', 'why', [], (10, 7)))

    def test_tool_argument_fragments(self):
        call = ToolCall('record_code', {'code': 'abc'})
        pieces = [Event('tool_start', call=call), Event('tool_args', '{"code":', call),
                  Event('tool_args', '"abc"}', call), Event('tool_call', call=call)]
        for route in api.ROUTES:
            with self.subTest(route=route):
                reply = api.assemble(route, events(route, pieces))
                self.assertEqual(api.normalized(route, reply),
                                 ('', '', [('record_code', {'code': 'abc'})], (10, 7)))

    def test_error_endings_fail_even_after_output(self):
        endings = {api.CHAT: [(None, {'error': {'message': 'failed'}}), (None, '[DONE]')],
                   api.MESSAGES: [('error', {'type': 'error', 'error': {}})],
                   api.RESPONSES: [('response.failed', {'type': 'response.failed'})]}
        for route, tail in endings.items():
            full = events(route, [Event('content', 'hello')])
            with self.subTest(route=route):
                with self.assertRaisesRegex(RuntimeError, 'API stream failed'):
                    api.assemble(route, full[:-2] + tail)
                with self.assertRaises(RuntimeError):
                    api.assemble(route, full[:-1])

    def test_misrouted_deltas(self):
        for route in api.ROUTES:
            chunks = events(route, [Event('content', 'valid')])
            if route == api.CHAT:
                chunks[0][1]['id'] = 'wrong'
            elif route == api.RESPONSES:
                next(d for n, d in chunks if n.endswith('.delta'))['delta'] = 'wrong'
            else:
                chunks[2][1]['index'] = 1
            with self.subTest(route=route), self.assertRaises(RuntimeError):
                api.assemble(route, chunks)

    def test_keepalive_and_truncation(self):
        wire = b': keep-alive\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n'
        self.assertEqual(list(api.frames(io.BytesIO(wire))), [('message_stop', {'type': 'message_stop'})])
        with self.assertRaisesRegex(RuntimeError, 'truncated'):
            list(api.frames(io.BytesIO(wire[:-1])))

    def test_idle_before_bdone_does_not_prove_release(self):
        idle = {'state': 'idle', 'queued': 0}
        before = {'live': idle, 'totals': {'requests': 0}}
        client = Mock()
        for phase, count in [('reading', 0), ('generating', 3)]:
            for finish in ('disconnect', 'stop'):
                with self.subTest(phase=phase, finish=finish):
                    client.open.return_value = io.BytesIO(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                    during = [{'live': {'state': 'reading'}}] if phase == 'reading' else []
                    after = {'live': dict(idle, slots=[{'state': 'idle', 'held_tokens': 0}]),
                             'totals': {'requests': 1},
                             'requests': [{'finish': finish, 'output_tokens': count}]}
                    client.metrics.side_effect = [before, *during, after]
                    if finish == 'stop':
                        with self.assertRaisesRegex(RuntimeError, 'did not cancel'):
                            api.cancel(client, 'm', phase, 'marker')
                    else:
                        report = api.cancel(client, 'm', phase, 'marker')
                        self.assertEqual(report['engine_release'], 'unverified')
                        body = client.open.call_args.args[1]
                        self.assertTrue(body['messages'][0]['content'].startswith('marker '))

    def test_followup_uses_actual_history_without_repeating_marker_in_question(self):
        for route in api.ROUTES:
            body = api.follow_up(route, 'm', True, 'unit_marker', 'unit_marker x8')
            history = body['input' if route == api.RESPONSES else 'messages']
            self.assertEqual([m['role'] for m in history], ['user', 'assistant', 'user'])
            self.assertEqual(history[0]['content'], api.text_prompt('unit_marker'))
            self.assertEqual(history[1]['content'], 'unit_marker x8')
            self.assertNotIn('unit_marker', history[2]['content'])

    def test_cancelled_markers_in_any_output_channel_are_rejected(self):
        markers = ['mine', 'other', 'cancel_read', 'cancel_decode']
        for foreign in markers[1:]:
            for output in [('mine ' + foreign, '', []), ('mine', foreign, []),
                           ('mine', '', [('record_code', {'code': foreign})])]:
                with self.assertRaisesRegex(RuntimeError, 'cross-client leakage'):
                    api.check_isolation(api.CHAT, output, 'mine', markers)

    def test_cross_client_leakage_rejected(self):
        client = Mock()
        client.metrics.return_value = {'live': dict(state='idle', parallel=4, queued=0),
                                       'engine': {'model': 'm'}}

        @contextmanager
        def reply(path, body):
            route = path.removeprefix('/v1/')
            wire = events(route, [Event('content', 'wrong')])
            if body['stream']:
                chunks = []
                for name, item in wire:
                    event = f'event: {name}\n' if name else ''
                    data = item if item == '[DONE]' else json.dumps(item)
                    chunks.append(f'{event}data: {data}\n\n')
                yield io.BytesIO(''.join(chunks).encode())
            else:
                yield io.BytesIO(json.dumps(api.assemble(route, wire)).encode())

        client.open = reply
        with self.assertRaisesRegex(RuntimeError, 'missing client marker'):
            api.run(client, 4)

    def test_no_requests_by_default_or_when_busy_or_downsized(self):
        with patch.object(sys, 'argv', ['kv_api_parity.py']), patch.object(api, 'HTTPConnection') as conn:
            api.main()
            conn.assert_not_called()
        client = Mock()
        for state in ('idle', 'generating'):
            client.metrics.return_value = {'live': {'state': state, 'parallel': 2, 'queued': 0}}
            with self.assertRaises(RuntimeError):
                api.run(client, 4)
        client.open.assert_not_called()


if __name__ == '__main__':
    unittest.main()
