"""Offline tests of HTTP smoke-test orchestration and safety defaults."""
from collections import OrderedDict
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # runnable as tools/test_x.py from the repo root too

from tools.conversation_cache_http_smoke import run


class FakeClient:
    def __init__(self):
        self.history = []
        self.cache = OrderedDict()

    def metrics(self):
        return {'live': {'state': 'idle', 'queued': 0},
                'engine': {'model': 'fake', 'conversation_cache_slots': 4, 'conversation_cache_mib': 8192},
                'requests': self.history[::-1]}

    def request(self, model, content, stream=False, count=8):
        reused = 100 if content in self.cache else 0
        self.cache.pop(content, None)
        self.cache[content] = True
        while len(self.cache) > 5:  # active plus four parked entries
            self.cache.popitem(last=False)
        self.history.append({'time': len(self.history) + 1, 'reused': reused, 'output_tokens': 5,
                             'finish': 'disconnect' if stream else 'stop'})
        data = {'choices': [{'delta': {'content': '1'}}]} if stream else {
            'choices': [{'message': {'role': 'assistant', 'content': 'blue'}}]}
        return io.BytesIO((('data: ' if stream else '') + json.dumps(data) + '\n').encode())


class NcxClient(FakeClient):
    def __init__(self, reuse=(0, 8192, 0, 8192, 0), restored='blue'):
        super().__init__()
        self.reuse = iter(reuse)
        self.restored = restored

    def metrics(self):
        metrics = super().metrics()
        metrics['engine'] = {'model': 'fake', 'engine': 'ncx-serve-0', 'prefix_cache': 1}
        return metrics

    def request(self, model, content):
        response = super().request(model, content)
        self.history[-1]['reused'] = next(self.reuse)
        if len(self.history) == 4:
            return io.BytesIO(response.read().replace(b'blue', self.restored.encode()))
        return response


class HttpSmoke(unittest.TestCase):
    def test_ncx_without_slot_telemetry(self):
        client = NcxClient()
        result = run(client, ncx=True)
        self.assertEqual([r['name'] for r in result['records']], ['A', 'A-warm', 'B', 'A-restored', 'A-edited'])
        short, original, edited = client.cache
        self.assertLess(len(short), 256)
        self.assertEqual(edited, original.replace('blue square', 'yellow square', 1))

    def test_ncx_rejects_lost_or_stale_checkpoints(self):
        for reuse, error in [((0, 0), 'warm checkpoint'),
                             ((0, 8192, 0, 0), 'lost A checkpoint'),
                             ((0, 8192, 0, 4096), 'lost A checkpoint'),
                             ((0, 8192, 0, 8192, 8192), 'stale checkpoint')]:
            with self.subTest(reuse=reuse), self.assertRaisesRegex(RuntimeError, error):
                run(NcxClient(reuse), ncx=True)

    def test_ncx_checks_output_even_on_hit(self):
        with self.assertRaisesRegex(RuntimeError, 'restored A output mismatch'):
            run(NcxClient(restored='green'), ncx=True)

    def test_ncx_refuses_batched_sessions_before_sending_a_request(self):
        class BatchClient(NcxClient):
            def metrics(self):
                data = super().metrics()
                data['engine']['batch_slots'] = 4
                return data

        client = BatchClient()
        with self.assertRaisesRegex(RuntimeError, 'conversation parking'):
            run(client, ncx=True)
        self.assertFalse(client.history)

    def test_ncx_refuses_other_engines(self):
        client = FakeClient()
        with self.assertRaisesRegex(RuntimeError, 'requires NCX'):
            run(client, ncx=True)
        self.assertFalse(client.history)

    def test_orchestration_offline(self):
        result = run(FakeClient())
        self.assertEqual(len(result['records']), 12)
        self.assertEqual(result['records'][-1]['name'], 'cancelled-A-restored')
        self.assertGreater(result['records'][-1]['reused'], 0)

    def test_busy_server_receives_no_requests(self):
        client = Mock()
        client.metrics.return_value = {'live': {'state': 'generating', 'queued': 0}}
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            run(client)
        client.request.assert_not_called()

    def test_disabled_cache_receives_no_requests(self):
        client = Mock()
        client.metrics.return_value = {'live': {'state': 'idle', 'queued': 0}, 'engine': {}}
        with self.assertRaisesRegex(RuntimeError, 'enabled cache'):
            run(client)
        client.request.assert_not_called()

    def test_dry_run_does_not_connect_or_create_output(self):
        with tempfile.TemporaryDirectory(prefix='strata-http-dry-') as directory:
            output = Path(directory) / 'not-created.json'
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('conversation_cache_http_smoke.py')),
                                     '--url', 'invalid://not-a-server', '--output', str(output)],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('No network traffic', result.stdout)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
