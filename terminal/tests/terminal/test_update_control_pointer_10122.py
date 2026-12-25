"""An older cached Control must not make an installed desktop bundle look out of date."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import engine_component as ec, feed, updater  # noqa: E402


class ControlVersionDecision(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.pointer = self.root / 'control' / 'active.json'
        self.pointer.parent.mkdir()
        self.running = self.root / 'VERSION'
        patch = mock.patch.object(ec, 'RUNTIME_VERSION_FILE', self.running)
        patch.start()
        self.addCleanup(patch.stop)
        self.ctx = SimpleNamespace(components=self.root, hardware={'platform': 'linux-x86_64'})

    def report(self, cached, running, offered):
        self.pointer.unlink(missing_ok=True)
        self.running.unlink(missing_ok=True)
        if cached is not None:
            self.pointer.write_text(json.dumps({'version': cached, 'folder': 'cached'}), encoding='utf-8')
        if running is not None:
            self.running.write_text(running, encoding='utf-8')
        release = SimpleNamespace(platform='linux-x86_64', version=offered, size=1)
        return updater.decide_control(SimpleNamespace(control=[release]), self.ctx, None)

    def test_updater_compares_using_the_newest_installed_version(self):
        cases = (
            ('older cache', '0.1.80', '0.1.83', '0.1.83', '0.1.83', 'current'),
            ('newer cache', '0.1.84', '0.1.83', '0.1.84', '0.1.84', 'current'),
            ('newer feed', '0.1.80', '0.1.83', '0.1.84', '0.1.83', 'available'),
            ('source with cache', '0.1.80', None, '0.1.83', '0.1.80', 'available'),
            ('source without cache', None, None, '0.1.83', None, 'available'),
            ('package without cache', None, '0.1.83', '0.1.83', '0.1.83', 'current'),
        )
        for label, cached, running, offered, installed, status in cases:
            with self.subTest(label=label):
                result = self.report(cached, running, offered)
                self.assertEqual((result['installed'], result['offered'], result['status']), (installed, offered, status))

    def test_malformed_cached_version_retains_the_existing_diagnostic(self):
        with self.assertRaises(feed.FeedError):
            self.report('invalid', '0.1.83', '0.1.83')

    def test_failed_step_reports_the_same_installed_version(self):
        self.report('0.1.80', '0.1.83', '0.1.84')
        self.assertEqual(updater._installed_before('control', self.ctx), '0.1.83')
