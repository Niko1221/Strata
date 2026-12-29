"""Picture reader acquisition for an existing Qwen4 GGUF folder."""
import argparse
import tempfile
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import setup
from strata_control import qwen4_family


class OwnPicture(unittest.TestCase):
    def test_missing_reader_uses_data_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / 'own'
            own.mkdir()
            args = argparse.Namespace(gguf_dir=str(own), gguf_file=[])
            with mock.patch.object(setup, 'qwen4_gguf_fetch', return_value=Path('reader')) as fetch:
                self.assertEqual(setup.qwen4_gguf_picture_file(args, own, True, root / 'data', 'UD-IQ3_XXS'), Path('reader'))
            fetch.assert_called_once_with(args, 'mmproj', root / 'data' / 'models' / qwen4_family.FAMILY, False, 'UD-IQ3_XXS')
            self.assertEqual(list(own.iterdir()), [])

    def test_existing_reader_is_checked_as_user_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'mmproj-custom.gguf').write_bytes(b'bad')
            args = argparse.Namespace(gguf_dir=str(root), gguf_file=[])
            with mock.patch.object(setup, 'qwen4_gguf_fetch', side_effect=SystemExit) as fetch:
                with self.assertRaises(SystemExit):
                    setup.qwen4_gguf_picture_file(args, root, True, root / 'data', 'UD-IQ3_XXS')
            fetch.assert_called_once_with(args, 'mmproj', root, True, 'UD-IQ3_XXS')
            self.assertEqual((root / 'mmproj-custom.gguf').read_bytes(), b'bad')

    def test_normal_download_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(gguf_dir=None, gguf_file=[])
            with mock.patch.object(setup, 'qwen4_gguf_fetch') as fetch:
                setup.qwen4_gguf_picture_file(args, root, False, root / 'data', 'UD-IQ3_XXS')
            fetch.assert_called_once_with(args, 'mmproj', root, False, 'UD-IQ3_XXS')


class AcquisitionAndIntegrity(unittest.TestCase):
    def setUp(self):
        import hashlib
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.own = self.root / 'own'
        self.own.mkdir()
        self.data = self.root / 'data'
        self.args = argparse.Namespace(gguf_dir=str(self.own), gguf_file=[])
        self.content = b'valid-reader'
        self.pin = ('mmproj-test.gguf', len(self.content), hashlib.sha256(self.content).hexdigest())
        self.files = mock.patch.object(qwen4_family, 'gguf_files', return_value={'mmproj': self.pin})
        self.files.start()
        self.addCleanup(self.files.stop)

    def test_denial_precedes_source_probes(self):
        from strata_control import acquisition
        with mock.patch.object(acquisition, 'require', side_effect=acquisition.AcquisitionRefused('reader')), \
             mock.patch.object(setup, 'qwen4_auto_plan') as probe:
            with self.assertRaises(acquisition.AcquisitionRefused):
                setup.qwen4_gguf_picture_file(self.args, self.own, True, self.data, 'UD-IQ3_XXS')
        probe.assert_not_called()
        self.assertEqual(list(self.own.iterdir()), [])

    def test_existing_cache_verified_and_reused_without_network(self):
        cache = self.data / 'models' / qwen4_family.FAMILY
        cache.mkdir(parents=True)
        reader = cache / self.pin[0]
        reader.write_bytes(self.content)
        with mock.patch.object(setup.acquisition, 'require', side_effect=AssertionError('network')):
            self.assertEqual(setup.qwen4_gguf_picture_file(self.args, self.own, True, self.data, 'UD-IQ3_XXS'), reader)

    def test_corrupt_same_size_cache_is_not_used(self):
        cache = self.data / 'models' / qwen4_family.FAMILY
        cache.mkdir(parents=True)
        reader = cache / self.pin[0]
        reader.write_bytes(b'x' * len(self.content))
        with self.assertRaises(SystemExit):
            setup.qwen4_gguf_picture_file(self.args, self.own, True, self.data, 'UD-IQ3_XXS')
        self.assertFalse(reader.exists())
        self.assertEqual(reader.with_name(reader.name + '.bad').read_bytes(), b'x' * len(self.content))
        self.assertEqual(list(self.own.iterdir()), [])

    def test_vision_off_does_not_create_directory_or_download(self):
        with mock.patch.object(setup, 'qwen4_gguf_fetch') as fetch:
            self.assertIsNone(setup.qwen4_gguf_picture_file(self.args, self.own, True, self.data, 'UD-IQ3_XXS', False))
        fetch.assert_not_called()
        self.assertFalse(self.data.exists())


class PlanAndSpace(unittest.TestCase):
    def local_table(self, own):
        path = own / "word-table.gguf"
        path.write_bytes(b"mock")
        return (path.name, path.stat().st_size, "unused")

    def test_plan_local_cached_missing_and_wrong_tower(self):
        from strata_cli.launch import modelstate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / 'own'
            own.mkdir()
            data = root / 'data'
            catalog = mock.Mock()
            catalog.data_dir.return_value = data
            files = {'mmproj': ('mmproj-test.gguf', 4, 'unused'), 'shard2': self.local_table(own)}
            with mock.patch.object(qwen4_family, 'gguf_files', return_value=files):
                def missing():
                    state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='cpu', model_path=str(own), data_dir=data, rows=[])
                    return [p.kind for p in state.parts]
                self.assertEqual(missing(), ['mmproj'])
                (own / qwen4_family.VISION_FILE).write_bytes(b'tower')
                self.assertEqual(missing(), ['mmproj'])
                local = own / 'mmproj-test.gguf'
                local.write_bytes(b'1234')
                self.assertEqual(missing(), [])
                local.unlink()
                cached = data / 'models' / qwen4_family.FAMILY / 'mmproj-test.gguf'
                cached.parent.mkdir(parents=True)
                cached.write_bytes(b'1234')
                self.assertEqual(missing(), [])
                state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='off', model_path=str(own), data_dir=data, rows=[])
                self.assertEqual(state.parts, [])

    def test_space_counts_remaining_bytes_on_destination_volume_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / 'own'
            own.mkdir()
            args = argparse.Namespace(gguf_dir=str(own), gguf_file=[])
            data = root / 'data'
            with mock.patch.object(qwen4_family, 'gguf_files', return_value={'mmproj': ('reader.gguf', 100, 'sha')}):
                need, dest, shared = setup.qwen4_reader_space(args, own, data, data / 'prepared', 'UD-IQ3_XXS', True, True)
                self.assertEqual(need, 100 / 1e9)
                self.assertEqual(dest, data / 'models' / qwen4_family.FAMILY)
                self.assertTrue(shared)
                self.assertFalse(data.exists())
                self.assertEqual(setup.qwen4_reader_space(args, own, data, data / 'prepared', 'UD-IQ3_XXS', True, False)[0], 0)
                dest.mkdir(parents=True)
                (dest / 'reader.gguf.part').write_bytes(b'x' * 40)
                self.assertEqual(setup.qwen4_reader_space(args, own, data, data / 'prepared', 'UD-IQ3_XXS', True, True)[0], 60 / 1e9)

    def test_symlinked_user_folder_is_never_download_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            user = root / 'user'
            user.mkdir()
            family = root / 'data' / 'models' / qwen4_family.FAMILY
            family.parent.mkdir(parents=True)
            try:
                family.symlink_to(user, target_is_directory=True)
            except OSError:
                self.skipTest("symlink creation unavailable")
            dest = qwen4_family.gguf_reader_folder(root / 'data', user, 'mmproj-test.gguf')
            self.assertEqual(dest, root / 'data' / 'picture-readers' / qwen4_family.FAMILY)
            self.assertFalse(dest.exists())

    def test_truncated_cache_with_mark_is_not_used_when_acquisition_denied(self):
        from strata_control import acquisition
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            user = root / 'user'
            user.mkdir()
            data = root / 'data'
            cache = data / 'models' / qwen4_family.FAMILY
            cache.mkdir(parents=True)
            reader = cache / 'reader.gguf'
            reader.write_bytes(b'broken')
            marker = cache / 'reader.gguf.done'
            marker.write_text('sha256 abc')
            args = argparse.Namespace(gguf_dir=str(user), gguf_file=[])
            with mock.patch.object(qwen4_family, 'gguf_files', return_value={'mmproj': ('reader.gguf', 100, 'abc')}), \
                 mock.patch.object(acquisition, 'require', side_effect=acquisition.AcquisitionRefused('reader')):
                with self.assertRaises(acquisition.AcquisitionRefused):
                    setup.qwen4_gguf_picture_file(args, user, True, data, 'UD-IQ3_XXS')
                self.assertEqual(setup.qwen4_reader_space(args, user, data, data / 'prep', 'UD-IQ3_XXS', True, True)[0], 100 / 1e9)
            self.assertEqual(reader.read_bytes(), b'broken')
            self.assertTrue(marker.exists())

    def test_space_preflight_uses_reader_volume_and_counts_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'not-created' / 'reader'
            with mock.patch.object(setup, 'free_gb', return_value=10) as free:
                self.assertFalse(setup.qwen4_reader_fits(2, target, True, 9))
                self.assertTrue(setup.qwen4_reader_fits(2, target, False, 9))
            self.assertEqual(free.call_args_list, [mock.call(root), mock.call(root)])
            self.assertFalse(target.exists())

    def test_parent_reader_is_pinned_and_used_offline(self):
        import hashlib
        from strata_cli.launch import modelstate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / 'UD-IQ3_XXS'
            own.mkdir()
            data = root / 'data'
            content = b'official-reader'
            parent = root / 'mmproj-test.gguf'
            parent.write_bytes(content)
            pin = ('mmproj-test.gguf', len(content), hashlib.sha256(content).hexdigest())
            args = argparse.Namespace(gguf_dir=str(own), gguf_file=[])
            catalog = mock.Mock()
            catalog.data_dir.return_value = data
            with mock.patch.object(qwen4_family, 'gguf_files', return_value={'mmproj': pin, 'shard2': self.local_table(own)}), \
                 mock.patch.object(setup, '_alt_reader_mark', return_value=root / 'marks' / 'reader'), \
                 mock.patch.object(setup.acquisition, 'require', side_effect=AssertionError('network')), \
                 mock.patch.object(setup, '_hash_file', wraps=setup._hash_file) as hashing:
                self.assertEqual(setup.qwen4_gguf_picture_file(args, own, True, data, 'UD-IQ3_XXS'), parent)
                self.assertEqual(setup.qwen4_gguf_picture_file(args, own, True, data, 'UD-IQ3_XXS'), parent)
                self.assertEqual(hashing.call_count, 1)
                state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='cpu', model_path=str(own), data_dir=data, rows=[])
                self.assertEqual(state.parts, [])
                self.assertFalse(data.exists())
                parent.write_bytes(b'x' * len(content))
                state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='cpu', model_path=str(own), data_dir=data, rows=[])
                self.assertEqual(state.parts, [])
                self.assertIn('will be checked', state.notes[0])

    def test_data_directory_inside_own_folder_warns_instead_of_download(self):
        from strata_cli.launch import modelstate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = mock.Mock()
            catalog.data_dir.return_value = root
            state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='cpu', model_path=str(root), data_dir=root, rows=[])
            self.assertEqual([p.kind for p in state.parts], ['ple'])
            self.assertIn('--data-dir', state.notes[0])

    def test_plan_and_off_do_not_hash_parent(self):
        from strata_cli.launch import modelstate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / 'own'
            own.mkdir()
            (root / 'reader.gguf').write_bytes(b'test')
            catalog = mock.Mock()
            catalog.data_dir.return_value = root / 'data'
            pin = {'mmproj': ('reader.gguf', 4, 'sha'), 'shard2': self.local_table(own)}
            with mock.patch.object(qwen4_family, 'gguf_files', return_value=pin), \
                 mock.patch.object(setup, '_reader_digest', side_effect=AssertionError('hash')):
                state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='cpu', model_path=str(own), rows=[])
                self.assertEqual(state.parts, [])
                self.assertIn('will be checked', state.notes[0])
                with mock.patch.object(qwen4_family, 'gguf_local_reader', side_effect=AssertionError('reader lookup')):
                    state = modelstate.assess(catalog, 'qwen4-35b-a3b', 'UD-IQ3_XXS', vision='off', model_path=str(own), rows=[])
                    self.assertEqual(state.parts, [])

    def test_cli_plan_reports_reader_notes_in_json_and_text(self):
        import json
        from strata_cli.launch.catalog import Catalog
        from strata_cli.launch.runner import Runner
        from tests.terminal.launch_support import Home, HW_12, run_cli
        with Home() as home, \
             mock.patch.object(Catalog, 'hardware', return_value=HW_12), \
             mock.patch.object(Runner, 'check_own_files'):
            own = home.base / 'model'
            own.mkdir()
            args = ['launch', '--plan', '--family', 'qwen4-35b-a3b', '--model', 'ud-iq3_xxs',
                    '--model-path', str(own), '--data-dir', str(own), '--vision', 'cpu', '--mtp', 'off']
            for output in (['--output', 'json'], []):
                code, out, err = run_cli(args + output)
                self.assertEqual(code, 0, err or out)
                text = json.loads(out)['plan']['download']['text'] if output else out
                self.assertIn('data folder is inside your model folder', text)
            original_files = qwen4_family.gguf_files
            (own.parent / 'mmproj-test.gguf').write_bytes(b'test')
            with mock.patch.object(qwen4_family, 'gguf_files', side_effect=lambda model=None: {**original_files(model), 'mmproj': ('mmproj-test.gguf', 4, 'sha')}):
                for output in (['--output', 'json'], []):
                    code, out, err = run_cli(args + output)
                    self.assertEqual(code, 0, err or out)
                    text = json.loads(out)['plan']['download']['text'] if output else out
                    self.assertIn('will be checked before use', text)


if __name__ == '__main__':
    unittest.main()
