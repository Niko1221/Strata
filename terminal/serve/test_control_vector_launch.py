import argparse
import unittest
from pathlib import Path
from unittest.mock import patch
from serve import server
from strata_control import control_vector as cv
from strata_cli.launch import cmd, settings


class ControlVector(unittest.TestCase):
    def setUp(self):
        self.base = {"arch": "qwen38_dense", "args": ["--model", str(Path("m.gguf").resolve())]}
        self.vec = [cv.SCALED, "C:/space here/v.gguf:-0.5", cv.RANGE, "1", "1", cv.MODE, "project"]

    def test_cli_and_preset(self):
        parser = argparse.ArgumentParser()
        cmd.add_parsers(parser.add_subparsers())
        a = parser.parse_args(["launch", *self.vec])
        parsed = cmd.settings_from_args(a)[0]
        preset = settings.LaunchSettings.from_dict(parsed.to_dict())
        self.assertEqual(preset.control_vector[2:], self.vec[2:])
        self.assertTrue(preset.control_vector[1].endswith("v.gguf:-0.5"))
        self.assertIn("--control-vector-layer-range 1 1", settings.flags_text(preset))

    def test_dense(self):
        self.assertNotIn(cv.MODE, server.engine_args(dict(self.base)))
        import hashlib, struct, tempfile
        from strata_control import models
        def text(value):
            return struct.pack('<Q', len(value)) + value
        with tempfile.TemporaryDirectory() as folder:
            model, vector = (Path(folder).resolve()/x for x in ('m.gguf', 'space here.gguf'))
            model.touch()
            data = (struct.pack('<4sIQQ', b'GGUF', 3, 1, 1) + text(b'general.architecture') +
                    struct.pack('<I', 8) + text(b'controlvector') + text(b'direction.1') +
                    struct.pack('<IQIQ', 1, 4096, 0, 0))
            vector.write_bytes(data + bytes(-len(data)%32) + struct.pack('<f', 1) + bytes(4095*4))
            base = dict(self.base, args=['--model', str(model)], native_runner='qwen38_dense', backend='cuda')
            plan = {'candidate_selection': {'geometry':'q38-9b'}}
            with patch.object(models, 'plan_import', return_value=plan):
                for mode in ('project','add'):
                    vec = [cv.SCALED, str(vector)+':-0.5', cv.RANGE, '1', '1', cv.MODE, mode]
                    cfg = cv.configure(base, vec)
                    self.assertEqual(server.engine_args(cfg)[-len(vec):], vec)
                    self.assertEqual(server.engine_args(cfg).count(cv.MODE), 1)
                    self.assertNotIn(cv.MODE, base['args'])
                    raw = base['args'] + vec + [cv.DIR, 'per-layer']
                    ui = dict(base, args=raw, args_written=raw, ui_steering_sha256=hashlib.sha256(vector.read_bytes()).hexdigest(),
                              activation_steering=dict(enabled=True,path=str(vector),mode=mode,scale=-0.5,start=1,end=1))
                    self.assertEqual(server.engine_args(ui).count(cv.MODE), 1)
                    with self.assertRaises(ValueError):
                        server.engine_args(dict(ui, ui_steering_sha256='0'*64))
                    with self.assertRaises(ValueError):
                        server.engine_args(dict(ui, user_args=vec))
                vector.write_bytes(b'broken')
                with self.assertRaises(ValueError):
                    server.engine_args(cfg)

    def test_unsupported_and_lost(self):
        cfg = cv.configure(self.base, self.vec)
        for arch in ("qwen35moe", "deepseek41", "hy4flash", "inkling2_loop", "ling32", "unknown"):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                server.engine_args(dict(cfg, arch=arch))
        with patch.object(server, "_adapter_args", return_value=[]), self.assertRaisesRegex(ValueError, "changed"):
            server.engine_args(dict(cfg, arch="qwen4exp"))
        with self.assertRaises(ValueError):
            server.engine_args(dict(cfg, split_fallback={"exe": "other"}))

    def test_flash_next(self):
        cfg = cv.configure(dict(self.base, arch="qwen4exp", drafting="off", backend="cpu"), self.vec)
        self.assertEqual(cv.split(server.engine_args(cfg, announce=False))[1], self.vec)
        cv.confirm_loaded(self.vec, "project:1-1")
        for receipt in (None, 0, "add:1-1", "project:1-2"):
            with self.assertRaises(ValueError):
                cv.confirm_loaded(self.vec, receipt)

    def test_invalid(self):
        for args in ([cv.RANGE, "1", "2"], [cv.SCALED, "v:nan"], [cv.SCALED, "v:1e99"], self.vec + self.vec,
                     self.vec[:2]+[cv.RANGE,"0","1"], self.vec[:2]+[cv.RANGE,"3","2"], self.vec[:-1]+["x"]):
            with self.assertRaises(ValueError):
                cv.split(args)

    def test_capability(self):
        for modes in ("project|add", "add|project"):
            cv.require_support(self.vec, f"--control-vector-scaled FILE:SCALE --control-vector-layer-range START END --cvec-mode {modes}")
        with self.assertRaises(ValueError):
            cv.require_support(self.vec, "--control-vector-scaled FILE:SCALE")

    def test_request_cache_partition(self):
        engine = object.__new__(server.StrataEngine)
        for enabled in (True, False):
            sampling = {"experimental_speed_projection": enabled}
            engine.info = {}
            self.assertEqual(engine._vector_sampling(sampling), {})
            engine.info = {"cvec":"project:1-1"}
            self.assertEqual(engine.projection_key(engine._vector_sampling(sampling)), f" cvec={int(enabled)}")
