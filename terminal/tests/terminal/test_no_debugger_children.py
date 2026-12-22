"""The product never starts a debugger on a user's machine (strata_control/childenv.py).

ggml's abort path forks `gdb --batch -ex attach <pid>` (Linux; lldb and backtrace_symbols after it).  Every child Strata starts therefore gets
GGML_NO_BACKTRACE=1, unless a developer sets STRATA_BACKTRACE=1.  These tests check the helper, the environment of every spawn site that builds one, and
list every place product code starts a process, so a new one has to be looked at (does it start a Strata program? then it needs the variable).

    python -m pytest tests/terminal/test_no_debugger_children.py
"""
import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import childenv
from strata_control.childenv import DEVELOPER_SWITCH, NO_BACKTRACE, quiet_crash_env

ROOT = Path(__file__).resolve().parents[2]


class Helper(unittest.TestCase):
    def test_sets_the_variable(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(quiet_crash_env({})[NO_BACKTRACE], "1")

    def test_without_an_argument_it_changes_this_process(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            quiet_crash_env()
            self.assertEqual(os.environ[NO_BACKTRACE], "1")

    def test_a_value_that_is_already_there_is_kept(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(quiet_crash_env({NO_BACKTRACE: "0"})[NO_BACKTRACE], "0")      # ggml reads any value as "skip"

    def test_the_developer_switch_leaves_the_backtrace_on(self):
        for how in ("1", "yes", "true", "anything"):
            with self.subTest(how=how), mock.patch.dict(os.environ, {DEVELOPER_SWITCH: how}, clear=True):
                self.assertNotIn(NO_BACKTRACE, quiet_crash_env(dict(os.environ)))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertNotIn(NO_BACKTRACE, quiet_crash_env({DEVELOPER_SWITCH: "1"}))       # named in the dict being built, not in this process

    def test_the_switch_set_to_nothing_or_zero_is_not_a_request(self):
        for how in ("", "0", "no", "off", "False"):
            with self.subTest(how=how), mock.patch.dict(os.environ, {DEVELOPER_SWITCH: how}, clear=True):
                self.assertEqual(quiet_crash_env(dict(os.environ))[NO_BACKTRACE], "1")

    def test_it_returns_the_dict_it_was_given(self):
        env = {"A": "1"}
        self.assertIs(quiet_crash_env(env), env)


class SpawnEnvironments(unittest.TestCase):
    """The environment each site that builds one hands to its child."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in (NO_BACKTRACE, DEVELOPER_SWITCH)}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_engine_and_the_picture_reader(self):
        import serve.server as server
        env = server.child_env({})
        self.assertEqual(env[NO_BACKTRACE], "1")
        self.assertEqual(server.vision_env({}, env)[NO_BACKTRACE], "1")
        self.assertEqual(server.vision_env({"vision": {"cuda_device": 1}}, env)[NO_BACKTRACE], "1")     # the copy for a reader on its own card
        self.assertEqual(server.child_env({}, offline=True)[NO_BACKTRACE], "1")

    def test_the_vision_section_env_reaches_the_reader_alone(self):
        import serve.server as server
        cfg = {"env": {"STRATA_X": "engine"}, "vision": {"env": {"GPU_MAX_HW_QUEUES": 1, "STRATA_X": "reader"}}}
        env = server.child_env(cfg)
        reader = server.vision_env(cfg, env)
        self.assertEqual(reader["GPU_MAX_HW_QUEUES"], "1")          # numbers become strings, as the top-level env's
        self.assertEqual(reader["STRATA_X"], "reader")              # the section's value wins for the reader
        self.assertNotIn("GPU_MAX_HW_QUEUES", env)                  # and the engine's environment is untouched
        self.assertEqual(env["STRATA_X"], "engine")
        self.assertEqual(reader[NO_BACKTRACE], "1")
        both = {"backend": "hip", "vision": {"cuda_device": 1, "env": {"GPU_MAX_HW_QUEUES": "1"}}}
        reader = server.vision_env(both, server.child_env(both))
        self.assertEqual((reader["HIP_VISIBLE_DEVICES"], reader["GPU_MAX_HW_QUEUES"]), ("1", "1"))
        self.assertIs(server.vision_env({"vision": {}}, env), env)  # no section env, no card: the engine's mapping, unchanged

    def test_the_developer_switch_reaches_the_engine_environment(self):
        import serve.server as server
        with mock.patch.dict(os.environ, {DEVELOPER_SWITCH: "1"}):
            env = server.child_env({})
        self.assertNotIn(NO_BACKTRACE, env)

    def test_the_config_may_name_it_itself(self):
        import serve.server as server
        self.assertEqual(server.child_env({"env": {NO_BACKTRACE: "0"}})[NO_BACKTRACE], "0")

    def test_sd_cli(self):
        from serve import images
        self.assertEqual(images.image_env({})[NO_BACKTRACE], "1")
        self.assertEqual(images.image_env({}, base={"PATH": "x"})[NO_BACKTRACE], "1")

    def test_the_optional_fork_deepseek_packer(self):
        from types import SimpleNamespace
        from strata_control.backends import dsv41
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.gguf"
            source.write_bytes(b"fixture")
            bundle = SimpleNamespace(model_set_id="fixture", verified_files=[SimpleNamespace(path=source)])
            with mock.patch.object(dsv41, "validate_dsv41", return_value=dsv41.CompatibilityReport(decision="QUALIFIED")), \
                    mock.patch.object(dsv41.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr="fixture exit")) as run:
                dsv41.prepare_dsv41(bundle, dsv41.PrepareRequest(output_dir=Path(folder) / "output"))
            self.assertEqual(run.call_args.kwargs["env"][NO_BACKTRACE], "1")

    def test_the_launcher_children(self):
        from strata_cli.launch import runner as R
        r = R.Runner.__new__(R.Runner)               # _env() reads only components_dir
        r.components_dir = None
        self.assertEqual(r._env()[NO_BACKTRACE], "1")
        r.components_dir = "/components"
        self.assertEqual(r._env()[NO_BACKTRACE], "1")

    def test_the_tuning_engine_environment(self):
        from strata_control import engine_component, tuning
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "engine-component.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(engine_component, "package_lib_dirs", return_value=[]):
                self.assertEqual(tuning.engine_env(Path(d) / "strata")[NO_BACKTRACE], "1")

    def test_the_tuning_workers(self):
        from serve import lifeline
        from strata_control import tune_api, tune_engine
        seen = []

        def fake_popen(*args, **kw):
            seen.append(kw.get("env"))
            raise OSError("not started in this test")

        with tempfile.TemporaryDirectory() as d, mock.patch.object(lifeline, "popen", fake_popen):
            exe = Path(d) / "strata"
            exe.write_text("", encoding="utf-8")
            for env in ({"PATH": "x"}, None):
                seen.clear()
                with self.assertRaises(tune_engine.MeasurementError):
                    tune_engine.EngineHarness(exe, {}, cwd=Path(d), env=env).start()
                with self.assertRaises(tune_engine.MeasurementError):
                    tune_api.ApiHarness(python=sys.executable, serve_dir=Path(d), config_path=Path(d) / "c.json", env=env).start()
                if env is None:
                    # no environment given: the API worker inherits this process's, set at the entry point; the engine harness gets this process's
                    # environment as a copy with the start defaults (0.2.17: STRATA_ROUTE_TAIL_SKIP=0, tests/terminal/test_tail_skip_default_off.py)
                    self.assertIsNone(seen[1])
                    self.assertEqual(seen[0][NO_BACKTRACE], "1")
                    self.assertEqual(seen[0]["STRATA_ROUTE_TAIL_SKIP"], os.environ.get("STRATA_ROUTE_TAIL_SKIP", "0"))
                else:
                    self.assertEqual([e[NO_BACKTRACE] for e in seen], ["1", "1"])
                    self.assertEqual([e["PATH"] for e in seen], ["x", "x"])


class EntryPointsSetItForEveryChild(unittest.TestCase):
    """Programs started without an environment of their own inherit this process's: the entry points set it there."""

    def test_each_entry_point_calls_the_helper(self):
        for rel, anchor in (("strata_cli/cli.py", "def main("), ("serve/server.py", "def main("), ("strata_control/runtime.py", "def main("),
                            ("setup.py", "def main(")):
            text = (ROOT / rel).read_text(encoding="utf-8")
            body = text[text.index("\n" + anchor):]
            self.assertIn("quiet_crash_env()", body[:6000], rel)

    def test_the_server_and_the_tuning_session_environments_use_it(self):
        for rel, needle in (("strata_control/runtime.py", "quiet_crash_env(os.environ.copy())"),
                            ("strata_control/tune_session.py", "quiet_crash_env(dict(os.environ))")):
            self.assertIn(needle, (ROOT / rel).read_text(encoding="utf-8"), rel)


# Every place product code starts a process, with what it starts.  A file may hold at most this many; a new site fails the test until it is
# listed here (and, when it starts a Strata program - the engine, the picture reader, sd-cli, setup, a worker - it builds its environment with
# quiet_crash_env or inherits the one an entry point set).
STRATA_PROGRAMS = {
    "serve/server.py": 10,             # engine, vision, lifeline, Q36 help, strata-device, ldd, nvidia-smi, before_load and tokenizer export
    "strata_control/engine_component.py": 5,  # four hardware probes plus the quiet --families query (with and without --family)
    "strata_control/backends/dsv41.py": 1,    # optional packer (quiet_crash_env)
    "strata_cli/launch/inkling_pq2.py": 1,    # local Inkling launcher (quiet_crash_env)
    "strata_cli/muse_bench.py": 3,           # two device probes and a native generation (worker_environment)
    "strata_cli/muse_chat.py": 2,            # nvidia-smi and resident engine (worker_environment)
    "strata_cli/muse_dsv41.py": 2,           # pack-info and resident engine (worker_environment)
    "strata_control/engine_update.py": 1,    # engine update helper (quiet_crash_env)
    "serve/images.py": 1,              # sd-cli (image_env)
    "serve/lifeline.py": 4,            # the wrapper every child goes through (ps, a watcher); no program of ours of its own
    "serve/winjob.py": 2,              # lifeline.popen's Windows start inside the job (suspended, then resumed) + the plain Popen off Windows: the caller's env as given
    "strata_control/inkling_probe.py": 1,   # the launch-time drafting probe: the engine (quiet_crash_env on its environment)
    "strata_control/strata_manifest.py": 1,  # `strata-inkling|strata-hy4 --info FILE` for a .strata whose manifest Python cannot unpack (quiet_crash_env on its environment, short timeout)
    "strata_control/runtime.py": 4,    # the runtime host (inherits) and the server (quiet_crash_env on its environment); taskkill
    "strata_control/download_service.py": 5,   # the download worker and its downloader child (both through quiet_crash_env) + taskkill
    "strata_control/tune_api.py": 1,   # tuning worker (wrapped)
    "strata_control/tune_engine.py": 2,  # tuning engine (wrapped) + ps
    "strata_control/tune_session.py": 1,  # tuning worker (quiet_crash_env)
    "strata_control/tuning.py": 2,     # engine --help and the bare-flag probe of an undocumented flag (#4652), both engine_env
    "strata_control/shape_engine.py": 3,  # engine --version / --geometry, and a shape's second program's --version (strata-q4-lite); all three run with the environment _test_start builds through quiet_crash_env
    "serve/hy4_kind.py": 1,            # `strata-hy4 --info <model>` before a Hy4-Flash start (what the engine can do: drafter, images); env through quiet_crash_env
    "serve/inkling_kind.py": 1,        # `strata-inkling --info <model>` before an Inkling-2-Mini start (drafter, images); env through quiet_crash_env
    "strata_control/nemochonk_fit.py": 1,   # strata-nemochonk --gpu-plan --json (the engine's own placement; only where the engine has that command, ENGINE_FLAGS["gpu_plan"]); env through quiet_crash_env
    "strata_control/ling32_fit.py": 1,   # `strata-ling32 --probe-cap` (how much one process can allocate for a Windows integrated GPU; setup asks it once); env through quiet_crash_env
    "serve/ling32_kind.py": 1,         # `strata-ling32 --info <model> --kv` before a Ling-3.2-Air start (drafter, images, tiers); env through quiet_crash_env
    "serve/qwen4_kind.py": 1,          # --info for the Qwen4 picture reader (quiet_crash_env)
    "strata_control/native_helpers.py": 1,  # an opted-in native helper (strata-<name>, no ggml; inherits)
    "strata_control/local_engine.py": 1,  # the added build's --version check (#5114, quiet_crash_env)
    "strata_control/updater.py": 4,       # --version probes and the AMD test start's strata-device probe (inherit)
    "strata_control/dsv41_engine.py": 1,  # --version (inherits)
    "strata_control/dsv41_flags.py": 1,   # --help (inherits)
    "strata_control/dsv41_paths.py": 1,   # --version (inherits)
    "strata_cli/bench_standard.py": 2,    # `strata.py serve` (inherits: cli.main sets it) + taskkill
    "strata_cli/topo_cmd.py": 1,          # `strata topo`: the engine package's strata-topo probe (quiet_crash_env on its environment)
    "strata_cli/launch/runner.py": 2,     # setup.py and the other children (_env)
    "strata_cli/launch/params.py": 2,     # engine --help (inherits)
    "strata_cli/cli.py": 2,               # setup.py, the revise command
    "strata_cli/drafting_cmd.py": 1,      # setup.py --refresh-draft-layer (main sets the quiet env)
    "strata_cli/tier_update_cmd.py": 1,   # setup.py --update-tier (main sets the quiet env)
    "strata_cli/route_move_cmd.py": 1,    # setup.py --move-to-main (main sets the quiet env, like --update-tier)
    "setup.py": 25,                      # builds, engine probes, the helpers it runs (main sets it); the update's git calls (P6: symbolic-ref) and the
                                          # re-run of the pulled setup.py (it inherits main's environment, Q6); vm_stat on macOS (free RAM for the
                                          # Inkling planner, #6662: read-only, nothing of ours)
}
OTHER_PROGRAMS = {
    "serve/oomd_pacer.py": 1,            # systemctl (read-only: is systemd-oomd active, its limit)
    "serve/mcp.py": 2,                 # the person's MCP servers and taskkill
    "serve/telemetry.py": 4,           # sysctl, a Metal tool, PowerShell's Get-PnpDevice (the Windows AMD PCIe link, #4884)
    "strata_control/doctor.py": 1,
    "serve/server_parts/engines.py": 2,      # nvidia-smi & engine split helpers
    "strata_control/nvidia_pci.py": 2,       # nvidia-smi and isolated CUDA ordinal discovery
    "strata_cli/asr.py": 1,                 # pinned speech.exe, inherited CLI environment
    "strata_cli/tts.py": 1,                 # pinned speech.exe, inherited CLI environment
    "strata_control/gpu_roles.py": 1,          # python -c
    "strata_control/hy4_flash.py": 1,         # nvidia-smi (free memory of the card the expert pool is sized for)
    "strata_control/procs.py": 3,              # ps, taskkill
    "strata_control/model_memory.py": 1,   # read-only nvidia-smi memory probe; no Strata child
    "strata_control/profiles.py": 1,           # the person's editor
    "strata_control/ram_fit.py": 2,            # powershell probes of the machine (memory, processes); no Strata child
    "strata_control/recipes.py": 1,            # the person's editor
    "strata_control/split_engine.py": 1,       # nvidia-smi
    "strata_control/time_skip.py": 3,          # the person's check commands
    "strata_control/tune_machine.py": 3,       # sysctl, vm_stat, a probe
    "strata_cli/bench_facts.py": 1,            # a tool for the facts
    "strata_cli/launch/access.py": 5,          # tunnel programs, powershell, ps
}

_SUBPROCESS = {"Popen", "run", "call", "check_output", "check_call"}
_OS = {"execv", "execve", "execvp", "execvpe", "execl", "execle", "execlp", "execlpe", "spawnv", "spawnve", "spawnvp", "spawnl", "spawnle", "system", "startfile"}


def _is_spawn(node) -> bool:
    f = node.func
    if isinstance(f, ast.Attribute):
        name = f.value.id if isinstance(f.value, ast.Name) else ""
        return (name == "subprocess" and f.attr in _SUBPROCESS) or (name == "os" and f.attr in _OS) or (f.attr == "popen" and name in ("lifeline", "_lifeline"))
    return isinstance(f, ast.Name) and f.id in ("popen", "Popen", "_popen", "execv", "execve")


def spawn_sites() -> dict:
    files = []
    for d in ("serve", "strata_control", "strata_cli"):
        files += sorted((ROOT / d).rglob("*.py"))
    files += [ROOT / "strata.py", ROOT / "setup.py"]
    out = {}
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if p.name.startswith("test_") or "/tests/" in rel or not p.is_file():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        n = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Call) and _is_spawn(node))
        if n:
            out[rel] = n
    return out


class EverySpawnSiteIsListed(unittest.TestCase):
    def test_no_process_is_started_that_nobody_has_looked_at(self):
        known = {**STRATA_PROGRAMS, **OTHER_PROGRAMS}
        new = {rel: n for rel, n in spawn_sites().items() if n > known.get(rel, 0)}
        self.assertEqual(new, {}, "a new place that starts a process: if it starts a Strata program (engine, picture reader, sd-cli, setup, a worker) "
                                  "its environment must carry GGML_NO_BACKTRACE (strata_control.childenv.quiet_crash_env); then list it in "
                                  "STRATA_PROGRAMS (or OTHER_PROGRAMS when it starts nothing of ours) in tests/terminal/test_no_debugger_children.py")

    def test_the_two_lists_do_not_overlap(self):
        self.assertEqual(set(STRATA_PROGRAMS) & set(OTHER_PROGRAMS), set())


if __name__ == "__main__":
    unittest.main()
