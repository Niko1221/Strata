"""What the server's runtime says about replicas other than the first: the per-replica breakdown in /v1/status and
/metrics, the conversation-cache counters read from every replica's log, crash diagnostics that name the dead
replica's own log / error / pid, and the shared arena plan's guards (the incompatible-args check before the Windows
section, engine-version skew, .strata builds whose engine does not take --shared-expert-arena)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.replicas import ReplicaEngine, remove_arena, shared_arena_plan
from serve.server import ByteTokenizer, EngineDied, Service

TEMPLATE = ChatTemplate(Path(__file__).parent / "chat_template.jinja")

#: the engine's own conversation-cache lines (ConvCacheLog.EVENT / .SKIP): a park and a restore on replica 0's log,
#: a restore and a refused park on replica 1's
PARK0 = "strata serve: conversation cache: parked 1000 tokens in host RAM; parked=2 bytes=2048 evictions=1\n"
RESTORE1 = "strata serve: conversation cache: restored 500 tokens from host RAM; parked=1 bytes=1024\n"
SKIP1 = "strata serve: conversation cache: skipped 300 tokens (the budget is full); parked=1 bytes=1024\n"


class Child:
    """A fake replica engine: the slice of StrataEngine the Service's status and crash paths read."""

    def __init__(self, i, *, version=None, vram=None, images=0, arena_mib=0, log=None, log_start=0, alive=True):
        self.info = {"version": version, "vram": vram, "images": images, "arena_mib": arena_mib}
        self.last = {}
        self.batch = 4
        self.max_context = 4096
        self.log_path = log
        self.log_start = log_start
        self.last_err = None
        self.proc = None
        self._alive, self._exit = alive, None

    def alive(self):
        return self._alive

    def exit_code(self):
        return self._exit

    def _crash_tail(self, max_lines: int = 3) -> str:
        """The real engine's rule: its last ERR line, else the end of its own log since this start."""
        if self.last_err:
            return str(self.last_err).strip()[:280]
        if not self.log_path:
            return ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(self.log_start or 0, f.tell() - 8192))
                text = f.read().decode("utf-8", "replace")
        except (OSError, TypeError, ValueError):
            return ""
        raw = [x.strip() for x in text.splitlines() if x.strip()]
        non_launcher = [x for x in raw if not x.startswith("[strata]")]
        return " | ".join((non_launcher or raw)[-max_lines:])[:280]


class FakeProc:
    def __init__(self, pid):
        self.pid = pid


def service_for(engine):
    return Service(engine, ByteTokenizer(), TEMPLATE)


class ReplicaBreakdown(unittest.TestCase):
    """Finding 1: /v1/status and /metrics describe replica 0 only; the breakdown lists every replica beside them."""

    def engines(self):
        a = Child(0, version="0.1.77", vram={"total_mib": 12000, "used_mib": 9000})
        b = Child(1, version="0.1.76", vram={"total_mib": 24000, "used_mib": 20000})
        eng = ReplicaEngine([a, b])
        eng.__dict__["backends"] = ["cuda", "hip"]
        return eng

    def test_v1_status_lists_every_replica_and_keeps_replica_zero_on_top(self):
        svc = service_for(self.engines())
        st = svc.v1_status()
        self.assertEqual(st["engine"], "0.1.77")               # the top level stays replica 0's (the contract)
        self.assertEqual(st["vram"]["total_mib"], 12000)       # (and so does the VRAM)
        reps = st["replicas"]
        self.assertEqual([r["replica"] for r in reps], [0, 1])
        self.assertEqual([r["backend"] for r in reps], ["cuda", "hip"])
        self.assertEqual([r["version"] for r in reps], ["0.1.77", "0.1.76"])
        self.assertEqual([r["alive"] for r in reps], [True, True])
        self.assertEqual(reps[1]["vram"]["total_mib"], 24000)

    def test_metrics_live_replicas_carry_the_breakdown(self):
        svc = service_for(self.engines())
        m = svc.metrics()
        reps = m["live"]["replicas"]
        self.assertEqual([r["replica"] for r in reps], [0, 1])
        self.assertEqual([r["version"] for r in reps], ["0.1.77", "0.1.76"])
        self.assertEqual([r["backend"] for r in reps], ["cuda", "hip"])
        self.assertEqual(m["engine"]["replicas"], 2)           # the count, as before

    def test_without_replicas_there_is_no_breakdown(self):
        svc = service_for(Child(0))
        self.assertNotIn("replicas", svc.v1_status())
        self.assertNotIn("replicas", svc.metrics()["live"])

    def test_has_vision_reads_every_replica(self):
        svc = service_for(ReplicaEngine([Child(0, images=0), Child(1, images=1)]))
        svc.ling32 = True                                      # the family gate, as the in-process readers have
        self.assertTrue(svc.has_vision())                     # replica 1's images=1 is the server's

    def test_has_vision_of_one_engine_is_unchanged(self):
        svc = service_for(Child(0, images=1))
        svc.ling32 = True
        self.assertTrue(svc.has_vision())
        svc = service_for(Child(0, images=0))
        svc.ling32 = True
        self.assertFalse(svc.has_vision())


class ConvCacheAcrossReplicas(unittest.TestCase):
    """Finding 2: the conversation-cache counters read only replica 0's log; every replica's log is read and added."""

    def logs(self, d):
        l0, l1 = Path(d) / "r0.log", Path(d) / "r1.log"
        l0.write_text(PARK0, encoding="utf-8")
        l1.write_text(RESTORE1 + SKIP1, encoding="utf-8")
        return (Child(0, log=str(l0), log_start=0), Child(1, log=str(l1), log_start=0))

    def test_every_replicas_log_is_read_and_the_counters_add(self):
        with tempfile.TemporaryDirectory() as d:
            c0, c1 = self.logs(d)
            svc = service_for(ReplicaEngine([c0, c1]))
            st = svc._conv_cache_state()
            self.assertEqual((st["parks"], st["restores"]), (1, 1))       # replica 1's restore was invisible before
            self.assertEqual((st["parked"], st["bytes"], st["evictions"]), (3, 3072, 1))
            self.assertEqual(st["refused"], {"put": 1})
            self.assertEqual(st["refused_total"], 1)

    def test_metrics_and_prometheus_show_the_sum(self):
        with tempfile.TemporaryDirectory() as d:
            c0, c1 = self.logs(d)
            svc = service_for(ReplicaEngine([c0, c1]))
            cc = svc.metrics()["conversation_cache"]
            self.assertEqual((cc["parks"], cc["restores"], cc["parked"]), (1, 1, 3))
            text = svc.prometheus()
            self.assertIn("strata:conversation_cache_parks_total 1\n", text)
            self.assertIn("strata:conversation_cache_restores_total 1\n", text)
            self.assertIn('strata:conversation_cache_refused_total{reason="put"} 1\n', text)

    def test_a_single_engine_reads_its_own_log_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            l0 = Path(d) / "engine.log"
            l0.write_text(PARK0, encoding="utf-8")
            svc = service_for(Child(0, log=str(l0), log_start=0))
            st = svc._conv_cache_state()
            self.assertEqual((st["parks"], st["parked"], st["bytes"], st["evictions"]), (1, 2, 2048, 1))

    def test_the_merge_takes_the_newest_last_event(self):
        merged = Service._merge_conv_states([
            {"parked": 1, "bytes": 10, "parks": 1, "restores": 0, "evictions": 0, "refused": {"put": 1},
             "refused_total": 1, "last_event": "parked", "last_tokens": 100, "last_at": 5.0, "last_refused": "put"},
            {"parked": 0, "bytes": 0, "parks": 0, "restores": 1, "evictions": 2, "refused": {},
             "refused_total": 0, "last_event": "restored", "last_tokens": 50, "last_at": 9.0, "last_refused": None}])
        self.assertEqual((merged["parked"], merged["bytes"], merged["restores"], merged["evictions"]), (1, 10, 1, 2))
        self.assertEqual((merged["last_event"], merged["last_tokens"], merged["last_at"]), ("restored", 50, 9.0))
        self.assertEqual(merged["refused"], {"put": 1})


class DeadReplicaDiagnostics(unittest.TestCase):
    """Finding 2: the crash diagnostics read replica 0's log, error and pid; they must name the dead replica's own."""

    def test_the_fatal_gpu_line_names_the_dead_replica_and_its_own_words(self):
        with tempfile.TemporaryDirectory() as d:
            l0, l1 = Path(d) / "r0.log", Path(d) / "r1.log"
            l0.write_text("all fine\n", encoding="utf-8")
            l1.write_text("ERR the device context cannot be used again\n", encoding="utf-8")
            a = Child(0, log=str(l0))
            b = Child(1, log=str(l1), alive=False)
            b.last_err = "fatal GPU error: the device context cannot be used again"
            b.proc, b._exit = FakeProc(4242), 134
            svc = service_for(ReplicaEngine([a, b]))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                svc._note_fatal_gpu_exit(134)
            text = out.getvalue()
            self.assertIn("replica 1 ended (exit code 134)", text)
            self.assertIn("the device context cannot be used again", text)
            self.assertNotIn("replica 0", text)

    def test_three_fatal_deaths_of_one_replica_stop_the_start(self):
        with tempfile.TemporaryDirectory() as d:
            l1 = Path(d) / "r1.log"
            l1.write_text("ERR bad\n", encoding="utf-8")
            a = Child(0, log=str(Path(d) / "r0.log"))
            (Path(d) / "r0.log").write_text("fine\n", encoding="utf-8")
            b = Child(1, log=str(l1), alive=False)
            b.last_err = "fatal GPU error: bad card"
            svc = service_for(ReplicaEngine([a, b]))
            for pid in (101, 102):
                b.proc = FakeProc(pid)
                with contextlib.redirect_stdout(io.StringIO()):
                    svc._note_fatal_gpu_exit(134)
            b.proc = FakeProc(103)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EngineDied) as cm:
                svc._note_fatal_gpu_exit(134)
            self.assertIn("3 times", str(cm.exception))

    def test_last_words_come_from_the_dead_replica(self):
        a = Child(0)
        a.last_err = "something else"                          # alive: its words must not be quoted as the crash's
        b = Child(1, alive=False)
        b.last_err = "ERR boom on replica one"
        svc = service_for(ReplicaEngine([a, b]))
        self.assertEqual(svc._engine_last_words(), "ERR boom on replica one")

    def test_crash_loop_text_names_the_dead_replicas_log(self):
        with tempfile.TemporaryDirectory() as d:
            l0, l1 = Path(d) / "r0.log", Path(d) / "r1.log"
            l0.write_text("fine\n", encoding="utf-8")
            l1.write_text("ERR layer 0 never rang\n", encoding="utf-8")
            a = Child(0, log=str(l0))
            b = Child(1, log=str(l1), alive=False)
            svc = service_for(ReplicaEngine([a, b]))
            text = svc._crash_loop_text(3, "ERR layer 0 never rang")
            self.assertIn(f"Replica 1's log: {l1}. ", text)
            self.assertNotIn(str(l0), text)
            self.assertIn("Q8_0 tensor-core", text)            # the known fault, read off replica 1's own log

    def test_a_single_engine_keeps_its_own_words_and_log(self):
        with tempfile.TemporaryDirectory() as d:
            l = Path(d) / "e.log"
            l.write_text("nothing special\n", encoding="utf-8")
            c = Child(0, log=str(l))
            svc = service_for(c)
            text = svc._crash_loop_text(3, "the last line")
            self.assertIn(f"Its log: {l}. ", text)
            self.assertNotIn("Replica", text)

    def test_a_single_engine_still_falls_back_to_its_crash_tail(self):
        with tempfile.TemporaryDirectory() as d:
            l = Path(d) / "e.log"
            l.write_text("[strata] launching\nERR tail line\n", encoding="utf-8")
            svc = service_for(Child(0, log=str(l), log_start=0))
            self.assertEqual(svc._engine_last_words(), "ERR tail line")


class ArenaPlanGuards(unittest.TestCase):
    """Finding 3: the Windows section came before the incompatible-args check, engine-version skew was unguarded,
    and a .strata build's engine (strata-q4-lite) does not take --shared-expert-arena at all."""

    CFG = {"replica_shared_arena": True, "args": ["--pack", "/p"], "gpu": [0, 1]}

    def plan(self, cfg=None, **kw):
        tmp = kw.pop("shm", None)
        own = tmp is None
        if own:
            t = tempfile.TemporaryDirectory()
            self.addCleanup(t.cleanup)
            tmp = t.name
        return shared_arena_plan(cfg or self.CFG, kw.pop("n", 2), shm=tmp,
                                 platform=kw.pop("platform", "linux"), environ=kw.pop("environ", {}),
                                 free_bytes=kw.pop("free_bytes", 100 << 30), use_memfd=kw.pop("use_memfd", False), **kw)

    def test_windows_checks_the_incompatible_args_before_the_section(self):
        for flag in ("--mmap-experts", "--resident-experts", "--resident-budget-gib", "--shared-expert-arena"):
            path, note = self.plan({**self.CFG, "args": ["--pack", "/p", flag]}, platform="win32")
            self.assertIsNone(path, flag)
            self.assertIn("no private expert arena", note)
        path, note = self.plan({**self.CFG, "replicas": [{"gpus": [0], "args": ["--mmap-experts"]}, {"gpus": [1]}]},
                               platform="win32")
        self.assertIsNone(path, "an entry's own args")
        self.assertIn("no private expert arena", note)

    def test_windows_without_those_args_still_gets_the_section(self):
        path, note = self.plan(platform="win32")
        self.assertTrue(path and path.startswith("win:Local"), path)
        self.assertIn("Windows section", note)
        remove_arena(path)

    def test_different_engine_versions_get_no_arena(self):
        path, note = self.plan(engine_versions=["0.1.77", "0.1.76"])
        self.assertIsNone(path)
        self.assertIn("different versions", note)
        self.assertIn("0.1.76", note)
        self.assertIn("0.1.77", note)

    def test_equal_or_unknown_versions_keep_the_arena(self):
        path, _ = self.plan(engine_versions=["0.1.77", "0.1.77"])
        self.assertTrue(path)
        remove_arena(path)
        path, _ = self.plan(engine_versions=[None, "0.1.77"])   # one version unknown: nothing to compare
        self.assertTrue(path)
        remove_arena(path)

    def test_strata_builds_get_no_arena(self):
        path, note = self.plan(strata_build=True)
        self.assertIsNone(path)
        self.assertIn("strata-q4-lite", note)
        self.assertIn("--shared-expert-arena", note)

    def test_the_guards_do_not_speak_when_sharing_was_not_asked_for(self):
        self.assertEqual(self.plan({**self.CFG, "replica_shared_arena": False}, strata_build=True,
                                   engine_versions=["0.1.77", "0.1.76"]), (None, ""))


class ArenaMibsAndLogs(unittest.TestCase):
    """Finding 4 and the log/diagnostics plumbing: the per-replica views the server reads."""

    def test_arena_mibs_list_every_replica(self):
        eng = ReplicaEngine([Child(0, arena_mib=47000), Child(1, arena_mib=47000)])
        self.assertEqual(eng.arena_mibs(), [47000, 47000])
        eng = ReplicaEngine([Child(0, arena_mib=47000), Child(1)])
        self.assertEqual(eng.arena_mibs(), [47000, 0])

    def test_replica_logs_pairs_each_log_with_its_start(self):
        eng = ReplicaEngine([Child(0, log="/a.r0.log", log_start=10), Child(1, log="/a.r1.log", log_start=20)])
        self.assertEqual(eng.replica_logs(), [("/a.r0.log", 10), ("/a.r1.log", 20)])

    def test_dead_diagnostics_carry_the_dead_replicas_own_fields(self):
        a = Child(0)
        b = Child(1, log="/a.r1.log", alive=False)
        b.last_err, b.proc, b._exit = "ERR boom", FakeProc(99), 134
        eng = ReplicaEngine([a, b])
        dead = eng.dead_diagnostics()
        self.assertEqual(len(dead), 1)
        self.assertEqual(dead[0], {"replica": 1, "last_err": "ERR boom", "crash_tail": "ERR boom",
                                   "pid": 99, "log_path": "/a.r1.log", "exit_code": 134})


if __name__ == "__main__":
    unittest.main()