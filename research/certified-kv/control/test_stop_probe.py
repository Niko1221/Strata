"""CPU protocol fixtures. No GPU inspection, engine launch or network activity."""

from array import array
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("stop_probe", HERE / "stop_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
CFG = dict(device=dict(index=0, name="test GPU", cc="12.0"), pack="model", trunk="trunk", ple="ple", profile="ranks")
START = (
    "strata generate: GPU 0: test GPU, compute capability 12.0\n"
    "strata generate: profile ranks: 10240 ranked pairs, built for 10240 slots\n"
    "strata generate: KV streaming: 20480 of 131072 cells per QSA layer in VRAM\n"
    "strata generate: expert cache 6944 slots, 8.10 GiB of VRAM; policy is\n"
    "strata generate: pre-filled 6944 of 6944 slots from the profile in 5.0 s (1 MB/s); slot 0 verified\n"
)
INFO = "INFO context=131072 kv=int8 kv_resident=20480 expert_slots=6944 experts=10240 expert_slots_primary=6944 spec=2 mtp_max=2 lookup=3 cvec=0 conversation_cache_mib=0 prefill_cap=256"


def events(ids, cap, resume, stop):
    n = len(ids)
    out = [5] if stop else [5, 7, 8, 9][:cap]
    retained = int(n >= 2051)
    yield "out", f"RESUME {resume}"
    yield "out", f"PP {n - 1} {n - 1} 10 1.0"
    if retained and not resume:
        yield "err", "strata trace: checkpoint at 2049: sync 0.3 ms, save 0.5 ms (1 stage(s))"
    yield "out", f"REUSED {resume}"
    yield "err", f"strata trace: window {n - 1} 1 1.00 ms"
    yield "out", "T 5"
    if cap > 1:
        yield "err", f"strata trace: window {n} 2 1.01 ms"
    if stop:
        yield "err", f"strata serve: deferred STOP dropped p={n} T=2 emitted=1"
    if len(out) > 3:
        yield "err", f"strata trace: window {n + 2} 1 1.10 ms"
    for t in out[1:]:
        yield "out", f"T {t}"
    consumed = ids + out[:-1]
    hashes = " ".join(k + "=0123456789abcdef" for k in probe.STATE)
    yield "err", f"strata serve: STATE_HASH L={len(consumed)} {hashes} ple_prev={consumed[-2]},{consumed[-1]}"
    finish = "cancel" if stop else "length"
    accepted = int(len(out) > 2)
    offered = int(len(out) > 1)
    yield (
        "out",
        f"DONE {len(out)} {n} 80.0 30.0 {finish} {accepted} {offered} {resume} 1 2 0 1 0.4 {n - resume} 0 chunk=256 experts_streamed=22",
    )
    yield (
        "err",
        f"strata serve: prompt {n} tokens = {resume} reused + {n - resume} read in 80 ms (10.0 tok/s), {len(out)} generated in 30 ms (10.0 tok/s), drafts accepted {accepted} of {offered}, {retained} checkpoints",
    )


def replay(input_events, ids, cap, resume, stop):
    sent = []
    row = probe.consume_response(iter(input_events).__next__, sent.append, ids, cap, resume, stop)
    if sent != ([b"STOP\n"] if stop else []):
        raise AssertionError("unexpected command")
    row["first_logits"] = "a" * 64
    return row


def request(name, ids, cap, resume=0, stop=False):
    return replay(events(ids, cap, resume, stop), ids, cap, resume, stop)


def complete():
    rows, prompts = probe.stopped(request)
    return rows, probe.fresh(request, prompts)


class TestProbe(unittest.TestCase):
    def test_observed_reuse_not_inferred_from_resume_length(self):
        for ids, cap, resume, stop, source, eligible in (
            (probe.PROMPT, 32, 0, True, "fresh", False),
            (probe.PROMPT, 32, probe.PIN, True, "checkpoint", False),
            (probe.PROMPT, 2, probe.PIN, False, "checkpoint", True),
            (probe.PROMPT + [5, 7], 1, 2052, False, "live", True),
            (probe.RESET, 1, 0, False, "fresh", False),
        ):
            lines = list(events(ids, cap, resume, stop))
            old = replay(lines, ids, cap, resume, stop)
            self.assertIsNone(old["reuse"])
            marker = f"strata serve: STATE_REUSE resume={resume} source={source} live_ok={int(eligible)} dropped_window={int(stop)}"
            lines.insert(-2, ("err", marker))
            current = replay(lines, ids, cap, resume, stop)
            self.assertEqual(current["state"], old["state"])
            self.assertEqual(current["reuse"], dict(source=source, live_ok=eligible, dropped_window=stop))
            for bad in (
                marker.replace(f"resume={resume}", "resume=37"),
                marker.replace(f"source={source}", "source=reread"),
                marker.replace(f"source={source}", "source=live" if source != "live" else "source=checkpoint"),
                marker.replace(f"live_ok={int(eligible)}", f"live_ok={int(not eligible)}"),
                marker.replace(f"dropped_window={int(stop)}", f"dropped_window={int(not stop)}"),
                marker + " live_ok=1",
            ):
                with self.subTest(marker=bad), self.assertRaises(probe.Incomplete):
                    replay([*lines[:-3], ("err", bad), *lines[-2:]], ids, cap, resume, stop)
            with self.assertRaises(probe.Incomplete):
                replay([*lines[:-2], ("err", marker), *lines[-2:]], ids, cap, resume, stop)

    def test_legacy_receipt_cannot_be_upgraded_by_guessing(self):
        rows, refs = complete()
        self.assertEqual(probe.compare(rows, refs)["reuse"], "unknown")
        rows["stop2051"]["reuse"] = dict(source="fresh", live_ok=False, dropped_window=True)
        with self.assertRaises(probe.Incomplete):
            probe.compare(rows, refs)

    def test_native_wire_order_and_first_logit_index(self):
        ids = probe.PROMPT
        engine = Mock()
        session = probe.Session.__new__(probe.Session)
        session.child = engine
        session.directory = Path("synthetic")
        session.index = 0
        session.read = iter([*events(ids, 32, 0, True), *events(probe.RESET, 1, 0, False)]).__next__
        with (
            patch.object(probe.driver, "_deadline", return_value=nullcontext()),
            patch.object(probe.driver, "_send") as send,
            patch.object(probe.fixed, "save") as save,
            patch.object(Path, "read_bytes", autospec=True, return_value=bytes(4 * probe.VOCAB)) as read,
            patch("builtins.print"),
        ):
            session.request("first_stop", ids, 32, stop=True)
            session.request("reset", probe.RESET, 1)
        command = ("GEN 32 pin=2049 " + ",".join(map(str, ids)) + "\n").encode("ascii")
        self.assertEqual(
            send.call_args_list,
            [
                call(engine, command),
                call(engine, b"STOP\n"),
                call(engine, b"GEN 1 ckpt=0 9707,11,1879\n"),
            ],
        )
        self.assertEqual(read.call_args_list, [call(session.directory / f"first.{i}") for i in range(2)])
        self.assertEqual(save.call_count, 2)

    def test_fixed_configuration(self):
        args = probe.arguments(CFG, "device0")
        for flag, val in {
            "--spec": "2",
            "--mtp-max-t": "2",
            "--suffix-draft": "3",
            "--prompt-cache": "3",
            "--lookup-max-t": "0",
            "--expert-cache": "6436",
            "--adapt-swaps": "0",
            "--gpu": "device0",
            "--kv-resident": "20480",
            "--max-context": "131072",
        }.items():
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], val)
        self.assertIn("--serve", args)
        self.assertIn("--greedy", args)
        self.assertFalse({"--mtp", "--seed", "--expert-profile-save", "--draft-model"}.intersection(args))
        ready = probe.startup([INFO, "READY 131072"], START, CFG)
        self.assertEqual(ready["expert_slots"], 6944)
        for wrong in ("lookup=0", "spec=4", "kv_resident=8192"):
            name = wrong.split("=")[0]
            bad = " ".join(wrong if token.startswith(name + "=") else token for token in INFO.split())
            with self.assertRaises(ValueError):
                probe.startup([bad, "READY 131072"], START, CFG)

    def test_two_real_stop_markers_then_branch_and_cap(self):
        rows, refs = complete()
        self.assertTrue(probe.compare(rows, refs)["passed"])
        for n in (2051, 2052):
            self.assertEqual(rows[f"stop{n}"]["dropped"], [[n, 2, 1]])
        self.assertEqual(rows["stop2052"]["resume"], 2049)
        self.assertEqual(rows["branch"]["resume"], 2049)
        self.assertEqual(rows["live"]["resume"], 2052)
        self.assertNotEqual(rows["live"]["prompt_sha256"], rows["branch"]["prompt_sha256"])
        self.assertTrue(all(r["resume"] == 0 for r in refs.values()))

    def test_unobserved_stop_and_wrong_resume_rejected(self):
        ids = probe.PROMPT
        lines = list(events(ids, 32, 0, True))
        for before, after in (
            ("deferred STOP dropped", "ordinary STOP"),
            ("emitted=1", "emitted=2"),
            ("window 2051 2", "window 2051 1"),
            ("T=2", "T=1"),
            ("cancel", "length"),
            ("checkpoint at 2049", "checkpoint at 2048"),
            ("RESUME 0", "RESUME 2049"),
            ("REUSED 0", "REUSED 2049"),
            ("L=2051", "L=2052"),
            ("ple_prev=", "ple_prev=1,"),
            ("1 checkpoints", "0 checkpoints"),
            ("T 5", "T 248046"),
        ):
            with self.subTest(field=before), self.assertRaises(probe.Incomplete):
                replay([(tag, line.replace(before, after)) for tag, line in lines], ids, 32, 0, True)

    def test_reordered_pipes(self):
        ids = probe.PROMPT
        lines = list(events(ids, 32, 0, True))
        lines[-1], lines[-2] = lines[-2], lines[-1]
        self.assertEqual(replay(lines, ids, 32, 0, True)["finish"], "cancel")

    def test_incomplete_or_false_parity(self):
        rows, refs = complete()
        refs["long"]["accepted"] = 0
        with self.assertRaises(probe.Incomplete):
            probe.compare(rows, refs)
        rows, refs = complete()
        refs["live"]["resume"] = 2049
        with self.assertRaises(probe.Incomplete):
            probe.compare(rows, refs)
        for key in ("first_logits", "ids"):
            rows, refs = complete()
            rows["branch"][key] = "other" if key == "first_logits" else [10, 9, 8, 7]
            self.assertFalse(probe.compare(rows, refs)["passed"])
        rows, refs = complete()
        rows["live"]["state"]["stale"] = "0" * 16
        self.assertTrue(probe.compare(rows, refs)["passed"])
        rows["live"]["state"]["kv"] = "0" * 16
        self.assertFalse(probe.compare(rows, refs)["passed"])

    def test_first_logits_exact_hash(self):
        values = array("f", [0]) * probe.VOCAB
        values[5] = 2
        first = probe.first_logits(values.tobytes(), 5)
        values[6] = 1
        self.assertNotEqual(probe.first_logits(values.tobytes(), 5), first)
        with self.assertRaises(probe.Incomplete):
            probe.first_logits(values.tobytes(), 6)
        values[6] = float("nan")
        with self.assertRaises(probe.Incomplete):
            probe.first_logits(values.tobytes(), 5)
        with self.assertRaises(probe.Incomplete):
            probe.first_logits(b"", 5)


if __name__ == "__main__":
    unittest.main()
