"""#4896: safe self-healing for orphaned runtime records — "lost host has no valid child ownership record".

A state file whose child ownership marker is gone used to refuse recovery with exit 6 forever: every
start of the profile died the same way until a human moved the files aside. These tests pin the new
contract — the record is proved orphaned (host pid gone, lease free, nothing this profile launched
still running, no control listener) before anything moves, and then quarantined into a timestamped
folder instead of being deleted. Every proof that cannot be completed still refuses with exit 6 and
leaves all files exactly where they are; a live runtime is never touched, and the shutdown path no
longer creates the state-without-marker pair itself.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata_control import profiles, runtime  # noqa: E402

PROFILE = "local"
TOKEN = "a" * 64
DEAD_PID = 999999


class OrphanRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-orphan-test-")
        self.addCleanup(shutil.rmtree, self.temp.name, ignore_errors=True)
        self.root = Path(self.temp.name)
        env = mock.patch.dict(os.environ, {
            "STRATA_PROFILE_DIR": str(self.root / "profiles"),
            "STRATA_RUNTIME_DIR": str(self.root / "runtime"),
            "XDG_STATE_HOME": str(self.root / "state"),      # procs/ records stay out of the person's own state
        })
        env.start()
        self.addCleanup(env.stop)
        for name in ("STRATA_API_KEY", "STRATA_TELEMETRY_KEY"):
            previous = os.environ.pop(name, None)
            self.addCleanup(self._restore, name, previous)
        self.state_path, self.socket_path, _ = runtime._paths(PROFILE)

    @staticmethod
    def _restore(name, previous):
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous

    @staticmethod
    def _state_address(socket_path, port=54321):
        """The address `_read_state` accepts. POSIX: the derived socket path. Windows: a loopback
        endpoint with a real port — the tcp:127.0.0.1:0 placeholder `_paths` returns there fails the
        shape check. Nothing binds these ports; the tests only ever validate the address."""
        return f"tcp:127.0.0.1:{port}" if runtime.WINDOWS else str(socket_path)

    def _write_state(self, *, token=TOKEN, host_pid=DEAD_PID):
        state = {"schema_version": 1, "profile": PROFILE, "socket": self._state_address(self.socket_path),
                 "token": token, "host_pid": host_pid}
        lease = runtime._write_new(self.state_path, (json.dumps(state) + "\n").encode())
        runtime._unlock_file(lease)
        os.close(lease)
        return state

    def _write_marker(self, *, token=TOKEN, **overrides):
        record = {"host_token": token, "phase": "owned", "pid": DEAD_PID + 1,
                  "ready": str(self.state_path.parent / f"{PROFILE}-{'c' * 32}.ready.json")}
        record.update(overrides)
        marker = runtime._child_marker(PROFILE, token)
        marker.write_text(json.dumps(record), encoding="utf-8")
        marker.chmod(0o600)
        return marker

    @contextmanager
    def _proved_orphan(self):
        """The proofs only a dead environment can supply: the recorded host pid is gone and no launch
        record of this profile verifies as live."""
        with mock.patch.object(runtime, "_pid_exists", return_value=False), \
                mock.patch.object(runtime, "_profile_proc_records", return_value=[]):
            yield

    def _quarantine_dirs(self):
        quarantine = self.state_path.parent / "quarantine"
        return sorted(p for p in quarantine.glob("*") if p.is_dir()) if quarantine.is_dir() else []

    def _filled_quarantine_dirs(self):
        return [p for p in self._quarantine_dirs() if any(p.iterdir())]

    # 1) Host and child running normally: a live owner keeps its lease, recovery must refuse.
    def test_a_live_host_and_child_are_never_recovered_over(self):
        self._write_state()
        self._write_marker()
        lease = os.open(self.state_path, os.O_RDWR)        # a live host holds the lease for its whole lifetime
        self.assertTrue(runtime._lock_file(lease, exclusive=True))
        try:
            with self.assertRaisesRegex(profiles.ProfileError, "live managed runtime"):
                runtime._recover_stale(PROFILE, wait=0)
        finally:
            runtime._unlock_file(lease)
            os.close(lease)
        self.assertTrue(self.state_path.exists())
        self.assertTrue(runtime._child_marker(PROFILE, TOKEN).exists())
        self.assertEqual(self._quarantine_dirs(), [])

    # 2) Host was unexpectedly killed.
    def test_a_host_pid_that_still_holds_a_strata_process_refuses(self):
        self._write_state()
        with mock.patch.object(runtime, "_pid_exists", return_value=True), \
                mock.patch.object(runtime.procs, "command_line",
                                 return_value=["python3", "-m", "strata_control.runtime", "--host", PROFILE]), \
                mock.patch.object(runtime, "_profile_proc_records", return_value=[]):
            with self.assertRaisesRegex(profiles.ProfileError, "recorded host process is still there"):
                runtime._recover_stale(PROFILE, wait=0)
        self.assertTrue(self.state_path.exists())
        self.assertEqual(self._quarantine_dirs(), [], "a refusal must not move anything")

    def test_a_reused_host_pid_of_a_foreign_process_does_not_block_recovery(self):
        self._write_state()
        with mock.patch.object(runtime, "_pid_exists", return_value=True), \
                mock.patch.object(runtime.procs, "command_line", return_value=["/usr/sbin/cron", "-f"]), \
                mock.patch.object(runtime, "_profile_proc_records", return_value=[]):
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists())
        self.assertEqual(len(self._filled_quarantine_dirs()), 1)

    def test_a_state_without_a_usable_host_pid_refuses(self):
        self._write_state(host_pid=None)
        with self._proved_orphan():
            with self.assertRaisesRegex(profiles.ProfileError, "no usable host pid"):
                runtime._recover_stale(PROFILE, wait=0)
        self.assertTrue(self.state_path.exists())
        self.assertEqual(self._quarantine_dirs(), [])

    # 3) Child was unexpectedly killed — the record is intact, recovery runs the normal path.
    def test_a_lost_child_recovers_and_cleans_its_ready_file(self):
        self._write_state()
        ready = self.state_path.parent / f"{PROFILE}-{'c' * 32}.ready.json"
        ready.write_text("{}", encoding="utf-8")
        ready.chmod(0o600)
        self._write_marker()
        with mock.patch.object(runtime, "_child_present", return_value=False):
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists())
        self.assertFalse(ready.exists(), "the ready file is cleaned on the normal path")
        self.assertFalse(runtime._child_marker(PROFILE, TOKEN).exists())
        self.assertEqual(self._quarantine_dirs(), [], "the normal path still deletes, it does not quarantine")

    def test_a_child_that_died_leaving_its_ready_file_behind_recovers_too(self):
        self._write_state()
        self._write_marker()          # the ready path names a file that is not there
        with mock.patch.object(runtime, "_child_present", return_value=False):
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists())
        self.assertFalse(runtime._child_marker(PROFILE, TOKEN).exists())

    # 4) Host state present, child marker missing → quarantine after the proofs.
    def test_state_without_marker_is_quarantined_after_the_proofs(self):
        self._write_state()
        snapshot = self.state_path.parent / f"{PROFILE}-{TOKEN}-{'b' * 32}.rollback.json"
        snapshot.write_text("{}", encoding="utf-8")
        snapshot.chmod(0o600)
        with self._proved_orphan():
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists(), "the state file must leave the runtime dir")
        folders = self._quarantine_dirs()
        self.assertEqual(len(folders), 1)
        folder = folders[0]
        self.assertRegex(folder.name, rf"^{PROFILE}-\d{{8}}-\d{{6}}-[0-9a-f]{{8}}$")
        self.assertTrue((folder / self.state_path.name).is_file())
        self.assertTrue((folder / snapshot.name).is_file(), "the snapshot travels with the record")
        self.assertEqual(json.loads((folder / self.state_path.name).read_text())["token"], TOKEN,
                         "the quarantined state must keep its content")
        self.assertIsNone(runtime._read_state(PROFILE), "the profile now reads as stopped")
        self.assertFalse(runtime._recover_stale(PROFILE, wait=0), "a second recovery finds nothing to do")

    def test_a_corrupt_marker_goes_to_quarantine_as_evidence(self):
        self._write_state()
        marker = runtime._child_marker(PROFILE, TOKEN)
        marker.write_text("{not json", encoding="utf-8")
        marker.chmod(0o600)
        with self._proved_orphan():
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        folders = self._filled_quarantine_dirs()
        self.assertEqual(len(folders), 1)
        self.assertTrue((folders[0] / marker.name).is_file(), "the corrupt marker is evidence and travels")
        self.assertTrue((folders[0] / self.state_path.name).is_file())

    # 5) Host state and marker present, but the host pid is gone → the record drives recovery.
    def test_state_and_marker_present_but_host_pid_gone_recovers(self):
        self._write_state(host_pid=DEAD_PID)      # the recorded host is dead; the record is intact
        self._write_marker()
        with self._proved_orphan(), mock.patch.object(runtime, "_child_present", return_value=False):
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists())
        self.assertFalse(runtime._child_marker(PROFILE, TOKEN).exists())
        self.assertEqual(self._quarantine_dirs(), [], "the normal path still deletes, it does not quarantine")

    # Proof 2: recorded processes — a live one refuses, a dead one does not block.
    def test_a_recorded_engine_that_still_runs_refuses(self):
        self._write_state()
        procs_dir = runtime.procs.procs_dir(create=True)
        record = {"schema": 1, "pid": 4321, "token": "b" * 64, "cmd": ["python3", "-m", "serve.server"],
                  "role": "engine", "profile": PROFILE, "parent": {"pid": os.getpid(), "token": "c" * 64},
                  "written_at": time.time()}
        (procs_dir / "4321.json").write_text(json.dumps(record), encoding="utf-8")
        with mock.patch.object(runtime, "_pid_exists", return_value=False), \
                mock.patch.object(runtime.procs, "is_same", return_value=True):
            with self.assertRaisesRegex(profiles.ProfileError, "still running"):
                runtime._recover_stale(PROFILE, wait=0)
        self.assertTrue(self.state_path.exists(), "a live engine refuses the quarantine")
        self.assertTrue((procs_dir / "4321.json").exists(), "recovery never touches the record itself")
        self.assertEqual(self._quarantine_dirs(), [])

    def test_a_record_whose_process_is_gone_does_not_block_recovery(self):
        self._write_state()
        procs_dir = runtime.procs.procs_dir(create=True)
        record = {"schema": 1, "pid": 4321, "token": "b" * 64, "cmd": ["python3", "-m", "serve.server"],
                  "role": "engine", "profile": PROFILE, "parent": {"pid": os.getpid(), "token": "c" * 64},
                  "written_at": time.time()}
        (procs_dir / "4321.json").write_text(json.dumps(record), encoding="utf-8")
        with mock.patch.object(runtime, "_pid_exists", return_value=False), \
                mock.patch.object(runtime.procs, "is_same", return_value=False):
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists())
        self.assertTrue((procs_dir / "4321.json").exists(),
                        "the stale record belongs to end_leftovers, not to recovery")

    # Proof 3: the control socket — POSIX only. On Windows the endpoint is a loopback port chosen at
    # bind time: there is no filesystem artifact, and recovery skips this proof by design.
    @unittest.skipIf(runtime.WINDOWS, "the control-socket proof inspects a filesystem socket; Windows runs a loopback listener with no artifact")
    def test_a_live_control_listener_refuses(self):
        self._write_state()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket_path))
        listener.listen(1)
        try:
            with self._proved_orphan():
                with self.assertRaisesRegex(profiles.ProfileError, "control listener still owns"):
                    runtime._recover_stale(PROFILE, wait=0)
            self.assertTrue(self.state_path.exists())
            self.assertTrue(Path(self.socket_path).exists(), "a refusal leaves the socket alone")
        finally:
            listener.close()
            Path(self.socket_path).unlink(missing_ok=True)

    @unittest.skipIf(runtime.WINDOWS, "the control-socket proof inspects a filesystem socket; Windows runs a loopback listener with no artifact")
    def test_a_socket_path_that_is_not_a_socket_refuses(self):
        self._write_state()
        Path(self.socket_path).write_text("", encoding="utf-8")      # a plain file where the socket should be
        Path(self.socket_path).chmod(0o600)
        try:
            with self._proved_orphan():
                with self.assertRaisesRegex(profiles.ProfileError, "socket is invalid"):
                    runtime._recover_stale(PROFILE, wait=0)
            self.assertTrue(self.state_path.exists())
        finally:
            Path(self.socket_path).unlink(missing_ok=True)

    # 6) Recovery interrupted during file cleanup.
    def test_an_interrupted_quarantine_keeps_everything_retryable(self):
        self._write_state()
        with self._proved_orphan(), mock.patch.object(Path, "rename", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(profiles.ProfileError, "could not be quarantined"):
                runtime._recover_stale(PROFILE, wait=0)
        self.assertTrue(self.state_path.exists(), "a failed quarantine must not take the state file with it")
        with self._proved_orphan():
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertFalse(self.state_path.exists())
        self.assertEqual(len(self._filled_quarantine_dirs()), 1)

    def test_an_interruption_between_state_and_marker_leaves_a_harmless_orphan(self):
        self._write_state()
        marker = self._write_marker()
        self.state_path.unlink()          # the interruption point of the new order: state gone, marker survived
        self.assertTrue(marker.exists())
        self.assertFalse(runtime._recover_stale(PROFILE, wait=0), "recovery runs only on a state file")
        self.assertIsNone(runtime._read_state(PROFILE))
        lease = runtime._write_new(self.state_path, b"{}")     # a fresh start can take the lease again
        runtime._unlock_file(lease)
        os.close(lease)
        self.assertTrue(self.state_path.exists())
        self.assertTrue(marker.exists(), "the orphan marker stays — it blocks nothing")

    def test_the_kept_state_pair_refuses_and_the_orphan_pair_does_not(self):
        # the asymmetry the fix relies on: a state file without its marker is the dangerous pair,
        # a marker without a state file is harmless debris the next quarantine sweeps away.
        self._write_state()
        self.state_path.unlink()
        marker = self._write_marker()
        self.assertTrue(marker.exists())
        self.assertFalse(runtime._recover_stale(PROFILE, wait=0))     # no state → nothing to recover
        self._write_state()                                           # a new host writes its state again
        with self._proved_orphan():
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))  # healed through the orphan path
        self.assertFalse(marker.exists(), "the orphan marker is swept with the record")

    # 7) Two recovery attempts at once.
    def test_two_recoveries_at_once_leave_one_record_and_no_damage(self):
        self._write_state()
        barrier = threading.Barrier(2)
        outcomes = []
        lock = threading.Lock()

        def run():
            barrier.wait(timeout=5)
            try:
                outcome = runtime._recover_stale(PROFILE, wait=0)
            except Exception as exc:          # a loser may refuse on the lease, no-op, or hit the race window below
                outcome = exc
            with lock:
                outcomes.append(outcome)

        threads = [threading.Thread(target=run) for _ in range(2)]
        with self._proved_orphan():
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=15)
        self.assertEqual(len(outcomes), 2, "both recoveries must finish")
        self.assertEqual(sum(1 for o in outcomes if o is True), 1,
                         f"exactly one recovery may heal the record, got {outcomes!r}")
        self.assertFalse(self.state_path.exists(), "the state file must be gone from the runtime dir")
        filled = self._filled_quarantine_dirs()
        self.assertEqual(len(filled), 1, "the record must be quarantined exactly once")
        self.assertEqual(len(list(filled[0].glob(self.state_path.name))), 1)

    # Shutdown asymmetry: _remove_own_state reports what happened; serve() keeps the marker on "kept".
    def test_remove_own_state_reports_removed_absent_foreign_and_kept(self):
        host = runtime.Host(PROFILE, shutdown_timeout=2)
        host.token = TOKEN
        self._write_state()
        self.assertEqual(host._remove_own_state(), "removed")
        self.assertFalse(self.state_path.exists())
        self.assertEqual(host._remove_own_state(), "absent")
        self._write_state(token="b" * 64)                # another host's state is never removed by this one
        self.assertEqual(host._remove_own_state(), "foreign")
        self.assertTrue(self.state_path.exists())
        self.state_path.write_text("{corrupt", encoding="utf-8")   # unreadable → kept; serve() must keep the marker
        self.state_path.chmod(0o600)
        self.assertEqual(host._remove_own_state(), "kept")
        self.assertTrue(self.state_path.exists(), "a kept state file must not be removed")

    # The sweep stays inside its own profile.
    def test_the_quarantine_sweep_stays_inside_its_own_profile(self):
        self._write_state()
        twin_state, twin_socket, _ = runtime._paths("local-2")
        twin_token = "d" * 64
        twin = {"schema_version": 1, "profile": "local-2", "socket": self._state_address(twin_socket, 54322),
                "token": twin_token, "host_pid": DEAD_PID}
        lease = runtime._write_new(twin_state, (json.dumps(twin) + "\n").encode())
        runtime._unlock_file(lease)
        os.close(lease)
        twin_marker = runtime._child_marker("local-2", twin_token)
        twin_marker.write_text(json.dumps({"host_token": twin_token, "phase": "no_child"}), encoding="utf-8")
        twin_marker.chmod(0o600)
        with self._proved_orphan():
            self.assertTrue(runtime._recover_stale(PROFILE, wait=0))
        self.assertTrue(twin_state.exists(), "another profile's state is never swept")
        self.assertTrue(twin_marker.exists(), "another profile's marker is never swept")
        folders = self._filled_quarantine_dirs()
        self.assertEqual(len(folders), 1)
        self.assertEqual([p.name for p in folders[0].iterdir()], [self.state_path.name])

    # 8) The lifecycle lock serializes recovery against a concurrent start (#4896 race audit).
    def test_cleanup_heals_a_proven_orphan_under_the_lifecycle_lock(self):
        self._write_state()
        with self._proved_orphan():
            result = runtime.cleanup(PROFILE)
        self.assertTrue(result["ok"])
        self.assertTrue(result["recovered"], "cleanup must heal the orphan record")
        self.assertFalse(self.state_path.exists(), "the healed record is gone from the runtime dir")
        self.assertEqual(len(self._filled_quarantine_dirs()), 1, "the record is quarantined exactly once")

    def test_stop_lost_defers_to_an_owner_that_took_the_profile_under_the_lock(self):
        self._write_state()
        # First lease probe (before the lock): free. Re-check under the lock: an owner took the
        # profile while this waited. Then the normal stop applies — None, and nothing is moved.
        with mock.patch.object(runtime, "_host_lease_active", side_effect=[False, True]):
            self.assertIsNone(runtime._stop_lost(PROFILE))
        self.assertTrue(self.state_path.exists(), "a record with a live owner is never recovered over")
        self.assertEqual(self._filled_quarantine_dirs(), [])

    def test_two_lost_host_stops_at_once_heal_the_record_exactly_once(self):
        self._write_state()
        barrier = threading.Barrier(2)
        outcomes = []
        lock = threading.Lock()

        def run():
            barrier.wait(timeout=5)
            try:
                outcome = runtime.recover_lost(PROFILE)
            except Exception as exc:          # a loser may refuse on the lease or hit the race window
                outcome = exc
            with lock:
                outcomes.append(outcome)

        threads = [threading.Thread(target=run) for _ in range(2)]
        with self._proved_orphan():
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
        self.assertEqual(len(outcomes), 2, "both recoveries must finish")
        healed = [o for o in outcomes if isinstance(o, dict) and o.get("recovered")]
        self.assertEqual(len(healed), 1, f"exactly one recovery may heal the record, got {outcomes!r}")
        self.assertFalse(self.state_path.exists(), "the state file must be gone from the runtime dir")
        filled = self._filled_quarantine_dirs()
        self.assertEqual(len(filled), 1, "the record must be quarantined exactly once")


if __name__ == "__main__":
    unittest.main()