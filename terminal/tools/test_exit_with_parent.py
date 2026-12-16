"""tools/test_exit_with_parent.py: the model packer (bin/strata-prepare iq-pack) ends when setup (its parent) ends (the app quit during
"Prepare and load").

    python -m unittest tools/test_exit_with_parent.py -v

The packer is kept waiting on a FIFO as its model file (it watches its parent before it opens the model), so these tests need POSIX.
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from strata_control import native_helpers  # noqa: E402


def packer(folder: Path) -> list[str]:
    """A packer that waits for ever: its model is a FIFO nothing writes to."""
    fifo = folder / "model.gguf"
    os.mkfifo(fifo)
    return [str(native_helpers.program("prepare")), "iq-pack", "--gguf", str(fifo), "--out", str(folder / "pack")]


def _alive(pid: int) -> bool:
    if os.name == "nt":
        return str(pid) in subprocess.run(["tasklist", "/FI", "PID eq %d" % pid], capture_output=True, text=True).stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                                # a zombie has ended
        return Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


@unittest.skipIf(os.name == "nt", "the waiting packer needs a FIFO")
class ExitWithParent(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def ends(self, child, seconds=15) -> bool:
        end = time.time() + seconds
        while time.time() < end and child.poll() is None:
            time.sleep(0.2)
        return child.poll() is not None

    def test_only_when_setup_asks_for_it(self):
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        child = subprocess.Popen(packer(self.folder), stderr=subprocess.PIPE, text=True,
                                 env=dict(os.environ, STRATA_EXIT_WITH_PARENT="0"))
        try:
            sleeper.kill()
            sleeper.wait(30)
            self.assertFalse(self.ends(child, 3), "the packer ended though nothing asked it to watch a process")
        finally:
            child.kill()
            child.wait(30)
            child.stderr.close()

    def test_a_number_names_the_process_to_watch(self):
        """#6190: setup.py passes its own id. A venv's python.exe on Windows is a launcher, so the packer's direct parent is a
        stub that lives as long as the packer does; the packer has to follow the id it was told, not its parent."""
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        child = subprocess.Popen(packer(self.folder), stderr=subprocess.PIPE, text=True,
                                 env=dict(os.environ, STRATA_EXIT_WITH_PARENT=str(sleeper.pid)))
        try:
            self.assertFalse(self.ends(child, 2), "the packer ended while the process it watches was still there")
            sleeper.kill()
            sleeper.wait(30)
            self.assertTrue(self.ends(child), "the packer kept running after the process it was told to watch ended")
            self.assertEqual(child.returncode, 1)
            self.assertIn("the process that started this step has ended: stopping", child.stderr.read())
        finally:
            for p in (child, sleeper):
                if p.poll() is None:
                    p.kill()
                p.wait(30)
            child.stderr.close()

    def test_a_packer_ends_with_the_process_that_started_it(self):
        """setup.py killed: the packer, its child, must not go on writing (a grandchild whose parent is gone)."""
        parent_code = ("import subprocess,sys,os,time; env=dict(os.environ, STRATA_EXIT_WITH_PARENT='1'); "
                       "p=subprocess.Popen(%r, env=env, stderr=subprocess.DEVNULL); "
                       "print(p.pid, flush=True); time.sleep(1); os._exit(0)" % packer(self.folder))   # (a second for the packer to start watching)
        r = subprocess.Popen([sys.executable, "-c", parent_code], stdout=subprocess.PIPE, text=True)
        pid = int(r.stdout.readline())
        r.wait(30)
        r.stdout.close()
        end = time.time() + 15
        alive = True
        while time.time() < end and alive:
            time.sleep(0.3)
            alive = _alive(pid)
        if alive:
            os.kill(pid, 9)
        self.assertFalse(alive, "the packer kept running after setup ended")


class ControlProgram(unittest.TestCase):
    def test_the_control_cli_ends_with_the_host_that_started_it(self):
        """strata_control/parentwatch.py (strata.py calls it first): a `strata drafting fetch` the host asked for ends when the host is gone."""
        root = HERE.parent
        child_code = ("import sys,time; sys.path.insert(0, %r); from strata_control.parentwatch import exit_with_parent as w; w(poll=0.2); "
                      "print('up', flush=True); time.sleep(60)" % str(root))
        parent_code = ("import subprocess,sys,os; env=dict(os.environ, STRATA_EXIT_WITH_PARENT='1'); "
                       "p=subprocess.Popen([sys.executable,'-c',%r], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); "
                       "print(p.pid, flush=True); p.stdout.readline(); print('ready', flush=True); sys.stdout.flush(); os._exit(0)" % child_code)
        r = subprocess.Popen([sys.executable, "-c", parent_code], stdout=subprocess.PIPE, text=True)
        pid = int(r.stdout.readline())
        r.stdout.readline()
        r.wait(30)
        end = time.time() + 15
        alive = True
        while time.time() < end and alive:
            time.sleep(0.3)
            alive = _alive(pid)
        if alive:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
            else:
                os.kill(pid, 9)
        self.assertFalse(alive, "the Control program kept running after its host ended")
        text = (root / "strata.py").read_text(encoding="utf-8")
        self.assertLess(text.index("exit_with_parent()"), text.index("refuse_old_updater(sys.argv"))

    def test_without_the_variable_nothing_watches(self):
        sys.path.insert(0, str(HERE.parent))
        from strata_control import parentwatch
        self.assertFalse(parentwatch.exit_with_parent(env={}))


if __name__ == "__main__":
    unittest.main()
