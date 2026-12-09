import unittest
from unittest.mock import patch
import subprocess

import strata_resource_admission as A


def meminfo(available=12 * 1024 * 1024, total=32 * 1024 * 1024, free=8 * 1024 * 1024):
    return (f"MemAvailable: {available} kB\n"
            f"SwapTotal: {total} kB\n"
            f"SwapFree: {free} kB\n")


def psi(memory=0.0, io=0.0):
    def row(value):
        return (f"some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
                f"full avg10={value:.2f} avg60={value:.2f} avg300=0.00 total=0\n")
    return row(memory), row(io)


class ResourceAdmissionTests(unittest.TestCase):
    def test_accepts_exact_ram_and_swap_reserves(self):
        memory, io = psi()
        result = A.local_guard(meminfo(), memory, io)
        self.assertEqual(result["mem_available_kib"], 12 * 1024 * 1024)

    def test_rejects_ram_below_floor(self):
        memory, io = psi()
        with self.assertRaisesRegex(A.AdmissionError, "RAM reserve"):
            A.local_guard(meminfo(available=12 * 1024 * 1024 - 1), memory, io)

    def test_rejects_swap_below_absolute_or_fractional_floor(self):
        memory, io = psi()
        with self.assertRaisesRegex(A.AdmissionError, "swap reserve"):
            A.local_guard(meminfo(free=6 * 1024 * 1024), memory, io)
        with self.assertRaisesRegex(A.AdmissionError, "swap reserve"):
            A.local_guard(meminfo(total=64 * 1024 * 1024, free=12 * 1024 * 1024), memory, io)

    def test_rejects_memory_and_io_pressure(self):
        memory, io = psi(memory=1.0)
        with self.assertRaisesRegex(A.AdmissionError, "memory pressure"):
            A.local_guard(meminfo(), memory, io)
        memory, io = psi(io=5.0)
        with self.assertRaisesRegex(A.AdmissionError, "I/O pressure"):
            A.local_guard(meminfo(), memory, io)

    def test_fails_closed_on_missing_or_malformed_metrics(self):
        memory, io = psi()
        with self.assertRaisesRegex(A.AdmissionError, "metrics unavailable"):
            A.local_guard("MemAvailable: invalid", memory, io)
        with self.assertRaisesRegex(A.AdmissionError, "metrics unavailable"):
            A.local_guard(meminfo(), "some avg10=0.0\n", io)

    def test_checks_local_before_remote(self):
        with patch.object(A, "local_guard", side_effect=A.AdmissionError("local hold")), \
             patch.object(A.subprocess, "run") as remote:
            with self.assertRaisesRegex(A.AdmissionError, "local hold"):
                A.guard(ssh_target="scott@x1", known_hosts="/known_hosts")
            remote.assert_not_called()

    def test_checks_remote_after_local_passes(self):
        memory, io = psi()
        with patch.object(A, "local_guard", return_value={"mem_available_kib": 1}), \
             patch.object(A.subprocess, "run") as remote:
            remote.return_value.returncode = 1
            with self.assertRaisesRegex(A.AdmissionError, "x1-370"):
                A.guard(ssh_target="scott@x1", known_hosts="/known_hosts")
            command = remote.call_args.args[0]
            self.assertIn("StrictHostKeyChecking=yes", command)
            self.assertIn("HostKeyAlias=x1-370", command)
            remote.assert_called_once()

    def test_remote_timeout_fails_closed(self):
        with patch.object(A, "local_guard", return_value={}), \
             patch.object(A.subprocess, "run", side_effect=subprocess.TimeoutExpired("ssh", 8)):
            with self.assertRaisesRegex(A.AdmissionError, "unavailable"):
                A.guard(ssh_target="scott@x1", known_hosts="/known_hosts")


if __name__ == "__main__":
    unittest.main()
