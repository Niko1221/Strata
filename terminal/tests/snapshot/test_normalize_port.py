"""The snapshot harness does not depend on which port the app's host found free (a real Strata server on 18500 made every app entry fail against the golden)."""
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.snapshot.normalize import normalize

WORLD = SimpleNamespace(root=Path("C:/scratch/snap-run"))


class AppPort(unittest.TestCase):
    def test_every_port_of_the_apps_range_is_written_as_its_first(self):
        for port in (18500, 18501, 18510, 18599):
            self.assertEqual(normalize({"config_file": {"port": port}}, WORLD)["config_file"]["port"], 18500, port)

    def test_other_ports_are_left_alone(self):
        for port in (8080, 8081, 18499, 18600, 9000):
            self.assertEqual(normalize({"config_file": {"port": port}}, WORLD)["config_file"]["port"], port, port)

    def test_only_a_whole_number_under_the_key_port_is_touched(self):
        out = normalize({"a": {"port": "18501"}, "b": {"ports": 18501}, "c": {"port": True}}, WORLD)
        self.assertEqual(out["a"]["port"], "18501")
        self.assertEqual(out["b"]["ports"], 18501)
        self.assertIs(out["c"]["port"], True)


if __name__ == "__main__":
    unittest.main()
