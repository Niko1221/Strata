"""0.2.25 (PLAN-0224 item 12): the hand-written Hy4 build lines name every host source file the CMake target builds.

`hy4_cpu_k512.cpp` (the AVX-512 CPU expert kernels) was added to the CMake target but not to the lines of `.github/workflows/intel-runner.yml` (the B70 Hy4 job) and
`tools/hy4/build_hy4_hip_linux.sh`, which list the host objects by hand. This pins that no host source of the target can be missing from them again.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CMAKE = REPO / "engine" / "src" / "hy4flash" / "run" / "CMakeLists.txt"
HAND_BUILDS = [REPO / ".github" / "workflows" / "intel-runner.yml", REPO / "tools" / "hy4" / "build_hy4_hip_linux.sh", REPO / "engine" / "src" / "hy4flash" / "sycl" / "build_hy4_sycl.sh"]
# the two that carry the engine-side files (reader, codecs) are compiled by their own lines; what matters is the hy4flash/run host sources
HOST_SOURCES_OF_THE_TARGET = re.compile(r"add_executable\(strata-hy4 ([^)]*)\)", re.S)


def target_host_sources() -> list[str]:
    text = CMAKE.read_text(encoding="utf-8")
    body = HOST_SOURCES_OF_THE_TARGET.search(text).group(1)
    names = [tok for tok in re.findall(r"[\w./-]+\.cpp", body) if "/" not in tok and not tok.endswith(".hip.cpp")]
    return names


class Hy4HandBuildLines(unittest.TestCase):
    def test_the_target_has_the_host_sources_the_test_expects(self):
        names = target_host_sources()
        self.assertIn("hy4_cpu_experts.cpp", names)
        self.assertIn("hy4_cpu_k512.cpp", names)

    def test_every_host_source_of_the_target_is_compiled_by_each_hand_written_build(self):
        names = target_host_sources()
        for path in HAND_BUILDS:
            text = path.read_text(encoding="utf-8")
            for name in names:
                self.assertIn(name, text, f"{path.relative_to(REPO)} does not compile {name}, which the CMake target builds")

    def test_the_k512_object_is_linked_not_only_compiled(self):
        for path in HAND_BUILDS:
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".sh" and path.name == "build_hy4_hip_linux.sh":
                self.assertIn("hy4_cpu_k512.cpp", text)             # its loop compiles every listed file into objs[] that the link line takes
            else:
                self.assertGreaterEqual(text.count("hy4_cpu_k512.o"), 2, f"{path.name}: the object is made but never listed for the link")


if __name__ == "__main__":
    unittest.main()
