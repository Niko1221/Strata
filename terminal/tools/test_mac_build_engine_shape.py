"""tools/packaging/mac/build_engine.sh with SHAPE=q4_lite builds the Mac Qwen4-35B-A3B engine package (component strata-q4-lite) from the
repository script itself, as build_cuda_linux.sh and build_sycl_*.sh do with SHAPE; without SHAPE it builds the strata-engine package exactly as
before.  Until 0.2.32 the Mac q4_lite package was made from an edited copy of this script (five sed edits); these tests pin the same five
changes in the script, under SHAPE only.

    python -m unittest tools.test_mac_build_engine_shape -v
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT.parent / "tools" / "packaging" / "mac" / "build_engine.sh"


class MacBuildEngineShape(unittest.TestCase):
    def setUp(self):
        self.sh = SCRIPT.read_text(encoding="utf-8")

    def test_the_shape_reaches_cmake_the_manifest_and_build_json(self):
        self.assertIn('GEOM_CMAKE="-DSTRATA_GEOMETRY=$SHAPE"', self.sh)
        self.assertIn('-DSTRATA_BUILD_ID="$BUILD_ID" -DSTRATA_METAL_VERSION="$VERSION-metal" $GEOM_CMAKE $sym_cmake', self.sh)
        self.assertIn('SHAPE_ARGS=(--shape "$SHAPE")', self.sh)
        self.assertIn('--platform macos-arm64 --tree "${SHAPE_ARGS[@]}"', self.sh)
        self.assertIn('GEOM_JSON=\', "geometry": "\'"$SHAPE"\'"\'', self.sh)
        self.assertIn('"vision": "metal"\'"$GEOM_JSON$WINDOW_JSON"\'}', self.sh)
        # release 0.2.34 X4: a wide-window build (STRATA_CMAKE_EXTRA=-DSTRATA_WINDOW_MAX_T=64) records "verify_max_t" in BUILD.json, and the
        # extra configure arguments reach cmake
        self.assertIn('$GEOM_CMAKE $sym_cmake ${STRATA_CMAKE_EXTRA:-}', self.sh)
        self.assertIn('WINDOW_JSON=\', "verify_max_t": \'"$WMAX"', self.sh)

    def test_the_built_engine_must_name_the_shape(self):
        self.assertIn('named=$("$BUILD/strata" --geometry 2>/dev/null | head -1)', self.sh)
        self.assertIn('[ "$named" = "$SHAPE" ]', self.sh)

    def test_the_shape_package_stages_the_grids_and_not_the_old_header_name(self):
        shape_branch = self.sh.split('if [ -n "$SHAPE" ]; then\n    cp engine/metal/src/engine/msl/ggml_grids.h', 1)[1].split("\n  fi\n", 1)[0]
        then_part, else_part = shape_branch.split("\n  else\n", 1)
        self.assertNotIn("ggml-common.h", then_part.replace('HEADERS="strata-quant-common.h"', ""))
        self.assertIn('cp "$QUANT" "$STAGE/metal/ggml-common.h"', else_part)
        self.assertIn('HEADERS="strata-quant-common.h ggml-common.h"', else_part)
        self.assertIn("for n in $HEADERS; do", self.sh)

    def test_without_shape_the_package_is_the_strata_engine_one(self):
        self.assertIn('COMPONENT="strata-engine"', self.sh)
        self.assertIn('COMPONENT="strata-${SHAPE//_/-}"', self.sh)
        self.assertIn('symbols_keep macho "$ROOT" "$COMPONENT-$VERSION-macos-arm64-metal"', self.sh)
        self.assertIn('GEOM_CMAKE=""', self.sh)

    @unittest.skipUnless(shutil.which("bash") and os.name != "nt", "needs bash (POSIX)")
    def test_a_bad_or_unknown_shape_stops_before_any_build(self):
        env = dict(os.environ)
        for shape, said in (("Q4-Lite", "is not a geometry name"), ("no_such_shape", "no header engine/include/strata/core/geometries/no_such_shape.hpp")):
            env["SHAPE"] = shape
            with tempfile.TemporaryDirectory() as work:
                done = subprocess.run(["bash", str(SCRIPT), "--version", "0.0.1", "--work", work, "--build-id", "test", "--stages", "pkg"],
                                      capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn(said, done.stdout + done.stderr)
                self.assertEqual(os.listdir(work), [], "nothing is built or staged")


if __name__ == "__main__":
    unittest.main()
