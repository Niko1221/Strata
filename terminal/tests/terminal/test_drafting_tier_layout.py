"""DFlash2 named on a .strata tier whose converted files sit in the tier's own folder: <data>/models/<family>/<metal|main>/<tier>/pack (qwen4_family.metal_paths / main_paths).

drafting.data_dir_of took the grandparent of `--pack` as the data folder, which for that layout is <data>/models/<family>/<metal|main>: the drafter's folder (<data>/dflash2) was looked
for there, so a start with DFlash2 chosen by name said "the DFlash2 drafter isn't downloaded yet" and ran the MTP, on the Mac (metal) and on the CUDA / HIP / SYCL one-engine route (main)
alike, with the drafter on the disk."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from strata_control import drafting, qwen4_family


def _gguf_exe(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "strata"
    exe.write_bytes(b"strata stub\n--mtp-draft-vocab FILE (or --mtp DIR\n--draft-fallback\nselector codebooks: Q4_0 rows\n--draft-tap\n512-wide GEMM tiles\n")
    return exe


def _seed_pack(data_dir: Path) -> Path:
    pack = drafting.qwen4_converted_path(data_dir)
    pack.parent.mkdir(parents=True, exist_ok=True)
    with pack.open("wb") as fh:
        fh.truncate(drafting.QWEN4_CONVERTED_BYTES)
    stat = pack.stat()
    pack.with_name(pack.name + ".ok").write_text(
        json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": drafting.QWEN4_CONVERTED_SHA256}), encoding="utf-8")
    drafting.provide_vocab(data_dir)
    return pack


class TierLayoutTests(unittest.TestCase):
    def test_data_dir_of_for_every_pack_layout(self) -> None:
        data = Path("/d")
        self.assertEqual(drafting.data_dir_of(["--pack", str(data / "packs" / "qwen4-35b-a3b-ud-q4_k_xl")]), data)
        for sub in ("metal", "main"):
            self.assertEqual(drafting.data_dir_of(["--pack", str(data / "models" / "qwen4-35b-a3b" / sub / "compact" / "pack")]), data, sub)

    def test_named_dflash2_on_a_tier_finds_the_drafter_on_both_layouts(self) -> None:
        for backend, archs, sub in (("metal", [], "metal"), ("cuda", ["sm_120"], "main")):
            with self.subTest(backend), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data_dir = root / "data"
                pack_df2 = _seed_pack(data_dir)
                exe = _gguf_exe(root / "engine")
                tier = data_dir / "models" / "qwen4-35b-a3b" / sub / "compact"
                (tier / "pack").mkdir(parents=True)
                (tier / "mtp" / "rt").mkdir(parents=True)
                (tier / "mtp" / "rt" / "dense.bin").write_bytes(b"stub")
                (tier / "mtp" / qwen4_family.METAL_MTP_GGUF).write_bytes(b"stub")
                for name in ("Compact.gguf", "profile.bin"):
                    (tier / name).write_bytes(b"stub")
                ple = data_dir / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-PLE-Q4.gguf"
                ple.write_bytes(b"stub")
                cfg = {
                    "exe": str(exe),
                    "arch": qwen4_family.ARCH,
                    "model_name": "qwen4-35b-a3b-compact",
                    "backend": backend,
                    "args": ["--pack", str(tier / "pack"), "--native", str(tier / "Compact.gguf"), "--native-dense-gguf", str(tier / "Compact.gguf"), "--ple-gguf", str(ple),
                             "--expert-profile", str(tier / "profile.bin"), "--spec", "2", "--max-context", "32768"],
                    "qwen4_mtp": str(tier / "mtp" / "rt"),
                    "qwen4_mtp_mode": "auto",
                    "drafting": "dflash2",
                }
                with (
                    mock.patch.object(drafting, "hardware_for", return_value=(backend, archs)),
                    mock.patch.object(server, "drafting_vram_mib", return_value=24576.0 if backend == "cuda" else None),
                ):
                    argv = server.engine_args(cfg, str(exe), announce=False)
                self.assertIn("--draft", argv, f"{backend}: the drafter was not started (the MTP ran instead)")
                self.assertEqual(argv[argv.index("--draft") + 1], "dflash2", backend)
                self.assertEqual(argv[argv.index("--draft-model") + 1], str(pack_df2), backend)


if __name__ == "__main__":
    unittest.main()
