"""Manual DFlash2 flags must survive server argument preparation."""
from unittest import mock

from strata_control import drafting
from serve.server import engine_args, mtp_retry_args, nodraft_retry_args


def test_qwen4_manual_pack_survives_solo_and_batch():
    flags = ["--draft", "dflash2", "--draft-model", "/model/qwen4.pack", "--spec", "8", "--draft-cap", "8"]
    for parallel in (1, 4):
        cfg = {"model_name": "qwen4-35b-a3b", "arch": "qwen4exp", "drafting": "manual", "mtp": False, "args": flags, "parallel": parallel}
        with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_120"])), \
             mock.patch("serve.server.drafting_vram_mib", return_value=None):
            args = engine_args(cfg, announce=False)
        for i in range(0, len(flags), 2):
            assert args[args.index(flags[i]) + 1] == flags[i + 1]
        if parallel > 1:
            assert args[args.index("--batch") + 1] == str(parallel)
        assert mtp_retry_args(cfg, None) is None
        assert nodraft_retry_args(cfg, None) is None
