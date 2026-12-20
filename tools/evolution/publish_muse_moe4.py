"""Validate the single Muse-Glimmer MoE-4 GGUF before optional HF publication."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from dense_to_moe_gguf import GgufHeader

REPO = "zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF"
NAME = "Muse-Glimmer-1.5-30B-MoE4-FFN-F16.gguf"


def validate(path):
    h = GgufHeader(path)
    values = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": 52,
              "muse-glimmer.expert_count": 4, "muse-glimmer.expert_used_count": 4,
              "muse-glimmer.expert_feed_forward_length": 4992}
    tensors = {t.name: t for t in h.tensors}
    if len(tensors) != 783 or len(h.tensors) != 783 or any(h.values.get(k) != v for k, v in values.items()):
        raise ValueError("unexpected Muse-Glimmer MoE-4 header")
    uniform = struct.pack("<f", 0.25) * (6656 * 4)
    with path.open("rb") as f:
        for layer in range(52):
            prefix = f"blk.{layer}.ffn_"
            for kind in ("gate", "up", "down"):
                t = tensors[prefix + kind + "_exps.weight"]
                dims = [4992, 6656, 4] if kind == "down" else [6656, 4992, 4]
                if t.type_name() != "F16" or t.dims != dims:
                    raise ValueError(t.name)
            router = tensors[prefix + "gate_inp.weight"]
            f.seek(h.data_start + router.offset)
            if router.type_name() != "F32" or router.dims != [6656, 4] or f.read(len(uniform)) != uniform:
                raise ValueError(router.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--publish-sha256", help="upload only the reviewed digest to " + REPO)
    args = parser.parse_args()
    path = args.model
    validate(path)
    print(json.dumps(dict(layers=52, experts=4, active=4, bytes=path.stat().st_size)), flush=True)
    if not args.publish_sha256:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.whoami()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != args.publish_sha256.lower():
        raise ValueError("local digest differs from reviewed model")
    info = api.model_info(REPO, files_metadata=True)
    if not any(f.rfilename == NAME for f in info.siblings):
        api.upload_file(path_or_fileobj=str(path), path_in_repo=NAME, repo_id=REPO,
                        parent_commit=info.sha, commit_message="Add Muse-Glimmer MoE-4 with F16 expert matrices")
    remote = next(f for f in api.model_info(REPO, files_metadata=True).siblings if f.rfilename == NAME)
    if remote.size != path.stat().st_size or not remote.lfs or remote.lfs.sha256 != digest:
        raise ValueError("HF object differs from local model")
    print(json.dumps(dict(repo=REPO, file=NAME, sha256=digest)))


if __name__ == "__main__":
    main()
