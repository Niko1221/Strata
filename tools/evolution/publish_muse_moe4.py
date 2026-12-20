"""Validate the single Muse-Glimmer MoE-4 GGUF before optional HF publication."""
import argparse
import json
from pathlib import Path
import struct

from dense_to_moe_gguf import GgufHeader
from muse_compare import DENSE_SHA, add_runner, digest, flags_for, measure
from verify_muse_q4 import verify

REPO = "zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF"
NAME = "Muse-Glimmer-1.5-30B-MoE4-FFN-F16.gguf"


COMPACT_NAME = "Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf"


def validate(path):
    h = GgufHeader(path)
    width = h.values.get("muse-glimmer.expert_feed_forward_length")
    if width not in (4992, 5120):
        raise ValueError("unexpected expert width")
    dtype, filename = ("Q4_K", COMPACT_NAME) if width == 5120 else ("F16", NAME)
    values = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": 52,
              "muse-glimmer.expert_count": 4, "muse-glimmer.expert_used_count": 4,
              "muse-glimmer.expert_feed_forward_length": width}
    tensors = {t.name: t for t in h.tensors}
    if len(tensors) != 783 or len(h.tensors) != 783 or any(h.values.get(k) != v for k, v in values.items()):
        raise ValueError("unexpected Muse-Glimmer MoE-4 header")
    uniform = struct.pack("<f", 0.25) * (6656 * 4)
    with path.open("rb") as f:
        for layer in range(52):
            prefix = f"blk.{layer}.ffn_"
            for kind in ("gate", "up", "down"):
                t = tensors[prefix + kind + "_exps.weight"]
                dims = [width, 6656, 4] if kind == "down" else [6656, width, 4]
                if t.type_name() != dtype or t.dims != dims:
                    raise ValueError(t.name)
            router = tensors[prefix + "gate_inp.weight"]
            f.seek(h.data_start + router.offset)
            if router.type_name() != "F32" or router.dims != [6656, 4] or f.read(len(uniform)) != uniform:
                raise ValueError(router.name)
    return dtype, filename


def publish(api, path, filename, sha):
    info = api.model_info(REPO, files_metadata=True)
    if not any(f.rfilename == filename for f in info.siblings):
        api.upload_file(path_or_fileobj=str(path), path_in_repo=filename, repo_id=REPO,
                        parent_commit=info.sha, commit_message=f"Add verified {filename}")
    remote = next(f for f in api.model_info(REPO, files_metadata=True).siblings if f.rfilename == filename)
    if remote.size != path.stat().st_size or not remote.lfs or remote.lfs.sha256 != sha:
        raise ValueError("HF object differs from local model")
    print(json.dumps(dict(repo=REPO, file=filename, sha256=sha)))


def qualify(path, args):
    dtype, filename = validate(path)
    print(json.dumps(dict(layers=52, experts=4, active=4, dtype=dtype, bytes=path.stat().st_size)), flush=True)
    if not args.publish_sha256 and not args.dense and not args.engine:
        return
    if not args.dense:
        raise ValueError("--dense is required for comparison or publication")
    flags = flags_for(args) if args.engine or args.publish_sha256 else None
    if dtype == "Q4_K":
        verify(args.dense, path, DENSE_SHA)
    elif digest(args.dense) != DENSE_SHA:
        raise ValueError("unexpected Dense input")
    sha = digest(path)
    print(json.dumps(dict(file=filename, sha256=sha)), flush=True)
    if args.publish_sha256 and args.publish_sha256.lower() != sha:
        raise ValueError("local digest differs from reviewed model")
    if flags is None:
        return
    engine_sha = digest(args.engine)
    result = measure(args.engine, args.dense, path, flags, args.evidence)
    if not result["exact"] or not result["speed_target"]:
        raise ValueError("quality or throughput target missed")
    if digest(args.engine) != engine_sha or digest(path) != sha or digest(args.dense) != DENSE_SHA:
        raise ValueError("model or engine changed during measurement")
    receipt = dict(engine=engine_sha, dense=DENSE_SHA, candidate=sha, filename=filename,
                   result=digest(args.evidence / "result.json"))
    (args.evidence / "verified.json").write_text(json.dumps(receipt, indent=2))
    if args.publish_sha256:
        from huggingface_hub import HfApi
        api = HfApi()
        api.whoami()
        publish(api, path, filename, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dense", type=Path, help="pinned Dense GGUF for verification")
    parser.add_argument("--publish-sha256", help="upload only the reviewed digest to " + REPO)
    add_runner(parser)
    args = parser.parse_args()
    qualify(args.model, args)


if __name__ == "__main__":
    main()
