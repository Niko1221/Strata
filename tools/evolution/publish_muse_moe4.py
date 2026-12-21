"""Validate the single Muse-Glimmer MoE-4 GGUF before optional HF publication."""
import argparse
import hashlib
import json
import re
from muse_practical import QSA_SHA, assess, prompt_parity
from pathlib import Path
from muse_weight_io import model_io
import struct

from dense_to_moe_gguf import GgufHeader
from muse_compare import DENSE_SHA, add_runner, digest, flags_for, measure
from verify_muse_q4 import verify

REPO = "zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF"
NAME = "Muse-Glimmer-1.5-30B-MoE4-FFN-F16.gguf"


COMPACT_NAME = "Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf"


@model_io()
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


@model_io()
def publish(api, path, filename, sha):
    info = api.model_info(REPO, files_metadata=True)
    if not any(f.rfilename == filename for f in info.siblings):
        api.upload_file(path_or_fileobj=str(path), path_in_repo=filename, repo_id=REPO,
                        parent_commit=info.sha, commit_message=f"Add verified {filename}")
    remote = next(f for f in api.model_info(REPO, files_metadata=True).siblings if f.rfilename == filename)
    if remote.size != path.stat().st_size or not remote.lfs or remote.lfs.sha256 != sha:
        raise ValueError("HF object differs from local model")
    print(json.dumps(dict(repo=REPO, file=filename, sha256=sha)))


SOURCE = "joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored"
REVISION = "6f336a8c48a080c430df90e3987da1d4f4e41495"
REVIEWED_HEAD = "8c718215f00f563f89c65cc48224d31e4e46db4c"
LICENSE_SHA = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def placement_evidence(folder, qsa):
    """Require matching physical cards and layer boundaries in all four runs."""
    previous = None
    for name in ("dense", "dense-forced", "candidate", "candidate-forced"):
        text = (folder / (name + ".log")).read_text(encoding="utf8", errors="replace")
        pci = re.findall(r"CUDA (\d+) PCI ([0-9a-fA-F:.]+)", text)
        layers = re.findall(r"CUDA (\d+) (NVIDIA [^,\n]+) layers \[(\d+),(\d+)\)", text)
        if (len(pci) != 2 or len(layers) != 2 or len({p[1].lower() for p in pci}) != 2
                or len({p[0] for p in pci}) != 2 or [p[0] for p in pci] != [x[0] for x in layers]
                or {x[1] for x in layers} != {"NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 5060 Ti"}
                or layers[0][2] != "0" or layers[0][3] != layers[1][2]
                or not 0 < int(layers[0][3]) < 52 or layers[1][3] != "52"):
            raise ValueError("missing or invalid dual GPU placement in " + name)
        pages = re.findall(r"CUDA (\d+) Muse QSA loaded (\d+) layers", text)
        if qsa:
            if (len(pages) != 2 or {x[0] for x in pages} != {x[0] for x in pci}
                    or any(int(n) <= 0 for _, n in pages) or sum(int(n) for _, n in pages) != 13):
                raise ValueError("incomplete QSA coverage in " + name)
        elif pages:
            raise ValueError("unexpected QSA in " + name)
        current = (pci, layers, sorted(pages))
        if previous is not None and current != previous:
            raise ValueError("placement changed between runs")
        previous = current
    return [dict(model=model, start=int(start), end_exclusive=int(end))
            for _, model, start, end in layers]


def practical_evidence(folder, receipt):
    if not folder:
        raise ValueError("supply --practical-evidence from muse_practical.py")
    hashes = json.loads((folder / "sha256.json").read_text(encoding="utf8"))
    expected = {"dense": receipt["dense"], "moe": receipt["candidate"],
                "engine": receipt["engine"], "qsa": receipt["qsa_sha256"]}
    if any(hashes.get(k, "") != v for k, v in expected.items()):
        raise ValueError("practical evidence belongs to another run configuration")
    cases = ("arithmetic_ja", "python", "pelican", "pagoda")
    comparison = prompt_parity(folder, "moe", cases, 202048)
    if not comparison["passed"] or comparison["max_kl"] != 0:
        raise ValueError("practical prompt logits differ")
    scores = {}
    for name in cases:
        dense = (folder / f"dense-{name}.txt").read_text(encoding="utf8")
        output = (folder / f"moe-{name}.txt").read_text(encoding="utf8")
        if not output.strip() or output != dense:
            raise ValueError("empty or different practical output for " + name)
        scores[name] = assess(name, output)
    code = scores["python"]
    if not scores["arithmetic_ja"]["correct"] or code.get("tests_passed") != 22 or code.get("tests") != 22:
        raise ValueError("Japanese arithmetic or Python task failed")
    if not (scores["pelican"].get("svg_root") and scores["pagoda"].get("closed_html")
            and scores["pagoda"].get("script")):
        raise ValueError("invalid SVG or HTML output")
    return scores


def peer_evidence(manifest, folder, practical, receipt, result):
    """Recompute the gate from measurements tied to the current invocation."""
    from muse_peer_bench import PEERS, RATIO, read_json, score
    if manifest is None:
        raise ValueError("supply --peer-manifest with complete matched engine runs")
    data = read_json(manifest)
    root, arm = manifest.parent, data["candidate"]
    comparison = (root / arm["comparison"]).resolve(strict=True)
    tasks = (root / arm["practical"]).resolve(strict=True)
    if (comparison != (folder / "result.json").resolve(strict=True)
            or tasks != (practical / "moe.json").resolve(strict=True)
            or digest(comparison) != receipt["result"] or read_json(comparison) != result):
        raise ValueError("peer evidence does not cover this run")
    if (arm["dense_sha256"] != receipt["dense"] or arm["moe_sha256"] != receipt["candidate"]
            or arm["engine_sha256"] != receipt["engine"]
            or arm["qsa"] != (receipt["qsa_sha256"] or "off")):
        raise ValueError("peer evidence does not match this build, weights or QSA")
    report = score(data, root)
    if not report["passed"] or report["minimum_ratio"] != RATIO:
        raise ValueError(f"whole-engine comparison did not meet {RATIO}x for every peer and phase")
    return dict(minimum_ratio=RATIO, manifest_sha256=digest(manifest),
                ratios={name: report["peers"][name]["ratios"] for name in PEERS})


def check_peers(receipt):
    import math
    from muse_peer_bench import PEERS, RATIO
    match = receipt.get("comparison") or {}
    ratios = match.get("ratios") or {}
    if (match.get("minimum_ratio") != RATIO
            or not re.fullmatch(r"[0-9a-f]{64}", match.get("manifest_sha256", ""))
            or set(ratios) != set(PEERS)
            or not all(type(v) in (int, float) and math.isfinite(v) and v >= RATIO
                       for name in PEERS for phase in ("prefill", "decode")
                       for v in [ratios[name].get(phase)])):
        raise ValueError("unqualified whole-engine speed comparison")


def release_files(receipt, result, license_bytes):
    if hashlib.sha256(license_bytes).hexdigest() != LICENSE_SHA:
        raise ValueError("source license mismatch")
    kl = result["kl"]
    if (not result["exact"] or not result["speed_target"] or kl["rows"] <= 0
            or kl["exact_rows"] != kl["rows"] or kl["max_kl"] != 0
            or result["julietta_sha256"] is not None):
        raise ValueError("unqualified compact model")
    check_peers(receipt)
    summary = dict(receipt, source=SOURCE, revision=REVISION, rates=result["rates"],
                   checked_rows=kl["rows"], max_kl=kl["max_kl"])
    card = f"""---
license: apache-2.0
base_model: {SOURCE}
tags: [moe, gguf, strata, expertified]
---

# Muse-Glimmer 1.5 30B MoE-4 Q4_K

This is a mechanical conversion of the [uncensored Q4_K source](https://huggingface.co/{SOURCE}/tree/{REVISION}).
The 52 feed-forward layers use four contiguous groups of 20, 20, 19 and 19 quantization
blocks. The two shorter groups have zero padding. All four experts run on each token.
This file excludes the experimental Julietta top-3 weights and the separate QSA index.

Use a Strata build with Muse MoE-4 support. Verify the GGUF SHA-256 before loading.

`{receipt["candidate"]}`

The matched run reproduced Dense logits at {kl["rows"]} checked positions.
This comparison covers only the tested inputs and build. See [verification.json](verification.json)
for the engine and model hashes, GPU layer ranges, QSA status and rates in tokens per second.
The timing prompt repeats token IDs 15 and 198 to 512 tokens with 32 output tokens.
Rates are medians of three runs following one warmup.
The SVG and HTML checks examine structure. Visual quality requires a separate review.

[Historical build and measurements](https://huggingface.co/{REPO}/blob/{REVIEWED_HEAD}/README.md)
"""
    return {"README.md": card.encode(), "LICENSE": license_bytes,
            "verification.json": json.dumps(summary, indent=2, allow_nan=False).encode()}


@model_io()
def publish_compact(api, path, receipt, result):
    from huggingface_hub import CommitOperationAdd, hf_hub_download
    if api.whoami()["name"] != REPO.split("/")[0]:
        raise ValueError("unexpected HF account")
    info = api.model_info(REPO, files_metadata=True)
    if info.sha != REVIEWED_HEAD:
        raise ValueError("remote changed since review")
    if any(f.rfilename in {COMPACT_NAME, "LICENSE", "verification.json"} for f in info.siblings):
        raise ValueError("release object already exists")
    license_path = hf_hub_download(SOURCE, "LICENSE", revision=REVISION)
    files = release_files(receipt, result, Path(license_path).read_bytes())
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()]
    ops.append(CommitOperationAdd(path_in_repo=COMPACT_NAME, path_or_fileobj=str(path)))
    if ops[-1].upload_info.sha256.hex() != receipt["candidate"]:
        raise ValueError("model changed during staging")
    commit = api.create_commit(repo_id=REPO, parent_commit=info.sha, operations=ops,
                               commit_message="Publish verified compact Q4_K MoE-4 and provenance")
    current = api.model_info(REPO, revision=commit.oid, files_metadata=True)
    remote = next(f for f in current.siblings if f.rfilename == COMPACT_NAME)
    if not remote.lfs or remote.lfs.sha256 != receipt["candidate"] or remote.size != path.stat().st_size:
        raise ValueError("published GGUF metadata mismatch")
    for name, data in files.items():
        if Path(hf_hub_download(REPO, name, revision=commit.oid)).read_bytes() != data:
            raise ValueError("published metadata mismatch: " + name)
    print(json.dumps(dict(repo=REPO, revision=commit.oid, file=COMPACT_NAME)))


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
    publishing = bool(args.publish_sha256)
    if publishing and args.qsa_index == "auto":
        # Pin a shared index for every arm, including when only one
        # directory has a sidecar.
        from muse_practical import shared_index
        selected = shared_index(args.dense, path, None)
        if selected == "off":
            raise ValueError("missing Muse QSA index for publication")
        flags.extend(["--qsa-index", selected])
        index = Path(selected)
    else:
        index = Path(args.qsa_index) if publishing and args.qsa_index != "off" else None
    if index and digest(index) != QSA_SHA:
        raise ValueError("unexpected QSA index")
    result = measure(args.engine, args.dense, path, flags, args.evidence)
    if not result["exact"] or not result["speed_target"]:
        raise ValueError("quality or throughput target missed")
    if digest(args.engine) != engine_sha or digest(path) != sha or digest(args.dense) != DENSE_SHA:
        raise ValueError("model or engine changed during measurement")
    receipt = dict(engine=engine_sha, dense=DENSE_SHA, candidate=sha, filename=filename,
                   result=digest(args.evidence / "result.json"))
    if publishing:
        receipt["placement"] = placement_evidence(args.evidence, index is not None)
        if index and digest(index) != QSA_SHA:
            raise ValueError("QSA index changed during benchmark")
        receipt["qsa_sha256"] = QSA_SHA if index else None
        receipt["practical"] = practical_evidence(args.practical_evidence, receipt)
        receipt["comparison"] = peer_evidence(args.peer_manifest, args.evidence,
                                              args.practical_evidence, receipt, result)
    (args.evidence / "verified.json").write_text(json.dumps(receipt, indent=2))
    if args.publish_sha256:
        from huggingface_hub import HfApi
        api = HfApi()
        if dtype == "Q4_K":
            publish_compact(api, path, receipt, result)
        else:
            api.whoami()
            publish(api, path, filename, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dense", type=Path, help="pinned Dense GGUF for verification")
    parser.add_argument("--publish-sha256", help="upload only the reviewed digest to " + REPO)
    parser.add_argument("--peer-manifest", type=Path, help="matched comparison manifest for this exact run")
    parser.add_argument("--practical-evidence", type=Path, help="Dense/MoE results from muse_practical.py")
    add_runner(parser)
    args = parser.parse_args()
    qualify(args.model, args)


if __name__ == "__main__":
    main()
