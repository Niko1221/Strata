"""Experimental Q4_K publication with explicit inspection and a single bounded reader.

The normal performance-qualified release gate in publish_muse_moe4.py remains
independent. This channel requires verified visual tasks, exact logits/IDs,
reversible weights, a pinned license and an explicit experimental notice.
"""

import argparse
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import struct
import time

from muse_digest import MIB, direct_blocks
from muse_practical import COMPACT_SHA, QSA_SHA
from muse_release_check import check_disk_reserve
from muse_release_gate import check, read, sha, unfence, validate_checkpoints
from muse_weight_io import model_io
from publish_muse_moe4 import COMPACT_NAME, LICENSE_SHA, REPO, REVIEWED_HEAD, REVISION, SOURCE

ASSETS = ("pagoda.html", "pelican.svg", "pagoda.png", "pelican.png", "pagoda-raw.txt", "pelican-raw.txt", "pi-proof.txt", "verification.json", "render.json", "python-response.txt", "generated-ids.json", "pagoda-day.png")


class SerialUpload(io.BufferedIOBase):
    """Seekable buffered view over the same exclusive handle used for verification."""

    def __init__(self, blocks, rate=24):
        super().__init__()
        self.blocks = blocks
        self.at = 0
        self.cached_start = -1
        self.cache = b""
        self.length = blocks.length
        self.rate = rate
        self.traffic = 0
        self.phase = "sdk_sha256"
        self.started = time.monotonic()
        self.phase_base = 0
        self.next_read = self.started
        self.block_hashes = {}
        self.reserve_at = 32 * MIB
        self.mark = 256 * MIB
        check(0 < rate <= 256 and self.length > 0, "invalid transfer budget")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def progress(self):
        elapsed = time.monotonic() - self.started
        size = self.traffic - self.phase_base
        return dict(phase=self.phase, read_bytes=size, seconds=round(elapsed, 3),
                    read_mib_s=round(size / MIB / elapsed, 3) if elapsed > 0 else None)

    def begin_transfer(self):
        check(self.phase == "sdk_sha256" and self.at == 0 and
              len(self.block_hashes) == (self.length + MIB - 1) // MIB, "incomplete SDK digest pass")
        self.phase = "lfs_and_commit"
        self.started = time.monotonic()
        self.phase_base = self.traffic
        self.mark = self.traffic + 256 * MIB
        self.cached_start = -1
        self.cache = b""

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.at, io.SEEK_END: self.length}.get(whence)
        if base is None or not 0 <= base + offset <= self.length:
            raise OSError("invalid file seek")
        self.at = base + offset
        return self.at

    def _fill(self):
        aligned = self.at // MIB * MIB
        if self.cached_start == aligned:
            return
        self.cached_start = -1
        # Upload backpressure already spaces out reads. Count it towards the
        # interval, but never accumulate credit for a burst after a stall.
        pause = self.next_read - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self.next_read = time.monotonic() + min(self.length - aligned, MIB) / (MIB * self.rate)
        if self.blocks.pos > aligned:
            self.blocks.rewind()
        if self.blocks.pos < aligned:
            self.blocks.skip_to(aligned)
        self.cache = bytes(self.blocks.read_block())
        check(len(self.cache) == min(self.length - aligned, MIB), "incomplete upload block")
        # The SDK computes the independent whole-file SHA on the first pass.
        # Keep one digest per MiB and check each outgoing block before the
        # HTTP client sees it, including seeks during multipart retries.
        digest = hashlib.sha256(self.cache).digest()
        if self.phase == "sdk_sha256":
            self.block_hashes.setdefault(aligned, digest)
        check(self.block_hashes.get(aligned) == digest, "model block changed")
        self.traffic += len(self.cache)
        if self.traffic >= self.reserve_at:
            check_disk_reserve()
            self.reserve_at = self.traffic + 32 * MIB
        self.cached_start = aligned
        if self.traffic >= self.mark:
            print(json.dumps(dict(**self.progress(), position=self.at, size=self.length)), flush=True)
            self.mark += 256 * MIB

    def read(self, size=-1):
        if self.closed:
            raise ValueError("closed")
        count = self.length - self.at
        if size is not None and size >= 0:
            count = min(count, size)
        if count > 16 * MIB:
            raise OSError("refusing unbounded upload read")
        output = bytearray()
        while len(output) < count:
            self._fill()
            start = self.at - self.cached_start
            n = min(count - len(output), len(self.cache) - start)
            if n <= 0:
                raise OSError("unexpected end of upload")
            output.extend(self.cache[start : start + n])
            self.at += n
        return bytes(output)

    def readinto(self, b):
        block = self.read(len(b))
        b[: len(block)] = block
        return len(block)


def parts(args):
    folder = args.folder
    proof = read(folder / "verification.json")
    rendered = read(folder / "render.json")
    files = {"README.md": (folder / "README.md").read_bytes(), "LICENSE": (folder / "LICENSE").read_bytes()}
    for item in ASSETS:
        path = folder / item
        check(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 8 * MIB, item)
        files["benchmarks/" + item] = path.read_bytes()
    check(sha(files["LICENSE"]) == LICENSE_SHA, "original license missing")
    card = files["README.md"].decode("utf8")
    for value in (SOURCE, REVISION, COMPACT_SHA, "2,000", "150", "2.2", "experimental", "QSA Indexer", "QSAインデクサー", QSA_SHA, "benchmarks/pagoda.png", "benchmarks/pelican.png", "benchmarks/verification.json"):
        check(value in card, "model card lacks " + value)
    check(proof["experimental"] is True and proof["performance_qualified"] is False, "not an experimental receipt")
    check(proof["verification"] == validate_checkpoints(args.dense, args.model, args.results), "stale integrity")
    check(
        proof["runner"]["qsa_sha256"] == QSA_SHA
        and proof["equal_generated_ids"] is True
        and proof["equal_decoded_text"] is True
        and proof["prompt_logits"]["exact_rows"] == proof["prompt_logits"]["rows"] == 4
        and proof["prompt_logits"]["vocab"] == 202048
        and proof["prompt_logits"]["passed"] is True
        and proof["prompt_logits"]["max_kl"] == 0,
        "no exact comparison",
    )
    check(
        proof["pi_prompt_logits"]["passed"]
        and proof["pi_prompt_logits"]["exact_rows"] == proof["pi_prompt_logits"]["rows"] == 1
        and proof["pi_prompt_logits"]["vocab"] == 202048
        and proof["pi_prompt_logits"]["max_kl"] == 0
        and proof["moe"]["pi"]["stopped"]
        and proof["moe"]["pi"]["checks"]["mathematical_review"] == proof.get("proof_assessment")
        and proof.get("proof_assessment") not in (None, "", "pending")
        and proof["dense"]["pi"]["token_ids_sha256"] == proof["moe"]["pi"]["token_ids_sha256"]
        and sha(files["benchmarks/pi-proof.txt"]) == proof["moe"]["pi"]["raw_utf8_sha256"],
        "unmatched math proof",
    )
    ids = json.loads(files["benchmarks/generated-ids.json"])
    check(set(ids) == set(proof["moe"]) == set(proof["dense"]) == {"pagoda", "pelican", "arithmetic_ja", "python", "pi"} and sum(map(len, ids.values())) == proof["total_output_tokens"], "missing generated IDs")
    for task, row in ids.items():
        for arm in ("dense", "moe"):
            score = proof[arm][task]
            check(score["stopped"] is True and len(row) == score["output_tokens"] and row[-1] == score["stop_id"] and sha(struct.pack("<%di" % len(row), *row)) == score["token_ids_sha256"], "changed IDs " + task)
    check(sha(files["benchmarks/python-response.txt"]) == proof["moe"]["python"]["raw_utf8_sha256"] and proof["moe"]["python"]["checks"]["tests_passed"] == 22, "Python response mismatch")
    for task, ext in (("pelican", "svg"), ("pagoda", "html")):
        result = proof["moe"][task]
        check(result["stopped"] is True and result["output_tokens"] > 1 and proof["dense"][task]["token_ids_sha256"] == result["token_ids_sha256"], "incomplete " + task)
        raw = files[f"benchmarks/{task}-raw.txt"]
        payload = files[f"benchmarks/{task}.{ext}"]
        png = files[f"benchmarks/{task}.png"]
        check(sha(raw) == result["raw_utf8_sha256"] == proof["dense"][task]["raw_utf8_sha256"] and payload == unfence(raw.decode("utf8")), "output modified")
        check(png.startswith(b"\x89PNG\r\n\x1a\n") and rendered[task]["png_sha256"] == sha(png) and rendered[task]["source_sha256"] == sha(payload) and rendered[task]["reviewed"] is True, "render not checked")
    day = rendered["pagoda_day"]
    check(day["source_sha256"] == rendered["pagoda"]["source_sha256"] and day["png_sha256"] == sha(files["benchmarks/pagoda-day.png"]) and day["reviewed"] is True, "unverified daytime render")
    for name, content in files.items():
        if not name.endswith(".png"):
            check(not re.search(rb"(?:hf_[a-zA-Z0-9]{30,}|gh[pousr]_[a-zA-Z0-9]{30,}|[a-zA-Z]:[\\/]+Users[\\/])", content), "private data")
    return files


def publish(args):
    from huggingface_hub import CommitOperationAdd, HfApi, constants

    files = parts(args)
    api = HfApi()
    check(api.endpoint == "https://huggingface.co", "unexpected Hub endpoint")
    if args.verify_commit:
        check(re.fullmatch(r"[0-9a-f]{40}", args.verify_commit), "expected a pinned Hub commit")
        return readback(api, args.verify_commit, files)
    check(api.whoami()["name"] == REPO.split("/")[0], "unexpected Hub account")
    head = api.model_info(REPO, files_metadata=True)
    check(head.sha == REVIEWED_HEAD and head.private is False, "repository changed")
    check(not {f.rfilename for f in head.siblings}.intersection({COMPACT_NAME, *files.keys()} - {"README.md"}), "unexpected existing release content")
    print(json.dumps({"repo": REPO, "parent": head.sha, "files": list(files), "target": COMPACT_NAME, "commit": bool(args.publish_sha256)}), flush=True)
    if not args.publish_sha256:
        return
    check(args.publish_sha256 == COMPACT_SHA, "confirm the exact reviewed digest")
    check(os.name == "nt", "expected Windows guarded uploader")
    check(constants.HF_HUB_DISABLE_XET and not constants.HF_HUB_ENABLE_HF_TRANSFER, "require sequential LFS transfer")
    check_disk_reserve()
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=v) for n, v in files.items()]
    with model_io(), direct_blocks(args.model.resolve(strict=True)) as reader, SerialUpload(reader, args.rate) as f:
        check(reader.length == 15990857600, "model changed length")
        print(json.dumps(dict(phase=f.phase, limit_mib_s=f.rate, size=f.length)), flush=True)
        op = CommitOperationAdd(path_in_repo=COMPACT_NAME, path_or_fileobj=f)
        check(op.upload_info.size == reader.length and op.upload_info.sha256.hex() == COMPACT_SHA, "model changed")
        print(json.dumps(dict(**f.progress(), sha256=COMPACT_SHA, checked_blocks=len(f.block_hashes))), flush=True)
        f.begin_transfer()
        print(json.dumps(dict(phase=f.phase, limit_mib_s=f.rate, size=f.length)), flush=True)
        commit = api.create_commit(repo_id=REPO, parent_commit=head.sha, operations=[*ops, op], num_threads=1, commit_message="Publish experimental all-active Q4_K and matched Muse benchmarks")
        print(json.dumps(dict(**f.progress(), commit=commit.oid)), flush=True)
    return readback(api, commit.oid, files)


def readback(api, oid, files):
    from huggingface_hub import hf_hub_download

    remote = api.model_info(REPO, revision=oid, files_metadata=True, token=False)
    check(remote.sha == oid and remote.private is False, "not the requested public revision")
    weight = next(v for v in remote.siblings if v.rfilename == COMPACT_NAME)
    check(weight.lfs and weight.lfs.sha256 == COMPACT_SHA and weight.size == 15990857600, "remote weight mismatch")
    for name, data in files.items():
        target = hf_hub_download(REPO, name, revision=oid, token=False, force_download=True)
        check(Path(target).read_bytes() == data, "remote asset differs " + name)
    print(json.dumps({"published": True, "commit": remote.sha, "size": weight.size, "sha256": weight.lfs.sha256}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "results", "dense", "model"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--rate", type=int, default=24)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--publish-sha256")
    action.add_argument("--verify-commit", help="Verify an existing public revision without writing to the Hub.")
    # Retry messages can include signed LFS URLs. Only log bounded, local status.
    logging.disable(logging.CRITICAL)
    try:
        publish(ap.parse_args())
    except Exception as error:
        # Do not put request URLs, tokens or credentials into saved logs.
        status = getattr(getattr(error, "response", None), "status_code", None)
        print(json.dumps({"error": type(error).__name__, "status": status}), file=sys.stderr, flush=True)
        raise SystemExit(1)
