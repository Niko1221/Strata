#!/usr/bin/env python3
"""Cleanroom converter: tencent/Hy4.1-flash SigLIP2 Vision -> mmproj-Hy4.1-flash-bf16.gguf.

Fetches ONLY the 441 `vit.*` tensors from `tencent/Hy4.1-flash` using HTTP Range requests
guided by `model.safetensors.index.json` (downloading ~933 MB total instead of the full 300+ GB
checkpoint!), or reads directly from a local Hugging Face checkout via `--local-dir`.

Matches Strata's exact `hy4flash_gguf` CUDA (`vision_gguf.cu`) and Metal (`vision.cpp`,
`vis_tower.cpp`) contract:
  - general.architecture = "clip", general.type = "mmproj", clip.projector_type = "hy_v4_flash"
  - 441 tensors (`v.patch_embd.*`, `v.position_embd.weight` with unused CLS row 0 dropped to
    exact 128x128 = 16,384 rows, `v.blk.0..26.*`, `mm.pre_norm.weight`, `mm.0.*`, `mm.2.*`,
    `v.image_newline`)
  - All norms, biases, `v.position_embd.weight`, and `v.image_newline` stored as F32;
    all 2D/4D weight matrices stored as lossless BF16 (or F32 conv/proj if `--f32-conv`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from gguf_reader import GGUFFile  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_dfly21 import (  # noqa: E402
    CleanGGUFWriter,
    GGUF_ALIGNMENT,
    META_F32,
    TYPE_BF16,
    TYPE_F32,
    bf16_bytes_to_f32,
)

DEFAULT_REPO = "tencent/Hy4.1-flash"
DEFAULT_REV = "e08355106a4203e212bc512c809912a28d2509ff"

FTYPE_BF16 = 32


def http_get_range(url: str, start: int, end_inclusive: int, retries: int = 6) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end_inclusive}", "User-Agent": "strata-mmproj-converter/1.0"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            expected = end_inclusive - start + 1
            if len(data) != expected:
                raise IOError(f"short range read: got {len(data)}, expected {expected}")
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(15.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"HTTP range fetch failed for {url} [{start}-{end_inclusive}]: {last_err}")


def http_get_full(url: str, retries: int = 5) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "strata-mmproj-converter/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"HTTP fetch failed for {url}: {last_err}")


def read_shard_header_remote(url: str) -> tuple[int, dict[str, Any]]:
    probe = http_get_range(url, 0, 131071)
    hlen = struct.unpack("<Q", probe[:8])[0]
    if 8 + hlen > len(probe):
        rest = http_get_range(url, len(probe), 8 + hlen - 1)
        probe = probe + rest
    hdr = json.loads(probe[8 : 8 + hlen].decode("utf-8"))
    return 8 + hlen, hdr


def read_shard_header_local(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def map_vit_key(src_key: str) -> tuple[str, bool]:
    """Map HF `vit.*` tensor name -> (GGUF mmproj name, is_matrix)."""
    fixed = {
        "vit.embeddings.patch_embedding.weight": ("v.patch_embd.weight", True),
        "vit.embeddings.patch_embedding.bias": ("v.patch_embd.bias", False),
        "vit.embeddings.position_embedding.weight": ("v.position_embd.weight", False),
        "vit.perceive.norm.weight": ("mm.pre_norm.weight", False),
        "vit.perceive.proj.0.weight": ("mm.0.weight", True),
        "vit.perceive.proj.0.bias": ("mm.0.bias", False),
        "vit.perceive.proj.2.weight": ("mm.2.weight", True),
        "vit.perceive.proj.2.bias": ("mm.2.bias", False),
        "vit.perceive.image_newline": ("v.image_newline", False),
    }
    if src_key in fixed:
        return fixed[src_key]
    if not src_key.startswith("vit.layers."):
        raise ValueError(f"unexpected vit key: {src_key}")
    parts = src_key.split(".")
    layer_idx = int(parts[2])
    rest = ".".join(parts[3:])
    layer_map = {
        "input_layernorm.weight": ("ln1.weight", False),
        "input_layernorm.bias": ("ln1.bias", False),
        "post_attention_layernorm.weight": ("ln2.weight", False),
        "post_attention_layernorm.bias": ("ln2.bias", False),
        "self_attn.q_proj.weight": ("attn_q.weight", True),
        "self_attn.q_proj.bias": ("attn_q.bias", False),
        "self_attn.k_proj.weight": ("attn_k.weight", True),
        "self_attn.k_proj.bias": ("attn_k.bias", False),
        "self_attn.v_proj.weight": ("attn_v.weight", True),
        "self_attn.v_proj.bias": ("attn_v.bias", False),
        "self_attn.o_proj.weight": ("attn_out.weight", True),
        "self_attn.o_proj.bias": ("attn_out.bias", False),
        "mlp.dense_h_to_4h.weight": ("ffn_up.weight", True),
        "mlp.dense_h_to_4h.bias": ("ffn_up.bias", False),
        "mlp.dense_4h_to_h.weight": ("ffn_down.weight", True),
        "mlp.dense_4h_to_h.bias": ("ffn_down.bias", False),
    }
    if rest not in layer_map:
        raise ValueError(f"unexpected vit layer key: {src_key}")
    suffix, is_mat = layer_map[rest]
    return f"v.blk.{layer_idx}.{suffix}", is_mat


def fetch_shard_vit_tensors(
    shard_name: str,
    keys: list[str],
    base_url: str | None,
    local_dir: Path | None,
) -> dict[str, tuple[str, list[int], bytes]]:
    """Fetch only the requested `vit.*` tensors from one shard, coalescing adjacent byte ranges."""
    if local_dir is not None:
        p = local_dir / shard_name
        data_base, hdr = read_shard_header_local(p)
        out: dict[str, tuple[str, list[int], bytes]] = {}
        with p.open("rb") as fh:
            for k in keys:
                m = hdr[k]
                s, e = m["data_offsets"]
                fh.seek(data_base + s)
                out[k] = (m["dtype"], [int(d) for d in m["shape"]], fh.read(e - s))
        return out

    assert base_url is not None
    url = f"{base_url}/{shard_name}"
    data_base, hdr = read_shard_header_remote(url)

    # Sort tensors by offset and coalesce ranges with small gaps (<= 256 KiB) to minimize round trips
    spans = sorted((hdr[k]["data_offsets"][0], hdr[k]["data_offsets"][1], k) for k in keys)
    groups: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    for s, e, k in spans:
        if groups and (s - groups[-1][1]) <= 262144 and (e - groups[-1][0]) <= (64 << 20):
            gs, ge, items = groups[-1]
            items.append((s, e, k))
            groups[-1] = (gs, max(ge, e), items)
        else:
            groups.append((s, e, [(s, e, k)]))

    out = {}
    for gs, ge, items in groups:
        buf = http_get_range(url, data_base + gs, data_base + ge - 1)
        for s, e, k in items:
            m = hdr[k]
            out[k] = (m["dtype"], [int(d) for d in m["shape"]], buf[s - gs : e - gs])
    return out


def convert_mmproj_hy41(
    out_path: Path,
    repo: str = DEFAULT_REPO,
    revision: str = DEFAULT_REV,
    local_dir: Path | None = None,
    config_path: Path | None = None,
    index_path: Path | None = None,
    f32_conv: bool = False,
    workers: int = 6,
    report_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    base_url = None if local_dir is not None else f"https://huggingface.co/{repo}/resolve/{revision}"

    if config_path is not None and config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    elif local_dir is not None:
        cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    else:
        assert base_url is not None
        cfg = json.loads(http_get_full(f"{base_url}/config.json").decode("utf-8"))

    if index_path is not None and index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    elif local_dir is not None:
        idx = json.loads((local_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    else:
        assert base_url is not None
        idx = json.loads(http_get_full(f"{base_url}/model.safetensors.index.json").decode("utf-8"))

    vc = cfg["vision_config"]
    hidden = int(vc["hidden_size"])
    ffn = int(vc["intermediate_size"])
    layers = int(vc["num_hidden_layers"])
    heads = int(vc["num_attention_heads"])
    patch = int(vc["patch_size"])
    image_size = int(vc["max_image_size"])
    merge = int(vc.get("spatial_merge_size", cfg.get("spatial_merge_size", 2)))
    out_hidden = int(vc["out_hidden_size"])
    eps = float(vc["rms_norm_eps"])
    edge = image_size // patch

    assert (hidden, ffn, layers, heads, patch, image_size, merge, out_hidden) == (
        1152,
        4304,
        27,
        16,
        16,
        2048,
        2,
        3072,
    ), f"unexpected vision_config: {vc}"

    wm: dict[str, str] = idx["weight_map"]
    vit_keys = sorted(k for k in wm if k.startswith("vit."))
    if len(vit_keys) != 441:
        raise ValueError(f"expected 441 vit.* tensors in index, found {len(vit_keys)}")

    by_shard: dict[str, list[str]] = {}
    for k in vit_keys:
        by_shard.setdefault(wm[k], []).append(k)

    print(
        f"[mmproj] Fetching {len(vit_keys)} ViT tensors across {len(by_shard)} shards "
        f"({'local' if local_dir else 'HTTP Range'}) ...",
        flush=True,
    )
    fetched: dict[str, tuple[str, list[int], bytes]] = {}
    total_dl_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(fetch_shard_vit_tensors, shard, keys, base_url, local_dir): shard
            for shard, keys in sorted(by_shard.items())
        }
        for fut in concurrent.futures.as_completed(futs):
            shard = futs[fut]
            res = fut.result()
            shard_bytes = sum(len(v[2]) for v in res.values())
            total_dl_bytes += shard_bytes
            fetched.update(res)
            print(f"  fetched {shard}: {len(res)} tensors ({shard_bytes / 1e6:.1f} MB)", flush=True)

    writer = CleanGGUFWriter(GGUF_ALIGNMENT)
    writer.add_str("general.architecture", "clip")
    writer.add_str("general.type", "mmproj")
    writer.add_i32("general.sampling.top_k", -1)
    writer.add_f32("general.sampling.top_p", 1.0)
    writer.add_f32("general.sampling.temp", 0.9)
    writer.add_str("general.name", "Hy4.1-flash")
    writer.add_str("general.size_label", "467M")
    writer.add_u32("general.file_type", FTYPE_BF16)
    writer.add_bool("clip.has_vision_encoder", True)
    writer.add_u32("clip.vision.projection_dim", out_hidden)
    writer.add_u32("clip.vision.image_size", image_size)
    writer.add_u32("clip.vision.patch_size", patch)
    writer.add_u32("clip.vision.embedding_length", hidden)
    writer.add_u32("clip.vision.feed_forward_length", ffn)
    writer.add_u32("clip.vision.block_count", layers)
    writer.add_u32("clip.vision.attention.head_count", heads)
    writer.add_array("clip.vision.image_mean", META_F32, [0.5, 0.5, 0.5])
    writer.add_array("clip.vision.image_std", META_F32, [0.5, 0.5, 0.5])
    writer.add_str("clip.projector_type", "hy_v4_flash")
    writer.add_bool("clip.use_gelu", True)
    writer.add_f32("clip.vision.attention.layer_norm_epsilon", eps)
    writer.add_u32("clip.vision.spatial_merge_size", merge)
    writer.add_u32("clip.vision.image_min_pixels", 4096)
    writer.add_u32("clip.vision.image_max_pixels", 4194304)
    writer.add_u32("general.quantization_version", 2)

    # Deterministic tensor ordering
    ordered_src: list[str] = [
        "vit.embeddings.patch_embedding.weight",
        "vit.embeddings.patch_embedding.bias",
        "vit.embeddings.position_embedding.weight",
    ]
    for i in range(layers):
        p = f"vit.layers.{i}."
        ordered_src.extend(
            [
                p + "input_layernorm.weight",
                p + "input_layernorm.bias",
                p + "self_attn.q_proj.weight",
                p + "self_attn.q_proj.bias",
                p + "self_attn.k_proj.weight",
                p + "self_attn.k_proj.bias",
                p + "self_attn.v_proj.weight",
                p + "self_attn.v_proj.bias",
                p + "self_attn.o_proj.weight",
                p + "self_attn.o_proj.bias",
                p + "post_attention_layernorm.weight",
                p + "post_attention_layernorm.bias",
                p + "mlp.dense_h_to_4h.weight",
                p + "mlp.dense_h_to_4h.bias",
                p + "mlp.dense_4h_to_h.weight",
                p + "mlp.dense_4h_to_h.bias",
            ]
        )
    ordered_src.extend(
        [
            "vit.perceive.norm.weight",
            "vit.perceive.proj.0.weight",
            "vit.perceive.proj.0.bias",
            "vit.perceive.proj.2.weight",
            "vit.perceive.proj.2.bias",
            "vit.perceive.image_newline",
        ]
    )
    assert set(ordered_src) == set(vit_keys), "vit key ordering mismatch"

    conv_names = {"v.patch_embd.weight", "mm.0.weight", "mm.2.weight"}
    tensor_log: list[dict[str, Any]] = []

    for src_key in ordered_src:
        dst_name, is_mat = map_vit_key(src_key)
        st_dtype, shape, raw = fetched[src_key]
        if st_dtype == "BF16":
            f32 = bf16_bytes_to_f32(raw, tuple(shape))
        elif st_dtype == "F32":
            f32 = np.frombuffer(raw, dtype="<f4").reshape(tuple(shape)).copy()
        else:
            raise ValueError(f"unsupported dtype {st_dtype} for {src_key}")

        if not np.isfinite(f32).all():
            raise ValueError(f"non-finite values in {src_key}")

        # Drop unused leading CLS row (row 0) from position_embedding: [16385, 1152] -> [16384, 1152]
        if dst_name == "v.position_embd.weight":
            if shape == [edge * edge + 1, hidden]:
                f32 = np.ascontiguousarray(f32[1:, :])
                shape = [edge * edge, hidden]
            elif shape != [edge * edge, hidden]:
                raise ValueError(f"unexpected position_embedding shape: {shape}")

        gguf_shape = list(reversed(shape))
        keep_bf16 = is_mat and not (f32_conv and dst_name in conv_names)
        if keep_bf16 and st_dtype == "BF16" and dst_name != "v.position_embd.weight":
            # Lossless direct BF16 copy (row-major bytes match GGUF reversed-shape layout)
            writer.add_tensor(dst_name, gguf_shape, TYPE_BF16, raw)
            tensor_log.append({"name": dst_name, "type": "BF16", "gguf_shape": gguf_shape, "bytes": len(raw)})
        else:
            out_bytes = np.ascontiguousarray(f32, dtype="<f4").tobytes()
            writer.add_tensor(dst_name, gguf_shape, TYPE_F32, out_bytes)
            tensor_log.append({"name": dst_name, "type": "F32", "gguf_shape": gguf_shape, "bytes": len(out_bytes)})

    sha256 = writer.write(out_path)
    parsed = GGUFFile(out_path)
    assert parsed.metadata["general.architecture"] == "clip"
    assert parsed.metadata["clip.projector_type"] == "hy_v4_flash"
    assert len(parsed.tensors) == 441, f"expected 441 tensors, got {len(parsed.tensors)}"

    by_name = {t.name: t for t in parsed.tensors}
    assert by_name["v.patch_embd.weight"].shape == [16, 16, 3, 1152]
    assert by_name["v.position_embd.weight"].shape == [1152, 16384]
    assert by_name["v.position_embd.weight"].type_id == TYPE_F32
    assert by_name["mm.0.weight"].shape == [2, 2, 1152, 4608]
    assert by_name["mm.2.weight"].shape == [1, 1, 4608, 3072]
    assert by_name["v.image_newline"].shape == [3072]

    file_size = out_path.stat().st_size
    for t in parsed.tensors:
        exp = t.expected_bytes()
        assert exp is not None and exp > 0
        assert parsed.data_start + t.offset + exp <= file_size

    elapsed = time.monotonic() - t0
    summary = {
        "output": str(out_path),
        "size_bytes": file_size,
        "sha256": sha256,
        "downloaded_bytes": total_dl_bytes,
        "n_tensors": len(parsed.tensors),
        "by_type": parsed.by_type(),
        "elapsed_sec": round(elapsed, 2),
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({**summary, "tensors": tensor_log}, indent=2) + "\n", encoding="utf-8")
    print(
        f"[mmproj] wrote {out_path} ({file_size:,} B = {file_size / (1024**2):.2f} MiB) in {elapsed:.1f}s "
        f"| {len(parsed.tensors)} tensors | by_type={parsed.by_type()} | sha256={sha256}",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output mmproj GGUF path")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--local-dir", type=Path, default=None, help="Read shards from local HF checkout instead of HTTP Range")
    ap.add_argument("--config", type=Path, default=None, help="Optional cached local config.json")
    ap.add_argument("--index", type=Path, default=None, help="Optional cached local model.safetensors.index.json")
    ap.add_argument("--f32-conv", action="store_true", help="Store v.patch_embd/mm.0/mm.2 weights as F32 instead of BF16")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    convert_mmproj_hy41(
        args.out,
        repo=args.repo,
        revision=args.revision,
        local_dir=args.local_dir,
        config_path=args.config,
        index_path=args.index,
        f32_conv=args.f32_conv,
        workers=args.workers,
        report_path=args.report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
