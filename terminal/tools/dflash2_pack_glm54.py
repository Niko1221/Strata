#!/usr/bin/env python3
"""Pack the Inferact GLM-5.4 DFlash2 drafter (safetensors, vLLM speculators format) into the
engine's DF2P runtime file.

    python tools/dflash2_pack_glm54.py model.safetensors config.json out.pack [--q4_0]

Same DF2P container as tools/dflash2_pack.py ("DF2P", u32 version, u32 index length, a
space-padded text index, then 256-byte-aligned tensors); the differences are all in the
config reading: the speculators config nests the transformer dims under
`transformer_layer_config`, keeps the DFlash2 parameters at the top level
(block_size, conv_*, selector_*, mask_token_id), and names the tap layers
`aux_hidden_state_layer_ids` (the GLM-5.4 loop-expanded visit indices, 82/88/94/100/106).
Tensor names inside the safetensors match the Qwen drafters exactly, so the packing body is
shared with dflash2_pack.py.
"""
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import json

import dflash2_pack as base


def pack_glm54(st_path, cfg_path, out_path, say=print, q4=False):
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("speculators_model_type") != "dflash2":
        raise ValueError("not a DFlash2 speculators config (speculators_model_type=%r)"
                         % cfg.get("speculators_model_type"))
    tl = cfg["transformer_layer_config"]
    # the shared packer reads the flat Qwen-drafter shape; present the GLM config in it
    flat = {
        "num_hidden_layers": tl["num_hidden_layers"],
        "hidden_size": tl["hidden_size"],
        "num_attention_heads": tl["num_attention_heads"],
        "num_key_value_heads": tl["num_key_value_heads"],
        "head_dim": tl["head_dim"],
        "intermediate_size": tl["intermediate_size"],
        "sliding_window": tl["sliding_window"],
        "vocab_size": tl.get("vocab_size", cfg.get("draft_vocab_size")),
        "rms_norm_eps": tl["rms_norm_eps"],
        "rope_parameters": tl["rope_parameters"],
        "dflash_config": {
            "block_size": cfg["block_size"],
            "conv_group_size": cfg["conv_group_size"],
            "conv_kernel_size": cfg["conv_kernel_size"],
            "mask_token_id": cfg["mask_token_id"],
            "selector_rank": cfg["selector_rank"],
            "selector_top_k": cfg["selector_top_k"],
            "target_layer_ids": cfg["aux_hidden_state_layer_ids"],
        },
    }
    import pathlib, tempfile
    tmp = pathlib.Path(tempfile.gettempdir()) / "glm54_dflash2_flat_config.json"
    tmp.write_text(json.dumps(flat), encoding="utf-8")
    n = base.pack(st_path, str(tmp), out_path, say=say, q4=q4, q4_selector=False)
    # the packer's source label does not know this repo; rewrite the cfg line IN PLACE with
    # space padding (same byte length: the index is fixed-size in the DF2P container)
    with open(out_path, "rb") as fh:
        blob = bytearray(fh.read())
    old = b"cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744\n"
    new = b"cfg source Inferact/GLM-5.4-DFlash2"
    i = blob.find(old)
    if i >= 0:
        # same byte length, newline preserved (the index is line-oriented and fixed-size)
        patch = new + b" " * (len(old) - len(new) - 1) + b"\n"
        blob[i:i + len(old)] = patch
        with open(out_path, "wb") as fh:
            fh.write(blob)
        say("stamped source: Inferact/GLM-5.4-DFlash2 (space-padded, same length)")
    return n


def main() -> None:
    args = sys.argv[1:]
    q4 = "--q4_0" in args
    args = [a for a in args if a != "--q4_0"]
    if len(args) != 3:
        print(__doc__)
        raise SystemExit(2)
    pack_glm54(args[0], args[1], args[2], q4=q4)


if __name__ == "__main__":
    main()
