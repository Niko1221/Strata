"""Opt-in numerical reference: test_vision_reference.py MODEL_ROOT PHOTO [cpu|cuda]."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_vision import encode, grid_size, patchify, weights


def reference_weights(root, device):
    import torch
    from safetensors import safe_open

    # Independent implementation of the equations in packed_quant_config.json.
    result = {}
    with safe_open(root / "model-00004-of-00004.safetensors", framework="pt") as shard:
        keys = set(shard.keys())
        assert len(keys) == 1309
        for key in keys:
            if key.endswith((".weight_scale", ".weight_min")):
                continue
            t = shard.get_tensor(key)
            if key.endswith(".weight_packed"):
                key = key.removesuffix("_packed")
                q = torch.empty(len(t), t.size(1) * 2)
                q[:, ::2], q[:, 1::2] = t % 16, t // 16
                t = q * shard.get_tensor(key + "_scale").float().repeat_interleave(32, 1)
                t += shard.get_tensor(key + "_min").float().repeat_interleave(32, 1)
            elif t.dtype == torch.int8:
                t = t.float() * shard.get_tensor(key + "_scale").float().repeat_interleave(32, 1)
            t = t.bfloat16()
            result[key.removeprefix("model.")] = t.to(device) if device == "cuda" else t.float()
    return result


def check(root, photo, device):
    import torch
    from PIL import Image
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerConfig, MuseGlimmerRMSNorm, MuseGlimmerVisionAdapter, MuseGlimmerVisionModel,
    )

    image = Image.open(photo).convert("RGB")
    config = json.loads((root / "config.json").read_text())
    grid = grid_size(image.height, image.width, 4096)
    patches = patchify(image, grid)
    processor = MuseGlimmerImageProcessor(**json.loads((root / "processor_config.json").read_text())["image_processor"])
    inputs = processor(images=[image], return_tensors="pt")
    assert inputs.image_grid_thw.tolist() == [[1, 2 * grid[0], 2 * grid[1]]]
    torch.testing.assert_close(patches, inputs.pixel_values, atol=0, rtol=0)
    print("patches exact", list(patches.shape), "grid", grid, flush=True)
    actual = encode(patches, grid, weights(root, device), config)
    # The original packed config predates the 'axial' spelling in Transformers.
    config["vision_config"]["rope_parameters"]["rope_type"] = "axial"
    cfg = MuseGlimmerConfig.from_dict(config)
    cfg.vision_config._attn_implementation = "sdpa"
    with torch.device("meta"):
        tower = MuseGlimmerVisionModel(cfg.vision_config)
        adapter = MuseGlimmerVisionAdapter(cfg)
        projection = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
    state = reference_weights(root, device)
    for name, module in (("vision_tower", tower), ("vision_adapter", adapter), ("vision_projection", projection)):
        module.load_state_dict({k[len(name)+1:]: v for k, v in state.items() if k.startswith(name + ".")},
                               strict=True, assign=True)
        module.eval()
    rotary = tower.rotary_emb
    inv, _ = rotary.compute_axial_rope_parameters(cfg.vision_config)
    rotary.inv_freq = inv.to(device)
    norm = MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
    hidden = tower(inputs.pixel_values.to(device), inputs.image_grid_thw.to(device)).last_hidden_state
    expected = norm(projection(adapter(hidden)))
    print(device, list(expected.shape), "equal", int((actual == expected).sum()), "/", expected.numel(),
          "max_abs", (actual - expected).abs().max().item(), flush=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    import torch
    with torch.inference_mode():
        check(Path(sys.argv[1]) / "packed-int4", sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "cuda")
