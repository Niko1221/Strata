"""Muse Glimmer 1.5 still images. Text requests never import the tensor stack."""
import base64
import hashlib
import io
import json
import math
import sys
import time

PATCH = 200092
MAX_BYTES = 8 << 20
MAX_PIXELS = 16_000_000
MIME = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


def open_image(url):
    if not isinstance(url, str):
        raise ValueError("expected image_url.url")
    header, sep, payload = url.partition(",")
    mime = header.removeprefix("data:").removesuffix(";base64")
    if not sep or mime not in MIME or header != f"data:{mime};base64":
        raise ValueError("only base64 PNG, JPEG and WebP data URLs are allowed")
    if len(payload) > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("image exceeds 8 MiB")
    raw = base64.b64decode(payload, validate=True)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("invalid image size")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("install Pillow for image inputs") from exc
    try:
        image = Image.open(io.BytesIO(raw), formats=[MIME[mime]])
        if image.width * image.height > MAX_PIXELS or max(image.size) > 16384:
            raise ValueError("image exceeds 16 MP or 16384 pixels per side")
        if getattr(image, "is_animated", False):
            raise ValueError("animated images are not supported")
        image.load()
        return hashlib.sha256(raw).digest(), image.convert("RGB")
    except (Image.DecompressionBombError, OSError, SyntaxError, EOFError, OverflowError) as exc:
        raise ValueError("invalid or oversized image") from exc


def grid_size(height, width, limit):
    # Pick the closest aspect ratio among floor/ceil candidates, in merged rows.
    h, w = height / 28, width / 28
    if h * w > limit:
        ratio = w / h
        h = math.sqrt(limit / ratio)
        w = h * ratio
    grids = {(y, x) for y in (math.floor(h), math.ceil(h))
             for x in (math.floor(w), math.ceil(w))}
    valid = [(y, x) for y, x in grids if y and x and y * x <= limit]
    if not valid:
        raise ValueError("image aspect ratio exceeds the patch budget")
    return min(valid, key=lambda g: abs(g[0] / g[1] - height / width))


def patchify(image, grid):
    from torchvision.transforms.v2 import functional as tv
    h, w = grid[0] * 2, grid[1] * 2
    pixels = tv.resize(tv.pil_to_tensor(image).unsqueeze(0), [h * 14, w * 14],
                       interpolation=tv.InterpolationMode.LANCZOS, antialias=True)
    x = (pixels.float() - 127.5) / 127.5
    # Two identical temporal slices, then channels, then spatial patch pixels.
    patches = x.view(3, h, 14, w, 14).permute(1, 3, 0, 2, 4)
    return patches.reshape(h * w, -1).repeat(1, 2)


def weights(root, device):
    import torch
    from safetensors import safe_open
    result = {}
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    with safe_open(root / "model-00004-of-00004.safetensors", framework="pt") as file:
        keys = set(file.keys())
        for key in sorted(keys):
            if key.endswith((".weight_scale", ".weight_min")):
                continue
            value = file.get_tensor(key)
            name = key.removeprefix("model.").removesuffix("_packed")
            scale = "model." + name + "_scale"
            if scale in keys:
                # Linear groups are along K. Q/K rows already use half-split RoPE.
                if key.endswith("_packed"):
                    value = torch.stack((value & 15, value >> 4), -1)
                value = value.view(value.shape[0], -1, 32).float()
                value.mul_(file.get_tensor(scale).float().unsqueeze(-1))
                if key.endswith("_packed"):
                    value.add_(file.get_tensor("model." + name + "_min").float().unsqueeze(-1))
                value = value.flatten(1).bfloat16()
            result[name] = value.to(device=device, dtype=dtype)
    return result


def positions(table, h, w, theta, dim):
    import torch
    device = table.device
    side = math.isqrt(len(table))
    raster = torch.arange(h * w, device=device).view(h, w)
    windows = [block.flatten() for stripe in raster.split(side) for block in stripe.split(side, 1)]
    order = torch.cat(windows)
    lengths = [len(b) for b in windows]

    # Bilinear table sampling at half-pixel centers, with zero outside the table.
    def taps(axis):
        # A scalar divisor can become a rounded reciprocal on CUDA. Use
        # tensor division to preserve the reference half-pixel coordinates.
        index = torch.arange(axis, device=device)
        src = (index.float() + .5) * side / torch.full_like(index, axis) - .5
        offset = torch.arange(2, device=device)
        idx = src.floor().long()[:, None] + offset
        distance = ((src - src.floor())[:, None] - offset).abs()
        weight = (1 - distance) * ((idx >= 0) & (idx < side))
        return idx.clamp(0, side - 1), weight

    yi, yw = taps(h)
    xi, xw = taps(w)
    indices = (yi[:, None, :, None] * side + xi[None, :, None, :]).reshape(-1, 4)
    scale = (yw[:, None, :, None] * xw[None, :, None, :]).reshape(-1, 4)
    pos = (table[indices] * scale[:, :, None]).sum(1).to(table.dtype)
    # One-based horizontal then vertical coordinates, before spatial merging.
    inv = 1.0 / (theta ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
    coords = torch.stack((order % w, order // w), -1) + 1
    angles = (coords[:, :, None].float() * inv.to(device)).flatten(1).repeat(1, 2)
    cos, sin = (a.to(table.dtype).float()[:, None, :] for a in (angles.cos(), angles.sin()))
    return pos, order, lengths, cos, sin


def encode(patches, grid, tensors, config):
    import torch
    import torch.nn.functional as F
    cfg = config["vision_config"]
    heads = cfg["num_attention_heads"]
    dim = cfg["hidden_size"] // heads
    h, w = grid[0] * 2, grid[1] * 2
    table = tensors["vision_tower.patch_embedder.position_embedding_table.weight"]
    pos, order, windows, cos, sin = positions(table, h, w, cfg["rope_parameters"]["rope_theta"], dim)

    def linear(x, name):
        return F.linear(x, tensors[name + ".weight"], tensors.get(name + ".bias"))

    def norm(x, name):
        return F.layer_norm(x, (x.size(-1),), tensors[name + ".weight"],
                            tensors[name + ".bias"], cfg["layer_norm_eps"])

    def rotate(x):
        a, b = x.float().chunk(2, -1)
        return (x.float() * cos + torch.cat((-b, a), -1) * sin).to(x.dtype)

    x = linear(patches.to(table), "vision_tower.patch_embedder.patch_embedding")
    x = norm(x + pos, "vision_tower.ln_pre")[order]
    for i, kind in enumerate(cfg["layer_types"]):
        layer = f"vision_tower.layers.{i}."
        z = norm(x, layer + "norm1")
        q, k, v = (linear(z, layer + "attn." + name + "_proj").view(-1, heads, dim)
                   for name in "qkv")
        sizes = windows if kind == "window_attention" else [len(x)]
        groups = [t.transpose(0, 1).unsqueeze(0).split(sizes, 2) for t in (rotate(q), rotate(k), v)]
        parts = [F.scaled_dot_product_attention(*group, scale=dim ** -0.5).transpose(1, 2)
                 for group in zip(*groups)]
        x = x + linear(torch.cat(parts, 1).reshape(len(x), -1), layer + "attn.proj")
        z = F.gelu(linear(norm(x, layer + "norm2"), layer + "mlp.fc1"))
        x = x + linear(z, layer + "mlp.fc2")
        del z, groups, parts, q, k, v

    x = norm(x[order.argsort()], "vision_tower.ln_post")
    # Interleave four neighbours inside each channel, not four channel blocks.
    x = x.view(h // 2, 2, w // 2, 2, -1).permute(0, 2, 4, 1, 3).reshape(h * w // 4, -1)
    x = F.gelu(linear(x, "vision_adapter.fc1"))
    x = F.gelu(linear(x, "vision_adapter.fc2"))
    projected = linear(x, "vision_projection")
    x = projected.float()
    rms = (x.square().mean(-1, keepdim=True) + config["text_config"]["rms_norm_eps"]).pow(-.5)
    return (x * rms).to(projected.dtype)


class Vision:
    def __init__(self, root, placement):
        self.root = root / "packed-int4"
        self.placement = placement
        self.device = None
        self.tensors = None
        self.cache = {}
        self.config = json.loads((self.root / "config.json").read_text())
        proc = json.loads((self.root / "processor_config.json").read_text())["image_processor"]
        self.limit = proc["max_image_tokens"]
        if (proc["patch_size"], proc["merge_size"], proc["temporal_patch_size"], self.limit) != (14, 2, 2, 4096):
            raise ValueError("unsupported Muse image processor")

    def prepare(self, ids, urls, tokenizer):
        start, end = (tokenizer.token_to_id(f"<|image_{name}|>") for name in ("start", "end"))
        if ids.count(PATCH) != len(urls) or start is None or end is None:
            raise ValueError("image placeholders do not match the supplied content")
        images, expanded = [], []
        total = pixels = 0
        for token in ids:
            if token != PATCH:
                expanded.append(token)
                continue
            key, image = open_image(urls[len(images)])
            grid = grid_size(image.height, image.width, self.limit)
            count = grid[0] * grid[1]
            total += count
            pixels += image.height * image.width
            if total > 8192 or pixels > 32_000_000:
                raise ValueError("images exceed 8192 tokens or 32 MP per request")
            images.append((key, image, grid))
            expanded.extend([start] + [PATCH] * count + [end])
        return expanded, images

    def _run(self, images, device):
        import torch
        if self.tensors is None:
            self.tensors = weights(self.root, device)
            self.device = device
        used = {}
        rows = []
        hits = 0
        for key, image, grid in images:
            data = used.get(key) or self.cache.get(key)
            if data is None:
                x = encode(patchify(image, grid), grid, self.tensors, self.config)
                data = x.bfloat16().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            else:
                hits += 1
            used[key] = data
            rows.append(data)
        self.cache = used
        return b"".join(rows), hits

    def features(self, images):
        started = time.perf_counter()
        try:
            import torch
            import torchvision
            import safetensors
        except (ImportError, OSError) as exc:
            raise RuntimeError("image inputs need matching torch, torchvision >= 0.27 and safetensors") from exc
        with torch.inference_mode():
            device = self.device
            if device is None:
                device = "cpu"
                if self.placement != "cpu" and torch.cuda.is_available():
                    # Check *after* target, draft, KV and the CUDA context are live.
                    # BF16 weights plus room for the largest image, graphs and transfer.
                    try:
                        free = torch.cuda.mem_get_info()[0]
                    except torch.cuda.OutOfMemoryError:
                        free = 0
                    if self.placement == "gpu" or free >= 3840000000 + (2304 << 20):
                        device = "cuda"
                if device == "cpu" and self.placement == "gpu":
                    raise RuntimeError("GPU vision requested but CUDA is unavailable")
            try:
                data, hits = self._run(images, device)
            except torch.cuda.OutOfMemoryError:
                if device != "cuda" or self.placement != "auto":
                    raise RuntimeError("insufficient GPU memory for vision; try --vision-device cpu") from None
                self.tensors = self.device = None
                self.cache.clear()
            if self.device is None:
                # Outside the except block: release the traceback's live CUDA tensors.
                torch.cuda.empty_cache()
                print("Vision: retrying on CPU with the same patch budget", file=sys.stderr)
                data, hits = self._run(images, "cpu")
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return data, dict(vision_device="gpu" if self.device == "cuda" else "cpu",
                          vision_ms=(time.perf_counter() - started) * 1000,
                          image_tokens=len(data) // (6656 * 2), cached_images=hits)
