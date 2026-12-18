"""DS41214 Engram -> Qwen4-35B-A3B 4-Stream HC Zero-Init Gated Adapter & D4Q4 sidecar I/O."""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D4Q4_MAGIC = b"D4Q4"
D4Q4_VERSION = 1


class Ds4ToQwen4HcAdapter(nn.Module):
    """Map frozen DS41214 Engram concat vector [B, T, d_src=6144] -> Qwen4 4-stream HC [B, T, 4, 2048]."""

    def __init__(
        self,
        d_src: int = 6144,
        d_qwen4: int = 2048,
        hc_mult: int = 4,
        bottleneck: int = 256,
        gate_dim: int = 128,
        init_gate_bias: float = -2.0,
    ):
        super().__init__()
        self.d_src = d_src
        self.d_qwen4 = d_qwen4
        self.hc_mult = hc_mult
        self.bottleneck = bottleneck
        self.gate_dim = gate_dim
        self.gate_scale = gate_dim ** -0.5

        self.src_norm = nn.RMSNorm(d_src, eps=1e-6)
        self.tgt_norm = nn.RMSNorm(d_qwen4, eps=1e-6)

        # Per-stream query projection: [hc_mult, gate_dim, d_qwen4]
        self.w_q = nn.Parameter(torch.empty(hc_mult, gate_dim, d_qwen4))
        nn.init.normal_(self.w_q, mean=0.0, std=0.02)

        self.w_k = nn.Linear(d_src, gate_dim, bias=False)
        self.q_norm = nn.RMSNorm(gate_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(gate_dim, eps=1e-6)
        self.gate_bias = nn.Parameter(torch.full((hc_mult, 1), init_gate_bias))

        self.w_down = nn.Linear(d_src, bottleneck, bias=False)
        self.w_up = nn.Linear(bottleneck, d_qwen4, bias=False)

        # Single Zero-Init (w_up=0, gamma=1): Step 0 is bit-exact identity AND avoids double-zero saddle point
        nn.init.zeros_(self.w_up.weight)
        self.gamma = nn.Parameter(torch.ones(hc_mult, d_qwen4))

    def forward(
        self,
        h_hc: torch.Tensor,
        e_ds4: torch.Tensor,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        h_hc:  [B, T, 4, 2048]
        e_ds4: [B, T, 6144] (detached / frozen)
        """
        e_n = self.src_norm(e_ds4.detach())
        h_n = self.tgt_norm(h_hc)

        # Per-stream query: einsum('btcd,cgd->btcg')
        q = self.q_norm(torch.einsum("btcd,cgd->btcg", h_n, self.w_q))
        k = self.k_norm(self.w_k(e_n)).unsqueeze(2)  # [B, T, 1, gate_dim]
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * self.gate_scale + self.gate_bias)

        v = self.w_up(F.silu(self.w_down(e_n))).unsqueeze(2)  # [B, T, 1, 2048]
        out = h_hc + (self.gamma.view(1, 1, self.hc_mult, self.d_qwen4) * gate) * v
        if return_gate:
            return out, gate
        return out


class Ds4ToQwen4AdapterPack(nn.Module):
    """Two-layer (Layer 1 & Layer 14) DS41214 -> Qwen4-35B-A3B sidecar adapter pack."""

    def __init__(
        self,
        layer_ids: tuple[int, ...] = (1, 14),
        d_src: int = 6144,
        d_qwen4: int = 2048,
        hc_mult: int = 4,
        bottleneck: int = 256,
        gate_dim: int = 128,
    ):
        super().__init__()
        self.layer_ids = tuple(layer_ids)
        self.d_src = d_src
        self.d_qwen4 = d_qwen4
        self.hc_mult = hc_mult
        self.bottleneck = bottleneck
        self.gate_dim = gate_dim
        self.adapters = nn.ModuleDict(
            {
                str(lid): Ds4ToQwen4HcAdapter(
                    d_src=d_src,
                    d_qwen4=d_qwen4,
                    hc_mult=hc_mult,
                    bottleneck=bottleneck,
                    gate_dim=gate_dim,
                )
                for lid in self.layer_ids
            }
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_d4q4(self, out_path: str | Path) -> Path:
        """Export compact Strata-compatible binary sidecar (magic 'D4Q4', float32/bf16 tensors)."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict()
        with p.open("wb") as f:
            f.write(
                struct.pack(
                    "<4s7i",
                    D4Q4_MAGIC,
                    D4Q4_VERSION,
                    len(self.layer_ids),
                    self.d_src,
                    self.d_qwen4,
                    self.hc_mult,
                    self.bottleneck,
                    self.gate_dim,
                )
            )
            f.write(struct.pack(f"<{len(self.layer_ids)}i", *self.layer_ids))
            f.write(struct.pack("<i", len(sd)))
            for name, tensor in sd.items():
                name_b = name.encode("utf-8")
                arr = tensor.detach().cpu().to(torch.float32).numpy()
                f.write(struct.pack("<II", len(name_b), arr.ndim))
                f.write(name_b)
                f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
                f.write(arr.tobytes())
        return p

    @classmethod
    def load_d4q4(cls, path: str | Path, device: str | torch.device = "cpu") -> "Ds4ToQwen4AdapterPack":
        p = Path(path)
        with p.open("rb") as f:
            magic, ver, nl, d_src, d_qwen4, hc_mult, bottleneck, gate_dim = struct.unpack(
                "<4s7i", f.read(32)
            )
            if magic != D4Q4_MAGIC or ver != D4Q4_VERSION:
                raise ValueError(f"Invalid D4Q4 header: magic={magic!r}, ver={ver}")
            layer_ids = struct.unpack(f"<{nl}i", f.read(4 * nl))
            (n_tensors,) = struct.unpack("<i", f.read(4))
            pack = cls(
                layer_ids=layer_ids,
                d_src=d_src,
                d_qwen4=d_qwen4,
                hc_mult=hc_mult,
                bottleneck=bottleneck,
                gate_dim=gate_dim,
            )
            sd = {}
            for _ in range(n_tensors):
                name_len, ndim = struct.unpack("<II", f.read(8))
                name = f.read(name_len).decode("utf-8")
                shape = struct.unpack(f"<{ndim}I", f.read(4 * ndim))
                nbytes = int(np.prod(shape)) * 4
                arr = np.frombuffer(f.read(nbytes), dtype="<f4").reshape(shape).copy()
                sd[name] = torch.from_numpy(arr)
            pack.load_state_dict(sd, strict=True)
        return pack.to(device)
