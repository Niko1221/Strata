# -*- coding: utf-8 -*-
"""
mimo2_layout_plan.py — W1 里程碑: 读取 MiMo UNCENSORED IQ2_Mix GGUF, 产出 508 张量清单与
双 V100 (2×32GB) 设备驻留规划 (ds4_gguf lane 的 type_on_device 语义: IQ/K 量化张量走设备,
超容量的专家层落 CPU lane)。
用法: python mimo2_layout_plan.py <gguf> [plan.json]
"""
import json
import re
import sys

sys.path.insert(0, "/data/AI/Bitnet-QAT/mimo_quant/llama.cpp/gguf-py")
import gguf

# 每类型每参数字节数 (ggml block 语义)
BPW = {"F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q8_0": 34 / 32, "Q6_K": 210 / 256,
       "IQ2_XXS": 66 / 256, "IQ2_XS": 74 / 256, "IQ2_S": 82 / 256,
       "IQ3_S": 110 / 256, "MXFP4": 17 / 32, "Q4_K": 144 / 256}


def type_on_device(name: str) -> bool:
    """ds4_gguf.cuh 语义: MXFP4/Q8_0/BF16/F16 原生设备; IQ 系 (ds4_iq.cuh 实例化) 设备;
    其余 (如 Q6_K 无 CUDA IQ 路径) → CPU lane"""
    return name not in ("Q6_K",)


def main():
    path = sys.argv[1]
    r = gguf.GGUFReader(path)
    arch = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8")
    rows = []
    for t in r.tensors:
        tn = t.tensor_type.name
        shape = list(reversed([int(d) for d in t.data.shape])) if hasattr(t.data, "shape") else []
        n_elem = int(np.prod(shape)) if shape else 0
        rows.append({"name": t.name, "type": tn, "shape": shape,
                     "bytes": round(n_elem * BPW.get(tn, 0), 1)})
    # 分组统计
    groups = {}
    for x in rows:
        g = group_of(x["name"])
        g_ = groups.setdefault(g, {"n": 0, "bytes": 0.0, "types": set()})
        g_["n"] += 1
        g_["bytes"] += x["bytes"]
        g_["types"].add(x["type"])
    out = {"arch": arch, "n_tensors": len(rows), "groups": {}}
    for g, v in sorted(groups.items()):
        out["groups"][g] = {"n": v["n"], "bytes_gb": round(v["bytes"] / 1e9, 2),
                            "types": sorted(v["types"])}
    # 设备规划: 全部设备可驻留项 → GPU; 否则 CPU lane
    gpu_b = sum(x["bytes"] for x in rows if type_on_device(x["type"]))
    cpu_b = sum(x["bytes"] for x in rows if not type_on_device(x["type"]))
    out["gpu_gb"] = round(gpu_b / 1e9, 2)
    out["cpu_gb"] = round(cpu_b / 1e9, 2)
    q6k = [x["name"] for x in rows if x["type"] == "Q6_K"]
    out["q6k_cpu_lane"] = {"n": len(q6k), "bytes_gb": round(cpu_b / 1e9, 2)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if len(sys.argv) > 2:
        json.dump({"arch": arch, "rows": rows}, open(sys.argv[2], "w"))


def group_of(name: str) -> str:
    if name.startswith("token_embd"): return "token_embd"
    if name.startswith("output"): return "output"
    if ".nextn." in name or name.startswith(("blk.48", "blk.49", "blk.50")): return "mtp"
    m = re.match(r"blk\.(\d+)\.", name)
    if not m: return "other"
    b = int(m.group(1))
    rest = name.split(".", 2)[2] if name.count(".") >= 2 else name
    kind = "attn" if ("attn" in rest) else ("experts" if "exps" in rest else
          ("ffn_dense" if "ffn" in rest else "norm/other"))
    return f"blk{b}.{kind}" if kind != "experts" else f"blk{b}.experts"


import numpy as np  # noqa: E402

if __name__ == "__main__":
    main()
