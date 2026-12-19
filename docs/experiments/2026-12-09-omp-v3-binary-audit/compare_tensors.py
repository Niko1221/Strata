import json
from pathlib import Path
from collections import Counter

R = json.loads(Path("reports/binary-audit.json").read_text())
A = {x["file"]: x for x in R["artifacts"]}

gg = A["Qwen4-35B-A3B-omp-v3-lora-f16.gguf"]["tensors"]
sf = A["adapter_model.safetensors"]["tensors"]
mtp = A["Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf"]["tensors"]

def gg_map(items):
    return {x["name"]: tuple(x["shape"]) for x in items}

def sf_map(items):
    return {k: tuple(v["shape"]) for k, v in items.items()}

G, S = gg_map(gg), sf_map(sf)
gn, sn = set(G), set(S)
common = gn & sn
same = [n for n in common if G[n] == S[n]]
reverse = [n for n in common if G[n] == S[n][::-1]]
different = [n for n in common if G[n] != S[n] and G[n] != S[n][::-1]]

def prefixes(names):
    c = Counter()
    for n in names:
        parts = n.split(".")
        c[".".join(parts[:2]) if len(parts) > 1 else n] += 1
    return c

result = {
    "counts": {
        "gguf_lora": len(G),
        "safetensors": len(S),
        "common_names": len(common),
        "gguf_only": len(gn-sn),
        "safetensors_only": len(sn-gn),
        "same_shape": len(same),
        "reversed_shape": len(reverse),
        "different_shape": len(different),
    },
    "gguf_only": sorted(gn-sn),
    "safetensors_only": sorted(sn-gn),
    "different_shapes": [
        {"name": n, "gguf": G[n], "safetensors": S[n]}
        for n in different
    ],
    "gguf_prefixes": prefixes(gn),
    "safetensors_prefixes": prefixes(sn),
    "mtp_tensors": [
        {"name": x["name"], "shape": x["shape"], "type": x["type"]}
        for x in mtp
    ],
}

def serial(v):
    if isinstance(v, Counter):
        return dict(v)
    raise TypeError(type(v).__name__)

Path("reports/tensor-comparison.json").write_text(
    json.dumps(result, indent=2, default=serial) + "\n"
)

with open("reports/tensor-comparison.md", "w") as f:
    f.write("# OMP-v3 tensor structural comparison\n\n")
    f.write("## LoRA GGUF vs Safetensors\n\n")
    for k, v in result["counts"].items():
        f.write(f"- {k}: **{v}**\n")
    for title, key in [
        ("GGUF-only names", "gguf_only"),
        ("Safetensors-only names", "safetensors_only"),
    ]:
        f.write(f"\n## {title}\n\n")
        for n in result[key]:
            f.write(f"- `{n}`\n")
    f.write("\n## Shape mismatches\n\n")
    for x in result["different_shapes"]:
        f.write(f"- `{x['name']}`: GGUF `{x['gguf']}` / Safetensors `{x['safetensors']}`\n")
    f.write("\n## GGUF name prefixes\n\n")
    for k, v in result["gguf_prefixes"].most_common():
        f.write(f"- `{k}`: {v}\n")
    f.write("\n## Safetensors name prefixes\n\n")
    for k, v in result["safetensors_prefixes"].most_common():
        f.write(f"- `{k}`: {v}\n")
    f.write("\n## MTP GGUF tensors\n\n")
    for x in result["mtp_tensors"]:
        f.write(f"- `{x['name']}` — `{x['shape']}` — {x['type']}\n")

print(json.dumps(result["counts"], indent=2))
print("\nInformes:")
print("reports/tensor-comparison.json")
print("reports/tensor-comparison.md")
