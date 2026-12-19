import os, json, hashlib, struct
from pathlib import Path
import gguf

ROOT = Path(__file__).parent
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def inspect_gguf(path):
    reader = gguf.GGUFReader(str(path), "r")
    fields = {}
    for name, field in reader.fields.items():
        fields[name] = {
            "types": [str(x) for x in field.types],
            "parts_count": len(field.parts)
        }
    tensors = []
    for t in reader.tensors:
        tensors.append({
            "name": t.name,
            "shape": [int(x) for x in t.shape],
            "type": str(t.tensor_type)
        })
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "metadata_fields": fields,
        "tensor_count": len(tensors),
        "tensors": tensors
    }

def inspect_safetensors(path):
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError("Cabecera Safetensors incompleta")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len > 100 * 1024 * 1024:
            raise ValueError(f"Cabecera sospechosamente grande: {header_len}")
        header = json.loads(f.read(header_len))
    tensors = {
        k: v for k, v in header.items() if k != "__metadata__"
    }
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "header_bytes": header_len,
        "metadata": header.get("__metadata__", {}),
        "tensor_count": len(tensors),
        "tensors": tensors
    }

files = [
    ROOT / "artifacts/mtp/Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf",
    ROOT / "artifacts/lora/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
    ROOT / "artifacts/adapter/adapter_model.safetensors",
]

report = {
    "audit": "Qwen4 OMP-v3 binary artifact inspection",
    "gguf_version": getattr(gguf, "__version__", "unknown"),
    "artifacts": []
}

for path in files:
    if not path.is_file():
        raise FileNotFoundError(path)
    print(f"Inspeccionando: {path.name}", flush=True)
    if path.suffix == ".gguf":
        item = inspect_gguf(path)
    else:
        item = inspect_safetensors(path)
    item["sha256"] = sha256(path)
    report["artifacts"].append(item)
    print(f"  Tensores: {item['tensor_count']}", flush=True)
    print(f"  SHA256: {item['sha256']}", flush=True)

config = ROOT / "artifacts/adapter/adapter_config.json"
if config.exists():
    report["adapter_config"] = json.loads(config.read_text())

(OUT / "binary-audit.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n"
)

with (OUT / "binary-audit.md").open("w") as f:
    f.write("# Qwen4 OMP-v3 — Binary artifact audit\n\n")
    f.write("Generated locally from downloaded artifacts.\n\n")
    for item in report["artifacts"]:
        f.write(f"## {item['file']}\n\n")
        f.write(f"- Size: {item['size_bytes']} bytes\n")
        f.write(f"- SHA-256: `{item['sha256']}`\n")
        f.write(f"- Tensor count: {item['tensor_count']}\n\n")
        f.write("| Tensor | Shape | Type |\n|---|---:|---|\n")
        for t in item["tensors"]:
            shape = t.get("shape", t.get("data_offsets", ""))
            typ = t.get("type", t.get("dtype", ""))
            f.write(f"| `{t['name']}` | `{shape}` | `{typ}` |\n")
        f.write("\n")
    if "adapter_config" in report:
        f.write("## Adapter configuration\n\n```json\n")
        f.write(json.dumps(report["adapter_config"], indent=2))
        f.write("\n```\n")

print("\nINFORMES GENERADOS")
print(OUT / "binary-audit.json")
print(OUT / "binary-audit.md")
