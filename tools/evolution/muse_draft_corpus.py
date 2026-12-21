"""Build request-independent Muse text training records from pinned public source blobs."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

from muse_weight_io import model_io

REV = "4df1f35a6"
GROUPS = {
    "terminal/strata_cli/": ("client.py", "connections.py", "render.py", "update_cmd.py", "dashboard.py"),
    "app/host/src/components/": ("ChatToolbar.tsx", "Markdown.tsx", "NativeModels.tsx", "NativeSettings.tsx", "GpuRoles.tsx"),
    "app/host/public/icons/": ("sprite.svg",),
    "engine/src/core/": ("conversation_state.cpp", "expert_cache.cpp", "native_dense.cpp", "weights.cpp"),
    "docs/": ("AI_REFERENCE.md", "MODELS.md", "MULTI_GPU.md", "TERMINAL.md")
}


def build(args):
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "terminal" / "tools"))
    from strata_tokenizer import Tokenizer
    with model_io():
        tk = Tokenizer.from_gguf(args.tokenizer)
    rev = subprocess.check_output(["git", "rev-parse", "--verify", REV + "^{commit}"], cwd=repo).decode().strip()
    samples = []
    with args.output.open("x", encoding="utf8") as f:
        for directory, names in GROUPS.items():
            for i, name in enumerate(names):
                path = directory + name
                data = subprocess.check_output(["git", "show", rev + ":" + path], cwd=repo)
                text = data.decode("utf8")[:60000]
                if any(x in text.lower() for x in ("parking_fee(", "pelican riding", "pagoda bench")):
                    raise ValueError("benchmark text in training input")
                ids = tk.encode(text)
                if not ids or tk.decode(ids) != text or not all(0 <= i < 202048 for i in ids):
                    raise ValueError("tokenizer mismatch")
                split = "holdout" if i > 0 and i == len(names)-1 else "train"
                record = dict(revision=rev, path=path, sha256=hashlib.sha256(data).hexdigest(), split=split, ids=ids)
                print(json.dumps(record, separators=(",", ":")), file=f)
                samples.append((split, len(ids)))
                print(path, split, len(ids), flush=True)
    print({s: sum(n for t, n in samples if s == t) for s in ("train", "holdout")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path, help="verified Muse GGUF, metadata only")
    p.add_argument("output", type=Path)
    build(p.parse_args())
