#!/usr/bin/env python3
"""Build Adaptive PLE language bitmasks (.plemask) for Strata.

A .plemask file marks the high-frequency PLE table rows for one language or domain
(e.g., en.plemask, ru.plemask). Multiple masks can be combined in Strata via
bitwise OR: `--ple-mask en.plemask,ru.plemask`.

Binary format (little-endian):
  Header (32 B): magic="PLMASK01" (8B), n_rows (u64), n_set (u64), reserved=0 (u64)
  Body:          ceil(n_rows / 64) x u64 bitmap words (bit (r & 63) of word (r >> 6))
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from typing import Iterable

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import strata_tokenizer as ST  # noqa: E402

MASK_MAGIC = b"PLMASK01"
BUNDLE_MAGIC = b"PLBNDL01"
CODE_EXTS = {
    ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hh", ".hpp",
    ".py", ".js", ".ts", ".tsx", ".rs", ".go", ".java", ".cs",
    ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".sh", ".ps1",
}

# Fallback Qwen4-35B constants (overridden automatically when --model-gguf is passed)
DEFAULT_MULT = (23703573157769, 20109073645365, 8052911324071)
DEFAULT_VOCAB = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)
DEFAULT_OFFSET = (
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
)
DEFAULT_EOS_ID = 248044


def read_ple_gguf_rows(ple_gguf: pathlib.Path) -> int:
    """Read exact row count (shape[1]) of per_layer_token_embd.weight from the PLE GGUF."""
    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_val(f, t):
        if t == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et == 8:
                for _ in range(cnt):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
            else:
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                f.seek(cnt * sz, 1)
        else:
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t]
            f.seek(sz, 1)

    with open(ple_gguf, "rb") as f:
        magic, _ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"{ple_gguf} is not a GGUF file")
        for _ in range(nkv):
            _k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            skip_val(f, t)
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            _tt, _off = struct.unpack("<IQ", f.read(12))
            if name == "per_layer_token_embd.weight":
                if len(dims) != 2:
                    raise ValueError(f"Unexpected PLE tensor shape {dims}")
                return int(dims[1])
    raise ValueError(f"per_layer_token_embd.weight not found in {ple_gguf}")


def read_gguf_ple_consts(gguf_path: pathlib.Path):
    """Read PLE hash constants and EOS token ID directly from a model GGUF header."""
    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def read_val(f, t):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<I", f.read(4))[0]
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<?", f.read(1))[0]
        if t == 8: return read_str(f)
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if cnt > 256:
                if et == 8:
                    for _ in range(cnt):
                        n = struct.unpack("<Q", f.read(8))[0]
                        f.seek(n, 1)
                else:
                    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                    f.seek(cnt * sz, 1)
                return None
            return [read_val(f, et) for _ in range(cnt)]
        if t == 10: return struct.unpack("<Q", f.read(8))[0]
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unknown GGUF metadata type {t}")

    mult = vocab = offset = None
    eos_id = DEFAULT_EOS_ID
    with open(gguf_path, "rb") as f:
        magic, _ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path} is not a GGUF file")
        for _ in range(nkv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            v = read_val(f, t)
            if k.endswith("ple.layer_multipliers"):
                mult = tuple(int(x) for x in v)
            elif k.endswith("ple.head_vocab_sizes"):
                vocab = tuple(int(x) for x in v)
            elif k.endswith("ple.head_offsets"):
                offset = tuple(int(x) for x in v)
    if mult is None or vocab is None or offset is None:
        raise ValueError(f"Missing PLE hash arrays in {gguf_path}")
    # Note: engine ngram.hpp always uses PLE_EOS_TOKEN_ID = 248044 (<|endoftext|>)
    n_rows = int(offset[-1] + vocab[-1])
    return mult, vocab, offset, n_rows, DEFAULT_EOS_ID


def load_tokenizer(tok_dir: pathlib.Path) -> ST.Tokenizer:
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for s, i in vocab.items():
        toks[i] = s
    merges = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    ttype = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(toks, merges, ttype)


SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "cyrillic": ((0x0400, 0x052F),),
    "cjk": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x3000, 0x303F), (0xFF00, 0xFFEF), (0x20000, 0x2FA1F)),
    "kana": ((0x3040, 0x30FF),),
    "hangul": ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "devanagari": ((0x0900, 0x097F),),
    "hebrew": ((0x0590, 0x05FF),),
    "thai": ((0x0E00, 0x0E7F),),
}

LANG_SCRIPTS: dict[str, tuple[str, ...]] = {
    "en": (), "code": (), "de": (), "fr": (), "es": (), "it": (), "pt": (), "pl": (), "nl": (), "tr": (), "vi": (),
    "ru": ("cyrillic",), "uk": ("cyrillic",), "bg": ("cyrillic",), "sr": ("cyrillic",), "be": ("cyrillic",), "kk": ("cyrillic",),
    "zh": ("cjk",), "yue": ("cjk",),
    "ja": ("cjk", "kana"),
    "ko": ("hangul",),
    "ar": ("arabic",), "fa": ("arabic",), "ur": ("arabic",),
    "hi": ("devanagari",), "mr": ("devanagari",), "ne": ("devanagari",),
    "he": ("hebrew",),
    "th": ("thai",),
}


def has_banned_script(s: str, banned_ranges: list[tuple[int, int]]) -> bool:
    for ch in s:
        o = ord(ch)
        for lo, hi in banned_ranges:
            if lo <= o <= hi:
                return True
    return False


def export_script_ban(tok_dir: pathlib.Path, out_path: pathlib.Path, allow_langs: list[str]) -> int:
    """Export all token IDs from scripts not used by allow_langs as raw little-endian uint32[]."""
    allowed_scripts: set[str] = set()
    for lang in allow_langs:
        allowed_scripts.update(LANG_SCRIPTS.get(lang.strip().lower(), ()))
    banned_ranges: list[tuple[int, int]] = []
    banned_names: list[str] = []
    for sname, ranges in SCRIPT_RANGES.items():
        if sname not in allowed_scripts:
            banned_ranges.extend(ranges)
            banned_names.append(sname)
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {chr(c): b for b, c in zip(bs, cs)}
    ban_ids: list[int] = []
    for tok_str, tid in vocab.items():
        if tok_str.startswith("<|") and tok_str.endswith("|>"):
            continue
        try:
            raw = bytes(b2u[c] for c in tok_str if c in b2u)
            dec = raw.decode("utf-8", errors="ignore")
        except Exception:
            dec = tok_str
        if has_banned_script(dec, banned_ranges) or has_banned_script(tok_str, banned_ranges):
            ban_ids.append(int(tid))
    ban_ids.sort()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(ban_ids, dtype=np.uint32)
    out_path.write_bytes(arr.tobytes())
    print(
        f"Exported {len(ban_ids):,} foreign-script token IDs ({arr.nbytes / 1024:.1f} KB, "
        f"allow={','.join(allow_langs)}, banned={','.join(banned_names)}) -> {out_path}",
        flush=True,
    )
    return len(ban_ids)


def iter_dir_texts(root: pathlib.Path, max_file_bytes: int = 500_000, excludes: list[str] | None = None) -> Iterable[str]:
    excl = [e.lower().replace("/", "\\") for e in (excludes or [])]
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in CODE_EXTS:
            continue
        if any(part in (".git", "build", "build-vision", "__pycache__", "node_modules", ".venv", "test", "tests") for part in p.parts):
            continue
        ps = str(p).lower()
        if excl and any(e in ps for e in excl):
            continue
        try:
            if 0 < p.stat().st_size <= max_file_bytes:
                yield p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue


def iter_file_texts(path: pathlib.Path) -> Iterable[str]:
    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                for key in ("text", "content", "question_content", "prompt", "code"):
                    val = obj.get(key)
                    if isinstance(val, str) and len(val) > 20:
                        yield val
    else:
        yield path.read_text(encoding="utf-8", errors="ignore")


def iter_leipzig_sentences(lang3: str, size: str = "300K", year: str = "2021") -> Iterable[str]:
    """Download Leipzig Corpora Collection Wikipedia sentences tar.gz (e.g. rus_wikipedia_2021_300K)."""
    url = f"https://downloads.wortschatz-leipzig.de/corpora/{lang3}_wikipedia_{year}_{size}.tar.gz"
    print(f"  [leipzig] downloading {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "StrataPleMaskBuilder/1.0"})
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tmp_path = pathlib.Path(tf.name)
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp_path, "wb") as out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        with tarfile.open(tmp_path, "r:gz") as tar:
            sent_member = next((m for m in tar.getmembers() if m.name.endswith("-sentences.txt")), None)
            if sent_member is None:
                raise RuntimeError(f"No *-sentences.txt inside {url}")
            f = tar.extractfile(sent_member)
            assert f is not None
            batch: list[str] = []
            for raw in f:
                line = raw.decode("utf-8", errors="ignore").rstrip("\r\n")
                tab = line.find("\t")
                tx = line[tab + 1:] if tab >= 0 else line
                if tx:
                    batch.append(tx)
                    if len(batch) >= 20:
                        yield "\n".join(batch)
                        batch.clear()
            if batch:
                yield "\n".join(batch)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def iter_hf_rows(dataset: str, config: str, split: str, column: str, n_batches: int, stride: int = 100, delay_s: float = 0.25) -> Iterable[str]:
    hdr = {"User-Agent": "StrataPleMaskBuilder/1.0"}
    ds_q = urllib.parse.quote(dataset, safe="")
    cfg_q = urllib.parse.quote(config, safe="")
    sp_q = urllib.parse.quote(split, safe="")
    consecutive_err = 0
    for b in range(n_batches):
        off = b * stride
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={ds_q}&config={cfg_q}&split={sp_q}&offset={off}&length=100"
        )
        ok = False
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=hdr)
                with urllib.request.urlopen(req, timeout=25) as r:
                    d = json.loads(r.read().decode("utf-8"))
                rows = d.get("rows", [])
                if not rows:
                    return
                for row in rows:
                    tx = (row.get("row") or {}).get(column) or ""
                    if isinstance(tx, str) and len(tx) > 80:
                        yield tx
                ok = True
                consecutive_err = 0
                break
            except Exception as e:
                wait = 2.0 * (attempt + 1)
                print(f"  [hf {dataset}/{config} off={off}] retry {attempt+1}: {e} (wait {wait:.0f}s)", flush=True)
                time.sleep(wait)
        if not ok:
            consecutive_err += 1
            if consecutive_err >= 3:
                print(f"  [hf {dataset}/{config}] stopping early after repeated errors at batch {b}", flush=True)
                return
        if delay_s > 0:
            time.sleep(delay_s)


def compute_ngram_hashes(ids: np.ndarray, mult: tuple[int, int, int], eos_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to strata::kernels::ngram_rows() 64-bit mixed hashes (2-gram and 3-gram)."""
    if len(ids) < 3:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64)
    t0 = ids[2:].astype(np.uint64)
    p1 = ids[1:-1]
    p2 = ids[:-2]
    cut1 = (p1 < 0) | (p1 == eos_id)
    cut2 = cut1 | (p2 < 0) | (p2 == eos_id)
    c1 = np.where(cut1, eos_id, p1).astype(np.uint64)
    c2 = np.where(cut2, eos_id, p2).astype(np.uint64)
    m0, m1, m2 = np.uint64(mult[0]), np.uint64(mult[1]), np.uint64(mult[2])
    with np.errstate(over="ignore"):
        mix2 = (t0 * m0) ^ (c1 * m1)
        mix3 = mix2 ^ (c2 * m2)
    return mix2, mix3


def select_top_hashes(hashes: np.ndarray, max_keep: int, min_count: int) -> tuple[np.ndarray, float, int]:
    if len(hashes) == 0 or max_keep <= 0:
        return np.empty(0, dtype=np.uint64), 0.0, 0
    uniq, cnts = np.unique(hashes, return_counts=True)
    if min_count > 1:
        keep_mask = cnts >= min_count
        uniq = uniq[keep_mask]
        cnts = cnts[keep_mask]
    if len(uniq) == 0:
        return np.empty(0, dtype=np.uint64), 0.0, 0
    if len(uniq) > max_keep:
        idx = np.argpartition(-cnts, max_keep - 1)[:max_keep]
        uniq = uniq[idx]
        cnts = cnts[idx]
    # Sort descending by frequency so top slices can be exported directly as cache-line bundles
    order = np.argsort(-cnts)
    uniq = uniq[order]
    cnts = cnts[order]
    cov = float(cnts.sum()) / float(len(hashes))
    return uniq, cov, len(uniq)


def write_bundles(out_path: pathlib.Path, top2: np.ndarray, top3: np.ndarray,
                  vocab: tuple[int, ...], offset: tuple[int, ...], n2_cap: int, n3_cap: int) -> tuple[int, int]:
    b2 = top2[:min(len(top2), n2_cap)]
    b3 = top3[:min(len(top3), n3_cap)]
    rows2 = np.empty((len(b2), 8), dtype=np.uint32)
    for h in range(8):
        if len(b2) > 0:
            rows2[:, h] = ((b2 % np.uint64(vocab[h])) + np.uint64(offset[h])).astype(np.uint32)
    rows3 = np.empty((len(b3), 8), dtype=np.uint32)
    for g in range(8):
        h = 8 + g
        if len(b3) > 0:
            rows3[:, g] = ((b3 % np.uint64(vocab[h])) + np.uint64(offset[h])).astype(np.uint32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<8sQQQ", BUNDLE_MAGIC, len(b2), len(b3), 0))
        f.write(rows2.tobytes())
        f.write(rows3.tobytes())
    tmp_path.replace(out_path)
    return len(b2), len(b3)


def write_plemask(out_path: pathlib.Path, n_rows: int, bm_bool: np.ndarray) -> int:
    n_words = (n_rows + 63) // 64
    padded = np.zeros(n_words * 64, dtype=np.bool_)
    padded[:n_rows] = bm_bool[:n_rows]
    n_set = int(padded.sum())
    packed_bytes = np.packbits(padded, bitorder="little")
    assert len(packed_bytes) == n_words * 8
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<8sQQQ", MASK_MAGIC, n_rows, n_set, 0))
        f.write(packed_bytes.tobytes())
    tmp_path.replace(out_path)
    return n_set


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Adaptive PLE language bitmasks (.plemask) for Strata.")
    ap.add_argument("--tokenizer", required=True, type=pathlib.Path, help="Path to Strata pack tokenizer directory")
    ap.add_argument("--model-gguf", type=pathlib.Path, default=None, help="Model shard 1 GGUF (reads exact PLE hash constants)")
    ap.add_argument("--ple-gguf", type=pathlib.Path, default=None, help="PLE shard GGUF (reads exact padded tensor row count)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Output .plemask file path")
    ap.add_argument("--export-script-ban", "--export-cjk-ban", dest="export_script_ban", type=pathlib.Path, default=None,
                    help="Export foreign-script token IDs as uint32[] binary for --script-ban-file")
    ap.add_argument("--allow-langs", default="en", help="Comma-separated allowed languages for --export-script-ban (e.g. en,ru or en,ja)")
    ap.add_argument("--out-bundles", type=pathlib.Path, default=None, help="Optional output .plebundle file for top mix2/mix3 cache-line bundles")
    ap.add_argument("--bundle-2g", type=int, default=500_000, help="Top 2-gram bundles to export (default: 500,000)")
    ap.add_argument("--bundle-3g", type=int, default=250_000, help="Top 3-gram bundles to export (default: 250,000)")
    ap.add_argument("--dir", action="append", default=[], type=pathlib.Path, help="Local code/docs directory to include (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], help="Exclude path substrings when scanning --dir (repeatable)")
    ap.add_argument("--max-dir-tokens", type=int, default=3_000_000, help="Max tokens per --dir source (default: 3,000,000)")
    ap.add_argument("--file", action="append", default=[], type=pathlib.Path, help="Local .txt/.jsonl file to include (repeatable)")
    ap.add_argument("--wiki", action="append", default=[], help="Wikipedia language[:batches[:stride]] via HF datasets-server (e.g. en:40 or ru:45:150)")
    ap.add_argument("--leipzig", action="append", default=[], help="Leipzig Wikipedia corpus lang3[:size[:year]] (e.g. rus:300K:2021, eng:300K:2021)")
    ap.add_argument("--hf", action="append", default=[], help="HF dataset spec dataset:config:split:column:batches[:stride]")
    ap.add_argument("--max-tokens", type=int, default=12_000_000, help="Maximum total tokens to tokenize (default: 12,000,000)")
    ap.add_argument("--budget-2g", type=int, default=2_200_000, help="Max hot unique 2-gram hashes projected to heads 0..7 (default: 2,200,000)")
    ap.add_argument("--budget-3g", type=int, default=1_400_000, help="Max hot unique 3-gram hashes projected to heads 8..15 (default: 1,400,000)")
    ap.add_argument("--min-count-2g", type=int, default=1, help="Minimum corpus count for a 2-gram hash (default: 1)")
    ap.add_argument("--min-count-3g", type=int, default=2, help="Minimum corpus count for a 3-gram hash (default: 2)")
    ap.add_argument("--row-bytes", type=int, default=72, help="Row bytes for RAM estimate reporting (72=IQ4_NL, 136=Q8_0)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.export_script_ban is not None:
        export_script_ban(args.tokenizer, args.export_script_ban, [x for x in args.allow_langs.split(",") if x.strip()])
        if args.out is None:
            return 0
    if args.out is None:
        print("Error: --out is required unless only --export-cjk-ban is used.", file=sys.stderr)
        return 1
    if args.model_gguf is not None:
        mult, vocab, offset, n_rows, eos_id = read_gguf_ple_consts(args.model_gguf)
        print(f"Loaded PLE constants from {args.model_gguf.name}: hash_rows={n_rows:,}, eos={eos_id}", flush=True)
    else:
        mult, vocab, offset = DEFAULT_MULT, DEFAULT_VOCAB, DEFAULT_OFFSET
        n_rows = offset[-1] + vocab[-1]
        eos_id = DEFAULT_EOS_ID
        print(f"Using default Qwen4-35B PLE constants: hash_rows={n_rows:,}, eos={eos_id}", flush=True)

    if args.ple_gguf is not None:
        n_rows = read_ple_gguf_rows(args.ple_gguf)
        print(f"Loaded exact PLE tensor rows from {args.ple_gguf.name}: n_rows={n_rows:,}", flush=True)

    tok = load_tokenizer(args.tokenizer)
    print(f"Tokenizer loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    all_ids: list[int] = []
    tot_tokens = 0
    docs = 0

    def ingest(label: str, texts: Iterable[str], source_cap: int | None = None):
        nonlocal tot_tokens, docs
        start_tok = tot_tokens
        start_doc = docs
        for tx in texts:
            if tot_tokens >= args.max_tokens:
                break
            if source_cap is not None and (tot_tokens - start_tok) >= source_cap:
                break
            ids = tok.encode(tx)
            if ids:
                all_ids.extend(ids)
                all_ids.append(eos_id)
                tot_tokens += len(ids) + 1
                docs += 1
        print(f"  + {label}: {docs - start_doc:,} docs, {tot_tokens - start_tok:,} tokens (total {tot_tokens:,})", flush=True)

    for d in args.dir:
        ingest(f"dir:{d}", iter_dir_texts(d, excludes=args.exclude), source_cap=args.max_dir_tokens)
    for fp in args.file:
        ingest(f"file:{fp.name}", iter_file_texts(fp))
    for spec in args.wiki:
        parts = spec.split(":")
        lang = parts[0]
        nb = int(parts[1]) if len(parts) > 1 else 30
        stride = int(parts[2]) if len(parts) > 2 else 100
        ingest(f"wiki:{lang}", iter_hf_rows("wikimedia/wikipedia", f"20231101.{lang}", "train", "text", nb, stride=stride))
    for spec in args.leipzig:
        parts = spec.split(":")
        lang3 = parts[0]
        sz = parts[1] if len(parts) > 1 else "300K"
        yr = parts[2] if len(parts) > 2 else "2021"
        ingest(f"leipzig:{lang3}_{sz}", iter_leipzig_sentences(lang3, sz, yr))
    for spec in args.hf:
        parts = spec.split(":")
        ds, cfg, sp, col, nb = parts[0], parts[1], parts[2], parts[3], int(parts[4])
        stride = int(parts[5]) if len(parts) > 5 else 100
        ingest(f"hf:{ds}/{cfg}", iter_hf_rows(ds, cfg, sp, col, nb, stride=stride))

    if tot_tokens < 1000:
        print("Error: fewer than 1,000 tokens ingested.", file=sys.stderr)
        return 1

    ids_arr = np.array(all_ids, dtype=np.int64)
    del all_ids

    t1 = time.perf_counter()
    mix2, mix3 = compute_ngram_hashes(ids_arr, mult, eos_id)
    del ids_arr
    top2, cov2, n2 = select_top_hashes(mix2, args.budget_2g, args.min_count_2g)
    top3, cov3, n3 = select_top_hashes(mix3, args.budget_3g, args.min_count_3g)
    del mix2, mix3
    print(
        f"Selected {n2:,} 2-grams (train hit {cov2*100:.1f}%) and {n3:,} 3-grams (train hit {cov3*100:.1f}%) "
        f"in {time.perf_counter() - t1:.2f}s",
        flush=True,
    )

    # Project onto all 16 heads (heads 0..7 = 2-grams, heads 8..15 = 3-grams)
    bm = np.zeros(n_rows, dtype=np.bool_)
    for h in range(8):
        if len(top2) > 0:
            rows_h = (top2 % np.uint64(vocab[h])) + np.uint64(offset[h])
            bm[rows_h] = True
    for h in range(8, 16):
        if len(top3) > 0:
            rows_h = (top3 % np.uint64(vocab[h])) + np.uint64(offset[h])
            bm[rows_h] = True

    n_set = write_plemask(args.out, n_rows, bm)
    est_gib = (n_set * args.row_bytes + (n_rows // 8)) / (1024 ** 3)
    print(
        f"Wrote {args.out}: {n_set:,} / {n_rows:,} rows ({100.0*n_set/n_rows:.2f}% of table), "
        f"est. hot RAM ~{est_gib:.2f} GiB (@{args.row_bytes} B/row), total {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    if args.out_bundles is not None:
        nb2, nb3 = write_bundles(args.out_bundles, top2, top3, vocab, offset, args.bundle_2g, args.bundle_3g)
        bgib = (nb2 + nb3) * 8 * args.row_bytes / (1024 ** 3)
        print(f"Wrote {args.out_bundles}: {nb2:,} 2-gram + {nb3:,} 3-gram cache-line bundles (~{bgib:.2f} GiB in RAM)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
