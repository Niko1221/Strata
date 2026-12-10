"""Engine-level Language Guard (Logit Bias Table Generator) for Qwen4-35B-A3B.

Classifies all 248,320 tokens in the Qwen4 GGUF vocabulary to suppress Traditional/Simplified
Chinese leakage and unwanted English code-switching directly inside Strata's GPU sampling
kernel (`Verifier::set_logit_bias` / `--logit-bias-file` / `--serve logit_bias=...`).

Profiles:
  - ja_code_friendly (default): hard-blocks non-JIS CJK (Traditional/Simplified-only Hanzi)
    and Chinese-exclusive multi-char words; applies mild penalty to non-technical English
    prose words while keeping ASCII code/math/identifiers intact.
  - ja_balanced: stronger suppression of non-JIS CJK, Chinese punctuation/words, and English
    prose words.
  - ja_strict: hard-blocks non-JIS CJK and Chinese-exclusive tokens, strongly penalizes
    multi-letter English words (for pure Japanese prose).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import struct
import sys
from typing import Any

import numpy as np

LOGGER = logging.getLogger("qwen4_lang_guard")

# GPT-2 byte-to-unicode inverse table (used by Qwen/GPT-2 BPE GGUF tokenizers).
def _build_gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DEC = _build_gpt2_byte_decoder()


def decode_bpe_token(raw_tok: str) -> str:
    """Decode a GPT-2 BPE GGUF token string into UTF-8 text."""
    try:
        raw_bytes = bytes(_GPT2_BYTE_DEC[ch] for ch in raw_tok if ch in _GPT2_BYTE_DEC)
        if len(raw_bytes) == len(raw_tok):
            return raw_bytes.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return raw_tok


def load_gguf_vocab(gguf_path: Path) -> list[str]:
    """Read `tokenizer.ggml.tokens` directly from a GGUF header without loading weights."""
    def read_str(f: Any) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_val(f: Any, t: int) -> None:
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            f.seek(sizes[t], 1)
        elif t == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et == 8:
                for _ in range(cnt):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
            else:
                f.seek(sizes[et] * cnt, 1)

    with open(gguf_path, "rb") as f:
        magic, _ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        for _ in range(nkv):
            key = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.ggml.tokens" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et != 8:
                    raise ValueError(f"Unexpected token array element type: {et}")
                return [read_str(f) for _ in range(cnt)]
            skip_val(f, vt)
    raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")


def is_cjk_ideograph(ch: str) -> bool:
    """True if ch is a CJK Unified Ideograph or Compatibility Ideograph."""
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
    )


def is_jis_kanji(ch: str) -> bool:
    """True if CJK ideograph exists in cp932 (JIS X 0208 / Japanese standard kanji)."""
    try:
        ch.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def is_kana(ch: str) -> bool:
    """True if Hiragana or Katakana."""
    cp = ord(ch)
    return (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF65 <= cp <= 0xFF9F)


# High-frequency Traditional/Simplified Chinese-exclusive function words and collocations
# that frequently leak into Qwen Japanese output even when individual chars exist in JIS.
CHINESE_LEAK_WORDS: set[str] = {
    "什麼", "什么", "這麼", "这么", "那麼", "那么", "怎麼", "怎么", "為什麼", "为什么",
    "我們", "我们", "你們", "你们", "他們", "他们", "她們", "她们", "它們", "它们",
    "這個", "这个", "那個", "那个", "這些", "这些", "那些", "一個", "一个", "兩個", "两个",
    "沒有", "没有", "不會", "不会", "可以", "應該", "应该", "已經", "已经", "因為", "因为",
    "所以", "但是", "雖然", "虽然", "如果", "還是", "还是", "或者", "而且", "並且", "并且",
    "這樣", "这样", "那樣", "那样", "這裡", "这里", "那裡", "那里", "哪裡", "哪里",
    "現在", "现在", "時候", "时候", "問題", "问题", "解決", "解决", "結果", "结果",
    "系統", "系统", "程式", "程序", "資料", "數據", "数据", "檔案", "文件", "模型",
    "訓練", "训练", "推理", "輸出", "输出", "輸入", "输入", "參數", "参数", "計算", "计算",
    "架構", "架构", "網絡", "网络", "網路", "進行", "进行", "通過", "通过", "透過",
    "關於", "关于", "對於", "对于", "根據", "根据", "需要", "使用", "提供", "包括",
    "開始", "开始", "結束", "结束", "完成", "處理", "处理", "執行", "执行", "運行", "运行",
    "測試", "测试", "驗證", "验证", "優化", "优化", "設計", "设计", "開發", "开发",
    "實現", "实现", "功能", "錯誤", "错误", "異常", "异常", "警告", "資訊", "信息",
    "請", "謝謝", "谢谢", "您好", "你好", "嗎", "吗", "呢", "吧", "啊", "呀", "哦",
    "的話", "的话", "來說", "来说", "就是", "不是", "都是", "也是", "只是", "還是",
    "覺得", "觉得", "認為", "认为", "知道", "了解", "希望", "嘗試", "尝试", "幫助", "帮助",
    "簡單", "简单", "複雜", "复杂", "重要", "主要", "基本", "具體", "具体", "詳細", "详细",
    "實際", "实际", "直接", "完全", "特別", "特别", "非常", "比較", "比较", "更加",
    "其實", "其实", "當然", "当然", "確實", "确实", "顯然", "显然", "總之", "总之",
    "首先", "其次", "最後", "最后", "另外", "此外", "同時", "同时", "因此", "然而",
    "顯示", "显示", "說明", "说明", "解釋", "解释", "描述", "介紹", "介绍", "總結", "总结",
}

# Common Traditional/Simplified characters that exist in JIS X 0208 Level 2 (rare in modern JP)
# or are overwhelmingly Chinese-only in LLM outputs.
TRAD_SIMP_SINGLE_PENALTY_CHARS: set[str] = set(
    "這為說個們與對會過來沒讓從經進還樣點關實際問題結果體學習發開發開關電腦網路資料檔案程式訊號"
    "這為說個們與對會來沒讓從經進還樣點關實問結體學發電網資檔訊"
    "麼嗎呢吧咱啥誰哪裡裏兒這那們個為與對會過沒讓從經進還樣點關實際題結體學發電網資檔訊"
    "为说个们与对会过没让从经进还样点关实际问题结果体学发电脑网络资料档案程序讯号么吗啥谁"
)

# Common English prose words (space-prefixed lowercase/titlecase) that cause English code-switching
# in Japanese answers, while leaving code tokens (snake_case, camelCase, ALLCAPS, punctuation) alone.
EN_PROSE_STOPWORDS: set[str] = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from",
    "they", "say", "her", "she", "will", "would", "there", "their", "what", "about", "which",
    "when", "make", "can", "like", "time", "just", "him", "know", "take", "people", "into",
    "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
    "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "day", "most", "however", "therefore", "moreover", "furthermore",
    "although", "though", "because", "since", "while", "whereas", "actually", "basically",
    "specifically", "generally", "essentially", "importantly", "additionally", "finally",
    "summary", "conclusion", "explanation", "example", "examples", "note", "please", "here",
    "below", "above", "following", "let", "lets", "sure", "certainly", "of", "in", "to",
    "is", "are", "was", "were", "be", "been", "being", "has", "had", "do", "does", "did",
    "should", "might", "must", "need", "needs", "used", "using", "based", "between", "through",
    "during", "before", "without", "within", "under", "again", "further", "once", "very",
}

PROFILES: dict[str, dict[str, float]] = {
    "ja_code_friendly": {
        "non_jis_cjk": -100.0,       # Hard ban (-inf in Strata)
        "zh_leak_word": -12.0,       # Strong suppression of Chinese multi-char collocations
        "zh_trad_simp_char": -7.0,   # Suppress Traditional/Simplified-heavy Hanzi
        "zh_punct": -8.0,            # Suppress Chinese-only punctuation / Bopomofo
        "en_prose_word": -2.5,       # Mildly discourage English prose code-switching
        "en_general_word": 0.0,      # Keep technical/code English words free
    },
    "ja_balanced": {
        "non_jis_cjk": -100.0,
        "zh_leak_word": -18.0,
        "zh_trad_simp_char": -10.0,
        "zh_punct": -12.0,
        "en_prose_word": -5.0,
        "en_general_word": -1.5,
    },
    "ja_strict": {
        "non_jis_cjk": -100.0,
        "zh_leak_word": -100.0,
        "zh_trad_simp_char": -14.0,
        "zh_punct": -100.0,
        "en_prose_word": -10.0,
        "en_general_word": -5.0,
    },
}

_RE_EN_WORD = re.compile(r"^ [A-Za-z]{2,18}$")
_RE_SPECIAL = re.compile(r"^<\|.*\|>$|^<think>$|^</think>$|^<tool_call>$|^</tool_call>$")


def build_bias_vector(
    vocab: list[str], profile_name: str
) -> tuple[np.ndarray, dict[str, int]]:
    """Build float32[len(vocab)] logit bias vector and category stats."""
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {list(PROFILES)}")
    cfg = PROFILES[profile_name]
    bias = np.zeros(len(vocab), dtype=np.float32)
    stats: dict[str, int] = {
        "total_vocab": len(vocab),
        "non_jis_cjk": 0,
        "zh_leak_word": 0,
        "zh_trad_simp_char": 0,
        "zh_punct": 0,
        "en_prose_word": 0,
        "en_general_word": 0,
        "protected_special_or_kana": 0,
    }

    for tid, raw in enumerate(vocab):
        if _RE_SPECIAL.match(raw):
            stats["protected_special_or_kana"] += 1
            continue
        text = decode_bpe_token(raw)
        if not text:
            continue

        # Never penalize tokens containing Hiragana/Katakana unless they also carry non-JIS CJK.
        has_kana = any(is_kana(ch) for ch in text)
        cjk_chars = [ch for ch in text if is_cjk_ideograph(ch)]

        # 1. Non-JIS CJK (Traditional / Simplified Hanzi absent from Japanese cp932)
        if any(not is_jis_kanji(ch) for ch in cjk_chars):
            bias[tid] = cfg["non_jis_cjk"]
            stats["non_jis_cjk"] += 1
            continue

        # 2. Bopomofo / Zhuyin (U+3100..U+312F)
        if any(0x3100 <= ord(ch) <= 0x312F for ch in text):
            bias[tid] = cfg["zh_punct"]
            stats["zh_punct"] += 1
            continue

        if has_kana:
            stats["protected_special_or_kana"] += 1
            continue

        # 3. Chinese-exclusive multi-character words
        stripped = text.strip()
        if stripped in CHINESE_LEAK_WORDS:
            bias[tid] = cfg["zh_leak_word"]
            stats["zh_leak_word"] += 1
            continue

        # 4. Traditional/Simplified-heavy single/multi-char tokens
        if cjk_chars and any(ch in TRAD_SIMP_SINGLE_PENALTY_CHARS for ch in cjk_chars):
            # Penalize only if all CJK chars in token are in the set or token is multi-char Chinese-style
            if len(stripped) == 1 or all(ch in TRAD_SIMP_SINGLE_PENALTY_CHARS for ch in cjk_chars):
                bias[tid] = cfg["zh_trad_simp_char"]
                stats["zh_trad_simp_char"] += 1
                continue

        # 5. English prose code-switching control (space-prefixed plain English words)
        if _RE_EN_WORD.match(text):
            low = text.strip().lower()
            if low in EN_PROSE_STOPWORDS:
                if cfg["en_prose_word"] != 0.0:
                    bias[tid] = cfg["en_prose_word"]
                    stats["en_prose_word"] += 1
            elif cfg["en_general_word"] != 0.0:
                # Only penalize lowercase prose words; preserve TitleCase/ALLCAPS identifiers
                if text[1:].islower() and len(low) >= 4:
                    bias[tid] = cfg["en_general_word"]
                    stats["en_general_word"] += 1

    return bias, stats


def save_outputs(bias: np.ndarray, stats: dict[str, int], out_prefix: Path, profile: str) -> None:
    """Write binary float32 table (.f32), Strata serve protocol string (.txt), and JSON stats."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # 1. Binary float32[n_vocab] for engine --logit-bias-file (maps -100.0 -> -inf at load)
    bin_path = out_prefix.with_suffix(".f32")
    bias.astype("<f4").tofile(bin_path)

    # 2. Strata native serve protocol format: id:value,id:value
    nz = np.nonzero(bias != 0.0)[0]
    parts = [f"{int(i)}:{int(bias[i]) if bias[i] == -100.0 else round(float(bias[i]), 2)}" for i in nz]
    proto_path = out_prefix.with_suffix(".bias.txt")
    proto_path.write_text(",".join(parts), encoding="utf-8")

    # 3. OpenAI API logit_bias JSON dict (for direct API/server injection)
    meta_path = out_prefix.with_suffix(".stats.json")
    stats_out = dict(stats)
    stats_out["profile"] = profile
    stats_out["nonzero_entries"] = int(len(nz))
    stats_out["bin_path"] = str(bin_path)
    stats_out["proto_path"] = str(proto_path)
    meta_path.write_text(json.dumps(stats_out, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info(
        "Wrote profile=%s: nonzero=%d / %d (non_jis=%d, zh_word=%d, zh_char=%d, en_prose=%d) -> %s",
        profile,
        len(nz),
        len(bias),
        stats["non_jis_cjk"],
        stats["zh_leak_word"],
        stats["zh_trad_simp_char"],
        stats["en_prose_word"],
        bin_path,
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description="Build Qwen4 engine-level Japanese Language Guard tables.")
    ap.add_argument("--gguf", required=True, help="Source Qwen4 GGUF file")
    ap.add_argument("--out-dir", required=True, help="Output directory for bias tables")
    ap.add_argument(
        "--profiles",
        default="ja_code_friendly,ja_balanced,ja_strict",
        help="Comma-separated profiles to generate",
    )
    args = ap.parse_args()
    vocab = load_gguf_vocab(Path(args.gguf))
    out_dir = Path(args.out_dir)
    for prof in [p.strip() for p in args.profiles.split(",") if p.strip()]:
        bias, stats = build_bias_vector(vocab, prof)
        save_outputs(bias, stats, out_dir / f"qwen4_lang_guard_{prof}", prof)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
