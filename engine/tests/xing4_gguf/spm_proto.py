"""Prototype: SentencePiece BPE (model_type=2), checked against the real sentencepiece oracle."""
import heapq
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "terminal" / "tools"))
from gguf_reader import GGUFFile


class Spm:
    def __init__(self, tokens, scores, types):
        self.tokens = list(tokens)
        self.scores = list(scores)
        self.types = list(types)
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.unk = self.ids.get("<_unk>", 0)
        self.user = {t for i, t in enumerate(self.tokens) if self.types[i] == 4}
        self.max_user = max((len(t) for t in self.user), default=1)
        self.byte = {}
        for i, t in enumerate(self.tokens):
            if self.types[i] == 6 and t.startswith("<0x") and t.endswith(">") and len(t) == 6:
                self.byte[int(t[3:5], 16)] = i

    def norm(self, text):
        if not text:
            return ""
        return "\u2581" + text.replace(" ", "\u2581")

    def symbols(self, text):
        out = []
        i = 0
        n = len(text)
        while i < n:
            best = None
            for L in range(min(self.max_user, n - i), 0, -1):
                c = text[i:i + L]
                if c in self.user:
                    best = c
                    break
            if best is not None:
                out.append([best, True])
                i += len(best)
            else:
                out.append([text[i], False])
                i += 1
        return out

    def bpe(self, text):
        syms = self.symbols(text)
        n = len(syms)
        if n == 0:
            return []
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        alive = [True] * n
        heap = []

        def push(left, right):
            if left < 0 or right < 0 or syms[left][1] or syms[right][1]:
                return
            piece = syms[left][0] + syms[right][0]
            i = self.ids.get(piece)
            if i is None or i == self.unk:
                return
            heapq.heappush(heap, (-self.scores[i], left, right, syms[left][0], syms[right][0]))

        for i in range(n - 1):
            push(i, i + 1)
        while heap:
            _, left, right, lp, rp = heapq.heappop(heap)
            if (not alive[left] or not alive[right] or nxt[left] != right or prv[right] != left or
                    syms[left][0] != lp or syms[right][0] != rp):
                continue
            piece = syms[left][0] + syms[right][0]
            if piece not in self.ids:
                continue
            syms[left][0] = piece
            alive[right] = False
            nxt[left] = nxt[right]
            if nxt[right] >= 0:
                prv[nxt[right]] = left
            push(prv[left], left)
            push(left, nxt[left])
        return [s[0] for s, a in zip(syms, alive) if a]

    def encode(self, text):
        out = []
        for p in self.bpe(self.norm(text)):
            i = self.ids.get(p)
            if i is not None:
                out.append(i)
            else:
                for b in p.encode("utf-8"):
                    out.append(self.byte[b])
        return out


def main():
    import sentencepiece as spm
    path = "/data/Xing4.0-29B-A4B-GGUF/xing4_0-29b-q6_k.gguf"
    md = GGUFFile(pathlib.Path(path)).metadata
    ours = Spm(md["tokenizer.ggml.tokens"], md["tokenizer.ggml.scores"], md["tokenizer.ggml.token_type"])
    ref = spm.SentencePieceProcessor()
    ref.Load("/data/Xing4.0-29B-A4B/tokenizer.model")
    texts = [
        "", " ", "  Hello   world  ", "Hello world", "hello world", "123", "abc123", "中文abc",
        "第一行\n第二行", "a\tb", "你好，世界！", "<_user>hi", "def foo(x):", "привет",
        "日本語テスト", "😀", "𠀀", "a  b", "\n\n", "\t\t", "Hello, world!", "👨\u200d👩\u200d👧\u200d👦",
        "a\u0301", "The quick brown fox jumps over the lazy dog.",
        "用户说：请把 /data/models 下的文件列出来。", "x" * 200, "▁", "__", "___", "4",
    ]
    bad = 0
    for t in texts:
        a = ours.encode(t)
        b = ref.encode(t, out_type=int)
        ok = a == b
        print(("ok  " if ok else "FAIL"), repr(t)[:70], a[:12], b[:12])
        if not ok and len(t) < 30:
            pieces = ours.bpe(ours.norm(t))
            print("   pieces", [(p, ours.ids.get(p)) for p in pieces])
        bad += not ok
    print("bad", bad, "of", len(texts))

    import random
    rng = random.Random(20261217)
    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _\n\t.,:;!?()[]{}<>/\\'\"")
    alphabet += list("你好世界中文文件下的用户说请把列出来第一行第二行日本語テストпривет")
    alphabet += ["😀", "𠀀", "\u0301", "👨", "\u200d", "▁", "，", "！"]
    bad2 = 0
    for _ in range(2000):
        n = rng.randint(0, 40)
        s = "".join(rng.choice(alphabet) for _ in range(n))
        if ours.encode(s) != ref.encode(s, out_type=int):
            bad2 += 1
            if bad2 < 4:
                print("STRESS FAIL", repr(s), ours.encode(s)[:20], ref.encode(s, out_type=int)[:20])
    print("stress bad", bad2, "of 2000")


if __name__ == "__main__":
    main()
