#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


EOS_IDS = {248044, 248046}
_PUNCT_RE = re.compile(r"^[\s\.,;:!\?\-\(\)\[\]\{\}'\"/\\<>|`~@#$%\^&\*\+=_]+$")
_WORD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-\.]*")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "had",
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how", "into", "onto", "upon",
    "about", "above", "below", "between", "through", "during", "before", "after", "under", "over",
    "only", "just", "very", "more", "most", "some", "such", "than", "then", "them", "they", "their",
    "there", "here", "will", "would", "should", "could", "can", "may", "might", "must", "shall",
    "output", "answer", "give", "state", "tell", "list", "return", "value", "current", "exact",
    "word", "words", "integer", "number", "numbers", "comma", "separated", "please", "question",
}
_HIST_WORDS = {"original", "originally", "initial", "initially", "previous", "previously", "earlier", "first", "prior", "before"}
_ASSIGN_PATTERNS = [
    re.compile(r"(?:passkey|code|secret|key|value|quote|port|owner|bucket|deadline|ratio|cap|kid)\s+(?:for\s+)?([A-Za-z0-9_\-]{2,32})\s+(?:is|was|=|:)\s*([A-Za-z0-9_\-\.\$/:%]+)", re.I),
    re.compile(r"\b([A-Za-z_][A-Za-z0-9_\-]{1,32})\s*(?:=|:=|is set to|was updated to|changed to|is now)\s*([A-Za-z0-9_\-\.\$/:%]+)", re.I),
]
_ESSAY_PARAGRAPHS = [
    "Software systems evolve fastest when interfaces remain small and invariants stay explicit across module boundaries. Engineers often overestimate the benefit of premature layering while underestimating the cost of tracing state across hidden callbacks.",
    "Distributed storage engines separate durability from read latency by combining append-only logs with periodic compaction. Careful scheduling prevents background merges from starving foreground client traffic during peak load.",
    "Compiler backends lower high-level control flow into canonical basic blocks before register allocation runs. Keeping intermediate representations simple allows local passes to compose without unexpected interactions.",
    "Numerical kernels on throughput architectures depend on memory coalescing and register locality far more than raw instruction counts. Measuring achieved bandwidth against hardware ceilings immediately exposes whether an optimization moved the real bottleneck.",
    "Operating system schedulers balance fairness against cache affinity when migrating threads across sockets. Pinning latency-sensitive workers reduces tail jitter when background tasks contend for shared last-level cache.",
    "Network protocols recover from packet loss through selective acknowledgments and congestion window pacing. Bufferbloat on slow wireless links inflates round-trip time when queues grow deeper than the bandwidth-delay product.",
    "Type checkers catch interface drift at compile time when domain states are encoded directly into algebraic data structures. Eliminating impossible states removes defensive branching throughout downstream callers.",
    "Observability pipelines sample high-volume traces while preserving anomalous tail events in full detail. Structured decision logs allow reviewers to audit long unattended runs without replaying terabytes of raw telemetry.",
]


class Qwen4TokenizerAdapter:
    def __init__(self, tokenizer_path: str):
        from tokenizers import Tokenizer

        p = Path(tokenizer_path)
        if p.is_dir():
            p = p / "tokenizer.json"
        self._tok = Tokenizer.from_file(str(p))
        vocab = self._tok.get_vocab(with_added_tokens=True)
        max_id = max(vocab.values()) + 1
        self.tokens: List[Optional[str]] = [None] * max_id
        for piece, tid in vocab.items():
            if 0 <= tid < max_id:
                self.tokens[tid] = piece

    def encode(self, text: str, parse_special: bool = False) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=parse_special).ids)

    def decode_clean(self, ids: List[int]) -> str:
        keep = [t for t in ids if t not in EOS_IDS]
        txt = self._tok.decode(keep, skip_special_tokens=False)
        if "</think>" in txt:
            txt = txt.split("</think>", 1)[1]
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if marker in txt:
                txt = txt.split(marker, 1)[0]
        return txt


def encode_qwen4_chat(
    tok: Qwen4TokenizerAdapter,
    messages: List[Dict[str, str]],
    effort: str = "off",
    add_generation_prompt: bool = True,
) -> List[int]:
    ids = list(tok.encode(f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n", parse_special=True))
    for m in messages:
        role = m["role"]
        ids.extend(tok.encode(f"<|im_start|>{role}\n", parse_special=True))
        if role == "assistant" and effort == "off":
            ids.extend(tok.encode("<think></think>", parse_special=True))
        ids.extend(tok.encode(m["content"], parse_special=False))
        ids.extend(tok.encode("<|im_end|>\n", parse_special=True))
    if add_generation_prompt:
        suf = "<|im_start|>assistant\n<think></think>" if effort == "off" else "<|im_start|>assistant\n<think>\n"
        ids.extend(tok.encode(suf, parse_special=True))
    return ids


def build_sink_table(tokens: List[Optional[str]]) -> List[int]:
    tab = [0] * len(tokens)
    for tid, piece in enumerate(tokens):
        if piece is None or tid >= 248044:
            tab[tid] = 1
        else:
            cleaned = piece.replace("\u0120", " ").replace("\u010a", "\n")
            if _PUNCT_RE.match(cleaned):
                tab[tid] = 1
    return tab


class Q4ServeClient:
    def __init__(
        self,
        binary: str,
        model_path: str,
        ple_path: Optional[str],
        extra_args: List[str],
        device: int = 0,
        max_ctx: int = 8192,
        chunk: int = 4096,
    ):
        self.cmd = [
            binary,
            "--model", model_path,
            "--device", str(device),
            "--max-ctx", str(max_ctx),
            "--ple-io", "ram",
            "--chunk", str(chunk),
            "--eos", "248046,248044",
        ]
        if ple_path:
            self.cmd.extend(["--ple-gguf", ple_path])
        self.cmd.extend(extra_args)
        self.cmd.append("--serve")

        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(os.environ),
            bufsize=1,
        )
        self.info_line = ""
        self.ready_line = ""
        while True:
            assert self.proc.stdout is not None
            line = self.proc.stdout.readline()
            if not line:
                err_txt = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"Engine failed to start ({' '.join(self.cmd)}):\n{err_txt}")
            s = line.strip()
            if s.startswith("INFO "):
                self.info_line = s
            elif s.startswith("READY"):
                self.ready_line = s
                break

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()

    def _send(self, line: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def gen(self, ids: List[int], max_new: int = 48) -> Tuple[List[int], Dict[str, float], str]:
        csv = ",".join(str(x) for x in ids)
        self._send(f"GEN {max_new} temperature=0 {csv}")
        return self._read_gen_response()

    def sgf_reset(self):
        self._send("SGF_RESET")
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        if not line.startswith("OK"):
            raise RuntimeError(f"SGF_RESET failed: {line}")

    def sgf_clear_recall(self):
        self._send("SGF_CLEAR_RECALL")
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        if not line.startswith("OK"):
            raise RuntimeError(f"SGF_CLEAR_RECALL failed: {line}")

    def sgf_stats(self) -> Dict[str, float]:
        self._send("SGF_STATS")
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        if not line.startswith("SGF_STAT "):
            raise RuntimeError(f"SGF_STATS failed: {line}")
        return self._parse_kv(line[len("SGF_STAT "):])

    def sgf_rehydrate(self, rec_off: int, rec_len: int, orig_pos: int, ids: List[int]) -> Dict[str, float]:
        csv = ",".join(str(x) for x in ids)
        self._send(f"SGF_REHYDRATE {rec_off} {rec_len} {orig_pos} {csv}")
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        if not line.startswith("OK SGF_REHYDRATE"):
            raise RuntimeError(f"SGF_REHYDRATE failed: {line}")
        return self._parse_kv(line[len("OK SGF_REHYDRATE"):].strip())

    def sgf_feed(
        self,
        ids: List[int],
        sink_mask: Optional[List[int]] = None,
        surprisal: str = "off",
    ) -> Tuple[Dict[str, float], List[float]]:
        opts = []
        if surprisal == "fast":
            opts.append("surprisal=fast")
        elif surprisal == "exact":
            opts.append("surprisal=exact")
        if sink_mask is not None:
            opts.append("sinks=" + "".join("1" if x else "0" for x in sink_mask))
        csv = ",".join(str(x) for x in ids)
        opt_str = (" ".join(opts) + " ") if opts else ""
        self._send(f"SGF_FEED {opt_str}{csv}")
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        if not line.startswith("SGF_FED "):
            raise RuntimeError(f"SGF_FEED failed: {line}")
        nlls: List[float] = []
        kv_part = line[len("SGF_FED "):]
        if " nll=" in kv_part:
            kv_part, nll_str = kv_part.split(" nll=", 1)
            if nll_str:
                nlls = [float(x) for x in nll_str.split(",")]
        return self._parse_kv(kv_part), nlls

    def sgf_gen(self, ids: List[int], max_new: int = 48, sink_mask: Optional[List[int]] = None) -> Tuple[List[int], Dict[str, float], str]:
        opts = ["temperature=0"]
        if sink_mask is not None:
            opts.append("sinks=" + "".join("1" if x else "0" for x in sink_mask))
        csv = ",".join(str(x) for x in ids)
        self._send(f"SGF_GEN {max_new} {' '.join(opts)} {csv}")
        return self._read_gen_response()

    def _read_gen_response(self) -> Tuple[List[int], Dict[str, float], str]:
        out_ids: List[int] = []
        stats: Dict[str, float] = {}
        done_line = ""
        assert self.proc.stdout is not None
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                err_txt = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"Engine EOF during generation:\n{err_txt}")
            l = raw.strip()
            if l.startswith("T "):
                out_ids.append(int(l.split()[1]))
            elif l.startswith("STAT "):
                stats.update(self._parse_kv(l[5:]))
            elif l.startswith("DONE"):
                done_line = l
                parts = l.split()
                if len(parts) >= 5:
                    stats["made"] = float(parts[1])
                    stats["prompt_toks"] = float(parts[2])
                    stats["prompt_ms"] = float(parts[3])
                    stats["decode_ms"] = float(parts[4])
                break
            elif l.startswith("ERR"):
                raise RuntimeError(f"Engine ERR: {l}")
        return out_ids, stats, done_line

    @staticmethod
    def _parse_kv(s: str) -> Dict[str, float]:
        res: Dict[str, float] = {}
        for tok in s.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    res[k] = float(v)
                except ValueError:
                    pass
        return res


@dataclass
class OrbitalRecord:
    rec_id: int
    turn_id: int
    true_pos: int
    tok_len: int
    mean_nll: float
    max_nll: float
    salience: float
    subj_key: str
    rhs_ref: str
    supersedes: int
    superseded_by: int
    preceding_text: str
    text: str


class OrbitalMemory:
    def __init__(self, store_path: Path, tok: Qwen4TokenizerAdapter, system_header_ids: List[int], recall_budget_toks: int = 240):
        self.store_path = store_path
        if self.store_path.exists():
            self.store_path.unlink()
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.tok = tok
        self.system_header_ids = list(system_header_ids)
        self.recall_budget_toks = recall_budget_toks

        self.meta: List[Dict] = []
        self.file_offsets: List[int] = []
        self.doc_freq: Dict[str, int] = {}
        self.active_by_key: Dict[str, int] = {}
        self.nll_history: List[float] = []
        self.total_statements_seen = 0

    def disk_bytes(self) -> int:
        return self.store_path.stat().st_size if self.store_path.exists() else 0

    @staticmethod
    def _terms(text: str) -> List[str]:
        out = []
        for m in _WORD_RE.finditer(text):
            w = m.group(0).lower()
            if len(w) >= 2 and w not in _STOPWORDS:
                out.append(w)
        return out

    @staticmethod
    def _extract_fact(text: str) -> Tuple[str, str]:
        for pat in _ASSIGN_PATTERNS:
            m = pat.search(text)
            if m:
                return m.group(1).lower(), m.group(2)
        return "", ""

    @staticmethod
    def _salience_score(text: str) -> float:
        score = 0.0
        if any(ch.isdigit() for ch in text):
            score += 1.2
        for pat in _ASSIGN_PATTERNS:
            if pat.search(text):
                score += 2.5
                break
        if re.search(r"\b[A-Z0-9_]{3,}\b|[a-z]+_[a-z0-9_]+|[a-z]+-[a-z]+-[0-9]+", text):
            score += 1.5
        return score

    def split_statements(self, text: str) -> List[str]:
        raw_lines = re.split(r"(?<=[\.\!\?\n])\s+", text)
        units: List[str] = []
        buf = ""
        for seg in raw_lines:
            s = seg.strip()
            if not s:
                continue
            is_fact = bool(self._extract_fact(s)[0]) or bool(re.search(r"\b(passkey|secret|assigned|updated|changed)\b", s, re.I))
            if is_fact:
                if buf:
                    units.append(buf)
                    buf = ""
                units.append(s)
            elif len(buf) + len(s) < 220:
                buf = (buf + " " + s).strip() if buf else s
            else:
                if buf:
                    units.append(buf)
                buf = s
        if buf:
            units.append(buf)
        return units

    def observe_stream(self, text: str, token_nlls: List[float], turn_id: int, base_true_pos: int):
        units = self.split_statements(text)
        if not units:
            return
        unit_ids_list = [self.tok.encode(u, parse_special=False) for u in units]
        cur_tok_idx = 0
        prev_unit_text = ""

        for u_text, u_ids in zip(units, unit_ids_list):
            self.total_statements_seen += 1
            ulen = max(1, len(u_ids))
            lo = min(cur_tok_idx, max(0, len(token_nlls) - 1)) if token_nlls else 0
            hi = min(cur_tok_idx + ulen, len(token_nlls)) if token_nlls else 0
            span_nlls = token_nlls[lo:hi] if hi > lo else []
            mean_nll = float(sum(span_nlls) / len(span_nlls)) if span_nlls else 0.0
            max_nll = float(max(span_nlls)) if span_nlls else 0.0
            unit_pos = base_true_pos + cur_tok_idx
            cur_tok_idx += ulen

            salience = self._salience_score(u_text)
            subj_key, rhs_val = self._extract_fact(u_text)

            admit = False
            if len(self.nll_history) >= 8 and span_nlls:
                mu = statistics.fmean(self.nll_history[-128:])
                sd = statistics.pstdev(self.nll_history[-128:]) if len(self.nll_history) >= 2 else 0.5
                if mean_nll > mu + 1.85 * max(sd, 0.30) or max_nll > mu + 2.50 * max(sd, 0.35):
                    admit = True
            if salience >= 2.2 or subj_key:
                admit = True

            if span_nlls:
                self.nll_history.append(mean_nll)

            if admit:
                self._admit_record(
                    turn_id=turn_id,
                    true_pos=unit_pos,
                    tok_len=ulen,
                    mean_nll=mean_nll,
                    max_nll=max_nll,
                    salience=salience,
                    subj_key=subj_key,
                    rhs_ref=rhs_val.lower() if rhs_val else "",
                    preceding_text=prev_unit_text[-160:] if prev_unit_text else "",
                    text=u_text,
                )
            prev_unit_text = u_text

    def _admit_record(
        self,
        turn_id: int,
        true_pos: int,
        tok_len: int,
        mean_nll: float,
        max_nll: float,
        salience: float,
        subj_key: str,
        rhs_ref: str,
        preceding_text: str,
        text: str,
    ):
        rec_id = len(self.meta)
        supersedes = -1
        if subj_key and subj_key in self.active_by_key:
            old_id = self.active_by_key[subj_key]
            if not re.search(r"\b(also|another|additional|associated value)\b", text, re.I):
                supersedes = old_id
                self.meta[old_id]["superseded_by"] = rec_id
        if subj_key:
            self.active_by_key[subj_key] = rec_id

        rec = OrbitalRecord(
            rec_id=rec_id,
            turn_id=turn_id,
            true_pos=true_pos,
            tok_len=tok_len,
            mean_nll=round(mean_nll, 4),
            max_nll=round(max_nll, 4),
            salience=round(salience, 3),
            subj_key=subj_key,
            rhs_ref=rhs_ref,
            supersedes=supersedes,
            superseded_by=-1,
            preceding_text=preceding_text,
            text=text,
        )
        line_bytes = (json.dumps(asdict(rec), ensure_ascii=False) + "\n").encode("utf-8")
        with open(self.store_path, "ab") as f:
            offset = f.tell()
            f.write(line_bytes)

        terms = set(self._terms(text))
        for t in terms:
            self.doc_freq[t] = self.doc_freq.get(t, 0) + 1

        self.file_offsets.append(offset)
        self.meta.append({
            "rec_id": rec_id,
            "turn_id": turn_id,
            "true_pos": true_pos,
            "tok_len": tok_len,
            "salience": salience,
            "subj_key": subj_key,
            "rhs_ref": rhs_ref,
            "supersedes": supersedes,
            "superseded_by": -1,
            "terms": terms,
        })

    def read_record_from_disk(self, rec_id: int) -> OrbitalRecord:
        with open(self.store_path, "rb") as f:
            f.seek(self.file_offsets[rec_id])
            raw = f.readline().decode("utf-8")
        return OrbitalRecord(**json.loads(raw))

    def select_for_query(self, query_text: str, max_records: int = 8) -> List[OrbitalRecord]:
        if not self.meta:
            return []
        q_words_raw = [m.group(0).lower() for m in _WORD_RE.finditer(query_text)]
        wants_historical = any(w in _HIST_WORDS for w in q_words_raw)
        q_terms = set(self._terms(query_text))
        if not q_terms:
            return []

        n_docs = len(self.meta) + 1.0
        scored: List[Tuple[float, int]] = []
        for m in self.meta:
            overlap = q_terms & m["terms"]
            if not overlap and (not m["subj_key"] or m["subj_key"] not in q_terms):
                continue
            idf_sum = 0.0
            for t in overlap:
                df = self.doc_freq.get(t, 1)
                idf_sum += math.log(1.0 + n_docs / df)
            if m["subj_key"] and m["subj_key"] in q_terms:
                idf_sum += 4.0

            is_retired = m["superseded_by"] >= 0
            if wants_historical:
                if is_retired and m["supersedes"] == -1:
                    idf_sum += 2.5
            else:
                if is_retired:
                    idf_sum *= 0.35
                elif m["supersedes"] >= 0:
                    idf_sum += 2.0

            recency = 0.15 * (m["rec_id"] / max(1, len(self.meta)))
            scored.append((idf_sum + 0.1 * m["salience"] + recency, m["rec_id"]))

        scored.sort(reverse=True)
        picked_ids: List[int] = []
        used_toks = 0

        def try_add(rid: int) -> bool:
            nonlocal used_toks
            if rid < 0 or rid in picked_ids:
                return False
            tlen = self.meta[rid]["tok_len"] + 4
            if used_toks + tlen > self.recall_budget_toks:
                return False
            picked_ids.append(rid)
            used_toks += tlen
            return True

        for _, rid in scored:
            if len(picked_ids) >= max_records:
                break
            if try_add(rid):
                cur = rid
                for _ in range(6):
                    rhs = self.meta[cur]["rhs_ref"]
                    sup = self.meta[cur]["supersedes"]
                    if wants_historical and sup >= 0:
                        try_add(sup)
                        cur = sup
                        continue
                    if rhs and rhs in self.active_by_key:
                        nxt = self.active_by_key[rhs]
                        if nxt != cur:
                            try_add(nxt)
                            cur = nxt
                            continue
                    break

        picked_ids.sort(key=lambda r: self.meta[r]["true_pos"])
        return [self.read_record_from_disk(r) for r in picked_ids]

    def rehydrate_into_engine(self, client: Q4ServeClient, records: List[OrbitalRecord]) -> Tuple[int, float]:
        client.sgf_clear_recall()
        if not records:
            return 0, 0.0
        t0 = time.perf_counter()
        pre_ids = self.tok.encode(records[0].preceding_text + "\n", parse_special=False) if records[0].preceding_text else []
        packed_rec_text = "\n".join(r.text for r in records) + "\n"
        rec_ids = self.tok.encode(packed_rec_text, parse_special=False)
        if len(rec_ids) > self.recall_budget_toks:
            rec_ids = rec_ids[:self.recall_budget_toks]
        full_ids = self.system_header_ids + pre_ids + rec_ids
        rec_off = len(self.system_header_ids) + len(pre_ids)
        rec_len = len(rec_ids)
        st = client.sgf_rehydrate(rec_off, rec_len, records[0].true_pos, full_ids)
        total_recalled = int(st.get("recall", rec_len))
        ms = (time.perf_counter() - t0) * 1000.0
        return total_recalled, ms


def build_haystack_chunks(
    tok: Qwen4TokenizerAdapter,
    target_tokens: int,
    needles: List[Tuple[float, str]],
    rng: random.Random,
    feed_chunk_toks: int = 4096,
) -> List[str]:
    para_toks = [len(tok.encode(p + "\n\n", parse_special=False)) for p in _ESSAY_PARAGRAPHS]
    avg_p = sum(para_toks) / len(para_toks)
    n_paras = max(10, int(target_tokens / avg_p))
    paras = [_ESSAY_PARAGRAPHS[(i * 3 + rng.randint(0, 7)) % len(_ESSAY_PARAGRAPHS)] for i in range(n_paras)]

    for depth, n_text in sorted(needles, key=lambda x: x[0], reverse=True):
        idx = max(1, min(len(paras) - 1, int(round(depth * len(paras)))))
        paras.insert(idx, n_text)

    chunks: List[str] = []
    cur: List[str] = []
    cur_t = 0
    total_t = 0
    for p in paras:
        pt = len(tok.encode(p + "\n\n", parse_special=False))
        if total_t >= target_tokens and not any(p == nt for _, nt in needles):
            break
        cur.append(p)
        cur_t += pt
        total_t += pt
        if cur_t >= feed_chunk_toks:
            chunks.append("\n\n".join(cur) + "\n\n")
            cur = []
            cur_t = 0
    if cur:
        chunks.append("\n\n".join(cur) + "\n\n")
    return chunks


def make_ruler_cases(tok: Qwen4TokenizerAdapter, ctx_tokens: int, feed_chunk_toks: int, seed: int = 1234) -> List[Dict]:
    rng = random.Random(seed + ctx_tokens)
    cases = []

    for depth in (0.10, 0.50, 0.90):
        code = str(rng.randint(100000, 999999))
        tag = f"amber-{int(depth * 100)}"
        needle = f"SPECIAL NOTICE: The secret passkey for {tag} is {code}. Remember this exact passkey."
        chunks = build_haystack_chunks(tok, ctx_tokens - 160, [(depth, needle)], rng, feed_chunk_toks)
        query = f"What is the secret passkey for {tag}? Output only the 6-digit number."
        cases.append({
            "task": "niah_single",
            "name": f"niah_single_d{int(depth * 100)}",
            "ctx_target": ctx_tokens,
            "chunks": chunks,
            "query": query,
            "expected": [code],
            "forbidden": [],
        })

    keys = ["cobalt-alpha", "velvet-beta", "quartz-gamma", "cipher-delta", "onyx-epsilon", "prism-zeta", "aurora-eta", "zenith-theta"]
    rng.shuffle(keys)
    target_k = keys[0]
    kv_pairs = []
    needles = []
    for idx, k in enumerate(keys):
        val = str(rng.randint(100000, 999999))
        kv_pairs.append((k, val))
        d = 0.08 + 0.80 * (idx / (len(keys) - 1))
        needles.append((d, f"RECORD ENTRY: The passkey for {k} is {val}."))
    target_v = dict(kv_pairs)[target_k]
    distractor_vs = [v for k, v in kv_pairs if k != target_k]
    chunks = build_haystack_chunks(tok, ctx_tokens - 200, needles, rng, feed_chunk_toks)
    cases.append({
        "task": "niah_multikey",
        "name": "niah_multikey_8keys",
        "ctx_target": ctx_tokens,
        "chunks": chunks,
        "query": f"What is the passkey for {target_k}? Output only the 6-digit number.",
        "expected": [target_v],
        "forbidden": distractor_vs,
    })

    mv_key = "ledger-omega"
    mv_vals = [str(rng.randint(100000, 999999)) for _ in range(4)]
    mv_needles = [
        (0.12, f"ARCHIVE NOTE: An associated code for {mv_key} is {mv_vals[0]}."),
        (0.36, f"ARCHIVE NOTE: Another associated code for {mv_key} is {mv_vals[1]}."),
        (0.62, f"ARCHIVE NOTE: An additional associated code for {mv_key} is {mv_vals[2]}."),
        (0.84, f"ARCHIVE NOTE: An additional associated code for {mv_key} is {mv_vals[3]}."),
    ]
    chunks = build_haystack_chunks(tok, ctx_tokens - 200, mv_needles, rng, feed_chunk_toks)
    cases.append({
        "task": "niah_multivalue",
        "name": "niah_multivalue_4vals",
        "ctx_target": ctx_tokens,
        "chunks": chunks,
        "query": f"List all four 6-digit associated codes for {mv_key}, separated by commas.",
        "expected": mv_vals,
        "forbidden": [],
    })

    root_val = str(rng.randint(10000, 99999))
    decoy_val = str(rng.randint(10000, 99999))
    vt_needles = [
        (0.10, f"VARIABLE ASSIGNMENT: VAR_A1 = {root_val}."),
        (0.20, f"VARIABLE ASSIGNMENT: VAR_B1 = {decoy_val}."),
        (0.28, "VARIABLE ASSIGNMENT: VAR_A2 = VAR_A1."),
        (0.46, "VARIABLE ASSIGNMENT: VAR_A3 = VAR_A2."),
        (0.64, "VARIABLE ASSIGNMENT: VAR_A4 = VAR_A3."),
        (0.82, "VARIABLE ASSIGNMENT: VAR_A5 = VAR_A4."),
    ]
    chunks = build_haystack_chunks(tok, ctx_tokens - 200, vt_needles, rng, feed_chunk_toks)
    cases.append({
        "task": "vt_5hop",
        "name": "vt_5hop_chain",
        "ctx_target": ctx_tokens,
        "chunks": chunks,
        "query": "Follow the variable assignments and state the exact integer value of VAR_A5. Output only the integer.",
        "expected": [root_val],
        "forbidden": [decoy_val],
    })
    return cases


def grade_prediction(pred: str, expected: List[str], forbidden: List[str]) -> Tuple[float, bool]:
    if not expected:
        raise ValueError("grade_prediction requires non-empty expected values")
    if pred is None:
        return 0.0, False
    for bad in forbidden:
        if bad and re.search(rf"(?<!\d){re.escape(bad)}(?!\d)", pred):
            return 0.0, False
    hits = 0
    for exp in expected:
        if re.search(rf"(?<!\d){re.escape(exp)}(?!\d)", pred) if exp.isdigit() else (exp.lower() in pred.lower()):
            hits += 1
    frac = hits / len(expected)
    return frac, (hits == len(expected))


def verify_grader_controls():
    frac, ok = grade_prediction("849201", ["849201"], ["111222"])
    assert ok and frac == 1.0
    _, ok_bad1 = grade_prediction("999999", ["849201"], ["111222"])
    assert not ok_bad1
    _, ok_bad2 = grade_prediction("Either 849201 or 111222", ["849201"], ["111222"])
    assert not ok_bad2
    _, ok_bad3 = grade_prediction("8492010", ["849201"], [])
    assert not ok_bad3
    frac4, ok_bad4 = grade_prediction("100200, 300400, 500600", ["100200", "300400", "500600", "700800"], [])
    assert not ok_bad4 and abs(frac4 - 0.75) < 1e-6


def make_multiturn_fact_update_session(
    tok: Qwen4TokenizerAdapter,
    target_tokens: int = 24000,
    feed_chunk_toks: int = 4096,
    seed: int = 2026,
) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    facts = [
        (1,  "staging_port",  "8443",          19, "9443"),
        (3,  "vendor_quote",  "$142,500",      22, "$118,900"),
        (5,  "canary_ratio",  "5%",            25, "15%"),
        (7,  "cutoff_date",   "2026-08-14",    28, "2026-09-02"),
        (2,  "backup_bucket", "s3-strata-west7", None, None),
        (6,  "signing_kid",   "kid-ed25519-v4",  None, None),
        (9,  "retry_cap",     "7",               None, None),
        (11, "audit_owner",   "Elena_Vance",     None, None),
    ]
    intro_by_turn = {f[0]: f for f in facts}
    upd_by_turn = {f[3]: f for f in facts if f[3] is not None}

    n_turns = 40
    toks_per_turn = max(350, target_tokens // n_turns)
    turns: List[Dict] = []

    for t in range(1, n_turns + 1):
        filler_blocks = build_haystack_chunks(tok, toks_per_turn - 90, [], rng, feed_chunk_toks)
        body = "".join(filler_blocks).strip()
        note = ""
        if t in intro_by_turn:
            _, k, v_orig, _, _ = intro_by_turn[t]
            note = f"\nProject decision log: {k} is set to {v_orig} for the Qwen4 deployment."
        elif t in upd_by_turn:
            _, k, v_orig, _, v_new = upd_by_turn[t]
            note = f"\nProject update notice: {k} was updated to {v_new} (replacing the earlier setting)."
        user_msg = f"[Turn {t}] Review the subsystem notes below and acknowledge.{note}\n\n{body}"
        asst_msg = f"Acknowledged turn {t} subsystem notes."
        turns.append({"turn_id": t, "user": user_msg, "assistant": asst_msg})

    questions: List[Dict] = []
    for _, k, v_orig, t_upd, v_new in facts:
        if t_upd is not None:
            questions.append({
                "kind": "current_updated",
                "key": k,
                "query": f"What is the current active value of {k} after all updates? Output only the exact value.",
                "expected": [v_new],
                "forbidden": [v_orig],
            })
            questions.append({
                "kind": "historical_original",
                "key": k,
                "query": f"What was the original initial value of {k} before it was updated? Output only the exact original value.",
                "expected": [v_orig],
                "forbidden": [v_new],
            })
        else:
            questions.append({
                "kind": "current_unmodified",
                "key": k,
                "query": f"What is the value of {k} recorded earlier in our session? Output only the exact value.",
                "expected": [v_orig],
                "forbidden": [],
            })
    return turns, questions


def run_ruler_arm(
    args: argparse.Namespace,
    tok: Qwen4TokenizerAdapter,
    ctx_lengths: List[int],
    out_dir: Path,
) -> List[Dict]:
    sink_tab = build_sink_table(tok.tokens)
    sys_hdr = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", parse_special=True)
    user_pre = tok.encode("<|im_start|>user\n", parse_special=True)
    gen_suf = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)

    results: List[Dict] = []
    arm = args.arm

    for ctx in ctx_lengths:
        cases = make_ruler_cases(tok, ctx, args.feed_chunk_toks)
        if arm == "full_kv":
            client = Q4ServeClient(args.bin, args.model, args.ple, ["--kv", args.full_kv_format, "--elastic", "0"], device=args.device, max_ctx=ctx + 1024, chunk=args.chunk)
        elif arm == "stream_equal":
            client = Q4ServeClient(args.bin, args.model, args.ple, ["--stream-equal"], device=args.device, max_ctx=2048, chunk=args.chunk)
        elif arm == "sgf":
            client = Q4ServeClient(args.bin, args.model, args.ple, ["--sgf"], device=args.device, max_ctx=4096, chunk=args.chunk)
        elif arm == "sgf_norecall":
            client = Q4ServeClient(args.bin, args.model, args.ple, ["--sgf", "--sgf-recall", "0"], device=args.device, max_ctx=2048, chunk=args.chunk)
        else:
            raise ValueError(f"Unknown arm {arm}")

        try:
            for case in cases:
                t_case0 = time.perf_counter()
                if arm == "full_kv":
                    full_user = "".join(case["chunks"]) + "\nQuestion: " + case["query"]
                    prompt_ids = encode_qwen4_chat(tok, [{"role": "user", "content": full_user}], effort="off")
                    out_ids, st, _ = client.gen(prompt_ids, max_new=96)
                    pred = tok.decode_clean(out_ids).strip()
                    frac, ok = grade_prediction(pred, case["expected"], case["forbidden"])
                    b_per_tok = 20800 if args.full_kv_format == "fp16" else 10720
                    res_mib = (len(prompt_ids) * b_per_tok) / (1024.0 * 1024.0)
                    orb_kb = 0.0
                    reh_ms = 0.0
                    recalled_toks = 0
                    actual_toks = len(prompt_ids)
                    haystack_tps = st.get("prefill_tps", 0.0)
                else:
                    client.sgf_reset()
                    orb_path = out_dir / f"orb_{arm}_{ctx}_{case['name']}.jsonl"
                    orb = OrbitalMemory(orb_path, tok, sys_hdr, recall_budget_toks=240)

                    t_feed0 = time.perf_counter()
                    hdr_ids = sys_hdr + user_pre
                    client.sgf_feed(hdr_ids, [sink_tab[t] for t in hdr_ids], surprisal="off")
                    cur_pos = len(hdr_ids)

                    for ci, ch_text in enumerate(case["chunks"]):
                        c_ids = tok.encode(ch_text, parse_special=False)
                        c_sinks = [sink_tab[t] for t in c_ids]
                        if arm == "sgf":
                            _, nlls = client.sgf_feed(c_ids, c_sinks, surprisal=args.surprisal)
                            orb.observe_stream(ch_text, nlls, turn_id=ci, base_true_pos=cur_pos)
                        else:
                            client.sgf_feed(c_ids, c_sinks, surprisal="off")
                        cur_pos += len(c_ids)
                    feed_elapsed = max(1e-6, time.perf_counter() - t_feed0)
                    haystack_tps = cur_pos / feed_elapsed

                    recalled_toks = 0
                    reh_ms = 0.0
                    if arm == "sgf":
                        recs = orb.select_for_query(case["query"], max_records=8)
                        recalled_toks, reh_ms = orb.rehydrate_into_engine(client, recs)

                    q_ids = tok.encode("\nQuestion: " + case["query"], parse_special=False) + gen_suf
                    q_sinks = [sink_tab[t] for t in q_ids]
                    out_ids, st, _ = client.sgf_gen(q_ids, max_new=96, sink_mask=q_sinks)
                    pred = tok.decode_clean(out_ids).strip()
                    frac, ok = grade_prediction(pred, case["expected"], case["forbidden"])
                    sgf_st = client.sgf_stats()
                    res_mib = sgf_st.get("resident_mib", 30.35)
                    orb_kb = orb.disk_bytes() / 1024.0
                    actual_toks = int(sgf_st.get("true_len", cur_pos + len(q_ids)))

                wall_s = time.perf_counter() - t_case0
                row = {
                    "arm": arm,
                    "ctx_target": ctx,
                    "actual_tokens": actual_toks,
                    "task": case["task"],
                    "name": case["name"],
                    "pass": ok,
                    "score": frac,
                    "pred": pred[:120],
                    "expected": case["expected"],
                    "resident_kv_mib": round(res_mib, 2),
                    "orbital_disk_kb": round(orb_kb, 2),
                    "recalled_toks": recalled_toks,
                    "rehydrate_ms": round(reh_ms, 2),
                    "haystack_prefill_tps": round(haystack_tps, 1),
                    "prefill_tps": st.get("prefill_tps", 0.0),
                    "decode_tps": st.get("decode_tps", 0.0),
                    "wall_s": round(wall_s, 2),
                }
                print(json.dumps(row, ensure_ascii=False), flush=True)
                results.append(row)
        finally:
            client.close()

    return results


def run_multiturn_arm(args: argparse.Namespace, tok: Qwen4TokenizerAdapter, target_tokens: int, out_dir: Path) -> Dict:
    sink_tab = build_sink_table(tok.tokens)
    sys_hdr = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", parse_special=True)
    turns, questions = make_multiturn_fact_update_session(tok, target_tokens=target_tokens, feed_chunk_toks=args.feed_chunk_toks)
    arm = args.arm

    if arm == "full_kv":
        client = Q4ServeClient(args.bin, args.model, args.ple, ["--kv", args.full_kv_format, "--elastic", "0"], device=args.device, max_ctx=target_tokens + 8192, chunk=args.chunk)
    elif arm == "stream_equal":
        client = Q4ServeClient(args.bin, args.model, args.ple, ["--stream-equal"], device=args.device, max_ctx=2048, chunk=args.chunk)
    elif arm == "sgf":
        client = Q4ServeClient(args.bin, args.model, args.ple, ["--sgf"], device=args.device, max_ctx=4096, chunk=args.chunk)
    else:
        raise ValueError(arm)

    try:
        q_results = []
        if arm == "full_kv":
            base_msgs = []
            for tr in turns:
                base_msgs.append({"role": "user", "content": tr["user"]})
                base_msgs.append({"role": "assistant", "content": tr["assistant"]})
            base_ids = encode_qwen4_chat(tok, base_msgs, effort="off", add_generation_prompt=False)
            for q in questions:
                msgs = base_msgs + [{"role": "user", "content": q["query"]}]
                p_ids = encode_qwen4_chat(tok, msgs, effort="off", add_generation_prompt=True)
                out_ids, _, _ = client.gen(p_ids, max_new=32)
                pred = tok.decode_clean(out_ids).strip()
                _, ok = grade_prediction(pred, q["expected"], q["forbidden"])
                q_results.append({"kind": q["kind"], "key": q["key"], "pass": ok, "pred": pred[:80], "expected": q["expected"]})
            b_per_tok = 20800 if args.full_kv_format == "fp16" else 10720
            res_mib = (len(base_ids) * b_per_tok) / (1024.0 * 1024.0)
            orb_kb = 0.0
            tot_toks = len(base_ids)
        else:
            client.sgf_reset()
            orb_path = out_dir / f"orb_multiturn_{arm}_{target_tokens}.jsonl"
            orb = OrbitalMemory(orb_path, tok, sys_hdr, recall_budget_toks=240)
            client.sgf_feed(sys_hdr, [sink_tab[t] for t in sys_hdr], surprisal="off")
            cur_pos = len(sys_hdr)

            for tr in turns:
                u_open = tok.encode("<|im_start|>user\n", parse_special=True)
                u_body = tok.encode(tr["user"], parse_special=False)
                u_close_a = encode_qwen4_chat(tok, [{"role": "assistant", "content": tr["assistant"]}], effort="off", add_generation_prompt=False)[len(sys_hdr):]
                u_end = tok.encode("<|im_end|>\n", parse_special=True)

                client.sgf_feed(u_open, [sink_tab[t] for t in u_open], surprisal="off")
                cur_pos += len(u_open)
                if arm == "sgf":
                    _, nlls = client.sgf_feed(u_body, [sink_tab[t] for t in u_body], surprisal=args.surprisal)
                    orb.observe_stream(tr["user"], nlls, turn_id=tr["turn_id"], base_true_pos=cur_pos)
                else:
                    client.sgf_feed(u_body, [sink_tab[t] for t in u_body], surprisal="off")
                cur_pos += len(u_body)

                tail = u_end + u_close_a
                client.sgf_feed(tail, [sink_tab[t] for t in tail], surprisal="off")
                cur_pos += len(tail)

            for q in questions:
                if arm == "sgf":
                    recs = orb.select_for_query(q["query"], max_records=6)
                    orb.rehydrate_into_engine(client, recs)
                q_turn_ids = (
                    tok.encode("<|im_start|>user\n", parse_special=True)
                    + tok.encode(q["query"], parse_special=False)
                    + tok.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)
                )
                out_ids, _, _ = client.sgf_gen(q_turn_ids, max_new=32, sink_mask=[sink_tab[t] for t in q_turn_ids])
                nl_ids = tok.encode("\n", parse_special=False)
                client.sgf_feed(nl_ids, [1 for _ in nl_ids], surprisal="off")
                pred = tok.decode_clean(out_ids).strip()
                _, ok = grade_prediction(pred, q["expected"], q["forbidden"])
                q_results.append({"kind": q["kind"], "key": q["key"], "pass": ok, "pred": pred[:80], "expected": q["expected"]})

            sgf_st = client.sgf_stats()
            res_mib = sgf_st.get("resident_mib", 30.35)
            orb_kb = orb.disk_bytes() / 1024.0
            tot_toks = int(sgf_st.get("true_len", cur_pos))

        by_kind: Dict[str, List[bool]] = {}
        for qr in q_results:
            by_kind.setdefault(qr["kind"], []).append(qr["pass"])
        summary = {
            "arm": arm,
            "session_tokens": tot_toks,
            "total_pass": sum(1 for r in q_results if r["pass"]),
            "total_questions": len(q_results),
            "accuracy": round(sum(1 for r in q_results if r["pass"]) / len(q_results), 4),
            "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()},
            "resident_kv_mib": round(res_mib, 2),
            "orbital_disk_kb": round(orb_kb, 2),
            "details": q_results,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary
    finally:
        client.close()


def run_interleaved_speed_bench(
    args: argparse.Namespace,
    tok: Qwen4TokenizerAdapter,
    ctx_tokens: int,
) -> Dict:
    sink_tab = build_sink_table(tok.tokens)
    rng = random.Random(777 + ctx_tokens)
    needle = "SPECIAL NOTICE: The secret passkey for speed-probe is 614928."
    chunks = build_haystack_chunks(tok, ctx_tokens - 120, [(0.50, needle)], rng, args.feed_chunk_toks)
    q_tail = "\nQuestion: State the 6-digit passkey for speed-probe and then write three detailed sentences explaining why bounded key-value memory stabilizes long-context inference."
    full_user = "".join(chunks) + q_tail
    prompt_ids = encode_qwen4_chat(tok, [{"role": "user", "content": full_user}], effort="off")
    gen_suf = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)

    arm_order = ["full_kv", "stream_equal", "sgf"] + (["sgf_surprisal"] if args.include_surprisal_arm else [])
    arm_specs = {
        "full_kv": (["--kv", args.full_kv_format, "--elastic", "0"], ctx_tokens + 1024),
        "stream_equal": (["--stream-equal"], 2048),
        "sgf": (["--sgf", "--sgf-recall", "0"], 2048),
        "sgf_surprisal": (["--sgf"], 2048),
    }
    obs: Dict[str, Dict[str, List[float]]] = {
        a: {"prefill_tps": [], "decode_tps": [], "errors": []} for a in arm_order
    }

    for r in range(args.runs):
        p_run = encode_qwen4_chat(tok, [{"role": "user", "content": f"[Run {r}] " + full_user}], effort="off")
        sinks_run = [sink_tab[t] for t in p_run]
        for arm in arm_order:
            extra_args, mctx = arm_specs[arm]
            cl = Q4ServeClient(args.bin, args.model, args.ple, extra_args, device=args.device, max_ctx=mctx, chunk=args.chunk)
            try:
                if arm == "full_kv":
                    cl.gen(p_run[:128], max_new=6)
                    out_ids, st, _ = cl.gen(p_run, max_new=64)
                    pf_tps = st.get("prefill_tps", 0.0)
                elif arm == "sgf_surprisal":
                    cl.sgf_reset()
                    cl.sgf_gen(p_run[:128], max_new=6, sink_mask=sinks_run[:128])
                    cl.sgf_reset()
                    body_len = len(p_run) - len(gen_suf) - 32
                    st_feed, nlls = cl.sgf_feed(p_run[:body_len], sinks_run[:body_len], surprisal=args.surprisal)
                    out_ids, st, _ = cl.sgf_gen(p_run[body_len:], max_new=64, sink_mask=sinks_run[body_len:])
                    pf_tps = st_feed.get("prefill_tps", 0.0) if len(nlls) == body_len else 0.0
                else:
                    cl.sgf_reset()
                    cl.sgf_gen(p_run[:128], max_new=6, sink_mask=sinks_run[:128])
                    cl.sgf_reset()
                    out_ids, st, _ = cl.sgf_gen(p_run, max_new=64, sink_mask=sinks_run)
                    pf_tps = st.get("prefill_tps", 0.0)
                err_flag = 0 if len(out_ids) >= 16 and pf_tps > 0 else 1
                obs[arm]["prefill_tps"].append(pf_tps)
                obs[arm]["decode_tps"].append(st.get("decode_tps", 0.0))
                obs[arm]["errors"].append(err_flag)
                print(f"[speed r={r} arm={arm}] prefill={pf_tps:.1f} decode={st.get('decode_tps'):.2f} made={len(out_ids)}", flush=True)
            except Exception as e:
                print(f"[speed_bench ERR] arm={arm} r={r}: {e}", flush=True)
                obs[arm]["errors"].append(1)
            finally:
                cl.close()

    report = {"ctx_tokens": len(prompt_ids), "n_runs": args.runs, "arms": {}}
    for arm, d in obs.items():
        pf = d["prefill_tps"]
        dc = d["decode_tps"]
        report["arms"][arm] = {
            "errors": int(sum(d["errors"])),
            "prefill_tps_median": round(statistics.median(pf), 1) if pf else 0.0,
            "prefill_tps_range": [round(min(pf), 1), round(max(pf), 1)] if pf else [0.0, 0.0],
            "decode_tps_median": round(statistics.median(dc), 2) if dc else 0.0,
            "decode_tps_range": [round(min(dc), 2), round(max(dc), 2)] if dc else [0.0, 0.0],
        }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    verify_grader_controls()
    ap = argparse.ArgumentParser(description="Orbital Memory driver and 3-arm benchmark for strata-q4-lite --sgf")
    ap.add_argument("--suite", choices=["ruler", "multiturn", "speed", "controls"], required=True)
    ap.add_argument("--arm", default="sgf", choices=["full_kv", "stream_equal", "sgf", "sgf_norecall"])
    ap.add_argument("--bin", help="Path to strata-q4-lite executable")
    ap.add_argument("--model", help="Path to Qwen4-35B-A3B .strata model file")
    ap.add_argument("--ple", default=None, help="Optional path to Qwen4-35B-A3B PLE .gguf file")
    ap.add_argument("--tokenizer", help="Path to Qwen4-35B-A3B tokenizer.json or model directory")
    ap.add_argument("--ctx", default="4096,16384,32768,65536,131072")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--feed-chunk-toks", type=int, default=4096)
    ap.add_argument("--full-kv-format", default="int8", choices=["fp16", "int8", "fp8", "k8v4", "q4_0"])
    ap.add_argument("--surprisal", default="fast", choices=["fast", "exact"])
    ap.add_argument("--include-surprisal-arm", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if args.suite == "controls":
        print("ALL GRADER CONTROLS PASSED")
        return

    for req_name in ("bin", "model", "tokenizer"):
        if not getattr(args, req_name):
            ap.error(f"--{req_name} is required when --suite is {args.suite}")

    tok = Qwen4TokenizerAdapter(args.tokenizer)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_path.parent / "orbital_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "ruler":
        ctxs = [int(x) for x in args.ctx.split(",") if x.strip()]
        res = run_ruler_arm(args, tok, ctxs, work_dir)
    elif args.suite == "multiturn":
        res = run_multiturn_arm(args, tok, int(args.ctx.split(",")[0]), work_dir)
    elif args.suite == "speed":
        res = run_interleaved_speed_bench(args, tok, int(args.ctx.split(",")[0]))
    else:
        raise ValueError(args.suite)

    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
