"""Validate a matched pair of interrupted-run-safe Muse benchmark receipts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from muse_compare import DENSE_SHA, parse
from muse_kl import compare
from muse_practical import COMPACT_SHA, PAGODA_SHA, PELICAN, QSA_SHA, SOURCE, assess, prompts, tasks
from muse_release_check import identity
from muse_release_bench import PI_PROMPT, pi_checks, pi_request

V = 202048
NAMES = ("pagoda", "pelican", "arithmetic_ja", "python")
WEIGHT_SIZES = {"dense": 15686273440, "moe": 15990857600}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unfence(text):
    # Remove only a surrounding Markdown fence. Never repair generated code.
    m = re.fullmatch(r"\s*\x60{3}\w*\s*\n(.*?)\n\s*\x60{3}\s*", text, re.S)
    return (m[1] if m else text).encode("utf8")


def validate_checkpoints(dense, moe, paths):
    a, b = (read(paths / (key + "-integrity.json")) for key in ("dense", "moe"))
    for info, model, name, digest in ((a, dense, "dense", DENSE_SHA), (b, moe, "moe", COMPACT_SHA)):
        check(info["kind"] == name and info["sha256"] == digest and info["source_sha256"] == DENSE_SHA and info["identity"]["size"] == WEIGHT_SIZES[name] and info["identity"] == identity(model), "wrong or changed model " + name)
    check(
        a["routers"] == 0 and a["matched"] is False and b["matched"] is True and b["routers"] == 52 and a["tensors"] == b["tensors"] and a["moe_metadata_sha256"] == b["moe_metadata_sha256"] and len(b["tensors"]) == 731,
        "incomplete reversible conversion",
    )
    return {"dense_sha256": DENSE_SHA, "moe_sha256": COMPACT_SHA, "expert_count": 4, "active_experts": 4, "checked_uniform_routers": 52, "restored_tensors": 731, "all_inverse_tensor_hashes_match": True, "bytes": b["identity"]["size"]}


def inspect_run(folder, tokenizer, source, kind, digest):
    report = read(folder / "result.json")
    info = read(folder / "setup.json")
    log = (folder / "native.log").read_text(encoding="utf8", errors="replace")
    check(report["exit"] == 0 and report["setup"] == info and info["arm"] == kind, "incomplete run")
    check(info["model_sha256"] == digest and info["qsa_sha256"] == QSA_SHA, "runner or QSA mismatch")
    check(read(folder / "requests.json") == json.loads(json.dumps(source)), "prompt mismatch")
    check(sum(map(int, re.findall(r"Muse QSA loaded (\d+) layers", log))) == 13, "not all QSA layers")
    if "pagoda" in source:
        devices = set(re.findall(r"^CUDA (\d+) Muse QSA active at position 2051,", log, flags=re.M))
        check(len(devices) == 2, "QSA pruning not observed on both GPUs")
    check("Julietta top-3" not in log and "Muse direct GGUF read:" in log, "unexpected model path")
    check(len(report["gpu_layers"]) == 2 and all("PCI " + p in log for p in info["pci"].split(",")), "placement evidence")
    protocol = (folder / "output.protocol").read_text(encoding="ascii")
    rows = parse(protocol, list(source.values()), V)
    done = [line.split()[5] for line in protocol.splitlines() if line.startswith("DONE ")]
    check(done == ["stop"] * len(source), "unexpected finish reason")
    result, outputs = {}, {}
    stops = {tokenizer.special_ids["tokenizer.ggml." + name + "_token_id"] for name in ("eos", "eot")}
    for key, row in zip(source, rows):
        tokens = row["tokens"]
        check(1 < len(tokens) < source[key][1] and tokens[-1] in stops and not stops.intersection(tokens[:-1]), "missing clean stop " + key)
        check(read(folder / (key + ".json")) == tokens, "ID mismatch " + key)
        text = tokenizer.decode(tokens[:-1], errors="strict")
        check(text.encode() == (folder / (key + ".txt")).read_bytes(), "response mismatch " + key)
        checks = pi_checks(text) if key == "pi" else assess(key, text)
        check(checks == report["score"][key]["checks"], "wrong score " + key)
        if key == "pi":
            check(checks["nonempty"], "empty proof")
        elif key == "python":
            check(checks.get("tests_passed") == checks.get("tests") == 22, "Python test mismatch")
        elif key == "arithmetic_ja":
            check(checks.get("correct") is True, "arithmetic")
        elif key == "pelican":
            check(checks.get("svg_root") is True, "incomplete SVG")
        elif key == "pagoda":
            check(checks.get("closed_html") and checks.get("script"), "incomplete HTML")
        check(min(row["pp_ms"], row["tg_ms"]) > 0, "invalid time")
        result[key] = dict(
            prompt_tokens=len(source[key][0]),
            max_new=source[key][1],
            output_tokens=len(tokens),
            stop_id=tokens[-1],
            stopped=True,
            checks=checks,
            prompt_ms=row["pp_ms"],
            decode_ms=row["tg_ms"],
            prefill_tps=len(source[key][0]) * 1000 / row["pp_ms"],
            decode_tps=(len(tokens) - 1) * 1000 / row["tg_ms"],
            token_ids_sha256=sha(struct.pack("<%di" % len(tokens), *tokens)),
            raw_utf8_sha256=sha(text.encode()),
        )
        outputs[key] = (tokens, text)
    return info, report["gpu_layers"], result, outputs


def gate(args):
    integrity = validate_checkpoints(args.dense, args.moe, args.results)
    cases = tasks(args.pagoda)
    tk, source = prompts(args.moe, cases)
    limit = read(args.results / "moe" / "requests.json")["pagoda"][1]
    check(type(limit) is int and 8192 <= limit <= 32768, "invalid token limit")
    source["pagoda"] = (source["pagoda"][0], limit)
    source = {k: source[k] for k in NAMES}
    check(len(tk.tokens) == V, "wrong test set")
    a, ga, sa, oa = inspect_run(args.results / "dense", tk, source, "dense", DENSE_SHA)
    b, gb, sb, ob = inspect_run(args.results / "moe", tk, source, "moe", COMPACT_SHA)
    check(len(ga) == len(gb) == 2 and ga == gb, "different layers")
    for key in ("engine_sha256", "pci", "context", "qsa_sha256", "options"):
        check(a[key] == b[key], "mismatch " + key)
    check(a["model_identity"] == identity(args.dense) and b["model_identity"] == identity(args.moe), "weights replaced")
    check(oa == ob, "matched Dense output differs")
    kl = compare(args.results / "dense" / "prompts.f32", args.results / "moe" / "prompts.f32", V, row_names=NAMES)
    check(kl["passed"] and kl["exact_rows"] == len(NAMES) and kl["max_kl"] == 0, "visual-task logits differ")
    short = read(args.ppl)
    check(
        all(short[arm]["vocab"] == V and short[arm]["rows"] == 64 and short[arm]["qsa"] == QSA_SHA and short[arm]["engine_sha256"] == a["engine_sha256"] for arm in ("dense", "moe4"))
        and short["dense"]["text_sha256"] == short["moe4"]["text_sha256"]
        and short["moe4"]["kl_reference_to_model"]["exact_rows"] == 64
        and short["dense"]["ids"] == short["moe4"]["ids"]
        and short["dense"]["perplexity"] == short["moe4"]["perplexity"]
        and short["moe4"]["kl_reference_to_model"]["max_kl"] == 0
        and short["moe4"]["logit_cosine"]["minimum"] == 1
        and math.isfinite(short["dense"]["perplexity"]),
        "independent quality comparison",
    )
    _, problem = pi_request(args.moe)
    first, gpu_a, proof_a, answer_a = inspect_run(args.results / "proof" / "dense", tk, problem, "dense", DENSE_SHA)
    second, gpu_b, proof_b, answer_b = inspect_run(args.results / "proof" / "moe", tk, problem, "moe", COMPACT_SHA)
    for field in ("engine_sha256", "pci", "options", "qsa_sha256"):
        check(first[field] == second[field] == a[field], "different proof setup " + field)
    check(first["model_identity"] == a["model_identity"] and second["model_identity"] == b["model_identity"] and first["context"] == second["context"] and gpu_a == gpu_b == ga, "different proof weights or split")
    check(answer_a == answer_b, "proof ID or text mismatch")
    proof_kl = compare(args.results / "proof" / "dense" / "prompts.f32", args.results / "proof" / "moe" / "prompts.f32", V, row_names=("pi",))
    check(proof_kl["passed"] and proof_kl["max_kl"] == 0, "proof logits differ")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    for key, file in (("pagoda", "pagoda.html"), ("pelican", "pelican.svg")):
        text = ob[key][1]
        (dest / file).write_bytes(unfence(text))
        (dest / (key + "-raw.txt")).write_bytes(text.encode())
    (dest / "pi-proof.txt").write_bytes(answer_b["pi"][1].encode())
    (dest / "python-response.txt").write_bytes(ob["python"][1].encode())
    ids = {k: v[0] for k, v in {**ob, **answer_b}.items()}
    (dest / "generated-ids.json").write_bytes((json.dumps(ids, separators=(",", ":")) + "\n").encode())
    sa["pi"], sb["pi"] = proof_a["pi"], proof_b["pi"]
    result = dict(
        verification=integrity,
        pi_prompt=PI_PROMPT,
        pi_prompt_logits=proof_kl,
        model="Muse-Glimmer 1.5 30B MoE-4 Q4_K",
        source_prompt=SOURCE,
        source_prompt_sha256=PAGODA_SHA,
        pelican_prompt=PELICAN,
        equal_generated_ids=True,
        equal_decoded_text=True,
        prompt_logits=kl,
        gpu_layers=ga,
        python_prompt=cases["python"],
        startup_prompt=cases["arithmetic_ja"],
        total_output_tokens=sum(map(len, ids.values())),
        pi_context=first["context"],
        perplexity_comparison=dict(positions=64, max_kl=short["moe4"]["kl_reference_to_model"]["max_kl"], min_logit_cosine=short["moe4"]["logit_cosine"]["minimum"], passage_sha256=short["dense"]["text_sha256"]),
        runner={k: a[k] for k in ("engine_sha256", "pci", "context", "qsa_sha256", "options")},
        dense=sa,
        moe=sb,
        experimental=True,
        performance_qualified=False,
        matched_external_engine_speedup=None,
        review="pending",
        perplexity_64=short["dense"]["perplexity"],
    )
    (dest / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(dict(arm="moe", scores=sb, kl=kl)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "dense", "moe", "pagoda", "ppl", "output"):
        parser.add_argument(key, type=Path)
    gate(parser.parse_args())
