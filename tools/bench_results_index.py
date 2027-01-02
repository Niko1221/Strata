#!/usr/bin/env python3
"""Index page for docs/bench-results/:  docs/bench-results/README.md

    python tools/bench_results_index.py            write the index
    python tools/bench_results_index.py --check    fail when the index is out of date (a new result folder must be listed)
    python tools/bench_results_index.py --validate-evidence PATH  validate one strata-perf-evidence v1 JSON file

One row per result folder: its date (from the folder name), its own title (the first heading of its README or of its first
Markdown file), and how many files it holds.  When a result folder includes a companion `evidence.json`
(`format: "strata-perf-evidence"`, `schema_version: 1`), it is validated fail-closed and indexed in a dedicated
experiments and negative-results table.  Standard library only.
"""
import argparse
import datetime
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import doc_pages  # noqa: E402

ROOT = doc_pages.ROOT
RESULTS = os.path.join(ROOT, "docs", "bench-results")
OUT = os.path.join(RESULTS, "README.md")

EVIDENCE_FILENAME = "evidence.json"
EVIDENCE_FORMAT = "strata-perf-evidence"
EVIDENCE_SCHEMA_VERSION = 1
REQUIRED_SECTIONS = (
    "hypothesis",
    "environment",
    "model_artifact",
    "execution_config",
    "workload_and_numerics",
    "measurements",
    "conclusion",
    "retest_triggers",
)
ALLOWED_TOP_KEYS = frozenset({"format", "schema_version", "id", "recorded_at", "missing", "extensions", *REQUIRED_SECTIONS})
CHANGE_CLASSES = frozenset({"provider_op", "memory_placement", "scheduling", "numerical", "kernel_perf", "negative_control", "other"})
CODE_DISPOSITIONS = frozenset({"merged", "draft_pr", "closed_not_merged", "reverted", "flag_only_in_existing_build"})
VERDICTS = frozenset({
    "positive_gain",
    "negative_slowdown",
    "no_measurable_gain",
    "inconclusive",
    "path_not_reached",
    "correctness_failed",
    "contract_rejected",
})
SPEED_VERDICTS = frozenset({"positive_gain", "negative_slowdown", "no_measurable_gain"})
NON_MERGE_VERDICTS = frozenset({"negative_slowdown", "no_measurable_gain", "correctness_failed", "contract_rejected"})
RUN_STATUSES = frozenset({"completed", "truncated", "failed", "skipped"})
MEMORY_KINDS = frozenset({"dedicated", "shared"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
TIER_LABEL_RE = re.compile(r"\btier[- ]?[12]\b", re.I)
PRIVATE_PATH_RE = re.compile(r"(?:^|[\s'\"(=])(?:/(?:Users|home|root|mnt)/|[A-Za-z]:[/\\]Users[/\\])")
PRIVATE_IP_RE = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")


def _nonempty_str(val):
    return isinstance(val, str) and bool(val.strip())


def _finite_number(val):
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _safe_rel_path(val):
    if not _nonempty_str(val):
        return False
    if val.startswith("/") or val.startswith("\\") or re.match(r"^[A-Za-z]:", val):
        return False
    return ".." not in val.replace("\\", "/").split("/")


def _escape_cell(text):
    return re.sub(r"\s+", " ", str(text).replace("|", "/")).strip()


def _check_values(obj, missing, pointer="", *, check_missing=True):
    if isinstance(obj, bool) or isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float at {pointer or '/'}")
        return
    if isinstance(obj, str):
        if "\u2014" in obj:
            raise ValueError(f"forbidden em-dash (U+2014) at {pointer or '/'}")
        if TIER_LABEL_RE.search(obj):
            raise ValueError(f"forbidden numbered tier label at {pointer or '/'}")
        if PRIVATE_PATH_RE.search(obj) or PRIVATE_IP_RE.search(obj):
            raise ValueError(f"private local path or private IP leaked at {pointer or '/'}")
        return
    if obj is None:
        if check_missing and not _nonempty_str(missing.get(pointer)):
            raise ValueError(f"null value at {pointer} requires a non-empty reason in missing")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            seg = str(k).replace("~", "~0").replace("/", "~1")
            _check_values(v, missing, f"{pointer}/{seg}", check_missing=check_missing)
        return
    if isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_values(v, missing, f"{pointer}/{idx}", check_missing=check_missing)


def validate_evidence(doc, *, source="<memory>", base_dir=None):
    """Validate a strata-perf-evidence v1 record fail-closed and return an index summary."""
    if not isinstance(doc, dict):
        raise ValueError(f"{source}: top-level JSON must be an object")
    unknown = sorted(set(doc) - ALLOWED_TOP_KEYS)
    if unknown:
        raise ValueError(f"{source}: unknown top-level keys {unknown} (move extras under extensions)")
    if doc.get("format") != EVIDENCE_FORMAT:
        raise ValueError(f"{source}: format must be {EVIDENCE_FORMAT!r}")
    sv = doc.get("schema_version")
    if type(sv) is not int or sv != EVIDENCE_SCHEMA_VERSION:
        raise ValueError(f"{source}: unsupported schema_version {sv!r} (expected {EVIDENCE_SCHEMA_VERSION})")
    if not _nonempty_str(doc.get("id")):
        raise ValueError(f"{source}: id must be a non-empty string")
    rec_at = doc.get("recorded_at")
    if not _nonempty_str(rec_at) or not UTC_ISO_RE.match(rec_at):
        raise ValueError(f"{source}: recorded_at must be a UTC ISO-8601 timestamp ending in Z")
    try:
        datetime.datetime.fromisoformat(rec_at[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError(f"{source}: invalid recorded_at calendar timestamp {rec_at!r}") from exc
    missing = doc.get("missing")
    if not isinstance(missing, dict) or any(not _nonempty_str(k) or not k.startswith("/") or not _nonempty_str(v)
                                            for k, v in missing.items()):
        raise ValueError(f"{source}: missing must map JSON Pointers to non-empty reason strings")
    _check_values(missing, missing, "/missing", check_missing=False)
    _check_values(doc["id"], missing, "/id", check_missing=False)
    if "extensions" in doc and not isinstance(doc["extensions"], dict):
        raise ValueError(f"{source}: extensions must be an object when present")

    for section in REQUIRED_SECTIONS:
        if section not in doc:
            raise ValueError(f"{source}: missing required section {section!r}")
        _check_values(doc[section], missing, f"/{section}", check_missing=True)
    if "extensions" in doc:
        _check_values(doc["extensions"], missing, "/extensions", check_missing=False)

    hyp = doc["hypothesis"]
    if not isinstance(hyp, dict) or not _nonempty_str(hyp.get("title")):
        raise ValueError(f"{source}: hypothesis.title must be a non-empty string")
    if hyp.get("change_class") not in CHANGE_CLASSES:
        raise ValueError(f"{source}: hypothesis.change_class must be one of {sorted(CHANGE_CLASSES)}")
    subjects = hyp.get("subjects")
    if not isinstance(subjects, list) or not subjects or any(not _nonempty_str(s) for s in subjects):
        raise ValueError(f"{source}: hypothesis.subjects must be a non-empty list of strings")
    if hyp.get("code_disposition") not in CODE_DISPOSITIONS:
        raise ValueError(f"{source}: hypothesis.code_disposition must be one of {sorted(CODE_DISPOSITIONS)}")
    for arm_name in ("baseline", "candidate"):
        arm = hyp.get(arm_name)
        if not isinstance(arm, dict) or not isinstance(arm.get("flags"), list) or not isinstance(arm.get("env"), dict):
            raise ValueError(f"{source}: hypothesis.{arm_name} must be an object with flags list and env object")
        if "git_commit" not in arm or "binary_sha256" not in arm:
            raise ValueError(f"{source}: hypothesis.{arm_name} must declare git_commit and binary_sha256 keys (null allowed only with missing reason)")
        commit = arm["git_commit"]
        if commit is not None and (not isinstance(commit, str) or not GIT_SHA_RE.match(commit)):
            raise ValueError(f"{source}: hypothesis.{arm_name}.git_commit must be 7-40 lowercase hex or null")
        sha = arm["binary_sha256"]
        if sha is not None and (not isinstance(sha, str) or not SHA256_RE.match(sha)):
            raise ValueError(f"{source}: hypothesis.{arm_name}.binary_sha256 must be lowercase 64-hex or null")

    env = doc["environment"]
    hw = env.get("hardware") if isinstance(env, dict) else None
    gpus = hw.get("gpus") if isinstance(hw, dict) else None
    if (not isinstance(env, dict) or not isinstance(hw, dict) or not isinstance(gpus, list) or not gpus
            or not isinstance(env.get("os"), dict) or not isinstance(env.get("drivers"), list)
            or not isinstance(env.get("toolchain"), dict)):
        raise ValueError(f"{source}: environment requires hardware.gpus (non-empty), os, drivers, and toolchain")
    for idx, g in enumerate(gpus):
        if not isinstance(g, dict) or not _nonempty_str(g.get("name")):
            raise ValueError(f"{source}: environment.hardware.gpus[{idx}] requires a non-empty name")
        if "arch_code" not in g or "vram_bytes" not in g or "memory_kind" not in g:
            raise ValueError(f"{source}: environment.hardware.gpus[{idx}] requires arch_code, vram_bytes, and memory_kind")
        vb = g["vram_bytes"]
        if vb is not None and (type(vb) is not int or vb <= 0):
            raise ValueError(f"{source}: environment.hardware.gpus[{idx}].vram_bytes must be a positive int or null")
        mk = g["memory_kind"]
        if mk is not None and mk not in MEMORY_KINDS:
            raise ValueError(f"{source}: environment.hardware.gpus[{idx}].memory_kind must be one of {sorted(MEMORY_KINDS)} or null")
        ac = g["arch_code"]
        if ac is not None and not _nonempty_str(ac):
            raise ValueError(f"{source}: environment.hardware.gpus[{idx}].arch_code must be a non-empty string or null")

    model = doc["model_artifact"]
    if (not isinstance(model, dict) or not _nonempty_str(model.get("family"))
            or not _nonempty_str(model.get("geometry")) or not _nonempty_str(model.get("quantization"))
            or not isinstance(model.get("files"), list)):
        raise ValueError(f"{source}: model_artifact requires family, geometry, quantization, and files list")
    for idx, mf in enumerate(model["files"]):
        if not isinstance(mf, dict) or not _safe_rel_path(mf.get("path")):
            raise ValueError(f"{source}: model_artifact.files[{idx}].path must be a safe relative path")
        if mf.get("sha256") is not None and (not isinstance(mf["sha256"], str) or not SHA256_RE.match(mf["sha256"])):
            raise ValueError(f"{source}: model_artifact.files[{idx}].sha256 must be lowercase 64-hex or null")

    cfg = doc["execution_config"]
    pae = cfg.get("path_activation_evidence") if isinstance(cfg, dict) else None
    if (not isinstance(cfg, dict) or not _nonempty_str(cfg.get("backend"))
            or not isinstance(pae, dict) or type(pae.get("verified")) is not bool or not _nonempty_str(pae.get("method"))):
        raise ValueError(f"{source}: execution_config requires backend and path_activation_evidence (verified bool, method)")

    wn = doc["workload_and_numerics"]
    wl = wn.get("workload") if isinstance(wn, dict) else None
    nc = wn.get("numerical_contract") if isinstance(wn, dict) else None
    if (not isinstance(wl, dict) or not _nonempty_str(wl.get("id")) or not _nonempty_str(wl.get("design"))
            or not isinstance(nc, dict) or not _nonempty_str(nc.get("declared_class"))
            or not isinstance(nc.get("observed"), dict)):
        raise ValueError(f"{source}: workload_and_numerics requires workload (id, design) and numerical_contract (declared_class, observed)")

    meas = doc["measurements"]
    if (not isinstance(meas, dict) or not isinstance(meas.get("runs"), list)
            or not isinstance(meas.get("summaries"), dict) or not isinstance(meas.get("raw_artifacts"), list)):
        raise ValueError(f"{source}: measurements requires runs list, summaries object, and raw_artifacts list")
    for idx, run in enumerate(meas["runs"]):
        if (not isinstance(run, dict) or not _nonempty_str(run.get("arm"))
                or run.get("status") not in RUN_STATUSES):
            raise ValueError(f"{source}: measurements.runs[{idx}] requires arm and status in {sorted(RUN_STATUSES)}")
    for idx, art in enumerate(meas["raw_artifacts"]):
        if not isinstance(art, dict) or not _safe_rel_path(art.get("path")):
            raise ValueError(f"{source}: measurements.raw_artifacts[{idx}].path must be a safe relative path")
        if art.get("sha256") is not None and (not isinstance(art["sha256"], str) or not SHA256_RE.match(art["sha256"])):
            raise ValueError(f"{source}: measurements.raw_artifacts[{idx}].sha256 must be lowercase 64-hex or null")
        if base_dir is not None and not os.path.isfile(os.path.join(base_dir, art["path"])):
            raise ValueError(f"{source}: measurements.raw_artifacts[{idx}].path does not exist on disk: {art['path']}")

    conc = doc["conclusion"]
    if (not isinstance(conc, dict) or conc.get("verdict") not in VERDICTS
            or not _nonempty_str(conc.get("scope_summary")) or not isinstance(conc.get("limitations"), list)
            or any(not _nonempty_str(x) for x in conc["limitations"])):
        raise ValueError(f"{source}: conclusion requires valid verdict, scope_summary, and string limitations list")
    verdict = conc["verdict"]
    if verdict in NON_MERGE_VERDICTS and hyp["code_disposition"] == "merged":
        raise ValueError(f"{source}: verdict {verdict!r} cannot have code_disposition='merged' (do not keep dead production code)")
    if verdict in SPEED_VERDICTS:
        if not pae["verified"]:
            raise ValueError(f"{source}: verdict {verdict!r} requires path_activation_evidence.verified == true")
        completed = [r for r in meas["runs"] if r["status"] == "completed"]
        arms = {r["arm"] for r in completed}
        if len(arms) < 2:
            raise ValueError(f"{source}: verdict {verdict!r} requires completed runs for at least two arms (baseline and candidate)")
        for r in completed:
            dec_tps, pre_tps = r.get("decode_tps"), r.get("prefill_tps")
            if not (_finite_number(dec_tps) and dec_tps > 0) or not (_finite_number(pre_tps) and pre_tps > 0):
                raise ValueError(f"{source}: verdict {verdict!r} requires positive finite decode_tps and prefill_tps on every completed run")
        has_decode_sum = any("decode" in k.lower() and _finite_number(v) for k, v in meas["summaries"].items())
        has_prefill_sum = any("prefill" in k.lower() and _finite_number(v) for k, v in meas["summaries"].items())
        if not (has_decode_sum and has_prefill_sum):
            raise ValueError(f"{source}: verdict {verdict!r} requires finite decode and prefill summary metrics")
    if verdict == "positive_gain":
        for obs_k, obs_v in nc["observed"].items():
            if isinstance(obs_v, str) and ("force_check" in obs_k.lower() or "golden" in obs_k.lower()):
                if obs_v.strip().lower() in ("inconclusive", "fail", "failed"):
                    raise ValueError(f"{source}: positive_gain incompatible with {obs_k}={obs_v!r}")

    triggers = doc["retest_triggers"]
    if not isinstance(triggers, list) or not triggers:
        raise ValueError(f"{source}: retest_triggers must be a non-empty list")
    for idx, trig in enumerate(triggers):
        if not isinstance(trig, dict) or any(not _nonempty_str(trig.get(k))
                                             for k in ("dimension", "tested_value", "trigger_condition", "rationale")):
            raise ValueError(f"{source}: retest_triggers[{idx}] requires dimension, tested_value, trigger_condition, rationale")

    gpu_label = ", ".join(g["name"] + (f" ({g['arch_code']})" if g.get("arch_code") else "") for g in gpus)
    trig_dims = ", ".join(dict.fromkeys(t["dimension"] for t in triggers))
    return {
        "id": doc["id"],
        "subjects": ", ".join(subjects),
        "model": f"{model['family']} / {model['quantization']}",
        "hardware": gpu_label,
        "verdict": verdict,
        "triggers": trig_dims,
    }


def load_evidence(path, *, check_artifacts=True):
    """Load and validate one strata-perf-evidence v1 JSON file fail-closed."""
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    base_dir = os.path.dirname(os.path.abspath(path)) if check_artifacts else None
    return validate_evidence(doc, source=str(path), base_dir=base_dir)


def title_of(folder):
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".md"))
    names.sort(key=lambda n: (n.lower() != "readme.md", n))
    for name in names:
        try:
            with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = re.match(r"^#{1,3}\s+(.*\S)", line)
                    if m:
                        t = re.sub(r"[`*]", "", m.group(1)).replace("|", "/")
                        return t if len(t) <= 150 else t[:147].rstrip() + "..."
        except OSError:
            pass
    return "(no Markdown page)"


def count_files(folder):
    return sum(len(files) for _, _, files in os.walk(folder))


def build(results_dir=None):
    results = RESULTS if results_dir is None else results_dir
    entries = sorted(e for e in os.listdir(results) if e != "README.md")
    folders = [e for e in entries if os.path.isdir(os.path.join(results, e))]
    loose = [e for e in entries if not os.path.isdir(os.path.join(results, e))]
    total = sum(count_files(os.path.join(results, f)) for f in folders) + len(loose)
    lines = ["# Benchmark results", "",
             "Raw results and short reports from measurement runs, one folder per run, named by date. They stay here as they were written: each states",
             "the Strata version, hardware and method of its own day, and none is a statement about a later release. Current numbers are in the",
             "[docs](../README.md) and the [README](../../README.md); how to measure is in [BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md).",
             "", "This page is built by `python tools/bench_results_index.py` (`--check` fails when a folder is missing from it). "
             "%d folders and %d loose files, %d files in all." % (len(folders), len(loose), total), ""]
    month = None
    evidence_rows = []
    seen_ids = {}
    for f in folders:
        folder_path = os.path.join(results, f)
        ev_path = os.path.join(folder_path, EVIDENCE_FILENAME)
        if os.path.exists(ev_path):
            ev = load_evidence(ev_path, check_artifacts=True)
            if ev["id"] in seen_ids:
                raise ValueError(f"duplicate evidence id {ev['id']!r} in {seen_ids[ev['id']]} and {f}")
            seen_ids[ev["id"]] = f
            evidence_rows.append((f, ev))
        m = re.match(r"^(\d{4}-\d{2})-(\d{2})", f)
        key = m.group(1) if m else "undated"
        if key != month:
            month = key
            lines += ["", "## " + key, "", "| Folder | What | Files |", "| --- | --- | ---: |"]
        lines.append("| [%s](%s/) | %s | %d |" % (f, f, title_of(folder_path), count_files(folder_path)))
    if evidence_rows:
        lines += [
            "",
            "## Indexed experiments and negative results",
            "",
            "| Folder | Subjects | Model / Quant | Hardware | Verdict | Retest triggers |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for f, ev in evidence_rows:
            lines.append("| [%s](%s/evidence.json) | %s | %s | %s | %s | %s |" % (
                f, f, _escape_cell(ev["subjects"]), _escape_cell(ev["model"]),
                _escape_cell(ev["hardware"]), _escape_cell(ev["verdict"]), _escape_cell(ev["triggers"])))
    if loose:
        lines += ["", "## Loose files", "", "| File |", "| --- |"] + ["| [%s](%s) |" % (n, n) for n in loose]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--validate-evidence", metavar="PATH", help="validate one strata-perf-evidence v1 JSON file")
    args = ap.parse_args(argv)
    if args.validate_evidence:
        try:
            summary = load_evidence(args.validate_evidence)
        except ValueError as exc:
            print(f"FAIL {exc}")
            return 1
        print(f"evidence ok: {summary['id']} ({summary['verdict']})")
        return 0
    try:
        want = build()
    except ValueError as exc:
        print(f"FAIL invalid evidence.json: {exc}")
        return 1
    if args.check:
        if os.path.exists(OUT):
            with open(OUT, encoding="utf-8", newline="") as f:
                have = f.read().replace("\r\n", "\n")
        else:
            have = ""
        if have != want:
            print("FAIL docs/bench-results/README.md is out of date (run python tools/bench_results_index.py)")
            return 1
        print("bench results index: ok")
        return 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(want)
    print("wrote %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
