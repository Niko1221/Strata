#!/usr/bin/env python3
"""Compare the Hakua merge with its actual Git parents. Python 3.10+, standard library only.

    python tools/hakua/check_merge_preservation.py --target HEAD --output preservation.json

The target can be a commit or a tree object. Uncommitted files and the index are
never inspected. No builds, imports from the repository, network, or model reads.
Exit 0 means the report was produced. Exit 2 means coverage was incomplete.
Use --strict to also exit 1 on review candidates. This is a static inventory,
not a claim about runtime reachability, quality, or feature completeness.
"""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter, defaultdict


BASE = "1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2"
FORK = "b778dd2a3d24cb935e4153c1a9f1b47f0ba0c532"
UPSTREAM = "5e99cab09deed62e2628d2b5a710dfe99cee9ab8"
ROLES = ("base", "fork", "upstream", "target")
MISSING = object()
REGISTER = "terminal/data/settings-register.json"
MAIN = "engine/src/program/generate.cpp"
NATIVE = "app/host/server/native-settings.mjs"
POLICY = "app/host/server/policy-generated.mjs"
KEYS = "app/host/server/run-config-check.mjs"
VERSIONS = {"VERSION", "CONTROL_VERSION", "app/desktop/package.json", "app/host/package.json",
            "app/desktop/src-tauri/tauri.conf.json", "app/desktop/src-tauri/Cargo.toml",
            "terminal/strata_cli/__init__.py"}
ENGINES = {
    MAIN, "engine/src/qwen35/q36_engine.cu", "engine/q38/src/engine.cu",
    "engine/dsv41/src/ds4_main.cpp", "engine/src/muse_glimmer/muse_glimmer_main.cpp",
    "engine/src/nemochonk/nemochonk_main.cpp", "engine/src/nemochonk/nc_main.cpp",
    "engine/src/nemochonk/ncx/ncx_main.cu", "engine/src/inkling2/ink_main.cpp",
    "engine/src/ling32/ling32_main.cpp", "engine/src/q4lite/q4_main.cpp",
    "engine/src/hy4flash/run/hy4_main.hip.cpp",
}
CLI = re.compile(r"terminal/strata_cli/(?:cli|[^/]+_cmd|launch/cmd|muse_(?:bench|chat))\.py")
CMAKE = re.compile(r"engine/(?:CMakeLists\.txt|cmake/(?:backends/)?[\w-]+\.cmake|"
                   r"src/(?:nemochonk|nemochonk/hip|hy4flash/run)/CMakeLists\.txt)")
SMALL_LIMIT = 384 * 1024
LARGE_LIMIT = 3 * 1024 * 1024
TOTAL_LIMIT = 32 * 1024 * 1024


def git(repo, *args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    cmd = ["git", "-C", str(repo), "--no-pager", *args]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=False)
    if proc.returncode:
        raise ValueError(proc.stderr.decode("utf-8", "replace").strip()[:300] or "Git command failed")
    return proc.stdout


def rev(repo, name, kind):
    return git(repo, "rev-parse", "--verify", "--end-of-options", name + "^{" + kind + "}").decode().strip()


def tree_entries(repo, oid):
    """Read modes, object IDs and byte counts only. This also identifies empty tracked files."""
    out = {}
    for record in git(repo, "ls-tree", "-r", "-l", "-z", "--full-tree", oid).split(b"\0"):
        if record:
            header, path = record.split(b"\t", 1)
            mode, _, blob, size = header.split()
            out[path.decode("utf-8", "surrogateescape")] = (
                mode, blob, -1 if size == b"-" else int(size))
    return out


def category(path):
    if path in VERSIONS or path.endswith(("/Cargo.lock", "/package-lock.json")):
        return "version_or_package"
    if path.startswith(("docs/", "_docs/")) or path.endswith((".md", ".rst")):
        return "documentation"
    if path.startswith(("app/desktop/src-tauri/icons/", "app/host/public/brand/")) or "favicon" in path:
        return "branding"
    if re.search(r"(?:^|/)(?:tests?/|test_)|_test\.|\.test\.", path):
        return "test"
    return "other"


class Samples:
    def __init__(self, limit):
        self.limit = limit
        self.groups = {}

    def add(self, kind, example):
        bucket = self.groups.setdefault(kind, {"count": 0, "examples": []})
        bucket["count"] += 1
        if len(bucket["examples"]) < self.limit:
            bucket["examples"].append(example)


def path_report(trees, review, limit):
    base, fork, upstream, target = trees
    info = Samples(limit)
    for path in sorted(set().union(*trees)):
        b, f, u, t = (tree.get(path) for tree in trees)
        label = category(path)
        for name, parent in (("fork", f), ("upstream", u)):
            if bool(t) != bool(parent):
                info.add(f"target_vs_{name}." + ("added" if t else "removed"), path)
        if not t:
            if not (f or u):
                continue
            if f and u:
                loss = "missing_common_path"
            elif not b:
                loss = "missing_" + ("fork" if f else "upstream") + "_addition"
            elif (f or u) == b:
                info.add("deleted_by_" + ("upstream" if f else "fork"), path)
                continue
            else:
                loss = "dropped_modified_" + ("fork" if f else "upstream") + "_file"
            review.add(f"path.{loss}.{label}", path)
            continue
        if t[2] == 0:
            if any(v and v[2] > 0 for v in (b, f, u)):
                review.add("path.became_empty." + label, path)
            elif not (f or u):
                info.add("new_empty", path)
            else:
                info.add("existing_empty", path)
        elif t[2] > 0 and any(v and v[2] == 0 for v in (b, f, u)):
            info.add("restored_from_empty", path)
        if not (f or u):
            info.add("restored_after_both_deleted" if b else "merge_only_addition", path)
        elif f and u and f != u and t in (f, u):
            discarded = u if t == f else f
            if discarded != b:
                side = "upstream" if t == f else "fork"
                obj = info if label in ("documentation", "version_or_package", "branding") else review
                obj.add("path.chose_other_parent_over_" + side + "." + label, path)
        elif b and t == b and f and u and (f != b or u != b):
            review.add("path.restored_ancestor." + label, path)
    return info.groups


def cli_symbols(text):
    tree = ast.parse(text)
    commands, flags = {}, {}
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or not call.args:
            continue
        name = call.func.attr
        if name not in ("add_parser", "add_argument"):
            continue
        words = [x.value for x in call.args if isinstance(x, ast.Constant) and isinstance(x.value, str)]
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords
                  if kw.arg in ("default", "choices", "required", "action", "nargs", "aliases", "type")}
        if name == "add_parser" and words:
            owner = getattr(call.func.value, "id", "subparsers")
            commands.setdefault(owner + "/" + words[0], []).append(kwargs)
        elif name == "add_argument":
            for word in words:
                if word.startswith("--"):
                    flags.setdefault(word, []).append(kwargs)
    return {"cli_commands": commands, "cli_flags": flags}


def cmake_options(text):
    # Keep repeated declarations in order. CMake's first option can set the cache default.
    found = {}
    for m in re.finditer(r'(?im)^[ \t]*(?:cmake_dependent_)?option\s*\(\s*([\w.-]+)\s+'
                         r'"(?:[^"\\]|\\.)*"\s*([^\s)#]+)?', text):
        found.setdefault(m[1], []).append(m[2] or "OFF")
    return found


def native_fields(text):
    block = re.search(r"\bNATIVE_FIELDS\s*=\s*\[(.*?)\n\s*\];", text, re.S)
    if not block:
        raise ValueError("NATIVE_FIELDS array missing or unsupported syntax")
    constants = dict(re.findall(r"\bconst\s+(\w+)\s*=\s*(\[[^\]\n]*\])", text))
    result = {}
    for row in block[1].splitlines():
        ident = re.match(r"""\s*\{\s*id:\s*['"]([\w-]+)['"]""", row)
        if not ident:
            continue
        attrs = dict(re.findall(r"""(?:^|,)\s*(type|choices|default|min|max|forModel)\s*:\s*"""
                                r"""(\[[^\]]*\]|'[^']*'|"[^"]*"|[\w.-]+)""", row))
        if "choices" in attrs:
            attrs["choices"] = constants.get(attrs["choices"], attrs["choices"])
        if ident[1] in result:
            raise ValueError("duplicate native ID " + ident[1])
        result[ident[1]] = attrs
    if not result:
        raise ValueError("no native field literal IDs recognized")
    return result


def settings_rows(rows, key, fields):
    out = {}
    for row in rows:
        ident = row[key]
        if ident in out:
            raise ValueError(f"duplicate {key}: {ident}")
        out[ident] = {name: row[name] for name in fields if name in row}
    if not out:
        raise ValueError("empty settings table")
    return out


def symbols(path, text):
    if re.search(r"(?m)^<<<<<<< ", text):
        raise ValueError("unresolved merge marker")
    if path == REGISTER:
        return {"registry": settings_rows(json.loads(text)["settings"], "name",
                                          ("default_state", "code_default", "parse", "status", "backends"))}
    if path == NATIVE:
        return {"native_fields": native_fields(text)}
    if path == POLICY:
        block = re.search(r"\bSPEED_SWITCH_TABLE\s*=\s*(\[.*?\n\s*\]);", text, re.S)
        if not block:
            raise ValueError("SPEED_SWITCH_TABLE missing or unsupported syntax")
        rows = json.loads(re.sub(r",\s*\]$", "]", block[1]))
        return {"speed_switches": settings_rows(rows, "id", ("default", "env", "legacy", "choices"))}
    if path == KEYS:
        block = re.search(r"\bKNOWN_KEYS\s*=\s*new Set\(\[(.*?)\]\)", text, re.S)
        if not block:
            raise ValueError("KNOWN_KEYS missing or unsupported syntax")
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", block[1], flags=re.S)
        return {"run_config_keys": {key: True for key in re.findall(r"""['"]([\w.-]+)['"]""", code)}}
    if CLI.fullmatch(path):
        return cli_symbols(text)
    if CMAKE.fullmatch(path):
        return {"cmake_options": cmake_options(text)}
    if path in ENGINES:
        # Literal names only. These include references and helper calls as well as comparisons.
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
        return {"engine_flag_literals": {flag: True for flag in re.findall(r'"(--[A-Za-z0-9][\w.-]*)"', code)}}
    raise ValueError("unexpected input path")


def version_of(path, text):
    if path.endswith(".json"):
        return json.loads(text).get("version")
    if path.endswith((".toml", ".py")):
        key = "version" if path.endswith(".toml") else "PRODUCT_VERSION"
        m = re.search(r"""(?m)^\s*""" + key + r"""\s*=\s*['"]([^'"]+)['"]""", text)
        return m[1] if m else None
    return text.strip()[:80]


def value_summary(value):
    if value is MISSING:
        return {"absent": True}
    short = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value if len(short) < 140 else short[:137] + "..."


def compare_symbols(path, tables, counts, review, info):
    for group in sorted(set().union(*tables)):
        stats = counts[group]
        maps = [t.get(group, {}) for t in tables]
        for role, values in zip(ROLES, maps):
            stats[role] += len(values)
        for key in sorted(set().union(*maps)):
            b, f, u, t = values = [m.get(key, MISSING) for m in maps]
            item = {"file": path, "key": key}
            if f is not MISSING and f != b:
                stats["fork_additions_or_edits"] += 1
                if t == f:
                    stats["fork_values_kept"] += 1
            if u is not MISSING and u != b:
                stats["upstream_additions_or_edits"] += 1
                if t == u:
                    stats["upstream_values_kept"] += 1
            if t is MISSING:
                if f is u is MISSING:
                    continue
                if b is not MISSING and ((f is MISSING and u == b) or (u is MISSING and f == b)):
                    side = "fork" if f is MISSING else "upstream"
                    info.add(group + ".deleted_by_" + side, item)
                else:
                    origin = "both" if f is not MISSING and u is not MISSING else "upstream" if f is MISSING else "fork"
                    review.add(group + ".missing_from_" + origin, item)
                continue
            if f is u is MISSING:
                info.add(group + ".target_only", item)
                continue
            if t == f == u:
                continue
            if f is not MISSING and f != b and t != f:
                change = "fork_value_changed"
            elif u is not MISSING and u != b and t != u:
                change = "upstream_value_changed"
            elif t == f or t == u:
                info.add(group + ".kept_despite_parent_deletion", item)
                continue
            else:
                change = "merge_value_changed"
            item.update({r: value_summary(v) for r, v in zip(ROLES, values)})
            review.add(group + "." + change, item)


def selected(path):
    return (path in (REGISTER, NATIVE, POLICY, KEYS) or path in VERSIONS or path in ENGINES
            or CLI.fullmatch(path) or CMAKE.fullmatch(path))


def inspect(args):
    repo = args.repo
    refs = {role: rev(repo, getattr(args, role), "commit" if role != "target" else "tree") for role in ROLES}
    common = git(repo, "merge-base", refs["fork"], refs["upstream"]).decode().strip()
    if common != refs["base"]:
        raise ValueError(f"requested base differs from git merge-base ({common})")
    trees = [tree_entries(repo, oid) for oid in refs.values()]
    inputs = sorted(path for path in set().union(*trees) if selected(path))
    review, notes, errors = (Samples(args.examples) for _ in range(3))
    paths = path_report(trees, review, args.examples)
    versions, counts = {}, defaultdict(Counter)
    cache = {}
    total = 0
    complete = 0
    for path in inputs:
        tables = []
        cap = LARGE_LIMIT if path in (REGISTER, MAIN) else SMALL_LIMIT
        for role, tree in zip(ROLES, trees):
            entry = tree.get(path)
            if entry is None or entry[2] == 0:
                tables.append(None if path in VERSIONS else {})
                continue
            mode, blob, size = entry
            try:
                if mode not in (b"100644", b"100755") or not 0 < size <= cap:
                    raise ValueError(f"not a regular source or exceeds byte cap ({size} bytes)")
                key = path, blob
                if key not in cache:
                    if total + size > TOTAL_LIMIT:
                        raise ValueError("total source byte limit reached")
                    raw = git(repo, "show", "--no-textconv", "--no-ext-diff", refs[role] + ":" + path)
                    total += len(raw)
                    if len(raw) != size:
                        raise ValueError("Git returned a different blob size")
                    text = raw.decode("utf-8-sig")
                    cache[key] = version_of(path, text) if path in VERSIONS else symbols(path, text)
                tables.append(cache[key])
            except (ValueError, KeyError, TypeError, SyntaxError, RecursionError) as exc:
                errors.add("not_compared", {"file": path, "role": role, "reason": str(exc)[:180]})
                break  # No comparison against an incomplete inventory.
        else:
            complete += 1
            if path in VERSIONS:
                versions[path] = dict(zip(ROLES, tables))
            else:
                compare_symbols(path, tables, counts, review, notes)
    for group in ("cmake_options", "cli_commands", "cli_flags", "registry", "native_fields",
                  "speed_switches", "run_config_keys", "engine_flag_literals"):
        if not counts[group]["target"]:
            errors.add("no_target_entries", group)
    report = {
        "schema": 1,
        "commits": {k: refs[k] for k in ROLES[:-1]},
        "target_tree": refs["target"],
        "coverage": {"paths": {r: len(t) for r, t in zip(ROLES, trees)},
                     "files_compared": complete, "files_selected": len(inputs),
                     "source_bytes": total, "example_limit_per_group": args.examples,
                     "limits": [
                         "Tree metadata for all paths. Only selected source blobs are parsed.",
                         "Literal parser declarations, engine string literals, selected settings fields and defaults.",
                         "Dynamic options, renamed or moved declarations and runtime behavior need separate review.",
                         "Documentation, branding and version choices are separated from code. No worktree or index scan.",
                     ]},
        "versions_informational": versions,
        "paths": paths,
        "inventory": dict(counts),
        "other_changes": notes.groups,
        "review_candidates": review.groups,
        "coverage_errors": errors.groups,
    }
    if args.list_inputs:
        report["coverage"]["files"] = inputs
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--fork", default=FORK)
    parser.add_argument("--upstream", default=UPSTREAM)
    parser.add_argument("--target", default="HEAD", help="committed revision or Git tree ID")
    parser.add_argument("--output", type=Path, help="JSON destination (default: stdout)")
    parser.add_argument("--examples", type=int, default=4, help="examples per category, 0 to 20")
    parser.add_argument("--list-inputs", action="store_true", help="include all selected source paths")
    parser.add_argument("--strict", action="store_true", help="exit 1 on review candidates")
    args = parser.parse_args()
    if not 0 <= args.examples <= 20:
        parser.error("--examples must be between 0 and 20")
    try:
        result = inspect(args)
        payload = json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if result["coverage_errors"]:
        return 2
    return int(args.strict and bool(result["review_candidates"]))


if __name__ == "__main__":
    raise SystemExit(main())
