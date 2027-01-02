#!/usr/bin/env python3
"""CHECK RELEASE (read-only): the assembled upload folder against its own feeds, the way the shipped Control reads them.

    python -I check_release.py --plan release-plan.json --upload <UPLOAD folder> [--pub <feed-key.pub.json>] [--heads] [--src <release worktree>]
                               [--win-folder <install folder>] [--appimage-log <log>] [--manifest docs/data/release.json]

For both feeds (strata-feed.json, strata-feed-linux-aarch64.json):
  * the signature, with the release keys built into the tree, or with the public key file of a test run (--pub); a release run (no --pub) also needs the
    feed to be signed by the plan's release_key_id;
  * the sequence against feed_sequence_min (never go down: Control ignores a feed with a lower or equal sequence);
  * every engine / shape-engine / Control entry: the file is in the folder, size and sha256 equal, the manifest inside the archive hashes to manifest_sha256, the
    version is the plan's engine_version / control_version; a flat (relative) entry at another version only when a `carried` rule with the plan's OWN tag
    covers it (held in place by an attach) and it equals the live feed's entry, url included;
  * every ABSOLUTE url (a carried package) matches a rule of the plan's `carried` table (longest prefix wins: the file name, the release tag in the url, the
    version) and the entry equals the live feed's entry of the previous release (sha256, size, manifest sha256); the dsv41 member and the drafters equal the
    live feed's; with --heads every absolute url answers HEAD 200 with the entry's size.
Then: the app member equals latest.json and each .sig; SHA256SUMS.txt (every line, nothing missing); the folder holds exactly the plain files plus the packages
the feeds name; the plan's required_packages are in the feeds; install-manifest.txt agrees with the Control entries, except the plan's held_install_lines
(each a line of the live install-manifest.txt, its archive a retained asset with that sha256 and size, no Control of that platform in the feeds); install.sh / install.ps1 are what the
release commit holds; no file named like a forbidden part; the plan's planned_families are released (tools/release_manifest.py release_switch_problems);
and the Harness gate (check_harness.py: every installer ships the pinned Harness) unless the plan says `without: [installers]`.
Exit 0 and "CHECK RELEASE OK" only if nothing failed. Nothing is written, nothing is signed, no key is read except a public key file.
Standard library plus the release tree's strata_control modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import hip_runtime_check  # noqa: E402
import release_plan as rp  # noqa: E402


def manifest_sha(tgz: Path):
    with tarfile.open(tgz) as t:
        for m in t:
            if m.name.lstrip("./") == "engine-component.json":
                return hashlib.sha256(t.extractfile(m).read()).hexdigest()
    return None


def archive_build_info(path: Path) -> dict | None:
    """Read BUILD.json from an engine package archive (.tar.gz or .zip); None if absent or unreadable."""
    try:
        if str(path).lower().endswith(".zip"):
            import zipfile
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    if n.rsplit("/", 1)[-1] == "BUILD.json":
                        data = json.loads(z.read(n).decode("utf-8-sig"))
                        return data if isinstance(data, dict) else None
        else:
            with tarfile.open(path, "r:*") as t:
                for m in t:
                    if m.isfile() and m.name.rsplit("/", 1)[-1] == "BUILD.json":
                        data = json.loads(t.extractfile(m).read().decode("utf-8-sig"))
                        return data if isinstance(data, dict) else None
    except (OSError, ValueError, tarfile.TarError):
        return None
    return None


def q4_lite_build_info_problems(fname: str, entry, archive_path: Path) -> list[str]:
    """A5 (#11491): release-gate check for q4_lite engine archives.

    Refuses:
      - CUDA / SYCL x86_64 and linux-aarch64 q4_lite packages with missing or `< 128` `verify_max_t`;
      - Non-Metal (CUDA / HIP / SYCL) q4_lite packages with `verify_max_t > 8` missing a truthy
        `kv_stream_chunk_guard` (A3 guard). Apple Metal UMA does not stream KV and is exempt.
    """
    if getattr(entry, "shape", None) != "q4_lite":
        return []
    info = archive_build_info(archive_path)
    label = getattr(entry, "url", archive_path.name)
    if not isinstance(info, dict):
        return ["%s: %s (q4_lite) has no readable BUILD.json" % (fname, label)]
    bad: list[str] = []
    wmax = info.get("verify_max_t")
    wmax_int = wmax if isinstance(wmax, int) and not isinstance(wmax, bool) else None
    plat = str(getattr(entry, "platform", "") or "").lower()
    backend = str(getattr(entry, "backend", "") or "").lower()
    if plat in ("windows-x86_64", "linux-x86_64", "linux-aarch64") and backend in ("cuda", "sycl"):
        if wmax_int is None or wmax_int < 128:
            bad.append("%s: %s (q4_lite %s %s) has verify_max_t=%r < 128 (A5 release gate requires >= 128)" % (
                fname, label, plat, backend, wmax))
    if backend != "metal" and wmax_int is not None and wmax_int > 8:
        guard = info.get("kv_stream_chunk_guard")
        guard_ok = (guard is True) or (isinstance(guard, int) and not isinstance(guard, bool) and guard >= 1) or (
            isinstance(guard, str) and guard.strip().lower() in ("1", "true", "yes", "on")
        )
        if not guard_ok:
            bad.append("%s: %s (q4_lite, verify_max_t=%d > 8) is missing kv_stream_chunk_guard in BUILD.json (A3/A5 release gate)" % (
                fname, label, wmax_int))
    return bad


def head_length(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "strata-release-check"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, int(r.headers.get("Content-Length") or -1)


def carried_rule(plan, name):
    """The carried rule whose prefix is the longest one that starts the package file name, or None."""
    best = None
    for r in plan["carried"]:
        if name.startswith(r["prefix"]) and (best is None or len(r["prefix"]) > len(best["prefix"])):
            best = r
    return best


def archive_release_problems(path: Path, families) -> list:
    """The release switch INSIDE a shipped archive: for every family in `families`, every `data/<family>-sources.json` of the archive (a Control, a Terminal, or the Mac app's
    Strata.app.tar.gz; .tar.gz or .zip) must say `"released": true` (what strata_control reads at run time), and there must be at least one. [] = nothing to say."""
    families = list(families or [])
    if not families:
        return []
    hits: dict = {f: [] for f in families}
    try:
        if str(path).lower().endswith(".zip"):
            import zipfile
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    parts = n.split("/")
                    for f in families:
                        if len(parts) >= 2 and parts[-2] == "data" and parts[-1] == f + "-sources.json":
                            hits[f].append((n, z.read(n)))
        else:
            with tarfile.open(path, "r:*") as t:
                for m in t:
                    parts = m.name.split("/")
                    for f in families:
                        if m.isfile() and len(parts) >= 2 and parts[-2] == "data" and parts[-1] == f + "-sources.json":
                            hits[f].append((m.name, t.extractfile(m).read()))
    except (OSError, ValueError, tarfile.TarError) as e:
        return ["%s: cannot read the archive to check the release switches (%s)" % (Path(path).name, e)]
    bad = []
    for f in families:
        if not hits[f]:
            bad.append("%s: no data/%s-sources.json inside: the shipped family %s is not in this archive" % (Path(path).name, f, f))
        for n, data in hits[f]:
            try:
                released = json.loads(data.decode("utf-8")).get("released") is True
            except (ValueError, AttributeError):
                released = False
            if not released:
                bad.append('%s: %s does not say "released": true: the family %s is hidden in this build' % (Path(path).name, n, f))
    return bad


def check(up: Path, plan: dict, pub=None, heads=False, src=None, win_folder=None, appimage_log=None, head_fn=head_length, log=print) -> list:
    """Run every check; returns the list of failures (empty = OK). `log` receives the informational lines."""
    src = Path(src) if src else rp.REPO
    sys.path.insert(0, str(src / "terminal"))
    sys.path.insert(0, str(src / "tools"))
    from strata_control import feed as feedmod, signing  # noqa: E402
    import release_manifest as rm  # noqa: E402

    bad: list = []
    av, cv, ev = plan["app_version"], plan["control_version"], plan["engine_version"]
    latest = "https://github.com/%s/releases/latest/download/" % plan["repo"]
    live_dir = Path(plan["previous"]["feeds_dir"])
    plain = rp.plain_files(plan)
    names = rp.installer_names(plan)
    without = set(plan["without"])
    trusted = signing.load_trusted_keys(pub, environ={}) if pub else signing.load_trusted_keys(environ={})
    log("trusted key ids: %s" % sorted(trusted))
    cache: dict = {}
    entry_sha: dict = {}
    switch_checked: set = set()
    uploaded: set = set()
    carried_n = 0
    parsed: dict = {}
    feeds = [f for f in rp.FEEDS if not (f == "strata-feed-linux-aarch64.json" and "aarch64" in without)]
    for fname in feeds:
        seq_min = plan["feed_sequence_min"][fname]
        try:
            f = feedmod.verify_and_parse((up / fname).read_bytes(), (up / (fname + ".sig")).read_bytes(), source=str(up / fname), trusted=trusted)
        except (feedmod.FeedError, OSError) as exc:
            bad.append("%s: the feed does not verify with the trusted keys: %s" % (fname, exc))
            continue
        parsed[fname] = f
        log("%s: sequence %s, key %s, engines %d, shape engines %d, control %d, drafters %d, expires %s" % (
            fname, f.sequence, f.key_id, len(f.engine), len(f.shape_engines), len(f.control), len(f.drafters), f.expires_at))
        if f.sequence < seq_min:
            bad.append("%s: sequence %s < %s" % (fname, f.sequence, seq_min))
        if pub is None and plan["release_key_id"] and f.key_id != plan["release_key_id"]:
            bad.append("%s: signed by %s, not the release key %s" % (fname, f.key_id, plan["release_key_id"]))
        live_f = json.loads((live_dir / fname).read_text(encoding="utf-8"))
        live_by_name = {p["url"].rsplit("/", 1)[-1]: p for p in (*live_f["engine"]["packages"], *live_f.get("shape_engines", {}).get("packages", []))}
        for e in (*f.engine, *f.shape_engines):          # INT-0178 Linux follow-up: a row the plan says must carry a min_runtime (a package built ahead of time that only a newer Control may install)
            want_mr = (plan.get("row_min_runtime") or {}).get(e.url.rsplit("/", 1)[-1])
            if want_mr is not None and e.min_runtime != want_mr:
                bad.append("%s: %s has min_runtime %s, the plan says %s" % (fname, e.url.rsplit("/", 1)[-1], e.min_runtime, want_mr))
        for e in (*f.engine, *f.shape_engines):
            if e.url.startswith("https://"):
                nm = e.url.rsplit("/", 1)[-1]
                rule = carried_rule(plan, nm)
                lv = live_by_name.get(nm)
                ok_rule = rule is not None and e.url == "https://github.com/%s/releases/download/%s/%s" % (plan["repo"], rule["tag"], nm) and e.version == rule["version"]
                if not ok_rule:
                    bad.append("%s: carried %s is not covered by a rule of the plan's carried table (wrong release in the url, wrong version, or no rule)" % (fname, nm))
                if lv is None or (lv["sha256"], lv["size"], lv["manifest_sha256"]) != (e.sha256, e.size, e.manifest_sha256):
                    bad.append("%s: carried %s differs from the live feed entry of %s" % (fname, nm, plan["previous"]["tag"]))
                carried_n += 1
                if heads:
                    try:
                        st, ln = head_fn(e.url)
                        if st != 200 or ln != e.size:
                            bad.append("%s: HEAD %s answered %s with length %s, the entry says %s" % (fname, nm, st, ln, e.size))
                    except Exception as exc:  # noqa: BLE001
                        bad.append("%s: HEAD %s: %s" % (fname, e.url, exc))
                continue
            p = up / e.url
            if "/" in e.url or not p.is_file():
                bad.append("%s: %s is not a flat file in the folder" % (fname, e.url))
                continue
            entry_sha[e.url] = e.sha256
            uploaded.add(e.url)
            if p.stat().st_size != e.size or cache.setdefault(e.url, rp.sha256_file(p)) != e.sha256:
                bad.append("%s: %s size/sha256 differ from the feed entry" % (fname, e.url))
            if manifest_sha(p) != e.manifest_sha256:
                bad.append("%s: %s manifest sha256 differs from the feed entry" % (fname, e.url))
            rule = carried_rule(plan, e.url)
            if rule is not None and rule["tag"] == plan["tag"] and e.version == rule["version"]:
                # held in place (an attach, 0.1.76: the Mac q4-lite 0.1.75.1 row stays as it is while the other platforms move on): the row is the live feed's,
                # its file is already on this release, so its relative url keeps working; it must equal the live entry
                lv = live_by_name.get(e.url)
                if lv is None or (lv["sha256"], lv["size"], lv["manifest_sha256"], lv["url"]) != (e.sha256, e.size, e.manifest_sha256, e.url):
                    bad.append("%s: held %s differs from the live feed entry of %s" % (fname, e.url, plan["previous"]["tag"]))
                carried_n += 1
            elif e.version != ev and e.version != (plan.get("row_versions") or {}).get(e.url):           # INT-0178: a row that has its own version in this release (the Mac Metal engine 0.1.77 beside the Intel 0.1.78)
                bad.append("%s: %s has version %s, the plan says %s" % (fname, e.url, e.version, ev))
            if e.platform in ("windows-x86_64", "linux-x86_64") and e.backend == "sycl" and e.shape == "q4_lite" and "spir64" not in e.archs and "intel-arc" not in e.archs:
                missing_bmg = [a for a in ("bmg-g31", "bmg-g21") if a not in e.archs]
                if missing_bmg:
                    bad.append("%s: %s archs %s missing %s (%s SYCL q4_lite must include bmg-g31 and bmg-g21)" % (fname, e.url, list(e.archs), ", ".join(missing_bmg), e.platform))
            if e.shape == "q4_lite" and not (rule is not None and rule["tag"] == plan["tag"] and e.version == rule["version"]):
                bad += q4_lite_build_info_problems(fname, e, p)
            if str(e.platform or "").startswith("linux") and str(e.backend or "") == "hip":
                for hb in hip_runtime_check.check_archive(p):
                    bad.append("%s: %s" % (fname, hb))
        for c in f.control:
            p = up / c.url
            entry_sha[c.url] = c.sha256
            uploaded.add(c.url)
            held_feed = c.platform in set(plan.get("held_feed_controls") or [])      # INT-0178: a platform whose Control stays at the live version inside a feed this release does not re-issue (linux-aarch64)
            if held_feed:
                lc = {x["url"]: x for x in live_f.get("control", {}).get("packages", [])}.get(c.url)
                if lc is None or (lc["sha256"], lc["size"]) != (c.sha256, c.size) or not p.is_file() or p.stat().st_size != c.size or cache.setdefault(c.url, rp.sha256_file(p)) != c.sha256:
                    bad.append("%s: held Control %s differs from the live feed entry of %s" % (fname, c.url, plan["previous"]["tag"]))
            elif not p.is_file() or p.stat().st_size != c.size or cache.setdefault(c.url, rp.sha256_file(p)) != c.sha256 or c.version != cv:
                bad.append("%s: Control %s differs from its entry (version %s, plan %s)" % (fname, c.url, c.version, cv))
            elif c.url not in switch_checked:
                switch_checked.add(c.url)
                bad += archive_release_problems(p, plan.get("shipped_families", []))
        if f.app and "installers" not in without:
            lj = json.loads((up / "latest.json").read_text(encoding="utf-8"))
            if fname == "strata-feed.json":
                if f.app.version != av or lj.get("version") != av or lj.get("platforms") != json.loads((up / fname).read_text(encoding="utf-8"))["app"]["platforms"]:
                    bad.append("latest.json differs from the feed's app member or is not " + av)
                for plat, ent in lj["platforms"].items():
                    name = ent["url"].rsplit("/", 1)[-1]
                    if not (up / name).is_file() or (up / name).stat().st_size != ent["size"] or rp.sha256_file(up / name) != ent["sha256"]:
                        bad.append("app %s: %s differs from the feed" % (plat, name))
                    sig = up / (name + ".sig")
                    if not sig.is_file() or sig.read_text(encoding="utf-8").strip() != ent["signature"].strip():
                        bad.append("app %s: %s.sig differs from the feed's signature" % (plat, name))
                    if not ent["url"].startswith(latest):
                        bad.append("app %s: url %s" % (plat, ent["url"]))
        elif "installers" not in without and fname == "strata-feed.json":
            bad.append("%s has no app member, but the plan ships installers" % fname)
        raw = json.loads((up / fname).read_text(encoding="utf-8"))
        live = live_f
        for member in ("dsv41",):
            ours = {(p["platform"], p["backend"], p["sha256"]): p["url"] for p in raw.get(member, {}).get("packages", [])}
            theirs = {(p["platform"], p["backend"], p["sha256"]): p["url"] for p in live.get(member, {}).get("packages", [])}
            if set(ours) != set(theirs):
                bad.append("%s: %s entries differ from the live feed" % (fname, member))
            for u in ours.values():
                if heads and u.startswith("https://"):
                    try:
                        st, ln = head_fn(u)
                        log("  HEAD %s %s %s" % (st, ln, u.rsplit("/", 1)[-1]))
                        if st != 200:
                            bad.append("%s: HEAD %s answered %s" % (fname, u, st))
                    except Exception as exc:  # noqa: BLE001
                        bad.append("%s: HEAD %s: %s" % (fname, u, exc))
        ours_d = {p["name"]: (p["sha256"], p["size"], p["url"]) for p in raw.get("drafters", {}).get("packages", [])}
        live_d = {p["name"]: (p["sha256"], p["size"], p["url"]) for p in live.get("drafters", {}).get("packages", [])}
        for n in set(ours_d) | set(live_d):
            if ours_d.get(n, ("",))[:2] != live_d.get(n, ("",))[:2]:
                bad.append("%s: drafter %s differs from the live feed" % (fname, n))
            if heads and n in ours_d:
                try:
                    st, ln = head_fn(ours_d[n][2])
                    if st != 200 or ln != ours_d[n][1]:
                        bad.append("%s: drafter %s: HEAD %s, length %s, entry %s" % (fname, n, st, ln, ours_d[n][1]))
                except Exception as exc:  # noqa: BLE001
                    bad.append("%s: HEAD drafter %s: %s" % (fname, n, exc))
    log("carried entries checked: %d (counted over both feeds)" % carried_n)
    if plan.get("carried_expect") is not None and carried_n != int(plan["carried_expect"]):
        bad.append("%d carried entries, the plan expects %s" % (carried_n, plan["carried_expect"]))
    # SHA256SUMS.txt
    lines = [ln for ln in (up / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    listed = set()
    for ln in lines:
        h, n = ln.split(None, 1)
        n = n.strip().lstrip("*")
        listed.add(n)
        if not (up / n).is_file() or (cache.get(n) or rp.sha256_file(up / n)) != h:
            bad.append("SHA256SUMS.txt: %s wrong or missing" % n)
    files = {p.name for p in up.iterdir() if p.is_file()}
    if listed != files - {"SHA256SUMS.txt"}:
        bad.append("SHA256SUMS.txt lists %d, the folder has %d: %s" % (len(listed), len(files) - 1, sorted(listed ^ (files - {"SHA256SUMS.txt"}))[:5]))
    log("SHA256SUMS.txt: %d lines checked; folder %d files" % (len(lines), len(files)))
    want = set(plain) | uploaded
    retained = set(plan.get("retained_assets") or [])       # old assets of an attach that stay on the release (never deleted, no feed points at them)
    if not want <= files or files - want - retained:
        bad.append("folder has %d files, expected %d: missing %s, unexpected %s" % (len(files), len(want), sorted(want - files)[:6], sorted(files - want - retained)[:6]))
    log("expected files: %d (plain %d + packages %d)%s" % (len(want), len(plain), len(uploaded), (" + %d retained" % len(files & retained)) if files & retained else ""))
    for pkg in rp.required_packages(plan):
        if pkg not in uploaded:
            bad.append("%s: a package the plan requires is missing from the feeds" % pkg)
    for n in files:
        if any(part in n.lower() for part in plan["forbidden_name_parts"]):
            bad.append("%s: a file name with a forbidden part (%s) is not part of the release" % (n, ", ".join(plan["forbidden_name_parts"])))
    # install-manifest: one line per Control package that the one-line installers can unpack
    lines = [ln.strip() for ln in (up / "install-manifest.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    # held lines (plan held_install_lines): a platform whose Control is not in this release (0.1.76: no Mac update) keeps the one-line installer of the
    # live release; the line must be the live install-manifest's, word for word, and its archive a retained asset with that sha256 and size
    added = set(plan.get("added_install_lines") or [])           # INT-0178: a NEW line for a platform whose Control is not in the feeds (the Mac Control 0.1.77: one Control version per feed); file and sha256 are checked, no live line
    held = set(plan.get("held_install_lines") or []) | added
    live_man = live_dir / "install-manifest.txt"
    live_lines = {ln.strip() for ln in live_man.read_text(encoding="utf-8").splitlines() if ln.strip()} if live_man.is_file() else set()
    ctl_plats = {c.platform for f in parsed.values() for c in f.control}
    for ln in sorted(held):
        plat, _ver, url, h, size = ln.split()
        if ln not in lines:
            bad.append("install-manifest.txt lacks the held line of %s" % plat)
        if ln not in live_lines and ln not in added:
            bad.append("held install line of %s is not a line of the live install-manifest.txt of %s" % (plat, plan["previous"]["tag"]))
        if url not in set(plan.get("retained_assets") or []):
            bad.append("held install line of %s: %s is not in the plan's retained_assets" % (plat, url))
        if not (up / url).is_file() or (up / url).stat().st_size != int(size) or (cache.get(url) or rp.sha256_file(up / url)) != h:
            bad.append("held install line of %s: %s is missing or differs from the line (size, sha256)" % (plat, url))
        if plat in ctl_plats and plat not in set(plan.get("held_feed_controls") or []):
            bad.append("held install line of %s: the feeds also have a Control for %s" % (plat, plat))
    man = [ln.split() for ln in lines if ln not in held]
    ctl = {}
    for fname, f in parsed.items():
        for c in f.control:
            if c.format == ("zip" if c.platform.startswith("windows") else "tar.gz") and c.platform not in set(plan.get("held_feed_controls") or []):
                ctl[c.url] = c
    if len(man) != len(ctl):
        bad.append("install-manifest.txt has %d lines besides the held ones, the feeds have %d installable Control packages" % (len(man), len(ctl)))
    for plat, ver, url, h, size in man:
        if ver != cv or entry_sha.get(url) != h or not (up / url).is_file() or (up / url).stat().st_size != int(size):
            bad.append("install-manifest line %s: %s does not match its entry" % (plat, url))
    for n in ("install.sh", "install.ps1"):
        r = subprocess.run(["git", "-C", str(src), "show", "%s:tools/packaging/%s" % (plan["commit"], n)], capture_output=True)
        if r.returncode or r.stdout != (up / n).read_bytes():
            bad.append("%s differs from the release commit" % n)
    # the planned families are released
    bad += rm.release_switch_problems(plan["planned_families"], data_dir=str(src / "terminal" / "data"))
    if "installers" not in without and (up / names["mac_app"]).is_file():            # the Mac app archive carries a Control too (plan `shipped_families`, optional)
        bad += archive_release_problems(up / names["mac_app"], plan.get("shipped_families", []))
    # the Harness inside every installer is the pinned one
    if "installers" in without:
        log("HARNESS GATE SKIPPED (the plan says without: installers; a full check never skips it)")
    else:
        cmd = [sys.executable, "-I", str(HERE / "check_harness.py"), "--upload", str(up), "--plan", plan["_path"], "--src", str(src)]
        if win_folder:
            cmd += ["--win-folder", str(win_folder)]
        if appimage_log:
            cmd += ["--appimage-log", str(appimage_log)]
        if subprocess.run(cmd).returncode:
            bad.append("Harness gate (check_harness.py) failed: an installer does not ship the pinned Harness; see the lines above")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    rp.add_plan_argument(ap)
    ap.add_argument("--upload", required=True, type=Path)
    ap.add_argument("--pub", type=Path, default=None, help="public key file of a TEST run; without it the feeds must be signed by the plan's release key")
    ap.add_argument("--heads", action="store_true", help="HEAD every absolute url (needs the network)")
    ap.add_argument("--src", type=Path, default=None, help="the release worktree (default: the checkout this script is in)")
    ap.add_argument("--win-folder", type=Path, default=None)
    ap.add_argument("--appimage-log", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        plan = rp.load_plan(a.plan, a.manifest)
    except (rp.PlanError, OSError, ValueError) as e:
        print("PLAN REFUSED: %s" % e)
        return 2
    bad = check(a.upload, plan, a.pub, a.heads, a.src, a.win_folder, a.appimage_log)
    if bad:
        print("CHECK RELEASE FAILED:")
        for b in bad:
            print("  -", b)
        return 1
    print("CHECK RELEASE OK (%s, commit %s)" % (plan["tag"], plan["commit"][:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
