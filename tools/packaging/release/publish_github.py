#!/usr/bin/env python3
"""Publish a release to GitHub, one stage per call. Every stage is safe to re-run. NOTHING here runs by itself.

    python -I publish_github.py --plan release-plan.json --root <folder with UPLOAD/, ASSETS.txt, UPLOAD-ORDER.txt> --stage <name> [--confirm-stage <name>]
        [--notes <release-body.md>] [--src <release worktree>] [--pub <release feed-key.pub.json>] [--gh gh | '["python","fake_gh.py"]']
        [--remote-url <url>] [--latest-url <url>]

Stages, in order:
  check     read-only: the upload folder against ASSETS.txt and UPLOAD-ORDER.txt (sizes, strata-feed.json last), origin/main, the tag, the release,
            the worktree HEAD = the plan's commit, an `expected_main` commit of the plan is an ancestor of it (the push is a fast-forward)
  git       WRITES: push the release commit to main (fast-forward only), annotated tag <tag> on it (tagger Niko1221, no trailers), push the tag
  draft     WRITES: gh release create <tag> --draft with the release body (invisible to users and to releases/latest)
  upload    WRITES: all assets into the draft in UPLOAD-ORDER.txt order (archives 4 in parallel, then the tail files strictly one by one, strata-feed.json LAST);
            then every asset size is compared with ASSETS.txt
  flip      WRITES: gh release edit --draft=false --latest   <- from here users see the release (the point of no return)
  verify    read-only: the live feeds verified with the shipped verifier, latest.json, every url HEAD
  docker    WRITES: the docker-images.yml dispatches named by the plan's docker_flavors
A stage that writes refuses to run unless `--confirm-stage <the same name>` is given: the call itself says it is meant. check and verify never need it.
The repository comes from the plan; `gh` is the GitHub CLI (--gh names another program, for tests). No token is read or printed: gh and git use their own login.
Standard library only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_plan as rp  # noqa: E402

WRITING = ("gate", "git", "draft", "upload", "flip", "docker")
STAGES = ("check", "gate", "git", "draft", "upload", "flip", "verify", "docker")
GATE_WORKFLOWS = ("check.yml", "snapshot.yml", "backends.yml")
TAIL_STRICT = {
    "install.sh", "install.ps1", "install-manifest.txt", "latest.json", "SHA256SUMS.txt",
    "strata-feed.json.sig", "strata-feed-linux-aarch64.json.sig", "strata-feed-linux-aarch64.json", "strata-feed.json",
}


def parse_gate_exceptions(items) -> list[tuple[str, str]]:
    """N1: parse `--gate-exception TEST:REASON` pairs; both test name and reason must be non-empty."""
    out: list[tuple[str, str]] = []
    for raw in items or ():
        text = str(raw or "").strip()
        test_name, sep, reason = text.partition(":")
        if not sep or not test_name.strip() or not reason.strip():
            raise SystemExit(
                f"invalid --gate-exception {raw!r}: expected 'TEST:REASON' with a named test and non-empty reason"
            )
        out.append((test_name.strip(), reason.strip()))
    return out


def format_gate_exceptions_md(exceptions: list[tuple[str, str]]) -> str:
    """Render documented CI gate exceptions for inclusion in release notes."""
    if not exceptions:
        return ""
    lines = ["## CI gate exceptions", ""]
    for test_name, reason in exceptions:
        lines.append(f"- `{test_name}`: {reason}")
    return "\n".join(lines) + "\n"


def check_gate_runs(runs_by_workflow: dict[str, dict | None], *, commit: str,
                    exceptions: list[tuple[str, str]] = ()) -> list[str]:
    """N1: evaluate workflow runs for `gate/<tag>` against `commit`.
    Returns a list of blocking problems (empty when all GATE_WORKFLOWS are completed/success or explicitly excepted)."""
    excepted = {t.lower(): r for t, r in exceptions}
    problems: list[str] = []
    for wf in GATE_WORKFLOWS:
        run = runs_by_workflow.get(wf)
        if not isinstance(run, dict):
            problems.append(f"{wf}: missing run for commit {commit[:12]}")
            continue
        sha = str(run.get("headSha") or run.get("head_sha") or "")
        if sha and sha != commit:
            problems.append(f"{wf}: run headSha {sha[:12]} != release commit {commit[:12]}")
            continue
        status = str(run.get("status") or "").lower()
        conclusion = str(run.get("conclusion") or "").lower()
        if status != "completed":
            problems.append(f"{wf}: still {status or 'unknown'} (not completed)")
            continue
        if conclusion != "success":
            if wf.lower() in excepted or any(k.startswith(wf.lower() + ":") for k in excepted):
                continue
            problems.append(f"{wf}: conclusion is {conclusion or 'unknown'} (expected success)")
    return problems


class Publisher:
    def __init__(self, plan, root: Path, src: Path, gh, notes=None, pub=None, remote_url=None, latest_url=None,
                 retry_wait=15, log=print, gate_exceptions=(), gate_timeout=3600, gate_poll=15, require_gate=False):
        self.plan, self.root, self.src, self.gh = plan, Path(root), Path(src), list(gh)
        self.up = self.root / "UPLOAD"
        self.repo, self.tag, self.commit = plan["repo"], plan["tag"], plan["commit"]
        self.notes, self.pub = notes, pub
        self.remote = remote_url or "https://github.com/%s" % self.repo
        self.latest = (latest_url or "https://github.com/%s/releases/latest/download/" % self.repo).rstrip("/") + "/"
        self.retry_wait, self.log = retry_wait, log
        self.gate_exceptions = parse_gate_exceptions(gate_exceptions)
        self.gate_timeout = int(gate_timeout)
        self.gate_poll = max(1, int(gate_poll))
        self.require_gate = bool(require_gate)

    @property
    def gate_branch(self) -> str:
        return "gate/%s" % self.tag

    # -- helpers
    def sh(self, cmd, label, ok=(0,)):
        self.log("\n=== %s ===" % label)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.stdout:
            self.log(r.stdout.strip())
        if r.stderr:
            self.log(r.stderr.strip())
        if r.returncode not in ok:
            raise SystemExit("FAILED (%s): %s" % (r.returncode, label))
        return r.stdout

    def ghc(self, *args):
        return [*self.gh, *args]

    def order_list(self):
        order = [ln.strip() for ln in (self.root / "UPLOAD-ORDER.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if order[-1] != "strata-feed.json":
            raise SystemExit("the last asset is %s, it must be strata-feed.json" % order[-1])
        if set(order) != {p.name for p in self.up.iterdir() if p.is_file()}:
            raise SystemExit("UPLOAD-ORDER.txt and the UPLOAD folder disagree")
        return order

    def assets_txt(self):
        out = {}
        for line in (self.root / "ASSETS.txt").read_text(encoding="utf-8").replace("\r", "").splitlines():
            p = line.split()
            if len(p) >= 3:
                out[p[-1]] = int(p[0])
        return out

    def remote_ref(self, ref):
        out = self.sh(["git", "ls-remote", self.remote, ref], "ls-remote " + ref).split()
        return out[0] if out else ""

    # -- stages
    def stage_check(self):
        order, want = self.order_list(), self.assets_txt()
        for n in order:
            if (self.up / n).stat().st_size != want.get(n):
                raise SystemExit("%s: %d != ASSETS.txt %s" % (n, (self.up / n).stat().st_size, want.get(n)))
        self.log("%d files in %s, sizes equal ASSETS.txt, strata-feed.json last" % (len(order), self.up))
        rem = self.remote_ref("refs/heads/main")
        self.log("origin/main %s (expected %s or %s)" % (rem, " / ".join(self.plan["expected_main"]) or "-", self.commit))
        if self.remote_ref("refs/tags/%s" % self.tag):
            self.log("the tag %s EXISTS on the remote" % self.tag)
        r = subprocess.run(self.ghc("release", "view", self.tag, "--repo", self.repo, "--json", "isDraft,assets"), capture_output=True, text=True)
        self.log("release %s %s" % (self.tag, "exists" if r.returncode == 0 else "does not exist yet"))
        head = self.sh(["git", "-C", str(self.src), "rev-parse", "HEAD"], "worktree HEAD").strip()
        if head != self.commit:
            raise SystemExit("worktree HEAD %s != the plan's commit %s" % (head, self.commit))
        if rem not in (self.commit, *self.plan["expected_main"]):
            raise SystemExit("STOP: origin/main is %s, the plan expects %s" % (rem, " or ".join(self.plan["expected_main"]) or "(nothing)"))
        if rem != self.commit:
            self.sh(["git", "-C", str(self.src), "merge-base", "--is-ancestor", rem, self.commit], "origin/main is an ancestor of the release commit (fast-forward)")

    def _latest_gate_runs(self) -> dict[str, dict | None]:
        out: dict[str, dict | None] = {}
        for wf in GATE_WORKFLOWS:
            r = subprocess.run(
                self.ghc("run", "list", "--repo", self.repo, "--workflow", wf, "--branch", self.gate_branch,
                         "--limit", "5", "--json", "databaseId,headSha,status,conclusion,url"),
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                out[wf] = None
                continue
            try:
                rows = json.loads(r.stdout or "[]")
            except ValueError:
                out[wf] = None
                continue
            match = next((row for row in rows if isinstance(row, dict) and row.get("headSha") == self.commit), None)
            out[wf] = match or (rows[0] if rows else None)
        return out

    def verify_gate_green(self) -> None:
        """N1: refuse release unless check.yml, snapshot.yml, and backends.yml are green on `gate/<tag>` for `self.commit`."""
        runs = self._latest_gate_runs()
        problems = check_gate_runs(runs, commit=self.commit, exceptions=self.gate_exceptions)
        if problems:
            raise SystemExit("CI GATE FAILED on %s (%s):\n  - %s" % (
                self.gate_branch, self.commit[:12], "\n  - ".join(problems)))
        self.log("CI GATE GREEN on %s for %s (%s)" % (self.gate_branch, self.commit[:12], ", ".join(GATE_WORKFLOWS)))

    def stage_gate(self):
        """N1: push the release commit to `gate/<tag>`, dispatch check.yml / snapshot.yml / backends.yml via `gh workflow run`,
        wait until all three finish, and abort if any workflow is red, running, or missing."""
        self.sh(["git", "-C", str(self.src), "push", self.remote, "%s:refs/heads/%s" % (self.commit, self.gate_branch)],
                "git push " + self.gate_branch)
        for wf in GATE_WORKFLOWS:
            self.sh(self.ghc("workflow", "run", wf, "--repo", self.repo, "--ref", self.gate_branch),
                    "gh workflow run %s on %s" % (wf, self.gate_branch))
        deadline = time.monotonic() + self.gate_timeout
        while True:
            runs = self._latest_gate_runs()
            pending = [
                wf for wf in GATE_WORKFLOWS
                if not isinstance(runs.get(wf), dict)
                or str(runs[wf].get("headSha") or "") != self.commit
                or str(runs[wf].get("status") or "").lower() != "completed"
            ]
            if not pending:
                break
            if time.monotonic() >= deadline:
                raise SystemExit("CI GATE TIMEOUT waiting on %s: %s" % (self.gate_branch, ", ".join(pending)))
            self.log("waiting for %s on %s ..." % (", ".join(pending), self.gate_branch))
            time.sleep(self.gate_poll)
        problems = check_gate_runs(runs, commit=self.commit, exceptions=self.gate_exceptions)
        if problems:
            raise SystemExit("CI GATE FAILED on %s (%s):\n  - %s" % (
                self.gate_branch, self.commit[:12], "\n  - ".join(problems)))
        self.log("CI GATE GREEN on %s (%s)" % (self.gate_branch, ", ".join(GATE_WORKFLOWS)))

    def stage_git(self):
        if self.require_gate:
            self.verify_gate_green()
        rem = self.remote_ref("refs/heads/main")
        if rem not in (self.commit, *self.plan["expected_main"]):
            raise SystemExit("STOP: origin/main is %s, the plan expects %s" % (rem, " or ".join(self.plan["expected_main"]) or "(nothing)"))
        if rem != self.commit:
            self.sh(["git", "-C", str(self.src), "push", self.remote, "%s:refs/heads/main" % self.commit], "git push main (fast-forward)")
        have = subprocess.run(["git", "-C", str(self.src), "rev-parse", "-q", "--verify", "refs/tags/%s" % self.tag], capture_output=True, text=True)
        if have.returncode != 0:
            self.sh(["git", "-C", str(self.src), "-c", "user.name=Niko1221", "-c", "user.email=Niko1221@users.noreply.github.com",
                     "tag", "-a", self.tag, self.commit, "-m", "Strata %s" % self.plan["app_version"]], "create annotated tag " + self.tag)
        tagged = self.sh(["git", "-C", str(self.src), "rev-parse", "%s^{commit}" % self.tag], "tag target").strip()
        if tagged != self.commit:
            raise SystemExit("%s points at %s" % (self.tag, tagged))
        if not self.remote_ref("refs/tags/%s" % self.tag):
            self.sh(["git", "-C", str(self.src), "push", self.remote, self.tag], "git push " + self.tag)

    def stage_draft(self):
        if not self.notes:
            raise SystemExit("--notes <release body .md> is required for the draft stage")
        text = Path(self.notes).read_text(encoding="utf-8")
        title = "Strata %s" % self.plan["app_version"]
        if text.splitlines()[0] != "# " + title:
            raise SystemExit("bad title line: %s (want '# %s')" % (text.splitlines()[0], title))
        if "<<" in text or "[table of files and sizes" in text:
            raise SystemExit("the release body still has an unresolved <<marker>> or the empty downloads table (fill_body.py)")
        for word in self.plan["body_forbidden_words"]:
            if word.lower() in text.lower():
                raise SystemExit("the release body must not mention %s" % word)
        if self.gate_exceptions:
            for test_name, reason in self.gate_exceptions:
                if test_name not in text or reason not in text:
                    raise SystemExit(
                        "gate exception %r:%r must be documented in the release notes (--notes)" % (test_name, reason)
                    )
        chk = subprocess.run(self.ghc("release", "view", self.tag, "--repo", self.repo), capture_output=True, text=True)
        if chk.returncode != 0:
            self.sh(self.ghc("release", "create", self.tag, "--repo", self.repo, "--title", title, "--notes-file", str(self.notes), "--draft", "--verify-tag"), "gh release create (draft)")
        else:
            self.log("the release %s exists already: nothing to create" % self.tag)

    def upload_one(self, idx, total, fname, have):
        fpath = self.up / fname
        size = fpath.stat().st_size
        if have.get(fname) == size:
            self.log("[%d/%d] skip (already uploaded, %s B) %s" % (idx, total, format(size, ","), fname))
            return
        for attempt in range(1, 5):
            t0 = time.time()
            r = subprocess.run(self.ghc("release", "upload", self.tag, str(fpath), "--repo", self.repo, "--clobber"), capture_output=True, text=True)
            if r.returncode == 0:
                self.log("[%d/%d] ok %s (%s B, %.1fs, try %d)" % (idx, total, fname, format(size, ","), time.time() - t0, attempt))
                return
            self.log("[%d/%d] retry %s (try %d failed: %s)" % (idx, total, fname, attempt, r.stderr.strip()))
            time.sleep(self.retry_wait)
        raise SystemExit("STOP: upload failed for %s" % fname)

    def stage_upload(self):
        order = self.order_list()
        info = json.loads(self.sh(self.ghc("release", "view", self.tag, "--repo", self.repo, "--json", "assets,isDraft"), "list release assets"))
        if not info["isDraft"]:
            raise SystemExit("STOP: the release is not a draft any more (uploads go into the draft before the flip)")
        have = {x["name"]: x["size"] for x in info.get("assets", [])}
        bulk = [(i, fn) for i, fn in enumerate(order, 1) if fn not in TAIL_STRICT]
        tail = [(i, fn) for i, fn in enumerate(order, 1) if fn in TAIL_STRICT]
        self.log("=== %d archive / .sig assets, 4 in parallel ===" % len(bulk))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for fut in concurrent.futures.as_completed([pool.submit(self.upload_one, i, len(order), fn, have) for i, fn in bulk]):
                fut.result()
        self.log("=== %d tail files strictly one by one, strata-feed.json LAST ===" % len(tail))
        for i, fn in tail:
            self.upload_one(i, len(order), fn, have)
        got = {x["name"]: x["size"] for x in json.loads(self.sh(self.ghc("release", "view", self.tag, "--repo", self.repo, "--json", "assets"), "verify assets"))["assets"]}
        if len(got) != len(order):
            raise SystemExit("the release has %d assets, want %d" % (len(got), len(order)))
        for fn in order:
            if got.get(fn) != (self.up / fn).stat().st_size:
                raise SystemExit("size mismatch on %s: %s != %s" % (fn, got.get(fn), (self.up / fn).stat().st_size))
        self.log("All %d assets verified by size." % len(order))

    def stage_flip(self):
        if self.require_gate:
            self.verify_gate_green()
        info = json.loads(self.sh(self.ghc("release", "view", self.tag, "--repo", self.repo, "--json", "assets,isDraft"), "pre-flip check"))
        if not info["isDraft"]:
            raise SystemExit("already public")
        if len(info["assets"]) != len(self.order_list()):
            raise SystemExit("not all assets are in the draft: refusing to flip")
        self.sh(self.ghc("release", "edit", self.tag, "--repo", self.repo, "--draft=false", "--latest"), "flip %s public + latest" % self.tag)

    def head(self, url):
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "strata-publish-check"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, int(r.headers.get("Content-Length") or -1)

    def shipped_keys(self):
        """The public keys Control ships with (terminal/strata_control/update_keys.json of the release worktree): what the feeds of a real release must verify against."""
        return self.src / "terminal" / "strata_control" / "update_keys.json"

    def stage_verify(self):
        for feed_name in rp.FEEDS:
            cmd = [sys.executable, "-I", str(self.src / "tools" / "packaging" / "feed_tool.py"), "verify-feed", self.latest + feed_name]
            cmd += ["--pub", str(self.pub or self.shipped_keys())]            # verify-feed needs a key file: the tree's shipped release keys unless a test run names its own
            self.sh(cmd, "feed_tool verify-feed (%s) from GitHub" % feed_name)
        order, want = self.order_list(), self.assets_txt()
        bad = []
        for n in order:
            try:
                st, ln = self.head(self.latest + n)
            except Exception as e:  # noqa: BLE001
                bad.append("%s: %s" % (n, e))
                continue
            if st != 200 or ln != want[n]:
                bad.append("%s: HTTP %s length %s want %s" % (n, st, ln, want[n]))
        self.log("HEAD %d urls under releases/latest/download: %d ok, %d bad" % (len(order), len(order) - len(bad), len(bad)))
        for b in bad:
            self.log("  BAD " + b)
        lj = json.loads(urllib.request.urlopen(self.latest + "latest.json", timeout=60).read())
        self.log("latest.json version %s platforms %s" % (lj.get("version"), sorted(lj.get("platforms", {}))))
        if bad or lj.get("version") != self.plan["app_version"]:
            raise SystemExit("VERIFY FAILED")
        self.log("LIVE VERIFY OK")

    def stage_docker(self):
        if not self.plan["docker_flavors"]:
            raise SystemExit("the plan has no docker_flavors")
        for flavors in self.plan["docker_flavors"]:
            self.sh(self.ghc("workflow", "run", "docker-images.yml", "--repo", self.repo, "-f", "release_tag=%s" % self.tag, "-f", "flavors=%s" % ",".join(flavors),
                             "-f", "push=true", "-f", "latest=true"), "dispatch docker-images.yml (%s)" % ",".join(flavors))

    def run(self, stage):
        getattr(self, "stage_" + stage)()


def parse_gh(text):
    if text.startswith("["):
        return json.loads(text)
    return [text]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    rp.add_plan_argument(ap)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--confirm-stage", default=None, help="must repeat the stage name for a stage that writes (%s)" % ", ".join(WRITING))
    ap.add_argument("--notes", type=Path, default=None)
    ap.add_argument("--src", type=Path, default=rp.REPO)
    ap.add_argument("--pub", type=Path, default=None, help="public feed key file for the verify stage (default: terminal/strata_control/update_keys.json of --src, the keys shipped with Control)")
    ap.add_argument("--gh", default="gh", help="the GitHub CLI program (or a JSON list for another command)")
    ap.add_argument("--remote-url", default=None)
    ap.add_argument("--latest-url", default=None)
    ap.add_argument("--gate-exception", action="append", default=[], help="N1: allow a specific failing gate check as TEST:REASON (must appear in --notes)")
    ap.add_argument("--gate-timeout", type=int, default=3600, help="seconds to wait for gate/<tag> workflows (default 3600)")
    ap.add_argument("--gate-poll", type=int, default=15, help="seconds between gate/<tag> poll checks (default 15)")
    ap.add_argument("--require-gate", action="store_true", help="require green gate/<tag> checks before git/flip stages")
    a = ap.parse_args(argv)
    try:
        plan = rp.load_plan(a.plan, a.manifest)
    except (rp.PlanError, OSError, ValueError) as e:
        sys.exit("PLAN REFUSED: %s" % e)
    if a.stage in WRITING and a.confirm_stage != a.stage:
        sys.exit("the stage %r writes to GitHub: repeat it as --confirm-stage %s to run it" % (a.stage, a.stage))
    Publisher(plan, a.root, a.src, parse_gh(a.gh), a.notes, a.pub, a.remote_url, a.latest_url,
              gate_exceptions=a.gate_exception, gate_timeout=a.gate_timeout, gate_poll=a.gate_poll,
              require_gate=a.require_gate).run(a.stage)
    print("\nSTAGE %s: done" % a.stage, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
