#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).with_name("workflow.py")


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def run(repo: Path, *args: str) -> tuple[int, dict]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    result = subprocess.run([sys.executable, str(CLI), *args, "--repo", str(repo)], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if not result.stdout.strip():
        return result.returncode, {"stderr": result.stderr}
    return result.returncode, json.loads(result.stdout)


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="workflow-test-"))
        self.repo = self.root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q", "-b", "main")
        git(self.repo, "config", "user.name", "Workflow Test")
        git(self.repo, "config", "user.email", "workflow@example.invalid")
        (self.repo / "base.txt").write_text("base\n", encoding="utf-8")
        git(self.repo, "add", "base.txt")
        git(self.repo, "commit", "-q", "-m", "base")
        git(self.repo, "branch", "task/T1")
        docs = self.repo / "docs/workflow"
        (docs / "locks").mkdir(parents=True)
        (docs / "tasks/T1").mkdir(parents=True)
        (docs / "participants.json").write_text(json.dumps({
            "A": "A-session", "H": "H-session", "N": "N-session",
        }), encoding="utf-8")
        (docs / "state.json").write_text(json.dumps({"version": 1, "tasks": {}}), encoding="utf-8")
        (docs / "events.jsonl").write_text("", encoding="utf-8")
        self.base = git(self.repo, "rev-parse", "HEAD")

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def artifact(self, name: str, author: str, status: str | None = None) -> str:
        path = self.repo / f"docs/workflow/tasks/T1/{name}.md"
        path.write_text(f"# {name}\n", encoding="utf-8")
        args = ["record", "--task-id", "T1", "--name", name, "--path", str(path.relative_to(self.repo)), "--author", author]
        if status:
            args += ["--status", status]
        code, data = run(self.repo, *args)
        self.assertEqual(code, 0, data)
        return str(path.relative_to(self.repo))

    def cleanup_data(self) -> dict:
        return {
            "taskId": "T1",
            "status": "PASS",
            "before": {"branches": ["main", "task/T1", "task/old"], "worktrees": ["main", "old"]},
            "after": {"branches": ["main", "task/T1"], "worktrees": ["main"]},
            "deletedBranches": ["task/old"],
            "removedWorktrees": ["old"],
            "keptBranches": ["main", "task/T1"],
            "toolsDocsOnly": ["tools/", "docs/"],
            "bundleVerify": "PASS",
            "zipCrc": "PASS",
            "dirtyWorktrees": [],
            "remoteMutated": False,
            "postState": {"branches": ["main", "task/T1"], "worktrees": ["main"]},
        }

    def record_cleanup(self, report: dict) -> None:
        path = self.repo / "docs/workflow/tasks/T1/CLEANUP_REPORT.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        code, data = run(self.repo, "record", "--task-id", "T1", "--name", "CLEANUP_REPORT",
                         "--path", str(path.relative_to(self.repo)), "--author", "A", "--status", "PASS")
        self.assertEqual(code, 0, data)

    def diagram(self, kind: str, author: str) -> str:
        spec_name = "idea.json" if kind == "idea" else "algorithm.json"
        output_name = "idea-flow.mmd" if kind == "idea" else "algorithm-flow.mmd"
        spec = self.repo / f"docs/workflow/tasks/T1/{spec_name}"
        spec.write_text(json.dumps({
            "taskId": "T1",
            "title": "Идея" if kind == "idea" else "Алгоритм",
            "nodes": [
                {"id": "start", "label": "Старт", "shape": "start"},
                {"id": "route", "label": "Выбор", "shape": "decision"},
                {"id": "finish", "label": "Завершение", "shape": "end"},
            ],
            "edges": [
                {"from": "start", "to": "route"},
                {"from": "route", "to": "finish", "label": "да"},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        code, data = run(self.repo, "diagram", "--task-id", "T1", "--kind", kind,
                         "--spec", str(spec.relative_to(self.repo)),
                         "--out", f"docs/workflow/tasks/T1/{output_name}", "--author", author)
        self.assertEqual(code, 0, data)
        return f"docs/workflow/tasks/T1/{output_name}"

    def metrics(self, decision: str = "progress") -> None:
        path = self.repo / "docs/workflow/tasks/T1/metrics.json"
        path.write_text(json.dumps({
            "taskId": "T1",
            "metrics": {
                "32k": {"profile": "p", "baseline": {"window": "32k", "profile": "p"}, "runs": [{"window": "32k", "value": 1} for _ in range(3)], "decision": "pass"},
                "160k": {"profile": "p", "baseline": {"window": "160k", "profile": "p"}, "runs": [{"window": "160k", "value": 2}], "decision": decision},
                "200k": {"profile": "p", "baseline": {"window": "200k", "profile": "p"}, "runs": [{"window": "200k", "value": 2}], "decision": decision},
            },
        }), encoding="utf-8")
        code, data = run(self.repo, "metrics", "--task-id", "T1", "--file", str(path))
        self.assertEqual(code, 0, data)

    def prepare(self, decision: str = "progress", review: bool = True) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        self.artifact("TASK_IDEA", "A")
        self.diagram("idea", "A")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G1")
        self.assertEqual(code, 0, data)
        self.artifact("IMPL_PLAN", "H")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G2")
        self.assertEqual(code, 0, data)
        self.artifact("PATCH", "H")
        self.artifact("DOC_IMPL", "H")
        self.diagram("algorithm", "H")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G3")
        self.assertEqual(code, 0, data)
        self.metrics(decision)
        self.artifact("FAST_RUN_REPORT", "A")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G4")
        self.assertEqual(code, 0, data)
        if not review:
            return
        report = self.repo / "docs/workflow/tasks/T1/REVIEW_REPORT.md"
        report.write_text("# review\n", encoding="utf-8")
        code, data = run(self.repo, "review", "--task-id", "T1", "--verdict", "CODE_APPROVED", "--report", str(report.relative_to(self.repo)))
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G5")
        self.assertEqual(code, 0, data)

    def reach_merged(self) -> None:
        self.prepare()
        self.artifact("FULL_RUN_REPORT", "A")
        self.artifact("INTEGRATION_REPORT", "A", "INTEGRATION_APPROVED")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "UPSTREAM_PR_CHECK")
        self.assertEqual(code, 0, data)
        self.artifact("UPSTREAM_PR_CHECK", "A", "pass")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "MERGED")
        self.assertEqual(code, 0, data)

    def reach_archived(self) -> None:
        self.prepare("no_change")
        self.artifact("DECISION_RECORD", "A")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "ARCHIVED")
        self.assertEqual(code, 0, data)

    def test_happy_path_to_merged(self) -> None:
        self.prepare()
        self.artifact("FULL_RUN_REPORT", "A")
        self.artifact("INTEGRATION_REPORT", "A", "INTEGRATION_APPROVED")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "UPSTREAM_PR_CHECK")
        self.assertEqual(code, 0, data)
        self.artifact("UPSTREAM_PR_CHECK", "A", "pass")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "MERGED")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 0, data)

    def test_cleanup_happy_path_from_merged(self) -> None:
        self.reach_merged()
        self.record_cleanup(self.cleanup_data())
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "CLEANUP")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 0, data)

    def test_cleanup_happy_path_from_archived(self) -> None:
        self.reach_archived()
        self.record_cleanup(self.cleanup_data())
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "CLEANUP")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 0, data)

    def test_cleanup_report_required_and_invalid_cases(self) -> None:
        self.reach_merged()
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "CLEANUP")
        self.assertEqual(code, 1, data)
        self.assertIn("CLEANUP_REPORT", data["error"])
        cases = (
            ("status", lambda report: report.update(status="FAIL")),
            ("remote", lambda report: report.update(remoteMutated=True)),
            ("kept-main", lambda report: report.update(keptBranches=["task/T1"])),
            ("kept-task", lambda report: report.update(keptBranches=["main"])),
            ("delete-main", lambda report: report.update(deletedBranches=["main"])),
            ("before", lambda report: report.pop("before")),
            ("zip-dirty", lambda report: (report.update(zipCrc="FAIL"), report.update(dirtyWorktrees=["old"]))),
            ("post-main", lambda report: report["postState"].update(branches=["task/T1"])),
            ("post-task", lambda report: report["postState"].update(branches=["main"])),
            ("post-state", lambda report: report["postState"]["branches"].append("task/old")),
            ("after-branch", lambda report: report["after"]["branches"].append("task/old")),
            ("post-worktree", lambda report: report["postState"]["worktrees"].append("old")),
            ("after-worktree", lambda report: report["after"]["worktrees"].append("old")),
        )
        for name, mutate in cases:
            with self.subTest(name=name):
                report = self.cleanup_data()
                mutate(report)
                self.record_cleanup(report)
                code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "CLEANUP")
                self.assertEqual(code, 1, data)

    def test_cleanup_validate_rechecks_report(self) -> None:
        self.reach_merged()
        report = self.cleanup_data()
        self.record_cleanup(report)
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "CLEANUP")
        self.assertEqual(code, 0, data)
        report["remoteMutated"] = True
        self.record_cleanup(report)
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 1, data)
        self.assertIn("remote", data["error"])

    def test_cleanup_report_template_and_suffix(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        self.assertTrue((self.repo / "docs/workflow/tasks/T1/CLEANUP_REPORT.json").is_file())
        wrong = self.repo / "docs/workflow/tasks/T1/CLEANUP_REPORT.md"
        wrong.write_text("{}\n", encoding="utf-8")
        code, data = run(self.repo, "record", "--task-id", "T1", "--name", "CLEANUP_REPORT",
                         "--path", str(wrong.relative_to(self.repo)), "--author", "A")
        self.assertEqual(code, 1, data)
        self.assertIn(".json", data["error"])

    def test_no_change_archives(self) -> None:
        self.prepare("no_change")
        self.artifact("DECISION_RECORD", "A")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "ARCHIVED")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "status", "--task-id", "T1")
        self.assertEqual(data["task"]["integration"]["verdict"], "ARCHIVED")
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "UPSTREAM_PR_CHECK")
        self.assertEqual(code, 1, data)

    def test_skip_gate_blocked(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G2")
        self.assertEqual(code, 1, data)

    def test_self_approval_blocked(self) -> None:
        participants = self.repo / "docs/workflow/participants.json"
        participants.write_text(json.dumps({"A": "A", "H": "same", "N": "same"}), encoding="utf-8")
        self.prepare(review=False)
        report = self.repo / "docs/workflow/tasks/T1/REVIEW_REPORT.md"
        report.write_text("# review\n", encoding="utf-8")
        code, data = run(self.repo, "review", "--task-id", "T1", "--verdict", "CODE_APPROVED", "--report", str(report.relative_to(self.repo)))
        self.assertEqual(code, 1, data)
        self.assertIn("self-approval", data["error"])

    def test_cross_context_metrics_blocked(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        path = self.repo / "docs/workflow/tasks/T1/bad-metrics.json"
        path.write_text(json.dumps({
            "taskId": "T1",
            "metrics": {"160k": {"profile": "p", "baseline": {"window": "200k", "profile": "p"}, "runs": [{"window": "160k"}], "decision": "progress"}},
        }), encoding="utf-8")
        code, data = run(self.repo, "metrics", "--task-id", "T1", "--file", str(path))
        self.assertEqual(code, 1, data)
        self.assertIn("baseline", data["error"])

    def test_missing_idea_diagram_blocks_g1(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        self.artifact("TASK_IDEA", "A")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G1")
        self.assertEqual(code, 1, data)
        self.assertIn("IDEA", data["error"])

    def test_missing_algorithm_diagram_blocks_g3(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        self.artifact("TASK_IDEA", "A")
        self.diagram("idea", "A")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G1")
        self.assertEqual(code, 0, data)
        self.artifact("IMPL_PLAN", "H")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G2")
        self.assertEqual(code, 0, data)
        self.artifact("PATCH", "H")
        self.artifact("DOC_IMPL", "H")
        code, data = run(self.repo, "transition", "--task-id", "T1", "--to", "G3")
        self.assertEqual(code, 1, data)
        self.assertIn("ALGORITHM", data["error"])

    def test_diagram_role_and_spec_validation(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        code, data = run(self.repo, "diagram", "--task-id", "T1", "--kind", "idea",
                         "--spec", "docs/workflow/tasks/T1/idea.json",
                         "--out", "docs/workflow/tasks/T1/idea-flow.mmd", "--author", "H")
        self.assertEqual(code, 1, data)
        self.assertIn("должен создать A", data["error"])
        spec = self.repo / "docs/workflow/tasks/T1/idea.json"
        spec.write_text(json.dumps({
            "taskId": "T1", "title": "Битая идея",
            "nodes": [{"id": "same", "label": "A"}, {"id": "same", "label": "B"}],
            "edges": [{"from": "same", "to": "same"}],
        }), encoding="utf-8")
        code, data = run(self.repo, "diagram", "--task-id", "T1", "--kind", "idea",
                         "--spec", "docs/workflow/tasks/T1/idea.json",
                         "--out", "docs/workflow/tasks/T1/idea-flow.mmd", "--author", "A")
        self.assertEqual(code, 1, data)
        self.assertIn("duplicate", data["error"])

    def test_diagram_record_requires_task_local_path(self) -> None:
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 0, data)
        foreign = self.repo / "docs/workflow/foreign.json"
        foreign.write_text("{}", encoding="utf-8")
        code, data = run(self.repo, "record", "--task-id", "T1", "--name", "IDEA",
                         "--path", "docs/workflow/foreign.json", "--author", "A")
        self.assertEqual(code, 1, data)
        self.assertIn("каталоге задачи", data["error"])
        wrong_suffix = self.repo / "docs/workflow/tasks/T1/idea.txt"
        wrong_suffix.write_text("{}", encoding="utf-8")
        code, data = run(self.repo, "record", "--task-id", "T1", "--name", "IDEA",
                         "--path", "docs/workflow/tasks/T1/idea.txt", "--author", "A")
        self.assertEqual(code, 1, data)
        self.assertIn(".json", data["error"])

    def test_diagram_tamper_and_spec_mismatch_blocked(self) -> None:
        self.prepare()
        diagram = self.repo / "docs/workflow/tasks/T1/algorithm-flow.mmd"
        diagram.write_text("flowchart TD\n  wrong[\"Changed\"]\n", encoding="utf-8")
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 1, data)
        self.assertIn("ALGORITHM_DIAGRAM", data["error"])
        self.diagram("algorithm", "H")
        spec = self.repo / "docs/workflow/tasks/T1/algorithm.json"
        data = json.loads(spec.read_text(encoding="utf-8"))
        data["nodes"][1]["label"] = "Другой выбор"
        spec.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        code, result = run(self.repo, "record", "--task-id", "T1", "--name", "ALGORITHM",
                           "--path", "docs/workflow/tasks/T1/algorithm.json", "--author", "H")
        self.assertEqual(code, 0, result)
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 1, data)
        self.assertIn("не соответствует", data["error"])

    def test_hook_requires_supervised_handoff_and_ack(self) -> None:
        hook = Path(__file__).with_name("workflow_hook.ps1").read_text(encoding="utf-8")
        self.assertIn("callbackMode=supervise", hook)
        self.assertIn("отправлять ACK", hook)
        self.assertIn("путь+SHA+статус", hook)
        self.assertIn("callback завершения не равен APPROVED", hook)

    def test_hook_cleanup_permissions_contract(self) -> None:
        hook = Path(__file__).with_name("workflow_hook.ps1").read_text(encoding="utf-8")
        self.assertIn("function Test-GitInvocation", hook)
        self.assertIn("function Read-ShellTokens", hook)
        self.assertIn("function Test-ShellWrapper", hook)
        self.assertIn("function Get-GitCommand", hook)
        self.assertIn("Check-BuildDeniedForNonA", hook)
        self.assertIn("Check-BuildDeniedForAllRoles", hook)
        self.assertIn("^python(?:[23](?:\\.\\d+)*)?$|^pythonw", hook)
        self.assertIn("^py(?:w(?:[23](?:\\.\\d+)*)?)?$", hook)
        self.assertIn("$safePrefix", hook)
        self.assertIn("--no-pager --no-optional-locks -c core.fsmonitor=false", hook)
        self.assertIn("--no-ext-diff --no-textconv", hook)
        self.assertNotIn('"$safePrefix status', hook)
        self.assertIn('"$diffPrefix --cached', hook)
        self.assertIn('"$diffPrefix $ref $ref', hook)
        self.assertIn('"$safePrefix merge-base (?:--is-ancestor )?$ref $ref"', hook)
        self.assertNotIn("function Test-GitMutation", hook)
        self.assertNotIn("function Test-CleanupMutation", hook)
        self.assertNotIn("function Test-WorktreeAdd", hook)
        self.assertIn("Kind = 'Invalid'", hook)
        self.assertIn("git-команда не входит в strict allowlist", hook)
        self.assertIn("Check-GitDeniedForAllRoles", hook)
        self.assertIn("Check-GitReadOnlyForAllRoles", hook)
        self.assertIn("(?:-D|-d|--delete)", hook)
        self.assertIn("A branch list разрешён", hook)
        self.assertIn("A worktree list разрешён", hook)
        self.assertIn("A worktree add разрешён", hook)
        self.assertIn("H worktree add запрещён", hook)
        self.assertIn("N worktree add запрещён", hook)
        self.assertIn("A compound cleanup запрещён", hook)
        self.assertIn("^[A-Za-z0-9._:/-]*git(?:\\.exe)?", hook)
        self.assertIn("^[A-Za-z0-9._:/ =-]+$", hook)
        self.assertIn("$escapedGitGateInputs", hook)
        self.assertIn("A absolute git push до MERGED запрещён", hook)
        self.assertIn("A absolute git push после MERGED разрешён", hook)
        self.assertIn("A absolute git.exe push до MERGED запрещён", hook)
        self.assertIn("A absolute git.exe push после MERGED разрешён", hook)
        self.assertIn("H absolute git.exe push запрещён", hook)
        self.assertIn("N absolute git.exe push запрещён", hook)
        self.assertIn("A absolute git.exe commit вне UPSTREAM_PR_CHECK запрещён", hook)
        self.assertIn("A absolute git.exe commit на UPSTREAM_PR_CHECK разрешён", hook)
        self.assertIn("A absolute git.exe merge до MERGED запрещён", hook)
        self.assertIn("A absolute git.exe merge после MERGED разрешён", hook)
        self.assertIn("A space executable push запрещён", hook)
        self.assertIn("A space executable push после MERGED запрещён", hook)
        self.assertIn("git invocation должен быть одной literal-командой", hook)
        self.assertIn("H absolute git commit запрещён", hook)
        self.assertIn("A branch variable target запрещён", hook)
        self.assertIn("A worktree variable target запрещён", hook)
        self.assertIn("A branch backtick target запрещён", hook)
        self.assertIn("A branch glob target запрещён", hook)
        self.assertIn("A worktree glob target запрещён", hook)
        self.assertIn("A branch quote target запрещён", hook)
        self.assertIn("A branch backslash target запрещён", hook)
        self.assertIn("A branch brace target запрещён", hook)
        self.assertIn("A worktree quote target запрещён", hook)
        self.assertIn("A worktree backslash target запрещён", hook)
        self.assertIn("A branch single & запрещён", hook)
        self.assertIn("A branch single | запрещён", hook)
        self.assertIn("A branch -C main запрещён", hook)
        self.assertIn("A branch -C old после MERGED разрешён", hook)
        self.assertIn("$gitCommand.Target", hook)
        self.assertIn("Get-WorktreeInfo", hook)
        self.assertIn("A branch delete main запрещён", hook)
        self.assertIn("A branch delete task запрещён", hook)
        self.assertIn("A branch --delete main запрещён", hook)
        self.assertIn("H branch --delete main запрещён", hook)
        self.assertIn("N branch --delete main запрещён", hook)
        self.assertIn("A absolute git branch main запрещён", hook)
        self.assertIn("H absolute git branch main запрещён", hook)
        self.assertIn("N absolute git branch main запрещён", hook)
        self.assertIn("A space executable path main запрещён", hook)
        self.assertIn("A absolute git branch old после MERGED разрешён", hook)
        self.assertIn("A absolute git.exe branch old после MERGED разрешён", hook)
        self.assertIn("A branch --delete old после MERGED разрешён", hook)
        self.assertIn("A worktree remove main запрещён", hook)
        self.assertIn("A worktree remove task запрещён", hook)
        self.assertIn("A worktree remove --force main запрещён", hook)
        self.assertIn("A worktree remove --force task запрещён", hook)
        self.assertIn("A worktree remove --force old после MERGED разрешён", hook)
        self.assertIn("MERGED', 'ARCHIVED", hook)
        self.assertIn("H branch cleanup запрещён", hook)
        denied_git_inputs = [
            "git -c alias.bd=branch bd -D main",
            "git -c alias.ci=commit ci -m x",
            "git -c alias.pu=push pu origin main",
            "git -c alias.me=merge me main",
            "git -c alias.wr=worktree wr remove ../old",
            "git -c alias.wr=worktree wr remove <path>",
            "git branch -m task/old task/new",
            "git worktree move ../old ../new",
            "git worktree move old new",
            "git worktree prune",
            "git update-ref refs/heads/task/old HEAD~1",
            "git tag -d v1",
            "git reset --hard HEAD",
            "git rebase main",
            "git checkout main",
            "git switch main",
            "git restore .",
            "git clean -fd",
            "git stash",
            "git config user.name x",
            "git remote add origin x",
            "git fetch origin",
            "git pull origin main",
            "git clone repo",
            "git apply patch.diff",
            "git gc",
            "g\\it branch -D main",
            "\\git push origin main",
            "\\git commit -m x",
            "\\git merge task/old",
            "\\git branch -D task/old",
            'g"i"t commit -m x',
            "/mingw64/bin/g\\it branch --delete main",
            '/mingw64/bin/g"i"t.exe status',
            "git'' status",
            "$GIT status",
            "g$SUFFIX status",
            "`git` status",
            "$(git) status",
            "echo ok; g\\it branch -D main",
            "echo ok && $GIT push origin main",
            "env git push origin main",
            "command g\\it branch -D main",
            "sudo $GIT push origin main",
            "sh -c 'git push origin main'",
            'bash -c "git push origin main"',
            "mywrapper git push origin main",
            "mywrapper $GIT push origin main",
            "g* branch -D main",
            "{git,other} status",
            "GIT=git $GIT status",
            "FOO=x g\\it status",
            "git status",
            "git status --short",
            "git diff",
            "git diff --no-ext-diff --no-textconv",
            "git log",
            "git show HEAD",
            "git --no-pager status",
            "git --no-optional-locks status",
            "git -c core.fsmonitor=false status",
            "git -c core.fsmonitor=true status",
            "git -c diff.external=evil diff",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --check",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --stat",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --numstat",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --name-only",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --name-status",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv -- tools/workflow/workflow.py",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD -- tools/workflow/workflow.py",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false status",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false status --short",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false log",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false show HEAD",
            "git -c core.fsmonitor=false --no-pager --no-optional-locks status",
            "GIT_EXTERNAL_DIFF=evil git diff",
            "GIT_PAGER=evil git log",
            "git ci -m x",
            "git frobnicate",
            "git --config-env=alias.pu=PUSH pu origin main",
            "git --exec-path",
            "git -C repo --no-pager status",
            "git -C",
            "/mingw64/bin/git.exe -c alias.pu=push pu origin main",
            "/mingw64/bin/git.exe reset --hard HEAD",
            "/mingw64/bin/git.exe frobnicate",
            "C:/Program Files/Git/cmd/git.exe status",
            "git status > status.txt",
            "git status && git push origin main",
            "git branch -D task/old; git status",
            "git branch -D task/old | cat",
            "git branch -D task/old main",
            'git branch -D "main"',
            "git worktree add -q ../new task/new",
            "git worktree add -f task/new",
            "git worktree remove -f",
            "git worktree remove --force",
            "git branch -D --delete",
            "git show --help",
            "git commit --amend -m x",
            "git commit --no-verify -m x",
            "git commit -m pytest",
            "git push --force origin main",
            "git push origin --force",
            "git push origin main task/other",
            "git merge --no-ff main",
            "git merge --ff-only",
            "git merge --no-ff",
        ]
        for command in denied_git_inputs:
            self.assertIn(command, hook)
        read_only_git_inputs = [
            "git --no-pager --no-optional-locks -c core.fsmonitor=false branch -vv",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false branch --show-current",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false worktree list",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false worktree list --porcelain",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --cached",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv --cached -- tools/workflow/workflow.py",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD task/T1",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD task/T1 -- tools/workflow/workflow.py",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false log --no-ext-diff --no-textconv --oneline -5",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false show --no-ext-diff --no-textconv --stat HEAD",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false rev-parse --verify HEAD",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false merge-base HEAD task/T1",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false merge-base --is-ancestor HEAD task/T1",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false for-each-ref refs/heads",
            "git --no-pager --no-optional-locks -c core.fsmonitor=false symbolic-ref --short HEAD",
            "/mingw64/bin/git.exe --no-pager --no-optional-locks -c core.fsmonitor=false worktree list --porcelain",
        ]
        for command in read_only_git_inputs:
            self.assertIn(command, hook)
        build_test_inputs = [
            "python tools/workflow/test_workflow.py",
            "py tools/workflow/test_workflow.py",
            "python3 tools/workflow/test_workflow.py",
            "pytest",
            "ninja",
            "ctest",
            "cmake --build .",
            "build_strata_nommq -Mode all",
            "/usr/bin/ninja",
            "tools/ctest",
            "env ninja",
            "sudo ctest",
            "mywrapper python tools/workflow/test_workflow.py",
            "mywrapper cmake --build .",
            "python -m unittest discover",
            "python3 -m doctest README.md",
            "python -m nose",
            'python -c "import unittest; unittest.main()"',
            "FOO=bar python -m unittest discover",
            "echo ok; python -m unittest discover",
            "python2 script.py",
            "python3.11 -m unittest",
            "pythonw script.py",
            "pyw tools/workflow/test_workflow.py",
            "pyw -m unittest discover",
            "C:/Windows/pyw.exe -m doctest README.md",
            "pyw.exe -m unittest",
            "pyw2 script.py",
            "pyw3 -m doctest README.md",
            "pyw3.11 -m unittest",
            "/usr/bin/pyw -m unittest",
            "tools/pyw -m doctest README.md",
            "FOO=bar pyw -m unittest discover",
            "env pyw -m unittest discover",
            "sudo pyw3 -m doctest README.md",
            "mywrapper pyw -m unittest discover",
            "echo ok; pyw -m unittest discover",
            "echo ok && pyw.exe -m doctest README.md",
            "py -m unittest",
            "python.exe -m unittest",
            "/usr/bin/python3 -m doctest README.md",
            "tools/python -m unittest",
            "env python -m unittest",
            "sudo py -m unittest",
            "mywrapper python -m unittest",
            "echo ok && py -m unittest",
        ]
        dynamic_build_test_inputs = [
            "py\\thon tools/workflow/test_workflow.py",
            'pyth"on" tools/workflow/test_workflow.py',
            "nin\\ja",
            "c\\test",
            "$PY tools/workflow/test_workflow.py",
            "g$SUFFIX",
            "env py\\thon tools/workflow/test_workflow.py",
            "sudo $PY tools/workflow/test_workflow.py",
            "echo ok && nin\\ja",
            "/usr/bin/nin\\ja",
            'c"te"st',
        ]
        for command in build_test_inputs + dynamic_build_test_inputs:
            self.assertIn(command, hook)
        self.assertIn("A commit -F на UPSTREAM_PR_CHECK разрешён", hook)
        self.assertIn("A commit после MERGED запрещён", hook)
        self.assertIn("H absolute git.exe push после MERGED запрещён", hook)
        self.assertIn("N absolute git.exe push после MERGED запрещён", hook)
        self.assertIn("FOREIGN push после MERGED запрещён", hook)
        self.assertIn("FOREIGN branch cleanup после MERGED запрещён", hook)
        self.assertIn("A push после ARCHIVED запрещён", hook)
        self.assertIn("CLEANUP_REPORT и выполнить transition CLEANUP", hook)

    def test_lock_and_tamper_blocked(self) -> None:
        lock = self.repo / "docs/workflow/locks/global.lock"
        lock.write_text("busy\n", encoding="utf-8")
        code, data = run(self.repo, "init", "--task-id", "T1", "--base-sha", self.base, "--branch", "task/T1")
        self.assertEqual(code, 1, data)
        self.assertIn("lock", data["error"])
        lock.unlink()
        self.prepare()
        path = self.repo / "docs/workflow/tasks/T1/TASK_IDEA.md"
        path.write_text("tampered\n", encoding="utf-8")
        code, data = run(self.repo, "validate", "--task-id", "T1")
        self.assertEqual(code, 1, data)
        self.assertIn("artifact TASK_IDEA", data["error"])


if __name__ == "__main__":
    unittest.main()
