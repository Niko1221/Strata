"""A real disposable Git repository exercises the fork merge driver."""

import os
from pathlib import Path
import subprocess

import pytest

import merge_upstream_fork as merge


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, encoding="utf-8"
    ).strip()


@pytest.fixture
def fork(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key in {"GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"} or key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(merge, "REPO_ROOT", tmp_path)
    git(tmp_path, "init", "-b", "fork")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "commit.gpgsign", "false")
    git(tmp_path, "remote", "add", "upstream", merge.DEFAULT_UPSTREAM_URL)
    for name in ("first.txt", "second.txt"):
        (tmp_path / name).write_text("base\n", encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "base")
    return tmp_path


def test_preview_lists_all_conflicted_paths_without_changing_index(fork):
    git(fork, "switch", "-c", "official")
    for name in ("first.txt", "second.txt"):
        (fork / name).write_text("official\n", encoding="utf-8")
    git(fork, "commit", "-am", "official change")
    git(fork, "switch", "fork")
    for name in ("first.txt", "second.txt"):
        (fork / name).write_text("fork\n", encoding="utf-8")
    git(fork, "commit", "-am", "fork change")
    plan = merge.build_plan(
        mode="plan", upstream_remote="upstream", upstream_ref="official", create_backup=False
    )
    assert plan.merge_tree_conflicts == ["first.txt", "second.txt"]
    assert git(fork, "status", "--porcelain") == ""
    assert git(fork, "rev-parse", "HEAD") == plan.head_sha


@pytest.mark.parametrize("no_commit", [False, True])
def test_execute_uses_the_planned_commit_when_the_ref_moves(fork, no_commit):
    git(fork, "switch", "-c", "official")
    (fork / "official.txt").write_text("planned", encoding="utf-8")
    git(fork, "add", ".")
    git(fork, "commit", "-m", "planned upstream")
    git(fork, "switch", "fork")
    (fork / "fork.txt").write_text("local", encoding="utf-8")
    git(fork, "add", ".")
    git(fork, "commit", "-m", "local change")
    plan = merge.build_plan(
        mode="execute", upstream_remote="upstream", upstream_ref="official", create_backup=False
    )
    git(fork, "branch", "-f", "official", "HEAD")
    result = merge.execute_merge(plan, stash_dirty=False, no_commit=no_commit)
    assert result.executed
    assert git(fork, "rev-parse", "MERGE_HEAD" if no_commit else "HEAD^2") == plan.upstream_sha
    assert (fork / "official.txt").read_text(encoding="utf-8") == "planned"
    assert (fork / "fork.txt").read_text(encoding="utf-8") == "local"
