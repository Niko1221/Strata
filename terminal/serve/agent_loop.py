"""serve/agent_loop.py - MOD_PLAN A38 (TEST_LEDGER.md T-513): exact per-request behaviour counters for agent traffic,
written into the turn log under "agent" when STRATA_AGENT_COUNTERS=1.  Log only: the prompt and the answer are not
touched, and with the switch unset nothing here runs.

Everything works on the template messages of one request (serve/frontend.py: openai_to_messages /
anthropic_to_messages): the conversation the client resends, with the assistant's tool calls and the tool results.  The
server never sees file contents except through those tool results, so every check below is a statement about "what
the conversation shows", not about the disk.

    counters(messages)   edits without a test, reads without an edit, the edit calls whose file was never read, and the
                         state of each edit's oldString against what the conversation showed of the file.

The other helpers of the old line (the test-before-done nudge, the oldString note, the externalized tool results) were
default off, were not adopted and are not ported.
"""
from __future__ import annotations

import os
import re
from typing import NamedTuple

from serve import loop_guard as LG

READ_FILE_TOOLS = ("read", "read_file", "view", "view_file")
DOC_SUFFIXES = (".md", ".markdown", ".txt", ".rst", ".adoc", ".org", ".csv", ".tsv", ".log")
PATH_KEYS = ("filePath", "file_path", "path", "file", "filename", "target_file")
OLD_KEYS = ("oldString", "old_string", "old_str", "old_text", "oldText")
NEW_KEYS = ("newString", "new_string", "new_str", "new_text", "newText")
CONTENT_KEYS = ("content", "file_text", "text")
# what an edit tool says when the old text was not found (opencode, Claude Code, str_replace_editor) or not unique
FAIL_MARKERS = ("could not find oldstring", "found multiple matches", "string to replace not found",
                "no match found", "did not appear verbatim", "oldstring not found")


class Settings(NamedTuple):
    counters: bool = False               # A38: the "agent" counters in the turn log

    @property
    def active(self) -> bool:
        """Does any step run?  (False: the request path is exactly what it was.)"""
        return bool(self.counters)


def settings(env=None) -> Settings:
    """The switch from the environment."""
    env = os.environ if env is None else env
    return Settings(str(env.get("STRATA_AGENT_COUNTERS") or "").strip().lower() in ("1", "true", "yes", "on"))


# ---------------------------------------------------------------------------------------------------- reading calls
def _args(call: dict) -> dict:
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    return LG._arguments(fn.get("arguments")) if isinstance(fn, dict) else {}


def _name(call: dict):
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    return fn.get("name") if isinstance(fn, dict) else None


def path_of(args: dict) -> str | None:
    for k in PATH_KEYS:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return os.path.normpath(v.strip())
    return None


def edit_pairs(args: dict) -> list[tuple[str, str]]:
    """The (old, new) texts of an edit call: its own, or those of a multi-edit's `edits` list.  [] for a write."""
    out = []
    items = args.get("edits") if isinstance(args.get("edits"), list) else [args]
    for it in items:
        if not isinstance(it, dict):
            continue
        old = next((it[k] for k in OLD_KEYS if isinstance(it.get(k), str)), None)
        new = next((it[k] for k in NEW_KEYS if isinstance(it.get(k), str)), "")
        if old is not None:
            out.append((old, new))
    return out


def written_text(args: dict) -> str | None:
    """The whole content a write call puts in a file (None for an edit)."""
    if edit_pairs(args):
        return None
    return next((args[k] for k in CONTENT_KEYS if isinstance(args.get(k), str)), None)


# A read tool numbers its lines: opencode "00001| text" (older) or "1: text" (newer), Claude Code "     1\ttext" or
# "     1→text".  The model's oldString has none of it.
_LINE_NO = re.compile(r"^[ \t]*\d{1,7}(?:\|(?: |$)|: |:$|\t|→)", re.M)
_WRAP = re.compile(r"^[ \t]*</?(?:file|path|type|content|system-reminder)>[^\n]*\n?", re.M)


def known_text(read_result: str) -> str:
    """A read result as the file's text: line numbers and the tool's wrapper lines taken off."""
    return _LINE_NO.sub("", _WRAP.sub("", read_result))


def _loose(s: str) -> str:
    return " ".join(s.split())


def edit_old_state(old: str, known: list[str]) -> str:
    """"exact": `old` is a substring of one of the file's known texts; "loose": only after white space is collapsed (an
    edit tool with fuzzy matching still finds it); "miss": in none of them; "unknown": no text of that file known."""
    if not known:
        return "unknown"
    if any(old in t for t in known):
        return "exact"
    lo = _loose(old)
    if lo and any(lo in _loose(t) for t in known):
        return "loose"
    return "miss"


def _failed(result: str) -> bool:
    low = result[:600].lower()
    return any(m in low for m in FAIL_MARKERS)


# ---------------------------------------------------------------------------------------------------- A38 counters
def counters(messages: list[dict], tools: dict | None = None) -> dict | None:
    """Exact behaviour counters for one request, from its messages.  The turn is what follows the user's last message
    (a bare "continue" does not start it over, as in loop_guard).  None when the request has no tool call in its turn.

      tool_calls, rounds, edits, checks, reads, other      calls of the turn by kind (loop_guard.call_kind)
      edits_since_check, reads_since_edit                  the streaks at the request's end (as item 33)
      max_edits_since_check, max_reads_since_edit          the longest streaks of the turn
      code_edits_since_check                               edit streak without doc files (.md .txt ...)
      files_edited                                         distinct files named by the turn's edit and write calls
      edits_unread                                         edit calls (with an oldString) on a file no read result
                                                           in the whole conversation shows and no write created
      edit_old_exact / _loose / _miss / _unknown           the oldString against the file's known texts
      edit_failed                                          edit results that say the text was not found / not unique
      last_round_old_miss, last_round_failed               the same two for the model's last round only
      ends_unchecked                                       1: the request ends with tool results and
                                                           code_edits_since_check > 0 (the model is mid-loop)
    """
    out = dict.fromkeys((
        "tool_calls", "rounds", "edits", "checks", "reads", "other", "edits_since_check", "reads_since_edit",
        "max_edits_since_check", "max_reads_since_edit", "code_edits_since_check", "files_edited", "edits_unread",
        "edit_old_exact", "edit_old_loose", "edit_old_miss", "edit_old_unknown", "edit_failed",
        "last_round_old_miss", "last_round_failed", "ends_unchecked"), 0)
    read_files: set[str] = set()                   # the whole conversation
    known: dict[str, list[str]] = {}
    edited: set[str] = set()
    pending: list[dict] = []
    kinds: dict[str, str] = {}                     # call id -> kind of the pending calls
    ended_with_tool = False
    saw = False
    for m in messages:
        role = m.get("role")
        if role != "tool":
            ended_with_tool = False
        if role == "user" and not LG.go_on(m):
            out.update(dict.fromkeys(out, 0))      # a new turn: the per-turn counts start over (what was read stays)
            edited.clear()
            saw = False
        elif role == "assistant" and m.get("tool_calls"):
            pending = [c for c in m["tool_calls"] if isinstance(c, dict)]
            out["rounds"] += 1
            out["last_round_old_miss"] = out["last_round_failed"] = 0
            saw = True
            for c in pending:
                kind = LG.call_kind(_name(c), _args(c), tools)
                kinds[id(c)] = kind
                out["tool_calls"] += 1
                if kind == LG.EDIT:
                    out["edits"] += 1
                    out["edits_since_check"] += 1
                    out["reads_since_edit"] = 0
                    p = path_of(_args(c))
                    if p:
                        edited.add(p)
                    if not (p and p.lower().endswith(DOC_SUFFIXES)):
                        out["code_edits_since_check"] += 1
                elif kind == LG.CHECK:
                    out["checks"] += 1
                    out["edits_since_check"] = out["code_edits_since_check"] = 0
                elif kind == LG.READ:
                    out["reads"] += 1
                    out["reads_since_edit"] += 1
                else:
                    out["other"] += 1
                out["max_edits_since_check"] = max(out["max_edits_since_check"], out["edits_since_check"])
                out["max_reads_since_edit"] = max(out["max_reads_since_edit"], out["reads_since_edit"])
        elif role == "tool" and pending:
            ended_with_tool = True
            cid = m.get("_call_id")
            i = next((j for j, c in enumerate(pending) if cid is not None and c.get("_call_id") == cid), 0)
            call = pending.pop(i)
            result = LG._text(m.get("content"))
            name = str(_name(call) or "").strip().lower()
            args = _args(call)
            kind = kinds.pop(id(call), LG.OTHER)
            p = path_of(args)
            if kind == LG.READ and name in READ_FILE_TOOLS and p:
                read_files.add(p)
                known.setdefault(p, []).append(known_text(result))
            elif kind == LG.EDIT and p:
                pairs = edit_pairs(args)
                failed = _failed(result)
                if pairs:
                    if p not in read_files and p not in known:
                        out["edits_unread"] += 1
                    if failed:
                        out["edit_failed"] += 1
                        out["last_round_failed"] += 1
                    for old, new in pairs:
                        state = edit_old_state(old, known.get(p, []))
                        out["edit_old_" + state] += 1
                        if state == "miss":
                            out["last_round_old_miss"] += 1
                    if not failed and p in known:      # (a file never read stays "unknown": its other text is not ours)
                        for old, new in pairs:
                            known[p].append(new)
                else:
                    whole = written_text(args)
                    if whole is not None and not failed:
                        known[p] = [whole]         # (the write replaced the file: what was read before is gone)
    out["files_edited"] = len(edited)
    if not saw:
        return None
    out["ends_unchecked"] = int(ended_with_tool and out["code_edits_since_check"] > 0)
    return out
