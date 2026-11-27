"""The server side of the loop guard (serve/loop_guard.py, ported from Project Maya v1.1.56, MIT), except what runs
inside Service._run: the prompt-side steps across turns, the prompts for the server's own continuations, the settings
and the counts.  `serve.server.Service` inherits LoopGuardService.

The loop guard on: an exact block of tokens repeated back to back is seen as it starts and broken (the repeats not sent
yet dropped and a short repetition penalty; a third loop in the thinking closes it; a loop that comes back in the answer
ends it).  On by default; nothing changes until a loop is seen.  Precedence with the older guards, so one event is
handled once:
  - a run of ONE token (#606, repeat_stop_tokens) is left to #606 while that is on: the guard ignores a loop whose
    block is a single id repeated (the detector's shortest period is 8, so it would see it first);
  - loops in the THINKING are left to #728 when "reasoning_loop_recovery" is configured (opt-in): the guard then
    guards the answer and the tool calls only.  With #728 off (the default) the guard handles both.
The Hy4-Flash and Inkling-2-Mini engines are left alone (their tool-call markers are not ones ToolSafeGuard knows), unless
a request asks for the guard itself."""
from __future__ import annotations

import json
import os
import re

from serve import loop_guard
from serve.frontend import CALL_END
from serve.server_parts.core import Detokenizer

LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"
# Project Maya #613 (soft thinking budget): a reasoning block that reaches its budget (#123) is closed at the end of its
# sentence or line, not mid-sentence (an agent's turn closed in the middle of a formula, and the answer after it was
# garbled).  The wrap-up waits for the first boundary past the budget, at most that many tokens (and at most half the
# room max_tokens leaves after the budget, so the answer keeps the rest).  Opt-in: the config's
# "reasoning_budget_grace" sets the most it waits (Maya's value is THINK_GRACE, 512); the default 0 closes at the budget
# itself.
THINK_GRACE = 512
_THINK_BOUNDARY = re.compile(r"(?:\n|(?<![\d.])[.!?][\"')\]]*|[\u3002\uff01\uff1f])[ \t]*$")


def think_boundary(text: str) -> bool:
    """The reasoning so far (its last characters will do) ends a line or a sentence: a newline, or . ! ? after
    something other than a digit or another dot (not "3." of "3.0", not "..."), closing quotes or brackets allowed
    after it.  (Project Maya, serve/server.py.)"""
    return bool(_THINK_BOUNDARY.search(text))


def budget_grace_setting(cfg: dict) -> int:
    """The config's "reasoning_budget_grace": a whole number >= 0 (0, the default: close at the budget itself)."""
    grace = cfg.get("reasoning_budget_grace", 0)
    if isinstance(grace, bool) or not isinstance(grace, int) or grace < 0:
        raise SystemExit(f"[strata] config \"reasoning_budget_grace\" must be a whole number >= 0 (0 = off), not {grace!r}")
    return grace


def budget_grace(most: int, budget: int | None, max_new: int | None) -> int:
    """How many tokens past `budget` this request's thinking may wait for a boundary (0: none)."""
    if not budget or most <= 0:
        return 0
    return max(0, min(most, (max_new - budget - 1) // 2 if max_new else most))


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard (serve/loop_guard.py): OFF unless asked for (AGENTS.md: the unset path stays plain upstream):
    STRATA_LOOP_GUARD (or Maya's MAYA_LOOP_GUARD) set to anything but 0 / off / false / no, or "loop_guard": true in the
    run config; the environment, when set, wins over the config."""
    off = ("0", "off", "false", "no", "none")
    env = os.environ if env is None else env
    v = env.get("STRATA_LOOP_GUARD", env.get("MAYA_LOOP_GUARD"))
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in off
    v = (cfg or {}).get("loop_guard")
    if isinstance(v, str):
        return str(v).strip().lower() not in off and bool(v.strip())
    return v is not None and v is not False and v != 0


class LoopGuardService:
    """Mixed into serve.server.Service: self.tok, self.template, self.family, self.status_lock, self.hy4, self.inkling."""

    def init_loop_guard(self, think_end_text: str) -> None:
        # the loop guard (STRATA_LOOP_GUARD=0 / "loop_guard": false: off) and what it did since the start (the
        # Monitor's and /metrics' counters)
        self.loop_guard = True
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0, "tool_repeats": 0,
                                  "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
        # pancake item 33: the behaviour counters across turns (loop_guard.behaviour; "loop_guard_behaviour" in the
        # config, STRATA_LOOP_BEHAVIOUR=off|log|note): edit streaks without a check, read streaks without an edit
        self.loop_guard_behaviour = loop_guard.BehaviourSettings()
        self.loop_guard_behaviour_counts = {"edits_without_check": 0, "reads_without_edit": 0, "notes": 0}
        end = self.tok.encode(think_end_text, parse_special=True) if hasattr(self.tok, "encode") else []
        self.think_end_id = int(end[0]) if len(end) == 1 else None   # (the guard closes the thinking with it)

    def loop_guard_view(self) -> dict:
        """The counts for /metrics (the caller holds status_lock)."""
        b = self.loop_guard_behaviour
        return dict(self.loop_guard_counts, on=bool(self.loop_guard),
                    behaviour={"mode": b.mode, "edits": b.edits, "reads": b.reads, **self.loop_guard_behaviour_counts})

    def loop_guard_rows(self, guard: dict, behaviour: dict) -> list[tuple]:
        """The /metrics/prometheus rows from copies of the two count dicts."""
        return [
            ("strata:loop_guard_detected_total", "counter", "Loops the loop guard saw in answers", guard["detected"]),
            ("strata:loop_guard_penalised_total", "counter",
             "Loops broken by dropping the repeats and a short repetition penalty", guard["penalised"]),
            ("strata:loop_guard_thinking_closed_total", "counter", "Loops in the thinking that closed it",
             guard["thinking_closed"]),
            ("strata:loop_guard_stopped_total", "counter", "Answers the loop guard ended (a loop that came back)",
             guard["stopped"]),
            ("strata:loop_guard_tool_repeats_total", "counter",
             "Notes the loop guard added after a tool result the model kept getting", guard["tool_repeats"]),
            ("strata:loop_guard_tool_blocked_total", "counter",
             "Tool calls the loop guard blocked (made again after its notes)", guard["tool_blocked"]),
            ("strata:loop_guard_kept_going_total", "counter",
             "Answers the loop guard kept going in a looping conversation", guard["kept_going"]),
            ("strata:loop_guard_collapsed_total", "counter",
             "Prompts the loop guard left repeated text and tool rounds out of", guard["collapsed"]),
            ("strata:loop_guard_edits_without_check_total", "counter",
             "Edit streaks without a build, test or run that reached their threshold (loop guard behaviour counters)",
             behaviour["edits_without_check"]),
            ("strata:loop_guard_reads_without_edit_total", "counter",
             "Read streaks without an edit that reached their threshold (loop guard behaviour counters)",
             behaviour["reads_without_edit"]),
            ("strata:loop_guard_behaviour_notes_total", "counter",
             "Notes the behaviour counters wrote after a tool result (loop_guard_behaviour note mode)",
             behaviour["notes"]),
        ]

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's."""
        own = (sampling or {}).get("loop_guard")
        if isinstance(own, bool):
            return own
        return bool(self.loop_guard) and not (getattr(self, "hy4", False) or getattr(self, "inkling", False))

    def _guard_piece(self):
        """The text of a token for the loop guard's tool-call markers: incremental (a character split across tokens
        whole), and a tokenizer without bytes decodes the token alone (no decode of the whole answer a token)."""
        d = Detokenizer(self.tok)
        return d.push if getattr(d, "inc", None) is not None else (lambda t: self.tok.decode([t]))

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[strata] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1

    def _tool_repeat(self, messages):
        """The loop guard across turns (loop_guard.tool_repeat): the request's last tool call, made again and again
        with the same arguments and the same result - a user message with loop_guard.tool_note() follows its result
        (inside the result GLM-5.3 ran the call again; as a message of its own it moved on).  Only this prompt changes:
        the client's conversation stays as it sent it (its next request matches the kept one up to that result, so
        only the tail is read again)."""
        rep = loop_guard.tool_repeat(messages)
        if rep is None:
            return messages
        print(f"[strata] loop guard: `{rep.name}` {rep.times} times with the same arguments and result: a note after it",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_repeats"] += 1
        return messages + [{"role": "user", "content": loop_guard.tool_note(rep)}]

    def _behaviour(self, asked, messages):
        """pancake item 33 (loop_guard.behaviour): the request's own messages (`asked`) counted for edits without a
        build/test/run and reads without an edit.  A streak that reached its threshold in the model's last turn is a
        line in the server window and a count in /metrics; in "note" mode also a note after the tool result (none
        when the tool-repeat note is already there: one note at a time).  -> (messages, done["loop_guard"] lines)."""
        cfg = self.loop_guard_behaviour
        if cfg.mode == "off":
            return messages, []
        try:
            b = loop_guard.behaviour(asked, cfg.edits, cfg.reads, cfg.tools)
        except Exception as e:                      # (a message shape it does not know: nothing counted)
            print(f"[strata] loop guard: behaviour counters skipped ({type(e).__name__}: {e})", flush=True)
            return messages, []
        if b is None:
            return messages, []
        note = cfg.mode == "note" and bool(b.crossed) and bool(messages) and messages[-1].get("role") == "tool"
        if b.crossed:
            what = "; ".join(f"{b.edits} edits without a build, test or run" if k == loop_guard.EDITS_KIND
                             else f"{b.reads} reads and searches without an edit" for k in b.crossed)
            print(f"[strata] loop guard: {what}" + (": a note after it" if note else " (logged only)"), flush=True)
            with self.status_lock:
                c = self.loop_guard_behaviour_counts
                for k in b.crossed:
                    c[k] += 1
                c["notes"] += int(note)
        lines = loop_guard.behaviour_lines(b, cfg.edits, cfg.reads, noted=note)
        if note:
            messages = messages + [{"role": "user", "content": loop_guard.behaviour_note(b)}]
        return messages, lines

    def _collapse(self, messages):
        """A conversation that carries a loop across turns (loop_guard.collapse): its prompt without what the model
        already wrote - only that prompt changes."""
        c = loop_guard.collapse(messages)
        if c is None:
            return messages
        print(f"[strata] loop guard: the conversation repeats itself - left out of the prompt: {c.paragraphs} pieces "
              f"of the model's own text it had written before, {c.rounds} tool rounds that repeat earlier ones",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["collapsed"] += 1
        return c.messages

    def _block_suffixes(self, blocked, tools, kwargs):
        """[[name, args, times, ids, thinks], ...]: for each blocked call (loop_guard.tool_blocked) the prompt that
        follows the model's completed tool-call block when the server answers it itself - its turn close, the tool
        result loop_guard.block_result, a user message loop_guard.block_note and the next assistant turn's opening
        (`thinks`: that opening is an open thinking block, which _run starts with loop_guard.block_steer).  None for
        a template with no `</tool_call>` boundary (notes only) or one that does not render a turn as a prefix of the
        next.  (Lists, not a dict: it rides in the request, which stays JSON.)"""
        if self.template is None:
            return None
        out = []
        for key, rep in blocked.items():
            try:
                args = json.loads(key[1])
            except ValueError:
                args = key[1]
            call = {"id": "call_loop_guard", "type": "function", "function": {"name": key[0], "arguments": args}}
            head = [{"role": "user", "content": "."}, {"role": "assistant", "content": "", "tool_calls": [call]}]
            tail = [{"role": "tool", "tool_call_id": "call_loop_guard", "content": loop_guard.block_result(rep)},
                    {"role": "user", "content": loop_guard.block_note(rep)}]
            try:
                p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
                f = self.template.render(head + tail, tools=tools, **{**kwargs, "add_generation_prompt": True})
            except Exception as e:                  # (a template that wants more than this: notes only)
                print(f"[strata] loop guard: cannot block `{rep.name}` with this template ({e})", flush=True)
                return None
            if kwargs.get("enable_thinking") is False and f.rstrip().endswith("<think>"):
                f = f.rstrip() + "\n\n</think>\n\n"
            if not f.startswith(p) or CALL_END not in p:
                return None
            out.append([key[0], key[1], rep.times,
                        self.tok.encode(p[p.rindex(CALL_END) + len(CALL_END):] + f[len(p):], parse_special=True),
                        f.rstrip().endswith("<think>")])
        return out

    def _keep_suffix(self, tools, kwargs, note=loop_guard.KEEP_NOTE):
        """[ids, thinks]: the prompt that follows the model's own last words when it would end its turn short in a
        conversation that repeats itself (loop_guard.stops_short) - the template's turn end, a user message `note`
        and the next assistant turn's opening (`thinks`: an open thinking block).  None for a template that does not
        render a turn as a prefix of the next."""
        if self.template is None:
            return None
        mark = "⁣keep⁣"                  # (the model's words, wherever the template puts them)
        head = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        try:
            p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
            f = self.template.render(head + [{"role": "user", "content": note}], tools=tools,
                                     **{**kwargs, "add_generation_prompt": True})
        except Exception:
            return None
        if kwargs.get("enable_thinking") is False and f.rstrip().endswith("<think>"):
            f = f.rstrip() + "\n\n</think>\n\n"
        if mark not in p or mark not in f:          # (the template keeps the assistant's words in the next turn)
            return None
        tail = f[f.rindex(mark) + len(mark):]
        if not tail:
            return None
        return [self.tok.encode(tail, parse_special=True), f.rstrip().endswith("<think>")]

    def _guarded_messages(self, messages):
        """prepare()'s template messages with the loop guard's prompt-side steps (Maya's prepare): a note after a tool
        result the model keeps getting (_tool_repeat), after a user's bare "continue" the calls that are blocked
        (loop_guard.blocked_note), and a conversation that repeats itself without what the model already wrote
        (_collapse).  -> (messages, blocked, looping, asked): `blocked` the calls this answer may not make again
        (loop_guard.tool_blocked), `looping` the conversation carries a loop (keep going applies), `asked` the
        request's own messages (stops_short's `seen`)."""
        try:
            blocked = loop_guard.tool_blocked(messages)
            looping = bool(blocked) or loop_guard.echoes(messages)
            asked = messages
            noted = self._tool_repeat(messages)
            if blocked and len(noted) == len(messages) and messages and messages[-1].get("role") == "user" \
                    and loop_guard.go_on(messages[-1]):     # "continue": which calls stay blocked, said at once
                noted = messages + [{"role": "user", "content": loop_guard.blocked_note(blocked)}]
            return self._collapse(messages) + noted[len(messages):], blocked, looping, asked
        except Exception as e:                      # (a message shape the guard does not know: the prompt as sent)
            print(f"[strata] loop guard: the conversation could not be read ({type(e).__name__}: {e}); "
                  "the prompt is left as it was", flush=True)
            return messages, {}, False, messages
