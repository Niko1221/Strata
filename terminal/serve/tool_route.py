"""serve/tool_route.py - which MCP servers' tools this turn needs.

The web app sends ``strata_mcp: true`` and Strata then offers the model every tool of every server: with five
servers that is 63 tools and about 12.7k tokens of prompt before the user has said anything.  Most turns cannot
use most of them (a "hello" cannot use 63), and every token there is a token of the context window that is gone.

This module picks the servers a turn can plausibly need, from the words the user wrote:

* **Gated servers** (``NICHE``) are left out unless their words appear: today ``playwright`` (browsers, pages,
  screenshots - 25 tools) and ``memory`` (remember/recall - 9 tools).  Together they are about 5.4k tokens.
* **Everything else stays on.**  Filesystem, python, math and any server the user adds later are the ones a turn
  usually needs some of, and hiding them costs more than the tokens it saves.
* **A pure greeting** ("hello", "thank you") offers no tools at all: 63 tools cannot help with it, and this is the
  turn where the whole 12.7k goes away.

Two rules keep a conversation's prompt cache from being thrown away every turn (the tools sit in the system part,
so a different set means the engine reads the prompt again):

* the set is computed from the words, so the same words always give the same set;
* a conversation *keeps* every server it was already offered (``state``, keyed by the conversation's fixed
  head of system prompt and first user message), so the set only ever grows.  A tool that disappears between
  turns would be a worse bug than a few extra tokens.

When in doubt the answer is "offer everything": ``mode`` other than ``auto``, no messages, no servers, or any
error all fall back to ``None``, which the caller reads as "no filtering".
"""
from __future__ import annotations
import collections
import hashlib
import re

#: Servers left out unless the turn's words ask for them.
NICHE = ("playwright", "memory")

#: What a turn must say to need those servers.  Chinese and English, because the owner writes in Chinese while
#: tool names and errors arrive in English.
SIGNALS = {
    "playwright": re.compile(
        r"浏览器|网页|网站上|打开.{0,6}(页|链接|网址)|截图|抓取|爬取|爬虫|点击|填写?表单|登录页|selenium"
        r"|url|https?://|www\.|\.com|\.cn|chrome|msedge|edge ?browser|browser|browse|webpage|screenshot|scrape",
        re.I),
    "memory": re.compile(
        r"记住|记一下|记下来|记着|别忘|不要忘|回忆|回想|之前(说过|提过|聊过|讲过)|上次(说|提|聊)|你记得|"
        r"忘记了?|记忆库|存进记忆|remember|recall|memory",
        re.I),
}

#: A whole message that is only politeness.  Judged word by word (see ``_greeting``) rather than by one pattern:
#: "谢谢，辛苦了" is two such words, "你好呀" is one with a particle, and "你好，帮我看看这个文件" is a task that
#: must keep its tools.
GREET_WORDS = {
    "你好", "您好", "哈喽", "嗨", "hi", "hello", "hey", "在吗", "在不在", "早上好", "上午好", "下午好", "晚上好",
    "早", "晚安", "谢谢", "多谢", "感谢", "谢了", "辛苦", "辛苦了", "麻烦你了", "好的", "好", "行", "可以", "没问题",
    "ok", "okay", "收到", "明白", "明白了", "知道了", "了解", "再见", "拜拜", "bye", "88",
    "thanks", "thank you", "good morning", "good night",
}
GREET_PARTICLES = "了啊呀呢哈啦吧哦嘛咯"

MAX_GREETING_CHARS = 24
MAX_SESSIONS = 32


def _greeting(text: str) -> bool:
    """True when the whole message is politeness: at most four short greeting words, nothing else."""
    t = " ".join(str(text or "").split()).lower()
    if not t or len(t) > MAX_GREETING_CHARS:
        return False
    if t in GREET_WORDS:
        return True
    parts = [p for p in re.split(r"[\s,，。.、!！?？~～;；:：\-—…]+", t) if p]
    if not parts or len(parts) > 4:
        return False
    for p in parts:
        if p in GREET_WORDS:
            continue
        core = p.rstrip(GREET_PARTICLES)
        if core and core in GREET_WORDS:
            continue
        if set(p) <= set("嗯哦哈呵"):          # 嗯、嗯嗯、哦哦
            continue
        return False
    return True



def _text(content) -> str:
    """A message's content as one string: a string as given, the text parts of a block list joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text"):
                value = part.get("text")
                if isinstance(value, str):
                    out.append(value)
        return "\n".join(out)
    return "" if content is None else str(content)


def _last_user(messages) -> str:
    if not isinstance(messages, (list, tuple)):
        return ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return _text(m.get("content"))
    return ""


def _used_tools(messages) -> bool:
    """True once the conversation has run a tool: its tools must not vanish under it."""
    if not isinstance(messages, (list, tuple)):
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "tool" or m.get("tool_calls"):
            return True
    return False


def _session_key(messages) -> str:
    """What makes this conversation this conversation, without a session id: its fixed head, hashed.

    Uses the leading system prompt (when present) and the first user message, both of which are already in
    place on the very first turn and never move as turns are appended.  (A positional ``messages[:3]`` slice
    changes between turn 1 and turn 2 of a short conversation, losing the remembered set.)  Two conversations
    that start with the same words share a key, which only makes the set larger, never smaller.
    """
    if not isinstance(messages, (list, tuple)) or not messages:
        return ""
    head = []
    first = messages[0] if isinstance(messages[0], dict) else None
    if first is not None and first.get("role") in ("system", "developer"):
        head.append(f"{first.get('role')}:{_text(first.get('content'))[:80]}")
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            head.append(f"user:{_text(m.get('content'))[:80]}")
            break
    if not head:
        raw = messages[0].get("content") if isinstance(messages[0], dict) else messages[0]
        head.append(f"head:{_text(raw)[:80]}")
    return hashlib.sha1("\x1f".join(head).encode("utf-8", "replace")).hexdigest()[:16]


def _remember(state, key: str, chosen: set) -> set:
    """Record the union with what this key already held, keep the newest MAX_SESSIONS keys, return the union."""
    merged = set(chosen)
    try:
        if state is None or not key:
            return merged
        previous = state.get(key)
        if isinstance(previous, set):
            merged |= previous
        state[key] = merged
        state.move_to_end(key)
        while len(state) > MAX_SESSIONS:
            state.popitem(last=False)
    except Exception:                      # noqa: BLE001 - routing must never break a request
        pass
    return merged


def pick(servers, messages, mode: str = "auto", state=None):
    """The server names to offer this turn, or ``None`` for "offer everything".

    ``servers``: the names the hub has.  ``messages``: the request's conversation.  ``mode``: ``auto`` (the
    default) routes; anything else disables routing.  ``state``: an ``OrderedDict`` the hub owns, per process.
    """
    try:
        if str(mode).strip().lower() not in ("auto", "1", "true", "on"):
            return None
        names = [n for n in (servers or []) if isinstance(n, str)]
        if not names or not isinstance(messages, (list, tuple)) or not messages:
            return None
        key = _session_key(messages)
        kept = set()
        if state is not None and key:
            previous = state.get(key)
            if isinstance(previous, set):
                kept = previous & set(names)
        text = _last_user(messages)
        if text and _greeting(text) and not kept and not _used_tools(messages):
            chosen = set()
        else:
            chosen = set(names) - set(NICHE)
            if text:
                for server, rx in SIGNALS.items():
                    if server in names and rx.search(text):
                        chosen.add(server)
            chosen |= kept
        return _remember(state, key, chosen)
    except Exception:                      # noqa: BLE001 - a broken route is a full tool list, never an empty one
        return None
