"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the Anthropic part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import json

#: #8535: the signature of each thinking block on /v1/messages.  Strata does not check it when a client sends the block
#: back; it is not empty, so that strict clients (pi-ai) keep the block as thinking and do not send it back as text.
THINKING_SIGNATURE = "strata"


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    text_parts: dict[int, list[str]] = {}
    thinking_parts: dict[int, list[str]] = {}
    json_parts: dict[int, list[str]] = {}
    has_stop_delta = False
    stop_reason, stop_sequence = None, None
    delta_usage = {}
    rejected, unread = None, None

    def resolve_index(e: dict) -> int | None:
        idx = e.get("index")
        if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(blocks):
            return idx
        return next((i for i in range(len(blocks) - 1, -1, -1) if blocks[i] is not None), None)

    def flush_block(pos: int) -> None:
        b = blocks[pos]
        if b is None:
            text_parts.pop(pos, None)
            thinking_parts.pop(pos, None)
            json_parts.pop(pos, None)
            return
        tp = text_parts.pop(pos, None)
        if tp:
            b["text"] = (b.get("text") or "") + "".join(tp)
        thp = thinking_parts.pop(pos, None)
        if thp:
            b["thinking"] = (b.get("thinking") or "") + "".join(thp)
    for item in events:
        if item is None:                           # a heartbeat
            continue
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        name, e = item
        e = e if isinstance(e, dict) else {}
        if name == "message_start":
            if isinstance(e.get("message"), dict):
                msg = dict(e["message"])
        elif name == "content_block_start":
            cb = e.get("content_block")
            if isinstance(cb, dict):
                blocks.append(dict(cb))
        elif name == "content_block_delta":
            if not blocks:
                continue
            pos = resolve_index(e)
            if pos is None or blocks[pos] is None:
                continue
            d = e.get("delta") if isinstance(e.get("delta"), dict) else {}
            dtype = d.get("type")
            if dtype == "text_delta":
                text_parts.setdefault(pos, []).append(d.get("text") or "")
            elif dtype == "thinking_delta":
                thinking_parts.setdefault(pos, []).append(d.get("thinking") or "")
            elif dtype == "signature_delta":       # #8535: the thinking block's signature, sent before its stop
                if "signature" in d:
                    blocks[pos]["signature"] = d["signature"]
            elif "partial_json" in d:              # input_json_delta pieces: parsed when complete (O(N))
                json_parts.setdefault(pos, []).append(d.get("partial_json") or "")
        elif name == "content_block_stop" and blocks:
            pos = resolve_index(e)
            if pos is None:
                continue
            flush_block(pos)
            if blocks[pos] is not None and pos in json_parts:
                b = blocks[pos]
                raw = "".join(json_parts.pop(pos))
                try:
                    b["input"] = json.loads(raw or "{}")
                except ValueError:                 # a call the output ended inside (#211): tombstone keeps indices stable
                    blocks[pos] = None
        elif name == "message_delta":
            has_stop_delta = True
            d = e.get("delta") if isinstance(e.get("delta"), dict) else {}
            stop_reason = d.get("stop_reason")
            stop_sequence = d.get("stop_sequence")
            if isinstance(e.get("usage"), dict):
                delta_usage.update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                rejected = e["strata_rejected_tool_calls"]
            if e.get("strata_unread_tool_markup"):
                unread = e["strata_unread_tool_markup"]
    for pos in range(len(blocks)):
        flush_block(pos)
    if msg is None:
        msg = {"type": "message", "role": "assistant", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {}}
    if has_stop_delta:
        msg["stop_reason"] = stop_reason
        msg["stop_sequence"] = stop_sequence
        usage = dict(msg["usage"]) if isinstance(msg.get("usage"), dict) else {}
        usage.update(delta_usage)
        msg["usage"] = usage
        if rejected:
            msg["strata_rejected_tool_calls"] = rejected
        if unread:
            msg["strata_unread_tool_markup"] = unread
    blocks = [b for b in blocks if b is not None]
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and (a.get("thinking") or "").strip() == (b.get("text") or "").strip():
            del blocks[i]
            break
    msg["content"] = blocks
    return msg
