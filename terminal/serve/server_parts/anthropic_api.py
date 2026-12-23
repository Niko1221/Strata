"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the Anthropic part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

from serve.server_parts.base import _json_loads

#: #8535: the signature of each thinking block on /v1/messages.  Strata does not check it when a client sends the block
#: back; it is not empty, so that strict clients (pi-ai) keep the block as thinking and do not send it back as text.
THINKING_SIGNATURE = "strata"


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    json_parts: list[str] | None = None

    def flush_open() -> None:
        if not blocks:
            return
        b = blocks[-1]
        if text_parts:
            b["text"] = (b.get("text") or "") + "".join(text_parts)
            text_parts.clear()
        if thinking_parts:
            b["thinking"] = (b.get("thinking") or "") + "".join(thinking_parts)
            thinking_parts.clear()

    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            flush_open()
            json_parts = None
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d = e["delta"]
            dtype = d["type"]
            if dtype == "text_delta":
                text_parts.append(d["text"])
            elif dtype == "thinking_delta":
                thinking_parts.append(d["thinking"])
            elif dtype == "signature_delta":       # #8535: the thinking block's signature, sent before its stop
                blocks[-1]["signature"] = d["signature"]
            else:                                  # input_json_delta pieces: parsed when complete (O(N))
                if json_parts is None:
                    json_parts = []
                json_parts.append(d["partial_json"])
        elif name == "content_block_stop":
            flush_open()
            if blocks and json_parts is not None:
                b = blocks[-1]
                raw = "".join(json_parts)
                json_parts = None
                try:
                    b["input"] = _json_loads(raw or "{}")
                except ValueError:                 # a call the output ended inside (#211): it has no input to give
                    blocks.pop()
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
            if e.get("strata_unread_tool_markup"):
                msg["strata_unread_tool_markup"] = e["strata_unread_tool_markup"]
    flush_open()
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and a.get("thinking", "").strip() == b.get("text", "").strip():
            del blocks[i]
            break
    msg["content"] = blocks
    return msg
