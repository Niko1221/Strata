"""MiniCPM-o FC tool wire format. Only the client can execute a call."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import time
import xml.etree.ElementTree as ET

TOOL, END, NONE, ABORT = 248058, 248059, 248163, 248167
MAX_EVENTS = 1024
MAX_CALLS = 8
MAX_RESULT_CHARS = 8192
TIMEOUT = 30
NAME = re.compile(r"[\w.-]{1,96}")
TYPES = {"boolean": (bool,), "integer": (int,), "number": (float, int), "string": (str,),
         "array": (list,), "object": (dict,), "null": (type(None),)}


def plain(tok, text):
    ids = tok.encode(text, parse_special=False, plain=[(0, len(text))])
    if any(i >= 248044 for i in ids):
        raise ValueError("unexpected control token in text")
    return ids


def definitions(tools):
    if not isinstance(tools, list) or len(tools) > 32:
        raise ValueError("expected up to 32 function definitions")
    specs = {}
    for t in tools:
        if not isinstance(t, dict) or t.get("type") != "function" or not isinstance(t.get("function"), dict):
            raise ValueError("expected a function tool")
        f = t["function"]
        name, args = f.get("name"), f.get("parameters", {})
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in specs:
            raise ValueError("invalid or duplicate function name")
        if not isinstance(args, dict) or args.get("type", "object") != "object":
            raise ValueError("tool parameters must describe an object")
        fields, required = args.get("properties", {}), args.get("required", [])
        if not isinstance(fields, dict) or not isinstance(required, list) or any(
            not isinstance(s, str) or s not in fields for s in required
        ):
            raise ValueError("invalid tool properties or required keys")
        for key, spec in fields.items():
            if (not NAME.fullmatch(key) or not isinstance(spec, dict) or
                    not isinstance(spec.get("type"), str) or spec["type"] not in TYPES or
                    not isinstance(spec.get("enum", []), list)):
                raise ValueError(f"unsupported parameter type for {key}")
        specs[name] = args
    return specs


def signatures(tools):
    block = json.dumps(tools, ensure_ascii=False, allow_nan=False)
    if len(block) > 16384:
        raise ValueError("tool definitions exceed 16384 characters")
    return ('\nAvailable functions:\n<tools>\n' + block + '\n</tools>\n'
            'Call a function only when needed, in the non-spoken slot. Use '
            '<function name="name"><param name="key">value</param></function>. '
            'Wait for a tool response before reporting its result.')


def parse_call(wire, specs):
    # MiniCPM-o uses attributes, unlike the <function=...> chat dialect.
    if "<!" in wire.replace("<![CDATA[", ""):
        raise ValueError("unexpected declaration in function call")
    try:
        root = ET.fromstring(wire)
    except ET.ParseError as exc:
        raise ValueError("malformed function call") from exc
    name = root.get("name")
    if (root.tag != "function" or set(root.attrib) != {"name"} or name not in specs
            or (root.text or "").strip()):
        raise ValueError("expected a declared function")
    schema = specs[name]
    fields = schema.get("properties", {})
    args = {}
    for p in root:
        key = p.get("name")
        if (p.tag != "param" or set(p.attrib) != {"name"} or len(p) or (p.tail or "").strip()
                or key not in fields or key in args):
            raise ValueError("invalid function parameter")
        spec = fields[key]
        raw = p.text or ""
        value = raw if spec["type"] == "string" else json.loads(raw)
        if (type(value) not in TYPES[spec["type"]] or ("enum" in spec and value not in spec["enum"])
                or (isinstance(value, float) and not math.isfinite(value))):
            raise ValueError(f"wrong value for {key}")
        args[key] = value
    if not set(schema.get("required", [])).issubset(args):
        raise ValueError("missing required parameter")
    return {"name": name, "arguments": args}


@dataclass
class Pending:
    call: dict
    unit: int
    deadline: float
    prefix: list[int]
    parts: str | None = None
    discarding: bool = False
    result: list[int] | None = None

    def limit(self, capacity):
        # Outer event delimiters and the two closing tags after the value.
        return capacity - len(self.prefix) - 4


class Calls:
    """One session's outstanding calls. No execution, retries or replay side effects."""

    def __init__(self, tok, tools):
        self.tok = tok
        self.specs = definitions(tools)
        self.serial = 0
        self.pending = {}

    def next_id(self):
        self.serial += 1
        return f"tc_{self.serial:06d}"

    def register(self, key, wire, unit):
        call = parse_call(wire, self.specs)
        if len(self.pending) >= MAX_CALLS or any(p.call == call for p in self.pending.values()):
            raise ValueError("duplicate or excess pending call")
        prefix = [248150, 248152, *plain(self.tok, key), 248153, 248066]
        self.pending[key] = Pending(call, unit, time.monotonic() + TIMEOUT, prefix)
        return call

    def result(self, key, kind, content):
        p = self.pending.get(key)
        if not p or time.monotonic() >= p.deadline:
            return False
        # The rest of a rejected stream may already be in flight. Only its
        # done marks the boundary. A whole replacement needs no such marker.
        if p.discarding and kind != "input.tool_result":
            if kind == "input.tool_result.done":
                p.discarding = False
            return False
        if p.result is not None:
            return False
        if kind == "input.tool_result.done":
            if p.parts is None:
                raise ValueError("tool_result.done requires an earlier delta")
            value = p.parts
        else:
            delta = kind == "input.tool_result.delta"
            if not delta and p.parts is not None:
                raise ValueError("finish the partial result with tool_result.done")
            try:
                value = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, allow_nan=False)
                if delta:
                    value = (p.parts or "") + value
                if len(value) > MAX_RESULT_CHARS:
                    raise ValueError(f"tool result exceeds {MAX_RESULT_CHARS} characters")
            except ValueError:
                if delta:
                    p.parts = None
                    p.discarding = True
                raise
            if delta:
                p.parts = value
                return True
        p.parts = None
        p.result = plain(self.tok, value)
        return True

    def consume(self, capacity):
        ids, events, spans = [], [], []
        now = time.monotonic()
        # Insertion order is the order of the non-spoken slots, even if a
        # later request finishes first. At most one call originates per unit.
        for key, p in list(self.pending.items()):
            result = p.result
            limit = p.limit(capacity)
            if result is not None and len(result) > limit:
                p.result = None
                if now < p.deadline:
                    events.append({"type": "too_large", "tool_call_id": key,
                                   "result_tokens": len(result), "max_result_tokens": max(0, limit)})
                    continue
                result = None
            status = "tool_result"
            if result is None:
                if now < p.deadline:
                    continue
                result = plain(self.tok, '{"error":"timeout"}')
                status = "timeout"
                if len(result) > limit:
                    events.append({"type": status, "tool_call_id": key, "delivered": False})
                    del self.pending[key]
                    continue
            if len(ids) + len(result) > limit:
                break  # Fits an empty unit. Leave it queued for the next one.
            ids.extend((*p.prefix, *result, 248067, 248151))
            # Index after this result, including the shared opening marker.
            spans.append((p.unit, len(ids) + 1))
            events.append({"type": status, "tool_call_id": key})
            del self.pending[key]
        return ([248148, *ids, 248149] if ids else []), events, spans
