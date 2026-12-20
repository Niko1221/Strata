"""Glimmer 1.5 messages, native recipients and ATEM tool calls."""
import html
import json
import re
import uuid


def fail(message):
    raise ValueError(message)


def function_name(tool):
    if isinstance(tool, dict) and tool.get("type") == "function":
        fn = tool.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and re.fullmatch(r"[\w.-]+", name, re.ASCII):
            if name not in ("self", "user", "commentary"):
                return name
    fail("expected a function with a valid, non-reserved name")


def history(messages, images=None):
    if not isinstance(messages, list) or not messages:
        fail("expected nonempty messages")
    result, pending = [], {}
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in (
                "system", "developer", "user", "assistant", "tool"):
            fail("invalid message role")
        role, body = m["role"], m.get("content")
        if isinstance(body, list) and body:
            parts = []
            for part in body:
                if not isinstance(part, dict):
                    fail("expected a content part")
                kind = part.get("type")
                if kind == "text" and isinstance(part.get("text"), str):
                    parts.append(dict(type="text", text=part["text"]))
                elif kind == "image_url" and role == "user" and images is not None:
                    source = part.get("image_url")
                    if not isinstance(source, dict) or not isinstance(source.get("url"), str):
                        fail("expected image_url.url")
                    if len(images) >= 8:
                        fail("expected at most eight images")
                    images.append(source["url"])
                    parts.append(dict(type="image_url"))
                else:
                    fail("expected text or a user image_url")
            body = parts
        elif not isinstance(body, str) and not (role == "assistant" and body is None and m.get("tool_calls")):
            fail("expected text or a nonempty content array")
        out = dict(role=role, content=body)
        if role == "assistant":
            thought = m.get("reasoning_content") or m.get("reasoning")
            if thought:
                if not isinstance(thought, str):
                    fail("expected text reasoning")
                out["reasoning_content"] = thought
            if m.get("tool_calls"):
                if not isinstance(m["tool_calls"], list):
                    fail("expected tool_calls array")
                out["tool_calls"] = []
                for call in m["tool_calls"]:
                    name = function_name(call)
                    key = call.get("id")
                    if not isinstance(key, str) or not key or key in pending:
                        fail("expected unique tool call id")
                    args = call["function"].get("arguments")
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict):
                        fail("function arguments must be a JSON object")
                    json.dumps(args, allow_nan=False)
                    pending[key] = name
                    out["tool_calls"].append(dict(id=key, type="function",
                                                  function=dict(name=name, arguments=args)))
        elif role == "tool":
            key, name = m.get("tool_call_id"), m.get("name")
            if key is not None:
                if not isinstance(key, str) or key not in pending:
                    fail("unknown tool_call_id")
                match = pending.pop(key)
                if name is not None and name != match:
                    fail("tool name does not match tool_call_id")
                name = match
                out["tool_call_id"] = key
            if not isinstance(name, str) or not name:
                fail("tool result needs a name or matching tool_call_id")
            out["name"] = name
        result.append(out)
    return result


class Policy:
    def __init__(self, request):
        tools = request.get("tools")
        if tools is None:
            tools = []
        if not isinstance(tools, list):
            fail("expected a tools array")
        self.schemas = {}
        for tool in tools:
            name = function_name(tool)
            params = tool["function"].get("parameters", {})
            if (name in self.schemas or not isinstance(params, dict) or
                    not isinstance(params.get("properties", {}), dict)):
                fail("duplicate function or invalid parameters")
            self.schemas[name] = params.get("properties", {})
        choice = request.get("tool_choice")
        if choice is None:
            choice = "auto"
        if isinstance(choice, dict):
            name = function_name(choice)
            if name not in self.schemas:
                fail("unknown tool_choice function")
            tools = [t for t in tools if function_name(t) == name]
            self.schemas = {name: self.schemas[name]}
            choice = "required"
        if choice not in ("none", "required", "auto"):
            fail("unsupported tool_choice")
        self.required = choice == "required"
        if self.required and not tools:
            fail("tool_choice requires tools")
        if choice == "none":
            tools = []
            self.schemas.clear()
        self.tools = tools
        self.parallel = request.get("parallel_tool_calls", True)
        if type(self.parallel) is not bool:
            fail("parallel_tool_calls must be boolean")
        kwargs = request.get("chat_template_kwargs", {})
        if not isinstance(kwargs, dict):
            fail("expected chat_template_kwargs object")
        self.thinking = request.get("enable_thinking", kwargs.get("enable_thinking"))
        if self.thinking is not None and type(self.thinking) is not bool:
            fail("enable_thinking must be boolean")
        self.prefix = ""
        if self.thinking is True:
            self.prefix = " to=self<|message|>"
        elif self.thinking is False:
            if not tools:
                self.prefix = " to=user<|message|>"
            elif self.required and len(tools) == 1:
                self.prefix = " to=" + next(iter(self.schemas)) + "<|message|>"
            else:
                # Leave recipient selection to the model after an empty plan.
                self.prefix = " to=self<|message|><|eom|><|start|>assistant"
        stop = request.get("stop")
        self.stops = [] if stop is None else [stop] if isinstance(stop, str) else stop
        if (not isinstance(self.stops, list) or len(self.stops) > 4 or
                any(not isinstance(s, str) or not s for s in self.stops)):
            fail("expected up to four nonempty stop strings")


INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)">\s*(.*?)</atem:invoke>', re.S)
PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)


def parse_call(recipient, body, schemas):
    # Values are unescaped text, not XML. Preserve whitespace and strings
    # that look like numbers, including postal codes and account IDs.
    block = re.fullmatch(r'\s*<atem:function_calls>\s*(.*?)\s*</atem:function_calls>\s*', body, re.S)
    call = INVOKE.fullmatch(block[1]) if block else None
    if not call or html.unescape(call[1]) != recipient or recipient not in schemas:
        fail("malformed or unexpected function call")
    args = {}
    rest = call[2].lstrip()
    while rest:
        match = PARAM.match(rest)
        if not match:
            fail("malformed tool parameter")
        key, value = html.unescape(match[1]), match[2]
        if key in args:
            fail("duplicate tool parameter")
        schema = schemas[recipient].get(key)
        kind = schema.get("type") if isinstance(schema, dict) else None
        if kind != "string":
            try:
                value = json.loads(value)
            except ValueError:
                if kind in ("number", "integer", "boolean", "object", "array", "null"):
                    fail("invalid JSON tool parameter")
        args[key] = value
        rest = rest[match.end():].lstrip()
    return dict(id="call_" + uuid.uuid4().hex, type="function",
                function=dict(name=recipient, arguments=json.dumps(args, ensure_ascii=False, allow_nan=False)))


class Channels:
    """Consume decoded fragments. Only complete native calls become executable."""
    boundaries = ("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>")
    text_tags = ("<think>", "</think>", "<atem:", "</atem:", "<|")

    def __init__(self, policy, emit):
        self.policy, self.emit = policy, emit
        self.buffer = policy.prefix
        self.recipient = None
        self.inline_thought = 0
        self.calls = []
        self.message = dict(role="assistant", content="")
        self.stopped = False

    def text(self, key, value):
        if not value:
            return
        self.message[key] = self.message.get(key, "") + value
        self.emit({key: value})

    def body(self, final, truncated=False):
        name = self.recipient
        if name not in ("self", "user", "commentary"):
            if final and not truncated:
                if self.calls and not self.policy.parallel:
                    fail("parallel calls are disabled")
                call = parse_call(name, self.buffer, self.policy.schemas)
                self.emit(dict(tool_calls=[dict(index=len(self.calls), **call)]))
                self.calls.append(call)
            return
        private = name == "self"
        stops = () if private else self.policy.stops
        for stop in stops:
            pos = self.buffer.find(stop)
            if pos >= 0:
                self.buffer = self.buffer[:pos]
                self.stopped = True
        if not private and re.search(r"</?atem:", self.buffer):
            fail("unexpected ATEM in text channel")
        # Hold possible prefixes of delimiters until the next fragment.
        hold = 0
        if not self.stopped:
            words = self.text_tags if final else (*stops, *self.text_tags)
            for word in words:
                for k in range(min(len(self.buffer), len(word)-1), hold, -1):
                    if self.buffer.endswith(word[:k]):
                        hold = k
                        break
        if final and (not truncated or hold == 1):
            hold = 0
        split = len(self.buffer)-hold
        if not private or self.policy.thinking is not False:
            self.text("reasoning_content" if private else "content", self.buffer[:split])
        self.buffer = self.buffer[split:]

    def feed(self, fragment):
        self.buffer += fragment
        while not self.stopped:
            if self.recipient is None:
                head, marker, tail = self.buffer.partition("<|message|>")
                if not marker:
                    return
                head = head.removeprefix("<|start|>").removeprefix("assistant").strip()
                if head and not head.startswith("to="):
                    fail("invalid recipient header")
                self.recipient = head[3:] if head else "user"
                self.buffer = tail
            # Tool parameters can contain arbitrary text. Only native
            # boundaries end a function recipient, never a textual tag.
            pattern = r"<\|"
            if self.recipient in ("user", "commentary") or self.inline_thought:
                pattern = r"<\||</?think>"
            boundary = re.search(pattern, self.buffer)
            if not boundary:
                self.body(False)
                return
            if boundary[0] != "<|":
                before, tag, rest = self.buffer.partition(boundary[0])
                self.buffer = before
                self.body(True)
                self.buffer = rest
                self.inline_thought = max(0, self.inline_thought + (1 if tag == "<think>" else -1))
                self.recipient = "self" if self.inline_thought else "user"
                continue
            marker, sep, rest = self.buffer[boundary.start():].partition("|>")
            if not sep:
                return
            marker += sep
            if marker not in self.boundaries:
                fail("unexpected control token")
            self.buffer = self.buffer[:boundary.start()]
            self.body(True)
            self.buffer, self.recipient = rest, None
            self.inline_thought = 0
            if marker in ("<|eot|>", "<|end_of_text|>"):
                self.stopped = True

    def finish(self):
        if not self.stopped and self.recipient is not None:
            self.buffer = self.buffer.partition("<|")[0]
            self.body(True, truncated=True)
        if self.calls:
            self.message["tool_calls"] = self.calls
            self.message["content"] = self.message["content"] or None
        if self.policy.required and not self.calls and self.stopped:
            fail("model did not produce the required tool call")
        reason = "tool_calls" if self.calls else "stop"
        return self.message, reason if self.stopped else "length"
