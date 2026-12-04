"""SGLang parser for Qwen4's XML tool calls.

Only SGLang's detector base and result types are required. Tool definitions may
be SGLang/Pydantic objects or ordinary dictionaries (JSON Schema).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, ToolCallItem

logger = logging.getLogger(__name__)

TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
_CALL_RE = re.compile(
    rf"{re.escape(TOOL_OPEN)}\r?\n<function=(?P<name>.*?)>\r?\n"
    rf"(?P<body>.*?)</function>\r?\n{re.escape(TOOL_CLOSE)}",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n"
    r"(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _schema_type(schema: Any) -> str | None:
    """Small JSON-Schema type inference; enough for OpenAI tool parameters."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return "number"
    return None


def _decode_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _properties(function_name: str, tools: list[Any] | None) -> dict[str, Any]:
    for tool in tools or []:
        if _get(tool, "type") != "function":
            continue
        function = _get(tool, "function")
        if _get(function, "name") != function_name:
            continue
        parameters = _get(function, "parameters", {}) or {}
        properties = _get(parameters, "properties", {}) or {}
        return properties if isinstance(properties, dict) else {}
    return {}


def _decode_call(name: str, body: str, tools: list[Any]) -> dict[str, Any] | None:
    body = body.replace("\r\n", "\n")
    name = name.strip()
    if not name:
        return None
    schemas = _properties(name, tools)
    arguments = {
        match.group("key"): _decode_value(
            match.group("value"), schemas.get(match.group("key"))
        )
        for match in _ARG_RE.finditer(body)
    }
    return {"name": name, "arguments": arguments}


def _calls(text: str, tools: list[Any]) -> list[dict[str, Any]]:
    return [
        call
        for match in _CALL_RE.finditer(text)
        if (call := _decode_call(match.group("name"), match.group("body"), tools))
        is not None
    ]


def _partial_open_suffix(text: str) -> int:
    for size in range(min(len(text), len(TOOL_OPEN) - 1), 0, -1):
        if TOOL_OPEN.startswith(text[-size:]):
            return size
    return 0


class Qwen4Detector(BaseFormatDetector):
    """Non-streaming and streaming detector used by ``--tool-call-parser qwen4``."""

    def __init__(self):
        super().__init__()
        self.bot_token, self.eot_token = TOOL_OPEN, TOOL_CLOSE
        self._normal_pos = 0

    def has_tool_call(self, text: str) -> bool:
        return TOOL_OPEN in text

    def detect_and_parse(self, text: str, tools: list[Any]) -> StreamingParseResult:
        open_pos = text.find(TOOL_OPEN)
        if open_pos < 0:
            return StreamingParseResult(normal_text=text)
        normal = text[:open_pos]
        calls = [
            ToolCallItem(
                tool_index=index,
                name=call["name"],
                parameters=json.dumps(call["arguments"], ensure_ascii=False),
            )
            for index, call in enumerate(_calls(text, tools))
        ]
        return StreamingParseResult(normal_text=normal, calls=calls)

    def _normal(self, limit: int | None = None) -> str:
        if limit is None:
            partial = _partial_open_suffix(self._buffer)
            limit = len(self._buffer) - partial
        if limit <= self._normal_pos:
            return ""
        text = self._buffer[self._normal_pos : limit]
        self._normal_pos = limit
        return text

    def parse_streaming_increment(
        self, new_text: str, tools: list[Any]
    ) -> StreamingParseResult:
        self._buffer += new_text
        open_pos = self._buffer.find(TOOL_OPEN)
        if open_pos < 0:
            return StreamingParseResult(normal_text=self._normal())

        normal = self._normal(open_pos)
        output = []
        parsed = _calls(self._buffer[open_pos:], tools)
        for call in parsed[self.current_tool_id + 1 :]:
            self.current_tool_id += 1
            parameters = json.dumps(call["arguments"], ensure_ascii=False)
            self.prev_tool_call_arr.append(call)
            self.streamed_args_for_tool.append(parameters)
            output.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=call["name"],
                    parameters=parameters,
                )
            )
        return StreamingParseResult(normal_text=normal, calls=output)

    def finish(self, tools: list[Any]) -> StreamingParseResult:
        result = self.parse_streaming_increment("", tools)
        if TOOL_OPEN not in self._buffer:
            result.normal_text += self._buffer[self._normal_pos :]
            self._normal_pos = len(self._buffer)
        elif self._buffer.rfind(TOOL_OPEN) > max(
            (match.end() for match in _CALL_RE.finditer(self._buffer)), default=-1
        ):
            logger.warning("Qwen4 stream ended inside an incomplete tool call")
        return result

    def supports_structural_tag(self) -> bool:
        return False

    def parses_required_natively(self) -> bool:
        return True

    def structure_info(self):
        raise NotImplementedError(
            "Qwen4 dynamic function/parameter tags use native parsing"
        )
