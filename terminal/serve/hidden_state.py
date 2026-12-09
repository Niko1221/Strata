"""Opt-in export of the last prompt token's residual, on a chat-completions request.

The field is ``return_hidden_states: "last_prompt_token"``. The engine line is ``HS ...`` and is not part of the
answer text. A server that does not see ``hidden=r39`` on the engine's INFO line does not send the key (an older
engine rejects an unknown GEN key) and reports ``status: unavailable`` instead.
"""
from __future__ import annotations

import base64
import struct

REQUEST_VALUE = "last_prompt_token"
REPRESENTATION = "r39"


class HiddenExport:
    """One hidden-state result yielded by the engine reader before the first answer token."""

    def __init__(self, payload: dict):
        self.payload = payload


def not_supported_payload() -> dict:
    return {
        "status": "unavailable",
        "code": "not_supported",
        "request": REQUEST_VALUE,
        "message": "this model and backend do not export the last prompt token's hidden state",
    }


def not_produced_payload() -> dict:
    return {
        "status": "unavailable",
        "code": "not_produced",
        "request": REQUEST_VALUE,
        "message": "the engine did not export a hidden state for this request",
    }


def _num(fields: dict, key: str) -> int | None:
    raw = fields.get(key)
    if raw is None or not str(raw).lstrip("-").isdigit():
        return None
    return int(raw)


_HS_KEYS = {"status", "asked", "rep", "point", "layer", "hc", "dim", "dtype", "order", "format", "model", "rows", "row", "code"}


def parse_hs_line(line: str) -> dict:
    """The engine's ``HS`` line. A line that is not a well-formed vector is ``unavailable``, never answer text.

    The base64 payload may itself contain ``=``. Only a known key is a field; the last token is the vector.
    """
    parts = line.split()
    if not parts or parts[0] != "HS":
        return not_produced_payload()
    fields = {}
    data = None
    for part in parts[1:]:
        key, sep, val = part.partition("=")
        if sep and key in _HS_KEYS and data is None:
            fields[key] = val
        else:
            data = part if data is None else data + part
    status = fields.get("status")
    if status == "unavailable":
        return {
            "status": "unavailable",
            "code": fields.get("code") or "not_supported",
            "request": fields.get("asked") or REQUEST_VALUE,
            "message": "the engine could not export the last prompt token's hidden state",
        }
    hc, dim = _num(fields, "hc"), _num(fields, "dim")
    layer = _num(fields, "layer")
    rows, row = _num(fields, "rows"), _num(fields, "row")
    if status != "ok" or not data or hc is None or dim is None or hc < 1 or dim < 1 or layer is None:
        return not_produced_payload()
    if rows is None or row is None or row != rows - 1 or rows < 1:
        return not_produced_payload()
    try:
        raw = base64.b64decode(data, validate=True)
    except Exception:
        return not_produced_payload()
    if len(raw) != hc * dim * 4:
        return not_produced_payload()
    return {
        "status": "ok",
        "request": fields.get("asked") or REQUEST_VALUE,
        "representation": fields.get("rep") or "",
        "point": fields.get("point") or "",
        "layer_index": layer,
        "shape": [hc, dim],
        "dtype": "float32",
        "order": fields.get("order") or "",
        "format": "float32_le_base64",
        "model": _unpct(fields.get("model") or ""),
        "rows": rows,
        "row": row,
        "data": data,
    }


def decode_vector(payload: dict) -> list[float] | None:
    """Little-endian float32 values, or None when the payload is not a vector."""
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return None
    shape = payload.get("shape")
    if not (isinstance(shape, list) and len(shape) == 2):
        return None
    n = int(shape[0]) * int(shape[1])
    try:
        raw = base64.b64decode(payload.get("data") or "", validate=True)
    except Exception:
        return None
    if len(raw) != n * 4:
        return None
    return list(struct.unpack("<" + "f" * n, raw))


def _unpct(s: str) -> str:
    out = bytearray()
    i = 0
    while i < len(s):
        if s[i] == "%" and i + 2 < len(s):
            try:
                out.append(int(s[i + 1:i + 3], 16))
                i += 3
                continue
            except ValueError:
                pass
        out.append(ord(s[i]) & 0xFF)
        i += 1
    return out.decode("utf-8", "replace")
