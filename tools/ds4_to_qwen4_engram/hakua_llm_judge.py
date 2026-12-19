"""Hakua-Memory LLM-as-a-Judge arbitration module for Strata Online Residual-L1 contradictions.

Zero external dependencies (stdlib urllib + json). Works with any OpenAI-compatible
local endpoint (Strata / llama-server / vLLM) and fails closed to QUARANTINE on
parse errors or timeouts so corrupted outputs never overwrite verified beliefs."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Callable
import urllib.request

DEFAULT_JUDGE_BASE_URL = "http://127.0.0.1:8080"
VALID_VERDICTS = frozenset({"ACCEPT_NEW", "KEEP_OLD", "QUARANTINE"})
# ACCEPT_OLD is the same decision as KEEP_OLD; REJECT means the judge refused to
# arbitrate, which must fail closed to QUARANTINE rather than accept anything.
VERDICT_ALIASES = {"ACCEPT_OLD": "KEEP_OLD", "REJECT": "QUARANTINE"}

SYSTEM_PROMPT = """You are the Hakua-Memory Epistemic Judge for a local LLM's online memory overlay.
A suffix context triggered a contradiction between an existing active belief (OLD) and a newly observed candidate (NEW).

Decide strictly among three verdicts:
- ACCEPT_NEW: NEW is clearly more authoritative, newer, or corrects a stale/false OLD belief.
- KEEP_OLD: OLD is reliable and NEW appears to be noise, hypothetical, sarcastic, or a false belief.
- QUARANTINE: Evidence is ambiguous, conflicting, or insufficient; disable this suffix until confirmed.

Respond ONLY with a single JSON object matching this exact schema:
{
  "verdict": "ACCEPT_NEW" | "KEEP_OLD" | "QUARANTINE",
  "score": <float between 0.0 and 1.0>,
  "false_belief_detected": <boolean>,
  "reason": "<concise 1-sentence justification>"
}"""


@dataclass(frozen=True)
class JudgeResult:
    verdict: str
    score: float
    false_belief_detected: bool
    reason: str
    raw_response: str = ""
    fallback_used: bool = False

    def to_cpp_command(self, suffix_hash: int, order: int) -> dict[str, Any]:
        """Payload matching strata::d4q4::OnlineResidualMemory::apply_judge_verdict."""
        return {
            "suffix_hash": int(suffix_hash),
            "order": int(order),
            "verdict": self.verdict,
            "confidence": round(self.score, 4),
            "false_belief_detected": self.false_belief_detected,
        }


def normalize_verdict(value: str) -> str:
    """Upper-case a verdict and fold owner-facing aliases onto the canonical set."""
    verdict = str(value).strip().upper()
    return VERDICT_ALIASES.get(verdict, verdict)


def resolve_chat_completions_url(base_url: str | None = None, endpoint: str | None = None) -> str:
    """Resolve the OpenAI-compatible /v1/chat/completions URL.

    An explicit ``endpoint`` wins. Otherwise ``base_url`` (or STRATA_JUDGE_BASE_URL,
    with the legacy full-URL STRATA_JUDGE_URL as a fallback) is normalised: a URL
    ending in /chat/completions is used as-is, /v1 gets /chat/completions appended,
    and anything else gets /v1/chat/completions appended.
    """
    if endpoint:
        return endpoint
    base = base_url or os.environ.get("STRATA_JUDGE_BASE_URL")
    if not base:
        legacy = os.environ.get("STRATA_JUDGE_URL")
        if legacy:
            return legacy
        base = DEFAULT_JUDGE_BASE_URL
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def build_judge_messages(
    event: dict[str, Any],
    *,
    context_text: str = "",
    old_text: str = "",
    new_text: str = "",
    old_source: str = "",
    new_source: str = "",
) -> list[dict[str, str]]:
    user_payload = {
        "suffix_hash": event.get("suffix_hash"),
        "order": event.get("order"),
        "context_text": context_text or f"<suffix_hash:{event.get('suffix_hash')}>",
        "old_belief": {
            "token_id": event.get("old_token"),
            "text": old_text,
            "provenance_id": event.get("old_provenance_id"),
            "source": old_source,
            "logit_delta": event.get("old_weight"),
        },
        "new_candidate": {
            "token_id": event.get("new_token"),
            "text": new_text,
            "provenance_id": event.get("new_provenance_id"),
            "source": new_source,
            "logit_delta": event.get("new_weight"),
        },
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def parse_judge_response(raw_text: str) -> JudgeResult:
    """Extract and strictly validate JudgeResult JSON; fail closed to QUARANTINE on error."""
    cleaned = re.sub(r" thinking.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1) if fence else cleaned
    if not candidate.startswith("{"):
        brace = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if brace:
            candidate = brace.group(0)

    try:
        data = json.loads(candidate)
        if not isinstance(data, dict):
            raise ValueError("top-level JSON is not an object")
        verdict = normalize_verdict(data.get("verdict", ""))
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"invalid verdict: {verdict!r}")
        score_raw = data["score"]
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            raise ValueError(f"score must be a number: {score_raw!r}")
        score = float(score_raw)
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"score out of [0,1]: {score}")
        fb = data.get("false_belief_detected", False)
        if not isinstance(fb, bool):
            raise ValueError("false_belief_detected must be bool")
        reason = str(data.get("reason", "")).strip() or "No reason provided"
        return JudgeResult(
            verdict=verdict,
            score=score,
            false_belief_detected=fb,
            reason=reason,
            raw_response=raw_text,
            fallback_used=False,
        )
    except Exception as exc:
        return JudgeResult(
            verdict="QUARANTINE",
            score=0.0,
            false_belief_detected=False,
            reason=f"Fail-closed quarantine due to invalid judge output: {exc}",
            raw_response=raw_text,
            fallback_used=True,
        )


def call_openai_compatible_judge(
    messages: list[dict[str, str]],
    *,
    endpoint: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    max_tokens: int = 256,
) -> str:
    """POST to an OpenAI-compatible chat endpoint and return the assistant content.

    The URL comes from ``endpoint`` or ``base_url``; the model and bearer key come
    from the arguments or STRATA_JUDGE_MODEL / STRATA_JUDGE_API_KEY.
    """
    url = resolve_chat_completions_url(base_url=base_url, endpoint=endpoint)
    mdl = model or os.environ.get("STRATA_JUDGE_MODEL", "qwen4-35b-a3b")
    key = api_key if api_key is not None else os.environ.get("STRATA_JUDGE_API_KEY", "local-strata")
    body = json.dumps(
        {
            "model": mdl,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return str(payload["choices"][0]["message"]["content"])


def arbitrate_contradiction(
    event: dict[str, Any],
    *,
    context_text: str = "",
    old_text: str = "",
    new_text: str = "",
    old_source: str = "",
    new_source: str = "",
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
    endpoint: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    max_tokens: int = 256,
) -> JudgeResult:
    """Run LLM-as-a-Judge arbitration; network/HTTP failures fail closed to QUARANTINE."""
    messages = build_judge_messages(
        event,
        context_text=context_text,
        old_text=old_text,
        new_text=new_text,
        old_source=old_source,
        new_source=new_source,
    )
    try:
        if llm_fn is not None:
            raw = llm_fn(messages)
        else:
            raw = call_openai_compatible_judge(
                messages,
                endpoint=endpoint,
                base_url=base_url,
                model=model,
                api_key=api_key,
                timeout_s=timeout_s,
                max_tokens=max_tokens,
            )
    except Exception as exc:
        return JudgeResult(
            verdict="QUARANTINE",
            score=0.0,
            false_belief_detected=False,
            reason=f"Fail-closed quarantine due to judge transport error: {exc}",
            raw_response="",
            fallback_used=True,
        )
    return parse_judge_response(raw)
