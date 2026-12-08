"""LM Studio's REST API (v0) beside the OpenAI one, so a client written for LM Studio finds the model and whether it reads pictures.

    GET  /api/v0/models            {"object": "list", "data": [{"id", "object": "model", "type": "vlm" | "llm", "arch", "publisher",
                                    "compatibility_type", "quantization", "state", "max_context_length", "capabilities"}]}
    GET  /api/v0/models/{id}       one of them
    POST /api/v0/chat/completions  the same as /v1/chat/completions (images included)

LM Studio's /v1 routes are OpenAI's, which the server already has.  Text completion (/v1/completions, /api/v0/completions) and
embeddings are not offered: the answer is a 501 that says to use chat completions.
"""
from __future__ import annotations

import time

POST_ALIASES = {"/api/v0/chat/completions": "/v1/chat/completions"}
NOT_OFFERED = ("/v1/completions", "/api/v0/completions", "/v1/embeddings", "/api/v0/embeddings")
NOT_OFFERED_MESSAGE = ("this server offers chat completions only (POST /v1/chat/completions); text completion and embeddings are not available "
                       "for this model")


def model_entry(svc, model_id: str, *, arch: str | None = None) -> dict:
    vision = bool(svc.has_vision())
    loaded = bool(svc.loaded()) or bool(getattr(svc, "idle_unload_s", 0))
    caps = ["tool_use"]
    if vision:
        caps.append("vision")
    return {"id": model_id, "object": "model", "type": "vlm" if vision else "llm", "publisher": "strata",
            "arch": arch or str(getattr(svc, "model_arch", "") or "strata"), "compatibility_type": "strata",
            "quantization": "", "state": "loaded" if loaded else "not-loaded", "max_context_length": int(svc.reported_ctx() or 0),
            "loaded_context_length": int(svc.reported_ctx() or 0), "capabilities": caps, "created": int(getattr(svc, "started_at", 0) or time.time())}


def models_payload(svc) -> dict:
    ids = [svc.model, *list(getattr(svc, "aliases", None) or [])]
    return {"object": "list", "data": [model_entry(svc, i) for i in dict.fromkeys(ids)]}
