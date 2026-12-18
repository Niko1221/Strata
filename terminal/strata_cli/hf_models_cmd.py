"""`strata models remote`: GGUF repositories on the Hugging Face Hub that this engine can run.

Reads the saved answer when it is recent, otherwise asks the Hub once and saves it.
Nothing is downloaded; the command only lists what exists and what sizes it has.
"""

from __future__ import annotations

import json
import sys


def run(a) -> int:
    from strata_control import hf_discovery
    try:
        payload = hf_discovery.discover(a.search, a.limit, timeout=a.timeout,
                                        refresh=a.refresh, max_age_hours=a.max_age)
    except (hf_discovery.HubError, ValueError, OSError) as exc:
        print(f"strata: {exc}", file=sys.stderr)
        return 3
    if a.output == "json":
        print(json.dumps({"schema_version": 1, "ok": True, **payload}, ensure_ascii=False, allow_nan=False))
        return 0
    if not payload["models"]:
        print("No Hugging Face Hub GGUF repository matches this search with a model type the engine runs.")
        return 0
    saved = "saved answer; --refresh asks the Hub again" if payload.get("cached") else "asked the Hub now"
    print(f"{len(payload['models'])} models the engine can run ({saved}):")
    for row in payload["models"]:
        quants = ", ".join(
            row_quant["quant"] + (f" {row_quant['bytes'] / 1e9:.1f} GB" if row_quant.get("bytes") else "")
            for row_quant in row["quants"][:6])
        print(f"  {row['repo']}  [{row['family']}]  {quants}")
    print(f"Saved in {hf_discovery.cache_path()}.")
    return 0
