"""pub_ans.py <chat json> : print the answer text, the token counts and the server's own tokens-per-second numbers of one chat answer (one line each)."""
import json
import sys

d = json.loads(open(sys.argv[1], encoding="utf-8").read())
text = (((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip().replace("\n", " ")
u, t = d.get("usage") or {}, d.get("timings") or {}
print("ANSWER: %s" % text[:300])
print("TOKENS: prompt %s, completion %s | decode %.1f tok/s (%s tokens in %s ms) | prefill %.1f tok/s | draft %s accepted %s" % (
    u.get("prompt_tokens"), u.get("completion_tokens"), float(t.get("predicted_per_second") or 0), t.get("predicted_n"), t.get("predicted_ms"),
    float(t.get("prompt_per_second") or 0), t.get("draft_n"), t.get("draft_n_accepted")))
sys.exit(0 if text else 1)
