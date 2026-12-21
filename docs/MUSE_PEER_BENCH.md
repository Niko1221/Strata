# Matched Muse speed comparisons

Run `python tools/evolution/muse_peer_bench.py manifest.json` on saved evidence.
Paths are relative to the manifest. The command prints JSON and exits 0 only
when every gate passes. It loads no models. The manifest records operator
observations. Keep the original command lines, per-card logs, model receipts
and review records with it. The scorer cannot independently verify those claims.

Make one manifest per workload. The following is a template. Replace the
placeholders with observed values and verified lowercase SHA-256 digests.

```json
{
  "candidate": {
    "scope": "model", "version": "<commit>", "date": "2026-12-21",
    "system": "<same host, CPU, RAM and OS>", "driver": "<version>",
    "gpus": ["RTX 5060 Ti@0000:01:00.0"],
    "model": "Muse-Glimmer-1.5-30B", "quant": "Q4_K",
    "dense_sha256": "<original weights>", "engine_sha256": "<exe>",
    "moe_sha256": "<packed weights>", "kv": "<type>", "qsa": "off",
    "draft": "off", "context": 4096, "batch": 1, "temperature": 0,
    "timing": "resident", "prefix_cache": false,
    "comparison": "matched/result.json", "practical": "tasks/moe.json",
    "review": {"pelican": "pending", "pagoda": "pending"}
  },
  "basalt": {"scope": "incompatible", "reason": "different weights"},
  "maya": {"scope": "unmeasured"},
  "yasakani": {"scope": "kernel", "reason": "token selection only"},
  "leansonic": {"scope": "incompatible", "reason": "NVFP4 recipe"}
}
```

- Use `muse_compare.py` results with the adjacent `candidate.input` and
  `dense.input`. Use `muse_practical.py` results with `sha256.json`.
  Supply the QSA digest when enabled. Record the GPU names and PCI addresses
  in execution order. Match the physical machine, driver, day, source weights,
  quantization, KV format, context and drafting mode. Run engines sequentially.
  Use `off`, `lookup` or `julietta:<sha256>` for the draft. For the GPU
  network, supply `tasks/draft.json` and use the same proposal file for
  both benchmarks. The scorer checks its hash and verification counts.
  The layer-zero experimental router has its own `julietta.json`.
- For a measured peer supply its own fields from `scope` through `prefix_cache`
  above, omitting `engine_sha256` and `moe_sha256`. Add `prompt_ids` (the
  actual input ID array), `max_new` and `rows`. Each row holds the full
  `tokens` array and positive `pp_ms` and `tg_ms`. Use one warmup and
  three timed repeats of that same request. Use fresh KV state per request,
  no logit dumps, one loaded engine and no parallel background workloads.
  The pytest fixture gives a complete synthetic example.
- Count at least 512 prompt and 32 output tokens. Prompt time includes the
  forward pass producing the first prediction. Decode counts the remaining
  output tokens. Compare medians of per-run tokens/s. Report loading and
  client latency separately. The standard repeated two-ID prompt measures
  just that workload and can favor lookup drafting. Repeat on real prompts
  before generalizing.
- Require identical generated IDs for timing comparisons. The candidate also
  needs exact Dense logits on the short teacher-forced probes and identical
  Dense generations on all four practical tasks. Their four logit rows cover
  first predictions only. Set each review to `pass` after inspecting the
  rendered pelican and pagoda. Structural checks alone leave review pending.
- `absolute` checks 2,000 prefill and 150 decode tokens/s independently.
  Each comparable peer needs at least 2.2× on both. Missing, invalid,
  incompatible and kernel-only results cannot establish a model speedup.
  The [Basalt Muse packs](https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md)
  use NVFP4 or STQ. Keep those measurements separate from Q4_K.
