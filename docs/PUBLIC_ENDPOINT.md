# Hosting Qwen4-35B-A3B as a free public endpoint

A 24-hour recipe for the 2M-token, 8-slot config on 3x V100, with per-IP and global requests-per-minute limits,
a max answer size, and token accounting that never stores prompts.

## Config

`strata-qwen4-35b-a3b-public.json`: 8 slots x 256K (2,097,152 KV cells), `--kv int8 --kv-resident 65536`,
`--prefill 2048 --no-prefill-borrow`, MTP drafter, `STRATA_PIPED_CONCURRENT=1`, vision **off**, and:

```json
"max_queue": 16,
"queue_timeout": 120,
"rate_limit_rpm": 30,
"rate_limit_global_rpm": 120,
"max_output_tokens": 32768
```

- `rate_limit_rpm`: requests one client IP may make in a rolling minute (0 = off).
- `rate_limit_global_rpm`: the whole server's rolling-minute cap (0 = off).
- `max_output_tokens`: one answer's cap, also for requests that name none (0 = off).
- The per-IP key is `X-Forwarded-For`'s first entry when the caller is loopback (a Funnel/reverse proxy on this
  machine), else the peer address, so a direct caller cannot spoof it.

An over-limit request gets the server's usual `429` (`rate_limit_error`) with `Retry-After`.

## Monitoring tokens, not prompts

`GET /metrics` returns a `totals` block (`requests`, `prompt_tokens`, `reused`, `output_tokens`, `prompt_ms`,
`decode_ms`, `drafts_offered`, `drafts_accepted`) since the server started.  The per-request `requests` list has
ids, token counts and timings - **no prompt or answer text**; keep `"api_monitor"` off (its default) and nothing
content-bearing is kept.

```sh
curl -s localhost:8080/metrics | jq '.totals'
```

## Run it under systemd

```ini
# ~/.config/systemd/user/strata-public.service
[Unit]
Description=Qwen4-35B-A3B public API
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/strata-work/Strata-qwen4
ExecStart=%h/strata-work/Strata/.venv/bin/python terminal/serve/server.py \
  --engine strata --config %h/models/Qwen4-35B-A3B-GGUF/strata-qwen4-35b-a3b-public.json --port 8080
Restart=always
RestartSec=10
MemoryMax=80G

[Install]
WantedBy=default.target
```

`systemctl --user enable --now strata-public` and `loginctl enable-linger $USER`.

## Expose it

Tailscale Funnel on this node (443 is free; 8443/10000 are already used):

```sh
tailscale funnel --bg --https=443 http://127.0.0.1:8080
# https://<node>.<tailnet>.ts.net/v1
```

Stop after 24 hours:

```sh
systemd-run --user --on-active=24h --unit=strata-public-stop systemctl --user stop strata-public
tailscale funnel --https=443 off
```

## Measured on 3x V100-PCIE-16GB

- 8 streams, forced 600-token decodes: **51.7-54.1 tok/s each, 407-412 tok/s aggregate** (warm).
- Random mixed load (55% decode / 45% 8K-24K prefill, 8 concurrent, 2048-token answer cap): 32 requests,
  119,517 prompt tokens at **2,084 tok/s**, 3,696 output tokens at **64.4 tok/s**, p50 10.2 s, p95 30.5 s.
- 30 req/min per IP and 120 global measured: 36 rapid requests -> 30 x 200, 6 x 429.
- A request asking `max_tokens: 5000` with the cap at 2048 returns exactly 2048 (`finish_reason: length`).

## Open source

- Model: Qwen4-35B-A3B, Apache-2.0 (Unsloth GGUF).  Engine: Strata, MIT.
- Publish the run configs with absolute paths replaced by placeholders, never an API key or the Tailscale node name.
- Vision is off in this profile: the image encoder is the most abusable path and shares a card with the drafter.
