# Request priority and pausing (one request at a time)

By default the server runs **one request at a time** (no `"parallel"`). The others wait for their turn, and the turn
goes to whichever waiting request the operating system wakes first. A short chat turn that arrives while a long
background request decodes waits until that request has finished, which can be minutes.

Two settings change this. Both are off by default; with both unset nothing changes.

| Setting | What it does |
|---|---|
| `STRATA_REQUEST_PRIORITY=1` | The turn goes to the waiting request with the highest priority. Requests of the same priority go strictly in the order they arrived. |
| `STRATA_PREEMPT=1` | Needs the one above. A request that is decoding pauses when a request of **higher** priority is waiting. That request runs; then the paused one goes on where it stopped, in the same response. |
| `STRATA_PREEMPT_MAX_PAUSES=N` | How often one request can be paused (default 3, 0 = never). After that it runs to its end, so background work is never starved. |

They are environment variables of the server process, read when it starts. A config file's `"env"` does not set them:
that block only reaches the engine process.

## Giving a request a priority

Send the header `X-Strata-Priority` with an integer. Higher goes first. No header means 0. A value that is not an
integer counts as 0, and values are kept between -1000 and 1000.

```sh
# a chat turn that should not wait behind background work
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -H "X-Strata-Priority: 10" \
  -d '{"messages": [{"role": "user", "content": "hi"}]}'
```

A simple setup: leave background jobs at 0 (no header) and send interactive requests with 10. Every client that can
reach the server can set the header, so only turn this on when you trust the clients (with an API key, for example).

It works on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. An image encode of a request waits in the same line.

## What a pause looks like to the client

- **Streaming:** the stream stays open. While the request is paused it receives the usual keep-alive comment
  (`: keep-alive`) every 10 seconds, then the tokens go on.
- **Not streaming:** the answer is the whole answer, as if there had been no pause.
- `usage.completion_tokens` counts every token of the answer across the pause, and `max_tokens` covers the whole answer: the part after
  the pause gets what is left of it.
- `finish_reason` is the one the end of the answer gives (`stop`, `length`, `tool_calls`).
- Reasoning, tool calls and stop strings are read from one continuous stream of tokens, so a pause in the middle of a
  tool call, of the thinking, or of a stop string changes nothing in what the client gets.
- `response_format` (JSON) answers can be paused too. Strata checks them once the answer is complete, not while the
  model writes, so there is nothing to lose.

## How it works

The server pauses only while the model writes tokens, never while it reads a prompt. At the next token it sends the
engine `STOP`. The engine ends the request at its next decode window; the tokens of that window still reach the client.
The request then gives up its turn and waits at the head of its own priority level, ahead of requests of the same
priority that came in later or were already waiting. When its turn comes back it sends the engine its prompt plus every
token it has written so far, with what is left of `max_tokens`.

The engine keeps the stopped conversation and parks it in its conversation cache when the next request starts, so
the paused request usually continues without reading its prompt again. When the conversation is shorter than
`--conversation-cache-min-tokens`, or parking it would leave too little free RAM, the paused request reads its prompt
again when it continues. That costs time, never tokens.

## Limits

- **One request at a time only.** With `"parallel"` (batch slots) nothing is paused; the priority order there is a separate change.
- **Not paused:** requests with pictures, requests that ask for `logprobs`, and the Hy4-Flash, Inkling and all-cards split
  engines. They still wait in priority order.
- **Sampling.** With temperature above 0 the part after a pause is sampled again from that point, so it is a different
  sample than an answer without a pause would have been (just as two runs differ). When a request sets `seed`, each part after a pause uses the seed
  plus the number of the pause (seed + 1, seed + 2, ...), so the same request paused at the same token gives the
  same answer. It is not the answer the same seed gives without a pause. With temperature 0 the tokens are chosen the same
  way; whether a GPU's numbers after a pause match bit for bit (a prompt read instead of a decode step) is not measured yet.
- **Repetition penalties.** The continued part tells the engine where the answer began (`pen_from`), as a request that moves into a
  batch slot does.
- **MTP drafts.** Drafts are the engine's own business; the drafts counted for a request are the sum over its parts.
- **Thinking budget.** A pause inside the thinking keeps the budget: the part after the pause has what is left of it.
- **Waiting.** A paused request has no queue timeout of its own; it waits for the request that paused it. A client that disconnects while
  its request is paused frees nothing early: the request takes its turn back for a moment, records its figures, and ends.
- **Monitor and log.** While paused, the request counts as queued. The server log says `paused a priority 0 request
  after N tokens ...` and `resuming the paused request ...`.

## Testing

`python -m pytest serve/test_serve_preempt.py` (in `terminal/`) runs without a GPU: priority order, arrival order within
a priority, answers that are identical with and without a pause (content, reasoning, tool calls, stop strings,
`completion_tokens`, `max_tokens`), the stream during a pause, the pause limit, and a client that leaves while paused.
A real engine's STOP timing, parking and resume speed need a GPU run.
