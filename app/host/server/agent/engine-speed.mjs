/**
 * The engine's own answer speed for one assistant turn: every token its requests produced (thinking, answer and tool calls; with
 * MTP drafting only the tokens it kept) over the time they spent decoding. These are the numbers the Monitor and `/metrics` show,
 * so the chat footer reads the same. Nothing here is a guess from the stream: it returns null when the engine does not say.
 */

/** The shared engine log has no chat IDs. Reject ambiguous windows and missing
 * attempts instead of guessing that the newest requests belong to this turn. */
export function sumEngineRequests(requests, { since, attempts, expectedTokens } = {}) {
  if (!Array.isArray(requests) || !Number.isFinite(since)) return null;
  const mine = requests.filter(r => Number.isFinite(r?.time) && r.time >= Math.floor(since / 1000));
  if (attempts != null && (!attempts || mine.length !== attempts)) return null;
  if (expectedTokens != null && mine.reduce((n, r) => n + (r.output_tokens ?? r.engine_generated), 0) !== expectedTokens) return null;
  let tokens = 0, decodeMs = 0, promptRead = 0, promptMs = 0;
  for (const r of mine) {
    const made = Number.isFinite(r.engine_generated) ? r.engine_generated : r.output_tokens;
    if (!Number.isFinite(made) || made <= 0 || !Number.isFinite(r.decode_ms) || r.decode_ms <= 0) return null;
    tokens += made; decodeMs += r.decode_ms;
    const read = Number.isFinite(r.prompt_read) ? r.prompt_read : (r.prompt_tokens ?? 0) - (r.reused ?? 0);
    if (read > 0 && r.prompt_ms > 0) { promptRead += read; promptMs += r.prompt_ms; }
  }
  if (!(tokens > 0 && decodeMs > 0)) return null;
  return {
    tokens, decodeMs, tps: Number((tokens / (decodeMs / 1000)).toFixed(1)),
    promptTps: promptRead > 0 && promptMs > 0 ? Number((promptRead / (promptMs / 1000)).toFixed(1)) : null,
  };
}

/** Ask a local engine for its request history. Any failure is null: the caller keeps the stream's own estimate. */
export async function turnEngineSpeed({ baseUrl, key, since, attempts, expectedTokens, fetcher = fetch, timeoutMs = 1500 }) {
  try {
    const origin = new URL(baseUrl).origin;
    const res = await fetcher(`${origin}/metrics?requests=all`, {
      signal: AbortSignal.timeout(timeoutMs),
      headers: key ? { authorization: `Bearer ${key}` } : undefined,
    });
    if (!res.ok) return null;
    return sumEngineRequests((await res.json())?.requests, { since, attempts, expectedTokens });
  } catch { return null; }
}
