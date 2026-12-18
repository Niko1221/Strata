/**
 * The context a model server really serves.
 *
 * The app asks for a context at Load (`--max-context N`), but the engine can start with less: Inkling-2-Mini sizes it down to what the card holds
 * when the K/V may not spill to host RAM ("Auto-sizing max_ctx 131072 -> 256"), and serve then refuses every prompt that does not fit. The server
 * announces the context it serves in `/v1/models` (`context_length`, `max_model_len`, `meta.n_ctx`). The agent's window, the compaction limit and the
 * "does this message fit" check must use that number, not the one that was asked for: with 128K believed and 256 served, the Harness never compacts
 * and every request is a 400 (REL-0224, 5070: 6.5K for SQ-20 and 256 tokens for SQ-10; reproc, 3060, `--kv-offload off`).
 */

/** The context one model row advertises, across the field names servers use (a saved row may carry `contextMax` explicitly), or null when it advertises none. */
export function modelContextMax(model) {
  for (const value of [model?.contextMax, model?.context_length, model?.max_model_len, model?.max_context_length, model?.context_window, model?.meta?.n_ctx, model?.limit?.context]) {
    const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() !== '' ? Number(value) : NaN;
    if (Number.isFinite(n) && n > 0) return Math.floor(n);
  }
  return null;
}

/** The context in a /v1/models answer (the first model's), or 0 when the answer carries none. */
export function announcedContext(body) {
  const model = Array.isArray(body?.data) ? body.data[0] : body;
  return modelContextMax(model) ?? 0;
}

/** The context the app should use: the smaller of what was asked for and what the server announces (never more than asked, never 0). */
export function effectiveContext(asked, announced) {
  const a = Number(asked), s = Number(announced);
  if (!(s > 0)) return a > 0 ? a : 0;
  if (!(a > 0)) return s;
  return Math.min(a, s);
}

/** One plain sentence for the Load result when the server serves less than was asked for, or '' when it serves what was asked. */
export function announcedContextNote(asked, announced) {
  const a = Number(asked), s = Number(announced);
  if (!(a > 0) || !(s > 0) || s >= a) return '';
  const fmt = n => n.toLocaleString('en-US');
  return `This model runs with a context of ${fmt(s)} tokens, not the ${fmt(a)} asked for: the engine sized it to what the graphics card holds. `
    + 'The agent and the chat use the smaller number. A smaller model, a smaller context, or letting the K/V use host RAM (the default) gives more room.';
}
