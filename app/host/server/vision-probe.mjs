/**
 * Does a model server read pictures? Asked of the server itself, cached for a few minutes:
 *  - its model list (`/models`): `architecture.input_modalities`, `input_modalities`, `modalities`, or a `capabilities` list that names image / vision / multimodal;
 *  - a llama-server's `/props` (`modalities.vision`), which is how `llama-server --mmproj` says it can read pictures (its `/v1/models` does not).
 * What the person ticked wins over it. Nobody knows: yes (readsPicturesByDefault).
 */
const TTL_MS = 5 * 60_000;
/** A question about the window that was not answered (the server is still loading) is asked again after this time. */
const UNANSWERED_MS = 15_000;

/** True / false / null (the row does not say) from one entry of a server's model list. */
export function modelReadsPictures(row) {
  if (!row || typeof row !== 'object') return null;
  const lists = [row.architecture?.input_modalities, row.input_modalities, row.modalities?.input, Array.isArray(row.modalities) ? row.modalities : null];
  for (const list of lists) if (Array.isArray(list)) return list.some(x => /^(image|vision|images)$/i.test(String(x)));
  if (typeof row.capabilities?.image_input?.supported === 'boolean') return row.capabilities.image_input.supported;
  if (row.modalities && typeof row.modalities === 'object' && typeof row.modalities.vision === 'boolean') return row.modalities.vision;
  const caps = row.capabilities ?? row.meta?.capabilities;
  if (Array.isArray(caps)) return caps.some(x => /vision|image|multimodal/i.test(String(x)));
  if (caps && typeof caps === 'object' && typeof caps.vision === 'boolean') return caps.vision;
  return null;
}

const positiveInt = v => typeof v === 'number' && Number.isFinite(v) && v >= 1 ? Math.floor(v) : null;

/**
 * The context window (tokens) one entry of a server's model list states: `context_length` (OpenRouter, others), `max_context_length` (LM Studio),
 * `max_model_len` (vLLM), `context_window`. Null: the row does not say. llama-server's `meta.n_ctx_train` is what the model was trained for, not what
 * the server was started with (`-c`), so it is not used here (#10226).
 */
export function contextOfRow(row) {
  if (!row || typeof row !== 'object') return null;
  for (const v of [row.context_length, row.max_context_length, row.context_window, row.max_model_len, row.max_input_tokens]) { const n = positiveInt(v); if (n) return n; }
  return null;
}

/** The longest reply (tokens) one entry of a server's model list states. `max_tokens` is Anthropic's word; elsewhere it is often the whole window. */
export function outputOfRow(row, protocol) {
  if (!row || typeof row !== 'object') return null;
  for (const v of [row.max_output_tokens, row.max_completion_tokens, row.top_provider?.max_completion_tokens, protocol === 'anthropic' ? row.max_tokens : null]) { const n = positiveInt(v); if (n) return n; }
  return null;
}

/** llama-server's `/props`: `default_generation_settings.n_ctx` is the context one request gets (`-c` divided by `-np`); older builds put `n_ctx` at the top. */
export function contextOfProps(props) {
  return positiveInt(props?.default_generation_settings?.n_ctx) ?? positiveInt(props?.n_ctx);
}

/** The context window to use for a saved model: the number the person set or discovery saved, else what the server stated (asked), else null (unknown). */
export function effectiveContext(model, asked) {
  return positiveInt(model?.contextMax) ?? positiveInt(asked) ?? null;
}

/**
 * Does a model list row say the model can think (reasoning)? OpenRouter lists `supported_parameters` per model: `reasoning` or
 * `include_reasoning` in it means the model takes a reasoning effort. True / false / null (the row does not say).
 */
export function modelSupportsReasoning(row) {
  if (typeof row?.capabilities?.thinking?.types?.adaptive?.supported === 'boolean') return row.capabilities.thinking.types.adaptive.supported || null;
  const list = row?.supported_parameters ?? row?.supportedParameters;
  if (!Array.isArray(list)) return null;
  return list.some(x => /^(include_)?reasoning$/i.test(String(x)));
}

/**
 * Pictures are ON by default (owner rule): a model whose server does not say either way is sent pictures; only an explicit "no" (the person's
 * own switch, or the server's own list or /props) turns them off.
 */
export function readsPicturesByDefault(model, asked) {
  return model?.vision ?? asked ?? true;
}

export function createVisionProbe({ fetcher = fetch, now = Date.now } = {}) {
  const cache = new Map();   // key -> { at, value }
  const asking = new Set();
  const keyOf = (conn, modelId) => `${conn.id}|${modelId}`;
  return {
    /** Last known answer for a model (true / false), or undefined when never asked. */
    known: (conn, modelId) => { const e = cache.get(keyOf(conn, modelId)); return e ? e.value : undefined; },
    /** Whether the model takes a reasoning effort, as its server's list said (true / false), null when it did not say, undefined when never asked. */
    knownThinks: (conn, modelId) => { const e = cache.get(keyOf(conn, modelId)); return e ? e.thinks : undefined; },
    /** The context window (tokens) the server itself stated for a model (its list, or a llama-server's /props), null when it did not say, undefined when never asked. */
    knownContext: (conn, modelId) => { const e = cache.get(keyOf(conn, modelId)); return e ? e.context : undefined; },
    /** The longest reply (tokens) the server stated for a model, null when it did not say, undefined when never asked. */
    knownOutput: (conn, modelId) => { const e = cache.get(keyOf(conn, modelId)); return e ? e.output : undefined; },
    /** Is a question in the background worth it? Never asked, or the last one was not answered and its time is over; one at a time for each model. */
    mayAsk: (conn, modelId) => { const k = keyOf(conn, modelId), e = cache.get(k); return !asking.has(k) && (!e || (!e.answered && now() - e.at >= e.ttl)); },
    /** Ask now (at most once per TTL per model). Answers true / false / null (the server did not say). */
    async check(conn, modelId) {
      const k = keyOf(conn, modelId); const hit = cache.get(k);
      if (hit && now() - hit.at < hit.ttl) return hit.value;
      asking.add(k);
      let value = null, thinks = null, context = null, output = null, answered = true;
      const base = String(conn.baseUrl).replace(/\/+$/, ''), claude = conn.protocol === 'anthropic';
      const headers = claude ? { 'anthropic-version': '2023-06-01', ...(conn.apiKey ? { 'x-api-key': conn.apiKey } : {}) } : conn.apiKey ? { authorization: `Bearer ${conn.apiKey}` } : {};
      // fetch takes only `authorization` away when another host is meant, so x-api-key follows no redirect
      const get = async url => {
        const res = await fetcher(url, { headers, redirect: claude ? 'error' : 'follow', signal: AbortSignal.timeout(4000) });
        if (!res.ok && ![404, 405, 501].includes(res.status)) answered = false;   // "I have no such page" is an answer, "still loading" is not
        return res.ok ? res.json() : null;
      };
      try {
        // Anthropic describes one model under its ID or an alias; its list comes in pages and names no alias.
        const one = claude ? await get(`${base}/models/${encodeURIComponent(modelId)}`) : null;
        const list = one?.id ? [one] : (one ?? await get(`${base}/models${claude ? '?limit=1000' : ''}`))?.data ?? [];
        const row = list.find(m => m?.id === modelId) ?? (list.length === 1 ? list[0] : null);
        value = modelReadsPictures(row);
        thinks = modelSupportsReasoning(row);
        context = contextOfRow(row);
        output = outputOfRow(row, conn.protocol);
        // the list did not say: a llama-server tells in /props (next to /v1, not under it). The context is asked there only of a server the person
        // added themselves (never a provider's cloud API) that serves one model: /props describes the one model a llama-server holds, and a
        // server that lists several (a router) would give another model's window.
        const askContext = context === null && conn.kind === 'custom' && list.length <= 1;
        if (value === null || askContext) {
          try {
            const props = await get(base.replace(/\/v1$/, '') + '/props');
            if (value === null) value = props?.modalities?.vision === true ? true : props?.modalities?.vision === false ? false : null;
            if (askContext) context = contextOfProps(props);
          } catch (e) { answered &&= e instanceof SyntaxError; /* a page instead of JSON: not a llama-server */ }
        }
      } catch (e) { answered = e instanceof SyntaxError; }
      // a look without an answer keeps what the server said before, also what it said to another look meanwhile
      const last = cache.get(k), saved = conn.models?.find(m => m.id === modelId)?.contextMax;
      if (last && !answered) { value ??= last.value; thinks ??= last.thinks; output ??= last.output; }
      context ??= last?.context ?? null;
      cache.set(k, { at: now(), ttl: answered || context !== null || saved ? TTL_MS : UNANSWERED_MS, answered, value, thinks, context, output });
      asking.delete(k);
      return value;
    },
  };
}
