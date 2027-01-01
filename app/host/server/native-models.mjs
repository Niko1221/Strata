/** The native model list for GET /v1/models. meta.n_ctx is the context window in tokens, the key serve/server.py uses; it is left out when unknown, never 0 (#351, #3931).
 * #6180: the rows mirror the rest of the engine's /v1/models shape too — a status object, architecture modalities, and one entry per alias
 * (an alias row repeats its instance's entry with the id swapped and alias_of naming the canonical id), so a client that auto-detects
 * through the app sees the same thing as through the engine's private port. */
const tokens = value => Number.isInteger(value) && value > 0 ? value : undefined;
const strings = value => Array.isArray(value) ? value.filter(v => typeof v === 'string' && v) : [];

/** Reasoning metadata from an engine's /v1/models row, or null when the model does not reason. */
export function reasoningMetadataFromModelList(payload, modelId) {
  const data = Array.isArray(payload?.data) ? payload.data : [];
  const row = data.find(r => r?.id === modelId) ?? (data.length === 1 ? data[0] : null);
  if (!row) return null;
  const reasoning = row.meta?.llamaswap?.reasoning;
  const supported = row.supports_reasoning === true || row.capabilities?.reasoning === true || reasoning?.supported === true;
  if (!supported) return null;
  const efforts = [...new Set(strings(reasoning?.efforts).length ? strings(reasoning.efforts) : strings(row.capabilities?.reasoning_efforts))];
  if (!efforts.length) return null;
  const defaultEffort = typeof reasoning?.default === 'string' && efforts.includes(reasoning.default) ? reasoning.default : undefined;
  const parameters = strings(row.supported_parameters);
  return {
    efforts,
    ...(defaultEffort ? { defaultEffort } : {}),
    ...(parameters.length ? { parameters } : {}),
    llama: { supported: true, efforts, ...(defaultEffort ? { default: defaultEffort } : {}) },
  };
}

export function nativeModelEntries(instances, reasoningByInstance = {}) {
  const rows = [];
  for (const i of instances ?? []) {
    if (i.status !== 'ready') continue;
    const n_ctx = tokens(i.metrics?.engine?.max_context) ?? tokens(i.context);
    const reasoning = reasoningByInstance?.[i.id];
    // #5893: also as context_length, the field OpenAI-style clients read; a client that needs the window then has no reason to use the
    // engine's private port, whose key is new at every load
    const entry = {
      id: i.apiModelId,
      object: 'model',
      owned_by: 'strata',
      status: { value: (i.metrics?.live?.state === 'unloaded' || i.phase === 'unloaded') ? 'unloaded' : 'loaded' },
      architecture: { input_modalities: i.vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
      ...(n_ctx ? { context_length: n_ctx } : {}),
      ...(reasoning ? {
        supports_reasoning: true,
        capabilities: { reasoning: true, reasoning_efforts: reasoning.efforts },
        ...(reasoning.parameters ? { supported_parameters: reasoning.parameters } : {}),
        reasoning: {
          supported_efforts: reasoning.efforts,
          ...(reasoning.defaultEffort ? { default_effort: reasoning.defaultEffort } : {}),
        },
      } : {}),
      meta: {
        instanceId: i.id, gpus: i.gpus, label: i.label, aliases: i.aliases,
        ...(n_ctx ? { n_ctx } : {}),
        ...(reasoning ? { llamaswap: { reasoning: reasoning.llama } } : {}),
      },
    };
    rows.push(entry);
    // Alias rows mirror the engine: full entries that name their canonical id. The app's default alias is often the model tag itself,
    // so an alias equal to the canonical id is skipped rather than duplicating the row.
    for (const alias of i.aliases ?? []) {
      if (typeof alias !== 'string' || !alias || alias === i.apiModelId) continue;
      rows.push({ ...entry, id: alias, alias_of: i.apiModelId });
    }
  }
  return rows;
}

/** #12568: installed models configured with `lazy_load: true` remain discoverable in GET /v1/models while unloaded so external
 * OpenAI-compatible clients can select them and trigger an on-demand load on the first request. */
export function lazyModelEntries(models, existingIds = new Set()) {
  const rows = [];
  for (const m of models ?? []) {
    const id = m?.apiModelId || m?.model;
    if (!id || existingIds.has(id)) continue;
    const n_ctx = tokens(m.context);
    const entry = {
      id,
      object: 'model',
      owned_by: 'strata',
      status: { value: 'unloaded', lazy_load: true },
      architecture: { input_modalities: m.vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
      ...(n_ctx ? { context_length: n_ctx } : {}),
      meta: { label: m.label || id, lazy_load: true, aliases: m.aliases ?? [], ...(n_ctx ? { n_ctx } : {}) },
    };
    rows.push(entry);
    for (const alias of m.aliases ?? []) {
      if (typeof alias !== 'string' || !alias || alias === id || existingIds.has(alias)) continue;
      rows.push({ ...entry, id: alias, alias_of: id });
    }
  }
  return rows;
}

/** G-37 (#6332, #6931, #7078): when opt-in multi-model hot-switch is enabled, list unloaded installed ready models on GET /v1/models. */
export function installedModelEntries(models, existingIds = new Set()) {
  const seen = new Set(existingIds);
  const rows = [];
  for (const m of models ?? []) {
    const id = m?.apiModelId || m?.model;
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const n_ctx = tokens(m.context);
    const entry = {
      id,
      object: 'model',
      owned_by: 'strata',
      status: { value: 'unloaded', on_demand: true },
      architecture: { input_modalities: m.vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
      ...(n_ctx ? { context_length: n_ctx } : {}),
      meta: { label: m.label || id, on_demand: true, aliases: m.aliases ?? [], ...(n_ctx ? { n_ctx } : {}) },
    };
    rows.push(entry);
    for (const alias of m.aliases ?? []) {
      if (typeof alias !== 'string' || !alias || alias === id || seen.has(alias)) continue;
      seen.add(alias);
      rows.push({ ...entry, id: alias, alias_of: id });
    }
  }
  return rows;
}
