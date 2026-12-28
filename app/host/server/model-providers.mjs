/** Saved API connections. Secrets never leave the host's private credentials file. */
import { contextOfRow, modelReadsPictures, modelSupportsReasoning, outputOfRow } from './vision-probe.mjs';
import { connectionReasoningEfforts, connectionReasoningFormat, isQwen4ModelId, QWEN4_EFFORT_API_LEVELS, QWEN4_LOCAL_EFFORTS, REASONING_FORMATS } from './agent/profile.mjs';
import { olderHalf, PICTURE_LEFT_OUT, PICTURES_REFUSED, validateChatImages } from './chat-images.mjs';
import { existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { jsonFile } from './atomic-file.mjs';
import { makePrivate } from './private-file.mjs';
import { chatOutput, checkFinish, interrupted, readCompletion } from './completion-stream.mjs';
import { wholeSigns } from './agent/plugins/strata-stream-repair.mjs';

export const PROVIDER_CATALOG = [
  { id: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', protocol: 'openai-responses' },
  { id: 'anthropic', name: 'Anthropic', baseUrl: 'https://api.anthropic.com/v1', protocol: 'anthropic' },
  { id: 'deepseek', name: 'DeepSeek', baseUrl: 'https://api.deepseek.com', protocol: 'openai-chat' },
  { id: 'openrouter', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', protocol: 'openai-chat' },
  { id: 'baseten', name: 'Baseten', baseUrl: 'https://inference.baseten.co/v1', protocol: 'openai-chat' },
  { id: 'cerebras', name: 'Cerebras', baseUrl: 'https://api.cerebras.ai/v1', protocol: 'openai-chat' },
  { id: 'fireworks', name: 'Fireworks', baseUrl: 'https://api.fireworks.ai/inference/v1', protocol: 'openai-chat' },
  { id: 'google', name: 'Google Gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', protocol: 'openai-chat' },
  { id: 'groq', name: 'Groq', baseUrl: 'https://api.groq.com/openai/v1', protocol: 'openai-chat' },
  { id: 'huggingface', name: 'Hugging Face', baseUrl: 'https://router.huggingface.co/v1', protocol: 'openai-chat' },
  { id: 'minimax', name: 'MiniMax', baseUrl: 'https://api.minimax.io/v1', protocol: 'openai-chat' },
  { id: 'mistral', name: 'Mistral', baseUrl: 'https://api.mistral.ai/v1', protocol: 'openai-chat' },
  { id: 'moonshotai', name: 'Moonshot AI · Kimi', baseUrl: 'https://api.moonshot.ai/v1', protocol: 'openai-chat' },
  { id: 'nvidia', name: 'NVIDIA', baseUrl: 'https://integrate.api.nvidia.com/v1', protocol: 'openai-chat' },
  { id: 'qwen', name: 'Qwen · Model Studio', baseUrl: '', protocol: 'openai-chat', baseUrlHint: 'Paste the OpenAI compatible base URL for your workspace and region from Model Studio.' },
  { id: 'qwen-us', name: 'Qwen · US', baseUrl: 'https://dashscope-us.aliyuncs.com/compatible-mode/v1', protocol: 'openai-chat' },
  { id: 'together', name: 'Together AI', baseUrl: 'https://api.together.ai/v1', protocol: 'openai-chat' },
  { id: 'vercel-ai-gateway', name: 'Vercel AI Gateway', baseUrl: 'https://ai-gateway.vercel.sh/v1', protocol: 'openai-chat' },
  { id: 'xai', name: 'xAI', baseUrl: 'https://api.x.ai/v1', protocol: 'openai-responses' },
  { id: 'zai', name: 'Z.AI', baseUrl: 'https://api.z.ai/api/paas/v4', protocol: 'openai-chat' },
];
import { isContextFailure } from './agent/events.mjs';
import { askWithin } from './agent/context-budget.mjs';
const ENDED_EARLY = 'The API connection ended early. Partial output is preserved; try again.';
const PROTOCOLS = ['openai-chat', 'openai-responses', 'anthropic'];
const fail = message => { throw new Error(message); };
const lostStream = cause => Object.assign(new Error(ENDED_EARLY, { cause }), { code: 'remote-unavailable' });
const text = (value, max = 160) => typeof value === 'string' ? value.trim().slice(0, max) : '';
/** The answer speed of a model API's reply: the tokens it reports over the time from its first streamed token to the end, never over the whole
 *  wait (that would put the time to the first token, often seconds of prompt reading, into the speed). null when it reported no tokens;
 *  with no usable first-token time (or under a quarter of a second) the whole time is the best there is. */
export function answerSpeed(tokensOut, durationMs, firstTokenMs) {
  if (!Number.isFinite(tokensOut) || tokensOut <= 0) return null;
  const decodeMs = Number.isFinite(firstTokenMs) ? durationMs - firstTokenMs : NaN;
  const ms = decodeMs >= 250 ? decodeMs : durationMs;
  return Number((tokensOut / Math.max(0.001, ms / 1000)).toFixed(1));
}

export function normalizeBaseUrl(value) {
  let url; try { url = new URL(text(value, 2048)); } catch { fail('Enter a full http:// or https:// API address.'); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) fail('Use an HTTP or HTTPS base URL without credentials, a query, or a fragment.');
  if (/\/(chat\/completions|responses|messages|models)\/?$/.test(url.pathname)) fail('Enter the API base URL, without /chat/completions, /responses, /messages, or /models.');
  return url.href.replace(/\/+$/, '');
}
const publicConnection = ({ apiKey, ...connection }) => ({ ...connection, apiKeySet: !!apiKey });
const numeric = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;

/**
 * The history an API model gets. The UI replays earlier pictures as OpenAI content blocks (#4311): their words always go, and to a model
 * that reads pictures over the OpenAI protocol their pixels go too, so a follow-up question can still be answered after a model change.
 * An earlier picture never stops the chat: one that is not a PNG, JPEG or WebP data URL (a remote or file address is never sent), or is
 * over 6 MB, is left out, and when the earlier pictures and this message's together are more than four, the newest are kept.
 */
export const HISTORY_PICTURES_MAX = 4;
function historyPicture(url) {
  try { return validateChatImages([{ url }])[0].url; } catch { return null; }
}
function providerHistory(history, protocol, vision, currentPictures, refused) {
  const picturesAllowed = protocol === 'openai-chat' && vision !== false;
  const rows = (Array.isArray(history) ? history : []).filter(m => m && ['user', 'assistant'].includes(m.role)).map(m => {
    if (typeof m.content === 'string') return { role: m.role, parts: [{ type: 'text', text: m.content }], plain: true };
    if (!Array.isArray(m.content)) return null;
    const parts = [];
    for (const part of m.content) {
      if (!part || typeof part !== 'object' || Array.isArray(part)) continue;
      if (part.type === 'text' && typeof part.text === 'string') parts.push({ type: 'text', text: part.text });
      else if (part.type === 'image_url' && picturesAllowed && m.role === 'user') {
        const url = historyPicture(part.image_url?.url);
        if (url && !refused(url)) parts.push({ type: 'image_url', image_url: { url } });
      }
    }
    return parts.length ? { role: m.role, parts } : null;
  }).filter(Boolean).slice(-40);
  let room = Math.max(0, HISTORY_PICTURES_MAX - currentPictures);
  for (let r = rows.length - 1; r >= 0; r--) {            // newest first: older pictures give way, their words stay
    const kept = [];
    for (let k = rows[r].parts.length - 1; k >= 0; k--) {
      const part = rows[r].parts[k];
      if (part.type !== 'image_url') kept.unshift(part);
      else if (room > 0) { room--; kept.unshift(part); }
    }
    rows[r].parts = kept;
  }
  return rows.map(({ role, parts, plain }) => {
    if (plain) return { role, content: parts[0].text };
    if (parts.some(p => p.type === 'image_url')) return { role, content: parts };
    const words = parts.map(p => p.text).join('\n');
    return words ? { role, content: words } : null;
  }).filter(Boolean);
}

export function createModelProviders({ directory, changed = () => {}, fetchImpl = fetch, reads = (_connection, model) => model.vision !== false, knownThinks = () => null, knownOutput = () => null, knownContext = () => null }) {
  mkdirSync(directory, { recursive: true });
  const file = join(directory, 'model-providers.json');
  // A file that is damaged is set aside with its keys; one that another program holds is read as soon as it is free. Neither stops the start.
  const saved = jsonFile(file, {
    empty: () => [], onRead: () => changed(list()),
    valid: rows => Array.isArray(rows) && rows.every(c => c?.id && Array.isArray(c.models)),
    held: 'Another program is using the file with your model connections. Wait a moment, then try again.',
    prepare(temp) { try { makePrivate(temp); } catch (e) { throw new Error('Nothing was saved: Windows could not limit the file with your API keys to your account.', { cause: e }); } },
  });
  if (existsSync(file)) try { makePrivate(file); } catch (e) { console.warn(`[strata] ${file} could not be made private: ${e.message}`); }
  function list() { return { catalog: PROVIDER_CATALOG, connections: saved.known().map(publicConnection) }; }
  function persist(next) { saved.set(next); changed(list()); return list(); }
  function draft(body) {
    const connections = saved.get();
    const existing = body.id ? connections.find(c => c.id === body.id) : null;
    if (body.id && !existing) fail('This connection no longer exists. Close the editor and try again.');
    const kind = body.kind === 'custom' ? 'custom' : 'provider';
    const catalog = kind === 'provider' ? PROVIDER_CATALOG.find(p => p.id === body.provider) : null;
    if (kind === 'provider' && !catalog) fail('Choose a model provider.');
    const protocol = body.protocol ?? catalog?.protocol;
    if (!PROTOCOLS.includes(protocol)) fail('Choose a supported API protocol.');
    const reasoningFormat = protocol === 'openai-chat' ? (body.reasoningFormat ?? existing?.reasoningFormat ?? 'auto') : 'auto';
    if (!REASONING_FORMATS.includes(reasoningFormat)) fail('Choose a supported reasoning format.');
    const name = text(body.name) || catalog?.name;
    if (!name) fail('Give this connection a display name.');
    const baseUrl = normalizeBaseUrl(body.baseUrl || catalog?.baseUrl);
    const sameDestination = existing && existing.baseUrl === baseUrl && existing.protocol === protocol;
    // An unchanged blank key means keep it; changing the destination requires a new key.
    const apiKey = body.clearKey ? '' : text(body.apiKey, 4096) || (sameDestination ? existing.apiKey : '') || '';
    if (/[\r\n]/.test(apiKey)) fail('The API key contains an invalid character.');
    if (kind === 'provider' && !apiKey) fail('Enter this provider’s API key.');
    const rows = Array.isArray(body.models) ? body.models : [];
    if (rows.length > 100) fail('Add up to 100 models to one connection.');
    const models = rows.map(row => {
      const id = text(row.id, 256); if (!id || /[\r\n]/.test(id)) fail('Every model needs a model ID.');
      return { id, name: text(row.name) || id, contextMax: numeric(row.contextMax), maxOutput: numeric(row.maxOutput), vision: row.vision === true ? true : row.vision === false ? false : null, reasoning: row.reasoning === true ? true : row.reasoning === false ? false : null };
    });
    if (new Set(models.map(m => m.id)).size !== models.length) fail('Each model ID must be unique within this connection.');
    return { id: existing?.id ?? randomUUID(), kind, provider: catalog?.id ?? null, name, baseUrl, protocol, apiKey, models, ...(reasoningFormat !== 'auto' ? { reasoningFormat } : {}) };
  }
  function save(body) {
    const connection = draft(body), connections = saved.get();
    if (!connection.models.length) fail('Choose at least one model or add its ID.');
    return persist(connections.some(c => c.id === connection.id) ? connections.map(c => c.id === connection.id ? connection : c) : [...connections, connection]);
  }
  function remove(id) { return persist(saved.get().filter(c => c.id !== id)); }
  function resolve(selection) {
    const connection = saved.get().find(c => c.id === selection?.connectionId);
    const model = connection?.models.find(m => m.id === selection?.modelId);
    if (!connection || !model) fail('This API model is no longer available. Choose another model in the chat picker.');
    return { connection, model };
  }
  function headers(connection) {
    return {
      'content-type': 'application/json',
      ...(connection.protocol === 'anthropic' ? { 'anthropic-version': '2023-06-01', ...(connection.apiKey ? { 'x-api-key': connection.apiKey } : {}) } : connection.apiKey ? { authorization: `Bearer ${connection.apiKey}` } : {}),
    };
  }
  async function request(connection, path, { signal, ...options } = {}) {
    let res;
    try {
      res = await fetchImpl(`${connection.baseUrl}/${path}`, { ...options, headers: headers(connection), redirect: 'error', signal });
    } catch (err) {
      if (signal?.aborted) throw signal.reason;
      throw Object.assign(new Error('Could not reach the model API. Check the address and whether the server is running.'), { code: 'remote-unavailable' });
    }
    if (!res.ok) {
      // Provider errors can echo credentials/request bodies. Report the kind of error, not their raw body.
      const words = await res.text().catch(() => '');
      const long = isContextFailure({ message: `${res.status} ${words}` }), full = res.status === 413 || long, said = full ? 'This chat is too long for the model. Start a new chat, or choose a model with a larger window.' : res.status === 401 || res.status === 403 ? 'The model API rejected the credentials. Check the API key.' : res.status === 404 ? 'The model API could not find this endpoint or model. Check the base URL and model ID.' : res.status === 402 || res.status === 429 ? 'The model API is rate limited or out of credit. Try again later.' : `The model API returned HTTP ${res.status}. Check the connection and try again.`;
      throw Object.assign(new Error(said), { full, maybePicture: !long && [400, 404, 413, 415, 422, 500].includes(res.status) });
    }
    return res;
  }
  async function discover(body, signal) {
    const connection = draft(body);
    const timeout = AbortSignal.timeout(20000);
    const requestSignal = signal ? AbortSignal.any([signal, timeout]) : timeout;
    let data, rows = [], after = null;
    // Anthropic paginates /models. Most compatible APIs return the list in one page.
    for (let page = 0; page < 20; page++) {
      const path = connection.protocol === 'anthropic' ? `models?limit=100${after ? `&after_id=${encodeURIComponent(after)}` : ''}` : 'models';
      const res = await request(connection, path, { signal: requestSignal });
      try { data = await res.json(); } catch { fail('The API did not return a model list. You can add a model ID manually.'); }
      if (!Array.isArray(data.data)) fail('The API did not return a model list. You can add a model ID manually.');
      rows.push(...data.data);
      if (connection.protocol !== 'anthropic' || !data.has_more) break;
      after = data.last_id; if (!after) break;
    }
    const models = [...new Map(rows.filter(m => text(m.id, 256)).map(m => [m.id, { id: text(m.id, 256), name: text(m.display_name ?? m.name) || text(m.id, 256), contextMax: contextOfRow(m), maxOutput: outputOfRow(m, connection.protocol), vision: modelReadsPictures(m), reasoning: modelSupportsReasoning(m) }])).values()];
    return { models: models.sort((a, b) => a.name.localeCompare(b.name)) };
  }
  /** The longest reply to ask Anthropic for. It never asks for more than the window has left, which some models refuse: 3 bytes count as a token, which is on the safe side, and 8,192 are always asked for. */
  function longestReply(connection, model, said) {
    const longest = model.maxOutput || knownOutput(connection, model.id) || 8192, window = model.contextMax || knownContext(connection, model.id);
    return window ? Math.min(longest, Math.max(8192, Math.floor(window - Buffer.byteLength(JSON.stringify(said)) / 3) - 4096)) : longest;
  }
  const refusedPictures = new WeakMap();   // connection -> the pictures its server refused; a connection that is saved again begins anew
  async function stream({ selection, message, history = [], systemPrompt = '', images = [], thinking, signal, onFrame }) {
    const { connection, model } = resolve(selection);
    const started = Date.now();
    // Pictures only go to OpenAI-style servers (the one protocol every local server shares); other protocols keep the text.
    const pics = connection.protocol === 'openai-chat' ? images : [], known = refusedPictures.get(connection) ?? new Set(), idOf = url => model.id + createHash('sha256').update(url).digest('hex');
    const messages = providerHistory(history, connection.protocol, reads(connection, model), pics.length, url => known.has(idOf(url)));
    messages.push({ role: 'user', content: pics.length ? [{ type: 'text', text: message }, ...pics.map(i => ({ type: 'image_url', image_url: { url: i.url } }))] : message });
    const protocol = connection.protocol;
    if (protocol === 'openai-chat' && systemPrompt) messages.unshift({ role: 'system', content: systemPrompt });
    const payload = protocol === 'anthropic'
      ? { model: model.id, messages, system: systemPrompt, max_tokens: longestReply(connection, model, [systemPrompt, messages]), stream: true }
      : protocol === 'openai-responses'
        ? { model: model.id, input: messages, instructions: systemPrompt, stream: true, store: false }
        : { model: model.id, messages, stream: true, ...(['openai', 'deepseek', 'openrouter', 'google', 'moonshotai'].includes(connection.provider) ? { stream_options: { include_usage: true } } : {}) };
    // Forward explicit non-Default thinking selections cleanly to every provider protocol while keeping Default untouched.
    const requested = typeof thinking === 'string' ? thinking.trim().toLowerCase() : '';
    const hasExplicitChoice = !!requested && requested !== 'default' && requested !== 'provider default';
    const efforts = connectionReasoningEfforts(connection, {
      id: isQwen4ModelId(model.id) ? model.id : undefined,
      reasoning: model.reasoning ?? knownThinks(connection, model.id),
    }, { explicit: hasExplicitChoice });
    const choice = (efforts === QWEN4_LOCAL_EFFORTS || efforts === QWEN4_EFFORT_API_LEVELS) && /^x-?high$/.test(requested) ? 'max' : requested;
    if (efforts && hasExplicitChoice && Object.hasOwn(efforts, choice)) {
      const effort = efforts[choice];
      switch (connectionReasoningFormat(connection)) {
        case 'strata':
          payload.chat_template_kwargs = { enable_thinking: choice !== 'off', ...(effort ? { reasoning_effort: effort } : {}) };
          break;
        case 'openrouter':
        case 'responses':
          payload.reasoning = { effort };
          break;
        case 'deepseek':
          payload.thinking = { type: choice === 'off' ? 'disabled' : 'enabled' };
          if (choice !== 'off') payload.reasoning_effort = effort;
          break;
        case 'anthropic': {
          if (choice === 'off') {
            payload.thinking = { type: 'disabled' };
          } else {
            const budgets = { low: 2048, medium: 8192, high: 16384, max: 32768 };
            const budgetTokens = budgets[choice] ?? 8192;
            const maxAllowed = model.maxOutput || knownOutput(connection, model.id) || Math.max(payload.max_tokens, budgetTokens + 4096);
            const effectiveBudget = Math.max(1024, Math.min(budgetTokens, maxAllowed - 1024));
            if (payload.max_tokens <= effectiveBudget) payload.max_tokens = Math.min(maxAllowed, effectiveBudget + 4096);
            payload.thinking = { type: 'enabled', budget_tokens: effectiveBudget };
          }
          break;
        }
        case 'google':
        default:
          payload.reasoning_effort = effort;
      }
    }
    const requestSignal = signal ? AbortSignal.any([signal, AbortSignal.timeout(10 * 60 * 1000)]) : AbortSignal.timeout(10 * 60 * 1000);
    const gone = [];
    const res = await askWithin(messages, model.contextMax || knownContext(connection, model.id), async () => { for (;;) try { return await request(connection, protocol === 'anthropic' ? 'messages' : protocol === 'openai-responses' ? 'responses' : 'chat/completions', { method: 'POST', body: wholeSigns(JSON.stringify(payload)), signal: requestSignal }); }
    catch (e) {
      // Perhaps the pictures are what it refuses, also an older one: a request without the older half of them, at last without any.
      const shown = messages.flatMap(m => (Array.isArray(m.content) ? m.content.filter(p => p.type === 'image_url') : []));
      if (!e.maybePicture || !shown.length) throw e;
      for (const part of olderHalf(shown)) { gone.push(idOf(part.image_url.url)); delete part.image_url; Object.assign(part, { type: 'text', text: PICTURE_LEFT_OUT }); }
      for (const m of messages) if (Array.isArray(m.content) && m.content.every(p => p.type === 'text')) m.content = m.content.map(p => p.text).join('\n');
    } }, error => error.full);
    if (!res.body) fail('The model API returned an empty response.');
    onFrame({ type: 'start', model: model.name, contextMax: model.contextMax, demo: false });
    if (gone.length) { refusedPictures.set(connection, new Set([...known, ...gone])); onFrame({ type: 'delta', text: PICTURES_REFUSED + '\n\n', key: PICTURES_REFUSED, values: [], noteReason: 'pictures-refused' }); }
    let tokensIn = null, tokensOut = null, answered = false, firstToken = null, cut = false;
    function emit(type, value) {
      if (value == null || value === '') return;
      if (typeof value !== 'string') throw interrupted();
      if (firstToken === null) firstToken = Date.now() - started;
      if (type === 'delta' && value.trim()) answered = true;
      onFrame({ type, text: value });
    }
    function usage(value) {
      if (!value) return;
      tokensIn = numeric(value.prompt_tokens ?? value.input_tokens) ?? tokensIn;
      tokensOut = numeric(value.completion_tokens ?? value.output_tokens) ?? tokensOut;
    }
    const chat = protocol === 'openai-chat';
    const output = chatOutput(emit, connectionReasoningFormat(connection) === 'strata' || model.reasoning === true || connection.provider === 'minimax');
    function consume(data) {
      if (data.error || data.type === 'error' || data.type === 'response.failed') fail('The model API could not complete this response. Check the provider and try again.');
      if (protocol === 'anthropic') {
        if (data.type === 'message_start') usage(data.message?.usage);
        if (data.type === 'content_block_delta') { emit('delta', data.delta?.text); emit('reasoning', data.delta?.thinking); }
        if (data.type === 'message_delta') {
          usage(data.usage);
          if (data.delta?.stop_reason != null && checkFinish(data.delta.stop_reason) === 'length') cut = true;
        }
        if (data.type === 'message_stop') return 'stop';
      } else if (protocol === 'openai-responses') {
        if (['response.output_text.delta', 'response.refusal.delta'].includes(data.type)) emit('delta', data.delta);
        if (data.type === 'response.reasoning_summary_text.delta') emit('reasoning', data.delta);
        if (data.type === 'response.completed') {
          if (data.response?.status && data.response.status !== 'completed') throw interrupted();
          usage(data.response?.usage);
          return 'stop';
        }
        if (data.type === 'response.incomplete') fail('The API stopped before completing the response. Partial output is preserved.');
      } else {
        usage(data.usage);
        return output.accept(data);
      }
    }
    if (await readCompletion(res.body, requestSignal, consume, { chat, lost: lostStream }) === 'length') cut = true;
    if (chat) output.finish(false, cut);
    requestSignal.throwIfAborted();
    if (!answered && !cut) throw interrupted('The model returned no final answer. Partial output is preserved.');
    if (!tokensOut) tokensOut = null;
    const durationMs = Date.now() - started;
    const result = { finishReason: cut ? 'length' : 'stop', tokensIn, tokensOut, usageSource: tokensIn !== null && tokensOut !== null ? 'reported' : 'unavailable', durationMs, ttftMs: firstToken, tps: answerSpeed(tokensOut, durationMs, firstToken) };
    onFrame({ type: 'done', ...result }); return result;
  }
  /** Connections WITH their keys, for the host's own agent bridge only; never serialised to a client. */
  function withSecrets() { return saved.known().map(c => ({ ...c, models: c.models.map(m => ({ ...m })) })); }
  return { list, save, remove, discover, resolve, stream, withSecrets };
}
