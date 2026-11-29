const PROVIDER_NAME = 'Inkling2 CUDA Engine (local)';
const MAX_CONTEXT = 131072;
export const INKLING_COMPACT_PRESET = 'strata-inkling-compact';
export const INKLING_COMPACT_WINDOW = 8192;

export function isInklingOsConnection(connection) {
  if (connection?.name !== PROVIDER_NAME || connection.protocol !== 'openai-chat') return false;
  try {
    const url = new URL(connection.baseUrl);
    return url.protocol === 'http:' && ['127.0.0.1', '[::1]', 'localhost'].includes(url.hostname)
      && /^\/v1\/?$/.test(url.pathname) && !url.username && !url.password && !url.search && !url.hash;
  } catch {
    return false;
  }
}

function refusal(status, message) {
  return Response.json({ error: { message } }, { status });
}

function textMessage(message) {
  const role = message.role === 'developer' ? 'system' : message.role;
  if (!['system', 'user', 'assistant', 'tool'].includes(role)) return null;
  let content = message.content;
  if (Array.isArray(content)) {
    if (!content.every(part => part?.type === 'text' && typeof part.text === 'string')) return null;
    content = content.map(part => part.text).join('');
  }
  // Inkling2 rejects control characters other than tab and line endings. Keep their meaning
  // as visible escapes, including in tool output and system instructions read from files.
  if (typeof content === 'string') {
    content = content.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/gu,
      char => '\\u' + char.charCodeAt(0).toString(16).padStart(4, '0'));
  }
  return { ...message, role, content };
}

export async function readInklingOsResident(baseUrl, { headers, signal, fetcher = fetch } = {}) {
  const deadline = AbortSignal.timeout(5000);
  const response = await fetcher(baseUrl.replace(/\/+$/, '') + '/engine/status', {
    headers, redirect: 'error', signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
  });
  if (!response.ok) {
    await response.body?.cancel();
    return null;
  }
  return response.json();
}

function validContext(capacity) {
  return Number.isInteger(capacity) && capacity >= 2 && capacity <= MAX_CONTEXT;
}

export function inklingOsContext(status, model) {
  if (status?.state === 'ready' && status.model === model &&
      Number.isInteger(status.pid) && status.pid > 0 && validContext(status.context_length)) {
    return status.context_length;
  }
  if (status?.state === 'idle' && status.allow_idle_load === true && validContext(status.context_preference)) {
    return status.context_preference;
  }
  return null;
}

/** A supported idle bridge can load the first requested model. A live worker may not be replaced. */
export async function inklingOsCompletion(baseUrl, body, { headers, signal, fetcher = fetch } = {}) {
  const messages = Array.isArray(body?.messages) ? body.messages.map(message => message && textMessage(message)) : [];
  if (typeof body?.model !== 'string' || !messages.length || messages.some(message => !message)) {
    return refusal(400, 'Inkling2 CUDA Engine accepts text conversations only.');
  }
  const base = baseUrl.replace(/\/+$/, '');
  const options = { headers, redirect: 'error', signal };
  const resident = await readInklingOsResident(base, { headers, signal, fetcher });
  const context = inklingOsContext(resident, body.model);
  if (context === null) {
    return refusal(409, 'Inkling2 must be idle with on-demand support or have the selected model ready.');
  }
  // Keep most of a small resident window for the prompt. The OS enforces its own model-specific output limit.
  const output = Math.min(1024, Math.max(1, Math.floor(context / 8)));
  const requested = body.max_completion_tokens ?? body.max_tokens;
  const payload = { ...body, messages,
    max_tokens: Number.isInteger(requested) && requested > 0 ? Math.min(requested, output) : output };
  if (resident.state === 'ready') payload.context_length = context;
  else delete payload.context_length;
  if (resident.allow_idle_load === true) payload.preserve_resident = true;
  else delete payload.preserve_resident;
  delete payload.max_completion_tokens;
  delete payload.reasoning_effort;
  return fetcher(base + '/chat/completions', { ...options, method: 'POST', body: JSON.stringify(payload) });
}
