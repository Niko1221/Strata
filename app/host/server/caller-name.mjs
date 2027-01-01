/**
 * Header-only API client & masked API key label helpers (#10258, #11627, #11634, #7067).
 *
 * Strictly zero OS process inspection (`ps` / `tasklist` / `/proc`) by default: client names come
 * solely from HTTP request headers, and API key labels NEVER expose raw secret key values.
 */

const KNOWN_CLIENTS = [
  [/claude[- ]?code/i, 'Claude Code'],
  [/cursor/i, 'Cursor'],
  [/roo[- ]?code/i, 'Roo Code'],
  [/cline/i, 'Cline'],
  [/continue/i, 'Continue'],
  [/opencode/i, 'OpenCode'],
  [/aider/i, 'Aider'],
  [/codex/i, 'Codex'],
  [/open-?webui/i, 'Open WebUI'],
  [/lm[- ]?studio/i, 'LM Studio'],
  [/anthropic/i, 'Anthropic SDK'],
  [/openai/i, 'OpenAI SDK'],
  [/curl\//i, 'curl'],
  [/python|httpx|aiohttp|urllib/i, 'Python'],
  [/node|undici/i, 'Node.js'],
  [/go-http-client/i, 'Go'],
  [/mozilla\/5\.0/i, 'Browser'],
];

const cleanHeader = (value, max = 64) => String(value ?? '').replace(/[\0\r\n]+/g, ' ').trim().slice(0, max);

/** Classify the calling client cleanly from HTTP headers alone (zero OS process lookup). */
export function classifyClient(headers = {}) {
  const explicit = cleanHeader(headers['x-strata-client'] ?? headers['x-title'] ?? headers['x-client-name'], 64);
  if (explicit) return explicit;
  const ua = cleanHeader(headers['user-agent'], 140);
  if (!ua) return 'API client';
  for (const [pattern, label] of KNOWN_CLIENTS) {
    if (pattern.test(ua)) return label;
  }
  const firstToken = ua.split(/[\s/]+/)[0]?.replace(/[^A-Za-z0-9._-]/g, '').slice(0, 40);
  return firstToken || 'API client';
}

/**
 * Derive a safe, non-secret display label for the API key used on an incoming request (#7067 / V-10).
 * NEVER returns the raw key or more than a masked last-4 suffix (and only if the key is >= 8 chars).
 */
export function maskApiKeyLabel(headers = {}) {
  const auth = typeof headers.authorization === 'string' ? headers.authorization.trim() : '';
  const bearer = /^bearer\s+(.+)$/i.exec(auth)?.[1]?.trim() ?? '';
  const xKey = typeof headers['x-api-key'] === 'string' ? headers['x-api-key'].trim() : '';
  const raw = bearer || xKey;
  if (!raw) return 'No key';
  if (raw.length < 8) return 'API key';
  return `Key …${raw.slice(-4)}`;
}
