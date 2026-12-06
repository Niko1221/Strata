/**
 * Shared transport for every host domain module (health, setup, chats,
 * models, guard, chat streaming). The desktop app serves this UI from the
 * host's own origin, so every call is relative; the browser build proxies
 * `/api` to 127.0.0.1:8791 in development. Nothing here invents a second
 * backend: the host owns chats, models, the engine and shared settings.
 */

const CLIENT = 'thestats';

/**
 * The host injects a per-launch secret into the page it serves. A browser
 * request that changes something must carry it; a script or curl does not.
 * Reading it here keeps the native app on the same origin and the same rules
 * as the host's own page, without a second token store.
 */
function launchToken(): string {
  return document.querySelector('meta[name="strata-token"]')?.getAttribute('content') ?? '';
}

export const headers = (json = false): HeadersInit => ({
  'x-strata-client': CLIENT,
  ...(launchToken() ? { 'x-strata-token': launchToken() } : {}),
  ...(json ? { 'content-type': 'application/json' } : {}),
});

export class HostError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = 'HostError';
  }
}

export async function readJson<T>(response: Response): Promise<T> {
  const text = await response.text();
  let body: unknown = undefined;
  try { body = text ? JSON.parse(text) : undefined; } catch { /* not JSON */ }
  if (!response.ok) {
    const message = (body as { error?: string } | undefined)?.error ?? `The host answered ${response.status}.`;
    throw new HostError(message, response.status);
  }
  return body as T;
}

export async function get<T>(path: string, timeout = 6000): Promise<T> {
  const response = await fetch(path, { headers: headers(), signal: AbortSignal.timeout(timeout) });
  return readJson<T>(response);
}

export async function send<T>(method: string, path: string, body?: unknown, timeout = 20_000): Promise<T> {
  const response = await fetch(path, {
    method,
    headers: headers(body !== undefined),
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeout),
  });
  return readJson<T>(response);
}
