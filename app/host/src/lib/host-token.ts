/**
 * The host puts this launch's secret in the page it serves (<meta name="strata-token">), and refuses any change a browser sends to /api without it
 * (server/request-guard.mjs, #7130). Every request the page makes goes through fetch, so one wrapper adds the header to the page's own /api
 * requests that change something; reads need nothing. A request to any other address never gets the secret.
 */
export const TOKEN_HEADER = 'x-strata-token';
/** In the app's own window the shell hands the secret over itself (desktop main.rs, window_token_script), and the page of the host carries none. */
const windowToken = () => (globalThis as { __STRATA_WINDOW_TOKEN__?: string }).__STRATA_WINDOW_TOKEN__ ?? '';

export function hostToken(doc: Pick<Document, 'querySelector'> | undefined = typeof document === 'undefined' ? undefined : document): string {
  return doc?.querySelector('meta[name="strata-token"]')?.getAttribute('content') || windowToken();
}

/** True for a request this page sends to its own host's /api that is not a read. */
export function needsToken(input: RequestInfo | URL, init: RequestInit | undefined, base: string): boolean {
  const request = typeof Request !== 'undefined' && input instanceof Request ? input : null;
  const method = String(init?.method ?? request?.method ?? 'GET').toUpperCase();
  if (['GET', 'HEAD', 'OPTIONS'].includes(method)) return false;
  try {
    const url = new URL(request ? request.url : String(input instanceof URL ? input.href : input), base);
    return url.origin === new URL(base).origin && url.pathname.startsWith('/api/');
  } catch { return false; }
}

export function installHostToken(): void {
  if (typeof window === 'undefined' || (window.fetch as { strataToken?: boolean }).strataToken) return;
  const original = window.fetch.bind(window);
  // The host can restart independently of the WebView. Renew through its
  // existing same-origin page handshake, once for all outstanding requests.
  let refreshing: Promise<string> | undefined;
  async function renew() {
    try {
      const page = await original('/', { cache: 'no-store', mode: 'same-origin', redirect: 'error', signal: AbortSignal.timeout(3000) });
      if (!page.ok || !page.headers.get('content-type')?.startsWith('text/html')) return '';
      const next = /<meta name="strata-token" content="([a-f0-9]{64})">/.exec(await page.text())?.[1] ?? '';
      if (next) document.querySelector('meta[name="strata-token"]')?.setAttribute('content', next);
      return next;
    } catch { return ''; }
  }
  const wrapped = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const token = hostToken();
    if (!token || !needsToken(input, init, window.location.href)) return original(input, init);
    const headers = new Headers(init?.headers ?? (typeof Request !== 'undefined' && input instanceof Request ? input.headers : undefined));
    headers.set(TOKEN_HEADER, token);
    const res = await original(input, { ...init, headers });
    if (res.status !== 403 || res.redirected || !res.headers.get('content-type')?.includes('application/json')) return res;
    const refusal = await res.clone().json().catch(() => null);
    if (refusal?.code !== 'bad-token') return res;
    const fresh = hostToken() !== token ? hostToken() : await (refreshing ??= renew().finally(() => { refreshing = undefined; }));
    // A bad-token refusal happened before dispatch. Retry only revision-checked
    // storage writes with a reusable body, never model, file or tool actions.
    if (!fresh || fresh === token || init?.method !== 'PUT' || typeof init.body !== 'string' || input instanceof Request) return res;
    const path = new URL(input, window.location.href).pathname;
    if (path !== '/api/ui-resume' && !(/^\/api\/chats\/[\w.-]+$/.test(path) && headers.has('x-strata-base-rev'))) return res;
    headers.set(TOKEN_HEADER, fresh);
    return original(input, { ...init, headers, redirect: 'error' });
  }) as typeof window.fetch & { strataToken?: boolean };
  wrapped.strataToken = true;
  window.fetch = wrapped;
}
