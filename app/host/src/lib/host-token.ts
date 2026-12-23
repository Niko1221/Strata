/**
 * The host puts this launch's secret in the page it serves (<meta name="strata-token">), and refuses any change a browser sends to /api without it
 * (server/request-guard.mjs, #7130). Every request the page makes goes through fetch, so one wrapper adds the header to the page's own /api
 * requests that change something; reads need nothing. A request to any other address never gets the secret.
 */
export const TOKEN_HEADER = 'x-strata-token';

export function hostToken(doc: Pick<Document, 'querySelector'> | undefined = typeof document === 'undefined' ? undefined : document): string {
  return doc?.querySelector('meta[name="strata-token"]')?.getAttribute('content') ?? '';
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

export function withHostToken(input: RequestInfo | URL, init?: RequestInit): RequestInit | undefined {
  if (typeof window === 'undefined') return init;
  const token = hostToken();
  if (!token || !needsToken(input, init, window.location.href)) return init;
  const headers = new Headers(init?.headers ?? (typeof Request !== 'undefined' && input instanceof Request ? input.headers : undefined));
  if (!headers.has(TOKEN_HEADER)) headers.set(TOKEN_HEADER, token);
  return { ...init, headers };
}

export function hostFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  return fetch(input, withHostToken(input, init));
}

export function installHostToken(): void {
  if (typeof window === 'undefined' || (window.fetch as { strataToken?: boolean }).strataToken) return;
  const original = window.fetch.bind(window);
  const wrapped = ((input: RequestInfo | URL, init?: RequestInit) => {
    return original(input, withHostToken(input, init));
  }) as typeof window.fetch & { strataToken?: boolean };
  wrapped.strataToken = true;
  try {
    const desc = Object.getOwnPropertyDescriptor(window, 'fetch');
    if (!desc || (desc.writable && !desc.get)) {
      window.fetch = wrapped;
    } else if (desc.configurable) {
      Object.defineProperty(window, 'fetch', {
        value: wrapped,
        writable: true,
        configurable: true,
        enumerable: desc.enumerable ?? true,
      });
    }
  } catch {
    // Some iframe sandboxes expose a non-configurable getter-only window.fetch;
    // callers using hostFetch still attach the host token directly.
  }
}
