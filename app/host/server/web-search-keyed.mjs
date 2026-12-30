/**
 * Search through a service the person has their own key for: Exa or Perplexity (the Harness ships both as separate packages the app's
 * bundle leaves out, so these are the same two small calls written here; DeepSeek's provider is in the bundle and is used as it is).
 * Shapes follow the Harness's providers (packages/web/web-search-exa and web-search-perplexity at the pinned commit).
 */
import { SearchUnavailable, untilAbort } from './web-search-ddg.mjs';

async function call(service, url, options, signal) {
  const limit = AbortSignal.timeout(30_000), ends = signal ? AbortSignal.any([signal, limit]) : limit;   // the tool may take 60 s: the free search needs the rest
  const failed = (cause, words) => (signal?.aborted ? new SearchUnavailable('The search was cancelled.', 'WEB_ABORTED', { cause })
    : new SearchUnavailable(limit.aborted ? `${service} did not answer within 30 seconds.` : words, 'WEB_PROVIDER_ERROR', { cause }));
  let res;
  try { res = await fetch(url, { ...options, redirect: 'error', signal: ends }); }
  catch (error) { throw failed(error, `The search could not reach ${service}. Check the internet connection and try again.`); }
  if (!res.ok) {
    let detail = '';
    try { const body = await untilAbort(res.json(), ends); detail = typeof body.error === 'string' ? body.error : body.error?.message ?? body.message ?? ''; } catch { /* not JSON */ }
    if (res.status === 401 || res.status === 403) throw new SearchUnavailable(`${service} did not accept the key. Check it in Settings, Tools.`, 'WEB_PROVIDER_ERROR');
    if (res.status === 429) throw new SearchUnavailable(`${service} says there have been too many searches. Try again in a minute.`, 'WEB_RATE_LIMITED');
    throw Object.assign(new SearchUnavailable(`${service} could not search (error ${res.status}).${detail ? ' ' + String(detail).slice(0, 200) : ''}`, 'WEB_PROVIDER_ERROR'), { status: res.status });
  }
  try { return await untilAbort(res.json(), ends); }   // the signal of a fetch does not always end a body that stands still
  catch (error) { throw failed(error, `${service} sent an answer that could not be read.`); }
}

export function createExaSearch({ key }) {
  return {
    id: 'exa',
    available: () => typeof key === 'function' ? !!key() : !!key,
    async search(request, signal) {
      const apiKey = typeof key === 'function' ? key() : key;
      const body = await call('Exa', 'https://api.exa.ai/search', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ query: request.query, type: 'auto', contents: { highlights: { highlightsPerUrl: 1 } }, ...(request.maxResults ? { numResults: request.maxResults } : {}) }),
      }, signal);
      const sources = (body.results ?? []).flatMap(r => {
        const snippet = (r.highlights ?? []).find(h => String(h).trim());
        return !r.url ? [] : [{ url: r.url, ...(r.title ? { title: r.title } : {}), ...(snippet ? { snippet } : {}), ...(r.publishedDate ? { publishedAt: r.publishedDate } : {}) }];
      });
      return { sources, truncated: false };
    },
  };
}

export function createPerplexitySearch({ key }) {
  return {
    id: 'perplexity',
    available: () => typeof key === 'function' ? !!key() : !!key,
    async search(request, signal) {
      const apiKey = typeof key === 'function' ? key() : key;
      const body = await call('Perplexity', 'https://api.perplexity.ai/chat/completions', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ model: 'sonar', max_tokens: 1024, messages: [{ role: 'user', content: request.query }] }),
      }, signal);
      const content = body.choices?.[0]?.message?.content;
      const sources = body.search_results !== undefined
        ? body.search_results.map(r => ({ url: r.url, ...(r.title ? { title: r.title } : {}), ...(r.snippet ? { snippet: r.snippet } : {}), ...(r.date ? { publishedAt: r.date } : {}) }))
        : (body.citations ?? []).map(url => ({ url }));
      return { ...(content ? { content } : {}), sources, truncated: false };
    },
  };
}
