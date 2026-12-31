/**
 * Registers the app's web search with the Harness's web seam (`ctx.web`), in place of the Harness's own backends that all need a service key.
 *
 *   config.provider   'duckduckgo' (default, no key), 'exa' or 'perplexity' (the person's own key, read from the environment variable
 *                     named by config.keyEnv, which the host sets; the key is never in the profile file).
 *
 * The profile pins `web.searchProvider` to the id registered here, so a second usable backend cannot make the choice ambiguous.
 * Plain ESM, loaded by absolute path like strata-gate.mjs; its only imports are the app's own search modules next to the host.
 */
import { createDuckDuckGoSearch, SearchUnavailable } from '../../web-search-ddg.mjs';
import { createExaSearch, createPerplexitySearch } from '../../web-search-keyed.mjs';

export const name = 'strata-web-search';
export const inject = ['web'];

/** The person's own service first; when it cannot serve (no credit, bad key, too many, no connection) this search uses the free one, and the service is skipped for 10 minutes.
 * A question that it does not take (400, 413, 422) says nothing about the next one: that is asked there again. */
function withFreeSearch(service, label) {
  const free = createDuckDuckGoSearch({ tell: `why ${label} could not be used` }); let skipUntil = 0, why = '';
  return { ...service, async search(request, signal) {
    if (Date.now() >= skipUntil) {
      try { return await service.search(request, signal); }
      catch (e) { if (signal?.aborted || e?.code === 'WEB_ABORTED') throw e; why = e.message; if (![400, 413, 422].includes(e.status)) skipUntil = Date.now() + 10 * 60_000; }
    }
    const found = await free.search(request, signal).catch(e => { throw e?.code === 'WEB_ABORTED' ? e : new SearchUnavailable(`${label} could not be used: ${why} The free search did not work either: ${e.message}`, e.code); });
    return { ...found, content: `(${label} could not be used: ${why} These results come from the free search.)` };
  } };
}

export function apply(ctx, config = {}) {
  const keyOf = () => (config.keyEnv ? process.env[config.keyEnv] ?? '' : '');
  // Tests only (the bridge option `searchMock`): the same search code on a pretend web, so nothing leaves the machine.
  const pretend = config.mock === 'offline' ? { fetch: async () => { throw new TypeError('fetch failed'); } } : config.mock === 'limited' ? { sleep: ms => new Promise(r => setTimeout(r, Math.min(ms, 500))), fetch: async url => new Response('<html>please verify you are human: captcha</html>', { status: /duckduckgo/.test(String(url)) ? 202 : 429 }) } : null;
  const keyed = !pretend && ['exa', 'perplexity'].includes(config.provider);
  const provider = pretend ? createDuckDuckGoSearch(pretend)
    : config.provider === 'exa' ? createExaSearch({ key: keyOf })
    : config.provider === 'perplexity' ? createPerplexitySearch({ key: keyOf })
    : createDuckDuckGoSearch();
  ctx.web.registerSearchProvider(keyed ? withFreeSearch(provider, config.provider === 'exa' ? 'Exa' : 'Perplexity') : provider);
}
