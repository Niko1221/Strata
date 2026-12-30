/** The Harness's own fetch drops a request after 300 s without headers or bytes and sends the whole prompt again. The stream's idle limit and the host's watchdog are the real limits. */
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
export const name = 'strata-fetch-limits';
// With a proxy the Harness has its own dispatcher in place: leave it.
if (!process.env.HTTP_PROXY && !process.env.HTTPS_PROXY) {
  const undici = await import(pathToFileURL(createRequire(pathToFileURL(process.argv[1])).resolve('undici')).href);
  undici.setGlobalDispatcher(new undici.Agent({ headersTimeout: 65 * 60_000, bodyTimeout: 65 * 60_000 }));
}
export function apply() {}
