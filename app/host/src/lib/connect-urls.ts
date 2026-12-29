/**
 * The address an app is given depends on who builds the final request URL.
 *
 * OpenAI-style clients (Chat Completions, Responses) are given the base that ends in /v1 and add /chat/completions or /responses.
 * Anthropic-style clients (Claude Code, the Anthropic SDKs) add /v1/messages themselves, so they are given the server root. With
 * the /v1 base they post /v1/v1/messages.
 */
import type { NativeState } from './native';
import { instanceReady } from './no-model';
import type { RuntimeModel, RuntimeModels, ServingState } from './types';

export type ConnectProtocol = 'openai' | 'responses' | 'anthropic';

/** The server root: the base address without its trailing /v1. */
export function serverRoot(baseUrl: string): string {
  return String(baseUrl ?? '').trim().replace(/\/+$/, '').replace(/\/v1$/i, '');
}

/** The address to type into an app that speaks this protocol. */
export function appBaseUrl(baseUrl: string, protocol: ConnectProtocol): string {
  return protocol === 'anthropic' ? serverRoot(baseUrl) : String(baseUrl ?? '').trim().replace(/\/+$/, '');
}

/** Sharing changes baseUrl to the LAN port. Keep the host's own port first. */
export function connectionTargets(serving: ServingState, interfaces: { interfaceName: string; url: string }[]) {
  const { localUrl, baseUrl, sharing, tunnel } = serving;
  const targets: { kind: 'local' | 'lan' | 'tunnel'; url: string; name?: string }[] = [];
  const local = localUrl || baseUrl;
  if (local && !(sharing?.active && !localUrl && local === sharing.url)) targets.push({ kind: 'local', url: local });
  if (sharing?.active) {
    for (const { interfaceName, url } of interfaces) {
      if (url && !targets.some(t => t.url === url)) targets.push({ kind: 'lan', url, name: interfaceName });
    }
  }
  if (tunnel?.status === 'connected' && tunnel.url) targets.push({ kind: 'tunnel', url: tunnel.url });
  return targets;
}

/** A guide selection is local to the guide. Never change which model the host reports as its default. */
export function servingModels(runtime: RuntimeModels | null) {
  const available = runtime?.instances.filter(instanceReady) ?? [];
  return { available, loaded: available.find(i => i.id === runtime?.defaultId) ?? available[0] };
}

export function supportsResponses(native: NativeState | null, model: RuntimeModel) {
  return native?.capabilities?.responses === true && native.instances.some(i =>
    instanceReady(i) && i.id === model.id && i.apiModelId === model.apiModelId);
}

// Quote both arguments for a POSIX shell, including apostrophes in user-defined model IDs.
const quote = (arg: string) => "'" + arg.replaceAll("'", "'\\''") + "'";

/** The app field may omit /v1. The HTTP example always needs it, exactly once. */
export function requestTemplate(baseUrl: string, protocol: ConnectProtocol, model: string,
    endpoints: ServingState['endpoints'], apiKeySet: boolean) {
  const path = protocol === 'responses' ? '/responses' : endpoints[protocol];
  const body = protocol === 'responses'
    ? { model, input: 'Hello', store: false }
    : { model, ...(protocol === 'anthropic' ? { max_tokens: 256 } : {}), messages: [{ role: 'user', content: 'Hello' }] };
  return [
    'curl ' + quote(serverRoot(baseUrl) + '/v1' + path),
    "-H 'Content-Type: application/json'",
    ...(apiKeySet ? ["-H 'Authorization: Bearer YOUR_API_KEY'"] : []),
    '-d ' + quote(JSON.stringify(body, null, 2)),
  ].join(' \\\n  ');
}
