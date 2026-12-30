import type { ApiModel, ModelConnection, ModelProviders, RemoteModelSelection } from './types';

/**
 * The model of an API connection the person picked in the chat's header (a custom model API, or a provider), with the connection it belongs to; null when none is
 * picked or the pick is gone (its connection or model was removed). The picked remote model is a model to chat with the same as a local one: the sidebar chip,
 * the composer's placeholder and the "No model is loaded" line all ask this before they say there is none.
 */
export function chosenRemote(providers: ModelProviders | null | undefined, remote: RemoteModelSelection | null | undefined): { model: ApiModel; connection: ModelConnection } | null {
  if (!remote) return null;
  const connection = providers?.connections.find(c => c.id === remote.connectionId);
  const model = connection?.models.find(m => m.id === remote.modelId);
  return connection && model ? { model, connection } : null;
}

export type RemoteReadiness = boolean | 'checking' | 'unknown' | 'missing';
/** A removed connection still belongs to this chat until the person explicitly changes models. */
export function remoteReadiness(providers: ModelProviders | null, remote: RemoteModelSelection | null | undefined, loading: boolean): RemoteReadiness {
  if (!remote) return false;
  if (chosenRemote(providers, remote)) return true;
  return loading ? 'checking' : providers ? 'missing' : 'unknown';
}

/** A model to chat with: a picked API model, the older runtime's loaded model, or a ready instance of the native engine. */
export function hasModelToChat(input: { remote: unknown; remoteSelected?: boolean; localLoaded: unknown; nativeReady: boolean }): boolean {
  if (input.remoteSelected) return !!input.remote;
  return !!input.remote || !!input.localLoaded || input.nativeReady;
}

type SendAvailability = { canChat: boolean; remoteSelected?: boolean; isTimeSkip: boolean };
export function modelBlocksSend({ canChat, remoteSelected, isTimeSkip }: SendAvailability) {
  return !canChat && (!!remoteSelected || !isTimeSkip);
}

/** Unavailable API choices need attention even before typing. Local hints wait for a draft. */
export function showNoModelHint(input: SendAvailability & { streaming: boolean; hasText: boolean; hasPhotos: boolean; bareSlash: boolean }): boolean {
  return !input.streaming && !input.bareSlash && (!!input.remoteSelected || input.hasText || input.hasPhotos) && modelBlocksSend(input);
}
