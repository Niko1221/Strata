import { useSyncExternalStore } from 'react';
import { api } from './client';
import type { ModelConnection, RemoteModelSelection } from './types';

type Health = 'available' | 'unavailable' | 'missing' | 'checking';
const statuses = new Map<string, { health: Health; detail?: string }>();
const listeners = new Set<() => void>();
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; };
const key = (selection: RemoteModelSelection) => JSON.stringify([selection.connectionId, selection.modelId]);

/** Invalidate previous checks as well as results that were still in flight. */
export function resetRemoteHealth() {
  if (!statuses.size) return;
  statuses.clear();
  listeners.forEach(fn => fn());
}

/** Register observations for this model only. A configured model is not a connectivity check. */
export function observeRemote(selection: RemoteModelSelection, health: Health, detail?: string) {
  const id = key(selection);
  const next = { health, detail };
  statuses.set(id, next);
  listeners.forEach(fn => fn());
  return next;
}

export function useRemoteHealth(selection: RemoteModelSelection | null) {
  return useSyncExternalStore(subscribe, () => selection ? statuses.get(key(selection)) : undefined);
}

export function sameRemote(a?: RemoteModelSelection | null, b?: RemoteModelSelection | null) {
  return !!a && !!b && a.connectionId === b.connectionId && a.modelId === b.modelId;
}

/** Only list the saved provider's models. Never send a prompt or replay a failed request. */
export async function reconnectRemote(connection: ModelConnection, selection: RemoteModelSelection) {
  const id = key(selection);
  if (connection.id !== selection.connectionId || statuses.get(id)?.health === 'checking') return;
  const checking = observeRemote(selection, 'checking');
  try {
    const { id: connectionId, name, kind, baseUrl, protocol, provider } = connection;
    const result = await api.post<{models: {id:string}[]}>('/api/model-providers/discover',
      { id: connectionId, name, kind, baseUrl, protocol, provider });
    // A newer real turn is stronger evidence than this manual check.
    if (statuses.get(id) !== checking) return;
    if (result.models?.some(m => m.id === selection.modelId)) observeRemote(selection, 'available');
    else observeRemote(selection, 'missing');
  } catch (error) {
    if (statuses.get(id) === checking) observeRemote(selection, 'unavailable',
      error instanceof Error ? error.message : 'Could not check the model server.');
  }
}
