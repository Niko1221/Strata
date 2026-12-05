import { HostError, get, headers, readJson } from './client';

export interface HostChatMeta {
  id: string;
  rev: number;
  title?: string;
  createdAt?: string;
  updatedAt?: string;
  bytes?: number;
}

export interface HostChatFile {
  v: number;
  rev: number;
  savedAt?: string;
  session: unknown;
}

export async function listChats(): Promise<HostChatMeta[]> {
  const value = await get<{ chats?: HostChatMeta[] }>('/api/chats');
  return Array.isArray(value?.chats) ? value.chats : [];
}

export async function readChat(id: string): Promise<HostChatFile | null> {
  try {
    return await get<HostChatFile>(`/api/chats/${encodeURIComponent(id)}`);
  } catch (error) {
    if (error instanceof HostError && error.status === 404) return null;
    throw error;
  }
}

export async function saveChat(id: string, session: unknown, baseRev?: number): Promise<{ rev: number }> {
  const response = await fetch(`/api/chats/${encodeURIComponent(id)}`, {
    method: 'PUT',
    headers: {
      ...headers(true),
      ...(baseRev != null ? { 'x-strata-base-rev': String(baseRev) } : {}),
    },
    body: JSON.stringify(session),
    signal: AbortSignal.timeout(20_000),
  });
  return readJson<{ rev: number }>(response);
}

export async function deleteChat(id: string): Promise<void> {
  const response = await fetch(`/api/chats/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    headers: headers(),
    signal: AbortSignal.timeout(10_000),
  });
  await readJson<unknown>(response);
}
