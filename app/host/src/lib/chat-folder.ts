import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';
import { postWithFolderFallback } from './folder-pick';

/** A chat's project folder (notes-split-agent8.md, item 4): the assistant works inside it and can only touch files in it. */
export interface ChatFolder { path: string; name: string; exists: boolean }
const defaults = new Map<string, string>();
const reads = new Map<string, symbol>();
const folders = new Map<string, ChatFolder | null>();
const listeners = new Set<() => void>();
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; };
const emit = () => listeners.forEach(fn => fn());
const INITIAL_FOLDER_KEY = 'strata.folder.initially-chosen';

export function hasInitiallyChosenFolder(): boolean {
  try { return typeof localStorage !== 'undefined' && localStorage.getItem(INITIAL_FOLDER_KEY) === '1'; }
  catch { return false; }
}

function markFolderInitiallyChosen() {
  try {
    if (typeof localStorage !== 'undefined' && localStorage.getItem(INITIAL_FOLDER_KEY) !== '1') {
      localStorage.setItem(INITIAL_FOLDER_KEY, '1');
      emit();
    }
  } catch { /* ignore storage quota/privacy errors */ }
}

export function useFolderInitiallyChosen(): boolean {
  return useSyncExternalStore(subscribe, hasInitiallyChosenFolder, () => false);
}

export function readFolder(raw: unknown): ChatFolder | null {
  if (!raw || typeof raw !== 'object') return null;
  const f = raw as Record<string, unknown>;
  if (typeof f.path !== 'string' || !f.path) return null;
  return { path: f.path, name: typeof f.name === 'string' && f.name ? f.name : f.path.split(/[\/]/).filter(Boolean).at(-1) ?? f.path, exists: f.exists !== false };
}

function put(chatId: string, folder: ChatFolder | null) {
  if (folder) markFolderInitiallyChosen();
  if (JSON.stringify(folders.get(chatId) ?? null) === JSON.stringify(folder) && folders.has(chatId)) return;
  folders.set(chatId, folder); emit();
}

export const folderOf = (chatId: string | null | undefined) => (chatId ? folders.get(chatId) ?? null : null);

export function effectiveFolder(chatId?: string | null): string | undefined {
  if (!chatId) return undefined;
  const override = folderOf(chatId);
  return override ? override.exists ? override.path : undefined : defaults.get(chatId);
}

export function useEffectiveFolder(chatId?: string) {
  return useSyncExternalStore(subscribe, () => effectiveFolder(chatId), () => undefined);
}

/** Show only as much of the parent path as is needed to tell projects apart. */
export function folderLabel(path: string, workspaces: readonly { path: string }[]) {
  const parts = (value: string) => value.split(/[\\/]+/).filter(Boolean);
  const own = parts(path), others = workspaces.filter(w => w.path !== path).map(w => parts(w.path));
  let n = 1;
  while (n < own.length && others.some(other => other.slice(-n).join('/') === own.slice(-n).join('/'))) n++;
  return own.slice(-n).join('/') || path;
}

export function useChatFolder(chatId: string | null | undefined, read = true): ChatFolder | null {
  const value = useSyncExternalStore(subscribe, () => folderOf(chatId), () => null);
  useEffect(() => { if (chatId && read) void loadFolder(chatId); }, [chatId, read]);
  return value;
}

export async function loadFolder(chatId: string) {
  const read = Symbol();
  reads.set(chatId, read);
  try {
    const result = await api.get<{ folder: unknown; default?: string | null; error?: string }>(`/api/chat/folder?sessionId=${encodeURIComponent(chatId)}`);
    // An in-flight query must not replace a freshly chosen or copied folder.
    if (reads.get(chatId) !== read) return false;
    const prior = defaults.get(chatId);
    if (result.default && !result.error) defaults.set(chatId, result.default);
    else defaults.delete(chatId);
    put(chatId, readFolder(result.folder));
    if (prior !== defaults.get(chatId)) emit();
    return !result.error;
  } catch { return false; }
  finally { if (reads.get(chatId) === read) reads.delete(chatId); }
}

/** Ask the system for a folder (null when the person closes the dialog), then make it this chat's. */
export async function chooseChatFolder(chatId: string | (() => string)): Promise<'chosen' | 'cancelled'> {
  const picked = await postWithFolderFallback<{ path?: string; cancelled?: boolean }>('/api/workspaces/pick') as { path?: string };
  if (!picked.path) return 'cancelled';
  const id = typeof chatId === 'function' ? chatId() : chatId;
  await setChatFolder(id, picked.path);
  return 'chosen';
}

/** `null` goes back to the default workspace. The host answers a plain sentence when the folder is not allowed (409 while the chat runs). */
export async function setChatFolder(chatId: string, path: string | null) {
  const result = await api.post<{ folder: unknown }>('/api/chat/folder', { sessionId: chatId, path });
  reads.delete(chatId);
  put(chatId, readFolder(result.folder));
  if (!path) void loadFolder(chatId);
}

const copies = new Map<string, Promise<boolean>>();
/**
 * A copy of a chat (Branch from here, Edit, Ask again: the host keeps the folder by chat id, and the copy has a new id) starts in the folder of the chat it came from (#7101).
 * Never throws: when the folder cannot be set the copy keeps the default folder, which its folder chip shows.
 */
export function copyChatFolder(fromId: string, toId: string): Promise<boolean> {
  const done = (async () => {
    if (!folderOf(fromId) && !await loadFolder(fromId)) return false;
    const folder = folderOf(fromId);
    if (folder) {
      try { await setChatFolder(toId, folder.path); }
      catch { return false; }
    }
    return true;
  })().finally(() => { if (copies.get(toId) === done) copies.delete(toId); });
  copies.set(toId, done);
  return done;
}
/** Resolves when the folder of a copy is set (at once when none is being copied): "Ask again" sends the question right after the copy is made. */
export const folderCopied = (chatId: string | null | undefined): Promise<boolean> => (chatId && copies.get(chatId)) || Promise.resolve(true);
