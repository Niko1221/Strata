import { useSyncExternalStore } from 'react';
import { ApiError, api } from './client';

export interface FolderPrompt {
  message: string;
  browse?: () => Promise<string | null>;
  resolve: (path: string | null) => void;
}

let current: FolderPrompt | null = null;
const listeners = new Set<() => void>();
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; };
const emit = () => listeners.forEach(fn => fn());

export function useFolderPrompt() { return useSyncExternalStore(subscribe, () => current, () => null); }

/** Ask for a folder path; resolves with a path, or null when the person cancels. */
export function askForFolderPath(message: string, signal?: AbortSignal, browse?: FolderPrompt['browse']): Promise<string | null> {
  return new Promise(resolve => {
    if (signal?.aborted) return resolve(null);
    current?.resolve(null);
    const cancel = () => prompt.resolve(null);
    const prompt: FolderPrompt = { message, browse, resolve: path => {
      if (current !== prompt) return;
      signal?.removeEventListener('abort', cancel);
      current = null;
      emit();
      resolve(path);
    } };
    current = prompt;
    signal?.addEventListener('abort', cancel, { once: true });
    emit();
  });
}

export const isChooserUnavailable = (e: unknown) => e instanceof ApiError && (e.body as { code?: string } | undefined)?.code === 'folder-chooser-unavailable';

/** Open the system chooser, falling back to path entry, or offer both immediately when browse is supplied. */
export async function postWithFolderFallback<T>(url: string, signal?: AbortSignal, browse?: FolderPrompt['browse']): Promise<T | { cancelled: true }> {
  let message = '';
  if (!browse) {
    try { return await api.post<T>(url, {}, signal); }
    catch (error) {
      if (!isChooserUnavailable(error)) throw error;
      message = (error as ApiError).message;
    }
  }
  for (;;) {
    const path = await askForFolderPath(message, signal, browse);
    if (!path) return { cancelled: true };
    try { return await api.post<T>(url, { path }, signal); }
    catch (error) {
      if (!(error instanceof ApiError) || error.status !== 400) throw error;
      message = error.message;
    }
  }
}

/** Use the same picker when adding a workspace or assigning a folder to a chat. */
export async function pickWorkspaceFolder(): Promise<string | null> {
  const url = '/api/workspaces/pick';
  type PickedFolder = { path?: string; cancelled?: boolean };
  const localWindows = typeof window !== 'undefined' && pageIsOnThisComputer(window.location.hostname)
    && /\bWindows\b/i.test(window.navigator.userAgent);
  const browse = async () => (await api.post<PickedFolder>(url, {})).path ?? null;
  const result = await postWithFolderFallback<PickedFolder>(url, undefined, localWindows ? browse : undefined);
  return 'path' in result ? result.path ?? null : null;
}

/** Is this page open on the computer that runs Strata? A folder window opens on that computer's screen, so a page opened from another one cannot use it. */
export function pageIsOnThisComputer(hostname: string): boolean {
  return /^(localhost|127(\.\d{1,3}){3}|\[?::1\]?)$/i.test(hostname);
}
