/**
 * "Use model files I have" and the Downloads panel: what Control's `strata scan` and `strata downloads` answer (the host passes them through), and the
 * small helpers the two screens share.
 */
import { useSyncExternalStore } from 'react';
import { api } from './client';

export type Verified = 'yes' | 'size' | 'not_pinned' | 'mismatch';
export interface ScanFile { name: string; path: string; bytes: number; role: string; verified: Verified; note?: string; pinned_name?: string | null }
export interface ScanMissing { name: string; bytes: number | null; role: string; optional?: boolean; source?: string; to: string }
export interface ScanPrepared { what: string; name: string; bytes: number; to: string }
export interface ScanBuild {
  family: string; model: string; title: string; custom?: boolean; state: 'complete' | 'partial'; can_start: boolean;
  files: { role: string; name: string; path: string; bytes: number; verified: Verified }[];
  missing: ScanMissing[]; optional_missing: ScanMissing[]; download_gb: number; prepared: ScanPrepared[];
}
export interface ScanResult {
  ok: boolean; path: string; kind: 'file' | 'folder'; folder?: string; write_to: string | null; writes_nothing: boolean;
  files: ScanFile[]; builds: ScanBuild[]; problems: string[]; choices: string[];
  use?: { family: string; model: string; gguf_dir: string; files: Record<string, string> } | null;
}
export const SOURCE_NAMES = {auto:'Automatic', huggingface:'Hugging Face', modelscope:'ModelScope'};
export function downloadSource(value?: string) {
  return value && Object.hasOwn(SOURCE_NAMES, value) ? SOURCE_NAMES[value as keyof typeof SOURCE_NAMES] : '';
}
export interface DownloadFile { locate_key?: string; source?: string; speed_bps?: number; name: string; to: string; state: string; done_bytes: number; total_bytes: number; verify_done?: number }
export interface DownloadItem {
  locating?: boolean;
  source?: string; sources?: string[];
  catalogId?: string | null;
  folder?: string | null;
  backgroundCatalog?: boolean;
  id: string; title: string; state: 'queued' | 'running' | 'verifying' | 'paused' | 'done' | 'failed' | 'cancelled';
  percent: number | null; done_bytes: number; total_bytes: number; speed_bps: number; eta_s: number | null; phase: string | null;
  current: string | null; verify_percent?: number; error: string | null; files: DownloadFile[];
}
export interface DownloadList { items: DownloadItem[]; active: number; worker: boolean }

export const GB = 1e9;
/** "24.7 GB", "900 MB": the size of a file in the words the Models page uses. */
export const bytesLabel = (n: number | null | undefined): string => !n ? '' : n >= 1e8 ? `${n / GB < 10 ? (n / GB).toFixed(1) : Math.round(n / GB)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`;
export const speedLabel = (bps: number): string => bps >= 1e6 ? `${(bps / 1e6).toFixed(bps >= 1e8 ? 0 : 1)} MB/s` : bps >= 1e3 ? `${Math.round(bps / 1e3)} KB/s` : '';
/** Minutes left as a number for the existing "About {0} min left" words (null when it cannot be said). */
export const etaMinutes = (seconds: number | null | undefined): number | null => seconds && seconds > 0 ? Math.max(1, Math.round(seconds / 60)) : null;
export const isActive = (i: DownloadItem) => i.state === 'running' || i.state === 'verifying' || i.state === 'queued';

/** The role of a file in the words of the screen (the key is Control's role word). */
export const ROLE_LABEL: Record<string, string> = {
  model: 'Model', shard1: 'Model, part 1', shard2: 'Per-layer embeddings (PLE), part 2', ple: 'Per-layer embeddings (PLE)', mtp: 'Draft layer', mmproj: 'Picture reader', vision: 'Picture reader', loop: 'Loop', other: 'Other file',
};
export const VERIFIED_LABEL: Record<Verified, string> = { yes: 'Verified', size: 'Size matches', not_pinned: 'Not checked', mismatch: 'Differs from the published file' };

/** A check can arrive as either a top-level state or a phase of a running job.
 * A retained phase on a stopped job must never replace its actual state. */
export function downloadProgress(item: DownloadItem) {
  const phase = item.state === 'running' && item.phase === 'verifying' ? 'verifying' : item.state;
  const raw = phase === 'verifying' ? item.verify_percent
    : phase === 'queued' || phase === 'done' || item.phase === 'verifying' ? null : item.percent;
  const incomplete = phase === 'running' && item.total_bytes > item.done_bytes;
  const percent = raw != null && Number.isFinite(raw) && raw >= 0
    ? Math.min(incomplete ? 99 : 100, Math.floor(raw)) : null;
  return { phase, percent };
}

export function downloadIssue(error: string | null) {
  if (!error) return '';
  if (/\b(401|403)\b/.test(error)) return 'Check access to this file with the provider before resuming.';
  if (/\b404\b/.test(error)) return 'Check your proxy or try another available source. You can also locate the file on this computer.';
  if (/\b429\b/.test(error)) return 'The provider is limiting requests. Wait before resuming.';
  if (/checksum|digest|corrupt|mismatch/i.test(error)) return 'The file failed verification. Resume to retry the affected file.';
  if (/timeout|timed out|connection|dns/i.test(error)) return 'Check your network and proxy settings, then resume.';
  return '';
}

// Share only counters and known provider/status values. Titles, filenames,
// raw provider errors and URLs can all contain personal data or credentials.
export function downloadDiagnostics(item: DownloadItem) {
  return JSON.stringify({
    state: item.state, source: downloadSource(item.source) || undefined,
    http: item.error?.match(/\b(?:401|403|404|416|429|5\d\d)\b/)?.[0],
    received: item.done_bytes, total: item.total_bytes,
    files: item.files.map(f => ({received:f.done_bytes, total:f.total_bytes, source:downloadSource(f.source) || undefined})),
  }, null, 2);
}

export type DownloadAction = 'pause' | 'resume' | 'cancel' | 'source';
export interface DownloadCommand { action: DownloadAction; source?: string; error?: string }
export interface DownloadSnapshot extends DownloadList {
  status: 'loading' | 'ready' | 'error';
  commands: ReadonlyMap<string, DownloadCommand>;
}

let value: DownloadSnapshot = { items: [], active: 0, worker: false, status: 'loading', commands: new Map() };
const listeners = new Set<() => void>();
let timer: ReturnType<typeof setTimeout> | null = null;
let pending: Promise<DownloadSnapshot> | null = null;
/** Read often only while a download works (running, verifying or queued; a paused one does not count), and not at all while the window is hidden (#9464, #6928). */
export const downloadPollDelay = (list: Pick<DownloadList, 'items'>, isHidden = false): number | null => isHidden ? null : list.items.some(isActive) ? 1500 : 8000;
const hidden = () => typeof document !== 'undefined' && document.visibilityState === 'hidden';

function publish(next: DownloadSnapshot) {
  value = next;
  for (const listener of listeners) listener();
}

// Reuse the rows that did not change. File records are plain scalars and can be
// numerous, so avoid serializing the entire history on each progress update.
function unchanged(a: DownloadItem, b?: DownloadItem) {
  if (!b || a.id !== b.id || a.title !== b.title || a.state !== b.state || a.phase !== b.phase ||
      a.percent !== b.percent || a.verify_percent !== b.verify_percent || a.error !== b.error ||
      a.total_bytes !== b.total_bytes || a.done_bytes !== b.done_bytes || a.eta_s !== b.eta_s ||
      a.source !== b.source || a.sources?.join() !== b.sources?.join() || a.locating !== b.locating ||
      a.speed_bps !== b.speed_bps || a.current !== b.current || a.files.length !== b.files.length) return false;
  return a.files.every((file, i) => {
    const prev = b.files[i];
    return file.locate_key === prev.locate_key && file.source === prev.source && file.speed_bps === prev.speed_bps && file.name === prev.name && file.to === prev.to && file.state === prev.state &&
      file.done_bytes === prev.done_bytes && file.total_bytes === prev.total_bytes && file.verify_done === prev.verify_done;
  });
}

function updateList(next: DownloadList) {
  if (!Array.isArray(next.items)) throw new Error('Invalid download list');
  let changed = next.items.length !== value.items.length;
  const items = next.items.map((row, i) => {
    const item = Array.isArray(row.files) ? row : { ...row, files: [] };
    if (unchanged(item, value.items[i])) return value.items[i];
    changed = true;
    return item;
  });
  if (!changed && next.active === value.active && next.worker === value.worker && value.status === 'ready') return;
  const commands = new Map(value.commands);
  for (const [id, command] of commands) {
    // An error belongs to that stage of the job. A retry or a state change supersedes it.
    if (command.error && items.find(i => i.id === id)?.state !== value.items.find(i => i.id === id)?.state) commands.delete(id);
  }
  publish({ items, active: next.active, worker: next.worker, commands, status: 'ready' });
}

function schedule() {
  if (timer) clearTimeout(timer);
  timer = null;
  if (!listeners.size || pending || (value.status === 'error' && !value.items.length)) return;
  const delay = downloadPollDelay(value, hidden());
  if (delay !== null) timer = setTimeout(() => void refreshDownloads(), delay);
}

/** Coalesce reads from the sidebar, dialog and file picker. An acknowledgement
 * forces a new read, even if a poll that cannot see the change is still running. */
export function refreshDownloads(force = false): Promise<DownloadSnapshot> {
  if (pending && !force) return pending;
  const request: Promise<DownloadSnapshot> = api.get<DownloadList>('/api/native/downloads', AbortSignal.timeout?.(12000))
    .then(next => { if (pending === request) updateList(next); })
    .catch(() => {
      if (pending === request && value.status !== 'error') publish({ ...value, status: 'error' });
    })
    .then(() => {
      if (pending !== request) return pending ?? value;
      pending = null;
      schedule();
      return value;
    });
  pending = request;
  return request;
}

function visibilityChanged() {
  if (hidden()) schedule();
  else void refreshDownloads();
}
function subscribe(listener: () => void) {
  listeners.add(listener);
  if (listeners.size === 1 && typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', visibilityChanged);
    if (!hidden()) void refreshDownloads();
  }
  return () => {
    listeners.delete(listener);
    if (!listeners.size && typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', visibilityChanged);
      schedule();
    }
  };
}
const snapshot = () => value;
export function useDownloads() {
  return useSyncExternalStore(subscribe, snapshot, snapshot);
}

function setCommand(id: string, command?: DownloadCommand) {
  const commands = new Map(value.commands);
  if (command) commands.set(id, command);
  else commands.delete(id);
  publish({ ...value, commands });
}

/** Both entry points share per-transfer feedback. The host's unscoped clear
 * command cannot guarantee retention of resumable items, so it isn't offered. */
export async function downloadAction(action: DownloadAction, id: string, source?: string): Promise<void> {
  const current = value.commands.get(id);
  const item = value.items.find(i => i.id === id);
  if (value.status !== 'ready' || !item || item.locating || (current && !current.error)) return;
  if (action === 'source' && (!source || !downloadSource(source) || !item.sources?.includes(source) ||
      !['paused', 'failed'].includes(item.state) || item.source === source)) return;
  setCommand(id, { action, source });
  try {
    await api.post(`/api/native/downloads/${encodeURIComponent(id)}/${action}`, action === 'source' ? { source } : {});
    await refreshDownloads(true);
    setCommand(id);
  } catch (e) {
    const error = (e instanceof Error ? e.message : String(e)) || 'The download could not be changed.';
    const same = value.items.find(i => i.id === id)?.state === item.state;
    setCommand(id, same ? { action, source, error } : undefined);
  }
}
export async function startDownload(body: { path: string; dest?: string | null; optional?: boolean },
  onAccepted?: (item: DownloadItem) => void): Promise<DownloadItem> {
  const result = await api.post<{ item: DownloadItem }>('/api/native/downloads', body);
  onAccepted?.(result.item);
  await refreshDownloads(true);
  return result.item;
}
/** Queue a reviewed catalog model download in the background without unloading the active chat model (#8338 / F-02). */
export async function enqueueCatalogDownload(body: {
  title: string; catalogId?: string; family?: string; model?: string; folder?: string; totalBytes?: number; args: Record<string, unknown>;
}, onAccepted?: (item: DownloadItem) => void): Promise<DownloadItem> {
  const result = await api.post<{ item: DownloadItem }>('/api/native/downloads/catalog', body);
  onAccepted?.(result.item);
  await refreshDownloads(true);
  return result.item;
}
