/**
 * "Use model files I have" and the Downloads panel: what Control's `strata scan` and `strata downloads` answer (the host passes them through), and the
 * small helpers the two screens share.
 */
import { useEffect, useSyncExternalStore } from 'react';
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
export interface DownloadFile { name: string; to: string; state: string; done_bytes: number; total_bytes: number; verify_done?: number }
export interface DownloadItem {
  id: string; title: string; state: 'queued' | 'running' | 'verifying' | 'paused' | 'done' | 'failed' | 'cancelled';
  percent: number; done_bytes: number; total_bytes: number; speed_bps: number; eta_s: number | null; phase: string | null;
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

/* ------------------------------------------------------------------ the downloads store: one poll for the whole window */
let value: DownloadList = { items: [], active: 0, worker: false };
let failed = false;
const listeners = new Set<() => void>();
let timer: ReturnType<typeof setTimeout> | null = null;
let users = 0;
let watching = false;
let inFlight: Promise<DownloadList> | null = null;
let lastRefreshAt = 0;
const isWindowHidden = (): boolean => typeof document !== 'undefined' && (document.hidden === true || document.visibilityState === 'hidden');
const emit = () => { for (const l of listeners) l(); };
export async function refreshDownloads(): Promise<DownloadList> {
  if (inFlight) return inFlight;
  inFlight = (async () => {
    try {
      const next = await api.get<DownloadList>('/api/native/downloads');
      value = next;
      failed = false;
    } catch { failed = true; }                       // no Control (a source checkout) or not answering: the list stays as it was
    lastRefreshAt = Date.now();
    emit();
    return value;
  })().finally(() => { inFlight = null; });
  return inFlight;
}
/** Poll quickly only while a download is actively working (running, verifying, or queued); stop completely while hidden (#9464, #6928). */
export const downloadPollDelay = (list: DownloadList, isHidden = false): number | null => isHidden ? null : list.items.some(isActive) ? 1500 : 8000;
const schedule = () => {
  if (timer) clearTimeout(timer);
  timer = null;
  if (!users || failed && !value.items.length) return;
  const delay = downloadPollDelay(value, isWindowHidden());
  if (delay === null) return;
  timer = setTimeout(async () => { timer = null; await refreshDownloads(); schedule(); }, delay);
};
const refreshOnReturn = () => {
  if (!users || isWindowHidden()) return;
  if (Date.now() - lastRefreshAt < 1000) { schedule(); return; }
  void refreshDownloads().finally(schedule);
};
const onVisibility = () => {
  if (isWindowHidden()) {
    if (timer) { clearTimeout(timer); timer = null; }
  } else {
    refreshOnReturn();
  }
};
/** The background downloads, refreshed every 1.5 s while one is running/verifying and every 8 s otherwise; paused in hidden windows. */
export function useDownloads(): DownloadList {
  const snapshot = useSyncExternalStore(cb => { listeners.add(cb); return () => { listeners.delete(cb); }; }, () => value, () => value);
  const delay = downloadPollDelay(snapshot);
  useEffect(() => {
    users++;
    if (!isWindowHidden()) void refreshDownloads().finally(schedule);
    if (!watching && typeof document !== 'undefined') {
      watching = true;
      document.addEventListener('visibilitychange', onVisibility);
      if (typeof window !== 'undefined') window.addEventListener('focus', refreshOnReturn);
    }
    return () => {
      users--;
      if (!users) {
        if (timer) { clearTimeout(timer); timer = null; }
        if (watching && typeof document !== 'undefined') {
          watching = false;
          document.removeEventListener('visibilitychange', onVisibility);
          if (typeof window !== 'undefined') window.removeEventListener('focus', refreshOnReturn);
        }
      }
    };
  }, []);
  useEffect(() => { schedule(); }, [delay]);
  return snapshot;
}
export async function downloadAction(action: 'pause' | 'resume' | 'cancel' | 'clear', id?: string): Promise<void> {
  if (action === 'clear') await api.post('/api/native/downloads/clear', {});
  else await api.post(`/api/native/downloads/${encodeURIComponent(id ?? '')}/${action}`, {});
  await refreshDownloads();
}
export async function startDownload(body: { path: string; dest?: string | null; optional?: boolean }): Promise<DownloadItem> {
  const result = await api.post<{ item: DownloadItem }>('/api/native/downloads', body);
  await refreshDownloads();
  return result.item;
}
