/**
 * Persistent UI resume state (`strata.ui-resume.v1`) across desktop app restarts and seamless updates.
 *
 * Keeps track of the open route/window, active chat session, selected API model, open sidebar preview tab,
 * scroll offset, and unsent composer drafts (`sessionStorage` wipes when the Tauri process exits).
 */

import { readJournal, saveResumeRow } from './draft-journal';

export const UI_RESUME_KEY = 'strata.ui-resume.v1';
export const MAX_DRAFT_LENGTH = 65_536;
const DRAFT_PREFIX = 'strata.chat-draft.';
const UPDATE_WINDOW_MS = 2 * 60 * 60 * 1000;
const SESSION_WINDOW_MS = 7 * 24 * 60 * 60 * 1000;

export interface UiResumeSnapshot {
  hash: string;
  activeSession: string | null;
  remoteModel: { connectionId: string; modelId: string } | null;
  previewOpen?: string | null;
  drafts: Record<string, string>;
  scrollTop?: number;
  fromUpdate?: boolean;
  savedAt: number;
  locationAt?: number;
  editedAt?: Record<string, number>;
}

export function readUiResume(maxAgeMs = SESSION_WINDOW_MS): UiResumeSnapshot | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(UI_RESUME_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<UiResumeSnapshot>;
    if (!parsed || typeof parsed !== 'object' || typeof parsed.savedAt !== 'number') return null;
    const age = Date.now() - parsed.savedAt;
    if (!Number.isFinite(age) || age < 0 || age > maxAgeMs) return null;
    const drafts = parsed.drafts && typeof parsed.drafts === 'object' ? parsed.drafts : {};
    const editedAt = parsed.editedAt && typeof parsed.editedAt === 'object' ? parsed.editedAt : {};
    for (const key of Object.keys(drafts)) {
      const edited = editedAt[key] ??= parsed.savedAt;
      if (Date.now() - edited > SESSION_WINDOW_MS) delete drafts[key];
    }
    return {
      hash: typeof parsed.hash === 'string' ? parsed.hash : '',
      activeSession: typeof parsed.activeSession === 'string' && parsed.activeSession ? parsed.activeSession : null,
      remoteModel: parsed.remoteModel && typeof parsed.remoteModel.connectionId === 'string' && typeof parsed.remoteModel.modelId === 'string'
        ? { connectionId: parsed.remoteModel.connectionId, modelId: parsed.remoteModel.modelId }
        : null,
      previewOpen: typeof parsed.previewOpen === 'string' ? parsed.previewOpen : null,
      drafts,
      ...(typeof parsed.scrollTop === 'number' && Number.isFinite(parsed.scrollTop) ? { scrollTop: parsed.scrollTop } : {}),
      fromUpdate: parsed.fromUpdate === true,
      savedAt: parsed.savedAt,
      locationAt: parsed.locationAt,
      editedAt,
    };
  } catch {
    return null;
  }
}

function limitDrafts(out: Record<string, string>, times?: Record<string, number>) {
  const keys = Object.keys(out);
  if (keys.length > 24 && times) keys.sort((a, b) => (times[a] ?? 0) - (times[b] ?? 0));
  for (const k of keys.slice(0, Math.max(0, keys.length - 24))) delete out[k];
  return out;
}

/** Seed a first snapshot from this window. Later, only actual draft edits
 * should update the shared copy. Other windows can still have old text. */
function initialDrafts(): Record<string, string> {
  const out: Record<string, string> = {};
  try {
    if (typeof sessionStorage === 'undefined') return out;
    for (let i = 0; i < sessionStorage.length; i++) {
      const k = sessionStorage.key(i);
      if (!k || !k.startsWith(DRAFT_PREFIX)) continue;
      const v = sessionStorage.getItem(k);
      if (v && v.length <= MAX_DRAFT_LENGTH) out[k] = v;
      else delete out[k];
    }
  } catch {
    /* ignore storage errors */
  }
  return limitDrafts(out);
}

export function saveUiResumeSnapshot(options: {
  hash?: string;
  activeSession?: string | null;
  remoteModel?: { connectionId: string; modelId: string } | null;
  previewOpen?: string | null;
  scrollTop?: number;
  fromUpdate?: boolean;
} = {}): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const prev = readUiResume();
    // A background window may close long after another window became active.
    if (prev && !options.fromUpdate && typeof document !== 'undefined' && document.hidden
        && options.hash === undefined && options.activeSession !== prev.activeSession) return;
    const keepUpdateFlag = options.fromUpdate === true
      || (options.fromUpdate === undefined && prev?.fromUpdate === true && Date.now() - prev.savedAt < 60_000);
    const currentHash = options.hash ?? (typeof window !== 'undefined' ? window.location.hash : prev?.hash ?? '');
    const routed = /^#\/chat\/([\w.-]+)(?:\?|$)/.exec(currentHash)?.[1];
    const activeSession = options.activeSession !== undefined ? options.activeSession : (routed ?? prev?.activeSession ?? null);
    const effectiveHash = (!currentHash || currentHash === '#' || currentHash === '#/' || currentHash === '#/chat' || (routed && routed !== activeSession)) && activeSession
      ? `#/chat/${activeSession}`
      : currentHash;
    const moved = prev?.hash !== effectiveHash || prev?.activeSession !== activeSession;
    const now = Date.now();
    const next: UiResumeSnapshot = {
      hash: effectiveHash,
      editedAt: prev?.editedAt,
      locationAt: moved ? now : prev?.locationAt,
      activeSession,
      remoteModel: options.remoteModel !== undefined ? options.remoteModel : (prev?.remoteModel ?? null),
      previewOpen: options.previewOpen !== undefined ? options.previewOpen : (prev?.previewOpen ?? null),
      drafts: prev?.drafts ?? initialDrafts(),
      ...(options.scrollTop !== undefined ? { scrollTop: options.scrollTop } : prev?.scrollTop !== undefined ? { scrollTop: prev.scrollTop } : {}),
      fromUpdate: keepUpdateFlag,
      savedAt: Date.now(),
    };
    if (moved) saveResumeRow('location', /^#\/chat(?:[/?]|$)/.test(effectiveHash) ? activeSession ?? '' : '', now);
    localStorage.setItem(UI_RESUME_KEY, JSON.stringify(next));
  } catch {
    /* quota or disabled storage */
  }
}

export function syncDraftToResume(draftKey: string, value: string, previousValue?: string | null): boolean {
  const marker = 'strata.overflow.' + draftKey;
  // Only this editor may resume after it deliberately tombstoned its own
  // oversized value. Another window's save or clear invalidates that lease.
  const overflow = value.length > MAX_DRAFT_LENGTH;
  try {
    if (typeof localStorage === 'undefined') return false;
    const prev = readUiResume();
    const drafts = { ...(prev?.drafts ?? initialDrafts()) };
    const keep = value && !overflow;
    // Clearing an older copy (including on Send) must not clear a different
    // draft edited in another window since this one was restored.
    if (prev && previousValue !== undefined && (drafts[draftKey] || prev.editedAt?.[draftKey])
        && (drafts[draftKey] || '') !== (previousValue || '')) {
      if (drafts[draftKey] || !previousValue || previousValue.length <= MAX_DRAFT_LENGTH ||
          sessionStorage.getItem(marker) !== String(prev.editedAt?.[draftKey])) return false;
      if (overflow) return false; // no more writes during this overflow
    }
    const editedAt = { ...prev?.editedAt };
    delete editedAt[draftKey];
    editedAt[draftKey] = Math.max(Date.now(), (prev?.editedAt?.[draftKey] ?? 0) + 1);
    const keys = Object.keys(editedAt);
    if (keys.length > 48) delete editedAt[keys[0]];
    saveResumeRow(draftKey, keep ? value : '', editedAt[draftKey], prev?.editedAt?.[draftKey]);
    delete drafts[draftKey];
    if (keep) drafts[draftKey] = value;
    const next: UiResumeSnapshot = {
      hash: prev?.hash ?? (typeof window !== 'undefined' ? window.location.hash : ''),
      activeSession: prev?.activeSession ?? null,
      remoteModel: prev?.remoteModel ?? null,
      previewOpen: prev?.previewOpen ?? null,
      drafts: limitDrafts(drafts, editedAt),
      editedAt, locationAt: prev?.locationAt,
      ...(prev?.scrollTop !== undefined ? { scrollTop: prev.scrollTop } : {}),
      fromUpdate: prev?.fromUpdate === true,
      savedAt: Date.now(),
    };
    localStorage.setItem(UI_RESUME_KEY, JSON.stringify(next));
    if (overflow) sessionStorage.setItem(marker, String(editedAt[draftKey]));
    else if (previousValue && previousValue.length > MAX_DRAFT_LENGTH) sessionStorage.removeItem(marker);
    return !overflow;
  } catch {
    return false;
  }
}

let bootHydrated = false;
let bootedSnapshot: UiResumeSnapshot | null = null;

/**
 * Restore unsent drafts into `sessionStorage` and, when starting at a bare URL (`http://127.0.0.1:<port>/` with no hash),
 * put back the saved route/chat hash before the router mounts.
 */
export function hydrateInitialUiResume(onUpdateResume?: () => void): UiResumeSnapshot | null {
  if (bootHydrated) return bootedSnapshot;
  bootHydrated = true;
  const snap = readUiResume();
  bootedSnapshot = snap;
  if (!snap) return null;
  try {
    if (typeof sessionStorage !== 'undefined') {
      for (const [k, v] of Object.entries(snap.drafts)) {
        if (k.startsWith(DRAFT_PREFIX) && v && !sessionStorage.getItem(k)) {
          sessionStorage.setItem(k, v);
        }
      }
    }
  } catch {
    /* ignore */
  }
  const isRecentUpdate = snap.fromUpdate === true && Date.now() - snap.savedAt <= UPDATE_WINDOW_MS;
  try {
    if (typeof window !== 'undefined') {
      const bare = !window.location.hash || window.location.hash === '#' || window.location.hash === '#/';
      if (bare && snap.hash && snap.hash.startsWith('#/')) {
        // Older versions automatically saved the forced welcome wizard. A bare
        // launch restores the conversation behind it. Explicit setup URLs win.
        const hash = /^#\/setup(?:[/?]|$)/.test(snap.hash)
          ? snap.activeSession ? '#/chat/' + encodeURIComponent(snap.activeSession) : '#/chat'
          : snap.hash;
        window.history.replaceState(null, '', hash);
      }
    }
  } catch {
    /* ignore */
  }
  if (isRecentUpdate) {
    onUpdateResume?.();
    try {
      localStorage.setItem(UI_RESUME_KEY, JSON.stringify({ ...snap, fromUpdate: false }));
    } catch {
      /* ignore */
    }
  }
  return snap;
}

// A clear must survive a restart even if its PUT never reached the host.
// Store counts and versions only. A stale window may dismiss its own warning
// without clearing a newer warning in another window.
const filePrefix = 'strata.unsent-files.';
const fileStorage = 'strata.resume-files.v1';
type Reminder = { value: string; edited: number };
const seenFiles = new Map<string, number>();
function fileReminders(): Record<string, Reminder> {
  try {
    const data = JSON.parse(localStorage.getItem(fileStorage) ?? '{}');
    return Object.fromEntries(Object.entries(data as Record<string, Reminder>).filter(([key, row]) =>
      key.startsWith(filePrefix) && Number.isSafeInteger(row?.edited) && Date.now() - row.edited <= SESSION_WINDOW_MS
      && typeof row.value === 'string' && /^(?:[1-9]\d{0,3})?$/.test(row.value)));
  } catch { return {}; }
}
function storeReminders(files: Record<string, Reminder>) {
  const recent = Object.entries(files).sort((a, b) => a[1].edited - b[1].edited).slice(-24);
  try { localStorage.setItem(fileStorage, JSON.stringify(Object.fromEntries(recent))); } catch { /* optional */ }
  return recent;
}
export function syncMissingFiles(owner: string, count: number) {
  const key = filePrefix + owner;
  const files = fileReminders();
  const prior = seenFiles.get(key) ?? 0;
  if ((files[key]?.edited ?? 0) > prior) return;
  const value = count ? String(count) : '';
  const edited = Math.max(Date.now(), prior + 1);
  seenFiles.delete(key);
  seenFiles.set(key, edited);
  if (seenFiles.size > 24) seenFiles.delete(seenFiles.keys().next().value!);
  files[key] = { value, edited };
  storeReminders(files);
  saveResumeRow(key, value, edited, prior);
}
/** Read acknowledged edits before routing and before the first composer mount. */
export async function prepareUiResume() {
  try {
    const rows = await readJournal();
    const files = fileReminders();
    for (const { key, value, edited } of rows) {
      if (key.startsWith(filePrefix) && Number.isSafeInteger(edited) && Date.now() - edited <= SESSION_WINDOW_MS
          && edited > (files[key]?.edited ?? 0)) files[key] = { value, edited };
    }
    if (Object.keys(files).length) {
      for (const [key, { value, edited }] of storeReminders(files)) {
        seenFiles.set(key, edited);
        if (value && !sessionStorage.getItem(key)) sessionStorage.setItem(key, value);
      }
    }
    if (!rows.length) return;
    const snap: UiResumeSnapshot = readUiResume() ?? {
      hash: '', activeSession: null, remoteModel: null, drafts: {}, savedAt: 0,
    };
    for (const { key, value, edited } of rows) {
      if (!Number.isSafeInteger(edited) || Date.now() - edited > SESSION_WINDOW_MS) continue;
      if (key === 'location') {
        if (edited > (snap.locationAt ?? snap.savedAt)) {
          snap.hash = value ? '#/chat/' + value : '#/chat';
          snap.activeSession = value || null;
          snap.locationAt = edited;
        }
      } else if (key.startsWith(DRAFT_PREFIX) && edited > (snap.editedAt?.[key] ?? 0)) {
        if (value) snap.drafts[key] = value;
        else delete snap.drafts[key];
        (snap.editedAt ??= {})[key] = edited;
      }
    }
    snap.savedAt = Math.min(Date.now(), Math.max(snap.savedAt, ...rows.map(row => row.edited)));
    limitDrafts(snap.drafts, snap.editedAt);
    localStorage.setItem(UI_RESUME_KEY, JSON.stringify(snap));
  } catch { /* disabled browser storage or unavailable host */ }
}
