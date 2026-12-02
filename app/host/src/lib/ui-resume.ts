/**
 * Persistent UI resume state (`strata.ui-resume.v1`) across desktop app restarts and seamless updates.
 *
 * Keeps track of the open route/window, active chat session, selected API model, open sidebar preview tab,
 * scroll offset, and unsent composer drafts (`sessionStorage` wipes when the Tauri process exits).
 */

export const UI_RESUME_KEY = 'strata.ui-resume.v1';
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
    return {
      hash: typeof parsed.hash === 'string' ? parsed.hash : '',
      activeSession: typeof parsed.activeSession === 'string' && parsed.activeSession ? parsed.activeSession : null,
      remoteModel: parsed.remoteModel && typeof parsed.remoteModel.connectionId === 'string' && typeof parsed.remoteModel.modelId === 'string'
        ? { connectionId: parsed.remoteModel.connectionId, modelId: parsed.remoteModel.modelId }
        : null,
      previewOpen: typeof parsed.previewOpen === 'string' ? parsed.previewOpen : null,
      drafts: parsed.drafts && typeof parsed.drafts === 'object' ? parsed.drafts : {},
      ...(typeof parsed.scrollTop === 'number' && Number.isFinite(parsed.scrollTop) ? { scrollTop: parsed.scrollTop } : {}),
      fromUpdate: parsed.fromUpdate === true,
      savedAt: parsed.savedAt,
    };
  } catch {
    return null;
  }
}

function collectDrafts(existing: Record<string, string> = {}): Record<string, string> {
  const out: Record<string, string> = { ...existing };
  try {
    if (typeof sessionStorage === 'undefined') return out;
    for (let i = 0; i < sessionStorage.length; i++) {
      const k = sessionStorage.key(i);
      if (!k || !k.startsWith(DRAFT_PREFIX)) continue;
      const v = sessionStorage.getItem(k);
      if (v && v.length <= 65536) out[k] = v;
      else delete out[k];
    }
  } catch {
    /* ignore storage errors */
  }
  const keys = Object.keys(out);
  if (keys.length > 24) {
    for (const k of keys.slice(0, keys.length - 24)) delete out[k];
  }
  return out;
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
    const keepUpdateFlag = options.fromUpdate === true
      || (options.fromUpdate === undefined && prev?.fromUpdate === true && Date.now() - prev.savedAt < 60_000);
    const currentHash = options.hash ?? (typeof window !== 'undefined' ? window.location.hash : prev?.hash ?? '');
    const activeSession = options.activeSession !== undefined ? options.activeSession : (prev?.activeSession ?? null);
    const effectiveHash = (!currentHash || currentHash === '#' || currentHash === '#/' || currentHash === '#/chat') && activeSession
      ? `#/chat/${activeSession}`
      : currentHash;
    const next: UiResumeSnapshot = {
      hash: effectiveHash,
      activeSession,
      remoteModel: options.remoteModel !== undefined ? options.remoteModel : (prev?.remoteModel ?? null),
      previewOpen: options.previewOpen !== undefined ? options.previewOpen : (prev?.previewOpen ?? null),
      drafts: collectDrafts(prev?.drafts),
      ...(options.scrollTop !== undefined ? { scrollTop: options.scrollTop } : prev?.scrollTop !== undefined ? { scrollTop: prev.scrollTop } : {}),
      fromUpdate: keepUpdateFlag,
      savedAt: Date.now(),
    };
    localStorage.setItem(UI_RESUME_KEY, JSON.stringify(next));
  } catch {
    /* quota or disabled storage */
  }
}

export function syncDraftToResume(draftKey: string, value: string): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const prev = readUiResume();
    const drafts = { ...(prev?.drafts ?? {}) };
    if (value && value.length <= 65536) drafts[draftKey] = value;
    else delete drafts[draftKey];
    const next: UiResumeSnapshot = {
      hash: prev?.hash ?? (typeof window !== 'undefined' ? window.location.hash : ''),
      activeSession: prev?.activeSession ?? null,
      remoteModel: prev?.remoteModel ?? null,
      previewOpen: prev?.previewOpen ?? null,
      drafts,
      ...(prev?.scrollTop !== undefined ? { scrollTop: prev.scrollTop } : {}),
      fromUpdate: prev?.fromUpdate === true,
      savedAt: Date.now(),
    };
    localStorage.setItem(UI_RESUME_KEY, JSON.stringify(next));
  } catch {
    /* ignore */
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
        window.history.replaceState(null, '', snap.hash);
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
