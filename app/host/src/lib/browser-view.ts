import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';

export interface BrowserViewport {
  width: number;
  height: number;
  preset: 'desktop' | 'tablet' | 'mobile' | 'custom';
}

export interface BrowserCursor {
  x: number;
  y: number;
  visible: boolean;
  label: string | null;
  clicking: boolean;
  clickSeq: number;
}

export interface BrowserHighlight {
  x: number;
  y: number;
  width: number;
  height: number;
  tone?: 'inspect' | 'warn' | 'ok';
}

export interface BrowserStep {
  id: string;
  at: number;
  label: string;
  detail?: string;
}

export interface BrowserViewState {
  sessionId: string;
  openedAt?: number;
  active: boolean;
  status: 'browsing' | 'inspecting' | 'updating' | 'idle';
  url: string;
  displayUrl: string;
  title: string;
  isLocalStage: boolean;
  stageHtml: string | null;
  viewport: BrowserViewport;
  cursor: BrowserCursor;
  highlight: BrowserHighlight | null;
  steps: BrowserStep[];
  consoleErrors: string[];
  updatedAt: number;
  frame?: string | null;
}

const views = new Map<string, BrowserViewState>();
// An event, close or reopen invalidates any older read for this chat.
// Numbers are the last server timestamps of locally closed tabs. Retain no
// frames or URLs while a delayed event is still in transit.
const fetched = new Map<string, symbol | number | null>();
const switching = new Map<string, AbortController>();
const closing = new Set<string>();
const listeners = new Set<() => void>();

function notify() {
  for (const fn of listeners) fn();
}

export function browserTabId(sessionId: string): string {
  return `browser:${sessionId}`;
}

export function applyBrowserViewEvent(raw: unknown): void {
  if (!raw || typeof raw !== 'object') return;
  const incoming = raw as Partial<BrowserViewState>;
  const sid = typeof incoming.sessionId === 'string' ? incoming.sessionId : '';
  if (!sid) return;
  const closedAt = fetched.get(sid);
  if (typeof closedAt === 'number') {
    // A buffered frame may be newer than the last frame we saw before
    // closing. Compare the browser's lifetime when the host supplies it.
    const stamp = incoming.openedAt ?? incoming.updatedAt;
    if (typeof stamp !== 'number' || stamp <= closedAt || typeof incoming.updatedAt !== 'number') return;
    if ((!incoming.openedAt && closing.has(sid)) || !incoming.active) {
      fetched.set(sid, incoming.updatedAt);
      return;
    }
  }
  const prev = views.get(sid);
  if (prev && typeof incoming.updatedAt === 'number' && incoming.updatedAt < prev.updatedAt) return;
  const active = incoming.active === true;
  if (!active) switching.get(sid)?.abort();
  const next: BrowserViewState = {
    sessionId: sid,
    openedAt: incoming.openedAt ?? prev?.openedAt,
    active,
    status: incoming.status ?? prev?.status ?? 'browsing',
    url: typeof incoming.url === 'string' ? incoming.url : (prev?.url ?? ''),
    displayUrl: typeof incoming.displayUrl === 'string' ? incoming.displayUrl : (prev?.displayUrl ?? ''),
    title: typeof incoming.title === 'string' ? incoming.title : (prev?.title ?? 'Live Browser'),
    isLocalStage: typeof incoming.isLocalStage === 'boolean' ? incoming.isLocalStage : (prev?.isLocalStage ?? false),
    stageHtml: active ? (incoming.stageHtml !== undefined ? incoming.stageHtml : (prev?.stageHtml ?? null)) : null,
    viewport: incoming.viewport ?? prev?.viewport ?? { width: 1280, height: 800, preset: 'desktop' },
    cursor: incoming.cursor ?? prev?.cursor ?? { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
    highlight: active ? (incoming.highlight !== undefined ? incoming.highlight : (prev?.highlight ?? null)) : null,
    steps: Array.isArray(incoming.steps) ? incoming.steps : (prev?.steps ?? []),
    consoleErrors: Array.isArray(incoming.consoleErrors) ? incoming.consoleErrors : (prev?.consoleErrors ?? []),
    updatedAt: typeof incoming.updatedAt === 'number' ? incoming.updatedAt : Date.now(),
    frame: active ? (typeof incoming.frame === 'string' && incoming.frame ? incoming.frame : prev?.frame ?? null) : null,
  };
  views.set(sid, next);
  fetched.set(sid, null);
  notify();
}

/** What the host shows for this chat. A page that it no longer has goes away here too. */
async function askBrowserView(sessionId: string): Promise<void> {
  const shown = views.get(sessionId);
  const res = await api.get<{ state: BrowserViewState | null }>(`/api/visual-browser/state?sessionId=${encodeURIComponent(sessionId)}`).catch(() => null);
  if (res?.state) applyBrowserViewEvent(res.state);
  else if (res && views.get(sessionId) === shown) forgetBrowserView(sessionId);
}

/** After a break of the event stream: a page may have been closed meanwhile, or the host is a new one. */
export function askBrowserViews(): void {
  for (const [id, view] of views) if (view.active) void askBrowserView(id);
}

export function useBrowserView(sessionId: string | undefined): BrowserViewState | null {
  const view = useSyncExternalStore(
    fn => { listeners.add(fn); return () => listeners.delete(fn); },
    () => (sessionId ? views.get(sessionId) ?? null : null),
    () => null,
  );

  useEffect(() => {
    if (!sessionId || fetched.has(sessionId) || closing.has(sessionId)) return;
    const probe = Symbol();
    fetched.set(sessionId, probe);
    api.get<{ state: BrowserViewState | null }>(`/api/visual-browser/state?sessionId=${encodeURIComponent(sessionId)}`)
      .then(res => {
        if (fetched.get(sessionId) === probe && res?.state?.sessionId === sessionId) applyBrowserViewEvent(res.state);
      })
      .catch(() => { if (fetched.get(sessionId) === probe) fetched.delete(sessionId); });
  }, [sessionId]);

  return view;
}

export async function setBrowserViewport(sessionId: string, preset: 'desktop' | 'tablet' | 'mobile'): Promise<void> {
  if (!hasActiveBrowserView(sessionId) || closing.has(sessionId)) return;
  switching.get(sessionId)?.abort();
  const controller = new AbortController();
  switching.set(sessionId, controller);
  const timeout = setTimeout(() => controller.abort(), 15_000);
  try {
    const { state } = await api.post<{ state: BrowserViewState | null }>(
      '/api/visual-browser/viewport', { sessionId, preset }, controller.signal,
    );
    if (switching.get(sessionId) !== controller || !hasActiveBrowserView(sessionId)) return;
    if (controller.signal.aborted || state?.sessionId !== sessionId || !state.active || state.viewport?.preset !== preset) {
      throw new Error('Viewport change was not confirmed');
    }
    applyBrowserViewEvent(state);
  } finally {
    clearTimeout(timeout);
    if (switching.get(sessionId) === controller) switching.delete(sessionId);
  }
}

export function hasActiveBrowserView(sessionId: string): boolean {
  return views.get(sessionId)?.active === true;
}

export function forgetBrowserView(sessionId: string): void {
  switching.get(sessionId)?.abort();
  switching.delete(sessionId);
  const had = views.delete(sessionId);
  fetched.delete(sessionId);
  if (had) notify();
}

export function getBrowserViewState(sessionId: string): BrowserViewState | null {
  return views.get(sessionId) ?? null;
}

export async function closeBrowserSession(sessionId: string): Promise<void> {
  if (!sessionId || closing.has(sessionId)) return;
  closing.add(sessionId);
  const last = views.get(sessionId)?.updatedAt ?? 0;
  forgetBrowserView(sessionId);
  fetched.set(sessionId, last);
  try {
    await api.post('/api/visual-browser/close', { sessionId }, AbortSignal.timeout?.(15_000));
  } catch { /* The tab is already closed locally. */ }
  finally { closing.delete(sessionId); }
}
