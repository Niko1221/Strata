import { recentlyAbsent, recordAbsent, saveAbsent } from './attach-misses';
import { moveSessionToWorkspace, workspaceIdForSession } from './session-workspace';
import { latestFinishedAt } from './tray-chat';
import { shortTitle } from './title-text';
import { quantLabel, withReplyStats } from './reply-performance';
import { DEFAULT_CONTENT_FS, DEFAULT_UI_SCALE, SIZE_DEFAULTS_VERSION, savedSizes } from './default-sizes';
import { TRANSPARENCY_CHOSEN_KEY, effectiveTransparency, isLinuxDesktop } from './linux-glass';
import { detectLanguage } from './language-detect';
import { HIDE_FAILED_TOOLS_BY_DEFAULT } from './features';
import { leadsFiles, parkedReady, validWhileBusy, type WhileBusy } from './while-busy';
import { validReplyWidth, type ReplyWidth } from './reply-width';
import { repairSession } from './session-repair';
import { addToQuotes, takeQuoteSources, type Quote } from './quotes';
import { readAsk, type AgentAnswer, type AgentAsk } from './agent-ask';
import { chatFailure, plainFailureText } from './plain-errors';
import { SHOWCASE_AGENTS } from './chat-showcase';
import { settleAgents, updateAgent } from './agents';
import { LOOP_USAGE, parseLoop, type LoopCommand } from './loop';
import { LoopScheduler, type LoopFiles } from './loop-runner';
import { lockLoop, lockedLoops } from './loop-locks';
import { applyStatusFrame, clearStatus, statusOf } from './live-status';
import { resetTurnPrefillContext } from './live-prefill';
import { replyOutcome } from '../../server/reply-outcome.mjs';
import { isProgressiveActivityUpdate } from './work-log';
import { approvalNeeded, questionAsked, showNotice, windowInFront, workFinished } from './attention';
import { applyGoalFrame, goalNotice, goalOf, loadGoal } from './goal';
import { tidyAnswer } from './answer-text';
import { inWords, modelWords, readLines, sayLines, type AppLine } from './app-lines';
import { appendText, mergeDeliverable, readDeliverable, readGroup, readSkills, upsertGroup } from './deliverables';
import { applyPlanFrame, applyQueueFrame, loadPlan, loadQueue, planApprove, planDrafts, planNotStarted, planOf, queueMessage } from './plan';
import { forkFields, isForkJob, TIME_SKIP_DURATION, timeSkipPrompt, timeSkipTabId, withTimeSkipResult, type TimeSkipFile, type TimeSkipJob, type TimeSkipRun, type TimeSkipVersion } from './time-skip';
import type { PreviewArtifact } from './artifacts';
import { lifecyclePolicy } from './lifecycle';
import { newestServingState } from './serving-state';
import { clearDraftFiles, restoreMessageFiles } from './draft-files';
import { nextBranchTitle } from './branch-title';
export { nextBranchTitle } from './branch-title';
import { visiblePrompt } from './chat-visible';
import { hasNewDraft } from './composer-draft';
import { photoData, uploadChatPhotos, photoHistorySlots, pendingChatPhotos, retainChatPhotos, takeChatPhotos, deleteStoredChatPhotos, dropChatPhotoQueue } from './chat-photos';
import { readHistoryPictures, lostPicturesNote } from './history-pictures';
import { applyNativeEvent, nativeAction, nativeState, refreshNative } from './native';
import { pictureStatus } from './pictures';
import { chatInstance, noModelNotice } from './no-model';
import { remoteReadiness } from './composer-model';
import { observeRemote, resetRemoteHealth } from './remote-health';
import { taskHandoverMessage, taskHandoverTitle, chatHandoverMessage, chatHandoverTitle } from './task-handover';
import type { Task } from './tasks';
import { stoppedLine } from './task-outcome';
import { postWithFolderFallback } from './folder-pick';
import { copyChatFolder, folderCopied, effectiveFolder } from './chat-folder';
import { endPreviewDeferral } from './recovery';
import { hydrateInitialUiResume, readUiResume, saveUiResumeSnapshot, syncDraftToResume } from './ui-resume';
import { applyBrowserViewEvent, askBrowserViews, closeBrowserSession, forgetBrowserView, hasActiveBrowserView } from './browser-view';
import { mcpToolsPatch } from './mcp-tools-switch';
import { createSessionWriter, exportSessions, purgeMigratedBrowserSessions, readBrowserSessions, HOST_FLAG_KEY, PENDING_KEY, type SaveResult, type FailureReason, type StorageLike } from './session-persist';
import { createHttpTransport, hydrateChats, libraryRow, keepLastMomentCopy, WINDOW_ID } from './chat-sync';
import { copyText } from './clipboard';
import { catalogLoaded, loadCatalog, setTranslationLanguage, tr, validLanguage, type Language } from './i18n';
/** One immutable state object and a subscribe/emit pair. Data comes from the host over /api, live updates on the event stream. */
import { useSyncExternalStore } from 'react';
import { api, ApiError, onEvent, streamPost, type StreamEvent } from './client';
import type {
  Workspace,
  ChatMessage,
  ToolCall,
  CardEnd,
  EngineConfig,
  Hardware,
  ModelLibrary,
  RuntimeModels,
  ImageModelLibrary,
  ImageModelChoice,
  ModelProviders,
  ModelConnectionDraft,
  RemoteModelSelection,
  MonitorState,
  ServingState,
  Session,
  SessionAgent,
  WaitingInput,
  ChatMode,
  SetupState,
  Skill,
  WorkspaceFile,
  ToolDraft,
} from './types';
import { navigate, parseLocation, type Route } from './router';
import { estimate, execution, contextTokens } from './experience';

export interface Toast {
  id: string;
  tone: 'info' | 'success' | 'warn' | 'error';
  title: string;
  body?: string;
  leaving?: boolean;
  /** Such a toast stays until it is dismissed, unless `temporary`. */
  action?: { label: string; run: () => void; temporary?: boolean };
}

export interface AppState extends Omit<Prefs, 'sizeDefaults' | 'hideFailedTools'> {
  hideFailedTools: boolean;
  configDraft: string | null;
  navOpen: boolean;
  ready: boolean;
  historyLoading: boolean;
  historyFailures: string[];
  historyOffline: boolean;
  chatVersions: string[];
  reviewChatId: string | null;
  connection: 'connecting' | 'live' | 'offline';
  paletteOpen: boolean;
  shortcutsOpen: boolean;
  settingsSection: 'General' | 'Appearance' | 'Chat' | 'Models' | 'Context and memory' | 'Tools' | 'Storage' | 'Engine' | 'About' | 'Updates';
  hardware: Hardware | null;
  library: ModelLibrary | null;
  imageModels: ImageModelLibrary | null;
  runtime: RuntimeModels | null;
  providers: ModelProviders | null;
  providersLoading: boolean;
  remoteModel: RemoteModelSelection | null;
  engine: EngineConfig | null;
  serving: ServingState | null;
  servingAt: number;
  servingStale: boolean;
  monitor: MonitorState | null;
  setup: SetupState | null;
  skills: Skill[];
  skillsStatus: 'loading' | 'ready' | 'error';
  files: WorkspaceFile[];
  workspacePath: string;
  workspaces: Workspace[];
  activeWorkspace: string | null;
  /** Opened by the person only, never because of what the host says of its setup. */
  modelHelpOpen: boolean;
  engineReviewOpen: boolean;
  sessions: Session[];
  activeSession: string | null;
  openingChat: string | null;
  streaming: boolean;
  /** Messages that wait for the end of an answer, by chat. */
  parked: Record<string, WaitingInput[]>;
  /** Passages quoted into the message being written, by chat. */
  quotes: Record<string, Quote[]>;
  /** Questions of the agent that wait, by chat. */
  agentAsks: Record<string, AgentAsk[]>;
  /** All chats with a turn; `streaming` is about the open one. */
  liveChats: number;
  /** Chats currently running a local (non-remote) model turn. */
  localLiveChats: number;
  toasts: Toast[];
  /** Until it is retried or dismissed: a toast is gone after five seconds. */
  actionError: { message: string; label: string; retry: () => void } | null;
  busy: Record<string, boolean>;
  /** Set while the host cannot write some chats (disk full, no permission); null when every chat is saved (#5192).
   *  The chats stay whole in memory and are tried again at every save; `unsavedSessionsJson()` gives them as text.
   *  A host that does not answer is not this: those saves are simply retried. */
  sessionSave: { failedIds: string[]; reason: FailureReason } | null;
  // Assistant placeholder ID → failed save. Later failures in the same
  // conversation must not rewrite a receipt which already reached disk.
  unsentFailures: ReadonlyMap<string, { owner: string; reason: FailureReason }>;
  /** The chat files the host has a name for but cannot read (a hand-edited file, a truncated one, a format from a later release) (#5421).
   *  They are not chats: nothing is in memory for them. The sidebar lists them so the person can delete one. */
  damagedChats: string[];
  /** Saved by a newer Strata: listed with a note to update, never offered for deletion. */
  newerChats: string[];
}

const PREFS_KEY = 'strata.prefs.v2';
/** Written by the first releases: theme and rail only. */
const PREFS_KEY_V1 = 'strata.prefs.v1';

const CONTENT_FS_MIN = 10;
const CONTENT_FS_MAX = 22;

export interface Prefs {
  /** SIZE_DEFAULTS_VERSION of this save. */
  sizeDefaults?: number;
  language: Language;
  fontFamily: string;
  theme: 'dark' | 'light' | 'system';
  contrast: 'standard' | 'increased';
  rail: boolean;
  /** For reading: chrome recedes, the transcript narrows. */
  focus: boolean;
  /** Prose of the conversation in px, without the chrome. */
  contentFontSize: number;
  density: 'comfortable' | 'compact';
  replyWidth: ReplyWidth;
  motion: 'system' | 'full' | 'reduced';
  transparency: 'translucent' | 'opaque';
  /** Scale of the chrome. */
  uiScale: number;
  /** Price of one kWh (0 = not set), and a currency picked instead of the detected one ('' = automatic). */
  electricityPrice: number;
  electricityCurrency: string;
  /** Opt-in: a sound when a task ends. */
  doneSound: boolean;
  /** Opt-in: a notification when something waits for the person. */
  approvalNotify: boolean;
  /** Two or more quoted passages are numbered and say who wrote them. */
  numberQuotes: boolean;
  /** Saved from the first choice on: until then the default (features.ts) applies, also when it changes. */
  hideFailedTools?: boolean;
  /** Opt-in: once a day, at the start. */
  autoUpdateCheck: boolean;
  lastAutoUpdateCheckAt: number;
  /** Opt-in: a title by the model instead of the first words. */
  autoChatTitle: boolean;
  /** What Enter does while an answer is being written. */
  whileBusy: WhileBusy;
  chatDefaults: ChatDefaults;
}

/** For a new conversation, until the person changes it in its composer. */
export interface ChatDefaults {
  mode: ChatMode;
  /** One of CHAT_EFFORT_CHOICES. */
  thinking: string;
  /** Tokens for one reply; 0 = no limit. */
  thinkingBudget: number;
}

export const CHAT_MODE_CHOICES: ChatMode[] = ['chat', 'manual', 'plan', 'bypass'];
export const CHAT_EFFORT_CHOICES = ['Off', 'Low', 'Medium', 'High', 'Max'];
export const CHAT_BUDGET_CHOICES: number[] = [0, 2048, 8192, 32768];

export const CHAT_DEFAULTS: ChatDefaults = { mode: 'manual', thinking: 'Medium', thinkingBudget: 0 };

/** Only what the composer can offer: any other stored value would show a choice that does nothing. */
function validChatDefaults(value: unknown): ChatDefaults {
  const raw = (value ?? {}) as Partial<ChatDefaults>;
  const budget = Number(raw.thinkingBudget);
  return {
    mode: CHAT_MODE_CHOICES.includes(raw.mode as ChatMode) ? raw.mode as ChatMode : CHAT_DEFAULTS.mode,
    thinking: CHAT_EFFORT_CHOICES.includes(raw.thinking as string) ? raw.thinking as string : CHAT_DEFAULTS.thinking,
    thinkingBudget: CHAT_BUDGET_CHOICES.includes(budget) ? budget : CHAT_DEFAULTS.thinkingBudget,
  };
}

const PREFS_DEFAULTS: Prefs = {
  language: 'en',
  fontFamily: '',
  theme: 'system',
  contrast: 'standard',
  rail: false,
  focus: false,
  contentFontSize: DEFAULT_CONTENT_FS,
  density: 'comfortable',
  replyWidth: 'comfortable',
  motion: 'system',
  transparency: 'translucent',
  uiScale: DEFAULT_UI_SCALE,
  electricityPrice: 0,
  electricityCurrency: '',
  doneSound: false,
  approvalNotify: false,
  numberQuotes: false,
  autoUpdateCheck: false,
  lastAutoUpdateCheckAt: 0,
  autoChatTitle: false,
  whileBusy: 'wait',
  chatDefaults: CHAT_DEFAULTS,
};

const chatOf = (id: string | null | undefined) => state.sessions.find(s => s.id === id);
const rowOf = (id: string, messageId: string) => chatOf(id)?.messages.find(m => m.id === messageId);
const messageOf = (error: unknown) => error instanceof Error ? error.message : undefined;
export const errorText = (error: unknown) => messageOf(error) ?? String(error);
export const plainError = (error: unknown) => plainFailureText(errorText(error)).message;
/** A timer that does not hold up the end of a test. */
function later(ms: number, run: () => void) { const timer = setTimeout(run, ms); (timer as unknown as { unref?: () => void }).unref?.(); }
/** An empty list takes the chat out. */
function withList<T>(all: Record<string, T[]>, id: string, list: T[]) {
  const next = { ...all };
  if (list.length) next[id] = list; else delete next[id];
  return next;
}

const isoNow = () => new Date().toISOString();
function uid(prefix = 'id'): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
}

/** Looked up at each call: there may be no localStorage when this file is loaded. */
const browserStorage: StorageLike = {
  getItem: key => localStorage.getItem(key),
  setItem: (key, value) => localStorage.setItem(key, value),
  removeItem: key => localStorage.removeItem(key),
  key: index => localStorage.key(index),
  get length() { return localStorage.length; },
};
/** A reply that was streaming when the page went away is marked interrupted. */
function fixSession(raw: Session): Session {
  const session = repairSession(raw);   // a damaged or older file must never take the page down
  return {
    ...session,
    ...(session.showcase && !session.showcaseAgentStates ? {agents:SHOWCASE_AGENTS,showcaseAgentStates:true}:{}),
    messages: (session.messages ?? []).map(message => message.streaming ? {
      ...message,
      streaming: false,
      ...(message.stopAsked ? { stopped: true } : { interrupted: true, error: message.error ?? 'Response interrupted. Ask again to retry; the partial answer is kept.' }),
    } : message),
  };
}

/** Before the host has answered: none once the browser's chats were handed to the host, else the browser's old copy, which is only ever read. */
function loadSessions(): Session[] {
  try {
    if (browserStorage.getItem(HOST_FLAG_KEY) === '1') return [];
    return readBrowserSessions(browserStorage).sessions.map(fixSession);
  } catch {
    return [];
  }
}

function loadPrefs(): Prefs {
  for (const key of [PREFS_KEY, PREFS_KEY_V1]) {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) continue;
      const parsed = JSON.parse(raw) as Partial<Prefs>;
      return {
        ...PREFS_DEFAULTS,
        ...parsed,
        language: validLanguage(parsed.language) ? parsed.language : 'en',
        fontFamily: typeof parsed.fontFamily === 'string' ? parsed.fontFamily.slice(0,128).replace(/[\x00-\x1f]/g,'') : '',
        ...savedSizes(parsed, CONTENT_FS_MIN, CONTENT_FS_MAX),
        sizeDefaults: SIZE_DEFAULTS_VERSION,
        electricityPrice: validPrice(Number(parsed.electricityPrice)),
        electricityCurrency: currencyCode(parsed.electricityCurrency),
        doneSound: parsed.doneSound === true,
        approvalNotify: parsed.approvalNotify === true,
        numberQuotes: parsed.numberQuotes === true,
        hideFailedTools: typeof parsed.hideFailedTools === 'boolean' ? parsed.hideFailedTools : undefined,
        autoUpdateCheck: parsed.autoUpdateCheck === true,
        lastAutoUpdateCheckAt: Number.isFinite(Number(parsed.lastAutoUpdateCheckAt)) ? Number(parsed.lastAutoUpdateCheckAt) : 0,
        autoChatTitle: parsed.autoChatTitle === true,
        whileBusy: validWhileBusy(parsed.whileBusy) ? parsed.whileBusy : 'wait',
        replyWidth: validReplyWidth(parsed.replyWidth),
        chatDefaults: validChatDefaults(parsed.chatDefaults),
        transparency: linuxTransparency(parsed.transparency === 'opaque' ? 'opaque' : 'translucent'),
      };
    } catch {
      /* the next key */
    }
  }
  // A first start opens in the language of the computer.
  const tags = typeof navigator === 'undefined' ? [] : navigator.languages?.length ? navigator.languages : [navigator.language];
  return { ...PREFS_DEFAULTS, language: detectLanguage(tags) ?? 'en', transparency: linuxTransparency(PREFS_DEFAULTS.transparency) };
}
const validPrice = (price: number) => price > 0 && price < 1000 ? price : 0;
const currencyCode = (code: unknown) => typeof code === 'string' && /^[A-Za-z]{3}$/.test(code) ? code.toUpperCase() : '';

/** Linux: the glass blur is off until the person chooses Translucent (linux-glass.ts). */
function linuxTransparency(saved: 'translucent' | 'opaque'): 'translucent' | 'opaque' {
  try { return effectiveTransparency(saved, isLinuxDesktop(typeof navigator === 'undefined' ? '' : navigator.userAgent), localStorage.getItem(TRANSPARENCY_CHOSEN_KEY) === '1'); }
  catch { return saved; }
}

const prefs = loadPrefs();
// For the very first draw, before the host answers (main.tsx waits for the strings).
void setTranslationLanguage(prefs.language);

/** So that each approval question is announced once. */
let lastApprovalNotice = '';

let state: AppState = {
  ...prefs,
  configDraft: (() => { try { return sessionStorage.getItem('strata.config-draft.v1'); } catch { return null; } })(),
  navOpen: false,
  ready: false,
  historyLoading: false,
  historyFailures: [],
  historyOffline: false,
  chatVersions: [],
  reviewChatId: null,
  connection: 'connecting',
  hideFailedTools: prefs.hideFailedTools ?? HIDE_FAILED_TOOLS_BY_DEFAULT,
  parked: {},
  quotes: {},
  agentAsks: {},
  paletteOpen: false,
  shortcutsOpen: false,
  settingsSection: 'General',
  hardware: null,
  library: null,
  imageModels: null,
  runtime: null,
  providers: null,
  providersLoading: false,
  remoteModel: null,
  engine: null,
  serving: null,
  servingAt: 0,
  servingStale: false,
  monitor: null,
  setup: null,
  skills: [],
  skillsStatus: 'loading',
  files: [],
  workspacePath: '',
  workspaces: [],
  activeWorkspace: null,
  modelHelpOpen: false,
  engineReviewOpen: false,
  sessions: loadSessions(),
  sessionSave: null,
  unsentFailures: new Map(),
  damagedChats: [],
  newerChats: [],
  activeSession: null,
  openingChat: null,
  streaming: false,
  liveChats: 0,
  localLiveChats: 0,
  toasts: [],
  actionError: null,
  busy: {},
};

const listeners = new Set<() => void>();

/** `agent`: the host runs it as an agent turn. */
interface LiveTurn {
  abort: AbortController; agent: boolean; remote?: boolean; requestId?: string; follower?: boolean;
  context?: string; stopping?: boolean; uncertain?: boolean; modeChanging?: boolean; stopAnswer?: Promise<void>;
  /** A Time-skip run that another window started: that one may be open and save it. */
  looks?: boolean;
  pendingQuestionAt?: number;
  releaseWakes?: (reply?: ChatMessage) => void;
}
const liveTurns = new Map<string, LiveTurn>();
/** The newest word about the mode of a chat, with its number. `open`: a pick made here that waits for the host; `words`: the toast that says so. `host`: what the host named last. */
interface ModeTalk { n: number; open: boolean; mode?: ChatMode; host?: ChatMode; words?: string }
const modeTalks = new Map<string, ModeTalk>();
const modeTalk = (id: string) => modeTalks.get(id) ?? modeTalks.set(id, { n: 0, open: false }).get(id)!;
/** Such a toast stays until each chat that waits behind it has its answer. */
const waitsBehind = (toast: string) => [...modeTalks.values()].some(t => t.words === toast);
/** A pick is sent again after `again`, then longer each time up to `most`; the person is told after `warn`. */
export const modeWaits = { again: 1000, most: 15_000, warn: 1000 };
/** Another window waits this long (and up to a third more) for the owner's copy of a cut answer before it saves its own. */
export const cutAnswer = { waitMs: 45_000 };

function set(patch: Partial<AppState> | ((s: AppState) => Partial<AppState>)) {
  const before = state.activeSession;
  const next = typeof patch === 'function' ? patch(state) : patch;
  state = { ...state, ...next, ...('activeSession' in next ? { openingChat: null } : {}) };
  // Opening another chat shows that chat's model choice and whether that chat is mid-turn.
  if (state.activeSession !== before) {
    // Coming back to a chat is no permission to send its drafts. What the host gave back is no draft: it goes on waiting for the end of the reply.
    const parked = before && state.parked[before] ? withList(state.parked, before, state.parked[before].filter(m => !isDraft(m.id))) : state.parked;
    // With no chat open (the open one went to Trash) the model in use stays for the next chat.
    const chosen = state.activeSession ? chatOf(state.activeSession)?.preferences?.remoteModel ?? null : state.remoteModel;
    state = { ...state, parked, remoteModel: 'remoteModel' in next ? state.remoteModel : chosen, streaming: !!state.activeSession && liveTurns.has(state.activeSession) };
  }
  for (const l of listeners) l();
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function getState(): AppState {
  return state;
}

export function setConfigDraft(configDraft: string | null) {
  set({ configDraft });
  try {
    if (configDraft === null) sessionStorage.removeItem('strata.config-draft.v1');
    else sessionStorage.setItem('strata.config-draft.v1', configDraft);
  } catch { /* the draft is still in the state */ }
}

export function setNavOpen(navOpen: boolean) { set({ navOpen }); }
export function setSettingsSection(settingsSection: AppState['settingsSection']) { set({ settingsSection }); }

/** For the open chat; null: the local model. */
export function selectRemoteModel(remoteModel: RemoteModelSelection | null) {
  if (state.streaming) return;
  if (remoteModel && !state.providers?.connections.some(c => c.id === remoteModel.connectionId && c.models.some(m => m.id === remoteModel.modelId))) return;
  set({ remoteModel });
  const id = state.activeSession;
  if (id) patchSession(id, s => ({ ...s, preferences: { ...s.preferences, remoteModel } }));
  try { localStorage.removeItem('strata.remote-model.v1'); } catch { /* the old choice for all chats */ }
}
/** A chat whose API model was removed keeps its choice: the next send says that it is gone, and the local model does not answer quietly. */
function applyProviders(providers: ModelProviders) { set({ providers }); }
/** An answer that comes late must not replace a later edit or event. */
export async function refreshModelProviders() {
  if (state.providersLoading) return;
  const previous = state.providers;
  set({ providersLoading: true });
  try {
    const snapshot = await getWithRetry<ModelProviders>('/api/model-providers');
    if (state.providers === previous && Array.isArray(snapshot?.catalog) && Array.isArray(snapshot.connections) &&
        snapshot.connections.every(c => Array.isArray(c?.models))) applyProviders(snapshot);
  } catch { /* the list stays; the connections view offers Retry */ }
  finally { set({ providersLoading: false }); }
}
export async function saveModelConnection(draft: ModelConnectionDraft) {
  applyProviders(await api.post<ModelProviders>('/api/model-providers', draft));
}
export async function removeModelConnection(id: string) {
  applyProviders(await api.del<ModelProviders>(`/api/model-providers/${encodeURIComponent(id)}`));
}

function libraryResponse(data: ModelLibrary): ModelLibrary {
  if (!data || !Array.isArray(data.variants)) throw new Error('The engine returned an incomplete model list. Retry the operation.');
  return data;
}

/** By hand, when the stream stopped. A newer event always wins the race. */
export async function refreshMonitor(read: () => Promise<MonitorState>) {
  const previous = state.monitor;
  const monitor = await read();
  if (state.monitor === previous && Array.isArray(monitor?.history)) set({ monitor });
}

export function lifecycleStatus(s = state) {
  const localStreaming = s.localLiveChats > 0 || (!!s.streaming && !s.remoteModel);
  return lifecyclePolicy({ connected: s.connection === 'live', streaming: localStreaming, stats: s.serving?.stats, busy: s.busy });
}
/** The lifecycle status without subscribing to the whole store: such a screen must not redraw on every monitor tick. */
export function useLifecycle() {
  const connected = useStore(s => s.connection === 'live');
  const streaming = useStore(s => s.localLiveChats > 0 || (!!s.streaming && !s.remoteModel));
  const stats = useStore(s => s.serving?.stats);
  const busy = useStore(s => s.busy);
  return lifecyclePolicy({ connected, streaming, stats, busy });
}
export function lifecycleAvailable(): boolean {
  const result = lifecycleStatus();
  if (!result.allowed) pushToast('warn', 'Model change unavailable', result.reason);
  return result.allowed;
}

export function useStore<T>(selector: (s: AppState) => T): T {
  const read = () => selector(state);
  return useSyncExternalStore(subscribe, read, read);
}

/* ------------------------------------------------------------------ toasts */

/** The clocks that take toasts away. */
const toastTimers = new Map<string, ReturnType<typeof setTimeout>>();
const startToast = (id: string) => { toastTimers.set(id, setTimeout(() => dismissToast(id), 5200)); };

export function pushToast(tone: Toast['tone'], title: string, body?: string, action?: Toast['action']): string {
  const existing = !action
    ? state.toasts.find((t) => !t.leaving && t.tone === tone && t.title === title && (t.body ?? '') === (body ?? '') && !t.action)
    : undefined;
  if (existing) {
    holdToast(existing.id);
    startToast(existing.id);
    return existing.id;
  }
  const id = uid('toast');
  // A toast with a button outlives a burst of notices.
  const next = [...state.toasts, { id, tone, title, body, ...(action ? { action } : {}) }];
  if (next.length > 3) {
    const gone = state.toasts.find(t => t.leaving || (!t.action && !waitsBehind(t.id))) ?? state.toasts.find(t => !t.action) ?? state.toasts.find(t => t.id !== saveToast)!;
    next.splice(next.indexOf(gone), 1);
    holdToast(gone.id);
  }
  set({ toasts: next });
  if (!action || action.temporary) startToast(id);
  return id;
}

export function holdToast(id: string) {
  clearTimeout(toastTimers.get(id));
  toastTimers.delete(id);
}

/** The full time again: half a second is not enough to act on. */
export function releaseToast(id: string) {
  if (toastTimers.has(id) || waitsBehind(id)) return;
  if (!state.toasts.some((t) => t.id === id && !t.leaving && (!t.action || t.action.temporary))) return;
  startToast(id);
}

export function dismissToast(id: string) {
  holdToast(id);
  set((s) => ({ toasts: s.toasts.map((x) => (x.id === id ? { ...x, leaving: true } : x)) }));
  setTimeout(() => set((s) => ({ toasts: s.toasts.filter((x) => x.id !== id) })), 340);
}

/* ------------------------------------------------------------------- prefs */

/** Everything lies on <html> as attributes and custom properties: CSS draws it, no screen is rendered. */
function applyPrefs() {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  void setTranslationLanguage(state.language);
  root.lang = state.language === 'zh' ? 'zh-CN' : state.language;
  root.dir = state.language === 'he' ? 'rtl' : 'ltr';
  const style = (name: string, value: string) => { if (value) root.style.setProperty(name, value); else root.style.removeProperty(name); };
  const mark = (name: string, value: string | false) => { if (value) root.dataset[name] = value; else delete root.dataset[name]; };
  style('--st-font', state.fontFamily && `${JSON.stringify(state.fontFamily)},system-ui,-apple-system,"Segoe UI",sans-serif`);
  style('--st-reading-font', state.fontFamily && 'var(--st-font)');
  root.dataset.theme = state.theme === 'system' ? (typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light') : state.theme;
  document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')?.setAttribute('content', root.dataset.theme === 'dark' ? '#0e1113' : '#f9fafb');
  root.dataset.contrast = state.contrast;
  root.dataset.density = state.density;
  root.dataset.measure = state.replyWidth;
  root.style.setProperty('--st-content-fs', `${state.contentFontSize}px`);
  // The whole page is scaled. The token stays at 1, so that nothing is scaled twice.
  root.style.setProperty('--st-ui-scale', '1');
  root.style.setProperty('zoom', state.uiScale === 1 ? '' : String(state.uiScale));
  mark('motion', state.motion !== 'system' && state.motion);
  mark('focus', state.focus && 'true');
  mark('transparency', state.transparency === 'opaque' && 'opaque');
}

/** Saved over what is saved now: this window may be older than a choice made in another one. */
function savePrefs(patch: Partial<Prefs>) {
  set(patch);
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify({ ...loadPrefs(), ...patch }));
  } catch {
    /* a full quota must not break the UI */
  }
  applyPrefs();
}

export function setTheme(theme: 'dark' | 'light' | 'system') { savePrefs({ theme }); }
export function toggleRail() { savePrefs({ rail: !state.rail }); }
/** The first use of a language waits for its file, then everything switches together. The last pick wins. */
let languageRequest=0;
export function setLanguage(language:Language){
  if(!validLanguage(language))return;
  const request=++languageRequest;
  const apply=()=>{if(request!==languageRequest)return;setTranslationLanguage(language);savePrefs({language});rememberShellLanguage(language);};
  if(catalogLoaded(language))apply();else void loadCatalog(language).then(apply);
}
let shellAnnounced = false;
/** For the tray menu of the desktop shell, which reads it from a small file of the host. */
function rememberShellLanguage(language:Language){api.post('/api/shell/prefs',{language}).catch(()=>undefined);}
/** Another port than wanted: the window preferences saved on that one are not here. */
async function announcePortNotice(){
  try{
    const {portNotice}=await api.get<{portNotice:{wanted:number;used:number;terminal?:boolean;reserved?:boolean}|null}>('/api/shell');
    if(!portNotice)return;
    const ports=[portNotice.wanted,portNotice.used];
    /* A model started from the Terminal holds the port: the page there needs its own key. */
    if(portNotice.terminal)pushToast('warn',tr('A model is already running from the Terminal'),tr('A model started with strata launch is using port {0}, so Strata opened on port {1} instead. The Terminal’s page on port {0} asks for its own API key, and this app does not use that page. To load a model here, stop the Terminal’s one first (strata launch --stop). Your chats stay on disk; only window preferences depend on the port.',ports));
    /* The system keeps it back. The port Strata took is remembered for the next start. */
    else if(portNotice.reserved)pushToast('warn',tr('Port {0} is reserved by the system',ports),tr('Nothing is using port {0}, but the system keeps it back; on Windows this is often WSL (mirrored networking), Hyper-V or Docker. Strata started on port {1} and will use it again next time, so your chats and settings stay in one place. To choose a port yourself, open Settings and set App port. Your chats stay on disk; only window preferences depend on the port.',ports));
    else pushToast('warn',tr('Strata could not use its port'),tr('Port {0} is used by another program, so Strata started on port {1}. Your chats stay on disk; close the other program and restart Strata to return to port {0}.',ports));
  }catch{/* a browser or an older host has no shell */}
}
/** server/atomic-file.mjs. The host says each once. */
interface FileNotice {kind?:string;file?:string;kept?:string;runs?:number;rest?:string}
function announceFile({kind,file='',kept='',runs,rest}:FileNotice){
  if(kind==='damaged'&&runs!==undefined)pushToast('warn',tr('A damaged file was set aside'),tr('{0} was damaged. Strata kept it as {1} and goes on with everything that could still be read. Unfinished goal lists that go on: {2}.',[file,kept,runs]));
  else if(kind==='damaged')pushToast('warn',tr('A damaged file was set aside'),tr(rest==='part'?'{0} could not be read. Strata kept it as {1}. It goes on with what could still be read; the rest is missing now.':rest==='again'?'{0} could not be read. Strata kept it as {1} and built it again from the list of sessions.':rest==='copy'?'{0} could not be read. Strata kept it as {1} and goes on with another copy of it.':'{0} could not be read. Strata kept it as {1} and goes on without it. What it held is missing now.',[file,kept]));
  else if(kind==='rules')pushToast('warn',tr('Your rules were changed in another version'),tr('Two versions of Strata saved different rules. The newer ones count now. The others were kept as {0}.',[kept]));
  else if(kind==='held')pushToast('warn',tr('A file is in use by another program'),tr('Strata cannot read {0} yet. Nothing is written over it. Strata reads it as soon as it is free.',[file]));
  else if(kind==='unsaved')pushToast('warn',tr('Not saved yet'),tr('Strata could not write {0}. Another program is using it, or the disk is full. Strata tries again every 2 seconds and once more when it closes.',[file]));
}
async function announceFiles(){try{for(const notice of (await api.post<{notices:FileNotice[]}>('/api/file-notices')).notices)announceFile(notice);}catch{/* an older host has none */}}
export function setFontFamily(fontFamily:string){savePrefs({fontFamily:fontFamily.trim().slice(0,128).replace(/[\x00-\x1f]/g,'')});}

export function setFocus(focus: boolean) { savePrefs({ focus }); }
export function toggleFocus() { setFocus(!state.focus); }
export function setContentFontSize(px: number) { savePrefs({ contentFontSize: Math.min(CONTENT_FS_MAX, Math.max(CONTENT_FS_MIN, Math.round(px))) }); }
export function setDensity(density: 'comfortable' | 'compact') { savePrefs({ density }); }
export function setReplyWidth(replyWidth: ReplyWidth) { savePrefs({ replyWidth: validReplyWidth(replyWidth) }); }
export function setMotion(motion: 'system' | 'full' | 'reduced') { savePrefs({ motion }); }

export function setTransparency(transparency: 'translucent' | 'opaque') {
  try { localStorage.setItem(TRANSPARENCY_CHOSEN_KEY, '1'); } catch { /* the choice still applies this run */ }
  savePrefs({ transparency });
}

/** 0 turns the cost line off. */
export function setElectricity(price: number, currency: string) {
  savePrefs({ electricityPrice: Math.round(validPrice(price) * 10000) / 10000, electricityCurrency: currencyCode(currency) });
}

export function setWhileBusy(whileBusy: WhileBusy) { if (validWhileBusy(whileBusy)) savePrefs({ whileBusy }); }

function deliveryContext(owner?: Session) {
  const engine = nativeState(), instance = engine?.instances.find(i => i.id === engine.defaultId);
  const workspace = workspaceIdForSession(state.workspaces, owner) ?? state.activeWorkspace, path = state.workspaces.find(w => w.id === workspace)?.path;
  return JSON.stringify([owner?.id, workspace, path, effectiveFolder(owner?.id) ?? path, owner?.preferences ?? state.chatDefaults, state.remoteModel,
    instance?.id, instance?.model, state.library?.loaded ?? state.library?.current]);
}

/** Parked by this window. The other ones were given back by the host, behind a goal. */
const isDraft = (id: string) => id.startsWith('park_');

/** What the host gave back and nobody could send goes out when its chat is open (sendLater). null: nothing does any more, it is being sent or the person stopped the chat. */
function markLater(sessionId: string, ids: string[] | null) {
  const changes = (m: WaitingInput) => ids ? !m.later && !isDraft(m.id) && ids.includes(m.id) : !!m.later;
  if (chatOf(sessionId)?.waitingInputs?.some(changes))
    patchSession(sessionId, s => ({ ...s, waitingInputs: s.waitingInputs?.map(m => changes(m) ? { ...m, later: ids ? true : undefined } : m) }), false);
}

function enqueueWaiting(sessionId: string, input: WaitingInput) {
  const list = state.parked[sessionId] ?? [];
  if (list.some(item => item.id === input.id)) return;
  set({ parked: withList(state.parked, sessionId, [...list, input]) });
}

/** The host did not take the words into the running turn: they wait here for its end. A refusal for an older turn is kept too, but the new turn must not send it.
 * False: another window answers, and its copy of the chat would replace these words. They stay in the box. */
export function parkMessage(sessionId: string, text: string, requestId?: string): boolean {
  const owner = chatOf(sessionId);
  if (!text.trim() || !owner || owner.summary || owner.trashedAt || answeredElsewhere(sessionId)) return false;
  const input = { id: uid('park'), text: text.trim() };
  rememberWaitingInput(sessionId, input);
  // They go out only with the model, folder and mode of the first of them.
  const turn = liveTurns.get(sessionId), context = deliveryContext(owner);
  if (turn && requestId && turn.requestId === requestId && !turn.stopping && !turn.follower &&
      state.activeSession === sessionId && !state.openingChat && (!state.parked[sessionId] || turn.context === context)) {
    turn.context = context;
    enqueueWaiting(sessionId, input);
  } else if (!turn && state.activeSession === sessionId && endedWell(owner.messages.at(-1), requestId)) {   // it ended while the host was asked: they go out like words that are sent now
    enqueueWaiting(sessionId, input);
    sendParked(sessionId);
  }
  return true;
}

/** What waits behind this reply may go out. A step that failed is daily work. */
const endedWell = (reply: ChatMessage | undefined, requestId?: string) => !!reply && !!requestId && reply.requestId === requestId && !reply.streaming &&
  !reply.interrupted && !reply.error && !reply.stopped && reply.goalEnd !== 'paused' && !reply.tools?.some(t => t.state === 'denied');

/** Not sent yet, and this window knows. What waits in the host has rows of its own. */
export const parkedHere = (sessionId: string, input: WaitingInput) => isDraft(input.id) && !liveTurns.get(sessionId)?.follower;

function pauseWaiting(sessionId: string) {
  if (state.parked[sessionId]) set({ parked: withList(state.parked, sessionId, []) });
}

// Stored with the chat, so that a restart can offer the words without sending anything.
function rememberWaitingInput(sessionId: string, input: WaitingInput) {
  patchSession(sessionId, s => {
    const existing = s.waitingInputs?.find(m => m.id === input.id);
    if (!existing) return { ...s, waitingInputs: [...(s.waitingInputs ?? []), input] };
    // An ordered receipt wins over an answer of HTTP.
    if (!existing.uncertain || input.uncertain || existing.text !== input.text) return s;
    return { ...s, waitingInputs: s.waitingInputs!.map(m => m === existing ? input : m) };
  }, false);
}

function withoutWaitingInput(session: Session, id?: string): Session {
  if (!id || !session.waitingInputs?.some(m => m.id === id)) return session;
  const rest = session.waitingInputs.filter(m => m.id !== id);
  return { ...session, waitingInputs: rest.length ? rest : undefined };
}

export function forgetWaitingInput(sessionId: string, id: string) { patchSession(sessionId, s => withoutWaitingInput(s, id), false); }

/** The same engine and request, with new numbers. */
function continuedReply(reply: ChatMessage | undefined, id: string, at: string): ChatMessage {
  const { requestId, model, remoteModel, quant, contextMax, demo, agentTurn } = reply ?? {};
  return { id, role: 'assistant', content: '', at, streaming: true, requestId, model, remoteModel, quant, contextMax, demo, agentTurn };
}

// A local demo proposal is not a pending action on the host. A command that goes on in the background is none of this reply either.
const unfinishedTool = (t: ToolCall) => !t.superseded && !t.background && (t.state === 'running' || (t.live && t.state === 'proposed'));

/** Names of files and tools, for an agent that starts without that work in its memory (a branch, Edit, Retry, a lost session). A plain model never gets it.
 *  `interrupted`: the app ended in the middle of it. */
function workDone(m: ChatMessage) {
  if (!m.agentTurn) return {};
  const tools = new Map((m.tools ?? []).map(t => [t.name, { name: t.name, state: t.state }]));
  const agentTools = [...(m.deliverables ?? []).map(f => ({ name: f.status, preview: f.path, state: 'done' })), ...tools.values()];
  return { ...(agentTools.length ? { agentTools } : {}), ...(m.interrupted ? { interrupted: true } : {}) };
}

/** Read by the model. It stands first: long messages are cut at their end. */
const STOPPED_NOTE = '[The person stopped this message. Do not carry it out unless they ask again.]\n';
/** What was said, as the model reads it, the newest `most` messages. In place of the app's line under a Time-skip run stands what became of it. A message that never left is not part of it. */
function talkOf(session: Session | undefined, most = Infinity): ChatMessage[] {
  const all = session?.messages ?? [], rows: ChatMessage[] = [];
  for (let i = all.length - 1; i >= 0 && rows.length < most; i--) {
    const m = all[i], run = m.timeSkipId && session?.timeSkips?.find(r => r.id === m.timeSkipId);
    if (m.unsent || all[i + 1]?.unsent || m.local || (m.timeSkipId && !(run && run.job)) || (m.role !== 'user' && m.role !== 'assistant')
      || !(/\S/.test(m.content) || m.photos?.length || 'agentTools' in workDone(m))) continue;
    const note = m.role === 'user' && (all[i + 1]?.stopped || all[i + 1]?.stopAsked) ? STOPPED_NOTE : '';
    rows.push({ ...m, ...(note && m.promptOffset ? { promptOffset: m.promptOffset + note.length } : {}), content: m.role === 'user' ? note + m.content
      : run ? `[Time-skip worked on this in copies of the folder. ${run.retainedVersion ? `The person kept version ${run.retainedVersion === 'original' ? 'A' : 'B'}: it is in the folder.` : 'Nothing of it is in the folder.'}]` : modelWords(m) });
  }
  return rows.reverse();
}
const earlierTalk = (session: Session | undefined) => talkOf(session, 40);

/** The activity lines stay when only the end of the text changes. */
function withText(reply: ChatMessage, content: string): ChatMessage {
  const had = reply.content, last = reply.blocks?.at(-1);
  let same = 0;
  while (same < had.length && had[same] === content[same]) same++;
  const gone = had.length - same;
  let blocks = !gone ? reply.blocks : last?.kind === 'text' && last.text.length >= gone
    ? [...reply.blocks!.slice(0, -1), { ...last, text: last.text.slice(0, last.text.length - gone) }] : undefined;
  if (blocks && content.length > same) blocks = appendText(blocks, content.slice(same));
  return { ...reply, content, blocks };
}

/** The host's text against ours. A checkpoint may lag: only a live host corrects text that differs, and a shorter prefix is always an old one.
 * `replace`: a connection broke and the answer began anew. `lost`: so many characters of our end are void then; without it (a page that comes back) the
 * host's text counts. A checkpoint takes the place of the lost text, unless ours is further on. */
function catchUpText(reply: ChatMessage, content: string, reasoning: string, checkpoint: boolean, replace = false, lost?: number) {
  const said = tidyAnswer(content), had = reply.content;
  if (replace && !checkpoint) {
    const left = had.length - (lost ?? 0);   // a tag of the lost half that is not shown was counted too: never cut into the text before it
    const kept = lost === undefined || (left < said.length && had.startsWith(said)) ? said : had.slice(0, Math.max(0, left));
    return { ...withText(reply, kept), reasoning: reasoning || undefined, drafts: undefined };
  }
  let next = had.startsWith(said) || (checkpoint && !replace && !said.startsWith(had)) ? reply : withText(reply, said);
  const thought = reply.reasoning ?? '';
  if (reasoning && reasoning.length >= thought.length && (!checkpoint || reasoning.startsWith(thought))) {
    next = { ...next, reasoning };
  }
  return next;
}

/** One request can have several replies, with messages of the person between them: only its contiguous end is brought up to date. */
function catchUpTurn(rows: ChatMessage[], replyId: string, requestId: string, frame: Record<string, unknown>, replayed: Set<string>) {
  const last = rows.length - 1;
  if (rows[last]?.id !== replyId || rows[last].requestId !== requestId || rows[last].role !== 'assistant') return rows;
  let first = last;
  while (first >= 2 && rows[first - 1].role === 'user' && rows[first - 2].role === 'assistant' && rows[first - 2].requestId === requestId) first -= 2;
  const content = typeof frame.content === 'string' ? frame.content : '';
  const reasoning = typeof frame.reasoning === 'string' ? frame.reasoning : '';
  const checkpoint = frame.checkpoint === true, replace = frame.replace === true;
  const lost = replace && Number.isSafeInteger(frame.lost) ? Number(frame.lost) : undefined;
  if (checkpoint && (typeof frame.content !== 'string' ||
      (frame.reasoning !== undefined && typeof frame.reasoning !== 'string') ||
      (frame.followUps !== undefined && !Array.isArray(frame.followUps)))) return rows;
  // A journal can extend each saved prefix, but it cannot correct it. Reject
  // the entire snapshot before changing the transcript or retiring any input.
  const compatible = (reply: ChatMessage, text: string, thought: string) =>
    tidyAnswer(text).startsWith(reply.content) && thought.startsWith(reply.reasoning ?? '');
  const messages = rows.slice();
  if (!Array.isArray(frame.followUps) || !frame.followUps.length) {
    if (checkpoint && !replace && (first !== last || !compatible(rows[last], content, reasoning))) return rows;
    // An older host sends the whole answer without split points: the replies that are saved already are taken off its front.
    const tail = (field: 'content' | 'reasoning', text: string) => {
      let earlier = '';
      for (let i = first; i < last; i += 2) earlier += rows[i][field] ?? '';
      if (text.startsWith(earlier)) return text.slice(earlier.length);
      if (earlier.startsWith(text)) return '';
      const current = rows[last][field];
      return current && text.startsWith(current) ? text : '';
    };
    messages[last] = catchUpText(rows[last], tail('content', tidyAnswer(content)), tail('reasoning', reasoning), checkpoint, replace, lost);
    return messages;
  }
  // Offsets count in UTF-16. A queued message may have another id, given by the page.
  const ids = new Set(rows.map(m => m.id));
  let index = first, start = 0, thoughtStart = 0;
  for (const point of frame.followUps) {
    if (!point || typeof point.id !== 'string' || !point.id || typeof point.text !== 'string' || typeof point.at !== 'string' ||
        !Number.isSafeInteger(point.offset) || point.offset < start || point.offset > content.length ||
        !Number.isSafeInteger(point.reasoningOffset) || point.reasoningOffset < thoughtStart || point.reasoningOffset > reasoning.length) return rows;
    const existing = rows[index + 1];
    if ((existing && existing.content !== point.text) || (existing?.id !== point.id && ids.has(point.id))) return rows;
    ids.add(point.id);
    const text = content.slice(start, point.offset), thought = reasoning.slice(thoughtStart, point.reasoningOffset);
    if (checkpoint && !replace && !compatible(messages[index], text, thought)) return rows;
    // After a break the host's text of this ended reply is whole and replaces ours, which may hold the lost half.
    const reply = catchUpText(messages[index], text, thought, !replace, replace);
    messages[index] = { ...reply, streaming: false };
    if (!existing) {
      // The same id in every window that recovers this message.
      const continuation = continuedReply(reply, 'm_after_' + point.id, point.at);
      if (ids.has(continuation.id)) return rows;
      messages.push({ id: point.id, role: 'user', content: point.text, at: point.at }, continuation);
      ids.add(continuation.id);
    }
    index += 2;
    start = point.offset;
    thoughtStart = point.reasoningOffset;
  }
  if (index < last) return rows;  // A stale snapshot predates a follow-up already on disk.
  if (checkpoint && !replace && !compatible(messages[index], content.slice(start), reasoning.slice(thoughtStart))) return rows;
  for (const point of frame.followUps) replayed.add(point.id);
  messages[index] = catchUpText(messages[index], content.slice(start), reasoning.slice(thoughtStart), checkpoint, replace, lost);
  return messages;
}

/** A message into the running turn: the reply so far, the message, then a new reply for the text that follows. */
function recordAgentFollowUp(sessionId: string, value: { id?: unknown; text?: unknown; at?: unknown } | null | undefined, replyId: string): string | null {
  const { id, text, at } = value ?? {};
  if (typeof id !== 'string' || typeof text !== 'string' || typeof at !== 'string') return null;
  const continuationId = uid('m');
  let recorded = false;
  patchSession(sessionId, session => {
    if (session.messages.some(existing => existing.id === id)) return session;
    const quotes = takeQuoteSources(text), next: ChatMessage = { id, role: 'user', content: text, at, ...(quotes ? { quotes } : {}) };
    const replyIndex = session.messages.findIndex(existing => existing.id === replyId);
    if (replyIndex < 0) return { ...session, updatedAt: isoNow(), messages: [...session.messages, next] };
    const reply = session.messages[replyIndex];
    recorded = true;
    return { ...withoutWaitingInput(session, id), updatedAt: isoNow(), messages: [...session.messages.slice(0, replyIndex), { ...reply, streaming: false }, next, continuedReply(reply, continuationId, at), ...session.messages.slice(replyIndex + 1)] };
  });
  return recorded ? continuationId : null;
}

// The receipt can beat its frame, or be all that is left after a lost connection. The row comes with the frame.
export function rememberReceipt(sessionId: string, value: unknown) {
  const answer = value as { command?: string; text?: string; said?: AppLine[] } | undefined;
  if (answer?.command) { if (answer.text) addNote(sessionId, sayLines(answer.text, answer.said)); return; }
  const receipt = value as Partial<WaitingInput> | undefined;
  if (!receipt || typeof receipt.id !== 'string' || typeof receipt.text !== 'string') return;
  const session = chatOf(sessionId);
  if (!session || session.trashedAt || session.summary || session.messages.some(m => m.id === receipt.id)) return;
  rememberWaitingInput(sessionId, { id: receipt.id, text: receipt.text, uncertain: true });
}

/** False: the host did not take them, and they can go as an ordinary message. */
export async function steerMessage(sessionId: string, message: string, requestId = liveTurns.get(sessionId)?.requestId): Promise<boolean> {
  try {
    if (!requestId || requestId !== liveTurns.get(sessionId)?.requestId) return false;
    const receipt = await api.post<{message?: unknown; command?: string}>('/api/chat/steer', { sessionId, message, requestId });
    rememberReceipt(sessionId, receipt?.command ? receipt : receipt?.message);
    return true;
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) return false;
    throw error;
  }
}
function setAsks(sessionId: string, list: AgentAsk[]) { set({ agentAsks: withList(state.agentAsks, sessionId, list) }); }
export function addAgentAsk(sessionId: string, frame: { callId?: unknown; questions?: unknown; agentName?: unknown }) {
  const ask = readAsk(frame);
  if (!ask) return;
  // Nobody is there during a /loop: skipped at once.
  if (loopScheduler.answering(sessionId)) { void answerAgentAsk(sessionId, ask.callId, null).catch(() => {}); return; }
  const had = state.agentAsks[sessionId] ?? [], rest = had.filter(a => a.callId !== ask.callId);
  setAsks(sessionId, [...rest, ask]);
  if (rest.length === had.length) void questionAsked(state.approvalNotify);   // once for each question
}
export function removeAgentAsk(sessionId: string, callId?: string) {
  const rest = callId === undefined ? [] : (state.agentAsks[sessionId] ?? []).filter(a => a.callId !== callId);
  if ((state.agentAsks[sessionId]?.length ?? 0) !== rest.length) setAsks(sessionId, rest);
}
/** answers null: a skip. An error is said by the card; after 409 (answered already, or the assistant moved on) the card goes. */
export async function answerAgentAsk(sessionId: string, callId: string, answers: AgentAnswer[] | null) {
  const turn = liveTurns.get(sessionId);
  const close = () => { if (turn === liveTurns.get(sessionId)) removeAgentAsk(sessionId, callId); };
  try {
    await api.post('/api/chat/answer', { sessionId, callId, ...(turn?.requestId ? { requestId: turn.requestId } : {}), ...(answers ? { answers } : { skip: true }) });
    close();
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) {
      close();
      pushToast('info', 'Question closed', error.message || 'That question was already answered, or the assistant moved on.');
      return;
    }
    throw error;
  }
}

export function addQuote(sessionId: string, text: string, messageId: string, role: 'user' | 'assistant') {
  const list = state.quotes[sessionId] ?? [];
  const next = addToQuotes(list, { text, messageId, role });
  if (next.length !== list.length) set({ quotes: { ...state.quotes, [sessionId]: next } });
}
export function removeQuote(sessionId: string, id: string) {
  set({ quotes: withList(state.quotes, sessionId, (state.quotes[sessionId] ?? []).filter(q => q.id !== id)) });
}
export function clearQuotes(sessionId: string) { if (state.quotes[sessionId]) set({ quotes: withList(state.quotes, sessionId, []) }); }

export function takeParked(sessionId: string, index = 0): WaitingInput | undefined {
  const list = state.parked[sessionId] ?? [];
  if (index < 0 || index >= list.length) return undefined;
  set({ parked: withList(state.parked, sessionId, list.filter((_, i) => i !== index)) });
  return list[index];
}

export function setDoneSound(doneSound: boolean) { savePrefs({ doneSound }); }
export function setApprovalNotify(approvalNotify: boolean) { savePrefs({ approvalNotify }); }
export function setNumberQuotes(numberQuotes: boolean) { savePrefs({ numberQuotes }); }
export function setHideFailedTools(hideFailedTools: boolean) { savePrefs({ hideFailedTools }); }
export function setAutoUpdateCheck(autoUpdateCheck: boolean) { savePrefs({ autoUpdateCheck }); }
export function markAutoUpdateChecked(at = Date.now()) { savePrefs({ lastAutoUpdateCheckAt: at }); }
export function setAutoChatTitle(autoChatTitle: boolean) { savePrefs({ autoChatTitle }); }

/** Existing chats keep what they have. */
export function setChatDefaults(patch: Partial<ChatDefaults>) {
  savePrefs({ chatDefaults: validChatDefaults({ ...state.chatDefaults, ...patch }) });
}

export const UI_SCALES = [0.9, 1, 1.1, 1.25, 1.5, 1.75, 2] as const;

export function setUiScale(uiScale: number) { savePrefs({ uiScale }); }

export const CONTENT_FONT_RANGE = { min: CONTENT_FS_MIN, max: CONTENT_FS_MAX };

/* -------------------------------------------------------------- workspaces */

/** null: the person closed the folder chooser. */
export async function pickWorkspace(): Promise<string | null> {
  const res = await postWithFolderFallback<{ path?: string; cancelled?: boolean }>('/api/workspaces/pick') as { path?: string };
  return res.path ?? null;
}

/** A window whose folder is gone goes on in the first one. */
function applyWorkspaces(workspaces: Workspace[]) {
  const lost = state.activeWorkspace && !workspaces.some(w => w.id === state.activeWorkspace);
  set({ workspaces, ...(lost ? { activeWorkspace: workspaces[0]?.id ?? null } : {}) });
}

export async function addWorkspace(path: string) {
  try {
    const ws = await api.post<Workspace>('/api/workspaces', { path });
    applyWorkspaces([...state.workspaces.filter(w => w.id !== ws.id), ws]);
    pushToast('success', 'Workspace added', `Strata can now read files in ${ws.name}.`);
  } catch (err) {
    pushToast('error', "Couldn't add that folder", errorText(err));
  }
}

/** Its folder is unchanged. */
export async function renameWorkspace(id: string, name: string) {
  try {
    const ws = await api.patch<Workspace>(`/api/workspaces/${id}`, { name });
    set({ workspaces: state.workspaces.map(w => (w.id === id ? { ...w, name: ws.name } : w)) });
  } catch (err) {
    pushToast('error', "Couldn't rename that workspace", errorText(err));
  }
}

export async function removeWorkspace(id: string) {
  try {
    await api.del(`/api/workspaces/${id}`);
    applyWorkspaces(state.workspaces.filter((w) => w.id !== id));
  } catch (err) {
    pushToast('error', "Couldn't remove that workspace", errorText(err));
  }
}

export const TRASH_RETENTION_MS = 7 * 24 * 60 * 60 * 1000;

export function expiredTrash(sessions: Session[], now: number, liveIds: ReadonlySet<string>) {
  return sessions.filter(s => s.trashedAt && !liveIds.has(s.id) && now - Date.parse(s.trashedAt) >= TRASH_RETENTION_MS);
}

const movingChats = new Set<string>();
let trashNotice: string | undefined;
function busyChat(id: string) {
  return liveTurns.has(id) || pendingApprovals.has(id) || loopScheduler.isRunning(id)
    || chatOf(id)?.loop?.state === 'running';
}

/** Only the window that asked saves a chat while its answer is written: a change from here would make a second version. */
function writtenElsewhere(id: string) {
  const turn = liveTurns.get(id), chat = chatOf(id);
  return turn ? !!turn.follower : !chat?.trashedAt && !!chat?.messages.at(-1)?.streaming;
}
function answeredElsewhere(id: string) {
  if (!writtenElsewhere(id)) return false;
  pushToast('warn', 'Wait for this chat to finish.');
  void takeOverTurns();   // that window may be gone: then this one gets the answer and may save
  return true;
}

export function pruneExpiredTrash(now = Date.now()) {
  if (!chatsRead || state.historyOffline) return;
  for (const s of expiredTrash(state.sessions, now, new Set(liveChatIds()))) {
    if (!movingChats.has(s.id) && !sessionWriter.dirty(s)) deleteSession(s.id);
  }
}

/** The row stays until the host has answered. */
export async function changeTrash(id: string, restore = false) {
  if (movingChats.has(id) || answeredElsewhere(id)) return false;
  movingChats.add(id);
  try {
    if (busyChat(id)) throw new Error(tr('Wait for this chat to finish.'));
    const before = chatOf(id);
    if (!before || !!before.trashedAt !== restore || !chatTransport.trash) return false;
    if (sessionWriter.dirty(before)) await flushSessions();
    if (busyChat(id) || !state.sessions.includes(before) || sessionWriter.dirty(before))
      throw new Error(tr('Some chats could not be saved'));
    const result = await chatTransport.trash(id, sessionWriter.rev(id), restore);
    if (!state.sessions.includes(before) || sessionWriter.rev(id) >= result.rev) {
      await applyChatChange(id, result.rev, false);
      return false;
    }
    const next = { ...before, trashedAt: result.trashedAt ?? undefined };
    sessionWriter.adopt(next, result.rev);
    const leaving = !restore && state.activeSession === id;
    set({ sessions: state.sessions.map(s => s.id === id ? next : s), ...(leaving ? { activeSession: null } : {}) });
    if (leaving && typeof window !== 'undefined') {
      const current = parseLocation(window.location.hash);
      if (current.route === 'chat' && (!current.param || current.param === id)) go('chat');
    }
    if (trashNotice) dismissToast(trashNotice);
    if (restore) trashNotice = pushToast('success', 'Chat restored', before.title);
    else {
      pauseWaiting(id);
      if (hasActiveBrowserView(id)) void closeBrowserSession(id);
      trashNotice = pushToast('info', 'Moved to Trash', before.title, {
        label: 'Undo', temporary: true,
        run: () => { if (chatOf(id)?.trashedAt === next.trashedAt) void changeTrash(id, true); },
      });
    }
    return true;
  } catch (e) {
    pushToast('error', 'Could not change this chat', messageOf(e));
    await loadChatsFromHost();
    return false;
  } finally { movingChats.delete(id); void askCardEnds(id); }
}

export function toggleArchive(id: string, nowIso = isoNow()) {
  if (answeredElsewhere(id)) return;
  if (busyChat(id) || movingChats.has(id)) { pushToast('warn', 'Wait for this chat to finish.'); return; }
  if (loadBeforeEdit(id, () => toggleArchive(id, nowIso))) return;
  patchSession(id, s => ({ ...s, archived: !s.archived, archivedAt: s.archived ? undefined : nowIso }), false);
}

export function togglePin(id: string) {
  if (answeredElsewhere(id) || loadBeforeEdit(id, () => togglePin(id))) return;
  patchSession(id, s => ({ ...s, pinned: !s.pinned }), false);
}

export function setActiveWorkspace(id: string) {
  set({ activeWorkspace: id });
  void loadWorkspaceFiles();
}

export function openModelHelp(open: boolean) {
  set(open ? { modelHelpOpen: true, engineReviewOpen: false } : { modelHelpOpen: false });
}

export function openEngineReview(open: boolean) {
  set(open ? { engineReviewOpen: true, modelHelpOpen: false } : { engineReviewOpen: false });
}

export function setPalette(paletteOpen: boolean) { set({ paletteOpen }); }
export function setShortcuts(shortcutsOpen: boolean) { set({ shortcutsOpen }); }

/* --------------------------------------------------------------- transport */

function applyEvent(e: StreamEvent) {
  const data = e.data as Record<string, unknown>;
  switch (e.event) {
    case 'monitor':
      set({ monitor: data as unknown as MonitorState });
      break;
    case 'skills':
      void setSkills(data as unknown as Skill[]).catch(() => set({ skillsStatus: 'error' }));
      break;
    case 'models':
      if (Array.isArray(data.variants)) set({ library: data as unknown as ModelLibrary });
      break;
    case 'runtime':
      set({runtime:data as unknown as RuntimeModels});
      break;
    case 'native':
      applyNativeEvent(data);
      break;
    case 'image-models':
      if (Array.isArray(data.variants)) set({ imageModels: data as unknown as ImageModelLibrary });
      break;
    case 'providers':
      applyProviders(data as unknown as ModelProviders);
      break;
    case 'goal':
      if (typeof data.chatId === 'string') {
        const before = goalOf(data.chatId); applyGoalFrame(data.chatId, data.goal);
        const notice = goalNotice(before, goalOf(data.chatId)); if (notice && state.approvalNotify && !windowInFront()) void showNotice(notice);
      }
      break;
    case 'agent-card':
      if (typeof data.chatId === 'string' && typeof data.job === 'string') endCards(data.chatId, { [data.job]: data as unknown as CardEnd });
      break;
    case 'workspaces':
      applyWorkspaces(data.workspaces as Workspace[]);
      break;
    case 'file-notice':
      announceFile(data);
      break;
    case 'chat-wake':
      // The agent answers by itself (a background command finished after its turn ended): that reply streams in as a new message.
      if (typeof data.chatId === 'string' && typeof data.requestId === 'string') void attachWake(data.chatId, data.requestId);
      break;
    case 'chat-mode':
      hearMode(String(data.chatId), data as unknown as { mode: ChatMode; n: number });
      break;
    case 'plan':
      if (typeof data.chatId === 'string') applyPlanFrame(data.chatId, data.plan);
      break;
    case 'queue':
      if (typeof data.chatId === 'string') applyQueueFrame(data.chatId, data.queue);
      break;
    case 'timeskip':
      applyTimeSkipEvent(data);
      break;
    case 'engine':
      set({ engine: data as unknown as EngineConfig });
      break;
    case 'serving':
      receiveServing(data as unknown as ServingState);
      break;
    case 'setup':
      set({ setup: data as unknown as SetupState });
      break;
    case 'task': {
      if (typeof window !== 'undefined') window.dispatchEvent?.(new Event('strata:tasks'));
      const t = data as unknown as { title?: string; status?: string; attention?: string | null; error?: string | null; stoppedCommands?: string[] }, stopped = stoppedLine(t);
      if (t.status === 'error') pushToast('error', 'Task failed', String(t.title ?? ''));
      else if (t.status === 'cancelled') pushToast('info', 'Run stopped', String(t.title ?? ''));
      else if (t.attention) pushToast('warn', 'Change blocked', String(t.title ?? ''));
      else if (t.status === 'done') { pushToast(stopped ? 'warn' : 'success', 'Task finished', [t.title, stopped].filter(Boolean).join(' · ')); workFinished(state.doneSound, Infinity); }
      break;
    }
    case 'chats':
      // This window's own saves carry its name.
      if (typeof data.id === 'string' && data.from !== WINDOW_ID) void applyChatChange(data.id, typeof data.rev === 'number' ? data.rev : null, data.deleted === true);
      break;
    case 'agent':
      { const here = chatOf(data.sessionId as string); if (here) shareChange(here, { ...here, agents: updateAgent(here.agents ?? [], data.agent) }); }
      break;
    case 'browser-view':
      applyBrowserViewEvent(data);
      break;
  }
}

/** Of one read at the start. A test may shorten them. */
export const bootstrapTiming = { timeoutMs: 8000, tries: 3, backoffMs: 400 };

/** Tried again after a timeout, a lost connection or an error of the host. A refusal (4xx) is final. */
export async function getWithRetry<T>(path: string): Promise<T> {
  const { timeoutMs, tries, backoffMs } = bootstrapTiming;
  let last: unknown;
  for (let attempt = 0; attempt < tries; attempt++) {
    if (attempt) await new Promise(r => setTimeout(r, backoffMs * 2 ** (attempt - 1)));
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([
        api.get<T>(path, abort.signal),
        new Promise<never>((_, reject) => { timer = setTimeout(() => { abort.abort(); reject(new Error(`No answer from ${path}`)); }, timeoutMs); }),
      ]);
    } catch (err) {
      last = err;
      if (err instanceof ApiError && err.status >= 400 && err.status < 500) throw err;
    } finally { clearTimeout(timer); }
  }
  throw last;
}

let closeEvents: (() => void) | null = null;
let eventsAsked!: () => void;
const eventsOpening = new Promise<void>(resolve => { eventsAsked = resolve; });
let booting: Promise<void> | null = null;
export function bootstrap() {
  return booting ??= startHost().finally(() => { booting = null; });
}

async function startHost() {
  applyPrefs();
  try {
    let chatsTimer: ReturnType<typeof setTimeout> | undefined;
    let showPriority!: () => void;
    const firstChat = new Promise<void>(resolve => { showPriority = resolve; });
    set({ historyLoading: true });
    const history = Promise.race([
      firstChat,
      loadChatsFromHost(showPriority).catch(() => { sessionWriter.enable(); set({ historyOffline: true }); }).finally(() => {
        if (state.historyLoading) set({ historyLoading: false });
      }),
      new Promise<never>((_, reject) => { chatsTimer = setTimeout(() => reject(new Error('The chats did not load in time')), bootstrapTiming.timeoutMs); }),
    ]).catch(() => { sessionWriter.enable(); }).finally(() => clearTimeout(chatsTimer));
    // Only what the first screen cannot do without holds up 'live'; the rest fills in when it arrives.
    const soft = <T,>(path: string) => getWithRetry<T>(path).catch(() => null);
    void refreshModelProviders();
    void loadSkills();
    void refreshServing().catch(() => { /* The Serving page owns retry and recovery. */ });
    const previousMonitor = state.monitor;
    const late = {
      hardware: soft<Hardware>('/api/hardware'),
      monitor: soft<MonitorState>('/api/monitor'),
      imageModels: soft<ImageModelLibrary>('/api/image-models'),
      runtime: soft<RuntimeModels>('/api/runtime'),
    };
    const [setup, library, engine, workspaceState] = await Promise.all([
      getWithRetry<SetupState>('/api/setup'),
      getWithRetry<ModelLibrary>('/api/models'),
      getWithRetry<EngineConfig>('/api/engine'),
      getWithRetry<{ workspaces: Workspace[] }>('/api/workspaces'),
      history,
    ]);
    set({
      ready: true,
      setup,
      library: libraryResponse(library),
      engine,
      workspacePath: workspaceState.workspaces[0]?.path ?? '',
      workspaces: workspaceState.workspaces,
      activeWorkspace: workspaceState.workspaces.some(w => w.id === state.activeWorkspace) ? state.activeWorkspace : workspaceIdForSession(workspaceState.workspaces, chatOf(state.activeSession)) ?? workspaceState.workspaces[0]?.id ?? null,
      connection: 'live',
    });
    void late.hardware.then(hardware => { if (hardware) set({ hardware }); });
    void late.monitor.then(monitor => { if (monitor && state.monitor === previousMonitor) set({ monitor }); });
    void late.imageModels.then(imageModels => { if (imageModels) set({ imageModels }); });
    void late.runtime.then(runtime => { if (runtime) set({ runtime }); });
    if (!shellAnnounced) { shellAnnounced = true; void announcePortNotice(); void announceFiles(); rememberShellLanguage(state.language); }
    if (closeEvents && liveTurns.size) return;   // running answers travel on this stream, and it connects again by itself
    closeEvents?.();
    let reconnect = false;
    closeEvents = onEvent(applyEvent, (status) => {
      if (status === 'offline') reconnect = true;
      if (status === 'live' && reconnect) {
        reconnect = false;
        // The host may have new logs, settings or models, and a reply that the agent began meanwhile was announced to no one. Conversations and drafts stay.
        askBrowserViews();
        void bootstrap().then(() => {
          const id = state.activeSession;
          if (id) { void loadGoal(id); void loadPlan(id); void loadQueue(id); }
          return takeOverTurns().then(() => askCardEnds());
        });
        return;
      }
      set({ connection: status });
    });
    eventsAsked();
  } catch (err) {
    set({ ready: true, connection: 'offline' });
    pushToast(
      'error',
      'Engine host unreachable',
      messageOf(err) ?? 'Start it with `npm run host` and reload.',
    );
  }
}

/* ------------------------------------------------------------- reads/writes */

const setBusy = (key: string, on: boolean, more?: Partial<AppState>) => set(s => ({ busy: { ...s.busy, [key]: on }, ...more }));
/** The mark stands while this runs. */
async function busyWith<T>(key: string, work: () => Promise<T>, more?: Partial<AppState>) {
  setBusy(key, true, more);
  try { return await work(); } finally { setBusy(key, false); }
}

export async function refreshHardware() { await busyWith('hardware', async () => set({ hardware: await api.get<Hardware>('/api/hardware?reprobe=1') })); }

function modelFits(id: string) {
  const model = state.library?.variants.find(v => v.id === id);
  if (state.library?.mode === 'real' && model && state.hardware && state.engine && ['too-large', 'unsupported'].includes(estimate(model, state.hardware, execution(Object.fromEntries(state.engine.expert.map(p => [p.id, p.value])), contextTokens(state.engine.beginner.contextLength))).fit)) {
    pushToast('warn', 'Choose a smaller model', 'The estimated memory requirement exceeds this computer.');
    return false;
  }
  return true;
}

export async function selectImageModel(selected: ImageModelChoice) {
  await busyWith('image:select', async () => set({ imageModels: await api.patch<ImageModelLibrary>('/api/image-models', { selected }) }));
}
export async function installImageModel(id: Exclude<ImageModelChoice, 'off'>) {
  set({ imageModels: await api.post<ImageModelLibrary>(`/api/image-models/${id}/install`) });
}
export async function cancelImageModel(id: Exclude<ImageModelChoice, 'off'>) {
  set({ imageModels: await api.post<ImageModelLibrary>(`/api/image-models/${id}/cancel`) });
}
export async function applyImageModel() {
  set({ imageModels: await api.post<ImageModelLibrary>('/api/image-models/apply') });
}

export async function installVariant(id: string) {
  // The host checks the disk space; memory is asked at the load.
  if (state.busy[`install:${id}`]) return false;
  return busyWith(`install:${id}`, async () => { try {
    const library = libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/install`));
    set({ library });
    const complete = library.variants.find(v => v.id === id)?.state === 'installed';
    pushToast(complete ? 'success' : 'info', complete ? 'Files installed' : library.mode === 'simulated' ? 'Example installation started' : 'Download started', complete ? 'Load the model to start a request.' : 'Progress is shown in Models.');
    return true;
  } catch (err) {
    pushToast('error', 'Download failed', messageOf(err));
    return false;
  } });
}

export async function cancelInstall(id: string) {
  try { set({ library: libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/cancel`)) }); } catch (e) { pushToast('error', 'Cancel failed', errorText(e)); }
}

export async function loadVariant(id: string) {
  if (!modelFits(id) || !lifecycleAvailable()) return false;
  return busyWith(`load:${id}`, async () => { try {
    const library = libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/load`));
    set({ library });
    const model = library.variants.find(v => v.id === id), example = library.mode === 'simulated';
    if (library.loaded !== id || model?.state !== 'loaded') throw new Error(model?.error ?? 'The model did not finish loading.');
    pushToast('success', example ? 'Example model ready' : 'Model loaded', example ? 'Answers are simulated samples, not from a real model.' : 'Ready for a request.');
    return true;
  } catch (err) {
    const message = messageOf(err) ?? 'The model did not load.';
    set({ actionError: { label: 'Could not load model', message, retry: () => void loadVariant(id) } });
    pushToast('error', 'Could not load model', message);
    return false;
  } }, { actionError: null });
}

export async function unloadModel() {
  if (!lifecycleAvailable()) return false;
  return busyWith('unload', async () => { try {
    const previousInstance=state.runtime?.defaultId;
    const library = libraryResponse(await api.post<ModelLibrary>('/api/models/unload'));
    const runtime = await api.get<RuntimeModels>('/api/runtime');
    set({ runtime, library });
    if (previousInstance?runtime.instances.some(i=>i.id===previousInstance):library.loaded!==null) throw new Error('The engine still reports this model instance as loaded.');
    pushToast('info', 'Model unloaded', library.mode === 'simulated' ? 'Example load state cleared.' : 'Model memory released.');
    return true;
  } catch (err) { pushToast('error', 'Unload failed', errorText(err)); return false; } });
}

/** "Unload model" of the command list: the chat's model on Strata's own engine, else the example one. */
export async function unloadChatModel() {
  const loaded = chatInstance(nativeState());
  if (!loaded) return unloadModel();
  if (!lifecycleAvailable()) return false;
  return busyWith('unload', async () => {
    try { await nativeAction(`instances/${loaded.id}/unload`); pushToast('success', 'Model unloaded', loaded.label); return true; }
    catch (err) { pushToast('error', 'Unload failed', errorText(err)); return false; }
  });
}

export async function removeVariant(id: string) {
  if (state.library?.loaded === id && !lifecycleAvailable()) return false;
  const local = !!state.library?.variants.find(v => v.id === id)?.local;
  try { const library = libraryResponse(await api.del<ModelLibrary>(`/api/models/${id}`)); set({ library });
    const remaining = library.variants.find(v => v.id === id);
    if (remaining && remaining.state !== 'available') throw new Error('The model files were not removed.');
    pushToast('success', local ? 'Local model removed' : 'Files removed', local ? 'The original GGUF files are kept.' : library.mode === 'simulated' ? 'Example install state cleared.' : 'Model files removed from disk.'); return true;
  } catch (e) { pushToast('error', 'Remove failed', errorText(e)); return false; }
}

export async function saveEngine(patch: Partial<EngineConfig> | Record<string, unknown>, silent = false, requireIdle = false) {
  if (requireIdle) {
    const status = lifecycleStatus();
    if (!status.allowed) throw new Error(status.reason);
  }
  const engine = await api.patch<EngineConfig>('/api/engine', patch);
  set({ engine, actionError: null });
  if (!silent) pushToast('success', 'Settings saved', 'Load settings take effect on the next load. Sampling defaults affect the next request.');
  return engine;
}

export async function restartEngine() {
  if (state.library?.mode === 'simulated') { pushToast('info', 'Restart unavailable with the example engine', 'Save settings for the next load.'); return false; }
  if (!lifecycleAvailable()) return false;
  return busyWith('restart', async () => { try {
    const engine = await api.post<EngineConfig>('/api/engine/restart');
    set({ engine });
    if (!engine.engine.running) throw new Error(engine.engine.error ?? 'The engine is not running. Load a model before applying settings.');
    pushToast('success', 'Engine restarted', 'Warm-up takes a few seconds.');
    return true;
  } catch (err) {
    // A toast is a summary; the retry belongs where it failed.
    set({ actionError: { label: 'Restart failed', message: messageOf(err) ?? 'The engine did not come back up.', retry: () => void restartEngine() } });
    pushToast('error', 'Restart failed', messageOf(err));
    return false;
  } }, { actionError: null });
}

export function dismissActionError() { set({ actionError: null }); }

/** Without a draft: the saved one. */
export async function validateEngine(draft?: unknown) {
  return api.post<{
    ok: boolean;
    issues: { level: 'warn' | 'error'; message: string }[];
    predicted?: EngineConfig['predicted'];
  }>('/api/engine/validate', draft ?? {});
}

let servingRead = 0;
function receiveServing(incoming: ServingState) {
  // A slow answer must not roll back a later event.
  if (newestServingState(state.serving, incoming) !== incoming) return;
  servingRead++;
  set({ serving: incoming, servingAt: Date.now(), servingStale: false });
}

export async function refreshServing() {
  const read = ++servingRead;
  try {
    const next = await getWithRetry<ServingState>('/api/serving');
    if (!Array.isArray(next?.requests) || !next.stats) throw new Error('Invalid serving response');
    if (read === servingRead) receiveServing(next);
  } catch (error) {
    if (read !== servingRead) return;
    set({ servingStale: true });
    throw error;
  }
}

export async function setCloudflare(body: {action: 'start' | 'stop' | 'prepare'; mode?: 'quick' | 'domain'; hostname?: string; token?: string}) {
  receiveServing(await api.post<ServingState>('/api/serving/tunnel', body));
}

export async function setLocalSharing(enabled: boolean) {
  receiveServing(await api.post<ServingState>('/api/serving/share', { enabled }));
}

export async function setServingAccess(patch: { otherDevices?: boolean; apiKey?: string | null }) {
  receiveServing(await api.patch<ServingState>('/api/serving', patch));
}

/** Whether apps on this computer may use this model's MCP tools through the API. */
export async function setMcpTools(model: string, on: boolean) {
  receiveServing(await api.patch<ServingState>('/api/serving', mcpToolsPatch(model, on)));
}

export async function pauseServing(paused: boolean) {
  receiveServing(await api.patch<ServingState>('/api/serving', { pauseServing: paused }));
}

export async function setHotSwitchModels(on: boolean) {
  receiveServing(await api.patch<ServingState>('/api/serving', { hotSwitchModels: on }));
}

export async function cancelRequest(id: string) {
  receiveServing(await api.post<ServingState>(`/api/serving/requests/${encodeURIComponent(id)}/cancel`));
}

let skillRead = 0;
export async function setSkills(skills: Skill[]) {
  if (!Array.isArray(skills) || !skills.every(s => typeof s?.id === 'string' && typeof s.name === 'string' &&
      typeof s.enabled === 'boolean' && Array.isArray(s.triggers) && s.triggers.every(t => typeof t === 'string') &&
      (s.body == null || typeof s.body === 'string'))) throw new Error(tr('Couldn’t load skills.'));
  // Newer than any list that is still being read.
  skillRead++;
  set({ skills, skillsStatus: 'ready' });
}

export async function loadSkills() {
  const read = ++skillRead;
  set({ skillsStatus: 'loading' });
  try {
    const skills = await getWithRetry<Skill[]>('/api/skills');
    if (read === skillRead) await setSkills(skills);
  } catch {
    if (read === skillRead) set({ skillsStatus: 'error' });
  }
}

let workspaceRequest: { id: string | null; abort: AbortController; done: Promise<void> } | undefined;
export function loadWorkspaceFiles(): Promise<void> {
  const id = state.activeWorkspace;
  if (workspaceRequest?.id === id) return workspaceRequest.done;
  workspaceRequest?.abort.abort();
  const abort = new AbortController();
  const done = api.get<{ path: string; entries: WorkspaceFile[] }>(`/api/workspace${id ? '?root=' + encodeURIComponent(id) : ''}`, abort.signal)
    .then(data => {
      if (!abort.signal.aborted && state.activeWorkspace === id) set({ files: data.entries, workspacePath: data.path });
    }).catch(err => {
      if (!abort.signal.aborted) {
        set({ files: [] });
        pushToast('error', 'Could not open this folder', messageOf(err));
      }
    }).finally(() => { if (workspaceRequest?.abort === abort) workspaceRequest = undefined; });
  workspaceRequest = { id, abort, done };
  return done;
}

export async function toggleSkill(id: string, enabled: boolean) {
  const skills = await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(id)}`, { enabled });
  if (!Array.isArray(skills) || !skills.some(s => s?.id === id && s.enabled === enabled)) {
    throw new Error(tr('Strata couldn’t confirm the change. Check whether it was saved before trying again.'));
  }
  await setSkills(skills);
}

/** `opened`: the skill as the form showed it. The host refuses fields that another window changed since. */
export async function editSkill(opened: Skill, patch: Partial<Pick<Skill, 'name' | 'description' | 'body' | 'triggers' | 'enabled' | 'onlyIn'>>) {
  const was = Object.fromEntries((Object.keys(patch) as (keyof typeof patch)[]).map(k => [k, opened[k]]));
  await setSkills(await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(opened.id)}`, { ...patch, was }));
}

export async function deleteSkill(id: string) {
  await setSkills(await api.del<Skill[]>(`/api/skills/${encodeURIComponent(id)}`));
}

/* ---------------------------------------------------------------- sessions */

const chatTransport = createHttpTransport();
let saveToast: string | null = null;
let pendingRecovery: string | null = null;
// An older read must never bring a removed chat back, but a later save of the host can make the same id again.
const deletedChats = new Map<string, number>();
function recordDeletion(id: string) {
  deletedChats.set(id, (deletedChats.get(id) ?? 0) + 1);
  settleRefresh(id);
}

// A change event may be the only notification of this revision. Coalesce
// retries by chat and discard delayed results after a newer event or delete.
type Refresh = { rev: number | null; timer?: ReturnType<typeof setTimeout>; attempt: number; warned?: boolean };
const outstanding = new Map<string, Refresh>();
function settleRefresh(id: string) {
  clearTimeout(outstanding.get(id)?.timer);
  outstanding.delete(id);
  if (state.historyFailures.includes(id)) set({ historyFailures: state.historyFailures.filter(k => k !== id) });
}

// A list can predate an entire change-and-retry cycle. Its omissions cannot
// dismiss a warning, and an older summary cannot satisfy a newer event.
function historyFailuresWithChanges(failures: string[]) {
  const ids = new Set(failures);
  for (const [id, ticket] of outstanding) {
    if (ticket.rev !== null && sessionWriter.rev(id) >= ticket.rev) {
      clearTimeout(ticket.timer);
      outstanding.delete(id);
      ids.delete(id);
    } else if (ticket.warned) ids.add(id);
  }
  return [...ids];
}

async function refreshRevision(id: string, ticket: Refresh) {
  const { rev } = ticket;
  const deletion = deletedChats.get(id);
  const localWork = () => {
    const row = state.sessions.find(s => s.id === id);
    return liveTurns.has(id) || !!(row && sessionWriter.dirty(row));
  };
  if (sessionWriter.deleting(id) || (rev !== null && sessionWriter.rev(id) >= rev)) {
    settleRefresh(id);
    return;
  }
  if (!localWork()) {
    const got = await chatTransport.get(id).catch(() => undefined);
    if (outstanding.get(id) !== ticket || deletion !== deletedChats.get(id)) return;
    if (got === null && ticket.warned && !state.sessions.some(s => s.id === id)) {
      recordDeletion(id);
      return;
    }
    if (got && (rev === null || got.rev >= rev)) {
      adoptChatChange(got);
      if (sessionWriter.rev(id) >= got.rev) { settleRefresh(id); return; }
    }
  }
  if (outstanding.get(id) !== ticket) return;
  const delay = [300, 900, 2200, 5000][ticket.attempt++];
  if (delay === undefined) {
    ticket.warned = true;
    if (!state.historyFailures.includes(id)) set({ historyFailures: [...state.historyFailures, id] });
    return;
  }
  ticket.timer = setTimeout(() => {
    if (outstanding.get(id) === ticket) void refreshRevision(id, ticket);
  }, delay);
  // CLI store tests and detached windows need no lifetime extension.
  (ticket.timer as unknown as { unref?: () => void }).unref?.();
}

const sessionWriter = createSessionWriter({
  transport: chatTransport,
  delayMs: 15_000,
  maxDelayMs: 30_000,
  enabled: false,   // until the host's chats have been read, so that an older copy here never replaces a newer file
  // Nothing is trimmed to fit. A host that does not answer is the app being down, not a full disk: tried again quietly.
  onResult: (result: SaveResult) => {
    // A global warning can be about another chat. Resolve each pending
    // composer receipt independently, including mixed conflicts and IO errors.
    if (state.unsentFailures.size) {
      const remaining = new Map(state.unsentFailures);
      // A local read marker can change while a write is in flight. Judge the
      // receipt by the writer’s failed IDs, never a later UI fingerprint.
      const refused = new Set(sessionWriter.unsaved().map(s => s.id));
      for (const [messageId, { owner: id }] of remaining) {
        const failure = result.failed.find(f => f.id === id);
        if (failure) remaining.set(messageId, { owner: id, reason: failure.reason });
        else if ((sessionWriter.rev(id) && !refused.has(id)) || !state.sessions.some(s => s.id === id))
          remaining.delete(messageId);
      }
      set({ unsentFailures: remaining });
    }
    if (result.ok) {
      try {
        if (pendingRecovery && browserStorage.getItem(PENDING_KEY) === pendingRecovery) browserStorage.removeItem(PENDING_KEY);
        pendingRecovery = null;
      } catch { /* retry on the next save */ }
      if (state.sessionSave) set({ sessionSave: null });
      if (saveToast) { dismissToast(saveToast); saveToast = null; }
      return;
    }
    const conflicts = result.failed.filter(f => f.reason === 'conflict');
    if (conflicts.length) {
      for (const { id, deleted } of conflicts) if (deleted) {
        deletedChats.delete(id);
        sessionWriter.forget(id);
        void applyChatChange(id, null, false);
        pushToast('warn', 'Chat changed in another window', 'The newer conversation was kept.');
      }
      const failedIds = conflicts.filter(f => !f.deleted).map(f => f.id);
      if (failedIds.length) {
        const id = failedIds[0];
        const notify = !state.sessionSave?.failedIds.includes(id);
        set({ sessionSave: { failedIds, reason: 'conflict' }, chatVersions: [...new Set([...state.chatVersions, ...failedIds])] });
        if (notify && (state.activeSession !== id || typeof window === 'undefined' || !window.location?.hash?.startsWith('#/chat'))) pushToast('warn', 'Another version of this chat is available', 'Your changes are still in this window.', {
          label: 'Compare versions', run: () => reviewChat(id),
        });
        return;
      }
    }
    const real = result.failed.filter(f => f.reason !== 'offline' && f.reason !== 'conflict');
    const failedIds = sessionWriter.unsaved().map(s => s.id);
    if (!real.length) return;
    const reason = real[0].reason === 'offline' ? 'other' : real[0].reason;
    const was = state.sessionSave;
    if (!was || was.reason !== reason || was.failedIds.join() !== failedIds.join()) set({ sessionSave: { failedIds, reason } });
    if (!was || was.reason !== reason || was.failedIds.length !== failedIds.length) {
      if (saveToast) dismissToast(saveToast);
      const body = reason === 'disk-full' ? tr("Chat storage is full. Changes to {0} chat(s) are only in this window. Free up disk space and keep Strata open while it retries.", [failedIds.length])
        : reason === 'permission' ? tr('Strata can’t write to the chat folder. Check its permissions and copy your unsaved chats.')
        : tr('The latest changes are only in this window. Copy your unsaved chats while Strata tries again.');
      saveToast = pushToast('error', 'Some chats could not be saved', body, {
        label: 'Copy unsaved chats',
        run: () => { const text = unsavedSessionsJson(); if (text) void copyText(text, '', { toast: (tone, title, body) => { pushToast(tone, title, body || undefined); } }); },
      });
    }
  },
});

// Until the handover ends, copies of the browser that nobody edited are not saved, also when the time limit of the start enables saves.
for (const s of state.sessions) sessionWriter.adopt(s, null);

/** As one JSON text; null when all are saved. */
export function unsavedSessionsJson(): string | null {
  const unsaved = sessionWriter.unsaved();
  return unsaved.length ? exportSessions(unsaved) : null;
}

/** `soon` (a reply being written) waits for others: a write per token grew the page to gigabytes. */
function persistSessions(sessions: Session[], soon = false) {
  sessionWriter.schedule(sessions);
  if (!soon) void sessionWriter.flush();
}

export function flushSessions(): Promise<SaveResult> { return sessionWriter.flush(); }

/** Sends what can still be sent, and keeps a copy of what the host has not confirmed (taken back at the next start). */
function leavingPage() {
  saveUiResumeSnapshot({
    activeSession: state.activeSession,
    remoteModel: state.remoteModel,
    previewOpen: chatOf(state.activeSession)?.previewOpen ?? null,
  });
  void sessionWriter.flush();
  // Not only changes of this window: another one can replace or delete a clean chat.
  const unconfirmed = sessionWriter.notOnHost(state.sessions);
  if (unconfirmed.length) {
    try {
      // The copy there may be another window's.
      const ours = chatsRead && browserStorage.getItem(PENDING_KEY) === pendingRecovery;
      if (keepLastMomentCopy(browserStorage, unconfirmed, sessionWriter.rev, recoveredChat) && ours) pendingRecovery = browserStorage.getItem(PENDING_KEY);
    } catch { /* storage unavailable */ }
  }
}

/** #6928: how often the models and the engine are read again while the window is visible and nothing changed. */
export const IDLE_REFRESH_MS = 10 * 60 * 1000;

/**
 * The background refresh: no timer while the window is hidden, one refresh when it comes back (visibility and focus arrive together and
 * count once), and a long interval while it stays visible.
 */
export function createIdleRefresh(opts: {
  refresh: () => void | Promise<void>;
  idleMs?: number;
  minReturnGapMs?: number;
  isHidden?: () => boolean;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
  now?: () => number;
}) {
  const idleMs = opts.idleMs ?? IDLE_REFRESH_MS;
  const minReturnGapMs = opts.minReturnGapMs ?? 1_500;
  const isHidden = opts.isHidden ?? (() => typeof document !== 'undefined' && (document.hidden === true || document.visibilityState === 'hidden'));
  const setTimer = opts.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
  const clearTimer = opts.clearTimer ?? (id => clearTimeout(id));
  const now = opts.now ?? (() => Date.now());
  let timer: ReturnType<typeof setTimeout> | null = null;
  let lastReturnAt = -Infinity;
  let disposed = false;

  const stop = () => {
    if (timer !== null) { clearTimer(timer); timer = null; }
  };
  const run = () => { void Promise.resolve(opts.refresh()).catch(() => undefined).finally(() => { if (!disposed) schedule(); }); };
  const schedule = () => {
    stop();
    if (disposed || isHidden()) return;
    timer = setTimer(() => {
      timer = null;
      if (!disposed && !isHidden()) run();
    }, idleMs);
    (timer as unknown as { unref?: () => void }).unref?.();
  };
  return {
    start: schedule,
    stop,
    onHide: stop,
    onReturn() {
      if (disposed || isHidden()) return;
      const t = now();
      if (t - lastReturnAt < minReturnGapMs) {
        if (timer === null) schedule();
        return;
      }
      lastReturnAt = t;
      stop();
      run();
    },
    dispose() { disposed = true; stop(); },
    isScheduled: () => timer !== null,
  };
}

async function refreshModelsAndEngine() {
  if (state.connection !== 'live') return;
  const [library, engine] = await Promise.all([
    api.get<ModelLibrary>('/api/models').catch(() => null),
    api.get<EngineConfig>('/api/engine').catch(() => null),
  ]);
  const patch: Partial<AppState> = {};
  if (library && Array.isArray(library.variants)) patch.library = libraryResponse(library);
  if (engine) patch.engine = engine;
  if (Object.keys(patch).length) set(patch);
  void Promise.resolve(refreshNative()).catch(() => undefined);
}

const idleRefresh = createIdleRefresh({ refresh: refreshModelsAndEngine });

if (typeof window !== 'undefined' && typeof document !== 'undefined' && window.addEventListener) {
  let trashSweep: ReturnType<typeof setInterval> | null = null;
  const startTrashSweep = () => {
    if (trashSweep !== null || document.visibilityState === 'hidden') return;
    trashSweep = setInterval(() => { if (chatsRead) pruneExpiredTrash(); }, 60 * 60 * 1000);
    (trashSweep as unknown as { unref?: () => void }).unref?.();
  };
  window.addEventListener('pagehide', leavingPage);
  // How a new chat may act counts in every window at once.
  window.addEventListener('storage', e => { if (e.key === PREFS_KEY) set({ chatDefaults: loadPrefs().chatDefaults }); });
  document.addEventListener?.('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      leavingPage();
      idleRefresh.onHide();
      if (trashSweep !== null) { clearInterval(trashSweep); trashSweep = null; }
    } else {
      idleRefresh.onReturn();
      // Hourly sweeps missed while the window was hidden are made up for now.
      if (chatsRead) pruneExpiredTrash();
      startTrashSweep();
    }
  });
  window.addEventListener('focus', () => { idleRefresh.onReturn(); if (state.activeSession) sendLater(state.activeSession); });
  idleRefresh.start();
  startTrashSweep();
}

let chatsRead = false;
let readGeneration = 0;
/** At the start, and when the host came back: the browser's old chats are handed over (once), the host's become the chats shown, then saving starts. Without an
 * answer the page stays as it is. */
export async function loadChatsFromHost(onPriority?: () => void) {
  const generation = ++readGeneration;
  if (chatsRead) { await syncChatsFromHost(generation); return; }
  const atStart = state.sessions;
  const initialRoute = typeof window !== 'undefined' && window.location ? parseLocation(window.location.hash || '') : null;
  let prioritySession: Session | undefined;
  const result = await hydrateChats({
    priority: onPriority && !state.ready && initialRoute?.route === 'chat' ? {
      id: initialRoute.param ?? readUiResume()?.activeSession ?? undefined,
      showBlank() {
        if (generation !== readGeneration || state.ready || state.sessions.length) return;
        // A conversation can begin while a large history is still loading. Its first save must land before the host starts generating.
        sessionWriter.enable();
        onPriority();
      },
      show(raw, rev) {
        if (generation !== readGeneration || state.ready || state.sessions.length || deletedChats.has(raw.id) || raw.archived || raw.trashedAt) return;
        prioritySession = fixSession(raw);
        sessionWriter.adopt(prioritySession, rev, raw);
        // The revision is known and nothing of the browser waits: this chat can be saved while the others are read.
        sessionWriter.enable();
        set({ historyLoading: true, sessions: [prioritySession], activeSession: raw.id });
        onPriority();
      }
    } : undefined,
    transport: chatTransport, browser: browserStorage, current: atStart,
    isLive: id => liveTurns.has(id),
    isDirty: sessionWriter.dirty,
    isDeleted: id => deletedChats.has(id),
    onImported: sessionWriter.imported,
    priorityIds: [state.activeSession, readUiResume()?.activeSession].filter((id): id is string => !!id),
  });
  if (generation !== readGeneration) return;
  if (result.offline) {
    // The copy that is shown stays, and any work done while waiting. Never mark failed writes as saved.
    if (!state.sessions.length) {
      const fallback = readBrowserSessions(browserStorage).sessions.filter(s => !deletedChats.has(s.id)).map(fixSession);
      for (const s of fallback) sessionWriter.adopt(s, null);
      if (fallback.length) set({ sessions: fallback });
    }
    sessionWriter.enable();
    set({ historyOffline: true });
    return;
  }
  // Laid onto the window as it is now, with the changes made meanwhile. An active reply must not go through fixSession: that marks it interrupted.
  const baseline = new Map(atStart.map(s => [s.id, s]));
  const keep = state.sessions.filter(s => baseline.get(s.id) !== s || liveTurns.has(s.id) || sessionWriter.dirty(s)
    || (result.revs.has(s.id) && sessionWriter.rev(s.id) >= result.revs.get(s.id)!));
  const keepIds = new Set(keep.map(s => s.id));
  const sessions = [...keep];
  for (const s of result.sessions) {
    if (deletedChats.has(s.id) || keepIds.has(s.id)) continue;
    const rev = result.revs.get(s.id);
    const session = s.summary ? s : fixSession(s);
    if (rev !== undefined) sessionWriter.adopt(session, rev, s);
    else if (result.recovered.includes(s.id)) sessionWriter.recover(s.id, result.recoveryBases.get(s.id) ?? 0);
    else if (!sessionWriter.rev(s.id)) sessionWriter.forget(s.id); // The browser copy still needs a PUT.
    sessions.push(session);
  }
  chatsRead = true;
  // An edit during the read can win over a recovered copy: that copy stays for the next start.
  pendingRecovery = result.recovered.some(id => keepIds.has(id)) ? null : result.pending ?? null;
  const restored = new Set(sessions.slice(keep.length));
  if (prioritySession) {
    const current = sessions.find(s => s.id === prioritySession!.id);
    if (current?.messages === prioritySession.messages) restored.add(current);
  }
  if (result.damagedBrowser?.length) pushToast('warn', 'Some older chats could not be read. The originals were kept.');
  else purgeMigratedBrowserSessions(browserStorage);
  set({ sessions, damagedChats: result.damaged, newerChats: result.newer, historyOffline: false,
    historyFailures: historyFailuresWithChanges(result.readFailures), chatVersions: result.conflicts });
  const resumed = hydrateInitialUiResume(endPreviewDeferral) ?? readUiResume();
  // Only while the page starts: later it would take the person out of what they do.
  if (!state.ready && !state.activeSession && resumed?.activeSession && sessions.some(s => s.id === resumed.activeSession && !s.trashedAt && !s.archived && !s.summary)) {
    set({ activeSession: resumed.activeSession });
  }
  // What the host does not have yet (refused during the move, a last-moment copy) is sent now.
  sessionWriter.schedule(state.sessions);
  sessionWriter.enable();
  pruneExpiredTrash();
  await resumeSessions(restored);
}

/** Taken over unless this window works in the chat. */
export async function applyChatChange(id: string, rev: number | null, deleted: boolean) {
  const here = chatOf(id);
  if (deleted) {
    settleRefresh(id);
    // A damaged file is not a session, so it is dropped from its own list: the other window's delete clears the row here too (#5421).
    const damaged = state.damagedChats.includes(id) ? state.damagedChats.filter(d => d !== id) : null;
    if (!here || (!liveTurns.has(id) && !sessionWriter.dirty(here))) {
      recordDeletion(id);
      sessionWriter.forget(id);
      const sessions = state.sessions.filter(s => s.id !== id);
      if (sessionWriter.hasPending()) sessionWriter.schedule(sessions);
      set({ sessions, ...(state.activeSession === id ? { activeSession: null } : {}), ...(damaged ? { damagedChats: damaged } : {}) });
    } else if (damaged) set({ damagedChats: damaged });
    return;
  }
  const pending = outstanding.get(id);
  if (pending?.rev != null && rev != null && rev < pending.rev) return;
  if (sessionWriter.deleting(id) || (rev !== null && sessionWriter.rev(id) >= rev)) return;
  // A local writer owns its revision until commit. Normal conflict handling
  // preserves both versions. Never substitute a remote copy for pending work.
  if (!pending && here && (liveTurns.has(id) || sessionWriter.dirty(here))) return;
  clearTimeout(pending?.timer);
  const ticket = { rev: rev ?? pending?.rev ?? null, attempt: 0, warned: pending?.warned };
  outstanding.set(id, ticket);
  await refreshRevision(id, ticket);
}

function adoptChatChange(got: { session: Session; rev: number }) {
  const id = got.session.id;
  if (got.rev <= sessionWriter.rev(id) || got.rev < (outstanding.get(id)?.rev ?? 0) || sessionWriter.deleting(id)) return;
  const fresh = state.sessions.find(s => s.id === id);
  if (fresh && (liveTurns.has(id) || sessionWriter.dirty(fresh))) return;
  const session = inMode(got.session.summary ? got.session : repairSession(got.session));
  sessionWriter.adopt(session, got.rev, got.session);
  const next = fresh ? state.sessions.map(s => (s.id === id ? session : s)) : [...state.sessions, session].sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
  if (sessionWriter.hasPending()) sessionWriter.schedule(next);
  set({ sessions: next, ...(session.trashedAt && state.activeSession === id ? { activeSession: null } : {}) });
  // The question is saved just before the host gets it.
  if (state.activeSession === id && session.messages.at(-1)?.streaming) setTimeout(() => void followAnswer(id), 300);
  // The window that asked shows another chat: of those that show this one, the one the person is in sends.
  else if (state.activeSession === id && windowInFront()) sendLater(id);
}

/** What other windows saved or removed while the host was away. */
async function syncChatsFromHost(generation: number) {
  const before = state.sessions.map(s => ({ session: s, rev: sessionWriter.rev(s.id) }));
  const retry = [...outstanding].filter(([, ticket]) => ticket.warned);
  const list = await chatTransport.list().catch(() => null);
  if (generation !== readGeneration) return;
  if (!list) { set({ historyOffline: true }); return; }
  const failures = [...(list.unreadable ?? [])];
  const missed = new Map<string, number>();
  const onHost = new Set([...failures, ...list.chats.map(c => c.id)]);
  for (const entry of list.chats) {
    if (generation !== readGeneration) return;
    const pending = outstanding.get(entry.id);
    const required = Math.max(entry.rev, pending?.rev ?? 0);
    if (sessionWriter.rev(entry.id) < required) {
      const row = list.incremental && libraryRow(entry);
      if (row && entry.rev >= required && !row.summary?.needsRecovery && state.activeSession !== entry.id && !deletedChats.has(entry.id))
        adoptChatChange({ session: row, rev: entry.rev });
      else await applyChatChange(entry.id, required, false);
      if (sessionWriter.rev(entry.id) < required) missed.set(entry.id, required);
    } else if (pending?.warned && pending.rev === null) await applyChatChange(entry.id, null, false);
  }
  if (generation !== readGeneration) return;
  for (const { session, rev } of before) {
    if (rev <= 0 || onHost.has(session.id)) continue;
    // An incomplete list is no evidence that a file was deleted: only a 404 is.
    const got = await chatTransport.get(session.id).catch(() => undefined);
    if (generation !== readGeneration) return;
    if (!state.sessions.includes(session) || sessionWriter.rev(session.id) !== rev) continue;
    if (got === null) void applyChatChange(session.id, null, true);
    else if (!got || got.rev < rev) failures.push(session.id);
    else if (got.rev > rev) adoptChatChange(got);
  }
  // A chat that never loaded has no local row to check in the loop above.
  // Retry its detail even when the new index is partial.
  for (const [id, ticket] of retry) {
    if (outstanding.get(id) !== ticket || onHost.has(id) || state.sessions.some(s => s.id === id)) continue;
    await applyChatChange(id, ticket.rev, false);
    if (generation !== readGeneration) return;
  }
  // A retry can finish while another row's GET is still in flight.
  for (const [id, rev] of missed) {
    if (sessionWriter.rev(id) < rev && !liveTurns.has(id) && !sessionWriter.deleting(id) && !deletedChats.has(id)) failures.push(id);
  }
  set({ damagedChats: list.damaged ?? [], newerChats: list.newer ?? [], historyFailures: historyFailuresWithChanges(failures), historyOffline: false, chatVersions: list.conflicts ?? [] });
  sessionWriter.enable();
}

export async function retryChatHistory() {
  if (state.historyLoading) return;
  set({ historyLoading: true });
  try {
    const synced = chatsRead;
    await loadChatsFromHost();
    if (synced && !state.historyOffline) {
      const param = typeof window !== 'undefined' && window.location ? parseLocation(window.location.hash).param : undefined;
      if (param && state.sessions.some(s => s.id === param && s.summary && !s.trashedAt)) selectSession(param);
      await takeOverTurns();
    }
  } catch { set({ historyOffline: true }); }
  finally { set({ historyLoading: false }); }
}

export function reviewChat(id: string | null) { if (id && loadBeforeEdit(id, () => reviewChat(id))) return; set({ reviewChatId: id }); }

/** A copy takes over no permission, no active request and no goal that could go on. */
function detachedMessage(m: ChatMessage): ChatMessage {
  return { ...m, retriedIn: undefined, requestId: undefined, streaming: false, interrupted: undefined, planRun: undefined,
    stopped: m.streaming || m.stopped, drafts: undefined,
    tools: m.tools?.map(t => t.state === 'proposed' || t.state === 'running'
      ? { ...t, live: false, state: 'denied', result: 'This action belonged to the original chat.' }
      : { ...t, live: false, ...(t.background ? { background: undefined, unsure: true, verb: 'Ran a command' } : {}) }) };
}

function recoveredChat(raw: Session, id = uid('s')): Session {
  const source = fixSession(raw);
  const at = isoNow();
  return { ...source, id, title: tr('{0} (recovered)', [source.title]), defaultTitle: false,
    pinned: false, archived: false, archivedAt: undefined, trashedAt: undefined, createdAt: at, updatedAt: at,
    loop: undefined, agents: undefined, timeSkips: undefined, previewOpen: undefined,
    messages: source.messages.map(detachedMessage),
  };
}

export async function recoverChatCopy(raw: Session, localConflict: boolean) {
  const original = chatOf(raw.id);
  if (!original || (localConflict && (original !== raw || liveTurns.has(raw.id)))) throw new Error('The chat changed. Review it again.');
  const copy = recoveredChat(raw);
  // First a file of its own. An unsaved version is never given up when this fails.
  const result = await chatTransport.put(copy.id, JSON.stringify(copy), 0);
  if (result.conflict) throw new Error('Could not save this copy. Please try again.');
  sessionWriter.adopt(copy, result.rev);
  const replace = localConflict && original === chatOf(raw.id) && !liveTurns.has(raw.id);
  if (replace) sessionWriter.forget(raw.id);
  const sessions = [copy, ...state.sessions.filter(s => s.id !== copy.id && (!replace || s.id !== raw.id))];
  set({ sessions, activeSession: copy.id, reviewChatId: null });
  persistSessions(sessions);
  go('chat', copy.id);
  if (replace) void applyChatChange(raw.id, null, false);
  pushToast('success', 'Saved as a separate chat');
}

export async function deleteDamagedChat(id: string) {
  try {
    await chatTransport.remove(id);
    set({ damagedChats: state.damagedChats.filter(d => d !== id) });
    pushToast('success', tr('{0} was deleted. Your other chats are not affected.', [`${id}.json`]));
  } catch (e) {
    pushToast('error', 'The chat file could not be deleted', errorText(e));
  }
}

export function newSession(): Session {
  const at = isoNow();
  const session: Session = {
    id: uid('s'),
    title: 'New conversation',
    defaultTitle: true,
    createdAt: at,
    updatedAt: at,
    messages: [],
    workspace: state.workspaces.find(w => w.id === state.activeWorkspace)?.path ?? state.workspacePath,
    tokensIn: 0,
    tokensOut: 0,
    // The model is the one the composer shows: that of the open chat, or a choice made before any chat was open.
    preferences: {
      ...state.chatDefaults,
      ...(state.remoteModel ? { remoteModel: state.remoteModel } : {}),
    },
  };
  const sessions = [session, ...state.sessions];
  persistSessions(sessions);
  set({ sessions, activeSession: session.id });
  saveUiResumeSnapshot({ hash: '#/chat/' + session.id, activeSession: session.id, remoteModel: state.remoteModel, previewOpen: null });
  return session;
}

/** The file may be older than the mode this window knows. */
function inMode(session: Session): Session {
  const mode = modeTalks.get(session.id)?.mode;
  return !mode || session.preferences?.mode === mode ? session : { ...session, preferences: { ...session.preferences, mode } };
}
/** Saved by the window that picked it, or that has the reply; the others only show it. */
function showMode(id: string, mode: ChatMode, own: boolean) {
  modeTalk(id).mode = mode;
  const here = chatOf(id);
  if (!here) return;
  const next = inMode(here);
  if (next === here) return;
  if (liveTurns.has(id) || sessionWriter.dirty(here) || (own && !writtenElsewhere(id))) return patchSession(id, () => next, false);
  sessionWriter.adopt(next, sessionWriter.rev(id));
  set({ sessions: state.sessions.map(s => s === here ? next : s) });
}
const UNSURE_MODE = 'Could not confirm the permission change', MODE_NAMES = { chat: 'Chat only', manual: 'Ask first', plan: 'Read only', bypass: 'Auto' };
/** A pick made here waits no more: it was answered, or a newer word took its place. */
function closePick(talk: ModeTalk) {
  const { words } = talk;
  Object.assign(talk, { open: false, words: undefined });
  if (words && !waitsBehind(words)) dismissToast(words);
}
/** A word of the host: its answer to the pick with the number `to`, an event, or the list after a reconnect. The newest counts, a pick made here included. Only
 * the answer ends the wait for an own pick, as the host tells a pick before it is in force. `why`: it could not be, and the chat has its old mode again. */
function hearMode(id: string, { mode, n, why }: { mode: ChatMode; n: number; why?: string }, to?: number) {
  const talk = modeTalk(id), { open } = talk;
  talk.host = mode;
  if (!(n >= talk.n) || (open && n === talk.n && to !== n)) return;
  if (open && why) {
    const names = [tr(MODE_NAMES[talk.mode as keyof typeof MODE_NAMES]), tr(MODE_NAMES[mode as keyof typeof MODE_NAMES]), chatOf(id)?.title ?? ''];
    pushToast('warn', mode === talk.mode ? UNSURE_MODE : tr('{0} could not be set. The chat “{2}” is in {1} again.', names), why);
  }
  closePick(talk); talk.n = n;
  showMode(id, mode, open && !!why);
}
/** Shown at once. Its number is the time, and greater than all that this page has heard of the chat. */
function pickMode(id: string, mode: ChatMode, open: boolean) {
  const talk = modeTalk(id);
  if (!talk.open) talk.host = chatOf(id)?.preferences?.mode ?? 'manual';
  closePick(talk);
  Object.assign(talk, { n: Math.max(Date.now(), talk.n + 1), open });
  showMode(id, mode, true);
  if (open) void tellMode(id, mode, talk);
}
/** Until the host has answered or a newer pick is there. The number lets it hear a pick twice, or two in the wrong order. */
async function tellMode(sessionId: string, mode: ChatMode, talk: ModeTalk) {
  const { n } = talk, open = () => talk.n === n && talk.open && !!chatOf(sessionId);
  later(modeWaits.warn, () => { if (open()) holdToast(talk.words = pushToast('warn', UNSURE_MODE, liveTurns.has(sessionId) || writtenElsewhere(sessionId) ? 'Until then a running reply goes on in the mode before. Press Stop to end it.' : undefined)); });
  for (let wait = modeWaits.again; open(); wait = Math.min(wait * 2, modeWaits.most)) {
    try {
      const has = await api.post<{ mode: ChatMode; n: number; why?: string; waiting?: number }>('/api/chat/mode', { sessionId, mode, n }, AbortSignal.timeout?.(modeWaits.most));
      hearMode(sessionId, has, n);
      if (has.waiting) pushToast('info', 'Earlier requests still need your approval.');
      break;
    } catch (error) {
      const said = error instanceof ApiError ? error.body as { error?: string; mode?: ChatMode; n?: number } | undefined : undefined;
      if (!said?.error) { await new Promise<void>(resolve => later(wait, resolve)); continue; }   // no word of the host
      hearMode(sessionId, { mode: said.mode ?? talk.host!, n: said.n ?? n, why: messageOf(error) }, n);
      break;
    }
  }
  if (talk.n === n) closePick(talk);   // also when the chat was deleted
}

export function setChatPreferences(id: string | undefined, preferences: NonNullable<Session['preferences']>) {
  const sessionId = id ?? newSession().id, { mode, ...rest } = preferences;
  if (Object.keys(rest).length && !answeredElsewhere(sessionId)) patchSession(sessionId, s => ({ ...s, preferences: { ...s.preferences, ...rest } }), false);
  if (!mode) return;
  const here = chatOf(sessionId);
  // Chat only cannot take the tools from an agent that works.
  if (mode === 'chat' && here?.preferences?.mode !== 'chat' && (liveTurns.has(sessionId) || writtenElsewhere(sessionId))) { pushToast('info', 'Stop this reply or wait for it to finish before switching to Chat only.'); return; }
  // Before its first message the host knows nothing of a chat: the message brings the mode.
  pickMode(sessionId, mode, !!(here?.summary ?? here?.messages.length));
}
export function setPreviewTabClosed(sessionId:string|undefined, artifactId:string, closed:boolean, selected:string|null) {
  if(!sessionId)return;
  patchSession(sessionId,s=>({...s,closedPreviews:closed?[...new Set([...(s.closedPreviews??[]),artifactId])]:(s.closedPreviews??[]).filter(id=>id!==artifactId),previewOpen:selected??undefined}),false);
}
/** The chat forgets which preview was open, so the next start does not open the panel again. The tabs stay. */
export function setPreviewPanelClosed(sessionId: string | undefined) {
  if (!sessionId) return;
  if (hasActiveBrowserView(sessionId)) void closeBrowserSession(sessionId);
  patchSession(sessionId, s => s.previewOpen === undefined ? s : { ...s, previewOpen: undefined }, false);
}

/** For a look at the subagent interface in the design build. */
export function createSubagentExample() {
  const session = newSession(); const now = Date.now();
  patchSession(session.id, s => ({ ...s, title: 'Subagent preview', showcase: true, showcaseAgentStates: true,
    agents: [
      {id:'example-layout',name:'Layout review',description:'Checking spacing and component alignment.',status:'working',durationMs:39000,tokens:12600,updatedAt:now},
      {id:'example-interactions',name:'Interaction review',description:'Checking menus, controls and keyboard navigation.',status:'working',durationMs:21000,tokens:8400,updatedAt:now},
      {id:'example-copy',name:'Copy review',description:'Labels and descriptions reviewed.',status:'completed',durationMs:18000,tokens:4200,updatedAt:now},
    ], messages: [{id:uid('m'),role:'assistant',at:new Date(now).toISOString(),example:true,content:'Open the subagent count above to inspect this example run. Each row shows status, token usage and elapsed time.'}]
  }));
  go('chat', session.id);
}

/** The first message is what the task found and did (task-handover.ts). */
export function continueTaskInNewChat(task: Task, message = taskHandoverMessage(task)) {
  const session = newSession();
  go('chat', session.id);
  void sendMessage(message, { title: taskHandoverTitle(task), markdown: true });
}

export function clearUnavailableSelection() {
  if (state.activeSession || state.openingChat) set({ activeSession: null });
}

/** In its own workspace, without an empty chat in the history. */
export function resumeNewDraft(source: 'command' | 'history') {
  if (!state.activeSession && !state.openingChat) {
    if (source === 'history') return false;
    const current = parseLocation(window.location.hash);
    if (current.route === 'chat' && !current.param) return false;
  }
  if (!hasNewDraft(state.activeWorkspace, source)) return false;
  clearUnavailableSelection();
  saveUiResumeSnapshot({ hash: '#/chat', activeSession: null, remoteModel: state.remoteModel, previewOpen: null });
  return true;
}

const opening = new Map<string, Promise<Session | null>>();
const recentBodies = new Set<string>();

/** The same, for callers that only know that a chat may not be loaded yet (#11424). */
export const ensureSessionLoaded = (id: string) => ensureFullChat(id);

/** Search titles and messages of every chat on the host, loaded or not (#11424). */
export async function searchChatsOnHost(query: string): Promise<string[]> {
  if (!query.trim() || !chatTransport.search) return [];
  try {
    const result = await chatTransport.search(query, { includeArchived: true });
    return Array.isArray(result?.ids) ? result.ids : [];
  } catch { return []; }
}

/** One shared read per chat. After an await, the revision and the row's
 * identity both have to match before we may replace anything on screen. */
export function ensureFullChat(id: string): Promise<Session | null> {
  const row = chatOf(id);
  if (!row || row.trashedAt || deletedChats.has(id)) return Promise.resolve(null);
  if (!row.summary) return Promise.resolve(row);
  const existing = opening.get(id);
  if (existing) return existing;
  const read = chatTransport.get(id).then(async got => {
    const current = chatOf(id);
    if (!current || current.trashedAt || deletedChats.has(id)) return null;
    if (!current.summary) return current;
    if (!got || got.rev < sessionWriter.rev(id) || got.rev < (outstanding.get(id)?.rev ?? 0) || sessionWriter.deleting(id)) throw new Error('Chat unavailable');
    const full = inMode(fixSession(got.session));
    sessionWriter.adopt(full, got.rev, got.session);
    recentBodies.delete(id);
    recentBodies.add(id);
    set({ sessions: state.sessions.map(s => s.id === id ? full : s),
      historyFailures: state.historyFailures.filter(key => key !== id) });
    void askCardEnds(id);
    if (got.session.messages.at(-1)?.streaming) await followAnswer(id);
    return full.trashedAt ? null : full;
  }).catch(() => {
    if (state.sessions.some(s => s.id === id && s.summary)) {
      set({ historyFailures: [...new Set([...state.historyFailures, id])] });
      pushToast('error', 'Could not open this chat', undefined, { label: 'Retry', run: () => selectSession(id) });
    }
    return null;
  }).finally(() => opening.delete(id));
  opening.set(id, read);
  return read;
}

function loadBeforeEdit(id: string, edit: () => void) {
  const row = chatOf(id);
  if (movingChats.has(id) || row?.trashedAt) return true;
  if (!row?.summary) return false;
  void ensureFullChat(id).then(full => { if (full && state.sessions.includes(full)) edit(); });
  return true;
}

/** Approximate in-memory footprint of a loaded chat, including reasoning and tool payloads (ALL-07). */
export function estimateSessionChars(s: Session): number {
  let total = 0;
  for (const m of s.messages) {
    total += m.content?.length ?? 0;
    if (m.reasoning) total += m.reasoning.length;
    if (m.tools?.length) {
      for (const tool of m.tools) {
        total += (tool.result?.length ?? 0) + (tool.preview?.length ?? 0) + (tool.effect?.length ?? 0) + (tool.target?.length ?? 0) + (tool.ask?.detail?.length ?? 0);
      }
    }
  }
  return total;
}

function trimOpenedChats(active: string) {
  const incremental = !!chatTransport.incremental?.();
  recentBodies.delete(active);
  recentBodies.add(active);
  const rows = new Map(state.sessions.map(s => [s.id, s]));
  const order = [...recentBodies].reverse();
  const seen = new Set(order);
  for (const s of state.sessions) if (!s.summary && !seen.has(s.id)) order.push(s.id);
  let left = 16_000_000, slots = 6, changed = false;
  for (const id of order) {
    const s = rows.get(id);
    if (!s || s.summary) { recentBodies.delete(id); continue; }
    if (id === active || busyChat(id) || !sessionWriter.rev(id) || sessionWriter.dirty(s)
      || !sessionWriter.canEvict(id) || state.chatVersions.includes(id) || state.parked[id]?.length || s.messages.at(-1)?.interrupted) continue;
    left -= estimateSessionChars(s);
    if (left > 0 && (!incremental || slots-- > 0)) continue;
    const { messages, ...meta } = s;
    const answer = [...messages].reverse().find(m => m.role === 'assistant' && !m.local);
    const rev = sessionWriter.rev(id);
    const row: Session = { ...meta, messages: [], unloaded: true, summary: {
      revision: rev,
      messageCount: messages.length, photoIds: messages.flatMap(m => m.photos?.map(p => p.id) ?? []),
      preview: answer?.content.slice(0, 180) ?? '', needsRecovery: false, latestFinishedAt: latestFinishedAt(messages),
      boardMessages: answer ? [{ id: answer.id, role: answer.role, content: answer.content.slice(0, 280),
        at: answer.at, error: answer.error, stopped: answer.stopped, goalEnd: answer.goalEnd, appLines: answer.appLines }] : [],
    } };
    sessionWriter.adopt(row, rev);
    recentBodies.delete(id);
    rows.set(id, row);
    changed = true;
  }
  if (changed) set({ sessions: [...rows.values()] });
}

export function selectSession(id: string) {
  const target = chatOf(id);
  if (!target || target.trashedAt) return;
  if (target.summary) {
    if (state.openingChat === id) return;
    set({ openingChat: id });
    void ensureFullChat(id).then(full => {
      if (state.openingChat !== id) return;
      if (full) selectSession(id);
      else { set({ openingChat: null }); if (state.activeSession) sendLater(state.activeSession); }   // still here
    });
    return;
  }
  const workspace = workspaceIdForSession(state.workspaces, target);
  const change = workspace && workspace !== state.activeWorkspace;
  set(change ? { activeSession: id, activeWorkspace: workspace } : { activeSession: id });
  saveUiResumeSnapshot({ activeSession: id, remoteModel: state.remoteModel, previewOpen: target.previewOpen ?? null });
  if (change) void loadWorkspaceFiles();
  markRead(id);
  trimOpenedChats(id);
  if (target.messages.at(-1)?.streaming && !liveTurns.has(id)) void followAnswer(id); else sendLater(id);
}

export function markRead(id: string) {
  const at = isoNow();
  set({ sessions: state.sessions.map(s => s.id === id ? sessionWriter.markRead(s, at) : s) });
}

export function isUnread(s: Session, activeSession: string | null): boolean {
  if (s.id === activeSession) return false;
  if (!s.lastReadAt) return (s.summary?.messageCount ?? s.messages.length) > 0;
  return s.updatedAt > s.lastReadAt;
}

export function deleteSession(id: string) {
  if (busyChat(id) || movingChats.has(id)) return;
  if (trashNotice) { dismissToast(trashNotice); trashNotice = undefined; }
  const removed = chatOf(id);
  if (removed) {
    recordDeletion(id);
    sessionWriter.queueDelete(id, result => {
      const photos = (s: Session) => s.summary?.photoIds ?? s.messages.flatMap(m => (m.photos ?? []).map(p => p.id));
      const kept = new Set([...state.sessions.flatMap(photos), ...pendingChatPhotos().map(p => p.id), ...state.sessions.flatMap(s => pendingChatPhotos(s.id).map(p => p.id))]);
      // A pending browser recovery or a damaged file can hold the only other reference.
      if (state.damagedChats.length || state.newerChats.length || state.historyFailures.length || browserStorage.getItem(PENDING_KEY)) return;
      // A row made from the index alone may use the same picture (a branch does); only the host can tell then.
      if (!result?.orphans && state.sessions.some(s => s.summary?.partial)) return;
      const orphans = (result?.orphans ?? photos(removed)).filter(pid => !kept.has(pid));
      if (orphans.length) void deleteStoredChatPhotos(orphans);
    });
  }
  const sessions = state.sessions.filter((s) => s.id !== id);
  persistSessions(sessions);
  set({ sessions, activeSession: state.activeSession === id ? null : state.activeSession });
  if (hasActiveBrowserView(id)) void closeBrowserSession(id);
  else forgetBrowserView(id);
  dropChatPhotoQueue(id);
  clearDraftFiles(id);
  planDrafts.delete(id);
  pauseWaiting(id);
}

/** False: it works, or it is there already. */
export function moveSession(id: string, workspaceId: string): boolean {
  if (answeredElsewhere(id) || busyChat(id) || loadBeforeEdit(id, () => moveSession(id, workspaceId))) return false;
  const result = moveSessionToWorkspace(state.sessions, id, state.workspaces, workspaceId, new Set(liveChatIds()));
  if (result.refused) return false;
  persistSessions(result.sessions);
  const follow = state.activeSession === id && state.activeWorkspace !== workspaceId;
  set(follow ? { sessions: result.sessions, activeWorkspace: workspaceId } : { sessions: result.sessions });
  if (follow) void loadWorkspaceFiles();
  return true;
}

export function renameSession(id: string, title: string) {
  if (answeredElsewhere(id) || loadBeforeEdit(id, () => renameSession(id, title))) return;
  patchSession(id, s => ({ ...s, title, defaultTitle: false }), false);
}

function patchSession(id: string, fn: (s: Session) => Session, soon = true) {
  const sessions = state.sessions.map((s) => (s.id === id ? fn(s) : s));
  persistSessions(sessions, soon);
  set({ sessions });
}
function patchMessages(id: string, fn: (m: ChatMessage) => ChatMessage) { patchSession(id, s => ({ ...s, messages: s.messages.map(fn) })); }

export function dismissAgent(sessionId: string, agentId: string) {
  patchSession(sessionId, s => ({ ...s, agents: (s.agents ?? []).filter(a => a.id !== agentId), dismissedAgentIds: [...new Set([...(s.dismissedAgentIds ?? []), agentId])].slice(-200) }), false);
}

const runOf = (sessionId: string, runId: string) => chatOf(sessionId)?.timeSkips?.find(r => r.id === runId);
// The clock of an example belongs to the chat: no navigation pauses it.
const timeSkipTimers = new Map<string, ReturnType<typeof setTimeout>>();
function scheduleTimeSkip(sessionId: string, run: TimeSkipRun) {
  const timerId = `${sessionId}:${run.id}`;
  clearTimeout(timeSkipTimers.get(timerId));
  if (run.completedAt || run.job) return;
  timeSkipTimers.set(timerId, setTimeout(() => {
    timeSkipTimers.delete(timerId);
    const current = runOf(sessionId, run.id);
    if (!current || current.startedAt !== run.startedAt || !chatOf(sessionId)?.messages.some(m => m.timeSkipId === run.id && m.role === 'assistant')) return;
    patchSession(sessionId, s => ({ ...s, updatedAt: isoNow(),
      timeSkips: s.timeSkips?.map(r => r.id === run.id ? { ...r, completedAt: run.startedAt + TIME_SKIP_DURATION } : r),
      messages: s.messages.map(m => m.timeSkipId === run.id && m.role === 'assistant' ? { ...m, content: 'The updated result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.' } : m),
    }));
  }, Math.max(0, run.startedAt + TIME_SKIP_DURATION - Date.now())));
}

export function replayTimeSkip(sessionId: string, runId: string) {
  const run = runOf(sessionId, runId);
  if (!run) return;
  const next = { ...run, startedAt: Date.now(), completedAt: undefined, retainedVersion: undefined };
  patchSession(sessionId, s => ({ ...s, timeSkips: s.timeSkips?.map(r => r.id === runId ? next : r),
    messages: s.messages.map(m => m.timeSkipId === runId && m.role === 'assistant' ? { ...m, content: 'Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.' } : m),
  }));
  scheduleTimeSkip(sessionId, next);
}

export function setTimeSkipResult(sessionId: string, runId: string, version: TimeSkipVersion) {
  const run = runOf(sessionId, runId);
  if (!run) return;
  if (run.job) { void keepTimeSkip(sessionId, runId, version); return; }
  const next = withTimeSkipResult(run, version, Date.now());
  if (next === run) return;
  patchSession(sessionId, s => ({ ...s, timeSkips: s.timeSkips?.map(r => r.id === runId ? next : r) }));
}

/* ------------------------------------------------------- Time-skip, for real
   The host changes a copy of the chat's folder and keeps the original until the person chooses. The sidebar follows the job's own record. */
const TS_TERMINAL = ['completed', 'cancelled', 'failed', 'interrupted'];
const TS_WORKING = () => tr('Working on a copy of your files. Follow the progress in the sidebar.');
/** The host keeps the originals of a few runs, for two days. */
export const TS_GONE = 'The saved files of this run are gone, so nothing can be put back or kept from it any more.';
const TS_READY = () => tr('The result is ready. Switch between Original and Updated, or compare them side by side.');

function patchRun(sessionId: string, runId: string, fn: (run: TimeSkipRun) => TimeSkipRun, content?: string, more?: Partial<Session>) {
  const s = chatOf(sessionId);
  if (s) shareChange(s, { ...s, ...more, updatedAt: isoNow(),
    timeSkips: s.timeSkips?.map(r => r.id === runId ? fn(r) : r),
    messages: content === undefined ? s.messages : s.messages.map(m => m.timeSkipId === runId && m.role === 'assistant' ? { ...m, content } : m),
  });
}

export function plainTimeSkipError(raw: string | null | undefined): string {
  const text = String(raw ?? '').trim();
  if (!text) return tr('Something went wrong.');
  const afterExit = /\(exit \d+\):\s*([\s\S]*)$/.exec(text);
  const body = (afterExit?.[1] ?? text).replace(/^\w*Error:\s*/, '').trim();
  const changed = /refusing to overwrite: (.+) changed after/i.exec(body);
  if (changed) return tr('These files changed in the meantime, so nothing was overwritten: {0}', [changed[1]]);
  if (/destination changed|refusing to overwrite/i.test(body)) return tr('Your files changed after this trial started, so nothing was overwritten. Run Time-skip again.');
  if (/too big/i.test(body)) return tr('This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
  if (/folder of your own/i.test(body)) return tr('Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
  if (/blocked in Settings/i.test(body)) return tr('This folder is blocked in Settings → Tools.');
  if (/Load a model|model first/i.test(body)) return tr('Load a model first, then try Time-skip again.');
  if (/needs the Strata app|could not be reached/i.test(body)) return tr('The assistant could not be reached. Try again.');
  if (/Strata was closed during this run/i.test(body)) return tr('Strata was closed during this run.');
  if (/No such Time-skip run/i.test(body)) return tr(TS_GONE);
  const held = /^Another program is using the folder (.+)\. Close it there/.exec(body), link = /behind a link, so nothing was changed: (.+)$/.exec(body);
  const away = /^The folder (.+) is not there\.$/.exec(body), lost = /^The originals of these files are gone from (.+): (.+)$/.exec(body);
  if (away) return tr('The folder {0} is not there.', [away[1]]);
  if (lost) return timeSkipLostLine(lost[2], lost[1]);
  if (held) return tr('Another program is using the folder {0}. Close it there, then try again.', [held[1]]);
  if (link) return tr('These files lie outside your folder, behind a link, so nothing was changed: {0}', [link[1]]);
  return body.length > 300 ? body.slice(0, 299) + '…' : body;
}

const fewNames = (names: string[]) => names.slice(0, 5).join(', ') + (names.length > 5 ? ', …' : '');
const timeSkipLostLine = (names: string, folder: string) =>
  tr('The originals of these files are gone from {1}: {0}. Move them back there and try again, or put the original back once more to leave these files as they are.', [names, folder]);
export const timeSkipHalfLine = ({ files, folder, lost = [] }: NonNullable<TimeSkipRun['half']>) => {
  const there = files.filter(f => !lost.includes(f));
  return [there.length ? tr('Time-skip could not finish. Your original files are back, except these: {0}. Their originals are in {1}', [fewNames(there), folder]) : '',
    lost.length ? timeSkipLostLine(fewNames(lost), folder) : ''].filter(Boolean).join(' ');
};

function applyTimeSkipEvent(data: Record<string, unknown>) {
  const id = typeof data.id === 'string' ? data.id : '';
  if (!id) return;
  for (const session of state.sessions) {
    const run = session.timeSkips?.find(r => r.job?.id === id);
    if (!run || run.completedAt || !liveTurns.has(session.id)) continue;   // a window that does not follow the run hears of it when the other one saves
    patchRun(session.id, run.id, r => ({ ...r, job: { ...r.job!, ...(typeof data.phase === 'string' ? { phase: data.phase as TimeSkipJob['phase'] } : {}), activity: data.activity as TimeSkipJob['activity'], ...forkFields(data) } }));
  }
}

/** Written under the name of a blocked folder: it never reaches the person's files, so they have to know. */
const timeSkipLeftOut = (names: string[] = []) => (names.length ? tr('Left out, because it is closed to the assistant: {0}', [fewNames(names)]) : '');

function timeSkipEnding(job: TimeSkipJob, files: TimeSkipFile[], leftOut: string): string {
  if (job.phase === 'failed') return tr('Time-skip stopped. {0} Your files were not changed.', [plainTimeSkipError(job.error)]);
  if (job.phase === 'cancelled' || job.phase === 'interrupted') return tr('Time-skip was stopped before it finished. Your files were not changed.');
  if (!files.length) return leftOut ? '' : tr('The assistant did not change anything, so there is nothing to compare. Your files were not changed.');
  // Why there is one version only, and a step that was left out.
  return [job.b?.state === 'done' ? tr('Both versions are ready. Compare A and B, then keep one.') : TS_READY(), ...new Set([job.a?.note, job.b?.note])].filter(Boolean).map(line => tr(line!)).join(' ');
}

function addTimeSkip(sessionId: string, run: TimeSkipRun, ask: Partial<ChatMessage>, answer: Partial<ChatMessage>, more?: Partial<Session>) {
  const at = isoNow(), row = { at, content: '', timeSkipId: run.id };
  patchSession(sessionId, s => ({ ...s, defaultTitle: false, title: s.messages.length ? s.title : shortTitle(run.prompt), updatedAt: at,
    timeSkips: [...(s.timeSkips ?? []), run], ...more,
    messages: [...s.messages, { id: uid('m'), role: 'user', ...row, ...ask }, { id: uid('m'), role: 'assistant', ...row, ...answer }],
  }));
}

async function startTimeSkipReal(prompt: string, { shown = '/time-skip ' + prompt, attachments, promptOffset }: { shown?: string } & Pick<ChatMessage, 'attachments' | 'promptOffset'> = {}, target = state.activeSession) {
  const sessionId = target ?? newSession().id;
  const owner = state.sessions.find(s => s.id === sessionId);
  // The chat may have been left while it was still loading: its own model and folder, and the reader stays where they went.
  const active = sessionId === state.activeSession;
  const remoteModel = active ? state.remoteModel : owner?.preferences?.remoteModel ?? null;
  const workspaceId = active ? state.activeWorkspace : workspaceIdForSession(state.workspaces, owner) ?? state.activeWorkspace;
  const history = earlierTalk(chatOf(sessionId)).map(m => ({ role: m.role, ...workDone(m), content: m.content }));
  const run: TimeSkipRun = { id: uid('ts'), prompt, startedAt: Date.now(),
    job: { id: '', phase: 'queued', attempts: [], checkpoints: [], selectedCheckpoint: null, decision: null, needsUserReview: false, error: null } };
  // The sidebar opens at the end, and only when there is something to compare.
  addTimeSkip(sessionId, run, { content: shown, ...(attachments?.length ? { attachments, promptOffset } : {}) }, { content: TS_WORKING() });
  if (active) go('chat', sessionId);
  markTurn(sessionId, { abort: new AbortController(), agent: false });
  try {
    const started = await api.post<{ run: TimeSkipJob }>('/api/timeskip/start', { prompt, history, sessionId, workspaceId, attempts: 1, ...(remoteModel ? { remoteModel } : {}) });
    patchRun(sessionId, run.id, r => ({ ...r, job: started.run }));
    void followTimeSkip(sessionId, run.id);
  } catch (e) {
    const message = plainTimeSkipError(errorText(e));
    patchRun(sessionId, run.id, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, phase: 'failed', error: message } }), tr('Time-skip could not start. {0}', [message]));
    markTurn(sessionId, null);
  }
}

const followingTimeSkips = new Set<string>();
/** Reads the job's record until it ends. A second call for the same run does nothing. */
export async function followTimeSkip(sessionId: string, runId: string) {
  const key = sessionId + ':' + runId;
  if (followingTimeSkips.has(key)) return;
  followingTimeSkips.add(key);
  let misses = 0;
  const turn = liveTurns.get(sessionId), chat = () => chatOf(sessionId), now = () => runOf(sessionId, runId);
  const end = (job: Partial<TimeSkipJob>, text: string, more?: Partial<Session>) => {
    const over = () => patchRun(sessionId, runId, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, ...job } }), text, more);
    over();
    if (turn && liveTurns.get(sessionId) === turn) markTurn(sessionId, null);
    if (!turn?.looks) return;
    // The window that started the run saves its end. When it is gone, this one does.
    const seen = chat();
    later(cutAnswer.waitMs * (1 + Math.random() / 3), async () => { await applyChatChange(sessionId, null, false); if (chat() === seen || !now()?.completedAt) over(); });
  };
  try {
    for (;;) {
      const run = now();
      if (!run?.job || run.completedAt) return;
      // Without an id the start was never answered: the window went away in that moment.
      if (!run.job.id || misses >= 6) return end({ phase: 'interrupted' }, tr('Time-skip lost contact with the app and stopped. Your files were not changed.'));
      let job: TimeSkipJob | null = null;
      try { job = (await api.get<{ run: TimeSkipJob }>('/api/timeskip/status?id=' + encodeURIComponent(run.job.id))).run; misses = 0; }
      catch { misses += 1; }
      if (job && TS_TERMINAL.includes(job.phase)) {
        let files: TimeSkipFile[] = [], extra: Partial<TimeSkipJob> = {}, leftOut = '';
        // The changed files are what the person came for: ask a few times before saying "nothing to compare". A stopped run has none.
        for (let tryNo = 0; job.phase !== 'cancelled' && tryNo < 4; tryNo++) {
          try {
            const found = await api.get<{ files: TimeSkipFile[]; applyAttempt: number | null; more: number; leftOut?: string[] }>('/api/timeskip/files?id=' + encodeURIComponent(job.id));
            files = found.files; leftOut = timeSkipLeftOut(found.leftOut); extra = { files: found.files, applyAttempt: found.applyAttempt, moreFiles: found.more };
            break;
          } catch { await new Promise(r => setTimeout(r, 700 * (tryNo + 1))); }
        }
        const finished = { ...job, ...forkFields(job as unknown as Record<string, unknown>) };
        // Only a run that changed files opens the comparison.
        return end({ ...finished, ...extra }, [timeSkipEnding(finished, files, leftOut), leftOut].filter(Boolean).join(' '),
          files.length > 0 && !['failed', 'cancelled', 'interrupted'].includes(finished.phase) ? { previewOpen: timeSkipTabId(runId) } : undefined);
      }
      if (job) { const live = { ...job, ...forkFields(job as unknown as Record<string, unknown>) }; patchRun(sessionId, runId, r => ({ ...r, job: { ...r.job!, ...live } })); }
      await new Promise(r => setTimeout(r, 2000));
    }
  } finally { followingTimeSkips.delete(key); }
}

/** Ask the host to stop a running trial. The saved version stays. */
export async function stopTimeSkip(sessionId: string, runId: string, expectedJob?: string) {
  const id = runOf(sessionId, runId)?.job?.id;
  if (id && (!expectedJob || expectedJob === id)) await api.post('/api/timeskip/stop', { id }).catch(() => pushToast('warn', 'Could not stop this job. Try again.'));
}

/** version null: only put the original back. The host copies a version over the original files alone, so one that is there goes out first. */
export async function keepForkVersion(sessionId: string, runId: string, version: TimeSkipVersion | null) {
  const run = runOf(sessionId, runId), id = run?.job?.id;
  if (!run || !id || (run.retainedVersion === (version ?? undefined) && !run.half)) return;
  const kept = (retainedVersion?: TimeSkipVersion) => patchRun(sessionId, runId, r => ({ ...r, retainedVersion, half: undefined }));
  let now = tr('Your files were not changed'), leftOut = '';
  try {
    if (run.retainedVersion || run.half) {
      await api.post('/api/timeskip/apply', { id, restore: true });
      kept();
      now = tr('Your original files are back');
    }
    if (version) { leftOut = timeSkipLeftOut((await api.post<{ apply?: { leftOut?: string[] } }>('/api/timeskip/apply', { id, which: version === 'original' ? 'a' : 'b' })).apply?.leftOut); kept(version); }
    pushToast('success', version ? tr(version === 'original' ? 'Version A is in your files.' : 'Version B is in your files.') : now, leftOut || undefined);
  } catch (e) {
    const half = await readForkVersion(sessionId, runId), line = half ? timeSkipHalfLine(half) : now, why = plainTimeSkipError(errorText(e));
    pushToast('error', line, line.includes(why) ? undefined : why);
  }
}

/** Another window or a new start can have changed which version is in the folder. */
export async function readForkVersion(sessionId: string, runId: string) {
  const find = () => runOf(sessionId, runId), id = find()?.job?.id;
  if (!id) return;
  try {
    const { decision, half } = (await api.get<{ run: { decision?: unknown; half?: TimeSkipRun['half'] | null } }>('/api/timeskip/status?id=' + encodeURIComponent(id))).run;
    const retainedVersion = decision === 'a' ? 'original' : decision === 'b' ? 'updated' : undefined;
    const run = find();
    if (run && (run.retainedVersion !== retainedVersion || JSON.stringify(run.half ?? null) !== JSON.stringify(half ?? null))) patchRun(sessionId, runId, r => ({ ...r, retainedVersion, half: half ?? undefined }));
    return half;
  } catch (e) { if (e instanceof ApiError && e.status === 404 && !find()?.gone) patchRun(sessionId, runId, r => ({ ...r, gone: true, half: undefined })); }   // else the buttons stay as they are
}

export async function keepTimeSkip(sessionId: string, runId: string, version: TimeSkipVersion) {
  const run = runOf(sessionId, runId);
  const job = run?.job;
  if (!run || !job?.id || !TS_TERMINAL.includes(job.phase)) return;
  if (isForkJob(job)) return keepForkVersion(sessionId, runId, version);
  if ((run.retainedVersion ?? 'original') === version) { patchRun(sessionId, runId, r => ({ ...r, retainedVersion: version })); return; }
  try {
    await api.post('/api/timeskip/apply', { id: job.id, ...(version === 'updated' ? { attempt: job.applyAttempt ?? null } : { restore: true }) });
    patchRun(sessionId, runId, r => ({ ...r, retainedVersion: version }));
    pushToast('success', version === 'updated' ? tr('The update is now in your files') : tr('Your original files are back'));
  } catch (e) {
    pushToast('error', tr('Your files were not changed'), plainTimeSkipError(errorText(e)));
  }
}

function startTimeSkipDemo(prompt: string, target = state.activeSession) {
  if (!prompt) { pushToast('info', 'Add a prompt after /time-skip', 'For example: /time-skip Make a launch plan for my app'); return; }
  const active = target === state.activeSession;
  const sessionId = target ?? newSession().id;
  const run: TimeSkipRun = { id: uid('ts'), prompt, startedAt: Date.now() };
  addTimeSkip(sessionId, run, { content: `/time-skip ${prompt}` }, { example: true, content: 'Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks; it doesn’t run your model.' }, { previewOpen: timeSkipTabId(run.id) });
  scheduleTimeSkip(sessionId, run);
  if (active) go('chat', sessionId);
}

function markTurn(sessionId: string, turn: LiveTurn | null) {
  const previous = liveTurns.get(sessionId);
  if (previous?.releaseWakes && previous !== turn) {
    const last = state.sessions.find(s => s.id === sessionId)?.messages.at(-1);
    previous.releaseWakes(!turn && last?.role === 'assistant' && last.requestId === previous.requestId ? last : undefined);
  }
  if (turn) liveTurns.set(sessionId, turn); else liveTurns.delete(sessionId);
  const localLiveChats = [...liveTurns.values()].filter(t => !t.remote).length;
  set({ streaming: !!state.activeSession && liveTurns.has(state.activeSession), liveChats: liveTurns.size, localLiveChats });
  document.documentElement.dataset.streaming = liveTurns.size ? 'true' : 'false';
}

/** The host is asked first: it cancels exactly this chat's turn and answers when it has ended, and the stream closes by itself with what was produced. When the
 * host has nothing to stop, the request is aborted. */
export function stopSession(sessionId: string) {
  const turn = liveTurns.get(sessionId);
  if (!sessionId || !turn) {
    removeAgentAsk(sessionId);
    return;
  }
  turn.stopping = true;
  patchMessages(sessionId, m => m.requestId === turn.requestId && m.role === 'assistant' ? { ...m, stopAsked: true } : m);
  void flushSessions();   // the app may be closed now
  pauseWaiting(sessionId);
  const abort = () => {
    if (liveTurns.get(sessionId) !== turn) return;
    turn.abort.abort();
    removeAgentAsk(sessionId);
  };
  const ask = (left = 60): Promise<void> => api.post<{ stopped: boolean; ended?: string }>('/api/chat/stop', { sessionId, requestId: turn.requestId }).then(
    result => {
      if (!result.stopped && result.ended !== 'unconfirmed') abort();
      // A turn that is slow to end must not leave the chat stuck.
      else setTimeout(() => { if (liveTurns.get(sessionId) === turn) abort(); }, 30000);
    },
    e => left && !(e instanceof ApiError && e.status >= 400 && e.status < 500) ? new Promise(r => setTimeout(r, 500)).then(() => ask(left - 1)) : abort(),   // the call did not arrive and the work goes on: nothing is said to be stopped
  );
  turn.stopAnswer = Promise.race([ask(), new Promise<void>(r => setTimeout(r, 2000))]);   // a late answer holds up nobody
}

/**
 * Stop the open chat's turn. The host is asked first: for an agent turn it cancels exactly this chat's
 * Harness session and answers only once the turn has ended, and the stream then closes by itself with
 * what was produced. For any other turn the host reports nothing to stop and the request is aborted.
 */
export function stopStreaming(id = state.activeSession, requestId?: string) {
  if (!id || id !== state.activeSession) return false;
  const turn = liveTurns.get(id);
  if (!turn || turn.stopping || (requestId && requestId !== turn.requestId)) return false;
  stopSession(id);
  return true;
}

/** Ask again. A reply that failed before it did anything is asked again in the same chat (#8594); any other exchange is kept, and is retried
 * in a branch or opened as a draft for review. */
export async function retryLast(messageId?: string) {
  const source = chatOf(state.activeSession);
  if (!source || state.streaming) return;
  const end = messageId ? source.messages.findIndex(m => m.id === messageId) : source.messages.length - 1;
  let index = end;
  while (index >= 0 && source.messages[index].role !== 'user') index--;
  const user = source.messages[index];
  if (!user) return;
  // A branch has no session of the Harness that could be summarized.
  if (/^\/compact$/i.test(user.content.trim())) return sendMessage('/compact');
  const answer = source.messages[end];
  // A background reply can follow an action under the same question. A live
  // follow-up can also split one request across multiple user messages.
  const requests = new Set<string>();
  let nextQuestion = index + 1;
  while (nextQuestion < source.messages.length && source.messages[nextQuestion].role !== 'user') {
    const requestId = source.messages[nextQuestion++].requestId;
    if (requestId) requests.add(requestId);
  }
  const needsReview = source.messages.some((m, i) => m.role === 'assistant' &&
    ((i > index && i < nextQuestion) || (m.requestId && requests.has(m.requestId))) &&
    (m.tools?.length || m.deliverables?.length || m.planRun));
  if (needsReview) {
    if (rewindTo(user.id) !== null)
      pushToast('info', 'Review before sending', 'Review the message and attachments. Sending again may repeat earlier actions.');
    return;
  }
  const failed = failedExchange();
  if (failed && end === source.messages.length - 1 && !answer?.failedRemote) {
    // The agent's own session still holds the failed turn: it starts again from the history that is sent with the question.
    await api.post('/api/agent/chat/reset', { chatId: failed.sessionId }).catch(() => undefined);
    if (lastAnswer(failed.sessionId) !== answer || liveTurns.has(failed.sessionId)) return;
    await sendMessage(failed.prompt, { target: failed.sessionId, attachments: user.attachments, promptOffset: user.promptOffset, photos: user.photos,
      onAccepted: () => dropFailedExchange(failed.sessionId) });
    return;
  }
  const prompt = rewindTo(user.id, false);
  if (prompt !== null) {
    const branchId = state.activeSession!;
    const branch = chatOf(branchId);
    if (!await folderCopied(branchId)) {
      pushToast('error', 'Retry paused', 'The original folder could not be opened. Check the folder in the new chat before sending.');
      return;
    }
    const current = chatOf(branchId);
    if (!current || current.messages !== branch?.messages || current.preferences !== branch.preferences || liveTurns.has(branchId)) return;
    // Sent as the first time: a command in front of its files (Chat.tsx).
    const typed = user.attachments?.length ? prompt.slice(user.promptOffset ?? 0) : '';
    const command = leadsFiles(typed) ? { shown: prompt } : null;
    await sendMessage(command ? `${typed}\n\n${prompt.slice(0, user.promptOffset).trim()}` : prompt, { target: branchId, retryQuestion: true, attachments: user.attachments, promptOffset: user.promptOffset, photos: user.photos, ...command,
      onRetrySaved: () => {
        if (!answer?.failedRemote || !state.sessions.some(s => s.id === source.id)) return;
        patchSession(source.id, s => ({ ...s, messages: s.messages.map(m => m.id === answer.id && m.requestId === answer.requestId
          ? { ...m, retriedIn: branchId } : m) }));
      } });
  }
}

/** The open chat's last question, when the answer under it failed. */
function failedExchange(): { prompt: string; sessionId: string } | null {
  const sessionId = state.activeSession;
  const chat = chatOf(sessionId);
  if (!sessionId || !chat || state.streaming) return null;
  const reply = chat.messages[chat.messages.length - 1], ask = chat.messages[chat.messages.length - 2];
  return reply?.role === 'assistant' && reply.error && ask?.role === 'user' ? { prompt: ask.content, sessionId } : null;
}
/** The failed question and its error leave the chat, so that asking again does not show the question twice. */
function dropFailedExchange(sessionId: string) {
  patchSession(sessionId, s => ({ ...s, messages: s.messages.slice(0, -2) }));
}
/** The conversation no longer fits: summarise, then ask for the answer. A summary keeps the newest message, so the refused question is not sent again: a large
 * one twice would not fit either. */
export async function summarizeAndContinue() {
  const failed = failedExchange();
  if (!failed) return;
  const target = failed.sessionId;
  await sendMessage('/compact', { target });
  const reply = lastAnswer(target);
  // A busy or empty Harness session also returns a translated status and done.
  // Only an actual summary can authorize the second request.
  if (reply?.compacted && reply.completedAt != null && !reply.error && !reply.streaming && !reply.stopped && !reply.interrupted)
    await sendMessage('Please answer my last message now.', { target });
}

/** The message is too large: the host makes it small enough (a file in the chat's folder, or a shortened preview), and that goes in its place. */
export async function sendOversized(mode: 'file' | 'preview') {
  const failed = failedExchange();
  if (!failed) return;
  const original = lastAnswer(failed.sessionId);
  let reply: { message?: string };
  try {
    const native = nativeState();
    reply = await api.post<{ message?: string }>('/api/chat/oversize', { sessionId: failed.sessionId, mode, text: failed.prompt, nativeModelId: native?.instances.length ? native.defaultId : undefined });
  } catch {
    pushToast('error', 'The message could not be prepared. Try a shorter message.');
    return;
  }
  if (!reply.message || !original || lastAnswer(failed.sessionId) !== original || liveTurns.has(failed.sessionId)) return;
  await sendMessage(reply.message, { target: failed.sessionId, onAccepted: () => dropFailedExchange(failed.sessionId) });
}

export function startNewChat() { go('chat', newSession().id); }

/** A branch made before the first save would miss a later rejection on the source chat. */
export function branchLimit(sessionId?: string | null) {
  return sessionId ? liveTurns.get(sessionId)?.pendingQuestionAt ?? Infinity : Infinity;
}

/**
 * Forks a conversation at a message, leaving the original untouched.
 *
 * The alternative people reach for is duplicating the whole session and
 * deleting messages by hand, which loses the original. Branching keeps both:
 * the new session carries the history up to the chosen turn and diverges there.
 */
export function branchFrom(messageId: string, customTitle?: string): string | null {
  const source = chatOf(state.activeSession);
  if (!source) return null;
  const at = source.messages.findIndex((m) => m.id === messageId);
  if (at < 0 || at >= branchLimit(source.id)) return null;

  // Keep the rejection together with the question, even when branching
  // from that bubble. Otherwise the new chat could send it as past context.
  const history = source.messages.slice(0, at + (source.messages[at + 1]?.unsent ? 2 : 1));
  const now = new Date().toISOString();
  const named = customTitle?.trim();
  const branch: Session = {
    ...source,
    archived: false, archivedAt: undefined, trashedAt: undefined, pinned: false, loop: undefined,
    id: uid('s'),
    waitingInputs: undefined,
    agents: settleAgents(source.agents),
    title: named ? named : nextBranchTitle(source.title, state.sessions.map(s => s.title)),
    sourceSessionId: source.id,
    defaultTitle: false,
    createdAt: now,
    updatedAt: now,
    messages: history.map(m => ({ ...detachedMessage(m), id: uid('m') })),
    tokensIn: 0,
    tokensOut: history.reduce((n, m) => n + (m.tokens ?? 0), 0),
    statsAvailable: false,
  };
  const sessions = [branch, ...state.sessions];
  persistSessions(sessions);
  set({ sessions, activeSession: branch.id });
  for (const run of branch.timeSkips ?? []) { scheduleTimeSkip(branch.id, run); void followTimeSkip(branch.id, run.id); }
  // An address that names a chat wins over `activeSession`.
  navigate('chat', branch.id);
  void copyChatFolder(source.id, branch.id);
  return branch.id;
}

/** An ordinary message: the chat should show it. */
export async function continueLast() {
  if (!state.activeSession || state.streaming) return;
  const last = chatOf(state.activeSession)?.messages.at(-1);
  if (!last || last.role !== 'assistant' || !last.content.trim()) return;
  await sendMessage('Continue from where you left off. Do not repeat what you have already written.');
}

/** A branch that ends just before this message. Returns its text. */
export function rewindTo(messageId: string, edit = true): string | null {
  if (state.streaming) return null;
  const source = chatOf(state.activeSession);
  const at = source?.messages.findIndex(m => m.id === messageId) ?? -1;
  if (!source || at < 0) return null;
  const question = source.messages[at];
  const prompt = edit ? visiblePrompt(question) : question.content;
  const branchId = branchFrom(messageId);
  if (!branchId) return null;
  patchSession(branchId, s => ({ ...s, messages: s.messages.slice(0, at), tokensIn: 0, tokensOut: s.messages.slice(0, at).reduce((n, m) => n + (m.tokens ?? 0), 0) }));
  if (edit) {
    restoreMessageFiles(branchId, question);
    const key = `strata.chat-draft.${branchId}`;
    try { sessionStorage.setItem(key, prompt); } catch { pushToast('warn', 'The draft could not be saved'); }
    syncDraftToResume(key, prompt);
  }
  return prompt;
}

export function exportConversation() {
  const session = chatOf(state.activeSession);
  if (!session) return;
  const text = '# ' + session.title + '\n\n' + session.messages.map(m => '## ' + m.role + '\n\n' + (m.role === 'assistant' ? tidyAnswer(inWords(m).content) : m.content)).join('\n\n');
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
  const a = document.createElement('a'); a.href = url; a.download = (session.title.replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, ' ').trim().slice(0, 60) || tr('Chat')) + '.md';
  document.body.append(a); a.click(); a.remove();
  // Browsers begin to read it a moment later.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------------------------------------------------------------- /loop
   The scheduler is lib/loop-runner.ts; this is the part that talks to the chat. */

/** Of the app itself: never sent to the model. */
function addNote(sessionId: string, content: string) {
  const at = isoNow();
  patchSession(sessionId, s => ({ ...s, updatedAt: at, messages: [...s.messages, { id: uid('m'), role: 'assistant', at, content, local: true }] }));
}

const lastAnswer = (sessionId: string, requestId?: string) => chatOf(sessionId)?.messages.findLast(m => m.role === 'assistant' && !m.local && (!requestId || m.requestId === requestId));

const loopScheduler = new LoopScheduler({
  async send(sessionId, { text, shown, beside }) {
    const before = lastAnswer(sessionId)?.id;
    await sendMessage(beside ? `${text}\n\n${beside.front.trim()}` : text, { target: sessionId, fromLoop: true, shown: (beside?.front ?? '') + shown, title: shortTitle(shown), attachments: beside?.attachments, promptOffset: beside?.front.length });
    // A cut answer may go on in the host, and the page takes it over again: that is still this run. Without the wait the loop would send twice.
    const cut = lastAnswer(sessionId);
    for (let i = 0; i < 60 && cut?.interrupted && cut.id !== before && (liveTurns.has(sessionId) || lastAnswer(sessionId)?.interrupted); i++) {
      if (liveTurns.has(sessionId) || state.connection !== 'live') i = 0;
      await new Promise(r => setTimeout(r, 500));
    }
    const answer = lastAnswer(sessionId, cut?.requestId);   // the person may have asked something meanwhile
    if (!answer || answer.id === before || answer.streaming) return { answered: false, text: '', failed: false };
    if (answer.stopped) return { answered: true, text: '', failed: false, stopped: true };
    return { answered: true, text: inWords(answer).content ?? '', failed: answer.completedAt == null || !!answer.error || !!answer.interrupted };
  },
  note: addNote,
  exists: sessionId => !!chatOf(sessionId),
  ready: async sessionId => !(await api.get<{ paused?: boolean }>('/api/agent/status').catch(() => null))?.paused && !liveTurns.has(sessionId),   // paused for an update
  ended: text => { if (state.approvalNotify && !windowInFront()) void showNotice({ title: "Strata", body: text }); },
  now: () => Date.now(),
  setTimer: (fn, ms) => setTimeout(fn, ms),
  clearTimer: handle => clearTimeout(handle as ReturnType<typeof setTimeout>),
  track: (sessionId, loop) => { holdLoop(sessionId, loop.state === 'running'); patchSession(sessionId, s => ({ ...s, loop })); },
});
const loopLocks = new Map<string, () => void>();
function holdLoop(id: string, on: boolean) {
  if (!on) { loopLocks.get(id)?.(); loopLocks.delete(id); return; }
  const release = loopLocks.has(id) ? undefined : lockLoop(id);
  if (release) loopLocks.set(id, release);
}

export function loopIsRunning(sessionId: string | null): boolean { return loopScheduler.isRunning(sessionId); }

/* ------------------------------------------------------------- task board */

export function liveChatIds(): string[] { return [...liveTurns.keys()]; }
export function loopChatIds(): string[] { return loopScheduler.ids(); }

export function stopChat(id: string) { stopSession(id); }

/** The same line as after /loop stop. */
export function stopLoop(id: string) {
  if (loopScheduler.stop(id)) addNote(id, tr('The loop is stopped.'));
}

/** Off the board until something newer goes wrong. */
export function dismissChat(id: string) { patchSession(id, s => ({ ...s, ackedAt: isoNow() }), false); }

/** For the board. Only a live card has an approval behind it. */
export async function answerChatTool(sessionId: string, messageId: string, toolId: string, approved: boolean, requestedAt?: number): Promise<boolean> {
  const tool = rowOf(sessionId, messageId)?.tools?.find(t => t.id === toolId);
  if (!tool?.live || tool.state !== 'proposed') return false;
  return answerAgentTool(sessionId, messageId, tool, approved, true, requestedAt);
}

export function continueChatInNewChat(sessionId: string, preview?: string) {
  const old = chatOf(sessionId);
  if (!old) return;
  const session = newSession();
  go('chat', session.id);
  void sendMessage(preview ?? chatHandoverMessage(old), { title: chatHandoverTitle(old), markdown: true });
}

async function runLoopCommand(command: LoopCommand, beside?: LoopFiles) {
  const sessionId = state.activeSession ?? newSession().id;
  const say = (content: string) => { addNote(sessionId, content); go('chat', sessionId); };
  if (command.kind === 'help') { say(tr(command.problem) + '\n\n' + tr(LOOP_USAGE)); return; }
  // No line in the chat here: this window's save would get in the way of the window that is answering.
  if (!loopScheduler.isRunning(sessionId) && (await lockedLoops()).has(sessionId)) {
    pushToast('info', 'The loop of this chat runs in another window', 'Open this chat in that window and type /loop stop there.');
    return;
  }
  const none = tr('No loop is running in this chat.');
  if (command.kind === 'status') { say(loopScheduler.describe(sessionId) ?? none + '\n\n' + tr(LOOP_USAGE)); return; }
  if (command.kind === 'stop') { say(loopScheduler.stop(sessionId) ? tr('The loop is stopped.') : none); return; }
  go('chat', sessionId);
  await loopScheduler.start(sessionId, { ...command, beside });
}

const askingHost = new Set<string>();
/** No message is sent and no bubble is added. */
export async function resumeGoal() { await sendMessage('', { goalAction: 'resume' }); }

/** The host answers with the message that does the work, which goes out as an ordinary turn. */
const pendingApprovals = new Set<string>();
export async function approvePlan(sessionId: string, planId: string) {
  const owner = chatOf(sessionId);
  if (!owner || pendingApprovals.has(sessionId) || liveTurns.has(sessionId)) return;
  const unavailable = state.connection === 'live' && noModelNotice(nativeState(), {
    remote: remoteReadiness(state.providers, sessionId === state.activeSession ? state.remoteModel : owner.preferences?.remoteModel, state.providersLoading),
    libraryLoaded: !!state.library?.loaded,
  });
  if (unavailable) { pushToast('info', unavailable.title, unavailable.message); return; }
  pendingApprovals.add(sessionId);
  try {
    const { prompt } = await planApprove(sessionId, planId);
    const current = chatOf(sessionId);
    if (!current) return;
    if (!prompt || current.preferences !== owner.preferences || current.messages !== owner.messages || liveTurns.has(sessionId)) {
      planNotStarted(sessionId, planId);
      pushToast('warn', 'The chat changed during approval', 'Review the approved plan before starting it.');
      return;
    }
    let accepted = false;
    await sendMessage(prompt, { target: sessionId, approvedPlan: planId, shown: tr('Approved the plan.'), onAccepted: () => { accepted = true; } });
    if (!accepted) planNotStarted(sessionId, planId);
  } finally { pendingApprovals.delete(sessionId); }
}

/** Also Resume on a paused plan. */
export async function startPlanGoal(planId: string, target?: string) {
  const sessionId = target ?? state.activeSession;
  const plan = planOf(sessionId);
  if (!sessionId || !plan || plan.id !== planId || pendingApprovals.has(sessionId) || liveTurns.has(sessionId)) return;
  const preferences = chatOf(sessionId)?.preferences;
  if (preferences?.mode === 'chat' || preferences?.agent === false) {
    pushToast('info', 'This chat runs without an agent', 'A continuous goal needs the agent. Check this chat’s mode first.');
    return;
  }
  await sendMessage('', { planId, planRevision: plan.updatedAt, target: sessionId });
}

export async function sendMessage(text: string, options: {
  /** A delayed handoff must never follow the selected conversation or consume its pending input. */
  target?: string;
  /** The person's own message for this chat, whichever chat is open by the time it is ready to go: its messages are loaded first. */
  sessionId?: string; composer?: boolean; retryQuestion?: boolean; onRetrySaved?: () => void; onUnsent?: (sessionId: string) => void; waitingId?: string; onAccepted?: () => void;
  attachments?: ChatMessage['attachments']; promptOffset?: number; photos?: ChatMessage['photos'];
  approvedPlan?: string; planRevision?: string; liveRequest?: boolean; follower?: boolean; fromLoop?: boolean; goalAction?: 'resume'; planId?: string; shown?: string; title?: string; markdown?: boolean; reattach?: string; requestId?: string; wake?: boolean } = {}) {
  // `reattach`: a turn that the host still runs for this chat (or finished while the page was away) is taken over again, not started.
  const reattach = options.reattach;
  const target = reattach ?? options.target ?? options.sessionId ?? state.activeSession;
  let owner = target ? state.sessions.find(s => s.id === target) : undefined;
  if (owner?.summary && options.sessionId && !reattach) {
    // Never send without the earlier messages. A chat that cannot be read says so itself, and nothing is sent.
    owner = await ensureFullChat(owner.id) ?? undefined;
    if (!owner) return;
  }
  if (target && (!owner || owner.summary || owner.trashedAt)) return;
  if (target && movingChats.has(target)) return;
  if (!reattach && state.openingChat && (!(options.target || options.sessionId) || options.composer || options.waitingId)) return;
  if (reattach && (!options.requestId || !recoveryOwner(reattach))) return;
  // Every subscription can become a read-only follower at the handshake.
  // Finish this window's edits before suspension can drop its pending save.
  if (reattach && owner && sessionWriter.dirty(owner)) {
    const revision = sessionWriter.rev(reattach);
    const saved = await flushSessions().catch(() => null);
    const current = recoveryOwner(reattach);
    if (!saved || saved.failed.some(f => f.id === reattach) || !current || current.summary ||
        current.messages !== owner.messages || sessionWriter.dirty(current) ||
        !sessionWriter.rev(reattach) || sessionWriter.rev(reattach) < revision) return;
    owner = current;
  }
  if (target && state.sessionSave?.reason === 'conflict' && state.sessionSave.failedIds.includes(target)) {
    if (!reattach) reviewChat(target);
    return;
  }
  // A chat from a removed folder stays readable. Never run its tools in whichever workspace is open.
  if (!reattach && owner && state.workspaces.length && (owner.workspace || state.workspaces.length > 1)
      && !workspaceIdForSession(state.workspaces, owner)) {
    pushToast('info', 'Move chat to another workspace', tr('Choose an available workspace.'));
    return;
  }
  const remoteModel = target === state.activeSession ? state.remoteModel : owner?.preferences?.remoteModel ?? null;
  const engine = nativeState();
  const nativeModelId = engine?.instances.length ? engine.defaultId : undefined;
  const model = state.library?.loaded ?? state.library?.current ?? null;
  const loopNow = target && target === state.activeSession && !options.fromLoop && !reattach && liveTurns.has(target) ? parseLoop(text.trim()) : null;
  if (loopNow?.kind === 'stop' || loopNow?.kind === 'status') { options.onAccepted?.(); await runLoopCommand(loopNow); return; }
  if (target && liveTurns.has(target) && !reattach) {
    // Behind a running goal it waits in the queue; otherwise there is nothing to do but wait.
    const waiting = target, line = text.trim();
    if (waiting && line && !options.planId && !options.goalAction) {
      try { if (!(await queueMessage(waiting, line, liveTurns.get(waiting)?.requestId, value => { if ((value as { command?: string } | undefined)?.command) rememberReceipt(waiting, value); }))) pushToast('info', 'The assistant is still answering', 'Send your message when it has finished.'); }
      catch (e) { pushToast('error', 'The message was not queued', plainError(e)); }
    }
    return;
  }
  const resume = options.goalAction === 'resume', planStart = options.planId;
  // A command stands in front of its files: how long it is, so that no line of a file is read as a part of it.
  const words = options.shown && options.promptOffset ? options.shown.length - options.promptOffset : undefined;
  const loopCommand = target !== state.activeSession || options.fromLoop || resume || planStart || reattach ? null : parseLoop(text.slice(0, words).trim());
  const accepted = () => { if (options.waitingId) forgetWaitingInput(target!, options.waitingId); options.onAccepted?.(); };
  if (loopCommand) { accepted(); await runLoopCommand(loopCommand, words ? { front: options.shown!.slice(0, options.promptOffset), attachments: options.attachments } : undefined); return; }
  const demoPrompt = (target !== state.activeSession && !options.sessionId) || resume || planStart || reattach ? null : timeSkipPrompt(text.trim());
  const remote = remoteReadiness(state.providers, remoteModel, state.providersLoading);
  const why = noModelNotice(engine, { remote, libraryLoaded: demoPrompt === null && !!state.library?.loaded });
  if (why && remoteModel && !reattach) { pushToast('info', why.title, why.message); return; }
  if (demoPrompt !== null) {
    if (demoPrompt && !why) { accepted(); void startTimeSkipReal(demoPrompt, words ? options : {}, target); } else if (state.connection === 'live' && demoPrompt && why) pushToast('info', why.title, why.message);
    else if (state.connection === 'connecting' && demoPrompt) pushToast('info', 'Still starting up', 'Time-skip needs the app to finish starting. Try again in a moment.');
    else { accepted(); startTimeSkipDemo(demoPrompt, target); }
    return;
  }
  // Whatever sent this: with no model to answer, say so and start nothing.
  if (state.connection === 'live' && !reattach) {
    // The first read of the engine has not come back yet: do not say "no model" about something not known.
    if (!nativeState() && !remoteModel && !state.library?.loaded) { pushToast('info', 'Still starting up', 'Strata is still checking your models. Try again in a moment.'); return; }
    if (why) { pushToast('info', why.title, why.message); return; }
  }
  const pictureCheck = pictureStatus(engine, remoteModel, state.providers);
  const fromComposer = options.composer && !reattach;
  const pending = options.photos ?? (fromComposer ? pendingChatPhotos(target) : []);
  if (pending.length && !pictureCheck.ok) { pushToast('error','This model cannot read pictures',tr(pictureCheck.message)); return; }
  const pictures = pending;
  const body=options.attachments?.length ? text : text.trim()||(pictures.length?'Describe this picture.':'');
  if(!body&&!resume&&!planStart&&!reattach)return;

  // Another window may be running this chat. Rows saved here first would make a second version out of that window's answer.
  if (target && !reattach && state.connection === 'live') {
    if (askingHost.has(target)) return;
    askingHost.add(target);
    try {
      const active = await api.get<{ turns: { chatId: string }[] }>('/api/chat/active').catch(() => null);
      if (active?.turns?.some(t => t.chatId === target)) {
        const given = !!options.waitingId && !isDraft(options.waitingId);   // the next goal has begun: they go out behind it (takeOverTurns)
        if (given) markLater(target, [options.waitingId!, ...(state.parked[target] ?? []).map(m => m.id)]);
        pauseWaiting(target);
        if (!options.fromLoop && !given) pushToast('info', 'The assistant is still answering', 'Send your message when it has finished.');
        void takeOverTurns();
        return;
      }
    } finally { askingHost.delete(target); }
    if (liveTurns.has(target)) return;
  }
  // Leave the composer draft recoverable until the host confirms its question.
  if (!fromComposer) options.onAccepted?.();
  const sessionId = target ?? newSession().id;
  const modeShown = () => chatOf(sessionId)?.preferences?.mode;
  // A plan that starts leaves Read only. Its message tells the host so.
  if ((planStart || options.approvedPlan) && modeShown() === 'plan') pickMode(sessionId, 'manual', false);

  // All settings of the turn are read together, before any picture is loaded or uploaded.
  const source = chatOf(sessionId);
  const prefs = source?.preferences;
  const workspaceId = workspaceIdForSession(state.workspaces, source) ?? (sessionId === state.activeSession ? state.activeWorkspace : undefined);
  const quoteSources = takeQuoteSources(body);
  const userMsg: ChatMessage = {
    ...(options.attachments?.length ? { attachments: options.attachments, promptOffset: options.promptOffset } : {}),
    id: uid('m'), role: 'user', content: options.shown ?? body, at: isoNow(),...(pictures.length?{photos:pictures}:{}),...(options.markdown?{markdown:true}:{}),...(quoteSources?{quotes:quoteSources}:{}) };
  // A reply belongs to a request, never just to the last row. A wake is a reply that the host began, and may be here already.
  const lastReply = reattach ? source?.messages.at(-1) : undefined;
  const resumedReply = lastReply?.role === 'assistant' && lastReply.requestId === options.requestId ? lastReply : undefined;
  if (reattach && !options.wake && !resumedReply) return;
  if (options.wake && !options.liveRequest && source?.messages.some(m => m.requestId === options.requestId && m.role === 'assistant') &&
      (!resumedReply || (!resumedReply.interrupted && !resumedReply.streaming && !resumedReply.error))) return;
  const instance = engine?.instances.find(i => i.id === nativeModelId);
  const version = instance
    ? engine?.catalog?.families.find(f => f.sizes.some(s => s.id === instance.model))?.sizes.find(s => s.id === instance.model)?.model
    : state.library?.variants.find(v => v.id === model)?.quant;
  let assistantId = resumedReply?.id ?? uid('m');
  let replayedFollowUps: Set<string> | undefined;
  let requestId = options.requestId ?? uid('req');
  let bound = !!reattach;
  const assistantMsg: ChatMessage = {
    id: assistantId, requestId,
    ...(options.approvedPlan ? { planRun: { id: options.approvedPlan, state: 'pending' as const } } : {}),
    role: 'assistant',
    content: '',
    at: userMsg.at,
    streaming: true,
    remoteModel: !!remoteModel,
    quant: remoteModel || reattach ? undefined : quantLabel(version),
  };

  const previous = source?.messages ?? [];
  const rejected = previous.at(-1), question = previous.at(-2);
  // A later explicit Send can retry this exact draft, never a different
  // attachment selection. Unsent text must not enter any future prompt.
  const replaceUnsent = fromComposer && rejected?.unsent && question?.role === 'user'
    && question.content === body
    && (question.photos ?? []).map(p => p.id).join() === pictures.map(p => p.id).join()
    && (question.attachments ?? []).map(f => f.id).join() === (options.attachments ?? []).map(f => f.id).join();
  // Start with this branch's sent transcript. Never recover an older anchor
  // from outside it or before excluding rejected question/reply pairs.
  const sent = reattach ? [] : talkOf(source);
  const prior = sent.slice(-40);
  const omitted = sent.length - prior.length;
  let interlude = sent.length;
  while (interlude && !sent[interlude - 1].agentTurn) interlude--;
  // A warm session also lacks the last words of a reply that ended with the app.
  if (sent[interlude - 1]?.interrupted) interlude--;
  const first = omitted > 0 ? sent.find(m => m.role === 'user') : undefined;
  const anchor = first && !prior.includes(first) ? visiblePrompt(first) : '';
  // Keep the original question even when it predates the 40-row window.
  // Never resend an older file body or image to make room for its prompt.
  const historyHints = prefs?.agent === false ? undefined : {
    omitted, interlude: Math.max(0, interlude - omitted), interludeOmitted: Math.max(0, omitted - interlude),
    ...(anchor ? { anchor: { role: 'user', pictures: first?.photos?.length, filesOmitted: first?.attachments?.length, clipped: anchor.length > 1500,
      content: anchor.length > 1500 ? anchor.slice(0, 700) + ' […] ' + anchor.slice(-790) : anchor } } : {}),
    rows: prior.map(m => ({ id: m.id, pictures: m.photos?.length, files: m.attachments?.length,
      promptOffset: m.attachments?.length && visiblePrompt(m) ? m.promptOffset : undefined })),
  };
  const provisionalTitle = shortTitle((options.shown ?? body).slice(options.promptOffset ?? 0) || body);
  const shouldAutoTitle = !reattach && !resume && !planStart && !options.title && prior.length === 0 && !source?.messages.length;
  let turnFinished = false;
  let terminal = false;
  let checkpoint: 'matched' | 'conflict' | undefined;
  // The host has only its saved progress of this answer, and the window that asked may hold more: the one with unsaved text of its own (`asked`).
  // 'maybe': a replay began, and its next frame says whether it is such progress.
  let progress: boolean | 'maybe' = false;
  const asked = !!source && sessionWriter.dirty(source);
  let requested = false;
  const turnAbort = new AbortController();
  const turn: LiveTurn = { abort: turnAbort, agent: false, remote: !!remoteModel, requestId, follower: !!options.follower,
    pendingQuestionAt: reattach || resume || planStart ? undefined : previous.length - (replaceUnsent ? 2 : 0),
    context: deliveryContext(source) };
  if (turn.follower) sessionWriter.suspend(sessionId, true);

  // Don't publish a speculative streaming row while checking an interrupted
  // reply. Another chat's flush could write it even if the host answers 404.
  if (fromComposer && pictures.length) retainChatPhotos(pictures);
  markTurn(sessionId, turn);
  if (!resumedReply) patchSession(sessionId, (s) => reattach ? ({
    ...s, messages: [...s.messages, assistantMsg],
  }) : ({
    ...withoutWaitingInput(s, options.waitingId),
    defaultTitle: false,
    title: s.messages.length === 0 && !resume && !planStart ? (options.title ?? provisionalTitle) : s.title,
    updatedAt: isoNow(),
    messages: [...(replaceUnsent ? s.messages.slice(0, -2) : s.messages), ...(resume || planStart ? [] : [userMsg]), assistantMsg],
  }));
  // A running reply is taken over: words that waited for this chat go out behind it. Here, because the turn may begin only after this window's edits were saved.
  if (options.liveRequest && sessionId === state.activeSession) sendLater(sessionId);

  const patchAssistant = (fn: (m: ChatMessage) => ChatMessage) =>
    patchSession(sessionId, s => {
      const i = s.messages.at(-1)?.id === assistantId ? s.messages.length - 1 : s.messages.findIndex(m => m.id === assistantId);
      if (i < 0) return s;
      const prev = s.messages[i];
      const reply = fn(prev);
      if (reply === prev) return s;
      const messages = s.messages.slice();
      messages[i] = reply;
      const finished = Boolean(prev.streaming) && reply.streaming === false;
      return finished ? { ...s, updatedAt: isoNow(), messages } : { ...s, messages };
    });

  const started = performance.now();

  const stagedPdfs = options.attachments?.filter(f => f.kind === 'pdf').map(f => f.name);
  const imageSlots=photoHistorySlots(prior,pictures.length);
  // The answer is drawn at intervals that grow with it. The first visible text comes at once, and what waits is drawn in order before any other frame.
  const waiting: ['reasoning' | 'delta', string][] = [];
  let waitingTimer: ReturnType<typeof setTimeout> | null = null;
  // Text and tool events can precede a throttled host status. Transition on
  // receipt, without spending a host sequence number or repainting per token.
  const reasoningPhase = (thinking: boolean) => patchAssistant(m => {
    const start = m.reasoningStartedAt;
    if (thinking) return start == null ? { ...m, reasoningStartedAt: Date.now() } : m;
    return start == null ? m : { ...m, reasoningStartedAt: undefined,
      reasoningMs: (m.reasoningMs ?? 0) + Math.max(0, Date.now() - start) };
  });
  const phase = (next: string, code = next, args?: Record<string, unknown>) => {
    if (statusOf(sessionId, requestId)?.phase === next) return;
    applyStatusFrame(sessionId, { requestId, phase: next, code, args, inferred: true });
    reasoningPhase(next === 'thinking');
  };
  const applyReasoning = (text: string) => patchAssistant(m => ({
    ...m, reasoning: (m.reasoning ?? '') + text, progressAt: Date.now(),
  }));
  let sampledTokens = false;
  const applyDelta = (text: string) => patchAssistant(m => {
    const content = tidyAnswer(m.content + text);
    const count = Math.ceil((content.length + (m.reasoning?.length ?? 0)) / 4);
    return { ...m, content, ...(m.blocks ? { blocks: appendText(m.blocks, text) } : {}),
      progressAt: Date.now(), tokens: sampledTokens ? m.tokens : count || undefined,
      inputTokens: m.inputTokens ?? Math.ceil((body.length + prior.reduce((n,p) => n + p.content.length, 0)) / 4),
      usageSource: 'estimated' };
  });
  let lastPaint = performance.now();
  const flushWaiting = () => {
    if (waitingTimer !== null) { clearTimeout(waitingTimer); waitingTimer = null; }
    if (waiting.length) lastPaint = performance.now();
    for (const [kind, text] of waiting.splice(0)) if (kind === 'delta') applyDelta(text); else applyReasoning(text);
  };
  let firstAnswer = !resumedReply?.content;
  let answerSize = resumedReply?.content.length ?? 0;
  let codeTail = '';
  let inCode = false;
  const queueText = (kind: 'reasoning' | 'delta', text: string) => {
    if (kind === 'delta') {
      answerSize += text.length;
      const chunk = codeTail + text;
      if ((chunk.match(/```/g)?.length ?? 0) % 2) inCode = !inCode;
      codeTail = chunk.replace(/```/g, '').match(/`{1,2}$/)?.[0] ?? '';
    }
    if (firstAnswer && kind === 'delta' && text.trim()) {
      firstAnswer = false;
      flushWaiting();
      lastPaint = performance.now();
      applyDelta(text);
      return;
    }
    const last = waiting[waiting.length - 1];
    if (last && last[0] === kind) last[1] += text; else waiting.push([kind, text]);
    const foreground = sessionId === state.activeSession && !document.hidden;
    const prose = kind === 'delta' && !inCode && answerSize <= 12000;
    const interval = foreground ? (prose ? 48 : 90) : 180;
    // From the last drawing on, the wait for this piece included.
    waitingTimer ??= setTimeout(flushWaiting, Math.max(0, interval - (performance.now() - lastPaint)));
  };
  try {
    if (!reattach) {
      // The question and the empty reply are saved first: a stale writer must not start work against old history.
      const saved = await flushSessions();
      const failure = saved.failed.find(f => f.id === sessionId);
      // Connection status can lag behind a real refusal, especially on Ask again.
      const needsReceipt = fromComposer || state.ready || state.connection !== 'connecting'
        || !!failure;
      if (needsReceipt && (failure || !sessionWriter.rev(sessionId))) {
        // Continue, handoffs and automated prompts also append a user row.
        // Plan/resume append only a status row, with no preceding new user.
        if (!resume && !planStart) {
          const pending = new Map(state.unsentFailures);
          if (replaceUnsent && rejected) pending.delete(rejected.id);
          pending.set(assistantId, { owner: sessionId, reason: failure?.reason ?? 'offline' });
          set({ unsentFailures: pending });
          // Never reconnect to a request the host was not asked to run.
          patchAssistant(m => ({ ...m, requestId: undefined, streaming: false, unsent: true, error: 'Not sent' }));
          options.onUnsent?.(sessionId);
          return;
        }
        if (failure?.reason === 'conflict') throw new Error('This conversation changed. Review both versions before sending.');
        throw new Error('The question could not be saved. Check chat storage before retrying.');
      }
      if (turn.pendingQuestionAt !== undefined) {
        turn.pendingQuestionAt = undefined;
        markTurn(sessionId, turn);
      }
      if (fromComposer) {
        if (pictures.length) takeChatPhotos(target, pictures);
        options.onAccepted?.();
      }
      await turn.stopAnswer;   // the message never leaves, but what the agent begins by itself has to stop before the chat says Stopped
      if (turn.stopping || turnAbort.signal.aborted) throw new DOMException('Stopped', 'AbortError');
    }
    requested = true;
    options.onRetrySaved?.();
    await streamPost(
      reattach ? '/api/chat/attach' : planStart ? '/api/plan/start-goal' : '/api/chat/stream',
      reattach ? { sessionId, requestId } : {
        sessionId, requestId, historyHints,
        ...(planStart ? { planId: planStart, planRevision: options.planRevision } : {}),
        ...(stagedPdfs?.length ? { stagedPdfs } : {}),
        ...(resume ? { goalAction: 'resume' } : planStart ? {} : { message: body }),
        ...(words ? { words } : {}),
        history:await (async()=>{
          /* A picture the browser no longer has (storage cleared, another browser) is left out and named. */
          let missing=false;
          const built=await Promise.all(prior.map(async(m,index)=>{
            const included=pictureCheck.ok?(m.photos??[]).filter((_,p)=>imageSlots.has(`${index}:${p}`)):[];
            const omitted=(m.photos??[]).filter(p=>!included.includes(p));
            const {found,lost}=await readHistoryPictures(included,photoData);
            if(lost.length)missing=true;
            const text=m.content+(omitted.length?`\n[Earlier pictures: ${omitted.map(p=>p.name).join(', ')}. Their pixels are outside this model's image context; ask to reattach them if needed.]`:'')+lostPicturesNote(lost);
            return {role:m.role,...workDone(m),content:found.length?[{type:'text',text},...found.map(f=>({type:'image_url',image_url:{url:f.url}}))]:text};
          }));
          if(missing)pushToast('warn','Some earlier pictures are missing','Pictures from earlier messages are no longer stored in this browser, so the model does not see them in this answer. Attach them again if they matter.');
          return built;
        })(),
        model, remoteModel, nativeModelId,
        ...(pictures.length ? { imageIds: await uploadChatPhotos(pictures, sessionId) } : {}),
        useTools:prefs?.useTools===true,
        // A chat set to plain talk never runs a tool: the host answers it directly.
        ...(prefs?.agent===false?{agent:false}:{}),
        thinking:prefs?.thinking??((()=>{/* Inkling-2-Mini's default level is Low (0.2.21), Ling-3.2-Air's is Off (it thinks only when asked), the menu shows the same */const n=engine;const i:any=n?.instances.find((x:any)=>x.id===n.defaultId)??n?.instances[0];const is=(arch:string|string[],name:RegExp)=>!remoteModel&&!!i&&((Array.isArray(arch)?arch.includes(i.arch):i.arch===arch)||name.test(String(i.model??i.apiModelId??'')));return is('muse-glimmer',/^(?:muse-glimmer|glimmer-)/i)?'X-High':is('deepseek41',/^deepseek(?:-v4\.1-flash|41)/i)?'High':is('nemochonk',/^nemochonk/i)?'High':is(['hy4flash','hy4-flash'],/^hy4(?:\.1)?-flash/i)?'High':is('qwen4exp_q4_lite',/^qwen4-35b-a3b/i)?'High':is('inkling2_loop',/^inkling-2-mini/i)?'Low':is('ling32',/^ling-3\.2-air/i)?'Off':'Medium';})()),
        thinkingBudget:prefs?.thinkingBudget??0,
        // The mode this chat shows when the message really leaves: it may wait for the event stream (client.ts). A newer pick that only the host knows holds.
        get mode(){return modeShown()??'manual';},get modeN(){return modeTalk(sessionId).n;},
        // So a skill narrowed to another workspace does not fire here.
        workspaceId,
      },
      (frame) => {
        const type = frame.type as string;
        if (terminal || liveTurns.get(sessionId) !== turn || turnAbort.signal.aborted) return;
        // Some frames name the chat but not the request.
        if (typeof frame.chatId === 'string' && frame.chatId !== sessionId) return;
        // A non-Harness engine may assign its own identifier on the handshake.
        if (!bound && (type === 'start' || type === 'queued') && typeof frame.requestId === 'string') {
          if (frame.requestId !== requestId) clearStatus(sessionId, requestId);
          requestId = turn.requestId = frame.requestId;
          bound = true;
        }
        if (frame.requestId && frame.requestId !== requestId) {
          if (type === 'start') throw new Error('The active reply changed. Reopen this chat to reconnect.');
          return;
        }
        if ((reattach && type === 'start') || type === 'turn-owner' || type === 'turn-taken') {
          turn.follower = type === 'turn-taken' || (type === 'start' && frame.follower === true);
          progress = type === 'start' && frame.follower === undefined && !asked && 'maybe';
          sessionWriter.suspend(sessionId, turn.follower || !!progress);
          if (type === 'turn-taken') return;
          if (type === 'turn-owner') {
            sessionWriter.schedule(state.sessions);
            void flushSessions();
            return;
          }
        } else if (progress === 'maybe') {
          progress = type === 'resync' && frame.checkpoint === true;
          if (!progress) { sessionWriter.suspend(sessionId, false); sessionWriter.schedule(state.sessions); }
        }
        // The dock lists completed steps already.
        if (type === 'delta' && frame.completedStepFor && planOf(sessionId)?.id === frame.completedStepFor)
          frame = { ...frame, text: '\n\n' };
        // The app's own sentences in the text: the reply keeps their keys, and inWords shows them in the person's language.
        const said = type === 'delta' ? readLines(frame) : [];
        if (said.length) patchAssistant(m => ({ ...m, appLines: [...(m.appLines ?? []), ...said] }));
        if (type === 'delta' || type === 'reasoning') {
          if (typeof frame.text !== 'string') throw new Error('Response interrupted. The host sent an invalid reply event.');
          if (!frame.text) return;
          if (frame.text.trim()) phase(type === 'reasoning' ? 'thinking' : 'answering');
          queueText(type, frame.text);
          return;
        }
        flushWaiting();
        if (type === 'done' || type === 'error') reasoningPhase(false);
        if (type === 'agent-follow-up' || (type === 'queued-message' && frame.state === 'delivered')) {
          phase('waiting', 'model-working');
          sampledTokens = false;
        }
        if (type === 'agent-question') phase('approval', 'waiting-approval');
        if (type === 'agent-question-end') phase('waiting', 'model-working');
        if (type === 'start' && frame.agent === true) turn.agent = true;
        if (type === 'start' && frame.pick) hearMode(sessionId, frame.pick as { mode: ChatMode; n: number });
        // The host has a turn to take over: the failure that the page wrote when it lost the stream no longer holds.
        if (type === 'start' && frame.resumed === true) patchAssistant(m => ({ ...m, streaming: true, error: undefined, interrupted: undefined, errorCode: undefined, stopped: undefined }));
        if (type === 'queued') {
          if (requestId) patchAssistant(m => ({ ...m, requestId }));
        } else if (type === 'start') {
          if (typeof frame.remoteModel === 'boolean' && turn.remote !== frame.remoteModel) {
            turn.remote = frame.remoteModel;
            set({ localLiveChats: [...liveTurns.values()].filter(t => !t.remote).length });
          }
          if (remoteModel && frame.remoteModel === true && !reattach) observeRemote(remoteModel, 'available');
          patchAssistant((m) => ({
            ...m, demo: frame.demo === true, remoteModel: typeof frame.remoteModel === 'boolean' ? frame.remoteModel : m.remoteModel,
            agentTurn: frame.agent === true || m.agentTurn,
            planRun: m.planRun ? { ...m.planRun, state: 'started' } : undefined,
            requestId,
            model: typeof frame.model === 'string' ? frame.model : m.model,
            quant: frame.remoteModel || m.remoteModel ? undefined : quantLabel(frame.quant) ?? m.quant,
            contextMax: Number.isFinite(frame.contextMax) && Number(frame.contextMax) > 0 ? Number(frame.contextMax) : m.contextMax,
            skillsUsed: Array.isArray(frame.skills) ? frame.skills.map(String) : [],
          }));
        } else if (type === 'memories-used' && Array.isArray(frame.memories)) {
          const memoriesUsed = frame.memories.filter(item => item && typeof item.id === 'string').slice(0, 9)
            .map(({ id, scope, source, updatedAt, stale }) => ({ id, scope, source, updatedAt, stale }));
          patchAssistant(m => ({ ...m, memoriesUsed }));
        } else if (type === 'history-omitted' && frame.limits && typeof frame.limits === 'object') {
          const counts = frame.limits as Record<string, unknown>;
          const count = (key: string) => Math.max(0, Number(counts[key]) || 0);
          patchAssistant(m => ({ ...m, handoffLimits: {
            omitted: count('omitted'), clipped: count('clipped'), pictures: count('pictures'), files: count('files'),
          } }));
        } else if (type === 'resync') {
          if (frame.checkpoint === true && reattach && !asked) { progress = true; sessionWriter.suspend(sessionId, true); }
          patchSession(sessionId, session => {
            const messages = catchUpTurn(session.messages, assistantId, requestId, frame, replayedFollowUps ??= new Set());
            if (frame.checkpoint === true)
              checkpoint = messages !== session.messages ? 'matched' : 'conflict';
            if (messages === session.messages) return session;
            // The app's sentences in the host's text join those the reply has, for every part of the reply.
            const said = readLines(frame);
            if (said.length) for (let i = messages.length - 1; i >= 0 && messages[i].requestId === requestId; i -= 2) messages[i] = { ...messages[i], appLines: [...said, ...(messages[i].appLines ?? []).filter(l => !said.some(s => s.text === l.text))] };
            // The list is the whole one: it replaces what the reply counted before.
            if (Array.isArray(frame.deliverables)) {
              const files = new Map(frame.deliverables.map(readDeliverable).filter(f => f !== null).map((f, i) => [f.abs, { ...f, order: i + 1 }]));
              for (let i = messages.length - 1; i >= 0 && messages[i].requestId === requestId; i -= 2) {
                const m = messages[i];
                if (!m.deliverables?.length) continue;
                const current = m.deliverables.flatMap(old => {
                  const f = files.get(old.abs);
                  files.delete(old.abs);
                  return f ? [f] : [];
                });
                messages[i] = { ...m, deliverables: current };
              }
              const last = messages.length - 1;
              if (files.size) messages[last] = { ...messages[last], deliverables: [...(messages[last].deliverables ?? []), ...files.values()] };
            }
            assistantId = messages.at(-1)!.id;
            const waitingInputs = session.waitingInputs?.filter(m => !replayedFollowUps?.has(m.id));
            const stillStreaming = messages.some(m => m.streaming);
            return { ...session, waitingInputs: waitingInputs?.length ? waitingInputs : undefined, messages, ...(stillStreaming ? {} : { updatedAt: isoNow() }) };
          });
        } else if (type === 'status') {
          if (!applyStatusFrame(sessionId, { ...frame, requestId })) return;
          reasoningPhase(frame.phase === 'thinking');
          // The banner is only the current state. Keep each meaningful change on
          // the reply too, so a quiet non-thinking turn is still inspectable.
          const text = typeof frame.text === 'string' ? frame.text.trim() : '';
          if (text) patchAssistant(m => {
            const now = Date.now();
            const activity = [...(m.activity ?? [])];
            const prev = activity.at(-1);
            const prev2 = activity.at(-2);
            if (prev?.text !== text) {
              if (prev && prev2 && isProgressiveActivityUpdate(prev2.text, text) && isProgressiveActivityUpdate(prev.text, text)) activity.pop();
              activity.push({ text, at: now });
            }
            const finalTextAt = frame.phase === 'answering' && m.tools?.length && m.content.endsWith('\n\n')
              ? m.content.length : m.finalTextAt;
            return { ...m, finalTextAt, activity: activity.slice(-80) };
          });
          // The person is asked: a notification when they want one and look elsewhere.
          const question = `${sessionId}:${String(frame.seq)}`;
          if (frame.code === 'waiting-approval' && lastApprovalNotice !== question) {
            lastApprovalNotice = question;
            const tool = (frame.args as { tool?: unknown } | undefined)?.tool;
            void approvalNeeded(state.approvalNotify, typeof tool === 'string' ? tool : '');
          }
        } else if (type === 'goal') {
          applyGoalFrame(sessionId, frame.goal);
        } else if (type === 'plan') {
          applyPlanFrame(sessionId, frame.plan);
          // The plan card stands in place of this turn's closing text, which is the plan in prose.
          const planned = frame.plan as { id?: unknown } | null;
          if (frame.event === 'proposed' && planned && typeof planned.id === 'string') { const pid = planned.id; patchAssistant(m => ({ ...m, planId: pid })); }
        } else if (type === 'agent-follow-up') {
          const { id, text, at } = (frame.message ?? {}) as { id?: unknown; text?: unknown; at?: unknown };
          if (typeof id === 'string' && replayedFollowUps?.has(id)) return;
          const continuation = recordAgentFollowUp(sessionId, { id, text, at }, assistantId);
          if (continuation) assistantId = continuation;
        } else if (type === 'queued-message') {
          applyQueueFrame(sessionId, frame.queue);
          const sent = frame.message as { id?: unknown; text?: unknown } | undefined;
          const id = typeof sent?.id === 'string' ? sent.id : undefined;
          if (frame.state === 'cancelled' && id) forgetWaitingInput(sessionId, id);
          if (!sent || typeof sent.text !== 'string') return;
          const text = sent.text;
          const here = (id: string) => chatOf(sessionId)?.messages.some(m => m.id === id);
          if (frame.state === 'queued' && id && !here(id))
            rememberWaitingInput(sessionId, { id, text });
          if (frame.state === 'delivered') {
            if (id && (replayedFollowUps?.has(id) || here(id))) return;
            // The waiting copy goes in the very same write that adds the message.
            const before = assistantId; assistantId = uid('m');
            const at = isoNow(), next = continuedReply(rowOf(sessionId, before), assistantId, at);
            const quotes = takeQuoteSources(text);
            patchSession(sessionId, sess => ({ ...withoutWaitingInput(sess, id), messages: [
              ...sess.messages.map(m => m.id === before ? { ...m, streaming: false } : m),
              { id: id ?? uid('m'), role: 'user', content: text, at, ...(quotes ? { quotes } : {}) }, next,
            ] }), false);
          }
        } else if (type === 'queued-release') {
          // `uncertain`: a lost answer is no proof of failure. The text stays for the person and is never sent a second time.
          if (frame.uncertain === true) turn.uncertain = true;
          if (!turn.follower && Array.isArray(frame.messages)) for (const q of frame.messages) {
            if (!q || typeof q.text !== 'string' || typeof q.id !== 'string' || !q.id) continue;
            const input = { id: q.id, text: q.text };
            if (chatOf(sessionId)?.messages.some(m => m.id === q.id)) continue;
            rememberWaitingInput(sessionId, input);
            if (frame.uncertain === true) {
              patchSession(sessionId, s => ({ ...s, waitingInputs: s.waitingInputs?.map(m => m.id === q.id ? { ...m, uncertain: true } : m) }), false);
            } else if (!turn.stopping) enqueueWaiting(sessionId, input);
          }
          applyQueueFrame(sessionId, frame.queue);   // what stays: words that were held
        } else if (type === 'notice') {
          // The host says why this chat is not using the agent. One toast per reason per page load.
          const code = String(frame.code ?? 'notice');
          if (code === 'chat-checkpoint') {
            void flushSessions();
            pushToast('warn', tr('Could not save reply progress'), tr('Keep this window open until the reply is saved.'));
          } else if (code === 'agent-unavailable') {
            if (!noticed.has(code)) { noticed.add(code); pushToast('warn', 'Agent', plainFailureText(String(frame.message ?? '')).message); }
          } else if (!noticed.has(code)) { noticed.add(code); pushToast('info', 'Agent', plainFailureText(String(frame.message ?? '')).message); }
        } else if (type === 'agent-question') {
          addAgentAsk(sessionId, frame);
        } else if (type === 'agent-question-end') {
          removeAgentAsk(sessionId, String(frame.callId ?? ''));
        } else if (type === 'agent-tool-draft') {
          // A tool call (a whole file, say) is being written: its name, size and last lines stand on the reply until the call is whole or lost.
          const d = frame.draft as (ToolDraft & { done?: boolean }) | undefined;
          if (d && typeof d.id === 'string') {
            const { done, ...view } = d;
            if (!done) phase('preparing', 'preparing-tool', { tool: d.name, target: d.target, verb: d.verb });
            else if (statusOf(sessionId, requestId)?.phase === 'preparing') phase('waiting', 'model-working');
            patchAssistant(m => {
              const rest = (m.drafts ?? []).filter(x => x.id !== d.id);
              const before = m.drafts?.find(x => x.id === d.id);
              const progressAt = done || !before || d.bytes > before.bytes ? Date.now() : m.progressAt;
              return { ...m, progressAt, drafts: done ? (rest.length ? rest : undefined) : [...rest, view] };
            });
          }
        } else if (type === 'agent-tool') {
          const tool = frame.tool as ToolCall;
          if (tool.state === 'proposed') phase('approval', 'waiting-approval');
          else if (tool.state === 'running') phase('tool', 'tool', { tool: tool.name, target: tool.target, verb: tool.verb });
          else phase('waiting', 'model-working');
          const withCard = (m: ChatMessage): ChatMessage => {
            const existing = m.tools?.find(t => t.id === tool.id);
            const next: ToolCall = { ...existing, ...tool, live: true };
            return { ...m, tools: existing ? m.tools!.map(t => t.id === tool.id ? next : t) : [...(m.tools ?? []), next] };
          };
          // A message into the running turn splits its reply: the card stays with the reply that started it.
          const holder = chatOf(sessionId)?.messages.find(m => m.role === 'assistant' && m.requestId === requestId && m.tools?.some(t => t.id === tool.id))?.id;
          if (!holder || holder === assistantId) patchAssistant(withCard);
          else patchMessages(sessionId, m => m.id === holder ? withCard(m) : m);
        } else if (type === 'agent') {
          const { id, status } = (frame.agent ?? {}) as { id?: string; status?: string }, was = chatOf(sessionId)?.agents?.find(a => a.id === id)?.status;
          patchSession(sessionId, s => id && s.dismissedAgentIds?.includes(id) ? s : ({ ...s, agents: updateAgent(s.agents ?? [], frame.agent) }), was === status);   // saved at once when a helper begins or ends
        } else if (type === 'deliverable-removed' && typeof frame.abs === 'string') {
          // Messages into the turn can split it into several replies.
          patchMessages(sessionId, m => {
            if (m.role !== 'assistant' || m.requestId !== requestId || !m.deliverables?.some(f => f.abs === frame.abs)) return m;
            return { ...m, deliverables: m.deliverables.filter(f => f.abs !== frame.abs) };
          });
        } else if (type === 'deliverable') {
          const file = readDeliverable(frame);
          if (file) patchAssistant(m => ({ ...m, deliverables: mergeDeliverable(m.deliverables, file) }));
        } else if (type === 'skills-used') {
          // The list is that of the whole turn: a skill stays with the part of the reply that used it.
          const parts = chatOf(sessionId)?.messages.filter(m => m.requestId === requestId && m.id !== assistantId) ?? [];
          const skills = readSkills(frame).filter(k => !parts.some(m => m.skills?.some(o => o.name === k.name && o.description === k.description)));
          if (skills.length) patchAssistant(m => ({ ...m, skills }));
        } else if (type === 'activity-group') {
          const group = readGroup(frame);
          if (group) patchAssistant(m => ({ ...m, blocks: upsertGroup(m.blocks ?? (m.content ? appendText(undefined, m.content) : undefined), group) }));
        } else if (type === 'artifacts' && Array.isArray(frame.artifacts)) {
          patchAssistant(m => ({ ...m, artifacts: frame.artifacts as PreviewArtifact[] }));
        } else if (type === 'native-tool') {
          const event = frame.event as { event: string; id: string; name?: string; arguments?: Record<string, unknown>; text?: string; ok?: boolean; ms?: number };
          if (event.event === 'call') phase('tool', 'tool', { tool: event.name });
          else phase('waiting', 'model-working');
          if (event.id) patchAssistant(m => {
            const existing = m.tools?.find(t => t.id === event.id);
            return { ...m, tools: [...(m.tools ?? []).filter(t => t.id !== event.id), { ...existing, id: event.id, name: event.name ?? existing?.name ?? 'Connected tool', args: event.arguments ?? existing?.args ?? {},
              preview: 'Authorized connected tool', effect: 'Access configured in the MCP server', scope: 'connected',
              state: event.event !== 'result' ? 'running' : event.ok ? 'done' : 'error', result: event.text, durationMs: event.ms }] };
          });
        } else if (type === 'tool') {
          patchAssistant((m) => ({ ...m, tools: [...(m.tools ?? []), { ...(frame.tool as ToolCall), state: 'proposed' }] }));
        } else if (type === 'stats') {
          patchAssistant(m => {
            const next = withReplyStats(m, frame);
            if (next !== m && typeof frame.tokensOut === 'number' && frame.tokensOut > 0) sampledTokens = true;
            return next;
          });
        } else if (type === 'context') {
          // After each model request or compaction of an agent turn: the meter follows the turn instead of waiting for its end.
          const used = frame.contextTokens === null || frame.contextTokens === undefined ? NaN : Number(frame.contextTokens);
          const max = Number(frame.contextMax);
          const maxPatch = Number.isFinite(max) && max > 0 ? { contextMax: max } : {};
          if (frame.compacted === true) {
            resetTurnPrefillContext(sessionId, assistantId);
            if (Number.isFinite(used) && used > 0) {
              patchAssistant((m) => ({ ...m, contextUsed: used, ...maxPatch }));
            } else {
              patchAssistant((m) => ({ ...m, contextUsed: undefined, ...maxPatch }));
            }
          } else if (Number.isFinite(used) && used > 0) {
            patchAssistant((m) => ({ ...m, contextUsed: used, ...maxPatch }));
          }
        } else if (type === 'error') {
          terminal = true;
          if (frame.stopAsked === true) turn.stopping = true;   // in another window
          clearStatus(sessionId, requestId);
          // A message that Stop overtook is refused by the host, whatever the reason: it never began. But that a Stop is not confirmed is said: the assistant may still work.
          if ((turn.stopping && frame.code !== 'AGENT_STOPPED') || frame.cancelled === true || frame.message === 'Request cancelled. Partial output is preserved.') {
            patchAssistant(m => ({ ...withReplyStats(m, frame), completedAt: null, drafts: undefined, streaming: false, stopped: true, durationMs: performance.now() - started }));
            return 'terminal';
          }
          // A sentence the host wrote for the person carries its catalog key. An engine's own line becomes a plain sentence, and the line is kept for Details.
          const failure = typeof frame.key === 'string' ? null : chatFailure(String(frame.message ?? 'Engine error'));
          const said = failure?.message ?? String(frame.message ?? frame.key);   // kept in English, shown through tr()
          const detail = typeof frame.details === 'string' && frame.details ? frame.details : failure && failure.kind !== 'plain' && failure.detail && failure.detail !== said ? failure.detail : undefined;
          const failedRemote = remoteModel && frame.code === 'remote-unavailable' ? remoteModel : undefined;
          if (failedRemote) observeRemote(failedRemote, 'unavailable');
          patchAssistant((m) => ({ ...withReplyStats(m, frame), drafts: undefined, failedRemote,
            planRun: m.planRun?.state === 'pending' && !m.content && !m.tools?.length ? { ...m.planRun, state: 'rejected' } : m.planRun,
            error: said, streaming: false, completedAt: null, interrupted: frame.interrupted === true, ...(typeof frame.code === 'string' ? { errorCode: frame.code } : {}), ...(detail ? { errorDetail: detail } : {}) }));
          // The mode could not be set, so it was not sent: the words go back into the box. With files or pictures they stay in the chat, as nothing else keeps those.
          if (frame.code === 'mode-unavailable' && !reattach && body && !options.fromLoop && !options.approvedPlan && !pictures.length && !options.attachments?.length)
            patchSession(sessionId, s => ({ ...s, messages: s.messages.filter(m => m.id !== userMsg.id), waitingInputs: [...(s.waitingInputs ?? []), { id: uid('back'), text: body, back: true }] }));
          return 'terminal';
        } else if (type === 'done') {
          terminal = true;
          clearStatus(sessionId, requestId);
          const reply = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === assistantId);
          const hasResult = !!(reply?.tools?.some(t => !t.superseded && t.state === 'done') ||
            reply?.deliverables?.length || reply?.artifacts?.length || reply?.planId || (reattach && frame.checkpointResult === true));
          const unresolved = checkpoint === 'conflict' || reply?.tools?.some(unfinishedTool);
          const outcome = turn.stopping ? 'stopped' : replyOutcome(unresolved ? { ...frame, cut: true } : frame, !!reply?.content.trim(), hasResult);
          const stopped = outcome === 'stopped', complete = outcome === 'complete';
          const reportedOutput = typeof frame.tokensOut === 'number' && frame.tokensOut > 0 ? frame.tokensOut : undefined;
          const goalEnd = !stopped && (frame.goalPhase === 'paused' || frame.goalPhase === 'blocked' || frame.goalPhase === 'missed') ? frame.goalPhase : undefined;
          if (complete && !goalEnd && !turn.follower) workFinished(state.doneSound, Number(frame.durationMs ?? performance.now() - started));
          patchSession(sessionId, (sess) => ({
            ...sess,
            tokensIn: sess.tokensIn + Number(frame.tokensIn ?? 0),
            tokensOut: sess.tokensOut + (reportedOutput ?? 0),
            statsAvailable: typeof frame.tokensIn === 'number' && reportedOutput !== undefined && sess.messages.filter(m=>m.role==='assistant'&&!m.streaming).every(m=>typeof m.inputTokens==='number'),
          }));
          patchAssistant((m) => ({
            ...withReplyStats(m, frame),
            streaming: false,
            stopped: stopped || undefined,
            goalEnd,
            completedAt: complete ? Date.now() : null,
            ...(complete && frame.compacted === true ? { compacted: true } : {}),
            interrupted: outcome === 'interrupted' || undefined,
            // The reply itself says that it was cut and how to go on (server/agent/status.mjs): one time is enough.
            error: outcome !== 'interrupted' || m.appLines?.some(l => /^The reply reached its length limit/.test(l.key ?? '')) ? undefined : frame.finishReason === 'length'
              ? 'The model reached its token limit. Partial output is preserved.'
              : 'The response ended early. Partial output is preserved.',
            planRun: m.planRun && complete ? { ...m.planRun, state: 'complete' } : m.planRun,
            drafts: undefined,
            durationMs: Number(frame.durationMs ?? performance.now() - started),
            tokens: reportedOutput,
            inputTokens: typeof frame.tokensIn === 'number' ? frame.tokensIn : undefined,
            contextUsed: typeof frame.contextTokens === 'number' ? frame.contextTokens : m.contextUsed,
            contextMax: Number.isFinite(frame.contextMax) && Number(frame.contextMax) > 0 ? Number(frame.contextMax) : m.contextMax,
            model: typeof frame.model === 'string' && frame.model ? frame.model : m.model,
            usageSource: frame.usageSource === 'reported' || frame.usageSource === 'demo' ? frame.usageSource : 'unavailable',
          }));
          turnFinished = complete;
          return 'terminal';
        }
      },
      turnAbort.signal,
    );
    if (!terminal) {
      flushWaiting();
      const stopped = turnAbort.signal.aborted || !!turn.stopping;
      // Checkpoint EOF supplies partial text only. It cannot replace the
      // provider diagnosis or the actions tied to the original failure.
      const priorFailure = !stopped && checkpoint && resumedReply?.id === assistantId ? resumedReply : undefined;
      patchAssistant(m => ({ ...m, completedAt: null, drafts: undefined, streaming: false, stopped, interrupted: !stopped,
        errorCode: priorFailure?.errorCode,
        error: stopped ? undefined : priorFailure?.error ?? 'Response interrupted. The connection closed before the reply finished.' }));
    }
  } catch (err) {
    flushWaiting();
    if (terminal) return;
    if (reattach && (err instanceof ApiError || (err as { status?: number } | null)?.status === 404)) {
      if (err instanceof ApiError && err.status === 404 && (err.body as {code?: unknown} | null)?.code === 'no-turn' && resumedReply && !options.wake)
        recordAbsent(sessionId, requestId);
      // A refused subscription supplied no frames. Keep the saved answer and its original diagnostic.
      if (!resumedReply) patchSession(sessionId, s => ({ ...s, messages: s.messages.filter(m => m.id !== assistantId) }));
      else if (turn.stopping && (err as ApiError).status === 404) patchAssistant(m => ({ ...m, streaming: false, stopped: true, interrupted: undefined, error: undefined }));   // nothing runs any more
      else if (resumedReply.streaming) {
        // After a refresh the chat can hold a reply that is still marked as streaming. As at a start it is settled here, without a new revision.
        const current = chatOf(sessionId);
        if (current?.messages.at(-1) === resumedReply && !sessionWriter.dirty(current)) {
          const settled = fixSession(current);
          sessionWriter.adopt(settled, sessionWriter.rev(sessionId), current);
          const sessions = state.sessions.map(s => s === current ? settled : s);
          if (sessionWriter.hasPending()) sessionWriter.schedule(sessions);
          set({ sessions });
        }
      }
    } else if (!turnAbort.signal.aborted && (err as Error).name !== 'AbortError') {
      patchAssistant((m) => ({
        ...m,
        streaming: false,
        completedAt: null, drafts: undefined, interrupted: requested && !(err instanceof ApiError),
        error: messageOf(err) ?? 'Engine error',
      }));
      // An agent's turn goes on in the host as a rule: takeOverTurns says it when there is none. Another window may own it by now, so this copy is
      // saved only when no newer one comes.
      if (turn.agent && (err as Error).name === 'ChannelClosed') { cutQuietly.add(sessionId); progress ||= !turn.follower; }
      else { cutQuietly.delete(sessionId); if (state.activeSession !== sessionId) pushToast('error', 'Generation failed', err instanceof Error ? plainFailureText(err.message).message : undefined); }
    } else if (!turnFinished) patchAssistant(m => ({ ...m, drafts: undefined, streaming: false, stopped: true, durationMs: performance.now() - started }));
  } finally {
    flushWaiting();
    reasoningPhase(false);
    if (turn.stopping) await turn.stopAnswer;   // Stop crossed with the end of the reply: the host still ends what it left running
    // No permission button of a dropped stream may act on a later turn. On reconnect the host sends fresh cards for what it still holds.
    const last = rowOf(sessionId, assistantId);
    if (last?.tools?.some(unfinishedTool)) patchAssistant(m => ({ ...m, tools: m.tools?.map(t => unfinishedTool(t)
      ? { ...t, state: 'error' as const, result: tr('Reply interrupted') } : t) }));
    // Every reply of a stopped turn says so: its messages are handed on with that word (STOPPED_NOTE).
    const unsaid = (m: ChatMessage) => m.role === 'assistant' && m.requestId === requestId && !m.stopped && !m.stopAsked;
    if ((turn.stopping || last?.stopped) && chatOf(sessionId)?.messages.some(unsaid)) patchMessages(sessionId, m => unsaid(m) ? { ...m, stopAsked: true } : m);
    // Words that wait go out only when the answer and they themselves are saved; who owns the chat is asked again after that.
    let saved = false;
    const looked = turn.follower || !!progress;
    if (looked) {
      const current = chatOf(sessionId);
      if (current) sessionWriter.adopt(current, sessionWriter.rev(sessionId), null);
      sessionWriter.suspend(sessionId, false);
    } else if (state.parked[sessionId]?.length) {
      try { saved = !(await flushSessions()).failed.some(f => f.id === sessionId); }
      catch { /* the save banner owns recovery, nothing leaves this queue */ }
    } else void flushSessions();
    if (turnFinished && state.autoChatTitle && shouldAutoTitle) {
      const sessNow = chatOf(sessionId);
      const reply = sessNow?.messages.find(m => m.id === assistantId);
      if (sessNow && sessNow.title === provisionalTitle && reply && !reply.error && !reply.stopped && reply.content.trim()) {
        void api.post<{ title: string | null }>('/api/chat/title', {
          prompt: body, answer: reply.content.slice(0, 800), nativeModelId, remoteModel, boundProvider: true,
        }).then(res => {
          const nextTitle = typeof res?.title === 'string' ? res.title.trim() : '';
          const latest = chatOf(sessionId);
          if (nextTitle && latest && latest.title === provisionalTitle)
            renameSession(sessionId, nextTitle);
        }).catch(() => {});
      }
    }
    clearStatus(sessionId, requestId);
    markTurn(sessionId, null);
    void askCardEnds(sessionId);
    if (looked) void applyChatChange(sessionId, null, false);
    if (progress) saveCutAnswer(sessionId, assistantId);
    removeAgentAsk(sessionId);
    if (!turn.follower && (turn.stopping || last?.stopped)) markLater(sessionId, null);
    if (state.parked[sessionId]?.length) {
      const owner = chatOf(sessionId);
      const reply = owner?.messages.at(-1);
      const waiting = state.parked[sessionId][0];
      const confirmed = turnFinished && reply?.id === assistantId && endedWell(reply, turn.requestId);
      const contextMatches = !!owner && !owner.summary && !owner.trashedAt && !state.openingChat &&
        !!owner.waitingInputs?.some(m => m.id === waiting.id && !m.uncertain) && turn.context === deliveryContext(owner);
      if (parkedReady(sessionId, state.activeSession, { ...turn, confirmed, contextMatches, saved })) sendParked(sessionId);
      // Another chat is open: what the host gave back goes out when this one is opened (sendLater).
      else if (confirmed && saved && !turn.stopping && !turn.uncertain && (sessionId !== state.activeSession || state.openingChat)) markLater(sessionId, state.parked[sessionId].map(m => m.id));
      if (!liveTurns.has(sessionId) && !askingHost.has(sessionId)) pauseWaiting(sessionId);
    }
  }
}

function sendParked(sessionId: string) {
  const next = takeParked(sessionId);
  if (next) void sendMessage(next.text, { target: sessionId, waitingId: next.id });
  // After a refused start (no model, say) all of them wait for "Restore draft".
  if (!liveTurns.has(sessionId) && !askingHost.has(sessionId)) pauseWaiting(sessionId);
}

/** The chat is open now: words behind a goal that ended while another one was open go out like words sent now. Once: what is refused then waits for "Restore draft". */
function sendLater(sessionId: string) {
  const owner = chatOf(sessionId), words = owner?.waitingInputs?.filter(m => m.later) ?? [], turn = liveTurns.get(sessionId);
  // The app still starts (takeOverTurns asks again), or another chat is being opened.
  if (!words.length || state.connection !== 'live' || state.openingChat) return;
  markLater(sessionId, null);
  for (const { id, text } of words) enqueueWaiting(sessionId, { id, text });
  if (turn) turn.context = deliveryContext(owner); else sendParked(sessionId);   // behind a reply: at its end
}

/** The window that asked may hold more of this answer than the host does, or save the same end of a command (endCards). Its copy wins; ours is saved only when none comes. */
function saveCutAnswer(id: string, messageId: string) {
  const rev = sessionWriter.rev(id);
  const ours = () => {
    const s = chatOf(id), last = s?.messages.at(-1);
    return !!s && !s.trashedAt && !liveTurns.has(id) && sessionWriter.rev(id) === rev && last?.id === messageId;
  };
  // Not at the same moment in every window.
  later(cutAnswer.waitMs * (1 + Math.random() / 3), async () => {
    if (ours()) await applyChatChange(id, null, false);
    if (ours()) { sessionWriter.resave(id); persistSessions(state.sessions); }
  });
}

/* -------------------------------------------------------------- tool grants */

const noticed = new Set<string>();

/** The host hands the answer to exactly this call; the card then follows what the Harness reports. It shows the choice at once and goes back if the host refuses. */
const pendingAnswers = new Set<string>();
async function answerAgentTool(sessionId: string, messageId: string, tool: ToolCall, approved: boolean, board = false, requestedAt?: number, expectedFolder?: string, forGoals = false, allowInChat = false) {
  const key = JSON.stringify([sessionId, messageId, tool.id, tool.approvalKey]);
  if (pendingAnswers.has(key)) return false;
  pendingAnswers.add(key);
  // The card may be done before the host's answer arrives.
  const transition = (expected: ToolCall['state'], next: ToolCall['state'], result?: string) => {
    const current = rowOf(sessionId, messageId)?.tools?.find(t => t.id === tool.id);
    if (!current?.live || current.state !== expected || current.approvalKey !== tool.approvalKey) return;
    patchMessages(sessionId, m => m.id === messageId ? {
        ...m, tools: (m.tools ?? []).map(t => t === current ? { ...t, state: next, ...(result !== undefined ? { result } : {}) } : t),
      } : m);
  };
  const answered = approved ? 'running' : 'denied';
  try {
    if (!board) transition('proposed', answered);
    const requestId = rowOf(sessionId, messageId)?.requestId;
    await api.post('/api/chat/approval', { sessionId, ...(requestId ? { requestId } : {}), toolId: tool.id,
      ...(tool.approvalKey ? { approvalKey: tool.approvalKey } : {}), ...(expectedFolder ? { expectedFolder } : {}),
      decision: approved ? 'approve' : 'deny', ...(forGoals ? { forGoals } : {}), ...(allowInChat ? { allowInChat } : {}), ...(requestedAt === undefined ? {} : { requestedAt }) });
    if (board) transition('proposed', answered);
    return true;
  } catch (error) {
    const expired = error instanceof ApiError && error.status === 409;
    if (expired) transition(board ? 'proposed' : answered, 'error', error.message);
    else if (!board) transition(answered, 'proposed');
    if (!board) pushToast('error', 'That answer was not delivered', messageOf(error));
    else if (!expired) throw error;
    return false;
  } finally { pendingAnswers.delete(key); }
}

/** In the example engine there is no tool behind a card: only the choice is recorded. */
export function resolveTool(messageId: string, toolId: string, approved: boolean, sessionId = state.activeSession, shown?: ToolCall, expectedFolder?: string, forGoals = false, allowInChat = false) {
  if (!sessionId || state.activeSession !== sessionId || state.openingChat) return;
  const session = chatOf(sessionId);
  if (!session || session.trashedAt || session.summary) return;
  const tool = session.messages.find(m => m.id === messageId)?.tools?.find(t => t.id === toolId);
  if (shown && (shown !== tool || (approved && tool.live && expectedFolder !== (tool.folder ?? effectiveFolder(sessionId))))) {
    pushToast('info', tr('This request changed. Review the latest question.'));
    return;
  }
  if (tool?.live) { if (tool.state === 'proposed') answerAgentTool(sessionId, messageId, tool, approved, false, undefined, expectedFolder, forGoals, allowInChat); return; }   // an ended card is not answered again
  patchMessages(sessionId, m => m.id !== messageId ? m : { ...m, tools: (m.tools ?? []).map(t => t.id !== toolId ? t : {
    ...t, state: approved ? 'done' : 'denied', durationMs: undefined, result: approved ? 'Approval recorded. Nothing was executed.' : 'Denied. Nothing ran.',
  }) });
}

/** G-39 (#12470): Cancel an active MCP 2.0 Task (`tasks/cancel`). */
export async function cancelMcpTask(sessionId: string, toolId: string, taskId: string) {
  await api.post('/api/chat/mcp-task/cancel', { sessionId, toolId, taskId });
}

/* ------------------------------------------------------------------- routes */

export function go(route: Route, param?: string) {
  if (state.openingChat && (route !== 'chat' || param !== state.openingChat)) set({ openingChat: null });
  navigate(route, param);
  // Focus is for reading the conversation: elsewhere it would leave a bare shell.
  if (state.focus && route !== 'chat' && route !== 'settings') setFocus(false);
  set({ paletteOpen: false, navOpen: false });
}

/* ---------------------------------------------------------------- bootstrap */

export function bootOnce() {
  if ((globalThis as { __strataBooted?: boolean }).__strataBooted) return;
  (globalThis as { __strataBooted?: boolean }).__strataBooted = true;
  if (typeof window !== 'undefined') window.addEventListener?.('strata:resume', () => {
    resetRemoteHealth();
    if (!state.ready || state.historyLoading) return;
    // The usual revision and request ownership checks apply after wake. A
    // provider check or an interrupted prompt must never run by itself.
    if (state.connection === 'live') void retryChatHistory();
    else void bootstrap().then(() => takeOverTurns());
  });
  void bootstrap();
}

let sessionsResumed = false;
/** Once, after the first read. Time-skip runs are followed again, a loop of a closed window has ended, a turn that the host still runs is taken over (or shown
 * whole when it ended meanwhile), and cards that wait for a turn that is gone are marked interrupted. */
async function resumeSessions(restored: ReadonlySet<Session>) {
  if (sessionsResumed) return;
  sessionsResumed = true;
  const previous = (s: Session) => !s.summary && !s.trashedAt && restored.has(s) && !liveTurns.has(s.id) && !loopScheduler.isRunning(s.id);
  for (const session of state.sessions.filter(previous)) for (const run of session.timeSkips ?? []) { scheduleTimeSkip(session.id, run); if (run.job && !run.completedAt) { markTurn(session.id, { abort: new AbortController(), agent: false, looks: true }); void followTimeSkip(session.id, run.id); } }
  // A loop lives in its window; one that is open holds a lock on its loop.
  const left = new Set(state.sessions.filter(s => s.loop?.state === 'running' && previous(s)).map(s => s.loop));
  if (left.size) {
    const held = await lockedLoops();
    const abandoned = (s: Session) => left.has(s.loop) && !held.has(s.id);
    if (state.sessions.some(abandoned)) {
      const sessions = state.sessions.map(s => abandoned(s) ? { ...s, loop: { ...s.loop!, state: 'ended' as const, endedWhy: 'closed' as const, endedAt: Date.parse(s.updatedAt) || Date.now() } } : s);
      persistSessions(sessions);
      set({ sessions });
    }
  }
  // At a start the event stream comes first: six running chats on connections of their own would leave none for the rest.
  const stream = booting && Promise.race([eventsOpening, new Promise(resolve => setTimeout(resolve, 10_000))]);
  void (stream ? stream.then(takeOverTurns) : takeOverTurns()).then(reconcileAgentTools).then(() => askCardEnds());
}

/** What every open window hears: only the one the person is in saves it at once (two saves would be a conflict); when they are in none, one saves it a little
 * later. While the last answer may still come from another window, the next save of the chat takes it along. */
function shareChange(here: Session, next: Session) {
  const { id } = here, last = here.messages.at(-1), settled = !!last && !last.streaming && !last.interrupted, turn = liveTurns.get(id);
  if (sessionWriter.dirty(here) || (turn ? !turn.looks : (!last || settled) && typeof document !== 'undefined' && document.hasFocus?.())) return patchSession(id, () => next);
  sessionWriter.adopt(next, sessionWriter.rev(id), null);
  set({ sessions: state.sessions.map(s => s === here ? next : s) });
  if (!turn && settled) saveCutAnswer(id, last.id);
}

/** Commands that ended after their reply. `lost`: for one that the host does not know any more. */
function endCards(id: string, ends: Record<string, CardEnd | null>, lost?: CardEnd) {
  const here = chatOf(id);
  const endOf = (t: ToolCall) => t.background ? t.background in ends ? ends[t.background] : lost : null;
  // Trash ends the commands of its chat: a save beside the move would be a second version. changeTrash asks again when it is over.
  if (!here || here.summary || here.trashedAt || movingChats.has(id) || !here.messages.some(m => m.tools?.some(endOf))) return;
  shareChange(here, { ...here, messages: here.messages.map(m => !m.tools?.some(endOf) ? m : { ...m, tools: m.tools.map(t => {
    const end = endOf(t);
    return end ? { ...t, state: end.state, verb: end.verb, exit: end.exit, unsure: end.unsure, background: undefined, result: [t.result, tr(end.note)].filter(Boolean).join('\n\n') } : t;
  }) }) });
}

/** For cards and rows that still say that a command or a helper works: this window may have been away. */
async function askCardEnds(id?: string) {
  for (const s of state.sessions.filter(s => (!id || s.id === id) && !s.summary && s.messages.some(m => m.tools?.some(t => t.background)))) {
    const r = await api.get<{ jobs?: Record<string, CardEnd | null>; lost?: CardEnd }>(`/api/agent/pending?chatId=${encodeURIComponent(s.id)}`).catch(() => null);
    if (r?.jobs) endCards(s.id, r.jobs, liveTurns.has(s.id) ? undefined : r.lost);   // a command of this reply may be younger than the answer; the end of the reply asks again
  }
  const works = (a?: SessionAgent | null) => a?.status === 'working' || a?.status === 'queued';
  for (const s of state.sessions.filter(s => (!id || s.id === id) && !s.summary && !s.showcase && !liveTurns.has(s.id))) for (const { id: helper } of s.agents?.filter(works) ?? []) {
    const r = await api.get<{ agent: SessionAgent | null }>(`/api/chat/helper/state?sessionId=${encodeURIComponent(s.id)}&helperId=${encodeURIComponent(helper)}`).catch(() => null);
    const here = r && !liveTurns.has(s.id) && chatOf(s.id);
    if (here) shareChange(here, { ...here, agents: updateAgent(here.agents ?? [], r.agent).map(a => a.id === helper && !works(r.agent) ? settleAgents([a])![0] : a) });
  }
}

const recoveryReadLimit = 4;
let recoveryReads = 0;
const waitingForRead: Array<() => void> = [];

function recoveryOwner(id: string) {
  if (deletedChats.has(id) || sessionWriter.deleting(id) || movingChats.has(id) || liveTurns.has(id)) return;
  return state.sessions.find(s => s.id === id && !s.trashedAt);
}

// A background event can target an evicted transcript. Bound reads even
// during a burst of events, without taking slots away from manual navigation.
async function loadRecoveryOwner(id: string) {
  if (recoveryReads >= recoveryReadLimit) await new Promise<void>(resolve => waitingForRead.push(resolve));
  else recoveryReads++;
  try {
    if (!recoveryOwner(id)) return;
    const full = await ensureFullChat(id);
    const current = recoveryOwner(id);
    if (full && current?.messages === full.messages && !current.summary) return current;
  } finally {
    const next = waitingForRead.shift();
    if (next) next();
    else recoveryReads--;
  }
}

// An SSE notification can arrive before the preceding reply has finished
// rendering and saving. Serialize by chat, never across independent chats.
const pendingWakes = new Map<string, { requests: Set<string>; done: Promise<void> }>();
function attachWake(id: string, requestId: string) {
  if (!requestId) return;
  const live = liveTurns.get(id);
  if (live && (!live.requestId || live.requestId === requestId)) return;
  const pending = pendingWakes.get(id);
  if (pending) {
    pending.requests.add(requestId);
    return pending.done;
  }
  // A turn discovered through /active (or a normal Send) does not own this
  // queue. Its final frame can arrive after the next job's notification.
  const settled = live && new Promise<ChatMessage | undefined>(resolve => { live.releaseWakes = resolve; });
  const requests = new Set([requestId]);
  const done = Promise.resolve().then(async () => {
    try {
      if (settled) {
        const reply = await settled;
        if (!reply || recoveryOwner(id)?.messages.at(-1) !== reply) return;
      }
      for (const request of requests) {
        const row = recoveryOwner(id);
        const full = row?.summary ? await loadRecoveryOwner(id) : row;
        if (!full || full.messages !== recoveryOwner(id)?.messages) return;
        await sendMessage('', { reattach: id, requestId: request, wake: true });
      }
    } finally { pendingWakes.delete(id); }
  });
  pendingWakes.set(id, { requests, done });
  return done;
}

function interruptedRequest(session: Session) {
  const last = session.messages.at(-1);
  const interrupted = last?.role === 'assistant' && !last.unsent && !last.stopped && !last.local &&
    (last.streaming || last.interrupted || (last.interrupted === undefined && last.error && last.usageSource === undefined));
  return interrupted && last.requestId && (last.streaming || !recentlyAbsent(session.id, last.requestId))
    ? last.requestId : undefined;
}

interface RunningTurn { chatId: string; requestId?: string; wake?: boolean; attached?: boolean }
async function takeOver(t: RunningTurn) {
  if (!t.requestId || liveTurns.has(t.chatId)) return;
  if (chatOf(t.chatId)?.summary && !(await loadRecoveryOwner(t.chatId))) return;
  const current = () => chatOf(t.chatId)?.messages.at(-1);
  // The chat may still be on its way: read the pending question before following. Another answer is never the place for it.
  if (!t.wake && current()?.requestId !== t.requestId) {
    await applyChatChange(t.chatId, null, false);
    if (current()?.requestId !== t.requestId) return;
  }
  if (!recoveryOwner(t.chatId)) return;
  void sendMessage('', { reattach: t.chatId, requestId: t.requestId, wake: t.wake, liveRequest: true, follower: t.attached });
}

/** The person looks at an answer that another window asked for: it is shown as it is written, with its questions and a Stop that works. */
async function followAnswer(id: string) {
  if (liveTurns.has(id)) return;
  const active = await api.get<{ turns: RunningTurn[] }>('/api/chat/active').catch(() => null), turn = active?.turns.find(t => t.chatId === id);
  if (turn) await takeOver(turn);
}

/** A reload does not stop an agent turn: each one is taken over again. A chat whose last reply was cut off is asked about too: when its turn ended meanwhile, the
 * host still holds the end of it. */
const cutQuietly = new Set<string>();
async function takeOverTurns() {
  let running: RunningTurn[] = [];
  let woken: { chatId: string; requestId: string }[] = [];
  try { const active = await api.get<{ turns: RunningTurn[]; woken?: { chatId: string; requestId: string }[]; modes?: { chatId: string; mode: ChatMode; n: number; why?: string }[] }>('/api/chat/active'); running = active.turns; woken = active.woken ?? []; for (const m of active.modes ?? []) hearMode(m.chatId, m); } catch { /* none reachable: nothing to take over */ }
  const live = new Set(running.map(t => t.chatId));
  for (const t of running) await takeOver(t);
  // Replies that began by themselves come after the one before them: two at once, and one would be dropped.
  const wokenByChat = new Map<string, string[]>();
  for (const w of woken) wokenByChat.set(w.chatId, [...(wokenByChat.get(w.chatId) ?? []), w.requestId]);
  for (const id of wokenByChat.keys()) if (chatOf(id)?.summary) await ensureFullChat(id);
  // Every cut reply is asked for, however old, but only a few at a time.
  const pending = state.sessions.flatMap(s => {
    if (s.trashedAt || live.has(s.id) || liveTurns.has(s.id)) return [];
    return wokenByChat.has(s.id) || (!s.summary && interruptedRequest(s)) ? [s] : [];
  }).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  let next = 0;
  const worker = async () => {
    while (next < pending.length) {
      const row = pending[next++], chatId = row.id;
      const owner = recoveryOwner(chatId);
      if (!owner || (!row.summary && owner.messages.at(-1) !== row.messages.at(-1))) continue;
      try {
        const full = owner.summary ? await loadRecoveryOwner(chatId) : owner;
        if (!full || full.messages !== recoveryOwner(chatId)?.messages) continue;
        const requestId = interruptedRequest(full);
        if (requestId) await sendMessage('', { reattach: chatId, requestId });
        const cut = lastAnswer(chatId);
        if (cutQuietly.delete(chatId) && cut?.interrupted && state.activeSession !== chatId) pushToast('error', 'Generation failed', cut.error && plainFailureText(cut.error).message);
        for (const id of wokenByChat.get(chatId) ?? []) await attachWake(chatId, id);
      } catch { /* One unavailable turn cannot block recovery of the rest. */ }
    }
  };
  await Promise.all(Array.from({ length: Math.min(recoveryReadLimit, pending.length) }, worker));
  if (pending.length) saveAbsent();
  // Not beside a reply that runs in the host and could not be taken over.
  const here = state.activeSession;
  if (here && (!live.has(here) || liveTurns.has(here))) sendLater(here);
}

/** After a reload: a card stays when the host still holds its approval. The rest say so, so that nothing looks like it still works. */
async function reconcileAgentTools() {
  const open = (t: ToolCall) => t.live && (t.state === 'proposed' || t.state === 'running');
  for (const session of state.sessions) {
    if (liveTurns.has(session.id)) continue;   // a turn taken over again reports its own cards
    if (!session.messages.some(m => m.tools?.some(open))) continue;
    let waiting: Map<string, string | undefined>;
    try {
      const r = await api.get<{ pending: { callId: string; approvalKey?: string }[] }>(`/api/agent/pending?chatId=${encodeURIComponent(session.id)}`);
      waiting = new Map(r.pending.map(p => [p.callId, p.approvalKey]));
    } catch { /* The host is unreachable; leave the cards for the next load. */ continue; }
    patchMessages(session.id, m => m.tools?.some(open) ? { ...m, tools: m.tools.map(t => open(t) && (!waiting.has(t.id) || waiting.get(t.id) !== t.approvalKey) ? { ...t, state: 'error' as const, result: 'The page closed before this finished. Check the workspace to see what it did.' } : t) } : m);
  }
}

if (typeof matchMedia === 'function') {
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (state.theme === 'system') applyPrefs(); });
}

export async function loadRuntimeModel(body: unknown) {
  const result = await api.post<{ state: RuntimeModels; instance: { id: string } }>('/api/runtime/load', body);
  set({ runtime: result.state });
  return result.instance.id;
}
export async function runtimeModelAction(id: string, action: 'unload' | 'default') {
  set({ runtime: await api.post<RuntimeModels>(`/api/runtime/${id}/${action}`) });
}

export async function changeModelDirectory(directory: string, unload: boolean, expectedInstances?: { native: string[]; runtime: string[] }) {
  setBusy('modelDirectory', true);
  try {
    const result = await api.post<{ library: ModelLibrary; imageModels: ImageModelLibrary; runtime: RuntimeModels; hardware: Hardware; setup: SetupState }>('/api/storage/models-directory', { directory, unload, expectedInstances });
    set(result);
    return result;
  } finally { setBusy('modelDirectory', false); }
}

export async function addLocalModel(path: string, name?: string) {
  const result = await api.post<{ library: ModelLibrary; variantId: string }>('/api/local-models', { path, name });
  set({ library: result.library });
  return result.variantId;
}
