import { recentlyAbsent, recordAbsent, saveAbsent } from './attach-misses';
import { moveSessionToWorkspace, workspaceIdForSession } from './session-workspace';
import { latestFinishedAt } from './tray-chat';
import { shortTitle } from './title-text';
import { quantLabel, withReplyStats } from './reply-performance';
import { DEFAULT_CONTENT_FS, DEFAULT_UI_SCALE, SIZE_DEFAULTS_VERSION, savedSizes } from './default-sizes';
import { TRANSPARENCY_CHOSEN_KEY, effectiveTransparency, isLinuxDesktop } from './linux-glass';
import { detectLanguage } from './language-detect';
import { HIDE_FAILED_TOOLS_BY_DEFAULT } from './features';
import { parkedReady, validWhileBusy, type WhileBusy } from './while-busy';
import { validReplyWidth, type ReplyWidth } from './reply-width';
import { repairSession } from './session-repair';
import { addToQuotes, takeQuoteSources, type Quote } from './quotes';
import { readAsk, type AgentAnswer, type AgentAsk } from './agent-ask';
import { chatFailure, plainFailureText } from './plain-errors';
import { showcaseMessages, SHOWCASE_AGENTS } from './chat-showcase';
import { settleAgents, updateAgent } from './agents';
import { LOOP_USAGE, parseLoop, type LoopCommand } from './loop';
import { LoopScheduler } from './loop-runner';
import { applyStatusFrame, clearStatus, statusOf } from './live-status';
import { replyOutcome } from '../../server/reply-outcome.mjs';
import { isProgressiveActivityUpdate } from './work-log';
import { approvalNeeded, questionAsked, workFinished } from './attention';
import { applyGoalFrame } from './goal';
import { tidyAnswer } from './answer-text';
import { appendText, mergeDeliverable, readDeliverable, readGroup, readSkills, upsertGroup } from './deliverables';
import { applyPlanFrame, applyQueueFrame, planApprove, planNotStarted, planOf, queueMessage } from './plan';
import { forkFields, isForkJob, TIME_SKIP_DURATION, timeSkipPrompt, timeSkipTabId, withTimeSkipResult, type TimeSkipFile, type TimeSkipJob, type TimeSkipRun, type TimeSkipVersion } from './time-skip';
import { PREVIEW_EXAMPLES, type PreviewArtifact } from './artifacts';
import { lifecyclePolicy } from './lifecycle';
import { newestServingState } from './serving-state';
import { planDrafts } from './plan';
import { clearDraftFiles, restoreMessageFiles } from './draft-files';
import { nextBranchTitle } from './branch-title';
export { nextBranchTitle } from './branch-title';
import { visiblePrompt } from './chat-visible';
import { hasNewDraft } from './composer-draft';
import { photoData, uploadChatPhotos, photoHistorySlots, pendingChatPhotos, retainChatPhotos, takeChatPhotos, deleteStoredChatPhotos, dropChatPhotoQueue } from './chat-photos';
import { readHistoryPictures, lostPicturesNote } from './history-pictures';
import { applyNativeEvent, nativeState, refreshNative } from './native';
import { pictureStatus } from './pictures';
import { noModelNotice } from './no-model';
import { remoteReadiness } from './composer-model';
import { observeRemote, resetRemoteHealth } from './remote-health';
import { taskHandoverMessage, taskHandoverTitle, chatHandoverMessage, chatHandoverTitle } from './task-handover';
import type { Task } from './tasks';
import { postWithFolderFallback } from './folder-pick';
import { copyChatFolder, folderCopied, effectiveFolder } from './chat-folder';
import { endPreviewDeferral } from './recovery';
import { hydrateInitialUiResume, readUiResume, saveUiResumeSnapshot, syncDraftToResume } from './ui-resume';
import { applyBrowserViewEvent, closeBrowserSession, forgetBrowserView, hasActiveBrowserView } from './browser-view';
import { mcpToolsPatch } from './mcp-tools-switch';
import { createSessionWriter, exportSessions, purgeMigratedBrowserSessions, readBrowserSessions, HOST_FLAG_KEY, PENDING_KEY, type SaveResult, type FailureReason, type StorageLike } from './session-persist';
import { createHttpTransport, hydrateChats, libraryRow, keepLastMomentCopy, WINDOW_ID } from './chat-sync';
import { copyText } from './clipboard';
import { catalogLoaded, loadCatalog, setTranslationLanguage, tr, validLanguage, type Language } from './i18n';
/**
 * Strata app store.
 *
 * A single immutable state object + a tiny subscribe/emit pair, consumed through
 * useSyncExternalStore. Data comes from the engine host over /api; live updates
 * arrive on the event stream. No state library, no dependencies.
 */
import { useSyncExternalStore } from 'react';
import { api, ApiError, onEvent, streamPost, type StreamEvent } from './client';
import type {
  Workspace,
  ChatMessage,
  ToolCall,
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
  /** A button under the text. A toast with one stays until it is dismissed. */
  action?: { label: string; run: () => void; temporary?: boolean };
}

export interface AppState {
  language: Language;
  fontFamily: string;
  configDraft: string | null;
  navOpen: boolean;
  ready: boolean;
  historyLoading: boolean;
  historyFailures: string[];
  historyOffline: boolean;
  chatVersions: string[];
  reviewChatId: string | null;
  connection: 'connecting' | 'live' | 'offline';
  theme: 'dark' | 'light' | 'system';
  contrast: 'standard' | 'increased';
  rail: boolean;
  /** Distraction-free reading: chrome recedes, the transcript narrows. */
  focus: boolean;
  /** Conversation prose size in px, 10–22. Does not touch the UI chrome. */
  contentFontSize: number;
  density: 'comfortable' | 'compact';
  /** How wide the text of an answer may run (#5066). */
  replyWidth: ReplyWidth;
  motion: 'system' | 'full' | 'reduced';
  /** Translucent materials, or flat surfaces for anyone who prefers them. */
  transparency: 'translucent' | 'opaque';
  /** Chrome scale, independent of the conversation's reading size. */
  uiScale: number;
  /** Price of one kWh for the Monitor's cost line (0 = not set) and the currency the person picked instead of the detected one ('' = automatic) (#3628). */
  electricityPrice: number;
  electricityCurrency: string;
  /** Opt-in: a short sound when a task finishes (#3586). */
  doneSound: boolean;
  /** Opt-in: a desktop notification when Manual mode waits for an approval (#3477). */
  approvalNotify: boolean;
  /** #5993: a message that quotes two or more passages numbers them and names who wrote each (off by default). */
  numberQuotes: boolean;
  /** #7184: tool calls that failed are not drawn in the conversation (Settings > General > Hide failed steps). Starts at features.ts HIDE_FAILED_TOOLS_BY_DEFAULT. */
  hideFailedTools: boolean;
  /** Opt-in: quietly check once per day on startup for a newer Strata release. */
  autoUpdateCheck: boolean;
  lastAutoUpdateCheckAt: number;
  /** Opt-in: replace the provisional first-message chat title with a short LLM-generated title. */
  autoChatTitle: boolean;
  /** What Enter does while an answer is being written: wait, send after, or interrupt (#4783). */
  whileBusy: WhileBusy;
  /** What a new conversation starts with (Settings → General): mode, reasoning effort, thinking limit. */
  chatDefaults: ChatDefaults;
  /** Governs anonymous usage reporting. Nothing is sent in this build; the
   *  choice is recorded so a version that does offer it starts from it. */
  shareTelemetry: boolean;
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
  /** Id of the workspace the file tree is scoped to. */
  activeWorkspace: string | null;
  /** These sheets only open on request. Never infer them from host setup metadata. */
  modelHelpOpen: boolean;
  engineReviewOpen: boolean;
  sessions: Session[];
  activeSession: string | null;
  openingChat: string | null;
  streaming: boolean;
  /** Messages the person sent while an answer was being written, waiting to go when it ends (Send after, Interrupt), by chat (#4783). */
  parked: Record<string, WaitingInput[]>;
  /** The passages quoted into the message being written, by chat, in the order they were quoted (#4785). */
  quotes: Record<string, Quote[]>;
  /** The questions the agent asked the person and is waiting for, by chat (#4244). */
  agentAsks: Record<string, AgentAsk[]>;
  /** Chats with a turn in flight. `streaming` is about the open chat; this is about all of them. */
  liveChats: number;
  toasts: Toast[];
  /** Files the model has been granted read access to, and when. */
  touchedPaths: Record<string, string>;
  /** The last action that failed, kept until it is retried or dismissed.
   *  A toast disappears after five seconds; a failure the reader has not dealt
   *  with should not. */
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
  /** Chats saved by a newer Strata: listed with a note to update Strata, never offered for deletion (#5421 review). */
  newerChats: string[];
}

const PREFS_KEY = 'strata.prefs.v2';
/** What the model has been allowed to read, kept across restarts. */
const TOUCHED_KEY = 'strata.touched.v1';
/** Kept one release so downgrading does not lose the theme and sidebar state. */
const PREFS_KEY_V1 = 'strata.prefs.v1';

const CONTENT_FS_MIN = 10;
const CONTENT_FS_MAX = 22;

export interface Prefs {
  /** Which default sizes this save was made with (see SIZE_DEFAULTS_VERSION). */
  sizeDefaults?: number;
  language: Language;
  fontFamily: string;
  theme: 'dark' | 'light' | 'system';
  contrast: 'standard' | 'increased';
  rail: boolean;
  focus: boolean;
  contentFontSize: number;
  density: 'comfortable' | 'compact';
  /** How wide the text of an answer may run (#5066). */
  replyWidth: ReplyWidth;
  motion: 'system' | 'full' | 'reduced';
  transparency: 'translucent' | 'opaque';
  uiScale: number;
  electricityPrice: number;
  electricityCurrency: string;
  doneSound: boolean;
  approvalNotify: boolean;
  numberQuotes: boolean;
  /** #7184: only stored once the person has chosen; until then the default (features.ts) applies, so changing that default reaches everyone who never touched it. */
  hideFailedTools?: boolean;
  autoUpdateCheck?: boolean;
  lastAutoUpdateCheckAt?: number;
  autoChatTitle?: boolean;
  /** What Enter does while an answer is being written: wait, send after, or interrupt (#4783). */
  whileBusy: WhileBusy;
  /** What a new conversation starts with: its mode, reasoning effort and thinking limit. */
  chatDefaults: ChatDefaults;
  /** Governs anonymous usage reporting. Nothing is sent in this build; the
   *  choice is recorded so a version that does offer it starts from it. */
  shareTelemetry: boolean;
}

/** What a new conversation starts with, before the person changes it in that chat's own composer.
 *  These are the values a chat with no preference falls back to today, so leaving them untouched
 *  keeps a new chat exactly as it was. */
export interface ChatDefaults {
  mode: ChatMode;
  /** The reasoning effort name the composer shows ('Off' … 'Max'). */
  thinking: string;
  /** The most tokens one reply may spend thinking; 0 = no limit. */
  thinkingBudget: number;
}

export const CHAT_MODE_CHOICES: ChatMode[] = ['chat', 'manual', 'plan', 'bypass'];
export const CHAT_EFFORT_CHOICES = ['Off', 'Low', 'Medium', 'High', 'Max'];
export const CHAT_BUDGET_CHOICES: number[] = [0, 2048, 8192, 32768];

export const CHAT_DEFAULTS: ChatDefaults = { mode: 'manual', thinking: 'Medium', thinkingBudget: 0 };

/** Keep only what the composer can actually offer: a hand-edited or older stored value must not leave a chat showing a choice that does nothing. */
function validChatDefaults(value: unknown): ChatDefaults {
  const raw = (value ?? {}) as Partial<ChatDefaults>;
  const thinking = typeof raw.thinking === 'string' && CHAT_EFFORT_CHOICES.includes(raw.thinking) ? raw.thinking : CHAT_DEFAULTS.thinking;
  return {
    mode: CHAT_MODE_CHOICES.includes(raw.mode as ChatMode) ? raw.mode as ChatMode : CHAT_DEFAULTS.mode,
    thinking,
    thinkingBudget: CHAT_BUDGET_CHOICES.includes(Number(raw.thinkingBudget)) ? Number(raw.thinkingBudget) : CHAT_DEFAULTS.thinkingBudget,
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
  shareTelemetry: false,
};

function uid(prefix = 'id'): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
}

/** localStorage, looked up at each call (it may not exist when this file is loaded outside a browser). */
const browserStorage: StorageLike = {
  getItem: key => localStorage.getItem(key),
  setItem: (key, value) => localStorage.setItem(key, value),
  removeItem: key => localStorage.removeItem(key),
  key: index => localStorage.key(index),
  get length() { return localStorage.length; },
};
/** A chat as the page works with it: a reply that was streaming when the page went away is marked interrupted, not left running. */
function fixSession(raw: Session): Session {
  const session = repairSession(raw);   // a damaged or older chat file must never take the page down (missing date, title, message text)
  return {
    ...session,
    ...(session.showcase && !session.showcaseAgentStates ? {agents:SHOWCASE_AGENTS,showcaseAgentStates:true}:{}),
    ...(!session.showcase && session.agents ? { agents: settleAgents(session.agents) } : {}),
    messages: (session.messages ?? []).map(message => message.streaming ? {
      ...message,
      streaming: false,
      interrupted: true,
      error: message.error ?? 'Response interrupted. Ask again to retry; the partial answer is kept.',
    } : message),
  };
}

/**
 * The chats shown before the host has answered. Once the browser's chats were handed to the host (the flag) the host's files are the only
 * truth and the page starts empty until it has read them (the boot screen is up until then); before that, and when the host cannot be
 * asked, the browser's old copy is shown. It is only ever read.
 */
function loadSessions(): Session[] {
  try {
    if (browserStorage.getItem(HOST_FLAG_KEY) === '1') return [];
    return readBrowserSessions(browserStorage).sessions.map(fixSession);
  } catch {
    return [];
  }
}

/**
 * v2 adds focus, reading size, density and the motion override. A v1 blob (only
 * theme and rail) is read as-is and upgraded on the next write, so the first run
 * after this change keeps the user's theme instead of resetting it.
 */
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
        electricityPrice: Number.isFinite(Number(parsed.electricityPrice)) && Number(parsed.electricityPrice) > 0 && Number(parsed.electricityPrice) < 1000 ? Number(parsed.electricityPrice) : 0,
        electricityCurrency: typeof parsed.electricityCurrency === 'string' && /^[A-Za-z]{3}$/.test(parsed.electricityCurrency) ? parsed.electricityCurrency.toUpperCase() : '',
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
      /* fall through to the next key */
    }
  }
  // Nothing saved: a first start. It opens in the language of the computer; a choice made on the first screen is saved like any other.
  const tags = typeof navigator === 'undefined' ? [] : navigator.languages?.length ? navigator.languages : [navigator.language];
  return { ...PREFS_DEFAULTS, language: detectLanguage(tags) ?? 'en', transparency: linuxTransparency(PREFS_DEFAULTS.transparency) };
}

/** Linux: the glass blur is off until the person chooses Translucent (linux-glass.ts, #7670). */
function linuxTransparency(saved: 'translucent' | 'opaque'): 'translucent' | 'opaque' {
  try { return effectiveTransparency(saved, isLinuxDesktop(typeof navigator === 'undefined' ? '' : navigator.userAgent), localStorage.getItem(TRANSPARENCY_CHOSEN_KEY) === '1'); }
  catch { return saved; }
}

const prefs = loadPrefs();
/** #7184: whether the person has chosen "Hide failed steps" (then it is saved); else the default applies and is not saved. */
let hideFailedToolsChosen = typeof prefs.hideFailedTools === 'boolean';
// Use the saved language for the very first render, before host bootstrap (main.tsx waits for its strings before it draws).
void setTranslationLanguage(prefs.language);

/** The last approval question a notification was shown for, so one question is announced once. */
let lastApprovalNotice = '';

let state: AppState = {
  language: prefs.language,
  fontFamily: prefs.fontFamily,
  configDraft: (() => { try { return sessionStorage.getItem('strata.config-draft.v1'); } catch { return null; } })(),
  navOpen: false,
  ready: false,
  historyLoading: false,
  historyFailures: [],
  historyOffline: false,
  chatVersions: [],
  reviewChatId: null,
  connection: 'connecting',
  shareTelemetry: prefs.shareTelemetry,
  theme: prefs.theme,
  contrast: prefs.contrast,
  rail: prefs.rail,
  focus: prefs.focus,
  contentFontSize: prefs.contentFontSize,
  density: prefs.density,
  replyWidth: prefs.replyWidth,
  motion: prefs.motion,
  transparency: prefs.transparency,
  uiScale: prefs.uiScale,
  electricityPrice: prefs.electricityPrice,
  electricityCurrency: prefs.electricityCurrency,
  doneSound: prefs.doneSound,
  approvalNotify: prefs.approvalNotify,
  numberQuotes: prefs.numberQuotes,
  hideFailedTools: prefs.hideFailedTools ?? HIDE_FAILED_TOOLS_BY_DEFAULT,
  autoUpdateCheck: prefs.autoUpdateCheck === true,
  lastAutoUpdateCheckAt: prefs.lastAutoUpdateCheckAt ?? 0,
  autoChatTitle: prefs.autoChatTitle === true,
  whileBusy: prefs.whileBusy,
  parked: {},
  quotes: {},
  agentAsks: {},
  chatDefaults: prefs.chatDefaults,
  paletteOpen: false,
  shortcutsOpen: false,
  settingsSection: 'General',
  hardware: null,
  library: null,
  imageModels: null,
  runtime: null,
  providers: null,
  providersLoading: false,
  /** The open chat's API model, or null for the local model (the default for every chat). */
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
  toasts: [],
  touchedPaths: (() => {
    try {
      return JSON.parse(localStorage.getItem(TOUCHED_KEY) ?? '{}') as Record<string, string>;
    } catch {
      return {};
    }
  })(),
  actionError: null,
  busy: {},
};

const listeners = new Set<() => void>();

/** Chats with a turn in flight: the abort handle, and whether the host is running it as an agent turn. */
interface LiveTurn {
  abort: AbortController; agent: boolean; requestId?: string; follower?: boolean;
  context?: string; suspended?: boolean; stopping?: boolean; uncertain?: boolean; modeChanging?: boolean;
  pendingQuestionAt?: number;
  releaseWakes?: (reply?: ChatMessage) => void;
}
const liveTurns = new Map<string, LiveTurn>();

function set(patch: Partial<AppState> | ((s: AppState) => Partial<AppState>)) {
  const before = state.activeSession;
  const next = typeof patch === 'function' ? patch(state) : patch;
  state = { ...state, ...next, ...('activeSession' in next ? { openingChat: null } : {}) };
  // Opening another chat shows that chat's model choice and whether that chat is mid-turn.
  if (state.activeSession !== before) {
    // Returning to a conversation is never permission to send its drafts.
    const leaving = before && liveTurns.get(before);
    if (leaving) leaving.suspended = true;
    const chosen = state.sessions.find(s => s.id === state.activeSession)?.preferences?.remoteModel ?? null;
    state = { ...state, remoteModel: 'remoteModel' in next ? state.remoteModel : chosen, streaming: !!state.activeSession && liveTurns.has(state.activeSession) };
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
  } catch { /* Keep the session draft even when browser storage is unavailable. */ }
}

export function setNavOpen(navOpen: boolean) { set({ navOpen }); }
export function setSettingsSection(settingsSection: AppState['settingsSection']) { set({ settingsSection }); }

/** Choose the open chat's model: an API model, or null for the local one. Other chats keep theirs. */
export function selectRemoteModel(remoteModel: RemoteModelSelection | null) {
  if (state.streaming) return;
  if (remoteModel && !state.providers?.connections.some(c => c.id === remoteModel.connectionId && c.models.some(m => m.id === remoteModel.modelId))) return;
  set({ remoteModel });
  const id = state.activeSession;
  if (id) patchSession(id, s => ({ ...s, preferences: { ...s.preferences, remoteModel } }));
  try { localStorage.removeItem('strata.remote-model.v1'); } catch { /* The old global choice is retired. */ }
}
function applyProviders(providers: ModelProviders) {
  // A chat whose API model was removed keeps its choice: the next send says the model is gone, rather
  // than quietly answering from the local model.
  set({ providers });
}
/** A slow initial read or retry must not replace a later edit or live event. */
export async function refreshModelProviders() {
  if (state.providersLoading) return;
  const previous = state.providers;
  set({ providersLoading: true });
  try {
    const snapshot = await getWithRetry<ModelProviders>('/api/model-providers');
    if (state.providers === previous && Array.isArray(snapshot?.catalog) && Array.isArray(snapshot.connections) &&
        snapshot.connections.every(c => Array.isArray(c?.models))) applyProviders(snapshot);
  } catch {
    // Keep an existing list. The connections view offers Retry if no read has succeeded.
  } finally { set({ providersLoading: false }); }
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

/** A manual retry fills a stopped stream. A newer event always wins the race. */
export async function refreshMonitor(read: () => Promise<MonitorState>) {
  const previous = state.monitor;
  const monitor = await read();
  if (state.monitor === previous && Array.isArray(monitor?.history)) set({ monitor });
}

export function lifecycleStatus(s = state) {
  return lifecyclePolicy({ connected: s.connection === 'live', streaming: !!s.streaming || s.liveChats > 0, stats: s.serving?.stats, busy: s.busy });
}
/** The lifecycle status without subscribing to the whole store: a screen that only needs this must not redraw on every monitor tick (round 8, item 13). */
export function useLifecycle() {
  const connected = useStore(s => s.connection === 'live');
  const streaming = useStore(s => !!s.streaming || s.liveChats > 0);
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
  return useSyncExternalStore(
    subscribe,
    () => selector(state),
    () => selector(state),
  );
}

/* ------------------------------------------------------------------ toasts */

/** Dismissal timers, held so a hovered toast can be paused rather than lost. */
const toastTimers = new Map<string, ReturnType<typeof setTimeout>>();
const TOAST_MS = 5200;

export function pushToast(tone: Toast['tone'], title: string, body?: string, action?: Toast['action']): string {
  const existing = !action
    ? state.toasts.find((t) => !t.leaving && t.tone === tone && t.title === title && (t.body ?? '') === (body ?? '') && !t.action)
    : undefined;
  if (existing) {
    const prev = toastTimers.get(existing.id);
    if (prev) clearTimeout(prev);
    toastTimers.set(existing.id, setTimeout(() => dismissToast(existing.id), TOAST_MS));
    return existing.id;
  }
  const id = uid('toast');
  // Keep the recovery action reachable through bursts of background notices.
  const next = [...state.toasts, { id, tone, title, body, ...(action ? { action } : {}) }];
  if (next.length > 3) {
    const gone = state.toasts.find(t => t.leaving || !t.action) ?? state.toasts.find(t => t.id !== saveToast)!;
    next.splice(next.indexOf(gone), 1);
    holdToast(gone.id);
  }
  set({ toasts: next });
  if (!action || action.temporary) toastTimers.set(id, setTimeout(() => dismissToast(id), TOAST_MS));
  return id;
}

/**
 * Stops a toast's clock while the pointer is over it, so reading one does not
 * race its own dismissal. Restarting gives a full window rather than the
 * remainder — the intent is "I am reading this", and a resumed half-second is
 * not enough to act on.
 */
export function holdToast(id: string) {
  const t = toastTimers.get(id);
  if (t) clearTimeout(t);
  toastTimers.delete(id);
}

export function releaseToast(id: string) {
  if (toastTimers.has(id)) return;
  if (!state.toasts.some((t) => t.id === id && !t.leaving && (!t.action || t.action.temporary))) return;
  toastTimers.set(id, setTimeout(() => dismissToast(id), TOAST_MS));
}

export function dismissToast(id: string) {
  const t = toastTimers.get(id);
  if (t) clearTimeout(t);
  toastTimers.delete(id);
  set((s) => ({ toasts: s.toasts.map((x) => (x.id === id ? { ...x, leaving: true } : x)) }));
  setTimeout(() => set((s) => ({ toasts: s.toasts.filter((x) => x.id !== id) })), 340);
}

/* ------------------------------------------------------------------- prefs */

/**
 * Preferences live on <html> as data attributes plus one custom property, so CSS
 * owns presentation and React owns state — the same split the theme already
 * used. Nothing here re-renders a screen: the attributes do the work.
 */
function applyPrefs() {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  void setTranslationLanguage(state.language);
  root.lang = state.language === 'zh' ? 'zh-CN' : state.language;
  root.dir = state.language === 'he' ? 'rtl' : 'ltr';             // #6060: Hebrew reads right to left
  if(state.fontFamily)root.style.setProperty('--st-font',`${JSON.stringify(state.fontFamily)},system-ui,-apple-system,"Segoe UI",sans-serif`);
  else root.style.removeProperty('--st-font');
  if (state.fontFamily) root.style.setProperty('--st-reading-font', 'var(--st-font)');
  else root.style.removeProperty('--st-reading-font');
  root.dataset.theme = state.theme === 'system' ? (typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light') : state.theme;
  document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')?.setAttribute('content', root.dataset.theme === 'dark' ? '#0e1113' : '#f9fafb');
  root.dataset.contrast = state.contrast;
  root.dataset.density = state.density;
  root.dataset.measure = state.replyWidth;
  root.style.setProperty('--st-content-fs', `${state.contentFontSize}px`);
  // The interface size (#3970): the whole page is scaled, so every text, button, menu and dialog follows, not only the parts that were
  // written with the scale token. The token stays at 1 so nothing is scaled twice. The reading size stays separate: someone who needs
  // larger prose does not necessarily want larger buttons.
  root.style.setProperty('--st-ui-scale', '1');
  root.style.setProperty('zoom', state.uiScale === 1 ? '' : String(state.uiScale));

  // "system" means the OS decides, so the attribute is absent rather than set
  // to a third value the stylesheet would have to special-case.
  if (state.motion === 'system') delete root.dataset.motion;
  else root.dataset.motion = state.motion;

  if (state.focus) root.dataset.focus = 'true';
  else delete root.dataset.focus;

  // "translucent" is the default, so the attribute only appears when it is off.
  if (state.transparency === 'opaque') root.dataset.transparency = 'opaque';
  else delete root.dataset.transparency;
}

function savePrefs() {
  const snapshot: Prefs = {
    sizeDefaults: SIZE_DEFAULTS_VERSION,
    language: state.language,
    fontFamily: state.fontFamily,
    theme: state.theme,
    contrast: state.contrast,
    rail: state.rail,
    focus: state.focus,
    contentFontSize: state.contentFontSize,
    density: state.density,
    replyWidth: state.replyWidth,
    motion: state.motion,
    transparency: state.transparency,
    uiScale: state.uiScale,
    electricityPrice: state.electricityPrice,
    electricityCurrency: state.electricityCurrency,
    doneSound: state.doneSound,
    approvalNotify: state.approvalNotify,
    numberQuotes: state.numberQuotes,
    hideFailedTools: hideFailedToolsChosen ? state.hideFailedTools : undefined,
    autoUpdateCheck: state.autoUpdateCheck,
    lastAutoUpdateCheckAt: state.lastAutoUpdateCheckAt,
    autoChatTitle: state.autoChatTitle,
    whileBusy: state.whileBusy,
    chatDefaults: state.chatDefaults,
    shareTelemetry: state.shareTelemetry,
  };
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(snapshot));
  } catch {
    /* a full quota must not break the UI */
  }
  applyPrefs();
}

export function setTheme(theme: 'dark' | 'light' | 'system') {
  set({ theme });
  savePrefs();
}

export function toggleRail() {
  set({ rail: !state.rail });
  savePrefs();
}
/** A language whose strings are already here switches at once; the first use of another one waits for its file (a moment), then switches everything together. The last pick wins. */
let languageRequest=0;
export function setLanguage(language:Language){
  if(!validLanguage(language))return;
  const request=++languageRequest;
  const apply=()=>{if(request!==languageRequest)return;setTranslationLanguage(language);set({language});savePrefs();rememberShellLanguage(language);};
  if(catalogLoaded(language))apply();else void loadCatalog(language).then(apply);
}
let shellAnnounced = false;
/** The desktop shell's tray menu follows the app's language; it reads it from a small file the host keeps (no effect in a browser). */
function rememberShellLanguage(language:Language){api.post('/api/shell/prefs',{language}).catch(()=>undefined);}
/** The shell started on another port than it wanted: the chats and settings saved on that port are not here, so say so once (#3402). */
async function announcePortNotice(){
  try{
    const shell=await api.get<{portNotice:{wanted:number;used:number;terminal?:boolean;reserved?:boolean}|null}>('/api/shell');
    /* A model started from the Terminal holds the port (#6278): say that, and that the Terminal's page there needs its own key. */
    if(shell.portNotice?.terminal)pushToast('warn',tr('A model is already running from the Terminal'),tr('A model started with strata launch is using port {0}, so Strata opened on port {1} instead. The Terminal’s page on port {0} asks for its own API key, and this app does not use that page. To load a model here, stop the Terminal’s one first (strata launch --stop). Your chats stay on disk; only window preferences depend on the port.',[shell.portNotice.wanted,shell.portNotice.used]));
    /* Nothing listens on it: the system keeps it back (WSL mirrored networking, Hyper-V, Docker). The port Strata took is remembered for the next start (#7244). */
    else if(shell.portNotice?.reserved)pushToast('warn',tr('Port {0} is reserved by the system',[shell.portNotice.wanted]),tr('Nothing is using port {0}, but the system keeps it back; on Windows this is often WSL (mirrored networking), Hyper-V or Docker. Strata started on port {1} and will use it again next time, so your chats and settings stay in one place. To choose a port yourself, open Settings and set App port. Your chats stay on disk; only window preferences depend on the port.',[shell.portNotice.wanted,shell.portNotice.used]));
    else if(shell.portNotice)pushToast('warn',tr('Strata could not use its port'),tr('Port {0} is used by another program, so Strata started on port {1}. Your chats stay on disk; close the other program and restart Strata to return to port {0}.',[shell.portNotice.wanted,shell.portNotice.used]));
  }catch{/* a browser or an older host has no shell */}
}
export function setFontFamily(fontFamily:string){set({fontFamily:fontFamily.trim().slice(0,128).replace(/[\x00-\x1f]/g,'')});savePrefs();}

export function setFocus(focus: boolean) {
  set({ focus });
  savePrefs();
}

export function toggleFocus() {
  setFocus(!state.focus);
}

/**
 * Puts every appearance and reading preference back to its shipped value.
 *
 * Deliberately excludes `shareTelemetry`: a privacy choice is not an appearance
 * setting, and re-enabling reporting as a side effect of resetting one's font
 * size would be exactly the kind of thing this control exists to prevent.
 *
 * Deliberately does **not** touch `rail` or `focus`: those are where you happen
 * to be working, not settings you chose, and collapsing the sidebar on someone
 * who asked to reset their font size would be a surprise. The engine has its own
 * reset, since an expert override and a font size have nothing to do with each
 * other.
 */
export function resetAppearance() {
  set({
    fontFamily: PREFS_DEFAULTS.fontFamily,
    theme: PREFS_DEFAULTS.theme,
    contrast: PREFS_DEFAULTS.contrast,
    contentFontSize: PREFS_DEFAULTS.contentFontSize,
    density: PREFS_DEFAULTS.density,
    replyWidth: PREFS_DEFAULTS.replyWidth,
    motion: PREFS_DEFAULTS.motion,
    transparency: (() => { try { localStorage.removeItem(TRANSPARENCY_CHOSEN_KEY); } catch { /* nothing saved */ } return linuxTransparency(PREFS_DEFAULTS.transparency); })(),
    uiScale: PREFS_DEFAULTS.uiScale,
  });
  savePrefs();
}

/**
 * Records the standing privacy choice.
 *
 * The control was local component state that nothing persisted and nothing
 * read — it snapped back on every reload, so a reader who turned reporting off
 * had no way to know their choice had not been recorded. A privacy control that
 * silently forgets is worse than no control at all.
 */
export function setShareTelemetry(on: boolean) {
  set({ shareTelemetry: on });
  savePrefs();
}

export function setContentFontSize(px: number) {
  const clamped = Math.min(CONTENT_FS_MAX, Math.max(CONTENT_FS_MIN, Math.round(px)));
  set({ contentFontSize: clamped });
  savePrefs();
}

export function setDensity(density: 'comfortable' | 'compact') {
  set({ density });
  savePrefs();
}

export function setReplyWidth(replyWidth: ReplyWidth) {
  set({ replyWidth: validReplyWidth(replyWidth) });
  savePrefs();
}

export function setMotion(motion: 'system' | 'full' | 'reduced') {
  set({ motion });
  savePrefs();
}

export function setTransparency(transparency: 'translucent' | 'opaque') {
  try { localStorage.setItem(TRANSPARENCY_CHOSEN_KEY, '1'); } catch { /* the choice still applies this run */ }
  set({ transparency });
  savePrefs();
}

/** The electricity price for the Monitor's cost line: a positive price per kWh; 0 turns the line off. The currency is the detected one unless a three-letter code is given (#3628). */
export function setElectricity(price: number, currency: string) {
  const ok = Number.isFinite(price) && price > 0 && price < 1000;
  set({ electricityPrice: ok ? Math.round(price * 10000) / 10000 : 0, electricityCurrency: /^[A-Za-z]{3}$/.test(currency) ? currency.toUpperCase() : '' });
  savePrefs();
}

export function setWhileBusy(whileBusy: WhileBusy) {
  if (!validWhileBusy(whileBusy)) return;
  set({ whileBusy });
  savePrefs();
}

function deliveryContext(owner?: Session) {
  const engine = nativeState(), instance = engine?.instances.find(i => i.id === engine.defaultId);
  const workspace = workspaceIdForSession(state.workspaces, owner) ?? state.activeWorkspace;
  return JSON.stringify([owner?.id, workspace, state.workspaces.find(w => w.id === workspace)?.path,
    effectiveFolder(owner?.id) ?? state.workspaces.find(w => w.id === workspace)?.path, owner?.preferences ?? state.chatDefaults, state.remoteModel,
    instance?.id, instance?.model, state.library?.loaded ?? state.library?.current]);
}

function enqueueWaiting(sessionId: string, input: WaitingInput) {
  const list = state.parked[sessionId] ?? [];
  if (list.some(item => item.id === input.id)) return;
  set({ parked: { ...state.parked, [sessionId]: [...list, input] } });
}

/** Only an explicit refusal of live delivery can park a fresh local follow-up. A late
 * refusal for an old turn is recoverable but cannot be sent by the new turn. */
export function parkMessage(sessionId: string, text: string, requestId?: string) {
  const owner = state.sessions.find(s => s.id === sessionId);
  if (!text.trim() || !owner || owner.summary || owner.trashedAt) return;
  const input = { id: uid('park'), text: text.trim() };
  rememberWaitingInput(sessionId, input);
  const turn = liveTurns.get(sessionId);
  if (turn && requestId && turn.requestId === requestId && !turn.suspended && !turn.stopping && !turn.follower &&
      state.activeSession === sessionId && !state.openingChat && turn.context === deliveryContext(owner)) {
    enqueueWaiting(sessionId, input);
  }
}

function pauseWaiting(sessionId: string) {
  if (!state.parked[sessionId]) return;
  const parked = { ...state.parked };
  delete parked[sessionId];
  set({ parked });
}

// Only the original window owns the live queue. Store the words with their chat
// so a restart can offer them for review without issuing a new request.
function rememberWaitingInput(sessionId: string, input: WaitingInput) {
  patchSession(sessionId, s => {
    const existing = s.waitingInputs?.find(m => m.id === input.id);
    if (!existing) return { ...s, waitingInputs: [...(s.waitingInputs ?? []), input] };
    // A precise, ordered receipt wins over an earlier HTTP acknowledgement.
    if (!existing.uncertain || input.uncertain || existing.text !== input.text) return s;
    return { ...s, waitingInputs: s.waitingInputs!.map(m => m === existing ? input : m) };
  }, false);
}

function withoutWaitingInput(session: Session, id?: string): Session {
  if (!id || !session.waitingInputs?.some(m => m.id === id)) return session;
  const rest = session.waitingInputs.filter(m => m.id !== id);
  return { ...session, waitingInputs: rest.length ? rest : undefined };
}

export function forgetWaitingInput(sessionId: string, id: string) {
  patchSession(sessionId, s => withoutWaitingInput(s, id), false);
}

/** A follow-up keeps the engine and request identity but starts a fresh series of observations. */
function continuedReply(reply: ChatMessage | undefined, id: string, at: string): ChatMessage {
  const { requestId, model, remoteModel, quant, contextMax, demo, agentTurn } = reply ?? {};
  return { id, role: 'assistant', content: '', at, streaming: true, requestId, model, remoteModel, quant, contextMax, demo, agentTurn };
}

// A local demo proposal is not a pending action on the host.
const unfinishedTool = (t: ToolCall) => !t.superseded && (t.state === 'running' || (t.live && t.state === 'proposed'));

/** A disk checkpoint may lag the transcript. Only a live host can correct
 * divergent text, and even then a shorter prefix is a stale snapshot. */
function catchUpText(reply: ChatMessage, content: string, reasoning: string, checkpoint: boolean) {
  const said = tidyAnswer(content);
  let next = reply;
  if (said.startsWith(reply.content) && said.length > reply.content.length) {
    next = { ...reply, content: said, ...(reply.blocks ? { blocks: appendText(reply.blocks, said.slice(reply.content.length)) } : {}) };
  } else if (!checkpoint && !reply.content.startsWith(said)) {
    next = { ...reply, content: said, blocks: undefined };
  }
  const thought = reply.reasoning ?? '';
  if (reasoning && reasoning.length >= thought.length && (!checkpoint || reasoning.startsWith(thought))) {
    next = { ...next, reasoning };
  }
  return next;
}

/** A single Harness request can span several replies separated by live user
 * messages. Reconcile only the contiguous tail belonging to this request. */
function catchUpTurn(rows: ChatMessage[], replyId: string, requestId: string, frame: Record<string, unknown>, replayed: Set<string>) {
  const last = rows.length - 1;
  if (rows[last]?.id !== replyId || rows[last].requestId !== requestId || rows[last].role !== 'assistant') return rows;
  let first = last;
  while (first >= 2 && rows[first - 1].role === 'user' && rows[first - 2].role === 'assistant' && rows[first - 2].requestId === requestId) first -= 2;
  const content = typeof frame.content === 'string' ? frame.content : '';
  const reasoning = typeof frame.reasoning === 'string' ? frame.reasoning : '';
  const checkpoint = frame.checkpoint === true;
  if (checkpoint && (typeof frame.content !== 'string' ||
      (frame.reasoning !== undefined && typeof frame.reasoning !== 'string') ||
      (frame.followUps !== undefined && !Array.isArray(frame.followUps)))) return rows;
  // A journal can extend each saved prefix, but it cannot correct it. Reject
  // the entire snapshot before changing the transcript or retiring any input.
  const compatible = (reply: ChatMessage, text: string, thought: string) =>
    tidyAnswer(text).startsWith(reply.content) && thought.startsWith(reply.reasoning ?? '');
  const messages = rows.slice();
  if (!Array.isArray(frame.followUps) || !frame.followUps.length) {
    if (checkpoint && (first !== last || !compatible(rows[last], content, reasoning))) return rows;
    // Older hosts send the entire answer without split points. Remove only
    // an exact prefix made from already saved replies in this same request.
    const tail = (field: 'content' | 'reasoning', text: string) => {
      let earlier = '';
      for (let i = first; i < last; i += 2) earlier += rows[i][field] ?? '';
      if (text.startsWith(earlier)) return text.slice(earlier.length);
      if (earlier.startsWith(text)) return '';
      const current = rows[last][field];
      return current && text.startsWith(current) ? text : '';
    };
    messages[last] = catchUpText(rows[last], tail('content', tidyAnswer(content)), tail('reasoning', reasoning), checkpoint);
    return messages;
  }
  // The host sends UTF-16 offsets into the two accumulated strings. A
  // queued message may already have a different id assigned by the UI.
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
    if (checkpoint && !compatible(messages[index], text, thought)) return rows;
    const reply = catchUpText(messages[index], text, thought, true);
    messages[index] = { ...reply, streaming: false };
    if (!existing) {
      // Independent recoveries of one missed message get the same reply ID.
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
  if (checkpoint && !compatible(messages[index], content.slice(start), reasoning.slice(thoughtStart))) return rows;
  for (const point of frame.followUps) replayed.add(point.id);
  messages[index] = catchUpText(messages[index], content.slice(start), reasoning.slice(thoughtStart), checkpoint);
  return messages;
}

/** Put a live follow-up between the current reply and a new continuation. The
 * Harness keeps one streaming turn, but its transcript must retain the actual
 * order: text written before the follow-up, the follow-up, then later text. */
function recordAgentFollowUp(sessionId: string, value: { id?: unknown; text?: unknown; at?: unknown } | null | undefined, replyId: string): string | null {
  if (typeof value?.id !== 'string' || typeof value.text !== 'string' || typeof value.at !== 'string') return null;
  const { id, text, at } = value;
  const message: ChatMessage = { id, role: 'user', content: text, at };
  const continuationId = uid('m');
  let recorded = false;
  patchSession(sessionId, session => {
    if (session.messages.some(existing => existing.id === message.id)) return session;
    const quotes = takeQuoteSources(message.content);
    const next = quotes ? { ...message, quotes } : message;
    const replyIndex = session.messages.findIndex(existing => existing.id === replyId);
    if (replyIndex < 0) return { ...session, updatedAt: new Date().toISOString(), messages: [...session.messages, next] };
    const reply = session.messages[replyIndex];
    const continuation = continuedReply(reply, continuationId, at);
    recorded = true;
    return { ...withoutWaitingInput(session, id), updatedAt: new Date().toISOString(), messages: [...session.messages.slice(0, replyIndex), { ...reply, streaming: false }, next, continuation, ...session.messages.slice(replyIndex + 1)] };
  });
  return recorded ? continuationId : null;
}

// An acknowledgement can beat its matching stream frame, or be the only
// evidence left after disconnect. Wait for the ordered frame to insert the row.
export function rememberReceipt(sessionId: string, value: unknown) {
  const receipt = value as Partial<WaitingInput> | undefined;
  if (!receipt || typeof receipt.id !== 'string' || typeof receipt.text !== 'string') return;
  const session = state.sessions.find(s => s.id === sessionId);
  if (!session || session.trashedAt || session.summary || session.messages.some(m => m.id === receipt.id)) return;
  rememberWaitingInput(sessionId, { id: receipt.id, text: receipt.text, uncertain: true });
}

/** Tell the parent in its own live session. A plain chat or a turn that just ended can accept it as a regular follow-up instead. */
export async function steerMessage(sessionId: string, message: string, requestId = liveTurns.get(sessionId)?.requestId): Promise<boolean> {
  try {
    if (!requestId || requestId !== liveTurns.get(sessionId)?.requestId) return false;
    const receipt = await api.post<{message?: unknown}>('/api/chat/steer', { sessionId, message, ...(requestId ? { requestId } : {}) });
    rememberReceipt(sessionId, receipt?.message);
    return true;
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) return false;
    throw error;
  }
}
function setAsks(sessionId: string, list: AgentAsk[]) {
  const next = { ...state.agentAsks };
  if (list.length) next[sessionId] = list; else delete next[sessionId];
  set({ agentAsks: next });
}
/** The agent asked the person something (a frame of the host), or the question ended without an answer. */
export function addAgentAsk(sessionId: string, frame: { callId?: unknown; questions?: unknown; agentName?: unknown }) {
  const ask = readAsk(frame);
  // A /loop runs without anyone there: the question is skipped at once, so the loop never waits for an answer.
  if (ask && loopScheduler.isRunning(sessionId)) { void answerAgentAsk(sessionId, ask.callId, null).catch(() => {}); return; }
  if (!ask) return;
  const known = (state.agentAsks[sessionId] ?? []).some(a => a.callId === ask.callId);
  setAsks(sessionId, [...(state.agentAsks[sessionId] ?? []).filter(a => a.callId !== ask.callId), ask]);
  // #5617: a question waits for the person like an approval does: the same opt-in notification, once per question
  if (!known) void questionAsked(state.approvalNotify);
}
export function removeAgentAsk(sessionId: string, callId?: string) {
  const rest = callId === undefined ? [] : (state.agentAsks[sessionId] ?? []).filter(a => a.callId !== callId);
  if ((state.agentAsks[sessionId]?.length ?? 0) !== rest.length) setAsks(sessionId, rest);
}
/** Sends the person's answer to the agent, or a skip (answers null). A refusal comes back as an error for the card to say in words.
 *  A 409 (already answered / assistant moved on) clears the stale card instead of leaving a dead card behind (#6668). */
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

/** Puts a turn or a selected passage above the message box. */
export function addQuote(sessionId: string, text: string, messageId: string, role: 'user' | 'assistant') {
  const list = state.quotes[sessionId] ?? [];
  const next = addToQuotes(list, { text, messageId, role });
  if (next.length !== list.length) set({ quotes: { ...state.quotes, [sessionId]: next } });
}
export function removeQuote(sessionId: string, id: string) {
  const rest = (state.quotes[sessionId] ?? []).filter(q => q.id !== id);
  const next = { ...state.quotes };
  if (rest.length) next[sessionId] = rest; else delete next[sessionId];
  set({ quotes: next });
}
export function clearQuotes(sessionId: string) {
  if (!state.quotes[sessionId]) return;
  const next = { ...state.quotes };
  delete next[sessionId];
  set({ quotes: next });
}

/** The first parked message of a chat, taken out of the list (to send it, or to give it back to the box). */
export function takeParked(sessionId: string, index = 0): WaitingInput | undefined {
  const list = state.parked[sessionId] ?? [];
  if (index < 0 || index >= list.length) return undefined;
  const rest = list.filter((_, i) => i !== index);
  const next = { ...state.parked };
  if (rest.length) next[sessionId] = rest; else delete next[sessionId];
  set({ parked: next });
  return list[index];
}

export function setDoneSound(doneSound: boolean) {
  set({ doneSound });
  savePrefs();
}

export function setApprovalNotify(approvalNotify: boolean) {
  set({ approvalNotify });
  savePrefs();
}

/** Settings > General > Number quotes (#5993). */
export function setNumberQuotes(numberQuotes: boolean) {
  set({ numberQuotes: numberQuotes === true });
  savePrefs();
}

/** Settings > General > Hide failed steps (#7184). Saved from the first choice on. */
export function setHideFailedTools(hideFailedTools: boolean) {
  hideFailedToolsChosen = true;
  set({ hideFailedTools: hideFailedTools === true });
  savePrefs();
}

export function setAutoUpdateCheck(autoUpdateCheck: boolean) {
  set({ autoUpdateCheck: autoUpdateCheck === true });
  savePrefs();
}

export function markAutoUpdateChecked(at = Date.now()) {
  set({ lastAutoUpdateCheckAt: at });
  savePrefs();
}

export function setAutoChatTitle(autoChatTitle: boolean) {
  set({ autoChatTitle: autoChatTitle === true });
  savePrefs();
}

/** Change what a new conversation starts with. Existing chats keep what they already have. */
export function setChatDefaults(patch: Partial<ChatDefaults>) {
  set({ chatDefaults: validChatDefaults({ ...state.chatDefaults, ...patch }) });
  savePrefs();
}

export const UI_SCALES = [0.9, 1, 1.1, 1.25, 1.5, 1.75, 2] as const;

export function setUiScale(uiScale: number) {
  set({ uiScale });
  savePrefs();
}

export const CONTENT_FONT_RANGE = { min: CONTENT_FS_MIN, max: CONTENT_FS_MAX };

/* -------------------------------------------------------------- workspaces */

/** Opens the system folder chooser. Returns null when it is dismissed. */
export async function pickWorkspace(): Promise<string | null> {
  const res = await postWithFolderFallback<{ path?: string; cancelled?: boolean }>('/api/workspaces/pick') as { path?: string };
  return res.path ?? null;
}

export async function addWorkspace(path: string) {
  try {
    const ws = await api.post<Workspace>('/api/workspaces', { path });
    set({ workspaces: [...state.workspaces, ws] });
    pushToast('success', 'Workspace added', `Strata can now read files in ${ws.name}.`);
  } catch (err) {
    pushToast('error', "Couldn't add that folder", err instanceof Error ? err.message : String(err));
  }
}

/** The name the sidebar shows for a workspace; its folder is unchanged. */
export async function renameWorkspace(id: string, name: string) {
  try {
    const ws = await api.patch<Workspace>(`/api/workspaces/${id}`, { name });
    set({ workspaces: state.workspaces.map(w => (w.id === id ? { ...w, name: ws.name } : w)) });
  } catch (err) {
    pushToast('error', "Couldn't rename that workspace", err instanceof Error ? err.message : String(err));
  }
}

export async function removeWorkspace(id: string) {
  const ws = state.workspaces.find((w) => w.id === id);
  try {
    await api.del(`/api/workspaces/${id}`);
    set({ workspaces: state.workspaces.filter((w) => w.id !== id) });
    if (state.activeWorkspace === id) set({ activeWorkspace: state.workspaces[0]?.id ?? null });
  } catch (err) {
    pushToast('error', "Couldn't remove that workspace", err instanceof Error ? err.message : String(err));
  }
  void ws;
}

export const TRASH_RETENTION_MS = 7 * 24 * 60 * 60 * 1000;

export function expiredTrash(sessions: Session[], now: number, liveIds: ReadonlySet<string>) {
  return sessions.filter(s => s.trashedAt && !liveIds.has(s.id) && now - Date.parse(s.trashedAt) >= TRASH_RETENTION_MS);
}

const movingChats = new Set<string>();
let trashNotice: string | undefined;
function busyChat(id: string) {
  return liveTurns.has(id) || pendingApprovals.has(id) || loopScheduler.isRunning(id)
    || state.sessions.find(s => s.id === id)?.loop?.state === 'running';
}

export function pruneExpiredTrash(now = Date.now()) {
  if (!chatsRead || state.historyOffline) return;
  for (const s of expiredTrash(state.sessions, now, new Set(liveChatIds()))) {
    if (!movingChats.has(s.id) && !sessionWriter.dirty(s)) deleteSession(s.id);
  }
}

/** Keep the row where it was until the host commits its deadline or restore. */
export async function changeTrash(id: string, restore = false) {
  if (movingChats.has(id)) return false;
  movingChats.add(id);
  try {
    if (busyChat(id)) throw new Error(tr('Wait for this chat to finish.'));
    const before = state.sessions.find(s => s.id === id);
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
    if (!restore) {
      pauseWaiting(id);
      if (hasActiveBrowserView(id)) void closeBrowserSession(id);
      trashNotice = pushToast('info', 'Moved to Trash', before.title, {
        label: 'Undo', temporary: true,
        run: () => {
          if (state.sessions.find(s => s.id === id)?.trashedAt === next.trashedAt) void changeTrash(id, true);
        },
      });
    } else trashNotice = pushToast('success', 'Chat restored', before.title);
    return true;
  } catch (e) {
    pushToast('error', 'Could not change this chat', e instanceof Error ? e.message : undefined);
    await loadChatsFromHost();
    return false;
  } finally { movingChats.delete(id); }
}

export function toggleArchive(id: string, nowIso = new Date().toISOString()) {
  if (busyChat(id) || movingChats.has(id)) { pushToast('warn', 'Wait for this chat to finish.'); return; }
  if (loadBeforeEdit(id, () => toggleArchive(id, nowIso))) return;
  const sessions = state.sessions.map((s) => {
    if (s.id !== id) return s;
    const nextArchived = !s.archived;
    return { ...s, archived: nextArchived, archivedAt: nextArchived ? nowIso : undefined };
  });
  persistSessions(sessions);
  set({ sessions });
}

export function togglePin(id: string) {
  if (loadBeforeEdit(id, () => togglePin(id))) return;
  const sessions = state.sessions.map((s) => (s.id === id ? { ...s, pinned: !s.pinned } : s));
  persistSessions(sessions);
  set({ sessions });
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

export function setPalette(open: boolean) {
  set({ paletteOpen: open });
}

export function setShortcuts(open: boolean) {
  set({ shortcutsOpen: open });
}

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
      if (typeof data.chatId === 'string') applyGoalFrame(data.chatId, data.goal);
      break;
    case 'chat-wake':
      // The agent answers by itself (a background command finished after its turn ended): that reply streams in as a new message.
      if (typeof data.chatId === 'string' && typeof data.requestId === 'string') void attachWake(data.chatId, data.requestId);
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
      // A blocked scheduled run has already ended. Only live chat calls can ask for approval.
      if (typeof window !== 'undefined') window.dispatchEvent?.(new Event('strata:tasks'));
      const t = data as unknown as { title?: string; status?: string; attention?: string | null; error?: string | null };
      if (t.status === 'error') pushToast('error', 'Task failed', String(t.title ?? ''));
      else if (t.status === 'cancelled') pushToast('info', 'Run stopped', String(t.title ?? ''));
      else if (t.attention) pushToast('warn', 'Change blocked', String(t.title ?? ''));
      else if (t.status === 'done') { pushToast('success', 'Task finished', String(t.title ?? '')); workFinished(state.doneSound, Infinity); }
      break;
    }
    case 'chats':
      // Another window saved or removed a chat (this window's own saves carry its name and are ignored).
      if (typeof data.id === 'string' && data.from !== WINDOW_ID) void applyChatChange(data.id, typeof data.rev === 'number' ? data.rev : null, data.deleted === true);
      break;
    case 'agent':
      if (typeof data.sessionId === 'string') patchSession(data.sessionId, s => ({ ...s, agents: updateAgent(s.agents ?? [], data.agent) }));
      break;
    case 'browser-view':
      applyBrowserViewEvent(data);
      break;
    default:
      break;
  }
}

/** QAGUI 0213: how long one start-up GET may take, how often it is tried, and the pause between tries (a test may shorten them). */
export const bootstrapTiming = { timeoutMs: 8000, tries: 3, backoffMs: 400 };

/** One GET with a time limit, tried again after a timeout, a lost connection or a host error. A refusal (4xx) is final. */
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
    // Only what the first screen cannot do without holds up 'live'; the rest is read at the same time and fills in when it arrives.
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
      activeWorkspace: workspaceState.workspaces.some(w => w.id === state.activeWorkspace) ? state.activeWorkspace : workspaceIdForSession(workspaceState.workspaces, state.sessions.find(s => s.id === state.activeSession)) ?? workspaceState.workspaces[0]?.id ?? null,
      connection: 'live',
    });
    void late.hardware.then(hardware => { if (hardware) set({ hardware }); });
    void late.monitor.then(monitor => { if (monitor && state.monitor === previousMonitor) set({ monitor }); });
    void late.imageModels.then(imageModels => { if (imageModels) set({ imageModels }); });
    void late.runtime.then(runtime => { if (runtime) set({ runtime }); });
    if (!shellAnnounced) { shellAnnounced = true; void announcePortNotice(); rememberShellLanguage(state.language); }
    closeEvents?.();
    let reconnect = false;
    closeEvents = onEvent(applyEvent, (status) => {
      if (status === 'offline') reconnect = true;
      if (status === 'live' && reconnect) {
        reconnect = false;
        // The restarted host may have new logs, config or readiness. Refresh
        // those facts in place while retaining conversations and unsent drafts.
        // A reply the agent began by itself while the event stream was down was announced to no one: ask for it now.
        void bootstrap().then(() => takeOverTurns());
        return;
      }
      set({ connection: status });
    });
  } catch (err) {
    set({ ready: true, connection: 'offline' });
    pushToast(
      'error',
      'Engine host unreachable',
      err instanceof Error ? err.message : 'Start it with `npm run host` and reload.',
    );
  }
}

/* ------------------------------------------------------------- reads/writes */

export async function refreshHardware() {
  set((s) => ({ busy: { ...s.busy, hardware: true } }));
  try {
    set({ hardware: await api.get<Hardware>('/api/hardware?reprobe=1') });
  } finally {
    set((s) => ({ busy: { ...s.busy, hardware: false } }));
  }
}

function modelFits(id: string) {
  const model = state.library?.variants.find(v => v.id === id);
  if (state.library?.mode === 'real' && model && state.hardware && state.engine && ['too-large', 'unsupported'].includes(estimate(model, state.hardware, execution(Object.fromEntries(state.engine.expert.map(p => [p.id, p.value])), contextTokens(state.engine.beginner.contextLength))).fit)) {
    pushToast('warn', 'Choose a smaller model', 'The estimated memory requirement exceeds this computer.');
    return false;
  }
  return true;
}

export async function selectImageModel(selected: ImageModelChoice) {
  set(s => ({ busy: { ...s.busy, 'image:select': true } }));
  try { set({ imageModels: await api.patch<ImageModelLibrary>('/api/image-models', { selected }) }); }
  finally { set(s => ({ busy: { ...s.busy, 'image:select': false } })); }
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
  // Download eligibility is checked against disk space by the host. Runtime fit
  // is reviewed separately when the model is loaded.
  if (state.busy[`install:${id}`]) return false;
  set((s) => ({ busy: { ...s.busy, [`install:${id}`]: true } }));
  try {
    const library = libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/install`));
    set({ library });
    const complete = library.variants.find(v => v.id === id)?.state === 'installed';
    pushToast(complete ? 'success' : 'info', complete ? 'Files installed' : library.mode === 'simulated' ? 'Example installation started' : 'Download started', complete ? 'Load the model to start a request.' : 'Progress is shown in Models.');
    return true;
  } catch (err) {
    pushToast('error', 'Download failed', err instanceof Error ? err.message : undefined);
    return false;
  } finally {
    set((s) => ({ busy: { ...s.busy, [`install:${id}`]: false } }));
  }
}

export async function cancelInstall(id: string) {
  try { set({ library: libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/cancel`)) }); } catch (e) { pushToast('error', 'Cancel failed', e instanceof Error ? e.message : String(e)); }
}

export async function loadVariant(id: string) {
  if (!modelFits(id)) return false;
  if (!lifecycleAvailable()) return false;
  set((s) => ({ busy: { ...s.busy, [`load:${id}`]: true }, actionError: null }));
  try {
    const library = libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/load`));
    set({ library });
    const model = library.variants.find(v => v.id === id);
    if (library.loaded !== id || model?.state !== 'loaded') throw new Error(model?.error ?? 'The model did not finish loading.');
    pushToast('success', library.mode === 'simulated' ? 'Example model ready' : 'Model loaded', library.mode === 'simulated' ? 'Answers are simulated samples, not from a real model.' : 'Ready for a request.');
    return true;
  } catch (err) {
    const message = err instanceof Error ? err.message : 'The model did not load.';
    set({
      actionError: {
        label: 'Could not load model',
        message,
        retry: () => void loadVariant(id),
      },
    });
    pushToast('error', 'Could not load model', message);
    return false;
  } finally {
    set((s) => ({ busy: { ...s.busy, [`load:${id}`]: false } }));
  }
}

export async function unloadModel() {
  if (!lifecycleAvailable()) return false;
  set(s => ({ busy: { ...s.busy, unload: true } }));
  try {
    const previousInstance=state.runtime?.defaultId;
    const library = libraryResponse(await api.post<ModelLibrary>('/api/models/unload'));
    const runtime=await api.get<RuntimeModels>('/api/runtime');
    set({runtime});
    set({ library });
    if (previousInstance?runtime.instances.some(i=>i.id===previousInstance):library.loaded!==null) throw new Error('The engine still reports this model instance as loaded.');
    pushToast('info', 'Model unloaded', library.mode === 'simulated' ? 'Example load state cleared.' : 'Model memory released.');
    return true;
  } catch (err) { pushToast('error', 'Unload failed', err instanceof Error ? err.message : String(err)); return false; }
  finally { set(s => ({ busy: { ...s.busy, unload: false } })); }
}

export async function removeVariant(id: string) {
  if (state.library?.loaded === id && !lifecycleAvailable()) return false;
  const local = !!state.library?.variants.find(v => v.id === id)?.local;
  try { const library = libraryResponse(await api.del<ModelLibrary>(`/api/models/${id}`)); set({ library });
    const remaining = library.variants.find(v => v.id === id);
    if (remaining && remaining.state !== 'available') throw new Error('The model files were not removed.');
    pushToast('success', local ? 'Local model removed' : 'Files removed', local ? 'The original GGUF files are kept.' : library.mode === 'simulated' ? 'Example install state cleared.' : 'Model files removed from disk.'); return true;
  } catch (e) { pushToast('error', 'Remove failed', e instanceof Error ? e.message : String(e)); return false; }
}

export async function waitForInstalled(id: string) {
  const deadline = Date.now() + 60 * 60 * 1000;
  while (Date.now() < deadline) {
    const v = state.library?.variants.find(v => v.id === id);
    if (v && ['installed', 'loaded'].includes(v.state)) return;
    if (!v || ['available', 'error'].includes(v.state)) throw new Error(v?.error ?? 'Download cancelled.');
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  throw new Error('Download timed out. Try again from Models.');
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
  set((s) => ({ busy: { ...s.busy, restart: true }, actionError: null }));
  try {
    const engine = await api.post<EngineConfig>('/api/engine/restart');
    set({ engine });
    if (!engine.engine.running) throw new Error(engine.engine.error ?? 'The engine is not running. Load a model before applying settings.');
    pushToast('success', 'Engine restarted', 'Warm-up takes a few seconds.');
    return true;
  } catch (err) {
    // Reported in place as well as in a toast: the toast is a summary, the
    // surface that failed is where the retry belongs.
    set({
      actionError: {
        label: 'Restart failed',
        message: err instanceof Error ? err.message : 'The engine did not come back up.',
        retry: () => void restartEngine(),
      },
    });
    pushToast('error', 'Restart failed', err instanceof Error ? err.message : undefined);
    return false;
  } finally {
    set((s) => ({ busy: { ...s.busy, restart: false } }));
  }
}

export function dismissActionError() {
  set({ actionError: null });
}

export async function resetEngine() {
  set({ engine: await api.post<EngineConfig>('/api/engine/reset') });
  pushToast('info', 'Back to recommended', 'Every value returned to the safe default.');
}

/**
 * Checks an engine config — the saved one by default, or a draft to preview what
 * a change would do before committing to it.
 */
export async function validateEngine(draft?: unknown) {
  return api.post<{
    ok: boolean;
    issues: { level: 'warn' | 'error'; message: string }[];
    predicted?: EngineConfig['predicted'];
  }>('/api/engine/validate', draft ?? {});
}

export async function exportEngine() {
  return api.get<Record<string, unknown>>('/api/engine/export');
}

let servingRead = 0;
function receiveServing(incoming: ServingState) {
  // A slow response must not roll back a later event or update its timestamp.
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
  const result = await api.post<ServingState>('/api/serving/tunnel', body);
  receiveServing(result);
}

export async function setLocalSharing(enabled: boolean) {
  const result = await api.post<ServingState>('/api/serving/share', { enabled });
  receiveServing(result);
}

export async function setServingAccess(patch: { otherDevices?: boolean; apiKey?: string | null }) {
  const result = await api.patch<ServingState>('/api/serving', patch);
  receiveServing(result);
}

/** #5661: let apps on this computer use this model's MCP tools through the API (off by default). */
export async function setMcpTools(model: string, on: boolean) {
  const result = await api.patch<ServingState>('/api/serving', mcpToolsPatch(model, on));
  receiveServing(result);
}

export async function pauseServing(paused: boolean) {
  const result = await api.patch<ServingState>('/api/serving', { pauseServing: paused });
  receiveServing(result);
}

export async function cancelRequest(id: string) {
  const result = await api.post<ServingState>(`/api/serving/requests/${encodeURIComponent(id)}/cancel`);
  receiveServing(result);
}

let skillRead = 0;
export async function setSkills(skills: Skill[]) {
  if (!Array.isArray(skills) || !skills.every(s => typeof s?.id === 'string' && typeof s.name === 'string' &&
      typeof s.enabled === 'boolean' && Array.isArray(s.triggers) && s.triggers.every(t => typeof t === 'string') &&
      (s.body == null || typeof s.body === 'string'))) throw new Error(tr('Couldn’t load skills.'));
  // A live update or a successful edit supersedes any older inventory read.
  skillRead++;
  set({ skills, skillsStatus: 'ready' });
}

/**
 * Re-reads the skill list from the host.
 *
 * For the case where a skill was added to the workspace folder while the app was
 * open — otherwise the only way to see it is to restart.
 */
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

/** Re-reads the workspace tree from disk, for the same reason. */
let workspaceRequest: { id: string | null; abort: AbortController; done: Promise<void> } | undefined;
export function loadWorkspaceFiles(): Promise<void> {
  const id = state.activeWorkspace;
  if (workspaceRequest?.id === id && workspaceRequest) return workspaceRequest.done;
  workspaceRequest?.abort.abort();
  const abort = new AbortController();
  const done = api.get<{ path: string; entries: WorkspaceFile[] }>(`/api/workspace${id ? '?root=' + encodeURIComponent(id) : ''}`, abort.signal)
    .then(data => {
      if (!abort.signal.aborted && state.activeWorkspace === id) set({ files: data.entries, workspacePath: data.path });
    }).catch(err => {
      if (!abort.signal.aborted) {
        set({ files: [] });
        pushToast('error', 'Could not open this folder', err instanceof Error ? err.message : undefined);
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

export async function editSkill(id: string, patch: Partial<Pick<Skill, 'name' | 'description' | 'body' | 'triggers' | 'enabled' | 'onlyIn'>>) {
  await setSkills(await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(id)}`, patch));
}

export async function deleteSkill(id: string) {
  await setSkills(await api.del<Skill[]>(`/api/skills/${encodeURIComponent(id)}`));
}

/**
 * Narrows a skill to the workspace you are in, or widens it again.
 *
 * Passing null clears the narrowing. The host resolves `onlyIn` against the
 * workspace the request came from, so the answer depends on where the reader
 * is rather than on a single global switch.
 */
export async function scopeSkill(id: string, workspaceId: string | null) {
  await setSkills(await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(id)}`, { onlyIn: workspaceId }));
}

/* ---------------------------------------------------------------- sessions */

const chatTransport = createHttpTransport();
let saveToast: string | null = null;
let pendingRecovery: string | null = null;
// An earlier GET must never resurrect a removed row. A new host save after deletion can recreate the same id.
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
  enabled: false,   // on once the host's chats have been read (loadChatsFromHost), so an older copy here never replaces a newer file
  // Nothing is trimmed to fit (#5192). A chat the host cannot write keeps its last file and stays whole here; it is reported and
  // tried again. A host that does not answer is retried quietly: that is the app being down, not a full disk.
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

// Until the handover finishes, leave unedited browser copies alone, even if the startup timeout enables saves.
for (const s of state.sessions) sessionWriter.adopt(s, null);

/** The chats the host could not write, as one JSON text (to keep a copy by hand), or null when all are saved. */
export function unsavedSessionsJson(): string | null {
  const unsaved = sessionWriter.unsaved();
  return unsaved.length ? exportSessions(unsaved) : null;
}

/**
 * Save the chat list. A one-off change (new, rename, delete, pin) is sent now; `soon` is for the streaming
 * path, where a write per token grew the renderer to gigabytes (#3604, #3603): those are coalesced to one a second.
 */
function persistSessions(sessions: Session[], soon = false) {
  sessionWriter.schedule(sessions);
  if (!soon) void sessionWriter.flush();
}

/** Send the newest chat list now: a turn ended, or the page is going away. */
export function flushSessions(): Promise<SaveResult> {
  return sessionWriter.flush();
}

/** The page is going away: send what can still be sent, and keep a last-moment copy of what the host has not confirmed (taken back at the next start). */
function leavingPage() {
  saveUiResumeSnapshot({
    activeSession: state.activeSession,
    remoteModel: state.remoteModel,
    previewOpen: state.sessions.find(s => s.id === state.activeSession)?.previewOpen ?? null,
  });
  void sessionWriter.flush();
  // Another window can replace or delete a clean chat without scheduling a local write.
  const unconfirmed = sessionWriter.notOnHost(state.sessions);
  if (unconfirmed.length) {
    try {
      // Another window may have left unconfirmed chats that our writer has never seen.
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
  window.addEventListener('focus', () => { idleRefresh.onReturn(); });
  idleRefresh.start();
  startTrashSweep();
}

let chatsRead = false;
let readGeneration = 0;
/**
 * The first read of the chats at start, and again after the host came back: the host's files become the chats shown (the browser's
 * old chats are handed over first, once), then saving starts. A host that does not answer leaves the page as it is.
 */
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
        // A new conversation can be sent while a large history is still loading.
        // Its first save must land before the host starts generating.
        sessionWriter.enable();
        onPriority();
      },
      show(raw, rev) {
        if (generation !== readGeneration || state.ready || state.sessions.length || deletedChats.has(raw.id) || raw.archived || raw.trashedAt) return;
        prioritySession = fixSession(raw);
        sessionWriter.adopt(prioritySession, rev, raw);
        // This is a cold open with a known base revision and no pending browser
        // recovery. Edits can now save even while the other chats are in flight.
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
    // Keep the browser copy already shown and any work done while waiting. Never mark failed writes as saved.
    if (!state.sessions.length) {
      const fallback = readBrowserSessions(browserStorage).sessions.filter(s => !deletedChats.has(s.id)).map(fixSession);
      for (const s of fallback) sessionWriter.adopt(s, null);
      if (fallback.length) set({ sessions: fallback });
    }
    sessionWriter.enable();
    set({ historyOffline: true });
    return;
  }
  // Sessions are immutable. Rebase the read onto the actual window, including changes already saved during a slow GET.
  // In particular, never run fixSession on an active reply (it marks streaming replies as interrupted).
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
  // An edit during the GET can take precedence over a recovered copy. Leave that copy available to the next start.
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
  // Only restore the last selection during boot. A delayed history response
  // cannot retarget a new draft in an already interactive window.
  if (!state.ready && !state.activeSession && resumed?.activeSession && sessions.some(s => s.id === resumed.activeSession && !s.trashedAt && !s.archived && !s.summary)) {
    set({ activeSession: resumed.activeSession });
  }
  // Whatever the host does not have yet (a chat it refused during the move, a last-moment copy) is sent now; a refusal raises the notice.
  sessionWriter.schedule(state.sessions);
  sessionWriter.enable();
  pruneExpiredTrash();
  void resumeSessions(restored);
}

/** One chat that another window saved or removed: taken over unless this window is working in it. */
export async function applyChatChange(id: string, rev: number | null, deleted: boolean) {
  const here = state.sessions.find(s => s.id === id);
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

/** Recheck ownership after the GET. A live or locally edited row always wins. */
function adoptChatChange(got: { session: Session; rev: number }) {
  const id = got.session.id;
  if (got.rev <= sessionWriter.rev(id) || got.rev < (outstanding.get(id)?.rev ?? 0) || sessionWriter.deleting(id)) return;
  const fresh = state.sessions.find(s => s.id === id);
  if (fresh && (liveTurns.has(id) || sessionWriter.dirty(fresh))) return;
  const session = got.session.summary ? got.session : repairSession(got.session);
  sessionWriter.adopt(session, got.rev, got.session);
  const next = fresh ? state.sessions.map(s => (s.id === id ? session : s)) : [...state.sessions, session].sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
  if (sessionWriter.hasPending()) sessionWriter.schedule(next);
  set({ sessions: next, ...(session.trashedAt && state.activeSession === id ? { activeSession: null } : {}) });
}

/** After the host was away: take over what other windows saved or removed meanwhile. */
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
    // An incomplete index is not evidence that a file was deleted. Only a confirmed 404 drops a clean row here.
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

/** A copy cannot inherit permission grants, active requests or a resumable goal. */
function detachedMessage(m: ChatMessage): ChatMessage {
  return { ...m, retriedIn: undefined, requestId: undefined, streaming: false, interrupted: undefined, planRun: undefined,
    stopped: m.streaming || m.stopped, drafts: undefined,
    tools: m.tools?.map(t => t.state === 'proposed' || t.state === 'running'
      ? { ...t, live: false, state: 'denied', result: 'This action belonged to the original chat.' }
      : { ...t, live: false }) };
}

function recoveredChat(raw: Session, id = uid('s')): Session {
  const source = fixSession(raw);
  const at = new Date().toISOString();
  return { ...source, id, title: tr('{0} (recovered)', [source.title]), defaultTitle: false,
    pinned: false, archived: false, archivedAt: undefined, trashedAt: undefined, createdAt: at, updatedAt: at,
    loop: undefined, agents: undefined, timeSkips: undefined, previewOpen: undefined,
    messages: source.messages.map(detachedMessage),
  };
}

export async function recoverChatCopy(raw: Session, localConflict: boolean) {
  const original = state.sessions.find(s => s.id === raw.id);
  if (!original || (localConflict && (original !== raw || liveTurns.has(raw.id)))) throw new Error('The chat changed. Review it again.');
  const copy = recoveredChat(raw);
  // First guarantee an independent file. Never discard an unsaved version if this fails.
  const result = await chatTransport.put(copy.id, JSON.stringify(copy), 0);
  if (result.conflict) throw new Error('Could not save this copy. Please try again.');
  sessionWriter.adopt(copy, result.rev);
  const replace = localConflict && original === state.sessions.find(s => s.id === raw.id) && !liveTurns.has(raw.id);
  if (replace) sessionWriter.forget(raw.id);
  const sessions = [copy, ...state.sessions.filter(s => s.id !== copy.id && (!replace || s.id !== raw.id))];
  set({ sessions, activeSession: copy.id, reviewChatId: null });
  persistSessions(sessions);
  go('chat', copy.id);
  if (replace) void applyChatChange(raw.id, null, false);
  pushToast('success', 'Saved as a separate chat');
}

/** Delete a chat file the host cannot read. The file goes; nothing else changes (#5421). */
export async function deleteDamagedChat(id: string) {
  try {
    await chatTransport.remove(id);
    set({ damagedChats: state.damagedChats.filter(d => d !== id) });
    // dmg09 (coordinator 11-16) says what happened, so it is the toast after the delete, not the question before it
    pushToast('success', tr('{0} was deleted. Your other chats are not affected.', [`${id}.json`]));
  } catch (e) {
    pushToast('error', 'The chat file could not be deleted', e instanceof Error ? e.message : String(e));
  }
}

export function newSession(): Session {
  const session: Session = {
    id: uid('s'),
    title: 'New conversation',
    defaultTitle: true,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    messages: [],
    workspace: state.workspaces.find(w => w.id === state.activeWorkspace)?.path ?? state.workspacePath,
    tokensIn: 0,
    tokensOut: 0,
    // A new chat starts from what the person set in Settings (#4847; with the stored defaults untouched these are the very values a
    // chat with no preference showed before), on the model the composer shows: the open chat's model, or the choice made before any chat was open.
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

export function setChatPreferences(id: string | undefined, preferences: NonNullable<Session['preferences']>) {
  const sessionId = id ?? newSession().id;
  const apply = () => patchSession(sessionId, s => ({ ...s, preferences: { ...s.preferences, ...preferences } }), false);
  const turn = liveTurns.get(sessionId);
  const mode = preferences.mode;
  if (!mode || !turn?.agent) { apply(); return; }
  // Keep the displayed mode aligned with the running agent. In particular,
  // selecting Chat only cannot remove tools from an existing agent reply.
  if (mode === 'chat') { pushToast('info', 'Stop this reply or wait for it to finish before switching to Chat only.'); return; }
  if (turn.modeChanging || turn.stopping || !turn.requestId) { pushToast('info', 'Wait a moment before changing the mode.'); return; }
  turn.modeChanging = true;
  void api.post<{ applied: boolean; waiting?: number }>('/api/chat/mode', { sessionId, requestId: turn.requestId, mode }).then(result => {
    if (liveTurns.has(sessionId) && liveTurns.get(sessionId) !== turn) return;
    if (!result.applied) throw new Error('Review the current reply and try again.');
    apply();
    if (result.waiting) pushToast('info', 'Earlier requests still need your approval.');
  }).catch(error => {
    pushToast('warn', 'Could not confirm the permission change', error instanceof Error ? error.message : undefined);
  }).finally(() => { turn.modeChanging = false; });
}
export function setPreviewTabClosed(sessionId:string|undefined, artifactId:string, closed:boolean, selected:string|null) {
  if(!sessionId)return;
  patchSession(sessionId,s=>({...s,closedPreviews:closed?[...new Set([...(s.closedPreviews??[]),artifactId])]:(s.closedPreviews??[]).filter(id=>id!==artifactId),previewOpen:selected??undefined}),false);
}
/** #5548: the preview panel was closed. The chat forgets which preview was open, so the next start does not open the panel again; the tabs
 * stay, and picking one opens and remembers it as before. */
export function setPreviewPanelClosed(sessionId: string | undefined) {
  if (!sessionId) return;
  if (hasActiveBrowserView(sessionId)) void closeBrowserSession(sessionId);
  patchSession(sessionId, s => s.previewOpen === undefined ? s : { ...s, previewOpen: undefined }, false);
}
export function createChatShowcase() {
  const session=newSession();const at=new Date().toISOString();
  patchSession(session.id,s=>({...s,title:'Chat showcase · code, tools & media',showcase:true,statsAvailable:true,tokensIn:28000000,tokensOut:4000000,messages:showcaseMessages(at),agents:SHOWCASE_AGENTS,showcaseAgentStates:true}));
  go('chat',session.id);
}

/** A visible example for checking the subagent interface in the design build. */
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

export function createPreviewExamples() {
  const session = newSession();
  const at = new Date().toISOString();
  patchSession(session.id, s => ({ ...s, title: 'Design review · six previews', previewOpen:'sample-website', messages: [
    { id:uid('m'), role:'user', at, content:'Open six different output types so I can iterate on the preview design.' },
    { id:uid('m'), role:'assistant', at, demo:true, content:'Here is a design-review workspace for Fieldnotes: a website, PDF, Markdown brief, cover image, TypeScript file and release table.\n\nAll six are loaded in the panel on the right. Switch tabs to explore each view while keeping this conversation in place.', artifacts:PREVIEW_EXAMPLES },
  ] }));
  go('chat', session.id);
}

/** "Continue in a new chat" on a task: a new chat whose first message is the task's findings, what it did and its files (src/lib/task-handover.ts). */
export function continueTaskInNewChat(task: Task, message = taskHandoverMessage(task)) {
  const session = newSession();
  go('chat', session.id);
  void sendMessage(message, { title: taskHandoverTitle(task), markdown: true });
}

export function clearUnavailableSelection() {
  if (state.activeSession || state.openingChat) set({ activeSession: null });
}

/** Reopen the unsent draft in its own workspace, without creating an empty
 * history row. New chat from that composer still starts a fresh session. */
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
  const row = state.sessions.find(s => s.id === id);
  if (!row || row.trashedAt || deletedChats.has(id)) return Promise.resolve(null);
  if (!row.summary) return Promise.resolve(row);
  const existing = opening.get(id);
  if (existing) return existing;
  const read = chatTransport.get(id).then(got => {
    const current = state.sessions.find(s => s.id === id);
    if (!current || current.trashedAt || deletedChats.has(id)) return null;
    if (!current.summary) return current;
    if (!got || got.rev < sessionWriter.rev(id) || got.rev < (outstanding.get(id)?.rev ?? 0) || sessionWriter.deleting(id)) throw new Error('Chat unavailable');
    const full = fixSession(got.session);
    sessionWriter.adopt(full, got.rev, got.session);
    set({ sessions: state.sessions.map(s => s.id === id ? full : s),
      historyFailures: state.historyFailures.filter(key => key !== id) });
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
  const row = state.sessions.find(s => s.id === id);
  if (movingChats.has(id) || row?.trashedAt) return true;
  if (!row?.summary) return false;
  void ensureFullChat(id).then(full => { if (full && state.sessions.includes(full)) edit(); });
  return true;
}

function trimOpenedChats(active: string) {
  if (!chatTransport.incremental?.()) return;
  recentBodies.delete(active);
  recentBodies.add(active);
  const rows = new Map(state.sessions.map(s => [s.id, s]));
  let left = 16_000_000, slots = 6;
  let changed = false;
  for (const id of [...recentBodies].reverse()) {
    const s = rows.get(id);
    if (!s || s.summary) { recentBodies.delete(id); continue; }
    if (id === active || busyChat(id) || !sessionWriter.rev(id) || sessionWriter.dirty(s)
      || !sessionWriter.canEvict(id) || state.chatVersions.includes(id) || state.parked[id]?.length || s.messages.at(-1)?.interrupted) continue;
    left -= s.messages.reduce((n, m) => n + m.content.length, 0);
    if (left > 0 && slots-- > 0) continue;
    const { messages, ...meta } = s;
    const answer = [...messages].reverse().find(m => m.role === 'assistant' && !m.local);
    const row: Session = { ...meta, messages: [], unloaded: true, summary: {
      messageCount: messages.length, photoIds: messages.flatMap(m => m.photos?.map(p => p.id) ?? []),
      preview: answer?.content.slice(0, 180) ?? '', needsRecovery: false, latestFinishedAt: latestFinishedAt(messages),
      boardMessages: answer ? [{ id: answer.id, role: answer.role, content: answer.content.slice(0, 280),
        at: answer.at, error: answer.error, stopped: answer.stopped }] : [],
    } };
    sessionWriter.adopt(row, sessionWriter.rev(id));
    recentBodies.delete(id);
    rows.set(id, row);
    changed = true;
  }
  if (changed) set({ sessions: [...rows.values()] });
}

export function selectSession(id: string) {
  // A chat comes back in the workspace it was made in, so its next turn runs in the same folder (#3754).
  const target = state.sessions.find(s => s.id === id);
  if (!target || target.trashedAt) return;
  if (target.summary) {
    if (state.openingChat === id) return;
    set({ openingChat: id });
    void ensureFullChat(id).then(full => {
      if (state.openingChat !== id) return;
      if (full) selectSession(id);
      else set({ openingChat: null });
    });
    return;
  }
  const workspace = workspaceIdForSession(state.workspaces, target);
  const change = workspace && workspace !== state.activeWorkspace;
  set(change ? { activeSession: id, activeWorkspace: workspace } : { activeSession: id });
  saveUiResumeSnapshot({ activeSession: id, remoteModel: state.remoteModel, previewOpen: target?.previewOpen ?? null });
  if (change) void loadWorkspaceFiles();
  markRead(id);
  trimOpenedChats(id);
}

/** Records that a conversation has been looked at. */
export function markRead(id: string) {
  const at = new Date().toISOString();
  const sessions = state.sessions.map(s => s.id === id ? sessionWriter.markRead(s, at) : s);
  set({ sessions });
}

/**
 * Whether a conversation has moved on since it was last looked at.
 *
 * The active conversation is never unread: you are looking at it, or its reply
 * is arriving in front of you.
 */
export function isUnread(s: Session, activeSession: string | null): boolean {
  if (s.id === activeSession) return false;
  if (!s.lastReadAt) return (s.summary?.messageCount ?? s.messages.length) > 0;
  return s.updatedAt > s.lastReadAt;
}

export function deleteSession(id: string) {
  if (busyChat(id) || movingChats.has(id)) return;
  if (trashNotice) { dismissToast(trashNotice); trashNotice = undefined; }
  const removed = state.sessions.find((s) => s.id === id);
  if (removed) {
    recordDeletion(id);
    sessionWriter.queueDelete(id, result => {
      const photos = (s: Session) => s.summary?.photoIds ?? s.messages.flatMap(m => (m.photos ?? []).map(p => p.id));
      const kept = new Set(state.sessions.flatMap(s => [...photos(s), ...pendingChatPhotos(s.id).map(p => p.id)]));
      for (const p of pendingChatPhotos()) kept.add(p.id);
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

/** Move a chat to another workspace (#6051). False when it was not moved (it is working, or it is already there). */
export function moveSession(id: string, workspaceId: string): boolean {
  if (busyChat(id) || loadBeforeEdit(id, () => moveSession(id, workspaceId))) return false;
  const result = moveSessionToWorkspace(state.sessions, id, state.workspaces, workspaceId, new Set(liveChatIds()));
  if (result.refused) return false;
  persistSessions(result.sessions);
  const follow = state.activeSession === id && state.activeWorkspace !== workspaceId;
  set(follow ? { sessions: result.sessions, activeWorkspace: workspaceId } : { sessions: result.sessions });
  if (follow) void loadWorkspaceFiles();
  return true;
}

export function renameSession(id: string, title: string) {
  if (loadBeforeEdit(id, () => renameSession(id, title))) return;
  const sessions = state.sessions.map((s) => (s.id === id ? { ...s, title, defaultTitle: false } : s));
  persistSessions(sessions);
  set({ sessions });
}

function patchSession(id: string, fn: (s: Session) => Session, soon = true) {
  const sessions = state.sessions.map((s) => (s.id === id ? fn(s) : s));
  persistSessions(sessions, soon);
  set({ sessions });
}

export function dismissAgent(sessionId: string, agentId: string) {
  patchSession(sessionId, s => ({ ...s, agents: (s.agents ?? []).filter(a => a.id !== agentId), dismissedAgentIds: [...new Set([...(s.dismissedAgentIds ?? []), agentId])].slice(-200) }), false);
}

// The demo clock belongs to the session, so hiding the sidebar or navigating
// away never pauses it. Only start and completion are written to storage.
const timeSkipTimers = new Map<string, ReturnType<typeof setTimeout>>();
function scheduleTimeSkip(sessionId: string, run: TimeSkipRun) {
  const timerId = `${sessionId}:${run.id}`;
  clearTimeout(timeSkipTimers.get(timerId));
  if (run.completedAt || run.job) return;
  timeSkipTimers.set(timerId, setTimeout(() => {
    timeSkipTimers.delete(timerId);
    const session = state.sessions.find(s => s.id === sessionId);
    const current = session?.timeSkips?.find(r => r.id === run.id);
    if (!current || current.startedAt !== run.startedAt || !session?.messages.some(m => m.timeSkipId === run.id && m.role === 'assistant')) return;
    patchSession(sessionId, s => ({ ...s, updatedAt: new Date().toISOString(),
      timeSkips: s.timeSkips?.map(r => r.id === run.id ? { ...r, completedAt: run.startedAt + TIME_SKIP_DURATION } : r),
      messages: s.messages.map(m => m.timeSkipId === run.id && m.role === 'assistant' ? { ...m, content: 'The updated result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.' } : m),
    }));
  }, Math.max(0, run.startedAt + TIME_SKIP_DURATION - Date.now())));
}

export function replayTimeSkip(sessionId: string, runId: string) {
  const run = state.sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
  if (!run) return;
  const next = { ...run, startedAt: Date.now(), completedAt: undefined, retainedVersion: undefined };
  patchSession(sessionId, s => ({ ...s, timeSkips: s.timeSkips?.map(r => r.id === runId ? next : r),
    messages: s.messages.map(m => m.timeSkipId === runId && m.role === 'assistant' ? { ...m, content: 'Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.' } : m),
  }));
  scheduleTimeSkip(sessionId, next);
}

export function setTimeSkipResult(sessionId: string, runId: string, version: TimeSkipVersion) {
  const run = state.sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
  if (!run) return;
  if (run.job) { void keepTimeSkip(sessionId, runId, version); return; }
  const next = withTimeSkipResult(run, version, Date.now());
  if (next === run) return;
  patchSession(sessionId, s => ({ ...s, timeSkips: s.timeSkips?.map(r => r.id === runId ? next : r) }));
}

/* ------------------------------------------------------- Time-skip, for real
   The host copies the chat's folder, lets the assistant change the copy, checks it and keeps the original untouched until the
   person chooses. The sidebar follows the job's own record; nothing here invents progress. */
const TS_TERMINAL = ['completed', 'cancelled', 'failed', 'interrupted'];
const TS_WORKING = () => tr('Working on a copy of your files. Follow the progress in the sidebar.');
const TS_READY = () => tr('The result is ready. Switch between Original and Updated, or compare them side by side.');

function patchRun(sessionId: string, runId: string, fn: (run: TimeSkipRun) => TimeSkipRun, content?: string) {
  patchSession(sessionId, s => ({ ...s, updatedAt: new Date().toISOString(),
    timeSkips: s.timeSkips?.map(r => r.id === runId ? fn(r) : r),
    messages: content === undefined ? s.messages : s.messages.map(m => m.timeSkipId === runId && m.role === 'assistant' ? { ...m, content } : m),
  }));
}

/** The job's error in a sentence a person can use. */
export function plainTimeSkipError(raw: string | null | undefined): string {
  const text = String(raw ?? '').trim();
  if (!text) return tr('Something went wrong.');
  const afterExit = /\(exit \d+\):\s*([\s\S]*)$/.exec(text);
  const body = (afterExit?.[1] ?? text).replace(/^\w*Error:\s*/, '').trim();
  if (/destination changed|refusing to overwrite/i.test(body)) return tr('Your files changed after this trial started, so nothing was overwritten. Run Time-skip again.');
  if (/too big/i.test(body)) return tr('This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
  if (/folder of your own/i.test(body)) return tr('Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
  if (/Load a model|model first/i.test(body)) return tr('Load a model first, then try Time-skip again.');
  if (/needs the Strata app|could not be reached/i.test(body)) return tr('The assistant could not be reached. Try again.');
  return body.length > 300 ? body.slice(0, 299) + '…' : body;
}

/** The host says a Time-skip run moved on (phase, and what it is doing now): the working view shows the newest words. */
function applyTimeSkipEvent(data: Record<string, unknown>) {
  const id = typeof data.id === 'string' ? data.id : '';
  if (!id) return;
  for (const session of state.sessions) {
    const run = session.timeSkips?.find(r => r.job?.id === id);
    if (!run || run.completedAt) continue;
    patchRun(session.id, run.id, r => ({ ...r, job: { ...r.job!, ...(typeof data.phase === 'string' ? { phase: data.phase as TimeSkipJob['phase'] } : {}), activity: data.activity as TimeSkipJob['activity'], ...forkFields(data) } }));
  }
}

function timeSkipEnding(job: TimeSkipJob, files: TimeSkipFile[]): string {
  if (job.phase === 'failed') return tr('Time-skip stopped. {0} Your files were not changed.', [plainTimeSkipError(job.error)]);
  if (job.phase === 'cancelled' || job.phase === 'interrupted') return tr('Time-skip was stopped before it finished. Your files were not changed.');
  if (!files.length) return tr('The assistant did not change anything, so there is nothing to compare. Your files were not changed.');
  return isForkJob(job) ? tr('Both versions are ready. Compare A and B, then keep one.') : TS_READY();
}

async function startTimeSkipReal(prompt: string, target = state.activeSession) {
  const sessionId = target ?? newSession().id;
  const owner = state.sessions.find(s => s.id === sessionId);
  // The chat may have been left while it was still loading: its own model and folder, and the reader stays where they went.
  const active = sessionId === state.activeSession;
  const remoteModel = active ? state.remoteModel : owner?.preferences?.remoteModel ?? null;
  const workspaceId = active ? state.activeWorkspace : workspaceIdForSession(state.workspaces, owner) ?? state.activeWorkspace;
  const run: TimeSkipRun = { id: uid('ts'), prompt, startedAt: Date.now(),
    job: { id: '', phase: 'queued', attempts: [], checkpoints: [], selectedCheckpoint: null, decision: null, needsUserReview: false, error: null } };
  const at = new Date().toISOString();
  patchSession(sessionId, s => ({ ...s,
    defaultTitle: false,
    title: s.messages.length ? s.title : shortTitle(prompt), updatedAt: at,
    // The comparison sidebar opens only when there is an update to compare (when the job ends with changed files), never while it works.
    timeSkips: [...(s.timeSkips ?? []), run],
    messages: [...s.messages,
      { id: uid('m'), role: 'user', at, content: '/time-skip ' + prompt, timeSkipId: run.id },
      { id: uid('m'), role: 'assistant', at, timeSkipId: run.id, content: TS_WORKING() },
    ],
  }));
  if (active) go('chat', sessionId);
  markTurn(sessionId, { abort: new AbortController(), agent: false });
  try {
    const started = await api.post<{ run: TimeSkipJob }>('/api/timeskip/start', { prompt, sessionId, workspaceId, attempts: 1, ...(remoteModel ? { remoteModel } : {}) });
    patchRun(sessionId, run.id, r => ({ ...r, job: started.run }));
    void followTimeSkip(sessionId, run.id);
  } catch (e) {
    const message = plainTimeSkipError(e instanceof Error ? e.message : String(e));
    patchRun(sessionId, run.id, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, phase: 'failed', error: message } }), tr('Time-skip could not start. {0}', [message]));
    markTurn(sessionId, null);
  }
}

const followingTimeSkips = new Set<string>();
/** Read the job's record until it ends. Safe to call again for a run already being followed. */
export async function followTimeSkip(sessionId: string, runId: string) {
  const key = sessionId + ':' + runId;
  if (followingTimeSkips.has(key)) return;
  followingTimeSkips.add(key);
  let misses = 0;
  try {
    for (;;) {
      const run = state.sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
      if (!run?.job?.id || run.completedAt) return;
      let job: TimeSkipJob | null = null;
      try { job = (await api.get<{ run: TimeSkipJob }>('/api/timeskip/status?id=' + encodeURIComponent(run.job.id))).run; misses = 0; }
      catch { misses += 1; }
      if (job && TS_TERMINAL.includes(job.phase)) {
        let files: TimeSkipFile[] = [], extra: Partial<TimeSkipJob> = {};
        // The changed files are what the person came for: ask again a few times before settling for "nothing to compare".
        for (let tryNo = 0; tryNo < 4; tryNo++) {
          try {
            const found = await api.get<{ files: TimeSkipFile[]; applyAttempt: number | null; more: number }>('/api/timeskip/files?id=' + encodeURIComponent(job.id));
            files = found.files; extra = { files: found.files, applyAttempt: found.applyAttempt, moreFiles: found.more };
            break;
          } catch { await new Promise(r => setTimeout(r, 700 * (tryNo + 1))); }
        }
        const finished = { ...job, ...forkFields(job as unknown as Record<string, unknown>) };
        patchRun(sessionId, runId, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, ...finished, ...extra } }), timeSkipEnding(finished, files));
        // A run that changed files opens the comparison; one that changed nothing, failed or was stopped has no sidebar tab.
        if (files.length > 0 && !['failed', 'cancelled', 'interrupted'].includes(finished.phase)) patchSession(sessionId, s => ({ ...s, previewOpen: timeSkipTabId(runId) }));
        markTurn(sessionId, null);
        return;
      }
      if (job) { const live = { ...job, ...forkFields(job as unknown as Record<string, unknown>) }; patchRun(sessionId, runId, r => ({ ...r, job: { ...r.job!, ...live } })); }
      if (misses >= 6) {
        patchRun(sessionId, runId, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, phase: 'interrupted' } }), tr('Time-skip lost contact with the app and stopped. Your files were not changed.'));
        markTurn(sessionId, null);
        return;
      }
      await new Promise(r => setTimeout(r, 2000));
    }
  } finally { followingTimeSkips.delete(key); }
}

/** Ask the host to stop a running trial. The saved version stays. */
export async function stopTimeSkip(sessionId: string, runId: string, expectedJob?: string) {
  const id = state.sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId)?.job?.id;
  if (id && (!expectedJob || expectedJob === id)) await api.post('/api/timeskip/stop', { id }).catch(() => pushToast('warn', 'Could not stop this job. Try again.'));
}

/** Put the update into the person's files, or put the original back. Both are checked and undoable. */
export async function keepTimeSkip(sessionId: string, runId: string, version: TimeSkipVersion) {
  const run = state.sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
  const job = run?.job;
  if (!run || !job?.id || !job.phase || !TS_TERMINAL.includes(job.phase)) return;
  if ((run.retainedVersion ?? 'original') === version && !(isForkJob(job) && run.retainedVersion === undefined)) { patchRun(sessionId, runId, r => ({ ...r, retainedVersion: version })); return; }
  try {
    if (isForkJob(job)) await api.post('/api/timeskip/apply', { id: job.id, which: version === 'original' ? 'a' : 'b' });
    else if (version === 'updated') await api.post('/api/timeskip/apply', { id: job.id, attempt: job.applyAttempt ?? null });
    else await api.post('/api/timeskip/apply', { id: job.id, restore: true });
    patchRun(sessionId, runId, r => ({ ...r, retainedVersion: version }));
    pushToast('success', version === 'updated' ? tr('The update is now in your files') : tr('Your original files are back'));
  } catch (e) {
    pushToast('error', tr('Your files were not changed'), plainTimeSkipError(e instanceof Error ? e.message : String(e)));
  }
}

function startTimeSkipDemo(prompt: string, target = state.activeSession) {
  if (!prompt) { pushToast('info', 'Add a prompt after /time-skip', 'For example: /time-skip Make a launch plan for my app'); return; }
  const active = target === state.activeSession;
  const sessionId = target ?? newSession().id;
  const run: TimeSkipRun = { id: uid('ts'), prompt, startedAt: Date.now() };
  const at = new Date().toISOString();
  patchSession(sessionId, s => ({ ...s,
    defaultTitle: false,
    title: s.messages.length ? s.title : shortTitle(prompt), updatedAt: at,
    timeSkips: [...(s.timeSkips ?? []), run], previewOpen: timeSkipTabId(run.id),
    messages: [...s.messages,
      { id: uid('m'), role: 'user', at, content: `/time-skip ${prompt}`, timeSkipId: run.id },
      { id: uid('m'), role: 'assistant', at, example: true, timeSkipId: run.id, content: 'Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks; it doesn’t run your model.' },
    ],
  }));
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
  set({ streaming: !!state.activeSession && liveTurns.has(state.activeSession), liveChats: liveTurns.size });
  document.documentElement.dataset.streaming = liveTurns.size ? 'true' : 'false';
}

/** Stop a specific chat's turn (used by QuestionCard's Stop button and stopStreaming). */
export function stopSession(sessionId: string) {
  const turn = liveTurns.get(sessionId);
  if (!sessionId || !turn) {
    removeAgentAsk(sessionId);
    return;
  }
  turn.stopping = true;
  pauseWaiting(sessionId);
  const abort = () => {
    if (liveTurns.get(sessionId) !== turn) return;
    turn.abort.abort();
    removeAgentAsk(sessionId);
  };
  void api.post<{ stopped: boolean; ended?: string }>('/api/chat/stop', { sessionId, requestId: turn.requestId }).then(
    result => {
      if (!result.stopped && result.ended !== 'unconfirmed') abort();
      // An agent turn that was told to stop but is slow to end must not leave the chat stuck.
      else setTimeout(() => { if (liveTurns.get(sessionId) === turn) abort(); }, 30000);
    },
    abort,
  );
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
  const source = state.sessions.find(s => s.id === state.activeSession);
  if (!source || state.streaming) return;
  const end = messageId ? source.messages.findIndex(m => m.id === messageId) : source.messages.length - 1;
  let index = end;
  while (index >= 0 && source.messages[index].role !== 'user') index--;
  const user = source.messages[index];
  if (!user) return;
  // Compaction runs on the current Harness session. A branch has no such session yet.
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
    // A branch for retry must not start with the question in its draft as well.
    const branchId = state.activeSession!;
    const branch = state.sessions.find(s => s.id === branchId);
    if (!await folderCopied(branchId)) {
      pushToast('error', 'Retry paused', 'The original folder could not be opened. Check the folder in the new chat before sending.');
      return;
    }
    const current = state.sessions.find(s => s.id === branchId);
    if (!current || current.messages !== branch?.messages || current.preferences !== branch.preferences || liveTurns.has(branchId)) return;
    await sendMessage(prompt, { target: branchId, retryQuestion: true, attachments: user.attachments, promptOffset: user.promptOffset, photos: user.photos,
      onRetrySaved: () => {
        if (!answer?.failedRemote || !state.sessions.some(s => s.id === source.id)) return;
        patchSession(source.id, s => ({ ...s, messages: s.messages.map(m => m.id === answer.id && m.requestId === answer.requestId
          ? { ...m, retriedIn: branchId } : m) }));
      } });
  }
}

/** The open chat's last question and the answer that failed under it (null when the chat does not end that way). */
function failedExchange(): { prompt: string; sessionId: string } | null {
  const sessionId = state.activeSession;
  const chat = state.sessions.find(s => s.id === sessionId);
  if (!sessionId || !chat || state.streaming) return null;
  const reply = chat.messages[chat.messages.length - 1], ask = chat.messages[chat.messages.length - 2];
  return reply?.role === 'assistant' && reply.error && ask?.role === 'user' ? { prompt: ask.content, sessionId } : null;
}
/** Takes the failed question and its error out of the transcript, so asking again does not show the question twice. */
function dropFailedExchange(sessionId: string) {
  patchSession(sessionId, s => ({ ...s, messages: s.messages.slice(0, -2) }));
}

/**
 * The error card of a conversation that no longer fits the model's window: summarise the older messages (the same as typing /compact), then
 * ask the assistant to answer. The refused question is already in the assistant's conversation (it is the newest message, and a summary keeps
 * the newest message as it is), so it is not sent a second time: a large one twice would not fit either.
 */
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

/**
 * The error card of a message that is too large to send: the host makes it small enough (its text as a file in the chat's folder that the
 * assistant reads in parts, or a shortened preview), and that is sent in its place.
 */
export async function sendOversized(mode: 'file' | 'preview') {
  const failed = failedExchange();
  if (!failed) return;
  const original = lastAnswer(failed.sessionId);
  let reply: { message?: string };
  try {
    reply = await api.post<{ message?: string }>('/api/chat/oversize', { sessionId: failed.sessionId, mode, text: failed.prompt, nativeModelId: nativeState()?.instances.length ? nativeState()?.defaultId : undefined });
  } catch {
    pushToast('error', 'The message could not be prepared. Try a shorter message.');
    return;
  }
  if (!reply.message || !original || lastAnswer(failed.sessionId) !== original || liveTurns.has(failed.sessionId)) return;
  await sendMessage(reply.message, { target: failed.sessionId, onAccepted: () => dropFailedExchange(failed.sessionId) });
}

/** A new, empty chat, opened. */
export function startNewChat() {
  const session = newSession();
  go('chat', session.id);
}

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
  const sessionId = state.activeSession;
  if (!sessionId) return null;
  const source = state.sessions.find((s) => s.id === sessionId);
  if (!source) return null;
  const at = source.messages.findIndex((m) => m.id === messageId);
  if (at < 0 || at >= branchLimit(sessionId)) return null;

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
  for (const run of branch.timeSkips ?? []) scheduleTimeSkip(branch.id, run);
  // The URL wins over `activeSession` when it names a session, so a programmatic
  // switch has to move the route too — otherwise the sidebar shows the branch
  // while the transcript still shows the original, which reads as a broken
  // button rather than a created branch.
  navigate('chat', branch.id);
  void copyChatFolder(source.id, branch.id);
  return branch.id;
}

/**
 * Asks the model to keep going from where it stopped.
 *
 * Sent as an ordinary user turn rather than a special mode, because that is
 * what it is: a continuation is a request, and the transcript should show it.
 */
export async function continueLast() {
  const sessionId = state.activeSession;
  if (!sessionId || state.streaming) return;
  const session = state.sessions.find((s) => s.id === sessionId);
  const last = session?.messages[session.messages.length - 1];
  if (!last || last.role !== 'assistant' || !last.content.trim()) return;
  await sendMessage('Continue from where you left off. Do not repeat what you have already written.');
}

/**
 * Rewinds the transcript to just before a turn so it can be re-asked with a
 * different prompt. Returns the text so the composer can be filled with it.
 */
export function rewindTo(messageId: string, edit = true): string | null {
  if (state.streaming) return null;
  const source = state.sessions.find(s => s.id === state.activeSession);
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
  const session = state.sessions.find(s => s.id === state.activeSession);
  if (!session) return;
  const text = '# ' + session.title + '\n\n' + session.messages.map(m => '## ' + m.role + '\n\n' + (m.role === 'assistant' ? tidyAnswer(m.content) : m.content)).join('\n\n');
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
  const a = document.createElement('a'); a.href = url; a.download = session.title.replace(/[^a-z0-9 -]/gi, '').slice(0, 60) + '.md';
  document.body.append(a); a.click(); a.remove();
  // Keep the Blob alive until browsers have started consuming the download.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------------------------------------------------------------- /loop
   The same message, again and again, while the chat is open. The scheduler (count, time, "the answer says it is done") is
   lib/loop-runner.ts; this is the part that talks to the chat. See lib/loop.ts. */

/** A line from the app itself (not the model) in the transcript. It is never sent to the model. */
function addNote(sessionId: string, content: string) {
  const at = new Date().toISOString();
  patchSession(sessionId, s => ({ ...s, updatedAt: at, messages: [...s.messages, { id: uid('m'), role: 'assistant', at, content, local: true }] }));
}

const lastAnswer = (sessionId: string) => [...(state.sessions.find(s => s.id === sessionId)?.messages ?? [])].reverse().find(m => m.role === 'assistant' && !m.local);

const loopScheduler = new LoopScheduler({
  async send(sessionId, { text, shown }) {
    const before = lastAnswer(sessionId)?.id;
    await sendMessage(text, { target: sessionId, fromLoop: true, shown, title: shortTitle(shown) });
    const answer = lastAnswer(sessionId);
    if (!answer || answer.id === before || answer.streaming) return { answered: false, text: '', failed: false };
    return { answered: true, text: answer.content ?? '', failed: answer.completedAt == null || !!answer.error || !!answer.stopped || !!answer.interrupted };
  },
  note: addNote,
  exists: sessionId => state.sessions.some(s => s.id === sessionId),
  ready: sessionId => state.activeSession === sessionId && !state.streaming,
  now: () => Date.now(),
  setTimer: (fn, ms) => setTimeout(fn, ms),
  clearTimer: handle => clearTimeout(handle as ReturnType<typeof setTimeout>),
  track: (sessionId, loop) => patchSession(sessionId, s => ({ ...s, loop })),
});

export function loopIsRunning(sessionId: string | null): boolean { return loopScheduler.isRunning(sessionId); }

/* ------------------------------------------------------------- task board */

/** The chats with a turn going, and the chats with a loop going: what the board needs besides the sessions themselves. */
export function liveChatIds(): string[] { return [...liveTurns.keys()]; }
export function loopChatIds(): string[] { return loopScheduler.ids(); }

/** Stop any chat's turn, not only the open one (the board's Stop). Same two-step as stopStreaming. */
export function stopChat(id: string) { stopSession(id); }

/** Stop a chat's loop from the board. The chat gets the same line /loop stop writes. */
export function stopLoop(id: string) {
  if (loopScheduler.stop(id)) addNote(id, tr('The loop is stopped.'));
}

/** Dismiss a chat's (or its loop's) card: it leaves the board until something newer goes wrong. The chat itself is untouched. */
export function dismissChat(id: string) {
  const sessions = state.sessions.map(s => (s.id === id ? { ...s, ackedAt: new Date().toISOString() } : s));
  persistSessions(sessions);
  set({ sessions });
}

/** Answer a waiting tool card in any chat (the board's Approve and Deny). Only a live card has an approval behind it. */
export async function answerChatTool(sessionId: string, messageId: string, toolId: string, approved: boolean, requestedAt?: number): Promise<boolean> {
  const tool = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === messageId)?.tools?.find(t => t.id === toolId);
  if (!tool?.live || tool.state !== 'proposed') return false;
  return answerAgentTool(sessionId, messageId, tool, approved, true, requestedAt);
}

/** "Continue in a new chat" on a chat or a loop that went wrong: a new chat that starts from what happened (src/lib/task-handover.ts). */
export function continueChatInNewChat(sessionId: string, preview?: string) {
  const old = state.sessions.find(s => s.id === sessionId);
  if (!old) return;
  const session = newSession();
  go('chat', session.id);
  void sendMessage(preview ?? chatHandoverMessage(old), { title: chatHandoverTitle(old), markdown: true });
}

async function runLoopCommand(command: LoopCommand) {
  const sessionId = state.activeSession ?? newSession().id;
  const say = (content: string) => { addNote(sessionId, content); go('chat', sessionId); };
  if (command.kind === 'help') { say(tr(command.problem) + '\n\n' + tr(LOOP_USAGE)); return; }
  if (command.kind === 'status') { say(loopScheduler.describe(sessionId) ?? tr('No loop is running in this chat.') + '\n\n' + tr(LOOP_USAGE)); return; }
  if (command.kind === 'stop') { say(loopScheduler.stop(sessionId) ? tr('The loop is stopped.') : tr('No loop is running in this chat.')); return; }
  go('chat', sessionId);
  await loopScheduler.start(sessionId, command);
}

/** Carry on a paused goal: the host runs its rounds again. No message is sent and no bubble is added. */
export async function resumeGoal() { await sendMessage('', { goalAction: 'resume' }); }

/** Approve a proposed plan and carry it out: the host answers with the message that does the work, which goes out as an ordinary turn. */
const pendingApprovals = new Set<string>();
export async function approvePlan(sessionId: string, planId: string) {
  const owner = state.sessions.find(s => s.id === sessionId);
  if (!owner || pendingApprovals.has(sessionId) || liveTurns.has(sessionId)) return;
  const unavailable = state.connection === 'live' && noModelNotice(nativeState(), {
    remote: remoteReadiness(state.providers, sessionId === state.activeSession ? state.remoteModel : owner.preferences?.remoteModel, state.providersLoading),
    libraryLoaded: !!state.library?.loaded,
  });
  if (unavailable) { pushToast('info', unavailable.title, unavailable.message); return; }
  pendingApprovals.add(sessionId);
  try {
    const { prompt } = await planApprove(sessionId, planId);
    const current = state.sessions.find(s => s.id === sessionId);
    if (!current) return;
    if (!prompt || current.preferences !== owner.preferences || current.messages !== owner.messages || liveTurns.has(sessionId)) {
      planNotStarted(sessionId, planId);
      pushToast('warn', 'The chat changed during approval', 'Review the approved plan before starting it.');
      return;
    }
    let accepted = false;
    await sendMessage(prompt, { target: sessionId, approvedPlan: planId, shown: tr('Approved the plan.'), onAccepted: () => {
      accepted = true;
      if (current.preferences?.mode === 'plan') setChatPreferences(sessionId, { mode: 'manual' });
    } });
    if (!accepted) planNotStarted(sessionId, planId);
  } finally { pendingApprovals.delete(sessionId); }
}

/** "Start as goal" (and Resume on a paused plan): the host streams the run like any chat turn. */
export async function startPlanGoal(planId: string, target?: string) {
  const sessionId = target ?? state.activeSession;
  const plan = planOf(sessionId);
  if (!sessionId || !plan || plan.id !== planId || pendingApprovals.has(sessionId) || liveTurns.has(sessionId)) return;
  const preferences = state.sessions.find(s => s.id === sessionId)?.preferences;
  if (preferences?.mode === 'chat' || preferences?.agent === false) {
    pushToast('info', 'This chat runs without an agent', 'A continuous goal needs the agent. Check this chat’s mode first.');
    return;
  }
  await sendMessage('', { planId, planRevision: plan.updatedAt, target: sessionId, onAccepted: () => {
    if (preferences?.mode === 'plan') setChatPreferences(sessionId, { mode: 'manual' });
  } });
}

export async function sendMessage(text: string, options: {
  /** A delayed handoff must never follow the selected conversation or consume its pending input. */
  target?: string;
  /** The person's own message for this chat, whichever chat is open by the time it is ready to go: its messages are loaded first. */
  sessionId?: string; composer?: boolean; retryQuestion?: boolean; onRetrySaved?: () => void; onUnsent?: (sessionId: string) => void; waitingId?: string; onAccepted?: () => void;
  attachments?: ChatMessage['attachments']; promptOffset?: number; photos?: ChatMessage['photos'];
  approvedPlan?: string; planRevision?: string; liveRequest?: boolean; follower?: boolean; fromLoop?: boolean; goalAction?: 'resume'; planId?: string; shown?: string; title?: string; markdown?: boolean; reattach?: string; requestId?: string; wake?: boolean } = {}) {
  // `reattach`: a turn the host is still running for this chat (or finished while the page was away) is taken over again after a reload, not started.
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
  if (target && liveTurns.has(target) && !reattach) {
    // Typed while the assistant works: behind a running goal it waits in the queue; otherwise there is nothing to do but wait.
    const waiting = target, line = text.trim();
    if (waiting && line && !options.planId && !options.goalAction) {
      try { if (!(await queueMessage(waiting, line, liveTurns.get(waiting)?.requestId))) pushToast('info', 'The assistant is still answering', 'Send your message when it has finished.'); }
      catch (e) { pushToast('error', 'The message was not queued', plainFailureText(e instanceof Error ? e.message : String(e)).message); }
    }
    return;
  }
  const resume = options.goalAction === 'resume';
  const planStart = options.planId;
  const loopCommand = target !== state.activeSession || options.fromLoop || resume || planStart || reattach ? null : parseLoop(text.trim());
  if (loopCommand) { options.onAccepted?.(); await runLoopCommand(loopCommand); return; }
  const demoPrompt = (target !== state.activeSession && !options.sessionId) || resume || planStart || reattach ? null : timeSkipPrompt(text.trim());
  const remote = remoteReadiness(state.providers, remoteModel, state.providersLoading);
  const why = noModelNotice(engine, { remote, libraryLoaded: demoPrompt === null && !!state.library?.loaded });
  if (why && remoteModel && !reattach) { pushToast('info', why.title, why.message); return; }
  if (demoPrompt !== null) {
    if (demoPrompt && !why) { options.onAccepted?.(); void startTimeSkipReal(demoPrompt, target); } else if (state.connection === 'live' && demoPrompt && why) pushToast('info', why.title, why.message);
    else if (state.connection === 'connecting' && demoPrompt) pushToast('info', 'Still starting up', 'Time-skip needs the app to finish starting. Try again in a moment.');
    else { options.onAccepted?.(); startTimeSkipDemo(demoPrompt, target); }
    return;
  }
  // Whatever sent this (the box, a loop, a plan): with no model to answer, say so in plain words and start nothing.
  if (state.connection === 'live' && !reattach) {
    // The first read of the engine's state has not come back yet: do not say "no model" about something not known yet, and do not send.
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

  // Leave the composer draft recoverable until the host confirms its question.
  if (!fromComposer) options.onAccepted?.();
  let sessionId = target;
  if (!sessionId) sessionId = newSession().id;

  // Read all turn settings together, before loading history pictures or uploading any new ones.
  const source = state.sessions.find(s => s.id === sessionId);
  const prefs = source?.preferences;
  const workspaceId = workspaceIdForSession(state.workspaces, source) ?? (sessionId === state.activeSession ? state.activeWorkspace : undefined);
  const quoteSources = takeQuoteSources(body);   // #5993: the numbers of a numbered quote and the messages they came from
  const userMsg: ChatMessage = {
    ...(options.attachments?.length ? { attachments: options.attachments, promptOffset: options.promptOffset } : {}),
    id: uid('m'), role: 'user', content: options.shown ?? body, at: new Date().toISOString(),...(pictures.length?{photos:pictures}:{}),...(options.markdown?{markdown:true}:{}),...(quoteSources?{quotes:quoteSources}:{}) };
  // A reply belongs to a request, never just the last row in a chat. A wake is a
  // separate, host-initiated reply and may already have been delivered via SSE.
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
    at: new Date().toISOString(),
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
  const sent = reattach ? [] : previous.filter((m, i) =>
    !m.unsent && !previous[i + 1]?.unsent && !m.timeSkipId && !m.local &&
    (m.role === 'user' || m.role === 'assistant') && (/\S/.test(m.content) || m.photos?.length));
  const prior = sent.slice(-40);
  const omitted = sent.length - prior.length;
  let interlude = sent.length;
  while (interlude && !sent[interlude - 1].agentTurn) interlude--;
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
  const provisionalTitle = shortTitle(body);
  const shouldAutoTitle = !reattach && !resume && !planStart && !options.title && prior.length === 0 && (state.sessions.find((s) => s.id === sessionId)?.messages.length ?? 0) === 0;
  let turnFinished = false;
  let terminal = false;
  let checkpoint: 'matched' | 'conflict' | undefined;
  let requested = false;
  const turnAbort = new AbortController();
  const turn: LiveTurn = { abort: turnAbort, agent: false, requestId, follower: !!options.follower,
    pendingQuestionAt: reattach || resume || planStart ? undefined : previous.length - (replaceUnsent ? 2 : 0),
    context: deliveryContext(source), suspended: !!reattach };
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
    title: s.messages.length === 0 && !resume && !planStart ? (options.title ?? (shortTitle(body))) : s.title,
    updatedAt: new Date().toISOString(),
    messages: [...(replaceUnsent ? s.messages.slice(0, -2) : s.messages), ...(resume || planStart ? [] : [userMsg]), assistantMsg],
  }));

  const patchAssistant = (fn: (m: ChatMessage) => ChatMessage) =>
    patchSession(sessionId, s => {
      const i = s.messages.at(-1)?.id === assistantId ? s.messages.length - 1 : s.messages.findIndex(m => m.id === assistantId);
      if (i < 0) return s;
      const reply = fn(s.messages[i]);
      if (reply === s.messages[i]) return s;
      const messages = s.messages.slice();
      messages[i] = reply;
      return { ...s, updatedAt: new Date().toISOString(), messages };
    });

  const started = performance.now();

  const stagedPdfs = options.attachments?.filter(f => f.kind === 'pdf').map(f => f.name);
  const imageSlots=photoHistorySlots(prior,pictures.length);
  // Bound rendering work as the answer grows. Keep the first visible text immediate
  // and drain every pending piece in order before applying a non-text frame.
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
    const content = tidyAnswer(m.content+text);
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
    // Surface the first visible text without waiting a batch interval. Keep reasoning in order.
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
    // Count the time since rendering, including the wait for the next incoming token.
    waitingTimer ??= setTimeout(flushWaiting, Math.max(0, interval - (performance.now() - lastPaint)));
  };
  try {
    if (!reattach) {
      // Persist the question and its reply placeholder before advertising an
      // attachable turn. A stale writer must not start work against old history.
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
        history:await (async()=>{
          /* A picture the browser no longer has (storage cleared, another browser) is left out and named; it used to stop every later message of the chat (GUI-TUI 0.2.17). */
          let missing=false;
          const built=await Promise.all(prior.map(async(m,index)=>{const included=pictureCheck.ok?(m.photos??[]).filter((_,p)=>imageSlots.has(`${index}:${p}`)):[];const omitted=(m.photos??[]).filter(p=>!included.includes(p));const {found,lost}=await readHistoryPictures(included,photoData);if(lost.length)missing=true;const text=m.content+(omitted.length?`\n[Earlier pictures: ${omitted.map(p=>p.name).join(', ')}. Their pixels are outside this model's image context; ask to reattach them if needed.]`:'')+lostPicturesNote(lost);return {role:m.role,content:found.length?[{type:'text',text},...found.map(f=>({type:'image_url',image_url:{url:f.url}}))]:text};}));
          if(missing)pushToast('warn','Some earlier pictures are missing','Pictures from earlier messages are no longer stored in this browser, so the model does not see them in this answer. Attach them again if they matter.');
          return built;
        })(),
        model, remoteModel, nativeModelId,
        ...(pictures.length ? { imageIds: await uploadChatPhotos(pictures, sessionId) } : {}),
        useTools:prefs?.useTools===true,
        // A chat set to plain talk (preferences.agent === false) never runs a tool: the host answers it directly.
        ...(prefs?.agent===false?{agent:false}:{}),
        thinking:prefs?.thinking??((()=>{/* Inkling-2-Mini's default level is Low (0.2.21), Ling-3.2-Air's is Off (it thinks only when asked), the menu shows the same */const n=engine;const i:any=n?.instances.find((x:any)=>x.id===n.defaultId)??n?.instances[0];const is=(arch:string|string[],name:RegExp)=>!remoteModel&&!!i&&((Array.isArray(arch)?arch.includes(i.arch):i.arch===arch)||name.test(String(i.model??i.apiModelId??'')));return is('muse-glimmer',/^(?:muse-glimmer|glimmer-)/i)?'X-High':is('deepseek41',/^deepseek(?:-v4\.1-flash|41)/i)?'High':is('nemochonk',/^nemochonk/i)?'High':is(['hy4flash','hy4-flash'],/^hy4(?:\.1)?-flash/i)?'High':is('qwen4exp_q4_lite',/^qwen4-35b-a3b/i)?'High':is('inkling2_loop',/^inkling-2-mini/i)?'Low':is('ling32',/^ling-3\.2-air/i)?'Off':'Medium';})()),
        thinkingBudget:prefs?.thinkingBudget??0,
        // The Mode menu's choice for this chat, read when the turn starts; the host applies it to the agent.
        mode:prefs?.mode??'manual',
        // So a skill narrowed to another workspace does not fire here.
        workspaceId,
      },
      (frame) => {
        // A line from the app itself carries `key` (the English sentence): shown in the person's language.
        if (frame.type === 'delta' && typeof frame.key === 'string') frame = { ...frame, text: tr(frame.key, Array.isArray(frame.values) ? frame.values : undefined) };
        const type = frame.type as string;
        if (terminal || liveTurns.get(sessionId) !== turn || turnAbort.signal.aborted) return;
        // Some frames identify the chat even when they omit the request id.
        // Check before binding the handshake or applying status, text or tools.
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
        if (reattach && (type === 'start' || type === 'turn-owner')) {
          turn.follower = type === 'start' && frame.follower === true;
          sessionWriter.suspend(sessionId, turn.follower);
          if (type === 'turn-owner') {
            sessionWriter.schedule(state.sessions);
            void flushSessions();
            return;
          }
        }
        // The dock already lists completed steps. Keep the text fallback for clients without this plan.
        if (type === 'delta' && frame.completedStepFor && planOf(sessionId)?.id === frame.completedStepFor)
          frame = { ...frame, text: '\n\n' };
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
        if (type === 'start' && frame.agent === true) { const turn = liveTurns.get(sessionId); if (turn) turn.agent = true; }
        if (type === 'agent-mode' || (type === 'start' && frame.agent === true && frame.resumed === true && typeof frame.follower === 'boolean' && !frame.planning)) {
          const mode = frame.mode;
          if (mode === 'manual' || mode === 'bypass' || mode === 'plan') {
            patchSession(sessionId, s => s.preferences?.mode === mode ? s : ({ ...s, preferences: { ...s.preferences, mode } }), false);
          }
        }
        // The host has a turn to take over: the failure the page wrote when it lost the stream no longer applies.
        if (type === 'start' && frame.resumed === true) patchAssistant(m => ({ ...m, streaming: true, error: undefined, interrupted: undefined, errorCode: undefined, stopped: undefined }));
        if (type === 'queued') {
          if (requestId) patchAssistant(m => ({ ...m, requestId }));
        } else if (type === 'start') {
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
          patchSession(sessionId, session => {
            const messages = catchUpTurn(session.messages, assistantId, requestId, frame, replayedFollowUps ??= new Set());
            if (frame.checkpoint === true)
              checkpoint = messages !== session.messages ? 'matched' : 'conflict';
            if (messages === session.messages) return session;
            // Each confirmed file appears once in a reconnect snapshot. Replace
            // the prior totals instead of counting the same edit a second time.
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
            return { ...session, waitingInputs: waitingInputs?.length ? waitingInputs : undefined, messages, updatedAt: new Date().toISOString() };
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
            if (!prev) {
              activity.push({ text, at: now });
            } else if (prev.text !== text) {
              const prev2 = activity.at(-2);
              if (prev2 && isProgressiveActivityUpdate(prev2.text, text) && isProgressiveActivityUpdate(prev.text, text)) {
                activity[activity.length - 1] = { text, at: now };
              } else {
                activity.push({ text, at: now });
              }
            }
            const finalTextAt = frame.phase === 'answering' && m.tools?.length && m.content.endsWith('\n\n')
              ? m.content.length : m.finalTextAt;
            return { ...m, finalTextAt, activity: activity.slice(-80) };
          });
          // Manual mode waits for the person: a notification when they have opted in and Strata is in the background (#3477), once per question.
          if (frame.code === 'waiting-approval' && lastApprovalNotice !== `${sessionId}:${String(frame.seq)}`) {
            lastApprovalNotice = `${sessionId}:${String(frame.seq)}`;
            const tool = (frame.args as { tool?: unknown } | undefined)?.tool;
            void approvalNeeded(state.approvalNotify, typeof tool === 'string' ? tool : '');
          }
        } else if (type === 'goal') {
          applyGoalFrame(sessionId, frame.goal);
        } else if (type === 'plan') {
          applyPlanFrame(sessionId, frame.plan);
          // A proposed plan is shown as the plan card in place of this turn's closing text (that text is the plan in prose).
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
          if (frame.state === 'queued' && id && !state.sessions.find(s => s.id === sessionId)?.messages.some(m => m.id === id))
            rememberWaitingInput(sessionId, { id, text });
          if (frame.state === 'delivered') {
            if (id && (replayedFollowUps?.has(id) || state.sessions.find(s => s.id === sessionId)?.messages.some(m => m.id === id))) return;
            // Retire the backup in the very same write that adds the delivered message.
            const before = assistantId; assistantId = uid('m');
            const previousReply = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === before);
            const at = new Date().toISOString(), next = continuedReply(previousReply, assistantId, at);
            const quotes = takeQuoteSources(text);
            patchSession(sessionId, sess => ({ ...withoutWaitingInput(sess, id), messages: [
              ...sess.messages.map(m => m.id === before ? { ...m, streaming: false } : m),
              { id: id ?? uid('m'), role: 'user', content: text, at, ...(quotes ? { quotes } : {}) }, next,
            ] }), false);
          }
        } else if (type === 'queued-release') {
          // A lost RPC acknowledgement is not proof of failure. Retain the text for
          // review, never issue the same instruction a second time.
          if (frame.uncertain === true) turn.uncertain = true;
          if (!turn.follower && Array.isArray(frame.messages)) for (const q of frame.messages) {
            if (!q || typeof q.text !== 'string' || typeof q.id !== 'string' || !q.id) continue;
            const input = { id: q.id, text: q.text };
            if (state.sessions.find(s => s.id === sessionId)?.messages.some(m => m.id === q.id)) continue;
            rememberWaitingInput(sessionId, input);
            if (frame.uncertain === true) {
              patchSession(sessionId, s => ({ ...s, waitingInputs: s.waitingInputs?.map(m => m.id === q.id ? { ...m, uncertain: true } : m) }), false);
            } else if (!turn.stopping && !turn.suspended) enqueueWaiting(sessionId, input);
          }
          applyQueueFrame(sessionId, []);
        } else if (type === 'plan-step') {
          /* the whole plan follows in a plan frame; the live status already says which step is running */
        } else if (type === 'reasoning') {
          /* applied through queueText above */
        } else if (type === 'notice') {
          // The host says why this chat is not using the agent. One toast per reason per page load.
          const code = String(frame.code ?? 'notice');
          if (code === 'chat-checkpoint') {
            void flushSessions();
            pushToast('warn', tr('Could not save reply progress'), tr('Keep this window open until the reply is saved.'));
          } else if (!noticed.has(code)) { noticed.add(code); pushToast('info', 'Agent', plainFailureText(String(frame.message ?? '')).message); }
        } else if (type === 'agent-question') {
          addAgentAsk(sessionId, frame);
        } else if (type === 'agent-question-end') {
          removeAgentAsk(sessionId, String(frame.callId ?? ''));
        } else if (type === 'agent-tool-draft') {
          // A tool call (a whole file, say) is being written: keep its name, size and the tail of its text on the reply until the call is whole or lost.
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
          patchAssistant(m => {
            const existing = m.tools?.find(t => t.id === tool.id);
            const next: ToolCall = { ...existing, ...tool, live: true };
            return { ...m, tools: existing ? m.tools!.map(t => t.id === tool.id ? next : t) : [...(m.tools ?? []), next] };
          });
        } else if (type === 'agent') {
          const id = typeof (frame.agent as { id?: unknown } | undefined)?.id === 'string' ? (frame.agent as { id: string }).id : '';
          patchSession(sessionId, s => id && s.dismissedAgentIds?.includes(id) ? s : ({ ...s, agents: updateAgent(s.agents ?? [], frame.agent) }));
        } else if (type === 'delta') {
          /* applied through queueText above */
        } else if (type === 'deliverable-removed' && typeof frame.abs === 'string') {
          // Follow-ups can split one turn across several assistant messages.
          patchSession(sessionId, s => ({ ...s, messages: s.messages.map(m => {
            if (m.role !== 'assistant' || m.requestId !== requestId || !m.deliverables?.some(f => f.abs === frame.abs)) return m;
            return { ...m, deliverables: m.deliverables.filter(f => f.abs !== frame.abs) };
          }) }));
        } else if (type === 'deliverable') {
          const file = readDeliverable(frame);
          if (file) patchAssistant(m => ({ ...m, deliverables: mergeDeliverable(m.deliverables, file) }));
        } else if (type === 'skills-used') {
          const skills = readSkills(frame);
          if (skills.length) patchAssistant(m => ({ ...m, skills }));
        } else if (type === 'activity-group') {
          const group = readGroup(frame);
          if (group) patchAssistant(m => ({ ...m, blocks: upsertGroup(m.blocks ?? (m.content ? appendText(undefined, m.content) : undefined), group) }));
        } else if (type === 'artifacts' && Array.isArray(frame.artifacts)) {
          patchAssistant(m => ({ ...m, artifacts: frame.artifacts as PreviewArtifact[] }));
        } else if(type==='native-tool'){
          const event=frame.event as {event:string;id:string;name?:string;arguments?:Record<string,unknown>;text?:string;ok?:boolean;ms?:number};
          if (event.event === 'call') phase('tool', 'tool', { tool: event.name });
          else phase('waiting', 'model-working');
          if(event.id)patchAssistant(m=>{const existing=m.tools?.find(t=>t.id===event.id);const tool={id:event.id,name:event.name??existing?.name??'Connected tool',args:event.arguments??existing?.args??{},preview:'Authorized connected tool',effect:'Access configured in the MCP server',scope:'connected' as const,state:event.event==='result'?event.ok?'done' as const:'error' as const:'running' as const,result:event.text,durationMs:event.ms};return {...m,tools:[...(m.tools??[]).filter(t=>t.id!==tool.id),{...existing,...tool}]};});
        } else if (type === 'tool') {
          const tool = frame.tool as ChatMessage['tools'] extends (infer T)[] | undefined ? T : never;
          patchAssistant((m) => ({ ...m, tools: [...(m.tools ?? []), { ...tool, state: 'proposed' }] }));
        } else if (type === 'stats') {
          patchAssistant(m => {
            const next = withReplyStats(m, frame);
            if (next !== m && typeof frame.tokensOut === 'number' && frame.tokensOut > 0) sampledTokens = true;
            return next;
          });
        } else if (type === 'context') {
          // What the context holds after each model request of an agent turn: the meter follows the turn instead of waiting for its end.
          const used = Number(frame.contextTokens), max = Number(frame.contextMax);
          if (Number.isFinite(used) && used > 0) patchAssistant((m) => ({ ...m, contextUsed: used, ...(Number.isFinite(max) && max > 0 ? { contextMax: max } : {}) }));
        } else if (type === 'error') {
          terminal = true;
          clearStatus(sessionId, requestId);
          if (turn.stopping || frame.cancelled === true || frame.message === 'Request cancelled. Partial output is preserved.') {
            patchAssistant(m => ({ ...withReplyStats(m, frame), completedAt: null, drafts: undefined, streaming: false, stopped: true, durationMs: performance.now() - started }));
            return 'terminal';
          }
          // A sentence the host wrote for the person (it carries its catalog key) is shown in their language as it is; anything else is made plain here.
          // An engine's own line (or a stop it restarts from) becomes a plain sentence; the line itself is kept for Details (chatFailure, 11-16 review).
          const failure = typeof frame.key === 'string' ? null : chatFailure(String(frame.message ?? 'Engine error'));
          const said = typeof frame.key === 'string' ? tr(frame.key, Array.isArray(frame.values) ? frame.values : undefined) : failure!.message;
          const detail = typeof frame.details === 'string' && frame.details ? frame.details : failure && failure.kind !== 'plain' && failure.detail && failure.detail !== said ? failure.detail : undefined;
          const failedRemote = remoteModel && frame.code === 'remote-unavailable' ? remoteModel : undefined;
          if (failedRemote) observeRemote(failedRemote, 'unavailable');
          patchAssistant((m) => ({ ...withReplyStats(m, frame), drafts: undefined, failedRemote,
            planRun: m.planRun?.state === 'pending' && !m.content && !m.tools?.length ? { ...m.planRun, state: 'rejected' } : m.planRun,
            error: said, streaming: false, completedAt: null, interrupted: frame.interrupted === true, ...(typeof frame.code === 'string' ? { errorCode: frame.code } : {}), ...(detail ? { errorDetail: detail } : {}) }));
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
          if (complete && !turn.follower) workFinished(state.doneSound, Number(frame.durationMs ?? performance.now() - started));
          patchSession(sessionId, (sess) => ({
            ...sess,
            tokensIn: sess.tokensIn + Number(frame.tokensIn ?? 0),
            tokensOut: sess.tokensOut + (reportedOutput ?? 0),
            statsAvailable: typeof frame.tokensIn === 'number' && reportedOutput !== undefined && sess.messages.filter(m=>m.role==='assistant'&&!m.streaming).every(m=>typeof m.inputTokens==='number'),
          }));
          patchAssistant((m) => ({
            ...withReplyStats(m, frame),
            streaming: false,
            // A plain finishReason "stop" is a normal end-of-sequence token.
            stopped: stopped || undefined,
            completedAt: complete ? Date.now() : null,
            ...(complete && frame.compacted === true ? { compacted: true } : {}),
            interrupted: outcome === 'interrupted' || undefined,
            error: outcome !== 'interrupted' ? undefined : frame.finishReason === 'length'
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
      else if (resumedReply.streaming) {
        // A refresh after the host went away can bring in a raw streaming
        // checkpoint. As on cold boot, settle it locally without a new revision.
        const current = state.sessions.find(s => s.id === sessionId);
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
        error: err instanceof Error ? err.message : 'Engine error',
      }));
      if (state.activeSession !== sessionId) pushToast('error', 'Generation failed', err instanceof Error ? plainFailureText(err.message).message : undefined);
    } else {
      if (!turnFinished) patchAssistant(m => ({ ...m, drafts: undefined, streaming: false, stopped: true, durationMs: performance.now() - started }));
    }
  } finally {
    flushWaiting();
    reasoningPhase(false);
    // A dropped stream must not leave a permission button that can act on a later turn.
    // On reconnect the host sends fresh cards for any decisions it still holds.
    const last = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === assistantId);
    if (last?.tools?.some(unfinishedTool)) patchAssistant(m => ({ ...m, tools: m.tools?.map(t => unfinishedTool(t)
      ? { ...t, state: 'error' as const, result: tr('Reply interrupted') } : t) }));
    // A successful stream alone cannot authorize sending. Commit the answer and
    // pending input together, then re-check ownership after the asynchronous write.
    let saved = false;
    // A read-only subscriber must never publish an independent transcript.
    if (turn.follower) {
      const current = state.sessions.find(s => s.id === sessionId);
      if (current) sessionWriter.adopt(current, sessionWriter.rev(sessionId), null);
      sessionWriter.suspend(sessionId, false);
    } else if (state.parked[sessionId]?.length) {
      try { saved = !(await flushSessions()).failed.some(f => f.id === sessionId); }
      catch { /* the save banner owns recovery, nothing leaves this queue */ }
    } else void flushSessions();
    if (turnFinished && state.autoChatTitle && shouldAutoTitle) {
      const sessNow = state.sessions.find(s => s.id === sessionId);
      const reply = sessNow?.messages.find(m => m.id === assistantId);
      if (sessNow && sessNow.title === provisionalTitle && reply && !reply.error && !reply.stopped && reply.content.trim()) {
        void api.post<{ title: string | null }>('/api/chat/title', {
          prompt: body,
          answer: reply.content.slice(0, 800),
          nativeModelId, remoteModel, boundProvider: true,
        }).then(res => {
          const nextTitle = typeof res?.title === 'string' ? res.title.trim() : '';
          const latest = state.sessions.find(s => s.id === sessionId);
          if (nextTitle && latest && latest.title === provisionalTitle)
            renameSession(sessionId, nextTitle);
        }).catch(() => {});
      }
    }
    clearStatus(sessionId, requestId);
    markTurn(sessionId, null);
    if (turn.follower) void applyChatChange(sessionId, null, false);
    removeAgentAsk(sessionId);
    if (state.parked[sessionId]?.length) {
      const owner = state.sessions.find(s => s.id === sessionId);
      const reply = owner?.messages.at(-1);
      const waiting = state.parked[sessionId][0];
      const confirmed = !!reply && reply.id === assistantId && reply.requestId === turn.requestId && turnFinished &&
        !reply.interrupted && !reply.error && !reply.stopped && !reply.tools?.some(t => !t.superseded && t.state !== 'done');
      const contextMatches = !!owner && !owner.summary && !owner.trashedAt && !state.openingChat &&
        !!owner.waitingInputs?.some(m => m.id === waiting.id && !m.uncertain) && turn.context === deliveryContext(owner);
      if (parkedReady(sessionId, state.activeSession, { ...turn, confirmed, contextMatches, saved })) {
        const next = takeParked(sessionId);
        if (next) void sendMessage(next.text, { target: sessionId, waitingId: next.id });
      }
      // A refused start (e.g. unloaded model) leaves all backups for manual restore.
      if (!liveTurns.has(sessionId)) pauseWaiting(sessionId);
    }
  }
}

/* -------------------------------------------------------------- tool grants */

const noticed = new Set<string>();

/**
 * Approve or deny a tool the agent asked about. The answer goes to the host, which hands it to the
 * Harness approval for exactly this chat and call; the card then follows what the Harness reports
 * (running, done, denied). The card shows the choice straight away and goes back if the host refuses.
 */
const pendingAnswers = new Set<string>();
async function answerAgentTool(sessionId: string, messageId: string, tool: ToolCall, approved: boolean, board = false, requestedAt?: number, expectedFolder?: string) {
  const key = JSON.stringify([sessionId, messageId, tool.id, tool.approvalKey]);
  if (pendingAnswers.has(key)) return false;
  pendingAnswers.add(key);
  // A streaming tool event may complete the card before the HTTP response arrives.
  const transition = (expected: ToolCall['state'], next: ToolCall['state'], result?: string) => {
    const current = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === messageId)?.tools?.find(t => t.id === tool.id);
    if (!current?.live || current.state !== expected || current.approvalKey !== tool.approvalKey) return;
    patchSession(sessionId, s => ({
      ...s, messages: s.messages.map(m => m.id === messageId ? {
        ...m, tools: (m.tools ?? []).map(t => t === current ? { ...t, state: next, ...(result !== undefined ? { result } : {}) } : t),
      } : m),
    }));
  };
  const answered = approved ? 'running' : 'denied';
  try {
    if (!board) transition('proposed', answered);
    const requestId = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === messageId)?.requestId;
    await api.post('/api/chat/approval', { sessionId, ...(requestId ? { requestId } : {}), toolId: tool.id,
      ...(tool.approvalKey ? { approvalKey: tool.approvalKey } : {}), ...(expectedFolder ? { expectedFolder } : {}),
      decision: approved ? 'approve' : 'deny', ...(requestedAt === undefined ? {} : { requestedAt }) });
    if (board) transition('proposed', answered);
    return true;
  } catch (error) {
    const expired = error instanceof ApiError && error.status === 409;
    if (expired) transition(board ? 'proposed' : answered, 'error', error.message);
    else if (!board) transition(answered, 'proposed');
    if (!board) pushToast('error', 'That answer was not delivered', error instanceof Error ? error.message : undefined);
    else if (!expired) throw error;
    return false;
  } finally { pendingAnswers.delete(key); }
}

/**
 * Approving a tool in the design build resolves locally: there is no tool
 * runtime behind it yet, so the result is a labelled stand-in. The interaction —
 * what is asked, what is shown, what needs a grant — is the real deliverable.
 */
export function resolveTool(messageId: string, toolId: string, approved: boolean, sessionId = state.activeSession, shown?: ToolCall, expectedFolder?: string) {
  if (!sessionId || state.activeSession !== sessionId || state.openingChat) return;
  const session = state.sessions.find(s => s.id === sessionId);
  if (!session || session.trashedAt || session.summary) return;
  const tool = session.messages.find(m => m.id === messageId)?.tools?.find(t => t.id === toolId);
  if (shown && (shown !== tool || (approved && tool.live && expectedFolder !== effectiveFolder(sessionId)))) {
    pushToast('info', tr('This request changed. Review the latest question.'));
    return;
  }
  if (tool?.live) { if (tool.state === 'proposed') answerAgentTool(sessionId, messageId, tool, approved, false, undefined, expectedFolder); return; }   // an ended card (#5308) is not answered again

  patchSession(sessionId, (s) => ({
    ...s,
    messages: s.messages.map((m) =>
      m.id === messageId
        ? {
            ...m,
            tools: (m.tools ?? []).map((t) =>
              t.id === toolId
                ? {
                    ...t,
                    state: approved ? 'done' : 'denied',
                    durationMs: undefined,
                    result: approved ? 'Approval recorded. Nothing was executed.' : 'Denied. Nothing ran.',
                  }
                : t,
            ),
          }
        : m,
    ),
  }));

}

/* ------------------------------------------------------------------- routes */

export function go(route: Route, param?: string) {
  if (state.openingChat && (route !== 'chat' || param !== state.openingChat)) set({ openingChat: null });
  navigate(route, param);
  // Focus mode is a reading mode for the conversation. Leaving it to work on
  // something else leaves the mode, rather than stranding a bare shell.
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
/**
 * Once, after the chats were first read from the host: what a chat can still have going on. Time-skip runs are followed again, a loop the last
 * window left "running" has ended, a turn the host is still running is taken over (or one that ended while the page was away is shown whole),
 * and tool cards the browser remembers as waiting for a turn that no longer exists are marked interrupted.
 */
async function resumeSessions(restored: ReadonlySet<Session>) {
  if (sessionsResumed) return;
  sessionsResumed = true;
  const previous = (s: Session) => !s.summary && !s.trashedAt && restored.has(s) && !liveTurns.has(s.id) && !loopScheduler.isRunning(s.id);
  for (const session of state.sessions.filter(previous)) for (const run of session.timeSkips ?? []) { scheduleTimeSkip(session.id, run); if (run.job && !run.completedAt) { markTurn(session.id, { abort: new AbortController(), agent: false }); void followTimeSkip(session.id, run.id); } }
  // A loop lives in the window: one the last window left "running" has ended, and the board says so.
  const abandonedLoop = (s: Session) => s.loop?.state === 'running' && previous(s);
  if (state.sessions.some(abandonedLoop)) {
    const sessions = state.sessions.map(s => abandonedLoop(s) ? { ...s, loop: { ...s.loop!, state: 'ended' as const, endedWhy: 'closed' as const, endedAt: Date.parse(s.updatedAt) || Date.now() } } : s);
    persistSessions(sessions);
    set({ sessions });
  }
  await takeOverTurns();
  void reconcileAgentTools();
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

/**
 * A reload does not stop an agent turn: the host keeps it going. The page asks which chats have a turn running and takes each one over again
 * (the catch-up, then the rest as it is written, the Stop button and the approvals waiting). A chat whose last reply was cut off by the page
 * going away is asked about too: if its turn ended meanwhile, the host still holds the end of it and shows it whole; if not, nothing changes.
 */
async function takeOverTurns() {
  let running: { chatId: string; requestId?: string; wake?: boolean; attached?: boolean }[] = [];
  let woken: { chatId: string; requestId: string }[] = [];
  try { const active = await api.get<{ turns: { chatId: string; requestId?: string; wake?: boolean; attached?: boolean }[]; woken?: { chatId: string; requestId: string }[] }>('/api/chat/active'); running = active.turns; woken = active.woken ?? []; } catch { /* an older host, or none reachable: nothing to take over */ }
  const live = new Set(running.map(t => t.chatId));
  for (const t of running) {
    if (!t.requestId || liveTurns.has(t.chatId)) continue;
    if (state.sessions.find(s => s.id === t.chatId)?.summary && !(await loadRecoveryOwner(t.chatId))) continue;
    const current = () => state.sessions.find(s => s.id === t.chatId)?.messages.at(-1);
    // A changed chat may still be arriving. Fetch the owner's pending question
    // before subscribing. An unrelated answer is never a suitable destination.
    if (!t.wake && current()?.requestId !== t.requestId) {
      await applyChatChange(t.chatId, null, false);
      if (current()?.requestId !== t.requestId) continue;
    }
    if (!recoveryOwner(t.chatId)) continue;
    void sendMessage('', { reattach: t.chatId, requestId: t.requestId, wake: t.wake, liveRequest: true, follower: t.attached });
  }
  // Background completions arrive after the original reply. Racing the two
  // subscriptions would silently drop one of them due to the live turn guard.
  const wokenByChat = new Map<string, string[]>();
  for (const w of woken) wokenByChat.set(w.chatId, [...(wokenByChat.get(w.chatId) ?? []), w.requestId]);
  // A long history of finished replies must not hide an older interrupted
  // one. Bound concurrent recovery requests instead of limiting the history.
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
        for (const id of wokenByChat.get(chatId) ?? []) await attachWake(chatId, id);
      } catch { /* One unavailable turn cannot block recovery of the rest. */ }
    }
  };
  await Promise.all(Array.from({ length: Math.min(recoveryReadLimit, pending.length) }, worker));
  if (pending.length) saveAbsent();
}

/**
 * After a reload, a tool card the browser remembers as waiting or running may belong to a turn that no
 * longer exists. Cards whose approval the host still holds stay answerable; the rest are marked as
 * interrupted so nothing looks like it is still working.
 */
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
    patchSession(session.id, sess => ({ ...sess, messages: sess.messages.map(m => m.tools?.some(open) ? { ...m, tools: m.tools.map(t => open(t) && (!waiting.has(t.id) || waiting.get(t.id) !== t.approvalKey) ? { ...t, state: 'error' as const, result: 'The page closed before this finished. Check the workspace to see what it did.' } : t) } : m) }));
  }
}


export function setContrast(contrast: 'standard' | 'increased') { set({ contrast }); savePrefs(); }
if (typeof matchMedia === 'function') {
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (state.theme === 'system') applyPrefs(); });
}

export async function loadRuntimeModel(body:unknown){
  const result=await api.post<{state:RuntimeModels;instance:{id:string}}>('/api/runtime/load',body);
  set({runtime:result.state});return result.instance.id;
}
export async function runtimeModelAction(id:string,action:'unload'|'default'){
  set({runtime:await api.post<RuntimeModels>(`/api/runtime/${id}/${action}`)});
}

export async function changeModelDirectory(directory: string, unload: boolean, expectedInstances?: { native: string[]; runtime: string[] }) {
  set(s => ({ busy: { ...s.busy, modelDirectory: true } }));
  try {
    const result = await api.post<{ library: ModelLibrary; imageModels: ImageModelLibrary; runtime: RuntimeModels; hardware: Hardware; setup: SetupState }>('/api/storage/models-directory', { directory, unload, expectedInstances });
    set(result);
    return result;
  } finally {
    set(s => ({ busy: { ...s.busy, modelDirectory: false } }));
  }
}

export async function addLocalModel(path: string, name?: string) {
  const result = await api.post<{ library: ModelLibrary; variantId: string }>('/api/local-models', { path, name });
  set({ library: result.library });
  return result.variantId;
}
