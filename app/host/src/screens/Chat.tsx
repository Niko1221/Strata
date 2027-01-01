import { webSummary } from '../lib/chat-sources';
import { partitionStageBlocks, visibleAnswer, visiblePrompt } from '../lib/chat-visible';
import { inWords } from '../lib/app-lines';
import { localeTag, tr } from '../lib/i18n';
import { sessionTitle } from '../lib/session-title';
import { pauseForUpdate, resumeAfterUpdate } from '../lib/agent-pause';
import { lazyScreen, useLoadedModule } from '../lib/lazy-screen';
import { measureFrame } from '../lib/overlay-place';
import { timeSkipPrompt, timeSkipTabId, type TimeSkipRun } from '../lib/time-skip';
import { usePerformanceDock } from '../lib/performance-dock';
import { lastChatReply } from '../lib/chat-metrics';
import { StrataCharacter } from '../components/StrataCharacter';
import { ContextDisclosure, WorkspaceRules } from '../components/WorkspaceRules';
import { ChatToolbar } from '../components/ChatToolbar';
import { FindBar } from '../components/FindBar';
import { applyFindHighlights, clearFindHighlights, FIND_EVENT, findChatMatches, wrapIndex } from '../lib/find-in-chat';
import { ArtifactTabs } from '../components/ArtifactTabs';
import { ChatArtifacts, SentAttachments } from '../components/ChatArtifacts';
import { FILES_ID, useChatFiles } from '../lib/chat-files';
import { numberedNames, acknowledgeDraftFiles, checkExpiredDraft, clearDraftFiles, draftFiles, prepareDraftPdfs, rememberDraftCount, useDraftFiles } from '../lib/draft-files';
import { DraftAttachments } from '../components/DraftAttachments';
import { chooseChatFolder, folderOf, effectiveFolder, loadFolder } from '../lib/chat-folder';
import { pictureStatus } from '../lib/pictures';
import { jumpToMessage, useMessagePage } from '../lib/use-message-page';
import { openChatHistory } from '../lib/chat-history';
import { ChatNavigation, useHistoryJump } from '../app/ChatNavigation';
import '../styles/chat-redesign.css';
import { ChatMedia } from '../components/ChatMedia';
import { closePreviewTab } from '../lib/preview-tabs';
import { endPreviewDeferral, previewsDeferred } from '../lib/recovery';
import { MAX_DRAFT_LENGTH, readUiResume, syncDraftToResume } from '../lib/ui-resume';
import { draftWriter, insertCommand, markDraftEntry, newDraftKey } from '../lib/composer-draft';
import { messageArtifacts, openItem, syncArtifacts } from '../lib/preview-merge';
import { createImeGuard } from '../lib/ime-enter';
import { useImeKeys } from '../lib/ime-keys';
import { messageCodePreviews } from '../lib/file-index';
import { mainCodePreview, setSelectedPreviewId } from '../lib/code-preview';
import { LiveBrowserPanel } from '../components/LiveBrowserPanel';
import { browserTabId, closeBrowserSession, useBrowserView } from '../lib/browser-view';
import { PreviewResizeHandle } from '../components/PreviewResizeHandle';
import { DEFAULT_PREVIEW_FRACTION, PREVIEW_SPLIT_KEY, previewWidth } from '../lib/preview-layout';
import { ComposerControls } from '../components/ComposerControls';
import { ChatPhotos } from '../components/ChatPhotos';
import { useChatPhotos, removeChatPhoto, pendingChatPhotos } from '../lib/chat-photos';
import { nextBranchTitle } from '../lib/branch-title';
import { nativeState, refreshNative, useNative } from '../lib/native';
import { fileAction, mainResult, previewOf } from '../lib/deliverables';
import { chatInstance, instanceReady, noModelNotice } from '../lib/no-model';
import { ReasoningBlock } from '../components/ReasoningBlock';
import { StageChecklist, deriveStages } from '../components/StageChecklist';
import { StatusLine } from '../components/StatusLine';
import { GoalBar, GoalSheet } from '../components/GoalBar';
import { goalEngine, openGoals } from '../lib/goal';
import { PlanCard, PlanDock, PlanPanel, QueuedMessages } from '../components/PlanCard';
import { FolderChip } from '../components/FolderChip';
import { CollapsiblePrompt } from '../components/CollapsiblePrompt';
import { DropZone, DROP_EVENT, pastedFiles } from '../components/DropZone';
import { ActivityLine, DraftLines, ResultFiles, SkillsUsed } from '../components/Deliverables';
import { parseLoop } from '../lib/loop';
import { queueMessage, usePlan, usePlanQuiet, useQueue } from '../lib/plan';
import { reconnectRemote, sameRemote, useRemoteHealth } from '../lib/remote-health';
import { contextRecovery } from '../lib/context-recovery';
import { useLiveStatus } from '../lib/live-status';
import { formatStepDuration, hasMeaningfulWorkSteps, stepWords, summarizeWorkLog } from '../lib/work-log';
import { trackDraft } from '../lib/draft-index';
import { UnsentMessage } from '../components/UnsentMessage';
import { ApprovalDock } from '../components/ApprovalCard';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import { openExternal } from '../lib/open-external';
import { busyPlan, isGoalCommand, isLiveFollowUp, leadsFiles } from '../lib/while-busy';
import { composeNumbered, composeQuoted, inlineQuoteLine, insertInlineQuote, parseQuoted, rememberQuoteSources, type Quote, type QuoteSource } from '../lib/quotes';
/** Chat: talk to the one loaded model. */
import { memo, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Markdown } from '../components/Markdown';
import { Btn, Dialog, Icon, IconBtn, ErrorNotice, type IconName } from '../components/ui';
import { composerCap, scrollBehavior } from '../lib/responsive';
import { relTime, cx, duration, tokens, tps } from '../lib/format';
import { chosenRemote, hasModelToChat, modelBlocksSend, remoteReadiness, showNoModelHint } from '../lib/composer-model';
import { restoreChatComposerFocus } from '../lib/composer-focus';
import { addQuote, branchFrom, branchLimit, cancelMcpTask, changeTrash, clearQuotes, clearUnavailableSelection, continueLast, createSubagentExample, ensureSessionLoaded, flushSessions, forgetWaitingInput, getState, go, markRead, newSession, parkMessage, parkedHere, plainError, pushToast, refreshModelProviders, rememberReceipt, removeQuote, resumeNewDraft, retryChatHistory, retryLast, reviewChat, rewindTo, selectSession, sendMessage, setPreviewPanelClosed, setPreviewTabClosed, setSettingsSection, steerMessage, stopStreaming, stopTimeSkip, takeParked, useStore } from '../lib/store';
import { CopyBtn } from '../components/CopyBtn';
import { FOLLOW_SLACK, KEYS_UP, PILL_DISTANCE, distanceFromBottom, followAfterScroll, wheelLeavesBottom } from '../lib/follow-scroll';
import { getSlashCommands } from '../lib/commands';
import { useLocation } from '../lib/router';
import { composerSends } from '../lib/shortcut-bindings';
import type { ChatMessage, Session, ToolCall, WaitingInput } from '../lib/types';
import { shownToolCard } from '../lib/tool-cards';
import '../styles/chat-interactions.css';
import '../styles/chat-welcome.css';
import { ModelLinks } from '../components/ChatModelPicker';
import { moveChatJob } from '../lib/chat-model-work';
import '../styles/performance-dock.css';
import '../styles/chat-live.css';
// Drawn in few chats: their code loads then, and a few seconds after the start (main.tsx).
const loadPreview = () => import('../components/ArtifactPanel');
const PerformancePanel = lazyScreen(() => import('../components/PerformancePanel'), m => m.PerformancePanel);
const TimeSkipPanel = lazyScreen(() => import('../components/TimeSkipPanel'), (m) => m.TimeSkipPanel);
const TimeSkipWorking = lazyScreen(() => import('../components/TimeSkipWorking'), (m) => m.TimeSkipWorking);
const ChatWelcome = lazyScreen(() => import('../components/ChatWelcome'), m => m.ChatWelcome);

export function ChatScreen() {
    const location = useLocation();
    const chatParam = location.route === 'chat' ? location.param : null;
    const activeId = useStore((s) => s.activeSession);
    const library = useStore((s) => s.library);
    const streaming = useStore((s) => s.streaming);
    const whileBusy = useStore(s => s.whileBusy);
    const numberQuotes = useStore(s => s.numberQuotes);
    const inlineQuotes = useStore(s => s.inlineQuotes);
    const modelSheet = useStore(s => s.engineReviewOpen || s.modelHelpOpen);
    const loading = useStore(s => s.historyLoading);
    const offline = useStore(s => s.historyOffline);
    const failed = useStore(s => !!chatParam && s.historyFailures.includes(chatParam));
    // A blank composer belongs to a new conversation: a history that arrives must never adopt its first row as the owner.
    const wanted = chatParam ?? activeId;
    const session = useStore(s => wanted ? s.sessions.find(row => row.id === wanted) ?? null : null);
    const activeSessionRef = useRef<string | null>(session?.id ?? null);
    activeSessionRef.current = session?.id ?? null;
    /* The conversation on the screen is read, also while a reply streams into it: else it would be unread as soon as the person switches away. */
    const messageCount = session?.messages.length ?? 0;
    const branchBefore = useStore(() => branchLimit(session?.id));
    useEffect(() => {
        if (session && !session.summary && !session.trashedAt && session.id === activeId && !streaming && !session.unloaded)
            markRead(session.id);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session?.id, messageCount, streaming, session?.unloaded]);
    const opening = useStore(s => s.openingChat);
    const quotes = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
    // Selecting words in a message offers to quote just them.
    const [selection, setSelection] = useState<{ text: string; messageId: string; role: 'user' | 'assistant'; x: number; y: number } | null>(null);
    useEffect(() => {
        const read = () => {
            const sel = window.getSelection(), el = scroller.current, text = sel?.toString().trim() ?? '';
            const range = sel && !sel.isCollapsed && sel.rangeCount && el ? sel.getRangeAt(0) : null, node = range?.commonAncestorContainer;
            const host = (node instanceof Element ? node : node?.parentElement)?.closest('.st-msg');
            if (!range || !host || !el!.contains(host) || text.length < 2) { setSelection(null); return; }
            const rect = range.getBoundingClientRect();
            // screen units of this engine, written back in the page's own pixels (lib/overlay-place.ts: Interface size zooms the page)
            const { scale, viewport } = measureFrame();
            setSelection({ text, messageId: host.getAttribute('data-message-id') ?? '', role: host.classList.contains('st-msg--user') ? 'user' : 'assistant', x: Math.min(viewport.width - 96 * scale, Math.max(8, rect.left)) / scale, y: Math.max(8, rect.top - 40 * scale) / scale });
        };
        // Coalesce selectionchange reads to one layout measurement per animation frame (#11893).
        let frame = 0;
        const onSelectionChange = () => {
            if (frame)
                return;
            frame = requestAnimationFrame(() => { frame = 0; read(); });
        };
        document.addEventListener('selectionchange', onSelectionChange);
        return () => { document.removeEventListener('selectionchange', onSelectionChange); if (frame) cancelAnimationFrame(frame); };
    }, [session?.id]);
    const composerRef = useRef<ComposerHandle | null>(null);
    const chatInnerRef = useRef<HTMLDivElement | null>(null);
    const findInputRef = useRef<HTMLInputElement | null>(null);
    const findRangesRef = useRef<Range[]>([]);
    const [findOpen, setFindOpen] = useState(false);
    const [findQuery, setFindQuery] = useState<string>(() => '');
    const [findTotal, setFindTotal] = useState(0);
    const [findIndex, setFindIndex] = useState(0);
    const chooseFolder = useCallback(() => {
        const owner = composerRef.current;
        return chooseChatFolder(session?.id ?? (() => {
            if (!owner || composerRef.current !== owner || getState().activeSession)
                throw new Error('The chat changed. Choose the folder in the original chat.');
            return owner.ensureChat();
        }));
    }, [session?.id]);
    const steering = useRef(new Set<string>());
    useLayoutEffect(() => {
        // Hash navigation (Back too) need not pass through the sidebar: an earlier read that still waits is given up, also when the new target
        // was open already. A target that failed stays on the retry screen until the person acts.
        const { activeSession, openingChat } = getState();
        if (failed || session?.trashedAt) {
            if (openingChat) clearUnavailableSelection();
            return;
        }
        if (!session) {
            if (chatParam || openingChat) clearUnavailableSelection();
            return;
        }
        if (openingChat !== session.id && (openingChat || activeSession !== session.id || session.summary)) {
            selectSession(session.id);
        }
    }, [session?.id, !!session?.summary, session?.trashedAt, chatParam, failed]);
    useLayoutEffect(() => {
        if (location.route === 'chat' && !location.param) resumeNewDraft('history');
    }, [location]);
    // The chat that is open always has its messages, also when it became the open one without a click (#11424).
    useEffect(() => {
        if (session?.unloaded)
            void ensureSessionLoaded(session.id);
    }, [session?.id, session?.unloaded]);
    const splitRef = useRef<HTMLDivElement>(null);
    const [splitWidth, setSplitWidth] = useState(0);
    const scroller = useRef<HTMLDivElement>(null);
    /** Whether the reader follows the newest message or reads back. */
    const pinned = useRef(true);
    const lastReply = lastChatReply(session);
    const performance = usePerformanceDock(session?.id, lastReply?.id, splitWidth, modelSheet, scroller, pinned);
    const [previewFraction, setPreviewFraction] = useState(() => {
        try {
            const saved = Number(localStorage.getItem(PREVIEW_SPLIT_KEY) || NaN);
            return Number.isFinite(saved) ? saved : DEFAULT_PREVIEW_FRACTION;
        }
        catch { return DEFAULT_PREVIEW_FRACTION; }
    });
    useEffect(() => {
        const timer = setTimeout(() => { try { localStorage.setItem(PREVIEW_SPLIT_KEY, String(previewFraction)); } catch { } }, 180);
        return () => clearTimeout(timer);
    }, [previewFraction]);
    // A history summary can mount the split after its session ID is already
    // selected. Observe the actual node through loading and recovery screens.
    const observeSplit = useCallback((node: HTMLDivElement | null) => {
        splitRef.current = node;
        if (!node) return;
        const ro = new ResizeObserver(entries => setSplitWidth(entries[0].contentRect.width));
        ro.observe(node);
        return () => { ro.disconnect(); splitRef.current = null; };
    }, []);
    const [expanded, setExpanded] = useState(false);
    useEffect(() => { setExpanded(false); }, [session?.id]);
    useEffect(() => {
        if (!expanded)
            return;
        const exit = (e: KeyboardEvent) => {
            if (e.key === 'Escape' && !e.defaultPrevented && !e.isComposing)
                setExpanded(false);
        };
        document.addEventListener('keydown', exit);
        return () => document.removeEventListener('keydown', exit);
    }, [expanded]);
    const previewSessionKey = session?.id ?? '__new__';
    const [previewStore, setPreviewStore] = useState<{ sessionKey: string; items: PreviewArtifact[] }>({ sessionKey: previewSessionKey, items: [] });
    const previews = previewStore.sessionKey === previewSessionKey ? previewStore.items : [];
    const setPreviews = useCallback((next: PreviewArtifact[] | ((old: PreviewArtifact[]) => PreviewArtifact[])) => {
        setPreviewStore(prev => {
            const base = prev.sessionKey === previewSessionKey ? prev.items : [];
            const items = typeof next === 'function' ? next(base) : next;
            return prev.sessionKey === previewSessionKey && prev.items === items ? prev : { sessionKey: previewSessionKey, items };
        });
    }, [previewSessionKey]);
    const [selectedPreview, setSelectedPreview] = useState<string | null>(null);
    const timeSkipRuns = (session?.timeSkips ?? []).filter(run => session?.messages.some(m => m.timeSkipId === run.id && m.role === 'assistant') && (!run.job || (run.job.files?.length ?? 0) > 0));
    const runTabs = timeSkipRuns.map((run, i) => ({ id: timeSkipTabId(run.id), title: timeSkipRuns.length > 1 ? `Time-skip ${i + 1}` : 'Time-skip', icon: 'branch' as const, controls: 'time-skip-content' })).filter(tab => !session?.closedPreviews?.includes(tab.id));
    const plan = usePlan(session?.id);
    const planTabId = session ? `plan:${session.id}` : '';
    const planTab = plan && plan.state !== 'rejected' && !session?.closedPreviews?.includes(planTabId) ? [{ id: planTabId, title: 'Plan', icon: 'check' as const, controls: 'plan-content' }] : [];
    const planShown = planTab.length > 0 && selectedPreview === planTabId;

    const browserView = useBrowserView(session?.id);
    const liveBrowserId = session ? browserTabId(session.id) : '';
    const browserTab = browserView?.active ? [{ id: liveBrowserId, title: tr('Browser'), icon: 'computer' as const, controls: 'browser-content' }] : [];
    const browserShown = browserTab.length > 0 && selectedPreview === liveBrowserId;
    // Follow the initial open only. Later steps must not pull the reader
    // out of Files, Performance, or a panel they just collapsed.
    const activeBrowser = browserView?.active ? liveBrowserId : '';
    useEffect(() => {
        if (!session || !activeBrowser || performance.open || session.closedPreviews?.includes(activeBrowser)) return;
        endPreviewDeferral();
        performance.rememberPosition();
        setSelectedPreview(activeBrowser);   // every window opens it by itself: only a click is written into the chat
    }, [activeBrowser]);
    // The chat shows every run of this chat (a running one has no files yet, so no tab); the sidebar tabs only those with something to compare.
    const timeSkipById = useMemo(() => session?.timeSkips?.length
        ? new Map(session.timeSkips.map(run => [run.id, run])) : null, [session?.timeSkips]);
    const language = useStore(s => s.language);
    const files = useChatFiles(session, previews);
    // Duplicate numbering changes when an earlier chip is removed. Keep
    // the same preview content and object URL, but label it from the live draft.
    const previewTabs = useMemo(() => {
        if (!previews.length || !files.length || files[0].origin !== 'draft') return previews;
        const names = new Map<string, string>();
        for (const f of files) {
            if (f.origin !== 'draft') break;
            names.set(f.id, f.name);
        }
        return previews.map(item => {
            const title = names.get(item.id);
            return title && title !== item.title ? { ...item, title } : item;
        });
    }, [files, previews]);
    const fileSummary = useMemo(() => {
        const attached = files.filter(f => f.origin === 'draft').length;
        const preview = files.filter(f => f.origin === 'preview').length;
        return [tr('Files in this chat · {0}', [files.length]), attached && tr('{0} attached', [attached]),
            preview && tr('{0} preview only', [preview])].filter(Boolean).join(' · ');
    }, [files, language]);
    const extraTabs = [...browserTab, ...runTabs, ...planTab];
    const resolvedPreview = selectedPreview === FILES_ID || previews.some(p => p.id === selectedPreview) || extraTabs.some(t => t.id === selectedPreview) ? selectedPreview : null;
    const selectedRun = timeSkipRuns.find(run => timeSkipTabId(run.id) === resolvedPreview);
    const file = modelSheet || planShown || browserShown || selectedRun ? null : resolvedPreview;
    const ArtifactPanel = useLoadedModule(loadPreview, !!file)?.ArtifactPanel;
    const visiblePreview = modelSheet || performance.open ? null : resolvedPreview;
    // An open file stays mounted during an inspection, also in a narrow window: hidden, it must not make another modal over the sheet.
    const inlinePreview = performance.open || splitWidth >= (selectedRun || planShown || browserShown ? 760 : 840);
    const paneWidth = previewWidth(splitWidth, previewFraction);
    const beside = inlinePreview && !!visiblePreview;
    const resizeHandle = beside && !expanded ? <PreviewResizeHandle container={splitRef} total={splitWidth} fraction={previewFraction} onChange={setPreviewFraction} controls={selectedRun ? 'time-skip-content' : planShown ? 'plan-content' : browserShown ? 'browser-content' : 'artifact-content'}/> : null;
    const runCount = timeSkipRuns.length;
    const previewCount = session?.messages.reduce((n, m) => n + (m.artifacts?.length ?? 0), 0) ?? 0;
    useLayoutEffect(() => {
        const messages = session?.messages ?? [], open = session?.previewOpen, closed = session?.closedPreviews ?? [];
        const items = new Map([
            ...messages.flatMap(m => m.artifacts ?? []),
            ...messages.flatMap(m => (m.role === 'assistant' && !m.streaming && m.content ? messageCodePreviews(m) : [])),
        ].map(a => [a.id, a]));
        setPreviews([...items.values()].filter(a => !closed.includes(a.id)));
        // Asked for every chat, also one without a panel: the first chat asked about is the one of the crash.
        const deferred = !!session && previewsDeferred(session.id);
        const hidden = deferred || !open || closed.includes(open) || open.startsWith('time-skip:') && !timeSkipRuns.some(r => timeSkipTabId(r.id) === open);
        setSelectedPreview(hidden ? null : open);
    }, [session?.id]);
    useEffect(() => {
        // A message's copy of a file never replaces one that was read later (lib/preview-merge.ts). Nothing changed: the same array, no update.
        const items = messageArtifacts(session?.messages);
        if (items.length)
            setPreviews(old => syncArtifacts(old, items, session?.closedPreviews));
    }, [session?.id, previewCount]);
    const localUrls = useRef<string[]>([]);
    useEffect(() => {
        const id = session?.previewOpen;
        if (session && !performance.open && id?.startsWith('time-skip:') && timeSkipRuns.some(r => timeSkipTabId(r.id) === id) && !session.closedPreviews?.includes(id) && !previewsDeferred(session.id))
            setSelectedPreview(id);
    }, [session?.id, runCount]);
    useEffect(() => () => localUrls.current.splice(0).forEach(url => URL.revokeObjectURL(url)), [session?.id]);
    const previewOrigin = useRef<{ id: string; trigger: HTMLElement } | null>(null);
    /** The blob of a tab that goes, or that gets another file. */
    function dropUrl(url?: string) {
        if (!url?.startsWith('blob:')) return;
        URL.revokeObjectURL(url);
        localUrls.current = localUrls.current.filter(u => u !== url);
    }
    /** `byPage`: the page opens it by itself. Every window does that, so only a click is written into the chat. */
    function openPreview(item: PreviewArtifact, byPage = false) {
        if ((session?.id ?? null) !== getState().activeSession) {
            if (item.url?.startsWith('blob:')) URL.revokeObjectURL(item.url);
            return;
        }
        endPreviewDeferral();
        performance.dismiss();
        const trigger = document.activeElement;
        previewOrigin.current = trigger instanceof HTMLElement && trigger.matches('.composer-att__btn, .sent-files button')
            ? { id: item.id, trigger } : null;
        const before = previews.find(p => p.id === item.id)?.url;
        if (before !== item.url) dropUrl(before);
        if (item.url?.startsWith('blob:') && !localUrls.current.includes(item.url))
            localUrls.current.push(item.url);
        if (!byPage) setPreviewTabClosed(session?.id, item.id, false, item.id);
        // The file was read just now: it replaces the tab of the same id when its content differs.
        setPreviews(old => openItem(old, item));
        setSelectedPreview(item.id);
    }
    /* A run that ends with a file the sidebar can show opens its main result there by itself (one file, never several). Only a run seen ending here
       does it: opening an old chat shows nothing new. A file that cannot be read stays a card with Open. */
    const replyWasStreaming = useRef<Map<string, boolean>>(new Map());
    useEffect(() => {
        if (!session || !lastReply) return;
        const before = replyWasStreaming.current.get(lastReply.id);
        replyWasStreaming.current.set(lastReply.id, !!lastReply.streaming);
        if (before !== true || lastReply.streaming || lastReply.error || lastReply.stopped) return;
        // During an inspection the new file waits in Files, also when it was read after the inspection opened.
        const revealResult = (item: PreviewArtifact) => {
            if (performance.active.current) setPreviews(old => syncArtifacts(old, [item], session.closedPreviews));
            else openPreview(item, true);
        };
        const main = mainResult(lastReply.deliverables, lastReply.content);
        // No file: one whole HTML page in the answer goes to the sidebar too (a snippet keeps its preview button and lights the preview cue of the header).
        if (!main) {
            const page = lastReply.blocks?.some(b => b.kind === 'group') ? null : mainCodePreview(lastReply.id, lastReply.content);
            if (page) { revealResult(page); return; }
            const snippets = messageCodePreviews(lastReply);
            if (snippets.length) setPreviews(old => syncArtifacts(old, snippets, session?.closedPreviews));
            return;
        }
        const sessionId = session.id;
        let cancelled = false;
        void previewOf(sessionId, main).then(item => {
            if (!cancelled && getState().activeSession === sessionId) revealResult(item);
        }, () => { });
        return () => { cancelled = true; };
    }, [lastReply?.id, lastReply?.streaming]);
    useEffect(() => { setSelectedPreviewId(visiblePreview); return () => setSelectedPreviewId(null); }, [visiblePreview]);
    /** All of the side panel. */
    function closePanel() {
        setSelectedPreview(null);
        setExpanded(false);
        closePreviewPanel();
    }
    function closeTab(id: string) {
        if (id === FILES_ID) return closePanel();
        if (session && id === liveBrowserId) void closeBrowserSession(session.id);
        dropUrl(previews.find(p => p.id === id)?.url);
        performance.rememberPosition();
        const next = closePreviewTab([...previews.map(p => ({ id: p.id })), ...extraTabs], selectedPreview, id);
        setPreviews(previews.filter(p => p.id !== id));
        const selected = selectedPreview === FILES_ID ? FILES_ID : next.selected;
        setSelectedPreview(selected);
        setPreviewTabClosed(session?.id, id, true, selected);
        if (!next.items.length && selected !== FILES_ID) {
            setExpanded(false);
            requestAnimationFrame(() => textarea.current?.focus());
        }
    }
    /** #5548: the panel was closed: the chat stops remembering an open preview, so the next start does not open it again. */
    function closePreviewPanel(origin?: HTMLElement) {
        setPreviewPanelClosed(session?.id);
        performance.rememberPosition();
        requestAnimationFrame(() => {
            if ((session?.id ?? null) !== getState().activeSession) return;
            (origin?.isConnected ? origin : document.querySelector<HTMLButtonElement>('.chat-files-button') ?? textarea.current)?.focus({ preventScroll: true });
        });
    }
    function splitEscape(event: React.KeyboardEvent<HTMLDivElement>) {
        performance.escape(event);
        if (!inlinePreview || !file || expanded || event.key !== 'Escape' || event.defaultPrevented ||
            event.nativeEvent.isComposing || event.keyCode === 229 || !(event.target instanceof HTMLElement) ||
            !event.target.closest('.table-preview') || !event.currentTarget.contains(event.target)) return;
        event.preventDefault();
        event.stopPropagation();
        setSelectedPreview(null);
        closePreviewPanel(previewOrigin.current?.id === file ? previewOrigin.current.trigger : undefined);
    }
    function selectPreview(id: string) {
        endPreviewDeferral();
        performance.rememberPosition();
        performance.dismiss();
        setSelectedPreview(id);
        setPreviewTabClosed(session?.id, id, false, id);
    }
    function jumpToFileMessage(id: string) {
        if (!inlinePreview || expanded) closePanel();
        jumpToMessage(id);
    }
    const [branchRequest, setBranchRequest] = useState<{ messageId: string; initialTitle: string } | null>(null);
    function requestBranch(messageId: string) {
        setBranchRequest({ messageId, initialTitle: session ? nextBranchTitle(sessionTitle(session), getState().sessions.map(s => s.title)) : tr('New chat') });
    }
    function openLink(url: string) {
        const item = artifactFromUrl(url);
        if (!item) return;
        // A web address opens in the person's own browser; only a file is shown in the side panel.
        if (item.kind === 'website') {
            void openExternal(url);
            return;
        }
        openPreview(item);
    }
    function openInlineFile(filePath: string, fileName: string, messageText?: string) {
        const sid = session?.id;
        const fallbackFromMessage = (err?: unknown) => {
            const ext = (fileName.split('.').pop() ?? '').toLowerCase();
            const fences = [...(messageText ?? '').matchAll(/```([^\r\n`]*)\r?\n([\s\S]*?)```/g)].map(m => ({ lang: m[1].trim().split(/\s+/)[0]?.toLowerCase() ?? '', code: m[2] }));
            const langMap: Record<string, string[]> = {
                ts: ['ts', 'typescript', 'tsx'], tsx: ['tsx', 'typescript', 'ts'],
                js: ['js', 'javascript', 'jsx', 'mjs', 'cjs'], jsx: ['jsx', 'javascript', 'js'], mjs: ['mjs', 'js', 'javascript'],
                css: ['css', 'scss', 'less'], scss: ['scss', 'css'],
                html: ['html', 'htm'], htm: ['htm', 'html'],
                md: ['md', 'markdown', 'mdx'], py: ['py', 'python'], json: ['json', 'jsonc'],
            };
            const wanted = langMap[ext] ?? (ext ? [ext] : []);
            const hit = fences.find(f => wanted.includes(f.lang)) ?? (fences.length === 1 ? fences[0] : undefined);
            if (hit) {
                const kind = /^html?$/i.test(ext) ? 'website' : /^(md|mdx|markdown)$/i.test(ext) ? 'markdown' : 'code';
                openPreview({ id: `inline:${sid ?? 'chat'}:${filePath}`, kind, title: fileName, content: hit.code, at: Date.now() });
                return;
            }
            if (err) pushToast('info', tr('The file has no preview'), plainError(err));
        };
        if (!sid) {
            fallbackFromMessage();
            return;
        }
        void previewOf(sid, { path: filePath, name: fileName }).then(
            item => { if (activeSessionRef.current === sid && getState().activeSession === sid) latestHandlers.current.onPreview(item); },
            err => { if (activeSessionRef.current === sid && getState().activeSession === sid) fallbackFromMessage(err); },
        );
    }
    function openInlineFolder(filePath: string, dirPath: string) {
        const sid = session?.id;
        if (!sid) return;
        const cleanDir = dirPath.replace(/[\\/]+$/, '');
        void fileAction.open(sid, filePath, 'folder').catch(() => (cleanDir ? fileAction.open(sid, cleanDir, 'app') : Promise.reject(new Error('No folder')))).catch(err => {
            pushToast('info', tr('The folder was not opened'), plainError(err));
        });
    }
    /* The message list is memoised: a streamed token changes one message, and drawing the others again ran out of memory in a long chat.
       These handlers keep one identity for the life of the screen and always call the newest functions above. */
    /** Quote either fills the card above the box (the shipped form) or, with "Inline quotes" on (#6334), writes the passage into the box itself:
        one line per press, label and passage and an arrow, the caret after the arrow so the answer follows it. The message goes out as typed. */
    const toggleQuotes = (text: string, messageId: string, role: 'user' | 'assistant', clear?: () => void) => {
        const id = session?.id;
        if (!id) return;
        const composer = inlineQuotes ? composerRef.current : null;
        const box = textarea.current;
        const draft = composer ? composer.getDraft() : '';
        // The caret in the box decides where the line goes; a selection elsewhere on the page (words picked in an answer, or find-in-page) does not move it.
        const sel = document.getSelection();
        const inBox = !!box && box === document.activeElement && (!sel || !sel.rangeCount || sel.containsNode(box, false));
        const caret = inBox ? box.selectionStart : draft.length;
        clear?.();
        if (!inlineQuotes) { addQuote(id, text, messageId, role); return; }
        const line = inlineQuoteLine(tr(role === 'user' ? 'Quoting you' : 'Quoting the assistant'), text);
        if (!line || !composer) return;
        const next = insertInlineQuote(draft, caret, line);
        composer.setDraft(next.draft);
        requestAnimationFrame(() => {
            const el = textarea.current;
            if (!el) return;
            el.focus({ preventScroll: true });
            el.setSelectionRange(next.caret, next.caret);
        });
    };
    const handlers = {
        onEditPrompt: editPrompt,
        onFiles: () => selectPreview(FILES_ID),
        onInspect: performance.inspect,
        onPreview: (a: PreviewArtifact) => openPreview(a),
        onClosePreview: closeTab,
        onOpenTimeSkip: (id: string) => selectPreview(timeSkipTabId(id)),
        onOpenLink: openLink,
        onOpenFile: openInlineFile,
        onOpenFolder: openInlineFolder,
        onRequestBranch: requestBranch,
        onQuote: toggleQuotes,
    };
    const latestHandlers = useRef(handlers);
    latestHandlers.current = handlers;
    const messageHandlers = useMemo(() => Object.fromEntries(Object.keys(handlers).map(name =>
        [name, (...args: unknown[]) => (latestHandlers.current as Record<string, any>)[name](...args)])) as typeof handlers, []);
    const focusMode = useStore((s) => s.focus);
    /** Per-conversation scroll offsets, so returning to one restores the view. */
    const scrollPositions = useRef<Map<string, number>>(new Map());
    const page = useMessagePage(session, scroller, pinned);
    /* Far enough up that the newest message is off the screen: the pill offers the way back. */
    const [awayFromBottom, setAwayFromBottom] = useState(false);
    const [lastPromptOff, setLastPromptOff] = useState<'up' | 'down' | null>(null);
    // Changes once per turn. Scrolling and streamed tokens need not look through all turns for it.
    const lastPrompt = useRef<HTMLElement | null>(null);
    useLayoutEffect(() => {
        lastPrompt.current = [...scroller.current?.querySelectorAll<HTMLElement>('.st-msg--user') ?? []].at(-1) ?? null;
    }, [session?.id, messageCount, session?.messages.at(-1)?.id, page.start, page.end]);
    const promptOffset = (el: HTMLElement): 'up' | 'down' | null => {
        if (page.newer) return 'down';
        const last = lastPrompt.current;
        if (!last) return null;
        const vr = el.getBoundingClientRect(), mr = last.getBoundingClientRect();
        const topPad = parseFloat(getComputedStyle(el).paddingTop) || 0;
        const botClearance = parseFloat(el.closest<HTMLElement>('.chatcol')?.style.getPropertyValue('--st-composer-clearance') ?? '') || 24;
        return mr.bottom < vr.top + topPad + 20 ? 'up' : mr.top > vr.bottom - botClearance ? 'down' : null;
    };
    const promptOffsetRef = useRef(promptOffset);
    promptOffsetRef.current = promptOffset;
    const pageNewerRef = useRef(page.newer);
    pageNewerRef.current = page.newer;
    // Coalesce scroll/pill geometry reads to at most once per animation frame (#11893).
    const scrollStateFrame = useRef(0);
    const scheduleScrollState = useCallback(() => {
        if (scrollStateFrame.current)
            return;
        scrollStateFrame.current = requestAnimationFrame(() => {
            scrollStateFrame.current = 0;
            const el = scroller.current;
            if (!el)
                return;
            setAwayFromBottom(pageNewerRef.current || distanceFromBottom(el) > PILL_DISTANCE);
            setLastPromptOff(promptOffsetRef.current(el));
        });
    }, []);
    useEffect(() => () => { if (scrollStateFrame.current) cancelAnimationFrame(scrollStateFrame.current); }, []);
    /* A reply that ends while the reader is further up stops arriving out of sight: the pill pulses once, on opacity alone. */
    const [justFinished, setJustFinished] = useState(false);
    const wasStreaming = useRef(false);
    useEffect(() => {
        const ended = wasStreaming.current && !streaming;
        wasStreaming.current = streaming;
        if (!ended) return undefined;
        setJustFinished(true);
        const t = setTimeout(() => setJustFinished(false), 700);
        return () => clearTimeout(t);
    }, [streaming]);
    /** When the reader last used the wheel, a finger, a key or the scrollbar on the transcript. */
    const readerInput = useRef(0);
    const seenMessages = useRef(0);
    const seenOwner = useRef(session?.id);
    /** Scrolls to the newest message and stays there: the observer below aims again while the height grows. */
    const streamingRef = useRef(streaming);
    streamingRef.current = streaming;
    const scrollToLatest = useCallback((smooth = true) => {
        const el = scroller.current;
        if (!el) return;
        pinned.current = true;
        if (page.last()) { setAwayFromBottom(false); return; }
        // A smooth jump through dozens of turns draws them all and lands at the old estimated bottom, short of the reply.
        const nearby = distanceFromBottom(el) <= 2 * el.clientHeight;
        el.scrollTo({ top: el.scrollHeight, behavior: smooth && nearby && !streamingRef.current ? scrollBehavior() : 'instant' });
        setAwayFromBottom(false);
    }, [page.last]);
    const scrollToLastPrompt = useCallback(() => {
        if (page.newer) {
            const asked = session?.messages.findLast(m => m.role === 'user');
            if (asked) { jumpToMessage(asked.id); return; }
        }
        const el = scroller.current, last = lastPrompt.current;
        if (!el || !last) return;
        pinned.current = false;
        const vr = el.getBoundingClientRect(), mr = last.getBoundingClientRect();
        const topPad = parseFloat(getComputedStyle(el).paddingTop) || 0;
        const offset = (mr.top - vr.top) / (vr.height / el.clientHeight || 1) - topPad - 16;
        el.scrollTo({ top: Math.max(0, el.scrollTop + offset), behavior: Math.abs(offset) <= 2 * el.clientHeight ? scrollBehavior() : 'instant' });
    }, [session, page.newer]);
    /** The reader has words selected: the view stays where they are, and the way back to the newest message is offered. */
    const letGo = (el: HTMLElement) => {
        if (!pinned.current || !readerHasSelection(el)) return;
        pinned.current = false;
        setAwayFromBottom(distanceFromBottom(el) > PILL_DISTANCE);
    };
    /** Keeps a pinned transcript pinned. With `content-visibility: auto` the height of a turn is an estimate until it is drawn, so the height grows on the
     *  way to the bottom and any single scroll lands short. The same holds while a long reply streams in. */
    useEffect(() => {
        const el = scroller.current;
        // Not the scroller's first child: that is the line of the reading progress, which never changes size.
        const inner = el?.querySelector('.chat__inner');
        if (!el || !inner) return undefined;
        const ro = new ResizeObserver(() => {
            letGo(el);
            if (pinned.current)
                el.scrollTop = el.scrollHeight;
            else
                setAwayFromBottom(page.newer || distanceFromBottom(el) > PILL_DISTANCE);
            scheduleScrollState();
        });
        ro.observe(inner);
        // The scroller shrinks when a question appears above the message box: keep the end in view then too.
        ro.observe(el);
        return () => ro.disconnect();
    }, [session?.id, session?.messages.length === 0, page.newer, opening]);
    const textarea = useRef<HTMLTextAreaElement>(null);
    const remote = useStore(s => s.remoteModel), providers = useStore(s => s.providers);
    const apiModel = chosenRemote(providers, remote)?.model;
    const hasNative = useNative(n => !!n?.instances.length);
    const loaded = remote ? apiModel : !hasNative && library?.variants.find((v) => v.id === library.loaded);
    /** Follow the stream only when the reader is at the bottom: the next token must not pull them away from what they read. */
    useEffect(() => {
        const el = scroller.current;
        if (!el || (session?.showcase && !streaming)) return;
        // The reader's own scrolling decides, not a distance: a wheel notch is about 100 px. `pinned` is set by the scroller's handlers below.
        const count = session?.messages.length ?? 0;
        const sent = session?.id === seenOwner.current && seenMessages.current > 0 && count > seenMessages.current && session?.messages.slice(seenMessages.current).some(message => message.role === 'user');
        seenOwner.current = session?.id;
        seenMessages.current = count;
        // Sending a message always brings the reader to it; only the growth of the answer waits for them.
        if (!sent) letGo(el);
        if (sent || (pinned.current && !page.newer))
            scrollToLatest();
        scheduleScrollState();
    }, [session?.messages.length, session?.messages.at(-1)?.content, scrollToLatest, scheduleScrollState]);
    // Coming back to a conversation shows the place where it was left.
    useEffect(() => {
        const el = scroller.current;
        if (!el || !session || session.unloaded)
            return;
        const saved = scrollPositions.current.get(session.id);
        el.scrollTop = saved ?? (session.showcase ? 0 : el.scrollHeight);
        const distance = distanceFromBottom(el);
        pinned.current = !page.newer && distance <= FOLLOW_SLACK;
        setAwayFromBottom(page.newer || distance > PILL_DISTANCE);
        setLastPromptOff(promptOffset(el));
        // Keyed on the conversation only: for every message it would fight the effect above.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session?.id, opening]);
    useHistoryJump(session?.id, scroller, pinned, readerInput);
    /** rewindTo has saved the prompt under the branch id. Written here it would replace a draft in the chat that is left. */
    function editPrompt() {
        requestAnimationFrame(() => textarea.current?.focus());
    }
    /** Focus mode is for reading: Alt+Up and Alt+Down step between the person's own turns, Cmd or Ctrl+Down goes to the latest. The keys stay free elsewhere. */
    useEffect(() => {
        if (!focusMode) return undefined;
        const onKey = (e: KeyboardEvent) => {
            const el = scroller.current;
            if (!el) return;
            if ((e.metaKey || e.ctrlKey) && e.key === 'ArrowDown') {
                e.preventDefault();
                scrollToLatest();
                return;
            }
            if (!e.altKey || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return;
            e.preventDefault();
            const turns = [...el.querySelectorAll<HTMLElement>('.st-msg--user')];
            if (!turns.length) return;
            const top = el.scrollTop;
            /* The tolerance has to exceed TURN_OFFSET, or the key sticks on the turn it just moved to. */
            const TURN_OFFSET = 16;
            const seen = TURN_OFFSET + 24;
            const next = e.key === 'ArrowDown'
                ? turns.find((t) => t.offsetTop > top + seen)
                : turns.findLast((t) => t.offsetTop < top - seen);
            if (next) {
                pinned.current = false;
                el.scrollTo({ top: Math.max(0, next.offsetTop - TURN_OFFSET), behavior: scrollBehavior() });
                setAwayFromBottom(true);
            }
            else if (e.key === 'ArrowDown') scrollToLatest();
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, [focusMode, scrollToLatest]);
    const queuedPhotos = useChatPhotos(session?.id);
    const nativeStatus = useNative(n => {
        const selected = chatInstance(n);
        if (selected?.status === 'ready') return instanceReady(selected) ? 'ready' : 'stale';
        if (n?.instances.some(instanceReady)) return 'stale';
        return n?.error || n?.instances.some(i => i.status === 'error') ? 'error' : 'waiting';
    });
    const readyForChat = !!loaded || (!remote && nativeStatus === 'ready');
    const connected = useStore(s => s.connection === 'live');
    const welcome = !readyForChat && !remote && nativeStatus !== 'stale' && !streaming;
    const blank = !messageCount && session?.statsAvailable !== false && !streaming;
    // Never take the focus from an editor, sidebar, menu or another window in use.
    useEffect(() => {
        if (!blank || modelSheet || opening || !connected || document.hidden) return;
        const frame = requestAnimationFrame(() => {
            const activeEl = document.activeElement;
            const onBodyOrNewChat = !activeEl || activeEl === document.body || !!activeEl.closest?.('.nav-new');
            if (!onBodyOrNewChat || document.hidden || !textarea.current || getState().navOpen || getState().paletteOpen || getState().shortcutsOpen) return;
            if (readyForChat) textarea.current.focus({ preventScroll: true });
            else textarea.current.closest('.composerwrap')?.querySelector<HTMLElement>('#chat-invitation')?.focus({ preventScroll: true });
        });
        return () => cancelAnimationFrame(frame);
    }, [blank, modelSheet, opening, connected, readyForChat, session?.id]);
    // Restore focus to the chat composer when the window regains focus (e.g., Alt+Tab on Windows WebView2)
    // so typing Space never lands on the sidebar "New chat" button (#12255).
    useEffect(() => {
        if (modelSheet || opening) return;
        let frame = 0;
        const scheduleRestore = () => {
            if (document.hidden || getState().navOpen || getState().paletteOpen || getState().shortcutsOpen) return;
            cancelAnimationFrame(frame);
            frame = requestAnimationFrame(() => {
                if (document.hidden || getState().navOpen || getState().paletteOpen || getState().shortcutsOpen) return;
                restoreChatComposerFocus(document);
            });
        };
        const onVisibility = () => { if (!document.hidden) scheduleRestore(); };
        window.addEventListener('focus', scheduleRestore);
        window.addEventListener('strata:window-focus', scheduleRestore);
        document.addEventListener('visibilitychange', onVisibility);
        return () => {
            cancelAnimationFrame(frame);
            window.removeEventListener('focus', scheduleRestore);
            window.removeEventListener('strata:window-focus', scheduleRestore);
            document.removeEventListener('visibilitychange', onVisibility);
        };
    }, [modelSheet, opening]);
    const stillAnswering = () => pushToast('info', tr('The assistant is still answering'), tr('Send your message when it has finished.'));
    const submit = useCallback((rawDraft: string, actions: ComposerHandle, attachments?: ComposerAttachment[], accepted?: () => void): unknown => {
        // A question waits above the composer: the keyboard goes there.
        if (session && getState().agentAsks[session.id]?.length) {
            document.querySelector<HTMLInputElement>('.askq .askq__own:not(:disabled)')?.focus();
            return;
        }
        if (getState().openingChat || session?.summary || session?.trashedAt || (session?.id ?? null) !== getState().activeSession || actions.key !== composerRef.current?.key) return;
        if (/^\/goal$/i.test(rawDraft.trim()) && goalEngine()) { actions.setDraft(''); openGoals(actions.ensureChat()); return; }
        if (queuedPhotos.length && !(streaming && isGoalCommand(rawDraft))) {
            const status = pictureStatus(nativeState(), remote, providers);
            if (!status.ok || streaming) {
                pushToast('info', tr(!status.ok ? status.message : 'Wait for this reply before sending pictures.'));
                return;
            }
        }
        const names = numberedNames(attachments ?? []);
        const labeled = attachments?.map(file => file.kind === 'text' && names.has(file.id) && file.original !== undefined
            ? { ...file, content: `File: ${names.get(file.id)}\n\n${file.original}` } : file);
        const words = rawDraft.trim();
        const pdfNote = (attachments ?? []).filter(a => a.kind === 'pdf').map(a => `Attached PDF: .strata/attachments/${a.name}`).join('\n');
        const extraText = (labeled ?? []).filter(a => a.kind === 'text' && a.content).map(a => a.content).join('\n\n');
        // The chat keeps every message files first. A command goes out in front of its files.
        const kept = [pdfNote, extraText, words].filter(Boolean).join('\n\n');
        const text = leadsFiles(words) ? [words, pdfNote, extraText].filter(Boolean).join('\n\n') : kept;
        if (text === '/pause-for-update' || text === '/resume-agents') {
            actions.setDraft('');
            actions.clearAttachments();
            void (text === '/resume-agents' ? resumeAfterUpdate() : pauseForUpdate());
            return;
        }
        if (!text && !queuedPhotos.length) return;
        // The same words typed again are a new draft: the number of the edit counts too while the editor is there.
        const revision = actions.revision();
        const acknowledge = () => {
            accepted?.();
            if (session) {
                acknowledgeDraftFiles(session.id, (attachments ?? []).map(a => a.id), !!queuedPhotos.length);
                if (getState().quotes[session.id] === quotes) clearQuotes(session.id);
            }
            const composer = composerRef.current?.key === actions.key ? composerRef.current : null;
            if (composer ? composer.revision() === revision && composer.getDraft() === rawDraft : readSavedDraft(actions.key) === rawDraft) {
                if (composer) composer.setDraft('');
                else saveDraft(actions.key, '');
            }
        };
        const loopLine = streaming ? parseLoop(text) : null;
        if (session && (loopLine?.kind === 'stop' || loopLine?.kind === 'status')) { void sendMessage(text, { target: session.id, composer: true, onAccepted: acknowledge }); return; }
        if (streaming) {
            // With a goal it waits in the queue, shown under the conversation. With none there is nothing to queue behind.
            if (!text || !session) return;
            if (attachments?.length) {
                pushToast('info', tr('Wait for the reply to finish before sending files.'));
                return;
            }
            const plan = busyPlan(whileBusy), command = isGoalCommand(text);
            // Only what was sent is cleared, also when the reader looks at another chat now.
            const id = session.id;
            if (steering.current.has(id)) return;
            if (plan === 'refuse' && !command) return stillAnswering();
            const requestId = session.messages.findLast(m => m.requestId)?.requestId;   // a note of the app (the answer to "/goal") may stand behind the reply
            if (!requestId) return stillAnswering();
            steering.current.add(id);
            const out = quotedMessage(quotes, text, numberQuotes);
            const sent = plan === 'steer' && !command ? steerMessage(id, out, requestId) : queueMessage(id, out, requestId, value => rememberReceipt(id, value));
            return sent.then(async delivered => {
                if (!getState().sessions.some(s => s.id === id)) return;
                // No goal runs: a command waits like any message, or is refused like one.
                if (!delivered && plan === 'refuse') { stillAnswering(); return; }
                if (!delivered && !parkMessage(id, out, requestId)) return;
                // Keep the restart draft until the waiting message is saved.
                const saved = await flushSessions();
                if (!saved.failed.some(f => f.id === id)) acknowledge();
            }, e => {
                pushToast('error', tr('The message was not queued'), plainError(e));
            }).finally(() => steering.current.delete(id));
        }
        const timeSkip = timeSkipPrompt(text);
        if (timeSkip === '') {
            pushToast('info', 'Add a prompt after /time-skip');
            return;
        }
        if (timeSkip === null) {
            // No model to answer: say so plainly (or show the download), and do not start a run.
            const why = noModelNotice(nativeState(), { libraryLoaded: !!loaded, remote: remoteReadiness(providers, remote, getState().providersLoading) });
            if (why) { pushToast('info', tr(why.title), tr(why.message)); return; }
        }
        const body = session ? quotedMessage(quotes, text, numberQuotes) : text;
        const shown = kept === text ? body : kept;
        const promptOffset = shown.length - words.length;
        let position = Math.max(0, shown.length - kept.length);
        const files = labeled?.map(({ id, name, size, kind, original, content }) => {
            const record = { id, name, size, kind };
            if (kind !== 'text' || !content) return record;
            const start = shown.indexOf(content, position);
            if (start < 0) return record;
            position = start + content.length;
            return { ...record, start: position - (original ?? content).length, end: position };
        });
        return sendMessage(body, { target: session?.id, composer: true, attachments: files, promptOffset,
            onAccepted: acknowledge, ...(shown === body ? {} : { shown }),
            onUnsent: id => {
                // A first send allocates its chat before the write resolves.
                // Move the unassigned draft to that chat without following a switch.
                if (session || !rawDraft || readSavedDraft(actions.key) !== rawDraft) return;
                const key = 'strata.chat-draft.' + id;
                const current = composerRef.current;
                if (current?.key === key && !current.getDraft() && !current.revision()) current.setDraft(rawDraft);
                else if (current?.key !== key && !readSavedDraft(key)) saveDraft(key, rawDraft);
                else return;
                saveDraft(actions.key, '');
            },
        });
    }, [session, queuedPhotos.length, streaming, whileBusy, quotes, numberQuotes, loaded, remote, providers]);
    const reviewDraft = useCallback((text: string) => {
        const c = composerRef.current;
        if (!c || !session || c.key !== 'strata.chat-draft.' + session.id) return;
        if (!c.getDraft() && text) c.setDraft(text);
        textarea.current?.focus();
    }, [session?.id]);
    const panel = performance.open && (
        <Suspense fallback={<div className="preview-state" role="status">{tr('Loading…')}</div>}>
            <PerformancePanel session={session} replyId={performance.replyId} onLatest={performance.latest}
                onClose={performance.close} inline={performance.inline} pinned={performance.pinned} onPin={performance.pin}/>
        </Suspense>
    );
    // The first message gives a blank chat its session. Toolbar, draft and inspection stay mounted across the two layouts, so that the focus stays.
    const performancePanel = panel && (performance.inline
        ? <div key="performance" className="performance-dock">{panel}</div>
        : <Dialog key="performance" open sheet hideTitle noClose className="performance-sheet" title={tr('Performance')} onClose={performance.close}>{panel}</Dialog>);
    const dock = performance.open ? (performance.inline ? 'inline' : 'sheet') : undefined;
    const previewContent = ArtifactPanel
        ? <ArtifactPanel items={previewTabs} selected={file} inline={inlinePreview} files={files} onPreview={openPreview} sessionId={session?.id} onJump={jumpToFileMessage} onRemovePreview={closeTab}/>
        : file && <div className="artifact-panel preview-state" role="status">{tr('Loading…')}</div>;
    // The tabs and Close are there while the module loads.
    const documentPanel = file && !inlinePreview
        ? <Dialog open className="artifact-sheet" title={tr(file === FILES_ID ? "Files" : "Preview")} sheet hideTitle
            onClose={() => { setSelectedPreview(null); closePreviewPanel(); }}
            headerActions={<ArtifactTabs onCloseTab={closeTab} items={previewTabs} selected={file} onSelect={selectPreview}/>}>
            {previewContent}
        </Dialog>
        : previewContent;
    const scrollToFindMatch = useCallback((range: Range | undefined) => {
        if (!range) return;
        pinned.current = false;
        const container = scroller.current;
        const rect = range.getBoundingClientRect();
        if (container && (rect.width || rect.height)) {
            const box = container.getBoundingClientRect();
            const targetTop = container.scrollTop + (rect.top - box.top) - Math.max(48, (box.height - rect.height) / 2);
            container.scrollTo({ top: Math.max(0, targetTop), behavior: scrollBehavior() });
            return;
        }
        const host = range.startContainer instanceof Element ? range.startContainer : range.startContainer.parentElement;
        host?.scrollIntoView({ block: 'center', behavior: scrollBehavior() });
    }, []);
    const closeFind = useCallback(() => {
        setFindOpen(false);
        setFindTotal(0);
        setFindIndex(0);
        findRangesRef.current = [];
        clearFindHighlights();
    }, []);
    const navigateFind = useCallback((delta: number) => {
        const ranges = findRangesRef.current;
        if (!ranges.length) return;
        setFindIndex(prev => {
            const next = wrapIndex(prev, delta, ranges.length);
            applyFindHighlights(ranges, next);
            scrollToFindMatch(ranges[next]);
            return next;
        });
    }, [scrollToFindMatch]);
    useEffect(() => {
        const openFind = () => {
            if (page.older || page.newer) page.shift('all', false);
            setFindOpen(true);
            requestAnimationFrame(() => {
                findInputRef.current?.focus();
                findInputRef.current?.select();
            });
        };
        window.addEventListener(FIND_EVENT, openFind);
        return () => window.removeEventListener(FIND_EVENT, openFind);
    }, [page.older, page.newer, page.shift]);
    useEffect(() => {
        if (!findOpen) {
            clearFindHighlights();
            findRangesRef.current = [];
            return;
        }
        const root = chatInnerRef.current;
        if (!root) return;
        const trimmed = findQuery.trim();
        let raf = 0;
        const recompute = (jumpFirst: boolean) => {
            const ranges = trimmed ? findChatMatches(root, trimmed) : [];
            findRangesRef.current = ranges;
            setFindTotal(ranges.length);
            setFindIndex(prev => {
                const next = !ranges.length ? 0 : jumpFirst ? 0 : Math.min(prev, ranges.length - 1);
                applyFindHighlights(ranges, ranges.length ? next : -1);
                if (jumpFirst && ranges[next]) scrollToFindMatch(ranges[next]);
                return next;
            });
        };
        recompute(true);
        const schedule = () => {
            if (raf) return;
            raf = requestAnimationFrame(() => {
                raf = 0;
                recompute(false);
            });
        };
        const observer = new MutationObserver(schedule);
        observer.observe(root, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ['open', 'hidden'] });
        root.addEventListener('toggle', schedule, true);
        return () => {
            if (raf) cancelAnimationFrame(raf);
            observer.disconnect();
            root.removeEventListener('toggle', schedule, true);
        };
    }, [findOpen, findQuery, session?.id, session?.messages.length, scrollToFindMatch]);
    useEffect(() => () => clearFindHighlights(), []);
    if (opening || (session?.summary && !failed && !offline)) return <section className="chat-unavailable" role="status">{tr('Loading conversation…')}</section>;
    if ((!session && chatParam) || session?.summary || session?.trashedAt) {
        const problem = offline || failed, trashed = session?.trashedAt && !problem;
        return <><header className="chat-toolbar"><div className="chat-toolbar__conversation">
            <ChatNavigation title={tr('Chat history')}/></div></header>
          <section className="chat-unavailable" aria-labelledby="unavailable-title">
            <Icon name="chat" size={24}/>
            <h2 id="unavailable-title" role="status">{tr(loading ? 'Loading conversation…' : problem ? 'Couldn’t load this conversation' : trashed ? 'Moved to Trash' : 'Conversation unavailable')}</h2>
            {!trashed && <p>{tr(loading ? 'Waiting for chat history.' : problem ? 'Your other chats are still available.' : 'This link may be out of date, or the chat may have been deleted.')}</p>}
            <div>{trashed ? <Btn onClick={() => void changeTrash(session.id, true)}>{tr('Restore')}</Btn> : <Btn icon="refresh" disabled={loading} onClick={() => session?.summary ? selectSession(session.id) : void retryChatHistory()}>{tr('Retry')}</Btn>}
              <Btn icon="search" onClick={() => openChatHistory()}>{tr('Search chats')}</Btn>
              <Btn icon="new-chat" onClick={() => go('chat', newSession().id)}>{tr('New chat')}</Btn></div>
        </section></>;
    }
    const toolbar = <ChatToolbar key="toolbar" languageChoice={blank && welcome} performance={performance} chooseChatFolder={chooseFolder} fileCount={files.length} fileSummary={fileSummary} onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate}
        previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previewTabs} onCloseTab={closeTab} selected={modelSheet ? null : resolvedPreview} onSelect={selectPreview} onClose={closePanel} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)}/>;
    const composer = <Composer key="composer" blank={blank} welcome={welcome} chooseFolder={chooseFolder} composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} session={session} onPreview={openPreview} textareaRef={textarea}/>;
    const toLatest = awayFromBottom ? <button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}>
        <Icon name="chevron" size={18}/></button> : null;
    const split = { className: 'chatsplit', style: beside && !expanded ? { gridTemplateColumns: `minmax(0,1fr) ${paneWidth}px` } : undefined, 'data-performance': dock, onKeyDown: splitEscape,
        'data-timeskip': !!selectedRun || undefined, ref: observeSplit, 'data-preview': beside || undefined, 'data-expanded': expanded && beside || undefined };
    if (!session) {
        return (<>
        {toolbar}
        <div key="split" {...split}>
         <DropZone className="chatcol">
          <div className="main__body chat" ref={scroller}>
            {toLatest}
            <div className="chat__inner" ref={chatInnerRef}>
            </div>
          </div>
          {composer}
         </DropZone>
        {documentPanel}
        {performancePanel}
         {resizeHandle}
        </div>
      </>);
    }
    return (<>
      {selection && session ? <button type="button" className="quote-selection" style={{ left: selection.x, top: selection.y }} onMouseDown={e => e.preventDefault()} onClick={() => toggleQuotes(selection.text, selection.messageId, selection.role, () => { window.getSelection()?.removeAllRanges(); setSelection(null); })}>{tr("Quote")}</button> : null}
      {toolbar}

      {/* The composer belongs to the column of the conversation: over the whole window it would sit underneath an open panel. */}
      <div key="split" {...split}>
        <DropZone className="chatcol">
          <FindBar
            open={findOpen}
            query={findQuery}
            total={findTotal}
            current={findIndex}
            inputRef={findInputRef}
            onQuery={setFindQuery}
            onNext={() => navigateFind(1)}
            onPrev={() => navigateFind(-1)}
            onClose={closeFind}
          />
          <div className="main__body chat" ref={scroller} onScroll={(e) => {
            const el = e.currentTarget;
            // With some slack: the estimated height moves while turns are drawn, and the pill would flicker.
            const distance = distanceFromBottom(el);
            pinned.current = !page.newer && followAfterScroll(distance, pinned.current, Date.now() - readerInput.current, streamingRef.current);
            page.remember();
            if (distance <= FOLLOW_SLACK && pinned.current) scrollPositions.current.delete(session.id);
            else scrollPositions.current.set(session.id, el.scrollTop);
            scheduleScrollState();
        }} onWheel={(e) => {
            readerInput.current = Date.now();
            if (wheelLeavesBottom(e.deltaY) && e.currentTarget.scrollTop > 0) pinned.current = false;
            else if (e.deltaY > 0 && distanceFromBottom(e.currentTarget) <= FOLLOW_SLACK) pinned.current = true;
        }} onTouchMove={() => { readerInput.current = Date.now(); }} onPointerDown={() => { readerInput.current = Date.now(); }} onKeyDown={(e) => {
            readerInput.current = Date.now();
            if (KEYS_UP.has(e.key) && e.target === e.currentTarget && e.currentTarget.scrollTop > 0) pinned.current = false;
        }}>

            <div className="chat__inner" ref={chatInnerRef}>
              {page.older && <div className="chat-page">
                <button type="button" onClick={e => page.shift(-page.olderRows, e.detail === 0)}><Icon name="arrow-up" size={14}/>{tr('Show earlier messages')}</button>
                <button type="button" onClick={e => page.shift('all', e.detail === 0)}>{tr('Show all {0} messages', [messageCount])}</button>
              </div>}
              {session.unloaded ? <p className="small muted">{tr("Loading…")}</p> : session.messages.length === 0 ? (session.statsAvailable === false ? <p className="small muted">{tr("Editing from an earlier message. Update the prompt below.")}</p> :
            null) : ((page.older || page.newer ? session.messages.slice(page.start, page.end) : session.messages).map((m, i, shown) => (
                <Message key={session.id + "/" + m.id} message={m} isLast={!page.newer && i === shown.length - 1}
                    branchDisabled={page.start + i >= branchBefore}
                    onReviewDraft={reviewDraft}
                    planApproval={m.role === 'user' && !!shown[i + 1]?.planRun}
                    retrySummary={!!m.error && i > 0 && /^\/compact$/i.test(shown[i - 1].content.trim())}
                    timeSkipRun={m.timeSkipId ? timeSkipById?.get(m.timeSkipId) : undefined}
                    inspecting={performance.selected === m.id} {...messageHandlers}/>
            )))}
              {page.newer && <div className="chat-page">
                <button type="button" onClick={e => page.shift(page.newerRows, e.detail === 0)}>{tr('Show newer messages')}</button>
                <button type="button" onClick={() => scrollToLatest(false)}>{tr('Jump to latest')}</button>
              </div>}
              <QueuedMessages chatId={session.id} onTakeBack={(id, text) => {
                  const key = 'strata.chat-draft.' + id;
                  const c = composerRef.current?.key === key ? composerRef.current : null;
                  const previous = c ? c.getDraft() : readSavedDraft(key);
                  const next = previous ? text + '\n' + previous : text;
                  if (c) { c.setDraft(next); textarea.current?.focus(); }
                  else saveDraft(key, next);
              }}/>
            </div>
          </div>
          <div className="jumplatest-row">{lastPromptOff || awayFromBottom ? <div className="jumplatest-group">{lastPromptOff ? <button type="button" className="jumplatest jumplatest--prompt" data-dir={lastPromptOff} aria-label={tr("Jump to your last prompt")} title={tr("Jump to your last prompt")} onClick={() => scrollToLastPrompt()}>
                <Icon name="arrow-up" size={18}/></button> : null}{toLatest}</div> : null}</div>
          {composer}
        </DropZone>
        {!modelSheet && selectedRun ? <Suspense fallback={null}><TimeSkipPanel key={selectedRun.id} run={selectedRun} sessionId={session.id} inline={inlinePreview} expanded={expanded} onCompare={setExpanded} onPreview={openPreview} onClose={closePanel}/></Suspense> : null}
        {!modelSheet && planShown ? (inlinePreview ? <PlanPanel chatId={session.id}/> :
          <Dialog open sheet title={tr('Plan')} onClose={() => closeTab(planTabId)}><PlanPanel chatId={session.id}/></Dialog>) : null}
        {!modelSheet && browserShown && browserView ? <LiveBrowserPanel view={browserView} inline={inlinePreview} onOpenHtmlPreview={openPreview} onClose={() => closeTab(liveBrowserId)}/> : null}
        {documentPanel}
        {performancePanel}
        {resizeHandle}
      </div>
      <BranchChatDialog request={branchRequest} onClose={() => setBranchRequest(null)}/>
    </>);
}
interface SlashCommand {
    id: string;
    label: string;
    hint: string;
    icon: IconName;
    run: () => void;
}
function BranchChatDialog({ request, onClose }: { request: { messageId: string; initialTitle: string } | null; onClose: () => void }) {
    const [title, setTitle] = useState('');
    const ime = useImeKeys();
    useEffect(() => {
        if (request)
            setTitle(request.initialTitle);
    }, [request]);
    const commit = () => {
        if (!request || !title.trim()) return;
        branchFrom(request.messageId, title);
        onClose();
    };
    return (<Dialog open={!!request} compact title={tr("Branch from here")} onClose={onClose} actions={<><Btn onClick={onClose}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={!title.trim()} onClick={commit}>{tr("New chat")}</Btn></>}><label className="input-field" htmlFor="branch-chat-name"><span>{tr("Chat name")}</span><input className="st-input" id="branch-chat-name" value={title} autoFocus onFocus={e => e.currentTarget.select()} onChange={e => setTitle(e.target.value)} {...ime.events} onKeyDown={e => {
            if (ime.owns(e)) return;
            if (e.key === 'Enter' && title.trim()) {
                e.preventDefault();
                commit();
            }
        }}/></label></Dialog>);
}
function ModelRecovery({ compact = false }: { compact?: boolean }) {
    const remote = useStore(s => remoteReadiness(s.providers, s.remoteModel, s.providersLoading));
    const notice = useNative(n => noModelNotice(n, { remote, composer: compact })?.message);
    const stale = useNative(n => {
        const current = chatInstance(n);
        return !remote && current?.status === 'ready' && !instanceReady(current);
    });
    const retry = stale || remote === 'unknown';
    const recover = () => {
        if (remote === 'unknown') void refreshModelProviders();
        else if (remote) { setSettingsSection('Models'); go('settings'); }
        else if (stale) void refreshNative(true);
        else go('models');
    };
    const label = tr(retry ? 'Retry' : remote ? 'Manage API models' : compact ? 'Models' : 'Choose a model');
    if (!notice) return null;
    return compact ? <p className="xs muted composer__busy-hint" role="status">
        <Icon name="info" size={14}/>{tr(notice)}
        {remote !== 'checking' && <button type="button" className="composer__hint-action" onClick={recover}>{label}</button>}
    </p> : <>
        <p role="status">{tr(notice)}</p>
        {remote !== 'checking' && <Btn variant="primary" icon={retry ? 'refresh' : 'models'} onClick={recover}>{label}</Btn>}
    </>;
}
function ChatStart({ ready, drafting }: { ready: boolean; drafting: boolean }) {
    const greeting = useRef<HTMLElement>(null);
    useEffect(() => {
        const node = greeting.current;
        if (!node || document.hidden || node.closest('.composerwrap')?.querySelector('textarea')?.value ||
            getState().motion === 'reduced' || matchMedia('(prefers-reduced-motion: reduce), (max-height: 540px)').matches) return;
        node.dataset.greet = '';
    }, []);
    return <section ref={greeting} className="first-chat-start" aria-labelledby="chat-invitation"
        onAnimationEnd={e => { if (e.animationName === 'chat-greeting') delete e.currentTarget.dataset.greet; }}>
        <StrataCharacter size={54} happy/>
        <h2 id="chat-invitation" tabIndex={-1}>{tr("What are we working on?")}</h2>
        {ready && <p>{tr(drafting ? 'Your model is ready.' : 'Ask a question or edit an example.')}</p>}
    </section>;
}

function Starters({ onPick }: { onPick: (prompt: string) => void }) {
    function starter(icon: IconName, label: string, prompt: string) {
        return <button type="button" className="first-chat-starter" onClick={() => onPick(prompt)}>
            <Icon name={icon} size={17}/>{label}
        </button>;
    }
    return <div className="first-chat-starters">
        {starter('pencil', tr("Draft an email"), tr("Draft a short email asking my team for a project update by Friday. Keep it friendly and direct."))}
        {starter('thinking', tr("Explain a topic"), tr("Explain how a local language model works in plain language. Use one everyday example."))}
        {starter('layers', tr("Make a plan"), tr("Draft a four-step plan for our next release. List what needs a decision before work starts."))}
    </div>;
}

function useSlashCommands(open: boolean, clear: () => void, setDraft: (value: (draft: string) => string) => void, ensureChat: () => string, chatMode?: string): SlashCommand[] {
    const demo = useStore(s => s.library?.mode === 'simulated');
    if (!open) return [];
    const insert = (command: string) => setDraft(value => insertCommand(command, value));
    return [
        { id: 'time-skip', label: '/time-skip', hint: 'Try a change on a copy, check it, and keep it only if it is better', icon: 'branch', run: () => insert('/time-skip ') },
        { id: 'goal', label: '/goal', hint: 'Set a goal and let the assistant keep working until it is done', icon: 'bolt', run: () => { if (goalEngine()) { clear(); openGoals(ensureChat()); } else insert('/goal '); } },
        { id: 'plan', label: '/plan', hint: 'Have the assistant write a plan first; nothing runs until you approve it', icon: 'check', run: () => insert('/plan ') },
        { id: 'research', label: '/research', hint: 'Search the web, read the pages and answer with sources', icon: 'search', run: () => insert('/research ') },
        ...(chatMode === 'chat' ? [] : [{ id: 'compact', label: '/compact', hint: 'Summarize the older messages so the chat is faster and has room again', icon: 'layers' as const, run: () => { clear(); void sendMessage('/compact'); } }]),
        { id: 'loop', label: '/loop', hint: 'Repeat a message every few minutes while this chat is open', icon: 'refresh', run: () => insert('/loop 10m ') },
        { id: 'website', label: '/website', hint: 'Open a website in the preview sidebar', icon: 'link', run: () => { clear(); window.dispatchEvent(new Event('strata:open-website')); } },
        { id: 'preview', label: '/preview', hint: 'Open a local file in the preview sidebar', icon: 'file', run: () => { clear(); window.dispatchEvent(new Event('strata:open-preview')); } },
        { id: 'pause-for-update', label: '/pause-for-update', hint: 'Save progress and pause all agents for an update', icon: 'stop', run: () => { clear(); void pauseForUpdate(); } },
        { id: 'resume-agents', label: '/resume-agents', hint: 'Let the paused agents work again', icon: 'refresh', run: () => { clear(); void resumeAfterUpdate(); } },
        ...(demo ? [{ id: 'subagents', label: '/subagents', hint: 'Preview subagent statistics', icon: 'experts' as const, run: () => { clear(); createSubagentExample(); } }] : []),
        ...getSlashCommands().map(command => ({ ...command, run: () => { clear(); command.run(); } }))
    ];
}
function SlashMenu({ query, matches, cursor, onPick, onHover, onDismiss }: {
    query: string;
    matches: SlashCommand[];
    cursor: number;
    onPick: (c: SlashCommand) => void;
    onHover: (i: number) => void;
    onDismiss: () => void;
}) {
    const selected = useRef<HTMLButtonElement>(null);
    useLayoutEffect(() => {
        selected.current?.scrollIntoView({ block: 'nearest', behavior: 'instant' });
    }, [cursor, query]);
    return <div className="slashmenu">
        <div className="slashmenu__label">
            {tr("Commands")}
            <IconBtn name="x" size={14} title={tr("Dismiss")} onClick={onDismiss}/>
        </div>
        {!matches.length ? <div className="slashmenu__empty small muted" role="status">
            <Icon name="search" size={18}/><span>{tr("No command matches \u201C/")}{query}”</span>
        </div> : <div className="slashmenu__list" id="chat-commands" role="listbox" aria-label={tr("Commands")}>
            {matches.map((c, i) => <button key={c.id} id={`chat-command-${i}`} ref={i === cursor ? selected : null} type="button" role="option"
                aria-selected={i === cursor} tabIndex={-1} className="slashmenu__item" data-active={i === cursor}
                onMouseMove={() => { if (i !== cursor) onHover(i); }} onMouseDown={e => e.preventDefault()} onClick={() => onPick(c)}>
                <Icon name={c.icon} size={16}/>
                <span className="slashmenu__name" dir="ltr">{tr(c.label)}</span>
                <span className="slashmenu__hint">{tr(c.hint)}</span>
                {i === cursor && <kbd aria-hidden="true">↵</kbd>}
            </button>)}
        </div>}
    </div>;
}
const NO_PARKED: WaitingInput[] = [];
/** A view that moves under the pointer loses the selection. */
function readerHasSelection(scroller: HTMLElement): boolean {
    const sel = window.getSelection();
    return !!sel && !sel.isCollapsed && !!sel.anchorNode && scroller.contains(sel.anchorNode) && sel.toString().trim().length > 0;
}
const NO_QUOTES: Quote[] = [];
export function cleanQuotePreview(raw: string): string {
    return raw
        .split('\n')
        .filter(line => !/^\s*(?:`{3,}|~{3,})/.test(line))
        .filter(line => !/^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(line))
        .filter(line => !/^\s*(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/.test(line))
        .map(line => line
            .replace(/^\s*\|\s*|\s*\|\s*$/g, '')
            .replace(/\s*\|\s*/g, ' · ')
            .replace(/^\s*(?:#{1,6}\s+|>\s?|[-*+]\s+)/, ''))
        .join(' ')
        .replace(/!\[([^\]]*)\]\([^\s)]+\)/g, '$1')
        .replace(/\[([^\]]+)\]\([^\s)]+\)/g, '$1')
        .replace(/`+([^`]+)`+/g, '$1')
        .replace(/\*\*([^*]+)\*\*/g, '$1')
        .replace(/__([^_]+)__/g, '$1')
        .replace(/~~([^~]+)~~/g, '$1')
        .replace(/\*([^*\s][^*\n]*?[^*\s]|[^*\s])\*/g, '$1')
        .replace(/\s+/g, ' ')
        .trim();
}
/** The message that goes out: the quoted passages in their fixed form, then the person's words. A command such as /plan goes out as typed. */
function quotedMessage(quotes: readonly Quote[], text: string, numbered = false): string {
    if (!quotes.length || text.startsWith('/')) return text;
    if (!numbered) return composeQuoted(quotes.map(q => q.text), text);
    // Two or more are numbered and say who wrote them; where each came from is kept with the sent message.
    const out = composeNumbered(quotes, text);
    rememberQuoteSources(out.text, out.sources);
    return out.text;
}
interface ComposerHandle {
    ensureChat(): string;
    key: string;
    clearAttachments(): void;
    setDraft(value: string): void;
    getDraft(): string;
    revision(): number;
}
interface ComposerAttachment {
    id: string;
    name: string;
    kind: 'text' | 'pdf';
    size?: number;
    original?: string;
    content?: string;
}
// Only retain a fallback when the per-window store refuses a write.
const unsavedWindowDrafts = new Map<string, string>();
function readSavedDraft(key: string) {
    if (unsavedWindowDrafts.has(key)) return unsavedWindowDrafts.get(key)!;
    try {
        const saved = sessionStorage.getItem(key);
        if (saved && !saved.trim()) {
            sessionStorage.removeItem(key);
            return '';
        }
        return saved ?? '';
    } catch { return ''; }
}

function saveDraft(key: string, value: string) {
    trackDraft(key, value);
    let previous: string | null | undefined;
    try {
        previous = unsavedWindowDrafts.get(key) ?? sessionStorage.getItem(key);
        if (value) sessionStorage.setItem(key, value);
        else sessionStorage.removeItem(key);
        unsavedWindowDrafts.delete(key);
    } catch {
        unsavedWindowDrafts.set(key, value);
        if (unsavedWindowDrafts.size > 24) unsavedWindowDrafts.delete(unsavedWindowDrafts.keys().next().value!);
    }
    return syncDraftToResume(key, value, previous);
}

function Composer({ blank, welcome, chooseFolder, composerRef, loaded, streaming, onSubmit, session, onPreview, textareaRef, }: {
    chooseFolder: () => Promise<unknown>;
    blank: boolean;
    welcome: boolean;
    composerRef: React.RefObject<ComposerHandle | null>;
    loaded: boolean;
    streaming: boolean;
    onSubmit: (rawDraft: string, actions: ComposerHandle, attachments?: ComposerAttachment[], accepted?: () => void) => unknown;
    session: Session | null;
    onPreview: (a: PreviewArtifact) => void;
    textareaRef: React.RefObject<HTMLTextAreaElement | null>;
}) {
    const workspace = useStore(s => session ? null : s.activeWorkspace);
    const draftKey = session ? 'strata.chat-draft.' + session.id : newDraftKey(workspace);
    const [blocked, setBlocked] = useState(false);
    const [draft, setDraftState] = useState(() => readSavedDraft(draftKey));
    const draftRef = useRef(draft);
    const editRevision = useMemo(() => ({ current: 0 }), [draftKey]);
    draftRef.current = draft;
    const fileInput = useRef<HTMLInputElement>(null);
    const { files: attachedFiles, missing } = useDraftFiles(session?.id);
    const reading = attachedFiles.some(file => file.state !== 'ready');
    const [recoveryWarning, setRecoveryWarning] = useState('');
    const writer = useMemo(() => draftWriter(value => {
        const saved = saveDraft(draftKey, value);
        setRecoveryWarning(saved || !value ? '' : draftKey);
    }), [draftKey]);
    const resizeFrame = useRef(0);
    const scheduleResize = useCallback(() => {
        const el = textareaRef.current;
        if (!el) return;
        const cap = composerCap(window.innerHeight);
        if (typeof CSS !== 'undefined' && typeof CSS.supports === 'function' && CSS.supports('field-sizing', 'content')) {
            el.style.maxHeight = `${cap}px`;
            return;
        }
        if (resizeFrame.current) cancelAnimationFrame(resizeFrame.current);
        resizeFrame.current = requestAnimationFrame(() => {
            resizeFrame.current = 0;
            const target = textareaRef.current;
            if (!target) return;
            const nextCap = composerCap(window.innerHeight);
            // At fractional zoom, WebKit can report 1px of overflow even when the text fits.
            if (target.scrollHeight > target.clientHeight + 1) {
                target.style.height = `${Math.min(nextCap, target.scrollHeight)}px`;
                return;
            }
            const prev = target.style.height;
            target.style.height = 'auto';
            const next = `${Math.min(nextCap, target.scrollHeight)}px`;
            target.style.height = prev === next ? prev : next;
        });
    }, [textareaRef]);
    useLayoutEffect(() => {
        if (session?.id) checkExpiredDraft(session.id);
        draftRef.current = readSavedDraft(draftKey);
        trackDraft(draftKey, draftRef.current);
        setDraftState(draftRef.current);
        setRecoveryWarning(draftRef.current && readUiResume()?.drafts[draftKey] !== draftRef.current ? draftKey : '');
        setFileError('');
        setSlashOpen(false);
        scheduleResize();
        const hidden = () => { if (document.hidden) writer.flush(); };
        window.addEventListener('strata:flush-draft', writer.flush);
        window.addEventListener('pagehide', writer.flush);
        document.addEventListener('visibilitychange', hidden);
        return () => {
            writer.flush();
            window.removeEventListener('strata:flush-draft', writer.flush);
            window.removeEventListener('pagehide', writer.flush);
            document.removeEventListener('visibilitychange', hidden);
            if (resizeFrame.current) {
                cancelAnimationFrame(resizeFrame.current);
                resizeFrame.current = 0;
            }
        };
    }, [draftKey, scheduleResize, writer]);
    const unassigned = !session && !!draft;
    useLayoutEffect(() => {
        if (unassigned && draftRef.current) markDraftEntry(draftKey);
    }, [unassigned, draftKey]);
    useEffect(() => {
        window.addEventListener('resize', scheduleResize);
        return () => window.removeEventListener('resize', scheduleResize);
    }, [scheduleResize]);
    const setDraft = useCallback((input: string | ((draft: string) => string)) => {
        const value = typeof input === 'function' ? input(draftRef.current) : input;
        setBlocked(false);
        editRevision.current++;
        draftRef.current = value;
        trackDraft(draftKey, value);
        setDraftState(value);
        writer.write(value);
        scheduleResize();
    }, [writer, scheduleResize, draftKey]);
    // Files and permission changes need a real owner, even on the first screen.
    // Move the draft before starting work, never after a picker or upload resolves.
    const ensureChat = useCallback(() => {
        if (session?.id) return session.id;
        const id = newSession().id;
        saveDraft(`strata.chat-draft.${id}`, draftRef.current);
        moveChatJob(draftKey, `strata.chat-draft.${id}`);
        writer.write('');
        go('chat', id);
        return id;
    }, [session?.id, writer, draftKey]);
    const actions = useMemo<ComposerHandle>(() => ({
        key: draftKey,
        ensureChat,
        setDraft,
        getDraft: () => draftRef.current,
        revision: () => editRevision.current,
        clearAttachments: () => { if (session) clearDraftFiles(session.id); },
    }), [draftKey, setDraft, ensureChat, session?.id]);
    useLayoutEffect(() => {
        composerRef.current = actions;
        return () => { if (composerRef.current === actions) composerRef.current = null; };
    }, [composerRef, actions]);
    // A Back/Forward event or delayed picker may outlive this editor. Never
    // attribute its text or files to the session taking its place.
    function ownsInput() {
        const state = getState();
        if (state.openingChat || composerRef.current !== actions || (session?.id ?? null) !== state.activeSession) return false;
        if (!session && workspace !== state.activeWorkspace) return false;
        const hash = window.location.hash;
        return !hash.startsWith('#/chat/') || hash.split('?', 1)[0] === '#/chat/' + session?.id;
    }
    const clearDraft = useCallback(() => setDraft(''), [setDraft]);
    async function handleSend(allowMissing = false) {
        if (!ownsInput()) return;
        // A restored draft has text but no browser file handles. Require a deliberate choice.
        if (draftFiles(session?.id).missing && (!allowMissing || streaming)) {
            wrapRef.current?.querySelector<HTMLButtonElement>('.draft-files__reattach')?.focus();
            return;
        }
        textareaRef.current?.focus({ preventScroll: true });
        if (!streaming && !awaitingQuestion && !canChat && !isTimeSkip &&
            !['/pause-for-update', '/resume-agents'].includes(draftRef.current.trim())) {
            setBlocked(true);
            return;
        }
        // "/goal pause" is for the goal that runs: the files in the box stay there for the next message.
        if (streaming && isGoalCommand(draftRef.current)) { writer.flush(); onSubmit(draftRef.current, actions); return; }
        let { files } = draftFiles(session?.id);
        if (files.some(f => f.state !== 'ready')) {
            pushToast('info', tr('Wait for your files to finish or remove them to send now.'));
            return;
        }
        // The names of PDFs count from the chat folder: in another project the same name is another document.
        const moved = files.find(f => f.kind === 'pdf' && f.folder !== folderOf(session?.id)?.path);
        if (moved) {
            pushToast('warn', tr('The project folder changed'), tr('Remove and reattach {0} in this folder before sending.', [moved.name]));
            return;
        }
        // Steer and Queue carry plain text, so wait for a normal attachment turn.
        if (streaming && files.some(f => f.kind === 'pdf')) {
            pushToast('info', tr('Wait for this reply before sending documents.'));
            return;
        }
        if (session && files.some(f => f.kind === 'pdf')) {
            if (awaitingQuestion) { onSubmit(draftRef.current, actions); return; }
            if (!canChat || disputed || getState().connection !== 'live') {
                pushToast('info', tr('Wait until the chat is ready before sending files.'));
                return;
            }
            const id = session.id, text = draftRef.current, folder = folderOf(id)?.path;
            const instanceId = chatInstance(nativeState())?.id, legacy = getState().library?.loaded;
            const before = effectiveFolder(id), revision = actions.revision();
            const current = () => composerRef.current === actions && getState().activeSession === id && !getState().openingChat &&
                (!before || effectiveFolder(id) === before) &&
                !getState().streaming && getState().connection === 'live' && !getState().agentAsks[id]?.length &&
                (remotePick || (chatInstance(nativeState())?.id === instanceId && getState().library?.loaded === legacy)) &&
                actions.revision() === revision && draftRef.current === text && pendingChatPhotos(id) === photos && folderOf(id)?.path === folder &&
                getState().remoteModel === remotePick && (getState().quotes[id] ?? NO_QUOTES) === quoteList;
            setFileError('');
            try {
                // The first upload needs a saved chat, also when Send was faster than the save of the workspace.
                const saved = await flushSessions();
                if (saved.failed.some(f => f.id === id) || !await loadFolder(id) || !effectiveFolder(id)) {
                    if (composerRef.current === actions) setFileError(tr('Could not confirm the project folder. Check the folder and try again.'));
                    return;
                }
                if (!current() || !await prepareDraftPdfs(id, files, current)) {
                    if (composerRef.current === actions) pushToast('info', tr('The draft changed. Review it before sending.'));
                    return;
                }
            } catch (error) {
                if (composerRef.current === actions && error instanceof Error) setFileError(error.message);
                return;
            }
            files = draftFiles(id).files;
        }
        const ready: ComposerAttachment[] = [];
        for (const { id, name, size, kind, content, original } of files)
            if (kind !== 'photo') ready.push({ id, name, size, kind, content, original });
        // Send can be faster than the wait of the typing. The draft is kept until the message is saved.
        writer.flush();
        onSubmit(draftRef.current, actions, ready);
    }
    const photos = useChatPhotos(session?.id), nativeReady = useNative(n => {
        const selected = chatInstance(n);
        return !!selected && instanceReady(selected);
    });
    const defaultMode = useStore(s => s.chatDefaults.mode);
    const chatMode = session?.preferences?.mode ?? defaultMode;
    const remotePick = useStore(s => s.remoteModel), remoteProviders = useStore(s => s.providers);
    const connection = chosenRemote(remoteProviders, remotePick);
    const canChat = hasModelToChat({ remote: connection, localLoaded: loaded, nativeReady, remoteSelected: !!remotePick });
    const remoteSelected = !!remotePick, isTimeSkip = timeSkipPrompt(draft) !== null;
    const whileBusy = useStore(s => s.whileBusy), parkedList = useStore(s => (session ? s.parked[session.id] : undefined)) ?? NO_PARKED;
    const parked = (m: WaitingInput) => parkedList.some(p => p.id === m.id);
    const inHost = useQueue(session?.id);      // these have rows of their own, and only the host gives them back: else it sends them a second time
    const waiting = (session?.waitingInputs ?? NO_PARKED).filter(m => !inHost.some(q => q.id === m.id) && (!streaming || parked(m) || parkedHere(session!.id, m)));
    function restoreWaiting(input: WaitingInput) {
        if (!session || session.id !== getState().activeSession || getState().openingChat) return;
        if (!getState().sessions.find(s => s.id === session.id)?.waitingInputs?.some(m => m.id === input.id)) return;
        if (parked(input) && !takeParked(session.id, getState().parked[session.id]?.findIndex(m => m.id === input.id) ?? -1)) return;
        setDraft(value => value ? input.text + '\n' + value : input.text);
        writer.flush();
        // With a full store the saved copy stays: the text in the box is not enough.
        if (readSavedDraft(draftKey) === draftRef.current) forgetWaitingInput(session.id, input.id);
        textareaRef.current?.focus();
    }
    const back = waiting.find(m => m.back);
    useEffect(() => { if (back && !draftRef.current.trim()) restoreWaiting(back); }, [back?.id]);
    const quoteList = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
    const disputed = useStore(s => !!session && s.sessionSave?.reason === 'conflict' && s.sessionSave.failedIds.includes(session.id));
    const currentReply = session?.messages.at(-1);
    const awaitingQuestion = useStore(s => !!(session && s.agentAsks[session.id]?.length));
    const [cursor, setCursor] = useState(0);
    const [fileError, setFileError] = useState('');
    const [stopping, setStopping] = useState(false);
    const timeSkipId = currentReply?.timeSkipId;
    const stopTarget = timeSkipId ? session?.timeSkips?.find(run => run.id === timeSkipId)?.job?.id : currentReply?.requestId;
    useEffect(() => { setStopping(false); }, [streaming, draftKey, stopTarget]);
    function stopVisibleReply() {
        if (!session || !stopTarget || !ownsInput()) return;
        textareaRef.current?.focus({ preventScroll: true });
        if (timeSkipId) {
            setStopping(true);
            void stopTimeSkip(session.id, timeSkipId, stopTarget).finally(() => setStopping(false));
        } else if (stopStreaming(session.id, stopTarget)) setStopping(true);
    }
    const [slashOpen, setSlashOpen] = useState(false);
    const [slashDismissed, setSlashDismissed] = useState(false);
    const slashHostRef = useRef<HTMLDivElement>(null);
    const ime = useRef(createImeGuard());
    const slashQuery = slashDismissed ? null : slashOpen ? '' : draft.startsWith('/') && !/\s/.test(draft) ? draft.slice(1) : null;
    // A command that runs at once clears only the "/..." typed to find it, never a message that was being written when the menu was opened with its button.
    const commands = useSlashCommands(slashQuery !== null, () => { if (/^\/\S*$/.test(draft)) clearDraft(); }, setDraft, ensureChat, chatMode);
    const matches = slashQuery === null ? [] : commands.filter(c =>
        (c.label !== '/setup' || slashQuery.toLowerCase() === 'setup') && c.label.slice(1).startsWith(slashQuery.toLowerCase()));
    useEffect(() => { setSlashDismissed(false); }, [draft, session?.id]);
    useEffect(() => {
        if (slashQuery === null) return;
        const outside = (event: PointerEvent) => {
            if (slashHostRef.current?.contains(event.target as Node) || event.target === textareaRef.current) return;
            setSlashOpen(false);
            setSlashDismissed(true);
        };
        document.addEventListener('pointerdown', outside);
        return () => document.removeEventListener('pointerdown', outside);
    }, [slashQuery, textareaRef]);
    useLayoutEffect(() => { setCursor(0); }, [slashQuery]);
    const selected = Math.min(cursor, Math.max(0, matches.length - 1));
    function dismissCommands() {
        textareaRef.current?.focus({ preventScroll: true });
        setSlashOpen(false);
        setSlashDismissed(true);
    }
    const wrapRef = useRef<HTMLDivElement>(null);
    useLayoutEffect(() => {
        // A blank chat centers the editor in a wrapper of full height: that must never become the bottom inset for the first message.
        const el = blank ? wrapRef.current?.querySelector<HTMLElement>('.st-composer') : wrapRef.current;
        const host = el?.closest<HTMLElement>('.chatcol');
        if (!el || !host || typeof ResizeObserver === 'undefined') return undefined;
        const syncClearance = () => {
            const wrapBox = el.getBoundingClientRect();
            const scale = el.offsetWidth > 0 && wrapBox.width > 0 ? wrapBox.width / el.offsetWidth : 1;
            const h = Math.ceil(wrapBox.height / scale);
            if (h > 0)
                host.style.setProperty('--st-composer-clearance', `${h + 28}px`);
        };
        syncClearance();
        const ro = new ResizeObserver(syncClearance);
        ro.observe(el);
        return () => ro.disconnect();
    }, [blank]);
    useEffect(() => { setBlocked(false); }, [draftKey, canChat]);
    const drafting = !!draft || photos.length > 0 || attachedFiles.length > 0;
    const hint = showNoModelHint({ streaming, canChat, remoteSelected, hasText: !!draft.trim(),
        hasPhotos: photos.length > 0 || attachedFiles.length > 0, bareSlash: draft.trim() === '/', isTimeSkip });
    return (<div className="composerwrap" data-start={blank || undefined} ref={wrapRef}>
      <div className="composer">
        <div className="composer__inner">
          {blank && <ChatStart ready={canChat} drafting={drafting}/>}
          <div className="composer__context">
            <ApprovalDock sessionId={session?.id} onDecision={() => textareaRef.current?.focus({ preventScroll: true })}/>
            {fileError ? <ErrorNotice message={fileError} onDismiss={() => { setFileError(''); textareaRef.current?.focus(); }}/> : null}
            {chatMode !== 'chat' ? <FolderChip onlyMissing onPick={chooseFolder} chatId={session?.id} disabled={streaming} hasMessages={(session?.messages.length ?? 0) > 0}/> : null}
            {!!draft && (draft.length > MAX_DRAFT_LENGTH || recoveryWarning === draftKey) &&
              <div className="chat-dispute" role="status"><Icon name="warning" size={15}/><span>{tr(draft.length > MAX_DRAFT_LENGTH
                ? 'This draft is too long to restore. Shorten it or copy it before closing.'
                : 'Draft recovery is unavailable. Copy your message before closing.')}</span></div>}
            {disputed && session && <div className="chat-dispute" role="status"><Icon name="branch" size={15}/><span>{tr('Another version is available')}</span>
              <Btn size="sm" onClick={() => reviewChat(session.id)}>{tr('Compare versions')}</Btn></div>}
            <PlanDock chatId={session?.id}/>
            <GoalBar chatId={session?.id}/>
            <GoalSheet chatId={session?.id} mode={chatMode} start={(line, accepted) => onSubmit(line, actions, undefined, accepted)}/>
            {quoteList.length ? <div className="quotes">{quoteList.map(q => <div className="quote" key={q.id}><button type="button" className="quote__body" title={tr("Go to the quoted message")} onClick={() => jumpToMessage(q.messageId)}><span className="xs muted">{tr(q.role === 'user' ? "Quoting you" : "Quoting the assistant")}</span><span className="quote__text">{cleanQuotePreview(q.text) || q.text}</span></button><IconBtn name="x" size={14} title={tr("Remove this quote")} onClick={() => removeQuote(session!.id, q.id)}/></div>)}</div> : null}
            {waiting.length > 0 && <div className="parked" role="status">{waiting.map(m =>
              <div className="parked__item" key={m.id}>
                <span className="xs muted">{tr(m.uncertain ? 'Delivery unconfirmed' : parked(m) ? 'Waiting to send' : 'Unsent')}</span>
                <span className="parked__text" title={m.text}>{m.text}</span>
                {parked(m)
                  ? <IconBtn name="x" size={14} title={tr('Take back')} onClick={() => restoreWaiting(m)}/>
                  : <Btn size="sm" onClick={() => restoreWaiting(m)}>{tr('Restore draft')}</Btn>}
              </div>)}</div>}
          </div>
          {welcome ? <Suspense fallback={<div className="chat-welcome">
            <p role="status">{tr('Checking your models…')}</p>
            {blank && <div className="welcome-model welcome-model--checking" aria-hidden="true"/>}
          </div>}>
            <ChatWelcome key={draftKey} owner={draftKey} compact={!blank}/>
          </Suspense> : !canChat && !streaming && <ModelRecovery compact/>}
          <div className="st-composer" data-awaiting-answer={awaitingQuestion || undefined} data-drafting={!!draft || undefined}>
          {session && <DraftAttachments key={session.id} owner={session.id} onPreview={onPreview} textarea={textareaRef} streaming={streaming}
            onReattach={() => { if (ownsInput()) fileInput.current?.click(); }} onSendWithout={() => void handleSend(true)}
            hasSelection={!!(photos.length || attachedFiles.length)}
            canSendWithout={!awaitingQuestion && !disputed && canChat && draft.trim() !== '/' && !!(draft.trim() || photos.length || attachedFiles.length)}/>}
          {photos.length ? <ChatPhotos key={session?.id} photos={photos} onRemove={id => { removeChatPhoto(id, session?.id); if (session) rememberDraftCount(session.id); }}/> : null}
          <textarea key={draftKey} data-chat-owner={session?.id} ref={textareaRef} rows={1} value={draft} disabled={awaitingQuestion} aria-label={tr("Message Strata")}
          aria-describedby={missing ? 'missing-files-status' : welcome ? 'welcome-status' : undefined}
          aria-autocomplete={matches.length ? 'list' : undefined} aria-controls={matches.length ? 'chat-commands' : undefined}
          aria-activedescendant={matches.length ? `chat-command-${selected}` : undefined}
          placeholder={tr(awaitingQuestion ? 'Answer the question above to continue…' : canChat ? 'Message Strata…' : 'You can write your question now…')} onFocus={() => setSlashDismissed(false)} onBlur={() => { ime.current.reset(); if (draftRef.current && !draftRef.current.trim()) setDraft(''); }} onCompositionStart={() => ime.current.compositionStart()} onCompositionEnd={(e) => ime.current.compositionEnd(e.timeStamp)} onPaste={(e) => {
            if (!ownsInput()) { e.preventDefault(); return; }
            // A picture on the clipboard (a screenshot, a copied image) is attached like a dropped file; text pastes as usual.
            const files = pastedFiles(e.clipboardData);
            if (!files.length) return;
            e.preventDefault();
            window.dispatchEvent(new CustomEvent(DROP_EVENT, { detail: files }));
        }} onChange={(e) => {
            if (!ownsInput()) return;
            const value = e.target.value;
            setSlashOpen(false);
            setSlashDismissed(false);
            setDraft(value);
        }} onKeyDown={(e) => {
            // A key that belongs to the IME (the Enter that commits a conversion, in the order each engine delivers it) is not ours.
            if (ime.current.keyDown({ key: e.key, isComposing: e.nativeEvent.isComposing, keyCode: e.nativeEvent.keyCode }, e.timeStamp))
                return;
            // The command menu owns the keyboard while it is open.
            if (slashQuery !== null && e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                dismissCommands();
                return;
            }
            if (slashQuery !== null && matches.length) {
                const step = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0;
                if (step) {
                    e.preventDefault();
                    setCursor((c) => (c + step + matches.length) % matches.length);
                    return;
                }
                if (e.key === 'Enter' || e.key === 'Tab') {
                    e.preventDefault();
                    dismissCommands();
                    matches[selected].run();
                    return;
                }
            }
            if (composerSends(e)) {
                e.preventDefault();
                handleSend();
            }
        }}/>
          <div className="st-composer__bar">
            <ComposerControls key={draftKey} fileInput={fileInput} preparing={blank && welcome} chooseFolder={chooseFolder} draft={draft} onDraft={setDraft} session={session} ensureChat={ensureChat}
                onPreview={onPreview} streaming={streaming} reading={reading} onError={setFileError}
                onSlash={() => { setSlashDismissed(false); setSlashOpen(true); requestAnimationFrame(() => textareaRef.current?.focus()); }}/>
            {streaming ? <>
              {whileBusy !== 'wait' && !photos.length && !attachedFiles.length && !!draft.trim() &&
                <button type="button" className="composer-send composer-followup" disabled={reading} onClick={() => void handleSend()}>
                  <Icon name={whileBusy === 'queue' ? 'clock' : 'send'} size={15}/>{tr(whileBusy === 'queue' ? 'Queue' : 'Steer')}
                </button>}
              <button key={draftKey + '/' + stopTarget} type="button" className="composer-stop" aria-busy={stopping || undefined}
                disabled={stopping || !stopTarget} aria-label={tr(stopping ? 'Stopping…' : 'Stop')} title={tr(stopping ? 'Stopping…' : 'Stop')}
                onClick={stopVisibleReply}><Icon name={stopping ? 'clock' : 'stop'} size={15}/></button>
            </> : (blank || (!!draft.trim() && draft.trim() !== '/') || photos.length > 0 || attachedFiles.length > 0) ? <button type="button" className="composer-send" aria-label={tr("Send")} title={tr(reading ? "Reading files…" : "Send")} disabled={reading || modelBlocksSend({ canChat, remoteSelected, isTimeSkip }) || (!draft.trim() && !photos.length && !attachedFiles.length) || draft.trim() === '/'} onClick={() => void handleSend()}><Icon name={reading ? 'clock' : 'arrow-up'} size={17}/></button> : null}
          </div>
        </div>
        {streaming && (photos.length > 0 || attachedFiles.length > 0 || !!draft.trim()) &&
          <p className="xs muted composer__busy-hint" role="status">{tr(photos.length ? 'Wait for this reply before sending pictures.' : attachedFiles.length ? 'Wait for this reply before sending documents.'
            : whileBusy === 'wait' ? "Your draft stays here until you send it after this reply."
            : whileBusy === 'queue' ? "Enter queues this for the next step or after this reply." : "Enter sends it at the next step, or after the answer if needed.")}</p>}
        {blocked && hint && <p className="composer-blocked" role="status">{tr('Your draft is here. Send it when the model is ready.')}</p>}
        {blank && welcome && <ModelLinks/>}
        {blank && canChat && !drafting && <Starters onPick={prompt => {
            if (draftRef.current || composerRef.current !== actions) return;
            setDraft(prompt);
            textareaRef.current?.focus({ preventScroll: true });
        }}/>}
        </div>
      </div>
      {/* Outside the glass of the composer: glass over glass blurs twice, costs double and looks muddy. The host repeats the composer's padding, so that the menu keeps its column. */}
      <div id="composer-dictation-slot" className="composer-dictation-slot"/>
      {slashQuery !== null ? <div className="slashmenu-host" ref={slashHostRef}>
          <SlashMenu query={slashQuery} matches={matches} cursor={selected} onHover={setCursor} onDismiss={dismissCommands} onPick={(c) => {
                dismissCommands();
                c.run();
            }}/>
        </div> : null}
    </div>);
}
const Message = memo(MessageView);
function MessageView({ message, branchDisabled, onReviewDraft, planApproval, retrySummary, isLast, onInspect, inspecting, onFiles, onEditPrompt, onPreview, onClosePreview, onOpenLink, onOpenFile, onOpenFolder, onRequestBranch, onOpenTimeSkip, onQuote, timeSkipRun, }: {
    message: ChatMessage;
    branchDisabled: boolean;
    onReviewDraft: (text: string) => void;
    planApproval: boolean;
    retrySummary: boolean;
    onInspect: (id: string, trigger: HTMLButtonElement) => void;
    inspecting: boolean;
    onFiles: () => void;
    isLast: boolean;
    onEditPrompt: () => void;
    onPreview: (a: PreviewArtifact) => void;
    onClosePreview: (id: string) => void;
    onOpenLink: (url: string) => void;
    onOpenFile: (filePath: string, fileName: string, messageText?: string) => void;
    onOpenFolder: (filePath: string, dirPath: string) => void;
    onRequestBranch: (messageId: string) => void;
    onOpenTimeSkip: (id: string) => void;
    onQuote: (text: string, messageId: string, role: 'user' | 'assistant') => void;
    timeSkipRun?: TimeSkipRun;
}) {
    const timeSkipDone = !!timeSkipRun?.completedAt, timeSkipReal = !!timeSkipRun?.job;
    const language = useStore(s => s.language);   // memo(): a change of the language changes no prop
    const m = inWords(message);
    const streaming = useStore(s => s.streaming);
    const activeSession = useStore(s => s.activeSession), sessionId = activeSession ?? '';
    const chatMode = useStore(s => s.sessions.find(x => x.id === s.activeSession)?.preferences?.mode ?? s.chatDefaults.mode);
    const hostLive = useStore(s => s.connection !== 'offline');
    const hideFailedTools = useStore(s => s.hideFailedTools);
    const liveStatus = useLiveStatus(m.role === 'assistant' && m.streaming ? activeSession : null, m.requestId);
    // The plan card stands in place of the closing text, which is the plan in prose.
    const storedPlan = usePlanQuiet(m.planId ? activeSession : null);
    const waiting = useStore(s => !!(m.streaming && activeSession && s.agentAsks[activeSession]?.length)) ||
        !!m.tools?.some(t => t.state === 'proposed');
    const planCard = !!m.planId && storedPlan?.id === m.planId;
    // With activity lines a reply is drawn piece by piece in the order it came.
    const grouped = !!m.blocks?.some(b => b.kind === 'group');
    const workLog = useMemo(() => (m.role === 'assistant' && m.activity?.length ? summarizeWorkLog(m.activity, !!m.streaming) : null), [m.role, m.activity, m.streaming]);
    const sources = useMemo(() => m.streaming || m.role !== 'assistant' ? null : webSummary(m.content, m.tools), [m.streaming, m.role, m.content, m.tools]);
    const stageSummary = useMemo(() => (m.role === 'assistant' ? deriveStages(m.tools, !!m.streaming, !!m.stopped) : null), [m.role, m.tools, m.streaming, m.stopped, language]);
    const [sentTime, setSentTime] = useState(() => relTime(m.at));
    const retryLabel = retrySummary ? 'Retry summary' : 'Retry in new chat';
    const sentQuote = m.role === 'user' ? parseQuoted(m.content) : null;
    // A whole file may stand in front of the words of the person: Copy, Quote, Markdown and a file link never show it.
    const displayText = visiblePrompt(m, sentQuote?.reply);
    const contentRef = useRef(m.content);
    contentRef.current = m.role === 'user' ? displayText : m.content;
    const handleOpenFile = useCallback((filePath: string, fileName: string) => onOpenFile(filePath, fileName, contentRef.current), [onOpenFile]);
    const links = { onOpenLink, imageSession: activeSession, onOpenFile: handleOpenFile, onOpenFolder };
    // Which numbered quotes still have their source message in the chat ('1' or '0' each): without it the label is no link.
    const quoteSourcesHere = useStore(s => m.quotes?.length ? m.quotes.map(q => s.sessions.find(x => x.id === activeSession)?.messages.some(y => y.id === q.messageId) ? '1' : '0').join('') : '');
    if (m.role === 'user') {
        const followUp = isLiveFollowUp(m);
        const promptNode = m.markdown ? <Markdown text={displayText} {...links}/> : <span className="st-bubble__text">{displayText}</span>;
        return (<div className={cx('st-msg st-msg--user', followUp && 'st-msg--follow-up')} data-plan-approval={planApproval || undefined} data-message-id={m.id} onMouseEnter={() => setSentTime(relTime(m.at))} onFocus={() => setSentTime(relTime(m.at))}>
        <div className="st-bubble">{planApproval && <Icon name="check" size={15}/>}{m.attachments?.length ? <SentAttachments message={m} sessionId={activeSession ?? undefined} onPreview={onPreview}/> : null}{m.photos?.length ? <ChatPhotos photos={m.photos}/> : null}{sentQuote ? <><SentQuotes quotes={sentQuote.quotes} numbered={sentQuote.numbered} sources={m.quotes} exists={id => { const i = m.quotes?.findIndex(q => q.messageId === id) ?? -1; return i >= 0 && quoteSourcesHere[i] === '1'; }}/>{planApproval ? promptNode : <CollapsiblePrompt text={displayText}>{promptNode}</CollapsiblePrompt>}</> : planApproval ? promptNode : <CollapsiblePrompt text={displayText}>{promptNode}</CollapsiblePrompt>}</div>
        <div className="st-msg__meta">
          <time dateTime={m.at} title={tr(new Date(m.at).toLocaleString(localeTag()))}>{followUp ? new Date(m.at).toLocaleTimeString(localeTag(), { timeStyle: 'medium' }) : tr(sentTime)}</time>
          <span className="st-msg__actions">
            {activeSession && !m.local && !planApproval && <WorkspaceRules sessionId={activeSession} prompt={displayText}/>}
            {displayText && <CopyBtn text={displayText} label="Message" title="Copy message"/>}
            <IconBtn name="refresh" title={tr("Rewind to here")} disabled={streaming} onClick={() => {
                const prompt = rewindTo(m.id);
                if (prompt !== null)
                    onEditPrompt();
            }}/>
            {displayText && <IconBtn name="quote" title={tr("Quote")} onClick={() => onQuote(displayText, m.id, 'user')}/>}
            <IconBtn name="branch" title={tr("Branch from here")} disabled={branchDisabled} onClick={() => onRequestBranch(m.id)}/>
          </span>
        </div>
      </div>);
    }
    if (planCard && (storedPlan?.state === 'running' || storedPlan?.state === 'paused') &&
        !m.error && !m.deliverables?.length && !m.reasoning && !m.artifacts?.length && !m.media?.length) return null;
    const recoverable = !!(m.interrupted || m.stopped);
    const toolRows = m.tools?.filter(t => t.state !== 'proposed' && (t.name !== 'todo_write' || t.state === 'error') && shownToolCard(t, grouped, hideFailedTools)) ?? [];
    const hasStage = !!stageSummary && !planCard && !m.timeSkipId;
    const outsideStageTool = (t: ToolCall) => !hasStage || (!!m.streaming && (t.state === 'denied' || !!t.background));
    // Partition grouped blocks between StageChecklist and the visible reply bubble (#12726, #12511, #12507):
    // keeps intermediate work folded while streaming, and ensures finished replies always render their
    // final text outside the collapsed checklist even when followed by a file sweep, tool group, or notice.
    const { stage: stagePriorBlocks, answer: stageAnswerBlocks } = grouped ? partitionStageBlocks(m, hasStage) : { stage: [], answer: [] };
    const split = hasStage && !grouped && m.finalTextAt && m.content.slice(m.finalTextAt).trim() ? m.finalTextAt : 0;
    const activeDraftTargets = m.streaming && m.drafts?.length
        ? new Set(m.drafts.map(d => (d.target ?? '').split(/[\\/]/).filter(Boolean).at(-1)?.toLowerCase()).filter(Boolean))
        : null;
    const visibleUngroupedBlocks = grouped && !planCard && !m.timeSkipId && !hasStage
        ? m.blocks!.filter(b => {
            if (!activeDraftTargets || b.kind !== 'group' || b.closed) return true;
            const liveLabel = (b.live?.label ?? b.line).toLowerCase();
            return ![...activeDraftTargets].some(name => name && liveLabel.includes(name));
        })
        : [];
    const answerText = m.streaming ? '' : visibleAnswer(m);
    const renderBlock = (b: NonNullable<ChatMessage['blocks']>[number], i: number) => b.kind === 'group'
        ? <ActivityLine key={b.id} group={b} sessionId={sessionId} onPreview={onPreview}/>
        : <Markdown key={i} incomplete={recoverable} text={b.text} {...links} previewId={`${m.id}-b${i}`} onPreview={onPreview} onClosePreview={onClosePreview}/>;
    const fallbackAnswerText = grouped && !planCard && !m.timeSkipId && hasStage && !m.streaming && stageAnswerBlocks.length === 0 ? answerText.trim() : '';
    const hasVisibleBlocks = grouped && !planCard && !m.timeSkipId && (hasStage ? (stageAnswerBlocks.length > 0 || !!fallbackAnswerText) : visibleUngroupedBlocks.length > 0);
    const hasVisibleMarkdown = !!m.content && !planCard && !grouped;
    const hasWorkLogRow = !stageSummary && !waiting && !m.reasoning && !!workLog && hasMeaningfulWorkSteps(workLog.steps);
    if (m.unsent && activeSession) return <UnsentMessage owner={activeSession} messageId={m.id} last={isLast} onReview={onReviewDraft}/>;
    const failedRemote = isLast && !m.planRun && m.error && m.errorCode === 'remote-unavailable' && m.failedRemote;
    const hasRecovery = !!m.error && isLast && (!!failedRemote || !!contextRecovery(m.errorCode, chatMode).onRetry);
    return (<div className="st-msg st-msg--assistant" data-message-id={m.id} data-last={isLast || undefined} data-streaming={m.streaming || undefined} data-error={m.error ? 'true' : undefined}>
      {activeSession && (m.memoriesUsed?.length || m.handoffLimits) ? <ContextDisclosure message={m} sessionId={activeSession}/> : null}
      {m.reasoning ? <ReasoningBlock message={m} workSteps={stageSummary ? undefined : workLog?.steps} hasStageChecklist={hasStage}/> : null}
      {hasStage &&
        <StageChecklist summary={stageSummary} streaming={!!m.streaming}
          startedAt={m.streaming ? (Date.parse(m.at) || undefined) : undefined}
          finishedDurationMs={!m.streaming ? (m.durationMs ?? workLog?.totalDurationMs) : undefined}>
          {stagePriorBlocks.length > 0 && stagePriorBlocks.map(({ block, index }) => renderBlock(block, index))}
          {split > 0 && <Markdown text={m.content.slice(0, split)} onOpenLink={onOpenLink} imageSession={activeSession}/>}
          {toolRows.filter(t => !outsideStageTool(t) && (t.state === 'error' || t.state === 'denied' || t.unsure || !!t.background || !!t.progress || !!t.mcpTask)).map(t => <ToolCard key={t.id} tool={t} sessionId={activeSession}/>)}
        </StageChecklist>}
      {toolRows.filter(outsideStageTool)
        .map(t => <ToolCard key={t.id} tool={t} sessionId={activeSession}/>)}

      {!(m.timeSkipId && timeSkipReal && !timeSkipDone) && (planCard || recoverable || !!m.error || hasWorkLogRow || hasVisibleBlocks || hasVisibleMarkdown || !!m.drafts?.length) ? <div className="st-bubble">
        {planCard ? <PlanCard chatId={activeSession} planId={m.planId!}/> : null}
        {recoverable && !failedRemote && <div className="chat-interrupted" role="status">
            <Icon name={m.stopped ? 'stop' : 'warning'} size={15}/>
            {tr(m.stopped ? (m.content ? 'Stopped · Partial answer' : 'Stopped before a reply') :
                (m.content ? 'Reply interrupted · Partial answer' : 'Reply interrupted'))}
            {!!m.tools?.some(t => t.live && (t.scope === 'write' || t.scope === 'shell' || t.scope === 'connected') && t.state === 'error') &&
              <span>{tr('Check what changed before repeating this work.')}</span>}
            {m.interrupted && m.error && <details><summary>{tr('Details')}</summary><p>{tr(m.error)}</p></details>}
        </div>}
        {m.error && m.planRun && !recoverable && <p className="small muted" role="status">{tr(m.error)}</p>}
        {m.error && !m.planRun && (failedRemote || !recoverable) && (failedRemote ? <RemoteFailure message={m}/> : isLast ? <ErrorNotice message={m.error} detail={m.errorDetail} {...contextRecovery(m.errorCode, chatMode)}/> :
            <ErrorNotice message={m.error} detail={m.errorDetail}/>)}
        {!stageSummary && !waiting && !m.reasoning && workLog && hasMeaningfulWorkSteps(workLog.steps) ? <details className="activity-history"><summary className="worklog-summary" data-live={m.streaming || undefined}><span className="worklog-summary__label">{tr('Work log')}</span>{workLog.totalDurationMs >= 500 ? <span className="worklog-summary__time">{formatStepDuration(workLog.totalDurationMs)}</span> : null}<Icon name="chevron" size={12} className="worklog-summary__chev"/><span className="worklog-summary__count">{tr(workLog.steps.length === 1 ? '1 step' : '{0} steps', [workLog.steps.length])}</span></summary><ol className="worklog-list">{workLog.steps.map(step => <li key={step.key} className="worklog-step" data-kind={step.kind} data-live={step.live || undefined}><span className="worklog-step__dot" aria-hidden="true"><Icon name={step.icon} size={12}/></span><span className="worklog-step__body"><span className="worklog-step__title">{stepWords(step)}</span>{step.badge ? <span className="worklog-step__badge">{tr(step.badge)}</span> : null}</span>{step.durationMs ? <span className="worklog-step__dur">{formatStepDuration(step.durationMs)}</span> : null}</li>)}</ol></details> : null}
        {grouped && !planCard && !m.timeSkipId && (hasStage
          ? (stageAnswerBlocks.length > 0
              ? stageAnswerBlocks.map(({ block, index }) => renderBlock(block, index))
              : fallbackAnswerText
                ? <Markdown incomplete={recoverable || !!m.error} text={answerText} {...links} previewId={m.id} onPreview={onPreview} onClosePreview={onClosePreview}/>
                : null)
          : visibleUngroupedBlocks.map(renderBlock))}
        {m.content && !planCard && !grouped ? <Markdown incomplete={recoverable || !!m.error} text={m.timeSkipId && !timeSkipReal ? hostLive ? tr('This was a sample run made while the app could not reach its host.') : timeSkipDone ? tr('The result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.') : tr('Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.') : split ? m.content.slice(split) : m.content} {...links} previewId={m.id} onPreview={onPreview} onClosePreview={onClosePreview}/> : null}
        {/* what the model is writing right now: name, growing size and (when not cycling multi-step tools) the last lines */}
        {m.streaming && m.drafts?.length && !planCard ? <DraftLines drafts={m.drafts} sessionId={sessionId} onPreview={onPreview} compact={hasStage || !!m.reasoning}/> : null}
        {/* the caret follows the text that is written; behind an activity line it would hang on a row of its own */}
        {m.streaming && !waiting && liveStatus?.phase === 'answering' && m.content && !m.drafts?.length && (!grouped || m.blocks!.at(-1)?.kind === 'text') ? <span className="caret" aria-hidden="true"/> : null}
      </div> : null}
      {sources && !planCard && <details className="chat-sources">
          <summary><Icon name="chevron" size={13}/>{tr(sources.cited ? '{0} of {1} cited pages opened' : '{0} of {1} pages opened', [sources.opened, sources.primary.length])}</summary>
          {[sources.primary, sources.other].map((group, i) => group.length > 0 && <div key={i}>
            {i === 1 && <span className="small muted">{tr('Other web activity')}</span>}
            <ul>{group.map(({url,state}) => <li key={url}>
              <a href={url} rel="noreferrer" target="_blank" onClick={e => { e.preventDefault(); onOpenLink(url); }}>{url}</a>
              <span>{tr(state)}</span>
            </li>)}</ul>
          </div>)}
      </details>}
      {m.skills?.length && !m.streaming ? <SkillsUsed skills={m.skills}/> : null}
      {!m.streaming && m.deliverables?.length && !m.timeSkipId ? <ResultFiles files={m.deliverables} answer={m.content} sessionId={sessionId} onPreview={onPreview} incomplete={recoverable || !!m.error}/> : null}
      {m.streaming && !waiting && isLast && !m.timeSkipId && !(liveStatus?.code === 'goal-step' && m.planRun) ? (
        <StatusLine
          sessionId={activeSession}
          requestId={m.requestId}
          showingDraft={!planCard && !!m.drafts?.length}
          hasActiveStage={hasStage && !!stageSummary?.activeTitle}
          hasLiveWork={hasStage || !!m.reasoning || !!m.tools?.length || !!m.deliverables?.length}
          hasLiveHeader={hasStage || !!m.reasoning}
        />
      ) : null}

      {m.timeSkipId && timeSkipReal && !timeSkipDone && timeSkipRun ? <Suspense fallback={null}><TimeSkipWorking run={timeSkipRun} sessionId={sessionId}/></Suspense> : m.timeSkipId && (!timeSkipReal || (timeSkipRun?.job?.files?.length ?? 0) > 0) ? <button className="timeskip-chat-card" onClick={() => onOpenTimeSkip(m.timeSkipId!)}><Icon name="branch" size={20}/><span><strong>{tr("Time-skip")}</strong><span>{tr(timeSkipDone ? 'Result ready · compare versions' : 'Revising · follow progress')}</span></span><Icon name="chevron" size={16} className="timeskip-card-arrow"/></button> : null}
      {m.media?.length ? <ChatMedia items={m.media} onPreview={onPreview}/> : null}
      {m.artifacts?.length ? <ChatArtifacts items={m.artifacts} onPreview={onPreview} onFiles={onFiles}/> : null}

      {!m.streaming && !m.timeSkipId && !planCard && (recoverable || m.content || (m.error && !hasRecovery)) ? <div className="st-msg__meta">
          <span className="st-msg__actions">
            {answerText && <CopyBtn text={answerText} label="Response" title="Copy response" size={16}/>}
            {recoverable && m.content && isLast && !m.tools?.length && !m.planRun && <Btn size="sm" icon="play" title={tr('Send a new request to continue this answer.')} disabled={streaming} onClick={() => void continueLast()}>{tr('Ask to continue here')}</Btn>}
            {!hasRecovery && !(m.planRun && m.error) && (m.error || m.stopped ? <Btn icon="refresh" size="sm" disabled={streaming} onClick={() => void retryLast(m.id)}>{tr(retryLabel)}</Btn> :
                <IconBtn name="refresh" title={tr(retryLabel)} size={16} disabled={streaming} onClick={() => void retryLast(m.id)}/>)}
            {answerText && <>
                <IconBtn name="quote" title={tr("Quote")} size={16} onClick={() => onQuote(answerText, m.id, 'assistant')}/>
                <IconBtn name="branch" title={tr("Branch from here")} size={16} disabled={branchDisabled} onClick={() => onRequestBranch(m.id)}/>
            </>}
          </span>
          {!m.local && (m.tokens != null || m.tps || m.promptTps || m.durationMs || m.ttftMs != null || m.inputTokens != null) && <ReplyStats message={m} onInspect={onInspect} inspecting={inspecting}/>}
        </div> : null}
    </div>);
}
/** Reconnect only performs discovery. A new generation always requires a separate action. */
function RemoteFailure({ message }: { message: ChatMessage }) {
    const selection = useStore(s => s.remoteModel);
    const connection = useStore(s => chosenRemote(s.providers, s.remoteModel)?.connection);
    const observed = useRemoteHealth(selection);
    // After a reload the host is first asked about this reply: a click in that second would do nothing.
    const streaming = useStore(s => s.streaming);
    const retryId = useStore(s => message.retriedIn && s.sessions.some(row => row.id === message.retriedIn && !row.trashedAt) ? message.retriedIn : null);
    const problem = message.content ? tr('Reply interrupted · Partial answer') : tr('The model server did not respond.');
    const detail = observed?.detail ?? message.errorDetail ?? message.error;
    if (retryId) return <div className="chat-interrupted" role="status">
        <span>{problem}</span>
        <Btn size="sm" icon="chat" onClick={() => go('chat', retryId)}>{tr('Open retry')}</Btn>
    </div>;
    if (!connection || !selection || !sameRemote(message.failedRemote, selection))
        return <ErrorNotice message={problem} detail={message.errorDetail ?? message.error} action="Retry in new chat" onRetry={streaming ? undefined : () => void retryLast(message.id)}/>;
    if (observed?.health === 'available') return <div className="chat-interrupted" role="status">
        <span>{message.content ? problem + ' · ' : ''}{tr('Connection restored.')}</span>
        <Btn size="sm" icon="refresh" disabled={streaming} onClick={() => void retryLast(message.id)}>{tr('Retry in new chat')}</Btn>
    </div>;
    const missing = observed?.health === 'missing';
    return <ErrorNotice message={missing && !message.content ? tr('The server responded but did not list this model. Check the model ID.') : problem}
        detail={missing && message.content ? tr('The server responded but did not list this model. Check the model ID.') : missing ? undefined : detail}
        next={missing ? undefined : tr('Check the server address and make sure the model is running.')}
        action={observed?.health === 'checking' ? 'Checking…' : 'Reconnect'}
        onRetry={() => void reconnectRemote(connection, selection)}
        secondary={observed?.detail && !streaming ? { label: 'Retry in new chat', onClick: () => void retryLast(message.id) } : undefined}/>;
}

function ReplyStats({ message: m, inspecting, onInspect }: {
    message: ChatMessage;
    inspecting: boolean;
    onInspect: (id: string, trigger: HTMLButtonElement) => void;
}) {
    const estimated = m.usageSource === 'estimated';
    const estimatedSpeed = m.tpsEstimated ?? estimated;
    const summary = [
        m.tokens != null && m.tokens > 0 && (estimated ? '≈' : '') + tr('{0} tokens', [tokens(m.tokens)]),
        m.tps && m.tps > 0 && `${estimatedSpeed ? '≈' : ''}${tps(m.tps)} tok/s`,
        !m.tps && m.promptTps && m.promptTps > 0 && `${Math.round(m.promptTps)} ppts`,
        m.durationMs && duration(m.durationMs),
        m.demo && tr('Example'),
    ].filter(Boolean).join(' · ');
    return <button type="button" className="xs muted response-stats" aria-expanded={inspecting}
        aria-controls={inspecting ? "chat-performance" : undefined}
        title={tr('Reply details')} onClick={e => onInspect(m.id, e.currentTarget)}>
        {summary || tr('Reply details')}
    </button>;
}
/** The passages a sent message quoted, one or two lines each; a click shows the rest. */
function SentQuotes({ quotes, numbered, sources, exists }: { quotes: string[]; numbered?: { n: number; role: 'user' | 'assistant' }[]; sources?: QuoteSource[]; exists?: (id: string) => boolean }) {
    const [open, setOpen] = useState(false);
    // The numbered form names each quote and, while its source message is in the chat, jumps to it.
    if (numbered) return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => {
        const n = numbered[i]?.n ?? i + 1, role = numbered[i]?.role ?? 'user', source = sources?.find(s => s.n === n);
        const label = tr(role === 'user' ? "Quote {0} · you" : "Quote {0} · the assistant", [n]);
        const canJump = !!source && !!exists?.(source.messageId);
        return <div key={i} className="sent-quote sent-quote--numbered">{canJump ? <button type="button" className="sent-quote__label" title={tr("Go to the quoted message")} onClick={() => jumpToMessage(source!.messageId)}>{label}</button> : <span className="sent-quote__label xs muted">{label}</span>}<button type="button" className="sent-quote__text" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}>{q}</button></div>;
    })}</div>;
    return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => <button type="button" key={i} className="sent-quote" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}><span className="xs muted">{tr("Quoted")}</span><span className="sent-quote__text">{q}</span></button>)}</div>;
}
/** A tool call that runs, has ended or was refused. Displays live MCP 2.0 progress telemetry & cancellable Tasks (#12470 / G-39). */
function ToolCard({ tool: t, sessionId }: { tool: ToolCall; sessionId?: string | null }) {
    const [cancelling, setCancelling] = useState(false);
    const running = t.state === 'running' || !!t.background || t.mcpTask?.status === 'working' || t.mcpTask?.status === 'input_required';
    const autoOpen = !!(running && (t.progress || t.mcpTask));
    const [open, setOpen] = useState(false);
    // Keep closed results searchable without matching long tool output against translation templates.
    const result = !autoOpen && !open && t.result != null ? t.result : tr(t.result ?? t.effect);
    const pct = typeof t.progress?.pct === 'number' && Number.isFinite(t.progress.pct) ? Math.max(0, Math.min(100, t.progress.pct)) : null;
    const taskActive = !!t.mcpTask && (t.mcpTask.status === 'working' || t.mcpTask.status === 'input_required');
    const taskLabel = t.mcpTask?.status === 'input_required' ? 'Waiting for input'
      : t.mcpTask?.status === 'cancelled' ? 'Cancelled'
      : t.mcpTask?.status === 'failed' ? 'Failed'
      : t.mcpTask?.status === 'completed' ? 'Completed'
      : 'Working';
    const onCancelTask = () => {
        if (!sessionId || !t.mcpTask?.taskId || cancelling) return;
        setCancelling(true);
        void cancelMcpTask(sessionId, t.id, t.mcpTask.taskId)
          .catch(e => pushToast('error', tr('Could not cancel task'), plainError(e)))
          .finally(() => setCancelling(false));
    };
    return <details className="disclosure tool-summary" data-running={running || undefined} open={autoOpen || undefined}
      onToggle={event => setOpen(event.currentTarget.open)}>
      <summary>
        <Icon name="chevron" size={14}/>{tr(t.verb ?? t.name)}
        {t.target ? <><span>·</span><span className="tool-summary__target" title={t.target}>{t.target}</span></> : null}
        <span>·</span>
        {running ? <span className="tool-summary__run" role="status">{pct !== null ? `${pct}%` : tr("Running\u2026")}</span> : <><Icon name={t.state === 'denied' || t.state === 'error' ? 'x' : 'check'} size={14}/>{tr(t.state === 'denied' ? 'Denied' : t.unsure ? 'Unconfirmed' : t.state === 'error' ? 'Failed' : t.live && t.state === 'done' && t.approved ? 'Approved' : 'Done')}</>}
      </summary>
      <div>
        {t.progress && <div className="tool-mcp-progress" role="status">
          <div className="tool-mcp-progress__bar" data-indeterminate={running && pct === null ? 'true' : undefined}>
            <i style={{ width: `${pct ?? 100}%` }}/>
          </div>
          <div className="tool-mcp-progress__meta">
            <span>{t.progress.message || tr('Running\u2026')}</span>
            {pct !== null && <strong className="num">{pct}%</strong>}
          </div>
          {!!t.progress.lines?.length && t.progress.lines.length > 1 && <pre className="tool-mcp-progress__log">{t.progress.lines.join('\n')}</pre>}
        </div>}
        {t.mcpTask && <div className="tool-mcp-task">
          <span><strong>{tr(taskLabel)}</strong>{t.mcpTask.statusMessage ? <> · {t.mcpTask.statusMessage}</> : null}</span>
          {taskActive && t.mcpTask.cancellable && sessionId && <Btn size="sm" variant="ghost" disabled={cancelling} onClick={onCancelTask}>{tr(cancelling ? 'Cancelling…' : 'Cancel task')}</Btn>}
        </div>}
        <code>{t.preview}</code>
        <p className="small muted">{result}</p>
      </div>
    </details>;
}
