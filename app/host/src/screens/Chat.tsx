import { webSummary } from '../lib/chat-sources';
import { visibleAnswer, visiblePrompt } from '../lib/chat-visible';
import {localeTag} from '../lib/i18n';
import { tr } from '../lib/i18n';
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
import { COMPACT_FILES_FROM, fileAction, mainResult, previewOf } from '../lib/deliverables';
import { chatInstance, instanceReady, noModelNotice } from '../lib/no-model';
import { ReasoningBlock } from '../components/ReasoningBlock';
import { StageChecklist, deriveStages } from '../components/StageChecklist';
import { StatusLine } from '../components/StatusLine';
import { GoalBar } from '../components/GoalBar';
import { PlanCard, PlanDock, PlanPanel, QueuedMessages } from '../components/PlanCard';
import { FolderChip } from '../components/FolderChip';
import { DropZone, DROP_EVENT, pastedFiles } from '../components/DropZone';
import { ActivityLine, DraftLines, FileCard, FilesSummary, SkillsUsed, WorkingFiles } from '../components/Deliverables';
import { queueMessage, usePlan, usePlanQuiet } from '../lib/plan';
import { plainFailureText } from '../lib/plain-errors';
import { reconnectRemote, sameRemote, useRemoteHealth } from '../lib/remote-health';
import { contextRecovery } from '../lib/context-recovery';
import { useLiveStatus } from '../lib/live-status';
import { formatStepDuration, hasMeaningfulWorkSteps, summarizeWorkLog } from '../lib/work-log';
import { trackDraft } from '../lib/draft-index';
import { UnsentMessage } from '../components/UnsentMessage';
import { ApprovalDock } from '../components/ApprovalCard';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import { openExternal } from '../lib/open-external';
import { busyPlan, isLiveFollowUp } from '../lib/while-busy';
import { composeNumbered, composeQuoted, parseQuoted, rememberQuoteSources, type Quote, type QuoteSource } from '../lib/quotes';
/** Chat — talk to the one loaded model. */
import { memo, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Markdown } from '../components/Markdown';
import { Btn, Dialog, Icon, IconBtn, ErrorNotice, type IconName } from '../components/ui';
import { composerCap, scrollBehavior } from '../lib/responsive';
import { relTime, cx, duration, tokens, tps } from '../lib/format';
import { chosenRemote, hasModelToChat, modelBlocksSend, remoteReadiness, showNoModelHint } from '../lib/composer-model';
import { branchLimit, refreshModelProviders, setSettingsSection } from '../lib/store';
import { clearUnavailableSelection, continueLast, resumeNewDraft, retryChatHistory, reviewChat, newSession, addQuote, clearQuotes, removeQuote, createSubagentExample, ensureSessionLoaded, getState, go, parkMessage, rememberReceipt, takeParked, forgetWaitingInput, flushSessions, pushToast, setPreviewTabClosed, setPreviewPanelClosed, branchFrom, markRead, retryLast, selectSession, rewindTo, sendMessage, steerMessage, stopStreaming, stopTimeSkip, useStore, } from '../lib/store';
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
// The Time-skip panel and its progress card are only drawn in a chat that has a Time-skip run: their code loads then (and a few seconds after start, see main.tsx).
// Chat only needs the tab strip until a document is actually opened.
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
    const numberQuotes = useStore(s => s.numberQuotes);   // #5993
    const modelSheet = useStore(s => s.engineReviewOpen || s.modelHelpOpen);
    const loading = useStore(s => s.historyLoading);
    const offline = useStore(s => s.historyOffline);
    const failed = useStore(s => !!chatParam && s.historyFailures.includes(chatParam));
    // A blank composer belongs to a new conversation. An arriving history
    // page (including Retry) must never adopt the first row as its owner.
    const wanted = chatParam ?? activeId;
    const session = useStore(s => wanted ? s.sessions.find(row => row.id === wanted) ?? null : null);
    const activeSessionRef = useRef<string | null>(session?.id ?? null);
    activeSessionRef.current = session?.id ?? null;
    /* A conversation you are watching is read by definition — including while a
       reply streams into it. Without this, switching away from a session that
       answered you would mark it unread. */
    const messageCount = session?.messages.length ?? 0;
    const branchBefore = useStore(() => branchLimit(session?.id));
    useEffect(() => {
        if (session && !session.summary && !session.trashedAt && session.id === activeId && !streaming && !session.unloaded)
            markRead(session.id);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session?.id, messageCount, streaming, session?.unloaded]);
    const opening = useStore(s => s.openingChat);
    const quotes = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
    // Selecting words in a message offers to quote just them (#4785).
    const [selection, setSelection] = useState<{ text: string; messageId: string; role: 'user' | 'assistant'; x: number; y: number } | null>(null);
    useEffect(() => {
        const read = () => {
            const sel = window.getSelection();
            const el = scroller.current;
            if (!sel || sel.isCollapsed || !sel.rangeCount || !el) { setSelection(null); return; }
            const range = sel.getRangeAt(0);
            const node = range.commonAncestorContainer;
            const host = (node instanceof Element ? node : node.parentElement)?.closest('.st-msg');
            const text = sel.toString().trim();
            if (!host || !el.contains(host) || text.length < 2) { setSelection(null); return; }
            const rect = range.getBoundingClientRect();
            // screen units of this engine, written back in the page's own pixels (lib/overlay-place.ts: Interface size zooms the page)
            const { scale, viewport } = measureFrame();
            setSelection({ text, messageId: host.getAttribute('data-message-id') ?? '', role: host.classList.contains('st-msg--user') ? 'user' : 'assistant', x: Math.min(viewport.width - 96 * scale, Math.max(8, rect.left)) / scale, y: Math.max(8, rect.top - 40 * scale) / scale });
        };
        document.addEventListener('selectionchange', read);
        return () => document.removeEventListener('selectionchange', read);
    }, [session?.id]);
    const composerRef = useRef<ComposerHandle | null>(null);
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
        // Hash navigation (including Back) need not pass through the sidebar.
        // Supersede an earlier pending read even when the new target was already
        // active. A failed target remains on the retry screen until the user acts.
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
    /** Whether the reader is following the newest message rather than reading back. */
    const pinned = useRef(true);
    const lastReply = lastChatReply(session);
    const performance = usePerformanceDock(session?.id, lastReply?.id, splitWidth, modelSheet, scroller, pinned);
    const [previewFraction, setPreviewFraction] = useState(() => {
        try {
            const saved = localStorage.getItem(PREVIEW_SPLIT_KEY);
            return saved && Number.isFinite(Number(saved)) ? Number(saved) : DEFAULT_PREVIEW_FRACTION;
        }
        catch {
            return DEFAULT_PREVIEW_FRACTION;
        }
    });
    useEffect(() => {
        const timer = setTimeout(() => {
            try {
                localStorage.setItem(PREVIEW_SPLIT_KEY, String(previewFraction));
            }
            catch { }
        }, 180);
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
    const [previews, setPreviews] = useState<PreviewArtifact[]>([]);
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
        setPreviewTabClosed(session.id, activeBrowser, false, activeBrowser);
        setSelectedPreview(activeBrowser);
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
    const resolvedPreview = selectedPreview && (selectedPreview === FILES_ID || previews.some(p => p.id === selectedPreview) || extraTabs.some(t => t.id === selectedPreview))
        ? selectedPreview
        : null;
    const selectedRun = timeSkipRuns.find(run => timeSkipTabId(run.id) === resolvedPreview);
    const file = modelSheet || planShown || browserShown || selectedRun ? null : resolvedPreview;
    const ArtifactPanel = useLoadedModule(loadPreview, !!file)?.ArtifactPanel;
    const visiblePreview = modelSheet || performance.open ? null : resolvedPreview;
    // Keep an existing file mounted while inspecting, even if the window
    // narrows. A hidden file must not create another modal over the sheet.
    const inlinePreview = performance.open || splitWidth >= (selectedRun || planShown || browserShown ? 760 : 840);
    const paneWidth = previewWidth(splitWidth, previewFraction);
    const splitStyle = inlinePreview && visiblePreview && !expanded ? { gridTemplateColumns: `minmax(0,1fr) ${paneWidth}px` } : undefined;
    const resizeHandle = inlinePreview && visiblePreview && !expanded ? <PreviewResizeHandle container={splitRef} total={splitWidth} fraction={previewFraction} onChange={setPreviewFraction} controls={selectedRun ? 'time-skip-content' : planShown ? 'plan-content' : browserShown ? 'browser-content' : 'artifact-content'}/> : null;
    const runCount = timeSkipRuns.length;
    const previewCount = session?.messages.reduce((n, m) => n + (m.artifacts?.length ?? 0), 0) ?? 0;
    useLayoutEffect(() => {
        const raw = [
            ...(session?.messages.flatMap(m => m.artifacts ?? []) ?? []),
            ...(session?.messages.flatMap(m => (m.role === 'assistant' && !m.streaming && m.content ? messageCodePreviews(m) : [])) ?? []),
        ];
        const items = [...new Map(raw.map(a => [a.id, a])).values()];
        setPreviews(items.filter(a => !session?.closedPreviews?.includes(a.id)));
        setSelectedPreview(session && previewsDeferred(session.id) || session?.closedPreviews?.includes(session.previewOpen ?? '') ? null : session?.previewOpen?.startsWith('time-skip:') && !timeSkipRuns.some(r => timeSkipTabId(r.id) === session.previewOpen) ? null : session?.previewOpen ?? null);
    }, [session?.id]);
    useEffect(() => {
        // A message's copy of a file never replaces one that was read later (lib/preview-merge.ts); nothing changed = the same array = no update.
        const items = messageArtifacts(session?.messages);
        if (items.length)
            setPreviews(old => syncArtifacts(old, items, session?.closedPreviews));
    }, [previewCount]);
    const localUrls = useRef<string[]>([]);
    useEffect(() => {
        const id = session?.previewOpen;
        if (!performance.open && id?.startsWith('time-skip:') && timeSkipRuns.some(r => timeSkipTabId(r.id) === id) && !session?.closedPreviews?.includes(id) && !(session && previewsDeferred(session.id)))
            setSelectedPreview(id);
    }, [session?.id, runCount]);
    useEffect(() => () => localUrls.current.splice(0).forEach(url => URL.revokeObjectURL(url)), [session?.id]);
    const previewOrigin = useRef<{ id: string; trigger: HTMLElement } | null>(null);
    function openPreview(item: PreviewArtifact) {
        if ((session?.id ?? null) !== getState().activeSession) {
            if (item.url?.startsWith('blob:')) URL.revokeObjectURL(item.url);
            return;
        }
        endPreviewDeferral();
        performance.dismiss();
        const trigger = document.activeElement;
        previewOrigin.current = trigger instanceof HTMLElement && trigger.matches('.composer-att__btn, .sent-files button')
            ? { id: item.id, trigger } : null;
        const prevItem = previews.find(p => p.id === item.id);
        if (prevItem?.url?.startsWith('blob:') && prevItem.url !== item.url) {
            URL.revokeObjectURL(prevItem.url);
            localUrls.current = localUrls.current.filter(u => u !== prevItem.url);
        }
        if (item.url?.startsWith('blob:') && !localUrls.current.includes(item.url))
            localUrls.current.push(item.url);
        setPreviewTabClosed(session?.id, item.id, false, item.id);
        // The file was read just now: it replaces the tab of the same id when its content differs (it used to be dropped, keeping the first copy).
        setPreviews(old => openItem(old, item));
        setSelectedPreview(item.id);
    }
    /* A run that finishes with a file the sidebar can show opens its main result there by itself (one file, never several). Only a run seen
       finishing here does it: opening an old chat shows nothing new. A file that cannot be read just stays a card with Open. */
    const replyWasStreaming = useRef<Map<string, boolean>>(new Map());
    useEffect(() => {
        if (!session || !lastReply) return;
        const before = replyWasStreaming.current.get(lastReply.id);
        replyWasStreaming.current.set(lastReply.id, !!lastReply.streaming);
        if (before !== true || lastReply.streaming || lastReply.error || lastReply.stopped) return;
        // Keep the new file discoverable in Files without taking over an
        // inspection, including when a disk read finishes after it opened.
        const revealResult = (item: PreviewArtifact) => {
            if (performance.active.current) setPreviews(old => syncArtifacts(old, [item], session.closedPreviews));
            else openPreview(item);
        };
        const main = mainResult(lastReply.deliverables, lastReply.content);
        // No file to open: one whole HTML page in the answer goes to the sidebar too (a snippet keeps its preview button and lights the header preview cue).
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
    function closeTab(id: string) {
        if (id === FILES_ID) {
            setSelectedPreview(null);
            setExpanded(false);
            closePreviewPanel();
            return;
        }
        if (session && id === liveBrowserId) {
            void closeBrowserSession(session.id);
        }
        const closing = previews.find(p => p.id === id);
        if (closing?.url?.startsWith('blob:')) {
            URL.revokeObjectURL(closing.url);
            localUrls.current = localUrls.current.filter(u => u !== closing.url);
        }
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
        if (!inlinePreview || expanded) {
            setSelectedPreview(null);
            setExpanded(false);
            closePreviewPanel();
        }
        jumpToMessage(id);
    }
    const [branchRequest, setBranchRequest] = useState<{ messageId: string; initialTitle: string } | null>(null);
    function requestBranch(messageId: string) {
        setBranchRequest({ messageId, initialTitle: session ? nextBranchTitle(sessionTitle(session), getState().sessions.map(s => s.title)) : tr('New chat') });
    }
    function openTimeSkip(id: string) { selectPreview(timeSkipTabId(id)); }
    function openLink(url: string) {
        const item = artifactFromUrl(url);
        if (!item)
            return;
        // A web address opens in the person's own browser; only a file (a PDF, picture, table, code or Markdown) is shown in the side panel (#4721).
        if (item.kind === 'website') {
            void openExternal(url);
            return;
        }
        openPreview(item);
    }
    function openInlineFile(filePath: string, fileName: string, messageText?: string) {
        const sid = session?.id;
        const fallbackFromMessage = (err?: unknown) => {
            if (messageText) {
                const ext = (fileName.split('.').pop() ?? '').toLowerCase();
                const fences: { lang: string; code: string }[] = [];
                for (const match of messageText.matchAll(/```([^\r\n`]*)\r?\n([\s\S]*?)```/g)) {
                    fences.push({ lang: match[1].trim().split(/\s+/)[0]?.toLowerCase() ?? '', code: match[2] });
                }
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
            }
            if (err)
                pushToast('info', tr('The file has no preview'), plainFailureText(err instanceof Error ? err.message : String(err)).message);
        };
        if (!sid) {
            fallbackFromMessage();
            return;
        }
        void previewOf(sid, { path: filePath, name: fileName }).then(
            item => { if (activeSessionRef.current === sid && getState().activeSession === sid) latestHandlers.current.openPreview(item); },
            err => { if (activeSessionRef.current === sid && getState().activeSession === sid) fallbackFromMessage(err); },
        );
    }
    function openInlineFolder(filePath: string, dirPath: string) {
        const sid = session?.id;
        if (!sid)
            return;
        const cleanDir = dirPath.replace(/[\\/]+$/, '');
        void fileAction.open(sid, filePath, 'folder').catch(() => (cleanDir ? fileAction.open(sid, cleanDir, 'app') : Promise.reject(new Error('No folder')))).catch(err => {
            pushToast('info', tr('The folder was not opened'), plainFailureText(err instanceof Error ? err.message : String(err)).message);
        });
    }
    /* The message list is memoised (#4640 family: Out of Memory in a long chat): a streamed token changes one message, so the others must not
       re-render. These handlers keep one identity for the life of the screen and always call the newest functions above. */
    const latestHandlers = useRef({ editPrompt, openPreview, closeTab, openTimeSkip, openLink, openInlineFile, openInlineFolder, requestBranch, selectPreview, inspect: performance.inspect });
    latestHandlers.current = { editPrompt, openPreview, closeTab, openTimeSkip, openLink, openInlineFile, openInlineFolder, requestBranch, selectPreview, inspect: performance.inspect };
    const messageHandlers = useMemo(() => ({
        onEditPrompt: () => latestHandlers.current.editPrompt(),
        onFiles: () => latestHandlers.current.selectPreview(FILES_ID),
        onInspect: (id: string, trigger: HTMLButtonElement) => latestHandlers.current.inspect(id, trigger),
        onPreview: (a: PreviewArtifact) => latestHandlers.current.openPreview(a),
        onClosePreview: (id: string) => latestHandlers.current.closeTab(id),
        onOpenTimeSkip: (id: string) => latestHandlers.current.openTimeSkip(id),
        onOpenLink: (url: string) => latestHandlers.current.openLink(url),
        onOpenFile: (filePath: string, fileName: string, messageText?: string) => latestHandlers.current.openInlineFile(filePath, fileName, messageText),
        onOpenFolder: (filePath: string, dirPath: string) => latestHandlers.current.openInlineFolder(filePath, dirPath),
        onRequestBranch: (messageId: string) => latestHandlers.current.requestBranch(messageId),
    }), []);
    const focusMode = useStore((s) => s.focus);
    /** Per-conversation scroll offsets, so returning to one restores the view. */
    const scrollPositions = useRef<Map<string, number>>(new Map());
    const page = useMessagePage(session, scroller, pinned);
    /* Scrolling back to reread something is normal; being stranded there while a
       reply arrives is not. The pill only appears once you are far enough up that
       the newest message is genuinely off screen. */
    const [awayFromBottom, setAwayFromBottom] = useState(false);
    const [lastPromptOff, setLastPromptOff] = useState<'up' | 'down' | null>(null);
    // The last prompt changes once per turn. Scrolling and streamed tokens
    // shouldn't query every previous turn to locate the same element.
    const lastPrompt = useRef<HTMLElement | null>(null);
    useLayoutEffect(() => {
        const prompts = scroller.current?.querySelectorAll<HTMLElement>('.st-msg--user');
        lastPrompt.current = prompts?.item(prompts.length - 1) ?? null;
    }, [session?.id, messageCount, session?.messages.at(-1)?.id, page.start, page.end]);
    const promptOffset = (el: HTMLElement | null): 'up' | 'down' | null => {
        if (page.newer) return 'down';
        if (!el)
            return null;
        const last = lastPrompt.current;
        if (!last)
            return null;
        const vr = el.getBoundingClientRect();
        const mr = last.getBoundingClientRect();
        const topPad = parseFloat(getComputedStyle(el).paddingTop) || 0;
        const botClearance = parseFloat(el.closest<HTMLElement>('.chatcol')?.style.getPropertyValue('--st-composer-clearance') ?? '') || 24;
        if (mr.bottom < vr.top + topPad + 20)
            return 'up';
        if (mr.top > vr.bottom - botClearance)
            return 'down';
        return null;
    };
    /* A reply that finishes while you are reading further up has no way to say so
       — the text simply stops arriving off screen. The pill pulses once, on
       opacity alone, so the cue is noticed without anything moving. */
    const [justFinished, setJustFinished] = useState(false);
    const wasStreaming = useRef(false);
    useEffect(() => {
        if (wasStreaming.current && !streaming) {
            setJustFinished(true);
            const t = setTimeout(() => setJustFinished(false), 700);
            wasStreaming.current = streaming;
            return () => clearTimeout(t);
        }
        wasStreaming.current = streaming;
        return undefined;
    }, [streaming]);
    /** When the reader last used the wheel, a finger, a key or the scrollbar on the transcript. */
    const readerInput = useRef(0);
    const seenMessages = useRef(0);
    const seenOwner = useRef(session?.id);
    /**
     * Scrolls to the newest message and stays there.
     *
     * `content-visibility: auto` means the transcript's height is an estimate
     * until each turn renders, so a single `scrollTo(scrollHeight)` lands short
     * and the reader ends up above the reply they asked to see. Re-aiming until
     * the height stops growing settles it; the loop is bounded because a
     * transcript that never settles must not spin.
     */
    const streamingRef = useRef(streaming);
    streamingRef.current = streaming;
    const scrollToLatest = useCallback((smooth = true) => {
        const el = scroller.current;
        if (!el)
            return;
        pinned.current = true;
        if (page.last()) { setAwayFromBottom(false); return; }
        // A smooth jump through dozens of estimated turns both renders them
        // all and lands at the old estimated bottom, short of the reply.
        const nearby = distanceFromBottom(el) <= 2 * el.clientHeight;
        el.scrollTo({ top: el.scrollHeight, behavior: smooth && nearby && !streamingRef.current ? scrollBehavior() : 'instant' });
        setAwayFromBottom(false);
    }, [page.last]);
    const scrollToLastPrompt = useCallback(() => {
        if (page.newer) {
            const rows = session?.messages ?? [];
            for (let i = rows.length - 1; i >= 0; i--) {
                if (rows[i].role === 'user') { jumpToMessage(rows[i].id); return; }
            }
        }
        const el = scroller.current;
        if (!el)
            return;
        const last = lastPrompt.current;
        if (!last)
            return;
        pinned.current = false;
        const vr = el.getBoundingClientRect();
        const mr = last.getBoundingClientRect();
        const topPad = parseFloat(getComputedStyle(el).paddingTop) || 0;
        const offset = (mr.top - vr.top) / (vr.height / el.clientHeight || 1) - topPad - 16;
        el.scrollTo({ top: Math.max(0, el.scrollTop + offset), behavior: Math.abs(offset) <= 2 * el.clientHeight ? scrollBehavior() : 'instant' });
    }, [session, page.newer]);
    /**
     * Keeps a pinned transcript pinned.
     *
     * With `content-visibility: auto`, an off-screen turn has an *estimated*
     * height until it renders, so the scroll height grows as you approach the
     * bottom and any single scroll lands short. Watching the content box and
     * re-aiming while the reader is pinned is what makes the two compatible —
     * and it fixes the same drift while a long reply streams in.
     */
    useEffect(() => {
        const el = scroller.current;
        // The content, not the scroller's first child — which is the reading
        // progress hairline, and never changes size.
        const inner = el?.querySelector('.chat__inner');
        if (!el || !inner)
            return undefined;
        const ro = new ResizeObserver(() => {
            if (pinned.current && readerHasSelection(el)) {
                // Words are selected: the view stays where they are (#3818); the way back to the newest message is offered.
                pinned.current = false;
                setAwayFromBottom(distanceFromBottom(el) > PILL_DISTANCE);
            }
            if (pinned.current)
                el.scrollTop = el.scrollHeight;
            setLastPromptOff(promptOffset(el));
        });
        ro.observe(inner);
        // The scroller itself shrinks when a question appears above the message box (the approval dock): keep the end in view then too.
        ro.observe(el);
        return () => ro.disconnect();
    }, [session?.id, session?.messages.length === 0, page.newer, opening]);
    const textarea = useRef<HTMLTextAreaElement>(null);
    const remote = useStore(s => s.remoteModel), providers = useStore(s => s.providers);
    const apiModel = chosenRemote(providers, remote)?.model;
    const hasNative = useNative(n => !!n?.instances.length);
    const loaded = remote ? apiModel : !hasNative && library?.variants.find((v) => v.id === library.loaded);
    /**
     * Follow the stream only when the reader is already at the bottom. Scrolling
     * back through a long conversation should not be yanked forward by the next
     * token — which is the single most irritating thing a chat UI can do over a
     * long session.
     */
    useEffect(() => {
        const el = scroller.current;
        if (!el || (session?.showcase && !streaming))
            return;
        // The reader's own scrolling decides (#4014): a wheel notch is about 100 px and used to land inside a 120 px band that pulled
        // the view back on every token. `pinned` is set by the scroller's wheel, touch, key and scroll handlers below.
        const count = session?.messages.length ?? 0;
        const sent = session?.id === seenOwner.current && seenMessages.current > 0 && count > seenMessages.current && session?.messages.slice(seenMessages.current).some(message => message.role === 'user');
        seenOwner.current = session?.id;
        seenMessages.current = count;
        // Sending a message always brings the reader to it, as it did before; only the answer's growth waits for the reader.
        if (pinned.current && !sent && readerHasSelection(el)) {
            pinned.current = false;
            setAwayFromBottom(distanceFromBottom(el) > PILL_DISTANCE);
        }
        if (sent || (pinned.current && !page.newer))
            scrollToLatest();
        setLastPromptOff(promptOffset(el));
    }, [session?.messages.length, session?.messages.at(-1)?.content, scrollToLatest]);
    // Scroll position is remembered per conversation, so returning to one puts you
    // back where you were reading rather than at the top or the bottom.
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
        // Deliberately keyed on the conversation only: re-running on every message
        // would fight the follow-the-stream effect above.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session?.id, opening]);
    useHistoryJump(session?.id, scroller, pinned, readerInput);
    /** rewindTo has already saved the prompt under the branch id. Writing it
     * here would overwrite a draft in the chat we are leaving. */
    function editPrompt() {
        requestAnimationFrame(() => textarea.current?.focus());
    }
    /**
     * Turn navigation, for reading rather than writing.
     *
     * Focus mode is for reading a long conversation, and reading needs a next.
     * `Alt+↑`/`Alt+↓` step between your own turns — the boundaries a reader
     * actually navigates by, rather than by message — and `Cmd+↓` returns to the
     * latest. Only bound while focus mode is on, so the keys stay free elsewhere.
     */
    useEffect(() => {
        if (!focusMode)
            return undefined;
        const onKey = (e: KeyboardEvent) => {
            const el = scroller.current;
            if (!el)
                return;
            const atLatest = () => scrollToLatest();
            if ((e.metaKey || e.ctrlKey) && e.key === 'ArrowDown') {
                e.preventDefault();
                atLatest();
                return;
            }
            if (!e.altKey || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown'))
                return;
            e.preventDefault();
            const turns = [...el.querySelectorAll<HTMLElement>('.st-msg--user')];
            if (!turns.length)
                return;
            const top = el.scrollTop;
            /* The tolerance has to exceed TURN_OFFSET, or the key sticks on the turn
               it just moved to: positioning a turn at `scrollTop + 16` leaves it
               satisfying `offsetTop > scrollTop + 8` on the next press. */
            const TURN_OFFSET = 16;
            const seen = TURN_OFFSET + 24;
            const next = e.key === 'ArrowDown'
                ? turns.find((t) => t.offsetTop > top + seen)
                : [...turns].reverse().find((t) => t.offsetTop < top - seen);
            if (next) {
                pinned.current = false;
                el.scrollTo({ top: Math.max(0, next.offsetTop - TURN_OFFSET), behavior: scrollBehavior() });
                setAwayFromBottom(true);
            }
            else if (e.key === 'ArrowDown') {
                atLatest();
            }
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
    // Keep an active editor, sidebar, menu or another window in charge of focus.
    useEffect(() => {
        if (!blank || modelSheet || opening || !connected || document.hidden) return;
        const frame = requestAnimationFrame(() => {
            if (document.activeElement !== document.body || document.hidden || !textarea.current || getState().navOpen || getState().paletteOpen) return;
            if (readyForChat) textarea.current.focus({ preventScroll: true });
            else textarea.current.closest('.composerwrap')?.querySelector<HTMLElement>('#chat-invitation')?.focus({ preventScroll: true });
        });
        return () => cancelAnimationFrame(frame);
    }, [blank, modelSheet, opening, connected, readyForChat, session?.id]);
    const submit = useCallback((rawDraft: string, actions: ComposerHandle, attachments?: ComposerAttachment[]) => {
        // While a QuestionCard is waiting above the composer, direct keyboard input to the question card instead of refusing with "still answering" (#6668).
        if (session && getState().agentAsks[session.id]?.length) {
            const askInput = document.querySelector<HTMLInputElement>('.askq .askq__own:not(:disabled)');
            askInput?.focus();
            return;
        }
        if (getState().openingChat || session?.summary || session?.trashedAt || (session?.id ?? null) !== getState().activeSession || actions.key !== composerRef.current?.key) return;
        if (queuedPhotos.length) {
            const status = pictureStatus(nativeState(), remote, providers);
            if (!status.ok || streaming) {
                pushToast('info', tr(!status.ok ? status.message : 'Wait for this reply before sending pictures.'));
                return;
            }
        }
        const names = numberedNames(attachments ?? []);
        const labeled = attachments?.map(file => file.kind === 'text' && names.has(file.id) && file.original !== undefined
            ? { ...file, content: `File: ${names.get(file.id)}\n\n${file.original}` } : file);
        const pdfNote = (attachments ?? []).filter(a => a.kind === 'pdf').map(a => `Attached PDF: .strata/attachments/${a.name}`).join('\n');
        const extraText = (labeled ?? []).filter(a => a.kind === 'text' && a.content).map(a => a.content).join('\n\n');
        const text = [pdfNote, extraText, rawDraft.trim()].filter(Boolean).join('\n\n');
        if (text === '/pause-for-update') { actions.setDraft(''); actions.clearAttachments(); void pauseForUpdate(); return; }
        if (text === '/resume-agents') { actions.setDraft(''); actions.clearAttachments(); void resumeAfterUpdate(); return; }
        if (!text && !queuedPhotos.length)
            return;
        // An identical new draft still belongs to the user. Compare the edit
        // revision as well as the text while the original editor is mounted.
        const revision = actions.revision();
        const acknowledge = () => {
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
        if (streaming) {
            // Typed while a goal runs: it waits in the queue, shown under the conversation. With no goal running there is nothing to queue behind.
            if (!text || !session)
                return;
            if (attachments?.length) {
                pushToast('info', tr('Wait for the reply to finish before sending files.'));
                return;
            }
            const plan = busyPlan(whileBusy);
            // Clear exactly the sent selection on success. A later edit or a second
            // selection in this chat is independent, even when the reader switched away.
            const id = session.id;
            if (steering.current.has(id)) return;
            if (plan === 'refuse') {
                pushToast('info', tr('The assistant is still answering'), tr('Send your message when it has finished.'));
                return;
            }
            steering.current.add(id);
            const requestId = session.messages.at(-1)?.requestId;
            if (!requestId) {
                steering.current.delete(id);
                pushToast('info', tr('The assistant is still answering'), tr('Send your message when it has finished.'));
                return;
            }
            const out = quotedMessage(quotes, text, numberQuotes);
            const sent = plan === 'steer' ? steerMessage(id, out, requestId) : queueMessage(id, out, requestId, value => rememberReceipt(id, value));
            void sent.then(async delivered => {
                if (!getState().sessions.some(s => s.id === id)) return;
                if (!delivered) parkMessage(id, out, requestId);
                // Keep the restart draft until the waiting message is saved.
                const saved = await flushSessions();
                if (!saved.failed.some(f => f.id === id)) acknowledge();
            }, e => {
                pushToast('error', tr('The message was not queued'), plainFailureText(e instanceof Error ? e.message : String(e)).message);
            }).finally(() => steering.current.delete(id));
            return;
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
        const promptOffset = body.length - rawDraft.trim().length;
        let position = Math.max(0, body.length - text.length);
        const files = labeled?.map(({ id, name, size, kind, original, content }) => {
            const record = { id, name, size, kind };
            if (kind !== 'text' || !content) return record;
            const start = body.indexOf(content, position);
            if (start < 0) return record;
            position = start + content.length;
            return { ...record, start: position - (original ?? content).length, end: position };
        });
        void sendMessage(body, { target: session?.id, composer: true, attachments: files, promptOffset,
            onAccepted: acknowledge,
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
    // The first send gives a blank chat its session. Keep the same toolbar,
    // draft and inspection mounted across the two layouts so focus stays put.
    const performancePanel = panel && (performance.inline
        ? <div key="performance" className="performance-dock">{panel}</div>
        : <Dialog key="performance" open sheet hideTitle noClose className="performance-sheet" title={tr('Performance')} onClose={performance.close}>{panel}</Dialog>);
    const dock = performance.open ? (performance.inline ? 'inline' : 'sheet') : undefined;
    const previewContent = ArtifactPanel
        ? <ArtifactPanel items={previewTabs} selected={file} inline={inlinePreview} files={files} onPreview={openPreview} sessionId={session?.id} onJump={jumpToFileMessage} onRemovePreview={closeTab}/>
        : file && <div className="artifact-panel preview-state" role="status">{tr('Loading…')}</div>;
    // Keep the tabs and Close available during the first module read.
    const documentPanel = file && !inlinePreview
        ? <Dialog open className="artifact-sheet" title={tr(file === FILES_ID ? "Files" : "Preview")} sheet hideTitle
            onClose={() => { setSelectedPreview(null); closePreviewPanel(); }}
            headerActions={<ArtifactTabs onCloseTab={closeTab} items={previewTabs} selected={file} onSelect={selectPreview}/>}>
            {previewContent}
        </Dialog>
        : previewContent;
    if (opening || (session?.summary && !failed && !offline)) return <section className="chat-unavailable" role="status">{tr('Loading conversation…')}</section>;
    if ((!session && chatParam) || session?.summary || session?.trashedAt) {
        const problem = offline || failed;
        return <><header className="chat-toolbar"><div className="chat-toolbar__conversation">
            <ChatNavigation title={tr('Chat history')}/></div></header>
          <section className="chat-unavailable" aria-labelledby="unavailable-title">
            <Icon name="chat" size={24}/>
            <h2 id="unavailable-title" role="status">{tr(loading ? 'Loading conversation…' : problem ? 'Couldn’t load this conversation' : 'Conversation unavailable')}</h2>
            <p>{tr(loading ? 'Waiting for chat history.' : problem ? 'Your other chats are still available.' : 'This link may be out of date, or the chat may have been deleted.')}</p>
            <div><Btn icon="refresh" disabled={loading} onClick={() => session?.summary ? selectSession(session.id) : void retryChatHistory()}>{tr('Retry')}</Btn>
              <Btn icon="search" onClick={() => openChatHistory()}>{tr('Search chats')}</Btn>
              <Btn icon="new-chat" onClick={() => go('chat', newSession().id)}>{tr('New chat')}</Btn></div>
        </section></>;
    }
    if (!session) {
        return (<>
        <ChatToolbar key="toolbar" languageChoice={blank && welcome} performance={performance} chooseChatFolder={chooseFolder} fileCount={files.length} fileSummary={fileSummary} onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate} previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previewTabs} onCloseTab={closeTab} selected={modelSheet ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)}/>
        <div key="split" className="chatsplit" style={splitStyle} data-performance={dock} onKeyDown={splitEscape}
            data-timeskip={!!selectedRun || undefined} ref={observeSplit} data-preview={!!visiblePreview && inlinePreview || undefined}
            data-expanded={expanded && !!visiblePreview && inlinePreview || undefined}>
         <DropZone className="chatcol">
          <div className="main__body chat" ref={scroller}>
            {tr(awayFromBottom ? (<button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}>
                <Icon name="chevron" size={18}/></button>) : null)}
            <div className="chat__inner">
            </div>
          </div>
          <Composer key="composer" blank={blank} welcome={welcome} chooseFolder={chooseFolder} composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} session={session} onPreview={openPreview} textareaRef={textarea}/>
         </DropZone>
        {documentPanel}
        {performancePanel}
         {tr(resizeHandle)}
        </div>
      </>);
    }
    return (<>
      {tr(selection && session ? <button type="button" className="quote-selection" style={{ left: selection.x, top: selection.y }} onMouseDown={e => e.preventDefault()} onClick={() => { addQuote(session.id, selection.text, selection.messageId, selection.role); window.getSelection()?.removeAllRanges(); setSelection(null); }}>{tr("Quote")}</button> : null)}
      <ChatToolbar key="toolbar" languageChoice={blank && welcome} performance={performance} chooseChatFolder={chooseFolder} fileCount={files.length} fileSummary={fileSummary} onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate} previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previewTabs} onCloseTab={closeTab} selected={modelSheet ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)}/>

      {/* The composer belongs to the conversation column, not the window: with
                the context panel open, a full-width composer sat underneath the panel
                and drifted out of alignment with the transcript it belongs to. */}
      <div key="split" className="chatsplit" style={splitStyle} data-performance={dock} onKeyDown={splitEscape}
            data-timeskip={!!selectedRun || undefined} ref={observeSplit} data-preview={!!visiblePreview && inlinePreview || undefined}
            data-expanded={expanded && !!visiblePreview && inlinePreview || undefined}>
        <DropZone className="chatcol">
          <div className="main__body chat" ref={scroller} onScroll={(e) => {
            const el = e.currentTarget;

            // How far you are from the newest message, which decides whether
            // the way back is worth offering.
            // The threshold has to tolerate the height estimate moving under
            // us, or the pill flickers as turns render during a scroll.
            const distance = distanceFromBottom(el);
            pinned.current = !page.newer && followAfterScroll(distance, pinned.current, Date.now() - readerInput.current, streamingRef.current);
            page.remember();
            if (session) {
                if (distance <= FOLLOW_SLACK && pinned.current) scrollPositions.current.delete(session.id);
                else scrollPositions.current.set(session.id, el.scrollTop);
            }
            setAwayFromBottom(page.newer || distance > PILL_DISTANCE);
            setLastPromptOff(promptOffset(el));
        }} onWheel={(e) => {
            readerInput.current = Date.now();
            if (wheelLeavesBottom(e.deltaY) && e.currentTarget.scrollTop > 0)
                pinned.current = false;
        }} onTouchMove={() => { readerInput.current = Date.now(); }} onPointerDown={() => { readerInput.current = Date.now(); }} onKeyDown={(e) => {
            readerInput.current = Date.now();
            if (KEYS_UP.has(e.key) && e.target === e.currentTarget && e.currentTarget.scrollTop > 0)
                pinned.current = false;
        }}>

            <div className="chat__inner">
              {page.older && <div className="chat-page">
                <button type="button" onClick={e => page.shift(-page.olderRows, e.detail === 0)}><Icon name="arrow-up" size={14}/>{tr('Show earlier messages')}</button>
                <button type="button" onClick={e => page.shift('all', e.detail === 0)}>{tr('Show all {0} messages', [messageCount])}</button>
              </div>}
              {tr(session.unloaded ? <p className="small muted">{tr("Loading…")}</p> : session.messages.length === 0 ? (session.statsAvailable === false ? <p className="small muted">{tr("Editing from an earlier message. Update the prompt below.")}</p> :
            null) : ((page.older || page.newer ? session.messages.slice(page.start, page.end) : session.messages).map((m, i, shown) => (
                <Message key={session.id + "/" + m.id} message={m} isLast={!page.newer && i === shown.length - 1}
                    branchDisabled={page.start + i >= branchBefore}
                    onReviewDraft={reviewDraft}
                    planApproval={m.role === 'user' && !!shown[i + 1]?.planRun}
                    retrySummary={!!m.error && i > 0 && /^\/compact$/i.test(shown[i - 1].content.trim())}
                    onEditPrompt={messageHandlers.onEditPrompt} onPreview={messageHandlers.onPreview} onClosePreview={messageHandlers.onClosePreview}
                    onOpenTimeSkip={messageHandlers.onOpenTimeSkip} timeSkipRun={m.timeSkipId ? timeSkipById?.get(m.timeSkipId) : undefined}
                    onOpenLink={messageHandlers.onOpenLink} onOpenFile={messageHandlers.onOpenFile} onOpenFolder={messageHandlers.onOpenFolder}
                    onRequestBranch={messageHandlers.onRequestBranch} onFiles={messageHandlers.onFiles}
                    onInspect={messageHandlers.onInspect} inspecting={performance.selected === m.id}
                    />
            ))))}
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
          <div className="jumplatest-row">{tr(lastPromptOff || awayFromBottom ? (<div className="jumplatest-group">{tr(lastPromptOff ? (<button type="button" className="jumplatest jumplatest--prompt" data-dir={lastPromptOff} aria-label={tr("Jump to your last prompt")} title={tr("Jump to your last prompt")} onClick={() => scrollToLastPrompt()}>
                <Icon name="arrow-up" size={18}/></button>) : null)}{tr(awayFromBottom ? (<button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}>
                <Icon name="chevron" size={18}/></button>) : null)}</div>) : null)}</div>
          <Composer key="composer" blank={blank} welcome={welcome} chooseFolder={chooseFolder} composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} session={session} onPreview={openPreview} textareaRef={textarea}/>
        </DropZone>
        {tr(!modelSheet && selectedRun && session ? <Suspense fallback={null}><TimeSkipPanel key={selectedRun.id} run={selectedRun} sessionId={session.id} inline={inlinePreview} expanded={expanded} onCompare={setExpanded} onPreview={openPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }}/></Suspense> : null)}
        {tr(!modelSheet && planShown ? (inlinePreview ? <PlanPanel chatId={session?.id}/> :
          <Dialog open sheet title={tr('Plan')} onClose={() => closeTab(planTabId)}><PlanPanel chatId={session?.id}/></Dialog>) : null)}
        {tr(!modelSheet && browserShown && browserView ? <LiveBrowserPanel view={browserView} inline={inlinePreview} onOpenHtmlPreview={openPreview} onClose={() => closeTab(liveBrowserId)}/> : null)}
        {documentPanel}
        {performancePanel}
        {tr(resizeHandle)}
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
        if (!request || !title.trim())
            return;
        branchFrom(request.messageId, title.trim());
        onClose();
    };
    return (<Dialog open={!!request} compact title={tr("Branch from here")} onClose={onClose} actions={<><Btn onClick={onClose}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={!title.trim()} onClick={commit}>{tr("New chat")}</Btn></>}><label className="input-field" htmlFor="branch-chat-name"><span>{tr("Chat name")}</span><input className="st-input" id="branch-chat-name" value={title} autoFocus onFocus={e => e.currentTarget.select()} onChange={e => setTitle(e.target.value)} {...ime.events} onKeyDown={e => {
            if (ime.owns(e))
                return;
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

function useSlashCommands(open: boolean, clear: () => void, setDraft: (value: (draft: string) => string) => void, chatMode?: string): SlashCommand[] {
    const demo = useStore(s => s.library?.mode === 'simulated');
    if (!open) return [];
    const insert = (command: string) => setDraft(value => insertCommand(command, value));
    return [
        { id: 'time-skip', label: '/time-skip', hint: 'Try a change on a copy, check it, and keep it only if it is better', icon: 'branch', run: () => insert('/time-skip ') },
        { id: 'goal', label: '/goal', hint: 'Set a goal and let the assistant keep working until it is done', icon: 'bolt', run: () => insert('/goal ') },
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
/** Whether the reader has words selected inside the transcript: a view that moves under the pointer loses the selection (#3818). */
function readerHasSelection(scroller: HTMLElement): boolean {
    const sel = window.getSelection();
    return !!sel && !sel.isCollapsed && !!sel.anchorNode && scroller.contains(sel.anchorNode) && sel.toString().trim().length > 0;
}
const NO_QUOTES: Quote[] = [];
function cleanQuotePreview(raw: string): string {
    return raw
        .split('\n')
        .filter(line => !/^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(line))
        .map(line => line.replace(/^\s*\|\s*|\s*\|\s*$/g, '').replace(/\s*\|\s*/g, ' · '))
        .join(' ')
        .replace(/\s+/g, ' ')
        .trim();
}
/** The message that goes out: the quoted passages in their fixed form, then the person's words. A command such as /plan goes out as typed. */
function quotedMessage(quotes: readonly Quote[], text: string, numbered = false): string {
    if (!quotes.length || text.startsWith('/')) return text;
    if (!numbered) return composeQuoted(quotes.map(q => q.text), text);
    // #5993: two or more quotes are numbered and say who wrote them; where each came from is kept with the sent message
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
    onSubmit: (rawDraft: string, actions: ComposerHandle, attachments?: ComposerAttachment[]) => void;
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
        let { files } = draftFiles(session?.id);
        if (files.some(f => f.state !== 'ready')) {
            pushToast('info', tr('Wait for your files to finish or remove them to send now.'));
            return;
        }
        // PDF names resolve relative to the chat folder. A change of project
        // must never silently select a different document with the same name.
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
                // The first upload must resolve against a persisted chat, even if the
                // user clicked Send before the workspace save had completed.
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
        // Send can beat the typing debounce. Keep a draft until the first durable save.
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
    const destination = useMemo(() => {
        if (!connection) return '';
        const provider = connection.connection;
        try {
            // Avoid exposing API credentials, paths or query strings.
            const host = new URL(provider.baseUrl).host;
            return host && host !== provider.name ? provider.name + ' · ' + host : provider.name;
        } catch { return provider.name; }
    }, [connection?.connection]);
    const canChat = hasModelToChat({ remote: connection, localLoaded: loaded, nativeReady, remoteSelected: !!remotePick });
    const remoteSelected = !!remotePick, isTimeSkip = timeSkipPrompt(draft) !== null;
    const whileBusy = useStore(s => s.whileBusy), parkedList = useStore(s => (session ? s.parked[session.id] : undefined)) ?? NO_PARKED;
    const waiting = parkedList.length ? parkedList : (!streaming && session?.waitingInputs) || NO_PARKED;
    function restoreWaiting(index: number) {
        if (!session || session.id !== getState().activeSession || getState().openingChat) return;
        const expected = waiting[index];
        if (!expected || !getState().sessions.find(s => s.id === session.id)?.waitingInputs?.some(m => m.id === expected.id)) return;
        const actual = getState().parked[session.id]?.findIndex(m => m.id === expected.id) ?? -1;
        const input = parkedList.length ? takeParked(session.id, actual) : expected;
        if (!input) return;
        setDraft(value => value ? input.text + '\n' + value : input.text);
        writer.flush();
        // On quota failure retain the durable copy. Never discard the only copy
        // merely because the textarea now displays the right text.
        if (readSavedDraft(draftKey) === draftRef.current) forgetWaitingInput(session.id, input.id);
        textareaRef.current?.focus();
    }
    const quoteList = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
    const disputed = useStore(s => !!session && s.sessionSave?.reason === 'conflict' && s.sessionSave.failedIds.includes(session.id));
    const dockPlan = usePlanQuiet(session?.id);
    const currentReply = session?.messages.at(-1);
    const stages = useMemo(() => currentReply?.streaming && !currentReply.timeSkipId && !['running','paused'].includes(dockPlan?.state ?? '')
        ? deriveStages(currentReply.tools, true) : null, [currentReply?.tools, currentReply?.streaming, currentReply?.timeSkipId, dockPlan?.state]);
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
    // A command that runs at once (/compact, /website) clears only the "/..." the person typed to find it, never a message they were writing
    // when they opened the menu with its button (PR #5092 review).
    const commands = useSlashCommands(slashQuery !== null, () => { if (/^\/\S*$/.test(draft)) clearDraft(); }, setDraft, chatMode);
    const matches = slashQuery === null ? [] : commands.filter(c =>
        (c.label !== '/setup' || slashQuery.toLowerCase() === 'setup') && c.label.slice(1).startsWith(slashQuery.toLowerCase()));
    useEffect(() => { setSlashDismissed(false); }, [draft, session?.id]);
    useEffect(() => {
        if (slashQuery === null)
            return;
        const outside = (event: PointerEvent) => {
            if (slashHostRef.current?.contains(event.target as Node) || event.target === textareaRef.current)
                return;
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
        // Blank chat centers the editor in a full-height wrapper. That wrapper
        // must never become the bottom inset for the first message.
        const el = blank ? wrapRef.current?.querySelector<HTMLElement>('.st-composer') : wrapRef.current;
        const host = el?.closest<HTMLElement>('.chatcol');
        if (!el || !host || typeof ResizeObserver === 'undefined')
            return undefined;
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
            {tr(fileError ? <ErrorNotice message={fileError} onDismiss={() => { setFileError(''); textareaRef.current?.focus(); }}/> : null)}
            {tr(chatMode !== 'chat' ? <FolderChip onlySelected={blank && welcome} onPick={chooseFolder} chatId={session?.id} disabled={streaming} hasMessages={(session?.messages.length ?? 0) > 0}/> : null)}
            {!!draft && (draft.length > MAX_DRAFT_LENGTH || recoveryWarning === draftKey) &&
              <div className="chat-dispute" role="status"><Icon name="warning" size={15}/><span>{tr(draft.length > MAX_DRAFT_LENGTH
                ? 'This draft is too long to restore. Shorten it or copy it before closing.'
                : 'Draft recovery is unavailable. Copy your message before closing.')}</span></div>}
            {disputed && session && <div className="chat-dispute" role="status"><Icon name="branch" size={15}/><span>{tr('Another version is available')}</span>
              <Btn size="sm" onClick={() => reviewChat(session.id)}>{tr('Compare versions')}</Btn></div>}
            <PlanDock chatId={session?.id}/>
            {stages && currentReply && <StageChecklist key={currentReply.id} summary={stages} streaming/>}
            <GoalBar chatId={session?.id}/>
            {tr(quoteList.length ? <div className="quotes">{tr(quoteList.map(q => <div className="quote" key={q.id}><button type="button" className="quote__body" title={tr("Go to the quoted message")} onClick={() => jumpToMessage(q.messageId)}><span className="xs muted">{tr(q.role === 'user' ? "Quoting you" : "Quoting the assistant")}</span><span className="quote__text">{cleanQuotePreview(q.text) || q.text}</span></button><IconBtn name="x" size={14} title={tr("Remove this quote")} onClick={() => removeQuote(session!.id, q.id)}/></div>))}</div> : null)}
            {waiting.length > 0 && <div className="parked" role="status">{waiting.map(({id,text,uncertain},i) =>
              <div className="parked__item" key={id}>
                <span className="xs muted">{tr(uncertain ? 'Delivery unconfirmed' : parkedList.length ? 'Waiting to send' : 'Unsent')}</span>
                <span className="parked__text" title={text}>{text}</span>
                {parkedList.length
                  ? <IconBtn name="x" size={14} title={tr('Take back')} onClick={() => restoreWaiting(i)}/>
                  : <Btn size="sm" onClick={() => restoreWaiting(i)}>{tr('Restore draft')}</Btn>}
              </div>)}</div>}
          </div>
          {welcome ? <Suspense fallback={<div className="chat-welcome">
            <p role="status">{tr('Checking your models…')}</p>
            {blank && <div className="welcome-model welcome-model--checking" aria-hidden="true"/>}
          </div>}>
            <ChatWelcome key={draftKey} owner={draftKey} compact={!blank}/>
          </Suspense> : !canChat && !streaming && <ModelRecovery compact/>}
          <div className="st-composer" data-awaiting-answer={awaitingQuestion || undefined} data-drafting={!!draft || undefined}>
          {destination && <div className="composer-destination" role="status">
            <Icon name="link" size={15}/><span>{tr('Messages and included files go to {0}.', [destination])}</span>
          </div>}
          {session && <DraftAttachments key={session.id} owner={session.id} onPreview={onPreview} textarea={textareaRef} streaming={streaming}
            onReattach={() => { if (ownsInput()) fileInput.current?.click(); }} onSendWithout={() => void handleSend(true)}
            hasSelection={!!(photos.length || attachedFiles.length)}
            canSendWithout={!awaitingQuestion && !disputed && canChat && draft.trim() !== '/' && !!(draft.trim() || photos.length || attachedFiles.length)}/>}
          {tr(photos.length ? <ChatPhotos key={session?.id} photos={photos} onRemove={id => { removeChatPhoto(id, session?.id); if (session) rememberDraftCount(session.id); }}/> : null)}
          <textarea key={draftKey} data-chat-owner={session?.id} ref={textareaRef} rows={1} value={draft} disabled={awaitingQuestion} aria-label={tr("Message Strata")}
          aria-describedby={missing ? 'missing-files-status' : welcome ? 'welcome-status' : undefined}
          aria-autocomplete={matches.length ? 'list' : undefined} aria-controls={matches.length ? 'chat-commands' : undefined}
          aria-activedescendant={matches.length ? `chat-command-${selected}` : undefined}
          placeholder={tr(awaitingQuestion ? 'Answer the question above to continue…' : canChat ? 'Message Strata…' : 'You can write your question now…')} onFocus={() => setSlashDismissed(false)} onBlur={() => { ime.current.reset(); if (draftRef.current && !draftRef.current.trim()) setDraft(''); }} onCompositionStart={() => ime.current.compositionStart()} onCompositionEnd={(e) => ime.current.compositionEnd(e.timeStamp)} onPaste={(e) => {
            if (!ownsInput()) { e.preventDefault(); return; }
            // A picture on the clipboard (a screenshot, a copied image) is attached like a dropped file; text pastes as usual.
            const files = pastedFiles(e.clipboardData);
            if (!files.length)
                return;
            e.preventDefault();
            window.dispatchEvent(new CustomEvent(DROP_EVENT, { detail: files }));
        }} onChange={(e) => {
            if (!ownsInput()) return;
            const value = e.target.value;
            setSlashOpen(false);
            setSlashDismissed(false);
            setDraft(value);
        }} onKeyDown={(e) => {
            // A key that belongs to the IME (the Enter that commits a conversion, in the order each engine delivers it) is not ours (#5071).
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
                if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    setCursor((c) => (c + 1) % matches.length);
                    return;
                }
                if (e.key === 'ArrowUp') {
                    e.preventDefault();
                    setCursor((c) => (c - 1 + matches.length) % matches.length);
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
        {streaming && !!photos.length && <p className="xs muted composer__busy-hint" role="status">{tr('Wait for this reply before sending pictures.')}</p>}
        {streaming && !photos.length && !!attachedFiles.length && <p className="xs muted composer__busy-hint" role="status">{tr('Wait for this reply before sending documents.')}</p>}
        {streaming && !photos.length && !attachedFiles.length && !!draft.trim() &&
          <p className="xs muted composer__busy-hint" role="status">{tr(whileBusy === 'wait'
            ? "Your draft stays here until you send it after this reply."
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
      {/* Outside the composer's glass on purpose: a material sampling another
                material blurs an already-blurred backdrop, which Liquid Glass
                prohibits and which doubles the compositor cost for a muddier result.
                The host repeats the composer's padding so the menu keeps its column. */}
      <div id="composer-dictation-slot" className="composer-dictation-slot"/>
      {tr(slashQuery !== null ? (<div className="slashmenu-host" ref={slashHostRef}>
          <SlashMenu query={slashQuery} matches={matches} cursor={selected} onHover={setCursor} onDismiss={dismissCommands} onPick={(c) => {
                dismissCommands();
                c.run();
            }}/>
        </div>) : null)}
    </div>);
}
const Message = memo(MessageView);
function MessageView({ message: m, branchDisabled, onReviewDraft, planApproval, retrySummary, isLast, onInspect, inspecting, onFiles, onEditPrompt, onPreview, onClosePreview, onOpenLink, onOpenFile, onOpenFolder, onRequestBranch, onOpenTimeSkip, timeSkipRun, }: {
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
    timeSkipRun?: TimeSkipRun;
}) {
    const timeSkipDone = !!timeSkipRun?.completedAt, timeSkipReal = !!timeSkipRun?.job;
    useStore(s => s.language);   // memo(): a live language switch changes no prop, so the message subscribes to it and draws its words again
    const streaming = useStore(s => s.streaming);
    const activeSession = useStore(s => s.activeSession);
    const chatMode = useStore(s => s.sessions.find(x => x.id === s.activeSession)?.preferences?.mode ?? s.chatDefaults.mode);
    const hostLive = useStore(s => s.connection !== 'offline');
    const hideFailedTools = useStore(s => s.hideFailedTools);   // #7184: Settings > General; its default is features.ts HIDE_FAILED_TOOLS_BY_DEFAULT
    const liveStatus = useLiveStatus(m.role === 'assistant' && m.streaming ? activeSession : null, m.requestId);
    // A reply that proposed a plan shows the plan card in place of its closing text (which is the plan in prose).
    const storedPlan = usePlanQuiet(m.planId ? activeSession : null);
    const waiting = useStore(s => !!(m.streaming && activeSession && s.agentAsks[activeSession]?.length)) ||
        !!m.tools?.some(t => t.state === 'proposed');
    const planCard = !!m.planId && storedPlan?.id === m.planId;
    // A reply with activity lines is drawn piece by piece in the order it came; one without is the plain text it always was.
    const grouped = !!m.blocks?.some(b => b.kind === 'group');
    const workLog = useMemo(() => (m.role === 'assistant' && m.activity?.length ? summarizeWorkLog(m.activity, !!m.streaming) : null), [m.role, m.activity, m.streaming]);
    const sources = useMemo(() => m.streaming || m.role !== 'assistant' ? null : webSummary(m.content, m.tools), [m.streaming, m.role, m.content, m.tools]);
    const stageSummary = useMemo(() => (m.role === 'assistant' ? deriveStages(m.tools, !!m.streaming, !!m.stopped) : null), [m.role, m.tools, m.streaming, m.stopped]);
    const [sentTime, setSentTime] = useState(() => relTime(m.at));
    const retryLabel = retrySummary ? 'Retry summary' : 'Retry in new chat';
    const sentQuote = m.role === 'user' ? parseQuoted(m.content) : null;
    // A sent attachment may embed a whole file before this prompt. Never expose
    // that hidden prefix through Copy, Quote, a Markdown view or a file fallback.
    const displayText = visiblePrompt(m, sentQuote?.reply);
    const contentRef = useRef(m.content);
    contentRef.current = m.role === 'user' ? displayText : m.content;
    const handleOpenFile = useCallback((filePath: string, fileName: string) => onOpenFile(filePath, fileName, contentRef.current), [onOpenFile]);
    // #5993: which of this message's numbered quotes still have their source message in the chat ('1' / '0' each; '' when it has none), so a deleted source shows its label without the jump
    const quoteSourcesHere = useStore(s => m.quotes?.length ? m.quotes.map(q => s.sessions.find(x => x.id === activeSession)?.messages.some(y => y.id === q.messageId) ? '1' : '0').join('') : '');
    if (m.role === 'user') {
        const followUp = isLiveFollowUp(m);
        return (<div className={cx('st-msg st-msg--user', followUp && 'st-msg--follow-up')} data-plan-approval={planApproval || undefined} data-message-id={m.id} onMouseEnter={() => setSentTime(relTime(m.at))} onFocus={() => setSentTime(relTime(m.at))}>
        <div className="st-bubble">{planApproval && <Icon name="check" size={15}/>}{m.attachments?.length ? <SentAttachments message={m} sessionId={activeSession ?? undefined} onPreview={onPreview}/> : null}{tr(m.photos?.length ? <ChatPhotos photos={m.photos}/> : null)}{sentQuote ? <><SentQuotes quotes={sentQuote.quotes} numbered={sentQuote.numbered} sources={m.quotes} exists={id => { const i = m.quotes?.findIndex(q => q.messageId === id) ?? -1; return i >= 0 && quoteSourcesHere[i] === '1'; }}/><span className="st-bubble__text">{displayText}</span></> : m.markdown ? <Markdown text={displayText} onOpenLink={onOpenLink} imageSession={activeSession} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder}/> : <span className="st-bubble__text">{displayText}</span>}</div>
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
            {displayText && <IconBtn name="quote" title={tr("Quote")} onClick={() => activeSession && addQuote(activeSession, displayText, m.id, 'user')}/>}
            <IconBtn name="branch" title={tr("Branch from here")} disabled={branchDisabled} onClick={() => onRequestBranch(m.id)}/>
          </span>
        </div>
      </div>);
    }
    if (planCard && (storedPlan?.state === 'running' || storedPlan?.state === 'paused') &&
        !m.error && !m.deliverables?.length && !m.reasoning && !m.artifacts?.length && !m.media?.length) return null;
    const recoverable = !!(m.interrupted || m.stopped);
    const toolRows = m.tools?.filter(t => t.state !== 'proposed' && (t.name !== 'todo_write' || t.state === 'error') && shownToolCard(t, grouped, hideFailedTools)) ?? [];
    const finishedWork = !m.streaming && !m.error && !m.stopped && stageSummary && !planCard && !m.timeSkipId;
    const finalBlock = finishedWork && grouped && m.blocks?.at(-1)?.kind === 'text' ? m.blocks.length - 1 : -1;
    const split = finishedWork && !grouped && m.finalTextAt && m.content.slice(m.finalTextAt).trim() ? m.finalTextAt : 0;
    const answerText = m.streaming ? '' : visibleAnswer(m);
    const renderBlock = (b: NonNullable<ChatMessage['blocks']>[number], i: number) => b.kind === 'group'
        ? <ActivityLine key={b.id} group={b} sessionId={activeSession ?? ''} onPreview={onPreview}/>
        : <Markdown key={i} incomplete={recoverable} text={b.text} onOpenLink={onOpenLink} imageSession={activeSession} previewId={`${m.id}-b${i}`} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder}/>;
    if (m.unsent && activeSession) return <UnsentMessage owner={activeSession} messageId={m.id} last={isLast} onReview={onReviewDraft}/>;
    const failedRemote = isLast && !m.planRun && m.error && m.errorCode === 'remote-unavailable' && m.failedRemote;
    const hasRecovery = !!m.error && isLast && (!!failedRemote || !!contextRecovery(m.errorCode, chatMode).onRetry);
    return (<div className="st-msg st-msg--assistant" data-message-id={m.id} data-last={isLast || undefined} data-streaming={m.streaming || undefined} data-error={m.error ? 'true' : undefined}>
      {activeSession && (m.memoriesUsed?.length || m.handoffLimits) ? <ContextDisclosure message={m} sessionId={activeSession}/> : null}
      {tr(m.reasoning ? <ReasoningBlock message={m} workSteps={workLog?.steps}/> : null)}
      {stageSummary && !m.streaming && !planCard && !m.timeSkipId &&
        <StageChecklist summary={stageSummary} streaming={false} finishedDurationMs={m.durationMs ?? workLog?.totalDurationMs}>
          {finalBlock > 0 && m.blocks!.slice(0, finalBlock).map(renderBlock)}
          {split > 0 && <Markdown text={m.content.slice(0, split)} onOpenLink={onOpenLink} imageSession={activeSession}/>}
          {toolRows.map(t => <ToolCard key={t.id} tool={t}/>)}
        </StageChecklist>}
      {toolRows.filter(t => !stageSummary || (m.streaming && (t.state === 'error' || t.state === 'denied')))
        .map(t => <ToolCard key={t.id} tool={t}/>)}

      {tr(!(m.timeSkipId && timeSkipReal && !timeSkipDone) && (m.content || m.error || (!stageSummary && !m.reasoning && hasMeaningfulWorkSteps(workLog?.steps)) || !m.streaming || !liveStatus || !!m.drafts?.length) ? <div className="st-bubble">
        {tr(planCard ? <PlanCard chatId={activeSession} planId={m.planId!}/> : null)}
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
        {tr(!stageSummary && !waiting && !m.reasoning && workLog && hasMeaningfulWorkSteps(workLog.steps) ? <details className="activity-history"><summary className="worklog-summary" data-live={m.streaming || undefined}><span className="worklog-summary__label">{tr('Work log')}</span>{tr(workLog.totalDurationMs >= 500 ? <span className="worklog-summary__time">{formatStepDuration(workLog.totalDurationMs)}</span> : null)}<Icon name="chevron" size={12} className="worklog-summary__chev"/><span className="worklog-summary__count">{tr(workLog.steps.length === 1 ? '1 step' : '{0} steps', [workLog.steps.length])}</span></summary><ol className="worklog-list">{tr(workLog.steps.map(step => <li key={step.key} className="worklog-step" data-kind={step.kind} data-live={step.live || undefined}><span className="worklog-step__dot" aria-hidden="true"><Icon name={step.icon} size={12}/></span><span className="worklog-step__body"><span className="worklog-step__title">{tr(step.title)}</span>{tr(step.badge ? <span className="worklog-step__badge">{tr(step.badge)}</span> : null)}</span>{tr(step.durationMs ? <span className="worklog-step__dur">{formatStepDuration(step.durationMs)}</span> : null)}</li>))}</ol></details> : null)}
        {grouped && !planCard && !m.timeSkipId && (finalBlock > 0 ? renderBlock(m.blocks![finalBlock], finalBlock) : m.blocks!.map(renderBlock))}
        {tr(m.content && !planCard && !grouped ? (<Markdown incomplete={recoverable || !!m.error} text={m.timeSkipId && !timeSkipReal ? hostLive ? tr('This was a sample run made while the app could not reach its host.') : timeSkipDone ? tr('The result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.') : tr('Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.') : split ? m.content.slice(split) : m.content} onOpenLink={onOpenLink} imageSession={activeSession} previewId={m.id} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder}/>) : null)}
        {/* a file or command the model is writing right now: its name, growing size and the last lines of it (live data from the host, see ToolDraft) */}
        {tr(m.streaming && m.drafts?.length && !planCard ? <DraftLines drafts={m.drafts} sessionId={activeSession ?? ''} onPreview={onPreview}/> : null)}
        {/* the caret follows the text being written; after an activity line it hung on a row of its own and the reply jumped when the text went on */}
        {tr(m.streaming && !waiting && liveStatus?.phase === 'answering' && m.content && !m.drafts?.length && (!grouped || m.blocks!.at(-1)?.kind === 'text') ? <span className="caret" aria-hidden="true"/> : null)}
      </div> : null)}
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
      {tr(m.streaming && m.deliverables?.length && !m.timeSkipId ? <WorkingFiles files={m.deliverables} sessionId={activeSession ?? ''} onPreview={onPreview}/> : null)}
      {tr(m.skills?.length && !m.streaming ? <SkillsUsed skills={m.skills}/> : null)}
      {tr(m.deliverables?.length && !m.streaming ? <div className="deliverables">{m.deliverables.length >= COMPACT_FILES_FROM ? <FilesSummary files={m.deliverables} answer={m.content} sessionId={activeSession ?? ''} onPreview={onPreview}/> : m.deliverables.map(f => <FileCard key={f.path} file={f} sessionId={activeSession ?? ''} onPreview={onPreview}/>)}</div> : null)}
      {tr(m.streaming && !waiting && !stageSummary && isLast && !m.timeSkipId && !(liveStatus?.code === 'goal-step' && m.planRun) ? <StatusLine sessionId={activeSession} requestId={m.requestId} showingDraft={!planCard && !!m.drafts?.length}/> : null)}

      {tr(m.timeSkipId && timeSkipReal && !timeSkipDone && timeSkipRun ? <Suspense fallback={null}><TimeSkipWorking run={timeSkipRun} sessionId={activeSession ?? ''}/></Suspense> : m.timeSkipId && (!timeSkipReal || (timeSkipRun?.job?.files?.length ?? 0) > 0) ? <button className="timeskip-chat-card" onClick={() => onOpenTimeSkip(m.timeSkipId!)}><Icon name="branch" size={20}/><span><strong>{tr("Time-skip")}</strong><span>{tr(timeSkipDone ? 'Result ready · compare versions' : 'Revising · follow progress')}</span></span><Icon name="chevron" size={16} className="timeskip-card-arrow"/></button> : null)}
      {tr(m.media?.length ? <ChatMedia items={m.media} onPreview={onPreview}/> : null)}
      {tr(m.artifacts?.length ? <ChatArtifacts items={m.artifacts} onPreview={onPreview} onFiles={onFiles}/> : null)}

      {tr(!m.streaming && !m.timeSkipId && !planCard && (recoverable || m.content || (m.error && !hasRecovery)) ? (<div className="st-msg__meta">
          <span className="st-msg__actions">
            {answerText && <CopyBtn text={answerText} label="Response" title="Copy response" size={16}/>}
            {recoverable && m.content && isLast && !m.tools?.length && !m.planRun && <Btn size="sm" icon="play" title={tr('Send a new request to continue this answer.')} disabled={streaming} onClick={() => void continueLast()}>{tr('Ask to continue here')}</Btn>}
            {!hasRecovery && !(m.planRun && m.error) && (m.error || m.stopped ? <Btn icon="refresh" size="sm" disabled={streaming} onClick={() => void retryLast(m.id)}>{tr(retryLabel)}</Btn> :
                <IconBtn name="refresh" title={tr(retryLabel)} size={16} disabled={streaming} onClick={() => void retryLast(m.id)}/>)}
            {answerText && <>
                <IconBtn name="quote" title={tr("Quote")} size={16} onClick={() => activeSession && addQuote(activeSession, answerText, m.id, 'assistant')}/>
                <IconBtn name="branch" title={tr("Branch from here")} size={16} disabled={branchDisabled} onClick={() => onRequestBranch(m.id)}/>
            </>}
          </span>
          {!m.local && (m.tokens != null || m.tps || m.promptTps || m.durationMs || m.ttftMs != null || m.inputTokens != null) && <ReplyStats message={m} onInspect={onInspect} inspecting={inspecting}/>}
        </div>) : null)}
    </div>);
}
/** Reconnect only performs discovery. A new generation always requires a separate action. */
function RemoteFailure({ message }: { message: ChatMessage }) {
    const selection = useStore(s => s.remoteModel);
    const connection = useStore(s => chosenRemote(s.providers, s.remoteModel)?.connection);
    const observed = useRemoteHealth(selection);
    const retryId = useStore(s => message.retriedIn && s.sessions.some(row => row.id === message.retriedIn && !row.trashedAt) ? message.retriedIn : null);
    const problem = message.content ? tr('Reply interrupted · Partial answer') : tr('The model server did not respond.');
    const detail = observed?.detail ?? message.errorDetail ?? message.error;
    if (retryId) return <div className="chat-interrupted" role="status">
        <span>{problem}</span>
        <Btn size="sm" icon="chat" onClick={() => go('chat', retryId)}>{tr('Open retry')}</Btn>
    </div>;
    if (!connection || !selection || !sameRemote(message.failedRemote, selection))
        return <ErrorNotice message={problem} detail={message.errorDetail ?? message.error} action="Retry in new chat" onRetry={() => void retryLast(message.id)}/>;
    if (observed?.health === 'available') return <div className="chat-interrupted" role="status">
        <span>{message.content ? problem + ' · ' : ''}{tr('Connection restored.')}</span>
        <Btn size="sm" icon="refresh" onClick={() => void retryLast(message.id)}>{tr('Retry in new chat')}</Btn>
    </div>;
    const missing = observed?.health === 'missing';
    return <ErrorNotice message={missing && !message.content ? tr('The server responded but did not list this model. Check the model ID.') : problem}
        detail={missing && message.content ? tr('The server responded but did not list this model. Check the model ID.') : missing ? undefined : detail}
        next={missing ? undefined : tr('Check the server address and make sure the model is running.')}
        action={observed?.health === 'checking' ? 'Checking…' : 'Reconnect'}
        onRetry={() => void reconnectRemote(connection, selection)}
        secondary={observed?.detail ? { label: 'Retry in new chat', onClick: () => void retryLast(message.id) } : undefined}/>;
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
        {summary || tr('Reply details')}<Icon name="panel" size={13}/>
    </button>;
}
/** The passages a sent message quoted, one or two lines each; a click shows the rest. */
function SentQuotes({ quotes, numbered, sources, exists }: { quotes: string[]; numbered?: { n: number; role: 'user' | 'assistant' }[]; sources?: QuoteSource[]; exists?: (id: string) => boolean }) {
    const [open, setOpen] = useState(false);
    // #5993: the numbered form labels each quote ("Quote 1 · you") and, while its source message is still in the chat, jumps to it (also after a restart)
    if (numbered) return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => {
        const n = numbered[i]?.n ?? i + 1, role = numbered[i]?.role ?? 'user', source = sources?.find(s => s.n === n);
        const label = tr(role === 'user' ? "Quote {0} · you" : "Quote {0} · the assistant", [n]);
        const canJump = !!source && !!exists?.(source.messageId);
        return <div key={i} className="sent-quote sent-quote--numbered">{canJump ? <button type="button" className="sent-quote__label" title={tr("Go to the quoted message")} onClick={() => jumpToMessage(source!.messageId)}>{label}</button> : <span className="sent-quote__label xs muted">{label}</span>}<button type="button" className="sent-quote__text" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}>{q}</button></div>;
    })}</div>;
    return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => <button type="button" key={i} className="sent-quote" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}><span className="xs muted">{tr("Quoted")}</span><span className="sent-quote__text">{q}</span></button>)}</div>;
}
/**
 * A tool call, with the grant it needs. Approvals are per action and per turn —
 * the model never gets standing permission.
 */
function ToolCard({ tool: t }: {
    tool: ToolCall;
}) {
    const running = t.state === 'running';
    return <details className="disclosure tool-summary" data-running={running || undefined}><summary><Icon name="chevron" size={14}/>{tr(t.verb ?? t.name)}{t.target ? <><span>·</span><span className="tool-summary__target" title={t.target}>{t.target}</span></> : null}<span>·</span>{running ? <span className="tool-summary__run" role="status">{tr("Running\u2026")}</span> : <><Icon name={t.state === 'denied' || t.state === 'error' ? 'x' : 'check'} size={14}/>{tr(t.state === 'denied' ? 'Denied' : t.state === 'error' ? 'Failed' : t.live && t.state === 'done' && t.approved ? 'Approved' : 'Done')}</>}</summary><div><code>{t.preview}</code><p className="small muted">{tr(t.result ?? t.effect)}</p></div></details>;
}
export { cx };
