import {useReadAloud} from '../lib/read-aloud';
import { FloatingMenu } from '../components/FloatingMenu';
import { ChatTelemetry } from '../components/TelemetryPopover';
import { WebSearchDialog } from '../components/WebSearchDialog';
import { BtwReplies } from '../components/BtwReplies';
import {localeTag} from '../lib/i18n';
import { tr } from '../lib/i18n';
import { sessionTitle } from '../lib/session-title';
import { UsageDashboard } from '../components/UsageDashboard';
import { lazyScreen } from '../lib/lazy-screen';
import { measureFrame } from '../lib/overlay-place';
import { timeSkipPrompt, timeSkipTabId, type TimeSkipRun } from '../lib/time-skip';
import { ChatToolbar } from '../components/ChatToolbar';
import { ArtifactCard } from '../components/ArtifactCard';
import { ChatMedia } from '../components/ChatMedia';
import { closePreviewTab } from '../lib/preview-tabs';
import { endPreviewDeferral, previewsDeferred } from '../lib/recovery';
import { syncDraftToResume } from '../lib/ui-resume';
import { messageArtifacts, openItem, syncArtifacts } from '../lib/preview-merge';
import { createImeGuard } from '../lib/ime-enter';
import { useImeKeys } from '../lib/ime-keys';
import { allCodePreviews, mainCodePreview, setSelectedPreviewId } from '../lib/code-preview';
import { ArtifactPanel } from '../components/ArtifactPanel';
import { LiveBrowserPanel } from '../components/LiveBrowserPanel';
import { browserTabId, closeBrowserSession, useBrowserView } from '../lib/browser-view';
import { PreviewResizeHandle } from '../components/PreviewResizeHandle';
import { DEFAULT_PREVIEW_FRACTION, PREVIEW_SPLIT_KEY, previewWidth } from '../lib/preview-layout';
import { ComposerControls } from '../components/ComposerControls';
import { ChatPhotos } from '../components/ChatPhotos';
import { useChatPhotos, removeChatPhoto } from '../lib/chat-photos';
import { nativeState, useNative } from '../lib/native';
import { COMPACT_FILES_FROM, fileAction, mainResult, previewOf } from '../lib/deliverables';
import { noModelNotice } from '../lib/no-model';
import { ReasoningBlock } from '../components/ReasoningBlock';
import { StageChecklist, deriveStages } from '../components/StageChecklist';
import { StatusLine } from '../components/StatusLine';
import { api } from '../lib/client';
import { GoalBar } from '../components/GoalBar';
import { PlanCard, PlanPanel, QueuedMessages } from '../components/PlanCard';
import { FolderChip } from '../components/FolderChip';
import { DropZone, DROP_EVENT, pastedFiles } from '../components/DropZone';
import { ActivityLine, DraftLines, FileCard, FilesSummary, SkillsUsed, WorkingFiles } from '../components/Deliverables';
import { queueMessage, usePlan, usePlanQuiet } from '../lib/plan';
import { plainFailureText } from '../lib/plain-errors';
import { contextRecovery } from '../lib/context-recovery';
import { useLiveStatus } from '../lib/live-status';
import { formatStepDuration, hasMeaningfulWorkSteps, summarizeWorkLog } from '../lib/work-log';
import { ApprovalDock } from '../components/ApprovalCard';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import { openExternal } from '../lib/open-external';
import { busyPlan, isLiveFollowUp, parkedReady } from '../lib/while-busy';
import { composeNumbered, composeQuoted, parseQuoted, rememberQuoteSources, type Quote, type QuoteSource } from '../lib/quotes';
/** Chat — talk to the one loaded model. */
import { memo, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Markdown } from '../components/Markdown';
import { Btn, Dialog, Icon, IconBtn, ErrorNotice, type IconName } from '../components/ui';
import { composerCap, scrollBehavior } from '../lib/responsive';
import { relTime, cx, duration, tokens, tps } from '../lib/format';
import { chosenRemote, hasModelToChat, showNoModelHint } from '../lib/composer-model';
import { getState, newSession, addQuote, clearQuotes, removeQuote, createSubagentExample, parkMessage, takeParked, pushToast, setPreviewTabClosed, branchFrom, continueLast, markRead, retryLast, selectSession, rewindTo, sendMessage, stopStreaming, useStore, go, setPreviewPanelClosed, steerMessage } from '../lib/store';
import { CopyBtn, CopyMenuItem, MenuCloseContext } from '../components/CopyBtn';
import { KEYS_UP, PILL_DISTANCE, distanceFromBottom, followAfterScroll, wheelLeavesBottom } from '../lib/follow-scroll';
import { getSlashCommands } from '../lib/commands';
import { navigate, useLocation } from '../lib/router';
import { composerSends } from '../lib/shortcut-bindings';
import type { ChatMessage, Session, ToolCall } from '../lib/types';
import { shownToolCard } from '../lib/tool-cards';
// The Time-skip panel and its progress card are only drawn in a chat that has a Time-skip run: their code loads then (and a few seconds after start, see main.tsx).
const TimeSkipPanel = lazyScreen(() => import('../components/TimeSkipPanel'), (m) => m.TimeSkipPanel);
const TimeSkipWorking = lazyScreen(() => import('../components/TimeSkipWorking'), (m) => m.TimeSkipWorking);
/** Tell the toolbar button which of "Pause for update" and "Resume agents" it is now. */
function announcePaused(paused: boolean) { window.dispatchEvent(new CustomEvent('strata:agents-paused', { detail: paused })); }
/** Whether the host still holds the pause; true when it cannot be asked, so the person is never left without a Resume. */
async function hostIsPaused() {
    try { return (await api.get<{ paused?: boolean }>('/api/agent/status')).paused === true; } catch { return true; }
}
/** Save progress and pause all agents (#7099). Resolves true while the host is paused afterwards. */
async function pauseForUpdate(): Promise<boolean> {
    pushToast('info', 'Saving agent work and preparing the update…');
    try {
        const result = await api.post<{ checkpoint: string; receipts: { chatId: string; helperId?: string }[] }>('/api/chat/pause-for-update', {});
        const agents = result.receipts.map(row => (row.helperId ?? row.chatId) + ' · ');
        pushToast('info', 'Agent work saved. Ready for update.', [...agents, result.checkpoint].join('\n'));
        announcePaused(true);
        return true;
    } catch (error) {
        pushToast('error', 'Update preparation failed', error instanceof Error ? error.message : String(error));
        const paused = await hostIsPaused();
        announcePaused(paused);
        return paused;
    }
}
/** Lift a pause nobody followed with an update (#7099). */
async function resumeAfterUpdate(): Promise<boolean> {
    try {
        await api.post('/api/chat/resume-after-update', {});
        pushToast('info', 'Agent work resumed.');
        announcePaused(false);
        return true;
    } catch (error) {
        pushToast('error', 'Could not resume agent work', error instanceof Error ? error.message : String(error));
        return false;
    }
}

export function ChatScreen() {
    const location = useLocation();
    const sessions = useStore((s) => s.sessions);
    const activeId = useStore((s) => s.activeSession);
    const library = useStore((s) => s.library);
    const streaming = useStore((s) => s.streaming);
    const whileBusy = useStore(s => s.whileBusy);
    const setup = useStore(s => s.setup);
    const setupFlag = useStore(s => s.setupOpen);
    const setupVisible = location.route === 'setup' || setupFlag || !!setup && !setup.complete && !setup.dismissed;
    const session: Session | null = useMemo(() => {
        const wanted = location.param ?? activeId;
        return sessions.find((s) => s.id === wanted) ?? sessions[0] ?? null;
    }, [sessions, activeId, location.param]);
    /* A conversation you are watching is read by definition — including while a
       reply streams into it. Without this, switching away from a session that
       answered you would mark it unread. */
    const messageCount = session?.messages.length ?? 0;
    useEffect(() => {
        if (session && session.id === activeId && !streaming)
            markRead(session.id);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session?.id, messageCount, streaming]);
    const parked = useStore(s => (session ? s.parked[session.id] : undefined));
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
    // Messages parked while an answer was written (Send after, Interrupt) go one by one, each when the chat is quiet again,
    // and only from the chat that is also the active one: sendMessage sends to that one (#5806, parkedReady).
    useEffect(() => {
        if (!session || !parkedReady(session.id, activeId, streaming, parked?.length ?? 0))
            return;
        const next = takeParked(session.id);
        if (next !== undefined)
            void sendMessage(next);
    }, [streaming, parked?.length, session?.id, activeId]);
    const composerRef = useRef<ComposerHandle | null>(null);
    const steering = useRef(new Set<string>());
    const [searchChat,setSearchChat]=useState<string|null>(null);
    const [webSearch,setWebSearch]=useState<(import('../lib/types').WebSearchResult & {sessionId:string})|null>(null);
    useEffect(()=>{if(webSearch&&webSearch.sessionId!==session?.id)setWebSearch(null);if(searchChat&&session?.id&&searchChat!==session.id)setSearchChat(null);},[session?.id]);
    function openSearch(){const id=session?.id??newSession({draft:composerRef.current?.getDraft() ?? ''}).id;setSearchChat(id);}
    const searchDialog=<WebSearchDialog open={!!searchChat} sessionId={searchChat} onClose={()=>setSearchChat(null)} onUse={result=>{if(searchChat)setWebSearch({...result,sessionId:searchChat});}}/>;
    const searchControls=<div className="row chat-reference-controls"><Btn size="sm" icon="search" disabled={streaming} onClick={openSearch}>{tr('Search web')}</Btn><Btn size="sm" icon="skills" onClick={()=>navigate('skills')}>{tr('Skills')}</Btn>{webSearch?<><span className="xs muted">{tr('Search references ready · tools off for this answer')}</span><Btn size="sm" onClick={()=>setWebSearch(null)}>{tr('Remove references')}</Btn></>:null}</div>;
    useEffect(() => {
        if (session && session.id !== activeId)
            selectSession(session.id);
    }, [session?.id, activeId]);
    const splitRef = useRef<HTMLDivElement>(null);
    const [splitWidth, setSplitWidth] = useState(0);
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
    useEffect(() => {
        if (!splitRef.current)
            return;
        const ro = new ResizeObserver(entries => setSplitWidth(entries[0].contentRect.width));
        ro.observe(splitRef.current);
        return () => ro.disconnect();
    }, [session?.id]);
    const [expanded, setExpanded] = useState(false);
    useEffect(() => { setExpanded(false); }, [session?.id]);
    useEffect(() => {
        if (!expanded)
            return;
        const exit = (e: KeyboardEvent) => {
            if (e.key === 'Escape')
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
    const planRunId = plan?.state === 'running' ? plan.id : '';
    useEffect(() => { if (planRunId && planTabId && !session?.closedPreviews?.includes(planTabId)) setSelectedPreview(planTabId); }, [planRunId]);
    const browserView = useBrowserView(session?.id);
    const liveBrowserId = session ? browserTabId(session.id) : '';
    const browserTab = browserView?.active ? [{ id: liveBrowserId, title: tr('Browser'), icon: 'computer' as const, controls: 'browser-content' }] : [];
    const browserShown = browserTab.length > 0 && selectedPreview === liveBrowserId;
    const latestBrowserStepId = browserView?.active ? (browserView.steps.at(-1)?.id ?? 'active') : '';
    const seenBrowserStepRef = useRef<string>('');
    useEffect(() => {
        if (!session || !liveBrowserId || !latestBrowserStepId) return;
        const key = `${session.id}:${latestBrowserStepId}`;
        if (seenBrowserStepRef.current === key) return;
        seenBrowserStepRef.current = key;
        endPreviewDeferral();
        setPreviewTabClosed(session.id, liveBrowserId, false, liveBrowserId);
        setSelectedPreview(liveBrowserId);
    }, [session?.id, liveBrowserId, latestBrowserStepId]);
    // The chat shows every run of this chat (a running one has no files yet, so no tab); the sidebar tabs only those with something to compare.
    const allTimeSkipRuns = session?.timeSkips ?? [];
    const extraTabs = [...browserTab, ...runTabs, ...planTab];
    const resolvedPreview = selectedPreview && (previews.some(p => p.id === selectedPreview) || extraTabs.some(t => t.id === selectedPreview))
        ? selectedPreview
        : null;
    const selectedRun = timeSkipRuns.find(run => timeSkipTabId(run.id) === resolvedPreview);
    const inlinePreview = splitWidth >= (selectedRun || planShown || browserShown ? 760 : 840);
    const paneWidth = previewWidth(splitWidth, previewFraction);
    const splitStyle = inlinePreview && resolvedPreview && !expanded ? { gridTemplateColumns: `minmax(0,1fr) ${paneWidth}px` } : undefined;
    const resizeHandle = !setupVisible && inlinePreview && resolvedPreview && !expanded ? <PreviewResizeHandle container={splitRef} total={splitWidth} fraction={previewFraction} onChange={setPreviewFraction} controls={selectedRun ? 'time-skip-content' : planShown ? 'plan-content' : browserShown ? 'browser-content' : 'artifact-content'}/> : null;
    const runCount = timeSkipRuns.length;
    const previewCount = session?.messages.reduce((n, m) => n + (m.artifacts?.length ?? 0), 0) ?? 0;
    useEffect(() => {
        const raw = [
            ...(session?.messages.flatMap(m => m.artifacts ?? []) ?? []),
            ...(session?.messages.flatMap(m => (m.role === 'assistant' && !m.streaming && m.content ? allCodePreviews(m.id, m.content) : [])) ?? []),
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
        if (id?.startsWith('time-skip:') && timeSkipRuns.some(r => timeSkipTabId(r.id) === id) && !session?.closedPreviews?.includes(id) && !(session && previewsDeferred(session.id)))
            setSelectedPreview(id);
    }, [session?.id, runCount]);
    useEffect(() => () => localUrls.current.forEach(url => URL.revokeObjectURL(url)), []);
    function openPreview(item: PreviewArtifact) {
        endPreviewDeferral();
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
    const reader = useReadAloud(session?.id);
    const replyWasStreaming = useRef<Map<string, boolean>>(new Map());
    const lastReply = [...(session?.messages ?? [])].reverse().find(m => m.role === 'assistant');
    useEffect(() => {
        if (!session || !lastReply) return;
        const before = replyWasStreaming.current.get(lastReply.id);
        replyWasStreaming.current.set(lastReply.id, !!lastReply.streaming);
        if (before !== true || lastReply.streaming || lastReply.error) return;
        if (!session.preferences?.remoteModel && !session.showcase && !lastReply.demo && lastReply.content)
            void reader.speak(lastReply.content);
        const main = mainResult(lastReply.deliverables, lastReply.content);
        // No file to open: one whole HTML page in the answer goes to the sidebar too (a snippet keeps its preview button and lights the header preview cue).
        if (!main) {
            const page = lastReply.blocks?.some(b => b.kind === 'group') ? null : mainCodePreview(lastReply.id, lastReply.content);
            if (page) { openPreview(page); return; }
            const snippets = allCodePreviews(lastReply.id, lastReply.content);
            if (snippets.length) setPreviews(old => syncArtifacts(old, snippets, session?.closedPreviews));
            return;
        }
        const sessionId = session.id;
        void previewOf(sessionId, main).then(item => { if (session.id === sessionId) openPreview(item); }, () => { });
    }, [lastReply?.id, lastReply?.streaming]);
    useEffect(() => { setSelectedPreviewId(setupVisible ? null : resolvedPreview); return () => setSelectedPreviewId(null); }, [resolvedPreview, setupVisible]);
    function closeTab(id: string) {
        if (session && id === liveBrowserId) {
            void closeBrowserSession(session.id);
        }
        const closing = previews.find(p => p.id === id);
        if (closing?.url?.startsWith('blob:')) {
            URL.revokeObjectURL(closing.url);
            localUrls.current = localUrls.current.filter(u => u !== closing.url);
        }
        const next = closePreviewTab([...previews.map(p => ({ id: p.id })), ...extraTabs], selectedPreview, id);
        setPreviews(previews.filter(p => p.id !== id));
        setSelectedPreview(next.selected);
        setPreviewTabClosed(session?.id, id, true, next.selected);
        if (!next.items.length) {
            setExpanded(false);
            requestAnimationFrame(() => textarea.current?.focus());
        }
    }
    function selectPreview(id: string) {
        endPreviewDeferral();
        setSelectedPreview(id);
        setPreviewTabClosed(session?.id, id, false, id);
    }
    const [branchRequest, setBranchRequest] = useState<{ messageId: string; initialTitle: string } | null>(null);
    function requestBranch(messageId: string) {
        setBranchRequest({ messageId, initialTitle: session ? `${sessionTitle(session)} (branch)` : tr('New chat') });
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
        void previewOf(sid, { path: filePath, name: fileName }).then(openPreview, err => fallbackFromMessage(err));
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
    const latestHandlers = useRef({ editPrompt, openPreview, closeTab, openTimeSkip, openLink, openInlineFile, openInlineFolder, requestBranch });
    latestHandlers.current = { editPrompt, openPreview, closeTab, openTimeSkip, openLink, openInlineFile, openInlineFolder, requestBranch };
    const messageHandlers = useMemo(() => ({
        onEditPrompt: (text: string) => latestHandlers.current.editPrompt(text),
        onPreview: (a: PreviewArtifact) => latestHandlers.current.openPreview(a),
        onClosePreview: (id: string) => latestHandlers.current.closeTab(id),
        onOpenTimeSkip: (id: string) => latestHandlers.current.openTimeSkip(id),
        onOpenLink: (url: string) => latestHandlers.current.openLink(url),
        onOpenFile: (filePath: string, fileName: string, messageText?: string) => latestHandlers.current.openInlineFile(filePath, fileName, messageText),
        onOpenFolder: (filePath: string, dirPath: string) => latestHandlers.current.openInlineFolder(filePath, dirPath),
        onRequestBranch: (messageId: string) => latestHandlers.current.requestBranch(messageId),
    }), []);
    const scroller = useRef<HTMLDivElement>(null);
    const focusMode = useStore((s) => s.focus);
    /** Per-conversation scroll offsets, so returning to one restores the view. */
    const scrollPositions = useRef<Map<string, number>>(new Map());
    /* Scrolling back to reread something is normal; being stranded there while a
       reply arrives is not. The pill only appears once you are far enough up that
       the newest message is genuinely off screen. */
    const [awayFromBottom, setAwayFromBottom] = useState(false);
    const [lastPromptOff, setLastPromptOff] = useState<'up' | 'down' | null>(null);
    const promptOffset = (el: HTMLElement | null): 'up' | 'down' | null => {
        if (!el)
            return null;
        const prompts = el.querySelectorAll('.st-msg--user');
        const last = prompts.item(prompts.length - 1);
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
    /** Whether the reader is following the newest message rather than reading back. */
    const pinned = useRef(true);
    /** When the reader last used the wheel, a finger, a key or the scrollbar on the transcript. */
    const readerInput = useRef(0);
    const seenMessages = useRef(0);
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
        el.scrollTo({ top: el.scrollHeight, behavior: smooth && !streamingRef.current ? scrollBehavior() : 'auto' });
        setAwayFromBottom(false);
    }, []);
    const scrollToLastPrompt = useCallback(() => {
        const el = scroller.current;
        if (!el)
            return;
        const prompts = el.querySelectorAll('.st-msg--user');
        const last = prompts.item(prompts.length - 1);
        if (!last)
            return;
        pinned.current = false;
        const vr = el.getBoundingClientRect();
        const mr = last.getBoundingClientRect();
        const topPad = parseFloat(getComputedStyle(el).paddingTop) || 0;
        el.scrollTo({ top: Math.max(0, el.scrollTop + (mr.top - vr.top) - topPad - 16), behavior: scrollBehavior() });
    }, []);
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
    }, [session?.id, session?.messages.length === 0]);
    const textarea = useRef<HTMLTextAreaElement>(null);
    const remote = useStore(s => s.remoteModel), providers = useStore(s => s.providers);
    const apiModel = providers?.connections.find(c => c.id === remote?.connectionId)?.models.find(m => m.id === remote?.modelId);
    const loaded = apiModel ?? library?.variants.find((v) => v.id === library.loaded) ?? null;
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
        const sent = count > seenMessages.current && session?.messages.at(-1)?.role === 'user';
        seenMessages.current = count;
        // Sending a message always brings the reader to it, as it did before; only the answer's growth waits for the reader.
        if (pinned.current && !sent && readerHasSelection(el)) {
            pinned.current = false;
            setAwayFromBottom(distanceFromBottom(el) > PILL_DISTANCE);
        }
        if (pinned.current || sent)
            scrollToLatest();
        setLastPromptOff(promptOffset(el));
    }, [session?.messages.length, session?.messages.at(-1)?.content, scrollToLatest]);
    // Scroll position is remembered per conversation, so returning to one puts you
    // back where you were reading rather than at the top or the bottom.
    useEffect(() => {
        const el = scroller.current;
        if (!el || !session)
            return;
        const saved = scrollPositions.current.get(session.id);
        el.scrollTop = saved ?? (session.showcase ? 0 : el.scrollHeight);
        pinned.current = !session.showcase || saved !== undefined;
        // Deliberately keyed on the conversation only: re-running on every message
        // would fight the follow-the-stream effect above.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session?.id]);
    /** Hands a rewound prompt back to the composer so it can be changed. */
    function editPrompt(text: string) {
        composerRef.current?.setDraft(text);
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
            const atLatest = () => {
                pinned.current = true;
                el.scrollTo({ top: el.scrollHeight, behavior: scrollBehavior() });
            };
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
    }, [focusMode]);
    const nativeReady = useNative(n => !!n?.instances.some(i => i.status === 'ready')), queuedPhotos = useChatPhotos(session?.id);
    const readyForChat = !!loaded || nativeReady;
    const supervised = useStore(s => s.library?.mode === 'real' && !!s.library.loaded && s.engine?.engine.running === true);
    const autonomous = session?.preferences?.agent !== false && (supervised || nativeReady || !!(session?.preferences?.remoteModel ?? remote));
    const numberQuotes = useStore(s => s.numberQuotes);
    function closePreviewPanel() { setPreviewPanelClosed(session?.id); }
    useEffect(() => {
        if (setupVisible || !readyForChat || messageCount)
            return;
        if (scroller.current?.querySelector('.usage-home'))
            textarea.current?.focus({ preventScroll: true });
    }, [setupVisible, readyForChat, session?.id, messageCount]);
    const submit = useCallback((rawDraft: string, actions: { setDraft: (v: string) => void; clearAttachments: () => void; getDraft: () => string }, attachments?: { id: string; name: string; kind: 'text' | 'pdf'; content?: string }[]) => {
        if (/^\/btw(?:\s|$)/i.test(rawDraft.trim())) {
            const text = rawDraft.trim();
            if (!/^\/btw\s+\S/i.test(text) || text.replace(/^\/btw\s+/i, '').length > 4000) {
                pushToast('info', 'Add a side question of 1–4000 characters after /btw.');
                return;
            }
            if (attachments?.length || queuedPhotos.length) {
                pushToast('info', 'Remove attachments before using /btw.');
                return;
            }
            actions.setDraft('');
            void sendMessage(text, { sessionId: session?.id });
            return;
        }
        // While a QuestionCard is waiting above the composer, direct keyboard input to the question card instead of refusing with "still answering" (#6668).
        if (session && getState().agentAsks[session.id]?.length) {
            const askInput = document.querySelector<HTMLInputElement>('.askq .askq__own:not(:disabled)');
            askInput?.focus();
            return;
        }
        const pdfNote = (attachments ?? []).filter(a => a.kind === 'pdf').map(a => `Attached PDF: ${a.name}`).join('\n');
        const extraText = (attachments ?? []).filter(a => a.kind === 'text' && a.content).map(a => a.content).join('\n\n');
        let text = [pdfNote, extraText, rawDraft.trim()].filter(Boolean).join('\n\n');
        if (text === '/pause-for-update') { actions.setDraft(''); actions.clearAttachments(); void pauseForUpdate(); return; }
        if (text === '/resume-agents') { actions.setDraft(''); actions.clearAttachments(); void resumeAfterUpdate(); return; }
        if (!text && !queuedPhotos.length)
            return;
        if (streaming) {
            // Typed while a goal runs: it waits in the queue, shown under the conversation. With no goal running there is nothing to queue behind.
            if (!text || !session)
                return;
            const plan = busyPlan(whileBusy);
            const out = quotedMessage(quotes, text, numberQuotes);
            if (plan === 'steer') {
                const id = session.id;
                const key = `strata.chat-draft.${id}`;
                if (steering.current.has(id)) return;
                steering.current.add(id);
                // Pictures use the ordinary send path. Leave them attached for the parked message.
                const sent = queuedPhotos.length ? Promise.resolve(false) : steerMessage(id, out);
                void sent.then(delivered => {
                    if (!delivered) parkMessage(id, out);
                    if (sessionStorage.getItem(key) === rawDraft || actions.getDraft() === rawDraft) {
                        sessionStorage.removeItem(key);
                        if (getState().activeSession === id) { actions.setDraft(''); actions.clearAttachments(); }
                    }
                    if (getState().quotes[id] === quotes) clearQuotes(id);
                }, error => {
                    pushToast('error', plainFailureText(error instanceof Error ? error.message : String(error)).message);
                }).finally(() => steering.current.delete(id));
                return;
            }
            actions.setDraft('');
            actions.clearAttachments();
            void queueMessage(session.id, out).then(ok => { if (ok) { clearQuotes(session.id); return; } if (!ok) { if (plan === 'goal') { clearQuotes(session.id); parkMessage(session.id, out); return; } actions.setDraft(text); pushToast('info', tr('The assistant is still answering'), tr('Send your message when it has finished.')); } }, e => { actions.setDraft(text); pushToast('error', tr('The message was not queued'), plainFailureText(e instanceof Error ? e.message : String(e)).message); });
            return;
        }
        if(/^\/research(?:\s|$)/.test(text)&&!autonomous){
            text=text.replace(/^\/research(?:\s+|$)/,'').trim();
            actions.setDraft(text);
            if(!webSearch||webSearch.sessionId!==session?.id){openSearch();return;}
            if(!text&&!queuedPhotos.length)return;
        }
        const timeSkip = timeSkipPrompt(text);
        if (timeSkip === '') {
            pushToast('info', 'Add a prompt after /time-skip');
            return;
        }
        if (timeSkip === null) {
            // No model to answer: say so plainly (or show the download), and do not start a run.
            const why = noModelNotice(nativeState(), { libraryLoaded: !!loaded });
            if (why) { pushToast('info', tr(why.title), tr(why.message)); return; }
        }
        actions.setDraft('');
        actions.clearAttachments();
        if (session) clearQuotes(session.id);
        void sendMessage(session ? quotedMessage(quotes, text, numberQuotes) : text, webSearch && webSearch.sessionId === session?.id ? { webSearch } : {});
        setWebSearch(null);
    }, [session, queuedPhotos.length, streaming, whileBusy, quotes, numberQuotes, loaded, webSearch, autonomous]);
    const onComposerKey = useCallback((_e: React.KeyboardEvent) => { }, []);
    if (!session) {
        return (<>
        {searchDialog}
        <ChatToolbar onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate} previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previews} onCloseTab={closeTab} selected={setupVisible ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)}/>
        <div className="chatsplit" style={splitStyle} data-timeskip={!!selectedRun || undefined} ref={splitRef} data-preview={!!resolvedPreview && inlinePreview || undefined} data-expanded={expanded && !!resolvedPreview && inlinePreview || undefined}>
         <DropZone className="chatcol">
          <div className="main__body chat" ref={scroller}>
            {tr(awayFromBottom ? (<button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}>
                <Icon name="chevron" size={18}/></button>) : null)}
            <div className="chat__inner">
              <UsageDashboard loaded={!!loaded} onPickPrompt={(text) => { composerRef.current?.setDraft(text); requestAnimationFrame(() => textarea.current?.focus()); }}/>
            </div>
          </div>
          <Composer onSearch={openSearch} searchControls={searchControls} composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} onKey={onComposerKey} session={session} onPreview={openPreview} textareaRef={textarea}/>
         </DropZone>
        <ArtifactPanel items={previews} onCloseTab={closeTab} selected={setupVisible ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); closePreviewPanel(); }} inline={inlinePreview}/>
         {tr(resizeHandle)}
        </div>
      </>);
    }
    return (<>
      {searchDialog}
      {tr(selection && session ? <button type="button" className="quote-selection" style={{ left: selection.x, top: selection.y }} onMouseDown={e => e.preventDefault()} onClick={() => { addQuote(session.id, selection.text, selection.messageId, selection.role); window.getSelection()?.removeAllRanges(); setSelection(null); }}>{tr("Quote")}</button> : null)}
      <ChatToolbar onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate} previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previews} onCloseTab={closeTab} selected={setupVisible ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)}/>

      {reader.reading && <button type="button" className="st-btn st-btn--sm" onClick={reader.stop}>{tr('Stop reading aloud')}</button>}
      {reader.problem && <span className="inline-error small" role="alert">{reader.problem}</span>}
      {/* The composer belongs to the conversation column, not the window: with
                the context panel open, a full-width composer sat underneath the panel
                and drifted out of alignment with the transcript it belongs to. */}
      <div className="chatsplit" style={splitStyle} data-timeskip={!!selectedRun || undefined} ref={splitRef} data-preview={!!resolvedPreview && inlinePreview || undefined} data-expanded={expanded && !!resolvedPreview && inlinePreview || undefined}>
        <DropZone className="chatcol">
          <div className="main__body chat" ref={scroller} onScroll={(e) => {
            const el = e.currentTarget;
            if (session)
                scrollPositions.current.set(session.id, el.scrollTop);
            // How far you are from the newest message, which decides whether
            // the way back is worth offering.
            // The threshold has to tolerate the height estimate moving under
            // us, or the pill flickers as turns render during a scroll.
            const distance = distanceFromBottom(el);
            pinned.current = followAfterScroll(distance, pinned.current, Date.now() - readerInput.current);
            setAwayFromBottom(distance > PILL_DISTANCE);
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
              {tr(session.messages.length === 0 ? (session.statsAvailable === false ? <p className="small muted">{tr("Editing from an earlier message. Update the prompt below.")}</p> :
            <UsageDashboard loaded={!!loaded} onPickPrompt={(text) => { composerRef.current?.setDraft(text); requestAnimationFrame(() => textarea.current?.focus()); }}/>) : (session.messages.map((m, i) => (<Message key={m.id} message={m} isLast={i === session.messages.length - 1} onEditPrompt={messageHandlers.onEditPrompt} onPreview={messageHandlers.onPreview} onClosePreview={messageHandlers.onClosePreview} onOpenTimeSkip={messageHandlers.onOpenTimeSkip} timeSkipDone={!!allTimeSkipRuns.find(r => r.id === m.timeSkipId)?.completedAt} timeSkipReal={!!allTimeSkipRuns.find(r => r.id === m.timeSkipId)?.job} timeSkipRun={allTimeSkipRuns.find(r => r.id === m.timeSkipId)} onOpenLink={messageHandlers.onOpenLink} onOpenFile={messageHandlers.onOpenFile} onOpenFolder={messageHandlers.onOpenFolder} onRequestBranch={messageHandlers.onRequestBranch}/>))))}
              <QueuedMessages chatId={session.id}/>
              <BtwReplies session={session}/>
            </div>
          </div>
          <div className="jumplatest-row">{tr(lastPromptOff || awayFromBottom ? (<div className="jumplatest-group">{tr(lastPromptOff ? (<button type="button" className="jumplatest jumplatest--prompt" data-dir={lastPromptOff} aria-label={tr("Jump to your last prompt")} title={tr("Jump to your last prompt")} onClick={() => scrollToLastPrompt()}>
                <Icon name="arrow-up" size={18}/></button>) : null)}{tr(awayFromBottom ? (<button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}>
                <Icon name="chevron" size={18}/></button>) : null)}</div>) : null)}</div>
          <Composer onSearch={openSearch} searchControls={searchControls} composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} onKey={onComposerKey} session={session} onPreview={openPreview} textareaRef={textarea}/>
        </DropZone>
        {tr(!setupVisible && selectedRun && session ? <Suspense fallback={null}><TimeSkipPanel key={selectedRun.id} run={selectedRun} sessionId={session.id} inline={inlinePreview} expanded={expanded} onCompare={setExpanded} onPreview={openPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }}/></Suspense> : null)}
        {tr(!setupVisible && planShown ? <PlanPanel chatId={session?.id}/> : null)}
        {tr(!setupVisible && browserShown && browserView ? <LiveBrowserPanel view={browserView} inline={inlinePreview} onOpenHtmlPreview={openPreview} onClose={() => closeTab(liveBrowserId)}/> : null)}
        <ArtifactPanel items={previews} onCloseTab={closeTab} selected={setupVisible || planShown || browserShown ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); closePreviewPanel(); }} inline={inlinePreview}/>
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
function useSlashCommands(clear: () => void, setDraft: (value: string) => void, onSearch:()=>void, autonomous:boolean): SlashCommand[] {
    const demo = useStore(s => s.library?.mode === 'simulated');
    return [
        { id: 'time-skip', label: '/time-skip', hint: 'Try a change on a copy, check it, and keep it only if it is better', icon: 'branch', run: () => setDraft('/time-skip ') },
        { id: 'goal', label: '/goal', hint: 'Set a goal and let the assistant keep working until it is done', icon: 'bolt', run: () => setDraft('/goal ') },
        { id: 'plan', label: '/plan', hint: 'Have the assistant write a plan first; nothing runs until you approve it', icon: 'check', run: () => setDraft('/plan ') },
        { id: 'compact', label: '/compact', hint: 'Summarize the older messages so the chat is faster and has room again', icon: 'layers', run: () => { clear(); void sendMessage('/compact'); } },
        { id: 'research', label: '/research', hint: autonomous?'Search the web, read the pages and answer with sources':'Open Search web to choose a query and attach snippets', icon: 'search', run: () => autonomous?setDraft('/research '):onSearch() },
        { id: 'deepresearch', label: '/deepresearch', hint: 'Compare sources with multiple searches and page reads', icon: 'search', run: () => setDraft('/deepresearch ') },
        { id: 'btw', label: '/btw', hint: 'Interrupt a running agent or ask a side question', icon: 'chat', run: () => setDraft('/btw ') },
        { id: 'loop', label: '/loop', hint: 'Repeat a message every few minutes while this chat is open', icon: 'refresh', run: () => setDraft('/loop 10m ') },
        { id: 'website', label: '/website', hint: 'Open a website in the preview sidebar', icon: 'link', run: () => { clear(); window.dispatchEvent(new Event('strata:open-website')); } },
        { id: 'preview', label: '/preview', hint: 'Open a local file in the preview sidebar', icon: 'file', run: () => { clear(); window.dispatchEvent(new Event('strata:open-preview')); } },
        { id: 'pause-for-update', label: '/pause-for-update', hint: 'Save progress and pause all agents for an update', icon: 'stop', run: () => { clear(); void pauseForUpdate(); } },
        { id: 'resume-agents', label: '/resume-agents', hint: 'Let the paused agents work again', icon: 'refresh', run: () => { clear(); void resumeAfterUpdate(); } },
        ...(demo ? [{ id: 'subagents', label: '/subagents', hint: 'Preview subagent statistics', icon: 'experts' as const, run: () => { clear(); createSubagentExample(); } }] : []),
        ...getSlashCommands().map(command => ({ ...command, run: () => { clear(); command.run(); } }))
    ];
}
function SlashMenu({ query, commands, cursor, onPick, onHover, }: {
    query: string;
    commands: SlashCommand[];
    cursor: number;
    onPick: (c: SlashCommand) => void;
    onHover: (i: number) => void;
}) {
    const matches = commands.filter((c) => c.label.slice(1).startsWith(query.toLowerCase()));
    if (!matches.length) {
        return (<div className="slashmenu">
        <div className="slashmenu__empty small muted">{tr("No command matches \u201C/")}{query}”</div>
      </div>);
    }
    return (<div className="slashmenu" role="listbox" aria-label={tr("Commands")}>
      <div className="slashmenu__label">{tr("Commands")}</div>
      {tr(matches.map((c, i) => (<button key={c.id} type="button" role="option" aria-selected={i === cursor} className="slashmenu__item" data-active={i === cursor} onMouseEnter={() => onHover(i)} onMouseDown={e => e.preventDefault()} onClick={() => onPick(c)}>
          <Icon name={c.icon} size={16}/>
          <span className="slashmenu__name">{tr(c.label)}</span>
          <span className="slashmenu__hint">{tr(c.hint)}</span>
        </button>)))}
    </div>);
}
const NO_PARKED: string[] = [];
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
    setDraft(value: string): void;
    getDraft(): string;
}
interface ComposerAttachment {
    id: string;
    name: string;
    kind: 'text' | 'pdf';
    content?: string;
}
function Composer({ onSearch, searchControls, composerRef, loaded, streaming, onSubmit, onKey, session, onPreview, textareaRef, }: {
    onSearch: () => void;
    searchControls: React.ReactNode;
    composerRef: React.RefObject<ComposerHandle | null>;
    loaded: boolean;
    streaming: boolean;
    onSubmit: (rawDraft: string, actions: { setDraft: (v: string) => void; clearAttachments: () => void; getDraft: () => string }, attachments?: ComposerAttachment[]) => void;
    onKey: (e: React.KeyboardEvent) => void;
    session: Session | null;
    onPreview: (a: PreviewArtifact) => void;
    textareaRef: React.RefObject<HTMLTextAreaElement | null>;
}) {
    const draftKey = `strata.chat-draft.${session?.id ?? 'new'}`;
    const readSavedDraft = (key: string) => {
        const saved = sessionStorage.getItem(key);
        if (saved && !saved.trim()) {
            sessionStorage.removeItem(key);
            return '';
        }
        return saved ?? '';
    };
    const [draft, setDraftState] = useState(() => readSavedDraft(draftKey));
    const draftRef = useRef(draft);
    draftRef.current = draft;
    const [attachedFiles, setAttachedFiles] = useState<ComposerAttachment[]>([]);
    const attachedRef = useRef(attachedFiles);
    attachedRef.current = attachedFiles;
    const persistTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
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
            if (target.scrollHeight > target.clientHeight) {
                target.style.height = `${Math.min(nextCap, target.scrollHeight)}px`;
                return;
            }
            const prev = target.style.height;
            target.style.height = 'auto';
            const next = `${Math.min(nextCap, target.scrollHeight)}px`;
            target.style.height = prev === next ? prev : next;
        });
    }, [textareaRef]);
    useEffect(() => {
        setDraftState(readSavedDraft(draftKey));
        setAttachedFiles([]);
        scheduleResize();
        return () => {
            if (persistTimer.current) {
                clearTimeout(persistTimer.current);
                persistTimer.current = null;
            }
            if (resizeFrame.current) {
                cancelAnimationFrame(resizeFrame.current);
                resizeFrame.current = 0;
            }
        };
    }, [draftKey, scheduleResize]);
    useEffect(() => {
        window.addEventListener('resize', scheduleResize);
        return () => window.removeEventListener('resize', scheduleResize);
    }, [scheduleResize]);
    const persistDraft = useCallback((value: string, immediate: boolean) => {
        if (persistTimer.current) { clearTimeout(persistTimer.current); persistTimer.current = null; }
        if (immediate) {
            if (value) sessionStorage.setItem(draftKey, value);
            else sessionStorage.removeItem(draftKey);
            syncDraftToResume(draftKey, value);
            return;
        }
        persistTimer.current = setTimeout(() => {
            persistTimer.current = null;
            if (value) sessionStorage.setItem(draftKey, value);
            else sessionStorage.removeItem(draftKey);
            syncDraftToResume(draftKey, value);
        }, 250);
    }, [draftKey]);
    const setDraft = useCallback((value: string) => {
        draftRef.current = value;
        setDraftState(value);
        persistDraft(value, value === '');
        scheduleResize();
    }, [persistDraft, scheduleResize]);
    const actionsRef = useRef({ setDraft, getDraft: () => draftRef.current });
    actionsRef.current = { setDraft, getDraft: () => draftRef.current };
    useEffect(() => {
        composerRef.current = actionsRef.current;
        return () => { if (composerRef.current === actionsRef.current) composerRef.current = null; };
    }, [composerRef, setDraft]);
    const clearDraft = useCallback(() => setDraft(''), [setDraft]);
    const clearAttachments = useCallback(() => setAttachedFiles([]), []);
    const handleSend = useCallback(() => onSubmit(draftRef.current, { ...actionsRef.current, clearAttachments }, attachedRef.current), [onSubmit, clearAttachments]);
    const photos = useChatPhotos(session?.id), nativeReady = useNative(n => !!n?.instances.some(i => i.status === 'ready'));
    const defaultMode = useStore(s => s.chatDefaults.mode);
    const chatMode = session?.preferences?.mode ?? defaultMode;
    const remotePick = useStore(s => s.remoteModel), remoteProviders = useStore(s => s.providers);
    const canChat = hasModelToChat({ remote: chosenRemote(remoteProviders, remotePick), localLoaded: loaded, nativeReady });
    const whileBusy = useStore(s => s.whileBusy), parkedList = useStore(s => (session ? s.parked[session.id] : undefined)) ?? NO_PARKED;
    const quoteList = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
    const awaitingQuestion = useStore(s => !!(session && s.agentAsks[session.id]?.length));
    const remote=useStore(s=>s.remoteModel);
    const supervised=useStore(s=>s.library?.mode==='real'&&!!s.library.loaded&&s.engine?.engine.running===true);
    const commands = useSlashCommands(() => { if (/^\/\S*$/.test(draft)) clearDraft(); }, setDraft, onSearch, session?.preferences?.agent!==false&&(supervised||nativeReady||!!(session?.preferences?.remoteModel??remote)));
    const [cursor, setCursor] = useState(0);
    const [fileError, setFileError] = useState('');
    const [slashOpen, setSlashOpen] = useState(false);
    const [slashDismissed, setSlashDismissed] = useState(false);
    const slashHostRef = useRef<HTMLDivElement>(null);
    const ime = useRef(createImeGuard());
    const slashQuery = slashDismissed ? null : slashOpen ? '' : draft.startsWith('/') && !/\s/.test(draft) ? draft.slice(1) : null;
    const matches = slashQuery === null ? [] : commands.filter((c) => c.label.slice(1).startsWith(slashQuery.toLowerCase()));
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
    useEffect(() => {
        setCursor(0);
    }, [slashQuery]);
    const wrapRef = useRef<HTMLDivElement>(null);
    useEffect(() => {
        const el = wrapRef.current;
        const host = el?.closest<HTMLElement>('.chatcol');
        if (!el || !host || typeof ResizeObserver === 'undefined')
            return undefined;
        const syncClearance = () => {
            const wrapBox = el.getBoundingClientRect();
            const scale = el.offsetWidth > 0 && wrapBox.width > 0 ? wrapBox.width / el.offsetWidth : 1;
            const h = Math.ceil(wrapBox.height / scale);
            if (h > 0)
                host.style.setProperty('--st-composer-clearance', `${h + 28}px`);
            const capsule = el.querySelector<HTMLElement>('.st-composer');
            if (capsule && wrapBox.height > 0) {
                const capBox = capsule.getBoundingClientRect();
                const under = Math.max(12, Math.ceil((wrapBox.bottom - capBox.bottom) / scale) + 6);
                host.style.setProperty('--st-under-composer', `${under}px`);
            }
        };
        syncClearance();
        const ro = new ResizeObserver(syncClearance);
        ro.observe(el);
        return () => ro.disconnect();
    }, []);
    return (<div className="composerwrap" ref={wrapRef}>
      <div className="composer">
        <div className="composer__inner">
          <ApprovalDock sessionId={session?.id}/>
          {tr(fileError ? <ErrorNotice message={fileError} action={tr("Dismiss")} onRetry={() => setFileError('')}/> : null)}
          {searchControls}
          {tr(chatMode !== 'chat' ? <FolderChip chatId={session?.id} disabled={streaming} hasMessages={(session?.messages.length ?? 0) > 0}/> : null)}
          <GoalBar chatId={session?.id}/>
          {tr(quoteList.length ? <div className="quotes">{tr(quoteList.map(q => <div className="quote" key={q.id}><button type="button" className="quote__body" title={tr("Go to the quoted message")} onClick={() => document.querySelector(`[data-message-id="${CSS.escape(q.messageId)}"]`)?.scrollIntoView({ block: 'center', behavior: scrollBehavior() })}><span className="xs muted">{tr(q.role === 'user' ? "Quoting you" : "Quoting the assistant")}</span><span className="quote__text">{cleanQuotePreview(q.text) || q.text}</span></button><IconBtn name="x" size={14} title={tr("Remove this quote")} onClick={() => removeQuote(session!.id, q.id)}/></div>))}</div> : null)}
          {tr(parkedList.length ? <div className="parked" role="status">{tr(parkedList.map((text, i) => <div className="parked__item" key={`${i}-${text}`}><span className="xs muted">{tr("Waiting to send")}</span><span className="parked__text" title={text}>{text}</span><IconBtn name="x" size={14} title={tr("Take back")} onClick={() => { const back = takeParked(session!.id, i); if (back !== undefined && !draftRef.current.trim()) setDraft(back); }}/></div>))}</div> : null)}
          <div className="st-composer" data-awaiting-answer={awaitingQuestion || undefined}>
          {tr(attachedFiles.length ? <div className="composer-attachments">{tr(attachedFiles.map(a => <div key={a.id} className="composer-att">{a.content ? <button type="button" className="composer-att__btn" onClick={() => onPreview({ id: a.id, kind: 'markdown', title: a.name, content: a.content! })}><Icon name="file" size={14}/><span>{a.name}</span></button> : <span className="composer-att__btn"><Icon name="file" size={14}/><span>{a.name}</span></span>}<IconBtn name="x" size={12} title={tr("Remove {0}", [a.name])} onClick={() => setAttachedFiles(prev => prev.filter(x => x.id !== a.id))}/></div>))}</div> : null)}
          {tr(photos.length ? <ChatPhotos photos={photos} onRemove={id => removeChatPhoto(id, session?.id)}/> : null)}
          <textarea ref={textareaRef} rows={1} value={draft} disabled={awaitingQuestion} aria-label={tr("Message Strata")} placeholder={tr(awaitingQuestion ? 'Answer the question above to continue…' : canChat ? 'Message Strata…' : 'Load a model to start chatting…')} onFocus={() => setSlashDismissed(false)} onBlur={() => { ime.current.reset(); if (draftRef.current && !draftRef.current.trim()) setDraft(''); }} onCompositionStart={() => ime.current.compositionStart()} onCompositionEnd={(e) => ime.current.compositionEnd(e.timeStamp)} onPaste={(e) => {
            // A picture on the clipboard (a screenshot, a copied image) is attached like a dropped file; text pastes as usual.
            const files = pastedFiles(e.clipboardData);
            if (!files.length)
                return;
            e.preventDefault();
            window.dispatchEvent(new CustomEvent(DROP_EVENT, { detail: files }));
        }} onChange={(e) => {
            const value = e.target.value;
            setSlashOpen(false);
            setSlashDismissed(false);
            draftRef.current = value;
            setDraftState(value);
            persistDraft(value, value === '');
            scheduleResize();
        }} onKeyDown={(e) => {
            // A key that belongs to the IME (the Enter that commits a conversion, in the order each engine delivers it) is not ours (#5071).
            if (ime.current.keyDown({ key: e.key, isComposing: e.nativeEvent.isComposing, keyCode: e.nativeEvent.keyCode }, e.timeStamp))
                return;
            // The command menu owns the keyboard while it is open.
            if (slashQuery !== null && e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                setSlashOpen(false);
                setSlashDismissed(true);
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
                    setSlashOpen(false);
                    setSlashDismissed(true);
                    matches[cursor].run();
                    return;
                }
            }
            onKey(e);
            if (composerSends(e)) {
                e.preventDefault();
                handleSend();
            }
        }}/>
          <div className="st-composer__bar">
            <ComposerControls draft={draft} onDraft={setDraft} session={session} onPreview={onPreview} streaming={streaming} onSlash={() => { setSlashDismissed(false); setSlashOpen(true); requestAnimationFrame(() => textareaRef.current?.focus()); }} onError={setFileError} onAttach={(name, text) => { setAttachedFiles(prev => [...prev, { id: crypto.randomUUID(), name, kind: 'text', content: text }]); requestAnimationFrame(() => textareaRef.current?.focus()); }} onAttachFile={(file) => { setAttachedFiles(prev => [...prev, { id: crypto.randomUUID(), ...file }]); requestAnimationFrame(() => textareaRef.current?.focus()); }}/>
            {streaming ? <>
              {!draft.trim() && <button type="button" className="st-btn st-btn--quiet" title={tr("Interrupt the current conversation")} onClick={() => { setDraft('/btw '); textareaRef.current?.focus(); }}>/btw</button>}
              {(whileBusy !== 'wait' || /^\/btw\s/i.test(draft.trim())) && (!!draft.trim() || !!attachedFiles.length) && <button type="button" className="composer-send" aria-label={tr("Send")} title={tr("Send")} onClick={handleSend}><Icon name="arrow-up" size={17}/></button>}
              <button type="button" className="composer-stop" aria-label={tr("Stop")} title={tr("Stop")} onClick={stopStreaming}><Icon name="stop" size={14}/></button>
            </> : ((!!draft.trim() && draft.trim() !== '/') || photos.length > 0 || attachedFiles.length > 0) ? <button type="button" className="composer-send" aria-label={tr("Send")} title={tr("Send")} disabled={(!canChat && timeSkipPrompt(draft) === null)} onClick={handleSend}><Icon name="arrow-up" size={17}/></button> : null}
          </div>
        </div>
        {streaming && /^\/btw(?:\s|$)/i.test(draft.trim()) ? <p className="xs muted composer__busy-hint" role="status">{tr('Interrupt the running agent. In plain chat, ask a side question.')}</p> : null}
        {tr(streaming && draft.trim() && !/^\/btw(?:\s|$)/i.test(draft.trim()) && whileBusy !== 'wait' ? <p className="xs muted composer__busy-hint" role="status">{tr(whileBusy === 'queue' ? "Enter sends it when the answer is done." : "Enter sends it at the next step, or after the answer if needed.")}</p> : null)}
        {tr(showNoModelHint({ streaming, canChat, hasText: !!draft.trim(), hasPhotos: photos.length > 0, bareSlash: draft.trim() === '/', isTimeSkip: timeSkipPrompt(draft) !== null }) ? <p className="xs muted composer__busy-hint" role="status">{tr("No model is loaded. Load one in Models to send this message.")} <button type="button" className="composer__hint-action" onClick={() => go('models')}>{tr("Models")}</button></p> : null)}
        <ChatTelemetry session={session}/>
        </div>
      </div>
      {/* Outside the composer's glass on purpose: a material sampling another
                material blurs an already-blurred backdrop, which Liquid Glass
                prohibits and which doubles the compositor cost for a muddier result.
                The host repeats the composer's padding so the menu keeps its column. */}
      <div id="composer-dictation-slot" className="composer-dictation-slot"/>
      {tr(slashQuery !== null ? (<div className="slashmenu-host" ref={slashHostRef}>
          <SlashMenu query={slashQuery} commands={commands} cursor={cursor} onHover={setCursor} onPick={(c) => {
                setSlashOpen(false);
                setSlashDismissed(true);
                c.run();
            }}/>
        </div>) : null)}
    </div>);
}
const Message = memo(MessageView);
function MessageView({ message: m, isLast, onEditPrompt, onPreview, onClosePreview, onOpenLink, onOpenFile, onOpenFolder, onRequestBranch, onOpenTimeSkip, timeSkipDone, timeSkipReal, timeSkipRun, }: {
    message: ChatMessage;
    isLast: boolean;
    onEditPrompt: (text: string) => void;
    onPreview: (a: PreviewArtifact) => void;
    onClosePreview: (id: string) => void;
    onOpenLink: (url: string) => void;
    onOpenFile: (filePath: string, fileName: string, messageText?: string) => void;
    onOpenFolder: (filePath: string, dirPath: string) => void;
    onRequestBranch: (messageId: string) => void;
    onOpenTimeSkip: (id: string) => void;
    timeSkipDone: boolean;
    timeSkipReal?: boolean;
    timeSkipRun?: TimeSkipRun;
}) {
    const streaming = useStore(s => s.streaming);
    useStore(s => s.language);   // a live language switch redraws the words of this memoised message
    const activeSession = useStore(s => s.activeSession);
    const hostLive = useStore(s => s.connection !== 'offline');
    const hideFailedTools = useStore(s => s.hideFailedTools);   // #7184: Settings > General; its default is features.ts HIDE_FAILED_TOOLS_BY_DEFAULT
    const liveStatus = useLiveStatus(m.role === 'assistant' && m.streaming ? activeSession : null);
    // A reply that proposed a plan shows the plan card in place of its closing text (which is the plan in prose).
    const storedPlan = usePlanQuiet(m.planId ? activeSession : null);
    const planCard = !!m.planId && storedPlan?.id === m.planId;
    // A reply with activity lines is drawn piece by piece in the order it came; one without is the plain text it always was.
    const grouped = !!m.blocks?.some(b => b.kind === 'group');
    const workLog = useMemo(() => (m.role === 'assistant' && m.activity?.length ? summarizeWorkLog(m.activity, !!m.streaming) : null), [m.role, m.activity, m.streaming]);
    const stageSummary = useMemo(() => (m.role === 'assistant' ? deriveStages(m.tools, !!m.streaming) : null), [m.role, m.tools, m.streaming]);
    const [sentTime, setSentTime] = useState(() => relTime(m.at));
    const sourceLinks=m.webSources?.length?<div className="stack web-reference-sources"><p className="xs muted">{tr('Search references · snippets only')}</p>{m.webSources.map(source=><a key={source.url} href={source.url} target="_blank" rel="noopener noreferrer">{source.title} · {source.url}</a>)}</div>:null;
    const sentQuote = m.role === 'user' ? parseQuoted(m.content) : null;
    const contentRef = useRef(m.content);
    contentRef.current = m.content;
    const handleOpenFile = useCallback((filePath: string, fileName: string) => onOpenFile(filePath, fileName, contentRef.current), [onOpenFile]);
    // #5993: which of this message's numbered quotes still have their source message in the chat ('1' / '0' each; '' when it has none), so a deleted source shows its label without the jump
    const quoteSourcesHere = useStore(s => m.quotes?.length ? m.quotes.map(q => s.sessions.find(x => x.id === activeSession)?.messages.some(y => y.id === q.messageId) ? '1' : '0').join('') : '');
    if (m.role === 'user') {
        const followUp = isLiveFollowUp(m);
        return (<div className={cx('st-msg st-msg--user', followUp && 'st-msg--follow-up')} data-message-id={m.id} onMouseEnter={() => setSentTime(relTime(m.at))} onFocus={() => setSentTime(relTime(m.at))}>
        <div className="st-bubble">{tr(m.photos?.length ? <ChatPhotos photos={m.photos}/> : null)}{sentQuote ? <><SentQuotes quotes={sentQuote.quotes} numbered={sentQuote.numbered} sources={m.quotes} exists={id => { const i = m.quotes?.findIndex(q => q.messageId === id) ?? -1; return i >= 0 && quoteSourcesHere[i] === '1'; }}/><span className="st-bubble__text">{sentQuote.reply}</span></> : m.markdown ? <Markdown text={m.content} onOpenLink={onOpenLink} imageSession={activeSession} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder}/> : <span className="st-bubble__text">{m.content}</span>}</div>
        {sourceLinks}
        <div className="st-msg__meta">
          <time dateTime={m.at} title={tr(new Date(m.at).toLocaleString(localeTag()))}>{tr(sentTime)}</time>
          <span className="st-msg__actions">
            <CopyBtn text={m.content} label="Message" title="Copy message"/>
            <IconBtn name="refresh" title={tr("Rewind to here")} disabled={streaming} onClick={() => {
                const prompt = rewindTo(m.id);
                if (prompt !== null)
                    onEditPrompt(prompt);
            }}/>
            <MessageMenu label={tr("More message actions")}><button role="menuitem" className="menu__item" onClick={() => activeSession && addQuote(activeSession, m.content, m.id, 'user')}>{tr("Quote")}</button><button role="menuitem" className="menu__item" onClick={() => onRequestBranch(m.id)}><Icon name="branch"/>{tr("Branch from here")}</button></MessageMenu>
          </span>
        </div>
      </div>);
    }
    return (<div className="st-msg st-msg--assistant" data-message-id={m.id} data-last={isLast || undefined} data-streaming={m.streaming || undefined} data-error={m.error ? 'true' : undefined}>
      {tr(m.reasoning ? <ReasoningBlock message={m} workSteps={workLog?.steps} totalDurationMs={workLog?.totalDurationMs}/> : null)}
      {tr(stageSummary && !planCard && !m.timeSkipId ? <StageChecklist summary={stageSummary} streaming={!!m.streaming} startedAt={Date.parse(m.at) || Date.now()} finishedDurationMs={m.durationMs ?? workLog?.totalDurationMs}/> : null)}


      {/* In a reply with activity lines the line is the one live cue for a running or finished tool (and the status line below says what it is doing now); the
          card stays only for what needs the person: a question waiting, a denied or failed call. A card that came and went above the text moved the whole reply. */}
      {tr((m.tools ?? []).filter(t => shownToolCard(t, grouped, hideFailedTools)).map((t) => (<ToolCard key={t.id} tool={t}/>)))}

      {tr(!(m.timeSkipId && timeSkipReal && !timeSkipDone) && (m.content || m.error || (!stageSummary && !m.reasoning && hasMeaningfulWorkSteps(workLog?.steps)) || !m.streaming || !liveStatus || !!m.drafts?.length) ? <div className="st-bubble">
        {tr(planCard ? <PlanCard chatId={activeSession} planId={m.planId!}/> : null)}
        {tr(m.error ? (<ErrorNotice message={m.error} detail={m.errorDetail} {...contextRecovery(m.errorCode)}/>) : null)}
        {tr(!stageSummary && !m.reasoning && workLog && hasMeaningfulWorkSteps(workLog.steps) ? <details className="activity-history"><summary className="worklog-summary" data-live={m.streaming || undefined}><span className="worklog-summary__label">{tr('Work log')}</span>{tr(workLog.totalDurationMs >= 500 ? <span className="worklog-summary__time">{formatStepDuration(workLog.totalDurationMs)}</span> : null)}<Icon name="chevron" size={12} className="worklog-summary__chev"/><span className="worklog-summary__count">{tr(workLog.steps.length === 1 ? '1 step' : '{0} steps', [workLog.steps.length])}</span></summary><ol className="worklog-list">{tr(workLog.steps.map(step => <li key={step.key} className="worklog-step" data-kind={step.kind} data-live={step.live || undefined}><span className="worklog-step__dot" aria-hidden="true"><Icon name={step.icon} size={12}/></span><span className="worklog-step__body"><span className="worklog-step__title">{tr(step.title)}</span>{tr(step.badge ? <span className="worklog-step__badge">{tr(step.badge)}</span> : null)}</span>{tr(step.durationMs ? <span className="worklog-step__dur">{formatStepDuration(step.durationMs)}</span> : null)}</li>))}</ol></details> : null)}
        {tr(grouped && !planCard && !m.timeSkipId ? m.blocks!.map((b, i) => b.kind === 'group' ? <ActivityLine key={b.id} group={b} sessionId={activeSession ?? ''} onPreview={onPreview}/> : <Markdown key={i} text={b.text} onOpenLink={onOpenLink} imageSession={activeSession} previewId={`${m.id}-b${i}`} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder}/>) : null)}
        {tr(m.content && !planCard && !grouped ? (<Markdown text={m.timeSkipId && !timeSkipReal ? hostLive ? tr('This was a sample run made while the app could not reach its host.') : timeSkipDone ? tr('The result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.') : tr('Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.') : m.content} onOpenLink={onOpenLink} imageSession={activeSession} previewId={m.id} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder}/>) : !m.error && m.streaming && !liveStatus ? (<span className="typing" aria-label={tr("Generating")}>
            <i />
            <i />
            <i />
          </span>) : null)}
        {/* a file or command the model is writing right now: its name, growing size and the last lines of it (live data from the host, see ToolDraft) */}
        {tr(m.streaming && m.drafts?.length && !planCard ? <DraftLines drafts={m.drafts} sessionId={activeSession ?? ''} onPreview={onPreview}/> : null)}
        {/* the caret follows the text being written; after an activity line it hung on a row of its own and the reply jumped when the text went on */}
        {tr(m.streaming && m.content && !m.drafts?.length && (!grouped || m.blocks!.at(-1)?.kind === 'text') ? <span className="caret" aria-hidden="true"/> : null)}
      </div> : null)}
      {tr(m.streaming && m.deliverables?.length && !m.timeSkipId ? <WorkingFiles files={m.deliverables} sessionId={activeSession ?? ''} onPreview={onPreview}/> : null)}
      {tr(m.skills?.length && !m.streaming ? <SkillsUsed skills={m.skills}/> : null)}
      {sourceLinks}
      {tr(m.deliverables?.length && !m.streaming ? <div className="deliverables">{m.deliverables.length >= COMPACT_FILES_FROM ? <FilesSummary files={m.deliverables} answer={m.content} sessionId={activeSession ?? ''} onPreview={onPreview}/> : <>{m.deliverables.map(f => <FileCard key={f.path} file={f} sessionId={activeSession ?? ''} onPreview={onPreview}/>)}</>}</div> : null)}
      {tr(m.streaming && isLast && !m.timeSkipId ? <StatusLine sessionId={activeSession} startedAt={Date.parse(m.at) || Date.now()} tokens={m.tokens} tps={m.tps} stageTitle={stageSummary?.activeTitle} completedStages={stageSummary?.doneCount ?? 0} hasContent={!!m.content.trim()} hasReasoning={!!m.reasoning}/> : null)}

      {tr(m.timeSkipId && timeSkipReal && !timeSkipDone && timeSkipRun ? <Suspense fallback={null}><TimeSkipWorking run={timeSkipRun} sessionId={activeSession ?? ''}/></Suspense> : m.timeSkipId && (!timeSkipReal || (timeSkipRun?.job?.files?.length ?? 0) > 0) ? <button className="timeskip-chat-card" onClick={() => onOpenTimeSkip(m.timeSkipId!)}><Icon name="branch" size={20}/><span><strong>{tr("Time-skip")}</strong><span>{tr(timeSkipDone ? 'Result ready · compare versions' : 'Revising · follow progress')}</span></span><Icon name="chevron" size={16} className="timeskip-card-arrow"/></button> : null)}
      {tr(m.media?.length ? <ChatMedia items={m.media} onPreview={onPreview}/> : null)}
      {tr(m.artifacts?.length ? <div className="artifact-cards">{tr(m.artifacts.map(a => <ArtifactCard key={a.id} artifact={a} onPreview={onPreview}/>))}</div> : null)}

      {tr(!m.streaming && !m.timeSkipId && (m.content || m.error) ? (<div className="st-msg__meta">
          <span className="st-msg__actions">
            <CopyBtn text={m.content} label="Response" title="Copy response" size={16}/>
            <IconBtn name="refresh" title={tr("Ask again")} size={16} onClick={() => void retryLast(m.id)}/>
            <MessageMenu label={tr("More response actions")}>
              {tr(!isLast ? <><CopyMenuItem text={m.content} label="Response">Copy response</CopyMenuItem><button role="menuitem" className="menu__item" onClick={() => void retryLast(m.id)}>{tr("Ask again")}</button></> : null)}
              {tr(isLast ? <button role="menuitem" className="menu__item" onClick={() => void continueLast()}>{tr("Continue")}</button> : null)}
              <button role="menuitem" className="menu__item" onClick={() => activeSession && addQuote(activeSession, m.content, m.id, 'assistant')}>{tr("Quote")}</button>
              <button role="menuitem" className="menu__item" onClick={() => onRequestBranch(m.id)}>{tr("Branch from here")}</button>
              {tr(m.tokens || m.tps || m.durationMs ? <p className="xs muted response-stats">{tr(m.tokens ? `${tokens(m.tokens)} tokens` : '')}{tr(m.tps ? ` · ${tps(m.tps)} tok/s` : '')}{tr(m.durationMs ? ` · ${duration(m.durationMs)}` : '')}{tr(m.demo ? ' · Example' : '')}</p> : null)}
            </MessageMenu>
          </span>
          {tr(m.tokens || m.tps || m.durationMs ? <span className="xs muted response-stats">{tr(m.tokens ? `${tokens(m.tokens)} tokens` : '')}{tr(m.tps ? ` · ${tps(m.tps)} tok/s` : '')}{tr(m.durationMs ? ` · ${duration(m.durationMs)}` : '')}{tr(m.demo ? ' · Example' : '')}</span> : null)}
        </div>) : null)}
    </div>);
}
/** The passages a sent message quoted, one or two lines each; a click shows the rest. */
function SentQuotes({ quotes, numbered, sources, exists }: { quotes: string[]; numbered?: { n: number; role: 'user' | 'assistant' }[]; sources?: QuoteSource[]; exists?: (id: string) => boolean }) {
    const [open, setOpen] = useState(false);
    // #5993: the numbered form labels each quote ("Quote 1 · you") and, while its source message is still in the chat, jumps to it (also after a restart)
    if (numbered) return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => {
        const n = numbered[i]?.n ?? i + 1, role = numbered[i]?.role ?? 'user', source = sources?.find(s => s.n === n);
        const label = tr(role === 'user' ? "Quote {0} · you" : "Quote {0} · the assistant", [n]);
        const canJump = !!source && !!exists?.(source.messageId);
        return <div key={i} className="sent-quote sent-quote--numbered">{canJump ? <button type="button" className="sent-quote__label" title={tr("Go to the quoted message")} onClick={() => document.querySelector(`[data-message-id="${CSS.escape(source!.messageId)}"]`)?.scrollIntoView({ block: 'center', behavior: scrollBehavior() })}>{label}</button> : <span className="sent-quote__label xs muted">{label}</span>}<button type="button" className="sent-quote__text" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}>{q}</button></div>;
    })}</div>;
    return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => <button type="button" key={i} className="sent-quote" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}><span className="xs muted">{tr("Quoted")}</span><span className="sent-quote__text">{q}</span></button>)}</div>;
}
/**
 * A tool call, with the grant it needs. Approvals are per action and per turn —
 * the model never gets standing permission.
 */
function MessageMenu({ label, children }: {
    label: string;
    children: React.ReactNode;
}) {
    const [open, setOpen] = useState(false);
    const trigger = useRef<HTMLButtonElement>(null);
    return <><button ref={trigger} className="st-btn st-btn--icon" aria-label={tr(label)} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(v => !v)}><Icon name="ellipsis" size={16}/></button>{tr(open ? <FloatingMenu anchor={trigger.current} title={tr(label)} onClose={() => setOpen(false)}><MenuCloseContext.Provider value={() => setOpen(false)}><div onClick={() => setOpen(false)}>{tr(children)}</div></MenuCloseContext.Provider></FloatingMenu> : null)}</>;
}
function ToolCard({ tool: t }: {
    tool: ToolCall;
}) {
    const pending = t.state === 'proposed';
    /* The question and its two buttons are in the dock above the message box (ApprovalDock), so a long reply cannot push them out of view (#4725). */
    if (pending)
        return <p className="approval-wait small muted" role="status"><Icon name="clock" size={14}/>{tr("Waiting for your answer below")}</p>;
    const running = t.state === 'running';
    return <details className="disclosure tool-summary" data-running={running || undefined}><summary><Icon name="chevron" size={14}/>{tr(t.verb ?? t.name)}{t.target ? <><span>·</span><span className="tool-summary__target" title={t.target}>{t.target}</span></> : null}<span>·</span>{running ? <span className="tool-summary__run" role="status">{tr("Running\u2026")}</span> : <><Icon name={t.state === 'denied' || t.state === 'error' ? 'x' : 'check'} size={14}/>{tr(t.state === 'denied' ? 'Denied' : t.state === 'error' ? 'Failed' : t.live && t.state === 'done' && t.approved ? 'Approved' : 'Done')}</>}</summary><div><code>{t.preview}</code><p className="small muted">{tr(t.result ?? t.effect)}</p></div></details>;
}
export { cx };
