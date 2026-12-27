import {sessionTitle} from '../lib/session-title';
import { tr } from '../lib/i18n';
import { Suspense, useEffect, useRef, useState } from 'react';
import { lazyScreen } from '../lib/lazy-screen';
import { ArtifactTabs, type ExtraPreviewTab } from './ArtifactTabs';
import { FloatingMenu } from './FloatingMenu';
import { Popover } from './Popover';
import { Btn, Dialog, Icon, IconBtn } from './ui';
import { SamplingDrawer } from '../app/SamplingDrawer';
import { downloadSessionLog } from '../lib/session-log';
import { SubagentRow } from './SubagentRow';
import { FirstRunLanguage } from './FirstRunLanguage';
import { ChatModelPicker } from './ChatModelPicker';
import { useStrataUpdateWaiting } from '../lib/update-check';
import { openUpdateReview } from '../lib/start-update';
import { useMedia } from '../lib/responsive';
import { ChatNavigation } from '../app/ChatNavigation';
import { FILES_ID } from '../lib/chat-files';
import { HeaderContextMeter } from './TelemetryPopover';
import type { usePerformanceDock } from '../lib/performance-dock';
import { messageCodePreviews } from '../lib/file-index';
import { previewVersion } from '../lib/preview-merge';
import { agentCounts } from '../lib/agents';
import { dismissAgent, pushToast, useStore } from '../lib/store';
import { setChatFolder, useChatFolder, useEffectiveFolder, folderLabel } from '../lib/chat-folder';
import { recordOf, updateHelperRecords, useHelperRecords } from '../lib/helper-records';
import { plainFailureText } from '../lib/plain-errors';
import type { Session, SessionAgent } from '../lib/types';
import type { PreviewArtifact } from '../lib/artifacts';
const UsageDashboard = lazyScreen(() => import('./UsageDashboard'), m => m.UsageDashboard);

export function ChatToolbar({ session, languageChoice, performance, chooseChatFolder, fileCount, fileSummary, items, selected: retained, onSelect, onClose, onCloseTab, inline, expanded, onExpand, extraTabs = [], previewWidth }: {
    languageChoice?: boolean;
    onPauseForUpdate?: () => Promise<boolean>;
    onResumeAfterUpdate?: () => Promise<boolean>;
    chooseChatFolder: () => Promise<unknown>;
    fileCount: number;
    fileSummary?: string;
    previewWidth?: number;
    extraTabs?: ExtraPreviewTab[];
    session: Session | null;
    performance: ReturnType<typeof usePerformanceDock>;
    items: PreviewArtifact[];
    selected: string | null;
    onSelect: (id: string) => void;
    onClose: () => void;
    onCloseTab: (id: string) => void;
    inline: boolean;
    expanded: boolean;
    onExpand: () => void;
}) {
    const remote = useStore(s => s.remoteModel);
    const streaming = useStore(s => s.streaming);
    const defaultMode = useStore(s => s.chatDefaults.mode);
    const chatMode = session?.preferences?.mode ?? defaultMode;
    const [usage, setUsage] = useState(false);
    const [agents, setAgents] = useState(false), [menu, setMenu] = useState(false), [settings, setSettings] = useState(false);
    const [openHelperId, setOpenHelperId] = useState<string | null>(null);
    const [showArchived, setShowArchived] = useState(false);
    const [archiving, setArchiving] = useState(false);
    const [archiveProblem, setArchiveProblem] = useState('');
    const updateWaiting = useStrataUpdateWaiting();
    const railHidden = useStore(s => s.rail || s.focus);
    const compactHeader = useMedia('(max-width: 1279px)');
    const agentsRef = useRef<HTMLButtonElement>(null), menuRef = useRef<HTMLButtonElement>(null);
    const sessionId = session && !session.showcase ? session.id : undefined;
    const override = useChatFolder(sessionId);
    const root = useEffectiveFolder(sessionId);
    const workspaces = useStore(s => s.workspaces);
    const activeFolder = root ? { path: root, name: folderLabel(root, workspaces) } : override;
    const records = useHelperRecords(sessionId);
    const rows = session?.agents ?? [];
    const busy = (a: SessionAgent) => a.status === 'working' || a.status === 'queued';
    const archived = rows.filter(a => !busy(a) && recordOf(records, a.id)?.archived);
    const visible = rows.filter(a => busy(a) || !recordOf(records, a.id)?.archived);
    const finished = visible.filter(a => !busy(a));
    const { working: count, notWorking, workingList } = agentCounts(visible);
    const openHelper = openHelperId ? rows.find(a => a.id === openHelperId) ?? null : null;
    const [now, setNow] = useState(Date.now);
    useEffect(() => { if ((!agents && !openHelper) || !count)
        return; setNow(Date.now()); const timer = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, [agents, openHelper, count, session?.id]);
    useEffect(() => {
        setAgents(false);
        setOpenHelperId(null);
        setShowArchived(false);
        setArchiveProblem('');
    }, [session?.id]);
    async function archiveFinished() {
        if (!sessionId || !finished.length || archiving) return;
        setArchiving(true);
        setArchiveProblem('');
        try { await updateHelperRecords(sessionId, 'archive', finished.map(a => a.id)); }
        catch (error) { setArchiveProblem(plainFailureText(error instanceof Error ? error.message : String(error)).message); }
        finally { setArchiving(false); }
    }
    const renderHelper = (a: SessionAgent) => <SubagentRow key={a.id} agent={a} now={now} sessionId={sessionId} record={recordOf(records, a.id)}
      onOpenWork={() => setOpenHelperId(a.id)}
      onRemove={sessionId ? () => dismissAgent(sessionId, a.id) : undefined}/>;
    // A docked file stays mounted under Performance. Its button restores the
    // same file, including its scroll position, source mode and table filters.
    const selected = performance.open ? null : retained;
    const previews = !!selected && inline;
    const [, setSeenRev] = useState(0);
    const seenRef = useRef<{ sessionKey: string; seen: Set<string> }>({ sessionKey: '', seen: new Set() });
    const sessionKey = session?.id ?? '__new__';
    if (seenRef.current.sessionKey !== sessionKey) {
        const initial = new Set<string>();
        for (const msg of session?.messages ?? []) {
            for (const a of msg.artifacts ?? []) initial.add(`${a.id}:${previewVersion(a)}`);
            if (msg.role === 'assistant' && !msg.streaming && msg.content) {
                for (const a of messageCodePreviews(msg)) initial.add(`${a.id}:${previewVersion(a)}`);
            }
        }
        for (const t of extraTabs) initial.add(`${t.id}:extra`);
        seenRef.current = { sessionKey, seen: initial };
    }
    const tabSigs = [
        ...items.map(a => ({ id: a.id, sig: `${a.id}:${previewVersion(a)}` })),
        ...extraTabs.map(t => ({ id: t.id, sig: `${t.id}:extra` })),
    ];
    if (selected) {
        for (const t of tabSigs) {
            if (t.id === selected) seenRef.current.seen.add(t.sig);
        }
    }
    const unseenTab = !selected ? [...tabSigs].reverse().find(t => !seenRef.current.seen.has(t.sig)) : undefined;
    const unseenPreview = !!unseenTab;
    const title = session ? sessionTitle(session) : tr('New chat');
    const workingNames = workingList.slice(0, 4).map(a => a.name).join(', ') + (workingList.length > 4 ? ` (+${workingList.length - 4})` : '');
    const agentsTitle = count
      ? `${count} working / ${notWorking} not working · ${workingNames}`
      : visible.length
        ? `0 working / ${notWorking} not working · View overview`
        : 'View subagent overview';
    return <header className="chat-toolbar" data-performance={performance.open && performance.inline || undefined}
        onKeyDown={performance.escape} style={previews && !expanded && previewWidth ? { gridTemplateColumns: `minmax(0,1fr) ${previewWidth}px` } : undefined} data-timeskip={selected?.startsWith('time-skip:') || undefined} data-preview={previews || undefined} data-expanded={expanded && previews || undefined}>
    <div className="chat-toolbar__conversation"><ChatNavigation title={title}/><ChatModelPicker />{tr(chatMode !== 'chat' && !!session?.messages.length && !session?.showcase && activeFolder ? <button type="button" className="chat-folder-pill" disabled={streaming} title={tr("Project folder: {0}. Change it.", [activeFolder.path])} aria-label={tr("Project folder: {0}. Change it.", [activeFolder.path])} onClick={() => void chooseChatFolder().catch(e => pushToast('error', tr("The folder was not changed"), plainFailureText(e instanceof Error ? e.message : String(e)).message))}><Icon name="folder" size={13}/><span>{activeFolder.name}</span></button> : null)}{rows.length > 0 ? <span className="chat-agents-wrap"><button ref={agentsRef} className="chat-agents" title={tr(agentsTitle)} aria-label={tr(count ? `${count} working, ${notWorking} not working — show overview` : visible.length ? `0 working, ${notWorking} not working — show overview` : 'Subagents — show overview')} aria-haspopup="dialog" aria-expanded={agents} data-working={count > 0 || undefined} onClick={() => setAgents(v => !v)}><Icon name="experts" size={17}/>{tr(count > 0 ? <span className="agent-live-dot"/> : null)}<span className="chat-agents__label">{tr("Subagents")}</span>{visible.length > 0 && <span className="chat-agents__count" aria-label={tr('{0} working, {1} not working', [count, notWorking])}>{count}/{notWorking}</span>}<Icon name="chevron" className={agents ? 'is-open' : ''} size={13}/></button>{count > 0 && !agents && <div className="chat-agents__hover" role="tooltip"><strong>{tr('{0} working / {1} not working', [count, notWorking])}</strong><ul>{workingList.slice(0, 5).map(a => <li key={a.id}><span>{a.name}</span><small>{tr(a.description)}</small></li>)}</ul></div>}</span> : null}<span className="spacer"/>
      {languageChoice ? <div className="welcome-tools">
        <FirstRunLanguage/>
      </div> : <HeaderContextMeter session={session} open={performance.open} inline={performance.inline} onToggle={performance.toggle} pinned={performance.pinned}/>}
      {fileCount > 0 && <button className="chat-files-button" type="button" aria-pressed={selected === FILES_ID}
        title={fileSummary ?? tr('Files in this chat')} aria-label={fileSummary ?? tr('Files in this chat · {0}', [fileCount])}
        data-unseen={unseenPreview || undefined} onClick={() => {
          if (selected === FILES_ID) return onClose();
          if (performance.open && retained && !extraTabs.some(tab => tab.id === retained)) return performance.dismiss();
          for (const tab of tabSigs) seenRef.current.seen.add(tab.sig);
          setSeenRev(v => v + 1);
          onSelect(FILES_ID);
        }}><Icon name="folder" size={16}/><span>{tr('Files')}</span><b>{fileCount}</b></button>}
      <button ref={menuRef} className="st-btn st-btn--icon" title={tr("Chat options")} aria-label={tr("Chat options")} aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(v => !v)}><Icon name="ellipsis"/></button>{tr(!selected && (extraTabs.length || (items.length && !fileCount)) ? <button type="button" className="st-btn st-btn--icon chat-preview-toggle" data-unseen={unseenPreview || undefined} title={tr("Open previews")} aria-label={tr("Open previews")} onClick={() => {
          if (performance.open && retained && extraTabs.some(tab => tab.id === retained)) return performance.dismiss();
          for (const t of tabSigs) seenRef.current.seen.add(t.sig);
          setSeenRev(v => v + 1);
          onSelect(extraTabs.at(-1)?.id ?? unseenTab?.id ?? items.at(-1)!.id);
        }}><Icon name="panel" size={18}/>{unseenPreview ? <i className="chat-preview-toggle__dot" aria-hidden="true"/> : null}</button> : null)}</div>
    {tr(previews ? <div className="chat-toolbar__previews"><ArtifactTabs extraTabs={extraTabs} onCloseTab={onCloseTab} items={items} selected={selected} onSelect={onSelect}/><div className="preview-window-actions"><IconBtn name={expanded ? 'contract' : 'expand'} title={tr(expanded ? 'Exit full screen preview' : 'Full screen preview')} onClick={onExpand}/><IconBtn name="panel" title={tr("Collapse preview sidebar")} onClick={onClose}/></div></div> : null)}
    {agents && <Popover anchor={agentsRef.current} title={visible.length || archived.length ? "Subagents" : "No subagents recorded"}
      detail={visible.length ? <>{count}{tr(" working · ")}{notWorking}{tr(" not working · ")}{visible.length}{tr(" total")}</> : undefined}
      width={460} onClose={() => { setAgents(false); setShowArchived(false); }}>
      {sessionId && (finished.length > 0 || archived.length > 0) && <div className="subagent-overview__actions">
        {finished.length > 0 && <Btn size="sm" disabled={archiving} onClick={() => void archiveFinished()}>{tr('Archive finished')}</Btn>}
        {archived.length > 0 && <Btn size="sm" aria-expanded={showArchived} onClick={() => setShowArchived(v => !v)}>
          {showArchived ? tr('Hide archive') : tr('Show archive ({0})', [archived.length])}
        </Btn>}
      </div>}
      {archiveProblem && <p className="small inline-error" role="alert">{archiveProblem}</p>}
      {visible.length ? visible.map(renderHelper) : archived.length > 0 && <p className="subagent-overview__empty muted">{tr('All helpers are archived.')}</p>}
      {showArchived && archived.length > 0 && <section className="subagent-overview__archive" aria-label={tr('Archived helpers')}>
        <h2>{tr('Archived helpers')}</h2>
        {archived.map(renderHelper)}
      </section>}
    </Popover>}
    {openHelper && <Dialog open title={tr('{0} · work', [openHelper.name])} wide className="subagent-work-dialog" onClose={() => setOpenHelperId(null)} actions={<Btn onClick={() => setOpenHelperId(null)}>{tr('Done')}</Btn>}>
      <SubagentRow agent={openHelper} now={now} sessionId={sessionId} record={recordOf(records, openHelper.id)} panel/>
    </Dialog>}
    {tr(menu ? <FloatingMenu anchor={menuRef.current} title={tr("Chat options")} width={272} onClose={() => setMenu(false)}>
      {(compactHeader || railHidden) && updateWaiting && <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); openUpdateReview(); }}><Icon name="download"/>{tr('Update available')}</button>}
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); setUsage(true); }}><Icon name="activity"/>{tr("Usage dashboard")}</button>
      <button role="menuitem" className="menu__item" disabled={!!remote} title={tr(remote ? "API models use their provider’s response settings." : undefined)} onClick={() => { setMenu(false); setSettings(true); }}><Icon name="sliders"/>{tr("Response settings")}</button>
      {tr(chatMode !== 'chat' && !session?.showcase ? <button role="menuitem" className="menu__item" disabled={streaming} title={activeFolder ? activeFolder.path : tr("Choose the folder this chat works in")} onClick={() => { setMenu(false); void chooseChatFolder().catch(e => pushToast('error', tr("The folder was not changed"), plainFailureText(e instanceof Error ? e.message : String(e)).message)); }}><Icon name="folder"/><span>{activeFolder ? tr("Project folder: {0}. Change it.", [activeFolder.name]) : tr("Select a folder")}</span></button> : null)}
      {tr(chatMode !== 'chat' && sessionId && override ? <button role="menuitem" className="menu__item" disabled={streaming} onClick={() => { setMenu(false); void setChatFolder(sessionId, null).catch(e => pushToast('error', tr("The folder was not changed"), plainFailureText(e instanceof Error ? e.message : String(e)).message)); }}><Icon name="x"/><span>{tr("Use the default folder")}</span></button> : null)}
      <button role="menuitem" className="menu__item" disabled={!session} onClick={() => { if (session)
        downloadSessionLog(session); setMenu(false); }}><Icon name="download"/>{tr("Download session log")}</button>
    </FloatingMenu> : null)}
    <Dialog open={usage} title={tr("Usage")} onClose={() => setUsage(false)}>
      {usage && <Suspense fallback={<p role="status">{tr("Loading…")}</p>}><UsageDashboard/></Suspense>}
    </Dialog>
    <SamplingDrawer open={settings} onClose={() => setSettings(false)}/>
  </header>;
}
