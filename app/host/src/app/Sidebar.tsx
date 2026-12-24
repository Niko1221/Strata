import { museControl, useMuseChat, phaseName, useMuseRun, museLabel, museText } from '../lib/muse-run';
import {sessionTitle} from '../lib/session-title';
import { workspaceIdForSession } from '../lib/session-workspace';
import { tr } from '../lib/i18n';
import { nativeState, useNative } from '../lib/native';
import { projectedModelState } from '../lib/native-monitor';
import { modelFamilyIcon } from '../lib/model-icons';
import { TaskTree } from './TaskTree';
import { WorkspaceFiles, type WorkspaceFileCommand } from './WorkspaceFiles';
import { chosenRemote, sidebarModel, type SidebarModel } from '../lib/composer-model';
import { useBoardNeed } from '../lib/use-board';
/** Quiet navigation, with the same destinations at every window size. */
import { useEffect, useId, useLayoutEffect, useRef, useState, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { FloatingMenu } from '../components/FloatingMenu';
import { measureFrame } from '../lib/overlay-place';
import { QuitStrataDialog } from '../components/QuitStrata';
import { useAppMode } from '../lib/app-mode';
import { href, useLocation, type Route } from '../lib/router';
import { cx, relTime, relTimeShort } from '../lib/format';
import { useMedia } from '../lib/responsive';
import { recentChats, recentChatDescription } from '../lib/recent-chats';
import type { Session } from '../lib/types';
import { MOD, runCommand } from '../lib/commands';
import { bindingFor, bindingKeys, useBindings } from '../lib/shortcut-bindings';
import { Btn, Dialog, Icon, IconBtn, type IconName } from '../components/ui';
import { Brand } from '../components/Brand';
import { HakuaLlamaChat, type LlamaMemoryAccess } from '../components/HakuaLlamaChat';
import { api } from '../lib/client';
import { useCopy } from '../lib/use-copy';
import { SidebarUpdateCard } from '../components/SidebarUpdateCard';
import { DownloadsDock } from '../components/DownloadsPanel';
import { addWorkspace, deleteSession, deleteSelectedSessions, deleteWorkspaceSessions, go, isUnread, liveChatIds, moveSession, newSession, pickWorkspace, pushToast, renameSession, removeWorkspace, renameWorkspace, selectSession, setActiveWorkspace, setNavOpen, toggleArchive, togglePin, toggleRail, setTheme, useStore, deleteDamagedChat } from '../lib/store';
export function Sidebar({ containerRef }: {
    containerRef: RefObject<HTMLElement | null>;
}) {
    const { copied: memoryKeyCopied, copy: copyMemoryKey } = useCopy();
    useBindings();
    const location = useLocation();
    const boardNeed = useBoardNeed();
    const compact = useMedia('(max-width: 1279px)');
    const rail = useStore(s => s.rail);
    const navOpen = useStore(s => s.navOpen);
    const collapsed = compact ? !navOpen : rail;
    const spaciousNav = useMedia('(min-height: 760px)');
    const theme = useStore(s => s.theme);
    const systemDark = useMedia('(prefers-color-scheme: dark)');
    const dark = theme === 'dark' || theme === 'system' && systemDark;
    const sessions = useStore(s => s.sessions);
    const library = useStore(s => s.library);
    const monitor = useStore(s => s.monitor);
    const workspaces = useStore(s => s.workspaces);
    const activeWorkspace = useStore(s => s.activeWorkspace);
    const activeSession = useStore(s => s.activeSession);
    // The chats that have a turn running now (the board reads the same list). The count is what makes this redraw when one starts or ends.
    const liveCount = useStore(s => s.liveChats);
    const working = new Set(liveCount ? liveChatIds() : []);
    const [query, setQuery] = useState('');
    const [hakuaAccess, setHakuaAccess] = useState<{profileKey: string; profileRoot?: string} | null>(null);
    const [llamaAccess,setLlamaAccess]=useState<LlamaMemoryAccess|null>(null);
    const [hakuaOpening,setHakuaOpening]=useState(false);
    const [searchOpen, setSearchOpen] = useState(false);
    const searchInput = useRef<HTMLInputElement>(null);
    const searchTrigger = useRef<HTMLButtonElement>(null);
    useEffect(() => {
        if (searchOpen)
            searchInput.current?.focus();
    }, [searchOpen, collapsed]);
    function closeSearch() { setQuery(''); setSearchOpen(false); requestAnimationFrame(() => searchTrigger.current?.focus()); }
    const damaged = useStore(s => s.damagedChats), newer = useStore(s => s.newerChats);
    const [deleteDamagedId, setDeleteDamagedId] = useState<string | null>(null);
    const [recentOpen, setRecentOpen] = useState(false);
    const [removeWorkspaceId, setRemoveWorkspaceId] = useState<string | null>(null);
    const [menuId, setMenuId] = useState<string | null>(null);
    const [renameId, setRenameId] = useState<string | null>(null);
    const [renameWsId, setRenameWsId] = useState<string | null>(null), [wsName, setWsName] = useState('');
    const [name, setName] = useState('');
    const [deleteId, setDeleteId] = useState<string | null>(null);
    const [folders, setFolders] = useState<Record<string, boolean>>({});
    const [workspaceMenu, setWorkspaceMenu] = useState<{ id: string; anchor: HTMLElement } | null>(null);
    const [fileCommands, setFileCommands] = useState<Record<string, WorkspaceFileCommand>>({});
    const [archivedOpen, setArchivedOpen] = useState(false);
    const [moveChat, setMoveChat] = useState<string | null>(null), [destination, setDestination] = useState('');
    const [workspaceBusy, setWorkspaceBusy] = useState(false);
    const [clearChats, setClearChats] = useState<{ workspaceId: string; ids: string[] } | null>(null);
    const [confirmBulk, setConfirmBulk] = useState(false);
    const [bulkSelected, setBulkSelected] = useState<ReadonlySet<string>>(new Set());
    const menuTrigger = useRef<HTMLElement | null>(null);
    const railTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
    useEffect(() => () => {
        if (railTimer.current) clearTimeout(railTimer.current);
        document.documentElement.removeAttribute('data-rail-animating');
    }, []);
    function handleToggleSidebar() {
        if (compact) {
            setNavOpen(!navOpen);
            return;
        }
        document.documentElement.setAttribute('data-rail-animating', 'true');
        if (railTimer.current) clearTimeout(railTimer.current);
        railTimer.current = setTimeout(() => {
            railTimer.current = null;
            document.documentElement.removeAttribute('data-rail-animating');
        }, 200);
        toggleRail();
    }
    const current = library?.variants.find(v => v.id === library.loaded);
    const nativeChipKey = useNative(n => {
        const inst = n?.instances.find(i => i.id === n.defaultId);
        if (!inst) return n?.capabilities?.hakuaChatbot ? 'memory-chat' : '';
        const fam = n?.catalog?.families.find(f => f.sizes.some(s => s.id === inst.model));
        const sz = fam?.sizes.find(s => s.id === inst.model);
        return `${Number(!!n?.capabilities?.hakuaChatbot)}\x1f${fam?.title ?? ''}\x1f${inst.label}\x1f${inst.model}\x1f${sz?.model ?? ''}\x1f${inst.gpus.join(',')}\x1f${inst.status}\x1f${inst.phase}`;
    });
    const native = nativeChipKey ? nativeState() : null;
    const nativeCurrent = native?.instances.find(i => i.id === native.defaultId);
    const nativeFamily = nativeCurrent ? native?.catalog?.families.find(f => f.sizes.some(s => s.id === nativeCurrent.model)) : undefined;
    const nativeSize = nativeFamily?.sizes.find(s => s.id === nativeCurrent!.model);
    // Follow the chat header even if a local instance or a Muse benchmark is active.
    const remoteChoice = useStore(s => s.remoteModel), remoteProviders = useStore(s => s.providers);
    const remoteChosen = chosenRemote(remoteProviders, remoteChoice);
    const muse = useMuseRun();
    const resident = useMuseChat();
    useEffect(()=>{
      void museControl();
      const timer=setInterval(()=>{ if (resident) void museControl(); },1600);
      return ()=>clearInterval(timer);
    },[!!resident]);
    const modelName = remoteChosen?.model.name ?? nativeFamily?.title ?? nativeCurrent?.label ?? (current?.local ? current.name : current?.family) ?? tr('No model loaded');
    // The version from the catalog and the card it runs on ("Q2_0 · GPU 2"), not the file id.
    const nativeSecond = nativeCurrent ? [nativeSize?.model ?? nativeCurrent.model.toUpperCase(), nativeCurrent.gpus.length ? nativeCurrent.gpus.map(g => `GPU ${g}`).join(' + ') : ''].filter(Boolean).join(' · ') : null;
    const modelQuant = remoteChosen?.connection.name ?? nativeSecond ?? current?.quant ?? tr('View model versions');
    const modelState = projectedModelState(nativeCurrent, monitor, !!current || !!remoteChosen);
    const chip = sidebarModel({ modelName, modelQuant, modelState, family: nativeFamily?.title ?? current?.family }, !!remoteChosen,
        resident ? { label: museLabel(resident.key), deepseek: resident.key === 'dsv41-1214', phase: resident.phase, phaseLabel: phaseName(resident), cards: resident.cards } :
        muse?.busy ? { label: museLabel(muse.key), deepseek: muse.key === 'dsv41-1214', phase: 'generating', phaseLabel: museText('実行中', 'Running'), cards: muse.cards } : null);
    // The model is busy with a chat that is not the one in front of the person: the chip says which one (a title, or how many).
    const awayChats = [...working].filter(id => !(location.route === 'chat' && id === activeSession));
    const awayTitle = awayChats.length === 1 ? sessions.find(s => s.id === awayChats[0]) : undefined;
    const workingLine = awayChats.length === 1 && awayTitle ? tr("Working · {0}", [sessionTitle(awayTitle)]) : awayChats.length > 1 ? tr("{0} chats working", [awayChats.length]) : null;
    const menuSession = sessions.find(s => s.id === menuId);
    const menuWorkspace = workspaces.find(w => w.id === workspaceMenu?.id);
    const clearingWorkspace = workspaces.find(w => w.id === clearChats?.workspaceId);
    const confirmedChatIds = new Set(clearChats?.ids ?? []);
    const clearingChats = sessions.filter(s => !s.pinned && confirmedChatIds.has(s.id) && workspaceIdForSession(workspaces, s) === clearChats?.workspaceId);
    const clearingLive = clearingChats.some(s => working.has(s.id));
    const q = query.trim().toLowerCase();
    const matchesQuery = (s: Session) => !q || `${sessionTitle(s)} ${s.messages.map(m => m.content).join(' ')}`.toLowerCase().includes(q);
    const sortSessions = (a: Session, b: Session) => Number(!!b.pinned) - Number(!!a.pinned) || b.updatedAt.localeCompare(a.updatedAt);
    const matching = sessions.filter(s => (!s.archived || !!q) && matchesQuery(s)).sort(sortSessions);
    const allMatching = sessions.filter(s => matchesQuery(s)).sort(sortSessions);
    const eligible = allMatching.filter(s => !s.pinned && !working.has(s.id));
    function openMenu(id: string, trigger: HTMLElement) { menuTrigger.current = trigger; setMenuId(id); }
    function closeMenu() { setMenuId(null); menuTrigger.current?.focus(); }
    function showFiles(id: string, kind: WorkspaceFileCommand['kind']) {
        setActiveWorkspace(id); setFolders(f => ({ ...f, [id]: true })); setWorkspaceMenu(null);
        setFileCommands(commands => ({ ...commands, [id]: { id: (commands[id]?.id ?? 0) + 1, kind } }));
    }
    function toggleBulkSelect(id: string) {
        setBulkSelected(previous => { const next = new Set(previous); if (next.has(id)) next.delete(id); else next.add(id); return next; });
    }
    const bulkIds = allMatching.filter(s => !s.pinned && bulkSelected.has(s.id)).map(s => s.id);
    const bulkLive = bulkIds.some(id => working.has(id));
    function closeRecent() {
        setBulkSelected(new Set()); setConfirmBulk(false); setRecentOpen(false);
    }
    async function deleteBulkSelected() {
        if (!bulkIds.length || bulkLive || workspaceBusy) return;
        setWorkspaceBusy(true);
        try {
            if (await deleteSelectedSessions(bulkIds)) {
                closeRecent();
                if (activeSession && bulkIds.includes(activeSession)) go('chat');
            } else setConfirmBulk(false);
        } finally { setWorkspaceBusy(false); }
    }
    return <>
    <aside className="nav" ref={containerRef} aria-label={tr("Main navigation")} aria-modal={navOpen && compact ? true : undefined} role={navOpen && compact ? 'dialog' : undefined} tabIndex={-1}>
      <div className="nav__top">{tr(!collapsed ? <a className="nav__brand" href={href('chat')} aria-label={tr("Strata — open chat")}><Brand variant="lockup" height={28} decorative className="nav__brand-lockup"/></a> : null)}<button type="button" className="nav__collapse" aria-label={tr(collapsed ? 'Show sidebar' : 'Hide sidebar')} title={tr(collapsed ? 'Show sidebar' : 'Hide sidebar')} onClick={handleToggleSidebar}><Icon name="panel" size={20}/></button></div>
      <div className="nav__scroll">
        <button className="st-btn st-btn--primary nav-new" aria-label={tr("New chat")} title={tr("New chat")} onClick={() => runCommand('new')}><Icon name="new-chat" size={18}/><span className="nav__rail-hide">{tr("New chat")}</span></button>
        <TaskTree collapsed={collapsed}/>
        {tr(collapsed ? <button type="button" className="navitem nav__search-rail" title={tr("Search chats")} aria-label={tr("Search chats")} onClick={() => setRecentOpen(true)}><Icon name="search"/></button> : null)}
        {tr(collapsed ? <div className="nav-recent" aria-label={tr("Recent chats")}>{tr(recentChats(sessions, activeSession).map((session, index) => <RecentChatLink key={session.id} session={session} slot={index + 1} active={activeSession === session.id && location.route === 'chat'} unread={!working.has(session.id) && isUnread(session, activeSession)}/>))}</div> : null)}
        {!collapsed ? <div className="ws">
          <div className="ws__head">{tr(searchOpen ? <div className="nav-search"><Icon name="search" size={16}/><input ref={searchInput} className="st-input st-input--bare" type="search" placeholder={tr("Search chats…")} aria-label={tr("Search chats")} value={query} onChange={e => setQuery(e.target.value)} onKeyDown={e => {
                    if (e.key === 'Escape') {
                        e.preventDefault();
                        closeSearch();
                    }
                }}/><IconBtn name="x" title={tr("Close chat search")} onClick={closeSearch}/></div> : <><span className="navgroup__label">{tr(workspaces.length <= 1 ? 'Chats' : 'Workspaces')}</span><div className="ws__tools"><IconBtn name="chat" title={tr('All chats')} onClick={() => setRecentOpen(true)}/><button ref={searchTrigger} type="button" className="st-btn st-btn--icon" aria-label={tr("Search chats")} title={tr("Search chats")} onClick={() => setSearchOpen(true)}><Icon name="search" size={18}/></button><IconBtn name="clock" title={tr('Archived chats')} onClick={() => setArchivedOpen(true)}/><IconBtn name="folder-plus" title={tr("Add a workspace folder")} onClick={() => { void pickWorkspace().then(path => path ? addWorkspace(path) : undefined); }}/></div></>)}</div>
          {workspaces.length <= 1 && workspaces[0]?.id === 'root' ? (() => {
                const w = workspaces[0];
                const rows = matching;
                const shown = q ? rows : rows.slice(0, 20);
                return <div className="ws__group" key={w.id}>
              <div className={cx('ws__row', activeWorkspace === w.id && 'is-active')}><button className="ws__name" title={w.path} aria-expanded={true} onClick={() => setActiveWorkspace(w.id)} onContextMenu={event => { event.preventDefault(); setWorkspaceMenu({ id: w.id, anchor: event.currentTarget }); }}><Icon name="folder" size={17}/><span>{w.name}</span></button><button type="button" className="st-btn st-btn--icon workspace-menu-trigger" aria-label={tr('Workspace actions for {0}', [w.name])} title={tr('Workspace actions for {0}', [w.name])} aria-haspopup="menu" aria-expanded={workspaceMenu?.id === w.id} onClick={event => setWorkspaceMenu({ id: w.id, anchor: event.currentTarget })}><Icon name="ellipsis" size={16}/></button></div>
              <div className="navsessions">
                {tr(shown.map(s => <div key={s.id}>
                  <div className="ws__session row"><a className="navsession" href={href('chat', s.id)} data-working={working.has(s.id) || undefined} aria-current={activeSession === s.id && location.route === 'chat' ? 'page' : undefined} onClick={() => selectSession(s.id)} onContextMenu={e => { e.preventDefault(); openMenu(s.id, e.currentTarget); }} title={sessionTitle(s)}>{tr(working.has(s.id) ? <span className="navsession__working" role="img" aria-label={tr("Working")} title={tr("Working")}><svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><circle className="navsession__track" cx="8" cy="8" r="6"/><circle className="navsession__arc" cx="8" cy="8" r="6" pathLength="100"/></svg></span> : null)}<span className="navsession__title">{sessionTitle(s)}</span>{tr(s.pinned ? <span aria-label={tr("Pinned")}><Icon name="pin" size={12}/></span> : <span className="navsession__time">{relTimeShort(s.updatedAt)}</span>)}{tr(!working.has(s.id) && isUnread(s, activeSession) ? <span className="navsession__unread" aria-label={tr("Unread")}/> : null)}{tr(s.archived ? <span className="xs muted">{tr("Archived")}</span> : null)}</a><button className="st-btn st-btn--icon session-overflow" aria-label={tr("Actions for {0}", [sessionTitle(s)])} onClick={e => openMenu(s.id, e.currentTarget)}><Icon name="ellipsis" size={16}/></button></div>
                </div>))}
                {tr(!shown.length ? <p className="small muted ws__empty">{tr(q ? 'No matching chats' : 'No chats yet')}</p> : null)}
                {tr(!q && rows.length > shown.length ? <button className="ws-view small" onClick={() => { setNavOpen(false); setRecentOpen(true); }}>{tr("View all chats")}</button> : null)}
              </div>
              <WorkspaceFiles workspace={w} command={fileCommands[w.id]}/>
            </div>;
            })() : workspaces.map(w => {
                const expanded = folders[w.id] !== false || !!q;
                const samePath = (a?: string, b?: string) => !!a && !!b && a.replace(/[\\/]+$/, '').toLowerCase() === b.replace(/[\\/]+$/, '').toLowerCase();
                const rows = matching.filter(s => samePath(s.workspace, w.path) || !!w.aliases?.some(alias => samePath(s.workspace, alias)));
                const shown = q ? rows : rows.slice(0, 20);
                return <div className="ws__group" key={w.id}>
              <div className={cx('ws__row', activeWorkspace === w.id && 'is-active')}><button className="ws__name" title={w.path} aria-expanded={expanded} onClick={() => { setActiveWorkspace(w.id); setFolders(f => ({ ...f, [w.id]: !expanded })); }} onContextMenu={event => { event.preventDefault(); setWorkspaceMenu({ id: w.id, anchor: event.currentTarget }); }}><Icon name="chevron" size={14} className={cx('ws__chev', expanded && 'is-open')}/><Icon name="folder" size={17}/><span>{w.name}</span></button><IconBtn name="new-chat" title={tr("New chat in {0}", [w.name])} onClick={() => { setActiveWorkspace(w.id); setFolders(f => ({ ...f, [w.id]: true })); setNavOpen(false); runCommand('new'); }}/><IconBtn name="pencil" title={tr("Rename {0}", [w.name])} onClick={() => { setWsName(w.name); setNavOpen(false); setRenameWsId(w.id); }}/>{tr(w.id !== 'root' ? <IconBtn name="x" title={tr("Remove {0} from sidebar", [w.name])} onClick={() => { setNavOpen(false); setRemoveWorkspaceId(w.id); }}/> : null)}<button type="button" className="st-btn st-btn--icon workspace-menu-trigger" aria-label={tr('Workspace actions for {0}', [w.name])} title={tr('Workspace actions for {0}', [w.name])} aria-haspopup="menu" aria-expanded={workspaceMenu?.id === w.id} onClick={event => setWorkspaceMenu({ id: w.id, anchor: event.currentTarget })}><Icon name="ellipsis" size={16}/></button></div>
              {tr(expanded ? <div className="navsessions">
                {tr(shown.map(s => <div key={s.id}>
                  <div className="ws__session row"><a className="navsession" href={href('chat', s.id)} data-working={working.has(s.id) || undefined} aria-current={activeSession === s.id && location.route === 'chat' ? 'page' : undefined} onClick={() => selectSession(s.id)} onContextMenu={e => { e.preventDefault(); openMenu(s.id, e.currentTarget); }} title={sessionTitle(s)}>{tr(working.has(s.id) ? <span className="navsession__working" role="img" aria-label={tr("Working")} title={tr("Working")}><svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><circle className="navsession__track" cx="8" cy="8" r="6"/><circle className="navsession__arc" cx="8" cy="8" r="6" pathLength="100"/></svg></span> : null)}<span className="navsession__title">{sessionTitle(s)}</span>{tr(s.pinned ? <span aria-label={tr("Pinned")}><Icon name="pin" size={12}/></span> : <span className="navsession__time">{relTimeShort(s.updatedAt)}</span>)}{tr(!working.has(s.id) && isUnread(s, activeSession) ? <span className="navsession__unread" aria-label={tr("Unread")}/> : null)}{tr(s.archived ? <span className="xs muted">{tr("Archived")}</span> : null)}</a><button className="st-btn st-btn--icon session-overflow" aria-label={tr("Actions for {0}", [sessionTitle(s)])} onClick={e => openMenu(s.id, e.currentTarget)}><Icon name="ellipsis" size={16}/></button></div>
                </div>))}
                {tr(!shown.length ? <p className="small muted ws__empty">{tr(q ? 'No matching chats' : 'No chats yet')}</p> : null)}
                {tr(!q && rows.length > shown.length ? <button className="ws-view small" onClick={() => { setNavOpen(false); setRecentOpen(true); }}>{tr("View all chats")}</button> : null)}
              </div> : null)}
              <WorkspaceFiles workspace={w} hidden={!expanded} command={fileCommands[w.id]}/>
            </div>;
            })}
          {tr(damaged.length || newer.length ? <div className="ws__group nav-damaged">
            <div className="navgroup__label">{tr("Unreadable chats")}</div>
            <div className="navsessions">
              {tr(damaged.length ? <p className="xs muted nav-damaged__note">{tr("Strata could not read these chat files. You can delete them here.")}</p> : null)}
              {tr(newer.map(id => <div className="ws__session row" key={`newer-${id}`} data-newer-chat=""><span className="navsession navsession--damaged" title={tr("This chat was saved by a newer version of Strata. Update Strata to open it.")}><Icon name="chat" size={16}/><span className="navsession__title">{id}.json</span></span><p className="xs muted nav-damaged__note">{tr("This chat was saved by a newer version of Strata. Update Strata to open it.")}</p></div>))}
              {tr(damaged.map(id => <div className="ws__session row" key={id}>
                <span className="navsession navsession--damaged" title={tr("Strata could not read this chat file, so its messages are not shown.")}><Icon name="chat" size={16}/><span className="navsession__title">{id}.json</span></span>
                <button className="st-btn st-btn--icon session-overflow" aria-label={tr("Delete {0}.json", [id])} title={tr("Delete chat file")} onClick={() => { setNavOpen(false); setDeleteDamagedId(id); }}><Icon name="trash" size={16}/></button>
              </div>))}
            </div>
          </div> : null)}
        </div> : null}
      </div>
      <div className="nav__foot">
        <SidebarUpdateCard collapsed={collapsed}/>
        <ModelChip {...chip} workingLine={workingLine} active={['models', 'tuning'].includes(location.route)}/>
        {tr(native?.capabilities?.hakuaChatbot ? <button type="button" className="st-btn nav-hakua" disabled={hakuaOpening || (!current && nativeCurrent?.status !== 'ready')} aria-busy={hakuaOpening} title={tr(hakuaOpening ? 'Preparing memory chat…' : 'Open Hakua memory chat for the loaded model.')} aria-label={tr("Hakua memory chat")} onClick={() => { setHakuaOpening(true); const local=nativeCurrent?.status !== 'ready'; void api.post<{profileKey?: string; profileRoot?: string; runtimeId?: string; memorySessionId?: string; transport?: 'native'}>(local?'/api/hakua/access':'/api/native/hakua-chat', { instanceId: nativeCurrent?.id, ...(!local?{mode:'app'}:{}) }).then(access => { if((local||access.transport==='native') && access.profileKey && access.runtimeId) setLlamaAccess({profileKey:access.profileKey,profileRoot:access.profileRoot,runtimeId:access.runtimeId,memorySessionId:access.memorySessionId,transport:access.transport,nativeInstanceId:!local?nativeCurrent?.id:undefined}); else if(access.profileKey) setHakuaAccess({profileKey:access.profileKey,profileRoot:access.profileRoot}); else pushToast('info', 'Hakua memory chat', 'Opened the local memory page. Enter your own memory key there; the Host key is not used.'); }, error => pushToast('warn', 'Could not open Hakua chat', error instanceof Error ? error.message : String(error))).finally(()=>setHakuaOpening(false)); }}><Icon name="chat" size={18}/><span className="nav__rail-hide">{tr("HakuaChat")}</span></button> : null)}
        <DownloadsDock/>
        <NavLink route="tasks" label={tr("Tasks")} icon="clock" current={location.route} badge={boardNeed > 0 ? boardNeed : undefined}/>
        <NavLink route="skills" label={tr("Skills")} icon="skills" current={location.route}/>
                    <NavLink route="benchmarks" label={tr("Benchmarks")} icon="gauge" current={location.route}/>
        {spaciousNav ? <NavLink route="monitor" label={tr("Monitor")} icon="activity" current={location.route}/> : null}
        <div className="nav__bottom"><MoreMenu current={location.route} settingsOpen={location.query.get('settings') === '1' || location.route === 'settings'} spaciousNav={spaciousNav} dark={dark} onToggleTheme={() => setTheme(dark ? 'light' : 'dark')}/></div>
      </div>
    </aside>
    {workspaceMenu && menuWorkspace ? <FloatingMenu anchor={workspaceMenu.anchor} title={tr('Workspace actions for {0}', [menuWorkspace.name])} onClose={() => setWorkspaceMenu(null)}>
      <button role="menuitem" className="menu__item" onClick={() => { setActiveWorkspace(menuWorkspace.id); setFolders(f => ({ ...f, [menuWorkspace.id]: true })); const chat = newSession(); go('chat', chat.id); setWorkspaceMenu(null); setNavOpen(false); }}><Icon name="new-chat"/>{tr('New chat')}</button>
      <button role="menuitem" className="menu__item" onClick={() => showFiles(menuWorkspace.id, 'files')}><Icon name="file"/>{tr('Show files')}</button>
      <button role="menuitem" className="menu__item" onClick={() => showFiles(menuWorkspace.id, 'create-file')}><Icon name="file"/>{tr('New file')}</button>
      <button role="menuitem" className="menu__item" onClick={() => showFiles(menuWorkspace.id, 'create-dir')}><Icon name="folder-plus"/>{tr('New folder')}</button>
      <button role="menuitem" className="menu__item" onClick={() => showFiles(menuWorkspace.id, 'recovery')}><Icon name="trash"/>{tr('Workspace trash')}</button>
      <button role="menuitem" className="menu__item" onClick={() => { setWsName(menuWorkspace.name); setRenameWsId(menuWorkspace.id); setWorkspaceMenu(null); setNavOpen(false); }}><Icon name="pencil"/>{tr('Rename workspace')}</button>
      <button role="menuitem" className="menu__item" onClick={() => { void api.post('/api/workspace/open', { root: menuWorkspace.id, path: '' }).catch(error => pushToast('error', 'Could not open folder', String(error))); setWorkspaceMenu(null); }}><Icon name="folder"/>{tr('Open in app')}</button>
      <button role="menuitem" className="menu__item menu__item--danger" disabled={!sessions.some(s => !s.pinned && workspaceIdForSession(workspaces, s) === menuWorkspace.id)} onClick={() => { setClearChats({ workspaceId: menuWorkspace.id, ids: sessions.filter(s => !s.pinned && workspaceIdForSession(workspaces, s) === menuWorkspace.id).map(s => s.id) }); setWorkspaceMenu(null); setNavOpen(false); }}><Icon name="trash"/>{tr('Delete unpinned chats in folder')}</button>
      {menuWorkspace.id !== 'root' ? <button role="menuitem" className="menu__item" onClick={() => { setRemoveWorkspaceId(menuWorkspace.id); setWorkspaceMenu(null); setNavOpen(false); }}><Icon name="x"/>{tr('Remove from sidebar')}</button> : null}
    </FloatingMenu> : null}
    {tr(menuId && menuSession ? <FloatingMenu anchor={menuTrigger.current} title={tr("Actions for {0}", [sessionTitle(menuSession)])} onClose={closeMenu}>
      <button role="menuitem" className="menu__item" onClick={() => { setName(sessionTitle(menuSession)); setNavOpen(false); setRenameId(menuId); setMenuId(null); }}><Icon name="pencil"/>{tr("Rename")}</button>
      <button role="menuitem" className="menu__item" onClick={() => { togglePin(menuId); closeMenu(); }}><Icon name="pin"/>{tr(menuSession.pinned ? 'Unpin' : 'Pin')}</button>
      <button role="menuitem" className="menu__item" disabled={working.has(menuId)} title={working.has(menuId) ? tr("This chat is still working. Stop it or wait for it to finish, then move it.") : undefined} onClick={() => { setMoveChat(menuId); setDestination(workspaces.find(w => w.path === menuSession.workspace)?.id ?? workspaces[0]?.id ?? ''); closeMenu(); }}><Icon name="folder"/>{tr('Move to workspace…')}</button>
      <button role="menuitem" className="menu__item" disabled={working.has(menuId)} onClick={() => { toggleArchive(menuId); closeMenu(); }}><Icon name="clock"/>{tr(menuSession.archived ? 'Restore chat' : 'Archive chat')}</button>
      <button role="menuitem" className="menu__item menu__item--danger" onClick={() => { setNavOpen(false); setDeleteId(menuId); setMenuId(null); }}><Icon name="trash"/>{tr("Delete chat")}</button>
    </FloatingMenu> : null)}
    {llamaAccess?<HakuaLlamaChat access={llamaAccess} onClose={()=>setLlamaAccess(null)} onOpenNativePage={llamaAccess.transport==='native'?()=>{void api.post('/api/native/hakua-chat',{instanceId:llamaAccess.nativeInstanceId}).catch(error=>pushToast('warn',tr('Could not open Hakua chat'),String(error)));}:undefined}/>:null}
    <Dialog open={!!hakuaAccess} compact title={tr("Hakua memory chat")} onClose={() => setHakuaAccess(null)}
      actions={<><Btn onClick={() => setHakuaAccess(null)}>{tr("Close")}</Btn><Btn variant="primary" onClick={() => { if(hakuaAccess) void copyMemoryKey(hakuaAccess.profileKey, tr("API key")); }}>{tr(memoryKeyCopied ? "Copied" : "Copy")}</Btn></>}>
      <p>{tr("Select a memory checkbox on the local page first, then paste this profile key into About → Settings. Confirm consent again before sending.")}</p>
      <label className="input-field"><span>{tr("API key")}</span><input className="st-input" readOnly autoComplete="off" value={hakuaAccess?.profileKey ?? ''} onFocus={event => event.currentTarget.select()}/></label>
      <p className="small muted">{hakuaAccess?.profileRoot}</p>
    </Dialog>
    <Dialog open={!!renameId} compact title={tr("Rename chat")} onClose={() => setRenameId(null)} actions={<><Btn onClick={() => setRenameId(null)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={!name.trim()} onClick={() => {
                if (renameId)
                    renameSession(renameId, name.trim());
                setRenameId(null);
            }}>{tr("Save name")}</Btn></>}><label className="input-field" htmlFor="chat-name"><span>{tr("Chat name")}</span><input className="st-input" id="chat-name" value={name} onFocus={e => e.currentTarget.select()} onChange={e => setName(e.target.value)}/></label></Dialog>
    <Dialog open={!!renameWsId} compact title={tr("Rename workspace")} noClose={workspaceBusy} onClose={() => setRenameWsId(null)} actions={<><Btn disabled={workspaceBusy} onClick={() => setRenameWsId(null)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={workspaceBusy || !wsName.trim()} onClick={() => {
                if (renameWsId) { setWorkspaceBusy(true); void renameWorkspace(renameWsId, wsName.trim()).then(saved => { if (saved) setRenameWsId(null); }).finally(() => setWorkspaceBusy(false)); }
            }}>{tr("Save name")}</Btn></>}><label className="input-field" htmlFor="workspace-name"><span>{tr("Workspace name")}</span><input className="st-input" id="workspace-name" value={wsName} onFocus={e => e.currentTarget.select()} onChange={e => setWsName(e.target.value)}/></label><p className="small muted">{tr("Only the name changes. The folder stays where it is.")}</p></Dialog>
    <Dialog open={!!deleteId} compact title={tr("Delete this chat?")} onClose={() => setDeleteId(null)} actions={<><Btn onClick={() => setDeleteId(null)}>{tr("Keep chat")}</Btn><Btn variant="danger" onClick={() => {
                if (deleteId)
                    deleteSession(deleteId);
                setDeleteId(null);
            }}>{tr("Delete chat")}</Btn></>}><p>{tr("This chat will be permanently deleted.")}</p></Dialog>
    <Dialog open={!!clearChats && !!clearingWorkspace} compact title={tr('Delete unpinned chats in folder?')} noClose={workspaceBusy} onClose={() => setClearChats(null)} actions={<><Btn disabled={workspaceBusy} onClick={() => setClearChats(null)}>{tr('Cancel')}</Btn><Btn variant="danger" disabled={workspaceBusy || clearingLive || !clearingChats.length} onClick={() => {
                if (clearChats) { setWorkspaceBusy(true); void deleteWorkspaceSessions(clearChats.workspaceId, clearChats.ids).then(deleted => { if (deleted) { setClearChats(null); if (!activeSession || confirmedChatIds.has(activeSession)) go('chat'); } }).finally(() => setWorkspaceBusy(false)); }
            }}>{tr('Delete {0} chats', [clearingChats.length])}</Btn></>}>
      <p>{tr('Permanently delete {0} chats from {1}?', [clearingChats.length, clearingWorkspace?.name ?? ''])}</p>
      <p className="small muted">{tr('Pinned chats and files are kept. Unpinned archived chats are included.')}</p>
      {clearingLive ? <p role="status">{tr('Finish or stop the replies in this folder before deleting its chats.')}</p> : null}
    </Dialog>
    <Dialog open={!!removeWorkspaceId} title={tr("Remove workspace from sidebar?")} noClose={workspaceBusy} onClose={() => setRemoveWorkspaceId(null)} actions={<><Btn disabled={workspaceBusy} onClick={() => setRemoveWorkspaceId(null)}>{tr("Keep workspace")}</Btn><Btn disabled={workspaceBusy} onClick={() => {
                if (removeWorkspaceId) { setWorkspaceBusy(true); void removeWorkspace(removeWorkspaceId).then(removed => { if (removed) setRemoveWorkspaceId(null); }).finally(() => setWorkspaceBusy(false)); }
            }}>{tr("Remove from sidebar")}</Btn></>}><p>{tr("Files stay on your computer. Add this folder again to reopen its chats.")}</p></Dialog>
    <Dialog open={recentOpen} title={tr(confirmBulk ? 'Delete selected chats?' : 'All chats')} noClose={workspaceBusy} onClose={closeRecent}
        actions={confirmBulk ? <>
            <Btn disabled={workspaceBusy} onClick={() => setConfirmBulk(false)}>{tr('Cancel')}</Btn>
            <Btn variant="danger" disabled={workspaceBusy || !bulkIds.length || bulkLive} onClick={() => void deleteBulkSelected()}>{tr('Delete {0} chats', [bulkIds.length])}</Btn>
        </> : <>
            <Btn onClick={() => setBulkSelected(new Set())} disabled={!bulkIds.length}>{tr('Clear selection')}</Btn>
            <Btn variant="danger" disabled={!bulkIds.length || bulkLive} onClick={() => setConfirmBulk(true)}>{tr('Delete {0} chats', [bulkIds.length])}</Btn>
        </>}>
      {confirmBulk ? <p>{tr('Permanently delete {0} selected chats? Pinned chats are kept.', [bulkIds.length])}</p> :
        <div className="stack">
          <input type="search" className="st-input" placeholder={tr("Search chats…")} aria-label={tr("Search all chats")} value={query}
            onChange={e => { setQuery(e.target.value); setBulkSelected(new Set()); }}/>
          <Btn size="sm" disabled={!eligible.length} onClick={() => setBulkSelected(new Set(eligible.map(s => s.id)))}>{tr('Select unpinned chats ({0})', [eligible.length])}</Btn>
          {allMatching.map(s => <div className="recent-chat recent-chat--row" key={s.id}>
            <input type="checkbox" aria-label={tr('Select {0} for deletion', [sessionTitle(s)])} checked={!s.pinned && bulkSelected.has(s.id)}
                disabled={!!s.pinned || working.has(s.id)} onChange={() => toggleBulkSelect(s.id)}/>
            <button className="recent-chat__open" onClick={() => { selectSession(s.id); go('chat', s.id); closeRecent(); }}>
              <span>{sessionTitle(s)}{s.pinned ? ' · ' + tr('Pinned') : ''}</span>
              <span className="xs muted">{tr(relTime(s.updatedAt))}{s.archived ? ' · ' + tr("Archived") : ''}</span>
            </button>
            <IconBtn name="trash" title={tr("Delete {0}", [sessionTitle(s)])} onClick={() => { closeRecent(); setDeleteId(s.id); }}/>
          </div>)}
          {!allMatching.length ? <p className="small muted">{tr("No matching chats. Try another search.")}</p> : null}
        </div>}
      {bulkLive ? <p role="status" className="small muted">{tr('Finish or stop the replies in the selected chats before deleting them.')}</p> : null}
    </Dialog>
    <Dialog open={archivedOpen} title={tr('Archived chats')} onClose={() => setArchivedOpen(false)} actions={<Btn onClick={() => setArchivedOpen(false)}>{tr('Close')}</Btn>}>
      <p className="small muted">{tr('Archived chats keep their messages and can be restored.')}</p>
      <div className="stack">{sessions.filter(s => s.archived).map(s => <div className="row" key={s.id}><span className="workspace-files__path">{sessionTitle(s)}</span><Btn size="sm" aria-label={tr('Restore chat {0}', [sessionTitle(s)])} onClick={() => toggleArchive(s.id)}>{tr('Restore chat')}</Btn></div>)}</div>
      {!sessions.some(s => s.archived) ? <p>{tr('No archived chats.')}</p> : null}
    </Dialog>
    <Dialog open={!!deleteDamagedId} compact title={tr("Delete this chat file?")} onClose={() => setDeleteDamagedId(null)} actions={<><Btn onClick={() => setDeleteDamagedId(null)}>{tr("Keep file")}</Btn><Btn variant="danger" onClick={() => {
                if (deleteDamagedId)
                    void deleteDamagedChat(deleteDamagedId);
                setDeleteDamagedId(null);
            }}>{tr("Delete file")}</Btn></>}><p>{tr("Strata could not read this chat file, so its messages are not shown.")}</p></Dialog>
    <Dialog open={!!moveChat} compact title={tr('Move chat to another workspace')} noClose={workspaceBusy} onClose={() => setMoveChat(null)} actions={<><Btn disabled={workspaceBusy} onClick={() => setMoveChat(null)}>{tr('Cancel')}</Btn><Btn variant="primary" disabled={workspaceBusy || !destination} onClick={() => { if (moveChat) { setWorkspaceBusy(true); void moveSession(moveChat, destination).then(moved => { if (moved) { setFolders(f => ({ ...f, [destination]: true })); setMoveChat(null); } }).finally(() => setWorkspaceBusy(false)); } }}>{tr('Move chat')}</Btn></>}>
      <label className="input-field"><span>{tr('Workspace')}</span><select className="st-input" value={destination} disabled={workspaceBusy} onChange={event => setDestination(event.target.value)}>{workspaces.map(w => <option key={w.id} value={w.id}>{w.name}</option>)}</select></label>
      <p className="small muted">{tr(workspaceBusy ? 'This chat is still working. Stop it or wait for it to finish, then move it.' : 'The chat is listed under this workspace. Its next answer works in that workspace’s folder, unless you chose a folder for this chat.')}</p>
    </Dialog>
  </>;
}
function ModelChip({ modelName, modelQuant, modelState, family, workingLine, active }: SidebarModel & {
    workingLine: string | null;
    active: boolean;
}) {
    const status = modelState.phaseLine ?? modelState.status;
    const modelLine = modelState.loaded ? workingLine ?? modelQuant : tr(status);
    const state = modelState.status === 'Ready' ? 'ready' : ['Reading prompt', 'Thinking', 'Generating', 'Loading', 'Stopping'].includes(modelState.status) ? 'busy' : 'off';
    const label = tr("{0} \u00B7 {1}", [modelName, modelLine]);
    const title = modelState.phaseLine && modelLine !== workingLine ? label :
        tr("{0} \u00B7 {1} \u00B7 {2}", [modelName, modelLine, modelLine === workingLine ? modelQuant : tr(modelState.status)]);
    return <button className="enginechip" data-state={state} data-active={active || undefined}
        aria-current={active ? 'page' : undefined} onClick={() => go('models')} title={title}
        aria-label={modelLine === workingLine ? title : label}>
        <span className="enginechip__family"><Icon name={modelFamilyIcon(family)} size={20}/><span className="enginechip__dot"/></span>
        <span className="enginechip__text nav__rail-hide">
            <span className="enginechip__title">{modelName}</span><span className="enginechip__sub">{modelLine}</span>
        </span>
    </button>;
}

function RecentChatLink({ session, active, slot, unread }: {
    session: Session;
    active: boolean;
    slot: number;
    unread?: boolean;
}) {
    const binding = bindingFor('chat:slot:' + slot, { key: String(slot), mod: true, shift: false, alt: false });
    const keys = bindingKeys(binding, MOD);
    const anchor = useRef<HTMLAnchorElement>(null);
    const tooltip = useRef<HTMLDivElement>(null);
    const id = useId();
    const [open, setOpen] = useState(false);
    const [position, setPosition] = useState({ left: 0, top: 0 });
    useLayoutEffect(() => {
        if (!open)
            return;
        const place = () => {
            const rect = anchor.current?.getBoundingClientRect();
            if (!rect)
                return;
            const { scale, viewport } = measureFrame();
            const height = tooltip.current?.getBoundingClientRect().height ?? 80 * scale;
            setPosition({ left: (rect.right + 12) / scale, top: Math.max(12, Math.min(rect.top, viewport.height - height - 12)) / scale });
        };
        place();
        window.addEventListener('resize', place);
        window.addEventListener('scroll', place, true);
        return () => { window.removeEventListener('resize', place); window.removeEventListener('scroll', place, true); };
    }, [open]);
    return <>
    <a ref={anchor} className="navitem nav-recent__chat" href={href('chat', session.id)} aria-label={sessionTitle(session)} aria-current={active ? 'page' : undefined} aria-describedby={open ? id : undefined} onClick={() => { setOpen(false); selectSession(session.id); }} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)} onKeyDown={event => {
            if (event.key === 'Escape' && open) {
                event.preventDefault();
                event.stopPropagation();
                setOpen(false);
            }
        }}><Icon name="chat"/><span className="nav-chat-number" aria-hidden="true">{tr(slot)}</span>{unread ? <span className="nav-recent__dot" aria-hidden="true"/> : null}</a>
    {open ? createPortal(<div ref={tooltip} id={id} role="tooltip" className="nav-chat-tooltip" style={position}><strong>{sessionTitle(session)}</strong><span>{session.messages.length ? recentChatDescription(session) : tr(recentChatDescription(session))}</span>{tr(binding ? <kbd className="nav-chat-shortcut">{tr(keys.join(" "))}</kbd> : null)}</div>, document.body) : null}
  </>;
}
function NavLink({ route, label, icon, current, meta, badge }: {
    route: Route;
    label: string;
    icon: IconName;
    current: string;
    meta?: string;
    badge?: number;
}) {
    return <a className="navitem" href={href(route)} aria-current={current === route ? 'page' : undefined} title={badge ? `${tr(label)} · ${tr("{0} need your attention", [badge])}` : tr(label)} aria-label={tr(label)} onClick={() => setNavOpen(false)}><Icon name={icon}/><span className="navitem__text">{tr(label)}</span>{badge ? <span className="navcount navitem__badge" title={tr("{0} need your attention", [badge])}><span className="sr-only">{tr("{0} need your attention", [badge])}</span><span aria-hidden="true">{badge}</span></span> : null}{tr(meta ? <span className="navitem__meta">{tr(meta)}</span> : null)}</a>;
}
function MoreMenu({ current, settingsOpen, spaciousNav, dark, onToggleTheme }: {
    current: string;
    settingsOpen: boolean;
    spaciousNav: boolean;
    dark: boolean;
    onToggleTheme: () => void;
}) {
    const [open, setOpen] = useState(false);
    const [quitOpen, setQuitOpen] = useState(false);
    const appMode = useAppMode();
    const ref = useRef<HTMLButtonElement>(null);
    const overflowRoutes = spaciousNav
        ? ([{ route: 'serving', label: 'Serving', icon: 'link' }] as const)
        : ([{ route: 'monitor', label: 'Monitor', icon: 'activity' }, { route: 'serving', label: 'Serving', icon: 'link' }] as const);
    const overflowActive = overflowRoutes.some(d => d.route === current) || settingsOpen;
    return <><button ref={ref} className="navitem nav__more" title={tr("More")} aria-label={tr("More")} aria-haspopup="menu" aria-expanded={open} data-active={overflowActive || undefined} aria-current={overflowActive ? 'page' : undefined} onClick={() => setOpen(v => !v)}><Icon name="ellipsis"/><span className="navitem__text">{tr("More")}</span></button>{tr(open ? <FloatingMenu anchor={ref.current} side title={tr("More")} onClose={() => { setOpen(false); }}>{overflowRoutes.map(d => <a key={d.route} role="menuitem" className="menu__item" href={href(d.route)} onClick={() => setOpen(false)}><Icon name={d.icon}/>{tr(d.label)}</a>)}<button type="button" role="menuitem" className="menu__item" onClick={() => { setOpen(false); onToggleTheme(); }}><Icon name={dark ? 'sun' : 'moon'}/>{tr(dark ? 'Light mode' : 'Dark mode')}</button><button type="button" role="menuitem" className="menu__item" onClick={() => { setOpen(false); setNavOpen(false); go('settings'); }}><Icon name="settings"/>{tr("Settings")}</button>{appMode.canQuit ? <button type="button" role="menuitem" className="menu__item" onClick={() => { setOpen(false); setNavOpen(false); setQuitOpen(true); }}><Icon name="x"/>{tr("Quit Strata")}</button> : null}</FloatingMenu> : null)}<QuitStrataDialog open={quitOpen} onClose={() => setQuitOpen(false)}/></>;
}
