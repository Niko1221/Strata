import { tr } from '../lib/i18n';
/** App shell: routes, model help, palette, toasts. */
import { useNative } from '../lib/native';
import { Component, type ComponentType, useEffect, useRef, useState, type ReactNode } from 'react';
import { useSurfaceFocus } from '../lib/focus';
import { closeSettings, useLocation } from '../lib/router';
import { bootOnce, bootstrap, getState, go, openModelHelp, openEngineReview, markAutoUpdateChecked, setNavOpen, setFocus, useStore, } from '../lib/store';
import { fetchUpdateCheck, publishUpdateCheck, useInstalledVersions } from '../lib/update-check';
import { failedRetriesAfter, hostSeemsStopped } from '../lib/connection-retry';
import { AppUpdateReview } from '../components/AppUpdateReview';
import { DesktopActions } from '../components/DesktopActions';
import { TitleBarChatSlot, WindowTitleBar } from '../components/WindowTitleBar';
import { useAppMode } from '../lib/app-mode';
import { Sidebar } from './Sidebar';
import { CommandPalette } from './CommandPalette';
import { ShortcutsDialog } from './Shortcuts';
import { FolderPathDialog } from '../components/FolderPathDialog';
import { MOD, handleAppShortcut } from '../lib/commands';
import { useMedia } from '../lib/responsive';
import { Btn, Dialog, IconBtn, Toasts } from '../components/ui';
import { SidebarMode, SidebarOpener } from './ChatNavigation';
import { getHistoryJump, setHistoryJump } from '../lib/chat-history';
import '../styles/navigation.css';
import { ChatScreen } from '../screens/Chat';
import { SubagentRow } from '../components/SubagentRow';
import { api } from '../lib/client';
import { appVersionLabel, formatWindowTitle } from '../lib/app-version';
import { shownEngineVersion } from '../lib/engine-version';
import { recordOf, useHelperRecords } from '../lib/helper-records';
import type { SessionAgent } from '../lib/types';
import { useAsyncScreen } from '../lib/lazy-screen';
// The start screen is Chat. Every other screen loads the first time it is opened (7.1), so the first start reads and runs less code.
const loadModelHelp = () => import('../components/ModelHelp');
const loadSettings = () => import('../screens/Settings');
const screens = {
    models: () => import('../screens/ModelRun').then(m => m.ModelRunScreen),
    serving: () => import('../screens/Serving').then(m => m.ServingScreen),
    monitor: () => import('../screens/Monitor').then(m => m.MonitorScreen),
    tasks: () => import('../screens/Tasks').then(m => m.TasksScreen),
    skills: () => import('../screens/Skills').then(m => m.SkillsScreen),
};
function AppShell() {
    useStore(s => s.language);
    const location = useLocation();
    const sidebarHidden = useStore((s) => s.rail);
    const ready = useStore((s) => s.ready);
    const setup = useStore((s) => s.setup);
    const nativeVer = useNative(n => n?.version ?? null);
    const storeVersion = useStore(s => s.engine?.engine.version);
    const engineVersion = useNative(n => shownEngineVersion(n, storeVersion));
    const appVersion = appVersionLabel(setup?.app.version, nativeVer || null);
    const windowTitle = formatWindowTitle(appVersion, engineVersion);
    useEffect(() => {
        document.title = windowTitle;
        void api.post('/api/shell/title', { title: windowTitle }).catch(() => undefined);
    }, [windowTitle]);
    const autoUpdateCheck = useStore((s) => s.autoUpdateCheck);
    const lastAutoUpdateCheckAt = useStore((s) => s.lastAutoUpdateCheckAt);
    const connection = useStore((s) => s.connection);
    const installedVersions = useInstalledVersions();
    const didAutoUpdateCheck = useRef(false);
    useEffect(() => {
        if (!autoUpdateCheck || connection !== 'live' || didAutoUpdateCheck.current)
            return;
        if (Date.now() - lastAutoUpdateCheckAt < 24 * 60 * 60 * 1000)
            return;
        didAutoUpdateCheck.current = true;
        const controller = new AbortController();
        void fetchUpdateCheck(controller.signal).then((result) => {
            publishUpdateCheck(result, installedVersions);
            markAutoUpdateChecked(Date.now());
        }).catch(() => undefined);
        return () => controller.abort();
    }, [autoUpdateCheck, connection, lastAutoUpdateCheckAt, installedVersions]);
    const paletteOpen = useStore((s) => s.paletteOpen);
    const focus = useStore((s) => s.focus);
    const helpOpen = useStore(s => s.modelHelpOpen);
    const engineOpen = useStore(s => s.engineReviewOpen);
    useEffect(() => {
        bootOnce();
    }, []);
    useEffect(() => {
        window.addEventListener('keydown', handleAppShortcut);
        return () => window.removeEventListener('keydown', handleAppShortcut);
    }, []);
    const compact = useMedia('(max-width: 1279px)');
    const mobile = useMedia('(max-width: 767px)');
    const navOpen = useStore(s => s.navOpen);
    const navRef = useRef<HTMLElement>(null);
    useSurfaceFocus(navOpen && compact, navRef);
    useEffect(() => { setNavOpen(false); }, [location.route, location.param, compact]);
    useEffect(() => {
        const jump = getHistoryJump();
        if (jump && (location.route !== 'chat' || location.param !== jump.sessionId)) setHistoryJump(null);
    }, [location.route, location.param]);
    // A one-shot legacy bookmark must never recreate a setup step or replace the active chat.
    useEffect(() => {
        if (!location.query.has('modelHelp')) return;
        const engineLink = location.query.get('modelHelp') === 'engine';
        const query = new URLSearchParams(location.query);
        query.delete('modelHelp');
        const chat = getState().activeSession;
        history.replaceState(history.state, '', '#/chat' + (chat ? '/' + encodeURIComponent(chat) : '') + (query.size ? '?' + query : ''));
        if (engineLink) openEngineReview(true);
        else openModelHelp(true);
    }, [location]);
    const { module: help, ...helpLoad } = useAsyncScreen(loadModelHelp, helpOpen || engineOpen);
    const settingsWanted = location.query.get('settings') === '1';
    const { module: settingsCode, ...settingsLoad } = useAsyncScreen(loadSettings, settingsWanted);
    const appMode = useAppMode();
    const customChrome = appMode.mode === 'window' && appMode.customChrome === true;
    const [chatTitleSlot, setChatTitleSlot] = useState<HTMLDivElement | null>(null);
    const route = location.route === 'tuning' ? 'models' : location.route;
    const screen = route === 'chat' || route === 'settings' ? null : screens[route];
    return (<div className="app" data-custom-chrome={customChrome || undefined} data-sidebar-hidden={compact || sidebarHidden || undefined} data-layout={mobile ? 'mobile' : compact ? 'compact' : 'desktop'} data-nav-open={navOpen || undefined} data-focus={focus && location.route === 'chat' || undefined}>
      {customChrome && <WindowTitleBar title={windowTitle} platform={appMode.platform} sidebarCollapsed={compact ? !navOpen : sidebarHidden} onChatSlot={setChatTitleSlot}/>}
      {ready && <><DesktopActions/><AppUpdateReview/></>}
      <Sidebar containerRef={navRef}/>
      {tr(navOpen && compact ? <button className="nav-scrim" tabIndex={-1} aria-hidden="true" aria-label={tr("Close navigation")} onClick={() => setNavOpen(false)}/> : null)}
      <main className="main">
        <TitleBarChatSlot.Provider value={customChrome ? chatTitleSlot : null}>
        <SidebarMode.Provider value={compact ? 'overlay' : sidebarHidden ? 'hidden' : 'visible'}>
          <ConnectionBar />
          {tr(focus && location.route === 'chat' ? <FocusBar /> : null)}
          {tr(!ready ? <BootSkeleton /> : screen ? <RouteView key={route} load={screen}/> : <ChatScreen />)}
        </SidebarMode.Provider>
        </TitleBarChatSlot.Provider>
      </main>
      <CommandPalette open={paletteOpen}/>
      {settingsWanted && settingsCode && <settingsCode.SettingsScreen />}
      {settingsWanted && !settingsCode && <OpeningDialog {...settingsLoad} title={tr('Settings')} close={closeSettings}/>}
      {(helpOpen || engineOpen) && !help && <OpeningDialog {...helpLoad} title={tr(engineOpen ? 'Review engine' : 'Model help')}
          close={() => engineOpen ? openEngineReview(false) : openModelHelp(false)}/>}
      {helpOpen && help && <help.ModelHelp/>}
      {engineOpen && help && <help.EngineFirstRun/>}
      <ShortcutsDialog />
      <FolderPathDialog />
      <Toasts />
    </div>);
}
/**
 * Says when the host is not answering.
 *
 * `connection` has been tracked since the beginning and never rendered, so a
 * dead host looked exactly like an idle one: every panel simply empty, with no
 * statement that anything was wrong. For someone who does not know what a host
 * process is, "nothing works and nothing says why" is the worst possible state.
 */
function ConnectionBar() {
    const connection = useStore((s) => s.connection);
    const [retrying, setRetrying] = useState(false);
    const [failedRetries, setFailedRetries] = useState(0);
    const [connectingElapsed, setConnectingElapsed] = useState(false);
    useEffect(() => { if (connection === 'live') setFailedRetries(0); }, [connection]);
    useEffect(() => {
        if (connection !== 'connecting') {
            setConnectingElapsed(false);
            return;
        }
        const timer = setTimeout(() => setConnectingElapsed(true), 1800);
        return () => clearTimeout(timer);
    }, [connection]);
    if (connection === 'live' || (connection === 'connecting' && !connectingElapsed))
        return null;
    const offline = connection === 'offline';
    return (<div className="connbar" data-state={connection} role="status">
      <span className="connbar__dot"/>
      <span className="connbar__text">
        {tr(offline ? (<>
            <strong>{tr("Strata isn\u2019t connected to its engine.")}</strong>{tr(" Your conversation and drafts are kept while it reconnects.")}</>) : (<>{tr("Connecting to the local engine\u2026")}</>))}
      </span>
      {tr(offline ? (<Btn variant="secondary" size="sm" icon="refresh" disabled={retrying} onClick={() => {
                setRetrying(true);
                void bootstrap().finally(() => { setRetrying(false); setFailedRetries(n => failedRetriesAfter(n, getState().connection)); });
            }}>
          {tr(retrying ? 'Retrying…' : 'Retry')}
        </Btn>) : null)}
      {tr(offline && hostSeemsStopped(failedRetries) ? <p className="connbar__stopped" role="alert">{tr("Strata’s background part has stopped. Close Strata and open it again.")}</p> : null)}
      {tr(offline ? <details className="connection-details"><summary>{tr("Connection details")}</summary><p className="xs">{tr("App host: ")}{tr(window.location.origin)}{tr(". Retained readings may be stale. Start the configured engine host, then retry.")}</p></details> : null)}
    </div>);
}
/**
 * The only chrome focus mode keeps: what is loaded, what it is doing, and the
 * way out. Everything else on this screen is the conversation.
 */
function FocusBar() {
    // The hints are chords, not decorations: on Windows the modifier is Ctrl and
    // Alt is spelled out, because ⌘ and ⌥ are not on that keyboard.
    const mac = MOD === '⌘';
    const native = useNative(), nativeCurrent = native?.instances.find(i => i.id === native.defaultId);
    const library = useStore((s) => s.library);
    const monitor = useStore((s) => s.monitor);
    const model = library?.variants.find((v) => v.id === library.loaded) ?? null;
    const phase = nativeCurrent ? (nativeCurrent.status === 'ready' ? nativeCurrent.phase : nativeCurrent.status) : monitor?.phase ?? 'idle';
    const state = ['error', 'unavailable'].includes(phase) ? 'idle' : phase === 'generating' || phase === 'reading' || phase === 'thinking' ? 'busy' : model || nativeCurrent ? 'ready' : 'idle';
    return (<div className="focusbar" data-state={state}>
      <span className="focusbar__dot"/>
      <span className="strong" style={{ color: 'var(--st-ink)' }}>
        {tr(nativeCurrent?.label ?? model?.label ?? 'No model loaded')}
      </span>
      <span>
        {tr(phase === 'reading'
            ? 'reading prompt'
            : phase === 'generating'
                ? `generating · ${(nativeCurrent ? nativeCurrent.metrics?.live?.tok_s ?? 0 : monitor?.outputTps ?? 0).toFixed(1)} tok/s`
                : phase === 'thinking'
                    ? 'thinking'
                    : phase === 'error' ? 'engine error' : phase === 'unavailable' ? 'status unavailable' : phase === 'loading' ? 'loading' : model || nativeCurrent ? 'ready' : 'no model loaded')}
      </span>
      <span className="spacer"/>
      {/* Grouped, so each hint reads as one instruction rather than a row of
            loose keycaps. */}
      <span className="focusbar__keys">
        <span>
          {/* A chord reads as one key: the two caps sit tight together, with
            the space before the label doing the separating. */}
          <span className="focusbar__chord">
            <kbd>{mac ? '⌥↑' : 'Alt+↑'}</kbd>
            <kbd>{mac ? '⌥↓' : 'Alt+↓'}</kbd>
          </span>{tr("turns")}</span>
        <span>
          <kbd>{mac ? '⌘↓' : 'Ctrl+↓'}</kbd>{tr(" latest")}</span>
        <span>
          <kbd>{tr("Esc")}</kbd>{tr(" leave")}</span>
      </span>
      {/* The quietest control in the bar. It was the loudest thing in a mode
            whose whole purpose is to remove chrome. */}
      <IconBtn name="x" title={tr("Leave focus mode")} onClick={() => setFocus(false)}/>
    </div>);
}
// A failed local chunk must leave the sidebar, transcript and unsent drafts
// usable. Never keep the previous route's controls active behind a new URL.
function RouteView({ load }: { load: () => Promise<ComponentType> }) {
    const { module: Page, failed, retry } = useAsyncScreen(load);
    if (Page) return <Page/>;
    if (!failed) return <BootSkeleton/>;
    return <div className="app-recovery">
      <SidebarOpener/>
      <h1 className="h2" role="alert">{tr('Strata couldn’t show this screen')}</h1>
      <Btn variant="primary" icon="refresh" onClick={retry}>{tr('Retry')}</Btn>
      <Btn onClick={() => go('chat', getState().activeSession ?? undefined)}>{tr('Back to chat')}</Btn>
    </div>;
}

function OpeningDialog({ failed, retry, title, close }: {
    failed: boolean; retry: () => void; title: string; close: () => void;
}) {
    return <Dialog open compact title={title} onClose={close} className={failed ? undefined : 'dialog-loading'} actions={<>
      <Btn data-initial-focus onClick={close}>{tr('Cancel')}</Btn>
      {failed && <Btn variant="primary" icon="refresh" onClick={retry}>{tr('Retry')}</Btn>}
    </>}>
        {failed ? <p role="alert">{tr('Strata couldn’t show this screen')}</p> : <p role="status">{tr('Loading…')}</p>}
    </Dialog>;
}

function BootSkeleton() {
    return (<>
      <header className="main__head" role="status">
        <SidebarOpener/><span className="sr-only">{tr('Loading…')}</span>
        <div className="col" style={{ gap: 8, minWidth: 0 }}>
          <div className="skel" style={{ width: 180, height: 24 }}/>
          <div className="skel" style={{ width: 320, maxWidth: '100%', height: 14 }}/>
        </div>
      </header>
      <div className="main__body">
        <div className="wrap stack">
          <div className="skel" style={{ height: 20, width: '60%' }}/><div className="skel" style={{ height: 20, width: '80%' }}/><div className="skel" style={{ height: 20, width: '70%' }}/>
        </div>
      </div>
    </>);
}
class AppBoundary extends Component<{
    children: ReactNode;
}, {
    failed: boolean;
}> {
    state = { failed: false };
    static getDerivedStateFromError() { return { failed: true }; }
    render() {
        if (!this.state.failed)
            return this.props.children;
        return <div className="app-recovery"><h1 className="h2">{tr("Strata couldn\u2019t show this screen")}</h1><p>{tr("Your saved conversations and settings are still available.")}</p><Btn variant="primary" onClick={() => { void bootstrap().then(() => this.setState({ failed: false })); }}>{tr("Retry")}</Btn></div>;
    }
}

/** A native helper window is the same trusted app, but without navigation or the
 * parent chat. Its query is written only by the desktop shell. */
function HelperWindow() {
    const query = new URLSearchParams(window.location.search);
    const sessionId = query.get('sessionId') ?? '';
    const helperId = query.get('helperId') ?? '';
    const record = recordOf(useHelperRecords(sessionId), helperId);
    const messageCount = record?.messages?.length ?? 0;
    const [agent, setAgent] = useState<SessionAgent | null>();
    const [disconnected, setDisconnected] = useState(false);
    useEffect(() => {
      const controller = new AbortController();
      const search = new URLSearchParams({ sessionId, helperId });
      let timer: ReturnType<typeof setTimeout>;
      async function read() {
        try {
          const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]);
          const result = await api.get<{ agent: SessionAgent | null; active: boolean }>(`/api/chat/helper/state?${search}`, signal);
          if (controller.signal.aborted) return;
          setAgent(result.agent);
          setDisconnected(false);
          if (!result.active) return;
        } catch {
          if (controller.signal.aborted) return;
          setDisconnected(true);
        }
        timer = setTimeout(() => void read(), 1000);
      }
      void read();
      return () => { controller.abort(); clearTimeout(timer); };
    }, [sessionId, helperId, messageCount]);
    return <main className="main helper-window"><div className="main__body"><div className="wrap stack">
      <header className="main__head"><h1>{tr(agent?.name ?? 'Subagent')}</h1></header>
      {disconnected && <p className="muted" role="status">{tr('Reconnecting…')}</p>}
      {agent === null
        ? <p className="muted">{tr('This helper is no longer available in this chat.')}</p>
        : agent ? <SubagentRow agent={agent} sessionId={sessionId} record={record} panel /> : <BootSkeleton />}
    </div></div></main>;
}
/** A popped-out floating native Monitor window (#12338). */
function MonitorWindow() {
    useStore(s => s.language);
    useEffect(() => { bootOnce(); }, []);
    const monitor = useAsyncScreen(screens.monitor);
    const ScreenComp = monitor.module as ComponentType<{ popout?: boolean }> | undefined;
    return <main className="main monitor-popout-window">
      {ScreenComp ? <ScreenComp popout /> : <BootSkeleton />}
    </main>;
}
export function App() {
    const params = new URLSearchParams(window.location.search);
    const helper = params.get('helperWindow') === '1';
    const monitorWindow = params.get('monitorWindow') === '1';
    return <AppBoundary>{helper ? <HelperWindow /> : monitorWindow ? <MonitorWindow /> : <AppShell />}</AppBoundary>;
}
