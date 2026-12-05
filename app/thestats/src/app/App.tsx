import { Component, Suspense, lazy, useEffect, useState, type ErrorInfo, type ReactNode } from 'react';
import { AppProvider, useApp } from '../core/store';
import { TelemetryProvider } from '../core/telemetry';

// Route screens load as separate chunks: the shell paints first, and each
// screen's code (chat especially) is parsed only when first visited.
const StatsScreen = lazy(() => import('../features/stats/StatsScreen').then((m) => ({ default: m.StatsScreen })));
const ChatScreen = lazy(() => import('../features/chat/ChatScreen').then((m) => ({ default: m.ChatScreen })));
const ModelsScreen = lazy(() => import('../features/models/ModelsScreen').then((m) => ({ default: m.ModelsScreen })));
const SettingsScreen = lazy(() => import('../features/settings/SettingsScreen').then((m) => ({ default: m.SettingsScreen })));
import { ThermalPermissionDialog } from '../features/thermal/ThermalPermissionDialog';
import { SetupLinkDialog } from '../features/setup/SetupLinkDialog';
import { CommandPalette } from './CommandPalette';
import { Sidebar } from './Sidebar';
import { Topbar } from './Topbar';
import { Toasts } from '../ui/Toasts';
import { Button } from '../ui/Button';
import { Icon } from '../ui/Icon';

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error('The Strats screen failed', error, info); }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="recovery">
        <span className="recovery__icon"><Icon name="alert" size={26} /></span>
        <h1>That screen could not be shown.</h1>
        <p>Your preferences are safe. The shell can reload the screen without restarting the engine.</p>
        <Button variant="primary" icon="refresh" onClick={() => this.setState({ failed: false })}>Try again</Button>
      </div>
    );
  }
}

function Shell() {
  const { route, navOpen, setNavOpen } = useApp();
  const [palette, setPalette] = useState(false);
  const [setupOpen, setSetupOpen] = useState(false);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPalette((open) => !open);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return (
    <div className="app-shell" data-nav={navOpen || undefined}>
      <Sidebar />
      {navOpen ? <button type="button" className="nav-scrim" aria-label="Close navigation" onClick={() => setNavOpen(false)} /> : null}
      <div className="main">
        <Topbar onPalette={() => setPalette(true)} />
        <main className="content">
          <Boundary key={route}>
            <Suspense fallback={<div className="screen"><p className="fine">Loading…</p></div>}>
              {route === 'stats' ? <StatsScreen /> : route === 'chat' ? <ChatScreen /> : route === 'models' ? <ModelsScreen /> : <SettingsScreen />}
            </Suspense>
          </Boundary>
        </main>
      </div>
      <CommandPalette open={palette} onClose={() => setPalette(false)} />
      <SetupLinkDialog onOpenChange={setSetupOpen} />
      {/* The first-setup choice comes before the temperature consent prompt, so the two never stack. */}
      {!setupOpen ? <ThermalPermissionDialog /> : null}
      <Toasts />
    </div>
  );
}

export function App() {
  return (
    <AppProvider>
      <TelemetryProvider>
        <Shell />
      </TelemetryProvider>
    </AppProvider>
  );
}
