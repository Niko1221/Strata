import { useEffect, useRef, useState } from 'react';
import { useAppMode } from '../lib/app-mode';
import { api } from '../lib/client';
import { isActive, useDownloads } from '../lib/files';
import { nativeAction, nativeState, useNative } from '../lib/native';
import { getState, go, pushToast, startNewChat, unloadChatModel, useStore } from '../lib/store';
import { latestFinishedChat } from '../lib/tray-chat';
import { trayEngineSummary } from '../lib/tray-engine';
import { useStrataUpdateWaiting } from '../lib/update-check';
import { openUpdateReview } from '../lib/start-update';
import { QuitStrataDialog } from './QuitStrata';
import { openChatHistory } from '../lib/chat-history';
import { tr } from '../lib/i18n';

export function DesktopActions() {
  const { mode } = useAppMode();
  return mode === 'window' ? <TrayActions/> : null;
}

function TrayActions() {
  const [quit, setQuit] = useState('');
  const update = useStrataUpdateWaiting();
  const native = useNative();
  const preparing = native?.jobs.some(j => j.kind === 'install' && j.state === 'running') ?? false;
  const downloads = useDownloads().items.some(isActive) || preparing;
  const engine = trayEngineSummary(native);
  const live = useStore(s => s.liveChats);
  const workspace = useStore(s => s.activeWorkspace);
  const count = useStore(s => s.sessions.length);
  const chain = useRef(Promise.resolve());
  useEffect(() => {
    const sync = () => {
      chain.current = chain.current.then(async () => {
        const before = getState();
        const latest = latestFinishedChat(before);
        const snap = trayEngineSummary(nativeState());
        const { action, available } = await api.post<{action?: [string, string]; available: boolean}>('/api/shell/tray', {
          update, downloads, latest, workspace: before.sessions.find(s => s.id === latest)?.workspace,
          engineState: snap.engineState, engineModel: snap.engineModel,
          canLoadLast: snap.canLoadLast, canUnload: snap.canUnload,
        });
        if (available) {
          try {
            if (!localStorage.getItem('strata.tray.notice')) {
              localStorage.setItem('strata.tray.notice', '1');
              pushToast('info', tr('Hiding Strata keeps models loaded in GPU memory. Choose Quit Strata to release it.'));
            }
          } catch { /* optional hint */ }
        }
        if (!action) return;
        const [kind, id] = action;
        if (kind === 'quit') { setQuit(id); return; }
        if (kind === 'engine_error') { go('models'); return; }
        if (kind === 'load_last') {
          const target = trayEngineSummary(nativeState()).lastModelId;
          if (target) {
            await nativeAction('operations', { kind: 'load', args: { model: target, confirmedUnloads: [] } }).catch(e => {
              pushToast('error', tr('Model load failed'), e instanceof Error ? e.message : String(e));
            });
          }
          return;
        }
        if (kind === 'unload') {
          const activeInstances = (nativeState()?.instances ?? []).filter(i => i.status === 'ready' || i.status === 'loading');
          if (activeInstances.length > 0) {
            for (const inst of activeInstances) {
              await nativeAction('unload', { id: inst.id }).catch(() => undefined);
            }
          } else {
            await unloadChatModel().catch(() => undefined);
          }
          return;
        }
        if (kind === 'updates') { openUpdateReview(); return; }
        if (kind === 'downloads') { document.querySelector<HTMLButtonElement>('[data-open-downloads]')?.click(); return; }
        if (kind === 'monitor') { go('monitor'); return; }
        if (kind === 'new') { startNewChat(); return; }
        if (kind === 'latest' && id && getState().activeWorkspace === before.activeWorkspace && latestFinishedChat(getState()) === id) {
          go('chat', id); return;
        }
        if (kind === 'history' || kind === 'latest') {
          const current = getState().activeWorkspace;
          if (current) openChatHistory('', { workspace: current, query: '', filter: 'All' });
          pushToast('info', tr('This chat is no longer available in this workspace.'));
        }
      }).catch(() => undefined);
    };
    window.addEventListener('strata:tray', sync);
    sync();
    return () => window.removeEventListener('strata:tray', sync);
  }, [update, downloads, workspace, count, live, engine.engineState, engine.engineModel, engine.canLoadLast, engine.canUnload]);
  return <QuitStrataDialog open={!!quit} trayKey={quit} onClose={() => setQuit('')}/>;
}
