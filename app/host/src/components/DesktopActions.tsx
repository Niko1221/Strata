import { useEffect, useRef, useState } from 'react';
import { useAppMode } from '../lib/app-mode';
import { api } from '../lib/client';
import { isActive, useDownloads } from '../lib/files';
import { useNative } from '../lib/native';
import { getState, go, pushToast, startNewChat, useStore } from '../lib/store';
import { latestFinishedChat } from '../lib/tray-chat';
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
  const preparing = useNative(s => s?.jobs.some(j => j.kind === 'install' && j.state === 'running'));
  const downloads = useDownloads().items.some(isActive) || preparing;
  const live = useStore(s => s.liveChats);
  const workspace = useStore(s => s.activeWorkspace);
  const count = useStore(s => s.sessions.length);
  const chain = useRef(Promise.resolve());
  useEffect(() => {
    const sync = () => {
      chain.current = chain.current.then(async () => {
        const before = getState();
        const latest = latestFinishedChat(before);
        const { action, available } = await api.post<{action?: [string, string]; available: boolean}>('/api/shell/tray', {
          update, downloads, latest, workspace: before.sessions.find(s => s.id === latest)?.workspace,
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
  }, [update, downloads, workspace, count, live]);
  return <QuitStrataDialog open={!!quit} trayKey={quit} onClose={() => setQuit('')}/>;
}
