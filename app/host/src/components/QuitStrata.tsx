import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { flushSessions } from '../lib/store';
import { api } from '../lib/client';
import { Btn, Dialog } from './ui';

/**
 * Browser mode only (the app window could not start, or the person asked for `--browser`): closing the tab does not stop Strata or
 * its engine, so the menu has "Quit Strata". The host refuses the request in the app window, where closing the window quits.
 */
export function QuitStrataDialog({ open, onClose, trayKey }: { open: boolean; trayKey?: string; onClose: () => void }) {
  const [state, setState] = useState<'ask' | 'stopping' | 'stopped' | 'failed'>('ask');
  useEffect(() => { if (open) setState('ask'); }, [open]);
  async function quit() {
    setState('stopping');
    try {
      if (trayKey) {
        window.dispatchEvent(new Event('strata:flush-draft'));
        const saved = await flushSessions();
        if (saved && !saved.ok) throw new Error();
        const result = await api.post<{ accepted: boolean }>('/api/shell/tray', { quit: trayKey });
        if (!result.accepted) throw new Error();
        return;
      }
      // the header is what a web page on another site cannot send; the host also refuses any request that does not come from this computer
      const response = await fetch('/api/app/quit', { method: 'POST', headers: { 'x-strata-client': 'ui' } });
      setState(response.ok ? 'stopped' : 'failed');
    } catch { setState('failed'); }
  }
  const stopped = state === 'stopped';
  return <Dialog className="settings-editor" compact open={open} title={tr(stopped ? "Strata has stopped" : "Quit Strata?")} onClose={state === 'stopping' ? () => {} : onClose}
    actions={stopped ? undefined : <><Btn data-initial-focus onClick={onClose} disabled={state === 'stopping'}>{tr("Cancel")}</Btn><Btn variant="danger" disabled={state === 'stopping'} onClick={() => void quit()}>{tr(state === 'stopping' ? "Quitting…" : "Quit Strata")}</Btn></>}>
    <p className="small" role="status">{tr(trayKey ? state === 'failed' ? "Couldn’t save or quit. Try Quit Strata again from the tray."
      : "Quitting stops loaded models and interrupts any active chats, tasks, requests and downloads. Your saved chats and files stay on this computer."
      : stopped
      ? "Strata has stopped. You can close this tab. To use it again, start Strata from its icon."
      : state === 'failed'
        ? "Strata could not be stopped from here. Run the app with --quit in a terminal, or try again."
        : "This stops the model and ends Strata. Your chats and files stay as they are. Closing the browser tab alone would leave Strata running.")}</p>
  </Dialog>;
}
