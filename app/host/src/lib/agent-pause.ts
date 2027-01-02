import { api } from './client';
import { pushToast } from './store';

/** Broadcast whether the host currently holds the agent update pause. */
export function announcePaused(paused: boolean) {
  window.dispatchEvent(new CustomEvent('strata:agents-paused', { detail: paused }));
}

/** Whether the host still holds the pause; true when unreachable so Resume stays available. */
export async function hostIsPaused(): Promise<boolean> {
  try { return (await api.get<{ paused?: boolean }>('/api/agent/status')).paused === true; }
  catch { return true; }
}

/** Save active agent checkpoints and pause agents for an update. */
export async function pauseForUpdate(): Promise<boolean> {
  pushToast('info', 'Saving agent work and preparing the update…');
  try {
    const result = await api.post<{ checkpoint: string; receipts: { chatId: string; helperId?: string }[] }>('/api/chat/pause-for-update', {});
    const agents = result.receipts.map(row => (row.helperId ?? row.chatId) + ' ✓');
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

/** Lift the agent pause (#7099) when no update is running. */
export async function resumeAfterUpdate(): Promise<boolean> {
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
