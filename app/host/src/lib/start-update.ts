import { nativeAction, type NativeJob } from './native';
import { flushSessions, getState, liveChatIds, setNavOpen } from './store';
import { saveUiResumeSnapshot } from './ui-resume';

export function openUpdateReview() {
  setNavOpen(false);
  window.dispatchEvent(new Event('strata:review-update'));
}

/** Only after the shell has verified the reviewed package and the host has
 * checked for active work. A refusal here never stops a model or a chat. */
export async function startSeamlessUpdate(reviewId: string): Promise<NativeJob | undefined> {
  window.dispatchEvent(new Event('strata:flush-draft'));
  const saved = await flushSessions();
  if (saved && !saved.ok) throw new Error('Some chats could not be saved');
  if (liveChatIds().length) throw new Error('Wait for chats to finish.');
  const snap = getState();
  const active = snap.sessions.find(s => s.id === snap.activeSession);
  saveUiResumeSnapshot({
    activeSession: snap.activeSession,
    remoteModel: snap.remoteModel,
    previewOpen: active?.previewOpen ?? null,
    fromUpdate: true,
  });
  return nativeAction<NativeJob>('operations', { kind: 'update-strata', args: { seamless: true, reviewId } });
}
