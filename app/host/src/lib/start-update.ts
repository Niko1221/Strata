import { nativeAction, type NativeJob } from './native';
import { flushSessions, getState } from './store';
import { saveUiResumeSnapshot } from './ui-resume';

/**
 * Start the one-click Strata update: the same job from the sidebar button and from Settings > Updates.
 *
 * The host downloads the app update while the loaded model keeps serving, then pauses agents, stops the model, updates Control, installs the app
 * and restarts; the open chat and the model's settings are written first so the new start can restore them. Settings used to start a different,
 * plain `update-strata` job that refused to run with a model loaded and gave its refusal to a part of the page behind the dialog.
 */
export async function startSeamlessUpdate(): Promise<NativeJob | undefined> {
  const snap = getState();
  const active = snap.sessions.find(s => s.id === snap.activeSession);
  saveUiResumeSnapshot({
    activeSession: snap.activeSession,
    remoteModel: snap.remoteModel,
    previewOpen: active?.previewOpen ?? null,
    fromUpdate: true,
  });
  await flushSessions().catch(() => undefined);
  return nativeAction<NativeJob>('operations', { kind: 'update-strata', args: { seamless: true } });
}
