import type { NativeInstance, NativeState } from './native';
import type { RemoteReadiness } from './composer-model';

// A failed poll retains the last instance so Monitor can show its last reading.
// The retained status alone does not establish that it can accept a new request.
// A held model takes one: its server answers with the reason, or starts the engine again when its time is over.
export function instanceReady(i: { status: string; phase?: string; held?: boolean }) {
  return i.status === 'ready' && (i.phase !== 'unavailable' || !!i.held) && i.phase !== 'error';
}

/** Match resolveInstance on the host. A different ready instance is not a fallback for an explicit default. */
export function chatInstance(native: NativeState | null): NativeInstance | undefined {
  if (!native) return;
  if (native.defaultId) return native.instances.find(i => i.id === native.defaultId);
  if (native.instances.length === 1) return native.instances[0];
  // Older hosts did not report a default.
  if (native.defaultId === undefined) return native.instances.find(instanceReady);
}

/**
 * Why a message cannot be sent right now, in plain words, or null when a model can answer. One answer for the composer's Send and for the
 * store, so a run never starts without a model. A model that is still downloading shows its progress instead of "none".
 */
export function noModelNotice(native: NativeState | null, opts: { remote?: RemoteReadiness; libraryLoaded?: boolean; composer?: boolean } = {}): { title: string; message: string } | null {
  if (opts.remote === true) return null;
  if (opts.remote === 'checking') return { title: 'Checking API model…', message: 'Checking the API connection for this chat…' };
  if (opts.remote === 'unknown') return { title: 'API status unknown', message: 'Couldn’t check this chat’s API connection. Try again.' };
  if (opts.remote === 'missing') return { title: 'API model unavailable', message: 'Reconnect this chat’s API model or choose another model.' };
  const instance = chatInstance(native);
  if (instance && instanceReady(instance)) return null;
  if (instance?.status === 'ready') return { title: 'Status unavailable', message: 'Waiting for the local model to reconnect.' };
  if (!native?.instances.length && opts.libraryLoaded) return null;
  if (native?.instances.some(instanceReady)) return { title: 'Choose a model', message: 'This chat’s model is unavailable. Choose a ready model.' };
  const downloading = native?.jobs?.find(j => j.state === 'running' && (j.result?.install?.download || /install|prepare|download|pull|fetch/i.test(j.kind)));
  if (downloading) {
    const percent = Number(downloading.result?.install?.download?.percent);
    return { title: 'A model is downloading', message: Number.isFinite(percent) ? `Your model is downloading (${Math.round(percent)}%). Load it when the download finishes.` : 'Your model is downloading. Load it when the download finishes.' };
  }
  if (native?.instances.some(i => i.status === 'loading')) return { title: 'The model is loading', message: 'Your model is still loading. You can chat in a moment.' };
  return { title: 'No model is loaded', message: opts.composer ? 'No model is loaded. Load one in Models to send this message.' : 'No model is loaded. Load one in Models first.' };
}

/** A live Strata worker can accept a send while its weights are unloaded.
 * A removed instance has no worker left to reload them. */
export function localModelStatus(native: NativeState | null) {
  if (!native?.instances.length) return null;
  const selected = chatInstance(native);
  if (selected?.status === 'loading' || (selected?.status === 'ready' && selected.phase === 'loading')) return 'Loading model…';
  if (!selected || !instanceReady(selected)) return 'Status unavailable';
  return selected.phase === 'unloaded' ? 'Unloaded · Loads on send' : 'Model ready';
}
