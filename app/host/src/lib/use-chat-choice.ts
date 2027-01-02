import { useState, useSyncExternalStore } from 'react';
import { getState, go, pushToast, selectRemoteModel, useStore } from './store';
import { type NativeInstance, type NativeJob, nativeAction, nativeState, subscribeNative } from './native';
import { tr } from './i18n';
import { plainFailureText } from './plain-errors';
import { instanceReady } from './no-model';
import { chatLocalModelDisplay } from './chat-model-display';
import { nativeCatalogModels } from './native-catalog';
import { libraryAction, libraryEntries, localLoadOptions, reviewedInstances, savedLoad, type InstalledModel } from './model-library';

export interface PendingLocalSwitch {
  model: string;
  label: string;
  jobId: string | null;
}

let pendingSwitch: PendingLocalSwitch | null = null;
const switchListeners = new Set<() => void>();
let unsubNative: (() => void) | null = null;

function notifySwitch() {
  switchListeners.forEach(fn => fn());
}

function setPendingSwitch(next: PendingLocalSwitch | null) {
  pendingSwitch = next;
  notifySwitch();
}

function ensureSwitchWatcher() {
  if (unsubNative) return;
  unsubNative = subscribeNative(() => {
    const active = pendingSwitch;
    if (!active) return;
    const n = nativeState();
    if (!n) return;
    const job = active.jobId ? n.jobs.find(j => j.id === active.jobId) : n.jobs.find(j => j.kind === 'load' && j.model === active.model && j.state === 'running');
    const readyInst = n.instances.find(i => i.model === active.model && instanceReady(i));
    if (readyInst && (!job || job.state === 'done')) {
      const label = active.label;
      setPendingSwitch(null);
      if (getState().remoteModel) selectRemoteModel(null);
      if (n.defaultId !== readyInst.id) {
        void nativeAction(`instances/${readyInst.id}/default`).catch(() => {});
      }
      pushToast('success', tr('{0} is ready for chat.', [label]));
      return;
    }
    if (job && (job.state === 'error' || job.state === 'cancelled')) {
      const err = job.error || job.summary;
      setPendingSwitch(null);
      if (job.state === 'error' && err) {
        pushToast('error', plainFailureText(err).message);
      }
      return;
    }
    if (!job && !n.instances.some(i => i.model === active.model && i.status === 'loading')) {
      // Load job left the recent window without an active instance.
      setPendingSwitch(null);
    }
  });
}

export function usePendingLocalSwitch(): PendingLocalSwitch | null {
  return useSyncExternalStore(
    fn => {
      switchListeners.add(fn);
      return () => { switchListeners.delete(fn); };
    },
    () => pendingSwitch,
    () => null,
  );
}

/** Changing the default or loading a downloaded local model right inside chat without leaving the conversation. */
export function useChatChoice(onSelected: () => void) {
  const [switching, setSwitching] = useState('');
  const streaming = useStore((s) => s.streaming);
  const loadingSwitch = usePendingLocalSwitch();

  async function choose(instance: NativeInstance, cleanLabel?: string) {
    if (switching || streaming || !instanceReady(instance)) return;
    const { activeSession, remoteModel } = getState();
    const stillReady = () => nativeState()?.instances.some(i => i.id === instance.id && i.loadedAt === instance.loadedAt && instanceReady(i));
    if (!stillReady()) return;
    const n = nativeState();
    const displayTitle = cleanLabel || chatLocalModelDisplay(instance, n?.catalog?.families, n?.instances).title || instance.label;
    setSwitching(instance.id);
    try {
      if (instance.id !== nativeState()?.defaultId) {
        await nativeAction(`instances/${instance.id}/default`);
        if (!stillReady() || nativeState()?.defaultId !== instance.id) {
          pushToast('warn', 'Couldn’t confirm the model switch', 'Check the selected model and try again.');
          return;
        }
        pushToast('success', tr('{0} is now the default for chat.', [displayTitle]));
      }
      // The chat may have changed while the engine was responding.
      if (activeSession !== getState().activeSession || remoteModel !== getState().remoteModel) return;
      if (remoteModel) selectRemoteModel(null);
      onSelected();
    } catch (e) {
      pushToast('error', plainFailureText(e instanceof Error ? e.message : String(e)).message);
    } finally {
      setSwitching('');
    }
  }

  /** Load and switch to an installed local model in-place inside the current chat without navigating away. */
  async function chooseDownloaded(saved: InstalledModel, cleanLabel?: string) {
    if (switching || streaming || loadingSwitch) return;
    const n = nativeState();
    if (!n) return;
    const existingReady = n.instances.find(i => i.model === saved.model && instanceReady(i));
    if (existingReady) {
      await choose(existingReady, cleanLabel);
      return;
    }
    const label = cleanLabel || chatLocalModelDisplay(saved, n.catalog?.families, n.installed?.models).title || saved.model_name || saved.model;
    const existingLoading = n.instances.find(i => i.model === saved.model && i.status === 'loading');
    if (existingLoading) {
      ensureSwitchWatcher();
      setPendingSwitch({ model: saved.model, label, jobId: n.jobs.find(j => j.kind === 'load' && j.model === saved.model && j.state === 'running')?.id ?? null });
      onSelected();
      return;
    }

    const families = n.catalog?.families ? nativeCatalogModels(n.catalog.families, n.installed?.models) : [];
    const entries = libraryEntries(n, families);
    const entry = entries.downloaded.find(e => e.id === saved.model) ?? { id: saved.model, saved };
    const action = libraryAction(entry, n);
    let request = savedLoad(entry, n, false);
    if (!request && action === 'load') {
      request = {
        kind: 'load',
        args: {
          model: saved.model,
          multiple: false,
          ...localLoadOptions(saved),
          confirmedUnloads: reviewedInstances(n),
          ...(saved.resourceProfile ? { resourceProfile: saved.resourceProfile } : {}),
        },
      };
    }
    if (!request) {
      onSelected();
      pushToast('info', tr('{0} needs attention before loading.', [label]), tr('Opening Models to check this version.'));
      go('models', saved.model);
      return;
    }

    ensureSwitchWatcher();
    setSwitching(saved.model);
    setPendingSwitch({ model: saved.model, label, jobId: null });
    onSelected();
    try {
      const job = await nativeAction<NativeJob>('operations', request, accepted => {
        if (accepted?.id) {
          setPendingSwitch({ model: saved.model, label, jobId: accepted.id });
        }
      });
      if (job?.id && pendingSwitch?.model === saved.model) {
        setPendingSwitch({ model: saved.model, label, jobId: job.id });
      }
      // If load already finished synchronously during nativeAction, finalize immediately.
      const latest = nativeState();
      const readyNow = latest?.instances.find(i => i.model === saved.model && instanceReady(i));
      if (readyNow) {
        setPendingSwitch(null);
        if (getState().remoteModel) selectRemoteModel(null);
        pushToast('success', tr('{0} is ready for chat.', [label]));
      }
    } catch (e) {
      setPendingSwitch(null);
      pushToast('error', plainFailureText(e instanceof Error ? e.message : String(e)).message);
    } finally {
      setSwitching('');
    }
  }

  const blocked = streaming || !!switching || !!loadingSwitch;
  return { choose, chooseDownloaded, blocked, switching, loadingSwitch };
}
