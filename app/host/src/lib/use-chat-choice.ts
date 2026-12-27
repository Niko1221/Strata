import { useState } from 'react';
import { getState, pushToast, selectRemoteModel, useStore } from './store';
import { type NativeInstance, nativeAction, nativeState } from './native';
import { tr } from './i18n';
import { plainFailureText } from './plain-errors';
import { instanceReady } from './no-model';

/** Changing the default is an explicit action, independent of the model being monitored. */
export function useChatChoice(onSelected: () => void) {
  const [switching, setSwitching] = useState('');
  const streaming = useStore((s) => s.streaming);
  async function choose(instance: NativeInstance) {
    if (switching || streaming || !instanceReady(instance)) return;
    const { activeSession, remoteModel } = getState();
    const stillReady = () => nativeState()?.instances.some(i => i.id === instance.id && i.loadedAt === instance.loadedAt && instanceReady(i));
    if (!stillReady()) return;
    setSwitching(instance.id);
    try {
      if (instance.id !== nativeState()?.defaultId) {
        await nativeAction(`instances/${instance.id}/default`);
        if (!stillReady() || nativeState()?.defaultId !== instance.id) {
          pushToast('warn', 'Couldn’t confirm the model switch', 'Check the selected model and try again.');
          return;
        }
        pushToast('success', tr('{0} is now the default for chat.', [instance.label]));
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
  const blocked = streaming || !!switching;
  return { choose, blocked, switching };
}
