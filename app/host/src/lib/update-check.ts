import { useEffect, useMemo, useState } from 'react';
import { useStore } from './store';
import { useNative } from './native';
import { appVersionLabel } from './app-version';
import { shownEngineVersion } from './engine-version';
import { readUpdateCache, saveUpdateCache, type InstalledVersions } from './update-cache';
import { strataUpdateWaiting } from './update-waiting';
import type { UpdateCheckResult } from './types';

/** The installed versions the cached check belongs to. Same values the Settings version rows show. */
export function useInstalledVersions(): InstalledVersions {
  const nativeKey = useNative(n => `${n?.available ? '1' : '0'}|${n?.version ?? ''}|${n?.installed?.engine?.version ?? ''}`);
  const shapeVersions = useNative(n => n?.engine?.shapes?.map(s => `${s.shape}@${s.version ?? ''}`).sort().join('|') || null);
  const [avail, controlVer, instEngineVer] = nativeKey.split('|');
  const storeEngineVersion = useStore(s => s.engine?.engine.version);
  const setupAppVersion = useStore(s => s.setup?.app.version);
  const appVersion = appVersionLabel(setupAppVersion, controlVer || null) ?? null;
  const engineVersion = shownEngineVersion(
    avail === '1' || controlVer || instEngineVer ? { available: avail === '1', installed: { engine: { version: instEngineVer || null } } } : null,
    storeEngineVersion,
  ) ?? null;
  const controlVersion = controlVer || null;
  return useMemo(() => ({ appVersion, engineVersion, controlVersion, shapeVersions }), [appVersion, engineVersion, controlVersion, shapeVersions]);
}

/** The one place the app asks the host to check for updates. Called only from a button press. */
export async function fetchUpdateCheck(signal?: AbortSignal): Promise<UpdateCheckResult> {
  const response = await fetch('/api/updates/check', { signal });
  if (!response.ok) throw new Error('Could not check for updates. Try again.');
  const data = await response.json() as UpdateCheckResult;
  if (!data.strata?.status || !data.engine?.status || !data.checkedAt) throw new Error('The update service returned an incomplete result.');
  return data;
}

const EVENT = 'strata:update-check';

/** Remember a finished check and tell every Settings panel that shows it. */
export function publishUpdateCheck(result: UpdateCheckResult, now: InstalledVersions) {
  saveUpdateCache(result, now);
  try { window.dispatchEvent(new Event(EVENT)); } catch { /* No window, nothing to refresh. */ }
}

/** True while a new Strata (app or Control) is waiting, from what the app already knows (see strataUpdateWaiting). Never touches the network. */
export function useStrataUpdateWaiting(): boolean {
  // Narrow selector over useNative() kept state so GPU metrics ticks do not redraw SidebarUpdateCard.
  const appOffer = useNative(n => n?.engine?.updateAvailable?.app ?? '');
  const last = useLastUpdateCheck(useInstalledVersions());
  return strataUpdateWaiting(last, appOffer ? { engine: { updateAvailable: { app: appOffer } } } : null);
}

/** The last known check result, read from this computer. Never touches the network. */
export function useLastUpdateCheck(now: InstalledVersions): UpdateCheckResult | null {
  const [, tick] = useState(0);
  useEffect(() => {  // guardrails-allow SEMANTIC-005: reviewed: intentionally curated dependency array in this upstream effect
    const refresh = () => tick(n => n + 1);
    window.addEventListener(EVENT, refresh);
    return () => window.removeEventListener(EVENT, refresh);
  }, []);
  return readUpdateCache(now);
}
