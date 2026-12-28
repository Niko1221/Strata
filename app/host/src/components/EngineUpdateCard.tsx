import { useState } from 'react';
import { navigate } from '../lib/router';
import { tr } from '../lib/i18n';
import { Btn, Icon } from './ui';
import type { NativeState } from '../lib/native';

/** Strata Control's last check found a newer engine than the one installed: its numbers come from the
 *  check kept on this PC (`update_available` of `strata components engine`), so showing the card reads no network. After an app or Control update this is how a
 *  person with an older engine is told (#4848). */
export const engineUpdateOffered = (native: NativeState | null | undefined) => {
  const offer = native?.engine?.updateAvailable;
  if (!(offer && offer.engine)) return false;
  // Don't prompt about an uninstalled generic engine when this PC already runs up-to-date shape engines.
  if (native?.engine?.usable === false && native.engine.shapes?.some(s => s.usable)) return false;
  return true;
};

/** Opening a recommendation never starts an update. */
export function EngineUpdateCard({ native }: { native: NativeState | null | undefined; busy: boolean }) {
  const [hidden, setHidden] = useState(false);
  if (!engineUpdateOffered(native) || hidden) return null;
  return <div className="engine-warning engine-update" role="status">
    <Icon name="engine" size={18}/>
    <div><p>{tr('A newer engine is available for this computer. Your models and settings stay as they are.')}</p></div>
    <div className="engine-update__actions">
      <Btn size="sm" onClick={() => navigate('models', undefined, {view: 'engines'})}>{tr('Engines')}</Btn>
      <Btn size="sm" variant="ghost" onClick={() => setHidden(true)}>{tr('Hide')}</Btn>
    </div>
  </div>;
}
