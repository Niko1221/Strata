import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, Icon } from './ui';
import type { NativeState } from '../lib/native';

import { shapeEngineUsable } from '../lib/model-pick';
export { shapeEngineUsable };

/** True when this computer has no compatible engine for the chosen model family.
 *  Suppressed for shape-engine families (`inkling-2-mini`, `hy4-flash`, etc.) when their shape engine is already installed and usable. */
export const engineMissing = (native: NativeState | null | undefined, family?: string | null) =>
  !!native?.engine && native.engine.usable === false && !shapeEngineUsable(native, family);

/** Clear, dismissible notice shown once a user has a downloaded model that needs an engine. */
export function EngineWarning({ native, family, onReview }: { native: NativeState | null | undefined; family?: string | null; onReview?: () => void }) {
  const [hidden, setHidden] = useState(false);
  const missing = engineMissing(native, family);
  useEffect(() => { setHidden(false); }, [family, missing]);
  if (!missing || hidden) return null;
  const wrongMake = !!native?.engine?.wrongMake;
  return <div className="engine-warning" role="status">
    <Icon name="info" size={18}/>
    <div>
      <p>{wrongMake
        ? tr('This engine is for a different GPU. Install the right engine before running this model.')
        : tr('An engine is needed before this model can run.')}</p>
      <div className="engine-warning__actions">
        {onReview && <Btn size="sm" onClick={onReview}>{tr("Review engine")}</Btn>}
        <Btn size="sm" variant="ghost" onClick={() => setHidden(true)}>{tr("Hide")}</Btn>
      </div>
    </div>
  </div>;
}
