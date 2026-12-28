import { tr } from '../lib/i18n';
import { Btn, Icon } from './ui';
import type { NativeState } from '../lib/native';

import { shapeEngineUsable } from '../lib/model-pick';
export { shapeEngineUsable };

/** The app could not find or recognise an engine for this computer (none installed and none in the feed, another card family, a driver that is too old). It still downloads the model
 *  (owner decision 2026-10-18) and says so before and during the download; loading says the same with the next step.
 *  Suppressed for shape-engine families (`inkling-2-mini`, `hy4-flash`) when their shape engine is already installed and usable. */
export const engineMissing = (native: NativeState | null | undefined, family?: string | null) =>
  !!native?.engine && native.engine.usable === false && !shapeEngineUsable(native, family);

/** Show repair at the point of need, keeping the model and unsaved controls mounted. */
export function EngineWarning({ native, family, onReview }: { native: NativeState | null | undefined; family?: string | null; onReview?: () => void }) {
  if (!engineMissing(native, family)) return null;
  const wrongMake = native?.engine?.wrongMake && native.engine.notice;
  return <div className="engine-warning" role="status">
    <Icon name="info" size={18}/>
    <div>
      <p>{wrongMake || tr("Strata didn’t recognise an engine for this computer. The model will download, but it may not run until the right engine is installed (Models → Engines).")}</p>
      {!wrongMake && native?.engine?.notice && <small className="muted">{tr(native.engine.notice)}</small>}
      {onReview && <p><Btn size="sm" onClick={onReview}>{tr("Review engine")}</Btn></p>}
    </div>
  </div>;
}
