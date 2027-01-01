import { useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, ErrorNotice } from './ui';
import { sizeGb } from '../lib/format';
import type { NativeJob } from '../lib/native';
/** The v3 file of an installed Qwen4-35B-A3B Compact or Balanced that is still the v2 file (owner, 2026-12-10). v2 is a whole, runnable install: it keeps working, and nothing is downloaded until Update is pressed.
 *  "Later" hides the question until the next app start (this page's memory), the small mark stays. The update is Control's (strata models update): downloaded beside the old file, checked, swapped in, the old file deleted last. */
export const updateLater = new Set<string>();
export function V3UpdateCard({ model, update, hint, runningModel, busy, job, onStart }: { model: string; update: { newBytes: number; oldBytes: number; engineBytes?: number; engine?: unknown }; hint?: string | null; runningModel?: boolean; busy: boolean; job?: NativeJob; onStart: () => void | Promise<void> }) {
    const [, bump] = useState(0);
    const later = updateLater.has(model), running = job?.state === 'running';
    return <section className="native-v3-update" data-later={later} role="status">
     <span className="native-v3-mark">{tr("Update available: v3")}</span>
     {later && !running && <Btn size="sm" variant="ghost" onClick={() => {updateLater.delete(model); bump(n => n + 1);}}>{tr('Review update')}</Btn>}
     {!later || running ? <>
      {runningModel && <p className="small">{tr('Updating will unload this model.')}</p>}
      <p className="small">{tr("A newer file (v3) of this model is available. Your current file keeps working. The update downloads {0} and replaces it only when the new file is whole and checked.", [sizeGb((update.newBytes + (update.engineBytes ?? 0)) / 1e9)])}</p>
      {update.engine ? <p className="small">{tr("The update first installs the newer Qwen4 engine, then downloads the new file. If the engine cannot be installed, nothing else changes.")}</p> : null}
      {hint ? <p className="small muted">{tr(hint)}</p> : null}
      {job?.state === 'error' ? <ErrorNotice message={job.error ?? job.summary} action={tr("Try again")} onRetry={() => void onStart()}/> : null}
      {!running ? <div className="native-v3-actions"><Btn variant="primary" size="sm" disabled={busy} onClick={() => void onStart()}>{tr("Update")}</Btn><Btn variant="ghost" size="sm" disabled={busy} onClick={() => { updateLater.add(model); bump(n => n + 1); }}>{tr("Later")}</Btn></div> : null}
     </> : null}
    </section>;
}
