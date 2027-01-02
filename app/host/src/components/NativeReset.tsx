import { tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { Btn, Dialog, ErrorNotice } from './ui';
import { nativeAction, type NativeJob } from '../lib/native';
import { api } from '../lib/client';
import { resetPlanLines, type ResetPlan } from '../lib/reset-plan';

/** "Reset this model's settings" (A9). Control's strata_reset_model says what goes back to the current defaults and what stays; the person reads it in plain words built from the plan's
 *  structured fields (never Control's own text, which is written for the Terminal and for an agent), and only then does the host reset the model and prepare it again with the page's own
 *  choices (`installValues`). The files are never touched. */
export function NativeResetDialog({ id, installValues, onClose, onStarted }: { id: string | null; installValues: Record<string, unknown>; onClose: () => void; onStarted: (jobId: string) => void }) {
    const [plan, setPlan] = useState<{ plan: ResetPlan | null } | null>(null), [error, setError] = useState(''), [pending, setPending] = useState(false);
    useEffect(() => {
        setPlan(null); setError('');
        if (!id) return;
        let gone = false;
        api.post<{ plan?: ResetPlan | null }>('/api/native/reset-plan', { model: id })
            .then(r => { if (!gone) setPlan({ plan: r?.plan ?? null }); })
            .catch(e => { if (!gone) setError(e instanceof Error ? e.message : String(e)); });
        return () => { gone = true; };
    }, [id]);
    function close() { if (!pending) onClose(); }
    async function reset() {
        setPending(true); setError('');
        try {
            const job = await nativeAction<NativeJob>('operations', { kind: 'reset', args: { model: id, install: installValues } });
            onStarted(job.id);
            onClose();
        }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }
    const lines = plan ? resetPlanLines(plan.plan) : null;
    return <Dialog open={!!id} compact title={tr("Reset this model's settings?")} onClose={close} actions={<><Btn disabled={pending} onClick={close}>{tr("Keep my settings")}</Btn><Btn variant="primary" disabled={pending || plan === null} onClick={() => void reset()}>{tr("Reset and prepare again")}</Btn></>}>
      {error ? <ErrorNotice message={error}/> : lines === null ? <p className="small muted">{tr("Checking what a reset changes…")}</p> : <div className="stack stack--sm">
        <p className="small"><strong>{lines.header}</strong></p>
        <ul className="small">{lines.changes.map(line => <li key={line}>{line}</li>)}</ul>
        {lines.kept.map(line => <p key={line} className="small muted">{line}</p>)}
      </div>}
    </Dialog>;
}
