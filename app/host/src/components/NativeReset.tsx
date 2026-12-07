import { tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { Btn, Dialog, ErrorNotice } from './ui';
import { nativeAction, type NativeJob } from '../lib/native';
import { api } from '../lib/client';

/** "Reset this model's settings" (A9). Control's strata_reset_model says what goes back to the current defaults and what stays; the person reads that, and only then does the host
 *  reset the model and prepare it again with the page's own choices (`installValues`). The files are never touched. */
export function NativeResetDialog({ id, installValues, onClose, onStarted }: { id: string | null; installValues: Record<string, unknown>; onClose: () => void; onStarted: (jobId: string) => void }) {
    const [text, setText] = useState<string | null>(null), [error, setError] = useState(''), [pending, setPending] = useState(false);
    useEffect(() => {
        setText(null); setError('');
        if (!id) return;
        let gone = false;
        api.post<{ summary?: string }>('/api/native/reset-plan', { model: id })
            .then(r => { if (!gone) setText(String(r?.summary ?? '')); })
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
    return <Dialog open={!!id} compact title={tr("Reset this model's settings?")} onClose={close} actions={<><Btn disabled={pending} onClick={close}>{tr("Keep my settings")}</Btn><Btn variant="primary" disabled={pending || text === null} onClick={() => void reset()}>{tr("Reset and prepare again")}</Btn></>}>
      {error ? <ErrorNotice message={error}/> : text === null ? <p className="small muted">{tr("Checking what a reset changes…")}</p> : <p className="small" style={{ whiteSpace: 'pre-wrap' }}>{text}</p>}
      <p className="small muted">{tr("Your model files stay on this computer.")}</p>
    </Dialog>;
}
