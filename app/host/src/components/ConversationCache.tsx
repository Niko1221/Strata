import { useRef, useState } from 'react';
import { api } from '../lib/client';
import { fileSize } from '../lib/deliverables';
import { tr } from '../lib/i18n';
import { Btn, ErrorNotice } from './ui';

interface Inventory {
    version: string;
    location: string;
    bytes: number;
    files: number;
    limitBytes: number;
    busy: boolean;
    overridden: boolean;
    eligible: boolean;
    enabled: boolean;
    supported: boolean | null;
    activeBytes: number | null;
}
type Action = 'inspect' | 'enable' | 'disable' | 'clear';
const size = (n: number) => n >= 2 ** 30 ? (n / 2 ** 30).toLocaleString(undefined, { maximumFractionDigits: 2 }) + ' GiB' : fileSize(n);

/** Inspect only on expansion. A chat never waits for a disk scan. */
export function ConversationCache({ model, running }: { model: string; running: boolean }) {
    const [info, setInfo] = useState<Inventory>();
    const [busy, setBusy] = useState(false);
    const [confirm, setConfirm] = useState(false);
    const [error, setError] = useState('');
    const [feedback, setFeedback] = useState('');
    const summary = useRef<HTMLElement>(null);
    const pending = useRef(false);
    async function run(mode: Action) {
        if (pending.current) return;
        pending.current = true;
        setBusy(true);
        setError('');
        setFeedback('');
        const url = '/api/native/models/' + encodeURIComponent(model) + '/conversation-cache';
        try {
            const result = mode === 'inspect' ? await api.get<Inventory>(url)
                : await api.post<Inventory>(url, { mode, version: info?.version });
            if (!result?.version || typeof result.location !== 'string' || !Number.isFinite(result.bytes))
                throw new Error(tr('Could not read the conversation cache.'));
            setInfo(result);
            if (mode === 'clear') setFeedback(tr('Saved cache cleared. Your conversations are unchanged.'));
            if (mode === 'disable' || mode === 'enable') setFeedback(tr('Applies the next time this model loads.'));
        } catch (e) {
            setInfo(undefined);
            setError(e instanceof Error ? e.message : tr('Could not read the conversation cache.'));
        } finally {
            setConfirm(false);
            setBusy(false);
            pending.current = false;
            if (mode === 'clear') summary.current?.focus();
        }
    }
    const locked = running || info?.busy;
    return <details className="conversation-cache" onToggle={event => {
        if (event.currentTarget.open) void run('inspect');
        else setConfirm(false);
    }}>
        <summary ref={summary}>{tr('Conversation cache')}</summary>
        <p className="small muted">{tr('Reuse compatible context after restarting this model. Saved chats are separate.')}</p>
        <div role="status" className="small">{busy ? tr('Working…') : feedback}</div>
        {error && <ErrorNotice message={tr('Could not read the conversation cache.')} detail={error} onRetry={() => void run('inspect')}/>}
        {info && <div className="stack stack--sm">
            <label className="conversation-cache__choice">
                <input type="checkbox" checked={info.enabled} disabled={busy || locked || info.overridden || !info.eligible || info.supported === false || confirm}
                    onChange={event => void run(event.target.checked ? 'enable' : 'disable')}/>
                {tr('Keep cache after restart')}
            </label>
            <div className="small">
                {tr('{0} saved on disk', [size(info.bytes)])}
                {info.enabled && info.eligible && info.supported !== false && <> · {tr('{0} limit per compatible version', [size(info.limitBytes)])}</>}
            </div>
            {info.overridden && <div className="small muted">{tr('Disabled by the environment.')}</div>}
            {info.supported && info.activeBytes !== null && <div className="small muted">
                {info.activeBytes > 0 ? tr('Active cache limit for this run is {0}.', [size(info.activeBytes)])
                    : tr('Saved cache is inactive for this run.')}
            </div>}
            <div className="small muted" dir="auto">{info.location}</div>
            <div className="small muted">{!info.eligible || info.supported === false
                ? tr('Unavailable with the current engine or custom settings.')
                : locked ? tr('Unload this model to change or clear its cache.')
                : info.supported === null ? tr('Requires a compatible engine.') : ''}</div>
            {confirm && !locked && <div role="alert" className="small">{tr('Clear saved cache for this model? Its next reply may take longer.')}</div>}
            <div className="conversation-cache__actions">
                {confirm && !locked ? <>
                    <Btn size="sm" disabled={busy} onClick={() => {setConfirm(false); summary.current?.focus();}}>{tr('Cancel')}</Btn>
                    <Btn size="sm" variant="danger" disabled={busy} onClick={() => void run('clear')}>{tr('Clear saved cache')}</Btn>
                </> : <>
                    <Btn size="sm" icon="refresh" disabled={busy} onClick={() => void run('inspect')}>{tr('Refresh')}</Btn>
                    <Btn size="sm" disabled={busy || locked || !info.files} onClick={() => setConfirm(true)}>{tr('Clear saved cache')}</Btn>
                </>}
            </div>
        </div>}
    </details>;
}
