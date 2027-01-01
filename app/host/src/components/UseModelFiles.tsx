import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Btn, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { getState } from '../lib/store';
import { navigate, parseLocation } from '../lib/router';
import { nativeCatalogModels } from '../lib/native-catalog';
import { captureChatOwner, rememberChatDownload } from '../lib/chat-model-work';
import { useModelImport } from './ModelImportCheck';
import { engineMissing } from './EngineWarning';
import { isQwen4CatalogGgufBuild, QWEN4_FAMILY as QWEN4 } from '../lib/qwen4';
import { NativeProgress } from './NativeProgress';
import { DownloadRow } from './DownloadsPanel';
import { bytesLabel, downloadAction, ROLE_LABEL, startDownload, useDownloads, VERIFIED_LABEL, type ScanBuild, type ScanResult } from '../lib/files';

interface VerifyStatus { id: string; state: 'running' | 'done' | 'error' | 'cancelled'; name: string | null; percent: number; result: ScanResult | null; error: string | null }
const isQwen4Gguf = (b: ScanBuild) => b.family === QWEN4 && isQwen4CatalogGgufBuild(b.model);
const verifyURL = (id: string) => `/api/native/files/verify/${encodeURIComponent(id)}`;
const cancelCheck = (id: string) => void api.del(verifyURL(id)).catch(() => { /* Late results are ignored even if cancellation fails. */ });

async function readScan(path: string) {
    const result = await api.post<{ cancelled?: boolean; scan: ScanResult }>('/api/native/files/scan', { path });
    return result.cancelled ? null : checkedScan(result.scan);
}
function checkedScan(scan: ScanResult) {
    const b = scan?.builds?.[0], target = scan?.use;
    if (!scan?.path || (target && (b?.family !== target.family || b?.model !== target.model)))
        throw new Error(tr('The files changed. Check them again.'));
    return scan;
}
function scanIdentity(scan: ScanResult) {
    const b = scan.builds[0];
    return JSON.stringify([scan.kind, scan.folder, scan.write_to, scan.use, b?.family, b?.model, b?.can_start,
        b?.files.map(f => [f.path, f.role, f.bytes, f.name]), b?.prepared, b?.missing, b?.optional_missing, b?.download_gb]);
}

/**
 * "Use model files I have": pick a folder or one file, see what Strata found in it (by content, not by name), what is missing and where it would go, then
 * Start (the files are used where they are: nothing is copied, renamed or changed) or Download the missing files. Control does the looking (`strata scan`).
 */
export function UseModelFiles({ onCustom, initialPath = '' }: { onCustom: (path: string) => void; initialPath?: string }) {
    const downloads = useDownloads();
    const [extras, setExtras] = useState(false);
    const [verify, setVerify] = useState<VerifyStatus | null>(null), [itemId, setItemId] = useState(''), [beside, setBeside] = useState(false), [preparedTo, setPreparedTo] = useState('');
    const timer = useRef<ReturnType<typeof setTimeout> | null>(null), verifyId = useRef('');
    function stopVerify() {
        if (timer.current) clearTimeout(timer.current);
        if (verifyId.current) cancelCheck(verifyId.current);
        verifyId.current = '';
    }
    useEffect(() => stopVerify, []);
    const { native, checked: scan, setChecked, pending, job, active: running, error, setError, clear, check, submit,
        install, confirmation, reject, generation, picker, reason } = useModelImport(initialPath, readScan, scanIdentity, () => {
        stopVerify(); setVerify(null); setExtras(false); setBeside(false); setPreparedTo(''); setItemId('');
    });
    const build = scan?.builds[0];
    /* A Qwen4 .strata tier whose model file is not the published one (a fine-tune of the same size, or the same file under another name): Strata's own install looks for the published file name, so Start would fail with 'is missing' (#8290). Such a file is a custom build: it is used by its own path, under the name the person chooses. */
    const ownTier = !!scan && !!build && build.family === QWEN4 && !isQwen4Gguf(build) && build.files.some(f => f.role === 'model' && (f.verified === 'mismatch' || (scan.files.find(x => x.path === f.path)?.pinned_name ?? f.name).toLowerCase() !== f.name.toLowerCase()));
    const ownPath = ownTier && scan ? (build?.files.find(f => f.role === 'model')?.path ?? scan.path) : scan?.path ?? '';
    const optional = build?.optional_missing ?? [];
    const extrasKnown = optional.length > 0 && optional.every(f => f.bytes != null && f.bytes > 0);
    const transferBytes = (build?.download_gb ?? 0) * 1e9 + (extras && extrasKnown ? optional.reduce((total, f) => total + f.bytes!, 0) : 0);
    const item = downloads.items.find(i => i.id === itemId);
    const unresolved = !!item && (item.state === 'paused' || item.state === 'failed');
    const downloading = !!item && (item.state === 'running' || item.state === 'queued' || item.state === 'verifying');
    /* The download of the missing files ended: look again, so Start is there. */
    const finished = useRef('');
    useEffect(() => { if (item?.state === 'done' && finished.current !== item.id && scan) { finished.current = item.id; void check(scan.path); } }, [item?.state, item?.id]);
    /* Where the prepared files would go: Control's own install plan says the data folder (the same answer Start uses), the rest is setup's fixed layout. */
    useEffect(() => {
        setPreparedTo('');
        const b = scan?.builds[0];
        if (!scan?.use || !b || !isQwen4Gguf(b) || !b.prepared.length)
            return;
        let live = true;
        void api.post<{ plan?: { data_folder?: string } }>('/api/native/plan', { family: scan.use.family, model: scan.use.model, gguf_dir: scan.use.gguf_dir, vision: 'no', kv: 'int8' })
            .then(r => { const d = r.plan?.data_folder; if (live && d) { const sep = d.includes(String.fromCharCode(92)) ? String.fromCharCode(92) : '/'; setPreparedTo([d, 'models', QWEN4, 'prepared', b.model].join(sep)); } })
            .catch(() => { /* the line then says Strata's own folder */ });
        return () => { live = false; };
    }, [scan]);
    const verifying = verify?.state === 'running';
    const busy = !!pending || !!running || downloading;
    const unavailable = scan?.use && reason(scan.use);
    const needsEngine = !!build && engineMissing(native, build.family);
    async function startVerify() {
        if (!scan || busy || verifying) return;
        const request = ++generation.current;
        setVerify({ id: '', state: 'running', name: null, percent: 0, result: null, error: null });
        setError('');
        try {
            const { id } = await api.post<{ id: string }>('/api/native/files/verify', { path: scan.path });
            if (request !== generation.current) { cancelCheck(id); return; }
            verifyId.current = id;
            const poll = async () => {
                try {
                    const status = await api.get<VerifyStatus>(verifyURL(id));
                    if (request !== generation.current) return;
                    if (status.id !== id) throw new Error(tr('The files changed. Check them again.'));
                    setVerify(status);
                    if (status.state === 'running') { timer.current = setTimeout(poll, 800); return; }
                    verifyId.current = '';
                    if (status.state === 'done' && status.result?.path === scan.path) {
                        const result = checkedScan(status.result);
                        if (scanIdentity(result) !== scanIdentity(scan)) setBeside(false);
                        setChecked(result);
                    } else if (status.state === 'cancelled') clear(scan.path);
                    else reject(status.error || tr('The files changed. Check them again.'));
                }
                catch (e) { if (request === generation.current) reject(e); }
            };
            void poll();
        }
        catch (e) { if (request === generation.current) reject(e); }
    }
    function download() {
        if (!scan || !build || busy || verifying || unresolved) return;
        const { activeSession, activeWorkspace } = getState();
        const fromChat = parseLocation(window.location.hash).query.get('from') === 'chat';
        const owner = 'strata.chat-draft.' + (activeSession ?? (activeWorkspace ? 'new.' + activeWorkspace : 'new'));
        const builds = fromChat && !build.custom && !ownTier
            ? nativeCatalogModels(native?.catalog?.families ?? []).flatMap(f => f.sizes)
                .filter(v => !v.custom && v.sourceFamily === build.family && v.model === build.model)
            : [];
        void submit(async () => {
            const getOwner = builds.length === 1 ? captureChatOwner(owner) : undefined;
            const started = await startDownload({ path: scan.path, dest: scan.write_to, optional: extras && extrasKnown }, item => {
                if (!getOwner) return;
                const [version] = builds;
                rememberChatDownload(getOwner(), item, { id: version.id, version }, scan.write_to ?? undefined);
            });
            setItemId(started.id);
        });
    }
    function start() {
        if (!scan?.use || !build?.can_start || extras || ownTier || busy || verifying || unavailable) return;
        const roles = scan.use.files, pictures = !!(roles.mmproj || roles.vision) && native?.visionReader === true;
        const files = isQwen4Gguf(build) ? Object.fromEntries(Object.entries(roles)
            .filter(([role]) => /^(?:shard[1-9]\d*|mmproj|mtp)$/.test(role))) : undefined;
        const target = scan.kind === 'file' && !isQwen4Gguf(build) ? scan.path : scan.use.gguf_dir;
        install({ family: scan.use.family, model: scan.use.model, gguf_dir: target, ...(files ? { gguf_files: files } : {}),
            ...(beside && build.prepared.length ? { prepared_beside: true } : {}), context: scan.use.family === 'inkling-2-mini' ? 32768 : (native?.catalog?.recommendation?.context ?? 32768), vision: pictures ? 'yes' : 'no' });
    }
    return <div className="use-files stack stack--lg">
        <section className="st-card native-choice">
            <h2 className="h3">{tr("Use model files I have")}</h2>
            {picker(false, downloading)}
        </section>
        {error ? <ErrorNotice message={error}/> : null}
        {scan && build ? <section className="st-card native-choice">
            <h2 className="h3" role="status">{build.title}</h2>
            <p className="small muted">{[build.family, build.model, build.files.length > 0 && build.files.every(f => f.verified === 'yes') && tr('Verified')].filter(Boolean).join(' · ')}</p>
            <ul className="files-list">
                {build.files.map(f => <li key={f.path} data-verified={f.verified}><Icon name={f.verified === 'mismatch' ? 'warning' : 'check'} size={16}/><span className="files-list__role">{tr(ROLE_LABEL[f.role] ?? 'Other file')}</span><span className="files-list__size">{bytesLabel(f.bytes)}</span><span className="small muted files-list__name" title={f.path}>{f.name}</span><span className="small files-list__state">{tr(VERIFIED_LABEL[f.verified])}</span></li>)}
                {build.missing.map(m => <li key={m.name} data-verified="missing"><Icon name="x" size={16}/><span className="files-list__role">{tr(ROLE_LABEL[m.role] ?? 'Other file')}</span><span className="files-list__size">{bytesLabel(m.bytes)}</span><span className="small muted files-list__name">{m.name}</span><span className="small files-list__state">{tr("Missing")}</span></li>)}
            </ul>
            {extrasKnown && <label className="check-row small">
                <input type="checkbox" checked={extras} disabled={busy || verifying} onChange={e => setExtras(e.target.checked)}/>
                <span>{tr('Include optional files')} · {optional.map(file =>
                    [tr(ROLE_LABEL[file.role] ?? 'Other file'), bytesLabel(file.bytes)].join(' ')).join(', ')}</span>
            </label>}
            {build.missing.length || extras ? <p className="small">{tr("Download goes to: {0}", [scan.write_to ?? ''])}</p> : null}
            {build.prepared.length ? <p className="small">{tr("Prepared files go to: {0}", [beside ? (scan.folder ?? '') : preparedTo || tr("Strata's own folder")])}</p> : null}
            {build.prepared.length ? <label className="check-row small"><input type="checkbox" checked={beside} disabled={busy || verifying} onChange={e => setBeside(e.target.checked)}/><span>{tr("Write prepared files next to my files")}</span></label> : null}
            {scan.writes_nothing ? <p className="small muted">{tr("Your files are not changed.")}</p> : null}
            {scan.problems.map(p => <p className="small muted" key={p}>{p}</p>)}
            {(downloading || unresolved) && item ? <ul className="dl-rows"><DownloadRow item={item} onAction={downloadAction} stale={downloads.status === 'error'} command={downloads.commands.get(item.id)}/></ul> : null}
            {verifying ? <p className="small" role="status">{tr("Verifying {0} {1}%", [verify?.name ?? '', verify?.percent ?? 0])}</p> : null}
            {build.can_start && scan.use && !ownTier && needsEngine ? <div className="import-engine-note" role="status"><Icon name="engine" size={16}/><span>{tr("This model's engine isn't installed yet. Strata will install it automatically when adding the model, or you can install it later from My models.")}</span></div> : null}
            {unavailable && !ownTier && <p className="small" role="status">{tr(unavailable)}</p>}
            <div className="native-model-actions">
                {build.can_start && scan.use && !ownTier && !extras ? <Btn variant="primary" icon="models" disabled={busy || verifying || !!unavailable} onClick={start}>{tr("Review files")}</Btn> : null}
                {(build.missing.length || extras) && !downloading && !unresolved && transferBytes > 0 ? <Btn icon="download" disabled={busy || verifying} onClick={download}>{tr("Download the missing {0}", [bytesLabel(transferBytes)])}</Btn> : null}
                {verifying ? <Btn onClick={() => clear(scan.path)}>{tr("Cancel")}</Btn> :
                    <Btn disabled={busy} onClick={() => void startVerify()}>{tr("Verify files")}</Btn>}
                {build.custom || ownTier ? <Btn disabled={busy || verifying} onClick={() => onCustom(ownPath)}>{tr("Use as my own build…")}</Btn> : null}
            </div>
        </section> : null}
        {scan && !build ? <section className="st-card native-choice">
            <h2 className="h3">{tr("No model Strata knows")}</h2>
            <ul className="files-list">{scan.files.map(f => <li key={f.path}><Icon name="warning" size={16}/><span className="files-list__role">{tr(ROLE_LABEL[f.role] ?? 'Other file')}</span><span className="files-list__size">{bytesLabel(f.bytes)}</span><span className="small muted files-list__name" title={f.path}>{f.name}</span></li>)}</ul>
            {scan.choices.map(c => <div key={c}><Btn size="sm" icon="folder" disabled={busy} onClick={() => void check(c)}>{c}</Btn></div>)}
            {scan.problems.map(p => <p className="small muted" key={p}>{p}</p>)}
            {scan.writes_nothing ? <p className="small muted">{tr("Your files are not changed.")}</p> : null}
            {(scan.files.some(f => f.role === 'model') || /\.(gguf|strata)$/i.test(scan.path)) ? <div className="native-model-actions"><Btn disabled={busy} onClick={() => onCustom(scan.path)}>{tr("Use as my own build…")}</Btn></div> : null}
        </section> : null}
        {running ? <NativeProgress job={running}/> : job?.state === 'error' ? <div className="stack">
            <ErrorNotice message={job.error ?? job.summary} detail={job.details}/>
            {needsEngine && <div className="native-model-actions"><Btn size="sm" icon="engine" onClick={() => navigate('models', undefined, { view: 'engines' })}>{tr("Engines")}</Btn></div>}
        </div> : job?.state === 'done' ? <section className="st-card import-done-card" role="status">
            <div className="import-done-card__copy">
                <span className="import-done-card__icon"><Icon name="check" size={18}/></span>
                <div>
                    <strong>{build?.title ?? tr("Model added")}</strong>
                    <p className="small muted">{tr(job.summary)}</p>
                </div>
            </div>
            <Btn variant="primary" icon="models" onClick={() => navigate('models')}>{tr("Open in My models")}</Btn>
        </section> : null}
        {confirmation}
    </div>;
}
