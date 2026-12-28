import { useEffect, useRef, useState } from 'react';
import { useImeKeys } from '../lib/ime-keys';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { fileSize, gb } from '../lib/format';
import { planStorage, plannedGb, type DownloadPlan } from '../lib/discover-actions';
import { DownloadGuard, LoadAfterChoice } from './DownloadConfirmation';
import { gpuUnavailable, modelUnavailable } from '../lib/model-pick';
import { backendReason } from '../../server/model-support.mjs';
import { nativeAction, nativeState, useNative, type NativeJob, type NativeState } from '../lib/native';
import { engineMissing } from './EngineWarning';
import { QWEN4_FAMILY, qwen4KvPick } from '../lib/qwen4';
import { Btn, Dialog, Icon } from './ui';

type Target = { family: string; model: string };
type Approval = {
    args: Target & Record<string, unknown>;
    amount: number;
    storage: ReturnType<typeof planStorage>;
    loadAfter: boolean;
    revised: boolean;
    copyTarget?: string;
    names?: string[];
};
const liveModels = (native: NativeState | null) => (native?.instances ?? []).filter(i => i.status !== 'error');
const familyFor = (native: NativeState | null, target: Target) =>
    native?.catalog?.families.find(f => f.family === target.family);
const rowFor = (native: NativeState | null, target: Target) =>
    familyFor(native, target)?.sizes.find(v => v.model === target.model);

function blocked(native: NativeState | null, target: Target) {
    if (!native?.available || native.error || native.checking) return native?.error || 'Couldn’t check installed models.';
    const live = liveModels(native);
    if (native.jobs.some(j => j.state === 'running') || live.some(i => i.status !== 'ready')) return 'A model operation is in progress.';
    const row = rowFor(native, target);
    return row ? modelUnavailable({ ...row, sourceFamily: target.family, edition: '', images: !!row.images }, native)
        : gpuUnavailable(native) || backendReason(native.hardware, target.family, target.model);
}

/** The two file pickers share a selection generation. Old scans, verification polls and final
 * checks cannot replace it or start an install after a new selection or route change. */
export function useModelImport<T extends { path: string }>(
    initialPath: string,
    read: (path: string) => Promise<T | null>,
    identity: (result: T) => string,
    reset: (result: T | null) => void,
) {
    const native = useNative(), ime = useImeKeys();
    const [typed, setTyped] = useState(initialPath), [checked, setChecked] = useState<T | null>(null);
    const [pending, setPending] = useState<'scan' | 'submit' | null>(null), [error, setError] = useState('');
    const [approval, setApproval] = useState<Approval | null>(null), [jobId, setJobId] = useState('');
    const [copied, setCopied] = useState('');
    const generation = useRef(0), pathInput = useRef<HTMLInputElement>(null);
    const job = native?.jobs.find(j => j.id === jobId);
    const active = native?.jobs.find(j => j.state === 'running');
    const busy = !!pending || !!active;

    function clear(path: string) {
        generation.current++;
        setCopied(''); setChecked(null); setTyped(path); setPending(null); setApproval(null); setError(''); setJobId('');
        reset(null);
    }
    function reject(reason: unknown) {
        clear(typed);
        setError(reason instanceof Error ? reason.message : String(reason));
    }
    async function check(path: string) {
        if (busy) return;
        clear(path || typed);
        const id = generation.current;
        setPending('scan');
        try {
            const result = await read(path);
            if (generation.current !== id || !result) return;
            setTyped(result.path); setChecked(result); reset(result);
        } catch (e) {
            if (generation.current === id) setError(e instanceof Error ? e.message : String(e));
        } finally {
            if (generation.current === id) setPending(null);
        }
    }
    useEffect(() => {
        if (initialPath) void check(initialPath);
        return () => { generation.current++; };
    }, [initialPath]);

    useEffect(() => {
        function dropped(event: Event) {
            const path = (event as CustomEvent).detail;
            if (typeof path === 'string' && path && !busy && !pathInput.current?.readOnly && !approval && !document.querySelector('[role="dialog"]')) {
                void check(path);
            }
        }
        window.addEventListener('strata:model-drop', dropped);
        return () => window.removeEventListener('strata:model-drop', dropped);
    });

    // Re-read the file list and sizes only, never rehash the model implicitly.
    async function submit(action: (id: number) => Promise<void>) {
        if (busy || !checked || typed !== checked.path) return;
        const id = ++generation.current;
        setPending('submit'); setError(''); setJobId('');
        try {
            const latest = await read(checked.path);
            if (id !== generation.current) return;
            if (!latest || latest.path !== typed || identity(latest) !== identity(checked))
                throw new Error(tr('The files changed. Check them again.'));
        } catch (e) {
            if (id === generation.current) reject(e);
            return;
        }
        try {
            await action(id);
        } catch (e) {
            if (id === generation.current) setError(e instanceof Error ? e.message : String(e));
        } finally {
            if (id === generation.current) setPending(null);
        }
    }

    function install(args: Approval['args'], approved?: Approval) {
        if (busy || !checked || typed !== checked.path) return;
        const reason = blocked(nativeState(), args);
        if (reason) { setError(tr(reason)); return; }
        void submit(async id => {
            const state = nativeState();
            const failure = blocked(state, args);
            if (failure) throw new Error(tr(failure));
            const q4 = rowFor(state, args)?.qwen4;
            const kv = args.family === QWEN4_FAMILY ? qwen4KvPick(args.model, q4?.backend, null, q4?.kv_choices, q4?.kv) : 'int8';
            const request = { ...args, kv, reviewDownload: true, loadAfter: false };
            const result = await api.post<DownloadPlan>('/api/native/plan', request);
            if (generation.current !== id) return;
            const amount = plannedGb(result, null), plan = result.plan;
            if (!plan || amount === null) throw new Error(tr('Download size unavailable'));
            if ((plan.family && plan.family !== args.family) || (plan.model && plan.model !== args.model))
                throw new Error(tr('The files changed. Check them again.'));
            if (args.ownFiles && (!result.review?.key || result.review.ownFiles !== args.ownFiles || (args.ownFiles === 'copy' && !plan.copy_target)))
                throw new Error(tr('Update Strata to manage these files.'));
            const storage = planStorage(result, amount, state?.downloadDirectory || state?.installed?.data_folder, state?.downloadFreeBytes);
            if (storage.issue) throw new Error(tr(storage.issue));
            if (!approved || approved.storage.key !== storage.key) {
                setApproval({args, amount, storage, loadAfter: false, revised: !!approved, copyTarget: plan.copy_target, names:plan.install_names ?? []});
                return;
            }
            setApproval(null);
            const started = await nativeAction<NativeJob>('operations', {kind: 'install', args: {
                ...request, reviewKey: result.review?.key, loadAfter: approved.loadAfter,
                confirmedUnloadIds: [], confirmedUnloads: [],
            }});
            setCopied(approved.copyTarget ?? '');
            setJobId(started.id);
        });
    }
    const dialogProblem = approval && blocked(native, approval.args);
    const copy = approval?.args.ownFiles === 'copy', relink = approval?.args.ownFiles === 'relink';
    const confirmation = approval && <Dialog open compact className="model-confirm"
        title={<><Icon name="models" size={20}/>{tr('Review files')}</>} onClose={() => {
            if (!pending) setApproval(null);
        }}
        actions={<><Btn data-initial-focus disabled={!!pending} onClick={() => setApproval(null)}>{tr('Cancel')}</Btn>
            <DownloadGuard><Btn variant="primary" disabled={busy || !!dialogProblem}
                onClick={() => install(approval.args, approval)}>{tr(pending ? 'Checking…' : copy ? 'Copy files' : relink ? 'Verify and reconnect' : approval.amount ? 'Download' : 'Prepare locally')}</Btn></DownloadGuard></>}>
        <strong>{String(approval.args.custom_label || [familyFor(native, approval.args)?.title || approval.args.family, approval.args.model].join(' · '))}</strong>
        <p>{tr(copy ? 'Only the checked model files will be copied. The originals will stay where they are. Review preparation after copying.'
            : relink ? 'Reconnect only if the content matches. Keep the saved settings and all original files.'
            : 'Use files where they are')}</p>
        {approval.args.ownFiles === 'link' && <p>{tr('Verify these files once so you can reconnect them if they move.')}</p>}
        {(copy || relink || approval.amount > 0) && !!approval.names?.length && <details><summary>{tr('Files')}</summary>
            {approval.names.map(name => <p className="model-confirm-folder" key={name}>{name}</p>)}</details>}
        <p>{approval.amount ? tr('{0} left to download', [approval.amount < 0.01 ? fileSize(approval.amount * 1e9 / 1024) : gb(approval.amount, 2)]) : tr('Already on this computer')}</p>
        {!copy && !relink && engineMissing(native, approval.args.family) && <div className="import-engine-note"><Icon name="engine" size={15}/><span>{tr("Its engine will be downloaded automatically if available, or you can install it from My models before loading.")}</span></div>}
        {!relink && approval.storage.required !== undefined && <p>{tr('Storage needed')} · {gb(approval.storage.required, 2)}</p>}
        {approval.storage.folder && <p className="model-confirm-folder">{tr('Model files')} · <bdi>{approval.storage.folder}</bdi></p>}
        {!copy && !relink && <LoadAfterChoice value={approval.loadAfter} disabled={busy} onChange={loadAfter => setApproval({...approval, loadAfter})}/>}
        {approval.loadAfter && <p>{tr('If another model is running, this model will stay ready to load.')}</p>}
        {approval.revised && <p role="status">{tr('The download changed. Review it before continuing.')}</p>}
        {(dialogProblem || error) && <p role="alert">{tr(dialogProblem || error)}</p>}
    </Dialog>;
    function picker(custom: boolean, locked = false) {
        const disabled = busy || locked;
        return <>
            <p className="small muted">{tr('Use files where they are')} · {tr('Choose a folder or enter the path to one .gguf shard or .strata file.')}</p>
            <label className="input-field" onDrop={event => {
                if (!event.dataTransfer.files.length) return;
                event.preventDefault();
                if (disabled) return;
                // Browsers hide absolute paths. Never copy a large file through the webview.
                const file = event.dataTransfer.files[0] as File & {path?: string};
                if (file.path) void check(file.path);
                else setError(tr('This window cannot read the dropped path. Choose its folder or paste the full path.'));
            }}>
                <span>{tr(custom ? 'Folder with the model files, or one .strata or .gguf file' : 'Folder or file')}</span>
                <input ref={pathInput} className="st-input" value={typed} placeholder={tr(custom ? 'Full path to the folder or the file' : 'Full path')}
                    autoFocus spellCheck={false} readOnly={pending === 'submit' || locked} onChange={e => clear(e.target.value)}
                    {...ime.events} onKeyDown={event => {
                        if (ime.owns(event) || event.key !== 'Enter') return;
                        event.preventDefault();
                        if (!event.repeat && !disabled && typed.trim()) void check(typed);
                    }}/>
            </label>
            <div className="native-settings-actions">
                <Btn icon="folder" disabled={disabled} onClick={() => void check('')}>{tr('Choose folder')}</Btn>
                <Btn disabled={disabled || !typed.trim()} aria-busy={!!pending} onClick={() => void check(typed)}>
                    {tr(pending ? 'Checking…' : custom ? 'Check files' : 'Check')}
                </Btn>
            </div>
        </>;
    }
    return { checked, setChecked, pending, clear, check, submit, install, confirmation, native, job, active, error, setError,
        copied: job?.state === 'done' ? copied : '', reject, generation, busy, picker, reason: (target: Target) => blocked(native, target) };
}
