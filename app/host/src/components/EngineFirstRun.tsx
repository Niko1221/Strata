import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { useDownloadEta } from '../lib/download-eta';
import { useEngineNeeded } from '../lib/engine-setup';
import { firstRunCard, intelProcessorGraphics, memoryWords } from '../lib/first-run-card';
import { megabytes } from '../lib/format';
import { nativeState, refreshNative, type NativeJob, type NativeState } from '../lib/native';
import { requestConnection } from '../lib/connect-only';
import { go, openEngineReview, setSettingsSection } from '../lib/store';
import { openUpdateReview } from '../lib/start-update';
import { DownloadConfirmation } from './DownloadConfirmation';
import { Bar, Btn, Dialog } from './ui';

export interface FirstRunInfo {
    status: 'offer' | 'none' | 'offline' | 'error' | 'installed' | 'wrong-make' | 'unavailable';
    gpus: { name: string; vramGb: number | null }[];
    driver?: string | null;
    offer?: { version: string; bytes: number; variant: string; backend: string | null; identity?: string };
    control?: { version: string; bytes: number } | null;
    message?: string | null;
    reasons?: string[];
    details?: string;
    freeBytes?: number;
}

function gpuLine(info: FirstRunInfo) {
    const first = firstRunCard(info.gpus);
    if (!first) return '';
    return first.name + memoryWords(first.vramGb) + (info.driver ? ', ' + info.driver : '');
}

const bytes = (info: FirstRunInfo) => info.offer?.bytes ?? 0;
const completeSize = (info: FirstRunInfo) => Number.isSafeInteger(info.offer?.bytes) && info.offer!.bytes > 0;
const required = (info: FirstRunInfo) => Math.ceil(bytes(info) * 2.5);
const lowSpace = (info: FirstRunInfo) => info.freeBytes !== undefined && info.freeBytes < required(info);

/** A different engine package needs fresh consent. Control is a separate review. */
export function sameEngineOffer(previous: FirstRunInfo, current: FirstRunInfo) {
    const signature = (info: FirstRunInfo) => [
        info.offer?.version, info.offer?.variant, info.offer?.backend, info.offer?.bytes,
        info.offer?.identity, gpuLine(info),
    ];
    const next = signature(current);
    return previous.status === 'offer' && current.status === 'offer' && completeSize(current) &&
        !lowSpace(current) && signature(previous).every((part, i) => part === next[i]);
}

function explain(info: FirstRunInfo) {
    if (info.status === 'offline') return tr("Strata could not reach github.com. Check your connection and try again, or download the engine file on another PC and choose it here.");
    if (info.status === 'error') return tr("Strata couldn’t read its download list, so it can’t pick an engine yet. Press Try again, or choose another way below.");
    if (info.status === 'wrong-make') return info.message || tr("The engine installed here is for another make of graphics card.");
    if (intelProcessorGraphics(info.gpus)) return tr("This Intel graphics built into the processor isn’t supported on Windows yet. Strata’s Windows Intel engine runs on Arc Pro B70 / B65.");
    return info.message || tr("Strata can’t pick an engine for this PC from its update list.");
}

const readJob = () => api.get<{ job: NativeJob | null }>('/api/engine/job');
// The update feed can confirm a package is installed even when Control cannot use it on this GPU.
export function engineCompatibility(info: FirstRunInfo, engine: NativeState['engine']): FirstRunInfo {
    if (info.status !== 'installed' || !engine || (engine.usable && !engine.wrongMake)) return info;
    return { ...info, status: engine.wrongMake ? 'wrong-make' : 'unavailable', message: engine.notice };
}
const readOffer = async () => engineCompatibility(await api.get<FirstRunInfo>('/api/engine/first-run'), nativeState()?.engine);
const message = (e: unknown) => e instanceof Error ? e.message : String(e);

/** Shared by Chat and Models. Closing a review never starts or cancels an install. */
export function EngineFirstRun() {
    const [info, setInfo] = useState<FirstRunInfo | null>(null);
    const [job, setJob] = useState<NativeJob | null>(null);
    const [busy, setBusy] = useState(false), [problem, setProblem] = useState('');
    const [revised, setRevised] = useState(false);
    const [attempt, setAttempt] = useState(0);
    const file = useRef<HTMLInputElement>(null);
    const mounted = useRef(false), lock = useRef(false);
    const needed = useEngineNeeded();
    const running = job?.state === 'running';
    const finished = job?.state === 'done' || (!job && info?.status === 'installed');
    const failed = job?.state === 'error' || job?.state === 'cancelled';
    const offer = info?.status === 'offer' && info.offer;
    const canInstall = !!info && !!offer && completeSize(info) && !lowSpace(info);
    const close = () => openEngineReview(false);
    const retry = () => { setRevised(false); setInfo(null); setProblem(''); setJob(null); setAttempt(n => n + 1); };

    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    useEffect(() => {
        if (needed == null) return;
        let cancelled = false;
        // A sheet may be reopened while the previous install is still running.
        void readJob().then(({job}) => {
            if (cancelled) return;
            if (job?.state === 'running') setJob(job);
            else return readOffer().then(info => { if (!cancelled) setInfo(info); });
        }).catch(e => { if (!cancelled) setProblem(message(e)); });
        return () => { cancelled = true; };
    }, [attempt, needed]);
    useEffect(() => {
        if (!running || !job) return;
        let cancelled = false, timer: ReturnType<typeof setTimeout>;
        const poll = async () => {
            try {
                const { job: latest } = await readJob();
                if (cancelled) return;
                if (!latest || latest.id !== job.id) { retry(); return; }
                setJob(latest);
                setProblem('');
                if (latest.state !== 'running') return;
            } catch (e) {
                if (cancelled) return;
                setProblem(message(e));
            }
            timer = setTimeout(poll, 1200);
        };
        timer = setTimeout(poll, 700);
        return () => { cancelled = true; clearTimeout(timer); };
    }, [job?.id, running]);
    useEffect(() => { if (finished) void refreshNative(true); }, [finished]);

    async function start(picked?: File) {
        if (lock.current || running || !mounted.current || !info || (!picked && !canInstall)) return;
        lock.current = true;
        setRevised(false);
        setBusy(true);
        setProblem('');
        try {
            const { job: current } = await readJob();
            if (!mounted.current) return;
            if (current?.state === 'running') { setJob(current); return; }
            const latest = picked ? null : await readOffer();
            if (!mounted.current) return;
            if (latest && !sameEngineOffer(info, latest)) {
                setInfo(latest);
                setJob(null);
                if (latest.status === 'offer' && completeSize(latest) && !lowSpace(latest)) {
                    setRevised(true);
                    setProblem(tr('The download changed. Review it before continuing.'));
                }
                return;
            }
            const state = nativeState();
            if (state?.jobs.some(j => j.state === 'running')) {
                setProblem(tr('A model operation is in progress.'));
                return;
            }
            if (state?.instances.some(i => i.status !== 'error')) {
                setProblem(tr('Unload the running models before installing an engine.'));
                return;
            }
            if (picked) {
                const response = await fetch('/api/engine/from-file', { method: 'POST', headers: { 'x-file-name': picked.name.replace(/[^\w.-]/g, '_') }, body: picked });
                const body = await response.json();
                if (!response.ok) throw new Error(body?.error || tr('The file could not be used.'));
                setJob(body as NativeJob);
            } else {
                setJob(await api.post<NativeJob>('/api/native/operations', { kind: 'update-engine', args: { firstRun: true } }));
            }
            void refreshNative(true);
        } catch (e) {
            setProblem(message(e));
        } finally {
            lock.current = false;
            setBusy(false);
        }
    }

    const raw = Number(job?.result?.install?.download?.percent);
    const percent = Number.isFinite(raw) ? Math.min(100, Math.max(0, raw)) : null;
    const amount = info ? bytes(info) : 0;
    const eta = useDownloadEta(running && amount && percent != null ? { done_gb: amount * percent / 1e11, remaining_gb: amount * (100 - percent) / 1e11 } : undefined, job?.id);
    const details = job?.details || info?.details || (info && !intelProcessorGraphics(info.gpus) && info.reasons?.join('\n'));
    const choose = () => { close(); requestConnection(); setSettingsSection('Models'); go('settings'); };
    const installed = () => { close(); setSettingsSection('About'); go('settings'); };
    return <Dialog open compact title={tr('Review engine')} onClose={close} className="model-help engine-review"
        actions={<>
            {finished || running ? <Btn onClick={close}>{tr('Close')}</Btn> :
                <><Btn variant="ghost" onClick={close}>{tr('Cancel')}</Btn>
                    {canInstall ? <DownloadConfirmation busy={busy} revised={revised} label={tr('Download the engine')}
                        acknowledge={() => { setRevised(false); setProblem(''); }} submit={() => void start()}/> :
                        (info || problem || failed) && <Btn variant="primary" disabled={busy} onClick={retry}>{tr('Try again')}</Btn>}</>}
        </>}>
        {finished ? <p role="status">{tr('The engine is ready.')}</p> : running ? <>
            <strong role="status">{job.summary || tr('Installing the engine…')}</strong>
            {percent != null && <><Bar value={percent} label="Downloading the engine"/><p className="small muted">{Math.round(percent)}% {eta && ' · ' + eta}</p></>}
        </> : info ? <>
            <p>{offer ? tr('This engine runs local models on your computer. You can choose a model separately.') : explain(info)}</p>
            <dl className="engine-offer">
                {gpuLine(info) && <div><dt>{tr('GPU')}</dt><dd>{gpuLine(info)}</dd></div>}
                {offer && <>
                    <div><dt>{tr('Source')}</dt><dd>Strata</dd></div>
                    <div><dt>{tr('Engine')}</dt><dd>{[offer.variant || offer.backend, offer.version].filter(Boolean).join(' · ')}</dd></div>
                    <div><dt>{tr('Download')}</dt><dd>{completeSize(info) ? megabytes(amount) + ' MB' : tr('Download size unavailable')}</dd></div>
                </>}
            </dl>
            {offer && completeSize(info) && lowSpace(info) && <p className="small inline-error" role="alert">{tr("The engine needs about {0} GB of free space on this drive and only {1} GB is free. Free some space, then continue.", [Math.ceil(required(info) / 1e9), (info.freeBytes! / 1e9).toFixed(1)])}</p>}
            <input ref={file} type="file" accept=".gz,.tgz,.xz,.zip" hidden onChange={e => {
                const picked = e.target.files?.[0];
                if (picked) void start(picked);
                e.currentTarget.value = '';
            }}/>
            <div>
                {info.control && <Btn variant="ghost" icon="settings" disabled={busy} onClick={() => { close(); openUpdateReview(); }}>
                    {tr('Separate update')} · Control {info.control.version}
                </Btn>}
                <Btn variant="ghost" icon="folder" disabled={busy} onClick={() => file.current?.click()}>{tr('Choose a downloaded file…')}</Btn>
                <Btn variant="ghost" icon="link" disabled={busy} onClick={choose}>{tr('Connect an API')}</Btn>
                {!offer && <Btn variant="ghost" icon="settings" disabled={busy} onClick={installed}>{tr('Settings → About')}</Btn>}
            </div>
        </> : !problem && !failed && <p role="status">{tr(needed === null ? 'Unpacking the engine that came with the app. This takes about a minute the first time.' : 'Looking at your graphics card…')}</p>}
        {(problem || failed) && <p className="small inline-error" role="alert">{tr(problem || job?.error || job?.summary)}</p>}
        {details && !running && !finished && <details><summary>{tr('Details')}</summary><pre className="small muted">{details}</pre></details>}
    </Dialog>;
}
