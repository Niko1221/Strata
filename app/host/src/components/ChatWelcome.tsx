import { profileLabel, profileStreams, starterPle, starterStorageGb } from '../lib/starter';
import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { downloadRequest, transferGb } from '../lib/discover-actions';
import { installStatusText, installProgress } from '../lib/download-eta';
import { useEngineNeeded } from '../lib/engine-setup';
import { bytesLabel, downloadAction, downloadProgress, useDownloads, type DownloadItem, type DownloadSnapshot } from '../lib/files';
import { captureChatOwner, chatModelWork, firstChatModels, rememberChatJob, type FirstChatModels } from '../lib/first-chat-model';
import { chatSelection, chatTable, selectChatBuild } from '../lib/chat-model-work';
import { chatLocalModelDisplay, type LocalModelLike } from '../lib/chat-model-display';
import { requestConnection } from '../lib/connect-only';
import { gb } from '../lib/format';
import { tr } from '../lib/i18n';
import { modelActionText, savedLoad, type LibraryEntry } from '../lib/model-library';
import { onboardingError } from '../lib/onboarding-download';
import { gpuUnavailable } from '../lib/model-pick';
import { installedListPending, nativeAction, nativeState, refreshNative, useNative, type NativeJob } from '../lib/native';
import { navigate } from '../lib/router';
import { getState, go, lifecycleStatus, openEngineReview, selectRemoteModel, setSettingsSection, useLifecycle, useStore } from '../lib/store';
import { ModelReason, SsdNote, placementLabel } from './ModelReason';
import { ModelLogo } from './ModelLogo';
import { FloatingMenu } from './FloatingMenu';
import { Btn, ErrorNotice, Icon, IconBtn, Select } from './ui';
import { ViewDownloadsButton } from './ViewDownloadsButton';
import { DownloadReview } from './ChatDownloadReview';

const changed = 'The model changed. Review your selection and try again.';
const title = (e: LibraryEntry) => e.version?.displayName || e.saved?.display_name || e.saved?.model_name || e.family?.title || e.id;
type Offer = NonNullable<FirstChatModels['offer']>;

function storage() {
    setSettingsSection('Storage');
    go('settings');
}

function connectApi() {
    requestConnection();
    setSettingsSection('Models');
    go('settings');
}

function toLocalLike(e: LibraryEntry): LocalModelLike {
    return {
        model: e.id,
        label: e.family?.title,
        model_name: e.saved?.model_name,
        custom: e.saved?.custom,
        display_name: e.saved?.display_name,
        base_family: e.family?.family ?? e.version?.sourceFamily,
    };
}

function Progress({ percent, remaining }: { percent?: number | null; remaining?: string }) {
    const value = typeof percent === 'number' && Number.isFinite(percent) ? Math.min(100, Math.max(0, Math.floor(percent))) : null;
    return <>
        {value !== null && <span className="welcome-percent"> · {value}%</span>}
        {remaining && <> · {tr('{0} left to download', [remaining])}</>}
        <progress value={value ?? undefined} max={100} aria-label={tr('Download progress')}/>
    </>;
}

function QueueStatus({ downloads, item }: { downloads: DownloadSnapshot; item: DownloadItem }) {
    const { percent, phase } = downloadProgress(item);
    const command = downloads.commands.get(item.id);
    const resume = phase === 'paused' || phase === 'failed';
    const word = phase === 'verifying' ? 'Checking files' : phase === 'queued' ? 'Queued' : phase === 'failed' ? 'Download failed' :
        phase === 'paused' ? 'Download paused' : 'Downloading';
    const stale = downloads.status !== 'ready';
    const error = command?.error || (phase === 'failed' && item.error);
    return <>
        <div className="welcome-model">
            <ModelLogo title={item.title}/>
            <div className="welcome-model__name"><strong dir="auto">{item.title}</strong>
                <small><span role="status">{tr(stale ? 'Couldn’t load downloads.' : word)}</span>
                    {!stale && <Progress percent={percent} remaining={item.total_bytes > item.done_bytes ? bytesLabel(item.total_bytes - item.done_bytes) : undefined}/>}</small>
            </div>
            <div className="welcome-actions">
                <ViewDownloadsButton transferId={item.id}/>
                {!stale && (resume || phase === 'running') &&
                    <Btn variant={resume ? 'primary' : 'secondary'} disabled={!!command && !command.error}
                        onClick={() => void downloadAction(resume ? 'resume' : 'pause', item.id)}>
                        {tr(command && !command.error ? 'Working…' : !resume ? 'Pause' : phase === 'failed' ? 'Retry' : 'Resume')}
                    </Btn>}
            </div>
        </div>
        {error && <ErrorNotice message={error} action={tr('Storage settings')} onRetry={onboardingError(error).storage ? storage : undefined}/>}
    </>;
}

/** Mount only when this conversation needs local model help. Keyboard input and
 * the editor stay mounted while inventory, plans and individual jobs change. */
export const ChatWelcome = memo(function ChatWelcome({ owner, compact }: { owner: string; compact: boolean }) {
    useStore(s => s.language);
    const native = useNative();
    const providers = useStore(s => s.providers);
    const connected = useStore(s => s.connection === 'live');
    const engineReview = useStore(s => s.engineReviewOpen);
    const installingEngine = native?.jobs.some(j => j.state === 'running' && (j.kind === 'update-engine' || j.kind === 'install-engine-file'));
    // Re-read host status after either an explicit review or a background engine install.
    const needsEngine = useEngineNeeded(connected && !engineReview && !installingEngine);
    const downloads = useDownloads();
    const lifecycle = useLifecycle();
    const [selected, select] = useState(() => chatSelection(owner));
    const [pickerOpen, setPickerOpen] = useState(false);
    const [review, setReview] = useState<Offer | null>(null);
    const [pending, setPending] = useState('');
    const [error, setError] = useState('');
    const [dismissed, dismiss] = useState('');
    const pickerRef = useRef<HTMLButtonElement>(null);
    const work = useMemo(() => chatModelWork(owner, native, downloads.items), [owner, native, downloads.items, pending]);
    const preferred = selected || work.modelId;
    const { local, action, offer, reason, alternative, storage: short, choices, recommendedId } =
        useMemo(() => firstChatModels(native, preferred, preferred), [native, preferred]);
    const entry = local.find(e => e.id === preferred) ?? local[0] ?? offer ?? alternative ?? short;
    const allLocalLike = useMemo(() => local.map(toLocalLike), [local]);
    const cloudModels = useMemo(
        () => (providers?.connections ?? []).flatMap(c => c.models.map(m => ({ c, m }))),
        [providers],
    );
    const { job, queued } = work;
    const active = job?.state === 'running' ? job : undefined;
    const jobError = job && job.id !== dismissed && !pending && (!selected || selected === work.modelId) && (job.state === 'error' || job.state === 'cancelled')
        ? job.error || job.summary || tr('Download stopped') : '';
    const checking = !native || native.checking || (native.packaged && !native.hardware?.gpus && !native.error && native.engine?.usable !== false) || installedListPending(native) || needsEngine === undefined;
    const [slow, setSlow] = useState(false);
    const [attempt, retried] = useState(0);
    const waiting = checking || (!entry && native?.available && !native.catalog && !native.error);
    useEffect(() => {
        if (!waiting) { setSlow(false); return; }
        const timer = setTimeout(() => setSlow(true), 12000);
        return () => clearTimeout(timer);
    }, [waiting, attempt]);
    const missing = (needsEngine || native?.engine?.usable === false) && native?.engine?.usable !== true && !native?.engine?.shapes?.some(s => s.usable);
    const unsupported = native?.hardware?.gpus && gpuUnavailable(native);
    const localReady = local.length > 0;
    const expired = selected && entry && (entry.id !== selected ||
        (!localReady && choices && entry.version && chatTable(owner) !== (starterPle(entry.version, native) ?? '')));
    const retryDownload = !!jobError && job?.kind === 'install' && entry?.id === work.modelId;
    const issue = error || jobError;
    const lock = useRef(false);
    const hasLoadedLocal = !!native?.instances.some(i => i.status !== 'error');
    const modelWork = native?.jobs.some(j => j.state === 'running') || hasLoadedLocal;
    const retry = () => { retried(n => n + 1); setSlow(false); void refreshNative(true); };
    const owningChat = () => {
        const s = getState();
        return !s.openingChat && !s.remoteModel && owner === 'strata.chat-draft.' + (s.activeSession ?? (s.activeWorkspace ? 'new.' + s.activeWorkspace : 'new'));
    };

    const localDisplay = (item: LibraryEntry) => chatLocalModelDisplay(toLocalLike(item), native?.catalog?.families, allLocalLike);

    async function start(kind: 'load' | 'install', args?: object, folder?: string, pickedFolder?: string) {
        const target = kind === 'install' ? review : entry;
        if (lock.current || !target || !owningChat()) return;
        lock.current = true;
        setReview(null);
        setPickerOpen(false);
        setError('');
        dismiss(job?.id ?? '');
        setPending(kind);
        try {
            const current = nativeState();
            const match = firstChatModels(current, target.id).local.find(e => e.id === target.id);
            const load = current && match && savedLoad(match, current, false);
            const request = kind === 'install' ? { kind, args } : load && {
                ...load, args: { ...load.args, localOnly: true, confirmedUnloadIds: [], confirmedUnloads: [] }
            };
            const hasLoadedNow = !!current?.instances?.some(i => i.status !== 'error');
            const gate = lifecycleStatus();
            if (!gate.allowed && (hasLoadedNow || !current || current.jobs.some(j => j.state === 'running') || /operation is in progress|Reconnect/i.test(gate.reason))) {
                throw new Error(tr(gate.reason));
            }
            if (!request || (kind === 'load' && (match?.saved?.config !== target.saved?.config || match?.saved?.readiness?.revision !== target.saved?.readiness?.revision))) throw new Error(tr(changed));
            const getOwner = captureChatOwner(owner);
            const result = await nativeAction<NativeJob>('operations', request, accepted => rememberChatJob(getOwner(), accepted, target, folder, pickedFolder));
            selectChatBuild(owner, '');
            select('');
            if (result.state === 'error') setError(result.error || result.summary);
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            lock.current = false;
            setPending('');
        }
    }

    let message = '', content;
    const status = (name: string, detail: string, control?: React.ReactNode, icon: 'engine' | 'gpu' | 'models' | 'activity' | 'computer' = 'models') => (
        <div className="welcome-model" data-browse={name === 'Find a model' || undefined}>
            <Icon name={icon} size={22}/>
            <div className="welcome-model__name"><strong>{tr(name)}</strong>{detail && <small>{tr(detail)}</small>}</div>
            {control && <div className="welcome-actions">{control}</div>}
        </div>
    );
    if (!connected) {
        message = 'Connecting to the local engine…';
    } else if (active || pending) {
        const progress = installProgress(active?.result?.install);
        const left = progress?.remaining_gb;
        const loading = active?.kind === 'load' || pending === 'load';
        const verifying = progress?.file === 'checking files';
        const activeId = active?.model || work.modelId || entry?.id || '';
        const cleanActive = entry ? localDisplay(entry) : activeId ? chatLocalModelDisplay({ model: activeId }, native?.catalog?.families, allLocalLike) : null;
        const family = active && work.modelId ? native?.catalog?.families.find(f => f.sizes.some(v => v.id === work.modelId)) : undefined;
        const name = cleanActive?.title || family?.title || activeId || tr('Local model');
        message = loading ? 'Your model is loading…' : verifying ? 'Checking files' : 'You can write while the model downloads.';
        content = <div className="welcome-model">
            <ModelLogo title={cleanActive?.logoTitle || name} family={family?.family ?? entry?.family?.family} size={40}/>
            <div className="welcome-model__name">
                <strong dir="auto">{name}</strong>
                <small>{loading ? tr('Loading…') : verifying ? tr('Checking files') : installStatusText(active?.result?.install, progress)}
                    {!loading && <Progress percent={progress?.percent ?? active?.result?.install?.download?.percent}
                        remaining={!verifying && left && left > 0 ? gb(left, 1) : undefined}/>}</small>
            </div>
            {active?.kind === 'install' && <div className="welcome-actions"><ViewDownloadsButton transferId={`install:${active.id}`}/></div>}
        </div>;
    } else if (queued && !localReady && !['done', 'cancelled'].includes(queued.state)) {
        content = <QueueStatus item={queued} downloads={downloads}/>;
    } else if (installingEngine) {
        content = status('Installing the engine…', '', <Btn onClick={() => openEngineReview(true)}>{tr('Review engine')}</Btn>, 'engine');
    } else if (needsEngine === null) {
        message = 'Unpacking the engine that came with the app. This takes about a minute the first time.';
    } else if (native?.error && !native.checking || waiting && slow) {
        content = <ErrorNotice message={tr('Unable to check this computer.')} detail={native?.error || undefined} action={tr('Retry')} onRetry={retry}/>;
    } else if (checking) {
        message = 'Checking your computer…';
    } else if (unsupported) {
        content = status('Check graphics', unsupported, <Btn onClick={retry}>{tr('Check again')}</Btn>, 'gpu');
    } else if (modelWork) {
        const transfer = native?.jobs.find(j => j.state === 'running' && j.kind === 'install');
        content = status('A model operation is in progress.', 'You can keep writing here.', transfer ? <ViewDownloadsButton transferId={`install:${transfer.id}`}/> :
            <Btn onClick={() => go('models')}>{tr('View models')}</Btn>, 'activity');
    } else if (missing) {
        message = 'To run a model here, install a compatible engine.';
        content = status('Local engine', '', <Btn variant="primary" onClick={() => openEngineReview(true)}>{tr('Review engine')}</Btn>, 'engine');
    } else if (!native?.available || !entry && native.catalog?.error) {
        content = <ErrorNotice message={tr(native?.available ? 'Couldn’t load the model catalog.' : 'Unable to check this computer.')}
            detail={native?.catalog?.error || undefined} action={tr('Retry')} onRetry={retry}/>;
    } else if (!lifecycle.allowed && (hasLoadedLocal || !entry)) {
        content = status('Model change unavailable', lifecycle.reason, <Btn onClick={() => go('monitor')}>{tr('View activity')}</Btn>, 'activity');
    } else if (expired) {
        content = status('Your model selection changed', 'Review the available models before continuing.',
            <Btn onClick={() => { selectChatBuild(owner, ''); select(''); }}>{tr('Compare downloads')}</Btn>);
    } else if (entry) {
        const download = localReady ? null : short ?? alternative ?? (offer && (action === 'download' ||
            action === 'resume' && !!downloadRequest(native, offer.version)) ? offer : null);
        const size = download && transferGb(download.version, native);
        const unknownSpace = !!choices && native.downloadFreeBytes == null;
        const shortOnSpace = short || (choices && size && download && native.downloadFreeBytes != null &&
            native.downloadFreeBytes < starterStorageGb(download.version, size) * 1e9);
        const recommended = choices?.find(o => o.id === recommendedId);
        const recommendedSize = recommended && transferGb(recommended.version, native);
        const versions = choices?.map(o => {
            const table = starterPle(o.version, native);
            const amount = transferGb(o.version, native);
            const labelText = profileLabel(o.version, table, false) ?? o.version.model;
            const space = amount && starterStorageGb(o.version, amount);
            const detail = space && native.downloadFreeBytes != null && native.downloadFreeBytes < space * 1e9 ? tr('Not enough storage') :
                o.id === recommendedId ? tr('Recommended for this computer') :
                profileStreams(o.version, table) ? tr('May read from SSD') :
                unknownSpace ? tr('Check storage') :
                amount && recommendedSize && amount < recommendedSize ? tr('Smaller download') :
                placementLabel(o.version);
            return { value:o.id, label:[title(o), labelText].join(' · '),
                detail:[detail, amount ? gb(amount, 1) : null].filter(Boolean).join(' · ') };
        });
        const currentDisplay = localReady ? localDisplay(entry) : null;
        const localSubtitle = currentDisplay?.quantLabel
            ? `${currentDisplay.quantLabel} · ${tr('On this computer')}`
            : `${tr('Downloaded')} · ${tr('On this computer')}`;
        message = localReady ? 'Load your model to start chatting.' : shortOnSpace ? 'Choose a folder with enough space for this model.' :
            download ? action === 'resume' ? 'Finish downloading your model.' : 'Download a model, then choose Load to start chatting.' : 'Review model files';
        const configure = () => navigate('models', entry.id, { from:'chat' });
        content = <div className="welcome-model">
            <ModelLogo family={entry.family?.family} title={currentDisplay?.logoTitle ?? title(entry)} size={40}/>
            <div className="welcome-model__name">
                {localReady && currentDisplay ? <>
                    <button
                        ref={pickerRef}
                        type="button"
                        className="welcome-model__picker"
                        aria-haspopup="menu"
                        aria-expanded={pickerOpen}
                        aria-label={tr('Choose model: {0}', [currentDisplay.title])}
                        title={tr('Choose a local or cloud model')}
                        onClick={() => setPickerOpen(v => !v)}
                    >
                        <strong dir="auto">{currentDisplay.title}</strong>
                        <Icon name="chevron" size={14} className="welcome-model__chev"/>
                    </button>
                    <small>{localSubtitle}</small>
                </> : versions && versions.length > 1 ? <>
                    <Select ariaLabel={tr('Compare downloads')} value={entry.id} translateLabels={false} menuClassName="starter-options"
                        options={versions} menuMinWidth={370} onChange={id => {
                            const option = choices?.find(o => o.id === id);
                            if (!option) return;
                            selectChatBuild(owner, id, starterPle(option.version, native) ?? '');
                            select(id); setError(''); dismiss(job?.id ?? '');
                        }}/>
                </> : <strong dir="auto">{versions?.[0]?.label ?? title(entry)}</strong>}
                {!localReady && <div className="welcome-meta" aria-live="polite">
                    {download && !shortOnSpace && action !== 'resume' && <ModelReason compact firstChat native={native} version={download.version}
                        context={downloadRequest(native, download.version)?.context} alternative={!!alternative && !choices} manual={!!choices && entry.id !== recommendedId}/>}
                    {unknownSpace && <span>{tr('Check storage')}</span>}
                    {shortOnSpace && <span>{tr('Not enough storage')}</span>}
                    <span>{retryDownload ? tr('Check remaining size in review') : size ? tr(action === 'resume' ? '{0} left to download' : 'Estimated download · {0}', [gb(size, action === 'resume' || !Number.isInteger(size) ? 1 : 0)]) : tr('Model files found')}</span>
                </div>}
                {entry.version && <SsdNote native={native} version={entry.version}/>}
            </div>
            <div className="welcome-actions">
                {!localReady && cloudModels.length > 0 && <button
                    ref={pickerRef}
                    type="button"
                    className="st-btn st-btn--secondary welcome-cloud-switch"
                    aria-haspopup="menu"
                    aria-expanded={pickerOpen}
                    onClick={() => setPickerOpen(v => !v)}
                >{tr('Cloud models')}<Icon name="chevron" size={12} className="welcome-model__chev"/></button>}
                {retryDownload && job && !localReady && <ViewDownloadsButton transferId={`install:${job.id}`}/>}
                {(localReady || download) && <IconBtn name="sliders" title={tr('Run settings')} onClick={configure}/>}
                <Btn variant="primary" onClick={() => {
                    if (localReady) void start('load');
                    else if (download) { setError(''); setReview(download); }
                    else if (action === 'locate') navigate('models', 'local-import', {from:'chat',
                        ...(native?.installed?.models.some(model => model.model === entry.id && model.canRelink) ? {relink:entry.id} : {})});
                    else if (action === 'engine') navigate('models', undefined, {view:'engines'});
                    else configure();
                }}>{tr(localReady ? 'Load' : shortOnSpace ? 'Change folder' : download ? retryDownload ? 'Review and retry' : 'Review download' : action && action !== 'download' ? modelActionText(action) : 'Review files')}</Btn>
            </div>
            {pickerOpen && <FloatingMenu anchor={pickerRef.current} title={tr('Choose model')} width={320} onClose={() => setPickerOpen(false)}>
                {localReady && <div className="model-picker-section">
                    <p className="model-picker-heading">{tr('Local models')}</p>
                    {local.map(item => {
                        const d = localDisplay(item);
                        const activeItem = item.id === entry.id;
                        const detail = d.quantLabel || (item.saved?.custom ? tr('Custom') : tr('Downloaded'));
                        return <button
                            key={item.id}
                            type="button"
                            role="menuitemradio"
                            aria-checked={activeItem}
                            className="menu__item chat-model-option"
                            title={d.quantLabel ? `${d.title} · ${d.quantLabel}` : d.title}
                            onClick={() => {
                                selectChatBuild(owner, item.id);
                                select(item.id);
                                setError('');
                                dismiss(job?.id ?? '');
                                setPickerOpen(false);
                            }}
                        >
                            <ModelLogo family={item.family?.family} title={d.logoTitle} size={24}/>
                            <span className="model-picker-simple">
                                <strong>{d.title}</strong>
                                {detail && <small>{detail}</small>}
                            </span>
                            {activeItem ? <Icon name="check" size={15} className="menu__check"/> : <span className="model-picker-state">{tr('Downloaded')}</span>}
                        </button>;
                    })}
                </div>}
                {cloudModels.length > 0 && <div className="model-picker-section">
                    <p className="model-picker-heading">{tr('Cloud models')}</p>
                    {cloudModels.map(({ c, m }) => <button
                        key={`${c.id}-${m.id}`}
                        type="button"
                        role="menuitem"
                        className="menu__item chat-model-option"
                        onClick={() => {
                            selectRemoteModel({ connectionId: c.id, modelId: m.id });
                            setPickerOpen(false);
                        }}
                    >
                        <ModelLogo family={c.name} title={m.name} size={24}/>
                        <span className="model-picker-simple">
                            <strong>{m.name}</strong>
                            <small>{c.name}</small>
                        </span>
                    </button>)}
                </div>}
                <div className="model-picker-footer">
                    <button type="button" role="menuitem" className="menu__item" onClick={() => { setPickerOpen(false); navigate('models', undefined, { view: 'discover' }); }}>
                        <Icon name="models" size={15}/>{tr('Browse models')}
                    </button>
                    <button type="button" role="menuitem" className="menu__item" onClick={() => { setPickerOpen(false); connectApi(); }}>
                        <Icon name="link" size={15}/>{tr('Connect an API')}
                    </button>
                </div>
            </FloatingMenu>}
        </div>;
    } else if (waiting) {
        message = 'Checking your models…';
    } else {
        message = reason || 'Choose a model to start chatting.';
        content = status('Find a model', 'Compare versions and check what fits.', <Btn variant="primary" onClick={() => navigate('models', undefined, {view:'discover'})}>{tr('Browse models')}</Btn>);
    }
    return <section className="chat-welcome" aria-label={tr('Local models')} data-compact={compact || undefined}>
        <p id="welcome-status" role="status" className={compact && content ? 'sr-only' : undefined}>{tr(message)}</p>
        {content ?? (!compact && <div aria-hidden="true" className="welcome-model welcome-model--checking"/>)}
        {issue && <ErrorNotice message={issue} action={tr('Storage settings')} onRetry={onboardingError(issue).storage ? storage : undefined}
            onDismiss={() => {setError(''); dismiss(job?.id ?? '');}}/>}
        {review && <DownloadReview offer={review} initialDirectory={work.modelId === review.id ? work.folder : undefined} onClose={() => setReview(null)} onInstall={(args, folder, pickedFolder) => void start('install', args, folder, pickedFolder)}/>}
    </section>;
});
