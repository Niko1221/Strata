import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { downloadRequest, planStorage, planMatches, plannedGb, transferGb, type DownloadPlan, type ModelOption } from '../lib/discover-actions';
import { profileLabel } from '../lib/starter';
import { firstChatModels } from '../lib/first-chat-model';
import { postWithFolderFallback } from '../lib/folder-pick';
import { gb } from '../lib/format';
import { tr } from '../lib/i18n';
import { contextLabel, validContext } from '../lib/model-context';
import { versionSource } from '../lib/model-search';
import { nativeState, useNative } from '../lib/native';
import { getState } from '../lib/store';
import { DownloadConfirmation, LoadAfterChoice } from './DownloadConfirmation';
import { ModelLogo } from './ModelLogo';
import { SsdNote } from './ModelReason';
import { Btn, Dialog, ErrorNotice } from './ui';
import '../styles/chat-download-review.css';

const changed = 'The model changed. Review your selection and try again.';
const folderChanged = 'The download folder changed. Review it before continuing.';
const sizeChanged = 'The download size changed. Review it before continuing.';
const transfer = (n: number) => n > 0 && n < .01 ? Math.ceil(n * 1000) + ' MB' : gb(n, 2);

type Choices = { images: boolean; drafting: boolean; discover: boolean };
function currentRequest(offer: ModelOption, choices: Choices, directory?: string) {
    const native = nativeState();
    const pick = choices.discover ? null : firstChatModels(native, offer.id, offer.id);
    const version = pick ? (pick.offer ?? pick.alternative ?? pick.storage)?.version : offer.version;
    const args = native && version && (!pick || pick.alternative || pick.storage || pick.action === 'download' || pick.action === 'resume') &&
        version.id === offer.id && version.sourceFamily === offer.version.sourceFamily && version.model === offer.version.model &&
        downloadRequest(native, version);
    if (!args || !native || native.error || (!choices.discover && native.jobs.some(j => j.state === 'running')) || getState().connection !== 'live') throw new Error(tr(changed));
    return {
        args: { ...args, chatDownload: true, reviewDownload: true,
            vision: choices.images ? args.vision : 'no', ...(!choices.drafting && { drafting: 'off' }), ...(directory ? { data_dir: directory } : {}) },
        folder: directory || native.downloadDirectory || native.installed?.data_folder,
        free: directory ? null : native.downloadFreeBytes,
    };
}

async function readPlan(offer: ModelOption, choices: Choices, directory?: string) {
    const before = currentRequest(offer, choices, directory);
    const result = await api.post<DownloadPlan>('/api/native/plan', before.args);
    const after = currentRequest(offer, choices, directory);
    if (before.folder !== after.folder) throw new Error(tr(folderChanged));
    if (JSON.stringify(before.args) !== JSON.stringify(after.args)) throw new Error(tr(changed));
    const { plan, review } = result ?? {};
    if (!plan) throw new Error(tr('Download size unavailable'));
    if (!planMatches(plan, offer.version)) throw new Error(tr(changed));
    const amount = plannedGb(result, null);
    if (amount === null) throw new Error(plan.disk_short || tr('Download size unavailable'));
    const storage = planStorage(result, amount, before.folder, after.free);
    const { folder, short } = storage;
    if (!folder) throw new Error(tr('Choose a model folder.'));
    const context = validContext(plan.context) ? plan.context : before.args.context;
    const next = short > 0 ? tr('Free up {0} or choose another folder.', [transfer(Math.ceil(short * 100) / 100)]) : undefined;
    const key = JSON.stringify([before.args, before.folder, storage.key]);
    return { ...storage, plan, drafting: result.drafting, args: { ...before.args, reviewKey: review?.key, catalogId: offer.id, confirmedUnloadIds: [], confirmedUnloads: [] },
        dataFolder: plan.data_folder || review?.directory || before.folder || folder, amount, context, key, next };
}

export function DownloadReview({ offer, initialDirectory, onClose, onInstall, discover = false }: {
    offer: ModelOption;
    initialDirectory?: string;
    discover?: boolean;
    onClose: () => void;
    onInstall: (args: object, folder?: string, pickedFolder?: string) => void;
}) {
    const native = useNative();
    // Freeze the estimate the user saw. Never compare a revised folder or profile.
    const [estimate] = useState(() => native && ({
        amount: transferGb(offer.version, native),
        folder: native.downloadDirectory || native.installed?.data_folder,
        ple: downloadRequest(native, offer.version)?.ple,
    }));
    const [loadAfter, setLoadAfter] = useState(false);
    const [choices, setChoices] = useState<Choices>({ images: !!offer.version.images, drafting: true, discover });
    const [review, setReview] = useState<Awaited<ReturnType<typeof readPlan>>>();
    const [pending, setPending] = useState<'pick' | 'check' | null>('check');
    const [error, setError] = useState('');
    const [directory, setDirectory] = useState(() => initialDirectory ===
        (native?.downloadDirectory || native?.installed?.data_folder) ? undefined : initialDirectory);
    const active = useRef<AbortController | null>(null);
    const owner = useRef(getState().activeSession);
    const title = offer.version.displayName || offer.family.title || offer.id;
    function invalidate() { active.current?.abort(); active.current = null; }
    function close() { invalidate(); onClose(); }

    async function check(intent: 'pick' | 'check' | 'confirm', options = choices, nextDir?: string) {
        if (active.current) return;
        const defaultDir = native?.downloadDirectory || native?.installed?.data_folder;
        let target = nextDir !== undefined ? (nextDir === defaultDir ? undefined : nextDir) : directory;
        if (nextDir !== undefined) {
            setDirectory(target);
            setReview(undefined);
        }
        if (options !== choices) {
            setChoices(options);
            setReview(undefined);
        }
        const request = active.current = new AbortController();
        setPending(intent === 'pick' ? 'pick' : 'check');
        try {
            if (intent === 'pick') {
                // The system chooser only returns a path. No workspace access,
                // moves, or app-wide default changes are part of this review.
                const pick = await postWithFolderFallback<{ path: string }>('/api/workspaces/pick', request.signal);
                if (request.signal.aborted || 'cancelled' in pick) return;
                if (!pick.path?.trim()) throw new Error(tr('Choose a model folder.'));
                target = pick.path;
                setDirectory(target);
                setPending('check');
                setReview(undefined);
            }
            const next = await readPlan(offer, options, target);
            if (request.signal.aborted) return;
            if (!discover && (getState().activeSession !== owner.current || getState().openingChat || getState().remoteModel)) throw new Error(tr(changed));
            setReview(next);
            setError('');
            if (intent === 'confirm' && review && !next.issue) {
                if (next.folder !== review.folder) setError(tr(folderChanged));
                else if (next.amount !== review.amount || next.required !== review.required) setError(tr(sizeChanged));
                else if (next.key !== review.key) setError(tr('The download changed. Review it before continuing.'));
                else onInstall({ ...next.args, loadAfter, ...(next.amount ? { estimatedBytes: Math.round(next.amount * 1e9) } : {}) }, next.dataFolder, target);
            }
        } catch (e) {
            if (!request.signal.aborted) {
                setReview(undefined);
                setError(e instanceof Error ? e.message : String(e));
            }
        } finally {
            if (active.current === request) {
                active.current = null;
                setPending(null);
            }
        }
    }

    useEffect(() => { void check('check'); return invalidate; }, []);
    const folder = review?.folder || directory || native?.downloadDirectory || native?.installed?.data_folder;
    const compare = estimate?.amount && review && estimate.folder === review.dataFolder &&
        estimate.ple === review.args.ple && gb(estimate.amount, 1) !== gb(review.amount, 1);
    const approved = !!review && !review.issue;
    const revised = approved && !!error;
    const notice = error || (review?.issue && tr(review.issue));
    const label = profileLabel(offer.version, review?.args.ple, false);
    return <Dialog open compact className="welcome-review" title={tr('Review download')} onClose={close}
        actions={<>
            <Btn variant="ghost" onClick={close}>{tr('Cancel')}</Btn>
            <DownloadConfirmation busy={!!pending} revised={revised} acknowledge={() => setError('')}
                submit={() => void check(approved ? 'confirm' : 'check')}
                label={!approved ? tr('Retry') : review.amount ? tr('Download {0}', [transfer(review.amount)]) : tr('Prepare')}/>
        </>}>
        <div className="chat-download-model">
            <ModelLogo title={title} family={offer.family.family} size={38}/>
            <div><strong dir="auto">{title}</strong>
                <small><bdi>{label || offer.version.model}</bdi>{review && <> · {tr('{0} context', [contextLabel(review.context)])}</>}</small>
            </div>
        </div>
        <dl className="chat-download-facts">
            <div><dt>{tr('Build')}</dt><dd dir="auto">{versionSource(offer.version)}</dd></div>
            {review && <>
                {compare && estimate?.amount ? <div><dt>{tr('Earlier estimate')}</dt><dd>{gb(estimate.amount, 1)}</dd></div> : null}
                <div><dt>{tr(compare ? 'To download' : 'Download size')}</dt><dd>{review.amount ? transfer(review.amount) : tr('Already on this computer')}</dd></div>
                {(review.required !== undefined || review.amount > 0) && <div>
                    <dt>{tr('Storage needed')}</dt>
                    <dd>{review.required !== undefined ? transfer(review.required) : tr('At least {0}', [transfer(review.amount)])}</dd>
                </div>}
            </>}
        </dl>
        <div className="chat-download-folder">
            <div><small>{tr('Download to')}</small><strong dir="auto">{folder || tr('Choose a model folder.')}</strong>
                {review?.free !== undefined && <small>{tr('{0} free', [gb(review.free)])}</small>}
                {approved && review.required !== undefined && review.free !== undefined && review.required > 0 &&
                    <small>{tr('At least {0} free after setup', [gb(Math.floor((review.free - review.required) * 10) / 10)])}</small>}
            </div>
            <Btn size="sm" disabled={!!pending} onClick={() => void check('pick')}>{tr('Change folder')}</Btn>
            {(native?.knownFolders?.length ?? 0) > 1 && <div className="chat-download-folder__presets" role="group" aria-label={tr('Known folders')}>
                {(native?.knownFolders ?? []).map(entry => {
                    const selected = (directory ?? (native?.downloadDirectory || native?.installed?.data_folder)) === entry.path;
                    return <button key={entry.path} type="button" className="chat-download-folder__chip" aria-pressed={selected}
                        disabled={!!pending} onClick={() => void check('check', choices, entry.path)}>
                        <span title={entry.path}>{entry.path}</span>
                        {entry.freeBytes !== null && <small>{tr('{0} free', [gb(entry.freeBytes / 1e9)])}</small>}
                    </button>;
                })}
            </div>}
        </div>
        <div className="download-options">
            {offer.version.images && <label className="check-row">
                <input type="checkbox" checked={choices.images} disabled={!!pending}
                    onChange={event => void check('check', {...choices, images: event.target.checked})}/>
                <span>{tr('Read pictures')}</span>
            </label>}
            {(!choices.drafting || review?.drafting?.needed) && <label className="check-row">
                <input type="checkbox" checked={choices.drafting} disabled={!!pending}
                    onChange={event => void check('check', {...choices, drafting: event.target.checked})}/>
                <span>{tr('Faster replies')}{review?.drafting?.gb ? ' · ' + transfer(review.drafting.gb) : ''}</span>
            </label>}
            {(review?.plan.install_names?.length || review?.drafting?.drafter) ? <details>
                <summary>{tr('File details')}</summary>
                {review.plan.install_names?.map(name => <small key={name}><bdi>{name}</bdi></small>)}
                {review.drafting?.drafter && <small>{tr('Drafting')} · {review.drafting.drafter === 'dflash2' ? 'DFlash2' : 'MTP'}</small>}
            </details> : null}
            <LoadAfterChoice value={loadAfter} onChange={setLoadAfter} disabled={!!pending}/>
        </div>
        {native && review && <SsdNote version={offer.version} native={native} ple={review.args.ple}/>}
        {pending ? <p role="status">{tr(pending === 'pick' ? 'Waiting for the folder…' : 'Checking the download…')}</p> :
            notice ? <ErrorNotice message={notice} next={review?.next}/> :
            <p>{tr(loadAfter ? 'If another model is running, this model will stay ready to load.' : (native?.instances.some(i => i.status === 'ready') ? 'Downloads in the background while your current model keeps running.' : review?.amount ? 'After the download, choose Load to start chatting.' : 'Strata checks the files first.'))}</p>}
    </Dialog>;
}
