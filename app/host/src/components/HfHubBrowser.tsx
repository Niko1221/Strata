import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { bytesLabel, refreshDownloads, useDownloads, type DownloadItem } from '../lib/files';
import { navigate } from '../lib/router';

/** The Host's saved Hub answer (server/hf-discovery.mjs, GET /api/hf-discovery). */
interface HfQuant { quant: string; bytes: number; sized?: boolean; files: string[] }
interface HfModel {
    id: string;
    family: string;
    architecture?: string;
    name: string;
    repo: string;
    revision?: string;
    choices?: { quant: string; name: string; bytes: number; count: number }[];
    quants: HfQuant[];
    bytes: number;
    downloads?: number;
    likes?: number;
    gated?: boolean;
    updatedAt?: string | null;
}
interface HfDiscovery {
    schema: number;
    fetchedAt: string;
    query: { search: string; limit: number };
    models: HfModel[];
    nextCursor?: string;
    unreadable?: number;
}

const topics = ['GLM-5.4', 'Qwen4', 'Muse-Glimmer', 'Inkling-2', 'DeepSeek-V4.1'];

/** Verified files still go through the local scan before any model can load. */
export const HUB_SEARCH_TERMS = ['GLM-5.4', 'Uncensored', ''] as const;

export function HubDownloads({ closePicker, showEmpty }: { closePicker?: () => void; showEmpty?: boolean }) {
    const { hubModels } = useDownloads();
    if (!hubModels?.length) return showEmpty ? <p className="model-picker-empty">{tr('No local models downloaded yet.')}</p> : null;
    return <div className="stack stack--sm" role="group" aria-label={tr('Downloaded models') + ' · HF Hub'}>
        {hubModels.map(model => <button key={model.path} type="button" title={model.path}
            className={closePicker ? 'menu__item model-picker-option' : 'st-btn'}
            role={closePicker ? 'menuitem' : undefined}
            style={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}
            onClick={() => {
                closePicker?.();
                navigate('models', 'local-import', { path: model.path });
            }}>
            <Icon name="folder" size={16}/>
            <span>{model.title} · {tr('Downloaded')}</span>
        </button>)}
    </div>;
}

function HubModel({ model }: { model: HfModel }) {
    const [selection, setSelection] = useState('');
    const [pending, setPending] = useState(false);
    const [error, setError] = useState('');
    const [queued, setQueued] = useState<DownloadItem | null>(null);
    const choices = model.choices ?? [];
    const chosen = choices.find(row => row.name === selection) ?? choices[0];

    async function download() {
        if (!chosen || pending) return;
        setPending(true);
        setError('');
        try {
            const result = await api.post<{ item: DownloadItem }>('/api/hf-discovery/download', {
                repo: model.repo, revision: model.revision, file: chosen.name,
            });
            setQueued(result.item);
            await refreshDownloads();
        } catch (reason) {
            setError(reason instanceof Error ? reason.message : String(reason));
        } finally {
            setPending(false);
        }
    }

    return <div className="st-card stack stack--sm" role="listitem">
        <div className="row">
            <Icon name="models" size={18}/>
            <strong>{model.name}</strong>
            <small className="muted">{model.family} · {tr('{0} downloads', [(model.downloads ?? 0).toLocaleString()])}</small>
        </div>
        <a className="small" href={`https://huggingface.co/${model.repo}`} target="_blank" rel="noreferrer">{model.repo}</a>
        {model.gated || !model.revision || !chosen ? <p className="small muted">
            {model.gated ? tr('needs a Hugging Face sign-in') : tr('No verified download available')}
            {' · '}{model.quants.map(row => row.quant).join(', ')}
        </p> : <div className="row">
            <select className="st-select" style={{ minWidth: 0, flex: 1 }} aria-label={model.repo} disabled={pending}
                value={chosen.name} onChange={event => { setSelection(event.target.value); setQueued(null); setError(''); }}>
                {choices.map(row => <option key={row.name} value={row.name}>
                    {choices.some(other => other !== row && other.quant === row.quant) ? row.name : row.quant}
                    {' · '}{bytesLabel(row.bytes)}{row.count > 1 ? ' · ' + tr('{0} files', [row.count]) : ''}
                </option>)}
            </select>
            <Btn icon="download" disabled={pending || !!queued} onClick={() => void download()}>
                {pending ? tr('Working…') : queued ? tr('Queued') : tr('Download')}
            </Btn>
        </div>}
        {error && <ErrorNotice message={error}/>}
        {queued && <p role="status" className="small" style={{ overflowWrap: 'anywhere' }}>{tr('Downloads')} · {queued.files[0]?.to}</p>}
    </div>;
}

export function HfHubBrowser({ open, onClose, initialSearch }: { open: boolean; onClose: () => void; initialSearch?: string }) {
    const [saved, setSaved] = useState<HfDiscovery | null>(null);
    const [search, setSearch] = useState('');
    const ime = useImeKeys();
    const [busy, setBusy] = useState(false), [error, setError] = useState('');
    const request = useRef<AbortController | null>(null);

    async function refresh(term: string, cursor?: string) {
        request.current?.abort();
        const controller = new AbortController();
        request.current = controller;
        setBusy(true);
        setSearch(term);
        setError('');
        try {
            const value = await api.post<HfDiscovery>('/api/hf-discovery/refresh',
                { search: term, limit: 50, cursor }, controller.signal);
            if (!controller.signal.aborted) setSaved(value);
        } catch (reason) {
            if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : String(reason));
        } finally {
            if (!controller.signal.aborted) setBusy(false);
        }
    }

    useEffect(() => {
        if (!open) return;
        setError('');
        setBusy(false);
        if (initialSearch !== undefined) {
            void refresh(initialSearch);
        } else {
            const controller = new AbortController();
            request.current = controller;
            api.get<{ cached: HfDiscovery | null }>('/api/hf-discovery', controller.signal)
                .then(({ cached }) => {
                    if (controller.signal.aborted) return;
                    setSaved(cached);
                    setSearch(cached?.query.search ?? '');
                })
                .catch(() => { /* Offline users can retry with Refresh. */ });
        }
        return () => request.current?.abort();
    }, [open, initialSearch]);

    return <Dialog open={open} wide title={tr('Browse Hugging Face Hub')} onClose={onClose} actions={<>
        <Btn onClick={onClose}>{tr('Close')}</Btn>
        <Btn variant="primary" icon="refresh" disabled={busy} onClick={() => void refresh(search)}>
            {busy ? tr('Asking the Hub…') : tr('Refresh list')}
        </Btn>
    </>}>
        <div className="row" style={{ flexWrap: 'wrap' }}>
            <Btn size="sm" active={search === ''} disabled={busy} onClick={() => void refresh('')}>{tr('Most downloaded')}</Btn>
            {['Uncensored', ...topics].map(term => <Btn key={term} size="sm" active={term === search}
                disabled={busy} onClick={() => void refresh(term)}>{term}</Btn>)}
        </div>
        <input {...ime.events} className="st-input" type="search" aria-label={tr('Search the Hugging Face Hub')}
            placeholder={tr('Search the Hub (for example Qwen3.8)')} value={search} disabled={busy}
            onChange={event => setSearch(event.target.value)} onKeyDown={event => {
                if (!ime.owns(event) && event.key === 'Enter' && !busy) void refresh(search);
            }}/>
        {error && <ErrorNotice message={error}/>}
        {!saved ? <p className="small muted" role="status">{busy ? tr('Asking the Hub…') : tr('No list yet. Refresh to ask the Hub.')}</p> : <>
            <p className="small muted" role="status">{saved.query.search || tr('Most downloaded')} · {tr('Last checked {0} · {1} models',
                [new Date(saved.fetchedAt).toLocaleString(), String(saved.models.length)])}</p>
            {!!saved.unreadable && <p className="small muted">{tr('{0} repositories could not be read', [saved.unreadable])}</p>}
            {saved.models.length ? <div className="stack" role="list">
                {saved.models.map(model => <HubModel key={model.repo + model.revision} model={model}/>)}
            </div> : !saved.nextCursor && <p className="small muted">{tr('No repository on the Hub matches this search with a model type the engine runs.')}</p>}
            {saved.nextCursor && <Btn disabled={busy} onClick={() => void refresh(saved.query.search, saved.nextCursor)}>{tr('Load more')}</Btn>}
        </>}
    </Dialog>;
}
