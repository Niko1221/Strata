import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { sizeGb } from '../lib/format';

/** The Host's saved Hub answer (server/hf-discovery.mjs, GET /api/hf-discovery). */
interface HfQuant { quant: string; bytes: number; sized?: boolean; files: string[] }
interface HfModel {
    id: string;
    family: string;
    architecture?: string;
    name: string;
    repo: string;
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
}

/**
 * "Browse HF Hub": lists GGUF repositories whose architecture the engine runs.
 * It is opt-in (nothing is asked until the button is pressed), reads the Host's
 * saved answer first, and never downloads weights.
 */
export function HfHubBrowser({ open, onClose }: { open: boolean; onClose: () => void }) {
    const [saved, setSaved] = useState<HfDiscovery | null>(null);
    const [search, setSearch] = useState('');
    const ime = useImeKeys();
    const [busy, setBusy] = useState(false), [error, setError] = useState('');
    useEffect(() => {
        if (!open)
            return;
        let live = true;
        setError('');
        api.get<{ cached: HfDiscovery | null }>('/api/hf-discovery')
            .then(value => { if (live)
            setSaved(value.cached); })
            .catch(() => { /* no saved answer yet: the refresh button asks the Hub */ });
        return () => { live = false; };
    }, [open]);
    async function refresh() {
        setBusy(true);
        setError('');
        try {
            setSaved(await api.post<HfDiscovery>('/api/hf-discovery/refresh', { search, limit: 20 }));
        }
        catch (reason) {
            // The saved answer stays on screen: an offline refresh changes nothing.
            setError(reason instanceof Error ? reason.message : String(reason));
        }
        finally {
            setBusy(false);
        }
    }
    return <Dialog open={open} wide title={tr('Browse Hugging Face Hub')} onClose={onClose} actions={<><Btn disabled={busy} onClick={onClose}>{tr('Close')}</Btn><Btn variant="primary" icon="refresh" disabled={busy} onClick={() => void refresh()}>{busy ? tr('Asking the Hub…') : tr('Refresh list')}</Btn></>}>
    <p className="small muted">{tr('Strata lists GGUF repositories for supported models. To use a model, download its files from the repository and add them as local model files.')}</p>
    <input {...ime.events} className="st-input" type="search" aria-label={tr('Search the Hugging Face Hub')} placeholder={tr('Search the Hub (for example Qwen3.8)')} value={search} onChange={event => setSearch(event.target.value)} onKeyDown={event => {
        if (ime.owns(event)) return;
        if (event.key === 'Enter' && !busy) void refresh();
    }}/>
    {error ? <ErrorNotice message={error}/> : null}
    {!saved ? <p className="small muted" role="status">{busy ? tr('Asking the Hub…') : tr('No list yet. Refresh to ask the Hub.')}</p> : <>
      <p className="small muted">{tr('Last checked {0} · {1} models', [new Date(saved.fetchedAt).toLocaleString(), String(saved.models.length)])}</p>
      {saved.models.length ? <div className="stack" role="list">{saved.models.map(model => <div key={model.id} className="st-card" role="listitem">
        <div className="row">
          <Icon name="models" size={18}/>
          <span><strong>{tr(model.name)}</strong> <small className="muted">{model.family}{model.gated ? ` · ${tr('needs a Hugging Face sign-in')}` : ''}</small></span>
        </div>
        <a className="small" href={`https://huggingface.co/${model.repo}`} target="_blank" rel="noreferrer">{model.repo}</a>
        <div className="row">{model.quants.map(row => <span key={row.quant} className="st-pill">{row.quant}{row.bytes ? ` · ${sizeGb(row.bytes / 1024 ** 3)}` : ''}</span>)}</div>
      </div>)}</div> : <p className="small muted">{tr('No repository on the Hub matches this search with a model type the engine runs.')}</p>}
    </>}
  </Dialog>;
}
