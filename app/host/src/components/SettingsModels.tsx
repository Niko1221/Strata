import { SettingsDraftBoundary, useSettingsDraft } from '../lib/settings-drafts';
import { ModelLogo } from './ModelLogo';
import { takeConnectionRequest } from '../lib/connect-only';
import { tr } from '../lib/i18n';
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useImeKeys } from '../lib/ime-keys';
import { refreshModelProviders, removeModelConnection, saveModelConnection, useStore } from '../lib/store';
import type { ApiModel, ModelProviders, ModelProviderPreset, ModelConnectionDraft, ModelProtocol, ModelReasoningFormat } from '../lib/types';
import { Btn, Dialog, ErrorNotice, Field, Icon, IconBtn, Seg, Select } from './ui';
import { AutoLoadModelSetting } from './ShellSettings';
import '../styles/provider-picker.css';
import '../styles/settings-connections.css';

const protocols: {
    value: ModelProtocol;
    label: string;
}[] = [
    { value: 'openai-chat', label: 'OpenAI Chat Completions' },
    { value: 'openai-responses', label: 'OpenAI Responses' },
    { value: 'anthropic', label: 'Anthropic Messages' },
];
const reasoningFormats: { value: ModelReasoningFormat; label: string }[] = [
    { value: 'auto', label: 'Automatic' },
    { value: 'default', label: 'Provider default' },
    { value: 'strata', label: 'Strata · chat template' },
    { value: 'deepseek', label: 'DeepSeek · thinking' },
    { value: 'effort', label: 'OpenAI · reasoning effort' },
];
function newConnection(preset?: ModelProviderPreset): ModelConnectionDraft {
    return {
        kind: preset ? 'provider' : 'custom', provider: preset?.id ?? null,
        name: preset?.name ?? '', baseUrl: preset?.baseUrl ?? '',
        protocol: preset?.protocol ?? 'openai-chat', apiKey: '', models: [],
    };
}

// Keep the destination preview and key reuse rules aligned with the host's normalizeBaseUrl.
function endpoint(text: string) {
    try {
        const url = new URL(text);
        if (text.length > 2048 || !['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash ||
            /\/(chat\/completions|responses|messages|models)\/?$/.test(url.pathname)) return '';
        return url.href.replace(/\/+$/, '');
    } catch { return ''; }
}

export function SettingsModels({ embedded = false }: { embedded?: boolean }) {
    return embedded ? <SettingsDraftBoundary><Connections embedded /></SettingsDraftBoundary> : <Connections />;
}

function Connections({ embedded }: { embedded?: boolean }) {
    const providers = useStore(s => s.providers);
    const loading = useStore(s => s.providersLoading);
    const [draft, setDraft] = useState<ModelConnectionDraft | null>(null);
    const [notice, setNotice] = useState('');
    const list = useRef<HTMLDivElement>(null);
    function reset() { setNotice(''); }
    const [choosing, setChoosing] = useState(false);
    useEffect(() => {
        const intent = takeConnectionRequest();
        if (intent === 'custom') setDraft(newConnection());
        else if (intent === 'choose') setChoosing(true);
    }, []);
    function close(message = '', removed = false) {
        setDraft(null);
        setNotice(message);
        if (removed) requestAnimationFrame(() => list.current?.querySelector<HTMLButtonElement>('[data-add-provider]')?.focus());
    }
    const intro = <h2 className="h3">{tr(embedded ? 'API connections' : 'Models')}</h2>;
    if (!providers) return <div className="stack stack--lg settings-models">
      {intro}
      {loading ? <p role="status" className="provider-loading small muted"><Icon name="clock" size={16}/>{tr('Loading…')}</p> :
        <ErrorNotice message={tr('Couldn’t load API connections.')} action={tr('Retry')} onRetry={() => void refreshModelProviders()}/>}
    </div>;

    return <div ref={list} className="stack stack--lg settings-models settings-body">
        {intro}
        {!embedded && <section className="settings-section">
            <h3 className="h4">{tr('Local models')}</h3>
            <div className="st-card st-card--flush">
                <Field label={tr('Auto-load last used model')} hint={tr('Only when the model is ready on disk.')}>
                    <AutoLoadModelSetting />
                </Field>
            </div>
        </section>}
        <section className="settings-section">
            {!embedded && <h3 className="h4">{tr('API connections')}</h3>}
            <div className="st-card st-card--flush">
                <Field label={tr('Model providers')} hint={tr('Connect an API provider or a model server on another computer.')}>
                    <Btn size="sm" icon="plus" data-add-provider data-settings-target={!providers.connections.length ? 'provider' : undefined}
                        onClick={() => { reset(); setChoosing(true); }}>{tr('Add model provider')}</Btn>
                </Field>
                {providers.connections.map((connection, i) => <div className="provider-card" key={connection.id}>
                    <ModelLogo family={connection.provider ?? undefined} title={connection.name} size={36}/>
                    <div className="provider-card__text">
                        <strong>{connection.name}</strong>
                        <p className="small muted">{connection.models.length} {tr(connection.models.length === 1 ? 'model' : 'models')} · {tr(connection.apiKeySet ? 'API key saved' : 'No API key')}</p>
                        <p className="xs muted provider-address" dir="ltr">{endpoint(connection.baseUrl)}</p>
                    </div>
                    <Btn size="sm" icon="pencil" data-settings-target={i === 0 ? 'provider' : undefined}
                        aria-label={tr('Edit {0}', [connection.name])}
                        onClick={() => { reset(); setDraft({ ...connection, apiKey: '' }); }}>{tr('Edit')}</Btn>
                </div>)}
                <Field label={tr('Using a provider')} hint={tr('When you choose an API model, that conversation and enabled skill instructions are sent to its provider.')}>
                    <Icon name="shield" size={18} className="muted"/>
                </Field>
            </div>
            {notice && <p role="status" className="small muted settings-models__intro">{tr(notice)}</p>}
        </section>
        {choosing && <ProviderChoice catalog={providers.catalog}
            close={() => setChoosing(false)}
            pick={provider => { setChoosing(false); setDraft(newConnection(provider)); }}/>}
        {draft && <ProviderEditor initial={draft} providers={providers} close={close} />}
    </div>;
}

function ProviderChoice({ catalog, close, pick }: {
    catalog: ModelProviderPreset[];
    close: () => void;
    pick: (provider?: ModelProviderPreset) => void;
}) {
    const [search, setSearch] = useState('');
    const ime = useImeKeys();
    const query = search.trim().toLowerCase();
    const matches = catalog.filter(p => p.name.toLowerCase().includes(query) || p.id.includes(query));
    return <Dialog open compact className="settings-editor provider-choice" title={tr('Add model provider')}
        onClose={close} actions={<Btn onClick={close}>{tr('Cancel')}</Btn>}>
        <button type="button" className="provider-choice__item provider-choice__custom" aria-label={tr('Custom model API')} onClick={() => pick()}>
            <Icon name="link" size={20}/>
            <span><strong>{tr('Custom model API')}</strong><small>{tr('Connect a custom or local OpenAI/Anthropic server URL.')}</small></span>
            <Icon name="chevron" size={16}/>
        </button>
        {!!catalog.length && <label className="input-field">
            <span>{tr('API provider')}</span>
            <input data-initial-focus type="search" className="st-input" placeholder={tr('Search providers')}
                value={search} autoComplete="off" spellCheck={false} onChange={event => setSearch(event.currentTarget.value)}
                {...ime.events} onKeyDown={event => {
                    if (ime.owns(event)) { event.stopPropagation(); return; }
                    if (event.key === 'Escape' && search) {
                        event.preventDefault();
                        event.stopPropagation();
                        return setSearch('');
                    }
                    if (event.key !== 'Enter' || matches.length !== 1) return;
                    event.preventDefault();
                    pick(matches[0]);
                }}/>
        </label>}
        <div className="provider-choice__list">
            {matches.map(p => <button type="button" className="provider-choice__item" key={p.id} onClick={() => pick(p)}>
                <ModelLogo family={p.name} size={22}/><span>{p.name}</span>
            </button>)}
        </div>
        {!!catalog.length && !matches.length && <p className="small muted" role="status">{tr('No matching providers')}</p>}
    </Dialog>;
}

function ProviderEditor({ initial, providers, close }: {
    initial: ModelConnectionDraft;
    providers: ModelProviders;
    close: (message?: string, removed?: boolean) => void;
}) {
    const [draft, setDraft] = useState(initial);
    const [baseline, setBaseline] = useState(initial);
    const [available, setAvailable] = useState<ApiModel[]>([]);
    const [modelId, setModelId] = useState(''), [modelName, setModelName] = useState('');
    const [pending, setPending] = useState(false), [fetching, setFetching] = useState(false);
    const [error, setError] = useState(''), [notice, setNotice] = useState(''), [remove, setRemove] = useState(false);
    const [review, setReview] = useState(false);
    const [urlTouched, setUrlTouched] = useState(false);
    const urlError = useId();
    const [keyFor, setKeyFor] = useState('');
    const streaming = useStore(s => s.streaming);
    const discovery = useRef<AbortController | null>(null);
    const problem = useRef<HTMLDivElement>(null);
    const manual = useRef<HTMLInputElement>(null);
    const found = useRef<HTMLDivElement>(null);
    const ime = useImeKeys();
    const saved = providers.connections.find(c => c.id === draft.id);
    const preset = providers.catalog.find(p => p.id === draft.provider);
    const custom = draft.kind === 'custom';
    const address = endpoint(draft.baseUrl);
    const destination = address && address + ' ' + draft.protocol;
    const savedKey = !!saved?.apiKeySet && !draft.clearKey && saved.protocol === draft.protocol && saved.baseUrl === address;
    const keyChangedTarget = !!draft.apiKey && !!keyFor && keyFor !== destination;
    const ready = !!address && !!draft.name.trim() && (custom || !!draft.apiKey.trim() || savedKey) && !keyChangedTarget;
    const duplicate = draft.models.some(m => m.id === modelId.trim());
    const canAdd = !!modelId.trim() && !duplicate && draft.models.length < 100;
    const canSave = ready && !pending && !fetching && !review && !!draft.models.length && !modelId.trim() && !modelName.trim();
    const modelsChanged = useMemo(() => draft.models !== baseline.models &&
        JSON.stringify(draft.models) !== JSON.stringify(baseline.models), [draft.models, baseline.models]);
    const dirty = !!(modelId || modelName || draft.apiKey || draft.clearKey) ||
        draft.kind !== baseline.kind || draft.provider !== baseline.provider || draft.name !== baseline.name ||
        draft.baseUrl !== baseline.baseUrl || draft.protocol !== baseline.protocol ||
        draft.reasoningFormat !== baseline.reasoningFormat || modelsChanged;
    const confirmDiscard = useSettingsDraft(dirty, pending, !!error);
    const cancel = () => { if (!pending) confirmDiscard(() => close()); };
    useEffect(() => () => discovery.current?.abort(), []);
    useEffect(() => { if (error) problem.current?.scrollIntoView({ block: 'nearest' }); }, [error]);
    useEffect(() => { if (available.length) found.current?.scrollIntoView({ block: 'center' }); }, [available]);      // the list lies below the edge of the dialog

    function update(patch: Partial<ModelConnectionDraft>) {
        discovery.current?.abort();
        setFetching(false);
        setError('');
        setNotice('');
        if (patch.baseUrl !== undefined || patch.protocol !== undefined) setReview(!!draft.models.length);
        if (patch.models && !patch.models.length) setReview(false);
        if (patch.provider !== undefined || patch.baseUrl !== undefined || patch.protocol !== undefined ||
            patch.apiKey !== undefined || patch.clearKey !== undefined) setAvailable([]);
        setDraft({ ...draft, ...patch });
    }

    function choose(p?: ModelProviderPreset) {
        if ((p?.id ?? null) === draft.provider) return;
        confirmDiscard(() => {
            const next: ModelConnectionDraft = { ...newConnection(p), clearKey: !!saved, reasoningFormat: 'auto' };
            update(next);
            if (!initial.id) setBaseline(next);
            setModelId('');
            setModelName('');
            setKeyFor('');
            setUrlTouched(false);
        });
    }

    function addModel() {
        if (!canAdd) return;
        update({ models: [...draft.models, { id: modelId.trim(), name: modelName.trim() || modelId.trim() }] });
        setModelId('');
        setModelName('');
        manual.current?.focus();
    }
    async function fetchModels() {
        if (!ready || fetching || pending)
            return;
        discovery.current?.abort();
        const controller = new AbortController();
        discovery.current = controller;
        setFetching(true);
        setError('');
        setNotice('');
        try {
            const response = await fetch('/api/model-providers/discover', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(draft), signal: controller.signal });
            const data = await response.json() as {
                models?: ApiModel[];
                error?: string;
            };
            controller.signal.throwIfAborted();
            if (!response.ok)
                throw new Error(data.error ?? 'Could not fetch the model list.');
            if (!Array.isArray(data.models) || data.models.some(m => typeof m?.id !== 'string')) throw new Error('Could not fetch the model list.');
            setAvailable(data.models);
            if (data.models.length === 1 && !draft.models.length) update({ models: data.models });      // nothing to choose: it can be saved at once
            else setNotice(data.models.length ? tr('Found {0} models. Choose the ones to show in chat.', [data.models.length]) : 'This API returned no models. Add a model ID below.');
        }
        catch (err) {
            if (!controller.signal.aborted)
                setError(err instanceof Error ? err.message : 'Could not fetch models. You can add a model ID below.');
        }
        finally {
            if (discovery.current === controller)
                setFetching(false);
        }
    }
    async function apply() {
        if (!canSave) return;
        setPending(true);
        setError('');
        try {
            await saveModelConnection(draft);
            close(draft.id ? 'Connection saved.' : 'Models added. Choose one from the model picker in chat.');
        } catch (err) {
            setError(err instanceof Error ? err.message : 'Could not save the connection.');
        } finally { setPending(false); }
    }

    async function removeConnection() {
        if (!draft.id || pending || streaming) return;
        setPending(true);
        setError('');
        try {
            await removeModelConnection(draft.id);
            close('Connection removed.', true);
        } catch (err) {
            setRemove(false);
            setError(err instanceof Error ? err.message : 'Could not remove connection.');
        } finally { setPending(false); }
    }

    const connectionFields = <div className="provider-fields">
        <label className="input-field"><span>{tr('Display name')}</span>
            <input className="st-input" data-initial-focus={custom || undefined} value={draft.name} maxLength={160}
                placeholder={tr(custom ? 'My other PC' : 'Provider name')} onChange={e => update({ name: e.target.value })}/>
        </label>
        <label className="input-field"><span>{tr('Base URL')}</span>
            <input className="st-input" type="url" dir="ltr" maxLength={2048} value={draft.baseUrl} placeholder="http://192.168.1.20:1234/v1"
                spellCheck={false} onChange={e => update({ baseUrl: e.target.value })} onBlur={() => setUrlTouched(true)}
                aria-invalid={urlTouched && !address || undefined} aria-describedby={urlTouched && !address ? urlError : undefined}/>
            {urlTouched && !address && <small id={urlError} role="alert" className="inline-error">{tr('Enter a full HTTP or HTTPS base URL without credentials, a query or a fragment.')}</small>}
            <small className="muted">{tr(preset?.baseUrlHint ?? 'Include the API prefix, such as /v1, but leave off /models or /chat/completions.')}</small>
        </label>
        <div className="input-field"><span>{tr('API protocol')}</span>
            <Select ariaLabel={tr('API protocol')} value={draft.protocol} options={protocols} onChange={value => {
                if (value !== draft.protocol) update({ protocol: value });
            }}/>
        </div>
        {draft.protocol === 'openai-chat' && <div className="input-field"><span>{tr('Reasoning format')}</span>
            <Select ariaLabel={tr('Reasoning format')} value={draft.reasoningFormat ?? 'auto'} options={reasoningFormats} onChange={value => update({ reasoningFormat: value })}/>
        </div>}
    </div>;

    return <>
      <Dialog open className="settings-editor provider-dialog" title={tr(draft.id ? 'Edit connection' : 'Add model provider')}
        onClose={cancel} actions={<>
            {draft.id && <Btn variant="ghost" size="sm" disabled={pending || streaming} icon="trash" onClick={() => setRemove(true)}>{tr('Remove connection')}</Btn>}
            <Btn disabled={pending} onClick={cancel}>{tr('Cancel')}</Btn>
            <Btn variant="primary" disabled={!canSave} onClick={() => void apply()}>{tr(pending ? 'Saving…' : 'Save connection')}</Btn>
        </>}>
        <fieldset disabled={pending} className="provider-editor provider-fields" {...ime.events}
            onKeyDown={e => {
                if (e.key !== 'Enter' || e.defaultPrevented || ime.owns(e)) return;
                if (e.target instanceof HTMLInputElement && e.target.closest('.provider-manual')) {
                    e.preventDefault();
                    addModel();
                } else if (e.metaKey || e.ctrlKey) {
                    e.preventDefault();
                    void apply();
                }
            }}>
            {!draft.id && !!providers.catalog.length && <Seg ariaLabel={tr('Connection type')} value={draft.kind}
                options={[{ value: 'provider', label: 'API provider' }, { value: 'custom', label: 'Custom model API' }]}
                onChange={v => choose(v === 'provider' ? providers.catalog[0] : undefined)} />}
            {custom ? <>
                <p className="small muted">{tr('Use the server’s API address. For another PC, enter its network address instead of localhost.')}</p>
                {connectionFields}
            </> : <>
                <div className="provider-control"><ModelLogo family={preset?.name} size={38}/>
                    <Select initialFocus={!custom} ariaLabel={tr('Provider')} value={draft.provider ?? ''}
                      options={providers.catalog.map(p => ({ value: p.id, label: p.name }))}
                      onChange={v => choose(providers.catalog.find(p => p.id === v))}/>
                </div>
                <details className="provider-options" key={draft.provider} open={!preset?.baseUrl}>
                    <summary><Icon name="chevron" size={15}/>{tr('Connection settings')}</summary>
                    {connectionFields}
                </details>
            </>}
            <label className="input-field"><span>{tr('API key')}{custom && <span className="muted"> {tr('(optional)')}</span>}</span>
                <input className="st-input" type="password" dir="ltr"
                    value={draft.apiKey} autoComplete="new-password" spellCheck={false} maxLength={4096}
                    placeholder={tr(savedKey ? 'Leave blank to keep the saved key' : 'Enter API key')}
                    onChange={e => { setKeyFor(destination); update({ apiKey: e.target.value, clearKey: false }); }}/>
            </label>
            {saved?.apiKeySet && custom && <label className="row small">
                <input type="checkbox" checked={draft.clearKey ?? false} onChange={e => update({ clearKey: e.target.checked, apiKey: '' })}/>
                {tr('Remove saved API key')}
            </label>}
            {address && <div className="provider-destination small">
                <Icon name="link" size={18}/>
                <div>
                    <bdi dir="ltr">{address}</bdi>
                    <p className="muted">{tr(protocols.find(p => p.value === draft.protocol)?.label)}</p>
                </div>
            </div>}
            {keyChangedTarget ? <p role="alert" className="inline-error small">{tr('The destination changed. Clear the key or enter a new one for this address.')}</p>
              : saved?.apiKeySet && !savedKey && !draft.apiKey && !draft.clearKey ?
                <p role="status" className="small">{tr('The saved key is for a different destination. Saving this change removes that key.')}</p> : null}
            <p className="small muted">{tr(custom && !draft.apiKey && !savedKey
                ? 'Fetch contacts this server now. You can also add model IDs manually.'
                : 'Fetching uses your key now. Saving a connection stores the key on your Strata host.')}</p>
            <Btn icon="refresh" block disabled={fetching || !ready} onClick={() => void fetchModels()}>{tr(fetching ? 'Fetching…' : 'Fetch available models')}</Btn>
            {notice && <p className="small muted" role="status">{tr(notice)}</p>}
            {available.length > 0 && <ProviderPicker available={available} selected={draft.models} onChange={models => update({ models })}/>}
            <div className="provider-models" ref={found}>
                <h3 className="h4">{tr('Models in chat')}{draft.models.length ? ' · ' + draft.models.length : ''}</h3>
                {review && <p className="small" role="status">{tr('The destination changed. Review these model IDs before saving.')}</p>}
                {draft.models.length > 0 && <div className="provider-selected-list">
                {draft.models.map(m => <div className="provider-selected" key={m.id}>
                    <Icon name="check" size={15}/>
                    <span><strong>{m.name}</strong>{m.name !== m.id && <small className="muted">{m.id}</small>}
                        {draft.protocol === 'openai-chat' && <label className="row xs">
                            <input type="checkbox" checked={m.vision ?? m.reads ?? true} onChange={e => update({ models: draft.models.map(v => v.id === m.id ? { ...v, vision: e.target.checked } : v) })}/>
                            {tr('Read pictures with this model')}{m.vision == null && <span className="muted"> {tr(m.reads === false ? '(its server says it cannot)' : '(on by default)')}</span>}
                        </label>}
                    </span>
                    <IconBtn name="x" size={16} title={tr('Remove {0} from chat picker', [m.name])} onClick={() => update({ models: draft.models.filter(v => v.id !== m.id) })}/>
                </div>)}
                </div>}
                {review && <Btn size="sm" icon="check" onClick={() => setReview(false)}>{tr('Keep these model IDs')}</Btn>}
                {draft.models.length < 100 || modelId || modelName ? <div className="provider-manual">
                    <label className="input-field"><span>{tr('Model ID')}</span>
                        <input ref={manual} className="st-input" dir="ltr" maxLength={256} value={modelId} placeholder={tr('Add a model ID manually')} spellCheck={false} onChange={e => setModelId(e.target.value)}/>
                    </label>
                    <label className="input-field"><span>{tr('Model name ')}<span className="muted">{tr('(optional)')}</span></span>
                        <input className="st-input" maxLength={160} value={modelName} placeholder={tr('Name shown in chat')} onChange={e => setModelName(e.target.value)}/>
                    </label>
                    <Btn size="sm" icon="plus" disabled={!canAdd} onClick={addModel}>{tr('Add model')}</Btn>
                    {duplicate && <p className="small muted" role="status">{tr('This model ID is already selected.')}</p>}
                </div> : <p className="small muted">{tr('Add up to 100 models to one connection.')}</p>}
            </div>
            {error && <div ref={problem}><ErrorNotice message={error} onDismiss={() => setError('')}/></div>}
        </fieldset>
      </Dialog>
      <Dialog open={remove} compact title={tr('Remove {0}?', [saved?.name ?? draft.name])} onClose={() => !pending && setRemove(false)}
        actions={<><Btn data-initial-focus disabled={pending} onClick={() => setRemove(false)}>{tr('Keep connection')}</Btn>
            <Btn variant="danger" disabled={pending || streaming} onClick={() => void removeConnection()}>{tr(pending ? 'Working…' : 'Remove connection')}</Btn></>}>
        <p>{tr('Its models will be removed from the chat picker. Your conversations stay saved.')}</p>
        {dirty && <p className="small muted">{tr('Unsaved edits to this connection will also be discarded.')}</p>}
      </Dialog>
    </>;
}
const PAGE_SIZE = 24;

// Keep typing isolated from the editor, including the list of selected models.
function ProviderPicker({ available, selected, onChange }: {
    available: ApiModel[];
    selected: ApiModel[];
    onChange: (models: ApiModel[]) => void;
}) {
    const [query, setQuery] = useState('');
    const [limit, setLimit] = useState(PAGE_SIZE);
    const search = useRef<HTMLInputElement>(null);
    const list = useRef<HTMLDivElement>(null);
    const next = useRef<HTMLInputElement>(null);
    const ime = useImeKeys();
    const resultsId = useId();
    const ids = useMemo(() => new Set(selected.map(m => m.id)), [selected]);
    const index = useMemo(() => available.map(m => (m.name + ' ' + m.id).toLowerCase()), [available]);
    const term = query.trim().toLowerCase();
    const matches = term ? available.filter((_, i) => index[i].includes(term)) : available;
    const remaining = matches.length - limit;
    const filter = (value: string) => {
        setQuery(value);
        setLimit(PAGE_SIZE);
        if (list.current) list.current.scrollTop = 0;
    };
    const clear = () => { filter(''); search.current?.focus(); };
    useLayoutEffect(() => {
        if (limit > PAGE_SIZE) next.current?.focus();
    }, [limit]);
    return <>
      <div className="provider-search">
        <Icon name="search" size={17}/>
        <input ref={search} className="st-input" type="search" autoComplete="off" spellCheck={false}
          aria-label={tr('Filter available models')} aria-controls={resultsId} placeholder={tr('Filter models…')}
          value={query} onChange={e => filter(e.target.value)} {...ime.events} onKeyDown={e => {
            if (e.key !== 'Escape') return;
            if (ime.owns(e)) { e.stopPropagation(); return; }
            if (!query) return;
            e.preventDefault();
            e.stopPropagation();
            clear();
          }}/>
        {!!query && !!matches.length && <IconBtn name="x" size={16} title={tr('Clear search')} onClick={clear}/>}
      </div>
      <div id={resultsId} ref={list} className="provider-model-list">
        {matches.length ? <>
          {matches.slice(0, limit).map((m, i) => <label className="provider-model-row" key={m.id}>
            <input ref={i === limit - PAGE_SIZE ? next : undefined} type="checkbox" disabled={selected.length >= 100 && !ids.has(m.id)} checked={ids.has(m.id)}
              onChange={e => onChange(e.target.checked ? [...selected, m] : selected.filter(v => v.id !== m.id))}/>
            <span><strong>{m.name}</strong><small className="muted">{m.id}</small></span>
          </label>)}
          {remaining > 0 && <div className="provider-more">
            <Btn size="sm" iconRight="chevron" aria-controls={resultsId} onClick={() => setLimit(limit + PAGE_SIZE)}>
              {tr('Show {0} more', [Math.min(PAGE_SIZE, remaining)])}
            </Btn>
          </div>}
        </> : <div className="provider-none">
          <Icon name="search" size={20}/>
          <strong role="status">{tr('No matching models')}</strong>
          <Btn size="sm" onClick={clear}>{tr('Clear search')}</Btn>
        </div>}
      </div>
    </>;
}
