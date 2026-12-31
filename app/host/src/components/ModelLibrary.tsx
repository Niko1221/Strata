import { useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import '../styles/model-library-states.css';
import { localeTag, tr } from '../lib/i18n';
import { sizeGb } from '../lib/format';
import { libraryEntries, libraryAction, modelActionText, libraryUnavailable, inUse, type LibraryEntry, type InstalledModel } from '../lib/model-library';
import { isTp2Active, refreshNative, type ModelExtra, type NativeState } from '../lib/native';
import { catalogVersionLabel, displayModelTitle, type CatalogModel, type CatalogVersion } from '../lib/native-catalog';
import { quantEligibility } from '../lib/quant-recommendations';
import { gpuUnavailable, isModelPick } from '../lib/model-pick';
import { rows as gpuRows } from '../lib/gpu-roles';
import { sharesMemory } from '../lib/native-fit';
import { distinctName, duplicateCustomIds, libraryKey, matchesModel, modelTerms } from '../lib/model-search';
import { useKept } from '../lib/kept-state';
import { useModelScroll } from '../lib/use-model-scroll';
import { navigate } from '../lib/router';
import { go, setSettingsSection } from '../lib/store';
import { instanceReady } from '../lib/no-model';
import { plainFailureText } from '../lib/plain-errors';
import { Btn, Icon, IconBtn, StateMark } from './ui';
import { ModelLogo } from './ModelLogo';
import { RetryButton } from './ModelFeedback';
import { versionName, versionMemoryGb } from './VersionPicker';
import { contextLabel, instanceContext, validContext, workNotice } from '../lib/model-context';

interface LibraryProps {
    native: NativeState;
    families: CatalogModel[];
    pending: string;
    multiple: boolean;
    remoteChat?: boolean;
    activeChats?: ReactNode;
    streaming?: boolean;
    onConfigure: (version: CatalogVersion) => void;
    onBrowse: () => void;
    onImport?: () => void;
    onExtra?: (entry: LibraryEntry, extra: ModelExtra) => void;
    onLoad: (entry: LibraryEntry) => void;
    onBenchmark?: (entry: LibraryEntry) => void;
    onNeedsEngine?: (entry: LibraryEntry) => void;
    onReviewEngine?: () => void;
    onInstance: (path: string) => void;
    onManage: () => void;
    onOther: () => void;
}

// Limit the initial DOM while keeping off-screen versions searchable. Focus moves
// to the first newly shown row, so Tab reaches its actions before the next page.
const BATCH = 24;
function LibraryRows<T>({ entries, row, title, limit, onMore, manage = false }: {
    limit: number;
    onMore: () => void;
    entries: T[];
    row: (entry: T) => ReactNode;
    manage?: boolean;
    title: string;
}) {
    const id = useId();
    const list = useRef<HTMLUListElement>(null);
    const focusNext = useRef(false);
    useLayoutEffect(() => {
        if (focusNext.current) list.current?.querySelectorAll('li')[limit - BATCH]?.focus();
        focusNext.current = false;
    }, [limit]);
    const more = Math.min(BATCH, entries.length - limit);
    return <>
        <ul className={manage ? 'native-manage-list' : 'library-rows st-card'} id={id} ref={list} aria-label={title}>{entries.slice(0, limit).map(row)}</ul>
        {more > 0 && <div className="library-more">
            <Btn size="sm" iconRight="chevron" aria-controls={id} onClick={() => { focusNext.current = true; onMore(); }}>
                {tr('Show {0} more', [more])}
            </Btn>
        </div>}
    </>;
}

function LibrarySearch({query, setQuery, matches, total, pinned}: {
    pinned?: boolean;
    query: string; setQuery: (value: string) => void; matches: number; total: number;
}) {
    const search = useRef<HTMLInputElement>(null);
    const clear = () => { setQuery(''); search.current?.focus(); };
    return <>
        <div className="library-search" role="search">
            <Icon name="search" size={17}/>
            <input ref={search} type="search" className="st-input" placeholder={tr('Search models and versions')}
                aria-label={tr('Search models and versions')} value={query} onChange={event => setQuery(event.target.value)}
                onKeyDown={event => {
                    if (event.key !== 'Escape' || !query || event.nativeEvent.isComposing || event.keyCode === 229) return;
                    event.preventDefault(); event.stopPropagation(); clear();
                }}/>
            <div className="library-search__end">
                <span className="library-detail" role="status" aria-atomic="true">{matches} / {total}</span>
                {query && <IconBtn name="x" title={tr('Clear search')} onClick={clear} size={16}/>}
            </div>
        </div>
        {!matches && <section className="library-no-results st-card">
            <Icon name="search" size={26}/>
            <h2 className="h4">{tr(pinned ? 'No matching downloads' : 'No matching models')}</h2>
            <Btn size="sm" onClick={clear}>{tr('Clear filters')}</Btn>
        </section>}
    </>;
}

export function entryNeedsEngine(entry: LibraryEntry, native: NativeState): boolean {
    if (gpuUnavailable(native)) return false;
    const action = libraryAction(entry, native);
    if (action === 'engine') return true;
    if (action !== 'unsupported' || !entry.saved?.ready) return false;
    const reason = libraryUnavailable(entry, native);
    if (reason === 'Install a compatible engine to load this model.') return true;
    const v = entry.version;
    if (!v) return native.engine?.usable === false;
    return v.qwen4?.engine_exists === false
        || v.ling32?.engine_exists === false
        || v.nemochonk?.engine_exists === false
        || v.engine_has_program === false
        || native.engine?.usable === false;
}

export function ModelLibrary({ native, families, pending, multiple, remoteChat, streaming, activeChats, onConfigure, onBrowse, onImport, onLoad, onBenchmark, onNeedsEngine, onReviewEngine, onExtra, onInstance, onManage, onOther }: LibraryProps) {
    const root = useModelScroll<HTMLDivElement>('library');
    const [view, setView] = useKept('models.library.search', {query: '', ready: BATCH, incomplete: BATCH});
    const {query} = view;
    const setQuery = (query: string) => setView({query, ready: BATCH, incomplete: BATCH});
    const locale = localeTag();
    const {running, downloaded, keys} = useMemo(() => {
        const {running, downloaded} = libraryEntries(native, families);
        const keys = new Map([...running, ...downloaded].map(entry =>
            [entry, libraryKey(entry, entry.version ? versionName(entry.version) : '')]));
        return {running, downloaded, keys};
    }, [native, families, locale]);
    const total = running.length + downloaded.length;
    const searchable = total >= 8 || (!!query && total > 0);
    const words = modelTerms(query);
    const matchesQuery = (entry: LibraryEntry) => matchesModel(keys.get(entry) ?? '', words);
    const repeated = useMemo(() => duplicateCustomIds(native.installed?.models ?? []), [native.installed]);
    const cards = gpuRows(native.hardware?.gpus, native.hardware?.engine_vendor);
    const ready: LibraryEntry[] = [];
    for (const entry of downloaded) {
        if (!matchesQuery(entry)) continue;
        if (libraryAction(entry, native) === 'load' && entry.version && isModelPick(entry.version, native) && quantEligibility(entry.version, native) === 'eligible') ready.unshift(entry);
        else ready.push(entry);
    }
    // Keep active work visible even when the query only matches a downloaded build.
    const matches = ready.length + running.filter(matchesQuery).length;
    const active = native.jobs.find(j => j.state === 'running');
    const busy = !!pending || !!active || running.some(row => row.instance.status !== 'ready');
    const empty = !running.length && !downloaded.length && native.available && native.installed && !native.checking && !native.error && !busy;
    const hasCatalog = native.catalog === undefined || families.some(family => family.sizes.length || family.available === false);
    const replacing = multiple ? [] : running.map(row => row.instance);
    const loadBusy = replacing.some(inUse);
    const used = native.installed?.usage?.total_gb;
    const free = native.downloadFreeBytes;
    const path = native.downloadDirectory ?? native.installed?.data_folder;
    function row(entry: LibraryEntry) {
        const {id, version, family, saved, instance} = entry;
        const title = displayModelTitle(family?.family, family?.title || saved?.model_name || instance?.label || id);
        const name = distinctName(version ? versionName(version) : saved?.display_name || id, id, repeated);
        const label = [title, name !== title && name].filter(Boolean).join(' · ');
        const action = libraryAction(entry, native);
        const needsEngine = !instance && entryNeedsEngine(entry, native);
        const context = instance ? instanceContext(instance) : saved?.context;
        const estimate = instance && version && versionMemoryGb(version);
        const pick = version && isModelPick(version, native) && quantEligibility(version, native) === 'eligible';
        const changingDefault = instance && pending === 'default:' + instance.id;
        const matching = active && (active.family
            ? version?.sourceFamily === active.family && (active.model === version.model || active.model === id)
            : active.model === id);
        const progress = instance && (pending === 'unload:' + instance.id || instance.status === 'unloading') ? tr('Unloading…')
            : instance?.status === 'loading' || pending === id || (matching && active.kind === 'load') ? tr('Loading…')
            : matching && active.kind === 'install' ? tr('Preparing…') : null;
        const detail = [
            validContext(context) ? tr('{0} context', [contextLabel(context)]) : instance ? tr('Current context') + ' ' + tr('unknown') : '',
            instance?.gpus.map(index => {
                const card = cards.find(g => g.index === index);
                const name = card?.name || 'GPU ' + (index + 1);
                return card && sharesMemory(card) ? name + ' · ' + tr('Shared memory') : name;
            }).join(' + '),
            estimate && tr('Estimated memory') + ' ' + sizeGb(estimate),
            instance ? instance.vision && tr('Read pictures') : saved?.diskGb ? tr('{0} on disk', [sizeGb(saved.diskGb)]) : '',
            saved?.custom && tr('Custom'),
            !instance && saved?.readiness?.reason && tr(saved.readiness.reason),
            !instance && !saved?.readiness?.reason && action === 'repair' && tr('Missing files'),
            !instance && action === 'resume' && tr('{0} left', [sizeGb(version!.remaining_download_gb!)]),
            !instance && action === 'prepare' && (saved ? tr('Prepare again') : tr('Model files on disk')),
            !instance && action === 'unsupported' && !gpuUnavailable(native) && tr(libraryUnavailable(entry, native) ?? ''),
            !instance && saved?.update && tr('Update available'),
        ].filter(Boolean).join(' · ');
        const diskPath = saved?.folderPath || saved?.ownGgufDir || saved?.runDataFolder || saved?.dataFolder || version?.local_files_path || '';
        return <li key={instance?.id ?? id} className="library-row" data-model={id} tabIndex={-1} data-working={!!(progress || changingDefault) || undefined}>
            <ModelLogo family={family?.family} title={title} size={38}/>
            <div className="library-row__info">
                <div className="library-row__title">
                    <strong>{title}</strong>
                    {name !== title && <span className="library-quant">{name}</span>}
                    {isTp2Active(instance) && <span className="version-tag version-tag--tp" title={tr('Tensor parallelism (TP=2)')}>TP=2</span>}
                    {pick && <span className="library-pick" title={native.catalog?.recommendation?.why}>
                        <Icon name="check" size={13}/>{tr('Recommended for this computer')}
                    </span>}
                </div>
                {detail && <span className="library-detail">{detail}</span>}
                {diskPath && <span className="library-detail library-detail--path" title={diskPath}><bdi>{diskPath}</bdi></span>}
                {instance?.status === 'ready' && !instanceReady(instance) && <span className="library-detail" role="status">{tr('Waiting for the local model to reconnect.')}</span>}
                {instance?.held && <span className="library-detail" role="status">{plainFailureText(instance.error).message}</span>}
                {instance && inUse(instance) && <span className="library-detail">{workNotice(instance)}</span>}
                {[instance?.picturesNote, instance?.unsavedNote].map(note => note && <span key={note} className="library-detail">{tr(note)}</span>)}
            </div>
            <div className="library-row__buttons">
                {instance && (instance.id !== native.defaultId || remoteChat) && instanceReady(instance) &&
                  <Btn size="sm" disabled={busy || streaming} title={streaming ? tr('Wait for this chat to finish.') : undefined} aria-busy={changingDefault || undefined} icon={changingDefault ? 'refresh' : undefined}
                       onClick={() => onInstance('instances/' + instance.id + '/default')}>{changingDefault ? tr('Working…') : tr('Use in chat')}</Btn>}
                {!instance && version && action === 'load' && onExtra && saved?.readiness?.optional?.map(extra =>
                    extra === 'vision' && !version.images ? null :
                    <Btn key={extra} size="sm" variant="ghost" disabled={busy} onClick={() => onExtra(entry, extra)}>
                        {tr(extra === 'vision' ? 'Add vision' : 'Add drafting')}
                    </Btn>)}
                {version && (instance || action === 'load') && <IconBtn name="sliders" title={tr('Configure {0}', [label])} onClick={() => onConfigure(version)} size={17}/>}
                {onBenchmark && !progress && (instance ? instanceReady(instance) : action === 'load') && <Btn icon="bench"
                    disabled={busy || !native.available || (instance ? inUse(instance) : loadBusy)}
                    aria-label={tr('Benchmark {0}', [label])} onClick={() => onBenchmark(entry)}>{tr('Benchmark')}</Btn>}
                {progress ? <Btn icon="refresh" aria-busy disabled aria-label={progress + ' · ' + label}>{progress}</Btn>
                 : instance ? <Btn disabled={busy || inUse(instance)} aria-label={tr('Unload {0}', [label])}
                    onClick={() => onInstance('instances/' + instance.id + '/unload')}>{tr('Unload')}</Btn>
                 : action === 'load' ? <Btn variant={pick ? "primary" : "secondary"} icon="play" disabled={busy || !native.available || loadBusy}
                    aria-label={tr('Load {0}', [label])} onClick={() => onLoad(entry)}>{tr('Load')}</Btn>
                 : needsEngine ? <>
                    <Btn variant="secondary" icon="play" disabled={busy || !native.available || loadBusy}
                      aria-label={tr('Load {0}', [label])}
                      onClick={() => onNeedsEngine ? onNeedsEngine(entry) : onReviewEngine ? onReviewEngine() : navigate('models', undefined, {view:'engines'})}>{tr('Load')}</Btn>
                    {version && <Btn disabled={busy} onClick={() => onConfigure(version)}>{tr('Model settings')}</Btn>}
                  </>
                 : action === 'locate' ? <Btn icon="folder" onClick={saved?.canRelink ? () => navigate('models','local-import',{relink:saved.model}) : onImport ?? onOther}>{tr(modelActionText(action))}</Btn>
                 : !version ? !native.catalog?.error && !native.error && <RetryButton retry={() => refreshNative(true)} disabled={busy}/>
                 : <Btn disabled={busy} onClick={() => onConfigure(version)}>
                    {tr(modelActionText(action))}</Btn>}
            </div>
        </li>;
    }
    return <div className="model-library" ref={root}>
        {running.length > 0 && <section>
            <h2 className="library-heading"><span className="library-live"/>{tr('Running')}</h2>
            <ul className="library-rows library-rows--live st-card">{running.map(row)}</ul>
            {activeChats}
        </section>}
        {searchable && <LibrarySearch query={query} setQuery={setQuery} matches={matches} total={total} pinned={!!running.length}/>}
        {ready.length > 0 && <section>
            <div className="library-heading">
                <h2>{tr('Downloaded')} <span>{ready.length}</span></h2>
                <span className="library-detail">{replacing.length ? <>
                  {tr('Loading will replace {0}.', [replacing.map(i => i.label).join(', ')])}
                  {loadBusy && ' ' + tr('Finish or cancel native requests before switching models.')}
                </> : tr('Ready to load')}</span>
            </div>
            <LibraryRows limit={view.ready} onMore={() => setView({...view, ready: view.ready + BATCH})} entries={ready} row={row} title={tr('Downloaded')}/>
        </section>}
        {empty && <section className="library-empty st-card">
            <StateMark icons={['download', 'layers', 'model-file']}/>
            <h2 className="h3">{tr('No models downloaded yet')}</h2>
            <p className="muted">{tr(hasCatalog ? 'Download a model or import files from this computer.' : 'No model versions are available.')}</p>
            <div className="library-empty__actions">
                {hasCatalog ? <Btn variant="primary" icon="search" onClick={onBrowse}>{tr('Browse models')}</Btn>
                    : !native.catalog?.error && <RetryButton retry={() => refreshNative(true)}/>}
                {onImport && <Btn icon="folder-plus" onClick={onImport}>{tr('Import model')}</Btn>}
            </div>
        </section>}
        <div className="library-storage">
            <Icon name="disk" size={18}/>
            <div className="library-row__info">
              <strong>{[tr('Model files'), typeof used === 'number' && tr('{0} on disk', [sizeGb(used)]),
                typeof free === 'number' && tr('{0} free', [sizeGb(free / 1e9)])].filter(Boolean).join(' · ')}</strong>
              {path && <span className="library-detail" title={path}>{path}</span>}
            </div>
            <div className="library-storage__actions">
                {!!native.installed?.models.length && <Btn data-manage size="sm" variant="ghost" onClick={onManage}>{tr('Manage models')}</Btn>}
                <Btn size="sm" variant="ghost" onClick={() => { setSettingsSection('Storage'); go('settings'); }}>{tr('Storage settings')}</Btn>
                <Btn size="sm" variant="ghost" onClick={onOther}>{tr('Other local models')}</Btn>
            </div>
        </div>
    </div>;
}

/** Keep the storage dialog off the library's render path until it is opened. */
export function ManagedVersions({ native, families, currentId, busy, onUse, onDelete }: {
    native: NativeState;
    families: CatalogModel[];
    currentId?: string;
    busy: boolean;
    onUse: (v: CatalogVersion) => void;
    onDelete: (id: string) => void;
}) {
    const [query, setQuery] = useState('');
    const [limit, setLimit] = useState(BATCH);
    const locale = localeTag();
    const versions = useMemo(() => new Map(families.flatMap(family => family.sizes.map(v =>
        [v.id, { family, v }] as const))), [families]);
    const files = useMemo(() => native.installed?.models.filter(m => !m.retired) ?? [], [native.installed]);
    const repeated = useMemo(() => duplicateCustomIds(files), [files]);
    const keys = useMemo(() => files.map(saved => {
        const item = versions.get(saved.model);
        return libraryKey({id: saved.model, saved, family: item?.family, version: item?.v}, item ? versionName(item.v) : '');
    }), [files, versions, locale]);
    const words = modelTerms(query);
    const matches = words.length ? files.filter((_, i) => matchesModel(keys[i], words)) : files;
    function row(m: InstalledModel) {
        const item = versions.get(m.model), v = item?.v, fam = item?.family;
        const loaded = native.instances.some(i => i.model === m.model && i.status === 'ready');
        const modelName = m.custom
            ? distinctName(m.display_name || (v ? versionName(v) : m.model_name ?? m.model), m.model, repeated)
            : displayModelTitle(fam?.family, fam?.title || m.model_name || m.model);
        const quantLabel = m.custom
            ? (fam ? displayModelTitle(fam.family, fam.title) : m.base_model || tr('Local'))
            : (v ? (catalogVersionLabel(v) || versionName(v)) : m.display_name || '');
        const pillParts = [
            quantLabel,
            m.diskGb ? sizeGb(m.diskGb) : (!m.ready && !m.custom ? tr('Missing files') : ''),
        ].filter(Boolean);
        const pillText = pillParts.join(' · ');
        const ariaTitle = m.custom ? modelName : [modelName, quantLabel && quantLabel !== modelName ? quantLabel : ''].filter(Boolean).join(' · ');
        const selected = currentId === m.model;
        return <li className="native-manage-row" key={m.model} tabIndex={-1} data-selected={selected || undefined}>
            <span className="native-manage-identity">
                <ModelLogo family={fam?.family} title={modelName} size={36}/>
                <span className="native-manage-name">
                    <span className="native-manage-title">
                        <strong>{modelName}</strong>
                        {loaded && <span className="version-tag version-tag--have">{tr('Loaded')}</span>}
                    </span>
                    {pillText && <span className="native-manage-pill">{pillText}</span>}
                    {(m.folderPath || m.ownGgufDir || m.runDataFolder || m.dataFolder) && <span className="library-detail library-detail--path" title={m.folderPath || m.ownGgufDir || m.runDataFolder || m.dataFolder}><bdi>{m.folderPath || m.ownGgufDir || m.runDataFolder || m.dataFolder}</bdi></span>}
                </span>
            </span>
            <span className="native-manage-actions">
                <Btn size="sm" aria-label={[tr(selected ? 'Selected' : 'Use version'), ariaTitle].join(' · ')}
                    disabled={busy || !v || selected} onClick={() => v && onUse(v)}>
                    {tr(selected ? 'Selected' : 'Use version')}
                </Btn>
                <Btn size="sm" icon="trash" variant="danger" aria-label={[tr(m.custom ? 'Remove from library' : 'Delete'), ariaTitle].join(' · ')}
                    disabled={busy} onClick={() => onDelete(m.model)}>
                    {tr(m.custom ? "Remove from library" : "Delete")}
                </Btn>
            </span>
        </li>;
    }
    if (!files.length) return <p className="small muted native-manage-empty">{tr("No downloaded models")}</p>;
    return <div className="native-manage">
        {(files.length >= 8 || query) && <LibrarySearch query={query} setQuery={next => {setLimit(BATCH); setQuery(next);}} matches={matches.length} total={files.length}/>}
        {!!matches.length && <LibraryRows limit={limit} onMore={() => setLimit(limit + BATCH)} entries={matches} row={row} title={tr('Manage models')} manage/>}
    </div>;
}
