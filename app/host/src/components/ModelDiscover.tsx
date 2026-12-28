import { profileLabel, starterPle, profileStreams } from '../lib/starter';
import { useId, useLayoutEffect, useMemo, useRef, type ReactNode } from 'react';
import { localeTag, tr } from '../lib/i18n';
import { useKept } from '../lib/kept-state';
import { gpuUnavailable, modelHardware } from '../lib/model-pick';
import { refreshNative, type NativeState } from '../lib/native';
import { discoverModelRank, displayModelTitle, type CatalogModel, type CatalogVersion } from '../lib/native-catalog';
import { quantFit, quantReadyIds, quantRecommendations, quantUnavailable } from '../lib/quant-recommendations';
import { ModelLogo } from './ModelLogo';
import { RetryButton } from './ModelFeedback';
import { distinctName, duplicateCustomIds, familyKey, matchesModel, modelTerms, versionKey } from '../lib/model-search';
import { useModelScroll } from '../lib/use-model-scroll';
import { VersionPicker, versionMemoryGb } from './VersionPicker';
import { defaultDiscoverVersion, formatGb, quantAttribution, quantGoalLabel, versionName } from '../lib/quant-picker';
import { discoverAction, transferGb, modelSuggestion } from '../lib/discover-actions';
import { instanceReady } from '../lib/no-model';
import { navigate } from '../lib/router';
import { inUse, modelActionText, type LibraryEntry } from '../lib/model-library';
import type { FitHardware } from '../lib/native-fit';
import { Btn, Icon, IconBtn, Select } from './ui';
import '../styles/model-discover.css';

type Filter = 'all' | 'fits' | 'downloaded' | 'images';
const PAGE_SIZE = 24;

/** Single-line total VRAM + System RAM needed for a version, strictly excluding PLE / Engram lookup tables. */
export function discoverMemoryGb(v: CatalogVersion): number | null {
  const direct = versionMemoryGb(v);
  if (direct != null && direct > 0) return direct;
  if (v.qwen4) {
    const q = v.qwen4;
    const vram = q.vram_need_gib ?? q.placement?.vram_gb;
    const ram = q.ram_need_gib ?? q.placement?.ram_gb;
    if (q.unified && typeof ram === 'number' && Number.isFinite(ram) && ram > 0) return ram;
    if (typeof vram === 'number' && Number.isFinite(vram) && vram > 0) return vram;
  }
  const placement = (v.hy4 ?? v.inkling ?? v.ling32 ?? v.nemochonk ?? v.glimmer ?? v.dsv41)?.placement;
  if (placement && Number.isFinite(placement.vram_gb) && Number.isFinite(placement.ram_gb) && placement.vram_gb + placement.ram_gb > 0) {
    return Math.round((placement.vram_gb + placement.ram_gb) * 10) / 10;
  }
  return null;
}

/** Fit tier from total memory needed (excluding PLE) vs total (VRAM + System RAM, or unified RAM):
 *  > 7 GB headroom => 'fits' ("Fits"), 0..7 GB headroom => 'likely' ("Likely to fit"), < 0 => 'slower' ("May run slower"). */
export function discoverFitStatus(memoryGb: number | null, hardware: FitHardware | null | undefined): 'fits' | 'likely' | 'slower' | 'unknown' {
  if (memoryGb == null || !Number.isFinite(memoryGb) || memoryGb <= 0 || !hardware) return 'unknown';
  const ram = Number(hardware.ram_gb ?? 0);
  const vram = hardware.shared ? 0 : Number(hardware.vram_gb ?? 0);
  const total = (Number.isFinite(ram) && ram > 0 ? ram : 0) + (Number.isFinite(vram) && vram > 0 ? vram : 0);
  if (total <= 0) return 'unknown';
  const margin = total - memoryGb;
  if (margin > 7) return 'fits';
  if (margin >= 0) return 'likely';
  return 'slower';
}

type DiscoverProps = {
  native: NativeState;
  families: CatalogModel[];
  pending: string;
  multiple: boolean;
  onLoad: (entry: LibraryEntry) => void;
  onUnload: (id: string) => void;
  onDownload: (version: CatalogVersion) => void;
  onConfigure: (version: CatalogVersion) => void;
  onImport?: () => void;
};

export function ModelDiscover({ native, families, pending, multiple, onLoad, onUnload, onDownload, onConfigure, onImport }: DiscoverProps) {
  const search = useRef<HTMLInputElement>(null);
  const resultsId = useId();
  const root = useModelScroll<HTMLElement>('discover');
  useLayoutEffect(() => {
    // When Browse models unmounts its own trigger, restore keyboard entry
    // after scroll restoration. Never send typing to an offscreen field.
    const input = search.current;
    if (document.activeElement !== document.body || !input) return;
    const area = root.current?.closest('.main__body')?.getBoundingClientRect();
    if (!area || input.getBoundingClientRect().top >= area.top) {
      input.focus({ preventScroll: true });
      return;
    }
    const rows = root.current?.querySelectorAll<HTMLElement>('.model-discover__row');
    Array.from(rows ?? []).find(row => {
      const box = row.getBoundingClientRect();
      return box.top >= area.top && box.bottom <= area.bottom;
    })?.focus({ preventScroll: true });
  }, [root]);
  const [query, setQuery] = useKept('models.discover.query', '');
  const [filter, setFilter] = useKept<Filter>('models.discover.filter', 'all');
  const [limit, setLimit] = useKept('models.discover.limit', PAGE_SIZE);
  const [selected, setSelected] = useKept<Record<string, string>>('models.discover.versions', {});
  const nextRow = useRef<HTMLElement>(null);
  const focusNext = useRef(false);
  useLayoutEffect(() => {
    if (focusNext.current) nextRow.current?.focus();
    focusNext.current = false;
  }, [limit]);
  function clear(resetFilter = false) {
    setQuery('');
    if (resetFilter) setFilter('all');
    setLimit(PAGE_SIZE);
    search.current?.focus();
  }
  const savedById = useMemo(() => new Map(native.installed?.models.map(m => [m.model, m])), [native.installed]);
  const repeated = useMemo(() => duplicateCustomIds(native.installed?.models ?? []), [native.installed]);
  const running = native.instances.filter(i => i.status !== 'error');
  const active = native.jobs.find(j => j.state === 'running');
  const busy = !!active || !!pending || !native.available || running.some(i => i.status !== 'ready');
  const working = running.some(inUse);

  function actions(family: CatalogModel, title: string, version: CatalogVersion, recommended: boolean, memoryFit?: ReactNode) {
    const saved = savedById.get(version.id);
    const instance = running.find(i => i.model === version.id && i.id === native.defaultId) ??
      running.find(i => i.model === version.id);
    const entry = { id: version.id, family, version, saved, instance };
    const action = discoverAction(entry, native);
    const name = title + ' · ' + distinctName(versionName(version), version.id, repeated);
    const transfer = action === 'download' || (action === 'resume' && !saved);
    const size = transferGb(version, native);
    const amount = size ? formatGb(size).replace(' GB', '\u00a0GB') : null;
    const matches = active && (active.model === version.id ||
      (!version.custom && active.family === version.sourceFamily && active.model === version.model));
    const progress = instance && (pending === 'unload:' + instance.id || instance.status === 'unloading') ? tr('Unloading…') :
      instance && pending === 'default:' + instance.id ? tr('Updating…') :
      matches && active.kind === 'install' ? tr('Downloading…') :
      (matches && active.kind === 'load') || instance?.status === 'loading' ? tr('Loading…') :
      pending === version.id ? (transfer ? tr('Checking…') : tr('Loading…')) : null;
    const label = action === 'unload' ? tr('Unload') : action === 'load' ? tr('Load') :
      action === 'resume' ? (amount ? tr('Resume · {0}', [amount]) : tr('Resume')) :
      action === 'download' ? (amount ? tr('Download · {0}', [amount]) : tr('Review download')) :
      action === 'unsupported' ? tr('Review GPU settings') : tr(modelActionText(action));
    const blocked = instance ? inUse(instance) : action === 'load' && !multiple && working;
    const status = instance?.status === 'ready' ? tr(instanceReady(instance) ? 'Running' : 'Status unavailable') : action === 'load' ? tr(version.custom ? 'Local files' : 'Downloaded') :
      instance ? null :
      saved ? tr('Needs attention') : version.files_on_disk ? tr('On disk') : null;
    return <>
      <span className="model-discover__status">{status &&
        <span><Icon name={instance ? 'activity' : action === 'load' ? 'check' : 'disk'} size={15}/>{status}</span>}
        {memoryFit}</span>
      <div className="model-discover__buttons">
        <Btn className="model-discover__action" size="sm" variant={recommended && action === 'load' ? 'primary' : 'secondary'}
          icon={progress ? 'clock' : action === 'load' ? 'play' : transfer ? 'download' : undefined}
          aria-busy={!!progress} disabled={busy || blocked}
          aria-description={blocked ? tr('Finish or cancel this model’s requests first.') : undefined}
          aria-label={[progress ?? label, name].join(' · ')}
          onClick={() => {
            if (instance) onUnload(instance.id);
            else if (action === 'load') onLoad(entry);
            else if (action === 'engine') navigate('models', undefined, {view:'engines'});
            else if (action === 'locate' && saved?.canRelink) navigate('models','local-import',{relink:saved.model});
            else if (action === 'locate' && onImport) onImport();
            else if (transfer) onDownload(version);
            else onConfigure(version);
          }}>{progress ?? label}</Btn>
      </div>
    </>;
  }
  const ready = useMemo(() => quantReadyIds(native), [native]);
  const hardware = modelHardware(native);
  const alternative = useMemo(() => {
    const option = modelSuggestion(native, families)?.alternative;
    return option && !quantUnavailable(option.version, native) && quantFit(option.version, native) === 'fits' ? option : null;
  }, [native, families]);
  // Keep the entire catalog searchable even while the list renders only the first page.
  const locale = localeTag();
  const index = useMemo(() => families.map(family => {
    const cleanTitle = displayModelTitle(family.family, family.title);
    const name = familyKey(family) + ' ' + cleanTitle;
    // A search can narrow a shortlist, but never create a new winner.
    const goals = quantRecommendations(family.sizes, native);
    const keys = family.sizes.map(v => {
      const goal = goals.get(v.id);
      return name + ' ' + (profileLabel(v, starterPle(v, native)) ?? '') + ' ' + versionKey(v, versionName(v), quantAttribution(v), quantGoalLabel(goal),
        goal === 'system' ? 'recommended' : goal ?? '', ready.has(v.id) ? 'downloaded ready' : '',
        ready.has(v.id) ? tr('Downloaded') : '', v.custom ? tr('Local files') : '');
    });
    return { family, cleanTitle, name, keys, goals };
  }), [families, locale, native, ready]);
  const terms = modelTerms(query);
  const filtered = terms.length > 0 || filter !== 'all';
  const matches = (text: string) => matchesModel(text, terms);
  const rows = index.flatMap(({family, cleanTitle, name, keys, goals}) => {
    const versions = !filtered ? family.sizes : family.sizes.filter((v, i) => {
      if (!matches(keys[i])) return false;
      if (filter === 'downloaded' && !ready.has(v.id)) return false;
      if (filter === 'images' && !v.images) return false;
      if (filter !== 'fits') return true;
      const tier = discoverFitStatus(discoverMemoryGb(v), hardware);
      return !quantUnavailable(v, native) && (tier === 'fits' || tier === 'likely' || (!profileStreams(v, starterPle(v, native)) && quantFit(v, native) === 'fits'));
    });
    // The catalog has empty placeholder families and explicit unavailable feed entries.
    if (!versions.length && !(family.available === false && filter === 'all' && matches(name))) return [];
    const pick = versions.find(v => goals.get(v.id) === 'system');
    const fallback = versions.find(v => v.id === alternative?.id);
    return [{ family, cleanTitle, versions, pick, fallback, goals }];
  }).sort((a, b) => discoverModelRank(a.family.family) - discoverModelRank(b.family.family));
  const visible = rows.slice(0, limit);
  const remaining = rows.length - visible.length;
  const noCatalog = !index.some(({ family }) => family.sizes.length || family.available === false);
  if (noCatalog) return !native.available || native.error ? null :
    <div className="model-discover__empty st-card">
      <Icon name="models" size={32}/>
      <strong role="status">{tr(native.catalog?.error ? 'Model catalog unavailable' : 'No model versions are available.')}</strong>
      <div className="library-empty__actions">
        {!native.catalog?.error && <RetryButton retry={() => refreshNative(true)} disabled={busy}/>}
        {onImport && <Btn size="sm" icon="folder-plus" onClick={onImport}>{tr('Import model')}</Btn>}
      </div>
    </div>;
  function currentVersion(family: CatalogModel, versions: CatalogVersion[], pick?: CatalogVersion) {
    const available = versions.filter(v => !quantUnavailable(v, native));
    const curatedFirst = defaultDiscoverVersion(versions, family.family, v => quantUnavailable(v, native));
    return versions.find(v => v.id === selected[family.family])
      ?? versions.find(v => running.some(i => i.model === v.id && i.id === native.defaultId))
      ?? versions.find(v => running.some(i => i.model === v.id))
      ?? (pick && ready.has(pick.id) ? pick : available.find(v => ready.has(v.id)))
      ?? curatedFirst
      ?? pick
      ?? available.find(v => v.files_on_disk)
      ?? available.find(v => v.id === alternative?.id)
      ?? available.find(v => quantFit(v, native) === 'fits')
      ?? available[0] ?? versions[0];
  }

  return <section ref={root} className="model-discover" aria-label={tr('Available models')}>
    <div className="model-discover__tools">
      <div className="model-discover__search">
        <Icon name="search" size={17}/>
        <input ref={search} type="search" className="st-input" placeholder={tr('Search models and versions')}
          aria-label={tr('Search models and versions')} aria-controls={resultsId} autoComplete="off" spellCheck={false}
          value={query} onChange={event => { setQuery(event.target.value); setLimit(PAGE_SIZE); }}
          onKeyDown={event => {
            if (event.key !== 'Escape' || !query || event.nativeEvent.isComposing || event.keyCode === 229) return;
            event.preventDefault();
            event.stopPropagation();
            clear();
          }}/>
        <div className="model-discover__search-actions">
          <span role="status" aria-atomic="true">{(filtered || rows.length > PAGE_SIZE) &&
            <><span className="sr-only">{tr('Models')} </span>{remaining ? visible.length + ' / ' : ''}{rows.length}</>}</span>
          {!!query && <IconBtn name="x" title={tr('Clear search')} size={16} onClick={() => clear()}/>}
        </div>
      </div>
      <Select<Filter> ariaLabel={tr('Filter available models')} value={filter} onChange={value => { setFilter(value); setLimit(PAGE_SIZE); }}
        options={[
          { value: 'all', label: tr('All models') },
          { value: 'fits', label: tr('Likely to fit') },
          { value: 'downloaded', label: tr('Downloaded') },
          { value: 'images', label: tr('Reads pictures') },
        ]}/>
    </div>
    {!rows.length ? <div id={resultsId} className="model-discover__empty st-card">
      <Icon name={query ? 'search' : 'sliders'} size={32}/>
      <strong>{tr(!query && filter === 'downloaded' ? 'No downloaded models' : 'No matching models')}</strong>
      {!!query && <p className="small muted">{tr('Try another search.')}</p>}
      <Btn size="sm" icon="refresh" onClick={() => clear(true)}>{tr('Clear filters')}</Btn>
    </div> : <div id={resultsId} className="model-discover__list st-card">
      <div className="model-discover__head" aria-hidden="true">
        <span>{tr('Model')}</span><span>{tr('Version')}</span>
        <span>{tr('Estimated memory')}</span><span>{tr('Status')}</span>
      </div>
      {visible.map(({ family, cleanTitle, versions, pick, goals }, index) => {
        const current = currentVersion(family, versions, pick);
        const recommended = !!pick && pick === current;
        const unavailable = family.available === false ? family.unavailable_reason || 'Not supported by this engine'
          : current && quantUnavailable(current, native);
        const runningHere = current && running.some(i => i.model === current.id);
        const memoryGb = current ? discoverMemoryGb(current) : null;
        const fitTier = !unavailable ? discoverFitStatus(memoryGb, hardware) : 'unknown';
        const fallbackFit = fitTier === 'unknown' && !unavailable && current
          ? (profileStreams(current, starterPle(current, native)) ? 'slower' : quantFit(current, native) === 'fits' ? 'fits' : quantFit(current, native) === 'ssd' ? 'slower' : 'unknown')
          : fitTier;
        const fitLabel = tr(fallbackFit === 'fits' ? 'Fits' : fallbackFit === 'likely' ? 'Likely to fit' : fallbackFit === 'slower' ? 'May run slower' : 'Fit unknown');
        const fitAttr = fallbackFit === 'slower' ? 'ssd' : fallbackFit;
        const fitText = <span className="model-discover__fit" data-fit={fitAttr}>{fitLabel}</span>;
        return <article className="model-discover__row" key={family.family} aria-label={cleanTitle} data-pick={recommended || undefined}
            tabIndex={-1} ref={index === limit - PAGE_SIZE ? nextRow : undefined}>
          <div className="model-discover__name">
            <ModelLogo family={family.family} title={cleanTitle} size={36}/>
            <div>
              <h3>{cleanTitle}</h3>
              {current && <span className="model-discover__meta">
                {versions.length === 1 ? tr('1 version') : tr('{0} versions', [versions.length])}
              </span>}
            </div>
          </div>
          {current && <VersionPicker familyId={family.family} familyTitle={cleanTitle} versions={versions} selectedId={current.id}
            native={native} hardware={hardware} downloaded={ready} goals={goals} fullVersions={family.sizes}
            duplicateIds={repeated} unavailable={v => quantUnavailable(v, native)}
            onSelect={id => {
              const next = versions.find(v => v.id === id);
              if (next && !quantUnavailable(next, native)) setSelected(previous => ({ ...previous, [family.family]: id }));
            }} onOwnGguf={onImport}/>}
          {unavailable && !runningHere && savedById.get(current.id)?.readiness?.action !== 'engine' ? <span className="model-discover__unavailable" title={tr(unavailable)}>{native.checking ? tr('Checking…') : gpuUnavailable(native) ? tr('GPU required') : tr(unavailable)}</span> : current && <>
            <div className="model-discover__memory">
              {memoryGb != null ? <span className="model-discover__estimate">
                <Icon name="memory" size={15}/>
                <span className="sr-only model-discover__memory-label">{tr('Estimated memory')} </span>{formatGb(memoryGb)}
              </span> : fitText}
            </div>
            {actions(family, cleanTitle, current, recommended, memoryGb != null ? fitText : undefined)}
          </>}
        </article>;
      })}
    </div>}
    {remaining > 0 && <div className="model-discover__more">
      <Btn size="sm" iconRight="chevron" aria-controls={resultsId} onClick={() => { focusNext.current = true; setLimit(limit + PAGE_SIZE); }}>
        {tr('Show {0} more', [Math.min(PAGE_SIZE, remaining)])}
      </Btn>
    </div>}
    {!!rows.length && !!running.length && (!multiple || working) && <p className="model-discover__notice">
      {!multiple && tr('Loading will replace {0}.', [running.map(i => i.label).join(', ')])}
      {working && ' ' + tr('You can download other models while this chat is running.')}
    </p>}
  </section>;
}
