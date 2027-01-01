import { profileMemory, profileTable, profileLabel, profileTransferGb, starterPle } from '../lib/starter';
import { Fragment, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { tr } from '../lib/i18n';
import { distinctName, duplicateCustomIds, matchesModel, modelTerms, versionKey, versionSource } from '../lib/model-search';
import { nemochonkVersionBadge, nemochonkVersionHint } from '../lib/nemochonk-catalog';
import { curatedTopPicks, formatGb, groupedVersions, matchRanges, quantAttribution, quantCode, quantGoalLabel, quantShortlist, versionName } from '../lib/quant-picker';
import { quantFit, type QuantGoal } from '../lib/quant-recommendations';
import type { NativeState } from '../lib/native';
import { hy4VersionBadge, hy4VersionHint, versionNote, type CatalogVersion } from '../lib/native-catalog';
import { discoverFitStatus, discoverMemoryGb, versionMemoryGb, type CacheChoice, type FitHardware } from '../lib/native-fit';
import { cx } from '../lib/format';
import { Icon, IconBtn } from './ui';
import { FloatingMenu } from './FloatingMenu';
import '../styles/model-version-picker.css';

export { versionName, versionMemoryGb, quantGoalLabel };

const amount = (n: number) => formatGb(n).replace(' GB', '\u00a0GB');
export function qwenMemoryText(v: CatalogVersion, ple?: string, hardware?: FitHardware | null) {
  const budget = profileMemory(v, ple);
  if (!budget || v.qwen4?.mode === 'drive' || v.qwen4?.mode === 'short') return null;
  if (v.qwen4?.mode === 'unified') return [tr('Estimated shared memory · {0}', [amount(budget.ram)])];
  const card = v.qwen4?.mode === 'hybrid' ? Math.min(hardware?.vram_gb ?? budget.gpu, budget.gpu) : budget.gpu;
  return [tr('{0} GB VRAM', [formatGb(card).replace(' GB', '')]), tr('{0} RAM', [amount(budget.ram)])];
}

function resolvedFitTier(v: CatalogVersion, hardware?: FitHardware | null, fit?: string | null): 'fits' | 'likely' | 'slower' | 'unknown' {
  const memGb = discoverMemoryGb(v);
  const tier = discoverFitStatus(memGb, hardware);
  if (tier !== 'unknown') return tier;
  if (fit === 'fits') return 'fits';
  if (fit === 'ssd') return 'slower';
  return 'unknown';
}

function fitTierWord(tier: 'fits' | 'likely' | 'slower' | 'unknown'): string {
  if (tier === 'fits') return tr('Fits');
  if (tier === 'likely') return tr('Likely to fit');
  if (tier === 'slower') return tr('May run slower');
  return tr('Fit unknown');
}

export function versionSummaryText(v: CatalogVersion, ple?: string, hardware?: FitHardware | null, fit?: string | null): string {
  const memGb = discoverMemoryGb(v);
  const tier = resolvedFitTier(v, hardware, fit);
  if (memGb != null && memGb > 0) {
    return tier !== 'unknown'
      ? [amount(memGb), fitTierWord(tier)].join(' · ')
      : [tr('Estimated memory'), amount(memGb)].join(' · ');
  }
  if (v.qwen4) {
    const qText = qwenMemoryText(v, ple, hardware)?.join(' · ');
    if (qText) return qText;
  }
  return fitTierWord(tier);
}

function memory(v: CatalogVersion, ple?: string, hardware?: FitHardware | null, fit?: string | null) {
  return versionSummaryText(v, ple, hardware, fit);
}

function highlight(text: string, words: string[]) {
  const ranges = matchRanges(text, words);
  if (!ranges.length) return text;
  let end = 0;
  return <>{ranges.map(([a, b], i) => {
    if (b <= end) return null;
    const before = text.slice(end, a), start = Math.max(end, a);
    end = b;
    return <Fragment key={i}>{before}<mark>{text.slice(start, b)}</mark></Fragment>;
  })}{text.slice(end)}</>;
}

type PickerProps = {
  versions: CatalogVersion[];
  fullVersions?: readonly CatalogVersion[];
  duplicateIds?: ReadonlySet<string>;
  familyId?: string;
  familyTitle?: string;
  selectedId: string;
  selectedPle?: string;
  onSelect: (id: string) => void;
  onOwnGguf?: () => void;
  native?: NativeState | null;
  hardware: FitHardware | null | undefined;
  cache?: CacheChoice | null;
  downloaded?: ReadonlySet<string>;
  loaded?: ReadonlySet<string>;
  loading?: ReadonlySet<string>;
  goals?: ReadonlyMap<string, QuantGoal>;
  unavailable?: (v: CatalogVersion) => string | null;
  showRecommended?: boolean;
  moreLabel?: string;
  details?: boolean;
};

function VersionStatusTag({ id, custom, filesOnDisk, loaded, loading, downloaded }: {
  id: string;
  custom?: boolean;
  filesOnDisk?: boolean;
  loaded?: ReadonlySet<string>;
  loading?: ReadonlySet<string>;
  downloaded?: ReadonlySet<string>;
}) {
  if (loaded?.has(id)) return <span className="version-tag version-tag--loaded"><span className="version-tag__dot" aria-hidden="true"/>{tr('Loaded')}</span>;
  if (loading?.has(id)) return <span className="version-tag version-tag--loading"><span className="version-tag__dot" aria-hidden="true"/>{tr('Loading')}</span>;
  if (custom) return <span className="version-tag version-tag--have">{tr('Custom')}</span>;
  if (downloaded?.has(id)) return <span className="version-tag version-tag--have">{tr('Downloaded')}</span>;
  if (filesOnDisk) return <span className="version-tag version-tag--have">{tr('On disk')}</span>;
  return null;
}

export function VersionPicker(props: PickerProps) {
  const { versions, selectedId, familyTitle, downloaded, loaded, loading, fullVersions = versions, duplicateIds, moreLabel, details = false } = props;
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const initialQuery = useRef('');
  const repeated = useMemo(() => duplicateIds ?? duplicateCustomIds(fullVersions), [duplicateIds, fullVersions]);
  const [expanded, setExpanded] = useState(details);
  useEffect(() => setExpanded(details), [details]);
  const selected = versions.find(v => v.id === selectedId);
  const ple = selected && (props.selectedPle ?? props.native?.installed?.models.find(s => s.model === selected.id)?.q4Ple ?? starterPle(selected, props.native));
  const table = selected && profileTable(selected, ple);
  const label = selected ? distinctName(profileLabel(selected, ple) ?? versionName(selected), selected.id, repeated) : tr(moreLabel ?? 'Choose a version');
  const title = [tr('Model version'), familyTitle, table && selected ? [versionName(selected),table].join(' · ') : label].filter(Boolean).join(' · ');
  function show(query = '') {
    initialQuery.current = query;
    setOpen(true);
  }

  return <>
    <button ref={trigger} type="button" className="version-trigger" title={label}
      aria-haspopup="dialog" aria-expanded={open} aria-label={title} onClick={() => open ? setOpen(false) : show()}
      onKeyDown={e => {
        if (e.nativeEvent.isComposing || e.keyCode === 229 || e.altKey || e.ctrlKey || e.metaKey) return;
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); show(); }
        else if (versions.length > 1 && e.key.length === 1 && e.key.trim()) { e.preventDefault(); show(e.key); }
      }}>
      <strong dir="auto">{label}</strong>
      {selected && <>
        <VersionStatusTag id={selected.id} custom={selected.custom} filesOnDisk={selected.files_on_disk} loaded={loaded} loading={loading} downloaded={downloaded}/>
        <span className="version-trigger__need muted">{memory(selected, ple, props.hardware, selected.qwen4 && quantFit(selected, props.native, props.cache, props.hardware))}</span>
      </>}
      <Icon name="chevron" size={14} className="version-trigger__chev"/>
    </button>
    {open && <FloatingMenu dialog anchor={trigger.current} width={552} title={tr('Model version')} onClose={() => setOpen(false)}>
      <VersionChoices {...props} key={familyTitle} initialQuery={initialQuery.current} repeated={repeated}
        expanded={expanded} toggle={() => setExpanded(d => !d)} close={() => setOpen(false)}/>
    </FloatingMenu>}
  </>;
}

type ChoicesProps = PickerProps & {
  initialQuery: string;
  repeated: ReadonlySet<string>;
  expanded: boolean;
  toggle: () => void;
  close: () => void;
};

const goalIcon = { system: 'computer', speed: 'bolt', quality: 'layers' } as const;
const groupLabel = (name: string) => name === 'Local files' ? tr(name) : name;
const versionButtons = '.version-row:enabled, .version-group, .version-all, .version-reset';

/** Sleek circular rank medals (1, 2, 3) with clear visual hierarchy for curated top quant picks. */
function RankIcon({ rank }: { rank: 1 | 2 | 3 }) {
  return <span className="version-rank-badge" data-rank={rank} aria-hidden="true">
    {rank}
  </span>;
}

/** The menu mounts only while open. Recommendation membership comes from the
 * complete family. Typing or entering a group only changes the visible set. */
function VersionChoices({ versions, familyId, selectedId, selectedPle, native, hardware, cache, onSelect, downloaded, loaded, loading,
  repeated, goals, showRecommended = true, unavailable = () => null, initialQuery, expanded, toggle, close }: ChoicesProps) {
  const [query, setQuery] = useState(initialQuery);
  const [section, setSection] = useState<string | null>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const returnGroup = useRef<string | null>(null);
  const browseScroll = useRef(0);
  const searchScroll = useRef(0);
  const id = useId();
  const words = modelTerms(query);
  const searching = words.length > 0;
  const searchable = versions.length > 1 || !!query;
  const saved = new Map(native?.installed?.models.map(m => [m.model, m]));
  const jobs = native?.jobs.filter(j => j.state === 'running') ?? [];
  const instances = native?.instances.filter(i => i.status !== 'error') ?? [];

  const entries = versions.map(v => {
    const reason = unavailable(v);
    const ready = !!downloaded?.has(v.id);
    const goal = reason ? undefined : goals?.get(v.id);
    const attribution = quantAttribution(v);
    const instance = instances.find(i => i.model === v.id);
    const job = jobs.find(j => j.model === v.id || (j.family === v.sourceFamily && j.model === v.model && !v.custom));
    const progress = job?.kind === 'install' ? tr('Downloading…') : job?.kind === 'load' || instance?.status === 'loading' ? tr('Loading…')
      : instance?.status === 'unloading' ? tr('Unloading…') : instance?.status === 'ready' ? tr('Running') : '';
    const isLoaded = !!loaded?.has(v.id) || instance?.status === 'ready';
    const isLoading = !isLoaded && (!!loading?.has(v.id) || instance?.status === 'loading' || job?.kind === 'load');
    return { v, reason, ready, goal, attribution, progress, isLoaded, isLoading };
  });
  type Entry = typeof entries[number];
  const curated = showRecommended ? curatedTopPicks(entries, familyId) : [];
  const rankById = new Map(curated.map(c => [c.row.v.id, c.rank]));
  const curatedRows = curated.map(c => c.row);
  const selectedReady = entries.find(row => row.v.id === selectedId && row.ready && !row.reason);
  const shortlist = showRecommended
    ? (curatedRows.length
      ? [...curatedRows, ...(selectedReady && !curatedRows.includes(selectedReady) ? [selectedReady] : [])]
      : quantShortlist(entries, selectedId))
    : [];
  const filtered = !searching ? entries : entries.filter(({ v, ready, goal, attribution, progress }) =>
    matchesModel(versionKey(v, versionName(v), profileLabel(v, starterPle(v, native)) ?? '', attribution, quantGoalLabel(goal), goal === 'system' ? 'recommended' : goal ?? '', progress,
      ready ? 'downloaded ready' : '', ready ? tr('Downloaded') : '', v.custom ? tr('Local files') : ''), words));
  const groups = groupedVersions(filtered, words);
  const group = section && groups.find(([name]) => name === section);
  const browsing = !searching && section === null && (groups.length > 1 || (curatedRows.length > 0 && entries.length > curatedRows.length)) && entries.length > 3;
  const visible = !searching && group ? [group] : groups;
  const pinned = entries.filter(row => row.progress && row.v.id !== selectedId && (searching
    ? !filtered.includes(row) : browsing ? !shortlist.includes(row) : group && !group[1].includes(row)));

  useLayoutEffect(() => {
    const input = search.current;
    const target = input ?? menu.current?.querySelector<HTMLButtonElement>('button:enabled');
    target?.focus({ preventScroll: true });
    if (input) input.setSelectionRange(input.value.length, input.value.length);
  }, []);

  useLayoutEffect(() => {
    if (!list.current) return;
    if (section !== null) {
      const row = list.current.querySelector<HTMLButtonElement>('.version-row:enabled');
      (row ?? menu.current?.querySelector<HTMLButtonElement>('.version-back'))?.focus({ preventScroll: true });
      row?.scrollIntoView({ block: 'nearest', behavior: 'instant' });
    } else if (returnGroup.current !== null) {
      list.current.scrollTop = browseScroll.current;
      const buttons = list.current.querySelectorAll<HTMLButtonElement>('.version-group, .version-all');
      ([...buttons].find(b => b.dataset.group === returnGroup.current) ?? search.current)?.focus({ preventScroll: true });
      returnGroup.current = null;
    }
  }, [section]);

  useLayoutEffect(() => {
    // Restore after React expands the results again, otherwise a short list
    // clamps the previous scroll position to zero.
    if (list.current) list.current.scrollTop = query ? 0 : searchScroll.current;
  }, [query]);
  function updateSearch(value: string) {
    if (!query) searchScroll.current = list.current?.scrollTop ?? 0;
    setQuery(value);
  }
  function clearSearch() {
    updateSearch('');
    search.current?.focus({ preventScroll: true });
  }
  function choose(v: CatalogVersion) {
    if (unavailable(v)) return;
    onSelect(v.id);
    close();
  }
  function enterGroup(name: string) {
    browseScroll.current = list.current?.scrollTop ?? 0;
    setSection(name);
    if (list.current) list.current.scrollTop = 0;
  }
  function back() {
    returnGroup.current = section;
    setSection(null);
  }
  function keys(e: KeyboardEvent<HTMLDivElement>) {
    if (e.nativeEvent.isComposing || e.keyCode === 229) { e.stopPropagation(); return; }
    if (e.altKey || e.metaKey || e.ctrlKey) return;
    const key = e.key;
    const fromInput = e.target === search.current;
    if (key === 'Escape') {
      e.preventDefault(); e.stopPropagation();
      if (query) clearSearch();
      else if (section !== null) back();
      else close();
    } else if (key === 'Tab') {
      const targets = [...e.currentTarget.querySelectorAll<HTMLElement>('input, button:enabled:not([tabindex="-1"])')];
      const first = targets[0], last = targets.at(-1);
      const next = e.shiftKey ? last : first;
      if (next && (e.target === (e.shiftKey ? first : last) || !targets.includes(e.target as HTMLElement))) {
        e.preventDefault(); next.focus();
      }
    } else if (fromInput && key === 'Enter') {
      e.preventDefault(); e.stopPropagation();
      const rows = list.current!.querySelectorAll<HTMLButtonElement>('.version-row:enabled');
      if (searching && rows.length === 1) rows[0].click();
      else list.current!.querySelector<HTMLButtonElement>(versionButtons)?.focus();
    } else if (key === 'ArrowUp' || key === 'ArrowDown' || (!fromInput && (key === 'Home' || key === 'End'))) {
      e.preventDefault(); e.stopPropagation();
      const buttons = [...list.current!.querySelectorAll<HTMLButtonElement>(versionButtons)];
      const current = buttons.indexOf(e.target as HTMLButtonElement);
      const upward = key === 'ArrowUp';
      const index = key === 'Home' ? 0 : key === 'End' ? buttons.length - 1
        : current < 0 ? upward ? buttons.length - 1 : 0 : current + (upward ? -1 : 1);
      (buttons[index] ?? search.current)?.focus();
    } else if (!fromInput && search.current && key.length === 1 && key.trim()) {
      e.preventDefault(); e.stopPropagation();
      search.current.focus();
      updateSearch(query + key);
    }
  }

  function row(entry: Entry, priority = false, groupedReason?: string) {
    const { v, ready, goal, attribution, progress, reason, isLoaded, isLoading } = entry;
    const selected = v.id === selectedId;
    const rank = !searching && section === null ? rankById.get(v.id) : undefined;
    const have = ready && !v.custom;
    const local = saved.get(v.id);
    const onDisk = v.files_on_disk && !ready;
    const ple = selected && selectedPle ? selectedPle : local?.q4Ple ?? starterPle(v, native);
    const size = profileTransferGb(v, ple);
    const price = reason ? '' : progress || (local && !ready ? tr('Needs attention')
      : v.custom ? tr('Local files') : have ? tr('Downloaded')
      : onDisk && v.remaining_download_gb === 0 ? tr('On disk')
      : !size || (onDisk && v.remaining_download_gb == null) ? tr('Check download')
      : tr(onDisk ? 'Resume · {0}' : 'Download · {0}', [amount(size)]));
    const fit = reason ? null : quantFit(v, native, cache, hardware);
    const tier = reason ? null : resolvedFitTier(v, hardware, fit);
    const memGb = discoverMemoryGb(v);
    const fitSummary = !reason && tier
      ? (memGb != null && memGb > 0
        ? [amount(memGb), fitTierWord(tier)].join(' · ')
        : fitTierWord(tier))
      : null;
    const goalLabel = quantGoalLabel(goal);
    const name = distinctName(priority || rank ? versionName(v) : quantCode(v), v.id, repeated);
    const hint = goal === 'system' ? (tier === 'fits' || fit === 'fits' ? tr('Likely to fit') : '') : goal === 'speed' ? tr('Lower precision') :
      goal === 'quality' ? tr('Higher precision') : '';
    const table = profileTable(v, ple);
    const subtitle = rank ? [attribution, table] : priority && goal ? [name, table, hint] : [attribution, table, goalLabel];
    const disk = local?.diskGb ?? (local?.diskBytes ? local.diskBytes / 1e9 : null);
    const note = expanded && !v.custom ? (v.sourceFamily === 'nemochonk' ? nemochonkVersionHint(v.model)
      : versionNote(v.model, v.sourceFamily) || (v.sourceFamily === 'hy4-flash' ? hy4VersionHint(v.model) : '')) : '';
    const badge = v.custom ? null : v.sourceFamily === 'nemochonk' ? nemochonkVersionBadge(v.model)
      : v.sourceFamily === 'hy4-flash' ? hy4VersionBadge(v.model) : null;
    const tech = expanded && [...new Set([v.format, groupLabel(versionSource(v)), v.id].filter(Boolean))].join(' · ');
    const cacheNote = expanded && cache ? [tr('Conversation context'), cache.context, cache.kv, cache.drafter].filter(Boolean).join(' · ') : '';
    const diskPath = local?.folderPath || local?.ownGgufDir || local?.runDataFolder || local?.dataFolder || v.local_files_path || '';
    const rowStatus = isLoaded ? 'loaded' : isLoading ? 'loading' : undefined;
    return <button key={v.id} type="button" className={cx('version-row', selected && 'is-on')}
      data-id={v.id} data-goal={goal} data-rank={rank} data-status={rowStatus} title={diskPath || undefined} aria-pressed={selected} disabled={!!reason} aria-disabled={!!reason}
      aria-describedby={groupedReason} onClick={() => choose(v)}>
      <span className="version-row__lead">{rank ? <RankIcon rank={rank}/> : priority ? <Icon name={goal ? goalIcon[goal] : ready ? 'disk' : 'layers'} size={17}/> : null}</span>
      <span className="version-row__body">
        <span className="version-row__title">
          <strong dir="auto">{highlight(rank ? name : priority && goal ? goalLabel : name, words)}</strong>
          {rank === 1 && <span className="version-tag version-tag--pick">{tr('Top pick')}</span>}
          {isLoaded ? <span className="version-tag version-tag--loaded"><span className="version-tag__dot" aria-hidden="true"/>{tr('Loaded')}</span>
            : isLoading ? <span className="version-tag version-tag--loading"><span className="version-tag__dot" aria-hidden="true"/>{tr('Loading')}</span> : null}
        </span>
        {subtitle.some(Boolean) && <span className="version-row__hint">{highlight(subtitle.filter(Boolean).join(' · '), words)}</span>}
        {badge && <span className="version-tag">{tr(badge)}</span>}
        {reason && !groupedReason && <span className="version-row__fit" data-fit="no">{tr(reason)}</span>}
        {fitSummary && <span className="version-row__fit" data-fit={tier === 'slower' ? 'ssd' : tier ?? undefined}>{fitSummary}</span>}
        {v.offered === false && !reason && (v.sourceFamily === 'nemochonk' ? <span className="version-tag" title={v.offered_note ? tr(v.offered_note) : undefined}>{tr("Not available here yet")}</span> : <span className="version-tag">{tr("No longer offered")}</span>)}
        {have && v.update_available && <span className="version-tag">{tr("Update available")}</span>}
        {expanded && <span className="version-row__tech">
          {disk && disk > 0 ? <span>{tr('On disk') + ' · ' + amount(disk)}</span> : null}
          {diskPath ? <span title={diskPath}><bdi>{diskPath}</bdi></span> : null}
          {goal && <span>{goal === 'speed' ? tr('Catalog speed pick for GSQ-RCO. Speed varies by device.')
            : goal === 'quality' ? tr('Higher precision within this group uses more memory.')
            : tr('Recommended for this computer')}</span>}
          {cacheNote && <span>{cacheNote}</span>}
          {note && <span>{tr(note)}</span>}
          {v.credit ? <span>{tr(v.credit)}</span> : null}
          <bdi>{highlight(tech || '', words)}</bdi>
        </span>}
      </span>
      {price && <span className="version-row__size" data-ready={ready || !!progress}>{price}</span>}
      <span className="version-row__check">{selected && <Icon name="check" size={15}/>}</span>
    </button>;
  }

  return <div className="version-menu" ref={menu} onKeyDown={keys}>
    <div className="version-head">
      {searchable ? <div className="version-search">
        <Icon name="search" size={16}/>
        <input ref={search} type="search" className="st-input st-input--bare" autoComplete="off" spellCheck={false}
          aria-label={tr('Search versions')} placeholder={tr('Search versions')} value={query} aria-controls={id}
          onChange={event => updateSearch(event.target.value)}/>
        {searching && <span role="status">{filtered.length} / {entries.length}</span>}
        {query && <IconBtn name="x" title={tr('Clear search')} onClick={clearSearch} size={15}/>}
      </div> : <strong>{tr('Model version')}</strong>}
      <button type="button" className="version-detail" aria-pressed={expanded} onClick={toggle}>
        <Icon name="sliders" size={15}/>{tr('Details')}
      </button>
    </div>
    {!searching && section !== null && <div className="version-path">
      <button type="button" className="version-back" onClick={back}><Icon name="chevron" size={14}/>{tr('Back')}</button>
      <strong>{section ? groupLabel(section) : tr('All versions')} · {group ? group[1].length : entries.length}</strong>
    </div>}
    <div className="version-list" ref={list} id={id}>
      {pinned.map(entry => <div key={entry.v.id} className="version-progress">
        <Icon name="activity" size={14}/>{versionName(entry.v)} · {entry.progress}
      </div>)}
      {!filtered.length ? <div role="status" className="version-empty">
        <strong>{tr('No matching versions')}</strong>
        <span>{tr('Try a group or a shorter quant name.')}</span>
        <button type="button" className="version-reset" onClick={clearSearch}>{tr('Clear search')}</button>
      </div> : browsing ? <>
        {!!shortlist.length && <div className="version-shortlist">{shortlist.map(entry => row(entry, true))}</div>}
        <div className="version-section__title">{tr('Browse by group')}
          <button type="button" className="version-all" data-group="" onClick={() => enterGroup('')}>
            {tr('All {0} versions', [entries.length])}<Icon name="chevron" size={13}/>
          </button>
        </div>
        {groups.map(([name, rows]) => {
          const count = rows.filter(r => r.ready).length;
          return <button type="button" className="version-group" data-group={name} onClick={() => enterGroup(name)} key={name}>
            <strong>{groupLabel(name)}</strong>
            <span>{count ? tr('{0} of {1} downloaded', [count, rows.length]) : rows.length}</span>
            <Icon name="chevron" size={14}/>
          </button>;
        })}
      </> : visible.map(([name, rows], index) => {
        const reason = rows[0].reason;
        const shared = reason && rows.length > 1 && rows.every(r => r.reason === reason) ? id + '-reason-' + index : undefined;
        return <div role="group" key={name} aria-label={groupLabel(name)} className="version-section">
          {(!group || searching) && <div className="version-section__title">
            <span>{highlight(groupLabel(name), words)}</span><span>{rows.length}</span>
          </div>}
          {shared && <div className="version-warning" id={shared}>{tr(reason)}</div>}
          {rows.map(entry => row(entry, false, shared))}
        </div>;
      })}
    </div>
  </div>;
}
