import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { Icon } from './ui';
import { FloatingMenu } from './FloatingMenu';
import { cx } from '../lib/format';
import { versionNote, isInklingPrimary, orderInklingSizes, orderHy4Sizes, orderQwen36Sizes, type CatalogVersion } from '../lib/native-catalog';
import { nemochonkVersionLabel, nemochonkVersionBadge, nemochonkVersionHint, isNemochonkGsqrcoModel } from '../lib/nemochonk-catalog';
import { nvfp4Version } from '../lib/native-names';
import { fitOn, recommendedVersions, versionFit, versionGroups, type CacheChoice, type FitHardware, type PcPick } from '../lib/native-fit';

/** The name a version goes by in the list: the quantization, with the maker only where the quantization alone would be ambiguous. */
export function versionName(v: CatalogVersion): string {
  if (v.custom && v.displayName) return v.displayName;      // the person's own build: the name they chose
  switch (v.sourceFamily) {
    case 'swift': return `Swift ${v.model}`;
    case 'unsloth': return `Unsloth ${v.model}`;
    case 'nvfp4': return tr(nvfp4Version(v.model)?.name ?? v.model);
    case 'coder': return `Coder ${v.model}`;
    case 'ornith': return `Ornith ${v.model}`;
    case 'inkling-2-mini': return /^GSQ-RCO-/i.test(v.model) ? `GSQ-RCO ${v.model.replace(/^GSQ-RCO-/i, '')}` : v.model;
    case 'nemochonk': return nemochonkVersionLabel(v.model);
    default: return v.model;
  }
}

/** Who made a version (Details only): the family name of the quantization, a proper name in every language. */
const MAKERS: Record<string, string> = { qwen: 'GSQ-RCO', coder: 'GSQ-RCO', swift: 'Swift', unsloth: 'Unsloth', gyro: 'Gyro', nvfp4: 'NVFP4', qwen36: 'Unsloth', ornith: 'Ornith AI' };
const makerOf = (v: CatalogVersion): string | undefined => v.custom ? 'Local files' : (v.sourceFamily === 'inkling-2-mini' ? (/^UD-/i.test(v.model) ? 'Unsloth GGUF' : /^GSQ-RCO-/i.test(v.model) ? 'GSQ-RCO GGUF' : 'Strata') : v.sourceFamily === 'nemochonk' ? (isNemochonkGsqrcoModel(v.model) || /^GSQ-RCO-/i.test(v.model) ? 'ISTA-DASLab GSQ-RCO' : /^CHiPS-/i.test(v.model) ? 'Kujirachan CHiPS' : 'Strata') : v.sourceFamily === 'hy4-flash' ? (v.format === 'gguf' ? 'AngelSlim GGUF' : 'Strata (legacy)') : MAKERS[v.sourceFamily]);

const gb = (n: number) => `${Number.isInteger(n) ? n : n.toFixed(1)} GB`;
const whole = (n: number) => `${Math.round(n)} GB`;
function plainVersionHint(v: CatalogVersion): string {
  const note = versionNote(v.model);
  if (note) return note;
  if (v.custom) return 'Local files';
  const m = v.model.toUpperCase();
  if (v.sourceFamily === 'hy4-flash') {
    if (m === 'IQ2_CH') return 'Compact · 12–24 GB GPU / 64 GB RAM';
    if (m === 'IQ2_AH') return 'Balanced · 64–96 GB Mac / 24–32 GB GPU';
    if (m === 'Q4_K_M') return 'Full quality · 128 GB+ RAM / 32–96 GB GPU';
  }
  if (v.sourceFamily === 'inkling-2-mini' && /^UD-/i.test(m)) return 'Unsloth GGUF · High accuracy';
  if (v.sourceFamily === 'inkling-2-mini' && /^GSQ-RCO-/i.test(m)) return 'GSQ-RCO GGUF · Balanced speed & quality';
  if (v.sourceFamily === 'nemochonk') return nemochonkVersionHint(v.model) ?? (/^ULTRA\b/.test(m) ? 'Highest quality Strata pack' : 'Smaller memory footprint');
  if (/^SQ-128\b/.test(m)) return 'Closest to full model';
  if (/^SQ-96\b/.test(m)) return 'Balanced quality & memory';
  if (/^SQ-64\b/.test(m)) return 'Smaller memory footprint';
  if (/^SQ-20\b/.test(m)) return 'Highest quality pack';
  if (/^SQ-15\b/.test(m)) return 'Balanced quality & speed';
  if (/^SQ-10\b/.test(m)) return 'Compact & fast pack';
  if (/^(IQ1|IQ2|Q2_)/.test(m)) return 'Compact · fastest';
  if (/^(IQ3|Q3_|GSQ-RCO-IQ3)/.test(m)) return 'Balanced speed & quality';
  if (/^(IQ4|Q4_|UD-Q4)/.test(m)) return 'High accuracy';
  if (/^(Q5|Q6|Q8)/.test(m)) return 'Maximum detail';
  return '';
}

/**
 * Where the versions of the chosen base model are listed, each exactly once. At the top: the versions we recommend (the pick for this PC first; no "Recommended" tag since 11-02, the order says it) and the versions already downloaded (tagged "Downloaded"). Below, folded under "More
 * versions": all the others. A row is the name, small tags, a word only where one is needed ("may run slower" for a version that does
 * not fit in memory; a version that fits says nothing: see `versionFit`) and the size. The maker and the
 * memory it needs are behind "Show details" (open from the start in Expert mode). The other base models are not in this list: they
 * appear when picked at the top of the page.
 */
export function VersionPicker({ versions, selectedId, hardware, onSelect, onOwnGguf, downloaded, loaded, loading, showRecommended = true, moreLabel, pick, cache, details: detailsOpen = false }: {
  /** The versions of the chosen base model. */
  versions: CatalogVersion[];
  selectedId: string;
  hardware: FitHardware | null | undefined;
  onSelect: (id: string) => void;
  onOwnGguf: () => void;
  /** The versions already on this computer (ready to load): each gets a small "Downloaded" tag. */
  downloaded?: ReadonlySet<string>;
  /** The versions currently loaded and ready to serve: each gets a "Loaded" tag. */
  loaded?: ReadonlySet<string>;
  /** The versions currently loading into memory: each gets a "Loading" tag. */
  loading?: ReadonlySet<string>;
  /** False where the recommended ones are shown elsewhere (the first-run page): the menu then holds only the others. */
  showRecommended?: boolean;
  /** What the button says while the selected version is one of the recommended ones shown elsewhere. */
  moreLabel?: string;
  /** The engine's own pick for this PC (catalog.recommendation). */
  pick?: PcPick | null;
  /** The conversation context and cache format the person chose: the fit words follow them, as the This computer card does. */
  cache?: CacheChoice | null;
  /** Start with the technical detail shown (Expert mode). */
  details?: boolean;
}) {
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const [details, setDetails] = useState(detailsOpen);
  useEffect(() => setDetails(detailsOpen), [detailsOpen]);
  const selected = versions.find(v => v.id === selectedId);
  // Where the recommended ones are shown outside the menu, the menu holds only the others.
  const rows = recommendedVersions(versions, pick);
  const apart = new Set(showRecommended ? [] : rows.map(x => x.v.id));
  const recommendedIds = rows.map(x => x.v.id);
  // Inkling-2-Mini: SQ-20 first, GSQ-RCO IQ3_S second, UD-Q4_K_XL third at the top; SQ-15, SQ-10 and any custom/legacy builds folded under More versions.
  const inklingList = versions.length > 0 && versions.every(v => v.sourceFamily === 'inkling-2-mini')
    ? orderInklingSizes(versions.filter(v => !apart.has(v.id)).map(v => ({ ...v, installed: v.installed || !!downloaded?.has(v.id) })))
    : null;
  const hy4List = versions.length > 0 && versions.every(v => v.sourceFamily === 'hy4-flash')
    ? orderHy4Sizes(versions.filter(v => !apart.has(v.id)))
    : null;
  const lingList = versions.length > 0 && versions.every(v => v.sourceFamily === 'ling-3.2-air')        // Ling-3.2-Air: the one build, always at the top
    ? versions.filter(v => !apart.has(v.id))
    : null;
  const qwen4List = versions.length > 0 && versions.every(v => v.sourceFamily === 'qwen4-35b-a3b' || v.sourceFamily === 'nemochonk')        // Qwen4-35B-A3B: its three builds, Compact, Balanced, Ultra; NemoChonk-Nano-95B-A7B: Ultra then Compact (the catalog's order); all at the top
    ? versions.filter(v => !apart.has(v.id))
    : null;
  const qwen36List = versions.length > 0 && versions.every(v => v.sourceFamily === 'qwen36' || v.sourceFamily === 'ornith')
    ? orderQwen36Sizes(versions.filter(v => !apart.has(v.id)))
    : null;
  const { top, more } = inklingList
    ? (showRecommended
        ? { top: inklingList.filter(v => !v.custom && isInklingPrimary(v.model)) as CatalogVersion[], more: inklingList.filter(v => v.custom || !isInklingPrimary(v.model)) as CatalogVersion[] }
        : { top: inklingList as CatalogVersion[], more: [] as CatalogVersion[] })
    : hy4List ?? lingList ?? qwen4List
      ? { top: (hy4List ?? lingList ?? qwen4List) as CatalogVersion[], more: [] as CatalogVersion[] }
      : qwen36List
        ? { top: qwen36List as CatalogVersion[], more: [] as CatalogVersion[] }
        : versionGroups(versions, apart, downloaded, recommendedIds);
  const shown = selected && !apart.has(selected.id) ? selected : undefined;
  // The folded part opens by itself when it holds the chosen version or when there is nothing above it.
  const [moreOpen, setMoreOpen] = useState(false);
  const foldedOpen = moreOpen || !top.length || more.some(v => v.id === selectedId);

  const need = (v: CatalogVersion, technical: boolean) => {
    const size = typeof v.fit_gb === 'number' && Number.isFinite(v.fit_gb) ? v.fit_gb : fitOn(v, hardware, true, cache).memoryGb;       // the files without the lookup table: the figure the label uses
    if (technical) return tr("{0} RAM + VRAM", [gb(size)]);
    return tr("Needs {0} of memory", [whole(size)]);
  };
  const row = (v: CatalogVersion) => {
    const isLoaded = !!loaded?.has(v.id);
    const isLoading = !isLoaded && !!loading?.has(v.id);
    const on = v.id === selectedId, have = !!downloaded?.has(v.id) && !v.custom && !isLoaded && !isLoading;       // a custom build has its own "Custom" tag instead of "Downloaded": its files are the person's own
    const onDisk = !have && !isLoaded && !isLoading && !v.custom && v.files_on_disk === true;
    const rowStatus = isLoaded ? 'loaded' : isLoading ? 'loading' : have ? 'downloaded' : onDisk ? 'on-disk' : undefined;
    const state = versionFit(v, hardware, cache);
    const technical = [makerOf(v), need(v, true)].filter(Boolean).join(' · ');
    const note = versionNote(v.model);
    const hint = plainVersionHint(v);
    const sizeText = have || isLoaded || isLoading || v.custom
      ? gb(v.download_gb)
      : onDisk
        ? ((v.remaining_download_gb ?? 0) > 0 ? tr("{0} download", [gb(v.remaining_download_gb!)]) : tr("On disk"))
        : tr("{0} download", [gb(v.download_gb)]);
    const nemoBadge = v.sourceFamily === 'nemochonk' && !v.custom ? nemochonkVersionBadge(v.model) : null;
    return <button key={v.id} role="menuitemradio" aria-checked={on} data-status={rowStatus} className={cx('version-row', on && 'is-on')} onClick={() => { onSelect(v.id); setOpen(false); }}>
      <span className="version-row__check">{tr(on ? <Icon name="check" size={14}/> : null)}</span>
      <span className="version-row__body">
        <span className="version-row__title"><strong>{versionName(v)}</strong>{tr(isLoaded || isLoading || have || onDisk || v.offered === false || v.custom || nemoBadge ? <span className="version-row__tags">{tr(nemoBadge ? <span className={cx('version-tag', (nemoBadge === 'Smartest GGUF' || nemoBadge === 'Smallest GGUF') && 'version-tag--have')}>{tr(nemoBadge)}</span> : null)}{tr(v.custom ? <span className="version-tag version-tag--custom">{tr("Custom")}</span> : null)}{tr(isLoaded ? <span className="version-tag version-tag--loaded"><span className="version-tag__dot" aria-hidden="true"/>{tr("Loaded")}</span> : isLoading ? <span className="version-tag version-tag--loading"><span className="version-tag__dot" aria-hidden="true"/>{tr("Loading")}</span> : null)}{tr(have ? <span className="version-tag version-tag--have">{tr("Downloaded")}</span> : null)}{tr(onDisk ? <span className="version-tag version-tag--have">{tr("On disk")}</span> : null)}{tr(v.offered === false ? (v.sourceFamily === 'nemochonk' ? <span className="version-tag" title={v.offered_note ? tr(v.offered_note) : undefined}>{tr("Not available here yet")}</span> : <span className="version-tag">{tr("No longer offered")}</span>) : null)}{tr(have && v.update_available ? <span className="version-tag">{tr("Update available")}</span> : null)}</span> : null)}</span>
        {tr(!details && hint ? <span className="version-row__hint">{tr(hint)}</span> : null)}
        {tr(state === 'ssd' ? <span className="version-row__fit" data-fit={state}>{tr('may run slower')}</span> : null)}
        {tr(details ? <span className="version-row__tech">{technical}{tr(note ? <><br/>{note}</> : null)}</span> : null)}
      </span>
      <span className="version-row__size">{sizeText}</span>
    </button>;
  };
  // The open menu opens on the chosen version, not at the top of a long list.
  const menu = useRef<HTMLDivElement>(null);
  useEffect(() => { if (open) menu.current?.querySelector('.is-on')?.scrollIntoView({ block: 'nearest' }); }, [open]);
  const shownLoaded = !!shown && !!loaded?.has(shown.id);
  const shownLoading = !!shown && !shownLoaded && !!loading?.has(shown.id);
  return <>
    <button ref={trigger} type="button" className="version-trigger" aria-haspopup="menu" aria-expanded={open} aria-label={tr("Model version")} onClick={() => setOpen(v => !v)}>
      <strong>{shown ? versionName(shown) : tr(moreLabel ?? "Choose a version")}</strong>{tr(shown?.sourceFamily === 'nemochonk' && !shown.custom && nemochonkVersionBadge(shown.model) ? <span className={cx('version-tag', (nemochonkVersionBadge(shown.model) === 'Smartest GGUF' || nemochonkVersionBadge(shown.model) === 'Smallest GGUF') && 'version-tag--have')}>{tr(nemochonkVersionBadge(shown.model)!)}</span> : null)}{tr(shown?.custom ? <span className="version-tag version-tag--custom">{tr("Custom")}</span> : null)}{tr(shownLoaded ? <span className="version-tag version-tag--loaded"><span className="version-tag__dot" aria-hidden="true"/>{tr("Loaded")}</span> : shownLoading ? <span className="version-tag version-tag--loading"><span className="version-tag__dot" aria-hidden="true"/>{tr("Loading")}</span> : shown && !shown.custom && downloaded?.has(shown.id) ? <span className="version-tag version-tag--have">{tr("Downloaded")}</span> : shown && !shown.custom && shown.files_on_disk ? <span className="version-tag version-tag--have">{tr("On disk")}</span> : null)}
      <span className="version-trigger__need muted">{tr(shown ? need(shown, details) : '')}</span>
      <Icon name="chevron" size={14} className="version-trigger__chev"/>
    </button>
    {tr(open ? <FloatingMenu anchor={trigger.current} title={tr("Model version")} width={520} onClose={() => setOpen(false)}>
      <div className="version-menu" ref={menu}>
        {tr(top.length ? <div className="version-section" role="group" aria-label={tr("Model version")}>{tr(top.map(row))}</div> : null)}
        {tr(more.length ? <div className="version-section" role="group" aria-label={tr("More versions")}>
          {tr(top.length ? <button role="menuitem" className="version-more" aria-expanded={foldedOpen} onClick={() => setMoreOpen(!foldedOpen)}><span>{tr("More versions")} <span className="muted">{more.length}</span></span><Icon name="chevron" size={14} className={cx('version-more__chev', foldedOpen && 'is-open')}/></button> : null)}
          {tr(foldedOpen ? <div className="version-more__rows">{tr(more.map(row))}</div> : null)}
        </div> : null)}
        <div className="version-foot">
          <button role="menuitem" className="version-foot__btn" onClick={() => { setOpen(false); onOwnGguf(); }}><Icon name="folder" size={14}/>{tr("Use local model files (.strata or .gguf)…")}</button>
          <button role="menuitem" className="version-foot__btn" aria-pressed={details} onClick={() => setDetails(d => !d)}>{tr(details ? "Hide details" : "Show details")}</button>
        </div>
      </div>
    </FloatingMenu> : null)}
  </>;
}
