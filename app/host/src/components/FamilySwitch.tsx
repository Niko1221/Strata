import { ModelLogo } from './ModelLogo';
import { useRef, useState } from 'react';
import { cx } from '../lib/format';
import { tr } from '../lib/i18n';
import type { CatalogModel } from '../lib/native-catalog';
import { FloatingMenu } from './FloatingMenu';
import { Icon } from './ui';

export type FamilyModelStatus = 'loaded' | 'loading' | 'downloaded' | 'on-disk' | null;

const STATUS_CLASS: Record<Exclude<FamilyModelStatus, null>, string> = {
  loaded: 'family-status--loaded',
  loading: 'family-status--loading',
  downloaded: 'family-status--downloaded',
  'on-disk': 'family-status--on-disk',
};

const STATUS_LABEL: Record<Exclude<FamilyModelStatus, null>, string> = {
  loaded: 'Loaded',
  loading: 'Loading',
  downloaded: 'Downloaded',
  'on-disk': 'On disk',
};

export function familyStatus(
  family: Pick<CatalogModel, 'sizes'>,
  state: { downloaded?: ReadonlySet<string>; loaded?: ReadonlySet<string>; loading?: ReadonlySet<string> },
): FamilyModelStatus {
  if (family.sizes.some(s => state.loaded?.has(s.id))) return 'loaded';
  if (family.sizes.some(s => state.loading?.has(s.id))) return 'loading';
  if (family.sizes.some(s => state.downloaded?.has(s.id))) return 'downloaded';
  if (family.sizes.some(s => s.files_on_disk === true)) return 'on-disk';
  return null;
}

function FamilyStatusTag({ status }: { status: FamilyModelStatus }) {
  if (!status) return null;
  return (
    <span className={cx('family-status', STATUS_CLASS[status])}>
      <span className="family-status__dot" aria-hidden="true"/>
      {tr(STATUS_LABEL[status])}
    </span>
  );
}

/**
 * The model family in the Models navbar: its icon, its name and a chevron. Opening it lists the families of the catalog (Qwen3.8-Flash-Next,
 * Qwen3.6-35B-A3B, and future ones) to switch between. One family still shows as the same control, so the page looks the same as families arrive.
 */
export function FamilySwitch({ families, selected, downloaded, loaded, loading, onPick }: {
  families: CatalogModel[];
  selected?: string;
  downloaded?: ReadonlySet<string>;
  loaded?: ReadonlySet<string>;
  loading?: ReadonlySet<string>;
  onPick: (family: CatalogModel) => void;
}) {
  const shown = families.filter(f => f.sizes.length);
  const missing = families.filter(f => !f.sizes.length && f.available === false);      // a model of the update feed this engine does not run: said, never offered
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  if (!shown.length) return null;
  const current = shown.find(f => f.family === selected) ?? shown[0];
  const currentStatus = familyStatus(current, { downloaded, loaded, loading });
  return <>
    <button ref={trigger} type="button" className="family-trigger" data-status={currentStatus ?? undefined} aria-haspopup="menu" aria-expanded={open} aria-label={tr("Model family")} onClick={() => setOpen(v => !v)}>
      <ModelLogo family={current.family} title={current.title} size={24}/><strong className="family-trigger__title">{tr(current.title)}</strong><span className="family-trigger__tail"><FamilyStatusTag status={currentStatus}/><Icon name="chevron" size={16} className="family-trigger__chev"/></span>
    </button>
    {tr(open ? <FloatingMenu anchor={trigger.current} title={tr("Model family")} width={380} onClose={() => setOpen(false)}>
      <FamilyMenuList shown={shown} missing={missing} current={current} downloaded={downloaded} loaded={loaded} loading={loading} onPick={f => { setOpen(false); if (f.family !== current.family) onPick(f); }}/>
    </FloatingMenu> : null)}
  </>;
}

/** The rows of the family menu: the families to pick, then (as notes, not choices) the models of the update feed this engine cannot use, each with the plain reason. */
export function FamilyMenuList({ shown, missing, current, downloaded, loaded, loading, onPick }: {
  shown: CatalogModel[];
  missing: CatalogModel[];
  current: CatalogModel;
  downloaded?: ReadonlySet<string>;
  loaded?: ReadonlySet<string>;
  loading?: ReadonlySet<string>;
  onPick: (family: CatalogModel) => void;
}) {
  return (
    <div className="family-menu">
      {shown.map(f => {
        const status = familyStatus(f, { downloaded, loaded, loading });
        const isCurrent = f.family === current.family;
        return <button key={f.family} type="button" role="menuitemradio" aria-checked={isCurrent} className="family-menu__item" data-status={status ?? undefined} onClick={() => onPick(f)}>
          <ModelLogo family={f.family} title={f.title} size={24}/><span className="family-menu__copy"><strong>{tr(f.title)}</strong>{f.experimental ? <small>{tr("Experimental")}</small> : null}{f.available === false && f.unavailable_reason ? <small>{f.unavailable_reason}</small> : null}</span>
          {status || isCurrent ? <span className="family-menu__meta"><FamilyStatusTag status={status}/>{isCurrent ? <Icon name="check" size={16} className="family-menu__check"/> : null}</span> : null}
        </button>;
      })}
      {missing.map(f => <div key={f.family} className="family-menu__item" role="note" aria-disabled="true"><ModelLogo family={f.family} title={f.title} size={24}/><span className="family-menu__copy"><strong>{f.title}</strong><small>{f.unavailable_reason}</small></span></div>)}
    </div>
  );
}
