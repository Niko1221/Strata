import { localeTag, tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { nativeAction, refreshNative, useNative, type NativeJob, type NativeState } from '../lib/native';
import { nativeCatalogModels } from '../lib/native-catalog';
import { nativeShortName } from '../lib/native-names';
import { useLifecycle } from '../lib/store';

type Installed = NonNullable<NativeState['installed']>['models'][number];

/** Use the same identity in the storage row and its confirmation, including editions with the same quant. */
export function storageLabels(native: NativeState | null) {
  const labels = new Map<string, string>();
  for (const family of nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models)) {
    for (const variant of family.sizes) {
      const parts = [family.title, variant.edition, variant.model].filter(Boolean);
      labels.set(variant.id, variant.custom && variant.displayName ? variant.displayName : [...new Set(parts)].join(' · '));
    }
  }
  // Different local registrations may share the same user-facing name and file size.
  const seen = new Map<string, string>();
  for (const entry of native?.installed?.models ?? []) {
    const id = entry.model;
    const label = entry.display_name || labels.get(id) || entry.model_name || nativeShortName(id);
    const previous = seen.get(label);
    if (previous && previous !== id) {
      labels.set(previous, [label, previous].join(' · '));
      labels.set(id, [label, id].join(' · '));
    } else {
      seen.set(label, id);
      labels.set(id, label);
    }
  }
  return labels;
}

export function storageName(entry: Installed, labels: Map<string, string>) {
  return labels.get(entry.model) || entry.display_name || entry.model_name || nativeShortName(entry.model);
}

/** Shared bytes do not necessarily belong to this version. Never use its total size as a reclaim estimate. */
export function keepsModelFiles(entry: Installed) {
  return entry.custom || (entry.removableGb === 0 && (entry.diskGb ?? 0) > 0);
}

let sizes: { locale: string; formatter: Intl.NumberFormat } | undefined;
export function storageSize(gb?: number) {
  if (!gb || gb < 0 || !Number.isFinite(gb)) return '';
  if (gb < 0.1) return tr('Less than 0.1 GB');
  const locale = localeTag();
  if (sizes?.locale !== locale) {
    sizes = { locale, formatter: new Intl.NumberFormat(locale, { style: 'unit', unit: 'gigabyte', maximumFractionDigits: 1 }) };
  }
  return sizes.formatter.format(gb);
}

export function NativeDeleteDialog({ id, onClose, onRemoved }: {
  id: string | null;
  onClose: () => void;
  onRemoved?: () => void;
}) {
  return id ? <Removal key={id} id={id} onClose={onClose} onRemoved={onRemoved ?? onClose}/> : null;
}

function Removal({ id, onClose, onRemoved }: { id: string; onClose: () => void; onRemoved: () => void }) {
  const native = useNative();
  const lifecycle = useLifecycle();
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');
  const [jobId, setJobId] = useState('');
  const [timedOut, setTimedOut] = useState(false);
  const entry = native?.installed?.models.find(m => m.model === id);
  const [name] = useState(() => entry ? storageName(entry, storageLabels(native)) : id);
  const [keep] = useState(() => !!entry && !!keepsModelFiles(entry));
  const [location] = useState(entry?.dataFolder);
  const [config] = useState(entry?.config);
  const running = native?.instances.filter(i => i.model === id) ?? [];
  const [shownInstances] = useState(() => running.map(i => i.id));
  const job = native?.jobs.find(j => j.id === jobId);
  const pending = starting || (!!jobId && !timedOut && job?.state === 'running' && !native?.error);
  const blocked = native?.error ? tr('Couldn’t check installed models.')
    : !entry ? tr('This version is no longer downloaded.')
    : entry.config !== config || entry.dataFolder !== location || !!keepsModelFiles(entry) !== keep || running.some(i => !shownInstances.includes(i.id))
      ? tr('This model has changed. Close this dialog and review it again.')
    : native?.jobs.some(j => j.state === 'running') ? tr('A model operation is in progress.')
    : running.length && !lifecycle.allowed ? tr(lifecycle.reason) : '';

  // Reuse the shared job stream. A cancelled, expired or missing job is never a successful removal.
  useEffect(() => {
    if (!jobId) return;
    const timeout = setTimeout(() => setTimedOut(true), 300000);
    return () => clearTimeout(timeout);
  }, [jobId]);
  useEffect(() => {
    if (!jobId || !job) return;
    if (job.state === 'done') {
      setJobId('');
      onRemoved();
    } else if (job.state !== 'running') {
      setJobId('');
      setError(job.error || tr(job.state === 'cancelled' ? 'Removal cancelled.' : 'Could not remove this model.'));
    }
  }, [jobId, job, onRemoved]);

  async function remove() {
    if (starting || jobId || blocked) return;
    setStarting(true);
    setError('');
    setTimedOut(false);
    try {
      const next = await nativeAction<NativeJob>('operations', { kind: 'remove', args: { model: id } });
      if (!next?.id) throw new Error(tr('Couldn’t confirm the removal. Check Storage before trying again.'));
      setJobId(next.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setStarting(false); }
  }

  const uncertain = jobId && (!job || timedOut || native?.error) && job?.state !== 'done';
  const action = keep ? running.length ? 'Unload and remove' : 'Remove from library' : running.length ? 'Unload and delete files' : 'Delete files';
  const reclaim = storageSize(entry?.removableGb);
  return <Dialog open compact className="settings-editor" title={tr(keep ? 'Remove from library?' : 'Delete downloaded files?')}
    onClose={() => { if (!pending) onClose(); }} noClose={pending}
    actions={<>
      <Btn data-initial-focus disabled={pending} onClick={onClose}>{tr(jobId ? 'Close' : 'Keep model')}</Btn>
      {uncertain ? <Btn icon="refresh" onClick={() => void refreshNative(true)}>{tr('Check again')}</Btn>
        : <Btn variant="danger" disabled={pending || !!blocked || !!jobId} onClick={() => void remove()}>{tr(pending ? 'Working…' : action)}</Btn>}
    </>}>
    <strong className="storage-identity">{name}</strong>
    {location && <code className="storage-directory__path">{location}</code>}
    {running.length > 0 && <p className="small storage-impact"><Icon name="warning" size={17}/>{tr('Will unload {0}.', [running.map(i => i.label || name).join(', ')])}</p>}
    <p className="small muted storage-delete-note">{keep
      ? tr('Only the entry in Strata is removed. Your model files stay where they are.')
      : reclaim ? tr('This frees {0} on disk. Files used by other models stay in place.', [reclaim])
        : tr('Files for this version will be deleted from this computer. Files used by other models stay in place.')}</p>
    {pending ? <p role="status">{tr(keep ? 'Removing from Strata…' : 'Deleting downloaded files…')}</p>
      : uncertain ? <p role="alert">{tr('Couldn’t confirm the removal. Check the status again before trying to remove this model.')}</p>
      : blocked ? <p className="small muted" role="status">{blocked}</p> : null}
    {error && <ErrorNotice message={error}/>}
  </Dialog>;
}
