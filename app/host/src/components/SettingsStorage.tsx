import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Btn, Dialog, Empty, ErrorNotice, Field, Icon } from './ui';
import { changeModelDirectory, getState, lifecycleStatus, useLifecycle, removeVariant, runtimeModelAction, unloadModel, useStore } from '../lib/store';
import { pickerGroups, pickerVersionState } from '../lib/model-picker';
import { installedListPending, refreshNative, useNative, type NativeState } from '../lib/native';
import { isActive, useDownloads } from '../lib/files';
import type { ModelVariant } from '../lib/types';
import { useSettingsDraft } from '../lib/settings-drafts';
import { ModelsLoading, ModelsReadError } from './ModelFeedback';
import { keepsModelFiles, NativeDeleteDialog, storageLabels, storageName, storageSize } from './NativeDelete';
import { ModelsFolderCard } from './ModelsFolderDialog';
import { ViewDownloadsButton } from './ViewDownloadsButton';
import '../styles/settings-storage.css';

function variantName(v: ModelVariant) {
    return [v.local ? v.name : v.family, v.quant].filter(Boolean).join(' · ');
}

function FolderSettings({ native }: { native: NativeState | null }) {
    const library = useStore(s => s.library);
    const runtime = useStore(s => s.runtime);
    const imageDownload = useStore(s => !!s.imageModels?.variants.some(v => v.state === 'downloading'));
    const modelsDirNotice = useStore(s => s.setup?.app.modelsDirNotice);
    const lifecycle = useLifecycle();
    const downloads = useDownloads();
    const [editing, setEditing] = useState(false), [directory, setDirectory] = useState('');
    const [pending, setPending] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState('');
    const currentDirectory = library?.disk.modelsDir ?? '';
    const changing = editing && directory.trim() !== currentDirectory;
    const discard = useSettingsDraft(changing, pending, !!error);
    const [unload, setUnload] = useState<{ native: string[]; runtime: string[]; labels: string[] } | null>(null);
    const job = native?.jobs.find(j => j.state === 'running' && j.kind !== 'models-move');
    const transfer = job?.kind === 'install' || downloads.items.some(isActive);
    const loading = library?.variants.some(v => v.state === 'loading' || v.state === 'unloading');
    const reason = transfer ? tr('Finish or stop the download to change the folder.')
        : imageDownload || library?.downloads.active ? tr('Finish the model download before changing folders.')
        : job ? tr('Wait for this operation to finish. {0}', [job.summary])
        : loading ? tr('A model operation is in progress.')
        : native?.error ? tr('Couldn’t check installed models.') : '';
    const blocker = reason && <div className="storage-blocker small muted"><span>{reason}</span>{transfer && <ViewDownloadsButton/>}</div>;
    if (native?.available && native.downloadDirectory && !editing) {
        return <ModelsFolderCard blocker={blocker}/>;
    }

    const blocked = reason || (!lifecycle.allowed ? tr(lifecycle.reason) : '');
    const expected = {
        native: native?.instances.map(i => i.id) ?? [],
        runtime: runtime?.instances.map(i => i.id) ?? [],
        labels: [
            ...native?.instances.map(i => i.label || i.model) ?? [],
            ...runtime?.instances.map(i => i.name || i.variantId) ?? [],
        ],
    };
    if (!expected.runtime.length && library?.loaded) expected.labels.push(library.loaded);
    const instancesChanged = unload && (unload.native.length !== expected.native.length || unload.runtime.length !== expected.runtime.length
        || unload.native.some(id => !expected.native.includes(id)) || unload.runtime.some(id => !expected.runtime.includes(id)));

    async function saveDirectory(path: string) {
        if (blocked || pending || !path.trim()) return;
        if (changing && (!unload && expected.labels.length || instancesChanged)) {
            setUnload(expected);
            return;
        }
        setPending(true);
        setError('');
        setNotice('');
        try {
            // The host checks these exact instance IDs before unloading anything.
            const { native, runtime } = unload ?? expected;
            const result = await changeModelDirectory(path, path.trim() !== currentDirectory, { native, runtime });
            const count = result.library.variants.filter(v => ['installed', 'loaded'].includes(v.state)).length + result.imageModels.variants.filter(v => v.state === 'installed').length;
            setEditing(false);
            setNotice(count === 1 ? tr('Found one model version. Future downloads will use this folder.') : tr('Found {0} model versions. Future downloads will use this folder.', [count]));
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setPending(false);
            setUnload(null);
        }
    }

    return <section className="storage-directory" aria-labelledby="storage-directory-title">
        <div className="storage-directory__heading">
            <div><strong id="storage-directory-title">{tr('Model directory')}</strong>
                <code className="storage-directory__path">{currentDirectory || tr('Reading model directory…')}</code></div>
            <Btn size="sm" disabled={!currentDirectory || pending} onClick={() => discard(() => {
                setDirectory(currentDirectory); setEditing(!editing); setError(''); setNotice('');
            })}>{tr(editing ? 'Cancel' : 'Change directory')}</Btn>
        </div>
        {editing ? <form className="storage-directory__edit" onSubmit={e => { e.preventDefault(); void saveDirectory(directory); }}>
            <label htmlFor="model-directory-path" className="small">{tr('Directory path')}</label>
            <input id="model-directory-path" className="st-input" value={directory} onChange={e => { setDirectory(e.target.value); setError(''); }} autoFocus readOnly={pending} placeholder={tr('Full path to an existing folder')} spellCheck={false}/>
            <p className="small muted">{tr('Existing files stay where they are. Strata checks this folder for supported GGUF files.')}</p>
            <div className="row"><Btn variant="primary" type="submit" disabled={pending || !!blocked || !directory.trim()}>
                {tr(pending ? 'Checking files…' : changing && expected.labels.length ? 'Review change…' : changing ? 'Use this directory' : 'Check folder')}
            </Btn></div>
        </form> : <Btn size="sm" icon="refresh" disabled={pending || !!blocked || !currentDirectory} onClick={() => void saveDirectory(currentDirectory)}>{tr(pending ? 'Checking files…' : 'Check folder')}</Btn>}
        {!pending && (blocker || (blocked && <p className="small muted">{blocked}</p>))}
        {modelsDirNotice && !notice && <p className="small storage-directory__notice" role="status"><Icon name="info" size={15}/>{tr(modelsDirNotice)}</p>}
        {notice && <p className="small storage-directory__notice" role="status"><Icon name="check" size={15}/>{notice}</p>}
        {error && <ErrorNotice message={error}/>}
        <Dialog open={!!unload} compact className="settings-editor" title={tr('Change models folder?')}
            onClose={() => { if (!pending) setUnload(null); }} noClose={pending}
            actions={<><Btn data-initial-focus disabled={pending} onClick={() => setUnload(null)}>{tr('Cancel')}</Btn>
              <Btn variant="primary" disabled={pending || !!blocked || !!instancesChanged} onClick={() => void saveDirectory(directory)}>
                {tr(pending ? 'Checking files…' : 'Unload and change directory')}</Btn></>}>
            <code className="storage-directory__path">{directory}</code>
            <p>{tr('Will unload {0}.', [unload?.labels.join(', ')])} {tr('Load a model again after switching.')}</p>
            {instancesChanged ? <p role="alert">{tr('The loaded models changed. Cancel and review the new list.')}</p> : !pending && blocked && <p role="status">{blocked}</p>}
        </Dialog>
    </section>;
}

type LocalUsage = Record<'history' | 'uploads' | 'attachments' | 'indexes', { bytes: number; partial: boolean }>;

function LibraryStorage() {
    const [usage, setUsage] = useState<LocalUsage>();
    const [busy, setBusy] = useState(false);
    const [failed, setFailed] = useState(false);
    const working = useStore(s => s.streaming);
    const [attempt, retry] = useState(0);
    useEffect(() => {
        if (working) return;
        const controller = new AbortController();
        setFailed(false);
        void api.get<LocalUsage>('/api/library-storage', controller.signal)
            .then(next => { if (!controller.signal.aborted) setUsage(next); })
            .catch(() => { if (!controller.signal.aborted) setFailed(true); });
        return () => controller.abort();
    }, [working, attempt]);
    async function clear() {
        if (busy || working) return;
        setBusy(true);
        try { setUsage(await api.del<LocalUsage>('/api/library-storage/indexes')); }
        catch { setFailed(true); }
        finally { setBusy(false); }
    }
    const items = [['history', 'Chat library'], ['uploads', 'Uploaded images'], ['attachments', 'Workspace attachments'], ['indexes', 'Workspace indexes']] as const;
    return <section className="settings-section storage-section">
      <h3 className="h4">{tr('Local data')}</h3>
      {failed ? <div role="status">{tr('Could not check storage')} <Btn size="sm" onClick={() => retry(n => n + 1)}>{tr('Retry')}</Btn></div>
        : !usage ? <span className="muted" role="status">{tr(working ? 'Wait for this chat to finish.' : 'Loading…')}</span> : <>
        <ul className="storage-models st-card st-card--flush">
          {items.map(([id,label]) => {
            const item = usage[id];
            if (!item) return null;
            const size = item.bytes < 1048576 ? Math.ceil(item.bytes / 1024) + ' KB' :
              item.bytes < 1073741824 ? (item.bytes / 1048576).toFixed(1) + ' MB' : (item.bytes / 1073741824).toFixed(2) + ' GB';
            return <li className="storage-model" key={id}><span className="storage-model__name">{tr(label)}</span>
              <span className="storage-model__size muted" dir="ltr">{size}{item.partial ? '+' : ''}</span>
              {id === 'indexes' && <Btn size="sm" disabled={busy || working || !item.bytes} onClick={() => void clear()}>{tr(busy ? 'Clearing…' : 'Clear indexes')}</Btn>}
            </li>;
          })}
        </ul>
        <p className="small muted">{tr('Workspace search rebuilds its indexes as needed. Clearing them keeps your chats and files.')}</p>
      </>}
    </section>;
}

export function SettingsStorage() {
    const library = useStore(s => s.library);
    const runtime = useStore(s => s.runtime);
    const native = useNative();
    const lifecycle = useLifecycle();
    const [selected, setSelected] = useState<ModelVariant | null>(null);
    const [nativeDeleting, setNativeDeleting] = useState<string | null>(null);
    const [pending, setPending] = useState(false), [error, setError] = useState('');
    const list = useRef<HTMLDivElement>(null);
    const versions = useMemo(() => library ? pickerGroups(library).flatMap(group => group.versions) : [], [library]);
    const reading = !native || (!native.error && installedListPending(native));
    const nativeBusy = reading || !!native?.error || !!native?.jobs.some(j => j.state === 'running');
    const loadedNative = new Set(native?.instances.map(i => i.model));
    const labels = useMemo(() => storageLabels(native), [native?.catalog, native?.installed]);
    const nativeModels = (native?.installed?.models ?? []).filter(m => !m.retired && (m.ready || (m.diskGb ?? 0) > 0 || !!m.config));
    // Older, retired models can still occupy disk. Keep Control's explanation with each record.
    const retiredModels = (native?.installed?.models ?? []).filter(m => m.retired);
    const rows = nativeModels.length + retiredModels.length + versions.length;
    const sharedGb = (native?.installed?.usage?.shared_bytes ?? 0) / 1e9;
    const installed = [...nativeModels, ...retiredModels];
    // Use Control's deduplicated total. Avoid presenting a partial or double-counted sum as exact.
    const nativeGb = native?.installed?.usage?.total_gb ?? (installed.every(m => m.diskGb && !m.sharedBytes)
        ? installed.reduce((n, m) => n + (m.diskGb ?? 0), 0) : undefined);
    const totalGb = nativeGb !== undefined && versions.every(v => v.diskGb > 0)
        ? nativeGb + versions.reduce((n, v) => n + v.diskGb, 0) : undefined;
    const version = versions.find(v => v.id === selected?.id);
    const loaded = (v: ModelVariant) => library?.loaded === v.id || !!runtime?.instances.some(i => i.variantId === v.id);
    const running = !!version && loaded(version);
    const changed = !version || version.local?.path !== selected?.local?.path;
    const unavailable = changed || pickerVersionState(version, library?.loaded ?? null).busy || (running && !lifecycle.allowed);
    function close() {
        if (!pending) { setSelected(null); setError(''); }
    }
    function removed() {
        setNativeDeleting(null);
        setSelected(null);
        requestAnimationFrame(() => list.current?.focus({ preventScroll: true }));
    }
    async function remove() {
        if (!version || unavailable || pending) return;
        setPending(true);
        setError('');
        try {
            const instances = getState().runtime?.instances.filter(i => i.variantId === version.id) ?? [];
            if (instances.length) {
                for (const instance of instances) {
                    const status = lifecycleStatus();
                    if (!status.allowed) throw new Error(status.reason);
                    await runtimeModelAction(instance.id, 'unload');
                }
            } else if (getState().library?.loaded === version.id && !await unloadModel()) {
                throw new Error('Could not unload the model. Try again when the engine is idle.');
            }
            if (!await removeVariant(version.id)) throw new Error('Could not delete this version. Check the notification and try again.');
            removed();
        } catch (e) { setError((e as Error).message); }
        finally { setPending(false); }
    }

    function nativeRow(m: typeof nativeModels[number]) {
        const name = storageName(m, labels);
        const keep = keepsModelFiles(m);
        const action = tr(keep ? 'Remove from library…' : 'Delete files…');
        const status = [m.custom ? tr('Local') : m.ready ? tr('Downloaded') : tr('Missing files'), loadedNative.has(m.model) && tr('Loaded'), storageSize(m.diskGb)].filter(Boolean);
        return <li className="storage-model" key={m.model}>
            <span className="storage-model__name" title={m.model_name || m.model}>
                <strong>{name}</strong>
                {m.retired ? <small className="muted">{m.retired?.line}</small> : null}
                {status.length > 0 && <small className="muted">{status.join(' · ')}</small>}
                {m.dataFolder && m.dataFolder !== native?.downloadDirectory && <code>{m.dataFolder}</code>}
            </span>
            <Btn size="sm" variant="danger" disabled={nativeBusy} aria-label={[action, name].join(' ')}
                onClick={() => setNativeDeleting(m.model)}>{action}</Btn>
        </li>;
    }

    return <>
      <section className="settings-section storage-section" data-settings-target="folder">
        <h3 className="h4">{tr('Location')}</h3>
        <div className="st-card st-card--flush"><FolderSettings native={native}/></div>
      </section>
      <LibraryStorage/>
      <div className="storage-section" ref={list} data-settings-target="installed-models" tabIndex={-1} role="group" aria-label={tr('Downloaded models')}>
        {native?.error && <ModelsReadError message={tr('Couldn’t check installed models.')} detail={native.error} stale={!!native.installed} retry={() => refreshNative(true)}/>}
        {reading ? <ModelsLoading retry={() => refreshNative(true)}/> : (rows > 0 || !native?.error) &&
          <Field wide label={tr("Downloaded models")} hint={native?.error ? undefined : storageSize(totalGb)}>
            {rows ? <ul className="storage-models st-card st-card--flush" aria-label={tr('Downloaded models')}>
              {nativeModels.map(nativeRow)}
              {retiredModels.map(nativeRow)}
              {versions.map(v => {
                const action = tr(v.local ? 'Remove from library…' : 'Delete files…');
                const name = variantName(v);
                return <li className="storage-model" key={v.id}>
                  <span className="storage-model__name" title={v.name}>
                    <strong>{name}</strong>
                    <small className="muted">{[tr(v.local ? 'Local' : 'Downloaded'), loaded(v) && tr('Loaded'), storageSize(v.diskGb)].filter(Boolean).join(' · ')}</small>
                    {v.local && <code>{v.local.path}</code>}
                  </span>
                  <Btn size="sm" variant="danger" disabled={pickerVersionState(v, library?.loaded ?? null).busy || pending} aria-label={[action, name].join(' ')}
                    onClick={() => { setError(''); setSelected(v); }}>{action}</Btn>
                </li>;
              })}
              {sharedGb > 0 && <li className="storage-model storage-model--shared">
                <span className="storage-model__name"><strong>{tr('Shared files')}</strong><small className="muted">{tr('Used by more than one model')}</small></span>
                <span className="storage-model__size muted">{storageSize(sharedGb)}</span></li>}
            </ul> : <Empty icon="disk" title={tr('No downloaded models')}/>}
          </Field>}
      </div>
      <NativeDeleteDialog id={nativeDeleting} onClose={() => setNativeDeleting(null)} onRemoved={removed}/>
      <Dialog open={!!selected} compact className="settings-editor" title={tr(selected?.local ? 'Remove this model from Strata?' : 'Delete downloaded files?')} onClose={close} noClose={pending}
        actions={<><Btn disabled={pending} data-initial-focus onClick={close}>{tr('Keep model')}</Btn>
          <Btn variant="danger" disabled={pending || unavailable} onClick={() => void remove()}>
            {tr(pending ? 'Working…' : selected?.local ? running ? 'Unload and remove' : 'Remove from library' : running ? 'Unload and delete files' : 'Delete files')}
          </Btn></>}>
        {selected && <strong className="storage-identity">{[variantName(selected), storageSize(selected.diskGb)].filter(Boolean).join(' · ')}</strong>}
        {selected?.local && <code className="storage-directory__path">{selected.local.path}</code>}
        {changed ? <p role="alert">{tr('This version is no longer downloaded.')}</p> :
          <p className="small muted storage-delete-note">{running && tr('The running model will be unloaded. ')}
            {tr(selected?.local ? 'Your original GGUF files stay in their folder.' : 'Its files will be deleted from this computer. You can download it again in Models.')}</p>}
        {running && !lifecycle.allowed && <p className="small muted" role="status">{tr(lifecycle.reason)}</p>}
        {error && <ErrorNotice message={error}/>}
      </Dialog>
    </>;
}
