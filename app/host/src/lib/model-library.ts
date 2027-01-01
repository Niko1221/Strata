import { rows, rolesForConfig } from './gpu-roles';
import type { NativeInstance, NativeState } from './native';
import type { CatalogModel, CatalogVersion } from './native-catalog';
import { loadUnavailable, modelUnavailable } from './model-pick';

export type InstalledModel = NonNullable<NativeState['installed']>['models'][number];
export type LibraryEntry = {
    id: string;
    family?: CatalogModel;
    version?: CatalogVersion;
    saved?: InstalledModel;
    instance?: NativeInstance;
};

export function inUse(instance: NativeInstance) {
    const live = instance.metrics?.live;
    return live?.running > 0 || live?.queued > 0;
}

// A catalog can be offline, stale, or have several families with the same quant.
// Only the exact installed id proves readiness. Retain every running instance.
export function libraryEntries(native: NativeState, families: CatalogModel[]) {
    const catalog = new Map<string, LibraryEntry>();
    for (const family of families) for (const version of family.sizes)
        catalog.set(version.id, { id: version.id, family, version });
    const local = new Map<string, LibraryEntry>();
    for (const saved of native.installed?.models ?? []) {
        if (!saved.retired) local.set(saved.model, { id: saved.model, ...catalog.get(saved.model), saved });
    }
    for (const [id, row] of catalog)
        if (row.version?.files_on_disk && !local.has(id)) local.set(id, row);
    const running = native.instances.filter(i => i.status !== 'error').map(instance => ({
        id: instance.model, ...(local.get(instance.model) ?? catalog.get(instance.model)), instance,
    }));
    for (const row of running) local.delete(row.id);
    return { running, downloaded: [...local.values()] };
}

export function libraryUnavailable({id, saved, version}: LibraryEntry, native: NativeState) {
    if (saved?.retired) return saved.retired.refusal || 'No longer offered';
    if (id && ((saved && id !== saved.model) || (version && id !== version.id)))
        return 'This version is no longer available.';
    const blocked = (version && modelUnavailable(version, native)) || (saved?.ready ? loadUnavailable(id, native, version) : null);
    if (blocked) return blocked;
    const hw = native.hardware;
    if (saved && hw?.gpus && rolesForConfig(saved, rows(hw.gpus, hw.engine_vendor)).invalid)
        return 'The saved GPU selection is unavailable. Review model settings.';
    return null;
}

export function libraryAction(entry: LibraryEntry, native: NativeState) {
    const {saved, version} = entry;
    const status = saved?.readiness;
    if (status && !saved.retired && saved.model === entry.id && (!version || version.id === entry.id)) {
        if (status.action === 'engine' || status.action === 'locate') return status.action;
        if (status.action === 'repair' && status.missing) return 'missing';
        if (status.action !== 'load') return status.action;
    }
    if (libraryUnavailable(entry, native)) return 'unsupported';
    if (status) return 'load';
    if (saved?.settings_epoch?.refresh) return 'prepare';
    if (saved?.move?.ok) return 'convert';
    if (saved?.ready && !saved.missing_files?.length) return 'load';
    if (version?.files_on_disk && (version.remaining_download_gb ?? 0) > 0) return 'resume';
    return saved ? 'repair' : 'prepare';
}

// The host compares the whole running list, including instances kept in
// multiple mode. An instance ID alone can be reused after a restart.
export function reviewedInstances(native: NativeState) {
    return native.instances.filter(i => i.status === 'ready')
        .map(({id, model, loadedAt}) => ({id, model, loadedAt}));
}

export function modelActionText(action: ReturnType<typeof libraryAction>) {
    return { engine: 'Review engine', locate: 'Locate files', missing: 'Review missing file', load: 'Load',
        repair: 'Repair', prepare: 'Prepare locally', convert: 'Convert', resume: 'Resume', unsupported: 'Model settings' }[action];
}

export function localLoadOptions(saved?: InstalledModel) {
    return { localOnly: true, ...(saved?.readiness && { expectedRevision: saved.readiness.revision }) };
}

// Leave the host's saved GPU roles, context, drafting, picture preference and
// custom flags untouched. Explicit vision would opt into fetching a reader.
export function savedLoad(entry: LibraryEntry, native: NativeState, multiple: boolean, opts?: { skipEngineCheck?: boolean }) {
    if (entry.instance) return null;
    if (libraryAction(entry, native) !== 'load') {
        if (!opts?.skipEngineCheck || !entry.saved?.ready || entry.saved.retired || entry.saved.missing_files?.length) return null;
        const cleared: LibraryEntry = entry.saved.readiness?.action === 'engine'
            ? { ...entry, saved: { ...entry.saved, readiness: { ...entry.saved.readiness, action: 'load' } } }
            : entry;
        const nextAction = libraryAction(cleared, native);
        if (nextAction !== 'load' && !(nextAction === 'unsupported' && libraryUnavailable(cleared, native) === 'Install a compatible engine to load this model.')) {
            return null;
        }
    }
    return { kind: 'load', args: { model: entry.id, multiple, ...localLoadOptions(entry.saved),
        confirmedUnloads: reviewedInstances(native),
        ...(entry.saved?.resourceProfile ? { resourceProfile: entry.saved.resourceProfile } : {}),
        ...(entry.version?.imagesCapable && !entry.version.images ? { visionUnavailable: true } : {}),
    }};
}

/** Re-resolve a LibraryEntry against freshly refreshed NativeState so post-download callbacks never read a stale render closure. */
export function refreshLibraryEntry(entry: LibraryEntry, native: NativeState, families: CatalogModel[]): LibraryEntry {
    const { running, downloaded } = libraryEntries(native, families);
    return downloaded.find(e => e.id === entry.id)
        ?? running.find(e => e.id === entry.id)
        ?? {
            ...entry,
            saved: native.installed?.models.find(m => m.model === entry.id) ?? entry.saved,
        };
}
