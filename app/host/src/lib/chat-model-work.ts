import type { DownloadItem } from './files';
import type { LibraryEntry } from './model-library';
import type { NativeJob, NativeState } from './native';

// Native operations and missing-file downloads use different IDs. Only a
// successful request made by this conversation can establish ownership.
type Link = {
    owner: string;
    kind: 'load' | 'install' | 'files';
    id: string;
    modelId: string;
    family?: string;
    build?: string;
    folder?: string;
    pickedFolder?: string;
    started?: string;
    files?: string[];
};
const key = 'strata.chat-model-work.v1';
const valid = (value: unknown): value is string => typeof value === 'string' && !!value.trim();
let memory: Link[] | undefined;
const pending = new Map<string, { key: string }>();
// Keep a deliberate local choice across a trip to Run settings. It is only
// eligible if the same installed ID is still verified on return.
// A selected starter is scoped to its draft, including the table approved
// by the current hardware policy. Recheck both before opening a fresh plan.
const selections = new Map<string, { id: string; table?: string }>();
export const chatSelection = (owner: string) => selections.get(owner)?.id ?? '';
export const chatTable = (owner: string) => selections.get(owner)?.table;
export function selectChatBuild(owner: string, modelId: string, table?: string) {
    selections.delete(owner);
    if (modelId) selections.set(owner, {id:modelId, table});
    if (selections.size > 24) selections.delete(selections.keys().next().value!);
}

/** Snapshot ownership before a request. Another chat opening does not move
 * the request. Assigning this same draft a permanent ID does. */
export function captureChatOwner(owner: string) {
    const ref = { key: owner };
    pending.set(owner, ref);
    if (pending.size > 24) pending.delete(pending.keys().next().value!);
    return () => {
        if (pending.get(owner) === ref) pending.delete(owner);
        return ref.key;
    };
}

function links(): Link[] {
    if (memory) return memory;
    try {
        const saved = JSON.parse(localStorage.getItem(key) ?? '[]');
        if (Array.isArray(saved)) return saved.slice(-24).filter(r => r && valid(r.owner) && valid(r.id) &&
            valid(r.modelId) && ['load', 'install', 'files'].includes(r.kind));
    } catch { /* Missing or private storage is not permission to claim work. */ }
    return [];
}

function save(records: Link[]) {
    const recent = records.slice(-24);
    try { localStorage.setItem(key, JSON.stringify(recent)); }
    catch { memory = recent; }
}

function remember(owner: string, entry: LibraryEntry, work: Pick<Link, 'kind' | 'id' | 'folder' | 'pickedFolder' | 'started' | 'files'>) {
    if (!valid(owner) || !valid(entry.id) || !valid(work.id)) return;
    const family = entry.version?.sourceFamily, build = entry.version?.model;
    const records = links().filter(r => r.owner !== owner && !(r.kind === work.kind && r.id === work.id));
    save([...records, { owner, ...work, modelId: entry.id, family, build }]);
}

export function rememberChatJob(owner: string, job: NativeJob, entry: LibraryEntry, folder?: string, pickedFolder?: string) {
    if (job.kind !== 'install' && job.kind !== 'load') return;
    remember(owner, entry, { kind: job.kind, id: job.id, started: job.startedAt, folder, pickedFolder });
}

function targets(item: DownloadItem) {
    return item.files?.map(f => f.to).filter(valid).sort();
}

export function rememberChatDownload(owner: string, item: DownloadItem, entry: LibraryEntry, folder?: string) {
    remember(owner, entry, { kind: 'files', id: item.id, files: targets(item), folder });
}

/** Call only when an unsaved draft is assigned its own real conversation. */
export function moveChatJob(fromKey: string, toKey: string) {
    if (!valid(toKey) || fromKey === toKey) return;
    const choice = selections.get(fromKey);
    if (choice) {
        if (!selections.has(toKey)) selectChatBuild(toKey, choice.id, choice.table);
        selections.delete(fromKey);
    }
    const ref = pending.get(fromKey);
    if (ref) {
        ref.key = toKey;
        pending.delete(fromKey);
    }
    const records = links();
    const from = records.find(r => r.owner === fromKey);
    if (!from || records.some(r => r.owner === toKey)) return;
    save(records.map(r => r === from ? { ...from, owner: toKey } : r));
}

export function chatModelWork(owner: string, native: NativeState | null, items: readonly DownloadItem[],
    selectedId?: string | null): { job?: NativeJob; queued?: DownloadItem; modelId?: string; folder?: string } {
    const owned = links().filter(r => r.owner === owner);
    if (owned.length !== 1) return {};
    const [link] = owned;
    const { modelId, family, build } = link;
    if (selectedId && selectedId !== modelId) return {};
    if (family && build && native?.catalog?.families.some(f =>
        f.sizes.some(v => v.id === modelId && (f.family !== family || v.model !== build)))) return {};
    if (link.kind === 'files') {
        const found = items.filter(item => item.id === link.id);
        const [queued] = found;
        if (found.length !== 1 || queued.state === 'done' || queued.state === 'cancelled' ||
            (link.files?.length && JSON.stringify(targets(queued)) !== JSON.stringify(link.files))) return {};
        return { modelId, queued };
    }
    const found = native?.jobs.filter(j => j.id === link.id);
    if (found?.length !== 1) return { modelId };
    const [job] = found;
    const install = job.result?.install;
    if (job.kind !== link.kind || (link.started && job.startedAt !== link.started) ||
        (job.family && family && job.family !== family) ||
        (job.model && job.model !== modelId && !(job.kind === 'install' && job.model === build)) ||
        (install?.run_id && install.run_id !== modelId) ||
        (install?.family && family && install.family !== family) ||
        (link.folder && install?.data_folder && install.data_folder !== link.folder)) return {};
    const interrupted = job.kind === 'install' && (job.state === 'error' || job.state === 'cancelled');
    // Validate ownership against the normalized destination above, but retry
    // from the existing folder the user picked. Setup may have failed before
    // creating the Strata subfolder the host added to the plan.
    const folder = valid(link.pickedFolder) ? link.pickedFolder : link.folder || install?.data_folder;
    return interrupted && valid(folder) ? { modelId, job, folder } : { modelId, job };
}
